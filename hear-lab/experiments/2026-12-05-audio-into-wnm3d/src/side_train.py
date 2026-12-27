from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import dagger_machine as DM
import stopa_common as C
import train_data as TD
from train_m0 import scene_of

C.add_path(C.HERE / "trainfs1_blocks")
import instruction as I

HELDOUT_SHARE = 0.20
WEIGHTINGS = ("every_window", "halves_alike")
RUN_FILES = {"weights": "model.safetensors", "metadata": "experiment_cfg/metadata.json", "conf": "experiment_cfg/conf.yaml", "model_config": "config.json"}
NORMALIZATION = "action_normalization.json"


def read_lists(folder: Path) -> dict:
    out = {k: TD.read_ids(folder / f"{k}.txt") for k in ("routes-train", "walks-train", "routes-heldout", "walks-heldout", "walks-development")}
    ids = [e for v in out.values() for e in v]
    empty = [k for k, v in out.items() if not v]
    if empty or len(set(ids)) != len(ids):
        raise SystemExit(f"REFUSED: empty lists {empty}, {len(ids) - len(set(ids))} ids listed twice")
    trained = {scene_of(e) for k in ("routes-train", "walks-train") for e in out[k]}
    shared = trained & {scene_of(e) for k in ("routes-heldout", "walks-heldout", "walks-development") for e in out[k]}
    if shared:
        raise SystemExit(f"REFUSED: {len(shared)} scenes are trained on and also held out or used for development")
    return out


def cmd_split(a) -> int:
    TD.refuse_existing(a.out)
    ls = read_lists(a.lists)
    walks = set(ls["walks-train"])
    train, held = (sorted(ls[f"routes-{k}"] + ls[f"walks-{k}"]) for k in ("train", "heldout"))
    over = TD.overfit_pick(train)
    a.out.mkdir(parents=True)
    files = {"train_ids": train, "heldout_ids": held, "overfit_ids": over, "walks_train_ids": sorted(walks)}
    for k, ids in files.items():
        TD.write_ids(a.out / f"{k}.txt", ids)
    count = lambda k: {"episodes": len(ls[f"routes-{k}"] + ls[f"walks-{k}"]), "routes": len(ls[f"routes-{k}"]), "walks": len(ls[f"walks-{k}"]),
                       "scenes": len({scene_of(e) for e in ls[f"routes-{k}"] + ls[f"walks-{k}"]})}
    res = {"heldout_share": HELDOUT_SHARE, "rule": "train-fs1's split of the scenes; its routes and the walks of the draw in force together, sorted",
           "train": count("train"), "heldout": count("heldout"), "development_walks": len(ls["walks-development"]),
           "overfit": {"n": len(over), "walks": sum(e in walks for e in over), "scenes": len({scene_of(e) for e in over}), "rule": "train_data.overfit_pick on the sorted train ids"},
           **{f"{k}_sha256": C.sha256_file(a.out / f"{k}.txt") for k in files}}
    TD.write_json(a.out / "counts.json", {"splitrun": res})
    (a.out / "manifest.sha256").write_text(TD.manifest_lines(a.out), encoding="utf-8")
    if a.copy_to:
        a.copy_to.mkdir(parents=True, exist_ok=True)
        for n in ("counts.json", "manifest.sha256"):
            shutil.copyfile(a.out / n, a.copy_to / n)
    print(json.dumps(res, indent=1))
    return 0


def together(parts: list) -> tuple:
    means, stds = (np.array([p[i] for p in parts]) for i in (0, 1))
    mean = means.mean(axis=0)
    return mean, np.sqrt((stds ** 2 + (means - mean) ** 2).mean(axis=0))


def feature_statistics(loader, train: set, walks: set, weighting: str) -> dict:
    if weighting not in WEIGHTINGS:
        raise SystemExit(f"REFUSED: weighting {weighting!r} is not one of {WEIGHTINGS}")
    groups = [sorted(train)] if weighting == "every_window" else [sorted(train & walks), sorted(train - walks)]
    parts = [TD.mean_std_two_pass(loader, g) for g in groups]
    mean, std = parts[0][:2] if len(parts) == 1 else together(parts)
    return {"mean": mean.tolist(), "std": std.tolist(), "n_windows": sum(p[2] for p in parts), "n_rows": sum(p[3] for p in parts), "n_episodes": len(train), "weighting": weighting}


def cmd_stats(a) -> int:
    cfg = C.load_config(a.config, allow_pending=True)
    sc = cfg["audio"]["features"]["standardize"]
    out = C.exp_path(sc["stats_file"])
    TD.refuse_existing(out)
    train, _ = C.train_heldout_ids(cfg)
    walks = C.checked_ids(cfg["sampling"]["half_ids_file"], cfg["sampling"]["half_ids_sha256"], "half ids")
    store = a.data / "store"
    missing = [e for e in train if not (store / f"{e}.npz").exists()]
    if missing or not walks < train:
        raise SystemExit(f"REFUSED: {len(missing)} of {len(train)} train ids have no file in the store; {len(walks - train)} walks are not train ids")
    made = json.loads((a.data / "features" / "ref.json").read_text(encoding="utf-8"))
    want = {"ear_noise_dbfs": cfg["audio"]["ear_noise_dbfs"], "gain_db": cfg["audio"]["gain"]["gain_db"]}
    if {k: made.get(k) for k in want} != want:
        raise SystemExit(f"REFUSED: the features were made with { {k: made.get(k) for k in want} }, the config says {want}")
    rows = {e: r["n"] for e, r in json.loads((a.data / "store_meta.json").read_text(encoding="utf-8")).items()}
    length = {r["key"]: int(r["length"]) for r in C.converted_episodes(a.data / "lerobot" / "train" / "meta")}
    differ = [e for e in train if rows.get(e) is None or rows[e] != length.get(e)]
    if differ:
        raise SystemExit(f"REFUSED: {len(differ)} of {len(train)} train ids have another number of rows in the store's record than frames in the converted folder")

    def loader(e):
        with np.load(store / f"{e}.npz") as z:
            arrays = {k: z[k] for k in ("tokens", "tokens_swapped", "feats", "feats_swapped")}
        TD.check_store_arrays(e, arrays, rows[e])
        return arrays["feats"]

    st = feature_statistics(loader, train, walks, sc["weighting"])
    st.update(train_ids_sha256=cfg["train"]["train_ids_sha256"], ear_noise_dbfs=made["ear_noise_dbfs"], gain_db=made["gain_db"],
              source="feats of the store's train ids, two ears with the hiss, every window and each of its 10 bins; float64, two passes (train_data.mean_std_two_pass)",
              std_definition="population standard deviation (ddof 0); the raw value is stored, the guard is applied by the model")
    TD.write_json(out, st)
    print(json.dumps({**{k: st[k] for k in ("weighting", "n_windows", "n_rows", "n_episodes")}, **TD.third_summary(np.array(st["mean"]), np.array(st["std"])),
                      "stats_sha256": C.sha256_file(out)}, indent=1))
    return 0


def composed(tree: dict, overrides: list, cfg: dict) -> dict:
    limit, want = I.node_at(tree, I.LIMIT), I.config_overrides(cfg)
    rep = {"max_stats_episodes": limit, "wanted": cfg["action_statistics"]["max_episodes"], "overrides_missing": [w for w in want if w not in overrides],
           "instruction": I.check_tree(tree, I.expected_instruction(cfg))}
    rep["passed"] = limit == rep["wanted"] and not rep["overrides_missing"] and rep["instruction"]["passed"]
    return rep


def cmd_composed(a) -> int:
    import stopa_measure as SM
    from omegaconf import OmegaConf
    cfg = C.load_config(a.config)
    tree, overrides = SM.compose(str(a.wnm3d_root), str(a.dry_run_log))
    rep = composed(OmegaConf.to_container(tree, resolve=True), overrides, cfg)
    C.write_json(a.out, rep)
    return I.verdict("composed", rep)


def run_statistics(run: Path, cfg: dict, conf: dict) -> dict:
    import stopa_measure as SM
    want = cfg["action_statistics"]["max_episodes"]
    if I.node_at(conf, I.LIMIT) != want:
        raise SystemExit(f"REFUSED: the action statistics were not from all {want} episodes: the run's limit is {I.node_at(conf, I.LIMIT)}")
    try:
        rec = SM.trained_statistics(run, want, C.train_heldout_ids(cfg)[0])
    except RuntimeError as exc:
        raise SystemExit(f"REFUSED: {exc}")
    norm = json.loads((run / NORMALIZATION).read_text(encoding="utf-8"))
    for k in ("q01", "q99"):
        if not np.allclose(norm[k], rec["action"][k], rtol=1e-6, atol=0):
            raise SystemExit(f"REFUSED: the run's saved {k} of the actions is not the one it was trained with")
    return rec


def files_on_record(trained: Path, run: Path) -> dict:
    rec = json.loads(trained.read_text(encoding="utf-8"))["files_sha256"]
    bad = [k for k, f in RUN_FILES.items() if C.sha256_file(run / f) != rec[k]]
    if bad:
        raise SystemExit(f"REFUSED: {bad} are not the files of the training run on record")
    return rec


def cmd_aside(a) -> int:
    rec = files_on_record(a.trained, a.run)
    files = [(rec[k], a.run / f) for k, f in RUN_FILES.items()] + [(C.sha256_file(p), p) for p in (a.run / NORMALIZATION, a.trained)]
    a.out.write_text("".join(f"{sha}  {f.relative_to(a.root)}\n" for sha, f in files), encoding="utf-8")
    for _, f in files:
        f.chmod(0o444)
    print(f"{len(files)} files of the training listed by hash and made read-only")
    return 0


def gate_result(read: dict | None, code: int | None) -> dict:
    if read is None:
        return {"result": f"GATE NOT READ: its measurement ended early, exit {code} (blocks/gate_read.log)"}
    if "unreadable" in read:
        return {"result": f"GATE UNREADABLE: {read['unreadable']}"}
    d = read[read["primary_set"]]
    r = d["intact_minus_swapped"]
    return {"result": f"GATE {'PASS' if r['step'] == 5 else 'MISS'}, reading {r['step']}: {r['reading']}", "step": r["step"], "interval": r["interval"],
            "n_samples": d["n_samples"], "n_scenes": d["n_scenes"]}


def not_copied(run: Path, weights: bool) -> list:
    C.add_path(C.EXP.parent / "2026-11-26-step2-audio-check/src")
    import make_manifest as MM
    kept, bad = "runs/train/model.safetensors", []
    if not (run / "WORK_DONE").is_file() and not list(run.glob("*_FAILED")):
        return ["neither WORK_DONE nor a failure's marker: the chain is still running or was killed (chain_stop.sh)"]
    if not (run / MM.NAME).is_file():
        return [f"no {MM.NAME}"]
    for x in MM.check(run):
        what, _, name = x.removeprefix("not ").partition(" ")
        left = what == "missing" and name != kept and (name.endswith(".safetensors") or "global_step" in name)
        if not left and name != "COPYING" and not (name == "endstep.log" and what == "differs"):
            bad.append(x)
    if not weights:
        return bad
    listed = run / "env/weights.sha256"
    if not listed.is_file():
        return bad + ["no env/weights.sha256: no trained weights were set aside"]
    files = dict(reversed(x.split("  ", 1)) for x in listed.read_text(encoding="utf-8").splitlines())
    if kept not in files:
        bad.append(f"env/weights.sha256 does not name {kept}")
    return bad + [f"not the training's: {f}" for f, sha in files.items() if not (run / f).is_file() or C.sha256_file(run / f) != sha]


def cmd_copied(a) -> int:
    bad = not_copied(a.run, not a.no_weights)
    if bad:
        raise SystemExit("REFUSED, do not destroy the machine: " + "; ".join(bad))
    says = [f.read_text(encoding="utf-8").strip() for f in (a.run / "gate.txt", a.run / "ENDED") if f.is_file()] + sorted(f.name for f in a.run.glob("*_FAILED"))
    print(f"COPIED OFF {'without' if a.no_weights else 'with the'} trained weights: " + "; ".join(says))
    return 0


def cmd_reading(a) -> int:
    if (a.read is None) == (a.exit is None):
        raise SystemExit("give --read or --exit")
    res = gate_result(json.loads(a.read.read_text(encoding="utf-8")) if a.read else None, a.exit)
    res["then"] = ("the driving test may be asked for" if res.get("step") == 5 else
                   "no driving test is asked for by default; the owner gets the result the same day and may still ask for it")
    C.write_json(a.out, res)
    line = f"{res['result']}; {res['then']}"
    a.out.with_suffix(".txt").write_text(line + "\n", encoding="utf-8")
    print(line)
    return 0


def cmd_decode(a) -> int:
    rec = files_on_record(a.trained, a.run)
    if a.summary:
        s = json.loads(a.summary.read_text(encoding="utf-8"))
        got = {"weights": s["weights"]["sha256"], "metadata": s["listed"]["metadata"]["sha256"]}
        if got != {k: rec[k] for k in got}:
            raise SystemExit("REFUSED: the losses were taken with other weights or other action statistics than the training run's")
    print("the training run's own weights and action statistics" + (", in the losses too" if a.summary else ""))
    return 0


def cmd_trained(a) -> int:
    cfg = C.load_config(a.config)
    train, _ = C.train_heldout_ids(cfg)
    walks = C.checked_ids(cfg["sampling"]["half_ids_file"], cfg["sampling"]["half_ids_sha256"], "half ids")
    rec = json.loads((a.run / "stopa_sampling.json").read_text(encoding="utf-8"))
    want = [len(walks), len(train) - len(walks)]
    if len(rec) != 1 or rec[0]["mode"] != "half_and_half" or rec[0].get("n_sampled_by_half") != want:
        raise SystemExit(f"REFUSED: the training's draw was {rec}, not half and half over {want} episodes")
    conf = DM.load(a.run / "experiment_cfg" / "conf.yaml")
    kept = DM.persistent(conf)
    if not kept or any(kept):
        raise SystemExit("REFUSED: the training kept its loader's workers between passes, so its second pass repeated the first")
    batch = conf["per_device_train_batch_size"]
    if batch != cfg["train"]["batch"] or batch % 2:
        raise SystemExit(f"REFUSED: the training's batch was {batch}, not the config's {cfg['train']['batch']}, or it is odd")
    stats = run_statistics(a.run, cfg, conf)
    C.write_json(a.out, {**rec[0], "batch": batch, "from_each_half": batch // 2, "action_statistics": stats,
                         "files_sha256": {k: C.sha256_file(a.run / f) for k, f in RUN_FILES.items()}})
    print(f"training drew {batch // 2} of {want[0]} walks and {batch // 2} of {want[1]} routes in every full batch, afresh in every pass, with action statistics from all {stats['episodes_used']} episodes")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The training inputs of train-side: the split, the feature statistics, the composed overrides; after training what it drew, its files set aside, what it is decoded with, and the gate's result")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn, args in (("split", cmd_split, "lists out"), ("stats", cmd_stats, "config data"),
                           ("composed", cmd_composed, "config wnm3d-root dry-run-log out"), ("trained", cmd_trained, "config run out"), ("aside", cmd_aside, "trained run root out"), ("decode", cmd_decode, "trained run"), ("reading", cmd_reading, "out"), ("copied", cmd_copied, "run")):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        for x in args.split():
            p.add_argument(f"--{x}", type=Path, required=True)
        if name == "split":
            p.add_argument("--copy-to", type=Path)
        if name == "copied":
            p.add_argument("--no-weights", action="store_true")
        if name == "reading":
            p.add_argument("--read", type=Path)
            p.add_argument("--exit", type=int)
        if name == "decode":
            p.add_argument("--summary", type=Path)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
