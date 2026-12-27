#!/usr/bin/env python3
"""The training inputs of train-side (PLAN amendments 2026-12-26: "the source beside or behind", item 4; "a hiss in both ears"). Mac only, but for trained.

  side_train.py split --lists <side-data-v1/lists> --out <results/train-split-side-v1> [--copy-to <the committed folder>]    (the ids of both kinds in one split)
  side_train.py stats --config ../config-train-side.yaml --store <side-data-v1/store>                                        (writes the config's stats file)
  side_train.py trained --config ... --run <the training's run folder> --out <trained.json>                                  (after training: what it drew, and how)
"""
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

HELDOUT_SHARE = 0.20
WEIGHTINGS = ("every_window", "halves_alike")
WALKS = "walks_train_ids.txt"


def read_lists(folder: Path) -> dict:
    """The five id lists, each id in one of them, and no scene both trained on and held out or used for development."""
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
    """Mean and standard deviation of a mixture that takes each part equally often, from the parts' own."""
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
    missing = [e for e in train if not (a.store / f"{e}.npz").exists()]
    if missing or not walks < train:
        raise SystemExit(f"REFUSED: {len(missing)} of {len(train)} train ids have no file in the store; {len(walks - train)} walks are not train ids")

    def loader(e):
        with np.load(a.store / f"{e}.npz") as z:
            arrays = {k: z[k] for k in ("tokens", "tokens_swapped", "feats", "feats_swapped")}
        TD.check_store_arrays(e, arrays, len(arrays["feats"]))
        return arrays["feats"]

    st = feature_statistics(loader, train, walks, sc["weighting"])
    st.update(train_ids_sha256=cfg["train"]["train_ids_sha256"], ear_noise_dbfs=cfg["audio"]["ear_noise_dbfs"],
              source="feats of the store's train ids, two ears with the hiss, every window and each of its 10 bins; float64, two passes (train_data.mean_std_two_pass)",
              std_definition="population standard deviation (ddof 0); the raw value is stored, the guard is applied by the model")
    TD.write_json(out, st)
    print(json.dumps({**{k: st[k] for k in ("weighting", "n_windows", "n_rows", "n_episodes")}, **TD.third_summary(np.array(st["mean"]), np.array(st["std"])),
                      "stats_sha256": C.sha256_file(out)}, indent=1))
    return 0


def cmd_trained(a) -> int:
    """Refuses a training that did not draw the two halves over the config's ids, or whose second pass repeated its first."""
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
    C.write_json(a.out, {**rec[0], "batch": batch, "from_each_half": batch // 2, "weights_sha256": C.sha256_file(a.run / "model.safetensors")})
    print(f"training drew {batch // 2} of {want[0]} walks and {batch // 2} of {want[1]} routes in every full batch, afresh in every pass")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn, args in (("split", cmd_split, "lists out"), ("stats", cmd_stats, "config store"), ("trained", cmd_trained, "config run out")):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        for x in args.split():
            p.add_argument(f"--{x}", type=Path, required=True)
        if name == "split":
            p.add_argument("--copy-to", type=Path)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
