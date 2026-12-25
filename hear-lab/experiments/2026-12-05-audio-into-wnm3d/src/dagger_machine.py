#!/usr/bin/env python3
"""The DAgger run's checks on the machine (RUN-dagger.md). Ours. Each prints one line and exits 0, or refuses with the reason.

  dagger_machine.py inputs    --config C --base FS1 --rooms R --eval-config E --checks K --out J    the configs' differences and the lists' sha256
  dagger_machine.py upstream  --config R --wnm-root W --gn0-root G                                  the hooked upstream files at their pins
  dagger_machine.py scenes    --checked J --ids F                                                   every route's scene builds
  dagger_machine.py trained   --run DIR --collection J --config C --fs1 DIR --sha-out F --out J     the draw and the statistics of the finished training
  dagger_machine.py a1-config --base R --run DIR --out YAML                                         the closed loop's config with the new weights
  dagger_machine.py outcome   --out-dir O                                                           every reading's last line, and what it allows
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import yaml

import dagger_read as DR
import stopa_common as C
import stope_instruction as SI

ALLOWED = ("run_name", "windows", "machine.stop_hours")
ROOMS_ALLOWED = ("plan_confirmed", "episodes.", "rental.")
READINGS = {"collection": "collection.json", "gate": "gate.json", "a1": "a1.json", "b": "b.json"}


def load(path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def changed(a: dict, b: dict) -> list:
    x, y = SI.FI.leaves(a), SI.FI.leaves(b)
    return sorted(k for k in set(x) | set(y) if x.get(k, "<absent>") != y.get(k, "<absent>"))


def cmd_inputs(a) -> str:
    bad = [k for k in changed(load(a.config), load(a.base)) if not any(k == p or k.startswith(p + ".") for p in ALLOWED)]
    bad += [k for k in changed(load(a.rooms), load(a.eval_config)) if not k.startswith(ROOMS_ALLOWED)]
    if bad:
        raise SystemExit(f"REFUSED: the configs differ in {bad}")
    rooms, checks = load(a.rooms), C.load_config(a.checks)
    lists = {"collect": (rooms["episodes"]["candidates_file"], rooms["episodes"]["candidates_sha256"]),
             "rooms": (checks["rooms"]["ids_file"], checks["rooms"]["ids_sha256"]),
             "open_loop": (checks["open_loop"]["starts_file"], checks["open_loop"]["starts_sha256"])}
    for name, (f, sha) in lists.items():
        if C.sha256_file(C.exp_path(f)) != sha:
            raise SystemExit(f"REFUSED: the {name} list is not the one the config names")
    try:
        before = DR.saved_before(checks)
    except DR.Broken as exc:
        raise SystemExit(f"REFUSED: {exc}")
    most = DR.most_allowed(checks, before)
    cfg = C.load_config(a.config)
    s = cfg["windows"]
    if C.sha256_file(C.exp_path(s["statistics_file"])) != s["statistics_sha256"]:
        raise SystemExit("REFUSED: train-fs1's action statistics are not the ones the config names")
    C.write_json(a.out, {"lists": {k: v[1] for k, v in lists.items()}, "stop_hours": cfg["machine"]["stop_hours"],
                         "a0_saved": {"sha256": checks["rooms"]["before_sha256"], "premature": before["premature"], "a1_allows": most}})
    return (f"inputs ok: {len(lists)} lists at their sha256; stop after {cfg['machine']['stop_hours']} h; A0's saved pass had {before['premature']} of "
            f"{before['episodes']} premature, so A1 allows at most {most}")


def cmd_upstream(a) -> str:
    roots = {"WNM-3D": a.wnm_root, "GN0": a.gn0_root}
    want = load(a.config)["upstream"]["files_sha256"]
    bad = [k for k, sha in want.items() if C.sha256_file(roots[k.split("/")[0]] / k.split("/", 1)[1]) != sha]
    if bad or not want:
        raise SystemExit(f"REFUSED: upstream files not at their pins: {bad}")
    return f"upstream files at their pins: {len(want)}"


def cmd_scenes(a) -> str:
    rows = json.loads(a.checked.read_text(encoding="utf-8"))
    ids = a.ids.read_text(encoding="utf-8").split()
    bad = [r["error"] for r in rows if not r["ok"]]
    if [r["episode_id"] for r in rows] != ids or bad:
        raise SystemExit(f"REFUSED: {len(rows)} of {len(ids)} routes checked, {len(bad)} do not build: {sorted(set(map(str, bad)))[:3]}")
    return f"scene check ok: {len(ids)} routes"


def persistent(node) -> list:
    if isinstance(node, dict):
        return [v for k, v in node.items() if k == "dataloader_persistent_workers"] + [x for v in node.values() for x in persistent(v)]
    return [x for v in node for x in persistent(v)] if isinstance(node, list) else []


def cmd_trained(a) -> str:
    cfg = C.load_config(a.config)
    rec = json.loads((a.run / "stopa_sampling.json").read_text(encoding="utf-8"))[-1]
    n = json.loads(a.collection.read_text(encoding="utf-8"))["windows"]
    base = cfg["windows"]["base_starts"]
    if rec.get("windows") != n or rec.get("base_starts") != base or not math.isclose(rec["windows_share_of_draws"], n / (n + base), rel_tol=1e-9):
        raise SystemExit(f"REFUSED: the training's draw was {rec}, not {n} windows beside {base} starts at even chance")
    kept = persistent(load(a.run / "experiment_cfg" / "conf.yaml"))
    if not kept or any(kept):
        raise SystemExit("REFUSED: the training kept its loader's workers between passes, so its second pass repeated the first")
    same = {f: C.sha256_file(a.run / f) == C.sha256_file(a.fs1 / f) for f in ("action_normalization.json",)}
    x, y = (json.loads((d / "experiment_cfg" / "metadata.json").read_text(encoding="utf-8")) for d in (a.run, a.fs1))
    same["metadata.json"] = x == y
    if not all(same.values()):
        raise SystemExit(f"REFUSED: not train-fs1's action statistics: {same}")
    sha = C.sha256_file(a.run / "model.safetensors")
    a.sha_out.write_text(sha + "\n", encoding="utf-8")
    C.write_json(a.out, dict(rec, statistics_as_train_fs1=same, weights_sha256=sha))
    return f"training drew {n} windows beside {base} starts at even chance, afresh in every pass, with train-fs1's action statistics; new weights {sha}"


def cmd_a1_config(a) -> str:
    cfg, base = load(a.base), a.base.resolve()
    tw = cfg["server"]["trained_weights"]
    files = {None: "model.safetensors", "metadata": "experiment_cfg/metadata.json", "conf": "experiment_cfg/conf.yaml", "model_config": "config.json"}
    for k, f in files.items():
        p = (a.run / f).resolve()
        new = {"file": str(p), "sha256": C.sha256_file(p)}
        if k is None and new["sha256"] == tw["sha256"]:
            raise SystemExit("REFUSED: the new weights are train-fs1's")
        (tw if k is None else tw[k]).update(new)
    if a.out.resolve().parent != base.parent:
        raise SystemExit("REFUSED: the config must lie beside its base (its other paths are relative to that folder)")
    a.out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    bad = [k for k in changed(load(a.out), load(a.base)) if not k.startswith("server.trained_weights.")]
    if bad:
        raise SystemExit(f"REFUSED: the config differs from its base in {bad}")
    return f"closed-loop config with the new weights, sha256 {tw['sha256']}"


def cmd_outcome(a) -> str:
    out = {}
    for k, f in READINGS.items():
        p = a.out_dir / f
        out[k] = json.loads(p.read_text(encoding="utf-8")).get("result", "no result") if p.exists() else "not run"
    ended = a.out_dir / "ENDED"
    ok = all(out[k].endswith("PASS") for k in ("collection", "gate", "a1")) and not ended.exists()
    says = "A closed-loop run may be asked for." if ok else "No closed-loop run is asked for."
    C.write_json(a.out_dir / "outcome.json", {"readings": out, "ended_early": ended.read_text(encoding="utf-8").strip() if ended.exists() else None,
                                              "closed_loop_run_may_be_asked_for": ok})
    return "\n".join([f"OUTCOME {k}: {v}" for k, v in out.items()] + [f"OUTCOME: {says}"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {"inputs": (cmd_inputs, "config base rooms eval-config checks out"), "upstream": (cmd_upstream, "config wnm-root gn0-root"),
            "scenes": (cmd_scenes, "checked ids"), "trained": (cmd_trained, "run collection config fs1 sha-out out"),
            "a1-config": (cmd_a1_config, "base run out"), "outcome": (cmd_outcome, "out-dir")}
    for name, (fn, args) in cmds.items():
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        for x in args.split():
            p.add_argument(f"--{x}", type=Path, required=True)
    a = ap.parse_args(argv)
    print(a.fn(a))
    return 0


if __name__ == "__main__":
    sys.exit(main())
