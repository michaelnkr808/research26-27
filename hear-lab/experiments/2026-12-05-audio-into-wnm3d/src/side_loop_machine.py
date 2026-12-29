#!/usr/bin/env python3
"""The development drive's own steps around the passes (RUN-side-loop.md). Ours.

  side_loop_machine.py pack    --config C --starts D --plumbing-ids F --out DIR       on the Mac: the folder of lists the machine gets
  side_loop_machine.py inputs  --config C --inputs DIR --run-name N --out J           on the machine: the lists and the weights are the ones on record
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import closedloop_plumbing as P
import stopa_common as C
import stope_analyze as A
import stope_ckpt as CK

STARTS = ("ids.txt", "starts.jsonl", "starts.parquet", "counts.json")
MANIFEST = "manifest.sha256"


def ids_of(path: Path) -> list:
    return A.read_ids(path)


def refuse(why: str):
    raise SystemExit(f"REFUSED: {why}")


def cmd_pack(a) -> str:
    cfg = A.load_config(a.config, allow_pending=True)
    e, n10 = cfg["episodes"], int(cfg["episodes"]["recheck_n"])
    if a.out.exists():
        refuse(f"{a.out} exists; never overwritten")
    ids, ten = ids_of(a.starts / "ids.txt"), ids_of(a.plumbing_ids)[:n10]
    if C.sha256_file(a.starts / "ids.txt") != e["candidates_sha256"] or len(ids) != e["n"]:
        refuse("the starts are not the ones the config names")
    if len(ten) != n10 or set(ten) & set(ids):
        refuse(f"{len(ten)} ids for the plumbing check, {len(set(ten) & set(ids))} of them starts")
    a.out.mkdir(parents=True)
    for f in STARTS:
        shutil.copy2(a.starts / f, a.out / f)
    (a.out / "plumbing_ids.txt").write_text("".join(f"{i}\n" for i in ten), encoding="utf-8")
    (a.out / "available_ids.txt").write_text("".join(f"{i}\n" for i in ids + ten), encoding="utf-8")
    files = sorted(p for p in a.out.iterdir())
    (a.out / MANIFEST).write_text("".join(f"{C.sha256_file(p)}  {p.name}\n" for p in files), encoding="utf-8")
    return f"{len(ids)} starts and {n10} ids of the plumbing check in {len({'_'.join(i.split('_')[:2]) for i in ids + ten})} rooms"


def cmd_inputs(a) -> str:
    cfg = A.load_config(a.config)
    e, tw = cfg["episodes"], cfg["server"]["trained_weights"]
    if cfg["rental"]["run_name"] != a.run_name:
        refuse(f"the config is for {cfg['rental']['run_name']}, this machine runs {a.run_name}")
    listed = dict(reversed(x.split("  ", 1)) for x in (a.inputs / MANIFEST).read_text(encoding="utf-8").splitlines())
    want = {*STARTS, "plumbing_ids.txt", "available_ids.txt"}
    bad = [f for f in sorted(want | set(listed)) if f not in listed or not (a.inputs / f).is_file() or C.sha256_file(a.inputs / f) != listed[f]]
    if bad or C.sha256_file(a.inputs / "ids.txt") != e["candidates_sha256"]:
        refuse(f"the lists are not the ones on record: {bad or ['ids.txt']}")
    ids, ten = ids_of(a.inputs / "ids.txt"), ids_of(a.inputs / "plumbing_ids.txt")
    if len(ids) != e["n"] or len(ten) != e["recheck_n"] or ids_of(a.inputs / "available_ids.txt") != ids + ten:
        refuse(f"{len(ids)} starts and {len(ten)} ids of the plumbing check")
    try:
        files = CK.trained_files(tw, a.config.parent)
        for k in CK.KINDS:
            CK.read_pinned(files[k])
    except (RuntimeError, OSError) as exc:
        refuse(str(exc))
    if "record" not in tw:
        refuse("the config names no record of the training run")
    weights = C.exp_path(tw["file"])
    if not weights.is_file() or C.sha256_file(weights) != tw["sha256"]:
        refuse("the weights are not the trained ones")
    train = C.load_config(a.config.parent / cfg["server"]["stopa_config"])
    stats = train["audio"]["features"]["standardize"]
    if C.sha256_file(C.exp_path(stats["stats_file"])) != stats["stats_sha256"]:
        refuse("the features' statistics are not the training's")
    limits = P.turn_limits(cfg, a.config.parent)
    C.write_json(a.out, {"starts": len(ids), "plumbing_ids": len(ten), "weights_sha256": tw["sha256"], "trained_turn_limits_deg": limits, "turn_margin_deg": P.TURN_OVER_DEG})
    return (f"inputs ok: {len(ids)} starts, {len(ten)} ids of the plumbing check; weights {tw['sha256']}; "
            f"trained turn limits {limits['left']:.2f} degrees left, {limits['right']:.2f} right, margin {P.TURN_OVER_DEG}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    for k in ("config", "starts", "plumbing-ids", "out"):
        p.add_argument(f"--{k}", type=Path, required=True)
    p = sub.add_parser("inputs")
    for k in ("config", "inputs", "out"):
        p.add_argument(f"--{k}", type=Path, required=True)
    p.add_argument("--run-name", required=True)
    a = ap.parse_args(argv)
    a.config = a.config.resolve()
    print({"pack": cmd_pack, "inputs": cmd_inputs}[a.cmd](a))
    return 0


if __name__ == "__main__":
    sys.exit(main())
