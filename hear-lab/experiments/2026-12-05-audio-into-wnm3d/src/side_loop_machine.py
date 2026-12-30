#!/usr/bin/env python3
"""The driving test's own steps around the passes (RUN-side-loop.md). Ours.

  side_loop_machine.py pack    --config C --starts D --plumbing-ids F --out DIR       on the Mac: the folder the machine gets, the drawn starts and the plumbing check's ids
  side_loop_machine.py lists   --config C --inputs DIR --run-name N                   on the machine: the folder is the one on record
  side_loop_machine.py freeze  --config C --inputs DIR --starts S                     the starts to drive are the drawn ones that are audible, in the drawn order;
                                                                                      S/frozen.json has their hashes; exit 5 if too many are inaudible
  side_loop_machine.py frozen  --starts S                                             they are still the frozen ones
  side_loop_machine.py inputs  --config C --inputs DIR --run-name N --out J           the folder and the weights are the ones on record
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import closedloop_plumbing as P
import stopa_common as C
import stope_analyze as A
import stope_ckpt as CK

DRAWN = ("ids.txt", "starts.jsonl", "counts.json", "inputs.json", "telephone.wav")
DRIVEN = ("ids.txt", "starts.jsonl", "starts.parquet", "exp-config.yaml")
MANIFEST, FROZEN = "manifest.sha256", "frozen.json"
TOO_MANY = 5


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
    rooms = {"_".join(i.split("_")[:2]) for i in ids}
    if not all((a.starts / f).is_file() for f in DRAWN) or not all((a.starts / "poses/poses" / f"{i}.json").is_file() for i in ids) or not all((a.starts / "scenes" / r / "labels.json").is_file() for r in rooms):
        refuse(f"{a.starts} is not a whole folder of drawn starts")
    shutil.copytree(a.starts, a.out)
    (a.out / "plumbing_ids.txt").write_text("".join(f"{i}\n" for i in ten), encoding="utf-8")
    (a.out / "available_ids.txt").write_text("".join(f"{i}\n" for i in ids + ten), encoding="utf-8")
    files = sorted(p for p in a.out.rglob("*") if p.is_file())
    (a.out / MANIFEST).write_text("".join(f"{C.sha256_file(p)}  {p.relative_to(a.out).as_posix()}\n" for p in files), encoding="utf-8")
    return f"{len(ids)} starts and {n10} ids of the plumbing check in {len({'_'.join(i.split('_')[:2]) for i in ids + ten})} rooms"


def cmd_lists(a) -> str:
    n, ten = lists(A.load_config(a.config), a)
    return f"lists ok: {n} starts, {ten} ids of the plumbing check"


def lists(cfg: dict, a) -> tuple:
    e = cfg["episodes"]
    if cfg["rental"]["run_name"] != a.run_name:
        refuse(f"the config is for {cfg['rental']['run_name']}, this machine runs {a.run_name}")
    if C.sha256_file(a.inputs / MANIFEST) != e["folder_manifest_sha256"]:
        refuse("the folder is not the packed one the config names")
    listed = dict(reversed(x.split("  ", 1)) for x in (a.inputs / MANIFEST).read_text(encoding="utf-8").splitlines())
    want = {*DRAWN, "plumbing_ids.txt", "available_ids.txt"}
    bad = [f for f in sorted(want | set(listed)) if f not in listed or not (a.inputs / f).is_file() or C.sha256_file(a.inputs / f) != listed[f]]
    if bad or C.sha256_file(a.inputs / "ids.txt") != e["candidates_sha256"]:
        refuse(f"the lists are not the ones on record: {bad or ['ids.txt']}")
    ids, ten = ids_of(a.inputs / "ids.txt"), ids_of(a.inputs / "plumbing_ids.txt")
    if len(ids) != e["n"] or len(ten) != e["recheck_n"] or ids_of(a.inputs / "available_ids.txt") != ids + ten:
        refuse(f"{len(ids)} starts and {len(ten)} ids of the plumbing check")
    return len(ids), len(ten)


def cmd_freeze(a) -> str:
    e = A.load_config(a.config)["episodes"]
    drawn, driven = ids_of(a.inputs / "ids.txt"), ids_of(a.starts / "ids.txt")
    if not driven or driven != [i for i in drawn if i in set(driven)]:
        refuse("the starts to drive are not drawn ones in the drawn order")
    if (a.starts / FROZEN).exists():
        refuse("the starts are frozen already")
    out = {f: C.sha256_file(a.starts / f) for f in DRIVEN}
    C.write_json(a.starts / FROZEN, out)
    gone = len(drawn) - len(driven)
    says = f"{len(driven)} of {len(drawn)} drawn starts are audible; ids.txt {out['ids.txt']}"
    if gone > e["inaudible_max"]:
        print(f"{says}; {gone} inaudible, more than {e['inaudible_max']}: taken for a broken render")
        raise SystemExit(TOO_MANY)
    return says


def cmd_frozen(a) -> str:
    was = json.loads((a.starts / FROZEN).read_text(encoding="utf-8"))
    bad = [f for f in DRIVEN if C.sha256_file(a.starts / f) != was[f]]
    if bad:
        refuse(f"changed since the starts were frozen: {bad}")
    return f"the starts are the frozen ones: ids.txt {was['ids.txt']}"


def cmd_inputs(a) -> str:
    cfg = A.load_config(a.config)
    n, ten = lists(cfg, a)
    tw = cfg["server"]["trained_weights"]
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
    C.write_json(a.out, {"starts": n, "plumbing_ids": ten, "weights_sha256": tw["sha256"], "trained_turn_limits_deg": limits, "turn_margin_deg": P.TURN_OVER_DEG})
    return (f"inputs ok: {n} starts, {ten} ids of the plumbing check; weights {tw['sha256']}; "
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
    p = sub.add_parser("lists")
    for k in ("config", "inputs"):
        p.add_argument(f"--{k}", type=Path, required=True)
    p.add_argument("--run-name", required=True)
    p = sub.add_parser("freeze")
    for k in ("config", "inputs", "starts"):
        p.add_argument(f"--{k}", type=Path, required=True)
    p = sub.add_parser("frozen")
    p.add_argument("--starts", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd != "frozen":
        a.config = a.config.resolve()
    print({"pack": cmd_pack, "lists": cmd_lists, "freeze": cmd_freeze, "frozen": cmd_frozen, "inputs": cmd_inputs}[a.cmd](a))
    return 0


if __name__ == "__main__":
    sys.exit(main())
