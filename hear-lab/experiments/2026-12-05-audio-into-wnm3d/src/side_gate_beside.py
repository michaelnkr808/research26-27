#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import stopa_common as C
import targeted_read as T
import train_m0 as M

IN_VIEW_DEG, BEHIND_DEG, LABEL_STEPS = 43.0, 90.0, 32


def past(azimuths: list) -> list:
    seen, out = False, []
    for a in azimuths:
        seen = seen or abs(a) <= IN_VIEW_DEG
        out.append(seen and abs(a) > BEHIND_DEG)
    return out


def not_past(steps: list, windows: list) -> list:
    by = defaultdict(dict)
    for w in windows:
        by[w["episode_id"]][int(w["k"])] = float(w["azimuth_deg"])
    flags = {}
    for e in {s["episode"] for s in steps}:
        if sorted(by[e]) != list(range(len(by[e]))) or not by[e]:
            raise SystemExit(f"{e}: windows missing")
        flags[e] = past([by[e][k] for k in sorted(by[e])])
    return [s for s in steps if not any(flags[s["episode"]][s["step"]:s["step"] + LABEL_STEPS + 1])]


def read(losses: list, listed: list, boot: dict) -> dict:
    want = {(s["episode"], int(s["step"])) for s in listed}
    rows = [r for r in losses if (str(r["episode"]), int(r["step"])) in want]
    paired = M.pair_rows(rows, ("intact", "swapped"))
    got = {(k[0], int(d["intact"]["step"])) for k, d in paired.items()}
    if got != want or len(paired) != len(want):
        raise SystemExit(f"{len(want - got)} listed steps have no losses")
    _, scenes, diff = M.differences(paired, "swapped")
    return {"what": "beside the gate, no bar, no decision rests on it: intact minus ears exchanged, action loss, only the steps whose label does not reach past the source",
            "intact_minus_swapped": T.interval(diff, scenes, boot)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="do", required=True)
    for name, keys in (("list", ("steps", "windows", "out")), ("read", ("losses", "listed", "config", "out"))):
        p = sub.add_parser(name)
        for k in keys:
            p.add_argument(f"--{k}", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; not overwritten")
    if a.do == "list":
        steps = M.load_rows(a.steps)
        kept = not_past(steps, M.load_rows(a.windows))
        a.out.write_text("".join(json.dumps(s) + "\n" for s in kept), encoding="utf-8")
        print(json.dumps({"steps": len(steps), "kept": len(kept), "scenes": len({s["scene"] for s in kept}), "beside": sum(s["part"] == "beside" for s in kept), "sha256": C.sha256_file(a.out)}))
        return 0
    cfg = C.load_config(a.config)
    if C.sha256_file(a.listed) != cfg["beside_the_gate"]["steps_sha256"]:
        raise SystemExit(f"{a.listed} is not the list fixed in {a.config}")
    out = read(M.load_rows(a.losses), M.load_rows(a.listed), T.boot_of(cfg))
    C.write_json(a.out, out)
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
