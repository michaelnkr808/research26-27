"""The PLAN's "Also reported, descriptive only" of experiments/2026-12-10-sixteen-layer-runs: per suite and per LIBERO-Plus
category beside 8 layers, dinov3 above or below none, and the training losses. No bar, no zone, no case, no decision: those
come from depth_reading.py only. Written before any 16-layer outcome was read.

Usage (Mac: /opt/homebrew/bin/python3.11 -I analysis/also_reported.py STAGE ...), CELL as in depth_reading.py:
  eight     --clean8 CELL=DIR (four), --lp8 CELL=DIR (four): the 8-layer tables alone (*.log or *.jsonl)
  outcomes  --report JSON: analysis/clean-report.json, or the --json-out of depth_reading.py's full stage. It names the
            16-layer cells that may be opened: --clean CELL=DIR for each, --lp CELL=DIR for each when it holds LIBERO-Plus.
            --clean8 and --lp8 as above; --clean8-j none-j=DIR --clean8-j dinov3-j=DIR when the clean reading used the
            8-layer J passes 42 and 43; --errors-read LOG as there
  training  --train8 CELL=LOG (four), --pins16 PINS.json, --train16 CELL=DIR (the runs that have ended; DIR holds every pod log
            of the run). Training clips only, no test outcome: it may run at any time
Both outcome stages take --json-out FILE.

Readings the PLAN does not spell out, pinned here:
 D1  Nothing is opened that depth_reading.py has not read: a cell the report calls not available stays closed, LIBERO-Plus
     needs a report of the full stage, and every pass must have the successes and rollouts the report has (totals only: the report holds
     no hash of the records).
 D2  The 8-layer passes must have the successes written in depth_reading.py; the joint-mask passes 42 and 43, which are not
     written there, must give the report's own 8-layer G and U in every pass. Categories are the committed episode list's.
 D3  A group's rate is successes / evaluated of that group in one pass; missing rollouts are printed. The mean is over the
     passes that both depths have, so clean LIBERO under the joint mask compares pass 41 alone unless --clean8-j is given; the
     three-pass 16-layer mean is then printed beside it.
 D4  No H, G, F or U per suite or category: the PLAN does not ask for them and eleven more differences would invite a pick.
 D5  "Final training loss" is printed twice. The one to quote is the mean over the ten steps 20,700, 20,800, ... 21,600, the
     last ones that every 8-layer log holds (they print every hundredth step); the other is the last step, 21,695, which
     is one batch. For one configuration both depths see the same clips, noise and noise levels at a step: the plan of
     clips and a generator seeded by (seed, step) give them for the whole batch of 128 before it is split into
     micro-batches of 8 or 4 (draw_step in src/pretrained_train.py and make_plan in src/proxy_wam.py, compared and the same
     in the commits of all eight runs). In the logs the DINOv3 loss of step 0, where that output is still zero and only clips and noise
     matter, is equal at both depths; steps 1 and 2 are equal to the five printed decimals.
 D6  Wall time runs from the first date line of a run's first pod log to the last date line of its last one, waits between pods
     included. Two logs in DIR that start at the same time are snapshots of one pod: the finished one is read, else the longest; a file
     without a date line (the init container's) is skipped and named.
"""
import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import depth_reading as R

STEPS = tuple(range(20700, 21601, 100))
LAST = 21695
PARTS = ("loss/action", "loss/vae", "loss/dinov3")
DATE = re.compile(r"^[A-Z][a-z]{2} [A-Z][a-z]{2} [ \d]\d \d\d:\d\d:\d\d UTC \d{4}$")
NAME = {"clean": "clean LIBERO", "lp": "LIBERO-Plus"}


def groups(bench):
    """{("suite" | "category", name): set of (suite, id)}"""
    out = {}
    for s, i in R.expected_keys(bench):
        out.setdefault(("suite", s), set()).add((s, i))
    if bench == "lp":
        for e in json.loads(R.SUBSET.read_text())["episodes"]:
            out.setdefault(("category", e["category"]), set()).add((e["suite"], int(e["id"])))
    return dict(sorted(out.items(), key=lambda x: (x[0][0] != "suite", x[0][1])))


def eight(bench, items, extra=(), errors_read=(), read=None):
    """{cell: {pass: {key: success}}} of the 8-layer checkpoints. extra: the joint-mask clean passes 42 and 43, held against
    read, the report's 8-layer statistic."""
    table = R.CLEAN8 if bench == "clean" else R.LP8
    out = {}
    for c, folder in R.folders(items, "clean8" if bench == "clean" else "lp8").items():
        got = out[c] = {}
        t = R.tally(c, folder, bench, 8, R.SEEDS[:len(table[c])], R.PINS8[c], fields=False, logs=False, keep=got)
        if tuple(p.get("successes") for p in t["passes"].values()) != table[c] or any(
                p["missing"] for p in t["passes"].values()):
            R.stop(f"the 8-layer {bench} records of {c} differ from the successes in depth_reading.py")
    for c, folder in extra:
        got = {}
        t = R.tally(c, folder, bench, 8, (42, 43), R.PINS8[c], errors_read, fields=False, keep=got)
        if not t["available"]:
            R.stop(f"--clean8-j {c}: passes 42 and 43 are not complete, but the clean reading used them")
        out[c].update(got)
    if extra and R.plain(R.statistic({c: {k: pass_rate(v, bench) for k, v in p.items()} for c, p in out.items()})) != read:
        R.stop("--clean8-j: the records are not the ones the clean reading was made from")
    return out


def sixteen(bench, items, report, errors_read):
    cells = report[bench]["cells"]
    open_ = [c for c in R.CELLS if cells[c]["available"]]
    out = {}
    for c, folder in R.folders(items, bench, open_).items():
        got = {}
        t = R.tally(c, folder, bench, 16, R.SEEDS, report["pins16"][c], errors_read, keep=got)
        now = {str(k): (p.get("successes"), p["evaluated"]) for k, p in t["passes"].items()}
        if now != {k: (p["successes"], p["evaluated"]) for k, p in cells[c]["passes"].items()}:
            R.stop(f"{bench} {c}: the records are not the ones the report was made from")
        out[c] = got
    return out, [c for c in R.CELLS if c not in open_]


def rate(res, keys):
    got = [v for k, v in res.items() if k in keys]
    return {"successes": sum(got), "evaluated": len(got), "missing": len(keys) - len(got),
            "rate": R.Fr(100 * sum(got), len(got)) if got else None}


def by_pass(cell, keys):
    return {k: rate(res, keys) for k, res in sorted(cell.items())}


def show(passes):
    text = " / ".join("none" if p["rate"] is None else R.f3(p["rate"]) for p in passes.values())
    miss = ", ".join(f"pass {k} {p['missing']}" for k, p in passes.items() if p["missing"])
    return f"{text} (pass{'es' if len(passes) > 1 else ''} {', '.join(map(str, passes))}{'; missing ' + miss if miss else ''})"


def whole(cell, bench):
    keys = R.expected_keys(bench)
    return {k: {**rate(res, keys), "rate": pass_rate(res, bench)} for k, res in sorted(cell.items())}


def mean_over(passes, seeds):
    vals = [passes[k]["rate"] for k in seeds]
    return None if None in vals else sum(vals) / len(vals)


def table(rep, bench, s16, s8):
    data = rep.data.setdefault(bench, {})
    for (kind, name), keys in {("all", "episodes"): R.expected_keys(bench), **groups(bench)}.items():
        split = lambda cell: whole(cell, bench) if kind == "all" else by_pass(cell, keys)
        rep.say(f"{NAME[bench]}, {kind} {name}, {len(keys)} episodes per pass {R.TAG}")
        for c in R.CELLS:
            row = data.setdefault(kind, {}).setdefault(name, {}).setdefault(c, {})
            old = row["8"] = split(s8[c])
            line = f"  {c}: 8 layers {show(old)}"
            if c in s16:
                new = row["16"] = split(s16[c])
                both = [k for k in new if k in old]
                a, b = mean_over(new, both), mean_over(old, both)
                row.update(passes_in_mean=both, mean_16=a, mean_8=b)
                line += f"; 16 layers {show(new)}"
                if None not in (a, b):
                    line += f"; mean over passes {', '.join(map(str, both))}: {R.f3(b)} at 8, {R.f3(a)} at 16"
                every = row["mean_16_all_passes"] = mean_over(new, list(new))
                if len(both) < len(new) and every is not None:
                    line += f"; 16 layers over its {len(new)} passes {R.f3(every)}"
            rep.say(line)


def above(rep, bench, depth, cells):
    everything = R.expected_keys(bench)
    for mask, n, d in (("joint", "none-j", "dinov3-j"), ("first-frame", "none-f", "dinov3-f")):
        if n not in cells or d not in cells:
            continue
        a, b = (by_pass(cells[c], everything) for c in (n, d))
        diff = {k: pass_rate(cells[d][k], bench) - pass_rate(cells[n][k], bench) for k in a if k in b}
        word = {k: "above" if v > 0 else "below" if v < 0 else "equal to" for k, v in diff.items()}
        rep.data.setdefault("dinov3_against_none", {}).setdefault(bench, {}).setdefault(str(depth), {})[mask] = diff
        rep.say(f"{NAME[bench]}, {depth} layers, {mask} mask: dinov3 is " + ", ".join(
            f"{word[k]} none in pass {k} ({R.f3(v)})" for k, v in diff.items()) + f" {R.TAG}")


def pass_rate(res, bench):
    """As depth_reading.py R2: LIBERO-Plus successes / evaluated, clean the mean of the four suites."""
    if bench == "lp":
        return R.Fr(100 * sum(res.values()), len(res))
    return sum(rate(res, keys)["rate"] for keys in groups(bench).values()) / 4


def outcomes(rep, a):
    report = json.loads(Path(a.report).read_text()) if a.stage == "outcomes" else {}
    if report.get("description_only"):
        R.stop("--report is a description-only clean reading; give the first clean report or the full stage's")
    if a.stage == "outcomes" and "clean" not in report:
        R.stop("--report holds no 16-layer clean reading: nothing may be opened yet")
    if a.lp and "lp" not in report:
        R.stop("--lp, but the report has no LIBERO-Plus reading: run the full stage of depth_reading.py first")
    used = a.stage == "outcomes" and report["clean"]["fallback"] is None and "s8" in report["clean"]
    if used != bool(a.clean8_j):
        R.stop("--clean8-j goes with a clean reading that used the 8-layer J passes 42 and 43, and only with it")
    extra = R.folders(a.clean8_j, "clean8-j", ("none-j", "dinov3-j")).items() if used else ()
    errors_read = {Path(x).resolve() for x in a.errors_read}
    for bench, items8, items in (("clean", a.clean8, a.clean), ("lp", a.lp8, a.lp)):
        if a.stage == "outcomes" and bench not in report:
            if items8:
                R.stop("--lp8 without a LIBERO-Plus reading in the report: use stage eight")
            rep.say("LIBERO-Plus: not in the report, not opened")
            continue
        s16, closed = sixteen(bench, items, report, errors_read) if a.stage == "outcomes" else ({}, [])
        s8 = (eight(bench, items8, extra, errors_read, report["clean"]["s8"]) if bench == "clean" and extra else
              eight(bench, items8))
        for c in closed:
            rep.say(f"{NAME[bench]}, 16 layers, {c}: not available, not opened")
        table(rep, bench, s16, s8)
        above(rep, bench, 8, s8)
        above(rep, bench, 16, s16)


def read_training(paths, pin, what):
    """One run's pod logs in the order they started: losses by step, cards, micro-batches, wall time."""
    pods, skipped = {}, []
    for p in paths:
        text = p.read_text(encoding="utf-8", errors="replace").split("\n")
        dates = [datetime.strptime(x, "%a %b %d %H:%M:%S UTC %Y") for x in text if DATE.match(x)]
        if not dates:
            skipped.append(p.name)
        else:
            size = (any(x.startswith("=== exit ") for x in text), len(text))
            if dates[0] not in pods or size > pods[dates[0]][4]:
                pods[dates[0]] = (dates[0], dates[-1], text, p, size)
    if not pods:
        R.stop(f"{what}: no pod log among {skipped}")
    pods = [pods[k] for k in sorted(pods)]
    text = pods[-1][2]
    if {x.split()[2] for x in text if x.startswith("=== MODEL ")} != {pin} or "=== exit 0" not in text:
        R.stop(f"{pods[-1][3]}: not the log of the finished {what} run (model {pin})")
    steps, cards = {}, []
    for _, _, text, *_ in pods:
        cards += [x[5:].split(" -> ")[0] for x in text if x.startswith("CARD ")]
        for x in text:
            m = re.match(r'(?:\[train +\d+s\] )?(\{"step": .*\})\s*$', x)
            if m:
                r = json.loads(m[1])
                steps[r["step"]] = r
    lost = [s for s in (*STEPS, LAST) if s not in steps]
    if lost:
        R.stop(f"{what}: no loss line for steps {lost}")
    parts = [k for k in PARTS if k in steps[LAST]]
    return {"last_step": {k: steps[LAST][k] for k in parts},
            "mean_of_ten": {k: sum(steps[s][k] for s in STEPS) / len(STEPS) for k in parts},
            "cards": cards, "pods": len(pods), "skipped": skipped, "micro_batch": sorted({r["micro_batch"] for r in steps.values()}),
            "wall_h": (pods[-1][1] - pods[0][0]).total_seconds() / 3600}


def training(rep, a):
    pins = R.read_pins(a.pins16, [x.split("=", 1)[0] for x in a.train16])
    if not set(pins) <= set(R.CELLS) or len(pins) != len(a.train16):
        R.stop("--train16 takes each cell at most once")
    runs = {8: {c: read_training([Path(f)], R.PINS8[c], f"8-layer {c}") for c, f in R.folders(a.train8, "train8").items()},
            16: {}}
    for c, d in (x.split("=", 1) for x in a.train16):
        files = sorted(Path(d).glob("*.log"))
        if not files:
            R.stop(f"--train16 {c}: no *.log in {d}")
        runs[16][c] = read_training(files, pins[c], f"16-layer {c}")
    rep.data["training"] = runs
    for c in R.CELLS:
        for depth in (8, 16):
            t = runs[depth].get(c)
            if t is None:
                rep.say(f"training, {depth} layers, {c}: not given")
                continue
            f = lambda d: ", ".join(f"{k[5:]} {v:.5f}" for k, v in d.items())
            rep.say(f"training, {depth} layers, {c}: mean over steps {STEPS[0]} to {STEPS[-1]} (every hundredth) "
                    f"{f(t['mean_of_ten'])}; last step {LAST} {f(t['last_step'])}; {t['pods']} pod(s) on "
                    f"{', '.join(f'{n} x {k}' for k, n in Counter(t['cards']).items())}; micro-batch "
                    f"{', '.join(map(str, t['micro_batch']))}; {t['wall_h']:.2f} h wall time"
                    + (f"; not a pod log, skipped: {', '.join(t['skipped'])}" if t["skipped"] else "") + f" {R.TAG}")
    rep.say("Training clips only, no test outcome. Vae is the loss on the VAE channels, dinov3 on the DINOv3 channels.")


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("stage", choices=("eight", "outcomes", "training"))
    for name in ("clean", "lp", "clean8", "clean8-j", "lp8", "train8", "train16"):
        ap.add_argument(f"--{name}", action="append", default=[], metavar="CELL=PATH")
    ap.add_argument("--errors-read", action="append", default=[], metavar="LOG")
    ap.add_argument("--report")
    ap.add_argument("--pins16")
    ap.add_argument("--json-out")
    a = ap.parse_args(argv)
    allowed = {"eight": {"clean8", "lp8"}, "outcomes": {"clean", "lp", "clean8", "clean8_j", "lp8", "errors_read", "report"},
               "training": {"train8", "train16", "pins16"}}[a.stage]
    for name, value in vars(a).items():
        if value and name not in allowed | {"stage", "json_out"}:
            R.stop(f"--{name.replace('_', '-')} is not read in stage {a.stage}")
    if a.stage == "outcomes" and not a.report:
        R.stop("stage outcomes needs --report")
    if a.json_out and Path(a.json_out).resolve() == R.CLEAN_REPORT.resolve():
        R.stop("--json-out must not name the first clean report")
    rep = R.Report()
    rep.say("DESCRIPTIVE ONLY: no bar and no decision; the zones and the case are depth_reading.py's")
    (training if a.stage == "training" else outcomes)(rep, a)
    rep.out(a.json_out)
    return rep.data


if __name__ == "__main__":
    main()
