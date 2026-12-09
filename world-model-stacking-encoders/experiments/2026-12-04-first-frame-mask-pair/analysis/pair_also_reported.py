"""Descriptive lines for experiments/2026-12-04-first-frame-mask-pair (PLAN "Also reported, descriptive only"): no label,
no case, no bar, no decision. The labels and the case come from pair_reading.py only.

Usage (Mac): /opt/homebrew/bin/python3.11 -I analysis/pair_also_reported.py \\
    --clean NAME=DIR ... --lp NAME=DIR ...            first-frame-mask checkpoints (the DIRs given to pair_reading.py)
    [--joint-clean NAME=DIR ...] [--joint-lp NAME=DIR ...]   stage 2 joint-mask checkpoints (run prefix pairings-)
    [--train-log LABEL=FILE ...]                       saved training pod logs
Each DIR holds one checkpoint's records (*.jsonl; *.errors.jsonl skipped). A key (suite, episode_id, eval_seed) recorded
twice stops the run; so does a record whose config, training seed or checkpoint folder is not the one the NAME and the
mask imply (afm-<cfg>-s0 for the first-frame mask, pairings-<cfg>-s0 for the joint mask).

Prints, per checkpoint and benchmark: record count, the rate of every pass present, their mean, the SD over the passes
(population and sample; the spread of passes of one trained model, not training-seed noise), the per-suite rates, and for
LIBERO-Plus the rate of each perturbation category. Then, when joint-mask folders are given: the first-frame-mask value
minus the joint-mask value for every NAME on both sides, and d(pair - m) under each mask side by side. Then the loss parts of
the last "[train" line of each training log (one logged step, not an average). Unrounded values are differenced; printed
values are rounded to 3 decimals.
"""
import argparse, collections, glob, json, os, re, statistics, sys

SEEDS = (41, 42, 43)
NAMES = {"pair": "dinov3+c-radiov4", "dinov3": "dinov3", "c-radiov4": "c-radiov4", "none": "none"}
BENCH = {"clean": "libero", "lp": "libero_plus"}
TAG = "[one training seed; training-seed noise not measured on this model; descriptive, no label]"


def load(name, d, kind, prefix):
    cfg = NAMES[name]
    want = f"/{prefix}{cfg.replace('+', '-')}-s0"
    seen, rows = set(), []
    files = [f for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))) if not f.endswith(".errors.jsonl")]
    if not files:
        sys.exit(f"{kind} {name}: no records in {d}")
    for f in files:
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("benchmark") != BENCH[kind] or r.get("timing_only"):
                sys.exit(f"{f}: benchmark {r.get('benchmark')} / timing_only {r.get('timing_only')} in a {kind} folder")
            if r["config"] != cfg or int(r["train_seed"]) != 0 or not r["checkpoint"].rstrip("/").endswith(want):
                sys.exit(f"{f}: config {r['config']} seed {r['train_seed']} checkpoint {r['checkpoint']} in the folder of {name} ({want})")
            k = (r["suite"], int(r["episode_id"]), int(r["eval_seed"]))
            if k in seen:
                sys.exit(f"{f}: key {k} recorded twice")
            seen.add(k)
            rows.append(r)
    return rows


def rate(rows):
    return 100.0 * sum(int(r["success"]) for r in rows) / len(rows)


def by_pass(rows, field=None):
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        out[r[field] if field else "all"][int(r["eval_seed"])].append(r)
    return out


def fmt(per):
    return ", ".join(f"{s} {per[s]:.3f}" for s in sorted(per))


def describe(kind, name, rows, mask):
    allp = by_pass(rows)["all"]
    ys = {s: rate(allp[s]) for s in sorted(allp)}
    sd = (f"SD over passes {statistics.pstdev(ys.values()):.3f} (population), {statistics.stdev(ys.values()):.3f} (sample), not training-seed noise"
          if len(ys) > 1 else "one pass, no SD")
    print(f"{mask} {kind} {name}: records {len(rows)}; pass {fmt(ys)}; mean {statistics.fmean(ys.values()):.3f}; {sd} {TAG}")
    for fld in (("suite",) if kind == "clean" else ("suite", "category")):
        for g, per in sorted(by_pass(rows, fld).items()):
            rs = {s: rate(per[s]) for s in sorted(per)}
            ns = ", ".join(str(len(per[s])) for s in sorted(per))
            print(f"  {mask} {kind} {name} {fld} {g}: pass {fmt(rs)}; mean {statistics.fmean(rs.values()):.3f}; records per pass {ns} {TAG}")
    return ys


def main(argv=None):
    ap = argparse.ArgumentParser()
    for o in ("--clean", "--lp", "--joint-clean", "--joint-lp", "--train-log"):
        ap.add_argument(o, action="append", default=[])
    a = ap.parse_args(argv)
    Y = {}
    for mask, prefix, groups in (("first-frame", "afm-", (("clean", a.clean), ("lp", a.lp))),
                                 ("joint", "pairings-", (("clean", a.joint_clean), ("lp", a.joint_lp)))):
        for kind, items in groups:
            for it in items:
                name, d = it.split("=", 1)
                Y[(mask, kind, name)] = describe(kind, name, load(name, d, kind, prefix), mask)
    for (mask, kind, name), yj in sorted(Y.items()):
        if mask != "joint" or ("first-frame", kind, name) not in Y:
            continue
        yf = Y[("first-frame", kind, name)]
        both = [s for s in sorted(yf) if s in yj]
        print(f"first-frame minus joint, {kind} {name}: per pass {', '.join(f'{s} {yf[s] - yj[s]:.3f}' for s in both)}; "
              f"mean over first-frame passes {statistics.fmean(yf.values()):.3f} minus mean over joint passes {statistics.fmean(yj.values()):.3f} "
              f"({len(yj)} joint pass{'es' if len(yj) != 1 else ''}) = {statistics.fmean(yf.values()) - statistics.fmean(yj.values()):.3f} {TAG}")
    for m in ("dinov3", "c-radiov4"):
        for mask in ("first-frame", "joint"):
            if (mask, "lp", "pair") in Y and (mask, "lp", m) in Y:
                p, q = Y[(mask, "lp", "pair")], Y[(mask, "lp", m)]
                print(f"LIBERO-Plus d(pair - {m}), {mask} mask = {statistics.fmean(p.values()) - statistics.fmean(q.values()):.3f}; "
                      f"per pass {', '.join(f'{s} {p[s] - q[s]:.3f}' for s in sorted(p) if s in q)} {TAG}")
    for it in a.train_log:
        label, f = it.split("=", 1)
        last = None
        for line in open(f, encoding="utf-8", errors="replace"):
            mm = re.match(r"\[train +\d+s\] (\{.*\})\s*$", line)
            if mm:
                last = json.loads(mm.group(1))
        if last is None:
            sys.exit(f"{f}: no [train line")
        parts = ", ".join(f"{k} {v}" for k, v in last.items() if k == "step" or k.startswith("loss"))
        print(f"training log {label}, last [train line: {parts} (one logged step, not an average) {TAG}")


if __name__ == "__main__":
    main()
