"""Reading for experiments/2026-12-04-first-frame-mask-pair (PLAN "Statistic" and "Reading rule"), from records files.

Usage (Mac: /opt/homebrew/bin/python3.11 -I pair_reading.py ...):
  pair_reading.py --bench libero_plus|libero --ckpt pair=DIR --ckpt dinov3=DIR --ckpt c-radiov4=DIR [--ckpt none=DIR]
Each DIR holds the checkpoint's records (*.jsonl, one JSON object per rollout, as rollout.py writes them and the pods print
between "=== FILE" and "=== END"). Every pass k in 41, 42, 43 is read from all files together.

Per checkpoint and pass: evaluated = unique keys (suite, episode_id) with a record of that eval_seed; rate = successes /
evaluated (stage 2 PLAN line 118); missing = expected - evaluated (10,030 LIBERO-Plus, 2,000 clean); "not available" when
missing >= 101 (LIBERO-Plus) or >= 21 (clean) in any pass (the pair PLAN "Evaluation", from the mask PLAN line 55 and the
2026-12-03 amendment). A key recorded twice must carry the same outcome, otherwise the script stops. Mean over the three
passes = the PLAN's Y(c) (LIBERO-Plus) or S(c) (clean).
Comparisons: d(pair - dinov3), d(pair - c-radiov4), each mean minus mean, and per pass; d(dinov3 - none) when none is given.
Labels (PLAN "Reading rule"): the paper's sign is negative for the two pair comparisons and positive for dinov3 - none; a
difference with the paper's sign is "same direction as the paper", with the other sign "opposite direction", exactly 0
"no difference"; "passes disagree" is added when the three per-pass labels are not all the label of the mean difference.
No rounding before a comparison; printed values are rounded to 3 decimals.
"""
import argparse, collections, glob, json, os, sys

EXPECT = {"libero_plus": 10030, "libero": 2000}
NA_AT = {"libero_plus": 101, "libero": 21}
SEEDS = (41, 42, 43)
PAPER_SIGN = {("pair", "dinov3"): -1, ("pair", "c-radiov4"): -1, ("dinov3", "none"): +1}


def load(d, bench):
    out = {k: {} for k in SEEDS}
    files = sorted(glob.glob(os.path.join(d, "*.jsonl")))
    files = [f for f in files if not f.endswith(".errors.jsonl")]
    if not files:
        sys.exit(f"no records in {d}")
    meta = set()
    for f in files:
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("benchmark") != bench or r.get("timing_only"):
                continue
            meta.add((r["config"], r["train_seed"], r["checkpoint"]))
            k = (r["suite"], int(r["episode_id"]))
            s = int(r["eval_seed"])
            if s not in out:
                sys.exit(f"{f}: eval_seed {s} is not one of {SEEDS}")
            if k in out[s] and out[s][k] != int(r["success"]):
                sys.exit(f"{d}: key {k} seed {s} recorded twice with different outcomes")
            out[s][k] = int(r["success"])
    return out, meta


def label(diff, sign):
    if diff == 0:
        return "no difference"
    return "same direction as the paper" if (diff > 0) == (sign > 0) else "opposite direction"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=sorted(EXPECT))
    ap.add_argument("--ckpt", action="append", required=True, help="name=DIR; names pair, dinov3, c-radiov4, none")
    a = ap.parse_args(argv)
    ck = dict(x.split("=", 1) for x in a.ckpt)
    rep = {"bench": a.bench, "checkpoints": {}, "comparisons": {}}
    rates = {}
    for name, d in ck.items():
        recs, meta = load(d, a.bench)
        per = {}
        for s in SEEDS:
            n = len(recs[s]); w = sum(recs[s].values())
            per[s] = {"evaluated": n, "successes": w, "missing": EXPECT[a.bench] - n, "rate": 100.0 * w / n if n else None}
        avail = all(p["evaluated"] and p["missing"] < NA_AT[a.bench] for p in per.values())
        mean = sum(p["rate"] for p in per.values()) / 3 if avail else None
        rates[name] = (mean, {s: per[s]["rate"] for s in SEEDS}) if avail else None
        rep["checkpoints"][name] = {"dir": d, "meta": sorted(map(list, meta)), "passes": per, "available": avail, "mean": mean}
    for (x, y), sign in PAPER_SIGN.items():
        if x not in ck or y not in ck:
            continue
        key = f"d({x} - {y})"
        if rates.get(x) is None or rates.get(y) is None:
            rep["comparisons"][key] = {"label": None, "note": "not available"}
            continue
        d = rates[x][0] - rates[y][0]
        dk = {s: rates[x][1][s] - rates[y][1][s] for s in SEEDS}
        lab = label(d, sign)
        disagree = any(label(v, sign) != lab for v in dk.values())
        rep["comparisons"][key] = {"d": d, "per_pass": dk, "label": lab + (", passes disagree" if disagree else ""),
                                   "pass_labels": {s: label(v, sign) for s, v in dk.items()}}
    r3 = lambda v: round(v, 3) if isinstance(v, float) else v
    def rnd(o):
        if isinstance(o, dict):
            return {str(k): rnd(v) for k, v in o.items()}
        if isinstance(o, list):
            return [rnd(v) for v in o]
        return r3(o)
    print(json.dumps(rnd(rep), indent=1))
    return rep


if __name__ == "__main__":
    main()
