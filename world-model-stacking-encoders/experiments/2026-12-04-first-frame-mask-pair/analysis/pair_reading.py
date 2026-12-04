"""Reading of experiments/2026-12-04-first-frame-mask-pair (PLAN "Evaluation", "Statistic", "Reading rule", "What each
outcome leads to"), from the records files of the four first-frame-mask checkpoints, clean LIBERO and LIBERO-Plus in one run.

Usage (Mac: /opt/homebrew/bin/python3.11 -I analysis/pair_reading.py ...):
  pair_reading.py --clean pair=DIR --clean dinov3=DIR --clean c-radiov4=DIR --clean none=DIR \
                  --lp pair=DIR --lp dinov3=DIR --lp c-radiov4=DIR --lp none=DIR [--g1-no-fault] [--run-prefix afm-]
Each DIR holds one checkpoint's records (*.jsonl as rollout.py writes them; the bodies the pods print between "=== FILE"
and "=== END"; *.errors.jsonl is skipped). Every pass k in 41, 42, 43 is read from all files of the DIR together.
--self-check: the same code on stage 2's joint-mask records (run prefix pairings-), LIBERO-Plus only; it prints the
statistic and labels and, because clean LIBERO is not given, no case.

Checks per DIR (stop on failure): every record has the configuration that belongs to the name (pair = dinov3+c-radiov4),
training seed 0, one checkpoint path ending in /<run-prefix><cfgk>-s0, an eval_seed in 41, 42, 43, and an episode key
(suite, episode_id) inside the expected set: for LIBERO-Plus the 10,030 episodes of the committed episode list
(../../2026-10-27-proxy-calibration/results/full-benchmark/full-subset.json, sha256 checked), for clean LIBERO the 2,000 keys
in analysis/clean-keys.json (the keys every stage 2 clean pass and the mask experiment's seed 41 passes evaluated, checked
equal across 8 passes when written). A key recorded twice must carry the same outcome. The model pin is not in the records;
it is checked in the pod logs (=== MODEL) when the records are saved (RUN.md).

Coverage (PLAN "Evaluation"): per pass, evaluated = expected keys with a record; missing = expected - evaluated; a checkpoint
is "not available" on a benchmark when any pass misses 21 or more of 2,000 (clean) or 101 or more of 10,030 (LIBERO-Plus).
A missing key is left out of the denominator and counted. Rate of a pass = successes / evaluated.
Statistic: B_k, S (clean) and Y_k, Y (LIBERO-Plus) per checkpoint; d(P - m) = Y(P) - Y(m) and per pass for m = dinov3,
c-radiov4; d(dinov3 - none) on LIBERO-Plus; clean context S(P) - S(m), per pass, and S(P) - S(none), with no label.
Labels (LIBERO-Plus only; the paper has no clean pair numbers): paper sign negative for d(P - m), positive for
d(dinov3 - none); same sign = "same direction as the paper", other sign = "opposite direction", 0 = "no difference";
"passes disagree" when a per-pass label differs from the label of the mean difference.
Gates before any case: the validity gate (S(none) >= 90.0, else the mark "baseline changed by the mask" and no case); every
checkpoint available on both benchmarks (else the comparisons that need the missing one get no label, and no case); clean
gate G1 (B_41(pair) >= 36; below it, stage 1's fail-branch diagnosis comes first and no case is printed unless
--g1-no-fault records that the diagnosis found no fault, in which case the low clean score is a result and the reading goes
on with it reported). Then exactly one case, in the PLAN's order, stated with the DINOv3-against-no-encoder label.
Every number line carries the tag below. No rounding before a comparison; printed values are rounded to 3 decimals.
"""
import argparse, glob, hashlib, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUBSET = HERE.parents[1] / "2026-10-27-proxy-calibration/results/full-benchmark/full-subset.json"
SUBSET_SHA = "9f4baa42a971bdfad148e19629c08ce74443aa4f2fe0b1512b512ec4649177b2"
CLEAN_KEYS = HERE / "clean-keys.json"
CLEAN_KEYS_SHA = "897f2430fac82041410f7ec600efac5b8e0ea1d7a785032699c66947dda200b4"
SEEDS = (41, 42, 43)
NAMES = {"pair": "dinov3+c-radiov4", "dinov3": "dinov3", "c-radiov4": "c-radiov4", "none": "none"}
NA_AT = {"clean": 21, "lp": 101}
BENCH = {"clean": "libero", "lp": "libero_plus"}
TAG = "[one training seed; training-seed noise not measured on this model]"
PAPER_SIGN = {("pair", "dinov3"): -1, ("pair", "c-radiov4"): -1, ("dinov3", "none"): +1}
G1, VALID = 36.0, 90.0


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def expected_keys(kind):
    if kind == "lp":
        if sha(SUBSET) != SUBSET_SHA:
            sys.exit(f"{SUBSET}: sha256 differs from the committed episode list")
        return {(e["suite"], int(e["id"])) for e in json.loads(SUBSET.read_text())["episodes"]}
    if sha(CLEAN_KEYS) != CLEAN_KEYS_SHA:
        sys.exit(f"{CLEAN_KEYS}: sha256 differs from the committed key list")
    return {(s, int(i)) for s, i in json.loads(CLEAN_KEYS.read_text())}


def load(name, d, kind, expect, prefix):
    cfg = NAMES[name]
    want_ckpt = f"/{prefix}{cfg.replace('+', '-')}-s0"
    recs = {s: {} for s in SEEDS}
    files = [f for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))) if not f.endswith(".errors.jsonl")]
    if not files:
        sys.exit(f"{kind} {name}: no records in {d}")
    ckpts = set()
    for f in files:
        for n, line in enumerate(open(f, encoding="utf-8"), 1):
            if not line.strip():
                continue
            r = json.loads(line)
            where = f"{f}:{n}"
            if r.get("benchmark") != BENCH[kind] or r.get("timing_only"):
                sys.exit(f"{where}: benchmark {r.get('benchmark')} / timing_only {r.get('timing_only')} in a {kind} folder")
            if r["config"] != cfg or int(r["train_seed"]) != 0:
                sys.exit(f"{where}: config {r['config']} seed {r['train_seed']} in the folder of {name} ({cfg}, seed 0)")
            ckpts.add(r["checkpoint"].rstrip("/"))
            s, k = int(r["eval_seed"]), (r["suite"], int(r["episode_id"]))
            if s not in recs:
                sys.exit(f"{where}: eval_seed {s} is not one of {SEEDS}")
            if k not in expect:
                sys.exit(f"{where}: episode key {k} is not in the expected {kind} set")
            if k in recs[s] and recs[s][k] != int(r["success"]):
                sys.exit(f"{where}: key {k} seed {s} recorded twice with different outcomes")
            recs[s][k] = int(r["success"])
    if len(ckpts) != 1 or not next(iter(ckpts)).endswith(want_ckpt):
        sys.exit(f"{kind} {name}: checkpoints {sorted(ckpts)}, expected one ending in {want_ckpt}")
    per = {}
    for s in SEEDS:
        n, w = len(recs[s]), sum(recs[s].values())
        per[s] = {"evaluated": n, "successes": w, "missing": len(expect) - n, "rate": 100.0 * w / n if n else None}
    avail = all(p["missing"] < NA_AT[kind] for p in per.values())
    mean = sum(p["rate"] for p in per.values()) / 3 if avail else None
    return {"checkpoint": next(iter(ckpts)), "passes": per, "available": avail, "mean": mean}


def label(v, sign):
    return "no difference" if v == 0 else ("same direction as the paper" if (v > 0) == (sign > 0) else "opposite direction")


def f3(v):
    return "n/a" if v is None else f"{v:.3f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", action="append", default=[], help="NAME=DIR, NAME in pair, dinov3, c-radiov4, none")
    ap.add_argument("--lp", action="append", default=[], help="NAME=DIR")
    ap.add_argument("--g1-no-fault", action="store_true", help="the pair's G1 fail-branch diagnosis found no fault")
    ap.add_argument("--run-prefix", default="afm-")
    ap.add_argument("--self-check", action="store_true", help="stage 2 joint-mask records, LIBERO-Plus only, no case")
    ap.add_argument("--json", help="also write the full report here")
    a = ap.parse_args(argv)
    dirs = {"clean": dict(x.split("=", 1) for x in a.clean), "lp": dict(x.split("=", 1) for x in a.lp)}
    for kind, dd in dirs.items():
        bad = set(dd) - set(NAMES)
        if bad:
            sys.exit(f"unknown names {bad}")
    rep = {"tag": TAG, "clean": {}, "lp": {}, "comparisons": {}, "clean_context": {}, "case": None, "notes": []}
    out = []
    say = out.append
    for kind in ("clean", "lp"):
        if not dirs[kind]:
            continue
        exp = expected_keys(kind)
        for name, d in dirs[kind].items():
            rep[kind][name] = r = load(name, d, kind, exp, a.run_prefix)
            p = r["passes"]
            say(f"{kind} {name}: " + ", ".join(f"pass {s} {f3(p[s]['rate'])} ({p[s]['successes']}/{p[s]['evaluated']}, "
                                                f"missing {p[s]['missing']})" for s in SEEDS)
                + f"; mean {f3(r['mean'])}" + ("" if r["available"] else " NOT AVAILABLE") + f" {TAG}")
    avail = {n: all(rep[k].get(n, {}).get("available", False) for k in ("clean", "lp")) for n in NAMES}

    # clean context (no label)
    C = rep["clean"]
    if "pair" in C:
        for m in ("dinov3", "c-radiov4", "none"):
            if m in C and C["pair"]["available"] and C[m]["available"]:
                v = C["pair"]["mean"] - C[m]["mean"]
                pk = {s: C["pair"]["passes"][s]["rate"] - C[m]["passes"][s]["rate"] for s in SEEDS}
                rep["clean_context"][f"S(pair) - S({m})"] = {"d": v, "per_pass": pk}
                say(f"clean context, no label: S(pair) - S({m}) = {f3(v)}; per pass "
                    + ", ".join(f"{s} {f3(pk[s])}" for s in SEEDS) + f" {TAG}")

    # LIBERO-Plus comparisons with labels
    L = rep["lp"]
    for (x, y), sign in PAPER_SIGN.items():
        key = f"d({x} - {y})"
        if x not in L or y not in L:
            continue
        need = (x, y)
        if not all(avail[n] for n in need) and not a.self_check:
            rep["comparisons"][key] = {"label": None, "note": "not available: " + ", ".join(n for n in need if not avail[n])}
            say(f"LIBERO-Plus {key}: no label (a checkpoint it needs is not available on clean LIBERO or LIBERO-Plus)")
            continue
        if not (L[x]["available"] and L[y]["available"]):
            rep["comparisons"][key] = {"label": None, "note": "not available on LIBERO-Plus"}
            say(f"LIBERO-Plus {key}: no label (not available on LIBERO-Plus)")
            continue
        v = L[x]["mean"] - L[y]["mean"]
        pk = {s: L[x]["passes"][s]["rate"] - L[y]["passes"][s]["rate"] for s in SEEDS}
        lab = label(v, sign)
        dis = any(label(w, sign) != lab for w in pk.values())
        rep["comparisons"][key] = {"d": v, "per_pass": pk, "label": lab, "passes_disagree": dis,
                                   "pass_labels": {s: label(w, sign) for s, w in pk.items()}}
        say(f"LIBERO-Plus {key} = {f3(v)}; per pass " + ", ".join(f"{s} {f3(pk[s])}" for s in SEEDS)
            + f": {lab}{', passes disagree' if dis else ''} {TAG}")

    # gates, then exactly one case
    def stop(note):
        rep["notes"].append(note); say("NO CASE: " + note)
    if a.self_check:
        stop("self-check on stage 2's joint-mask records: clean LIBERO not read, so the validity gate and G1 are unread")
    elif set(dirs["clean"]) != set(NAMES) or set(dirs["lp"]) != set(NAMES):
        stop("all four checkpoints are needed on both benchmarks")
    else:
        valid = C["none"]["available"] and C["none"]["mean"] >= VALID
        if C["none"]["available"] and not valid:
            stop(f"validity gate: S(none) = {f3(C['none']['mean'])} is below 90.0; every number above carries the mark "
                 f"'baseline changed by the mask' {TAG}")
        elif not all(avail.values()):
            stop("not available: " + ", ".join(n for n, ok in avail.items() if not ok)
                 + " (clean LIBERO or LIBERO-Plus); the lead takes it to the user")
        else:
            g1 = C["pair"]["passes"][41]["rate"]
            say(f"G1: B_41(pair) = {f3(g1)} against 36 {TAG}")
            if g1 < G1 and not a.g1_no_fault:
                stop("G1: B_41(pair) is below 36; stage 1's fail-branch diagnosis comes first (PLAN 'Evaluation')")
            else:
                if g1 < G1:
                    rep["notes"].append("G1 below 36, the diagnosis found no fault: the low clean score is a result")
                    say("G1 below 36, the diagnosis found no fault: the low clean score is a result, reported beside the case")
                c1, c2 = rep["comparisons"]["d(pair - dinov3)"], rep["comparisons"]["d(pair - c-radiov4)"]
                cal = rep["comparisons"]["d(dinov3 - none)"]
                both = (c1, c2)
                if all(c["label"] == "same direction as the paper" and not c["passes_disagree"] for c in both):
                    case = ("1", "Both comparisons in the same direction as the paper, at one training seed")
                elif all(c["label"] in ("opposite direction", "no difference") and not c["passes_disagree"] for c in both):
                    case = ("2", "The paper's direction does not appear under the mask at one training seed")
                else:
                    case = ("3", "Anything else: reported per comparison with its label and per-pass differences; the user decides")
                above = cal["label"] == "same direction as the paper"
                with_line = ("with DINOv3 alone above the no-encoder model on LIBERO-Plus under the mask" if above else
                             "with DINOv3 alone not above the no-encoder model on LIBERO-Plus under the mask")
                if cal["passes_disagree"]:
                    with_line += " (passes disagree)"
                rep["case"] = {"case": case[0], "line": case[1], "dinov3_vs_none": with_line}
                say(f"CASE {case[0]}: {case[1]}, {with_line}. d(dinov3 - none) = {f3(cal['d'])} {TAG}")
    print("\n".join(out))
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1, default=str))
    return rep


if __name__ == "__main__":
    main()
