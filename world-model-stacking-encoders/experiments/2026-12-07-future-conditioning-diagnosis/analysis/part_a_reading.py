"""Part A reading of experiments/2026-12-07-future-conditioning-diagnosis (PLAN "Statistic", "Reading rule", "What each
outcome leads to", "Also reported"): the t_d sweep on the joint-mask checkpoints, read from the shard pod logs.

Usage (Mac, after every required cell is complete; results/ in the main checkout, gitignored):
  /opt/homebrew/bin/python3.11 -I analysis/part_a_reading.py --results DIR --pins PINS.json [--json-out OUT.json]

Layout under DIR (the experiment session copies each cell's pod logs there; RUN.md "Reading"):
  lp/<cfgk>-td<T>/*.log            the 16 shard pod logs of one LIBERO-Plus Job (passes 41, 42, 43 together)
  clean/<cfgk>-td<T>-e<k>/*.log    the 4 shard pod logs of one clean pass
  LIBERO-Plus at t_d = 10 is NOT read from DIR: it is stage 2's three passes, read in place from
  ../2026-11-15-pretrained-start-pairings/results/lp/<cfgk>-s0/ (in git) by stage 2's own final-attempt selection
  (load_stage2_lp, mirroring that folder's lp_final.py) and checked against the rates the stage 2 LOG records.
  Clean seed 41 at t_d = 10: the existing logs of stage 2 (dinov3, c-radiov4, the pair) and stage 1 (none), copied to
  clean/<cfgk>-td10-e41/; clean seeds 42 and 43 at t_d = 10 are new Jobs of this experiment.
PINS.json: {"none": sha256, "dinov3": sha256, "c-radiov4": sha256, "dinov3+c-radiov4": sha256}, the model.pt pins.

Read the way ../../2026-11-30-action-first-frame-mask/analysis/lp_reading.py reads (asserted, exit 3 with the reason):
every log holds "=== exit 0" and "[errors] no .errors.jsonl"; each records block "=== FILE <name> sha256 <h> bytes <b>
lines <n>" ... "=== END <name>" has the body sha256 and line count it states (an .errors.jsonl block is refused); the
shard indices of a cell's blocks (from "shard<i>of<n>" in the name) are 0..n-1 once each, n = 16 (LIBERO-Plus) or 4
(clean); every "=== MODEL" line of a checkpoint's logs equals its pin, and at least one is present per cell; every record
has the benchmark, config, train seed 0 and eval seed of its cell, one checkpoint path per cell, no timing_only, and a
(suite, episode_id) key in the expected set (LIBERO-Plus: the 10,030 episodes of the committed full-subset.json; clean:
the 2,000 keys of ../../2026-12-04-first-frame-mask-pair/analysis/clean-keys.json; both sha256-checked), once.
t_d (PLAN Hand-off (v), one rate never mixes t_d values): a cell's records all carry "t_d" equal to the cell's t_d, and
its logs print a "RUN CONFIG" line with that t_d; or, for t_d = 10 only, no record carries a t_d (records written before
the switch, which is t_d = K by done check (i)). Any other mix is refused.
Coverage (PLAN "Benchmarks"): missing = expected keys without a record; a checkpoint is "not available" on a benchmark
when any of its passes there misses 21 or more of 2,000 (clean) or 101 or more of 10,030 (LIBERO-Plus).
Rates (percentage points, exact fractions; nothing is rounded before a comparison): LIBERO-Plus Y_k = successes /
evaluated; clean B_k = the mean over the four suites of successes / evaluated in the suite (the four-suite average).
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
SUBSET = EXP / "2026-10-27-proxy-calibration/results/full-benchmark/full-subset.json"
SUBSET_SHA = "9f4baa42a971bdfad148e19629c08ce74443aa4f2fe0b1512b512ec4649177b2"
CLEAN_KEYS = EXP / "2026-12-04-first-frame-mask-pair/analysis/clean-keys.json"
CLEAN_KEYS_SHA = "897f2430fac82041410f7ec600efac5b8e0ea1d7a785032699c66947dda200b4"

K = 10
SEEDS = (41, 42, 43)
NONE, ENCODERS, PAIR = "none", ("dinov3", "c-radiov4"), "dinov3+c-radiov4"
REQUIRED_TD = (1, K)                      # zones and cases (PLAN "Cells" 1 and 2)
DESCRIPTIVE_TD = (5, 8)                   # clean only, no zones (PLAN "Cells" 3)
BENCH = {"lp": "libero_plus", "clean": "libero"}
NSHARDS = {"lp": 16, "clean": 4}
NA_AT = {"clean": 21, "lp": 101}
EXPECTED_N = {"clean": 2000, "lp": 10030}
# held video sigma per t_d: tv[t_d - 1] / 1000 from the ten levels of stage 2 LOG line 1135 (quoted in the PLAN, "What is
# known"); at t_d = 10 nothing is held and the action part reads sigma 0.357 at step 10
HELD_SIGMA = {1: "1.000", 5: "0.882", 8: "0.682", 10: "none held (step 10 reads 0.357)"}

# Reading rule edges (PLAN "Reading rule"), exact
EDGE = Fraction(2)                        # 2.0 points
NO_GAP = Fraction(4)                      # G(e) < 4.0
WIDEN = Fraction(2)                       # D1 >= G + 2.0
VALID = Fraction(90)                      # clean P(none, 1) >= 90.0
BASE_EDGE = Fraction(2)                   # baseline label: N1 <= -2.0 / >= 2.0

NO_GAP_Z, STAYS, CLOSES, CLOSES_BASE, PARTLY = (
    "no gap to read", "stays", "closes at t_d = 1", "closes by the baseline falling", "partly closes")
DISAGREE, WIDENS = "passes disagree", "widens"
GATE_MARK = "baseline changed by t_d = 1"
LOWER, HIGHER, SAME = "lower at t_d = 1", "higher at t_d = 1", "about the same"
NOT_AVAILABLE = "not available"
TAG = "[one training seed per checkpoint; a lead, not a finding]"


class Refused(Exception):
    """A pipeline check failed; nothing is read (exit 3)."""


def cfgk(c):
    return c.replace("+", "-")


# ---------------------------------------------------------------------------
# Pod logs
# ---------------------------------------------------------------------------

BLOCK = re.compile(r"^=== FILE (\S+) sha256 (\w+) bytes (\d+) lines (\d+)\n(.*?)^=== END \1$", re.S | re.M)


def parse_log(text, where="log"):
    """(records blocks [(name, lines)], model pins, run-config t_d values) of one pod log, checked as lp_reading.py
    checks it."""
    if not re.search(r"^=== exit 0", text, re.M):
        raise Refused(f"{where}: no '=== exit 0'")
    if "[errors] no .errors.jsonl" not in text:
        raise Refused(f"{where}: no '[errors] no .errors.jsonl' line")
    blocks = []
    for m in BLOCK.finditer(text):
        name, sha, _, nl, body = m.groups()
        if name.endswith(".errors.jsonl"):
            raise Refused(f"{where}: holds an errors file {name}")
        if hashlib.sha256(body.encode()).hexdigest() != sha:
            raise Refused(f"{where}: {name} body sha256 differs from its FILE line")
        lines = [ln for ln in body.split("\n") if ln.strip()]
        if len(lines) != int(nl):
            raise Refused(f"{where}: {name} has {len(lines)} lines, its FILE line says {nl}")
        blocks.append((name, lines))
    if text.count("=== FILE ") != len(blocks):
        raise Refused(f"{where}: a FILE block that does not parse (body not printed, or no END line)")
    pins = set(re.findall(r"^=== MODEL (\w+)", text, re.M))
    tds = [json.loads(s).get("t_d") for s in re.findall(r"RUN CONFIG (\{.*\})\s*$", text, re.M)]
    return blocks, pins, tds


def load_cell(d, bench, cfg, t_d, pin, expect, seeds):
    """One cell (a benchmark, checkpoint and t_d, and for clean one pass): every log in folder d. Returns {seed: pass}
    with pass = {"succ", "eval", "missing", "suite": {suite: [succ, eval]}, "category": {...}, "checkpoint"}."""
    files = sorted(glob.glob(os.path.join(d, "*.log")))
    if not files:
        raise Refused(f"{d}: no pod logs")
    shards, pins, tds, recs = [], set(), [], []
    for f in files:
        blocks, p, t = parse_log(Path(f).read_text(encoding="utf-8"), f)
        pins |= p
        tds += t
        for name, lines in blocks:
            m = re.search(r"shard(\d+)of(\d+)", name)
            if not m or int(m.group(2)) != NSHARDS[bench]:
                raise Refused(f"{f}: block {name} is not a shard of {NSHARDS[bench]}")
            shards.append(int(m.group(1)))
            recs += [(f, json.loads(ln)) for ln in lines]
    if sorted(shards) != list(range(NSHARDS[bench])):
        raise Refused(f"{d}: shards {sorted(shards)}, need 0..{NSHARDS[bench] - 1} once each")
    if not pins or pins != {pin}:
        raise Refused(f"{d}: model pins {sorted(pins)}, need exactly the pin {pin} of {cfg}")
    return account(d, recs, tds, bench, cfg, t_d, expect, seeds)


# ---------------------------------------------------------------------------
# The reused stage 2 LIBERO-Plus passes (t_d = K): stage 2's own final-attempt selection
# ---------------------------------------------------------------------------
# Stage 2 counted its LIBERO-Plus passes from the pod logs plus the logs read back from the volume, which hold failed and
# interrupted tries beside the final one. The Mac has only some pod logs (7 of 16 for dinov3 and c-radiov4), so reading
# pod logs alone cannot rebuild those passes. stage2_select() MIRRORS the selection of
# ../../2026-11-15-pretrained-start-pairings/results/lp/lp_final.py (in git; a script with module-level argv handling, so
# it is mirrored, not imported; the Mac test runs lp_final.py itself on made-up logs and checks this mirror against it).
# The rule, per shard (from the "SHARD=<i> NSHARDS=16" line of each log): only logs with "=== exit 0"; their records
# bodies of the full expected length (1,881 lines for shards 0-9, 1,880 for 10-15) must all have one sha256, and a
# shorter body (an interrupted attempt) must be a prefix of the full one; the first full body by sorted log name is the
# shard's; that log's "=== MODEL" lines equal the pin, it has "[errors] no .errors.jsonl", the body matches its sha256,
# bytes and lines, and it has no timing row; all 16 shards are present. Then the tally per eval seed.
# Candidates: lp_final.py's own glob (<dir>/stacking-encoders-pairings-lp-*.log and <dir>/volume/pairings-lp-*.log) for
# dinov3, c-radiov4 and the pair. none's 16 logs sit at the top of its folder (the 7 pod logs and 9 volume-style
# "pairings-lp-none-*.log"; its tally-lead-2026-11-22.txt counted these 16 logs), so for none the candidates are every
# *.log at the top of none-s0/; the same per-shard rule is applied to them.
# The recomputed per-pass rates (successes / evaluated x 100, rounded to 3 decimals as the LOG prints them) must equal the
# ones the stage 2 LOG records, copied here with their line numbers; any difference is refused.
STAGE2_LP = EXP / "2026-11-15-pretrained-start-pairings" / "results" / "lp"
STAGE2_Y = {  # ../2026-11-15-pretrained-start-pairings/LOG.md
    "none": {41: "50.229", 42: "48.136", 43: "54.128"},       # line 993
    "c-radiov4": {41: "43.559", 42: "44.277", 43: "45.982"},  # line 993
    "dinov3": {41: "49.970", 42: "34.536", 43: "40.718"},     # line 993
    "dinov3+c-radiov4": {41: "47.827", 42: "42.672", 43: "36.740"},  # line 1044
}


def stage2_expect_lines(sh):
    return 1881 if sh < 10 else 1880


def stage2_candidates(d, cfg):
    if cfg == NONE:
        return sorted(glob.glob(os.path.join(d, "*.log")))
    return sorted(glob.glob(os.path.join(d, "stacking-encoders-pairings-lp-*.log"))
                  + glob.glob(os.path.join(d, "volume", "pairings-lp-*.log")))


def stage2_select(cands, pin):
    """lp_final.py's selection over candidate logs: {shard: (log, records)}; Refused where lp_final.py's all_ok fails."""
    by = {}
    for p in cands:
        txt = Path(p).read_text(encoding="utf-8", errors="replace")
        m = re.search(r"SHARD=(\d+) NSHARDS=16", txt)
        if not m:
            raise Refused(f"{p}: no 'SHARD=<i> NSHARDS=16' line")
        by.setdefault(int(m.group(1)), []).append((p, txt))
    out = {}
    for sh in sorted(by):
        finals = [(p, t) for p, t in by[sh] if "\n=== exit 0" in t]
        bodies = {}
        for p, t in finals:
            f = re.search(r"^=== FILE (\S+) sha256 (\w+) bytes (\d+) lines (\d+)\n(.*?)^=== END \1$", t, re.M | re.S)
            if f:
                bodies[os.path.basename(p)] = (f, t, p)
        expect = stage2_expect_lines(sh)
        full = {k: v for k, v in bodies.items() if int(v[0].group(4)) == expect}
        part = {k: v for k, v in bodies.items() if int(v[0].group(4)) != expect}
        if len({v[0].group(2) for v in full.values()}) != 1:
            raise Refused(f"stage 2 shard {sh}: full bodies differ, or none ({sorted(full)})")
        fb = next(iter(full.values()))[0].group(5)
        for k, v in part.items():
            if not fb.startswith(v[0].group(5)):
                raise Refused(f"stage 2 shard {sh}: the partial body of {k} is not a prefix of the final one")
        name = sorted(full)[0]
        f, t, p = full[name]
        if set(re.findall(r"^=== MODEL (\w+)", t, re.M)) != {pin}:
            raise Refused(f"{p}: model pins differ from {pin}")
        if "[errors] no .errors.jsonl for this shard" not in t:
            raise Refused(f"{p}: no '[errors] no .errors.jsonl for this shard' line")
        body = f.group(5).encode()
        if hashlib.sha256(body).hexdigest() != f.group(2) or len(body) != int(f.group(3)) \
                or body.count(b"\n") != int(f.group(4)):
            raise Refused(f"{p}: body sha256, bytes or lines differ from its FILE line")
        rows = [json.loads(ln) for ln in body.decode().splitlines() if ln.strip()]
        if any(r.get("timing_only") for r in rows):
            raise Refused(f"{p}: timing rows in the body")
        out[sh] = (p, rows)
    if sorted(out) != list(range(16)):
        raise Refused(f"stage 2 LIBERO-Plus: shards {sorted(out)}, need 0..15")
    return out


def load_stage2_lp(d, cfg, pin, expect):
    """A reused t_d = K LIBERO-Plus cell: stage 2's selection, the usual record checks (account), then the per-pass rates
    against STAGE2_Y."""
    if cfg not in STAGE2_Y:
        raise Refused(f"no recorded stage 2 rates for {cfg}")
    sel = stage2_select(stage2_candidates(d, cfg), pin)
    recs = [(p, r) for sh in sorted(sel) for p, rows in [sel[sh]] for r in rows]
    passes = account(d, recs, [], "lp", cfg, K, expect, SEEDS)
    for s, p in passes.items():
        got = f"{100 * p['succ'] / p['eval']:.3f}"
        if got != STAGE2_Y[cfg][s]:
            raise Refused(f"{cfg} stage 2 LIBERO-Plus pass {s}: recomputed {got} ({p['succ']}/{p['eval']}), the stage 2 "
                          f"LOG records {STAGE2_Y[cfg][s]}")
    return passes


def account(d, recs, tds, bench, cfg, t_d, expect, seeds):
    """The record checks and counts of one cell (records [(source, record)], RUN CONFIG t_d values)."""
    has = {("t_d" in r) for _, r in recs}
    if has == {True}:
        got = {r["t_d"] for _, r in recs}
        if got != {t_d}:
            raise Refused(f"{d}: records carry t_d {sorted(got)}, the cell is t_d {t_d}")
        if not tds or set(tds) != {t_d}:
            raise Refused(f"{d}: RUN CONFIG lines give t_d {tds}, the cell is t_d {t_d}")
    elif has == {False}:
        if t_d != K:
            raise Refused(f"{d}: records carry no t_d; only a t_d = {K} cell may reuse records written before the switch")
        if tds:
            raise Refused(f"{d}: RUN CONFIG lines with t_d {tds} beside records without one")
    else:
        raise Refused(f"{d}: some records carry a t_d and some do not: one rate never mixes t_d values")
    out = {s: {"succ": 0, "eval": 0, "keys": set(), "suite": {}, "category": {}} for s in seeds}
    ckpts = set()
    for f, r in recs:
        if r.get("benchmark") != BENCH[bench] or r.get("timing_only"):
            raise Refused(f"{f}: a record of benchmark {r.get('benchmark')} / timing_only {r.get('timing_only')}")
        if r["config"] != cfg or int(r["train_seed"]) != 0:
            raise Refused(f"{f}: a record of {r['config']} seed {r['train_seed']} in the cell of {cfg}")
        s = int(r["eval_seed"])
        if s not in out:
            raise Refused(f"{f}: eval seed {s}, the cell has {list(seeds)}")
        k = (r["suite"], int(r["episode_id"]))
        if k not in expect:
            raise Refused(f"{f}: key {k} is not in the expected {bench} set")
        if k in out[s]["keys"]:
            raise Refused(f"{f}: key {k} eval seed {s} recorded twice")
        if r["success"] not in (0, 1, True, False):
            raise Refused(f"{f}: success {r['success']!r}")
        ckpts.add(r["checkpoint"].rstrip("/"))
        o = out[s]
        o["keys"].add(k)
        o["succ"] += int(r["success"])
        o["eval"] += 1
        for field, key in (("suite", r["suite"]), ("category", r.get("category", ""))):
            v = o[field].setdefault(key, [0, 0])
            v[0] += int(r["success"])
            v[1] += 1
    if len(ckpts) != 1:
        raise Refused(f"{d}: checkpoint paths {sorted(ckpts)}, need one")
    for s, o in out.items():
        o["missing"] = len(expect) - len(o.pop("keys"))
        o["checkpoint"] = next(iter(ckpts))
    return out


def rate(p, bench):
    """Y_k (LIBERO-Plus) or B_k (clean, four-suite average), percentage points, exact."""
    if p["eval"] == 0:
        raise Refused("a pass with no record")
    if bench == "lp":
        return Fraction(100 * p["succ"], p["eval"])
    if len(p["suite"]) != 4:
        raise Refused(f"clean pass with suites {sorted(p['suite'])}, need 4")
    return sum((Fraction(100 * a, n) for a, n in p["suite"].values()), Fraction(0)) / 4


# ---------------------------------------------------------------------------
# Statistic and reading rule (pure; exact fractions in, labels out)
# ---------------------------------------------------------------------------

def mean(xs):
    xs = list(xs)
    return sum(xs, Fraction(0)) / len(xs)


def zone(G, D1, R1):
    """PLAN "Reading rule", Part A, zones in order; the first that applies."""
    if G < NO_GAP:
        return NO_GAP_Z
    if D1 >= G / 2:
        return STAYS
    if D1 <= EDGE and R1 >= G / 2:
        return CLOSES
    if D1 <= EDGE:
        return CLOSES_BASE
    return PARTLY


def band(d, G):
    """Per-pass band of d_k(e), in the zone order: high if d_k >= G / 2; else low if d_k <= 2.0; else middle."""
    if d >= G / 2:
        return "high"
    if d <= EDGE:
        return "low"
    return "middle"


def base_band(n):
    if n <= -BASE_EDGE:
        return LOWER
    if n >= BASE_EDGE:
        return HIGHER
    return SAME


def read_benchmark(P):
    """P: {(cfg, t_d): {seed: rate}} for none and both encoders at t_d 1 and K on one benchmark. Returns the statistic
    and labels per encoder and the baseline label."""
    Pm = {k: mean(v[s] for s in SEEDS) for k, v in P.items()}
    out = {"P": Pm, "encoders": {}}
    N1 = Pm[(NONE, 1)] - Pm[(NONE, K)]
    nk = [P[(NONE, 1)][s] - P[(NONE, K)][s] for s in SEEDS]
    out["baseline"] = {"N1": N1, "label": base_band(N1), "per_pass": nk,
                       "passes_disagree": len({base_band(x) for x in nk}) > 1}
    for e in ENCODERS:
        G = Pm[(NONE, K)] - Pm[(e, K)]
        D1 = Pm[(NONE, 1)] - Pm[(e, 1)]
        R1 = Pm[(e, 1)] - Pm[(e, K)]
        d = [P[(NONE, 1)][s] - P[(e, 1)][s] for s in SEEDS]
        z = zone(G, D1, R1)
        bands = [band(x, G) for x in d]
        labels = []
        if z != NO_GAP_Z and len(set(bands)) > 1:
            labels.append(DISAGREE)
        if D1 >= G + WIDEN:
            labels.append(WIDENS)
        out["encoders"][e] = {"G": G, "D1": D1, "R1": R1, "d_k": d, "bands": bands, "zone": z, "labels": labels}
    return out


A_TEXT = {
    "A1": "A1, the cleaned-up future carries the harm (PLAN 'What each outcome leads to').",
    "A2": "A2, the harm is there without a cleaned-up future (PLAN 'What each outcome leads to').",
    "A3": "A3, none of the above: reported per encoder and benchmark with its zone and labels; the user decides.",
}


def part_a_case(lp, clean, available):
    """Exactly one of A1, A2, A3, or None with the reason (validity gate, a checkpoint not available)."""
    if not all(available.values()):
        return None, "no case: " + ", ".join(f"{b} {c}" for (b, c), ok in sorted(available.items()) if not ok) + \
            f" {NOT_AVAILABLE} (coverage); the lead takes it to the user"
    if clean["P"][(NONE, 1)] < VALID:
        return None, f"no case: validity gate failed, clean P(none, 1) below 90.0 ('{GATE_MARK}')"

    def all_enc(f):
        return all(f(lp["encoders"][e], clean["encoders"][e]) for e in ENCODERS)

    if all_enc(lambda a, b: a["zone"] == CLOSES and DISAGREE not in a["labels"]
               and b["zone"] in (CLOSES, CLOSES_BASE, PARTLY, NO_GAP_Z)):
        return "A1", A_TEXT["A1"]
    if all_enc(lambda a, b: a["zone"] == STAYS and DISAGREE not in a["labels"]
               and b["zone"] in (STAYS, PARTLY, NO_GAP_Z)):
        return "A2", A_TEXT["A2"]
    return "A3", A_TEXT["A3"]


# ---------------------------------------------------------------------------
# Whole reading
# ---------------------------------------------------------------------------

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def expected_keys(bench):
    if bench == "lp":
        if sha(SUBSET) != SUBSET_SHA:
            raise Refused(f"{SUBSET}: sha256 differs from the committed episode list")
        return {(e["suite"], int(e["id"])) for e in json.loads(SUBSET.read_text())["episodes"]}
    if sha(CLEAN_KEYS) != CLEAN_KEYS_SHA:
        raise Refused(f"{CLEAN_KEYS}: sha256 differs from the committed key list")
    return {(s, int(i)) for s, i in json.loads(CLEAN_KEYS.read_text())}


def cell_dirs(results, bench, cfg, t_d):
    if bench == "lp" and t_d == K:
        return [(str(STAGE2_LP / f"{cfgk(cfg)}-s0"), SEEDS)]     # reused stage 2 passes, read in place (git)
    if bench == "lp":
        return [(os.path.join(results, "lp", f"{cfgk(cfg)}-td{t_d}"), SEEDS)]
    return [(os.path.join(results, "clean", f"{cfgk(cfg)}-td{t_d}-e{s}"), (s,)) for s in SEEDS]


def load_all(results, pins, expect):
    """{(bench, cfg, t_d): {seed: pass}} for every cell folder present; refuses when a required cell is missing."""
    want = [(b, c, t) for b in ("lp", "clean") for c in (NONE,) + ENCODERS for t in REQUIRED_TD]
    optional = [("clean", c, t) for c in (NONE,) + ENCODERS for t in DESCRIPTIVE_TD] + \
               [(b, PAIR, t) for b in ("lp", "clean") for t in REQUIRED_TD]
    missing = [w for w in want for d, _ in cell_dirs(results, *w) if not os.path.isdir(d)]
    if missing:
        raise Refused("required cells missing (outcomes are read only when all required cells are complete): "
                      + ", ".join(f"{b} {c} t_d {t}" for b, c, t in sorted(set(missing))))
    cells = {}
    for b, c, t in want + optional:
        dirs = cell_dirs(results, b, c, t)
        if not all(os.path.isdir(d) for d, _ in dirs):
            continue
        if c not in pins:
            raise Refused(f"no pin for {c} in the pins file")
        got = {}
        for d, seeds in dirs:
            if b == "lp" and t == K:
                got.update(load_stage2_lp(d, c, pins[c], expect[b]))
            else:
                got.update(load_cell(d, b, c, t, pins[c], expect[b], seeds))
        cells[(b, c, t)] = got
    return cells


def reading(cells):
    """Everything the PLAN computes from the loaded cells: coverage, P_k, the statistic, zones, labels, the case."""
    avail = {}
    for (b, c, t), passes in cells.items():
        if c == PAIR or t not in REQUIRED_TD:
            continue
        ok = all(p["missing"] < NA_AT[b] for p in passes.values())
        avail[(b, c)] = avail.get((b, c), True) and ok
    rates = {k: {s: rate(p, k[0]) for s, p in v.items()} for k, v in cells.items()}
    res = {"available": avail, "rates": rates, "benchmarks": {}}
    for b in ("lp", "clean"):
        P = {(c, t): rates[(b, c, t)] for c in (NONE,) + ENCODERS for t in REQUIRED_TD}
        res["benchmarks"][b] = read_benchmark(P)
    res["gate_passed"] = res["benchmarks"]["clean"]["P"][(NONE, 1)] >= VALID
    res["case"], res["case_text"] = part_a_case(res["benchmarks"]["lp"], res["benchmarks"]["clean"], avail)
    return res


def f3(x):
    return f"{float(x):.3f}"


def report(cells, res):
    L = [TAG, "Part A: t_d sweep on the joint-mask checkpoints (PLAN Reading rule; printed values rounded to 3 decimals, "
               "compared unrounded)"]
    for (b, c, t), passes in sorted(cells.items()):
        r = res["rates"][(b, c, t)]
        L.append(f"{b:5s} {c:17s} t_d {t:2d}: " + ", ".join(
            f"pass {s} {f3(r[s])} ({p['succ']}/{p['eval']}, missing {p['missing']})" for s, p in sorted(passes.items()))
            + (f"; mean {f3(mean(r.values()))}" if len(r) == 3 else "") + f"; checkpoint {next(iter(passes.values()))['checkpoint']}")
    for (b, c), ok in sorted(res["available"].items()):
        if not ok:
            L.append(f"{b} {c}: {NOT_AVAILABLE} (a pass misses {NA_AT[b]} or more of {EXPECTED_N[b]})")
    gate = "" if res["gate_passed"] else f" [{GATE_MARK}]"
    for b in ("lp", "clean"):
        x = res["benchmarks"][b]
        bl = x["baseline"]
        L.append(f"{b}: baseline N1 = P(none, 1) - P(none, {K}) = {f3(bl['N1'])} '{bl['label']}'"
                 + (f", '{DISAGREE}'" if bl["passes_disagree"] else "") + " (per pass "
                 + " / ".join(f3(v) for v in bl["per_pass"]) + ")")
        for e, v in x["encoders"].items():
            na = not (res["available"].get((b, NONE), True) and res["available"].get((b, e), True))
            L.append(f"{b} {e}: G {f3(v['G'])}, D1 {f3(v['D1'])}, R1 {f3(v['R1'])}, d_k "
                     + " / ".join(f3(d) for d in v["d_k"]) + f" (bands {v['bands']}), zone "
                     + (f"'{NOT_AVAILABLE}'" if na else f"'{v['zone']}'") + "".join(f", '{lb}'" for lb in v["labels"])
                     + gate)
    L.append(f"validity gate (clean P(none, 1) >= 90.0): {'passed' if res['gate_passed'] else 'FAILED'}")
    L.append("case: " + (res["case"] + " " if res["case"] else "") + res["case_text"])
    L.append("Also reported (descriptive, no zone): clean P(c, t_d) along t_d with the held sigma; D(e, t_d) = "
             "P(none, t_d) - P(e, t_d)")
    for c in (NONE,) + ENCODERS + (PAIR,):
        pts = [(t, mean(res["rates"][("clean", c, t)].values())) for t in (1, 5, 8, 10)
               if ("clean", c, t) in res["rates"] and len(res["rates"][("clean", c, t)]) == 3]
        if pts:
            L.append(f"  clean {c}: " + "; ".join(f"t_d {t} (held sigma {HELD_SIGMA[t]}) {f3(p)}" for t, p in pts))
    for e in ENCODERS:
        ds = [(t, mean(res["rates"][("clean", NONE, t)].values()) - mean(res["rates"][("clean", e, t)].values()))
              for t in (1, 5, 8, 10) if ("clean", e, t) in res["rates"] and ("clean", NONE, t) in res["rates"]]
        L.append(f"  clean D({e}, t_d): " + "; ".join(f"t_d {t} {f3(d)}" for t, d in ds))
    for (b, c, t), passes in sorted(cells.items()):
        if b == "lp":
            cat = {}
            for p in passes.values():
                for g, (a, n) in p["category"].items():
                    v = cat.setdefault(g, [0, 0])
                    v[0] += a
                    v[1] += n
            L.append(f"  lp {c} t_d {t} by category (three passes pooled): " + "; ".join(
                f"{g} {a}/{n} = {f3(Fraction(100 * a, n))}" for g, (a, n) in sorted(cat.items())))
        else:
            for s, p in sorted(passes.items()):
                L.append(f"  clean {c} t_d {t} pass {s} by suite: " + "; ".join(
                    f"{g} {a}/{n}" for g, (a, n) in sorted(p["suite"].items())))
    return "\n".join(L)


def jsonable(x):
    if isinstance(x, Fraction):
        return float(x)
    if isinstance(x, dict):
        return {(" ".join(map(str, k)) if isinstance(k, tuple) else str(k)): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--results", required=True)
    p.add_argument("--pins", required=True, help="JSON {config: model.pt sha256}")
    p.add_argument("--json-out", default=None)
    a = p.parse_args(argv)
    try:
        pins = json.loads(Path(a.pins).read_text())
        for c, v in pins.items():
            if not re.fullmatch(r"[0-9a-f]{64}", str(v)):
                raise Refused(f"pin of {c} is not a sha256")
        cells = load_all(a.results, pins, {"lp": expected_keys("lp"), "clean": expected_keys("clean")})
        res = reading(cells)
    except Refused as e:
        print(f"REFUSED: {e}")
        return 3
    print(report(cells, res))
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(jsonable({"reading": res, "tag": TAG}), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
