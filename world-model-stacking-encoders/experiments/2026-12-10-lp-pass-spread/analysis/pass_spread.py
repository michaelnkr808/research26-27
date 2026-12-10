"""Pass-to-pass spread of LIBERO-Plus success for 3 passes (evaluation seeds 41, 42, 43) of the same trained model.

Read-only look of experiments/2026-12-10-lp-pass-spread (PLAN.md). Reads the raw records already saved in the main
checkout, recounts every pass against the logged rate (the gate), then prints every number NOTE.md uses:
Q1 spread against sampling alone (Null A: one common rate; Null B: each episode its own probability, the three passes
exchangeable within an episode; Cochran's Q with a chi-square and a permutation p-value, McNemar per pair, agreement),
Q3 where the disagreement sits (category, suite, task, shard, node, card, resumed shards, pod start date, position
within the shard), Q4 the same side by side across checkpoints.

Usage: /opt/homebrew/bin/python3.11 -I analysis/pass_spread.py [--root MAIN_CHECKOUT/world-model-stacking-encoders]
"""
import argparse
import collections
import csv
import datetime
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
sys.path.insert(0, str(EXP / "2026-12-07-future-conditioning-diagnosis" / "analysis"))
import part_a_reading as PA  # noqa: E402

SEEDS = (41, 42, 43)
PAIRS = ((41, 42), (41, 43), (42, 43))
N_PERM = 10000
PERM_SEED = 0
THRESH = 0.01
DEFAULT_ROOT = "/Users/michaelr808/Desktop/research/research26-27/world-model-stacking-encoders"
LP_SUFFIX = re.compile(r"_(?:(?:table|tb|view|light|add|language)_(?=[-\d])|(?:moved_)?level\d)")

CHECKPOINTS = [
    ("joint", "none", "stage2", "experiments/2026-11-15-pretrained-start-pairings/results/lp/none-s0"),
    ("joint", "dinov3", "stage2", "experiments/2026-11-15-pretrained-start-pairings/results/lp/dinov3-s0"),
    ("joint", "c-radiov4", "stage2", "experiments/2026-11-15-pretrained-start-pairings/results/lp/c-radiov4-s0"),
    ("joint", "dinov3+c-radiov4", "stage2",
     "experiments/2026-11-15-pretrained-start-pairings/results/lp/dinov3-c-radiov4-s0"),
    ("joint", "siglip2", "stage2", "experiments/2026-11-15-pretrained-start-pairings/results/lp/siglip2-s0"),
    ("joint", "dinov3+siglip2", "stage2",
     "experiments/2026-11-15-pretrained-start-pairings/results/lp/dinov3-siglip2-s0"),
    ("first-frame", "none", "pods16", "experiments/2026-11-30-action-first-frame-mask/results/lp/none-s0"),
    ("first-frame", "dinov3", "pods16", "experiments/2026-11-30-action-first-frame-mask/results/lp/dinov3-s0"),
    ("first-frame", "c-radiov4", "pods16", "experiments/2026-11-30-action-first-frame-mask/results/lp/c-radiov4-s0"),
    ("first-frame", "dinov3+c-radiov4", "pods16", "experiments/2026-12-04-first-frame-mask-pair/results/lp/final16"),
]

LOGGED = {
    ("joint", "none"): (("50.229", "48.136", "54.128"), "stage 2 LOG line 993"),
    ("joint", "dinov3"): (("49.970", "34.536", "40.718"), "stage 2 LOG line 993"),
    ("joint", "c-radiov4"): (("43.559", "44.277", "45.982"), "stage 2 LOG line 993"),
    ("joint", "siglip2"): (("36.919", "40.538", "47.318"), "stage 2 LOG line 993"),
    ("joint", "dinov3+c-radiov4"): (("47.827", "42.672", "36.740"), "stage 2 LOG line 1044"),
    ("joint", "dinov3+siglip2"): (("47.976", "44.447", "45.932"), "stage 2 LOG line 1045"),
    ("first-frame", "none"): (("52.173", "57.149", "55.484"), "mask LOG line 380"),
    ("first-frame", "dinov3"): (("58.375", "59.621", "60.140"), "mask LOG line 381"),
    ("first-frame", "c-radiov4"): (("62.752", "62.004", "61.615"), "mask LOG line 382"),
    ("first-frame", "dinov3+c-radiov4"): (("59.212", "58.933", "60.927"), "pair README line 18"),
}


class Refused(Exception):
    pass


def cfgk(c):
    return c.replace("+", "-")


def job_name(mask, cfg):
    return f"stacking-encoders-{'pairings' if mask == 'joint' else 'afm'}-lp-{cfgk(cfg)}-s0"


def base_name(name):
    m = LP_SUFFIX.search(name)
    return name[:m.start()] if m else name


# ---------------------------------------------------------------------------
# Statistics (pure)
# ---------------------------------------------------------------------------

def chi2_sf(x, df):
    """Upper tail of the chi-square distribution (regularized upper incomplete gamma Q(df/2, x/2))."""
    if x <= 0:
        return 1.0
    a, z = df / 2.0, x / 2.0
    if z < a + 1:
        term = total = 1.0 / a
        n = a
        for _ in range(100000):
            n += 1
            term *= z / n
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return max(0.0, 1.0 - total * math.exp(-z + a * math.log(z) - math.lgamma(a)))
    b = z + 1 - a
    c = 1e300
    d = 1 / b
    h = d
    for i in range(1, 100000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return math.exp(-z + a * math.log(z) - math.lgamma(a)) * h


def binom_two_sided(b, c):
    """Exact two-sided McNemar p-value: X ~ Binomial(b + c, 1/2), p = min(1, 2 P(X <= min(b, c)))."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    m = max(logs)
    return min(1.0, 2 * math.exp(m) * sum(math.exp(v - m) for v in logs))


def cochran_q(X):
    """Cochran's Q for an (N, 3) 0/1 array; 0 when no episode has mixed outcomes."""
    X = np.asarray(X, dtype=np.int64)
    T = X.sum(0)
    k = X.sum(1)
    den = 3 * k.sum() - (k * k).sum()
    if den == 0:
        return 0.0
    return float(2 * (3 * (T * T).sum() - T.sum() ** 2) / den)


def perm_q(X, n_perm=N_PERM, seed=PERM_SEED, batch=500):
    """Permutation p-value of Cochran's Q: within each episode, the three outcomes shuffled (Null B), n_perm times.
    p = (1 + #{Q_perm >= Q_obs}) / (1 + n_perm)."""
    X = np.asarray(X, dtype=np.int64)
    k = X.sum(1)
    q_obs = cochran_q(X)
    den = 3 * k.sum() - (k * k).sum()
    if den == 0:
        return q_obs, 1.0
    n3 = int((k == 3).sum())
    n1 = int((k == 1).sum())
    n2 = int((k == 2).sum())
    rng = np.random.default_rng(seed)
    hits = 0
    done = 0
    while done < n_perm:
        m = min(batch, n_perm - done)
        T = np.full((m, 3), n3, dtype=np.int64)
        if n1:
            pos = rng.integers(0, 3, size=(m, n1))
            for j in range(3):
                T[:, j] += (pos == j).sum(1)
        if n2:
            pos = rng.integers(0, 3, size=(m, n2))
            for j in range(3):
                T[:, j] += n2 - (pos == j).sum(1)
        q = 2 * (3 * (T * T).sum(1) - T.sum(1) ** 2) / den
        hits += int((q >= q_obs - 1e-9).sum())
        done += m
    return q_obs, (1 + hits) / (1 + n_perm)


def spread(X):
    """Every Q1 number for one checkpoint, X an (N, 3) 0/1 array with columns in SEEDS order."""
    X = np.asarray(X, dtype=np.int64)
    N = X.shape[0]
    T = X.sum(0)
    r = T / N
    k = X.sum(1)
    p = float(r.mean())
    sd_obs = float(np.std(r, ddof=1))
    sd_a = math.sqrt(p * (1 - p) / N)
    sd_b = math.sqrt(float((k * (3 - k)).sum()) / 9) / N
    q, p_perm = perm_q(X)
    out = {"N": N, "succ": [int(t) for t in T], "rate": [float(x) for x in r], "range": float(r.max() - r.min()),
           "sd_obs": sd_obs, "sd_nullA": sd_a, "sd_nullB": sd_b, "ratio_A": sd_obs / sd_a if sd_a else float("nan"),
           "ratio_B": sd_obs / sd_b if sd_b else float("nan"), "Q": q, "p_chi2": chi2_sf(q, 2), "p_perm": p_perm,
           "k_counts": [int((k == i).sum()) for i in range(4)]}
    out["agree3"] = float(((k == 0) | (k == 3)).mean())
    out["agree3_nullA"] = p ** 3 + (1 - p) ** 3
    exp_pair = float(((k * (k - 1) + (3 - k) * (2 - k)) / 6).mean())
    out["pair_nullA"] = p ** 2 + (1 - p) ** 2
    out["pair_nullB"] = exp_pair
    out["pairs"] = {}
    for a, b in PAIRS:
        ia, ib = SEEDS.index(a), SEEDS.index(b)
        nab = int(((X[:, ia] == 1) & (X[:, ib] == 0)).sum())
        nba = int(((X[:, ia] == 0) & (X[:, ib] == 1)).sum())
        out["pairs"][(a, b)] = {"n_ab": nab, "n_ba": nba, "agree": float((X[:, ia] == X[:, ib]).mean()),
                                "p": binom_two_sided(nab, nba),
                                "z": (nab - nba) / math.sqrt(nab + nba) if nab + nba else 0.0}
    return out


def by_group(X, groups):
    """Per group: n, pass rates, Cochran's Q and its chi-square p; then the sum of the groups' Q against chi-square with
    2 x (groups with mixed episodes) degrees of freedom, and that sum minus the overall Q against 2 x (that number - 1)
    (an approximate test that the pass effect is the same in every group)."""
    X = np.asarray(X, dtype=np.int64)
    groups = np.asarray(groups, dtype=object)
    rows = []
    for g in sorted(set(groups.tolist()), key=lambda v: str(v)):
        Xg = X[groups == g]
        q = cochran_q(Xg)
        k = Xg.sum(1)
        mixed = int(((k > 0) & (k < 3)).sum())
        d = {}
        for a, b in PAIRS:
            ia, ib = SEEDS.index(a), SEEDS.index(b)
            nab = int(((Xg[:, ia] == 1) & (Xg[:, ib] == 0)).sum())
            nba = int(((Xg[:, ia] == 0) & (Xg[:, ib] == 1)).sum())
            d[(a, b)] = (nab, nba)
        rows.append({"group": g, "n": len(Xg), "rate": [float(x) for x in Xg.mean(0)], "Q": q,
                     "p": chi2_sf(q, 2) if mixed else 1.0, "mixed": mixed, "d": d})
    g_eff = sum(1 for r in rows if r["mixed"])
    qsum = sum(r["Q"] for r in rows)
    q_all = cochran_q(X)
    het = qsum - q_all
    return {"rows": rows, "groups": len(rows), "groups_mixed": g_eff, "Qsum": qsum,
            "p_Qsum": chi2_sf(qsum, 2 * g_eff) if g_eff else 1.0, "het": het,
            "p_het": chi2_sf(max(het, 0.0), 2 * (g_eff - 1)) if g_eff > 1 else 1.0,
            "n_p_below": sum(1 for r in rows if r["mixed"] and r["p"] < THRESH)}


def record_groups(X, recs, label):
    """Record-level grouping (shard, node, card, attempt, date, position): each record's residual against its episode's
    mean over the 3 passes, x - k / 3, has mean 0 and variance (k / 3)(1 - k / 3) under Null B. Per group and pass: records,
    rate, effect = mean residual (the pass's rate minus its episode means, in the group). Per pass: chi-square of the
    groups' residual sums around the pass's overall effect, df = groups - 1 (is the pass effect the same in every
    group?)."""
    X = np.asarray(X, dtype=np.int64)
    k = X.sum(1)
    groups = sorted({str(r[label]) for r in recs}, key=lambda g: (0, int(g), "") if g.isdigit() else (1, 0, g))
    acc = {(g, j): [0, 0, 0.0, 0.0] for g in groups for j in range(3)}
    tot = {j: [0, 0.0] for j in range(3)}
    for r in recs:
        kk = k[r["ep"]]
        res = r["ok"] - kk / 3
        a = acc[(str(r[label]), r["pass"])]
        a[0] += 1
        a[1] += r["ok"]
        a[2] += res
        a[3] += (kk / 3) * (1 - kk / 3)
        tot[r["pass"]][0] += 1
        tot[r["pass"]][1] += res
    eff = {j: tot[j][1] / tot[j][0] for j in range(3)}
    rows = []
    for g in groups:
        rows.append({"group": g, "n": [acc[(g, j)][0] for j in range(3)],
                     "rate": [acc[(g, j)][1] / acc[(g, j)][0] if acc[(g, j)][0] else float("nan") for j in range(3)],
                     "effect": [acc[(g, j)][2] / acc[(g, j)][0] if acc[(g, j)][0] else float("nan") for j in range(3)]})
    chi = {}
    for j in range(3):
        c = 0.0
        m = 0
        for g in groups:
            n, _, s, v = acc[(g, j)]
            if v > 0:
                c += (s - n * eff[j]) ** 2 / v
                m += 1
        chi[j] = (c, m - 1, chi2_sf(c, m - 1) if m > 1 else 1.0)
    return {"rows": rows, "effect": eff, "chi": chi}


def pearson(u, v):
    u, v = np.asarray(u, float), np.asarray(v, float)
    if len(u) < 3 or u.std() == 0 or v.std() == 0:
        return float("nan")
    return float(np.corrcoef(u, v)[0, 1])


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

def log_meta(text):
    """Start time (line 2), GPU model and bus id (first nvidia-smi row), MODE line, order seed of one pod log."""
    lines = text.split("\n")
    start = None
    if len(lines) > 1:
        try:
            start = datetime.datetime.strptime(" ".join(lines[1].split()), "%a %b %d %H:%M:%S UTC %Y").replace(
                tzinfo=datetime.timezone.utc)
        except ValueError:
            start = None
    g = re.search(r"^\|\s+0\s+NVIDIA (\S+)\s.*?\|\s+([0-9A-Fa-f]{8}:[0-9A-Fa-f:.]+)\s", text, re.M)
    mode = re.search(r"^MODE: (fresh|resume \(records file exists, (\d+) lines already\))", text, re.M)
    osd = re.search(r"order seed (-?\d+)", text)
    return {"start": start, "gpu": g.group(1) if g else None, "bus": g.group(2) if g else None,
            "resumed_lines": int(mode.group(2)) if mode and mode.group(2) else 0,
            "mode": mode.group(1) if mode else None, "order_seed": int(osd.group(1)) if osd else None}


def read_ledger(path):
    out = collections.defaultdict(list)
    if not os.path.exists(path):
        return out
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            m = re.match(r"^(.*)-(\d+)-([a-z0-9]{5})$", r["pod"])
            if not m or not r.get("container_started_utc"):
                continue
            t = datetime.datetime.strptime(r["container_started_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=datetime.timezone.utc)
            out[(m.group(1), int(m.group(2)))].append({"pod": r["pod"], "node": r["node"], "start": t,
                                                        "phase": r["phase"]})
    return out


def shard_info(meta, attempts):
    """Node of the final attempt (ledger row started within 300 s of the log's start line) and the nodes of all
    attempts of the shard."""
    node = None
    final_pod = None
    if meta["start"] is not None:
        best = None
        for a in attempts:
            dt = abs((a["start"] - meta["start"]).total_seconds())
            if dt <= 300 and (best is None or dt < best[0]):
                best = (dt, a)
        node = best[1]["node"] if best else None
        final_pod = best[1]["pod"] if best else None
    earlier = sorted({a["node"] for a in attempts if a["pod"] != final_pod})
    return {"node": node or "unknown", "attempt_nodes": sorted({a["node"] for a in attempts}),
            "attempts": len(attempts), "earlier_nodes": earlier}


def pod_json_node(log_path):
    """spec.nodeName from the pod JSON saved beside a pod log (<stem>.pod.json, or pod-status-<suffix>.json), in the
    log's folder or its parent; None for a log read back from the volume (no pod name in its file name)."""
    p = Path(log_path)
    m = re.search(r"-([a-z0-9]{5})$", p.stem)
    if not m or not p.name.startswith("stacking-encoders-"):
        return None
    for d in (p.parent, p.parent.parent):
        for c in (d / f"{p.stem}.pod.json", d / f"pod-status-{m.group(1)}.json"):
            if c.exists():
                return json.loads(c.read_text()).get("spec", {}).get("nodeName")
    return None


def load_stage2(d):
    """Stage 2's final-attempt selection (part_a_reading.stage2_select, the tested mirror of lp_final.py)."""
    cands = PA.stage2_candidates(d, "none" if os.path.basename(d.rstrip("/")) == "none-s0" else "x")
    pins = set()
    for p in cands:
        pins |= set(re.findall(r"^=== MODEL (\w+)", Path(p).read_text(encoding="utf-8", errors="replace"), re.M))
    if len(pins) != 1:
        raise Refused(f"{d}: model pins {sorted(pins)}, need exactly one")
    sel = PA.stage2_select(cands, next(iter(pins)))
    shards = {}
    for sh, (p, rows) in sel.items():
        shards[sh] = (p, Path(p).read_text(encoding="utf-8", errors="replace"), rows)
    return shards, next(iter(pins))


def load_pods16(d):
    files = sorted(Path(d).glob("*.log"))
    shards, pins = {}, set()
    for f in files:
        text = f.read_text(encoding="utf-8")
        blocks, p, _ = PA.parse_log(text, str(f))
        pins |= p
        for name, lines in blocks:
            m = re.search(r"lp-shard(\d+)of16", name)
            if not m:
                raise Refused(f"{f}: block {name} is not a shard of 16")
            sh = int(m.group(1))
            if sh in shards:
                raise Refused(f"{d}: shard {sh} twice")
            shards[sh] = (str(f), text, [json.loads(x) for x in lines])
    if sorted(shards) != list(range(16)):
        raise Refused(f"{d}: shards {sorted(shards)}, need 0..15 once each")
    if len(pins) != 1:
        raise Refused(f"{d}: model pins {sorted(pins)}, need exactly one")
    return shards, next(iter(pins))


def build(mask, cfg, shards, subset, ledger):
    """(X (N, 3), per-episode attribute lists, per-shard info, per-record position table)."""
    names = {(e["suite"], int(e["id"])): e for e in subset["episodes"]}
    out = {}
    info = {}
    pos_rows = []
    attempts_all = ledger
    for sh, (path, text, rows) in sorted(shards.items()):
        meta = log_meta(text)
        si = shard_info(meta, attempts_all.get((job_name(mask, cfg), sh), []))
        pj = pod_json_node(path)
        if pj:
            si["node_source"] = "pod JSON" if si["node"] in ("unknown", pj) else f"pod JSON (ledger said {si['node']})"
            si["node"] = pj
        else:
            si["node_source"] = "ledger" if si["node"] != "unknown" else "none"
        si.update(meta)
        si["log"] = os.path.basename(path)
        si["n"] = len(rows)
        info[sh] = si
        for i, r in enumerate(rows):
            if r.get("benchmark") != "libero_plus" or r.get("timing_only"):
                raise Refused(f"{path}: a record of benchmark {r.get('benchmark')}")
            if r["config"] != cfg or int(r["train_seed"]) != 0:
                raise Refused(f"{path}: config {r['config']} seed {r['train_seed']} in {cfg}")
            key = (r["suite"], int(r["episode_id"]))
            s = int(r["eval_seed"])
            if key not in names or s not in SEEDS:
                raise Refused(f"{path}: key {key} seed {s} not expected")
            e = out.setdefault(key, {})
            if s in e:
                raise Refused(f"{path}: {key} seed {s} twice")
            rel = i / max(1, len(rows) - 1)
            e[s] = (int(r["success"]), sh, rel, i)
            pos_rows.append((sh, s, rel, int(r["success"])))
    keys = sorted(names)
    missing = [k for k in keys if set(out.get(k, {})) != set(SEEDS)]
    if missing:
        raise Refused(f"{mask} {cfg}: {len(missing)} episodes without all three passes, e.g. {missing[0]}")
    X = np.array([[out[k][s][0] for s in SEEDS] for k in keys], dtype=np.int64)
    attr = {
        "category": [names[k]["category"] for k in keys],
        "suite": [k[0] for k in keys],
        "task": [f"{k[0]}/{base_name(names[k]['name'])}" for k in keys],
        "suite x category": [f"{k[0]} / {names[k]['category']}" for k in keys],
    }
    recs = []
    for ei, k in enumerate(keys):
        for j, s in enumerate(SEEDS):
            ok, sh, rel, line = out[k][s]
            v = info[sh]
            early = line < v["resumed_lines"]
            if early:
                en = v["earlier_nodes"]
                node = en[0] if len(en) == 1 else "earlier attempts, node not known"
                card = f"{node} (earlier attempt, card not logged here)"
                date = "earlier attempt"
            else:
                node, card = v["node"], f"{v['node']} {v['bus']}"
                date = v["start"].strftime("%Y-%m-%d") if v["start"] else "unknown"
            recs.append({"ep": ei, "pass": j, "ok": ok, "shard": sh, "node": node, "card": card,
                         "attempt": "earlier attempt of a resumed shard" if early else "final attempt",
                         "pod start date": date, "third of the shard file": ["first", "middle", "last"][min(2, int(rel * 3))]})
    return keys, X, attr, info, pos_rows, recs


def gate(mask, cfg, X):
    want, where = LOGGED[(mask, cfg)]
    got = tuple(f"{100 * t / X.shape[0]:.3f}" for t in X.sum(0))
    return got == want, got, want, where


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def pct(x):
    return f"{100 * x:.3f}"


def fmt_p(p):
    return f"{p:.3g}"


def q1_lines(name, s):
    L = [f"[Q1] {name}: N {s['N']}; successes {s['succ'][0]} / {s['succ'][1]} / {s['succ'][2]}; rates "
         + " / ".join(pct(x) for x in s["rate"]) + f"; range {pct(s['range'])} points; SD of the three rates "
         f"{pct(s['sd_obs'])} points",
         f"[Q1] {name}: null SD of a pass rate: Null A (one common rate) {pct(s['sd_nullA'])} points, Null B (own "
         f"probability per episode, passes exchangeable) {pct(s['sd_nullB'])} points; observed SD / Null A "
         f"{s['ratio_A']:.2f}, / Null B {s['ratio_B']:.2f}",
         f"[Q1] {name}: Cochran's Q {s['Q']:.2f} (df 2): chi-square p {fmt_p(s['p_chi2'])}, permutation p "
         f"{fmt_p(s['p_perm'])} ({N_PERM} shuffles, seed {PERM_SEED}); larger than sampling alone (perm p < {THRESH}): "
         f"{'yes' if s['p_perm'] < THRESH else 'no'}",
         f"[Q1] {name}: episodes by successes over the 3 passes (0/1/2/3): " + " / ".join(map(str, s["k_counts"]))
         + f"; all three agree {pct(s['agree3'])} percent (Null A {pct(s['agree3_nullA'])})"]
    for (a, b), v in s["pairs"].items():
        L.append(f"[Q1] {name}: pair {a}-{b}: success in {a} only {v['n_ab']}, in {b} only {v['n_ba']}, McNemar p "
                 f"{fmt_p(v['p'])}, z {v['z']:.2f}; agreement {pct(v['agree'])} percent (Null B given each episode's "
                 f"count {pct(s['pair_nullB'])}, Null A {pct(s['pair_nullA'])})")
    return L


def group_lines(name, label, G, full=True):
    L = [f"[Q3] {name} by {label}: {G['groups']} groups ({G['groups_mixed']} with mixed episodes); sum of group Q "
         f"{G['Qsum']:.1f} on df {2 * G['groups_mixed']} (p {fmt_p(G['p_Qsum'])}); sum minus overall Q {G['het']:.1f} "
         f"on df {2 * (G['groups_mixed'] - 1)} (p {fmt_p(G['p_het'])}); groups with Q p < {THRESH}: {G['n_p_below']}"]
    if full:
        for r in G["rows"]:
            d = "; ".join(f"{a}-{b} {r['d'][(a, b)][0] - r['d'][(a, b)][1]:+d} of {sum(r['d'][(a, b)])}"
                          for a, b in PAIRS)
            L.append(f"    {str(r['group'])[:60]:60s} n {r['n']:5d}  rates " + " / ".join(f"{100 * x:6.2f}"
                     for x in r["rate"]) + f"  Q {r['Q']:7.2f} p {fmt_p(r['p']):>9s}  net wins {d}")
    return L


def position_lines(name, pos_rows):
    L = []
    by = collections.defaultdict(list)
    for sh, s, rel, ok in pos_rows:
        by[s].append(rel)
    L.append(f"[Q3] {name}: mean relative position of each pass's records in its shard file (0 first, 1 last): "
             + ", ".join(f"{s} {np.mean(by[s]):.3f}" for s in SEEDS))
    worst = 0.0
    shards = sorted({r[0] for r in pos_rows})
    for sh in shards:
        m = [np.mean([r[2] for r in pos_rows if r[0] == sh and r[1] == s]) for s in SEEDS]
        worst = max(worst, max(m) - min(m))
    L.append(f"[Q3] {name}: largest gap between passes' mean positions inside one shard: {worst:.3f}")
    terc = collections.defaultdict(lambda: [0, 0])
    for sh, s, rel, ok in pos_rows:
        t = min(2, int(rel * 3))
        terc[(t, s)][0] += ok
        terc[(t, s)][1] += 1
    L.append(f"[Q3] {name}: rate by third of the shard file (first / middle / last), per pass: " + "; ".join(
        f"{s} " + " / ".join(f"{100 * terc[(t, s)][0] / terc[(t, s)][1]:.2f}" for t in range(3)) for s in SEEDS))
    return L


def record_group_lines(name, label, R):
    L = [f"[Q3] {name} by {label} (records): pass effects overall (rate minus episode means, points) "
         + ", ".join(f"{s} {100 * R['effect'][j]:+.2f}" for j, s in enumerate(SEEDS))
         + "; same effect in every group? " + "; ".join(
             f"{s}: chi-square {R['chi'][j][0]:.1f} on df {R['chi'][j][1]} (p {fmt_p(R['chi'][j][2])})"
             for j, s in enumerate(SEEDS))]
    for r in R["rows"]:
        L.append(f"    {r['group'][:62]:62s} records " + "/".join(str(n) for n in r["n"]) + "  rates "
                 + " / ".join(f"{100 * x:6.2f}" for x in r["rate"]) + "  effects "
                 + " / ".join(f"{100 * x:+6.2f}" for x in r["effect"]))
    return L


def shard_table(name, info):
    L = [f"[Q3] {name}: shards (log, node of the final attempt, GPU and bus id, attempts in the ledger and their nodes, "
         f"lines from earlier attempts, start UTC, order seed)"]
    for sh, v in sorted(info.items()):
        L.append(f"    shard {sh:2d}: {v['log']}, {v['node']} (from {v['node_source']}), {v['gpu']} {v['bus']}, attempts {v['attempts']} "
                 f"{v['attempt_nodes']}, earlier lines {v['resumed_lines']}, start "
                 f"{v['start'].strftime('%Y-%m-%dT%H:%M') if v['start'] else 'unknown'}, order seed {v['order_seed']}")
    return L


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=DEFAULT_ROOT)
    a = ap.parse_args(argv)
    root = Path(a.root)
    subset_path = EXP / "2026-10-27-proxy-calibration/results/full-benchmark/full-subset.json"
    if PA.sha(subset_path) != PA.SUBSET_SHA:
        print("REFUSED: full-subset.json sha256 differs")
        return 3
    subset = json.loads(subset_path.read_text())
    ledger = read_ledger(HERE.parents[2] / "compute" / "nautilus-job-times.csv")
    print("[one training seed per model; 3 passes of the same trained model each; every cause below is a lead unless "
          "the code or the records show it]")
    data = {}
    failed = []
    for mask, cfg, kind, rel in CHECKPOINTS:
        name = f"{mask} {cfg}"
        d = str(root / rel)
        try:
            shards, pin = load_stage2(d) if kind == "stage2" else load_pods16(d)
            keys, X, attr, info, pos_rows, recs = build(mask, cfg, shards, subset, ledger)
        except (Refused, PA.Refused) as e:
            print(f"[gate] {name}: NOT READ: {e}")
            failed.append(name)
            continue
        ok, got, want, where = gate(mask, cfg, X)
        commits = sorted({m for v in shards.values() for m in re.findall(r"SRC_GIT_COMMIT=(\w+)", v[1])})
        print(f"[gate] {name}: source commit(s) of the selected logs {', '.join(c[:7] for c in commits)}")
        print(f"[gate] {name}: pin {pin[:8]}, {len(keys)} episodes x 3 passes; recount " + " / ".join(got)
              + f"; logged ({where}) " + " / ".join(want) + f": {'equal' if ok else 'DIFFERENT'}")
        if not ok:
            failed.append(name)
            continue
        data[name] = (keys, X, attr, info, pos_rows, recs)
    if failed:
        print("[gate] stopped for: " + ", ".join(failed))
    print()
    print("=== Q1: spread against sampling alone")
    S = {}
    for name, (keys, X, attr, info, pos_rows, recs) in data.items():
        S[name] = spread(X)
        for line in q1_lines(name, S[name]):
            print(line)
    print()
    print("=== Q3: where the disagreement sits")
    groupings = ("category", "suite", "suite x category", "task")
    rgroupings = ("shard", "node", "card", "attempt", "pod start date", "third of the shard file")
    G = {}
    rtests = []
    for name, (keys, X, attr, info, pos_rows, recs) in data.items():
        for line in shard_table(name, info):
            print(line)
        for line in position_lines(name, pos_rows):
            print(line)
        for label in groupings:
            G[(name, label)] = by_group(X, attr[label])
            for line in group_lines(name, label, G[(name, label)], full=label in ("category", "suite")):
                print(line)
        for label in rgroupings:
            R = record_groups(X, recs, label)
            rtests += [(name, label, SEEDS[j], c[2]) for j, c in R["chi"].items() if c[1] > 0]
            for line in record_group_lines(name, label, R):
                print(line)
        task = G[(name, "task")]
        best = sorted(task["rows"], key=lambda r: -r["Q"])[:5]
        print(f"[Q3] {name}: tasks with the largest Q: " + "; ".join(
            f"{r['group']} n {r['n']} rates " + "/".join(f"{100 * x:.1f}" for x in r["rate"]) + f" Q {r['Q']:.1f}"
            for r in best))
        print()
    unknown = sum(1 for name, d in data.items() for v in d[3].values() if v["node"] == "unknown")
    print(f"[Q3] final attempts whose node is in neither the ledger nor a pod JSON: {unknown} of "
          f"{sum(len(d[3]) for d in data.values())} shards")
    low = [t for t in rtests if t[3] < THRESH]
    print(f"[Q3] record-level groupings (shard, node, card, attempt, pod start date, third of the shard file), all "
          f"checkpoints: {len(rtests)} chi-square tests of 'same pass effect in every group', {len(low)} with p < "
          f"{THRESH} (about {THRESH * len(rtests):.1f} expected by chance alone): "
          + ("; ".join(f"{n} by {lab}, pass {s}, p {fmt_p(p)}" for n, lab, s, p in low) or "none"))
    print()
    print("=== Q4: the pattern across checkpoints")
    for name, s in S.items():
        order = sorted(SEEDS, key=lambda x: -s["rate"][SEEDS.index(x)])
        print(f"[Q4] {name:30s} rates " + " / ".join(pct(x) for x in s["rate"]) + f"  SD {pct(s['sd_obs'])}  "
              f"SD/NullB {s['ratio_B']:.2f}  Q {s['Q']:.1f}  perm p {fmt_p(s['p_perm'])}  best-to-worst pass "
              + " > ".join(map(str, order)) + f"  task-level het {G[(name, 'task')]['het']:.1f} on df "
              f"{2 * (G[(name, 'task')]['groups_mixed'] - 1)}  category-level het {G[(name, 'category')]['het']:.1f} "
              f"on df {2 * (G[(name, 'category')]['groups_mixed'] - 1)}")
    names = list(data)
    fam = {"the four first-frame checkpoints": [n for n in names if n.startswith("first-frame")],
           "the three joint checkpoints holding DINOv3": [n for n in names if n.startswith("joint dinov3")]}

    def ranges(val):
        pairs = [(x, y) for i, x in enumerate(names) for y in names[i + 1:]]
        out = []
        inside = set()
        for label, members in fam.items():
            v = [val(x, y) for x, y in pairs if x in members and y in members]
            inside |= {(x, y) for x, y in pairs if x in members and y in members}
            v = [t for t in v if not math.isnan(t)]
            if v:
                out.append(f"within {label} {min(v):.2f} to {max(v):.2f}")
        v = [val(x, y) for x, y in pairs if (x, y) not in inside]
        v = [t for t in v if not math.isnan(t)]
        if v:
            out.append(f"all other pairs {min(v):.2f} to {max(v):.2f}")
        return "; ".join(out)

    for label in ("category", "task"):
        vec = {}
        for name in names:
            rows = G[(name, label)]["rows"]
            v = []
            for r in rows:
                m = sum(r["rate"]) / 3
                v += [x - m for x in r["rate"]]
            vec[name] = v
        print(f"[Q4] correlation between checkpoints of the per-{label} pass effects (each group's three pass rates "
              f"minus their mean):")
        for i, x in enumerate(names):
            print(f"    {x:30s} " + " ".join(f"{pearson(vec[x], vec[y]):6.2f}" if j != i else "     -"
                                         for j, y in enumerate(names)))
        print(f"[Q4] per-{label} correlation ranges: " + ranges(lambda x, y: pearson(vec[x], vec[y])))
    print("[Q4] episode-level: agreement of checkpoint A's pass s with checkpoint B's pass s (same evaluation seed) "
          "minus with B's other passes (mean over the 6 cross pairs), percentage points:")
    for i, x in enumerate(names):
        row = []
        for j, y in enumerate(names):
            if i == j:
                row.append("     -")
                continue
            if data[x][0] != data[y][0]:
                row.append("   n/a")
                continue
            A, B = data[x][1], data[y][1]
            same = np.mean([(A[:, k] == B[:, k]).mean() for k in range(3)])
            cross = np.mean([(A[:, k] == B[:, m]).mean() for k in range(3) for m in range(3) if k != m])
            row.append(f"{100 * (same - cross):6.2f}")
        print(f"    {x:30s} " + " ".join(row))
    print("    column order: " + ", ".join(names))

    def excess(x, y):
        if data[x][0] != data[y][0]:
            return float("nan")
        A, B = data[x][1], data[y][1]
        same = np.mean([(A[:, k] == B[:, k]).mean() for k in range(3)])
        cross = np.mean([(A[:, k] == B[:, m]).mean() for k in range(3) for m in range(3) if k != m])
        return 100 * (same - cross)

    print("[Q4] episode-level same-seed agreement excess ranges (points): " + ranges(excess))
    return 3 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
