"""Pass-to-pass spread of LIBERO-Plus success for 3 passes (evaluation seeds 41, 42, 43) of the same trained model.

Read-only look of experiments/2026-12-10-lp-pass-spread (PLAN.md and its amendment). Reads the raw records already saved
in the main checkout, recounts every pass against the rate the LOG or README records (read from those files at run time,
at the named lines), then prints every number NOTE.md uses:
Q1 spread against sampling alone (Null A: one common rate; Null B: each episode its own probability, the three passes
exchangeable within an episode; the variance ratio, which is Cochran's Q / 2 and averages 1 under Null B; Cochran's Q
with a chi-square and a permutation p-value, McNemar per pair, agreement), Q3 where the disagreement sits (category,
suite, task, with each task's mixed episodes; shard, node, card, attempt, pod start date and position within the shard,
tested on records by permutation), Q4 the same side by side across checkpoints. Added after the records were open
(PLAN amendment): clean LIBERO passes, failures against the step limit, means and per-seed differences.

Usage: /opt/homebrew/bin/python3.11 -I analysis/pass_spread.py [--root MAIN_CHECKOUT/world-model-stacking-encoders]
"""
import argparse
import collections
import csv
import datetime
import glob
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
N_PERM_REC = 1000
THRESH = 0.01
DEFAULT_ROOT = "/Users/michaelr808/Desktop/research/research26-27/world-model-stacking-encoders"
LP_SUFFIX = re.compile(r"_(?:(?:table|tb|view|light|add|language)_(?=[-\d])|(?:moved_)?level\d)")
MAX_STEPS = {"libero_spatial": 400, "libero_object": 400, "libero_goal": 400, "libero_10": 700}
NUM_STEPS_WAIT = 30

S2 = "experiments/2026-11-15-pretrained-start-pairings"
FFM = "experiments/2026-11-30-action-first-frame-mask"
FFP = "experiments/2026-12-04-first-frame-mask-pair"

CHECKPOINTS = [
    ("joint", "none", "stage2", f"{S2}/results/lp/none-s0"),
    ("joint", "dinov3", "stage2", f"{S2}/results/lp/dinov3-s0"),
    ("joint", "c-radiov4", "stage2", f"{S2}/results/lp/c-radiov4-s0"),
    ("joint", "dinov3+c-radiov4", "stage2", f"{S2}/results/lp/dinov3-c-radiov4-s0"),
    ("joint", "siglip2", "stage2", f"{S2}/results/lp/siglip2-s0"),
    ("joint", "dinov3+siglip2", "stage2", f"{S2}/results/lp/dinov3-siglip2-s0"),
    ("first-frame", "none", "pods16", f"{FFM}/results/lp/none-s0"),
    ("first-frame", "dinov3", "pods16", f"{FFM}/results/lp/dinov3-s0"),
    ("first-frame", "c-radiov4", "pods16", f"{FFM}/results/lp/c-radiov4-s0"),
    ("first-frame", "dinov3+c-radiov4", "pods16", f"{FFP}/results/lp/final16"),
]

LOGGED = {
    ("joint", "none"): (f"{S2}/LOG.md", 993, "y_paren", "none"),
    ("joint", "dinov3"): (f"{S2}/LOG.md", 993, "y_paren", "dinov3"),
    ("joint", "c-radiov4"): (f"{S2}/LOG.md", 993, "y_paren", "c-radiov4"),
    ("joint", "siglip2"): (f"{S2}/LOG.md", 993, "y_paren", "siglip2"),
    ("joint", "dinov3+c-radiov4"): (f"{S2}/LOG.md", 1044, "seed_colon", "dinov3+c-radiov4"),
    ("joint", "dinov3+siglip2"): (f"{S2}/LOG.md", 1045, "seed_colon", "dinov3+siglip2"),
    ("first-frame", "none"): (f"{FFM}/LOG.md", 380, "table", "none"),
    ("first-frame", "dinov3"): (f"{FFM}/LOG.md", 381, "table", "dinov3"),
    ("first-frame", "c-radiov4"): (f"{FFM}/LOG.md", 382, "table", "c-radiov4"),
    ("first-frame", "dinov3+c-radiov4"): (f"{FFP}/README.md", 18, "readme_lp", "pair"),
}

CLEAN = [
    ("first-frame", "none", f"{FFM}/results"),
    ("first-frame", "dinov3", f"{FFM}/results"),
    ("first-frame", "c-radiov4", f"{FFM}/results"),
    ("first-frame", "dinov3+c-radiov4", f"{FFP}/results"),
]
CLEAN_LOGGED = {
    "none": (f"{FFP}/README.md", 17, "readme_clean", "none"),
    "dinov3": (f"{FFP}/README.md", 15, "readme_clean", "dinov3"),
    "c-radiov4": (f"{FFP}/README.md", 16, "readme_clean", "c-radiov4"),
    "dinov3+c-radiov4": (f"{FFP}/README.md", 14, "readme_clean", "pair"),
}
CLEAN_LOGGED_SINGLE = {
    "none": {41: (f"{FFM}/LOG.md", 200, "none:"), 42: (f"{FFM}/LOG.md", 260, "none:"),
             43: (f"{FFM}/LOG.md", 241, "B_43(none)")},
    "dinov3": {41: (f"{FFM}/LOG.md", 201, "dinov3:"), 42: (f"{FFM}/LOG.md", 276, "B_42(dinov3)"),
               43: (f"{FFM}/LOG.md", 292, "B_43(dinov3)")},
    "c-radiov4": {41: (f"{FFM}/LOG.md", 231, "B_41(c-radiov4)"), 42: (f"{FFM}/LOG.md", 261, "c-radiov4:"),
                  43: (f"{FFM}/LOG.md", 284, "B_43(c-radiov4)")},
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
# The logged rates, read from the LOG or README at run time
# ---------------------------------------------------------------------------

def parse_logged(text, style, token):
    """The three per-pass rates (strings, as written) of one checkpoint from one LOG or README line; Refused unless the
    line holds exactly one match. Styles: y_paren ("\x60cfg\x60 Y (r41 / r42 / r43; SD)"), seed_colon ("\x60cfg\x60 seed 0 ...
    41: n [/ 10,030] = r41; 42: n = r42; 43: n = r43"), table ("| cfg | pin | n = r41 | n = r42 | n = r43 |"),
    readme_lp / readme_clean ("lp cfg: pass 41 r41 (...), pass 42 r42 (...), pass 43 r43 (...)")."""
    t = re.escape(token)
    if style == "y_paren":
        pat = r"\x60" + t + r"\x60 [\d.]+ \(([\d.]+) / ([\d.]+) / ([\d.]+);"
    elif style == "seed_colon":
        if f"\x60{token}\x60 seed 0" not in text:
            raise Refused(f"line does not name \x60{token}\x60 seed 0")
        pat = r"41: [\d,]+(?: / 10,030)? = ([\d.]+); 42: [\d,]+ = ([\d.]+); 43: [\d,]+ = ([\d.]+)"
    elif style == "table":
        pat = r"^\s*\| " + t + r" \| \w+ \| [\d,]+ = ([\d.]+) \| [\d,]+ = ([\d.]+) \| [\d,]+ = ([\d.]+) \|"
    elif style in ("readme_lp", "readme_clean"):
        pat = "^" + style.split("_")[1] + " " + t + r": pass 41 ([\d.]+) \(.*?pass 42 ([\d.]+) \(.*?pass 43 ([\d.]+) \("
    else:
        raise Refused(f"unknown style {style}")
    m = re.findall(pat, text)
    if len(m) != 1 or len(m[0]) != 3:
        raise Refused(f"{len(m)} matches of the {style} pattern for {token}")
    return tuple(m[0])


def parse_single(text, token):
    """One clean rate from a mask LOG line: the first "<rate> (<n>/2,000)" after the token."""
    i = text.find(token)
    if i < 0:
        raise Refused(f"token {token} not on the line")
    m = re.search(r"([\d.]+) \([\d,]+/2,000\)", text[i:])
    if not m:
        raise Refused(f"no '<rate> (<n>/2,000)' after {token}")
    return m.group(1)


def read_line(rel, line):
    lines = (EXP.parent / rel).read_text(encoding="utf-8").split("\n")
    if line > len(lines):
        raise Refused(f"{rel} has no line {line}")
    return lines[line - 1]


def same_rate(value, logged):
    """value (a fraction in [0, 1]) printed in percent to the logged string's decimals equals the logged string."""
    d = len(logged.split(".")[1]) if "." in logged else 0
    return f"{100 * value:.{d}f}" == logged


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
    """Every Q1 number for one checkpoint, X an (N, 3) 0/1 array with columns in SEEDS order.
    Null B: given each episode's count k, the three pass totals T_j each have variance v = sum k (3 - k) / 9 and sum to a
    constant, so the sample variance of the three rates has expectation 1.5 v / N^2 (not v / N^2). sd3_nullB is its root,
    the expected sample SD of three passes in the root-mean-square sense; ratio_B = observed SD / sd3_nullB, and its
    square, var_ratio_B = Cochran's Q / 2, averages 1 under Null B. Null A (three independent passes at one common rate
    p): the sample variance has expectation p (1 - p) / N, sd3_nullA its root."""
    X = np.asarray(X, dtype=np.int64)
    N = X.shape[0]
    T = X.sum(0)
    r = T / N
    k = X.sum(1)
    p = float(r.mean())
    var_obs = float(np.var(r, ddof=1))
    v = float((k * (3 - k)).sum()) / 9
    e_var_b = 1.5 * v / N ** 2
    e_var_a = p * (1 - p) / N
    q, p_perm = perm_q(X)
    out = {"N": N, "succ": [int(t) for t in T], "rate": [float(x) for x in r], "mean": p,
           "range": float(r.max() - r.min()), "sd_obs": math.sqrt(var_obs),
           "sd_pass_nullB": math.sqrt(v) / N, "sd3_nullA": math.sqrt(e_var_a), "sd3_nullB": math.sqrt(e_var_b),
           "ratio_A": math.sqrt(var_obs / e_var_a) if e_var_a else float("nan"),
           "ratio_B": math.sqrt(var_obs / e_var_b) if e_var_b else float("nan"),
           "var_ratio_A": var_obs / e_var_a if e_var_a else float("nan"),
           "var_ratio_B": var_obs / e_var_b if e_var_b else float("nan"),
           "Q": q, "p_chi2": chi2_sf(q, 2), "p_perm": p_perm, "k_counts": [int((k == i).sum()) for i in range(4)]}
    out["agree3"] = float(((k == 0) | (k == 3)).mean())
    out["agree3_nullA"] = p ** 3 + (1 - p) ** 3
    out["pairs"] = {}
    for a, b in PAIRS:
        ia, ib = SEEDS.index(a), SEEDS.index(b)
        nab = int(((X[:, ia] == 1) & (X[:, ib] == 0)).sum())
        nba = int(((X[:, ia] == 0) & (X[:, ib] == 1)).sum())
        out["pairs"][(a, b)] = {"n_ab": nab, "n_ba": nba, "p": binom_two_sided(nab, nba),
                                "z": (nab - nba) / math.sqrt(nab + nba) if nab + nba else 0.0}
    return out


def shuffle_within(X, rng):
    """Null B draw: the three outcomes of every episode in a random order."""
    return np.take_along_axis(X, np.argsort(rng.random(X.shape), axis=1), axis=1)


def by_group(X, groups, n_perm=N_PERM_REC, seed=PERM_SEED):
    """Episode-level groups (category, suite, task). Per group: n, mixed episodes (k = 1 or 2), pass rates, Cochran's Q
    and its chi-square p, net wins per pass pair. Heterogeneity: sum of the groups' Q minus the overall Q (is the pass
    effect the same in every group?), against chi-square with 2 x (groups with mixed episodes - 1) degrees of freedom and
    against its permutation distribution (outcomes shuffled within episodes, n_perm times)."""
    X = np.asarray(X, dtype=np.int64)
    groups = np.asarray(groups, dtype=object)
    labels = sorted(set(groups.tolist()), key=lambda v: str(v))
    gi = np.array([labels.index(g) for g in groups.tolist()])
    rows = []
    for li, g in enumerate(labels):
        Xg = X[gi == li]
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
    k = X.sum(1)
    den_g = np.bincount(gi, weights=3 * k - k * k, minlength=len(labels))

    def het_of(Y):
        T = np.stack([np.bincount(gi, weights=Y[:, j], minlength=len(labels)) for j in range(3)], 1)
        num = 3 * (T * T).sum(1) - T.sum(1) ** 2
        qg = np.where(den_g > 0, 2 * num / np.where(den_g > 0, den_g, 1), 0.0)
        return float(qg.sum() - cochran_q(Y))

    het = het_of(X)
    rng = np.random.default_rng(seed)
    sims = np.array([het_of(shuffle_within(X, rng)) for _ in range(n_perm)])
    return {"rows": rows, "groups": len(rows), "groups_mixed": g_eff, "Qsum": sum(r["Q"] for r in rows), "het": het,
            "p_het": chi2_sf(max(het, 0.0), 2 * (g_eff - 1)) if g_eff > 1 else 1.0,
            "p_het_perm": (1 + int((sims >= het - 1e-9).sum())) / (1 + n_perm), "het_null_mean": float(sims.mean()),
            "n_p_below": sum(1 for r in rows if r["mixed"] and r["p"] < THRESH)}


def rec_arrays(recs, label):
    labels = sorted({str(r[label]) for r in recs}, key=lambda g: (0, int(g), "") if g.isdigit() else (1, 0, g))
    li = {g: i for i, g in enumerate(labels)}
    ep = np.array([r["ep"] for r in recs])
    pj = np.array([r["pass"] for r in recs])
    g = np.array([li[str(r[label])] for r in recs])
    return labels, ep, pj, g


def rec_stat(xrec, k, ep, pj, g, G):
    """Pass-by-group interaction on records. Residual of a record = its outcome minus its episode's mean over the 3
    passes (x - k / 3), variance (k / 3)(1 - k / 3) under Null B. Per group and pass: residual sum S, records n, variance
    V. Expected S = n (e_j + m_g), with e_j the pass's overall effect and m_g the group's shift common to all passes (a
    slow node lowering every pass alike goes into m_g, not into the statistic). Statistic: sum of (S - expected)^2 / V."""
    res = xrec - k[ep] / 3
    a = (k[ep] / 3) * (1 - k[ep] / 3)
    idx = g * 3 + pj
    S = np.bincount(idx, weights=res, minlength=3 * G).reshape(G, 3)
    n = np.bincount(idx, minlength=3 * G).reshape(G, 3).astype(float)
    V = np.bincount(idx, weights=a, minlength=3 * G).reshape(G, 3)
    e = S.sum(0) / np.maximum(n.sum(0), 1)
    m = (S.sum(1) - (n * e).sum(1)) / np.maximum(n.sum(1), 1)
    expct = n * (e[None, :] + m[:, None])
    ok = V > 0
    stat = float((((S - expct) ** 2)[ok] / V[ok]).sum())
    return stat, S, n, e, m


def record_groups(X, recs, label, n_perm=N_PERM_REC, seed=PERM_SEED):
    """Record-level grouping (shard, node, card, attempt, date, position). Prints per group and pass the records, rate
    and effect (mean residual), and the group's common shift; tests the pass-by-group interaction against two
    permutation nulls, both n_perm draws with a fixed seed: (1) outcomes shuffled within every episode (Null B), (2) group
    labels shuffled among the records of each pass (keeps the real pass effects, removes any group structure). The
    chi-square reference has 2 x (groups - 1) degrees of freedom; the permutation means show how well it fits."""
    X = np.asarray(X, dtype=np.int64)
    k = X.sum(1)
    labels, ep, pj, g = rec_arrays(recs, label)
    G = len(labels)
    xrec = X[ep, pj].astype(float)
    stat, S, n, e, m = rec_stat(xrec, k, ep, pj, g, G)
    rng = np.random.default_rng(seed)
    s1 = np.empty(n_perm)
    s2 = np.empty(n_perm)
    for b in range(n_perm):
        Y = shuffle_within(X, rng)
        s1[b] = rec_stat(Y[ep, pj].astype(float), k, ep, pj, g, G)[0]
        g2 = g.copy()
        for j in range(3):
            sel = np.where(pj == j)[0]
            g2[sel] = g[sel][rng.permutation(len(sel))]
        s2[b] = rec_stat(xrec, k, ep, pj, g2, G)[0]
    rows = []
    for i, lab in enumerate(labels):
        rows.append({"group": lab, "n": [int(x) for x in n[i]],
                     "rate": [float(xrec[(g == i) & (pj == j)].mean()) if n[i, j] else float("nan") for j in range(3)],
                     "effect": [float(S[i, j] / n[i, j]) if n[i, j] else float("nan") for j in range(3)],
                     "shift": float(m[i])})
    return {"rows": rows, "effect": [float(x) for x in e], "stat": stat, "df": 2 * (G - 1), "groups": G,
            "p_within": (1 + int((s1 >= stat - 1e-9).sum())) / (1 + n_perm),
            "p_labels": (1 + int((s2 >= stat - 1e-9).sum())) / (1 + n_perm),
            "mean_within": float(s1.mean()), "mean_labels": float(s2.mean())}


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
            e[s] = (int(r["success"]), sh, rel, i, int(r["steps"]))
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
            ok, sh, rel, line, steps = out[k][s]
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
            recs.append({"ep": ei, "pass": j, "ok": ok, "shard": sh, "node": node, "card": card, "steps": steps,
                         "suite": k[0],
                         "attempt": "earlier attempt of a resumed shard" if early else "final attempt",
                         "pod start date": date, "third of the shard file": ["first", "middle", "last"][min(2, int(rel * 3))]})
    return keys, X, attr, info, pos_rows, recs


def load_clean(base, cfg):
    """The three clean LIBERO passes of one first-frame checkpoint: clean-e<seed>/stacking-encoders-afm-clean-<cfgk>-s0-
    e<seed>-*.log, each a pod log checked as part_a_reading.parse_log checks it; shards 0..3 once per pass; benchmark
    libero, the checkpoint's config, training seed 0, the pass's evaluation seed; 500 records per suite and 2,000 per pass,
    one per (suite, episode_id), the same keys in all three passes; one model pin. Returns (keys, X, tasks, steps)."""
    out, pins = {}, set()
    for s in SEEDS:
        files = sorted(glob.glob(os.path.join(base, f"clean-e{s}", f"stacking-encoders-afm-clean-{cfgk(cfg)}-s0-e{s}-*.log")))
        shards = []
        for f in files:
            blocks, p, _ = PA.parse_log(Path(f).read_text(encoding="utf-8"), f)
            pins |= p
            for name, lines in blocks:
                m = re.search(r"shard(\d+)of4", name)
                if not m:
                    raise Refused(f"{f}: block {name} is not a shard of 4")
                shards.append(int(m.group(1)))
                for ln in lines:
                    r = json.loads(ln)
                    if r.get("benchmark") != "libero" or r.get("timing_only") or r["config"] != cfg \
                            or int(r["train_seed"]) != 0 or int(r["eval_seed"]) != s:
                        raise Refused(f"{f}: an unexpected record {r.get('benchmark')} {r.get('config')} {r.get('eval_seed')}")
                    key = (r["suite"], int(r["episode_id"]))
                    if (key, s) in out:
                        raise Refused(f"{f}: {key} seed {s} twice")
                    out[(key, s)] = (int(r["success"]), int(r["steps"]))
        if sorted(shards) != [0, 1, 2, 3]:
            raise Refused(f"clean {cfg} seed {s}: shards {sorted(shards)}, need 0..3 once each")
    if len(pins) != 1:
        raise Refused(f"clean {cfg}: model pins {sorted(pins)}, need one")
    keysets = [{k for k, s in out if s == t} for t in SEEDS]
    if any(ks != keysets[0] for ks in keysets) or len(keysets[0]) != 2000:
        raise Refused(f"clean {cfg}: key sets differ between passes or are not 2,000")
    keys = sorted(keysets[0])
    if collections.Counter(k[0] for k in keys) != collections.Counter({s: 500 for s in MAX_STEPS}):
        raise Refused(f"clean {cfg}: not 500 per suite")
    X = np.array([[out[(k, s)][0] for s in SEEDS] for k in keys], dtype=np.int64)
    steps = [(k[0], out[(k, s)][0], out[(k, s)][1]) for k in keys for s in SEEDS]
    return keys, X, [f"{k[0]}/task {k[1] // 1000}" for k in keys], steps, next(iter(pins))


def clean_rate(keys, X, j):
    """Four-suite average of one pass (each suite's successes over its 500)."""
    suites = sorted(MAX_STEPS)
    col = X[:, j]
    return sum(col[[i for i, k in enumerate(keys) if k[0] == s]].mean() for s in suites) / 4


def step_limit_counts(rows):
    """rows: (suite, success, steps). Failures that ran to the step limit (steps = limit + 30 wait steps, as run_episode
    counts them) and failures that ended earlier; successes at the limit."""
    c = collections.Counter()
    for suite, ok, steps in rows:
        full = steps == MAX_STEPS[suite] + NUM_STEPS_WAIT
        c[("success" if ok else "failure", "at the limit" if full else "before the limit")] += 1
    return c


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def pct(x):
    return f"{100 * x:.3f}"


def fmt_p(p):
    return f"{p:.3g}"


def q1_lines(name, s):
    L = [f"[Q1] {name}: N {s['N']}; successes {s['succ'][0]} / {s['succ'][1]} / {s['succ'][2]}; rates "
         + " / ".join(pct(x) for x in s["rate"]) + f"; mean of the three {pct(s['mean'])}; range {pct(s['range'])} "
         f"points; sample SD of the three rates {pct(s['sd_obs'])} points",
         f"[Q1] {name}: expected sample SD of three passes (root mean square): Null A (one common rate) "
         f"{pct(s['sd3_nullA'])} points, Null B (own probability per episode) {pct(s['sd3_nullB'])} points (one pass "
         f"alone under Null B: {pct(s['sd_pass_nullB'])}); observed SD over the expected SD: Null A {s['ratio_A']:.2f}, "
         f"Null B {s['ratio_B']:.2f}; variance ratio (its square; averages 1 under the null) Null A "
         f"{s['var_ratio_A']:.2f}, Null B {s['var_ratio_B']:.2f} (= Cochran's Q / 2)",
         f"[Q1] {name}: Cochran's Q {s['Q']:.2f} (df 2): chi-square p {fmt_p(s['p_chi2'])}, permutation p "
         f"{fmt_p(s['p_perm'])} ({N_PERM} shuffles, seed {PERM_SEED}); larger than sampling alone (perm p < {THRESH}): "
         f"{'yes' if s['p_perm'] < THRESH else 'no'}",
         f"[Q1] {name}: episodes by successes over the 3 passes (0/1/2/3): " + " / ".join(map(str, s["k_counts"]))
         + f"; all three agree {pct(s['agree3'])} percent (Null A {pct(s['agree3_nullA'])})"]
    for (a, b), v in s["pairs"].items():
        L.append(f"[Q1] {name}: pair {a}-{b}: success in {a} only {v['n_ab']}, in {b} only {v['n_ba']}, McNemar p "
                 f"{fmt_p(v['p'])}, z {v['z']:.2f}")
    return L


def group_lines(name, label, G, full=True):
    L = [f"[Q3] {name} by {label}: {G['groups']} groups ({G['groups_mixed']} with mixed episodes); sum of group Q "
         f"{G['Qsum']:.1f}; heterogeneity (sum minus overall Q) {G['het']:.1f}, chi-square reference df "
         f"{2 * (G['groups_mixed'] - 1)} (p {fmt_p(G['p_het'])}), permutation mean under Null B {G['het_null_mean']:.1f} "
         f"(p {fmt_p(G['p_het_perm'])}, {N_PERM_REC} shuffles); groups with Q p < {THRESH}: {G['n_p_below']} of "
         f"{G['groups_mixed']}"]
    not_reached = [r for r in G["rows"] if not (r["mixed"] and r["p"] < THRESH)]
    if label in ("category", "suite"):
        L.append(f"[Q3] {name} by {label}: groups whose Q does not reach p < {THRESH}: "
                 + ("; ".join(f"{r['group']} (Q {r['Q']:.2f}, p {fmt_p(r['p'])})" for r in not_reached) or "none"))
    if full:
        for r in G["rows"]:
            d = "; ".join(f"{a}-{b} {r['d'][(a, b)][0] - r['d'][(a, b)][1]:+d} of {sum(r['d'][(a, b)])}"
                          for a, b in PAIRS)
            L.append(f"    {str(r['group'])[:60]:60s} n {r['n']:5d} mixed {r['mixed']:4d}  rates " + " / ".join(
                f"{100 * x:6.2f}" for x in r["rate"]) + f"  Q {r['Q']:7.2f} p {fmt_p(r['p']):>9s}  net wins {d}")
    return L


def task_lines(name, G):
    rows = G["rows"]
    sig = [r for r in rows if r["mixed"] and r["p"] < THRESH]
    best = sorted(rows, key=lambda r: -r["Q"])[:5]
    L = [f"[Q3] {name}: tasks with Q p < {THRESH}: {len(sig)} of {G['groups_mixed']}; their mixed episodes (k = 1 or 2) "
         f"range {min((r['mixed'] for r in sig), default=0)} to {max((r['mixed'] for r in sig), default=0)} (all tasks: "
         f"{min(r['mixed'] for r in rows)} to {max(r['mixed'] for r in rows)})",
         f"[Q3] {name}: tasks with the largest Q: " + "; ".join(
             f"{r['group']} n {r['n']} mixed {r['mixed']} rates " + "/".join(f"{100 * x:.1f}" for x in r["rate"])
             + f" Q {r['Q']:.1f}" for r in best)]
    return L


def record_group_lines(name, label, R):
    L = [f"[Q3] {name} by {label} (records, {R['groups']} groups): pass effects overall (rate minus episode means, "
         f"points) " + ", ".join(f"{s} {100 * R['effect'][j]:+.2f}" for j, s in enumerate(SEEDS))
         + f"; pass-by-group interaction {R['stat']:.1f} (chi-square reference df {R['df']}); calibration: mean "
         f"{R['mean_within']:.1f} with outcomes shuffled within episodes (p {fmt_p(R['p_within'])}), mean "
         f"{R['mean_labels']:.1f} with group labels shuffled within each pass (p {fmt_p(R['p_labels'])}); "
         f"{N_PERM_REC} draws each, seed {PERM_SEED}"]
    for r in R["rows"]:
        L.append(f"    {r['group'][:62]:62s} records " + "/".join(str(n) for n in r["n"]) + "  rates "
                 + " / ".join(f"{100 * x:6.2f}" for x in r["rate"]) + "  effects "
                 + " / ".join(f"{100 * x:+6.2f}" for x in r["effect"]) + f"  common shift {100 * r['shift']:+6.2f}")
    return L


def shard_table(name, info):
    L = [f"[Q3] {name}: shards (log, node of the final attempt, GPU and bus id, attempts in the ledger and their nodes, "
         f"lines from earlier attempts, start UTC, order seed)"]
    for sh, v in sorted(info.items()):
        L.append(f"    shard {sh:2d}: {v['log']}, {v['node']} (from {v['node_source']}), {v['gpu']} {v['bus']}, attempts "
                 f"{v['attempts']} {v['attempt_nodes']}, earlier lines {v['resumed_lines']}, start "
                 f"{v['start'].strftime('%Y-%m-%dT%H:%M') if v['start'] else 'unknown'}, order seed {v['order_seed']}")
    return L


def position_lines(name, pos_rows):
    by = collections.defaultdict(list)
    per = collections.Counter()
    tot = collections.Counter()
    for sh, s, rel, ok in pos_rows:
        by[s].append(rel)
        per[(sh, s)] += 1
        tot[sh] += 1
    L = [f"[Q3] {name}: mean relative position of each pass's records in its shard file (0 first, 1 last): "
         + ", ".join(f"{s} {np.mean(by[s]):.3f}" for s in SEEDS)]
    worst = 0.0
    for sh in sorted(tot):
        m = [np.mean([r[2] for r in pos_rows if r[0] == sh and r[1] == s]) for s in SEEDS]
        worst = max(worst, max(m) - min(m))
    shares = [per[(sh, s)] / tot[sh] for sh in tot for s in SEEDS]
    L.append(f"[Q3] {name}: largest gap between passes' mean positions inside one shard: {worst:.3f}; share of a "
             f"shard's records belonging to one pass: {min(shares):.3f} to {max(shares):.3f}")
    return L


def gate_lp(mask, cfg, X):
    rel, line, style, tok = LOGGED[(mask, cfg)]
    want = parse_logged(read_line(rel, line), style, tok)
    got = [t / X.shape[0] for t in X.sum(0)]
    ok = all(same_rate(g, w) for g, w in zip(got, want))
    return ok, " / ".join(pct(g) for g in got), " / ".join(want), f"{rel} line {line}"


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
            ok, got, want, where = gate_lp(mask, cfg, X)
        except (Refused, PA.Refused) as e:
            print(f"[gate] {name}: NOT READ: {e}")
            failed.append(name)
            continue
        commits = sorted({m for v in shards.values() for m in re.findall(r"SRC_GIT_COMMIT=(\w+)", v[1])})
        print(f"[gate] {name}: source commit(s) of the selected logs {', '.join(c[:7] for c in commits)}")
        print(f"[gate] {name}: pin {pin[:8]}, {len(keys)} episodes x 3 passes; recount {got}; logged ({where}, read "
              f"now) {want}: {'equal' if ok else 'DIFFERENT'}")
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
            for line in group_lines(name, label, G[(name, label)], full=label != "suite x category"):
                print(line)
        for line in task_lines(name, G[(name, "task")]):
            print(line)
        for label in rgroupings:
            R = record_groups(X, recs, label)
            if R["groups"] > 1:
                rtests.append((name, label, R))
            for line in record_group_lines(name, label, R):
                print(line)
        print()
    unk = {name: sum(1 for v in d[3].values() if v["node"] == "unknown") for name, d in data.items()}
    print(f"[Q3] final attempts whose node is in neither the ledger nor a pod JSON (pooled as one group 'unknown'; their "
          f"card labels pool machines by bus id): {sum(unk.values())} of {sum(len(d[3]) for d in data.values())} shards; "
          + ", ".join(f"{n} {c}" for n, c in unk.items() if c))
    for col, lab in (("p_within", "outcomes shuffled within episodes"), ("p_labels", "group labels shuffled")):
        low = [(n, l, R[col]) for n, l, R in rtests if R[col] < THRESH]
        print(f"[Q3] record-level pass-by-group tests (shard, node, card, attempt, pod start date, third of the shard "
              f"file; groupings with more than one group), all checkpoints: {len(rtests)} tests, {len(low)} with p < "
              f"{THRESH} against {lab} (about {THRESH * len(rtests):.1f} expected by chance alone): "
              + ("; ".join(f"{n} by {l}, p {fmt_p(p)}" for n, l, p in low) or "none"))
    ratio = [R["mean_within"] / R["df"] for n, l, R in rtests]
    print(f"[Q3] calibration on the real records: permutation mean of the interaction over its chi-square reference df, "
          f"outcomes shuffled within episodes: {min(ratio):.2f} to {max(ratio):.2f} (median {np.median(ratio):.2f})")
    print()
    print("=== Q4: the pattern across checkpoints")
    for name, s in S.items():
        order = sorted(SEEDS, key=lambda x: -s["rate"][SEEDS.index(x)])
        print(f"[Q4] {name:30s} rates " + " / ".join(pct(x) for x in s["rate"]) + f"  SD {pct(s['sd_obs'])}  "
              f"SD / Null B {s['ratio_B']:.2f} (variance ratio {s['var_ratio_B']:.2f})  Q {s['Q']:.1f}  perm p {fmt_p(s['p_perm'])}  "
              f"best-to-worst pass " + " > ".join(map(str, order)) + f"  task-level heterogeneity "
              f"{G[(name, 'task')]['het']:.1f} (Null B permutation mean {G[(name, 'task')]['het_null_mean']:.1f}, p "
              f"{fmt_p(G[(name, 'task')]['p_het_perm'])})  category-level {G[(name, 'category')]['het']:.1f} (mean "
              f"{G[(name, 'category')]['het_null_mean']:.1f}, p {fmt_p(G[(name, 'category')]['p_het_perm'])})")
    for key, lab in (("ratio_B", "SD / Null B"), ("var_ratio_B", "variance ratio to Null B")):
        vr = {m: [S[n][key] for n in S if n.startswith(m)] for m in ("joint", "first-frame")}
        print(f"[Q4] {lab}, range: " + "; ".join(f"{m} {min(v):.2f} to {max(v):.2f}" for m, v in vr.items()))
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
            v = []
            for r in G[(name, label)]["rows"]:
                m = sum(r["rate"]) / 3
                v += [x - m for x in r["rate"]]
            vec[name] = v
        print(f"[Q4] correlation between checkpoints of the per-{label} pass effects (each group's three pass rates "
              f"minus their mean):")
        for i, x in enumerate(names):
            print(f"    {x:30s} " + " ".join(f"{pearson(vec[x], vec[y]):6.2f}" if j != i else "     -"
                                         for j, y in enumerate(names)))
        print(f"[Q4] per-{label} correlation ranges: " + ranges(lambda x, y: pearson(vec[x], vec[y])))

    def excess(x, y):
        if data[x][0] != data[y][0]:
            return float("nan")
        A, B = data[x][1], data[y][1]
        same = np.mean([(A[:, k] == B[:, k]).mean() for k in range(3)])
        cross = np.mean([(A[:, k] == B[:, m]).mean() for k in range(3) for m in range(3) if k != m])
        return 100 * (same - cross)

    print("[Q4] episode-level: agreement of checkpoint A's pass s with checkpoint B's pass s (same evaluation seed) "
          "minus with B's other passes (mean over the 6 cross pairs), percentage points:")
    for i, x in enumerate(names):
        print(f"    {x:30s} " + " ".join(f"{excess(x, y):6.2f}" if j != i else "     -" for j, y in enumerate(names)))
    print("    column order: " + ", ".join(names))
    print("[Q4] episode-level same-seed agreement excess ranges (points): " + ranges(excess))
    print()
    print("=== Added after the records were open (PLAN amendment 2026-12-10; descriptive, not in the four questions)")
    print("--- A. Clean LIBERO, three passes per checkpoint")
    clean = {}
    for mask, cfg, rel in CLEAN:
        name = f"clean {mask} {cfg}"
        try:
            keys, X, tasks, steps, pin = load_clean(str(root / rel), cfg)
            got = [clean_rate(keys, X, j) for j in range(3)]
            crel, cline, cstyle, ctok = CLEAN_LOGGED[cfg]
            want = parse_logged(read_line(crel, cline), cstyle, ctok)
            ok = all(same_rate(g, w) for g, w in zip(got, want))
            print(f"[gate] {name}: pin {pin[:8]}, {len(keys)} episodes x 3 passes; recount (four-suite average) "
                  + " / ".join(pct(g) for g in got) + f"; logged ({crel} line {cline}, read now) " + " / ".join(want)
                  + f": {'equal' if ok else 'DIFFERENT'}")
            if cfg in CLEAN_LOGGED_SINGLE:
                for j, s in enumerate(SEEDS):
                    srel, sline, stok = CLEAN_LOGGED_SINGLE[cfg][s]
                    w = parse_single(read_line(srel, sline), stok)
                    ok2 = same_rate(got[j], w)
                    ok = ok and ok2
                    print(f"[gate] {name}: pass {s} {pct(got[j])} against {srel} line {sline} {w}: "
                          f"{'equal' if ok2 else 'DIFFERENT'}")
        except (Refused, PA.Refused) as e:
            print(f"[gate] {name}: NOT READ: {e}")
            continue
        if not ok:
            print(f"[gate] {name}: stopped")
            continue
        clean[name] = (keys, X, tasks, steps)
        s = spread(X)
        for line in q1_lines(name, s):
            print(line)
        Gt = by_group(X, tasks)
        for line in group_lines(name, "task", Gt, full=True) + task_lines(name, Gt):
            print(line)
    print()
    print("--- B. Failures against the step limit (limit + 30 wait steps, rollout.py MAX_STEPS and NUM_STEPS_WAIT)")
    for name, d in data.items():
        c = step_limit_counts([(r["suite"], r["ok"], r["steps"]) for r in d[5]])
        print(f"[B] {name}: " + ", ".join(f"{a} {b} {c[(a, b)]}" for a in ("failure", "success")
                                          for b in ("at the limit", "before the limit")))
    for name, d in clean.items():
        c = step_limit_counts(d[3])
        print(f"[B] {name}: " + ", ".join(f"{a} {b} {c[(a, b)]}" for a in ("failure", "success")
                                          for b in ("at the limit", "before the limit")))
    print()
    print("--- D. Means of the three passes, and per-seed differences against the no-encoder model (descriptive)")
    for name, s in S.items():
        print(f"[D] {name}: mean of the three passes {pct(s['mean'])}")
    for name, d in clean.items():
        print(f"[D] {name}: mean of the three passes (four-suite averages) "
              f"{pct(sum(clean_rate(d[0], d[1], j) for j in range(3)) / 3)}")
    for mask in ("joint", "first-frame"):
        base = f"{mask} none"
        if base not in S:
            continue
        for cfg in ("dinov3", "c-radiov4", "dinov3+c-radiov4"):
            nm = f"{mask} {cfg}"
            if nm not in S:
                continue
            diff = [100 * (S[nm]["rate"][j] - S[base]["rate"][j]) for j in range(3)]
            print(f"[D] LIBERO-Plus {mask}: {cfg} minus none, per seed 41 / 42 / 43: " + " / ".join(f"{x:+.3f}" for x in diff)
                  + f"; mean {sum(diff) / 3:+.3f}")
    return 3 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
