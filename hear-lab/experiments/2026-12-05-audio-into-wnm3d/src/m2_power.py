#!/usr/bin/env python3
"""M2 power (PLAN.md amendment "2026-12-07: audio input and the M2 reading", part B). Python standard library only.

M2's bar (PLAN.md section 7, S3-14): intact minus ears exchanged at least 5 points of success with an exact two-sided
McNemar p below 0.05. On n paired development episodes each pair falls in one of three cells: success with intact audio
only (b), success with ears exchanged only (c), or the same outcome in both (the rest, n - b - c). With a discordant
share s (the chance that a pair is discordant) and a true difference d (intact-only minus exchanged-only chance), the
cells are a trinomial with probabilities ((s + d) / 2, (s - d) / 2, 1 - s); d must lie in [0, s].

M2 passes when the observed difference (b - c) / n is at least 0.05 AND the exact two-sided McNemar p is below 0.05,
p = min(1, 2 * P(X <= min(b, c))) for X ~ Binomial(b + c, 1/2) (p = 1 when b + c = 0). The probability of passing is
summed exactly over every (b, c) of the trinomial (no simulation, no normal approximation). The pass test itself is done
in integer arithmetic: 100 * (b - c) >= 5 * n, and p < 1/20 as 40 * sum_{i <= min(b,c)} C(b+c, i) < 2^(b+c).
Assumption (stated in the amendment): the n pairs are independent; development episodes share scenes (300 in 241).

Run: /opt/homebrew/bin/python3.11 m2_power.py
"""
import argparse
import math
from typing import Dict, List, Optional, Sequence, Tuple

BAR_POINTS = 5          # M2: at least 5 points (0.05)
ALPHA_DEN = 20          # p < 1/20 = 0.05
STEP_DEN = 200          # the search grid of true differences: multiples of 1/200 = 0.005
TARGET = 0.80

DEFAULT_N = (300, 369)
DEFAULT_SHARES = (0.10, 0.20, 0.30, 0.40)
DEFAULT_DIFFS = (0.05, 0.075, 0.10, 0.15)


def mcnemar_below_alpha(b: int, c: int) -> bool:
    """Exact two-sided McNemar p below 1/ALPHA_DEN, in integers: 2 * S / 2^m < 1/ALPHA_DEN, S = sum_{i<=k} C(m, i)."""
    if b < 0 or c < 0:
        raise ValueError("counts must be non-negative")
    m, k = b + c, min(b, c)
    if m == 0:
        return False
    s = sum(math.comb(m, i) for i in range(k + 1))
    return 2 * ALPHA_DEN * s < (1 << m)


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p as a float (for reports and tests; the pass test uses mcnemar_below_alpha)."""
    m, k = b + c, min(b, c)
    if m == 0:
        return 1.0
    s = sum(math.comb(m, i) for i in range(k + 1))
    return min(1.0, 2.0 * s / float(1 << m))


def passes(b: int, c: int, n: int) -> bool:
    """M2's bar on one outcome: (b - c) / n >= BAR_POINTS / 100 and McNemar p < 0.05."""
    if b + c > n:
        raise ValueError("b + c exceeds n")
    return 100 * (b - c) >= BAR_POINTS * n and mcnemar_below_alpha(b, c)


def pass_cells(n: int) -> List[Tuple[int, int, float]]:
    """Every (b, c) with b + c <= n that passes, with log(n! / (b! c! (n-b-c)!)). Independent of s and d."""
    lf = [math.lgamma(i + 1) for i in range(n + 1)]
    out = []
    for b in range(n + 1):
        for c in range(n - b + 1):
            if passes(b, c, n):
                out.append((b, c, lf[n] - lf[b] - lf[c] - lf[n - b - c]))
    return out


def cell_probs(s: float, d: float) -> Tuple[float, float, float]:
    if not (0.0 <= s <= 1.0):
        raise ValueError("discordant share must be in [0, 1]")
    if d < -1e-12 or d > s + 1e-12:
        raise ValueError(f"true difference {d} outside [0, discordant share {s}]")
    d = min(max(d, 0.0), s)
    return (s + d) / 2.0, (s - d) / 2.0, 1.0 - s


def pass_probability(n: int, s: float, d: float, cells: Optional[Sequence[Tuple[int, int, float]]] = None) -> float:
    """Exact P(M2 passes) under the trinomial ((s+d)/2, (s-d)/2, 1-s), summed over the passing cells."""
    p10, p01, pr = cell_probs(s, d)
    cells = pass_cells(n) if cells is None else cells
    lp = [math.log(p) if p > 0 else None for p in (p10, p01, pr)]
    total = 0.0
    for b, c, lcoef in cells:
        r = n - b - c
        t = lcoef
        for k, lpk in ((b, lp[0]), (c, lp[1]), (r, lp[2])):
            if k == 0:
                continue
            if lpk is None:
                t = None
                break
            t += k * lpk
        if t is not None:
            total += math.exp(t)
    return total


def smallest_difference(n: int, s: float, target: float = TARGET,
                        cells: Optional[Sequence[Tuple[int, int, float]]] = None) -> Optional[float]:
    """The smallest true difference on the 0.005 grid (0.005 to s) whose pass probability is at least target, or None."""
    cells = pass_cells(n) if cells is None else cells
    kmax = int(math.floor(s * STEP_DEN + 1e-9))
    for k in range(1, kmax + 1):
        if pass_probability(n, s, k / STEP_DEN, cells) >= target:
            return k / STEP_DEN
    return None


def table(ns: Sequence[int] = DEFAULT_N, shares: Sequence[float] = DEFAULT_SHARES,
          diffs: Sequence[float] = DEFAULT_DIFFS) -> Dict:
    out = {}
    for n in ns:
        cells = pass_cells(n)
        rows = {}
        for s in shares:
            rows[s] = {"pass": {d: (pass_probability(n, s, d, cells) if d <= s + 1e-12 else None) for d in diffs},
                       "smallest_d_for_target": smallest_difference(n, s, TARGET, cells)}
        out[n] = {"min_net_pairs": math.ceil(BAR_POINTS * n / 100), "rows": rows}
    return out


def render(t: Dict, diffs: Sequence[float] = DEFAULT_DIFFS) -> str:
    lines = ["P(M2 passes) = P(observed intact minus ears exchanged >= 5 points AND exact two-sided McNemar p < 0.05),",
             "exact over the trinomial (intact-only, exchanged-only, rest); independent pairs assumed.",
             "share = discordant share; d = true difference; n/a = d above the share (impossible).", ""]
    head = "n    net pairs  share  " + "  ".join(f"d={d:<6g}" for d in diffs) + f"  smallest d with P>={TARGET:.2f}"
    lines.append(head)
    for n, blk in t.items():
        for s, row in blk["rows"].items():
            cells = []
            for d in diffs:
                v = row["pass"][d]
                cells.append(f"{v:8.3f}" if v is not None else f"{'n/a':>8}")
            sm = row["smallest_d_for_target"]
            lines.append(f"{n:<4} {blk['min_net_pairs']:>9}  {s:5.2f}  " + "  ".join(cells)
                         + f"  {('%.3f' % sm) if sm is not None else 'none <= share':>8}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, nargs="+", default=list(DEFAULT_N))
    ap.add_argument("--shares", type=float, nargs="+", default=list(DEFAULT_SHARES))
    ap.add_argument("--diffs", type=float, nargs="+", default=list(DEFAULT_DIFFS))
    a = ap.parse_args(argv)
    print(render(table(a.n, a.shares, a.diffs), a.diffs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
