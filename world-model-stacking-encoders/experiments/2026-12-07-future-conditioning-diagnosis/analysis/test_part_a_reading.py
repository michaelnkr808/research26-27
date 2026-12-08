"""Tests of analysis/part_a_reading.py on made-up numbers and synthetic pod logs (no real record is read).

Run (Mac): /opt/homebrew/bin/python3.11 -I analysis/test_part_a_reading.py   (or with -m pytest)
Covers every zone and its edges in the PLAN's order, the per-pass bands and "passes disagree", "widens", the baseline
label, the validity gate, "not available", each case A1, A2, A3 and the no-case paths, and the refusals of the log
reader: a body sha256 or line count that differs, a missing or doubled shard, a pin that differs, mixed t_d values,
records without t_d in a t_d < 10 cell, a RUN CONFIG line that disagrees, a missing exit line, a record outside the
expected keys, a duplicate key, a missing required cell.
"""
import hashlib
import json
import sys
import tempfile
from fractions import Fraction as Fr
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import part_a_reading as A  # noqa: E402

PIN = {c: hashlib.sha256(c.encode()).hexdigest() for c in ("none", "dinov3", "c-radiov4", "dinov3+c-radiov4")}


# ---------------------------------------------------------------------------
# zones, bands, labels (pure)
# ---------------------------------------------------------------------------

def test_zones_in_order_and_edges():
    z = A.zone
    assert z(Fr("3.99"), Fr(0), Fr(10)) == A.NO_GAP_Z
    assert z(Fr(4), Fr(2), Fr(10)) == A.STAYS                       # PLAN: G = 4.0, D1 = 2.0 gives "stays"
    assert z(Fr(10), Fr(5), Fr(0)) == A.STAYS                       # D1 = G / 2 exactly
    assert z(Fr(10), Fr(2), Fr(5)) == A.CLOSES                      # D1 = 2.0, R1 = G / 2 exactly
    assert z(Fr(10), Fr(-3), Fr(6)) == A.CLOSES                     # a negative D1 counts as <= 2.0
    assert z(Fr(10), Fr(2), Fr("4.99")) == A.CLOSES_BASE
    assert z(Fr(10), Fr("2.01"), Fr(9)) == A.PARTLY
    assert z(Fr(10), Fr("4.99"), Fr(0)) == A.PARTLY


def test_bands():
    assert A.band(Fr(5), Fr(10)) == "high" and A.band(Fr(2), Fr(10)) == "low" and A.band(Fr(3), Fr(10)) == "middle"
    assert A.band(Fr(2), Fr(4)) == "high"                           # high is checked first
    assert A.base_band(Fr(-2)) == A.LOWER and A.base_band(Fr(2)) == A.HIGHER and A.base_band(Fr("1.99")) == A.SAME


def P_bench(none_K, none_1, enc):
    """{(cfg, t_d): {seed: rate}} with per-pass values; enc: {e: (K passes, 1 passes)}."""
    P = {("none", 10): dict(zip(A.SEEDS, map(Fr, none_K))), ("none", 1): dict(zip(A.SEEDS, map(Fr, none_1)))}
    for e, (k, o) in enc.items():
        P[(e, 10)] = dict(zip(A.SEEDS, map(Fr, k)))
        P[(e, 1)] = dict(zip(A.SEEDS, map(Fr, o)))
    return P


def test_read_benchmark_statistic_labels():
    P = P_bench((50, 50, 50), (50, 50, 50), {
        "dinov3": ((40, 40, 40), (40, 40, 40)),                     # G 10, D1 10: stays, widens? 10 >= 12 no
        "c-radiov4": ((44, 44, 44), (49, 48, 44))})                 # G 6, D1 3, d_k 1 / 2 / 6
    x = A.read_benchmark(P)
    d = x["encoders"]["dinov3"]
    assert (d["G"], d["D1"], d["R1"]) == (10, 10, 0) and d["zone"] == A.STAYS and d["labels"] == []
    c = x["encoders"]["c-radiov4"]
    assert c["G"] == 6 and c["D1"] == 3 and c["d_k"] == [1, 2, 6] and c["bands"] == ["low", "low", "high"]
    assert c["zone"] == A.STAYS and A.DISAGREE in c["labels"]
    assert x["baseline"]["N1"] == 0 and x["baseline"]["label"] == A.SAME and not x["baseline"]["passes_disagree"]
    # widens: D1 >= G + 2
    x = A.read_benchmark(P_bench((50,) * 3, (50,) * 3, {"dinov3": ((45,) * 3, (38,) * 3),
                                                         "c-radiov4": ((45,) * 3, (44,) * 3)}))   # D1 6 < G + 2 = 7
    assert A.WIDENS in x["encoders"]["dinov3"]["labels"] and A.WIDENS not in x["encoders"]["c-radiov4"]["labels"]
    # no gap to read never gets "passes disagree"
    x = A.read_benchmark(P_bench((50,) * 3, (50,) * 3, {"dinov3": ((47,) * 3, (49, 45, 40)),
                                                         "c-radiov4": ((47,) * 3, (47,) * 3)}))
    assert x["encoders"]["dinov3"]["zone"] == A.NO_GAP_Z and A.DISAGREE not in x["encoders"]["dinov3"]["labels"]
    # baseline label and its passes disagree
    x = A.read_benchmark(P_bench((50,) * 3, (47, 49, 52), {"dinov3": ((40,) * 3,) * 2, "c-radiov4": ((40,) * 3,) * 2}))
    assert x["baseline"]["label"] == A.SAME and x["baseline"]["passes_disagree"]
    x = A.read_benchmark(P_bench((50,) * 3, (45,) * 3, {"dinov3": ((40,) * 3,) * 2, "c-radiov4": ((40,) * 3,) * 2}))
    assert x["baseline"]["label"] == A.LOWER


def bench_with(zones_by_enc, none_1=95):
    """A benchmark reading whose encoders land in the given zones (made-up rates), none at P(none, K) = 95 and
    P(none, 1) = none_1."""
    enc = {}
    for e, zn in zones_by_enc.items():
        if zn == A.STAYS:
            enc[e] = ((85,) * 3, (none_1 - 8,) * 3)                 # G 10, D1 8
        elif zn == A.CLOSES:
            enc[e] = ((85,) * 3, (none_1 - 1,) * 3)                 # D1 1, R1 = none_1 - 86
        elif zn == A.CLOSES_BASE:
            enc[e] = ((85,) * 3, (none_1 - 1,) * 3)
        elif zn == A.PARTLY:
            enc[e] = ((85,) * 3, (none_1 - 3,) * 3)                 # D1 3
        elif zn == A.NO_GAP_Z:
            enc[e] = ((92,) * 3, (none_1 - 3,) * 3)                 # G 3
        elif zn == "disagree-closes":
            enc[e] = ((85,) * 3, (none_1 - 2, none_1 - 1, none_1 + 6))   # d_k 2, 1, -6 all low: no disagree
        elif zn == "closes-disagree":
            enc[e] = ((85,) * 3, (none_1 - 6, none_1, none_1 + 6))   # mean D1 0, bands high/low/low
    return A.read_benchmark(P_bench((95,) * 3, (none_1,) * 3, enc))


def test_cases():
    ok = {(b, c): True for b in ("lp", "clean") for c in ("none", "dinov3", "c-radiov4")}
    both = lambda z: {"dinov3": z, "c-radiov4": z}
    lp_c, cl_c = bench_with(both(A.CLOSES)), bench_with(both(A.CLOSES))
    assert lp_c["encoders"]["dinov3"]["zone"] == A.CLOSES
    assert A.part_a_case(lp_c, cl_c, ok)[0] == "A1"
    for z in (A.CLOSES_BASE, A.PARTLY, A.NO_GAP_Z):                 # clean zones A1 allows
        assert A.part_a_case(lp_c, bench_with(both(z)), ok)[0] == "A1", z
    assert A.part_a_case(lp_c, bench_with(both(A.STAYS)), ok)[0] == "A3"
    cb = bench_with(both(A.CLOSES), none_1=90)                      # R1 = 4 < G / 2 = 5: closes by the baseline falling
    assert cb["encoders"]["dinov3"]["zone"] == A.CLOSES_BASE
    lp_s = bench_with(both(A.STAYS))
    assert A.part_a_case(lp_s, bench_with(both(A.STAYS)), ok)[0] == "A2"
    for z in (A.PARTLY, A.NO_GAP_Z):
        assert A.part_a_case(lp_s, bench_with(both(z)), ok)[0] == "A2", z
    assert A.part_a_case(lp_s, cb, ok)[0] == "A3"                   # clean "closes by the baseline falling"
    assert A.part_a_case(lp_s, bench_with(both(A.CLOSES)), ok)[0] == "A3"
    mixed = bench_with({"dinov3": A.STAYS, "c-radiov4": A.CLOSES})
    assert A.part_a_case(mixed, bench_with(both(A.STAYS)), ok)[0] == "A3"
    dis = bench_with(both("closes-disagree"))
    assert dis["encoders"]["dinov3"]["zone"] == A.CLOSES and A.DISAGREE in dis["encoders"]["dinov3"]["labels"]
    assert A.part_a_case(dis, cl_c, ok)[0] == "A3"                  # LIBERO-Plus "passes disagree"
    assert A.part_a_case(lp_c, bench_with(both("closes-disagree")), ok)[0] == "A1"   # a clean one is allowed
    for z in (A.CLOSES_BASE, A.PARTLY, A.NO_GAP_Z):
        assert A.part_a_case(bench_with(both(z)) if z != A.CLOSES_BASE else
                             bench_with(both(A.CLOSES), none_1=90), cl_c, ok)[0] == "A3", z
    # validity gate: clean P(none, 1) < 90
    low = bench_with(both(A.CLOSES), none_1=Fr("89.99"))
    case, text = A.part_a_case(lp_c, low, ok)
    assert case is None and "validity gate" in text
    assert A.part_a_case(lp_c, bench_with(both(A.CLOSES), none_1=90), ok)[0] is not None   # 90.0 passes
    # not available
    na = dict(ok)
    na[("lp", "dinov3")] = False
    case, text = A.part_a_case(lp_c, cl_c, na)
    assert case is None and A.NOT_AVAILABLE in text


# ---------------------------------------------------------------------------
# log reader on synthetic pod logs
# ---------------------------------------------------------------------------

SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")


def keys(bench):
    n = 8 if bench == "lp" else 4                                   # small made-up key sets
    return {(s, i) for s in SUITES for i in range(n)}


def recs(bench, cfg, seeds, succ, t_d=None, drop=()):
    out = []
    for s in seeds:
        for (suite, i) in sorted(keys(bench)):
            if (suite, i, s) in drop:
                continue
            r = {"benchmark": A.BENCH[bench], "suite": suite, "episode_id": i, "category": "Light" if i % 2 else "Noise",
                 "config": cfg, "train_seed": 0, "eval_seed": s, "checkpoint": f"/mnt/x/{cfg}", "subset_id": "x",
                 "success": int(succ(s, suite, i))}
            if t_d is not None:
                r["t_d"] = t_d
            out.append(r)
    return out


def write_cell(d, bench, cfg, rows, pin=None, t_d=None, run_cfg_t_d="same", nshards=None, mutate=None, exit_ok=True):
    d.mkdir(parents=True, exist_ok=True)
    n = nshards or A.NSHARDS[bench]
    for i in range(n):
        part = rows[i::n]
        body = "".join(json.dumps(r) + "\n" for r in part)
        name = f"{bench}-td{t_d}-shard{i}of{A.NSHARDS[bench]}-try1.jsonl"
        h = hashlib.sha256(body.encode()).hexdigest()
        lines = [f"=== header {cfg}", f"=== MODEL {pin or PIN[cfg]}  /mnt/x/{cfg}/model.pt"]
        rc = t_d if run_cfg_t_d == "same" else run_cfg_t_d
        if rc is not None:
            lines.append(f"[rollout       3s] RUN CONFIG {json.dumps({'t_d': rc})}")
        lines += [f"=== FILE {name} sha256 {h} bytes {len(body)} lines {len(part)}", body + f"=== END {name}",
                  "[errors] no .errors.jsonl for this shard", "=== exit 0" if exit_ok else "=== exit 1"]
        text = "\n".join(lines) + "\n"
        if mutate:
            text = mutate(i, text)
        (d / f"pod-{i}.log").write_text(text)


def test_load_cell_counts_and_rates():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "c"
        rows = recs("lp", "dinov3", A.SEEDS, lambda s, su, i: (i + s) % 3 == 0, t_d=1, drop={("libero_goal", 3, 42)})
        write_cell(d, "lp", "dinov3", rows, t_d=1)
        cell = A.load_cell(str(d), "lp", "dinov3", 1, PIN["dinov3"], keys("lp"), A.SEEDS)
        for s in A.SEEDS:
            exp = [r for r in rows if r["eval_seed"] == s]
            assert cell[s]["eval"] == len(exp) and cell[s]["succ"] == sum(r["success"] for r in exp)
            assert A.rate(cell[s], "lp") == Fr(100 * cell[s]["succ"], cell[s]["eval"])
        assert cell[42]["missing"] == 1 and cell[41]["missing"] == 0
        # clean: four-suite average
        d2 = Path(t) / "k"
        rows = recs("clean", "none", (41,), lambda s, su, i: su == "libero_10" or i == 0, t_d=1)
        write_cell(d2, "clean", "none", rows, t_d=1)
        c = A.load_cell(str(d2), "clean", "none", 1, PIN["none"], keys("clean"), (41,))
        assert A.rate(c[41], "clean") == (100 + 25 + 25 + 25) / Fr(4)


def refused(fn):
    try:
        fn()
    except A.Refused as e:
        return str(e)
    raise AssertionError(f"not refused: {fn}")


def test_load_cell_refusals():
    with tempfile.TemporaryDirectory() as t:
        T = Path(t)
        ok = lambda s, su, i: i % 2
        L = lambda d, t_d=1, pin=None, seeds=A.SEEDS: A.load_cell(str(d), "lp", "dinov3", t_d, pin or PIN["dinov3"],
                                                                   keys("lp"), seeds)
        base = recs("lp", "dinov3", A.SEEDS, ok, t_d=1)
        cases = {
            "sha": dict(mutate=lambda i, x: x.replace('"category"', '"categorx"', 1) if i == 0 else x),
            "lines": dict(mutate=lambda i, x: x.replace(" lines ", " lines 9", 1) if i == 0 else x),
            "shards": dict(nshards=15),
            "exit": dict(exit_ok=False),
            "pin": dict(pin="0" * 64),
            "runcfg": dict(run_cfg_t_d=5),
        }
        for name, kw in cases.items():
            write_cell(T / name, "lp", "dinov3", base, t_d=1, **kw)
            try:
                assert refused(lambda: L(T / name)), name
            except AssertionError:
                raise AssertionError(f"case {name} not refused")
        # a doubled shard
        write_cell(T / "dbl", "lp", "dinov3", base, t_d=1)
        (T / "dbl" / "pod-x.log").write_text((T / "dbl" / "pod-3.log").read_text())
        assert "shards" in refused(lambda: L(T / "dbl"))
        # records of another t_d, mixed t_d, no t_d in a t_d 1 cell
        write_cell(T / "o", "lp", "dinov3", recs("lp", "dinov3", A.SEEDS, ok, t_d=10), t_d=10)
        assert "t_d" in refused(lambda: L(T / "o", t_d=1))
        mix = recs("lp", "dinov3", A.SEEDS, ok, t_d=1)
        for r in mix[::5]:
            del r["t_d"]
        write_cell(T / "m", "lp", "dinov3", mix, t_d=1)
        assert "mixes" in refused(lambda: L(T / "m"))
        write_cell(T / "n", "lp", "dinov3", recs("lp", "dinov3", A.SEEDS, ok), t_d=None)
        assert "only a t_d = 10" in refused(lambda: L(T / "n", t_d=1))
        assert L(T / "n", t_d=10)[41]["eval"] == 32                  # old records are fine for t_d = 10
        # a key outside the expected set; a duplicate key; a foreign config
        bad = recs("lp", "dinov3", A.SEEDS, ok, t_d=1)
        bad[0]["episode_id"] = 999
        write_cell(T / "k", "lp", "dinov3", bad, t_d=1)
        assert "expected" in refused(lambda: L(T / "k"))
        dup = recs("lp", "dinov3", A.SEEDS, ok, t_d=1)
        dup[1] = dict(dup[0])
        write_cell(T / "d", "lp", "dinov3", dup, t_d=1)
        assert "twice" in refused(lambda: L(T / "d"))
        foreign = recs("lp", "none", A.SEEDS, ok, t_d=1)
        write_cell(T / "f", "lp", "dinov3", foreign, t_d=1, pin=PIN["dinov3"])
        assert "cell of" in refused(lambda: L(T / "f"))


def build_results(root, rates_lp, rates_clean, drop_lp=None):
    """Synthetic results/ tree: rates_*: {(cfg, t_d): {seed: successes out of the key set}}. LIBERO-Plus at t_d = 10 goes
    to a synthetic stage 2 folder (root/stage2/<cfgk>-s0, stage 2's layout); the caller points A.STAGE2_LP there."""
    nl, nc = len(keys("lp")), len(keys("clean"))
    for (c, t_d), by in rates_lp.items():
        rows = []
        for s, k in by.items():
            kk = sorted(keys("lp"))
            rows += [r for r in recs("lp", c, (s,), lambda s_, su, i, k=k, kk=kk: kk.index((su, i)) < k,
                                     t_d=None if t_d == 10 else t_d, drop=(drop_lp or {}).get((c, t_d), ()))]
        if t_d == 10:
            write_stage2(root / "stage2" / f"{A.cfgk(c)}-s0", rows, A.stage2_expect_lines, PIN[c], failed_try=False,
                         none_layout=(c == "none"))
            A.STAGE2_Y = dict(A.STAGE2_Y, **{c: {s: f"{100 * a / n:.3f}" for s, (a, n) in seed_counts(rows).items()}})
            continue
        write_cell(root / "lp" / f"{A.cfgk(c)}-td{t_d}", "lp", c, rows, t_d=None if t_d == 10 else t_d)
    for (c, t_d), by in rates_clean.items():
        for s, k in by.items():
            kk = sorted(keys("clean"))
            rows = recs("clean", c, (s,), lambda s_, su, i, k=k, kk=kk: kk.index((su, i)) < k, t_d=t_d)
            write_cell(root / "clean" / f"{A.cfgk(c)}-td{t_d}-e{s}", "clean", c, rows, t_d=t_d)
    return nl, nc


def test_end_to_end_and_missing_cells():
    keep = (A.STAGE2_LP, A.stage2_expect_lines, A.STAGE2_Y)
    try:
        _end_to_end()
    finally:
        A.STAGE2_LP, A.stage2_expect_lines, A.STAGE2_Y = keep


def _end_to_end():
    A.stage2_expect_lines = lambda sh: 6                            # 3 seeds x 32 keys = 96 rows, 6 per shard
    with tempfile.TemporaryDirectory() as t:
        T = Path(t)
        A.STAGE2_LP = T / "stage2"
        lp = {("none", 10): {41: 20, 42: 20, 43: 20}, ("none", 1): {41: 20, 42: 20, 43: 20},
              ("dinov3", 10): {41: 16, 42: 16, 43: 16}, ("dinov3", 1): {41: 20, 42: 20, 43: 20},
              ("c-radiov4", 10): {41: 16, 42: 16, 43: 16}, ("c-radiov4", 1): {41: 20, 42: 20, 43: 20}}
        cl = {k: {41: 15, 42: 15, 43: 15} for k in lp}
        cl[("none", 1)] = {41: 16, 42: 16, 43: 16}
        cl[("none", 5)] = {41: 15, 42: 15, 43: 15}
        build_results(T, lp, cl)
        expect = {"lp": keys("lp"), "clean": keys("clean")}
        cells = A.load_all(str(T), PIN, expect)
        res = A.reading(cells)
        lpb = res["benchmarks"]["lp"]
        assert lpb["encoders"]["dinov3"]["G"] == Fr(100 * 4, 32) and lpb["encoders"]["dinov3"]["zone"] == A.CLOSES
        assert res["gate_passed"] and res["case"] == "A1"
        text = A.report(cells, res)
        assert "case: A1" in text and "held sigma 0.882" in text
        # not available: drop 4 of 32 keys in one pass with a small threshold
        A.NA_AT["lp"], keep = 3, A.NA_AT["lp"]
        try:
            T2 = T / "na"
            build_results(T2, lp, cl, drop_lp={("dinov3", 1): {("libero_goal", i, 42) for i in range(4)}})
            res2 = A.reading(A.load_all(str(T2), PIN, expect))
            assert res2["available"][("lp", "dinov3")] is False and res2["case"] is None
        finally:
            A.NA_AT["lp"] = keep
        # a required cell missing
        import shutil
        shutil.rmtree(T / "clean" / "c-radiov4-td1-e42")
        assert "required cells missing" in refused(lambda: A.load_all(str(T), PIN, expect))


# ---------------------------------------------------------------------------
# reused stage 2 LIBERO-Plus passes: stage 2's final-attempt selection (mirror of lp_final.py)
# ---------------------------------------------------------------------------

LP_FINAL = A.STAGE2_LP / "lp_final.py"


def stage2_log(sh, body, pin, exit_ok=True, errors_line=True, fname=None):
    name = fname or f"lp-shard{sh}of16-try1.jsonl"
    lines = [f"SRC_GIT_COMMIT=x SHARD={sh} NSHARDS=16 EVAL_TRY=1", f"=== MODEL {pin}  /mnt/x/model.pt", "MODE: fresh"]
    if body is not None:
        lines += [f"=== FILE {name} sha256 {hashlib.sha256(body.encode()).hexdigest()} bytes {len(body.encode())} "
                  f"lines {body.count(chr(10))}", body + f"=== END {name}"]
    if errors_line:
        lines.append("[errors] no .errors.jsonl for this shard")
    lines.append("=== exit 0" if exit_ok else "=== exit 1")
    return "\n".join(lines) + "\n"


def write_stage2(d, rows, sizes, pin, failed_try=True, none_layout=False):
    """A stage 2 LIBERO-Plus folder: shards cut in order to sizes; pod logs for even shards, volume logs for odd ones; with
    failed_try: shard 3 also has a volume log of a failed try (no exit 0, a different body), shard 5 also has an exit-0
    log of an interrupted attempt (a prefix body), shard 7's final body is also in a second log."""
    (d / "volume").mkdir(parents=True, exist_ok=True)
    i = 0
    for sh in range(16):
        part = rows[i:i + sizes(sh)]
        i += sizes(sh)
        body = "".join(json.dumps(r) + "\n" for r in part)
        vol = d if none_layout else d / "volume"      # none's volume-style logs sit at the top of its folder
        p = d / f"stacking-encoders-pairings-lp-x-s0-{sh}-pod.log" if sh % 2 == 0 else \
            vol / f"pairings-lp-x-s0-shard{sh}of16-try1-2.log"
        p.write_text(stage2_log(sh, body, pin))
        if failed_try and sh == 3:
            bad = "".join(json.dumps(dict(r, success=1 - int(r["success"]))) + "\n" for r in part[:2])
            (d / "volume" / f"pairings-lp-x-s0-shard{sh}of16-try1-1.log").write_text(stage2_log(sh, bad, pin,
                                                                                                exit_ok=False))
        if failed_try and sh == 5:
            pre = "".join(json.dumps(r) + "\n" for r in part[:3])
            (d / "volume" / f"pairings-lp-x-s0-shard{sh}of16-try1-1.log").write_text(stage2_log(sh, pre, pin))
        if failed_try and sh == 7:
            (d / "stacking-encoders-pairings-lp-x-s0-7-again.log").write_text(stage2_log(sh, body, pin))


def seed_counts(rows):
    out = {}
    for r in rows:
        v = out.setdefault(int(r["eval_seed"]), [0, 0])
        v[0] += int(r["success"])
        v[1] += 1
    return out


def test_stage2_selection_equals_lp_final():
    """On made-up records of the real shard sizes (1,881 / 1,880), with a failed try, an interrupted attempt and a
    duplicated final log: lp_final.py itself (run as stage 2 ran it) and the mirror select the same bodies and give the
    same per-seed counts."""
    import subprocess
    rows = [{"benchmark": "libero_plus", "suite": "libero_goal", "episode_id": n, "eval_seed": s, "category": "c",
             "config": "dinov3", "train_seed": 0, "checkpoint": "/mnt/x", "success": (n * 7 + s) % 3 == 0}
            for s in A.SEEDS for n in range(10030)]
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "dinov3-s0"
        write_stage2(d, rows, A.stage2_expect_lines, PIN["dinov3"])
        r = subprocess.run([sys.executable, str(LP_FINAL), str(d), PIN["dinov3"], str(Path(t) / "out.json")],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        lf = json.loads((Path(t) / "out.json").read_text())
        assert lf["all_ok"] is True, lf["cross_checks"]
        sel = A.stage2_select(A.stage2_candidates(str(d), "dinov3"), PIN["dinov3"])
        mine = seed_counts([x for sh in sorted(sel) for x in sel[sh][1]])
        theirs = {int(k): [v[0], v[1]] for k, v in lf["tally"]["by_eval_seed"].items()}
        assert mine == theirs == seed_counts(rows), (mine, theirs)
        for sh, (p, rws) in sel.items():
            f = d / "records" / f"lp-shard{sh}of16-try1.jsonl"
            assert [json.loads(x) for x in f.read_text().splitlines()] == rws, sh
        # the failed try of shard 3 flips successes: had it been counted, the counts would differ
        print("stage 2 selection: mirror equals lp_final.py, per seed", mine)


def test_stage2_selection_refusals():
    small = lambda sh: 6
    keep = A.stage2_expect_lines
    A.stage2_expect_lines = small
    try:
        rows = recs("lp", "dinov3", A.SEEDS, lambda s, su, i: i % 2)          # 96 rows, 6 per shard
        with tempfile.TemporaryDirectory() as t:
            T = Path(t)

            def case(name, mutate):
                d = T / name
                write_stage2(d, rows, small, PIN["dinov3"])
                mutate(d)
                return refused(lambda: A.stage2_select(A.stage2_candidates(str(d), "dinov3"), PIN["dinov3"]))

            def not_prefix(d):
                p = d / "volume" / "pairings-lp-x-s0-shard5of16-try1-1.log"
                p.write_text(stage2_log(5, json.dumps({"x": 1}) + "\n", PIN["dinov3"]))
            assert "not a prefix" in case("prefix", not_prefix)

            def two_full(d):
                body = "".join(json.dumps(dict(r, success=0)) + "\n" for r in rows[42:48])
                (d / "stacking-encoders-pairings-lp-x-s0-7-again.log").write_text(stage2_log(7, body, PIN["dinov3"]))
            assert "differ" in case("twofull", two_full)

            def drop(d):
                (d / "stacking-encoders-pairings-lp-x-s0-14-pod.log").unlink()
            assert "need 0..15" in case("drop", drop)

            def failed_only(d):
                p = d / "stacking-encoders-pairings-lp-x-s0-14-pod.log"
                p.write_text(p.read_text().replace("=== exit 0", "=== exit 137"))
            assert "or none" in case("failedonly", failed_only)

            def pin(d):
                p = d / "stacking-encoders-pairings-lp-x-s0-0-pod.log"
                p.write_text(p.read_text().replace(PIN["dinov3"], "0" * 64))
            assert "model pins" in case("pin", pin)

            def errs(d):
                p = d / "stacking-encoders-pairings-lp-x-s0-2-pod.log"
                p.write_text(p.read_text().replace("[errors] no .errors.jsonl for this shard\n", ""))
            assert "errors" in case("errors", errs)
            # the selection with the failed try and the interrupted attempt keeps the final bodies
            d = T / "good"
            write_stage2(d, rows, small, PIN["dinov3"])
            sel = A.stage2_select(A.stage2_candidates(str(d), "dinov3"), PIN["dinov3"])
            assert [r for sh in range(16) for r in sel[sh][1]] == rows
            # load_stage2_lp: rates against the recorded ones
            c = seed_counts(rows)
            keepY = A.STAGE2_Y
            A.STAGE2_Y = {"dinov3": {s: f"{100 * a / n:.3f}" for s, (a, n) in c.items()}}
            try:
                got = A.load_stage2_lp(str(d), "dinov3", PIN["dinov3"], keys("lp"))
                assert {s: [p["succ"], p["eval"]] for s, p in got.items()} == c
                A.STAGE2_Y["dinov3"][42] = "50.001"
                assert "stage 2 LOG records 50.001" in refused(
                    lambda: A.load_stage2_lp(str(d), "dinov3", PIN["dinov3"], keys("lp")))
            finally:
                A.STAGE2_Y = keepY
    finally:
        A.stage2_expect_lines = keep


def test_stage2_recorded_values_are_the_log_lines():
    """STAGE2_Y holds the per-pass rates as the stage 2 LOG prints them at the cited lines."""
    log = (A.EXP / "2026-11-15-pretrained-start-pairings" / "LOG.md").read_text().splitlines()
    l993, l1044 = log[992], log[1043]
    for c, name in (("none", "`none`"), ("c-radiov4", "`c-radiov4`"), ("dinov3", "`dinov3`")):
        y = A.STAGE2_Y[c]
        assert f"{name} " in l993 and f"({y[41]} / {y[42]} / {y[43]};" in l993, c
    y = A.STAGE2_Y["dinov3+c-radiov4"]
    assert "dinov3+c-radiov4" in l1044 and all(f"= {y[s]}" in l1044 for s in A.SEEDS)



def test_real_stage2_cells_reproduce_log():
    """The four reused stage 2 LIBERO-Plus cells in git, read by load_stage2_lp: every pass reproduces the rate the stage 2
    LOG records (else Refused), with no key missing. Reads records whose rates are already in the stage 2 LOG."""
    pins = {"none": "b25e63e61d6297d523eb75f9e334f179e5faac58c06aaa81da92d4ca3fcdc732",
            "dinov3": "81356eb8c77e99cd5fb8bfe6264e3df57c849a5b28f0627a58e66d988d4d59fa",
            "c-radiov4": "3a6ce690e34d1123fb9ff32d9b4519ed3cc52450ac5fc181c61ca24f9ed8adab",
            "dinov3+c-radiov4": "e88083e7cd4794c06840e17228ce9815f37e37d05ac7ad450f231d5ea718a70a"}
    expect = A.expected_keys("lp")
    for c, pin in pins.items():
        d = A.cell_dirs("unused", "lp", c, A.K)[0][0]
        passes = A.load_stage2_lp(d, c, pin, expect)
        assert all(p["missing"] == 0 and p["eval"] == 10030 for p in passes.values()), c
    print("stage 2 reused LIBERO-Plus cells: all four reproduce the stage 2 LOG's per-pass rates")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("all ok")
