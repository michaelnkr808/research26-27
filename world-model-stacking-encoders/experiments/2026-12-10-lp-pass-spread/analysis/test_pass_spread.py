"""Tests of analysis/pass_spread.py on made-up records and made-up LOG lines (no real record or LOG is read).

Run: /opt/homebrew/bin/python3.11 -I analysis/test_pass_spread.py
"""
import datetime
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pass_spread as PS  # noqa: E402


def close(a, b, tol):
    return abs(a - b) <= tol


def test_chi2_sf():
    assert close(PS.chi2_sf(5.0, 2), math.exp(-2.5), 1e-12)
    assert close(PS.chi2_sf(3.841458820694124, 1), 0.05, 1e-6)
    assert close(PS.chi2_sf(18.307038053275146, 10), 0.05, 1e-6)
    assert close(PS.chi2_sf(124.34211340400407, 100), 0.05, 1e-6)
    assert close(PS.chi2_sf(1.0, 30), 1.0, 1e-9)
    assert PS.chi2_sf(0.0, 4) == 1.0


def test_binom():
    assert PS.binom_two_sided(5, 5) == 1.0
    assert close(PS.binom_two_sided(0, 10), 2 / 1024, 1e-12)
    assert close(PS.binom_two_sided(10, 0), 2 / 1024, 1e-12)
    assert close(PS.binom_two_sided(1, 9), 2 * 11 / 1024, 1e-12)


def test_cochran_q():
    X = np.array([[1, 0, 0]] * 30)
    assert close(PS.cochran_q(X), 60.0, 1e-9)
    X = np.array([[1, 0, 0]] * 10 + [[0, 1, 0]] * 10 + [[0, 0, 1]] * 10 + [[1, 1, 1]] * 7 + [[0, 0, 0]] * 5)
    assert close(PS.cochran_q(X), 0.0, 1e-12)
    assert PS.cochran_q(np.array([[1, 1, 1], [0, 0, 0]])) == 0.0


def null_x(n, rng, shift=0.0):
    p = rng.beta(0.6, 0.6, size=n)
    P = np.stack([np.clip(p + (shift if j == 0 else 0.0), 0, 1) for j in range(3)], 1)
    return (rng.random((n, 3)) < P).astype(np.int64)


def test_spread_null_and_shift():
    rng = np.random.default_rng(123)
    s0 = PS.spread(null_x(4000, rng))
    assert s0["p_perm"] > 0.01, s0["p_perm"]
    assert 0.1 < s0["ratio_B"] < 2.5, s0["ratio_B"]
    assert close(s0["var_ratio_B"], s0["Q"] / 2, 1e-9) and close(s0["ratio_B"] ** 2, s0["var_ratio_B"], 1e-9)
    assert s0["sd3_nullB"] < s0["sd3_nullA"]
    assert close(s0["sd3_nullB"], math.sqrt(1.5) * s0["sd_pass_nullB"], 1e-12)
    s1 = PS.spread(null_x(4000, rng, shift=0.08))
    assert s1["p_perm"] < 0.01 and s1["p_chi2"] < 0.01, (s1["p_perm"], s1["p_chi2"])
    assert s1["var_ratio_B"] > 3, s1["var_ratio_B"]
    assert s1["pairs"][(41, 42)]["n_ab"] > s1["pairs"][(41, 42)]["n_ba"]
    assert s1["pairs"][(41, 42)]["p"] < 0.01
    assert s0["k_counts"][0] + s0["k_counts"][1] + s0["k_counts"][2] + s0["k_counts"][3] == 4000
    assert close(s0["agree3"], (s0["k_counts"][0] + s0["k_counts"][3]) / 4000, 1e-12)


def test_null_b_sd_by_simulation():
    rng = np.random.default_rng(7)
    X = null_x(3000, rng)
    k = X.sum(1)
    sd_b = PS.spread(X)["sd_pass_nullB"]
    sims = []
    for _ in range(4000):
        Y = np.zeros_like(X)
        for i, kk in enumerate(k):
            if kk:
                Y[i, rng.choice(3, size=kk, replace=False)] = 1
        sims.append(Y[:, 0].mean())
    assert close(float(np.std(sims)), sd_b, 0.06 * sd_b), (float(np.std(sims)), sd_b)


def test_null_b_ratio_calibration():
    rng = np.random.default_rng(11)
    X = null_x(2000, rng)
    s = PS.spread(X)
    var_obs, ratio_old = [], []
    for _ in range(3000):
        r = PS.shuffle_within(X, rng).mean(0)
        var_obs.append(float(np.var(r, ddof=1)))
    var_obs = np.array(var_obs)
    assert close(float(var_obs.mean()), s["sd3_nullB"] ** 2, 0.06 * s["sd3_nullB"] ** 2), (var_obs.mean(), s["sd3_nullB"] ** 2)
    assert close(float((var_obs / s["sd3_nullB"] ** 2).mean()), 1.0, 0.06)
    assert close(float((var_obs / s["sd_pass_nullB"] ** 2).mean()), 1.5, 0.09)
    means = []
    for rep in range(300):
        Y = null_x(2000, rng)
        means.append(PS.spread(Y)["var_ratio_B"] if rep < 30 else PS.cochran_q(Y) / 2)
    assert close(float(np.mean(means)), 1.0, 0.15), np.mean(means)


def test_by_group():
    rng = np.random.default_rng(5)
    X = null_x(2000, rng)
    g = ["a"] * 1000 + ["b"] * 1000
    G = PS.by_group(X, g, n_perm=200)
    assert G["groups"] == 2 and G["p_het"] > 0.001
    assert sum(r["mixed"] for r in G["rows"]) == int(((X.sum(1) > 0) & (X.sum(1) < 3)).sum())
    X2 = X.copy()
    X2[:1000, 0] = 1
    X2[1000:, 1] = 1
    G2 = PS.by_group(X2, g, n_perm=200)
    assert G2["p_het"] < 1e-6 and G2["p_het_perm"] < 0.01, (G2["p_het"], G2["p_het_perm"])


def mem_recs(n_eps, rng, p=None, node_drop=None):
    """Records in memory, as the runs lay them out: the 3 n_eps jobs shuffled and dealt to 16 shards in turn, shards
    0..7 on node-a, 8..15 on node-b. node_drop (passes, points): lower the success chance of those passes on node-a."""
    p = rng.beta(0.6, 0.6, size=n_eps) if p is None else p
    jobs = [(e, j) for e in range(n_eps) for j in range(3)]
    order = rng.permutation(len(jobs))
    X = np.zeros((n_eps, 3), dtype=np.int64)
    recs = []
    for idx, oi in enumerate(order):
        e, j = jobs[oi]
        sh = idx % 16
        node = "node-a" if sh < 8 else "node-b"
        q = p[e]
        if node_drop and j in node_drop[0] and node == "node-a":
            q = max(0.0, q - node_drop[1] / 100)
        X[e, j] = int(rng.random() < q)
        recs.append({"ep": e, "pass": j, "shard": sh, "node": node})
    for r in recs:
        r["ok"] = int(X[r["ep"], r["pass"]])
    return X, recs


def test_record_groups_realistic_node_effect():
    rng = np.random.default_rng(21)
    X, recs = mem_recs(10030, rng, node_drop=((0,), 4.0))
    R = PS.record_groups(X, recs, "node", n_perm=300)
    assert R["p_within"] < 0.01 and R["p_labels"] < 0.01, (R["p_within"], R["p_labels"], R["stat"])
    a = R["rows"][0]
    assert a["group"] == "node-a" and a["effect"][0] < a["effect"][1] and a["effect"][0] < a["effect"][2]


def test_node_effect_on_all_passes_is_not_a_pass_effect():
    rng = np.random.default_rng(22)
    X, recs = mem_recs(10030, rng, node_drop=((0, 1, 2), 4.0))
    s = PS.spread(X)
    assert s["p_chi2"] > 0.01, s["p_chi2"]
    R = PS.record_groups(X, recs, "node", n_perm=300)
    assert R["p_within"] > 0.01 and R["p_labels"] > 0.01, (R["p_within"], R["p_labels"])
    assert max(abs(x) for x in R["effect"]) < 0.01, R["effect"]
    a, b = R["rows"]
    assert a["shift"] < -0.005 < 0.005 < b["shift"], (a["shift"], b["shift"])


def test_null_group_tests_average_their_df():
    rng = np.random.default_rng(23)
    rec_stats, het = [], []
    for rep in range(150):
        X, recs = mem_recs(600, rng)
        R = PS.record_groups(X, recs, "shard", n_perm=1)
        rec_stats.append(R["stat"] / R["df"])
        G = PS.by_group(X, [e % 20 for e in range(600)], n_perm=1)
        het.append(G["het"] / (2 * (G["groups_mixed"] - 1)))
    assert close(float(np.mean(rec_stats)), 1.0, 0.08), np.mean(rec_stats)
    assert close(float(np.mean(het)), 1.0, 0.08), np.mean(het)


def write_log(path, shard, rows, model="ab" * 32, start="Mon Nov 23 10:29:54 UTC 2026", mode="MODE: fresh", name=None):
    body = "".join(json.dumps(r) + "\n" for r in rows)
    sha = hashlib.sha256(body.encode()).hexdigest()
    name = name or f"lp-shard{shard}of16-try1.jsonl"
    text = ("=== STAGE made-up\n" + start + "\n"
            f"SRC_GIT_COMMIT=0000 SHARD={shard} NSHARDS=16\n{mode}\n"
            "|   0  NVIDIA L4                      On  |   00000000:26:00.0 Off |                    0 |\n"
            f"=== MODEL {model}  /x/model.pt\norder seed 0\n"
            f"=== FILE {name} sha256 {sha} bytes {len(body.encode())} lines {len(rows)}\n{body}=== END {name}\n"
            "[errors] no .errors.jsonl for this shard\n=== exit 0\n")
    Path(path).write_text(text)


def made_up(tmp, n_eps=96, plant_node=False, seed=0):
    rng = np.random.default_rng(seed)
    cats = ["Light Conditions", "Sensor Noise"]
    eps = [{"suite": "libero_goal", "id": i + 1, "name": f"put_the_bowl_on_the_plate_table_{i}",
            "category": cats[i % 2]} for i in range(n_eps)]
    subset = {"episodes": eps}
    jobs = [(e, s) for e in eps for s in PS.SEEDS]
    order = rng.permutation(len(jobs))
    jobs = [jobs[i] for i in order]
    p = rng.random(n_eps)
    by_shard = {sh: [] for sh in range(16)}
    for idx, (e, s) in enumerate(jobs):
        sh = idx % 16
        ok = int(rng.random() < p[e["id"] - 1])
        if plant_node and sh < 8 and s == 41:
            ok = 1
        by_shard[sh].append({"benchmark": "libero_plus", "suite": e["suite"], "episode_id": e["id"],
                             "category": e["category"], "config": "dinov3", "train_seed": 0, "eval_seed": s,
                             "checkpoint": "/x", "subset_id": "x", "success": ok, "steps": 100 if ok else 430})
    ledger = {}
    for sh in range(16):
        write_log(Path(tmp) / f"stacking-encoders-afm-lp-dinov3-s0-{sh}-abcde.log", sh, by_shard[sh],
                  start=f"Mon Nov 23 10:{sh:02d}:00 UTC 2026")
        t = datetime.datetime(2026, 11, 23, 10, sh, 3, tzinfo=datetime.timezone.utc)
        ledger[("stacking-encoders-afm-lp-dinov3-s0", sh)] = [
            {"pod": f"stacking-encoders-afm-lp-dinov3-s0-{sh}-abcde", "node": "node-a" if sh < 8 else "node-b",
             "start": t, "phase": "Succeeded"}]
    return subset, ledger, by_shard


def test_records_and_record_groups():
    with tempfile.TemporaryDirectory() as tmp:
        subset, ledger, by_shard = made_up(tmp)
        shards, pin = PS.load_pods16(tmp)
        assert pin == "ab" * 32 and sorted(shards) == list(range(16))
        keys, X, attr, info, pos_rows, recs = PS.build("first-frame", "dinov3", shards, subset, ledger)
        assert X.shape == (96, 3) and len(recs) == 288
        want = [sum(r["success"] for rows in by_shard.values() for r in rows if r["eval_seed"] == s) for s in PS.SEEDS]
        assert X.sum(0).tolist() == want
        assert info[3]["node"] == "node-a" and info[12]["node"] == "node-b" and info[0]["bus"] == "00000000:26:00.0"
        assert info[0]["order_seed"] == 0 and info[0]["resumed_lines"] == 0
        R = PS.record_groups(X, recs, "node", n_perm=50)
        assert [r["group"] for r in R["rows"]] == ["node-a", "node-b"] and R["df"] == 2
        assert close(sum(R["effect"]), 0.0, 1e-12)
        assert {r["steps"] for r in recs if not r["ok"]} == {430}
    with tempfile.TemporaryDirectory() as tmp:
        subset, ledger, _ = made_up(tmp, n_eps=600, plant_node=True, seed=1)
        shards, _ = PS.load_pods16(tmp)
        keys, X, attr, info, pos_rows, recs = PS.build("first-frame", "dinov3", shards, subset, ledger)
        R = PS.record_groups(X, recs, "node", n_perm=200)
        assert R["p_within"] < 0.01 and R["p_labels"] < 0.01, (R["p_within"], R["p_labels"])
    with tempfile.TemporaryDirectory() as tmp:
        subset, ledger, _ = made_up(tmp, n_eps=600, plant_node=False, seed=2)
        shards, _ = PS.load_pods16(tmp)
        keys, X, attr, info, pos_rows, recs = PS.build("first-frame", "dinov3", shards, subset, ledger)
        R = PS.record_groups(X, recs, "node", n_perm=200)
        assert R["p_within"] > 0.001, R["p_within"]


def test_refusals():
    with tempfile.TemporaryDirectory() as tmp:
        subset, ledger, by_shard = made_up(tmp)
        rows = by_shard[0][:-1]
        write_log(Path(tmp) / "stacking-encoders-afm-lp-dinov3-s0-0-abcde.log", 0, rows)
        shards, _ = PS.load_pods16(tmp)
        try:
            PS.build("first-frame", "dinov3", shards, subset, ledger)
            raise AssertionError("missing record not refused")
        except PS.Refused:
            pass
    with tempfile.TemporaryDirectory() as tmp:
        made_up(tmp)
        Path(tmp, "stacking-encoders-afm-lp-dinov3-s0-15-abcde.log").unlink()
        try:
            PS.load_pods16(tmp)
            raise AssertionError("missing shard not refused")
        except PS.Refused:
            pass


def test_parse_logged():
    y = "- Y per checkpoint: `none` 50.831 (50.229 / 48.136 / 54.128; SD 3.041), `dinov3` 41.741 (49.970 / 34.536 / 40.718; SD 7.768)"
    assert PS.parse_logged(y, "y_paren", "none") == ("50.229", "48.136", "54.128")
    assert PS.parse_logged(y, "y_paren", "dinov3") == ("49.970", "34.536", "40.718")
    s = "  - `a+b` seed 0 (`/x`): 41: 4,797 / 10,030 = 47.827; 42: 4,280 = 42.672; 43: 3,685 = 36.740; **Y = 42.413**"
    assert PS.parse_logged(s, "seed_colon", "a+b") == ("47.827", "42.672", "36.740")
    s2 = "  - `a+c` seed 0 (`/x`): 41: 4,812 = 47.976; 42: 4,458 = 44.447; 43: 4,607 = 45.932; **Y = 46.118**"
    assert PS.parse_logged(s2, "seed_colon", "a+c") == ("47.976", "44.447", "45.932")
    tb = "| dinov3 | dc682eb3 | 5,855 = 58.375 | 5,980 = 59.621 | 6,032 = 60.140 | 59.379 |"
    assert PS.parse_logged(tb, "table", "dinov3") == ("58.375", "59.621", "60.140")
    rd = "lp pair: pass 41 59.212 (5,939/10,030), pass 42 58.933 (5,911), pass 43 60.927 (6,111)"
    assert PS.parse_logged(rd, "readme_lp", "pair") == ("59.212", "58.933", "60.927")
    rc = "clean none: pass 41 91.70 (a), pass 42 90.85 (b), pass 43 88.60 (c)"
    assert PS.parse_logged(rc, "readme_clean", "none") == ("91.70", "90.85", "88.60")
    for text, style, tok in ((y, "y_paren", "c-radiov4"), (s, "seed_colon", "a+c"), (tb, "table", "none"),
                             (rd, "readme_clean", "pair"), (y + " " + y, "y_paren", "none"),
                             ("| dinov3 | x | 5 = 58.375 | 5 = 59.621 |", "table", "dinov3")):
        try:
            PS.parse_logged(text, style, tok)
            raise AssertionError(f"{style} {tok} not refused")
        except PS.Refused:
            pass
    assert PS.parse_single("x none: 91.70 (1,834/2,000), dinov3: 92.80 (1,856/2,000)", "dinov3:") == "92.80"
    assert PS.same_rate(0.75, "75.000") and PS.same_rate(0.9185, "91.85") and not PS.same_rate(0.75, "75.001")


def test_gate_reads_the_file():
    X = np.array([[1, 0, 1]] * 3 + [[0, 1, 0]] * 1)
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "LOG.md"
        f.write_text("# log\n| c | pin | 3 = 75.000 | 1 = 25.000 | 3 = 75.000 |\n| d | pin | 3 = 75.000 | 1 = 25.000 | 3 = 75.001 |\n")
        PS.LOGGED[("t", "c")] = (str(f), 2, "table", "c")
        ok, got, want, where = PS.gate_lp("t", "c", X)
        assert ok and got == want and where.endswith("line 2")
        PS.LOGGED[("t", "d")] = (str(f), 3, "table", "d")
        assert not PS.gate_lp("t", "d", X)[0]
        PS.LOGGED[("t", "e")] = (str(f), 1, "table", "c")
        try:
            PS.gate_lp("t", "e", X)
            raise AssertionError("line without three rates not refused")
        except PS.Refused:
            pass


def test_clean_and_step_limit():
    rng = np.random.default_rng(31)
    with tempfile.TemporaryDirectory() as tmp:
        succ = {}
        for s in PS.SEEDS:
            d = Path(tmp) / f"clean-e{s}"
            d.mkdir()
            rows = []
            for suite in sorted(PS.MAX_STEPS):
                for e in range(500):
                    ok = int(rng.random() < 0.9)
                    rows.append({"benchmark": "libero", "suite": suite, "episode_id": (e // 50) * 1000 + e % 50,
                                 "config": "none", "train_seed": 0, "eval_seed": s, "success": ok,
                                 "steps": 120 if ok else PS.MAX_STEPS[suite] + PS.NUM_STEPS_WAIT})
            succ[s] = rows
            for sh in range(4):
                write_log(d / f"stacking-encoders-afm-clean-none-s0-e{s}-{sh}-abcde.log", sh, rows[sh::4],
                          name=f"clean-shard{sh}of4-try1.jsonl")
        keys, X, tasks, steps, pin = PS.load_clean(tmp, "none")
        assert X.shape == (2000, 3) and pin == "ab" * 32 and len(set(tasks)) == 40
        for j, s in enumerate(PS.SEEDS):
            want = sum(sum(r["success"] for r in succ[s] if r["suite"] == su) / 500 for su in PS.MAX_STEPS) / 4
            assert close(PS.clean_rate(keys, X, j), want, 1e-12)
        c = PS.step_limit_counts(steps)
        assert c[("failure", "before the limit")] == 0 and c[("success", "at the limit")] == 0
        assert c[("failure", "at the limit")] == int((X == 0).sum())
        Path(tmp, "clean-e43", "stacking-encoders-afm-clean-none-s0-e43-3-abcde.log").unlink()
        try:
            PS.load_clean(tmp, "none")
            raise AssertionError("missing clean shard not refused")
        except PS.Refused:
            pass
    c = PS.step_limit_counts([("libero_10", 0, 600), ("libero_10", 0, 730), ("libero_goal", 1, 430)])
    assert c[("failure", "before the limit")] == 1 and c[("failure", "at the limit")] == 1
    assert c[("success", "at the limit")] == 1


def test_base_name():
    assert PS.base_name("put_the_bowl_on_the_plate_table_12") == "put_the_bowl_on_the_plate"
    assert PS.base_name("KITCHEN_SCENE3_turn_on_the_stove_view_0_0_100_0_0_initstate_0_noise_45") == \
        "KITCHEN_SCENE3_turn_on_the_stove"
    assert PS.base_name("open_the_top_drawer_language_3") == "open_the_top_drawer"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("ok", t.__name__)
    print("all ok", len(tests))
