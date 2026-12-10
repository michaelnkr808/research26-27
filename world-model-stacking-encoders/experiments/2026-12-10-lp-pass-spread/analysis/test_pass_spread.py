"""Tests of analysis/pass_spread.py on made-up records (no real record is read).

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
    assert 0.2 < s0["ratio_B"] < 2.5, s0["ratio_B"]
    assert s0["sd_nullB"] < s0["sd_nullA"]
    s1 = PS.spread(null_x(4000, rng, shift=0.08))
    assert s1["p_perm"] < 0.01 and s1["p_chi2"] < 0.01, (s1["p_perm"], s1["p_chi2"])
    assert s1["ratio_B"] > 3, s1["ratio_B"]
    assert s1["pairs"][(41, 42)]["n_ab"] > s1["pairs"][(41, 42)]["n_ba"]
    assert s1["pairs"][(41, 42)]["p"] < 0.01
    assert s0["k_counts"][0] + s0["k_counts"][1] + s0["k_counts"][2] + s0["k_counts"][3] == 4000
    assert close(s0["agree3"], (s0["k_counts"][0] + s0["k_counts"][3]) / 4000, 1e-12)


def test_null_b_sd_by_simulation():
    rng = np.random.default_rng(7)
    X = null_x(3000, rng)
    k = X.sum(1)
    sd_b = PS.spread(X)["sd_nullB"]
    sims = []
    for _ in range(4000):
        Y = np.zeros_like(X)
        for i, kk in enumerate(k):
            if kk:
                Y[i, rng.choice(3, size=kk, replace=False)] = 1
        sims.append(Y[:, 0].mean())
    assert close(float(np.std(sims)), sd_b, 0.06 * sd_b), (float(np.std(sims)), sd_b)


def test_by_group():
    rng = np.random.default_rng(5)
    X = null_x(2000, rng)
    g = ["a"] * 1000 + ["b"] * 1000
    G = PS.by_group(X, g)
    assert G["groups"] == 2 and G["p_het"] > 0.001
    X2 = X.copy()
    X2[:1000, 0] = 1
    X2[1000:, 1] = 1
    G2 = PS.by_group(X2, g)
    assert G2["p_het"] < 1e-6, G2["p_het"]


def write_log(path, shard, rows, model="ab" * 32, start="Mon Nov 23 10:29:54 UTC 2026", mode="MODE: fresh"):
    body = "".join(json.dumps(r) + "\n" for r in rows)
    sha = hashlib.sha256(body.encode()).hexdigest()
    name = f"lp-shard{shard}of16-try1.jsonl"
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
                             "checkpoint": "/x", "subset_id": "x", "success": ok})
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
        R = PS.record_groups(X, recs, "node")
        assert [r["group"] for r in R["rows"]] == ["node-a", "node-b"]
        assert close(sum(R["effect"].values()), 0.0, 1e-12)
    with tempfile.TemporaryDirectory() as tmp:
        subset, ledger, _ = made_up(tmp, n_eps=600, plant_node=True, seed=1)
        shards, _ = PS.load_pods16(tmp)
        keys, X, attr, info, pos_rows, recs = PS.build("first-frame", "dinov3", shards, subset, ledger)
        R = PS.record_groups(X, recs, "node")
        assert R["chi"][0][2] < 1e-6, R["chi"][0]
    with tempfile.TemporaryDirectory() as tmp:
        subset, ledger, _ = made_up(tmp, n_eps=600, plant_node=False, seed=2)
        shards, _ = PS.load_pods16(tmp)
        keys, X, attr, info, pos_rows, recs = PS.build("first-frame", "dinov3", shards, subset, ledger)
        R = PS.record_groups(X, recs, "node")
        assert R["chi"][0][2] > 0.001, R["chi"][0]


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


def test_gate():
    X = np.array([[1, 0, 1]] * 3 + [[0, 1, 0]] * 1)
    PS.LOGGED[("t", "c")] = (("75.000", "25.000", "75.000"), "made up")
    ok, got, want, _ = PS.gate("t", "c", X)
    assert ok and got == want
    PS.LOGGED[("t", "c")] = (("75.000", "25.000", "75.001"), "made up")
    assert not PS.gate("t", "c", X)[0]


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
