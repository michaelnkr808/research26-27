"""Tests of sast_head.py (B2, post hoc) with a small MADE-UP head and made-up direction tokens.

TEST-ONLY STAND-IN: the head here is a hand-built nn.Linear-shaped weight (index k fires on feature dimension k), saved in a
made-up checkpoint in a temporary folder. It is not Spatial-AST's head and no real feature or checkpoint is read; the tests
check the loading refusals, the conventions, the swapped input and the output rules, not any result.

  /opt/homebrew/bin/python3.11 -m pytest test_sast_head.py -q
"""
from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import pathlib
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import _paths
import common
import readout as ro
import sast_head as sh
from features import sha256_file

D = 768
N_AZ = 360


# ------------------------------------------------------------------------------------------------ made-up world
def made_up_head():
    """Stand-in head: W[k, k] = 1, bias 0, so a token 10 * e_k has argmax k."""
    W = np.zeros((N_AZ, D), dtype=np.float32)
    W[np.arange(N_AZ), np.arange(N_AZ)] = 1.0
    return W, np.zeros(N_AZ, dtype=np.float32)


def token(k):
    x = np.zeros(D, dtype=np.float32)
    x[int(k) % N_AZ] = 10.0
    return x


def save_ckpt(path, W, b, extra=None):
    model = {"azimuth_head.weight": torch.from_numpy(W), "azimuth_head.bias": torch.from_numpy(b),
             "doa_norm.weight": torch.ones(D), "blocks.0.attn.qkv.weight": torch.zeros(4, 4)}
    obj = {"model": model, "args": argparse.Namespace(model="build_AST")}
    if extra is not None:
        obj["extra"] = extra
    torch.save(obj, path)
    return Path(path)


def cfg_for(ckpt, resamples=200):
    cfg = copy.deepcopy(common.load_config())
    cfg["encoders"]["e2"]["checkpoint"]["sha256"] = sha256_file(ckpt)
    cfg["encoders"]["e2"]["checkpoint"]["bytes"] = Path(ckpt).stat().st_size
    cfg["scoring"]["bootstrap"]["resamples"] = resamples
    return cfg


def theirs_index(ours, conv):
    """The head index whose degree maps to this azimuth under conv (rounded to the head's 1-degree grid)."""
    return int(np.rint(sh.to_theirs(ours, conv))) % N_AZ


def make_run(tmp, rng, encode, n=40, n_rooms=5, n_ka=12, drop_inputs=()):
    """Fake run dir: scenes.jsonl (R1 test_a, test_b, test_30, plus a train scene the check must ignore), a known-answer
    clips.csv, and features/e2/dirtoken/<input>/0/pooled.npz whose tokens are encode(input, true azimuth) -> head index."""
    run = Path(tmp) / "run"
    scenes = []
    for st, length in (("test_a", 10), ("test_b", 10), ("test_30", 30), ("train", 10)):
        for i in range(n if st != "train" else 3):
            az = float(rng.uniform(-180, 180))
            scenes.append({"uid": f"R1-{length}-{st}-{i:04d}", "level": "R1", "length_s": float(length), "set": st, "index": i,
                           "room": f"room{i % n_rooms}", "sources": [{"source_id": "s0", "class": "dog", "azimuth_deg": az}]})
    scenes.append({"uid": "R2-10-test_b-0000", "level": "R2", "length_s": 10.0, "set": "test_b", "index": 0, "room": "room0",
                   "sources": [{"azimuth_deg": 40.0, "class": "dog"}, {"azimuth_deg": -40.0, "class": "speech"}]})
    run.mkdir(parents=True)
    (run / "scenes.jsonl").write_text("".join(json.dumps(s) + "\n" for s in scenes), encoding="utf-8")
    ka = []
    for i in range(n_ka):
        az = [30.0, -30.0, 60.0, -60.0, 90.0, -90.0][i % 6]
        ka.append({"clip_id": f"c{i:02d}", "scene": f"kroom{i % 3}", "azimuth_deg": az, "true_side": "left" if az > 0 else "right"})
    ka_csv = Path(tmp) / "clips.csv"
    with open(ka_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["clip_id", "scene", "azimuth_deg", "true_side"])
        w.writeheader()
        w.writerows(ka)
    files = [(s["uid"], s["sources"][0]["azimuth_deg"], s["set"]) for s in scenes if s["level"] == "R1"]
    files += [("KA-" + k["clip_id"], k["azimuth_deg"], "ka") for k in ka]
    for inp in ("two_ear", "swapped", "one_channel"):
        if inp in drop_inputs:
            continue
        keep = [f for f in files if not (inp == "swapped" and f[2] == "test_b")]      # set B has no exchanged-ears input
        d = run / "features" / "e2" / "dirtoken" / inp / "0"
        d.mkdir(parents=True)
        np.savez(d / "pooled.npz", uids=np.asarray([f[0] for f in keep], dtype=str),
                 X=np.stack([token(encode(inp, f[1])) for f in keep]))
    return run, ka_csv, scenes


def row(summary, group, inp, conv):
    return next(r for r in summary["rows"] if r["group"] == group and r["input"] == inp and r.get("convention") == conv)


@pytest.fixture
def b2():
    return sh.load_b2_config()


@pytest.fixture
def ckpt(tmp_path):
    W, b = made_up_head()
    return save_ckpt(tmp_path / "made_up_head.pth", W, b)


# ------------------------------------------------------------------------------------------------ conventions
def test_convention_round_trips(b2):
    grid = np.arange(-180.0, 180.0, 1.0)
    for name, c in b2["conventions"]["candidates"].items():
        assert np.allclose(sh.to_ours(sh.to_theirs(grid, c), c), grid), name
        k = np.arange(N_AZ)
        assert np.allclose(sh.to_theirs(sh.to_ours(k, c), c), k), name
    c1 = b2["conventions"]["candidates"]["C1"]
    # release frame (data/dataset.py): 0 = right (+x), 90 = front (-z), 180 = left (-x), 270 = back (+z)
    assert sh.to_ours([0, 90, 180, 270], c1).tolist() == [-90.0, 0.0, 90.0, -180.0]
    assert b2["conventions"]["primary"] == "C1"


def test_candidates_are_the_four_axis_maps(b2):
    c = b2["conventions"]["candidates"]
    probe = np.array([0.0, 90.0, 180.0, 270.0])           # right, front, left, back in the release's frame
    got = {n: tuple(sh.to_ours(probe, cc).tolist()) for n, cc in c.items()}
    assert len(set(got.values())) == 4
    assert got["C2"] == (90.0, 0.0, -90.0, -180.0)         # sides swapped, front/back kept
    assert got["C3"] == (-90.0, -180.0, 90.0, 0.0)         # front/back swapped, sides kept
    assert got["C4"] == (90.0, -180.0, -90.0, 0.0)         # both swapped (half turn)


# ------------------------------------------------------------------------------------------------ head loading
def test_loads_only_the_head(ckpt, b2):
    cfg = cfg_for(ckpt)
    pins = cfg["encoders"]["e2"]["checkpoint"]
    W, b, info = sh.load_azimuth_head(ckpt, pins["sha256"], pins["bytes"])
    assert W.shape == (N_AZ, D) and b.shape == (N_AZ,)
    assert info["keys_used"] == ["azimuth_head.weight", "azimuth_head.bias"] and info["n_keys_in_checkpoint"] == 4
    assert sh.argmax_index(sh.head_logits(np.stack([token(5), token(300)]), W, b)).tolist() == [5, 300]


def test_sha_and_size_refused(ckpt, tmp_path, b2):
    pins = cfg_for(ckpt)["encoders"]["e2"]["checkpoint"]
    with pytest.raises(RuntimeError, match="sha256"):
        sh.load_azimuth_head(ckpt, "0" * 64, pins["bytes"])
    with pytest.raises(RuntimeError, match="bytes"):
        sh.load_azimuth_head(ckpt, pins["sha256"], pins["bytes"] + 1)
    # the real config's pins refuse the made-up checkpoint, through the CLI, and nothing is written
    rng = np.random.default_rng(0)
    run, ka_csv, _ = make_run(tmp_path, rng, lambda inp, az: 0)
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="sha256|bytes"):
        sh.main(["--checkpoint", str(ckpt), "--run", str(run), "--out", str(out), "--known-answer", str(ka_csv)])
    assert not out.exists()


def test_disallowed_global_refused(tmp_path):
    W, b = made_up_head()
    p = save_ckpt(tmp_path / "bad.pth", W, b, extra=pathlib.PurePosixPath("x"))
    with pytest.raises(RuntimeError, match="allow list"):
        sh.load_azimuth_head(p, sha256_file(p), p.stat().st_size)


def test_wrong_head_shape_refused(tmp_path):
    W, b = made_up_head()
    p = save_ckpt(tmp_path / "small.pth", W[:, :64].copy(), b)
    with pytest.raises(ValueError, match="shapes"):
        sh.load_azimuth_head(p, sha256_file(p), p.stat().st_size)


# ------------------------------------------------------------------------------------------------ whole check
def test_primary_right_and_mirror_flips_sides(ckpt, tmp_path, b2):
    """Tokens built so the head is right under C1: C1 scores every side right, C2 (mirror) every side wrong,
    C3 keeps sides and swaps front/back, C4 swaps both. Exchanged ears encoded as the mirror image flip under C1."""
    c1 = b2["conventions"]["candidates"]["C1"]

    def encode(inp, az):
        if inp == "two_ear":
            return theirs_index(az, c1)
        if inp == "swapped":
            return theirs_index(-az, c1)
        return 90                                            # one channel: straight ahead under C1

    rng = np.random.default_rng(1)
    run, ka_csv, _ = make_run(tmp_path, rng, encode)
    s = sh.run(cfg_for(ckpt), b2, run, ckpt, tmp_path / "out", ka_csv, log=lambda *a: None)
    for g in ("known_answer", "R1-10-test_a", "R1-10-test_b", "R1-30-test_30"):
        r1 = row(s, g, "two_ear", "C1")
        assert r1["lr"]["mean"] == 1.0 and r1["fb"]["mean"] == 1.0 and r1["median_err_deg"]["mean"] <= 0.5, g
        assert row(s, g, "two_ear", "C2")["lr"]["mean"] == 0.0 and row(s, g, "two_ear", "C2")["fb"]["mean"] == 1.0
        assert row(s, g, "two_ear", "C3")["lr"]["mean"] == 1.0 and row(s, g, "two_ear", "C3")["fb"]["mean"] == 0.0
        assert row(s, g, "two_ear", "C4")["lr"]["mean"] == 0.0 and row(s, g, "two_ear", "C4")["fb"]["mean"] == 0.0
    for g in ("known_answer", "R1-10-test_a", "R1-30-test_30"):
        assert row(s, g, "swapped", "C1")["flip_share"]["mean"] == 1.0
        # flip_share is scored against the TRUE side, so it reverses between C1 and C2 (it is 1 - left/right of the input)
        assert row(s, g, "swapped", "C2")["flip_share"]["mean"] == 0.0
        # the convention-free check: each file's exchanged-ears side differs from its own two-ear side, under any candidate
        sc = next(r for r in s["rows"] if r["group"] == g and r["input"] == "swapped_vs_two_ear")
        assert sc["side_change"]["mean"] == 1.0 and sc["same_under_every_candidate"] is True
    # one channel at index 90 = 0 degrees under C1: readout.side calls it right; counted as on-axis
    oc = row(s, "known_answer", "one_channel", "C1")
    assert oc["n_pred_on_axis"] == oc["n_items"] and abs(oc["lr"]["mean"] - 0.5) < 1e-9
    # set B has no exchanged-ears input and the config does not ask for it; train and R2 scenes are not scored
    assert not [r for r in s["rows"] if r["group"] == "R1-10-test_b" and r["input"] == "swapped"]
    assert s["meta"]["n_files"]["R1-10-test_a/two_ear"] == 40 and s["meta"]["n_files"]["known_answer/two_ear"] == 12
    # no pass/fail label anywhere
    text = json.dumps(s)
    assert "passed" not in text and "FAIL" not in text and "labels" not in text


def test_outputs_and_raw_index(ckpt, tmp_path, b2):
    c1 = b2["conventions"]["candidates"]["C1"]
    rng = np.random.default_rng(2)
    run, ka_csv, scenes = make_run(tmp_path, rng, lambda inp, az: theirs_index(az, c1))
    out = tmp_path / "out"
    sh.run(cfg_for(ckpt), b2, run, ckpt, out, ka_csv, log=lambda *a: None)
    lines = [json.loads(l) for l in (out / "predictions.jsonl").read_text().splitlines()]
    assert {l["group"] for l in lines} == {"known_answer", "R1-10-test_a", "R1-10-test_b", "R1-30-test_30"}
    for l in lines[:20]:
        assert l["argmax_index"] == theirs_index(l["true_azimuth_deg"], c1)
        for c, cc in b2["conventions"]["candidates"].items():           # every candidate re-derivable from the raw index
            assert l["pred_azimuth_deg"][c] == pytest.approx(float(sh.to_ours(l["argmax_index"], cc)))
    z = np.load(out / "logits_two_ear.npz")
    assert z["logits"].shape[1] == N_AZ and len(z["uids"]) == len(z["logits"])
    buf = io.StringIO()
    sh.print_table(json.loads((out / "summary.json").read_text()), buf)
    assert "Primary convention C1" in buf.getvalue() and "R1-30-test_30" in buf.getvalue()


def test_overwrite_refused(ckpt, tmp_path, b2):
    rng = np.random.default_rng(3)
    run, ka_csv, _ = make_run(tmp_path, rng, lambda inp, az: 0)
    out = tmp_path / "out"
    sh.run(cfg_for(ckpt), b2, run, ckpt, out, ka_csv, log=lambda *a: None)
    before = (out / "summary.json").read_bytes()
    with pytest.raises(FileExistsError):
        sh.run(cfg_for(ckpt), b2, run, ckpt, out, ka_csv, log=lambda *a: None)
    assert (out / "summary.json").read_bytes() == before
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileExistsError):
        sh.run(cfg_for(ckpt), b2, run, ckpt, empty, ka_csv, log=lambda *a: None)


def test_default_out_beside_run(ckpt, tmp_path, b2):
    rng = np.random.default_rng(4)
    run, ka_csv, _ = make_run(tmp_path, rng, lambda inp, az: 0, drop_inputs=("one_channel",))
    s = sh.run(cfg_for(ckpt), b2, run, ckpt, None, ka_csv, log=lambda *a: None)
    assert (run.parent / "b2-sast-head-v1" / "summary.json").exists() and not (run / "b2-sast-head-v1").exists()
    notes = [r for r in s["rows"] if r.get("note")]
    assert {(r["group"], r["input"]) for r in notes} == {(g, "one_channel") for g in ("known_answer", "R1-10-test_a", "R1-10-test_b", "R1-30-test_30")}


# ------------------------------------------------------------------------------------------------ side change, primary
def test_side_change_is_convention_free_and_uid_matched(b2):
    sc_cfg = copy.deepcopy(common.load_config()["scoring"])
    sc_cfg["bootstrap"]["resamples"] = 200
    true = np.array([40.0, -60.0, 120.0, -150.0, 5.0, 100.0, -30.0, 70.0])           # 5.0 is not scored (10-degree rule)
    k_two = np.array([200, 10, 150, 300, 100, 90, 330, 180])                          # 90 is on the axis
    k_swap = np.array([20, 200, 160, 120, 300, 200, 10, 270])                         # 270 is on the axis
    m = sh.side_change(k_two, k_swap, true, [f"r{i % 3}" for i in range(8)], sc_cfg)
    # scored: files 0,1,2,3,6 (5 and 7 have an on-axis prediction, 4 is not scored); changed: 0, 1, 3 -> 3 of 5
    assert m["n_lr_scored"] == 7 and m["n_on_axis_left_out"] == 2
    assert m["side_change"]["mean"] == pytest.approx(3 / 5)
    # under every candidate, the per-file side change equals the index-side change for off-axis predictions
    off = (sh.index_side(k_two) != 0) & (sh.index_side(k_swap) != 0)
    for c in b2["conventions"]["candidates"].values():
        a, s = ro.side(sh.to_ours(k_two, c)), ro.side(sh.to_ours(k_swap, c))
        assert ((a != s) == (sh.index_side(k_two) != sh.index_side(k_swap)))[off].all()


def test_side_change_catches_a_head_that_ignores_the_ears(ckpt, tmp_path, b2):
    """A head that gives the same index whatever the ear order: side change 0 (it is convention-free); flip_share against
    the true side is then 0 under C1 and 1 under C2, so flip_share alone would not show it."""
    c1 = b2["conventions"]["candidates"]["C1"]
    rng = np.random.default_rng(5)
    run, ka_csv, _ = make_run(tmp_path, rng, lambda inp, az: theirs_index(az, c1))   # swapped encoded like two_ear
    s = sh.run(cfg_for(ckpt), b2, run, ckpt, tmp_path / "out", ka_csv, log=lambda *a: None)
    for g in ("known_answer", "R1-10-test_a", "R1-30-test_30"):
        sc = next(r for r in s["rows"] if r["group"] == g and r["input"] == "swapped_vs_two_ear")
        assert sc["side_change"]["mean"] == 0.0
    assert not [r for r in s["rows"] if r["group"] == "R1-10-test_b" and r["input"] == "swapped_vs_two_ear"]


def test_primary_is_fixed_in_code(tmp_path, b2):
    for change in ({"primary": "C2"}, {"candidates": {**b2["conventions"]["candidates"], "C1": {"sign": -1, "offset_deg": 90}}}):
        bad = copy.deepcopy(b2)
        bad["conventions"].update(change)
        p = tmp_path / "b2.yaml"
        p.write_text(yaml.safe_dump(bad), encoding="utf-8")
        with pytest.raises(ValueError, match="C1"):
            sh.load_b2_config(p)
