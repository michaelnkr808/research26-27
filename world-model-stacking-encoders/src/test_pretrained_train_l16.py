"""CPU checks that pretrained_train.py trains at 16 kept Wan blocks (experiments/2026-12-10-sixteen-layer-runs: --keep
0-15) on a tiny model: 16 block pairs built from a fake Wan checkpoint whose blocks 8 to 15 sit in its second shard, the
checkpoint and model.pt record 16 layers and the kept blocks, a resume with another --keep (or another mask) is refused,
the first-frame mask is stored, rollout.Policy.load rebuilds 16 block pairs from model.pt, and passing --action-mask all
(the Job's J) gives the same config, run identity and weights as omitting it.
Run from src/: python -m pytest -q test_pretrained_train_l16.py   (or python test_pretrained_train_l16.py)

Needs FastWAM 7faa711 importable and safetensors, as test_pretrained_train.py.
"""

import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

import pretrained_train as T
import rollout as R
from test_pretrained_sizing import SHARD1, SHARD2, TINY, fake_wan
from test_proxy_wam import fake_cache

SUITES = "suite_a,suite_b"
LENGTHS = (200, 150, 250)
KEEP16 = list(range(16))


def setup(d):
    fake_cache(d, SUITES.split(","), [], np.random.default_rng(0), n_eps=3, lengths=LENGTHS)
    fake_wan(d / "wan", n_blocks=16, split=8)


def argv(d, out, *extra, keep="0-15"):
    return ["--feats", str(d), "--t5", str(d / "t5"), "--suites", SUITES, "--wan-dir", str(d / "wan"), "--keep", keep,
            "--hidden", "48", "--action-hidden", "16", "--heads", "2", "--head-dim", "24", "--device", "cpu",
            "--global-batch", "32", "--micro-batch", "8", "--allow-any-micro-batch", "--buffer-episodes", "16",
            "--read-threads", "2", "--assemble-threads", "1", "--epochs", "1", "--out", str(d / out), *extra]


def run(a):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = T.main(a)
    return rc, buf.getvalue()


def blocks(state, expert):
    return sorted({int(k.split(".")[2]) for k in state if k.startswith(f"{expert}.blocks.")})


def refused(a, *words):
    try:
        run(a)
    except SystemExit as e:
        assert "different run" in str(e) and all(w in str(e) for w in words), e
        return
    raise AssertionError(f"a resume with {words} changed was accepted")


def test_sixteen_blocks_checkpoint_and_resume():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        setup(d)
        rc, _ = run(argv(d, "J16", "--max-steps", "2", "--ckpt-every", "1", "--stop-after", "1"))
        assert rc == 3
        ck = torch.load(d / "J16" / "ckpt.pt", map_location="cpu", weights_only=False)
        assert ck["step"] == 1 and ck["run_identity"]["keep"] == KEEP16
        assert ck["run_identity"]["model_kw"] == {**TINY, "layers": 16}, ck["run_identity"]["model_kw"]
        assert blocks(ck["model"], "video_expert") == KEEP16 and blocks(ck["model"], "action_expert") == KEEP16
        load = json.loads((d / "J16" / "load.json").read_text())
        assert load["shards_read"] == sorted([SHARD1, SHARD2]) and load["shards_not_read"] == [], load["shards_read"]
        refused(argv(d, "J16", "--max-steps", "2", "--ckpt-every", "1", keep="0-7"), "keep")
        refused(argv(d, "J16", "--max-steps", "2", "--ckpt-every", "1", keep="0-14"), "keep")
        refused(argv(d, "J16", "--max-steps", "2", "--ckpt-every", "1", "--action-mask", "first_frame"), "model_kw")
        rc, log = run(argv(d, "J16", "--max-steps", "2", "--ckpt-every", "1"))
        assert rc == 0 and "resuming from" in log
        mp = torch.load(d / "J16" / "model.pt", map_location="cpu", weights_only=False)
        cfg = mp["config"]
        assert cfg["keep"] == KEEP16 and cfg["keep_tag"] is None and cfg["model_kw"] == {**TINY, "layers": 16}
        assert "action_mask" not in cfg and "action_mask" not in cfg["model_kw"]
        assert blocks(mp["model"], "video_expert") == KEEP16 and blocks(mp["model"], "action_expert") == KEEP16
        cj = json.loads((d / "J16" / "config.json").read_text())
        assert cj["keep"] == KEEP16 and cj["model_kw"]["layers"] == 16
        orig = R.Featurizer
        R.Featurizer = lambda *a, **k: None
        try:
            pol = R.Policy.load(d / "J16", d / "t5", None, "cpu")
        finally:
            R.Featurizer = orig
        assert len(pol.model.video_expert.blocks) == len(pol.model.action_expert.blocks) == 16
        sd = pol.model.state_dict()
        assert set(sd) == set(mp["model"]) and all(torch.equal(sd[k], mp["model"][k]) for k in sd)


def test_sixteen_blocks_first_frame_mask_stored():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        setup(d)
        a = ("--max-steps", "2", "--ckpt-every", "1", "--action-mask", "first_frame")
        rc, _ = run(argv(d, "F16", *a, "--stop-after", "1"))
        assert rc == 3
        ck = torch.load(d / "F16" / "ckpt.pt", map_location="cpu", weights_only=False)
        assert ck["run_identity"]["model_kw"] == {**TINY, "action_mask": "first_frame", "layers": 16}
        cj = json.loads((d / "F16" / "config.json").read_text())
        assert cj["action_mask"] == "first_frame" and cj["model_kw"]["action_mask"] == "first_frame"
        refused(argv(d, "F16", "--max-steps", "2", "--ckpt-every", "1", "--action-mask", "all"), "model_kw")
        refused(argv(d, "F16", *a, keep="0-7"), "keep")
        rc, _ = run(argv(d, "F16", *a))
        assert rc == 0
        mp = torch.load(d / "F16" / "model.pt", map_location="cpu", weights_only=False)
        assert mp["config"]["action_mask"] == "first_frame"
        assert mp["config"]["model_kw"] == {**TINY, "action_mask": "first_frame", "layers": 16}
        assert blocks(mp["model"], "video_expert") == KEEP16 and blocks(mp["model"], "action_expert") == KEEP16
        orig = R.Featurizer
        R.Featurizer = lambda *a, **k: None
        try:
            pol = R.Policy.load(d / "F16", d / "t5", None, "cpu")
        finally:
            R.Featurizer = orig
        assert len(pol.model.action_expert.blocks) == 16 and pol.cfg["model_kw"]["action_mask"] == "first_frame"



def test_explicit_mask_all_equals_omitted():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        setup(d)
        for out, extra in (("OMIT", ()), ("ALL", ("--action-mask", "all"))):
            rc, _ = run(argv(d, out, "--max-steps", "2", "--ckpt-every", "1", "--stop-after", "1", *extra))
            assert rc == 3
        ck = {o: torch.load(d / o / "ckpt.pt", map_location="cpu", weights_only=False) for o in ("OMIT", "ALL")}
        assert ck["OMIT"]["run_identity"] == ck["ALL"]["run_identity"]
        cj = {o: json.loads((d / o / "config.json").read_text()) for o in ("OMIT", "ALL")}
        drop = lambda c: {k: v for k, v in c.items() if k not in ("out", "run_identity")}
        assert drop(cj["OMIT"]) == drop(cj["ALL"]) and "action_mask" not in cj["ALL"]
        assert cj["OMIT"]["run_identity"] == cj["ALL"]["run_identity"]
        assert all(torch.equal(ck["OMIT"]["model"][k], ck["ALL"]["model"][k]) for k in ck["OMIT"]["model"])
        rc, log = run(argv(d, "OMIT", "--max-steps", "2", "--ckpt-every", "1", "--action-mask", "all"))
        assert rc == 0 and "resuming from" in log


if __name__ == "__main__":
    test_sixteen_blocks_checkpoint_and_resume()
    test_sixteen_blocks_first_frame_mask_stored()
    test_explicit_mask_all_equals_omitted()
    print("all checks passed")
