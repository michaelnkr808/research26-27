"""Checks for step_records.py (the record writer and the offline comparison). Run from src/: python test_step_records.py

Synthetic records on a small torch module: the numbers are made up, the code paths (shards, hashes, floors, F and D)
are the ones a real record goes through. test_two_card_split.py check 6 compares real records of the tiny FastWAMJoint.
"""

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

import step_records as R


def make_run(folder, seed=0, start_seed=0, perturb=None, loss_shift=0.0, gn=2.0, draws_seed=1, steps=3):
    torch.manual_seed(start_seed)
    m = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2))
    start = {n: p.detach().clone() for n, p in m.named_parameters()}
    rec = R.Recorder(folder, {"layout": "test"})
    rec.start(m)
    g = torch.Generator().manual_seed(seed)
    for n, p in m.named_parameters():
        p.grad = torch.randn(p.shape, generator=g)
    if perturb:
        dict(m.named_parameters())[perturb].grad.mul_(1.001)
    rec.grads(m)
    hb = {"x": np.arange(6, dtype=np.float32), "task": np.array([1, 2])}
    for s in range(steps):
        rec.step(s + 1, 1.0 + s + loss_shift, {"vae": 0.5 + loss_shift, "action": 0.5 + s}, gn,
                 R.batch_hash(hb), R.tensors_hash([torch.full((2,), float(draws_seed + s))]))
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.add_(torch.randn(p.shape, generator=g) * 1e-3)
    rec.finish(m, start)
    return m


def main():
    a, b = torch.tensor([3.0, 4.0]), torch.tensor([0.0, 0.0])
    assert R.rel_l2(a, a) == 0.0 and R.rel_l2(b, b) == 0.0 and R.rel_l2(a, b) == math.inf
    assert abs(R.rel_l2(a, b, 1e-8) - 5.0 / (1e-8 * math.sqrt(2))) < 1e-3 * 5.0 / (1e-8 * math.sqrt(2))
    assert abs(R.rel_l2(torch.tensor([3.0, 4.5]), a) - 0.5 / 5.0) < 1e-12
    assert R.rel_l2(torch.tensor([3.0, 4.5]), a, 1e-8) == R.rel_l2(torch.tensor([3.0, 4.5]), a)
    assert R.FLOOR == {"grads": 1e-8, "update": 1e-10}
    print("1 ok: relative L2 with the amendment's denominator floors (1e-8 gradients, 1e-10 updates)")

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        R.SHARD_BYTES = 40                       # several shards even for this small module
        make_run(d / "A1")
        make_run(d / "A2")
        c = R.compare(d / "A2", d / "A1")
        assert len({f for f in R.load(d / "A1")["grads"]["index"].values()}) > 1
        assert c["start_params_equal"] and all(c["batch_hashes_equal"]) and all(c["draw_hashes_equal"])
        assert c["max_abs_diff"]["loss"] == 0 and c["max_abs_diff"]["grad_norm_pre_clip"] == 0
        assert all(v == 0 for v in c["grads"]["rel_l2"].values()) and all(v == 0 for v in c["update"]["rel_l2"].values())
        assert c["clip_active"]["a"] == [True] * 3
        make_run(d / "S1", perturb="1.weight", loss_shift=1e-4)
        c = R.compare(d / "S1", d / "A1")
        assert c["grads"]["worst"]["tensor"] == "1.weight" and abs(c["grads"]["worst"]["rel_l2"] - 1e-3) < 1e-6
        assert [k for k, v in c["grads"]["rel_l2"].items() if v] == ["1.weight"]
        assert abs(c["max_abs_diff"]["loss"] - 1e-4) < 1e-9 and abs(c["max_abs_diff"]["parts"]["vae"] - 1e-4) < 1e-9
        assert c["max_abs_diff"]["parts"]["action"] == 0
        make_run(d / "X", start_seed=1, draws_seed=7)
        c = R.compare(d / "X", d / "A1")
        assert not c["start_params_equal"] and not any(c["draw_hashes_equal"]) and all(c["batch_hashes_equal"])
        print("2 ok: compare: identical runs give zero everywhere; a 1e-3 change in one gradient tensor and a 1e-4 "
              "loss shift are found exactly where they are; different start and draws are flagged by their hashes")

        make_run(d / "A3", loss_shift=2e-7)
        make_run(d / "S2", perturb="0.bias", loss_shift=-3e-7)
        fd = R.floor_and_split([d / "A1", d / "A2", d / "A3"], [d / "S1", d / "S2"])
        assert abs(fd["F"]["scalars"]["loss"] - 2e-7) < 1e-12, fd["F"]["scalars"]
        assert abs(fd["D"]["scalars"]["loss"] - 1e-4) < 1e-9
        assert fd["D"]["grads"]["rel_l2"]["1.weight"] > 0 and fd["D"]["grads"]["rel_l2"]["0.bias"] > 0
        assert fd["F"]["grads"]["worst"]["rel_l2"] == 0 and fd["F"]["hashes_equal"] and fd["D"]["hashes_equal"]
        assert len(fd["pairs"]) == 3 + 2
        out = d / "cmp.json"
        assert R.main(["--one-card", str(d / "A1"), str(d / "A2"), str(d / "A3"), "--split", str(d / "S1"),
                       str(d / "S2"), "--out", str(out)]) == 0
        assert json.loads(out.read_text())["D"]["scalars"] == fd["D"]["scalars"]
        try:
            R.main([str(d / "S1"), str(d / "A1"), "--out", str(out)])
            raise AssertionError("an existing --out was overwritten")
        except SystemExit:
            pass
        try:
            R.Recorder(d / "A1", {})
            raise AssertionError("an existing record was overwritten")
        except FileExistsError:
            pass
        print("3 ok: F over the one-card pairs and D of each split run against the first; command line writes the same "
              "JSON and refuses to overwrite; a record folder is never overwritten")
    print("all checks passed")


if __name__ == "__main__":
    main()
