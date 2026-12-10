"""Checks for step_records.py (the record writer, the two-run comparison and the section 3 verdict). Run from src/:
python test_step_records.py

Made-up records on a small torch module: the numbers are invented, the code paths (shards, hashes, floors, F, D, the
rules and the verdict) are the ones a real record goes through. test_two_card_split.py checks 6 and 7 compare real
records of the tiny FastWAMJoint.
"""

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

import step_records as R


def make_run(folder, start_seed=0, grad_scale=None, update_scale=None, loss_shift=0.0, part_shift=0.0, gn_shift=0.0,
             gn=2.0, gn_step=1.0, draws_seed=1, batch_tag=0, steps=5):
    torch.manual_seed(start_seed)
    m = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2))
    start = {n: p.detach().clone() for n, p in m.named_parameters()}
    rec = R.Recorder(folder, {"layout": "test"})
    rec.start(m)
    g = torch.Generator().manual_seed(0)
    for n, p in m.named_parameters():
        p.grad = torch.randn(p.shape, generator=g) * (grad_scale or {}).get(n, 1.0)
    rec.grads(m)
    hb = {"x": np.arange(6, dtype=np.float32) + batch_tag, "task": np.array([1, 2])}
    for s in range(steps):
        rec.step(s + 1, 1.0 + s + loss_shift, {"vae": 0.5, "action": 0.5 + s + part_shift}, gn + gn_step * s + gn_shift,
                 R.batch_hash(hb), R.tensors_hash([torch.full((2,), float(draws_seed + s))]))
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.copy_(start[n] + torch.randn(p.shape, generator=g) * 1e-3 * (update_scale or {}).get(n, 1.0))
    rec.finish(m, start)
    return m


def check_rel_and_compare(d):
    a, b = torch.tensor([3.0, 4.0]), torch.tensor([0.0, 0.0])
    assert R.rel_l2(a, a) == 0.0 and R.rel_l2(b, b) == 0.0 and R.rel_l2(a, b) == math.inf
    assert abs(R.rel_l2(a, b, 1e-8) - 5.0 / (1e-8 * math.sqrt(2))) < 1e-3 * 5.0 / (1e-8 * math.sqrt(2))
    assert abs(R.rel_l2(torch.tensor([3.0, 4.5]), a) - 0.5 / 5.0) < 1e-12
    assert R.FLOOR == {"grads": 1e-8, "update": 1e-10}
    assert R.RULES == {"loss_floor": 1e-6, "grads_floor": 1e-5, "update_floor": 1e-3, "factor": 2.0}
    print("1 ok: relative L2 with section 3's denominator floors (1e-8 gradients, 1e-10 updates); rule numbers "
          "1e-6, 1e-5, 1e-3 and 2 x F")
    R.SHARD_BYTES = 40
    make_run(d / "A1")
    make_run(d / "A2")
    c = R.compare(d / "A2", d / "A1")
    assert len({f for f in R.load(d / "A1")["grads"]["index"].values()}) > 1
    assert c["start_params_equal"] and all(c["batch_hashes_equal"]) and all(c["draw_hashes_equal"])
    assert c["max_abs_diff"]["loss"] == 0 and all(v == 0 for v in c["grads"]["rel_l2"].values())
    make_run(d / "X1", grad_scale={"1.weight": 1.001}, loss_shift=1e-4)
    c = R.compare(d / "X1", d / "A1")
    assert c["grads"]["worst"]["tensor"] == "1.weight" and abs(c["grads"]["worst"]["rel_l2"] - 1e-3) < 1e-6
    assert [k for k, v in c["grads"]["rel_l2"].items() if v] == ["1.weight"]
    assert all(abs(x - 1e-4) < 1e-9 for x in c["abs_diff_by_step"]["loss"])
    print("2 ok: compare: identical runs give zero; a 1e-3 change in one gradient tensor and a 1e-4 loss shift are "
          "found exactly where they are; shards read back")


def check_verdict(d):
    make_run(d / "A3", loss_shift=2e-7)
    ones = [d / "A1", d / "A2", d / "A3"]
    make_run(d / "S1", loss_shift=5e-7, gn_shift=1.5e-6, grad_scale={"1.weight": 1 + 1e-6},
             update_scale={"0.weight": 1 + 1e-4})
    make_run(d / "S2")
    v = R.verdict(ones, [d / "S1", d / "S2"])
    assert v["pass"] and v["steps"] == 5, {q: x["pass"] for q, x in v["quantities"].items()}
    ql = v["quantities"]["loss"]
    assert all(abs(f - 2e-7) < 1e-12 for f in ql["F_by_step"]) and all(abs(x - 5e-7) < 1e-12 for x in ql["D_by_step"])
    assert abs(ql["rule_by_step"][0] - 1e-6) < 1e-15 and abs(ql["rule_by_step"][4] - 5e-6) < 1e-15
    qg = v["quantities"]["grad_norm_pre_clip"]
    assert qg["pass"] and all(abs(x - 1.5e-6) < 1e-12 for x in qg["D_by_step"])
    assert all(abs(r - 1e-6 * (2.0 + s)) < 1e-15 for s, r in enumerate(qg["rule_by_step"]))
    assert v["quantities"]["grads"]["per_tensor"]["1.weight"]["rule"] == 1e-5
    assert v["quantities"]["update"]["per_tensor"]["0.weight"]["rule"] == 1e-3
    assert v["clip"]["active_in_any_run"]
    print("3 ok: a split run within every rule passes (loss D 5e-7 under max(2 x F, 1e-6 x |loss|) = 1e-6 at step 1; "
          "pre-clip norm D 1.5e-6 under 1e-6 x |norm of A1| = 2e-6 at step 1, its own scale, not the loss's; "
          "gradients 1e-6 under 1e-5; updates 1e-4 under 1e-3; hashes equal)")
    fails = {"loss": dict(loss_shift=1.5e-6), "parts/action": dict(part_shift=1.5e-6),
             "grad_norm_pre_clip": dict(gn_shift=2.5e-6), "grads": dict(grad_scale={"1.weight": 1 + 2e-5}),
             "update": dict(update_scale={"0.bias": 1.002}), "hashes:start": dict(start_seed=1),
             "hashes:batch": dict(batch_tag=1), "hashes:draws": dict(draws_seed=9)}
    for name, kw in fails.items():
        f = d / f"F-{name.replace(':', '-').replace('/', '-')}"
        make_run(f, **kw)
        v = R.verdict(ones, [d / "S2", f])
        failing = sorted(q for q, x in v["quantities"].items() if not x["pass"])
        q = name.split(":")[0]
        assert not v["pass"] and failing == [q], (name, failing)
        if q == "hashes":
            assert v["quantities"]["hashes"][name.split(":")[1]] is False
            assert sum(not v["quantities"]["hashes"][k] for k in ("start", "batch", "draws")) == 1, name
        if q in ("grads", "update"):
            assert v["quantities"][q]["failing"] == [next(iter(kw[next(iter(kw))]))], v["quantities"][q]["failing"]
    make_run(d / "A3n", loss_shift=1e-5)
    make_run(d / "S3", loss_shift=1.5e-5)
    v = R.verdict([d / "A1", d / "A2", d / "A3n"], [d / "S3"])
    assert v["quantities"]["loss"]["pass"] and abs(v["quantities"]["loss"]["rule_by_step"][0] - 2e-5) < 1e-12
    for n in ("A1c", "A2c", "S1c"):
        make_run(d / n, gn=0.2, gn_step=0.0)
    v = R.verdict([d / "A1c", d / "A2c"], [d / "S1c"])
    assert v["pass"] and not v["clip"]["active_in_any_run"]
    assert not any(s["clip_active"] for s in R.load(d / "A1c")["steps"])
    print("4 ok: one failure per rule, each caught alone: loss and a part (each 1.5e-6 over the 1e-6 floor), the "
          "pre-clip norm (2.5e-6 over 1e-6 x the A1 norm of 2), one gradient tensor (2e-5 over 1e-5), one update tensor (2e-3 over 1e-3), the start, batch and "
          "draw hashes; a large noise floor raises the rule to 2 x F; clip coverage reported, not judged")
    out = d / "cmp.json"
    assert R.main(["--one-card", *map(str, ones), "--split", str(d / "S1"), str(d / "S2"), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["pass"] is True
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
    print("5 ok: command line writes the verdict JSON and refuses to overwrite; a record folder is never overwritten")


def main():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        check_rel_and_compare(d)
        check_verdict(d)
    print("all checks passed")


if __name__ == "__main__":
    main()
