"""Checks for step_records.py (the record writer, the two-run comparison and the section 3 verdict). Run from src/:
python test_step_records.py

Made-up records on a small torch module: the numbers are invented, the code paths (shards, hashes, floors, F, D, the
rules and the verdict) are the ones a real record goes through. test_two_card_split.py checks 6 and 7 compare real
records of the tiny FastWAMJoint.
"""

import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

import step_records as R


def named_module():
    """Seven layer pairs named as the model's (video_expert.blocks.i, action_expert.blocks.i), for section 5's groups."""
    return torch.nn.ModuleDict({e: torch.nn.ModuleDict({"blocks": torch.nn.ModuleList(
        [torch.nn.Linear(2, 2) for _ in range(7)])}) for e in ("video_expert", "action_expert")})


def make_run(folder, start_seed=0, grad_scale=None, update_scale=None, loss_shift=0.0, part_shift=0.0, gn_shift=0.0,
             gn=2.0, gn_step=1.0, draws_seed=1, batch_tag=0, steps=5, named=False):
    torch.manual_seed(start_seed)
    m = named_module() if named else torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2))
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


def check_exact_and_sha(d):
    rec = R.load(d / "A1")
    for kind in ("grads", "update"):
        assert set(rec[kind]["sha256"]) == set(rec[kind]["index"])
        for name, x in R._tensors(d / "A1", rec, kind):
            assert rec[kind]["sha256"][name] == R.tensor_sha256(x)
            assert rec[kind]["sha256"][name] == hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
    for s in rec["steps"]:
        ex = s["exact"]
        assert float.fromhex(ex["loss"]) == s["loss"] and float.fromhex(ex["grad_norm_pre_clip"]) == s["grad_norm_pre_clip"]
        assert float.fromhex(ex["clip_coef"]) == s["clip_coef"]
        assert all(float.fromhex(ex["parts"][k]) == v for k, v in s["parts"].items())
    print("6 ok: record.json holds the sha256 of every gradient and update tensor as written (the bytes read back "
          "hash the same) and each step's loss, parts, pre-clip norm and clip coefficient as float.hex(), exact")


def _drop_sha(folder):
    p = Path(folder) / "record.json"
    rec = json.loads(p.read_text())
    for kind in ("grads", "update"):
        rec[kind].pop("sha256")
    for s in rec["steps"]:
        s.pop("exact")
    p.write_text(json.dumps(rec))


def check_bit_equal(d):
    ones = [d / "A1", d / "A2"]
    b = R.bit_equal(ones)
    assert b["equal"] and b["pass"] and b["differs"] == [] and b["n_compared"]["grads"] == 4
    assert b["n_compared"]["scalars_and_hashes"] == 2 + 5 * 8
    make_run(d / "B1", grad_scale={"1.weight": 1 + 1e-7}, loss_shift=1e-12)
    b = R.bit_equal(ones + [d / "B1"])
    assert not b["equal"] and not b["pass"]
    assert b["differing_quantities"] == [f"step{i}/loss" for i in range(1, 6)] + ["grads:1.weight"], \
        b["differing_quantities"]
    make_run(d / "B2", update_scale={"0.bias": 1 + 1e-3}, part_shift=1e-15, gn_shift=1e-9)
    b = R.bit_equal([d / "A1", d / "B2"])
    q = b["differing_quantities"]
    assert "update:0.bias" in q and "step1/parts/action" in q and "step1/grad_norm_pre_clip" in q, q
    assert "step1/clip_coef" in q and "step1/parts/vae" not in q and not any(x.startswith("grads:") for x in q)
    make_run(d / "B3", steps=4)
    assert "n_steps" in R.bit_equal([d / "A1", d / "B3"])["differing_quantities"]
    make_run(d / "B4", draws_seed=2)
    assert R.bit_equal([d / "A1", d / "B4"])["differing_quantities"] == [f"step{i}/draws_sha256" for i in range(1, 6)]
    make_run(d / "C1")
    make_run(d / "C2", grad_scale={"1.weight": 1 + 2e-5}, update_scale={"0.bias": 1.0005}, loss_shift=5e-7,
             gn_shift=3e-6)
    b = R.bit_equal([d / "C1", d / "C2"], floors_against=d / "A1")
    af = b["against_p3_floors"]
    sc = {(x["quantity"], x["step"]): x for x in af["scalars"]}
    assert sc[("loss", 1)]["within"] and abs(sc[("loss", 1)]["abs_diff"] - 5e-7) < 1e-12 and sc[("loss", 1)]["floor"] == 1e-6
    assert not sc[("grad_norm_pre_clip", 1)]["within"] and abs(sc[("grad_norm_pre_clip", 1)]["floor"] - 2e-6) < 1e-15
    tt = {(x["kind"], x["tensor"]): x for x in af["tensors"]}
    assert set(tt) == {("grads", "1.weight"), ("update", "0.bias")}
    assert not tt[("grads", "1.weight")]["within"] and tt[("update", "0.bias")]["within"]
    assert abs(tt[("grads", "1.weight")]["rel_l2"] - 2e-5) < 1e-7 and not af["all_within"]
    assert ("clip_coef", 1) not in sc
    for f in ("A2", "B1"):
        make_run(d / f"N{f}", grad_scale={"1.weight": 1 + 1e-7} if f == "B1" else None,
                 loss_shift=1e-12 if f == "B1" else 0.0)
        _drop_sha(d / f"N{f}")
    old = R.bit_equal([d / "A1", d / "NA2", d / "NB1"])
    assert old["differing_quantities"] == [f"step{i}/loss" for i in range(1, 6)] + ["grads:1.weight"]
    print("7 ok: bitequal: equal runs give no difference; a last-bit change in one gradient tensor, one update tensor, "
          "the loss, a part, the pre-clip norm (and so the clip coefficient), the draws or the step count is listed by "
          "name and nothing else is; --floors-against lists each difference against P3's floors; records written "
          "before the sha256 entries are hashed from their shards")


def check_hard(d):
    h = R.hard_items([d / "A1", d / "A2", d / "C1"])
    assert h["pass"] and h["failing"] == [] and h["clip"]["active_in_any_run"] and h["steps_compared"] == 5
    for name, kw, what in (("H1", dict(start_seed=1), "start"), ("H2", dict(batch_tag=1), "batch"),
                           ("H3", dict(draws_seed=9), "draws"), ("H4", dict(loss_shift=1e-15), "step1_loss"),
                           ("H5", dict(part_shift=1e-15), "step1_parts/action")):
        make_run(d / name, **kw)
        h = R.hard_items([d / "A1", d / "A2", d / name])
        assert not h["pass"] and h["failing"] == [what], (name, h["failing"])
    make_run(d / "H6", gn_shift=1e-3, grad_scale={"0.weight": 2.0}, update_scale={"0.weight": 2.0})
    assert R.hard_items([d / "A1", d / "H6"])["pass"]
    for n in ("H7", "H8"):
        make_run(d / n, gn=0.2, gn_step=0.0)
    h = R.hard_items([d / "H7", d / "H8"])
    assert h["pass"] and not h["clip"]["active_in_any_run"]
    print("8 ok: hard items: start, batch and draw hashes and the step-1 loss and each step-1 part must be bit-equal in "
          "all runs (each broken alone, by as little as 1e-15, fails alone); the gradient norm and the tensors are not "
          "hard items; clipping coverage reported")


def check_p3(d):
    make_run(d / "PA", named=True)
    make_run(d / "PS0", named=True)
    v = R.p3(d / "PA", [d / "PS0"])
    r = v["runs"][str(d / "PS0")]
    assert v["pass"] and r["n_not_bit_equal"] == {"scalars": 0, "grads": 0, "update": 0}
    assert set(r["section5_groups"]) == set(R.P3_GROUPS)
    g = r["section5_groups"]["action_expert.blocks.6."]
    assert set(g["grads"]) == {"action_expert.blocks.6.weight", "action_expert.blocks.6.bias"}
    assert g["update"]["action_expert.blocks.6.bias"] == {"bit_equal": True, "rel_l2": 0.0, "floor": 1e-3, "within": True}
    make_run(d / "PS1", named=True, loss_shift=5e-7, gn_shift=1.5e-6,
             grad_scale={"video_expert.blocks.5.weight": 1 + 1e-6}, update_scale={"action_expert.blocks.6.bias": 1.0001})
    v = R.p3(d / "PA", [d / "PS0", d / "PS1"])
    r = v["runs"][str(d / "PS1")]
    assert v["pass"] and r["pass"] and r["scalars_failing"] == []
    assert r["n_not_bit_equal"] == {"scalars": 10, "grads": 1, "update": 1}, r["n_not_bit_equal"]
    assert r["tensors_not_bit_equal"]["grads"][0]["tensor"] == "video_expert.blocks.5.weight"
    assert not r["section5_groups"]["video_expert.blocks.5."]["grads"]["video_expert.blocks.5.weight"]["bit_equal"]
    for name, kw, fails in (("PF1", dict(loss_shift=1.5e-6), "loss"), ("PF2", dict(part_shift=1.5e-6), "parts/action"),
                            ("PF3", dict(gn_shift=2.5e-6), "grad_norm_pre_clip"),
                            ("PF4", dict(grad_scale={"video_expert.blocks.6.weight": 1 + 2e-5}), "grads"),
                            ("PF5", dict(update_scale={"action_expert.blocks.5.weight": 1.002}), "update")):
        make_run(d / name, named=True, **kw)
        v = R.p3(d / "PA", [d / "PS0", d / name])
        r = v["runs"][str(d / name)]
        assert not v["pass"] and not r["pass"] and v["runs"][str(d / "PS0")]["pass"]
        if fails in ("grads", "update"):
            assert r["scalars_failing"] == [] and len(r["tensors_failing"][fails]) == 1
        else:
            assert {x["quantity"] for x in r["scalars_failing"]} == {fails} and not any(r["tensors_failing"].values())
    make_run(d / "PA2", named=True, loss_shift=1e-5)
    make_run(d / "PS2", named=True, loss_shift=1.5e-5)
    assert R.verdict([d / "PA", d / "PS0", d / "PA2"], [d / "PS2"])["quantities"]["loss"]["pass"]
    assert not R.p3(d / "PA", [d / "PS2"])["pass"]
    print("9 ok: p3: Job 1's floors only (loss and parts 1e-6 x |loss of A1|, pre-clip norm 1e-6 x A1's, gradients "
          "1e-5, updates 1e-3), each broken alone fails alone; every scalar and tensor not bit-equal is listed with its "
          "floor; the four section 5 groups tensor by tensor; no 2 x F term (a split run the Job 1 verdict passes on a "
          "large F fails p3)")


def check_cli(d):
    out = d / "be.json"
    assert R.main(["bitequal", str(d / "A1"), str(d / "A2"), str(d / "B1"), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["pass"] is False
    assert R.main(["bitequal", str(d / "C1"), str(d / "C2"), "--floors-against", str(d / "A1"), "--out",
                   str(d / "be2.json")]) == 0
    assert "against_p3_floors" in json.loads((d / "be2.json").read_text())
    assert R.main(["hard", str(d / "A1"), str(d / "H1"), "--out", str(d / "h.json")]) == 0
    assert json.loads((d / "h.json").read_text())["failing"] == ["start"]
    assert R.main(["p3", "--reference", str(d / "PA"), "--split", str(d / "PS0"), str(d / "PF4"), "--out",
                   str(d / "p3.json")]) == 0
    assert json.loads((d / "p3.json").read_text())["pass"] is False
    for argv in (["bitequal", str(d / "A1"), "--out", str(d / "x.json")], ["hard", str(d / "A1")]):
        try:
            R.main(argv)
            raise AssertionError("one record folder accepted")
        except SystemExit as e:
            assert e.code != 0
    try:
        R.main(["hard", str(d / "A1"), str(d / "A2"), "--out", str(d / "h.json")])
        raise AssertionError("an existing --out was overwritten")
    except SystemExit:
        pass
    try:
        R.main(["p3", "--reference", str(d / "missing"), "--split", str(d / "PS0"), "--out", str(d / "p3m.json")])
        raise AssertionError("a missing record was accepted")
    except FileNotFoundError:
        pass
    assert not (d / "p3m.json").exists()
    print("10 ok: command line bitequal, hard and p3 write their JSON and return 0 whatever the outcome; one record, "
          "an existing --out or a missing record is an error")


def check_p3_steps_and_hashes(d):
    for name, kw, item in (("Q1", dict(steps=4), "steps: 4 recorded, the reference has 5"),
                           ("Q2", dict(start_seed=1), "start hash differs"), ("Q3", dict(batch_tag=1), "batch hash differs"),
                           ("Q4", dict(draws_seed=9), "draws hash differs")):
        make_run(d / name, named=True, **kw)
        v = R.p3(d / "PA", [d / "PS0", d / name])
        r = v["runs"][str(d / name)]
        assert not v["pass"] and not r["pass"] and item in r["failing_items"], (name, r["failing_items"])
        if name != "Q2":
            assert r["failing_items"] == [item], (name, r["failing_items"])
    r = R.p3(d / "PA", [d / "PS0"])["runs"][str(d / "PS0")]
    assert r["steps_equal"] and r["failing_items"] == [] and r["steps"] == [5, 5]
    print("11 ok: p3 fails a split run with fewer recorded steps than the reference, or with a different start, batch "
          "or draw hash, and names it; it does not judge only the steps both runs have")


def _set_scalar(folder, step, key, value):
    p = Path(folder) / "record.json"
    rec = json.loads(p.read_text())
    s = rec["steps"][step - 1]
    if key.startswith("parts/"):
        s["parts"][key[len("parts/"):]] = value
    else:
        s[key] = value
    p.write_text(json.dumps(rec))


def check_non_finite(d):
    cases = []
    for name, key, val in (("NF1", "loss", float("nan")), ("NF2", "parts/vae", float("inf")),
                           ("NF3", "grad_norm_pre_clip", float("nan")), ("NF4", "clip_coef", float("-inf"))):
        make_run(d / name, named=True)
        _set_scalar(d / name, 3, key, val)
        cases.append((name, key))
    make_run(d / "NF5", named=True)
    _set_scalar(d / "NF5", 3, "loss", float("nan"))
    calls = {"bitequal": lambda f: R.bit_equal([d / "PA", f]), "hard": lambda f: R.hard_items([d / "PA", f]),
             "p3 split": lambda f: R.p3(d / "PA", [f]), "p3 reference": lambda f: R.p3(f, [d / "PA"]),
             "bitequal floors": lambda f: R.bit_equal([d / "PA", d / "PS0"], floors_against=f)}
    for name, key in cases:
        for what, fn in calls.items():
            try:
                fn(d / name)
                raise AssertionError(f"{what}: a non-finite {key} in {name} was accepted")
            except ValueError as e:
                assert str(d / name) in str(e) and "step 3" in str(e) and key in str(e), (what, str(e))
    for fn in (lambda: R.bit_equal([d / "NF1", d / "NF5"]), lambda: R.hard_items([d / "NF1", d / "NF5"])):
        try:
            fn()
            raise AssertionError("two bit-equal NaN runs were compared")
        except ValueError as e:
            assert "non-finite" in str(e)
    for fn in (lambda: R.hard_items([d / "PA", d / "NF1", d / "PS0", d / "NF2"]),
               lambda: R.bit_equal([d / "PA", d / "NF1", d / "PS0", d / "NF2"]),
               lambda: R.p3(d / "PA", [d / "NF1", d / "PS0", d / "NF2"])):
        try:
            fn()
            raise AssertionError("non-finite runs were compared")
        except ValueError as e:
            held, clean = str(e).split("Runs with every step scalar finite:")
            assert str(d / "NF1") in held and str(d / "NF2") in held, str(e)
            assert str(d / "PA") not in held and str(d / "PS0") not in held, str(e)
            assert str(d / "PA") in clean and str(d / "PS0") in clean, str(e)
            assert str(d / "NF1") not in clean and str(d / "NF2") not in clean, str(e)
    make_run(d / "NF6", named=True)
    rec6 = R.load(d / "NF6")
    name6 = next(iter(rec6["grads"]["index"]))
    f6 = d / "NF6" / rec6["grads"]["index"][name6]
    shard6 = torch.load(f6, weights_only=True)
    shard6[name6].reshape(-1)[0] = float("nan")
    torch.save(shard6, f6)
    try:
        R.p3(d / "PA", [d / "PS0", d / "NF6"])
        raise AssertionError("p3 judged a non-finite tensor")
    except ValueError as e:
        held, clean = str(e).split("Split runs with none:")
        assert "non-finite" in held and str(d / "NF6") in held and name6 in held and str(d / "PS0") in clean, str(e)
    r = subprocess.run([sys.executable, str(Path(R.__file__)), "bitequal", str(d / "NF1"), str(d / "NF5"), "--out",
                        str(d / "nf.json")], capture_output=True, text=True)
    assert r.returncode != 0 and "step 3 loss is nan" in r.stderr and not (d / "nf.json").exists(), r.stderr[-500:]
    print("12 ok: bitequal, hard and p3 (each run, the reference and --floors-against) stop with an error naming the "
          "run, the step and the quantity when a loss, a part, the pre-clip norm or the clip coefficient is NaN or inf; "
          "two bit-equal NaN runs never pass; with several runs the error names every run holding a non-finite value and "
          "every run holding none; the command line exits nonzero and writes nothing")


def main():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        check_rel_and_compare(d)
        check_verdict(d)
        check_exact_and_sha(d)
        check_bit_equal(d)
        check_hard(d)
        check_p3(d)
        check_cli(d)
        check_p3_steps_and_hashes(d)
        check_non_finite(d)
    print("all checks passed")


if __name__ == "__main__":
    main()
