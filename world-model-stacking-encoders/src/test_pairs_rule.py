"""Checks for pairs_rule.py (the repeats arm's all-pairs pass and its two decision rules, PLAN.md amendment of
2026-12-14, section 4). Run from src/:
python test_pairs_rule.py

The rule is checked against a brute-force computation written here from the PLAN's definition with plain loops; the
passes are checked on small record sets written with step_records' own Recorder and on small trainer folders, all
with the 463 real tensor names of the 8-layer model (testdata/fd8_tensor_names.txt) and made-up values.
"""

import itertools
import json
import math
import statistics
import tempfile
from pathlib import Path

import numpy as np
import torch

import pairs_rule as P
import step_records as SR

NAMES = (Path(__file__).parent / "testdata" / "fd8_tensor_names.txt").read_text().split()


def brute(d, floor, groups, in_t2, n, k):
    pairs = list(itertools.combinations(range(n), 2))
    labs = list(itertools.combinations(range(n), k))
    ts, t2s = [], []
    for lab in labs:
        rs = []
        for m in range(len(d)):
            num, nn, den, nd = 0.0, 0, 0.0, 0
            for pi, (i, j) in enumerate(pairs):
                x = d[m][pi] if d[m][pi] >= floor[m] else floor[m]
                if (i in lab) != (j in lab):
                    num, nn = num + x, nn + 1
                elif i in lab and j in lab:
                    den, nd = den + x, nd + 1
            rs.append((num / nn) / (den / nd))
        ts.append(max(statistics.median([rs[m] for m in g]) for g in groups.values()))
        t2s.append(max(rs[m] for m in in_t2))
    u1 = [sum(1 for y in ts if y >= x) / len(labs) for x in ts]
    u2 = [sum(1 for y in t2s if y >= x) / len(labs) for x in t2s]
    c = [min(a, b) for a, b in zip(u1, u2)]
    obs = labs.index(tuple(range(k)))
    p = sum(1 for x in c if x <= c[obs]) / len(labs)
    fail = p <= 0.025 and ((u1[obs] <= u2[obs] and ts[obs] >= 1.5) or (u2[obs] <= u1[obs] and t2s[obs] >= 3))
    return {"T_obs": ts[obs], "T2_obs": t2s[obs], "u1": u1[obs], "u2": u2[obs], "C": c[obs], "p": p, "fail": fail}


def synth(rng, n, k, sizes, scalar_sizes, dim=6, shift=None, scale_split=1.0):
    """Member vectors for n runs (the first k the reference), groups of the given sizes; shift: {member: size}."""
    groups, in_t2, vecs = {}, [], []
    for gi, s in enumerate(list(sizes) + list(scalar_sizes)):
        scalar = gi >= len(sizes)
        idx = []
        for _ in range(s):
            m = len(vecs)
            x = rng.normal(size=(n, 1 if scalar else dim)) * math.exp(rng.normal(0, 1))
            x[k:] *= scale_split
            if shift and m in shift:
                x[k:] += shift[m]
            vecs.append(x)
            idx.append(m)
            if not scalar:
                in_t2.append(m)
        groups[f"g{gi}"] = idx
    pairs = list(itertools.combinations(range(n), 2))
    d = np.array([[float(np.linalg.norm(x[i] - x[j])) for i, j in pairs] for x in vecs])
    floor = np.array([1e-6 * float(np.mean(np.linalg.norm(x, axis=1))) for x in vecs])
    return d, floor, groups, in_t2


def same(a, b):
    for key in ("u1", "u2", "C", "p", "fail"):
        assert a[key] == b[key], (key, a[key], b[key])
    for key in ("T_obs", "T2_obs"):
        assert abs(a[key] - b[key]) <= 1e-12 * abs(b[key]), (key, a[key], b[key])


def check_brute_force():
    rng = np.random.default_rng(20261215)
    cases = 0
    for n, k in ((10, 5), (9, 5)):
        for trial in range(4):
            shift = {0: 4.0, 3: 2.0} if trial == 1 else ({2: 30.0} if trial == 2 else None)
            d, floor, groups, in_t2 = synth(rng, n, k, [5, 3, 4], [3, 4], shift=shift,
                                            scale_split=3.0 if trial == 3 else 1.0)
            if trial == 0:
                d[1, :] = 0.0
                d[4, :5] = 0.0
            res = P.rule(d, floor, groups, in_t2, n, k)
            same(res, brute(d.tolist(), floor.tolist(), groups, in_t2, n, k))
            cases += 1
    print(f"1 ok: T, T2, u1, u2, C, p and the decision equal a plain-loop computation from the PLAN's definition in "
          f"{cases} synthetic cases (10 runs, 5 reference, 252 labellings; 9 runs, 5 reference, 126 labellings), "
          f"including floored, zero and shifted members")


def check_steps_and_equal():
    rng = np.random.default_rng(7)
    for n, k, nl in ((10, 5, 252), (9, 5, 126)):
        assert len(P.labellings(n, k)) == nl and P.labellings(n, k)[0] == tuple(range(k))
        ps = set()
        for _ in range(30):
            d, floor, groups, in_t2 = synth(rng, n, k, [4, 3], [2])
            res = P.rule(d, floor, groups, in_t2, n, k)
            assert res["n_labellings"] == nl
            for v in (res["p"], res["u1"], res["u2"], res["C"]):
                assert abs(v * nl - round(v * nl)) < 1e-9, v
            ps.add(round(res["p"] * nl))
        assert len(ps) > 3
    d = np.full((4, 45), 0.0)
    d[2] = 1e-9
    floor = np.array([1e-6, 1e-6, 1e-6, 0.0])
    d[3] = 0.0
    r = P.ratios(d, floor, 10, 5)
    assert (r == 1.0).all(), r
    res = P.rule(d, floor, {"a": [0, 1], "b": [2, 3]}, [0, 1, 2, 3], 10, 5)
    assert res["T_obs"] == 1.0 and res["T2_obs"] == 1.0 and res["p"] == 1.0 and not res["fail"]
    print("2 ok: p, u1, u2 and C move in steps of 1/252 (1/126 for 9 runs); members equal in all runs (zero, under the "
          "1e-6 floor, or zero norm) give r = 1 and the rule passes")


def check_shift_and_null():
    rng = np.random.default_rng(11)
    sizes, scal = [27] * 4 + [2, 3], [5, 16]
    d, floor, groups, in_t2 = synth(rng, 10, 5, sizes, scal)
    res = P.rule(d, floor, groups, in_t2, 10, 5)
    assert not res["fail"] and res["p"] > 0.025, res["p"]
    shift = {m: 10.0 for m in groups["g1"]}
    rng = np.random.default_rng(11)
    d, floor, groups, in_t2 = synth(rng, 10, 5, sizes, scal, shift=shift)
    res = P.rule(d, floor, groups, in_t2, 10, 5)
    assert res["fail"] and res["p"] <= 2 / 252 + 1e-12 and res["T_obs"] >= 1.5 and res["T_group"] == "g1", res["p"]
    rng = np.random.default_rng(12)
    d, floor, groups, in_t2 = synth(rng, 9, 5, sizes, [8], scale_split=10.0)
    res = P.rule(d, floor, groups, in_t2, 9, 5)
    assert res["fail"] and res["n_labellings"] == 126
    fails = 0
    for s in range(40):
        rng = np.random.default_rng(1000 + s)
        d, floor, groups, in_t2 = synth(rng, 10, 5, sizes, scal)
        fails += P.rule(d, floor, groups, in_t2, 10, 5)["fail"]
    assert fails <= 3, fails
    print(f"3 ok: a planted shift of the split runs in one group fails (p at most 2/252, T over 1.5); split runs with ten "
          f"times the noise fail the trainer form; exchangeable draws pass ({fails} of 40 seeds fail)")


def check_bars_tied():
    rng = np.random.default_rng(5)
    n, k = 10, 5
    d, floor, groups, in_t2 = synth(rng, n, k, [6, 6, 6], [4])
    pairs = list(itertools.combinations(range(n), 2))
    for m in groups["g3"]:
        for pi, (i, j) in enumerate(pairs):
            d[m, pi] = 100.0 if 9 in (i, j) else 1.0
    target = groups["g0"][0]
    found = None
    for size in np.linspace(0.5, 4.0, 36):
        x = np.zeros((n, 6))
        x[:, 0] = np.random.default_rng(3).normal(size=n)
        x[k:, 1] += size
        d[target] = [float(np.linalg.norm(x[i] - x[j])) for i, j in pairs]
        res = P.rule(d, floor, groups, in_t2, n, k)
        if res["u2"] < res["u1"] and res["p"] <= 0.025 and res["T2_obs"] < 3 and res["T_obs"] >= 1.5:
            found = (size, res)
            break
    assert found, "no case found"
    res = found[1]
    assert not res["fail"] and res["more_extreme"] == "T2" and res["T_group"] == "g3"
    assert brute(d.tolist(), floor.tolist(), groups, in_t2, n, k)["fail"] is False
    print(f"4 ok: each size bar tied to its own statistic: T2 the more extreme (u2 {res['u2']:.4f} < u1 "
          f"{res['u1']:.4f}), p {res['p']:.4f}, T2_obs {res['T2_obs']:.2f} under 3 and T_obs {res['T_obs']:.1f} over "
          f"1.5 passes")


def check_group_map():
    assert len(NAMES) == 463
    gm = P.group_map(NAMES)
    blocks = [g for g in gm if ".blocks." in g]
    mods = [g for g in gm if ".blocks." not in g]
    assert len(blocks) == 16 and all(len(gm[g]) == 27 for g in blocks)
    assert len(mods) == 11 and sum(len(gm[g]) for g in mods) == 31
    assert sorted(n for v in gm.values() for n in v) == sorted(NAMES)
    for bad in (NAMES[:-1], NAMES + ["video_expert.extra.weight"], NAMES + ["video_expert.blocks.0.extra"],
                NAMES + ["video_expert.blocks.8.modulation"], NAMES + [NAMES[0]]):
        try:
            P.group_map(bad)
            raise AssertionError("a wrong name set was accepted")
        except ValueError:
            pass
    print("5 ok: the group map gives 16 block groups of 27 and 11 module groups (31 tensors) on the 463 real names, "
          "and refuses a missing, unknown, extra-block or repeated name")


class _Params:
    def __init__(self, tensors):
        self.ps = {n: torch.nn.Parameter(t.clone()) for n, t in tensors.items()}

    def named_parameters(self):
        return iter(self.ps.items())


def _shapes():
    return {n: ((3, 2) if n.endswith("weight") else (3,)) for n in NAMES}


def make_record(folder, seed, shapes, parts, loss_shift=0.0, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    base = torch.Generator().manual_seed(0)
    start = {n: torch.randn(s, generator=base) for n, s in shapes.items()}
    m = _Params(start)
    rec = SR.Recorder(folder, {"layout": "test"})
    rec.start(m)
    for n, p in m.named_parameters():
        p.grad = torch.randn(p.shape, generator=base) + scale * 1e-3 * torch.randn(p.shape, generator=g)
    rec.grads(m)
    for s in range(5):
        noise = 0.0 if s == 0 else 1e-5 * float(torch.randn(1, generator=g))
        rec.step(s + 1, 2.0 + s + noise + loss_shift, {q: 0.5 + s + noise for q in parts},
                 4.0 + s + 1e-5 * float(torch.randn(1, generator=g)), "b", "d")
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.copy_(start[n] + 1e-3 * torch.randn(p.shape, generator=base) + scale * 1e-6 * torch.randn(p.shape, generator=g))
    rec.finish(m, start)
    return m


def check_pairs_from_records(d):
    SR.SHARD_BYTES = 400
    shapes = _shapes()
    runs = []
    for i in range(10):
        f = d / f"R{i}"
        make_record(f, 100 + i, shapes, ["action", "dinov3", "vae"], scale=3.0 if i >= 5 else 1.0)
        runs.append(f)
    recs = [SR.load(r) for r in runs]
    assert len(set(recs[0]["grads"]["index"].values())) > 10
    seen = []
    orig = torch.load

    def spy(path, *a, **kw):
        seen.append(Path(path))
        return orig(path, *a, **kw)

    P.torch.load = spy
    try:
        doc = P.pairs_from_records(runs[:5], runs[5:], log=lambda m: None)
    finally:
        P.torch.load = orig
    for kind in ("grads", "update"):
        files = [p for p in seen if p.name.startswith(kind)]
        assert len(files) == len(set(files)) == 10 * len(set(recs[0][kind]["index"].values()))
    pairs = list(itertools.combinations(range(10), 2))
    assert doc["pairs"] == [list(p) for p in pairs] or doc["pairs"] == pairs
    worst = 0.0
    for kind in ("grads", "update"):
        full = [{n: torch.load(r / f, weights_only=True)[n] for n, f in rec[kind]["index"].items()}
                for r, rec in zip(runs, recs)]
        for name in NAMES:
            e = doc["tensors"][kind][name]
            for pi, (i, j) in enumerate(pairs):
                a, b = full[i][name].double(), full[j][name].double()
                want = float((a - b).norm())
                worst = max(worst, abs(e["abs"][pi] - want) / max(want, 1e-300))
                assert abs(e["rel"][pi] - SR.rel_l2(full[i][name], full[j][name], SR.FLOOR[kind])) <= 1e-12 * max(
                    e["rel"][pi], 1e-300)
            assert all(abs(e["norm"][i] - float(full[i][name].double().norm())) <= 1e-12 * e["norm"][i]
                       for i in range(10))
    assert worst < 1e-12, worst
    xs = [torch.randn(5, 7, generator=torch.Generator().manual_seed(i)) for i in range(10)]
    st = torch.randn(5, 7, generator=torch.Generator().manual_seed(99))
    n_a, d_a, _, u_a = P._pair_l2(xs, chunk=3, start=st)
    n_b, d_b, _, u_b = P._pair_l2(xs, chunk=1000, start=st)
    assert torch.allclose(n_a, n_b, rtol=1e-13, atol=0) and torch.allclose(d_a, d_b, rtol=1e-12, atol=0)
    assert torch.allclose(u_a, u_b, rtol=1e-13, atol=0)
    for q in ("loss", "grad_norm_pre_clip", "parts/vae"):
        for pi, (i, j) in enumerate(pairs):
            for s in range(5):
                key = q.split("/")[-1]
                va = recs[i]["steps"][s]["parts"][key] if q.startswith("parts") else recs[i]["steps"][s][q]
                vb = recs[j]["steps"][s]["parts"][key] if q.startswith("parts") else recs[j]["steps"][s][q]
                assert doc["scalars"]["abs_diff"][q][pi][s] == abs(va - vb)
    v = P.verdict(json.loads(json.dumps(doc)))
    assert v["n_groups"] == 56 and v["n_tensors_in_T2"] == 926 and v["n_labellings"] == 252
    dd, fl, groups, in_t2, labels = P.members(doc)
    assert len(groups["scalars:grad_norm_pre_clip steps 1-5"]) == 5
    assert len(groups["scalars:loss and parts steps 2-5"]) == 16
    same(v, brute(dd.tolist(), fl.tolist(), groups, in_t2, 10, 5))
    assert v["fail"] and v["p"] <= 0.025 and v["T_obs"] >= 1.5
    s1 = v["step1_grad_norm"]
    assert (s1["one_card_pairs"]["n"], s1["split_pairs"]["n"], s1["cross_pairs"]["n"]) == (10, 10, 25)
    diffs = [abs(recs[i]["steps"][0]["grad_norm_pre_clip"] - recs[j]["steps"][0]["grad_norm_pre_clip"])
             for i, j in itertools.combinations(range(5), 2)]
    assert s1["one_card_pairs"]["largest"] == max(diffs)
    assert abs(s1["one_card_pairs"]["median"] - float(np.median(diffs))) < 1e-15
    assert len(v["r_true"]["grads"]) == 463 and len(v["r_true"]["update"]) == 463
    assert all("p_unadjusted" in g and "R_g" in g for g in v["groups"].values())
    out_p, out_v = d / "pairs-test.json", d / "verdict-test.json"
    assert P.main(["harness", "--one-card", *map(str, runs[:5]), "--split", *map(str, runs[5:]), "--out-pairs",
                   str(out_p), "--out-verdict", str(out_v)]) == 0
    assert json.loads(out_v.read_text())["fail"] is True
    try:
        P.main(["harness", "--one-card", *map(str, runs[:5]), "--split", *map(str, runs[5:]), "--out-pairs",
                str(out_p), "--out-verdict", str(d / "other.json")])
        raise AssertionError("an existing --out-pairs was overwritten")
    except SystemExit:
        pass
    calm = [d / f"C{i}" for i in range(10)]
    for i, f in enumerate(calm):
        make_record(f, 300 + i, shapes, ["action", "vae"])
    v = P.verdict(P.pairs_from_records(calm[:5], calm[5:], log=lambda m: None))
    assert not v["fail"] and v["n_groups"] == 56, (v["p"], v["T_obs"], v["T2_obs"])
    print(f"6 ok: the all-pairs pass on 10 record sets ({len(set(recs[0]['grads']['index'].values()))} shards per kind) "
          f"loads each shard of each run once, in turn, and its 45 x 926 L2 differences, relative differences, norms "
          f"and scalar differences equal direct computation (worst relative error {worst:.1e}), also when a tensor is read in chunks; split runs with three "
          f"times the noise fail, exchangeable runs pass; step-1 gradient norm tables 10/10/25; command line writes "
          f"both files and refuses to overwrite")


SPECIAL = "proprio_encoder.bias"


def _trained_common(shapes):
    base = torch.Generator().manual_seed(0)
    return {n: torch.randn(s, generator=base) for n, s in shapes.items()}


def write_start(path, shapes, drop=None, reshape=None):
    start = {n: x - 1e-3 for n, x in _trained_common(shapes).items()}
    start[SPECIAL] = torch.ones(shapes[SPECIAL])
    if drop:
        del start[drop]
    if reshape:
        start[reshape] = torch.zeros(7)
    torch.save(start, path)
    return start


def make_trainer(folder, seed, shapes, scale=1.0, break_alias=None):
    folder.mkdir(parents=True)
    g = torch.Generator().manual_seed(seed)
    model = {}
    for n, x in _trained_common(shapes).items():
        model[n] = x + scale * 1e-4 * torch.randn(x.shape, generator=g)
    ulp = float(torch.finfo(torch.float32).eps)
    k = torch.randint(-2, 3, shapes[SPECIAL], generator=g).double()
    model[SPECIAL] = (1.0 + 1e-5 + k * ulp).float()
    for n in list(model):
        for expert in ("video", "action"):
            if n.startswith(expert + "_expert."):
                for pre in ("dit.mixtures.", "mot.mixtures."):
                    model[f"{pre}{expert}.{n[len(expert) + 8:]}"] = model[n]
    if break_alias:
        model[break_alias[0]] = model[break_alias[1]]
    torch.save({"model": model, "config": {"made_up": True}}, folder / "model.pt")
    lines = []
    for step in range(3):
        nz = 1e-5 * float(torch.randn(1, generator=g)) * scale
        lines.append(json.dumps({"step": step, "loss": 3.0 - step + nz, "loss/action": 1.0 + nz, "loss/vae": 2.0,
                                 "grad_norm": 5.0 + nz}))
    lines.insert(2, json.dumps({"step": 2, "loss": 99.0, "loss/action": 99.0, "loss/vae": 99.0, "grad_norm": 99.0}))
    (folder / "history.jsonl").write_text("\n".join(lines) + "\nnot json\n")
    return model


def check_trainer(d):
    shapes = _shapes()
    start_f = d / "t" / "start.pt"
    start_f.parent.mkdir(parents=True)
    start = write_start(start_f, shapes)
    runs = [d / "t" / f"T{i}" for i in range(9)]
    models = [make_trainer(f, 500 + i, shapes) for i, f in enumerate(runs)]
    doc = P.pairs_from_trainer(runs[:5], runs[5:], start_f, log=lambda m: None)
    assert doc["n_reference"] == 5 and len(doc["pairs"]) == 36 and doc["scalars"]["steps"] == [3]
    assert len(doc["tensors"]["params"]) == 463
    pairs = list(itertools.combinations(range(9), 2))
    for name in NAMES[::7] + [SPECIAL]:
        e = doc["tensors"]["params"][name]
        for pi, (i, j) in enumerate(pairs):
            want = float((models[i][name].double() - models[j][name].double()).norm())
            assert abs(e["abs"][pi] - want) <= 1e-12 * want
        for i in range(9):
            want = float((models[i][name].double() - start[name].double()).norm())
            assert abs(e["update_norm"][i] - want) <= 1e-12 * want
    dd, fl, groups, in_t2, labels = P.members(doc)
    m = labels.index("params:" + SPECIAL)
    e = doc["tensors"]["params"][SPECIAL]
    assert fl[m] == 1e-6 * float(np.mean(e["update_norm"]))
    param_floor = 1e-6 * float(np.mean(e["norm"]))
    assert fl[m] < 1e-4 * param_floor and max(e["abs"]) < param_floor and max(e["abs"]) > fl[m]
    r_update = P.ratios(dd[m:m + 1], fl[m:m + 1], 9, 5)[0, 0]
    r_param = P.ratios(dd[m:m + 1], np.array([param_floor]), 9, 5)[0, 0]
    assert r_param == 1.0 and r_update != 1.0 and P.verdict(doc)["r_true"]["params"][SPECIAL] == r_update
    hs = [[json.loads(x) for x in (r / "history.jsonl").read_text().splitlines()[:4]] for r in runs]
    last = [[h for h in hh if h["step"] == 2][-1] for hh in hs]
    for pi, (i, j) in enumerate(pairs):
        assert doc["scalars"]["abs_diff"]["parts/action"][pi][0] == abs(last[i]["loss/action"] - last[j]["loss/action"])
        assert doc["scalars"]["abs_diff"]["grad_norm_pre_clip"][pi][0] == abs(last[i]["grad_norm"] - last[j]["grad_norm"])
    v = P.verdict(doc)
    assert v["n_groups"] == 28 and v["n_tensors_in_T2"] == 463 and v["n_labellings"] == 126 and not v["fail"]
    assert v["alias_hard_fail"] is False and v["alias_failing"] == {} and v["alias_mapping_same_in_every_run"]
    assert len(v["alias_mapping"]) == 922 and v["alias_mapping"]["dit.mixtures.video.head.head.weight"] == \
        "video_expert.head.head.weight" and v["alias_mapping"]["mot.mixtures.action.action_encoder.bias"] == \
        "action_expert.action_encoder.bias"
    for a in v["aliases"].values():
        assert a["n_left_out"] == 922 and a["left_out_failing"] == [] and "mapping" not in a
        assert a["n_left_out_by_prefix"] == {"dit.mixtures.": 461, "mot.mixtures.": 461}
        assert a["kept_without_second_name"] == ["proprio_encoder.weight", "proprio_encoder.bias"]
    assert len(groups["scalars:step 3 loss, parts, pre-clip gradient norm"]) == 4
    same(v, brute(dd.tolist(), fl.tolist(), groups, in_t2, 9, 5))
    broken = "mot.mixtures.action.blocks.3.ffn.0.weight"
    bad = [d / "t" / f"B{i}" for i in range(4)]
    for i, f in enumerate(bad):
        make_trainer(f, 700 + i, shapes, scale=10.0,
                     break_alias=(broken, "action_expert.blocks.4.ffn.0.weight") if i == 2 else None)
    v = P.verdict(P.pairs_from_trainer(runs[:5], bad, start_f, log=lambda m: None))
    assert v["fail"] and v["p"] <= 0.025, (v["p"], v["T_obs"])
    assert v["alias_hard_fail"] is True and list(v["alias_failing"]) == [str(bad[2])]
    assert [x["key"] for x in v["alias_failing"][str(bad[2])]] == [broken]
    assert "bytes differ" in v["alias_failing"][str(bad[2])][0]["reason"]
    assert v["aliases"][str(bad[1])]["left_out_failing"] == []
    m = torch.load(runs[0] / "model.pt", mmap=True, weights_only=False)["model"]
    m = dict(m)
    m["dit.mixtures.action.blocks.9.ffn.0.weight"] = m["action_expert.blocks.3.ffn.0.weight"]
    m["mot.mixtures.video.blocks.0.ffn.0.weight"] = torch.zeros(4)
    res = P.alias_check(m, NAMES)
    reasons = {x["key"]: x["reason"] for x in res["left_out_failing"]}
    assert sorted(reasons) == ["dit.mixtures.action.blocks.9.ffn.0.weight", "mot.mixtures.video.blocks.0.ffn.0.weight"]
    assert "not a kept trained tensor" in reasons["dit.mixtures.action.blocks.9.ffn.0.weight"]
    assert "shape or dtype differs" in reasons["mot.mixtures.video.blocks.0.ffn.0.weight"]
    for kw in ({"drop": "video_expert.head.modulation"}, {"reshape": "action_expert.head.bias"}):
        f = d / "t" / f"start-{next(iter(kw))}.pt"
        write_start(f, shapes, **kw)
        try:
            P.pairs_from_trainer(runs[:5], runs[5:], f, log=lambda m: None)
            raise AssertionError(f"a mismatched start file was accepted: {kw}")
        except ValueError:
            pass
    for missing in (None, d / "t" / "no-such-start.pt"):
        try:
            P.pairs_from_trainer(runs[:5], runs[5:], missing, log=lambda m: None)
            raise AssertionError("a missing start file was accepted")
        except ValueError:
            pass
    try:
        P.main(["trainer", "--straight", *map(str, runs[:5]), "--resumed", *map(str, runs[5:]), "--out-pairs",
                str(d / "tp0.json"), "--out-verdict", str(d / "tv0.json")])
        raise AssertionError("the trainer command ran without --start")
    except SystemExit:
        pass
    assert P.main(["trainer", "--straight", *map(str, runs[:5]), "--resumed", *map(str, runs[5:]), "--start",
                   str(start_f), "--out-pairs", str(d / "tp.json"), "--out-verdict", str(d / "tv.json")]) == 0
    out = json.loads((d / "tv.json").read_text())
    assert out["pass"] is True and out["alias_hard_fail"] is False
    print("7 ok: the trainer pass on nine made-up runs reads 463 parameter tensors from model.pt and step 3 from "
          "history.jsonl (the last record of the step, a bad line skipped); distances and update norms (against the "
          "start file) equal direct computation; the floor is 1e-6 of the mean update norm (a tensor near 1 that "
          "moves 1e-5 gets r != 1, where the parameter norm floor would give exactly 1); a missing, short or "
          "reshaped start file and a run without --start are refused; 922 alias keys per file (461 per prefix) matched by name to kept "
          "tensors and byte-equal, the mapping written once and the same in every run; an alias equal to another "
          "same-shape tensor but not its twin, a name with no kept twin and a shape mismatch are each a hard fail with "
          "a reason; the proprio encoder's two tensors are "
          "listed as without a second name; 126 labellings, 28 groups; resumed runs with ten times the noise fail, "
          "exchangeable runs pass")


def _raises(f, *words):
    try:
        f()
    except P.NonFiniteError as e:
        for w in words:
            assert w in str(e), (w, str(e))
        return str(e)
    raise AssertionError("a non-finite value was accepted")


def check_non_finite(d):
    rng = np.random.default_rng(1)
    dd, floor, groups, in_t2 = synth(rng, 10, 5, [5, 5, 5], [5])
    x = dd.copy()
    x[0, :] = np.nan
    _raises(lambda: P.rule(x, floor, groups, in_t2, 10, 5), "member 0")
    x[:, :] = np.nan
    _raises(lambda: P.rule(x, floor, groups, in_t2, 10, 5))
    x = dd.copy()
    x[0, [i for i, (a, b) in enumerate(itertools.combinations(range(10), 2)) if (a < 5) != (b < 5)]] = np.inf
    _raises(lambda: P.rule(x, floor, groups, in_t2, 10, 5), "member 0")
    f2 = floor.copy()
    f2[3] = np.nan
    _raises(lambda: P.rule(dd, f2, groups, in_t2, 10, 5), "member 3", "floor")
    SR.SHARD_BYTES = 400
    shapes = _shapes()
    runs = []
    for i in range(10):
        f = d / f"N{i}"
        make_record(f, 900 + i, shapes, ["action", "vae"])
        runs.append(f)
    rec = SR.load(runs[3])
    name = "video_expert.blocks.2.ffn.0.weight"
    shard = runs[3] / rec["update"]["index"][name]
    data = torch.load(shard, weights_only=True)
    data[name][0, 0] = float("nan")
    torch.save(data, shard)
    _raises(lambda: P.pairs_from_records(runs[:5], runs[5:], log=lambda m: None), "update " + name, str(runs[3]))
    data[name][0, 0] = float("inf")
    torch.save(data, shard)
    _raises(lambda: P.pairs_from_records(runs[:5], runs[5:], log=lambda m: None), "update " + name, str(runs[3]))
    shard6 = runs[6] / SR.load(runs[6])["update"]["index"][name]
    data6 = torch.load(shard6, weights_only=True)
    keep6 = data6[name][0, 0].item()
    data6[name][0, 0] = float("nan")
    torch.save(data6, shard6)
    msg = _raises(lambda: P.pairs_from_records(runs[:5], runs[5:], log=lambda m: None), "update " + name)
    held, clean = msg.split("Runs with")
    assert str(runs[3]) in held and str(runs[6]) in held and str(runs[0]) not in held, msg
    assert str(runs[0]) in clean and str(runs[3]) not in clean and str(runs[6]) not in clean, msg
    data6[name][0, 0] = keep6
    torch.save(data6, shard6)
    data[name][0, 0] = 0.0
    torch.save(data, shard)
    rj = json.loads((runs[7] / "record.json").read_text())
    rj["steps"][3]["parts"]["vae"] = float("nan")
    (runs[7] / "record.json").write_text(json.dumps(rj))
    _raises(lambda: P.pairs_from_records(runs[:5], runs[5:], log=lambda m: None), "parts/vae", "step 4", str(runs[7]))
    rk = json.loads((runs[8] / "record.json").read_text())
    keep8 = rk["steps"][2]["loss"]
    rk["steps"][2]["loss"] = float("inf")
    (runs[8] / "record.json").write_text(json.dumps(rk))
    msg = _raises(lambda: P.pairs_from_records(runs[:5], runs[5:], log=lambda m: None))
    held, clean = msg.split("Runs with every step scalar finite:")
    assert str(runs[7]) in held and str(runs[8]) in held and str(runs[0]) not in held, msg
    assert str(runs[0]) in clean and str(runs[7]) not in clean and str(runs[8]) not in clean, msg
    rk["steps"][2]["loss"] = keep8
    (runs[8] / "record.json").write_text(json.dumps(rk))
    try:
        P.main(["harness", "--one-card", *map(str, runs[:5]), "--split", *map(str, runs[5:]), "--out-pairs",
                str(d / "np.json"), "--out-verdict", str(d / "nv.json")])
        raise AssertionError("the command line finished on a non-finite value")
    except P.NonFiniteError:
        pass
    assert not (d / "np.json").exists() and not (d / "nv.json").exists()
    rj["steps"][3]["parts"]["vae"] = 0.5
    (runs[7] / "record.json").write_text(json.dumps(rj))
    doc = P.pairs_from_records(runs[:5], runs[5:], log=lambda m: None)
    bad = json.loads(json.dumps(doc))
    bad["tensors"]["grads"][NAMES[5]]["abs"][7] = float("nan")
    _raises(lambda: P.verdict(bad), "grads:" + NAMES[5])
    bad = json.loads(json.dumps(doc))
    bad["tensors"]["update"][NAMES[9]]["norm"][2] = float("inf")
    _raises(lambda: P.verdict(bad), "update:" + NAMES[9])
    bad = json.loads(json.dumps(doc))
    bad["scalars"]["values"]["loss"][6][2] = float("nan")
    _raises(lambda: P.verdict(bad), "scalar loss at step 3")
    start_f = d / "n" / "start.pt"
    start_f.parent.mkdir(parents=True)
    write_start(start_f, shapes)
    truns = [d / "n" / f"T{i}" for i in range(9)]
    for i, f in enumerate(truns):
        make_trainer(f, 950 + i, shapes)
    m = torch.load(truns[6] / "model.pt", weights_only=False)
    m["model"]["action_expert.head.weight"][1, 1] = float("nan")
    torch.save(m, truns[6] / "model.pt")
    _raises(lambda: P.pairs_from_trainer(truns[:5], truns[5:], start_f, log=lambda m: None),
            "params action_expert.head.weight", str(truns[6]))
    m["model"]["action_expert.head.weight"][1, 1] = 0.0
    torch.save(m, truns[6] / "model.pt")
    lines = (truns[1] / "history.jsonl").read_text().splitlines()
    h = json.loads(lines[3])
    h["grad_norm"] = float("inf")
    lines[3] = json.dumps(h)
    (truns[1] / "history.jsonl").write_text("\n".join(lines) + "\n")
    _raises(lambda: P.pairs_from_trainer(truns[:5], truns[5:], start_f, log=lambda m: None),
            "grad_norm_pre_clip", str(truns[1]))
    print("8 ok: a NaN member, all members NaN, inf in the cross pairs and a NaN floor are refused by the rule; a NaN "
          "or inf in a record tensor, a NaN loss part, a NaN or inf in a pairs document's differences, norms or "
          "scalars, a NaN trainer parameter and an inf trainer gradient norm are refused with the run and the tensor "
          "or scalar named; when two runs hold one, both are named and the runs holding none are listed; the command "
          "line writes nothing and exits through the error")


def main():
    check_brute_force()
    check_steps_and_equal()
    check_shift_and_null()
    check_bars_tied()
    check_group_map()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        check_pairs_from_records(d)
        check_trainer(d)
        check_non_finite(d)
    print("all checks passed")


if __name__ == "__main__":
    main()
