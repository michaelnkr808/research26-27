"""Per-step records of a few optimizer steps, written by pretrained_sizing.py --record-dir (longrun mode, one-card or
two-card split), and their offline comparison (the 2026-12-10 two-card amendment, part 1: equality of the split with
one card at 8 layers).

What a record holds (one folder per run):
  record.json   meta (layout, devices, card names, config, m, accumulation, seed, global batch, sha256 of the starting
                parameters on the host in parameter order) and one entry per optimizer step: the loss and each part, the gradient norm BEFORE clipping
                (the total norm the clip computes), the clip coefficient and whether clipping was active (coefficient
                below 1), sha256 of the host batch and of the four draws;
  grads-*.pt    every parameter's gradient after the first optimizer step's accumulated backward, before clipping,
                full fp32 tensors on the CPU, in shards of about SHARD_BYTES;
  update-*.pt   every parameter's value after the last step minus its value at the start (the loaded state), full fp32.
Full tensors: at 8 layers (about 1.7 B parameters) a record is about 14 GB (two fp32 copies), at 16 layers about 26 GB.

Comparison of two runs (compare(a, b), or the command line with two folders): per-tensor relative L2 difference
||a - b|| / max(||b||, floor x sqrt(numel)) (float64; FLOOR per kind) for the gradients and the updates, with the worst
tensor; the absolute difference per step of the loss, each part and the pre-clip gradient norm; whether the start,
batch and draw hashes are equal; the clip flags of both runs.

Verdict (verdict(one_card, split), or --one-card A1 A2 A3 --split S1 S2): the pass rules of the plan amendment of
2026-12-10, section 3 (experiments/2026-12-02-full-depth-sizing/PLAN.md, merged), quoted:
  "Noise floor F(q) = the largest difference in q among A1, A2, A3. Split difference D(q) = the largest difference
  between S1 or S2 and A1."
  "Host batches, draws and the starting parameters: bit-equal (hash of each, the parameters hashed on the host in
  parameter order)."
  "Loss and each part, each step: D at most max(2 x F, 1e-6 x |loss of A1|)."
  "Gradient norm before clipping, each step: the same rule."
  "Gradients after the first backward, per parameter tensor: relative L2 difference ||g_S - g_A1|| / max(||g_A1||,
  1e-8 x sqrt(number of elements)) at most max(2 x F, 1e-5), reported per tensor and as the worst tensor."
  "Updates after 5 steps, per parameter tensor: relative L2 difference of the update, with the same kind of
  denominator floor, max(||u_A1||, 1e-10 x sqrt(number of elements)), at most max(2 x F, 1e-3)."
  "Clipping coverage: the report says whether clipping was active in any of the 5 steps."
Clarified by the planning lead, 2026-12-10: for the gradient norm the floor is 1e-6 times the A1 gradient norm at that
step (the same form of rule, on the quantity's own scale). F and D per step for the scalars; F and D per tensor for gradients and updates, F with each pair's second run as the
reference. The verdict is per quantity (loss, each part, gradient norm, gradients, updates, hashes) and overall (all
pass); the clip coverage is reported, not judged. RULES and FLOOR hold the numbers.

Re-check of 2026-12-14 (PLAN.md amendment of that date, section 4; the verdict above stays as it is). record.json also
holds the sha256 of every gradient and update tensor as written ("sha256" beside each "index") and each step's loss,
parts, pre-clip gradient norm and clip coefficient as float.hex() ("exact"), so equality is tested on the bits. Three
comparisons, each writing one JSON with a "pass" key and exiting 0 whatever the outcome (nonzero only on an error):
  bitequal  N record sets equal in every recorded quantity (the gate A1 A2 A3; P2 S1 S2), every differing quantity
            listed; --floors-against A1 adds each differing loss, part, gradient norm and tensor, every run against
            the first, with P3's floors (Sign-off 12, option (ii): the verdict on P2 is the driver's);
  hard      start, batch and draw hashes and the step-1 loss and every step-1 part bit-equal in all runs (P1; the
            repeats arm's hard item), clipping coverage reported;
  p3        each split run against A1 with Job 1's floors only, no 2 x F term (P3_RULES), every scalar and tensor that
            is not bit-equal with its difference against its floor, and the four groups of section 5 (video and
            action blocks 5 and 6) tensor by tensor.

  python step_records.py A B [--out cmp.json]
  python step_records.py --one-card A1 A2 A3 --split S1 S2 [--out cmp.json]
  python step_records.py bitequal A1 A2 A3 [--floors-against A1] [--out gate.json]
  python step_records.py hard A1 A2 A3 S1 S2 [--out p1.json]
  python step_records.py p3 --reference A1 --split S1 S2 [--out p3.json]
"""

import argparse
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

SHARD_BYTES = 1 << 30


def batch_hash(hb):
    """sha256 over a host batch's arrays in key order (name, dtype, shape, bytes)."""
    h = hashlib.sha256()
    for k in sorted(hb):
        a = np.ascontiguousarray(hb[k])
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def tensors_hash(ts):
    h = hashlib.sha256()
    for x in ts:
        x = x.detach().cpu().contiguous()
        h.update(str(x.dtype).encode())
        h.update(str(tuple(x.shape)).encode())
        h.update(x.numpy().tobytes())
    return h.hexdigest()


def tensor_sha256(x):
    """sha256 of a tensor's bytes as stored (C order; the recorded tensors are fp32 on the CPU)."""
    return hashlib.sha256(x.detach().cpu().contiguous().numpy()).hexdigest()


def _write_shards(folder, prefix, items, sha=None):
    """items: iterable of (name, fp32 CPU tensor). Returns {name: shard file name}; fills sha (if given) with
    {name: tensor_sha256 of the tensor as written}."""
    index, shard, size, n = {}, {}, 0, 0

    def flush():
        nonlocal shard, size, n
        if shard:
            f = f"{prefix}-{n:04d}.pt"
            torch.save(shard, folder / f)
            for k in shard:
                index[k] = f
            shard, size, n = {}, 0, n + 1

    for name, x in items:
        shard[name] = x
        if sha is not None:
            sha[name] = tensor_sha256(x)
        size += x.numel() * x.element_size()
        if size >= SHARD_BYTES:
            flush()
    flush()
    return index


class Recorder:
    """Collects the step records of one run and writes them to folder (refused if it holds a record already)."""

    def __init__(self, folder, meta):
        self.folder = Path(folder)
        if (self.folder / "record.json").exists():
            raise FileExistsError(f"{self.folder / 'record.json'} exists; use a new --record-dir")
        self.folder.mkdir(parents=True, exist_ok=True)
        self.rec = {"meta": meta, "steps": []}

    def start(self, model):
        """sha256 of the starting parameters, on the host, in parameter order."""
        self.rec["meta"]["start_params_sha256"] = tensors_hash(p for _, p in model.named_parameters())

    def grads(self, model):
        sha = {}
        index = _write_shards(self.folder, "grads", ((n, p.grad.detach().float().cpu().clone())
                                                     for n, p in model.named_parameters()), sha)
        self.rec["grads"] = {"when": "first optimizer step, after its accumulated backward, before clipping",
                             "index": index, "sha256": sha}

    def step(self, step, loss, parts, grad_norm, batch_sha, draws_sha):
        coef = min(1.0, 1.0 / (grad_norm + 1e-6))
        self.rec["steps"].append({"step": step, "loss": loss, "parts": parts, "grad_norm_pre_clip": grad_norm,
                                  "clip_coef": coef, "clip_active": bool(1.0 / (grad_norm + 1e-6) < 1.0),
                                  "batch_sha256": batch_sha, "draws_sha256": draws_sha,
                                  "exact": {"loss": float(loss).hex(),
                                            "parts": {k: float(v).hex() for k, v in parts.items()},
                                            "grad_norm_pre_clip": float(grad_norm).hex(),
                                            "clip_coef": float(coef).hex()}})

    def finish(self, model, start_state):
        """start_state: {name: tensor} of the parameters at the start (e.g. the loaded state file, mmap'ed)."""
        sha = {}
        index = _write_shards(self.folder, "update", ((n, p.detach().float().cpu() - start_state[n].float())
                                                      for n, p in model.named_parameters()), sha)
        self.rec["update"] = {"when": f"after step {len(self.rec['steps'])}, value minus the start", "index": index,
                              "sha256": sha}
        tmp = self.folder / "record.json.tmp"
        tmp.write_text(json.dumps(self.rec, indent=1))
        tmp.replace(self.folder / "record.json")


def load(folder):
    return json.loads((Path(folder) / "record.json").read_text())


def _tensors(folder, rec, kind):
    folder = Path(folder)
    cache = {}
    for name, f in rec[kind]["index"].items():
        if f not in cache:
            cache.clear()
            cache[f] = torch.load(folder / f, map_location="cpu", mmap=True, weights_only=True)
        yield name, cache[f][name]


FLOOR = {"grads": 1e-8, "update": 1e-10}


def rel_l2(a, b, floor=0.0):
    """||a - b|| / max(||b||, floor x sqrt(numel)), float64; with floor 0 and ||b|| = 0: 0 if a equals b, else inf.
    The floors (FLOOR, per kind) are the 2026-12-10 two-card amendment's, section 3 (draft at 7ef7907): 1e-8 for the
    first-backward gradients, 1e-10 for the updates."""
    a, b = a.double(), b.double()
    num = float((a - b).norm())
    den = max(float(b.norm()), floor * math.sqrt(b.numel()))
    if den == 0:
        return 0.0 if num == 0 else math.inf
    return num / den


def compare(a_dir, b_dir):
    """Run a against reference run b (module docstring)."""
    ra, rb = load(a_dir), load(b_dir)
    sa, sb = ra["steps"], rb["steps"]
    n = min(len(sa), len(sb))
    parts = sorted(set(sa[0]["parts"]) | set(sb[0]["parts"])) if n else []
    out = {"a": str(a_dir), "b": str(b_dir), "steps_compared": n, "steps": [len(sa), len(sb)],
           "start_params_equal": ra["meta"].get("start_params_sha256") == rb["meta"].get("start_params_sha256")
           and ra["meta"].get("start_params_sha256") is not None,
           "batch_hashes_equal": [sa[i]["batch_sha256"] == sb[i]["batch_sha256"] for i in range(n)],
           "draw_hashes_equal": [sa[i]["draws_sha256"] == sb[i]["draws_sha256"] for i in range(n)],
           "clip_active": {"a": [s["clip_active"] for s in sa], "b": [s["clip_active"] for s in sb]},
           "max_abs_diff": {"loss": max((abs(sa[i]["loss"] - sb[i]["loss"]) for i in range(n)), default=None),
                            "grad_norm_pre_clip": max((abs(sa[i]["grad_norm_pre_clip"] - sb[i]["grad_norm_pre_clip"])
                                                       for i in range(n)), default=None),
                            "parts": {k: max(abs(sa[i]["parts"][k] - sb[i]["parts"][k]) for i in range(n))
                                      for k in parts}},
           "abs_diff_by_step": {"loss": [abs(sa[i]["loss"] - sb[i]["loss"]) for i in range(n)],
                                "grad_norm_pre_clip": [abs(sa[i]["grad_norm_pre_clip"] - sb[i]["grad_norm_pre_clip"])
                                                       for i in range(n)],
                                "parts": {k: [abs(sa[i]["parts"][k] - sb[i]["parts"][k]) for i in range(n)]
                                          for k in parts}},
           "reference_abs": {"loss": [s["loss"] for s in sb[:n]],
                             "grad_norm_pre_clip": [s["grad_norm_pre_clip"] for s in sb[:n]]}}
    for kind in ("grads", "update"):
        if set(ra[kind]["index"]) != set(rb[kind]["index"]):
            raise ValueError(f"{kind}: parameter names differ between {a_dir} and {b_dir}")
        tb = dict(_tensors(b_dir, rb, kind))
        per = {}
        for name, x in _tensors(a_dir, ra, kind):
            if tuple(x.shape) != tuple(tb[name].shape):
                raise ValueError(f"{kind} {name}: shapes differ {tuple(x.shape)} vs {tuple(tb[name].shape)}")
            per[name] = rel_l2(x, tb[name], FLOOR[kind])
        worst = max(per.items(), key=lambda kv: kv[1]) if per else (None, None)
        out[kind] = {"rel_l2": per, "worst": {"tensor": worst[0], "rel_l2": worst[1]}, "n_tensors": len(per)}
    return out


RULES = {"loss_floor": 1e-6, "grads_floor": 1e-5, "update_floor": 1e-3, "factor": 2.0}


def _per_step(c):
    return {"loss": c["abs_diff_by_step"]["loss"], "grad_norm_pre_clip": c["abs_diff_by_step"]["grad_norm_pre_clip"],
            **{f"parts/{k}": v for k, v in c["abs_diff_by_step"]["parts"].items()}}


def _max_lists(lists):
    return [max(v) for v in zip(*lists)] if lists else []


def verdict(one_card, split):
    """The pass rules of section 3 (module docstring) for one-card runs A1, A2, ... and split runs S1, ...: F over all
    pairs of one-card runs, D of each split run against A1, the rule value per step and per tensor, a verdict per
    quantity and overall."""
    if len(one_card) < 2 or not split:
        raise ValueError("need at least two one-card runs (for F) and one split run")
    a1 = load(one_card[0])
    pairs = [compare(a, b) for a, b in itertools.combinations(one_card, 2)]
    ds = [compare(s, one_card[0]) for s in split]
    n = min(c["steps_compared"] for c in pairs + ds)
    loss_a1 = [abs(s["loss"]) for s in a1["steps"][:n]]
    gn_a1 = [abs(s["grad_norm_pre_clip"]) for s in a1["steps"][:n]]
    out = {"one_card": [str(x) for x in one_card], "split": [str(x) for x in split], "steps": n, "rules": dict(RULES),
           "quantities": {}}
    fp, dp = [_per_step(c) for c in pairs], [_per_step(c) for c in ds]
    for q in fp[0]:
        f = _max_lists([x[q][:n] for x in fp])
        d = _max_lists([x[q][:n] for x in dp])
        scale = gn_a1 if q == "grad_norm_pre_clip" else loss_a1
        thr = [max(RULES["factor"] * fv, RULES["loss_floor"] * sv) for fv, sv in zip(f, scale)]
        out["quantities"][q] = {"F_by_step": f, "D_by_step": d, "rule_by_step": thr,
                                "pass": all(dv <= tv for dv, tv in zip(d, thr))}
    for kind, floor in (("grads", RULES["grads_floor"]), ("update", RULES["update_floor"])):
        per = {}
        for name in ds[0][kind]["rel_l2"]:
            f = max(c[kind]["rel_l2"][name] for c in pairs)
            d = max(c[kind]["rel_l2"][name] for c in ds)
            per[name] = {"F": f, "D": d, "rule": max(RULES["factor"] * f, floor)}
            per[name]["pass"] = d <= per[name]["rule"]
        failing = sorted(k for k, v in per.items() if not v["pass"])
        worst = max(per.items(), key=lambda kv: kv[1]["D"] / kv[1]["rule"] if kv[1]["rule"] else math.inf)
        out["quantities"][kind] = {"per_tensor": per, "failing": failing, "pass": not failing,
                                   "worst": {"tensor": worst[0], **worst[1]}}
    hashes = {}
    for key, field in (("start", "start_params_equal"), ("batch", "batch_hashes_equal"),
                       ("draws", "draw_hashes_equal")):
        vals = [c[field] if key == "start" else all(c[field]) for c in pairs + ds]
        hashes[key] = all(vals)
    out["quantities"]["hashes"] = {**hashes, "pass": all(hashes.values())}
    runs = [load(x) for x in list(one_card) + list(split)]
    out["clip"] = {"active_any_step": {str(x): any(s["clip_active"] for s in r["steps"][:n])
                                       for x, r in zip(list(one_card) + list(split), runs)},
                   "note": "informational (section 3): if no step clipped, the real batches did not test clipping "
                           "across both cards, and the code's own tests must show it (test_two_card_split.py check 3)"}
    out["clip"]["active_in_any_run"] = any(out["clip"]["active_any_step"].values())
    out["pass"] = all(v["pass"] for v in out["quantities"].values())
    out["pairs"] = [{k: v for k, v in c.items() if k not in ("grads", "update")} for c in pairs + ds]
    return out


def _hex(x):
    return float(x).hex()


def non_finite(rec):
    """Every recorded step scalar (the loss, a part, the pre-clip gradient norm, the clip coefficient) that is NaN or
    inf, as (step, quantity, value)."""
    out = []
    for s in rec["steps"]:
        vals = {"loss": s["loss"], "grad_norm_pre_clip": s["grad_norm_pre_clip"], "clip_coef": s["clip_coef"],
                **{f"parts/{k}": v for k, v in s["parts"].items()}}
        for q, v in vals.items():
            if not math.isfinite(float(v)):
                out.append((s["step"], q, v))
    return out


def check_finite(folder, rec):
    """Raises ValueError naming the run, the step and the quantity if any recorded step scalar is NaN or inf: a
    non-finite run is never compared, so bit-equal NaN runs cannot pass."""
    bad = non_finite(rec)
    if bad:
        s, q, v = bad[0]
        raise ValueError(f"{folder}: step {s} {q} is {v} (non-finite); the record is not compared")


def require_finite(folders):
    """Reads every record of folders before anything is compared and raises one ValueError that names every run
    holding a non-finite step scalar (with its first one and how many more) and every run that holds none, so the
    report shows on which side the non-finite values were."""
    found = [(str(f), non_finite(load(f))) for f in folders]
    bad = [(f, b) for f, b in found if b]
    if bad:
        held = "; ".join(f"{f}: step {b[0][0]} {b[0][1]} is {b[0][2]}" + (f" and {len(b) - 1} more" if len(b) > 1 else "")
                         for f, b in bad)
        clean = ", ".join(f for f, b in found if not b) or "none"
        raise ValueError(f"non-finite step scalars; the records are not compared. Runs holding one: {held}. "
                         f"Runs with every step scalar finite: {clean}")


def load_finite(folder):
    rec = load(folder)
    check_finite(folder, rec)
    return rec


def exact_scalars(rec):
    """{quantity: exact value} of a record's start hash and per-step scalars: the loss, each part, the pre-clip gradient
    norm and the clip coefficient as float.hex() (the record's "exact" entry when it has one, else the JSON float, which
    round-trips exactly), the clip flag and the batch and draw hashes. Steps are named by their 1-based number."""
    out = {"start_params_sha256": rec["meta"].get("start_params_sha256"), "n_steps": len(rec["steps"])}
    for s in rec["steps"]:
        ex = s.get("exact") or {}
        p = f"step{s['step']}/"
        out[p + "loss"] = ex.get("loss", _hex(s["loss"]))
        for k in sorted(s["parts"]):
            out[p + f"parts/{k}"] = (ex.get("parts") or {}).get(k, _hex(s["parts"][k]))
        out[p + "grad_norm_pre_clip"] = ex.get("grad_norm_pre_clip", _hex(s["grad_norm_pre_clip"]))
        out[p + "clip_coef"] = ex.get("clip_coef", _hex(s["clip_coef"]))
        out[p + "clip_active"] = s["clip_active"]
        out[p + "batch_sha256"] = s["batch_sha256"]
        out[p + "draws_sha256"] = s["draws_sha256"]
    return out


def tensor_hashes(folder, rec, kind):
    """{name: sha256} of a record's gradient or update tensors: the record's own "sha256" entry, or (a record written
    before it) the sha256 of each tensor read back from its shard."""
    if rec[kind].get("sha256") is not None:
        return dict(rec[kind]["sha256"])
    return {name: tensor_sha256(x) for name, x in _tensors(folder, rec, kind)}


def _one_tensor(folder, rec, kind, name, cache):
    f = rec[kind]["index"][name]
    key = (str(folder), f)
    if key not in cache:
        cache.clear()
        cache[key] = torch.load(Path(folder) / f, map_location="cpu", mmap=True, weights_only=True)
    return cache[key][name]


P3_RULES = {"loss_and_parts": 1e-6, "grad_norm_pre_clip": 1e-6, "grads": 1e-5, "update": 1e-3}
P3_GROUPS = ("video_expert.blocks.5.", "video_expert.blocks.6.", "action_expert.blocks.5.", "action_expert.blocks.6.")


def _scalar_value(rec, step_index, q):
    s = rec["steps"][step_index]
    if q == "loss":
        return s["loss"]
    if q == "grad_norm_pre_clip":
        return s["grad_norm_pre_clip"]
    return s["parts"][q[len("parts/"):]]


def _scalar_floor(ref, step_index, q):
    """P3's floor for scalar q at a step: 1e-6 x |loss of A1| for the loss and each part, 1e-6 x A1's pre-clip
    gradient norm for the gradient norm (Job 1's floors, no 2 x F term)."""
    s = ref["steps"][step_index]
    if q == "grad_norm_pre_clip":
        return P3_RULES["grad_norm_pre_clip"] * abs(s["grad_norm_pre_clip"])
    return P3_RULES["loss_and_parts"] * abs(s["loss"])


def _scalar_names(rec):
    return ["loss", *(f"parts/{k}" for k in sorted(rec["steps"][0]["parts"])), "grad_norm_pre_clip"] \
        if rec["steps"] else []


def bit_equal(runs, floors_against=None):
    """Bit-equality of N record sets in every recorded quantity (the gate: A1 A2 A3; P2: S1 S2): the start hash, the
    number of steps, each step's loss, parts, pre-clip gradient norm, clip coefficient, clip flag, batch and draw
    hashes (exact_scalars), and every first-backward gradient tensor and every update tensor by sha256 (tensor_hashes).
    Lists every quantity whose value is not the same in all runs. floors_against (a record, A1): each differing loss,
    part, gradient norm and tensor is also given for every run against the first, with P3's floors (p3_rules)."""
    if len(runs) < 2:
        raise ValueError("bit_equal needs at least two record folders")
    require_finite(list(runs) + ([floors_against] if floors_against is not None else []))
    recs = [load_finite(r) for r in runs]
    qs = [exact_scalars(r) for r in recs]
    keys = list(qs[0]) + [k for q in qs[1:] for k in q if k not in qs[0]]
    keys = list(dict.fromkeys(keys))
    differs = []
    for k in keys:
        vals = [q.get(k) for q in qs]
        if len(set(map(json.dumps, vals))) > 1:
            differs.append({"quantity": k, "values": vals})
    n_tensors = {}
    for kind in ("grads", "update"):
        hs = [tensor_hashes(r, rec, kind) for r, rec in zip(runs, recs)]
        names = list(dict.fromkeys(n for h in hs for n in h))
        n_tensors[kind] = len(names)
        for name in names:
            vals = [h.get(name) for h in hs]
            if len(set(vals)) > 1 or None in vals:
                differs.append({"quantity": f"{kind}:{name}", "sha256": vals})
    out = {"runs": [str(r) for r in runs], "n_compared": {"scalars_and_hashes": len(keys), **n_tensors},
           "differing_quantities": [d["quantity"] for d in differs], "differs": differs, "equal": not differs,
           "pass": not differs}
    if floors_against is not None:
        out["against_p3_floors"] = _against_floors(runs, recs, differs, floors_against)
    return out


def _against_floors(runs, recs, differs, ref_dir):
    """Each differing loss, part, pre-clip gradient norm and tensor of bit_equal, every run against the first, with
    P3's floors (p3_rules): the scalars' floors from the reference record ref_dir (A1), the tensors' as P3's (relative
    L2 with the first run as the reference, denominators floored as FLOOR)."""
    ref = load_finite(ref_dir)
    names = set(_scalar_names(recs[0]))
    out = {"reference_for_floors": str(ref_dir), "first_run_is_the_reference": str(runs[0]), "rules": dict(P3_RULES),
           "denominator_floors": dict(FLOOR), "scalars": [], "tensors": []}
    caches = [{} for _ in runs]
    for d in differs:
        q = d["quantity"]
        if q.startswith("step") and "/" in q:
            step, name = q.split("/", 1)
            if name not in names:
                continue
            i = int(step[len("step"):]) - 1
            if i >= len(ref["steps"]) or any(i >= len(r["steps"]) for r in recs):
                continue
            floor = _scalar_floor(ref, i, name)
            v0 = _scalar_value(recs[0], i, name)
            for r, rec in zip(runs[1:], recs[1:]):
                diff = abs(_scalar_value(rec, i, name) - v0)
                out["scalars"].append({"quantity": name, "step": i + 1, "run": str(r), "abs_diff": diff,
                                       "floor": floor, "within": diff <= floor})
        elif ":" in q and q.split(":", 1)[0] in ("grads", "update"):
            kind, name = q.split(":", 1)
            if name not in recs[0][kind]["index"]:
                continue
            x0 = _one_tensor(runs[0], recs[0], kind, name, caches[0])
            for r, rec, cache in zip(runs[1:], recs[1:], caches[1:]):
                if name not in rec[kind]["index"]:
                    continue
                rl = rel_l2(_one_tensor(r, rec, kind, name, cache), x0, FLOOR[kind])
                out["tensors"].append({"kind": kind, "tensor": name, "run": str(r), "rel_l2": rl,
                                       "floor": P3_RULES[kind], "within": rl <= P3_RULES[kind]})
    out["all_within"] = all(x["within"] for x in out["scalars"] + out["tensors"])
    return out


def hard_items(runs):
    """The hard items for N runs (P1 for five runs; the repeats arm's hard item for ten): the start hash equal in all
    runs, the batch and draw hashes equal in all runs at every step all of them have, and the step-1 loss and every
    step-1 part bit-equal in all runs. Clipping coverage per run is reported, not judged."""
    if len(runs) < 2:
        raise ValueError("hard_items needs at least two record folders")
    require_finite(runs)
    recs = [load_finite(r) for r in runs]
    qs = [exact_scalars(r) for r in recs]
    n = min(len(r["steps"]) for r in recs)
    same = lambda k: len({json.dumps(q.get(k)) for q in qs}) == 1 and qs[0].get(k) is not None
    items = {"start": same("start_params_sha256"),
             "batch": all(same(f"step{i}/batch_sha256") for i in range(1, n + 1)) and n > 0,
             "draws": all(same(f"step{i}/draws_sha256") for i in range(1, n + 1)) and n > 0,
             "step1_loss": n > 0 and same("step1/loss")}
    parts = sorted({k[len("step1/parts/"):] for q in qs for k in q if k.startswith("step1/parts/")})
    items["step1_parts"] = {k: same(f"step1/parts/{k}") for k in parts}
    differing = [k for k, v in items.items() if v is False] + [f"step1_parts/{k}" for k, v in
                                                                 items["step1_parts"].items() if not v]
    clip = {str(r): [s["clip_active"] for s in rec["steps"]] for r, rec in zip(runs, recs)}
    return {"runs": [str(r) for r in runs], "steps_compared": n, "steps": [len(r["steps"]) for r in recs],
            "items": items, "failing": differing, "pass": not differing,
            "step1": {"loss": [q.get("step1/loss") for q in qs],
                      "parts": {k: [q.get(f"step1/parts/{k}") for q in qs] for k in parts}},
            "clip": {"active_by_step": clip, "active_in_any_run": any(any(v) for v in clip.values()),
                     "note": "reported, not judged"}}


def p3(reference, splits):
    """P3 of the 2026-12-14 re-check (PLAN.md, section 4): each split run against A1 with Job 1's floors only and no
    2 x F term. Scalars, each step: the loss and each part within 1e-6 x |loss of A1| at that step, the pre-clip
    gradient norm within 1e-6 x A1's at that step. Tensors: first-backward gradients within relative L2 1e-5, updates
    within relative L2 1e-3, the denominators floored as in Job 1 (FLOOR: 1e-8 and 1e-10 x sqrt(number of elements)).
    Lists every scalar and tensor that is not bit-equal with its difference against its floor, and the four groups of
    section 5 (video and action blocks 5 and 6) tensor by tensor. A split run whose step count differs from the
    reference's, or whose start, batch or draw hashes differ, fails, named in failing_items. bit_equal, hard_items and
    p3 raise (check_finite) if any run they read has a non-finite step scalar."""
    if not splits:
        raise ValueError("p3 needs at least one split run")
    require_finite([reference, *splits])
    ra = load_finite(reference)
    qa = exact_scalars(ra)
    ha = {kind: tensor_hashes(reference, ra, kind) for kind in ("grads", "update")}
    out = {"reference": str(reference), "split": [str(s) for s in splits],
           "rules": {**P3_RULES, "denominator_floors": dict(FLOOR),
                     "note": "Job 1's floors only, no 2 x F term; loss and parts against 1e-6 x |loss of A1| at the "
                             "step, the gradient norm against 1e-6 x A1's at the step"},
           "runs": {}}
    all_pass = True
    bad_t = {}
    for s in splits:
        rs = load_finite(s)
        qs = exact_scalars(rs)
        c = compare(s, reference)
        nf = [f"{kind} {name}: relative L2 against the reference is {rl}" for kind in ("grads", "update")
              for name, rl in c[kind]["rel_l2"].items() if not math.isfinite(rl)]
        if nf:
            bad_t[str(s)] = nf
            continue
        n = c["steps_compared"]
        scalars, failing_s = [], []
        for i in range(n):
            for q in _scalar_names(ra):
                d = abs(_scalar_value(rs, i, q) - _scalar_value(ra, i, q))
                fl = _scalar_floor(ra, i, q)
                be = qs.get(f"step{i + 1}/{q}") == qa.get(f"step{i + 1}/{q}")
                e = {"quantity": q, "step": i + 1, "bit_equal": be, "abs_diff": d, "floor": fl, "within": d <= fl}
                if not be:
                    scalars.append(e)
                if not e["within"]:
                    failing_s.append(e)
        tensors, failing_t, groups = {}, {}, {g: {} for g in P3_GROUPS}
        for kind in ("grads", "update"):
            hs = tensor_hashes(s, rs, kind)
            fl = P3_RULES[kind]
            tensors[kind], failing_t[kind] = [], []
            for name, rl in c[kind]["rel_l2"].items():
                be = hs.get(name) == ha[kind].get(name) and hs.get(name) is not None
                e = {"tensor": name, "bit_equal": be, "rel_l2": rl, "floor": fl, "within": rl <= fl}
                if not be:
                    tensors[kind].append(e)
                if not e["within"]:
                    failing_t[kind].append(name)
                for g in P3_GROUPS:
                    if name.startswith(g):
                        groups[g].setdefault(kind, {})[name] = {k: v for k, v in e.items() if k != "tensor"}
        hashes = {"start": c["start_params_equal"], "batch": all(c["batch_hashes_equal"]),
                  "draws": all(c["draw_hashes_equal"])}
        steps_equal = len(rs["steps"]) == len(ra["steps"])
        failing_items = ([] if steps_equal else [f"steps: {len(rs['steps'])} recorded, the reference has "
                                                 f"{len(ra['steps'])}"]) + \
            [f"{k} hash differs" for k, v in hashes.items() if not v]
        ok = not failing_s and not any(failing_t.values()) and not failing_items
        all_pass = all_pass and ok
        out["runs"][str(s)] = {
            "steps_compared": n, "steps": [len(rs["steps"]), len(ra["steps"])], "steps_equal": steps_equal,
            "failing_items": failing_items, "pass": ok,
            "scalars_not_bit_equal": scalars, "scalars_failing": failing_s,
            "tensors_not_bit_equal": tensors, "tensors_failing": failing_t,
            "n_tensors": {k: len(c[k]["rel_l2"]) for k in ("grads", "update")},
            "n_not_bit_equal": {"scalars": len(scalars), **{k: len(v) for k, v in tensors.items()}},
            "worst": {k: c[k]["worst"] for k in ("grads", "update")},
            "hashes_equal": hashes, "section5_groups": groups}
    if bad_t:
        held = "; ".join(f"{s}: {b[0]}" + (f" and {len(b) - 1} more" if len(b) > 1 else "") for s, b in bad_t.items())
        clean = ", ".join(str(s) for s in splits if str(s) not in bad_t) or "none"
        raise ValueError(f"non-finite tensor differences against the reference {reference}; p3 gives no result. "
                         f"Split runs holding one: {held}. Split runs with none: {clean}")
    out["pass"] = all_pass
    return out


SUBCOMMANDS = ("bitequal", "hard", "p3")


def _write_out(res, out):
    text = json.dumps(res, indent=1)
    if out:
        if Path(out).exists():
            raise SystemExit(f"{out} exists")
        Path(out).write_text(text)
    else:
        print(text)


def _sub_main(argv):
    p = argparse.ArgumentParser(description="the 2026-12-14 re-check comparisons (module docstring)")
    sp = p.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("bitequal", help="bit-equality of N record sets in every recorded quantity")
    b.add_argument("runs", nargs="+")
    b.add_argument("--floors-against", default=None,
                   help="a record (A1): each differing quantity also against P3's floors, every run against the first")
    b.add_argument("--out", default=None)
    h = sp.add_parser("hard", help="hashes and step-1 loss and parts bit-equal in all runs; clipping coverage")
    h.add_argument("runs", nargs="+")
    h.add_argument("--out", default=None)
    q = sp.add_parser("p3", help="each split run against A1 with Job 1's floors, no 2 x F term")
    q.add_argument("--reference", required=True)
    q.add_argument("--split", nargs="+", required=True)
    q.add_argument("--out", default=None)
    a = p.parse_args(argv)
    if a.cmd == "bitequal":
        if len(a.runs) < 2:
            p.error("bitequal needs at least two record folders")
        res = bit_equal(a.runs, a.floors_against)
        print(f"bitequal: {'EQUAL' if res['equal'] else 'DIFFERENT'} over {len(a.runs)} runs; "
              f"{len(res['differs'])} quantities differ", file=sys.stderr)
    elif a.cmd == "hard":
        if len(a.runs) < 2:
            p.error("hard needs at least two record folders")
        res = hard_items(a.runs)
        print(f"hard items: {'PASS' if res['pass'] else 'FAIL'}; failing {res['failing']}; clip active in any run: "
              f"{res['clip']['active_in_any_run']}", file=sys.stderr)
    else:
        res = p3(a.reference, a.split)
        print(f"p3: {'PASS' if res['pass'] else 'FAIL'}; not bit-equal: "
              + "; ".join(f"{k}: {v['n_not_bit_equal']}" for k, v in res["runs"].items()), file=sys.stderr)
    _write_out(res, a.out)
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in SUBCOMMANDS:
        return _sub_main(argv)
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", nargs="*", help="two record folders: a, then the reference b")
    p.add_argument("--one-card", nargs="+", default=None)
    p.add_argument("--split", nargs="+", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    if a.one_card or a.split:
        if a.runs or not a.one_card or not a.split:
            p.error("--one-card and --split go together, without positional runs")
        res = verdict(a.one_card, a.split)
    elif len(a.runs) == 2:
        res = compare(*a.runs)
    else:
        p.error("give two record folders, or --one-card ... --split ...")
    text = json.dumps(res, indent=1)
    if a.one_card:
        print("verdict: " + ("PASS" if res["pass"] else "FAIL") + "; "
              + ", ".join(f"{q} {'pass' if v['pass'] else 'FAIL'}" for q, v in res["quantities"].items())
              + f"; clip active in any run: {res['clip']['active_in_any_run']}", file=sys.stderr)
    if a.out:
        if Path(a.out).exists():
            raise SystemExit(f"{a.out} exists")
        Path(a.out).write_text(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
