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

  python step_records.py A B [--out cmp.json]
  python step_records.py --one-card A1 A2 A3 --split S1 S2 [--out cmp.json]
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


def _write_shards(folder, prefix, items):
    """items: iterable of (name, fp32 CPU tensor). Returns {name: shard file name}."""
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
        self.rec["grads"] = {"when": "first optimizer step, after its accumulated backward, before clipping",
                             "index": _write_shards(self.folder, "grads",
                                                    ((n, p.grad.detach().float().cpu().clone())
                                                     for n, p in model.named_parameters()))}

    def step(self, step, loss, parts, grad_norm, batch_sha, draws_sha):
        coef = min(1.0, 1.0 / (grad_norm + 1e-6))
        self.rec["steps"].append({"step": step, "loss": loss, "parts": parts, "grad_norm_pre_clip": grad_norm,
                                  "clip_coef": coef, "clip_active": bool(1.0 / (grad_norm + 1e-6) < 1.0),
                                  "batch_sha256": batch_sha, "draws_sha256": draws_sha})

    def finish(self, model, start_state):
        """start_state: {name: tensor} of the parameters at the start (e.g. the loaded state file, mmap'ed)."""
        self.rec["update"] = {"when": f"after step {len(self.rec['steps'])}, value minus the start",
                              "index": _write_shards(self.folder, "update",
                                                     ((n, p.detach().float().cpu() - start_state[n].float())
                                                      for n, p in model.named_parameters()))}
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


def main(argv=None):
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
