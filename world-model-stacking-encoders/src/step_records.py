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

Comparison (compare(a, b), or the command line): per-tensor relative L2 difference ||a - b|| / max(||b||, floor x
sqrt(numel)) (float64; floors in FLOOR, from the amendment's section 3) for the gradients and the updates, with the worst tensor; the largest absolute
difference over steps of the loss, each part and the pre-clip gradient norm; whether the start, batch and draw hashes
are equal; the clip flags of both runs. With --one-card A1 A2 ... --split S1 ...: F(q) = the largest
difference in q over all pairs of one-card runs, D(q) = the largest difference between each split run and the first
one-card run, per scalar quantity and per tensor.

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


def _scalars(c):
    m = c["max_abs_diff"]
    return {"loss": m["loss"], "grad_norm_pre_clip": m["grad_norm_pre_clip"],
            **{f"parts/{k}": v for k, v in m["parts"].items()}}


def _fold(cs):
    """Largest of each scalar and of each tensor's relative L2 over comparisons cs."""
    if not cs:
        return None
    sc = {}
    for c in cs:
        for k, v in _scalars(c).items():
            sc[k] = v if k not in sc else max(sc[k], v)
    out = {"scalars": sc, "hashes_equal": all(all(c["batch_hashes_equal"]) and all(c["draw_hashes_equal"])
                                              and c["start_params_equal"] for c in cs)}
    for kind in ("grads", "update"):
        per = {}
        for c in cs:
            for n, v in c[kind]["rel_l2"].items():
                per[n] = max(per.get(n, 0.0), v)
        worst = max(per.items(), key=lambda kv: kv[1])
        out[kind] = {"rel_l2": per, "worst": {"tensor": worst[0], "rel_l2": worst[1]}}
    return out


def floor_and_split(one_card, split):
    """F over all pairs of one-card runs and D of each split run against the first one-card run."""
    pairs = [compare(a, b) for a, b in itertools.combinations(one_card, 2)]
    ds = [compare(s, one_card[0]) for s in split]
    return {"one_card": [str(x) for x in one_card], "split": [str(x) for x in split],
            "F": _fold(pairs), "D": _fold(ds), "pairs": [{k: v for k, v in c.items() if k not in ("grads", "update")}
                                                        for c in pairs + ds]}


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
        res = floor_and_split(a.one_card, a.split)
    elif len(a.runs) == 2:
        res = compare(*a.runs)
    else:
        p.error("give two record folders, or --one-card ... --split ...")
    text = json.dumps(res, indent=1)
    if a.out:
        if Path(a.out).exists():
            raise SystemExit(f"{a.out} exists")
        Path(a.out).write_text(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
