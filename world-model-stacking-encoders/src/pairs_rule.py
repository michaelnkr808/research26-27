"""The repeats arm's all-pairs pass and its two decision rules for the two-card re-check (experiments/2026-12-02-full-depth-sizing/PLAN.md, amendment of 2026-12-14, section 4 "Repeats arm" and section 5).

All-pairs pass, harness runs: the record sets (step_records.py) of the one-card runs A1..A5 and the split runs S1..S5 are
read shard by shard, the same shard of every run at once and never more than one shard per run; for each of the 45
pairs and each parameter tensor it writes the absolute L2 difference and the relative L2 difference (||a - b|| /
max(||b||, floor x sqrt(numel)), b the pair's second run, step_records.FLOOR per kind) of the first-backward gradient
and of the update, each run's norm of each tensor, and each scalar's absolute difference at each step.
All-pairs pass, trainer runs: the parameters after step 3 from each run's model.pt (opened with mmap and read tensor by
tensor, so no file is held in memory whole) and the scalars of step 3 from history.jsonl, for 5 straight and 4 resumed
runs (36 pairs). The start tensors (--start, a torch file of the 463 trained tensor names, written by the driver with
the trainer's own build_and_init) give each run's update, parameters after step 3 minus the start, whose norm sets the
trainer floor. Every left-out alias key of each model.pt (dit.mixtures., mot.mixtures.) is matched by name to its kept
trained tensor of the same file and must agree with it in shape and bytes (alias_hard_fail in the verdict, separate
from the rule; the name mapping written once).

The rule, quoted from section 4: "r_t(L) = (mean of d_t over the 25 pairs across the two groups) / (mean of d_t over the
10 pairs inside the group L calls one-card), with d_t the L2 difference of that tensor between the two runs of a pair;
differences under 1e-6 of the tensor's mean norm count as 1e-6 of it". "Group statistic T(L) = the largest, over the 56
groups, of the median of r over the group's members. Per-tensor statistic T2(L) = the largest r_t(L) over the 926
tensors (scalars not included)." "u1(L) and u2(L) are the shares of labellings whose T, or T2, is at least as large as
L's; C(L) = the smaller of u1(L) and u2(L); p = the share of labellings with C(L) <= C at the true labelling." "The
configuration fails if p <= 0.025 and the size bar of the statistic that is the more extreme at the true labelling is
crossed: (u1 <= u2 there and T_obs >= 1.5) or (u2 <= u1 there and T2_obs >= 3)." The trainer rule is the same on the
parameters after step 3 (27 groups) and one scalar group (step 3's loss, each part and the pre-clip gradient norm),
straight runs as the yardstick, 126 labellings. Each pair difference below 1e-6 of the member's mean norm over all runs
(for a scalar, its mean absolute value at that step; for a trainer parameter, the norm of its update) is raised to it
before the means are taken.

  python pairs_rule.py harness --one-card A1 .. A5 --split S1 .. S5 --out-pairs pairs-<cfg>.json --out-verdict F
  python pairs_rule.py trainer --straight T1 .. T5 --resumed a1 a2 b1 b2 --start START.pt --out-pairs F --out-verdict F
Exit 0 whether the rule passes or fails (the verdict JSON says which); nonzero only on an error.
"""

import argparse
import itertools
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch

import step_records as SR

BLOCKS_PER_EXPERT = 8
TENSORS_PER_BLOCK = 27
MODULE_SIZES = {"video_expert.patch_embedding": 2, "video_expert.text_embedding": 4,
                "video_expert.time_embedding": 4, "video_expert.time_projection": 2, "video_expert.head": 3,
                "action_expert.action_encoder": 2, "action_expert.text_embedding": 4,
                "action_expert.time_embedding": 4, "action_expert.time_projection": 2, "action_expert.head": 2,
                "proprio_encoder": 2}
N_TENSORS = 2 * BLOCKS_PER_EXPERT * TENSORS_PER_BLOCK + sum(MODULE_SIZES.values())
ALIAS_PREFIXES = ("dit.mixtures.", "mot.mixtures.")
RULE = {"alpha": 0.025, "bar_T": 1.5, "bar_T2": 3.0, "diff_floor": 1e-6, "n_reference": 5}
PARAM_DEN_FLOOR = SR.FLOOR["update"]
CHUNK = 1 << 22
TRAINER_STEP_INDEX = 2
_BLOCK = re.compile(r"^(video_expert|action_expert)\.blocks\.(\d+)\.")


def group_of(name):
    m = _BLOCK.match(name)
    if m:
        return f"{m.group(1)}.blocks.{int(m.group(2))}"
    for g in MODULE_SIZES:
        if name.startswith(g + "."):
            return g
    raise ValueError(f"tensor {name!r} belongs to no group")


def group_map(names):
    """{group: [names]} for the 8-layer model's 463 parameter tensors: 16 block groups of 27, 11 module groups."""
    groups = {}
    for n in names:
        groups.setdefault(group_of(n), []).append(n)
    if len(set(names)) != len(names):
        raise ValueError("duplicate tensor names")
    want = [f"{e}.blocks.{i}" for e in ("video_expert", "action_expert") for i in range(BLOCKS_PER_EXPERT)]
    want += list(MODULE_SIZES)
    if sorted(groups) != sorted(want):
        raise ValueError(f"groups {sorted(set(groups) ^ set(want))} missing or unexpected")
    for g, members in groups.items():
        n = MODULE_SIZES.get(g, TENSORS_PER_BLOCK)
        if len(members) != n:
            raise ValueError(f"group {g}: {len(members)} tensors, expected {n}")
    if len(names) != N_TENSORS:
        raise ValueError(f"{len(names)} tensors, expected {N_TENSORS}")
    return {g: groups[g] for g in want}


def pair_list(n):
    return list(itertools.combinations(range(n), 2))


def labellings(n, k):
    """All ways to call k of n runs the reference group; the first is the true labelling (runs 0..k-1)."""
    return list(itertools.combinations(range(n), k))


def ratios(d, floor, n, k):
    """r[L, m] for every labelling L and member m. d: (members, pairs) pair differences in pair_list(n) order; floor:
    (members,) the smallest difference counted, 1e-6 x the member's mean norm."""
    d = np.maximum(np.asarray(d, dtype=np.float64), np.asarray(floor, dtype=np.float64)[:, None])
    constant = d.max(axis=1) == d.min(axis=1)
    pairs = pair_list(n)
    out = np.empty((math.comb(n, k), d.shape[0]))
    for li, lab in enumerate(labellings(n, k)):
        ref = set(lab)
        cross = [pi for pi, (i, j) in enumerate(pairs) if (i in ref) != (j in ref)]
        inside = [pi for pi, (i, j) in enumerate(pairs) if i in ref and j in ref]
        num, den = d[:, cross].mean(axis=1), d[:, inside].mean(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[li] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.where(num > 0, np.inf, 1.0))
    out[:, constant] = 1.0
    return out


def rule(d, floor, groups, in_t2, n, k, alpha=RULE["alpha"], bar_t=RULE["bar_T"], bar_t2=RULE["bar_T2"]):
    """The decision of section 4 from pair differences. groups: {name: [member indices]}; in_t2: member indices of T2.
    Any non-finite difference, floor or ratio raises NonFiniteError."""
    d, floor = np.asarray(d, dtype=np.float64), np.asarray(floor, dtype=np.float64)
    pairs = pair_list(n)
    for m in range(d.shape[0]):
        if not math.isfinite(floor[m]):
            raise NonFiniteError(f"member {m}: non-finite floor {floor[m]}")
        bad = [pi for pi in range(d.shape[1]) if not math.isfinite(d[m, pi])]
        if bad:
            raise NonFiniteError(f"member {m}: non-finite difference between runs "
                                 + ", ".join(f"{pairs[pi]} = {d[m, pi]}" for pi in bad))
    r = ratios(d, floor, n, k)
    if not np.isfinite(r).all():
        m = int(np.argwhere(~np.isfinite(r))[0][1])
        raise NonFiniteError(f"member {m}: non-finite ratio")
    gnames = list(groups)
    med = np.stack([np.median(r[:, groups[g]], axis=1) for g in gnames], axis=1)
    t = med.max(axis=1)
    t2 = r[:, list(in_t2)].max(axis=1)
    u1 = (t[None, :] >= t[:, None]).mean(axis=1)
    u2 = (t2[None, :] >= t2[:, None]).mean(axis=1)
    c = np.minimum(u1, u2)
    p = float((c <= c[0]).mean())
    fail = bool(p <= alpha and ((u1[0] <= u2[0] and t[0] >= bar_t) or (u2[0] <= u1[0] and t2[0] >= bar_t2)))
    more = "T" if u1[0] < u2[0] else ("T2" if u2[0] < u1[0] else "both (u1 equals u2)")
    gp = (med >= med[0][None, :]).mean(axis=0)
    return {"T_obs": float(t[0]), "T2_obs": float(t2[0]), "u1": float(u1[0]), "u2": float(u2[0]), "C": float(c[0]),
            "p": p, "fail": fail, "pass": not fail, "more_extreme": more, "n_labellings": len(t),
            "T_group": gnames[int(med[0].argmax())], "T2_member": list(in_t2)[int(r[0, list(in_t2)].argmax())],
            "groups": {g: {"R_g": float(med[0, i]), "p_unadjusted": float(gp[i]), "n_members": len(groups[g])}
                       for i, g in enumerate(gnames)},
            "r_true": r[0], "T_all": t, "T2_all": t2, "C_all": c}


def _pair_l2(xs, chunk=CHUNK, start=None):
    """(squared norms per run, squared L2 differences n x n, numel, squared norms of x - start per run or None) of one
    tensor across runs, float64, chunk by chunk; each pair's sum of squared differences accumulated directly."""
    n = len(xs)
    shape = tuple(xs[0].shape)
    for x in list(xs) + ([start] if start is not None else []):
        if tuple(x.shape) != shape:
            raise ValueError(f"shapes differ: {shape} vs {tuple(x.shape)}")
    flat = [x.reshape(-1) for x in xs]
    numel = flat[0].numel()
    pairs = pair_list(n)
    acc = torch.zeros(len(pairs), dtype=torch.float64)
    n2 = torch.zeros(n, dtype=torch.float64)
    u2 = None if start is None else torch.zeros(n, dtype=torch.float64)
    for s in range(0, numel, chunk):
        x = torch.stack([f[s:s + chunk] for f in flat]).double()
        n2 += (x * x).sum(dim=1)
        for pi, (i, j) in enumerate(pairs):
            diff = x[i] - x[j]
            acc[pi] += torch.dot(diff, diff)
        if start is not None:
            u = x - start.reshape(-1)[s:s + chunk].double()[None, :]
            u2 += (u * u).sum(dim=1)
    d2 = torch.zeros(n, n, dtype=torch.float64)
    for pi, (i, j) in enumerate(pairs):
        d2[i, j] = d2[j, i] = acc[pi]
    return n2, d2, numel, u2


class NonFiniteError(ValueError):
    """A non-finite value reached the pass or the rule; the check did not finish."""


def _require_finite(values, what):
    bad = [i for i, v in enumerate(values) if not math.isfinite(v)]
    if bad:
        raise NonFiniteError(f"non-finite {what}: " + ", ".join(f"{i} = {values[i]}" for i in bad[:10]))


def _held(bad, runs, clean_label):
    """bad: {run: [what was non-finite, ...]}. Names every run holding a non-finite value and every run holding none."""
    held = "; ".join(f"run {r}: {b[0]}" + (f" and {len(b) - 1} more" if len(b) > 1 else "") for r, b in bad.items())
    clean = ", ".join(str(r) for r in runs if str(r) not in bad) or "none"
    return f"{held}. {clean_label}: {clean}"


def _tensor_entry(xs, den_floor, pairs, start=None, name="", runs=None):
    n2, d2, numel, u2 = _pair_l2(xs, start=start)
    runs = runs or [str(i) for i in range(len(xs))]
    norms = [math.sqrt(float(v)) for v in n2]
    absd = [math.sqrt(float(d2[i, j])) for i, j in pairs]
    first = "the first tensor with one in reading order, later tensors were not read"
    bad = {str(runs[i]): [f"tensor {name}: non-finite norm {v}"] for i, v in enumerate(norms) if not math.isfinite(v)}
    if bad:
        raise NonFiniteError(_held(bad, runs, f"Runs with a finite norm of this tensor ({first})"))
    badp = [f"{runs[i]} and {runs[j]} = {v}" for (i, j), v in zip(pairs, absd) if not math.isfinite(v)]
    if badp:
        raise NonFiniteError(f"tensor {name}: non-finite difference between runs " + "; ".join(badp))
    rel = []
    for (i, j), a in zip(pairs, absd):
        den = max(norms[j], den_floor * math.sqrt(numel))
        rel.append((0.0 if a == 0 else math.inf) if den == 0 else a / den)
    out = {"numel": numel, "norm": norms, "abs": absd, "rel": rel}
    if u2 is not None:
        out["update_norm"] = [math.sqrt(float(v)) for v in u2]
        bad = {str(runs[i]): [f"tensor {name}: non-finite update norm {v}"] for i, v in enumerate(out["update_norm"])
               if not math.isfinite(v)}
        if bad:
            raise NonFiniteError(_held(bad, runs, f"Runs with a finite update norm of this tensor ({first})"))
    return out


class _ShardReader:
    """One run's tensors of one kind, holding at most one shard at a time."""

    def __init__(self, folder, rec, kind):
        self.folder, self.index, self.file, self.shard = Path(folder), rec[kind]["index"], None, None

    def get(self, name):
        f = self.index[name]
        if f != self.file:
            self.shard, self.file = None, None
            self.shard = torch.load(self.folder / f, map_location="cpu", mmap=True, weights_only=True)
            self.file = f
        return self.shard[name]

    def close(self):
        self.shard, self.file = None, None


def _scalar_table(rows_per_run, pairs, steps, runs=None):
    """rows_per_run: per run, per step, {quantity: value}."""
    runs = runs or [str(i) for i in range(len(rows_per_run))]
    qs = list(rows_per_run[0][0])
    bad = {}
    for r, rows in zip(runs, rows_per_run):
        for s, row in zip(steps, rows):
            if list(row) != qs:
                raise ValueError(f"scalar quantities differ between runs: {list(row)} vs {qs}")
            for q, v in row.items():
                if not math.isfinite(v):
                    bad.setdefault(str(r), []).append(f"scalar {q} at step {s}: non-finite value {v}")
    if bad:
        raise NonFiniteError(_held(bad, runs, "Runs with every step scalar finite"))
    values = {q: [[row[q] for row in rows] for rows in rows_per_run] for q in qs}
    diffs = {q: [[abs(a - b) for a, b in zip(values[q][i], values[q][j])] for i, j in pairs] for q in qs}
    return {"steps": steps, "values": values, "abs_diff": diffs}


def _record_rows(rec, n_steps):
    rows = []
    for s in rec["steps"][:n_steps]:
        row = {"loss": s["loss"], "grad_norm_pre_clip": s["grad_norm_pre_clip"]}
        row.update({f"parts/{k}": v for k, v in sorted(s["parts"].items())})
        rows.append(row)
    return rows


def pairs_from_records(one_card, split, log=print):
    """The all-pairs pass over record sets: one-card runs first, then split runs."""
    runs = [Path(x) for x in list(one_card) + list(split)]
    recs = [SR.load(r) for r in runs]
    n_steps = len(recs[0]["steps"])
    if any(len(r["steps"]) != n_steps for r in recs):
        raise ValueError(f"step counts differ: {[len(r['steps']) for r in recs]}")
    pairs = pair_list(len(runs))
    out = {"kind": "harness", "runs": [str(r) for r in runs], "n_reference": len(one_card),
           "reference": "one-card", "pairs": pairs,
           "relative": "||a - b|| / max(||b||, floor x sqrt(numel)), b the pair's second run, floor step_records.FLOOR",
           "tensors": {}}
    for kind in ("grads", "update"):
        names = list(recs[0][kind]["index"])
        for r, rec in zip(runs, recs):
            if set(rec[kind]["index"]) != set(names):
                raise ValueError(f"{kind}: parameter names of {r} differ from {runs[0]}")
        readers = [_ShardReader(r, rec, kind) for r, rec in zip(runs, recs)]
        table = {}
        shard = None
        for name in names:
            if recs[0][kind]["index"][name] != shard:
                shard = recs[0][kind]["index"][name]
                log(f"[pairs] {kind} {shard}")
            table[name] = _tensor_entry([rd.get(name) for rd in readers], SR.FLOOR[kind], pairs, name=f"{kind} {name}",
                                        runs=[str(r) for r in runs])
        for rd in readers:
            rd.close()
        out["tensors"][kind] = table
    out["scalars"] = _scalar_table([_record_rows(r, n_steps) for r in recs], pairs, list(range(1, n_steps + 1)),
                                   [str(r) for r in runs])
    return out


def read_history(path):
    """The last record of each step of a trainer history.jsonl (as pretrained_train.read_history), unparseable lines
    skipped."""
    by = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            try:
                r = json.loads(line)
                by[r["step"]] = r
            except (ValueError, KeyError, TypeError):
                pass
    return by


def _history_row(h):
    row = {"loss": h["loss"], "grad_norm_pre_clip": h["grad_norm"]}
    row.update({f"parts/{k[5:]}": h[k] for k in sorted(h) if k.startswith("loss/")})
    return row


def param_names(keys):
    """The parameter tensors of a trainer model.pt: every key outside the alias prefixes dit.mixtures. and
    mot.mixtures. (the same tensors registered a second time by the model), checked by group_map."""
    names = [k for k in keys if not k.startswith(ALIAS_PREFIXES)]
    group_map(names)
    return names


def _bytes_equal(a, b):
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    return torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8))


def _twin_name(key):
    for pre in ALIAS_PREFIXES:
        if key.startswith(pre):
            expert, rest = key[len(pre):].split(".", 1)
            return f"{expert}_expert.{rest}"
    return None


def alias_check(model, names):
    """Every left-out key (under dit.mixtures. or mot.mixtures.) of one model.pt matched BY NAME to its kept trained
    tensor (dit.mixtures.video.X and mot.mixtures.video.X to video_expert.X, the same for action); the pair must agree
    in dtype, shape and bytes, read tensor by tensor. Returns the mapping, the failures with their reason, and the kept
    tensors that have no second name."""
    kept = set(names)
    left = [k for k in model if k not in kept]
    if any(not k.startswith(ALIAS_PREFIXES) for k in left):
        raise ValueError(f"left-out keys outside {ALIAS_PREFIXES}")
    mapping, failures, covered = {}, [], set()
    for k in left:
        twin = _twin_name(k)
        if twin not in kept:
            failures.append({"key": k, "reason": f"its name maps to {twin}, not a kept trained tensor"})
            continue
        mapping[k] = twin
        covered.add(twin)
        x, y = model[k], model[twin]
        if tuple(x.shape) != tuple(y.shape) or x.dtype != y.dtype:
            failures.append({"key": k, "reason": f"shape or dtype differs from {twin}: {tuple(x.shape)} {x.dtype} "
                                                 f"vs {tuple(y.shape)} {y.dtype}"})
        elif not _bytes_equal(x, y):
            failures.append({"key": k, "reason": f"bytes differ from {twin}"})
    return {"n_left_out": len(left),
            "n_left_out_by_prefix": {p: sum(k.startswith(p) for k in left) for p in ALIAS_PREFIXES},
            "mapping": mapping, "left_out_failing": failures,
            "kept_without_second_name": [n for n in names if n not in covered]}


def pairs_from_trainer(straight, resumed, start_file, step_index=TRAINER_STEP_INDEX, log=print):
    """The all-pairs pass over trainer run folders: straight runs first, then resumed runs. Parameters after the run
    from model.pt and the start tensors from start_file, read with torch.load(mmap=True) and compared tensor by tensor
    in chunks; each tensor's update norm (parameters minus start) per run for the floor; scalars of step_index; the
    alias keys of every model.pt checked against the kept tensors."""
    if start_file is None or not Path(start_file).is_file():
        raise ValueError(f"start file {start_file} missing")
    runs = [Path(x) for x in list(straight) + list(resumed)]
    pairs = pair_list(len(runs))
    hist = []
    for r in runs:
        h = read_history(r / "history.jsonl")
        if step_index not in h:
            raise ValueError(f"{r / 'history.jsonl'} has no step {step_index}")
        hist.append([_history_row(h[step_index])])
    models = [torch.load(r / "model.pt", map_location="cpu", mmap=True, weights_only=False)["model"] for r in runs]
    keys = list(models[0])
    for r, m in zip(runs, models):
        if set(m) != set(keys):
            raise ValueError(f"model.pt keys of {r} differ from {runs[0]}")
    names = param_names(keys)
    start = torch.load(start_file, map_location="cpu", mmap=True, weights_only=True)
    if set(start) != set(names):
        raise ValueError(f"start file names differ from the {len(names)} trained tensors: "
                         f"{sorted(set(start) ^ set(names))[:10]}")
    for n in names:
        if tuple(start[n].shape) != tuple(models[0][n].shape):
            raise ValueError(f"start {n}: shape {tuple(start[n].shape)} vs {tuple(models[0][n].shape)}")
    log(f"[pairs] trainer: {len(runs)} runs, {len(names)} parameter tensors, {len(keys) - len(names)} alias keys")
    aliases = {str(r): alias_check(m, names) for r, m in zip(runs, models)}
    table = {name: _tensor_entry([m[name] for m in models], PARAM_DEN_FLOOR, pairs, start=start[name],
                                 name=f"params {name}", runs=[str(r) for r in runs])
             for name in names}
    del models, start
    return {"kind": "trainer", "runs": [str(r) for r in runs], "n_reference": len(straight), "reference": "straight",
            "pairs": pairs, "step_index": step_index,
            "relative": "||a - b|| / max(||b||, 1e-10 x sqrt(numel)), b the pair's second run",
            "start_file": str(start_file), "floor_norm": "update_norm: parameters after the run minus the start",
            "aliases": aliases, "tensors": {"params": table}, "scalars": _scalar_table(hist, pairs, [step_index + 1],
                                                                                     [str(r) for r in runs])}


def members(pairs_doc):
    """(d, floor, groups, in_t2, labels) of the rule from a pairs document. Harness: 27 groups x (grads, update),
    the pre-clip gradient norm at steps 1 to 5, the loss and each part at steps 2 to 5. Trainer: 27 groups of the
    parameters after step 3, one scalar group of step 3's loss, each part and the pre-clip gradient norm."""
    d, floor, labels, groups, in_t2 = [], [], [], {}, []
    for kind, table in pairs_doc["tensors"].items():
        gm = group_map(list(table))
        for g, names in gm.items():
            idx = []
            for name in names:
                e = table[name]
                idx.append(len(d))
                in_t2.append(len(d))
                d.append(e["abs"])
                floor.append(RULE["diff_floor"] * float(np.mean(e["update_norm"] if kind == "params" else e["norm"])))
                labels.append(f"{kind}:{name}")
            groups[f"{kind}:{g}"] = idx
    sc = pairs_doc["scalars"]
    steps = sc["steps"]
    qs = list(sc["values"])

    def add(group, q, si):
        groups.setdefault(group, []).append(len(d))
        d.append([row[si] for row in sc["abs_diff"][q]])
        floor.append(RULE["diff_floor"] * float(np.mean([abs(v[si]) for v in sc["values"][q]])))
        labels.append(f"scalar:{q}@step{steps[si]}")

    if pairs_doc["kind"] == "harness":
        if steps != [1, 2, 3, 4, 5]:
            raise ValueError(f"the harness rule takes steps 1 to 5, got {steps}")
        for si, s in enumerate(steps):
            add("scalars:grad_norm_pre_clip steps 1-5", "grad_norm_pre_clip", si)
        for q in ["loss"] + [q for q in qs if q.startswith("parts/")]:
            for si, s in enumerate(steps):
                if s >= 2:
                    add("scalars:loss and parts steps 2-5", q, si)
    else:
        for q in ["loss"] + [q for q in qs if q.startswith("parts/")] + ["grad_norm_pre_clip"]:
            add(f"scalars:step {steps[0]} loss, parts, pre-clip gradient norm", q, 0)
    runs = pairs_doc["runs"]
    for kind, table in pairs_doc["tensors"].items():
        for name, e in table.items():
            for key in ("norm", "update_norm"):
                bad = {str(r): [f"{kind}:{name}: non-finite {key} {v}"] for r, v in zip(runs, e.get(key, []))
                       if not math.isfinite(v)}
                if bad:
                    raise NonFiniteError(_held(bad, runs, f"Runs with a finite {key} of this tensor"))
    bad = {}
    for q, vals in pairs_doc["scalars"]["values"].items():
        for r, row in zip(runs, vals):
            for s, v in zip(pairs_doc["scalars"]["steps"], row):
                if not math.isfinite(v):
                    bad.setdefault(str(r), []).append(f"scalar {q} at step {s}: non-finite value {v}")
    if bad:
        raise NonFiniteError(_held(bad, runs, "Runs with every step scalar finite"))
    for m, lab in enumerate(labels):
        if not math.isfinite(floor[m]):
            raise NonFiniteError(f"{lab}: non-finite floor {floor[m]}")
        badp = [f"{runs[i]} and {runs[j]} = {v}" for (i, j), v in zip(pairs_doc["pairs"], d[m]) if not math.isfinite(v)]
        if badp:
            raise NonFiniteError(f"{lab}: non-finite difference between runs " + "; ".join(badp))
    return np.array(d, dtype=np.float64), np.array(floor), groups, in_t2, labels


def verdict(pairs_doc):
    """The section 4 decision and the section 5 tables from a pairs document."""
    n = len(pairs_doc["runs"])
    k = pairs_doc["n_reference"]
    d, floor, groups, in_t2, labels = members(pairs_doc)
    want = {"harness": (56, 2 * N_TENSORS), "trainer": (28, N_TENSORS)}[pairs_doc["kind"]]
    if (len(groups), len(in_t2)) != want:
        raise ValueError(f"{len(groups)} groups and {len(in_t2)} tensors, expected {want[0]} and {want[1]}")
    res = rule(d, floor, groups, in_t2, n, k)
    per = {}
    for m, lab in enumerate(labels):
        kind, name = lab.split(":", 1)
        per.setdefault(kind, {})[name] = float(res["r_true"][m])
    out = {"kind": pairs_doc["kind"], "runs": pairs_doc["runs"], "reference": pairs_doc["reference"],
           "n_runs": n, "n_reference": k, "n_labellings": res["n_labellings"], "n_groups": len(groups),
           "n_tensors_in_T2": len(in_t2), "rule": dict(RULE),
           "T_obs": res["T_obs"], "T2_obs": res["T2_obs"], "u1": res["u1"], "u2": res["u2"], "C": res["C"],
           "p": res["p"], "fail": res["fail"], "pass": res["pass"], "more_extreme": res["more_extreme"],
           "T_group": res["T_group"], "T2_tensor": labels[res["T2_member"]],
           "groups": res["groups"], "r_true": per}
    if pairs_doc["kind"] == "trainer":
        al = pairs_doc["aliases"]
        maps = [a["mapping"] for a in al.values()]
        bad = {r: a["left_out_failing"] for r, a in al.items() if a["left_out_failing"]}
        out["alias_hard_fail"] = bool(bad) or any(m != maps[0] for m in maps)
        out["alias_failing"] = bad
        out["alias_mapping_same_in_every_run"] = all(m == maps[0] for m in maps)
        out["alias_mapping"] = maps[0]
        out["aliases"] = {r: {k: v for k, v in a.items() if k != "mapping"} for r, a in al.items()}
        out["start_file"] = pairs_doc["start_file"]
        out["floor_norm"] = pairs_doc["floor_norm"]
    if pairs_doc["kind"] == "harness":
        sc = pairs_doc["scalars"]
        diffs = [row[0] for row in sc["abs_diff"]["grad_norm_pre_clip"]]
        sets = {"one_card_pairs": [], "split_pairs": [], "cross_pairs": []}
        for (i, j), v in zip(pairs_doc["pairs"], diffs):
            key = "one_card_pairs" if i < k and j < k else ("split_pairs" if i >= k and j >= k else "cross_pairs")
            sets[key].append({"pair": [i, j], "abs_diff": v})
        out["step1_grad_norm"] = {
            "values": [v[0] for v in sc["values"]["grad_norm_pre_clip"]],
            **{key: {"pairs": lst, "n": len(lst), "median": float(np.median([x["abs_diff"] for x in lst])),
                     "largest": max(x["abs_diff"] for x in lst)} for key, lst in sets.items()}}
    return out


def _write(path, obj):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{path} exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("harness", help="record sets of the one-card and split runs")
    h.add_argument("--one-card", nargs="+", required=True)
    h.add_argument("--split", nargs="+", required=True)
    t = sub.add_parser("trainer", help="trainer run folders, straight and resumed")
    t.add_argument("--straight", nargs="+", required=True)
    t.add_argument("--resumed", nargs="+", required=True)
    t.add_argument("--start", required=True, help="torch file: the 463 trained tensor names to the start tensors")
    t.add_argument("--step-index", type=int, default=TRAINER_STEP_INDEX)
    for s in (h, t):
        s.add_argument("--out-pairs", required=True)
        s.add_argument("--out-verdict", required=True)
    a = p.parse_args(argv)
    for f in (a.out_pairs, a.out_verdict):
        if Path(f).exists():
            raise SystemExit(f"{f} exists")
    if a.cmd == "harness":
        if len(a.one_card) != RULE["n_reference"] or len(a.split) != 5:
            p.error("the harness rule takes 5 one-card and 5 split runs")
        doc = pairs_from_records(a.one_card, a.split)
    else:
        if len(a.straight) != RULE["n_reference"] or len(a.resumed) != 4:
            p.error("the trainer rule takes 5 straight and 4 resumed runs")
        doc = pairs_from_trainer(a.straight, a.resumed, a.start, a.step_index)
    _write(a.out_pairs, doc)
    v = verdict(doc)
    _write(a.out_verdict, v)
    print(f"[pairs-rule] {a.cmd}: T_obs {v['T_obs']:.4g} ({v['T_group']}), T2_obs {v['T2_obs']:.4g} "
          f"({v['T2_tensor']}), u1 {v['u1']:.4f}, u2 {v['u2']:.4f}, p {v['p']:.4f} over {v['n_labellings']} "
          f"labellings, more extreme {v['more_extreme']}: {'FAIL' if v['fail'] else 'pass'}"
          + (f"; alias hard item {'FAIL' if v['alias_hard_fail'] else 'pass'}" if a.cmd == "trainer" else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
