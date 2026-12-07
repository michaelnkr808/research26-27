#!/usr/bin/env python3
"""Stop A's measurements outside the trainer (PLAN.md stop A items 1, 4, 5, 6) and the summaries of the trainer runs
(items 2 and 3). Ours; the model, its loading, the dataset, the collator and the loss are the release's (WNM-3D
7fe2d5f), built from the same Hydra overrides the released launcher prints with DRY_RUN=true.

  zeroinit   (1) one batch through the released model twice (the repeat tells kernel noise from a wiring fault), then
             through the same model with stop A's change installed: loss parts and the first returned action block
             must be bit-identical if the repeat was, else within measure.zeroinit_noise_factor times the repeat's
             own difference (rule fixed before the run); then two live checks (a small random audio output
             projection, then a small random LoRA B) must change the loss by more than that.
  losses     (5, 6) per-sample losses on chosen episodes, the same batch and noise seed for every condition:
             intact / swapped (ears exchanged before the encoder) / off (audio branch zeroed) with stop A's change
             and, optionally, trained weights; or --released for the released model alone (item 6).
  fits       (2, 3) one table from the trainer runs' check2_steps.jsonl and nvidia-smi logs.
  adapter    (4) size and contents of a run's saved weights (save_lora_only: trainable parameters only).
  budget     the guard before an optional step (RUN-stopa.md section 7): exit 0 run it, exit 1 skip it.
  preflight  the training build (config-train.yaml): every episode the run will sample, in the audio store (format 2),
             checked before training (rows equal the converted episode length, shapes, float32, finite values); no
             torch model needed, runs on the Mac too. Exit 0 all good, 2 a failure.

With config-train.yaml (audio.features: the second stream, amendment 2026-12-07): the batches carry the raw features
beside T1; "swapped" exchanges the ears of both streams; "off" is unchanged; losses adds A5's two report-only
conditions, feats_zeroed (the feature projector's input zero after the standardisation, T1 intact) and t1_zeroed (T1
tokens zero, features intact); --weights loads one saved trainable file strictly (stopa_patch.load_trainable_strict).

Every command runs in the wnm_3d environment on the GPU machine, from this folder, with WNM-3D's root given.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import stopa_common as C

LOSS_KEYS = ("loss", "action_loss", "dynamics_loss")


# ============================================================================================ pure helpers (tested)
def compare_outputs(a: dict, b: dict) -> dict:
    """Exact comparison of two forward outputs (tensors or arrays), keys whose name holds 'timing' or 'profile'
    left out (the release logs its own timings there)."""
    keys = sorted(k for k in set(a) | set(b) if "timing" not in k and "profile" not in k)
    out, ok = {}, True
    for k in keys:
        if k not in a or k not in b:
            out[k] = {"equal": False, "why": "missing on one side"}
            ok = False
            continue
        x, y = np.asarray(_np(a[k]), dtype=np.float64), np.asarray(_np(b[k]), dtype=np.float64)
        same_shape = x.shape == y.shape
        eq = bool(same_shape and np.array_equal(x, y))
        d = float(np.max(np.abs(x - y))) if same_shape and x.size else None
        out[k] = {"equal": eq, "max_abs_diff": d, "shape": list(x.shape)}
        ok = ok and eq
    return {"all_equal": ok, "keys": out}


def within_noise(ref: dict, other: dict, noise: dict, factor: float) -> dict:
    """One zero-init comparison judged against the released model's own repeat (noise = compare_outputs of two
    released forwards on the same batch and seed). Repeat bit-identical: the comparison must be exact. Repeat not
    bit-identical: the rule fixed before the run (config measure.zeroinit_noise_factor, ours) is that every compared
    key differs from the released output by at most factor times the repeat's own largest difference on that key; a
    key missing on either side, or of another shape, fails."""
    c = compare_outputs(ref, other)
    if noise["all_equal"]:
        return {"mode": "exact", "pass": bool(c["all_equal"]), "compare": c}
    ok = True
    for k, v in c["keys"].items():
        n = noise["keys"].get(k, {}).get("max_abs_diff")
        d = v.get("max_abs_diff")
        v["allowed"] = None if n is None else float(factor) * n
        v["within"] = bool(v["equal"] or (d is not None and n is not None and d <= float(factor) * n))
        ok = ok and v["within"]
    return {"mode": "within %g x the released repeat's difference" % float(factor), "pass": bool(ok), "compare": c}


def exceeds_noise(ref: dict, other: dict, noise: dict, factor: float) -> bool:
    """A live check: some compared key of other differs from ref by more than factor times the released repeat's
    difference on that key (any difference when the repeat was bit-identical). Missing keys or other shapes do not
    count as a change (the check then fails and the run stops)."""
    c = compare_outputs(ref, other)
    for k, v in c["keys"].items():
        d = v.get("max_abs_diff")
        if d is None:
            continue
        n = noise["keys"].get(k, {}).get("max_abs_diff") or 0.0
        if d > float(factor) * n:
            return True
    return False


def enough_time(now: float, stop_at: float, budget_min: float, reserve_min: float) -> tuple:
    """The guard before an optional step: (run it?, minutes left). It runs only if its budget plus the reserve kept
    for the manifest and copy-off still fit before the hard stop."""
    left = (float(stop_at) - float(now)) / 60.0
    return left >= float(budget_min) + float(reserve_min), left


def trainable_of_run(run_dir: Path):
    """The trainable report stop A's hook wrote into a trainer run (stopa_runtime.on_base), or None."""
    p = Path(run_dir) / "stopa_trainable.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _np(v):
    try:
        import torch
        if isinstance(v, torch.Tensor):
            return v.detach().float().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(v)


def pick_indices(sample_step, wanted: set, per_episode: int, max_scan: int) -> dict:
    """{episode key: [mixture indices]}: the first per_episode indices whose sampled step belongs to each wanted
    episode, scanning 0, 1, 2, ... (sample_step(i) -> (key, step)). Deterministic: the release's training sampling is
    a pure function of (epoch, index, seed)."""
    got = {k: [] for k in wanted}
    for i in range(int(max_scan)):
        key, _ = sample_step(i)
        if key in got and len(got[key]) < per_episode:
            got[key].append(i)
        if all(len(v) >= per_episode for v in got.values()):
            return got
    short = {k: len(v) for k, v in got.items() if len(v) < per_episode}
    raise RuntimeError(f"after {max_scan} indices some episodes have too few samples: {short}")


# A5's report-only conditions (amendment 2026-12-07): out of distribution, never read against a bar
REPORT_ONLY_CONDITIONS = ("feats_zeroed", "t1_zeroed")


def condition_item(item: dict, cond: str) -> dict:
    """The same sample under one audio condition: intact, swapped (ears exchanged before the encoder; with the
    features, both streams from the exchanged window) or off (the audio branch zeroed, as the 10 % drop does in
    training). With the features (config-train.yaml) also A5's feats_zeroed (the item as intact; the zero is set
    after the standardisation, inside the model: see zero_feats_for) and t1_zeroed (T1 tokens zero, features intact)."""
    out = dict(item)
    has_feats = C.KEY_FEATS in item
    if cond == "intact" or cond == "feats_zeroed":
        if cond == "feats_zeroed" and not has_feats:
            raise ValueError("feats_zeroed needs the features stream")
        out[C.KEY_PRESENT] = np.asarray(1.0, dtype=np.float32)
    elif cond == "swapped":
        out[C.KEY_TOKENS] = item[C.KEY_SWAPPED]
        if has_feats:
            out[C.KEY_FEATS] = item[C.KEY_FEATS_SWAPPED]
        out[C.KEY_PRESENT] = np.asarray(1.0, dtype=np.float32)
    elif cond == "off":
        out[C.KEY_PRESENT] = np.asarray(0.0, dtype=np.float32)
    elif cond == "t1_zeroed":
        if not has_feats:
            raise ValueError("t1_zeroed needs the features stream")
        out[C.KEY_TOKENS] = np.zeros_like(np.asarray(item[C.KEY_TOKENS]))
        out[C.KEY_PRESENT] = np.asarray(1.0, dtype=np.float32)
    elif cond == "released":
        for k in (C.KEY_TOKENS, C.KEY_SWAPPED, C.KEY_PRESENT, C.KEY_FEATS, C.KEY_FEATS_SWAPPED):
            out.pop(k, None)
        return out
    else:
        raise ValueError(cond)
    out.pop(C.KEY_SWAPPED, None)
    out.pop(C.KEY_FEATS_SWAPPED, None)
    return out


def zero_feats_for(cond: str) -> bool:
    """Whether the audio branch zeroes the standardised features for this condition (A5 (i) only)."""
    return cond == "feats_zeroed"


def default_conditions(scfg: dict) -> list:
    out = ["intact", "swapped", "off"]
    if (scfg.get("audio") or {}).get("features"):
        out += list(REPORT_ONLY_CONDITIONS)
    return out


def summarize_losses(rows: list, a: str = "intact", b: str = "swapped", key: str = "action_loss") -> dict:
    """Per-episode means per condition and the paired contrast a - b (negative: a lower). Descriptive only: the pass
    bar of the overfit check is the plan's, not set here."""
    by = {}
    for r in rows:
        by.setdefault(r["episode"], {}).setdefault(r["condition"], []).append(float(r[key]))
    per_ep = {}
    for ep, d in sorted(by.items()):
        per_ep[ep] = {c: statistics.fmean(v) for c, v in d.items()}
    conds = sorted({c for d in per_ep.values() for c in d})
    out = {"key": key, "n_episodes": len(per_ep), "per_episode": per_ep,
           "mean_over_episodes": {c: statistics.fmean([d[c] for d in per_ep.values() if c in d]) for c in conds}}
    if a in conds and b in conds:
        diffs = [d[a] - d[b] for d in per_ep.values() if a in d and b in d]
        md = statistics.fmean(diffs)
        out["contrast"] = {"a": a, "b": b, "mean_diff": md, "n": len(diffs),
                           "n_a_lower": int(sum(x < 0 for x in diffs)), "n_equal": int(sum(x == 0 for x in diffs)),
                           "sign": "negative" if md < 0 else ("zero" if md == 0 else "positive")}
    return out


PLAN_OVERFIT_RULE = ("PLAN.md stop A item 5: the action loss with intact audio below that with ears exchanged on those "
                     "episodes; if not, training is not asked for. The plan gives no numeric margin; none is added here.")


def overfit_outcome(summary: dict) -> dict:
    """The plan's pre-written outcome of the overfit check, read from summarize_losses(rows, 'intact', 'swapped',
    'action_loss'): the mean over the episodes of (intact - exchanged) action loss, its sign, and whether the plan's
    condition (intact below exchanged) holds. Strictly below: a zero contrast is 'not below'."""
    c = summary.get("contrast")
    if c is None or summary.get("key") != "action_loss" or (c["a"], c["b"]) != ("intact", "swapped"):
        raise ValueError("needs the intact / swapped action-loss contrast")
    below = c["mean_diff"] < 0
    return {"rule": PLAN_OVERFIT_RULE, "mean_intact_minus_exchanged": c["mean_diff"], "sign": c["sign"],
            "episodes": c["n"], "episodes_intact_lower": c["n_a_lower"],
            "outcome": "intact below exchanged: training may be asked for" if below
            else "intact not below exchanged: training is not asked for (the plan's rule)",
            "intact_below_exchanged": bool(below)}


def parse_smi_time(s: str) -> float:
    """nvidia-smi --query-gpu=timestamp: 'YYYY/MM/DD HH:MM:SS.mmm' in the machine's local time (UTC on Vast.ai
    images, checked in RUN-stopa.md step 1)."""
    s = s.strip()
    dt = datetime.datetime.strptime(s, "%Y/%m/%d %H:%M:%S.%f")
    return dt.replace(tzinfo=datetime.timezone.utc).timestamp()


def gpu_util_window(rows: list, t0: float, t1: float) -> dict:
    """GPU utilisation samples (time, percent) inside [t0, t1]: count, mean, median, share of samples below 50 %."""
    v = [u for t, u in rows if t0 <= t <= t1]
    if not v:
        return {"n": 0}
    return {"n": len(v), "mean": statistics.fmean(v), "median": statistics.median(v),
            "share_below_50": sum(x < 50 for x in v) / len(v)}


def read_smi_csv(path) -> list:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for r in csv.reader(fh):
            if not r or r[0].startswith("timestamp"):
                continue
            try:
                rows.append((parse_smi_time(r[0]), float(r[1].strip().split()[0])))
            except (ValueError, IndexError):
                continue
    return rows


def fit_row(run_dir: Path, batch: int, warmup: int, expected_total=None) -> dict:
    """One run's line of the fit table, from its log and (when it trained) check2_steps.jsonl. A run that trained or
    ran out of memory without stop A's stopa_trainable.json (or with another trainable count than expected_total) is
    NOT_OURS: the hook did not load and the release was measured instead."""
    C.add_path(C.CHECK2_SRC)
    import check2_steplog as SL
    log = Path(str(run_dir) + ".log")
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    steps = run_dir / SL.STEPS_FILENAME
    row = {"run": run_dir.name, "batch": batch}
    oom = "CUDA out of memory" in text or "OutOfMemoryError" in text
    trained = steps.exists() and steps.stat().st_size > 0
    rep = trainable_of_run(run_dir)
    row["trainable_total"] = None if rep is None else rep.get("trainable_total")
    if (oom or trained) and (rep is None or (expected_total is not None and rep.get("trainable_total") != expected_total)):
        row["result"] = "NOT_OURS"
        row["why"] = ("no stopa_trainable.json: stop A's hook did not install" if rep is None else
                      f"trainable {rep.get('trainable_total')} != expected {expected_total}")
        return row
    if oom:
        row["result"] = "OOM"
    elif trained:
        recs = SL.read_jsonl(str(steps))
        s = SL.summarize(recs, warmup, batch)
        row.update(result="FITS", n_steps=s["n_steps"], final_peak=s["final_peak"], setup_peak=s["setup_peak"])
        if s.get("timed_steps"):
            row.update({k: s[k] for k in ("timed_steps", "timed_median_s", "timed_mean_s", "timed_min_s",
                                          "timed_max_s", "samples_per_s_at_median")})
            st = sorted((r for r in recs if r["event"] == "step_end"), key=lambda r: r["global_step"])
            smi = Path(str(run_dir) + ".nvidia-smi.csv")
            if smi.exists():
                row["gpu_util_timed"] = gpu_util_window(read_smi_csv(smi), st[warmup - 1]["time"] if warmup else
                                                        st[0]["time"], st[-1]["time"])
    else:
        row["result"] = "FAILED"
    return row


# ============================================================================================ model side
def compose(wnm3d_root: str, dry_run_log: str, extra: list | None = None):
    """Hydra config exactly as experiment.py gets it: the overrides of the launcher's DRY_RUN 'Command:' line (route
    A check 2's parser), plus extra overrides replacing same-key ones, then the release's apply_action_overrides."""
    C.add_path(C.CHECK2_SRC)
    import check2_keycheck as KC
    sys.path.insert(0, wnm3d_root)
    os.chdir(wnm3d_root)
    from hydra import compose as h_compose, initialize_config_dir
    from gammanav.vln.utils.action_args_override_utils import apply_action_overrides
    overrides = KC.overrides_from_dry_run(Path(dry_run_log).read_text(encoding="utf-8"))
    overrides = replace_overrides(overrides, extra or [])
    with initialize_config_dir(config_dir=os.path.join(wnm3d_root, "gammanav", "vln", "configs"), version_base=None):
        cfg = h_compose(config_name="conf", overrides=overrides)
    return apply_action_overrides(cfg), overrides


def replace_overrides(overrides: list, extra: list) -> list:
    """Overrides with each 'key=value' in extra replacing the one of the same key (or appended)."""
    keys = {e.split("=", 1)[0].lstrip("+") for e in extra}
    return [o for o in overrides if o.split("=", 1)[0].lstrip("+") not in keys] + list(extra)


class Harness:
    """The released model, dataset and collator, built once on one GPU."""

    def __init__(self, a, extra_overrides=None):
        import torch
        import torch.distributed as dist
        from types import SimpleNamespace
        from hydra.utils import instantiate
        self.torch = torch
        self.scfg = C.load_config(a.config)
        self.cfg, self.overrides = compose(a.wnm3d_root, a.dry_run_log, extra_overrides)
        if not dist.is_initialized():
            dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo",
                                    init_method="tcp://127.0.0.1:29531", rank=0, world_size=1)
        os.environ.setdefault("LOCAL_RANK", "0")
        from gammanav.vln.experiment.base import BaseExperiment
        t0 = time.time()
        self.model = BaseExperiment.create_model(object(), self.cfg, SimpleNamespace(output_dir=str(a.out)))
        self.t_build = time.time() - t0
        self.device = torch.device("cuda")
        self.dtype = getattr(torch, self.scfg["measure"]["param_dtype"])
        self.model.to(device=self.device, dtype=self.dtype)
        self.model.train()                  # the trainer's mode (the loss is the training forward's)
        import stopa_patch as P
        from gammanav.vln.data.dataset import lerobot as LR
        audio_dir = a.audio_dir or ((self.scfg["audio"].get("store") or {}).get("dir"))
        self.store = P.AudioStore(audio_dir, P.store_format(self.scfg)) if audio_dir else None
        if self.store is not None:
            P.install_data_hook(LR.LeRobotMixtureDataset, self.store, 0.0, 0, with_swapped=True)
        self.dataset = instantiate(self.cfg.train_dataset)
        self.collator = instantiate(self.cfg.data_collator)

    def key_of(self, index):
        ds, traj, step = self.dataset.sample_step(index)
        path = str(ds.dataset_path)
        cache = self.__dict__.setdefault("_keys", {})
        if path not in cache:
            cache[path] = {int(r["episode_index"]): r["key"] for r in C.converted_episodes(Path(path) / "meta")}
        return cache[path][int(traj)], int(step)

    def forward(self, items: list, seed: int) -> dict:
        torch = self.torch
        batch = self.collator(items)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with torch.no_grad():
            out = self.model(batch)
        return {k: v for k, v in out.items()}

    def forward_cond(self, item: dict, cond: str, seed: int) -> dict:
        """One sample under one condition (condition_item), with A5 (i)'s in-model zero set only for its forward."""
        branch = getattr(self.model.action_head, "stopa_audio", None)
        z = zero_feats_for(cond)
        if z and (branch is None or getattr(branch, "feat_projector", None) is None):
            raise RuntimeError(f"condition {cond} needs the feature projector (config audio.features)")
        if branch is not None:
            branch.zero_feats = z
        try:
            return self.forward([condition_item(item, cond)], seed)
        finally:
            if branch is not None:
                branch.zero_feats = False

    def action_block(self, items: list, seed: int):
        """The first action block the release's inference path returns for this batch (state reset first)."""
        torch = self.torch
        head = self.model.action_head
        head.current_start_frame, head.language = 0, None
        batch = self.collator(items)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.model.eval()
        try:
            with torch.no_grad():
                out = self.model.lazy_joint_video_action(batch)
        finally:
            self.model.train()
        return {k: v for k, v in out.items() if hasattr(v, "shape")}

    def install(self):
        import stopa_patch as P
        rep = P.install(self.model, self.scfg)
        self.model.to(device=self.device, dtype=self.dtype)
        self.model.train()
        return rep

    def load_trained(self, run_dir: Path) -> dict:
        """The trainable weights a stop A run saved (save_pretrained with save_lora_only), into the installed model.
        Every trainable parameter must be in the file and nothing else."""
        from safetensors.torch import load_file
        files = sorted(Path(run_dir).glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no safetensors in {run_dir}")
        sd = {}
        for f in files:
            sd.update(load_file(str(f)))
        want = {n for n, p in self.model.named_parameters() if p.requires_grad}
        if set(sd) != want:
            raise RuntimeError(f"saved keys differ from the trainable set: missing {sorted(want - set(sd))[:5]}, "
                               f"extra {sorted(set(sd) - want)[:5]}")
        res = self.model.load_state_dict(sd, strict=False)
        if res.unexpected_keys:
            raise RuntimeError(f"unexpected keys {res.unexpected_keys[:5]}")
        self.model.to(device=self.device, dtype=self.dtype)
        return {"files": [f.name for f in files], "n_tensors": len(sd)}

    def load_weights(self, path) -> dict:
        """One saved trainable file into the installed model, strictly (stopa_patch.load_trainable_strict)."""
        import stopa_patch as P
        rep = P.load_trainable_strict(self.model, path)
        self.model.to(device=self.device, dtype=self.dtype)
        return rep


def cmd_zeroinit(a) -> int:
    torch = __import__("torch")
    H = Harness(a)
    scfg = H.scfg
    n = int(scfg["measure"]["zeroinit_batch"])
    seed = int(scfg["measure"]["seed"])
    factor = float(scfg["measure"]["zeroinit_noise_factor"])
    idx = list(range(n))
    items = [H.dataset[i] for i in idx]
    rep = {"indices": idx, "samples": [H.key_of(i) for i in idx], "build_s": H.t_build, "overrides": H.overrides,
           "noise_factor": factor}
    released = [condition_item(it, "released") for it in items]
    # the released model twice on the same batch and seed first: the baseline that tells kernel noise from wiring
    rel_out = H.forward(released, seed)
    noise = compare_outputs(rel_out, H.forward(released, seed))
    rep["released_repeat_equal"] = noise["all_equal"]
    rep["released_repeat"] = noise
    try:
        rel_act = H.action_block(released, seed)
        act_noise = compare_outputs(rel_act, H.action_block(released, seed))
        rep["action_block_error"] = None
        rep["released_action_repeat_equal"] = act_noise["all_equal"]
    except Exception as exc:  # noqa: BLE001 - recorded; the loss comparison still stands, the lead decides
        rel_act, act_noise, rep["action_block_error"] = None, None, repr(exc)
    rep["trainable"] = H.install()
    intact = [condition_item(it, "intact") for it in items]
    loss_j = within_noise(rel_out, H.forward(intact, seed), noise, factor)
    rep["loss_compare"] = loss_j
    if rel_act is not None:
        rep["action_block_compare"] = within_noise(rel_act, H.action_block(intact, seed), act_noise, factor)
    # live checks: the audio path and the LoRA path each change the loss once given non-zero weights
    head = H.model.action_head
    core = __import__("stopa_patch").core_model(head)
    g = torch.Generator(device="cpu").manual_seed(seed)
    att = core.blocks[__import__("stopa_patch").audio_blocks(scfg)[0]].stopa_audio_attn   # first listed block
    saved = att.to_out.weight.detach().clone()
    with torch.no_grad():
        att.to_out.weight.copy_((torch.randn(saved.shape, generator=g) * 1e-2).to(saved))
    rep["live_audio"] = exceeds_noise(rel_out, H.forward(intact, seed), noise, factor)
    with torch.no_grad():
        att.to_out.weight.copy_(saved)
    lb = next(m for n_, m in head.model.named_modules() if n_.endswith("blocks.0.self_attn.q") and hasattr(m, "lora_B"))
    wB = lb.lora_B["default"].weight
    savedB = wB.detach().clone()
    with torch.no_grad():
        wB.copy_((torch.randn(savedB.shape, generator=g) * 1e-2).to(savedB))
    rep["live_lora"] = exceeds_noise(rel_out, H.forward(intact, seed), noise, factor)
    with torch.no_grad():
        wB.copy_(savedB)
    if getattr(head.stopa_audio, "feat_projector", None) is not None:
        # the training build (ours, recorded, not part of the pass rule): with a non-zero audio output projection,
        # zeroing the standardised features must move the loss, so the feature path is wired to the attention
        with torch.no_grad():
            att.to_out.weight.copy_((torch.randn(saved.shape, generator=g) * 1e-2).to(saved))
        try:
            with_f = H.forward(intact, seed)
            head.stopa_audio.zero_feats = True
            without_f = H.forward(intact, seed)
        finally:
            head.stopa_audio.zero_feats = False
            with torch.no_grad():
                att.to_out.weight.copy_(saved)
        rep["live_features_recorded_only"] = exceeds_noise(with_f, without_f, noise, factor)
    rep["restored_equal"] = within_noise(rel_out, H.forward(intact, seed), noise, factor)["pass"]
    ok = (loss_j["pass"] and rep["live_audio"] and rep["live_lora"] and rep["restored_equal"]
          and (rel_act is None or rep["action_block_compare"]["pass"]))
    rep["pass_loss_and_live"] = bool(ok)
    rep["action_block_compared"] = rel_act is not None
    C.write_json(Path(a.out) / "zeroinit.json", rep)
    print(f"zeroinit: released repeat bit-identical {noise['all_equal']} (mode: {loss_j['mode']}); "
          f"loss {loss_j['pass']}, action block "
          f"{str(rep['action_block_compare']['pass']) if rel_act is not None else 'NOT COMPARED: ' + str(rep['action_block_error'])}, "
          f"live audio {rep['live_audio']}, live LoRA {rep['live_lora']}, restored {rep['restored_equal']}")
    if not ok:
        return 2
    return 4 if rel_act is None else 0


def cmd_losses(a) -> int:
    extra = [f"interiorgs_data_root={a.data_root}"] if a.data_root else []
    H = Harness(a, extra)
    scfg = H.scfg
    seed = int(scfg["measure"]["seed"])
    meta = Path(a.data_root or H.cfg.interiorgs_data_root)
    if not meta.is_absolute():
        meta = Path(a.wnm3d_root) / meta
    keys = [r["key"] for r in C.converted_episodes(meta / "meta")]
    wanted = set(keys) if not a.episodes else {x for x in Path(a.episodes).read_text().split() if x}
    picks = pick_indices(lambda i: H.key_of(i), wanted, int(a.per_episode), int(a.max_scan))
    rep = {"overrides": H.overrides, "episodes": sorted(wanted), "per_episode": int(a.per_episode)}
    if a.trained and a.weights:
        raise SystemExit("give --trained or --weights, not both")
    if a.released:
        conds = ["released"]
    else:
        rep["trainable"] = H.install()
        rep["trained"] = H.load_trained(a.trained) if a.trained else None
        rep["weights"] = H.load_weights(a.weights) if a.weights else None
        conds = list(a.conditions.split(",")) if a.conditions else default_conditions(scfg)
        rep["report_only_conditions"] = [c for c in conds if c in REPORT_ONLY_CONDITIONS]
    rows = []
    out_path = Path(a.out) / "losses.jsonl"
    with open(out_path, "w", encoding="utf-8") as fh:
        for ep in sorted(picks):
            for i in picks[ep]:
                item = H.dataset[i]
                _, step = H.key_of(i)
                for c in conds:
                    o = H.forward_cond(item, c, seed + i)
                    r = {"episode": ep, "index": i, "step": step, "condition": c,
                         **{k: float(_np(o[k])) for k in LOSS_KEYS}}
                    rows.append(r)
                    fh.write(json.dumps(r) + "\n")
    rep["summary_action"] = summarize_losses(rows, "intact", "swapped", "action_loss")
    rep["summary_total"] = summarize_losses(rows, "intact", "swapped", "loss")
    if a.overfit_outcome:
        rep["plan_overfit_outcome"] = overfit_outcome(rep["summary_action"])
        print(json.dumps(rep["plan_overfit_outcome"]))
    C.write_json(Path(a.out) / "losses_summary.json", rep)
    print(json.dumps(rep["summary_action"].get("mean_over_episodes")), json.dumps(rep["summary_action"].get("contrast")))
    return 0


def cmd_fits(a) -> int:
    import stopa_patch as P
    scfg = C.load_config(a.config)
    expected = None if scfg["train_released_lora_extras"] else P.expected_trainable(scfg)["total"]
    rows = []
    for spec in a.runs:
        name, batch, warm = spec.split(":")
        if not (Path(a.runs_dir) / name).exists() and a.skip_missing:
            continue
        rows.append(fit_row(Path(a.runs_dir) / name, int(batch), int(warm), expected))
    C.write_json(Path(a.out), {"runs": rows, "expected_trainable_total": expected})
    for r in rows:
        fp = r.get("final_peak", {})
        print(r["run"], r["result"], "batch", r["batch"],
              "peak alloc GiB %.1f reserved GiB %.1f" % (fp.get("max_memory_allocated", 0) / 2**30,
                                                         fp.get("max_memory_reserved", 0) / 2**30) if fp else "",
              "median s %.2f" % r["timed_median_s"] if "timed_median_s" in r else "", r.get("why", ""))
    if any(r["result"] == "NOT_OURS" for r in rows):
        print("NOT_OURS: at least one run trained without stop A's change; its numbers are the release's (stop)")
        return 2
    return 0


def cmd_budget(a) -> int:
    """Exit 0: run the optional step; exit 1: skip it (too close to the hard stop)."""
    scfg = C.load_config(a.config)
    sch = scfg["schedule"]
    if a.step not in sch["budgets_min"]:
        raise SystemExit(f"unknown step {a.step!r}; known: {sorted(sch['budgets_min'])}")
    ok, left = enough_time(time.time(), a.stop_at, sch["budgets_min"][a.step], sch["reserve_min"])
    print(f"{'RUN' if ok else 'SKIP'} {a.step}: {left:.0f} min to the stop, needs {sch['budgets_min'][a.step]} "
          f"+ reserve {sch['reserve_min']}")
    return 0 if ok else 1


def cmd_adapter(a) -> int:
    from safetensors import safe_open
    import stopa_patch as P
    files = sorted(Path(a.run_dir).glob("*.safetensors"))
    groups, n_bytes, n_params = {}, 0, 0
    for f in files:
        n_bytes += f.stat().st_size
        with safe_open(str(f), "pt") as fh:
            for k in fh.keys():
                t = fh.get_slice(k)
                n = int(np.prod(t.get_shape()))
                g = P.group_of(k)
                groups[g] = groups.get(g, 0) + n
                n_params += n
    rep = {"files": [f.name for f in files], "bytes_on_disk": n_bytes, "parameters": n_params, "by_group": groups}
    C.write_json(Path(a.out), rep)
    print(json.dumps(rep))
    return 0 if files else 1


def cmd_preflight(a) -> int:
    """Every episode the run will sample, checked in the audio store before training (see stopa_runtime.restriction:
    the train ids of the config, or the overfit list given with --only, inside them)."""
    import stopa_patch as P
    import stopa_runtime as R
    scfg = C.load_config(a.config)
    audio_dir = a.audio_dir or ((scfg["audio"].get("store") or {}).get("dir"))
    if not audio_dir:
        raise SystemExit("no audio store: give --audio-dir or set audio.store.dir")
    store = P.AudioStore(audio_dir, P.store_format(scfg))
    only_env = R.read_ids(a.only) if a.only else None
    only, held = R.restriction(scfg, only_env)
    lengths, in_data = {}, set()
    for root in a.data_root:
        for r in C.converted_episodes(Path(root) / "meta"):
            in_data.add(r["key"])
            if r["key"] in lengths:
                raise SystemExit(f"episode {r['key']} is in two data roots")
            if only is None or r["key"] in only:
                lengths[r["key"]] = int(r["length"])
    if held is not None and set(lengths) & held:
        raise SystemExit(f"held-out episodes would be sampled: {sorted(set(lengths) & held)[:5]}")
    t0 = time.time()
    rep = P.preflight_store(store, lengths, **P.store_shapes(scfg))
    rep["seconds"] = time.time() - t0
    rep["config"] = scfg["_path"]
    rep["data_roots"] = list(a.data_root)
    rep["restricted_to"] = None if only is None else len(only)
    rep["restriction_ids_not_in_data"] = None if only is None else sorted(only - in_data)
    if a.out:
        C.write_json(Path(a.out), rep)
    print(f"preflight {'OK' if rep['ok'] else 'FAILED'}: {rep['n_episodes']} episodes, {rep['n_rows']} rows, "
          f"{len(rep['failures'])} failures, {rep['seconds']:.1f} s"
          + ("" if only is None else f"; {len(rep['restriction_ids_not_in_data'])} restricted ids not in the data"))
    for f_ in rep["failures"][:20]:
        print("  FAIL", f_["episode"], f_["why"])
    return 0 if rep["ok"] else 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def model_args(p):
        p.add_argument("--config", default=None)
        p.add_argument("--wnm3d-root", required=True)
        p.add_argument("--dry-run-log", required=True)
        p.add_argument("--audio-dir", default=None)
        p.add_argument("--out", required=True)

    z = sub.add_parser("zeroinit")
    model_args(z)
    l = sub.add_parser("losses")
    model_args(l)
    l.add_argument("--data-root", default=None, help="another converted dataset (item 6: development episodes)")
    l.add_argument("--episodes", default=None, help="file of Step 2 ids; default every episode of the dataset")
    l.add_argument("--per-episode", type=int, default=4)
    l.add_argument("--max-scan", type=int, default=200000)
    l.add_argument("--released", action="store_true", help="the released model only (item 6)")
    l.add_argument("--trained", default=None, help="a stop A run's output folder (its saved trainable weights)")
    l.add_argument("--weights", default=None, help="one saved trainable safetensors file, loaded strictly")
    l.add_argument("--conditions", default=None,
                   help="default intact,swapped,off (plus feats_zeroed,t1_zeroed with audio.features)")
    l.add_argument("--overfit-outcome", action="store_true", help="item 5: also write the plan's overfit outcome")
    f = sub.add_parser("fits")
    f.add_argument("--config", default=None)
    f.add_argument("--runs-dir", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--skip-missing", action="store_true", help="leave out listed runs that were skipped")
    f.add_argument("runs", nargs="+", help="name:batch:warmup")
    g = sub.add_parser("budget")
    g.add_argument("--config", default=None)
    g.add_argument("--step", required=True)
    g.add_argument("--stop-at", type=float, required=True, help="the hard stop, epoch seconds")
    d = sub.add_parser("adapter")
    d.add_argument("--run-dir", required=True)
    d.add_argument("--out", required=True)
    q = sub.add_parser("preflight")
    q.add_argument("--config", default=None)
    q.add_argument("--audio-dir", default=None, help="the audio store; default audio.store.dir of the config")
    q.add_argument("--data-root", action="append", required=True, help="a converted dataset (repeatable)")
    q.add_argument("--only", default=None, help="the overfit list (STOPA_ONLY_EPISODES of the run)")
    q.add_argument("--out", default=None, help="report json")
    a = ap.parse_args(argv)
    if getattr(a, "out", None) and a.cmd in ("zeroinit", "losses"):
        Path(a.out).mkdir(parents=True, exist_ok=False)
    return {"zeroinit": cmd_zeroinit, "losses": cmd_losses, "fits": cmd_fits, "adapter": cmd_adapter,
            "budget": cmd_budget, "preflight": cmd_preflight}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
