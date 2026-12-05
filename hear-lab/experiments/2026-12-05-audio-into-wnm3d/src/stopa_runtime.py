"""What stop A's start-up hook (stopa_hook/sitecustomize.py) does inside WNM-3D's own training process. Ours.

The released launcher (scripts/train/wnm_3d_stage2.sh, unchanged) starts experiment.py through torch.distributed.run;
PYTHONPATH holds stopa_hook/, so Python imports its sitecustomize at start-up in every process. In the training
process (LOCAL_RANK set) it waits for three WNM-3D modules to be imported and then calls, once each:

- on_base(module): wraps BaseExperiment.create_model (after the release has built the model and loaded the stage 3
  weights, stopa_patch.install adds LoRA, the audio modules and the freeze, and writes stopa_trainable.json) and
  BaseExperiment.create_trainer (after it: save only the trainable weights when asked, add route A check 2's step
  logger, the audio-use counter and the time cap);
- on_lerobot(module): stopa_patch.install_data_hook on LeRobotMixtureDataset, and the sampling switch and the
  episode restriction on its trajectory sampling weights.

Unlike check 2's hook, every failure here stops the run: a run that silently trains the released model would be timed
as ours. Settings come from the environment (RUN-stopa.md sets them):
  STOPA_CONFIG       config-stopa.yaml (required)
  STOPA_AUDIO_DIR    stopa_audio.py features output (required)
  STOPA_ONLY_EPISODES  file of Step 2 ids; only these episodes are sampled (the overfit run)
  STOPA_TIME_CAP_MIN   minutes after the first step at which training stops and saves (the overfit run)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import stopa_common as C


def _say(msg: str) -> None:
    sys.stderr.write("[stopa] " + msg + "\n")
    sys.stderr.flush()


_CFG = None


def config() -> dict:
    global _CFG
    if _CFG is None:
        p = os.environ.get("STOPA_CONFIG")
        if not p:
            raise RuntimeError("STOPA_CONFIG is not set")
        _CFG = C.load_config(p)
    return _CFG


# ============================================================================================ sampling
def episode_keys_of(dataset) -> list:
    """Step 2 id of each trajectory of a single dataset, in dataset.trajectory_ids order."""
    rows = {int(r["episode_index"]): r["key"] for r in C.converted_episodes(Path(dataset.dataset_path) / "meta")}
    return [rows[int(t)] for t in dataset.trajectory_ids]


def reweight(weights, keys, mode: str, visible: dict | None = None, only: set | None = None) -> np.ndarray:
    """The sampling switch (ours): 'as_they_come' keeps the release's weights; 'rebalance_visibility' gives visible and
    not-visible starts half the probability each (stopa_patch.rebalance_by_visibility). 'only' (the overfit run) then
    zeroes every episode not in it."""
    import stopa_patch as P
    w = np.asarray(weights, dtype=np.float64).copy()
    if mode == "rebalance_visibility":
        if visible is None:
            raise ValueError("rebalance_visibility needs the visibility file")
        missing = [k for k in keys if k not in visible]
        if missing:
            raise ValueError(f"no visibility for {missing[:5]}")
        w = P.rebalance_by_visibility(w, [bool(visible[k]) for k in keys])
    elif mode != "as_they_come":
        raise ValueError(f"unknown sampling mode {mode!r}")
    if only is not None:
        mask = np.array([k in only for k in keys])
        if not mask.any():
            raise ValueError("none of the requested episodes is in this dataset")
        w = np.where(mask, w, 0.0)
    if w.sum() <= 0:
        raise ValueError("all sampling weights are zero")
    return w / w.sum()


def read_ids(path) -> set:
    return {x for x in Path(path).read_text(encoding="utf-8").split() if x}


def read_visibility(path) -> dict:
    """jsonl lines {"episode_id": ..., "visible_start": true/false}."""
    return {r["episode_id"]: bool(r["visible_start"]) for r in C.read_jsonl(path)}


# ============================================================================================ hooks
def on_lerobot(module) -> None:
    import stopa_patch as P
    cfg = config()
    cls = module.LeRobotMixtureDataset
    store = P.AudioStore(os.environ["STOPA_AUDIO_DIR"])
    P.install_data_hook(cls, store, float(cfg["audio"]["drop_rate"]), int(cfg["audio"]["drop_seed"]))
    mode = cfg["sampling"]["mode"]
    only = read_ids(os.environ["STOPA_ONLY_EPISODES"]) if os.environ.get("STOPA_ONLY_EPISODES") else None
    vis = read_visibility(cfg["sampling"]["visibility_file"]) if mode == "rebalance_visibility" else None
    orig_init = cls.__init__

    def __init__(self, *a, **k):
        orig_init(self, *a, **k)
        report = []
        for i, ds in enumerate(self.datasets):
            keys = episode_keys_of(ds)
            before = np.asarray(self._trajectory_sampling_weights[i], dtype=np.float64)
            after = reweight(before, keys, mode, vis, only)
            self._trajectory_sampling_weights[i] = after
            report.append({"dataset": str(ds.dataset_path), "n_trajectories": len(keys),
                           "n_sampled": int((after > 0).sum()), "mode": mode, "only": sorted(only) if only else None})
        _say(f"sampling: {report}")
        out = os.environ.get("OUTPUT_DIR")
        if out:
            C.write_json(Path(out) / "stopa_sampling.json", report)

    cls.__init__ = __init__
    _say(f"data hook installed on {cls.__name__} (drop rate {cfg['audio']['drop_rate']}, sampling {mode})")


def on_base(module) -> None:
    cls = module.BaseExperiment
    orig_create_model = cls.create_model
    orig_create_trainer = cls.create_trainer

    def create_model(self, cfg_h, training_args):
        import stopa_patch as P
        model = orig_create_model(self, cfg_h, training_args)
        if cfg_h.pretrained_model_path is None:
            raise RuntimeError("stop A starts from the stage 3 weights; pretrained_model_path is not set")
        if getattr(model.action_head.config, "defer_lora_injection", False):
            raise RuntimeError("the released LoRA path is on (defer_lora_injection); stop A adds its own LoRA")
        rep = P.install(model, config())
        rep["expected_from_config"] = P.expected_trainable(config())
        C.write_json(Path(training_args.output_dir) / "stopa_trainable.json", rep)
        _say(f"installed: {rep['trainable_by_group']} total {rep['trainable_total']}")
        P.require_audio(model.action_head, True)
        return model

    def create_trainer(self, *a, **k):
        trainer = orig_create_trainer(self, *a, **k)
        cfg = config()
        if cfg["train"]["save_trainable_only"]:
            trainer.base_cfg.save_lora_only = True     # base.py save_model: only parameters with requires_grad
        C.add_path(C.CHECK2_SRC)
        from check2_steplog import Check2StepLogger
        trainer.add_callback(Check2StepLogger())
        trainer.add_callback(make_audio_use_callback(trainer.model.action_head))
        cap = os.environ.get("STOPA_TIME_CAP_MIN")
        if cap:
            trainer.add_callback(make_time_cap_callback(float(cap) * 60.0))
        _say("step logger attached; save_lora_only=%s; time cap %s min" % (trainer.base_cfg.save_lora_only, cap))
        return trainer

    cls.create_model = create_model
    cls.create_trainer = create_trainer
    _say("BaseExperiment wrapped")


def make_time_cap_callback(cap_s: float, clock=time.time):
    """Stops training (the trainer then saves as at a normal end) once cap_s seconds have passed since the first
    optimizer step ended, so model loading is not counted against the overfit run's 30 minutes."""
    from transformers import TrainerCallback

    class TimeCap(TrainerCallback):
        def __init__(self):
            self.t0 = None
            self.stopped_at = None

        def on_step_end(self, args, state, control, **kw):
            now = clock()
            if self.t0 is None:
                self.t0 = now
            elif now - self.t0 >= cap_s and self.stopped_at is None:
                control.should_training_stop = True
                self.stopped_at = int(state.global_step)
                _say(f"time cap reached at step {state.global_step}")
                C.write_json(Path(args.output_dir) / "stopa_time_cap.json",
                             {"cap_s": cap_s, "stopped_at_step": self.stopped_at, "elapsed_s": now - self.t0})
            return control

    return TimeCap()


def make_audio_use_callback(action_head):
    """Writes stopa_audio_use.json at the end: forwards with and without audio keys, and samples with the audio
    branch dropped (O8 (a)), counted by the action head wrapper."""
    from transformers import TrainerCallback

    class AudioUse(TrainerCallback):
        def on_train_end(self, args, state, control, **kw):
            C.write_json(Path(args.output_dir) / "stopa_audio_use.json", dict(action_head.stopa_audio.counts))

    return AudioUse()
