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
  STOPA_AUDIO_DIR    stopa_audio.py features output (required; under the training config, audio.store.dir may give
                     it instead, the environment winning)
  STOPA_ONLY_EPISODES  file of Step 2 ids; only these episodes are sampled (the overfit run)
  STOPA_TIME_CAP_MIN   minutes after the first step at which training stops and saves (the overfit run)
  STOPA_SAVE_EVERY     the training run (RUN-train.md section 7, ours): every this many optimizer steps, the trainable
                       weights (requires_grad parameters, as the release's save_lora_only) go to
                       OUTPUT_DIR/stopa_saves/step-<N>.safetensors; STOPA_SAVE_KEEP (default 2) newest are kept

The training build (config-train.yaml, amendment 2026-12-07): with train.train_ids_file set, the run samples only the
train ids (checked against their sha256) and never a held-out id, by the overfit restriction's mechanism (reweight's
'only'); an overfit list (STOPA_ONLY_EPISODES) must then lie inside the train ids. With store format 2, every episode
the run will sample is checked (stopa_patch.preflight_store) in the dataset's __init__, before the first step.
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


def restriction(cfg: dict, only_env: set | None):
    """The set of episodes a run may sample (None: all), and the held-out ids it must never sample (None: none named).
    Stop A's config: the overfit list or nothing, as before. With train.train_ids_file (ours, the training build): the
    train ids; an overfit list given beside them must lie inside them (so no run can train on an id outside the train
    file, and none on a held-out id)."""
    train, held = C.train_heldout_ids(cfg)
    if train is None:
        return only_env, None
    if only_env is not None:
        outside = sorted(only_env - train)
        if outside:
            raise ValueError(f"{len(outside)} episodes of the overfit list are not train ids, e.g. {outside[:5]}")
        return set(only_env), held
    return set(train), held


def half_weights(weights, keys, first: set, only: set | None) -> list:
    if only is None:
        raise ValueError("half_and_half needs the train ids")
    return [reweight(weights, keys, "as_they_come", None, half) for half in (only & first, only - first)]


def sampled_keys(keys, weights) -> list:
    return [k for k, w in zip(keys, weights) if w > 0]


def read_ids(path) -> set:
    return {x for x in Path(path).read_text(encoding="utf-8").split() if x}


def read_visibility(path) -> dict:
    """jsonl lines {"episode_id": ..., "visible_start": true/false}."""
    return {r["episode_id"]: bool(r["visible_start"]) for r in C.read_jsonl(path)}


def missing_of_halves(keys, first: set, only: set) -> list:
    return [(len(half - set(keys)), len(half)) for half in (only & first, only - first)]


def check_action_statistics(records: list, want: int, train: set) -> None:
    whole = {"limit": want, "episodes_in_folder": want, "episodes_used": want}
    got = [None if r is None else {k: r[k] for k in whole} for r in records]
    if got != [whole] or len(train) != want:
        raise RuntimeError(f"the action statistics were made from {got}, not from all {want} episodes ({len(train)} train ids)")


# ============================================================================================ hooks
def on_sharded(module) -> None:
    if config().get("action_statistics"):
        import stopa_patch as P
        P.install_statistics_record(module.ShardedLeRobotSingleActionChunkDatasetInteriorGS)
        _say("action statistics: made anew in every run, their episodes counted")


def on_lerobot(module) -> None:
    import stopa_patch as P
    cfg = config()
    cls = module.LeRobotMixtureDataset
    fmt = P.store_format(cfg)
    audio_dir = os.environ.get("STOPA_AUDIO_DIR") or ((cfg["audio"].get("store") or {}).get("dir"))
    if not audio_dir:
        raise RuntimeError("no audio store: STOPA_AUDIO_DIR is not set and the config has no audio.store.dir")
    store = P.AudioStore(audio_dir, fmt)
    windows_dir = os.environ.get("STOPA_WINDOWS_DIR")
    if windows_dir:
        import dagger_data as DD
        if "windows" not in cfg or cfg["sampling"]["mode"] != "as_they_come" or fmt != 2:
            raise RuntimeError("STOPA_WINDOWS_DIR needs a config with a windows block, as_they_come and store format 2")
    mode = cfg["sampling"]["mode"]
    only_path = os.environ.get("STOPA_ONLY_EPISODES")
    if only_path:
        C.check_overfit_file(cfg, only_path)       # the chosen split's overfit_ids.txt when overfit.episodes_file: split
    only_env = read_ids(only_path) if only_path else None
    only, held = restriction(cfg, only_env)
    P.install_data_hook(cls, DD.TwoStores(store) if windows_dir else store, float(cfg["audio"]["drop_rate"]),
                        int(cfg["audio"]["drop_seed"]), heldout=held)
    vis = read_visibility(cfg["sampling"]["visibility_file"]) if mode == "rebalance_visibility" else None
    first = None
    if mode == "half_and_half":
        first = C.checked_ids(cfg["sampling"]["half_ids_file"], cfg["sampling"]["half_ids_sha256"], "half ids")
        P.install_half_draw(cls)
    orig_init = cls.__init__

    def __init__(self, *a, **k):
        orig_init(self, *a, **k)
        report, to_check = [], {}
        out = os.environ.get("OUTPUT_DIR")
        if cfg.get("action_statistics"):
            records = [getattr(ds, "_stopa_statistics", None) for ds in self.datasets]
            if out:
                C.write_json(Path(out) / "stopa_action_statistics.json", records)
            check_action_statistics(records, cfg["action_statistics"]["max_episodes"], C.train_heldout_ids(cfg)[0])
            _say(f"action statistics from all {records[0]['episodes_used']} episodes")
        if first is not None and len(self.datasets) != 1:
            raise RuntimeError(f"half_and_half needs one converted dataset, got {len(self.datasets)}")
        for i, ds in enumerate(self.datasets):
            windows = bool(windows_dir) and DD.is_windows(ds.dataset_path)
            keys = [r["key"] for r in DD.window_rows(ds.dataset_path)] if windows else episode_keys_of(ds)
            before = np.asarray(self._trajectory_sampling_weights[i], dtype=np.float64)
            if first is not None and any(n for n, _ in missing_of_halves(keys, first, only)):
                raise RuntimeError(f"half_and_half: episodes of the halves that are not in {ds.dataset_path} (missing, listed): {missing_of_halves(keys, first, only)}")
            halves = half_weights(before, keys, first, only) if first is not None else None
            after = reweight(before, keys, mode, vis, only) if halves is None else (halves[0] + halves[1]) / 2
            self._trajectory_sampling_weights[i] = after
            sampled = sampled_keys(keys, after)
            if held is not None and set(sampled) & held:
                raise RuntimeError(f"held-out episodes would be sampled: {sorted(set(sampled) & held)[:5]}")
            if fmt == 2 and not windows:
                lengths = {r["key"]: int(r["length"])
                           for r in C.converted_episodes(Path(ds.dataset_path) / "meta")}
                to_check.update({k_: lengths[k_] for k_ in sampled})
            report.append({"dataset": str(ds.dataset_path), "n_trajectories": len(keys),
                           "n_sampled": len(sampled), "mode": mode,
                           "only": (sorted(only) if only_env is not None else len(only)) if only else None})
            if held is not None:
                report[-1]["n_heldout_named"] = len(held)
            if halves is not None:
                names = [int(t) for t in ds.trajectory_ids]
                self._stopa_halves = {"weights": halves, "trajectories": [set(sampled_keys(names, h)) for h in halves]}
                report[-1]["n_sampled_by_half"] = [len(t) for t in self._stopa_halves["trajectories"]]
        if windows_dir:
            report.append(DD.join(self, cfg, windows_dir))
        _say(f"sampling: {report}")
        if out:
            C.write_json(Path(out) / "stopa_sampling.json", report)
        if fmt == 2:
            t0 = time.time()
            pf = P.preflight_store(store, to_check, **P.store_shapes(cfg))
            pf["seconds"] = time.time() - t0
            if out:
                C.write_json(Path(out) / "stopa_preflight.json", pf)
            if not pf["ok"]:
                raise RuntimeError(f"audio store preflight failed on {len(pf['failures'])} of {pf['n_episodes']} "
                                   f"episodes, e.g. {pf['failures'][:3]}")
            _say(f"preflight ok: {pf['n_episodes']} episodes, {pf['n_rows']} rows, {pf['seconds']:.1f} s")

    if windows_dir:
        released = cls.from_mixture_spec.__func__
        cls.from_mixture_spec = classmethod(
            lambda c, mixture_spec, *a, **k: released(c, DD.add_source(mixture_spec, windows_dir), *a, **k))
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
        every = os.environ.get("STOPA_SAVE_EVERY")
        if every:
            trainer.add_callback(make_save_callback(trainer.model, int(every), int(os.environ.get("STOPA_SAVE_KEEP", "2"))))
        _say("step logger attached; save_lora_only=%s; time cap %s min; save every %s steps"
             % (trainer.base_cfg.save_lora_only, cap, every))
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


def trainable_state(model) -> dict:
    """The parameters with requires_grad, by name, as CPU tensors (what base.py's save_model keeps with
    save_lora_only, as create_trainer's note above says)."""
    return {n: p.detach().to("cpu").contiguous() for n, p in model.named_parameters() if p.requires_grad}


def save_trainable(model, path) -> int:
    """Writes the trainable state to path through a temporary file and a rename (a crash mid-write leaves no partial
    file under the final name), with stopa_patch.trainable_metadata (the S2 stats sha256 and train.split, checked by
    stopa_patch.load_trainable_strict). Returns the number of tensors."""
    from safetensors.torch import save_file
    import stopa_patch as P
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    sd = trainable_state(model)
    save_file(sd, str(tmp), metadata=P.trainable_metadata(model))
    os.replace(tmp, path)
    return len(sd)


def prune_saves(folder, keep: int) -> list:
    """Deletes all but the keep newest step-<N>.safetensors (by N); returns the deleted names."""
    saves = sorted(Path(folder).glob("step-*.safetensors"), key=lambda p: int(p.stem.split("-", 1)[1]))
    gone = saves[:-keep] if keep > 0 else saves
    for p in gone:
        p.unlink()
    return [p.name for p in gone]


def make_save_callback(model, every: int, keep: int, saver=save_trainable):
    """The training run's periodic save (ours, RUN-train.md section 7): at each optimizer step that is a multiple of
    every, the trainable weights (bf16, as trained) go to <output_dir>/stopa_saves/step-<N>.safetensors and only the
    keep newest stay; a line per save in stopa_saves/saves.jsonl. No optimizer state, scheduler position or RNG state is
    saved (see RUN-train.md, "Restart")."""
    from transformers import TrainerCallback
    if every < 1 or keep < 1:
        raise ValueError("every and keep must be at least 1")

    class PeriodicSave(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            step = int(state.global_step)
            if step > 0 and step % every == 0:
                folder = Path(args.output_dir) / "stopa_saves"
                t0 = time.time()
                n = saver(model, folder / f"step-{step}.safetensors")
                gone = prune_saves(folder, keep)
                rec = {"step": step, "n_tensors": n, "seconds": time.time() - t0, "deleted": gone,
                       "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                with open(folder / "saves.jsonl", "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                _say(f"saved trainable weights at step {step} ({n} tensors)")
            return control

    return PeriodicSave()


def audio_use_record(action_head) -> dict:
    """stopa_audio_use.json: the counts, plus (PR #186 review) the dtype and device of the T1 tokens and the features
    as they reached the first forward with audio (first_batch_inputs; None if no forward had audio)."""
    b = action_head.stopa_audio
    rec = dict(b.counts)
    rec["first_batch_inputs"] = b.first_inputs
    return rec


def make_audio_use_callback(action_head):
    """Writes stopa_audio_use.json at the end: forwards with and without audio keys, and samples with the audio
    branch dropped (O8 (a)), counted by the action head wrapper."""
    from transformers import TrainerCallback

    class AudioUse(TrainerCallback):
        def on_train_end(self, args, state, control, **kw):
            C.write_json(Path(args.output_dir) / "stopa_audio_use.json", audio_use_record(action_head))

    return AudioUse()
