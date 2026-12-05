# Step 3: code layout and file formats

How the parts of this experiment's code fit together. Design and rules: `PLAN.md`. Run from `src/` with
`/opt/homebrew/bin/python3.11` on the Mac (tests, lists, dry passes) or the run environments on the rented machine.

## Stop C, the render diagnostic (PLAN section 6 "Stop C", S3-16; amendment 2026-12-05, change 2)

Values: `config-stopc.yaml`. How to run: `RUN-stopc.md`. Tests: `python3.11 -m unittest test_stopc_lib test_stopc_paths
test_stopc_start test_stopc_analyze` (made-up inputs; no RLR, no scene files).

| Part | File (`src/`) | Runs where |
|---|---|---|
| Pure parts: the occluded-step unit and Step 2's "correct" rule, the episode selection, the pooled share, the episode bootstrap, the stop rule and its combined reading, the R1 pick, the lateral rule and the ILD summary and reading | `stopc_lib.py`, `test_stopc_lib.py` | anywhere (numpy) |
| Path renders: the three variants (indirect on as Step 2, indirect off, S3-9's mesh rule as a wrapper of `geometry.build_scene_mesh`) through Step 2's `render_audio.render_episode` unchanged; the selection command; the first-N id and scene lists; the run folder's `.gitignore` (`init-run`) | `stopc_paths.py`, `test_stopc_paths.py` | render: Linux x86-64 (RLR), thread caps 1; the rest anywhere |
| R1 still scenes: 100 encoder-check R1 test scenes rendered through `still_scenes.py` with the variant's overrides; then the encoder check's `cue_table.py` unchanged | `stopc_r1.py` | pick: Mac; render: Linux x86-64 (RLR) |
| The reading: stop rule per render (fixed step set from the plain mesh, each render's own line of sight beside it), enclosed split, Step 2's line-of-sight measure, the batch re-render check, the R1 level-cue reading and the comparison with main-v1's cue table | `stopc_analyze.py`, `test_stopc_analyze.py` | machine and Mac |
| The planning lead's addition: enclosed source and line of sight at the start for stop B's 510 pool and 300 development episodes (GN-Bench's own frame map via route A's `frame_check_local.load_sim_functions`; Step 2's source, mesh and ray test) | `stopc_start.py`, `test_stopc_start.py` | lists: Mac; compute: Linux x86-64 (RLR) |

Reused, not copied: `../2026-11-26-step2-audio-check/src/` (`render_audio.py`, `export_poses.py`, `step2lib.py`,
`make_manifest.py`), `../2026-12-03-encoder-check/src/` (`still_scenes.py`, `common.py`, `cue_table.py`),
`../2026-11-29-scene-generator/src/` (`rlr_tracks.py`, via `still_scenes.py`),
`../2026-11-20-route-a-checks/src/check3/frame_check_local.py`, and `../../src/` (`rlr_binding.py`, `geometry.py`, `poses.py`,
`c3lib.py`).

### Run folder `results/stopc-v1/` (main checkout)
- `export/`: Step 2's pose export of the first 200 ids (`poses/` local; `videos/` deleted on the machine; `export_meta.json` committed).
- `paths/<variant>/`: one render per variant, Step 2's layout: `run_config.json` (with the variant, its RLR overrides and
  the configuration read back from the library), `preflight.json`, `episode_records.jsonl`, `timing.json` (committed);
  `episodes/<id>/{steps.jsonl, episode.json, brir_lengths.npy, mesh_rule.json}` and `clips/` (first 12 order positions
  only) local; `brirs.npy` deleted after each episode (`renders.keep_brirs`).
- `selection.json` (committed): the selected ids, their order positions, the scanned prefix's counts of counted occluded steps.
- `r1/<variant>/`: `scenes.jsonl` and `placements.jsonl` (copied in), `audio/`, `ground_truth/`, `cues/r1_cues.csv` (local);
  `render.jsonl`, `render_runs.jsonl`, `preflight.json`, `run_config.json` (committed).
- `summary.json` (committed): per render and step set the episodes, steps, correct steps, share, 95 % interval, outcome
  (candidates only), cue kinds and the enclosed split; the combined reading; the batch check; the R1 reading; the
  config's sha256, the command line, `REPO_COMMIT` and whether it was a dry pass (`--renders`, `--no-r1` and
  `--no-batch-check` refuse to write `summary.json` itself). `start/start_counts.json` carries the config's sha256 too.
  `summary_episode_table.csv` (local): per episode counts.
- `start/`: `start_counts.json` (committed: counts and the check against the export), `start_records.jsonl` (local).
- `env/`, `manifest.sha256` (committed), `steps.log` (local).

## Stop A (timed training step of the LoRA and audio set-up)

Run instructions: `RUN-stopa.md`. Values: `config-stopa.yaml`. Tests: `src/test_stopa.py` (Mac: a made-up model with the
release's block structure; machine: the same tests with real torch, then `stopa_measure.py zeroinit` on the real model).

**Files**

- `src/stopa_patch.py`: the change to the model. `install(model, cfg)` runs after the release has built the model and
  loaded the stage 3 weights: LoRA (`apply_lora`), then the audio modules (`install_audio`), then the freeze
  (`set_trainable`), and returns the trainable counts by group. Also the data side: `install_data_hook`,
  `AudioStore`, `drop_audio`, `rebalance_by_visibility`.
- `src/stopa_runtime.py` and `src/stopa_hook/sitecustomize.py`: how the change gets into WNM-3D's own training process
  without editing it. The released launcher runs unchanged; `PYTHONPATH` holds `stopa_hook/`, whose sitecustomize (route A
  check 2's pattern) waits for WNM-3D's experiment base module and its LeRobot dataset module, then wraps
  `BaseExperiment.create_model` (install the change, write `stopa_trainable.json`), `BaseExperiment.create_trainer`
  (save only trainable weights, route A check 2's step logger, the audio-use counter, the overfit time cap) and the
  mixture dataset (audio keys per sample, the sampling switch, the overfit episode restriction). Unlike check 2's hook,
  a failure here stops the run.
- `src/stopa_audio.py`: `order` (episode ids of a converted dataset), `render` (Step 2's renderer on stop A's order),
  `features` (windows, the provisional gain, E1 T1, 10 tokens per kept frame).
- `src/stopa_measure.py`: `zeroinit` (item 1), `losses` (items 5 and 6; with `--overfit-outcome`, the plan's
  pre-written overfit outcome, `overfit_outcome`: the sign of the mean intact minus ears-exchanged action loss, no margin of ours), `fits` (items 2 and 3), `adapter` (item 4).
- `src/stopa_common.py`: config loading (refuses without `plan_confirmed` or with a value left "pending"), paths of the
  reused code, batch key names.
- `src/stopa_episode_order.txt`: route A check 2's 46 converted episodes as Step 2 ids, in the converter's
  episode_index order (sha256 in the config). `src/stopa_overfit_episodes.txt`: the 8 overfit episodes,
  `numpy.random.default_rng(20261205).choice(46, 8, replace=False)` (all 46 come from one scene,
  0863_841785, so the 8 do too: a pick across scenes is not possible from these renders).

**Released (WNM-3D 7fe2d5f), called as is:** the launcher `scripts/train/wnm_3d_stage2.sh`; Hydra config, model build and
stage 3 load (`BaseExperiment.create_model`); `WANPolicyHead.add_lora_to_model` (peft `get_peft_model` with
`LoraConfig(r, lora_alpha, init_lora_weights=True, target_modules)`, then every parameter cast to float32); the trainer,
optimizer, loss, data pipeline, collator, DeepSpeed `zero2.json`; `save_model` with `save_lora_only` (parameters with
`requires_grad` only).

**Copied from the release with one line added:** `stopa_block_forward` is `CausalWanAttentionBlock.forward`
(`wan_video_dit_action_casual_chunk.py` lines 1589 to 1627) with the release's inner `cross_attn_ffn` inlined and
`x = self.stopa_audio_attn.add_to(x)` after the image+text cross-attention and before the feed-forward. It is bound to
each block instance (`types.MethodType`); the class is untouched.

**Reused from earlier experiments (imported):** Step 2's `render_audio.render_episode`, `load_source`, `preflight`,
`pending_values` and `step2lib.synthesize`; Step 2's `export_poses.py` (run as a command); the encoder check's
`run_features.E1Runner` (E1 at the pinned revision, T1 hook) and its config; route A check 2's `check2_steplog`
(`Check2StepLogger`, `summarize`) and `check2_keycheck.overrides_from_dry_run`; Step 2's `make_manifest.py`.

**Ours** (each also flagged in the config or the report):

- LoRA targets: q, k, v, o of the self-attention and of the image+text cross-attention in all 30 blocks, rank 128 (the
  planning lead's reading of S3-2, settled 2026-12-05; the released option is rank 4 with `ffn.0` and `ffn.2` and is not
  used), passed to the release's function as the 240 full module names, so no peft name-matching rule can widen it;
  after injection the wrapped set is checked to equal the asked set. `lora_alpha` = rank (scale 1).
- The freeze and the switch `train_released_lora_extras` (default false; the owner's decision): true also trains the
  state encoder, action encoder, action decoder and VGGT geometry adapter, as the released LoRA mode does.
- Audio modules (S3-3): `AudioProjector` (768 to 3072 to 3072, tanh GELU, plus a learned position embedding over the 10
  tokens); per block `AudioCrossAttention` (LayerNorm on the block's tokens, `to_q/to_k/to_v/to_out`, RMS norms on q and
  k, `scaled_dot_product_attention` with 24 heads, `to_out` weight and bias zero). Named `to_*` so no LoRA target can
  match them, and added after LoRA. **Known size (bears on O4):** 1,333,776,384 trainable parameters by the config (`expected_trainable`): LoRA
  188,743,680; projector 11,833,344; audio cross-attention 1,133,199,360 (30 x 4 x 3072 x 3072 plus biases and norms),
  so about 1.1 B in the audio cross-attention and **about 5.3 GB per save in float32** (2.7 GB in bfloat16). The
  machine's `stopa_trainable.json` counts the real model and must match.
- The audio path: the batch keys `stopa_audio_tokens` (B, 10, 768), `stopa_audio_present` (B,) and, in measurement
  only, `stopa_audio_tokens_swapped`. A wrapper around the action head's `forward` and `lazy_joint_video_action` pops
  them, projects the tokens and puts them on a context shared by the 30 audio cross-attentions; it is not cleared after
  the forward, because gradient checkpointing (non-reentrant) recomputes the blocks during backward. Without the keys
  the computation is the released one; in training a batch without them is an error (`require_audio`).
- O8 (a): `drop_audio(epoch, index, seed, 0.10)` zeroes the audio branch of a sample (present = 0), a pure function of
  its arguments, so the same in every loader worker and on a rerun; only when the dataset is in training mode.
- The data hook: after the release's `LeRobotMixtureDataset.__getitem__`, `sample_step(index)` is called again (a pure
  function of epoch, index and seed in training) to get the (dataset, trajectory, step) the release used; the tokens
  are row `step` of that episode's file, whose row count must equal the converted episode length.
- Sampling switch `sampling.mode`: `as_they_come` (the release's weights) or `rebalance_visibility` (visible and
  not-visible starts get half the probability each, the release's relative weights kept within each half; needs a
  visibility file). The overfit run's restriction zeroes the weights of every other episode.
- Audio (S3-4, S3-5, S3-7): Step 2's clip with 101 steps of the start pose's response before step 0 (Step 2's clip is
  sample-for-sample the part after the pre-roll; tested); a 10.08 s window per converted frame k (source frame 3k),
  ending after that frame's own 0.1 s step (`window_end: frame_step_end`; alternative `frame_start`); T1 per window (252
  frames), the oldest 2 dropped, mean over 10 bins of 25, newest last; ears exchanged before the encoder for the
  swapped tokens. Gain: provisional, S3-6's rule (99th percentile of the windows' two-ear RMS to -20 dBFS) on stop A's
  own windows, since stop D has not run.
- Measurements: the zero-init comparison is exact (bit-identical loss parts and action block; timing entries left
  out), plus two live checks; the loss conditions reuse one sample and one noise seed (`torch.manual_seed(seed +
  index)` before each forward); the model is cast to bfloat16 for measurement, as DeepSpeed's bf16 does in training
  (`recalled`).
- On the machine: thread caps raised to 8; the released `zero2`; an end step that stops the instance with the
  per-instance key (RUN-stopa.md section 2).

**Files written** (under the run folder `O`):

- `audio_tokens/<scene>_<trajectory>.npz`: `tokens` and `tokens_swapped`, float32 (n_kept_frames, 10, 768).
  `features_meta.json`: gain, per-episode window levels, timings, E1 load record.
- `render/`: Step 2's layout (`episodes/<id>/brirs.npy`, `steps.jsonl`, `clips/`, `episode_records.jsonl`), plus
  `run_config.json` and `timing.json`.
- `runs/<id>/stopa_trainable.json` (counts by group, expected counts), `stopa_sampling.json`, `stopa_audio_use.json`
  (forwards with and without audio, samples, samples dropped), `check2_steps.jsonl` (route A check 2's format),
  `stopa_time_cap.json` (overfit only); `runs/<id>.log` and `runs/<id>.nvidia-smi.csv`.
- `zeroinit/zeroinit.json`; `<name>/losses.jsonl` (one line per sample and condition: episode, index, step, condition,
  loss, action_loss, dynamics_loss) and `losses_summary.json` (per-episode means, the intact minus exchanged contrast);
  `fits.json`; `adapter.json`.