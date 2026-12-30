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
  a failure here stops the run; in a training process (`LOCAL_RANK` set) with `STOPA_CONFIG` empty, or with a
  target module imported before the hook, it ends the process at start-up (`os._exit(3)`, since Python's site module
  would swallow an exception raised from sitecustomize).
- `src/stopa_audio.py`: `order` (episode ids of a converted dataset), `render` (Step 2's renderer on stop A's order),
  `features` (windows, the provisional gain, E1 T1, 10 tokens per kept frame).
- `src/stopa_measure.py`: `zeroinit` (item 1), `losses` (items 5 and 6; with `--overfit-outcome`, the plan's
  pre-written overfit outcome, `overfit_outcome`: the sign of the mean intact minus ears-exchanged action loss, no margin of ours), `fits` (items 2 and 3; refuses a run without stop A's `stopa_trainable.json` or with another trainable count), `adapter` (item 4), `budget` (the time guard before each optional step).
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
  after injection the wrapped set is checked to equal the asked set. `lora_alpha` = rank = 128 (scale 1), TalkVerse's value (Sec. 4.1.4).
- The freeze and the switch `train_released_lora_extras`: false (frozen) by the owner's decision of 2026-12-05 (PLAN
  amendment "owner decisions on S3-3 and S3-2"); true would also train the state encoder, action encoder, action
  decoder and VGGT geometry adapter, as the released LoRA mode does.
- Audio modules (S3-3): `AudioProjector` (768 to 3072 to 3072, tanh GELU, plus a learned position embedding over the 10
  tokens); `AudioCrossAttention` (LayerNorm on the block's tokens, `to_q/to_k/to_v/to_out`, RMS norms on q and k,
  `scaled_dot_product_attention` with 24 heads, `to_out` weight and bias zero) in the blocks of
  `audio.cross_attn.blocks` only (`audio_blocks`): TalkVerse's 11 of 30, {0, 3, 6, ..., 27, 29}, full width (arXiv
  2512.14938 Sec. 5.1 and Table 3; the owner's decision of 2026-12-05); the other 19 blocks keep the released forward
  untouched, and `install` checks the installed set equals the listed one. The zero-initialised output is stated by
  MusicInfuser (arXiv 2503.14505) and by TalkVerse's paper (Sec. 4.1.4), but TalkVerse's released 5B config does not
  apply it (`zero_init = False`); kept here because stop A's step-0 check needs it. Named `to_*` so no LoRA target
  can match them, and added after LoRA. **Known size (bears on O4):** 616,083,456 trainable parameters by the config
  (`expected_trainable`): LoRA 188,743,680; projector 11,833,344; audio cross-attention 11 x 37,773,312 = 415,506,432
  (4 x 3072 x 3072 plus biases and norms per block), so **about 2.5 GB per save in float32** (1.2 GB in bfloat16); with
  all 30 blocks it was 1,333,776,384 and 5.3 GB. The machine's `stopa_trainable.json` counts the real model and must
  match. **This bears on the 48 GB question** (PLAN section 8 assumed the trainable part and its Adam state were "small
  next to" the model): with float32 master weights, gradients and two Adam moments, about 16 bytes per trainable
  parameter, the optimizer side is about 9.9 GB (about 21 GB with 30 blocks) on top of the 11.2 GB bf16 backbone and the
  activations (`speculative` arithmetic; ZeRO-2 on one GPU shards nothing), so item 2's peak memory decides it.
- Not the release's deferred LoRA branch (the stop B amendment named `defer_lora_injection=true`): the hook refuses that
  flag and injects its own LoRA after the stage 3 load, with the same ordering (load, then LoRA), its own 240-name target
  list, and no automatic re-unfreeze of the extras (that is `train_released_lora_extras`). Written into the PLAN
  (amendment "owner decisions on S3-3 and S3-2"). `lora_alpha` 128 is TalkVerse's (Sec. 4.1.4, rank 128, alpha 128).
- The audio path: the batch keys `stopa_audio_tokens` (B, 10, 768), `stopa_audio_present` (B,) and, in measurement
  only, `stopa_audio_tokens_swapped`. A wrapper around the action head's `forward` and `lazy_joint_video_action` pops
  them, projects the tokens and puts them on a context shared by the 11 audio cross-attentions (the listed blocks); it is not cleared after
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
- Measurements: the zero-init check runs the released forward (and action block) twice first and records
  `released_repeat_equal`; if the repeat is bit-identical the installed model must be bit-identical too (timing entries
  left out), else every compared value may differ by at most `measure.zeroinit_noise_factor` (2, ours, fixed before
  the run) times the repeat's own largest difference (`within_noise`), and the two live checks must move the loss by
  more than that (`exceeds_noise`); the loss conditions reuse one sample and one noise seed (`torch.manual_seed(seed +
  index)` before each forward); the model is cast to bfloat16 for measurement, as DeepSpeed's bf16 does in training
  (`recalled`).
- On the machine: thread caps raised to 8 for training and 1 per render worker; the released `zero2`; an end step that
  stops the instance with the per-instance key, retried until it succeeds, at the hard stop or 45 minutes after
  `WORK_DONE`, `SETUP_FAILED` or `RUN_FAILED` (RUN-stopa.md section 2); every block under a trap that writes the
  manifest and the failure marker; the decisive measurements first and the optional ones behind `stopa_measure.py
  budget` (`schedule` in the config; RUN-stopa.md "Time" and section 7); the timed run at the training batch capped at
  35 minutes so it cannot eat the overfit check.
- One audio window per training sample, ending at the observation end (frame t, the sample's first target frame):
  this matches inference (S3-4: the audio is refreshed once per query). From the release at 7fe2d5f
  (AH = `wan_flow_matching_action_tf.py`, DiT = `wan_video_dit_action_casual_chunk.py`, LS = `lerobot_sharded.py`,
  SV = `scripts/inference/wnm_3d_server.py`): training is not teacher forcing (no `clean_x` is passed, DiT 2240, AH
  1400 and 1413). One sample is a clean history (33 frames spread evenly over [0..t], LS 217, as VGGT tokens) and frame t
  as the start frame, then 4 noised blocks (video and 8 actions each) with independent noise levels (diffusion forcing,
  AH 1298); block k attends to the history and to the noisy video and action tokens up to its own end (DiT 925 to 1028).
  At inference the layout is the same: history up to the current frame, the target clip is the current frame repeated
  (SV 425 to 447), all 4 blocks are denoised together from pure noise at one shared level (AH 1898), and the server
  executes block 1's 8 actions and replans (AH 2013, SV 508 to 513). The loss weights the blocks equally (a plain mean
  over action tokens, AH 1461 to 1468; only the sampled noise level's weight differs). So blocks 2 to 4 are predicted
  futures in both training and inference, and neither has audio after t; per-block windows (block k given the window
  ending at t+8k) would leak future audio into training that inference never has, and are not built.
- A release fact, not ours: the state tokens differ between training and inference in the release itself. In training
  block k's state token is the ground-truth pose at t+8k, a future pose (LS 200, `state_delta` = k x 8); at inference
  the server sends the current pose and it is copied to all 4 blocks (AH 1817).
- Note for stop E: `window_end: frame_step_end` includes the 0.1 s heard at the kept pose itself, so the closed-loop
  render must simulate that step at the new pose before the query, or training and inference windows differ by one step.

**Files written** (under the run folder `O`):

- `audio_tokens/<scene>_<trajectory>.npz`: `tokens` and `tokens_swapped`, float32 (n_kept_frames, 10, 768).
  `features_meta.json`: gain, per-episode window levels, timings, E1 load record.
- `render/`: Step 2's layout (`episodes/<id>/brirs.npy`, `steps.jsonl`, `clips/`, `episode_records.jsonl`), plus
  `run_config.json` and `timing.json`.
- `runs/<id>/stopa_trainable.json` (counts by group, expected counts), `stopa_sampling.json`, `stopa_audio_use.json`
  (forwards with and without audio, samples, samples dropped), `check2_steps.jsonl` (route A check 2's format),
  `stopa_time_cap.json` (when a time cap stopped the run: the overfit, or the timed run at the training batch);
  `runs/<id>.log` and `runs/<id>.nvidia-smi.csv`; `fits.txt` (one RESULT line per trial); `training_batch.txt`.
- `steps.log` (every step's start, the guard's RUN or SKIP lines, failures), the markers `SETUP_DONE`,
  `DECISIVE_DONE`, `WORK_DONE`, `SETUP_FAILED`, `RUN_FAILED`, `blocks/*.log`, `endstep.log`,
  `env/config-stopa.sha256`, `env/*-pins.txt`.
- `zeroinit/zeroinit.json`; `<name>/losses.jsonl` (one line per sample and condition: episode, index, step, condition,
  loss, action_loss, dynamics_loss) and `losses_summary.json` (per-episode means, the intact minus exchanged contrast);
  `fits.json`; `adapter.json`.

## Training build: the second input stream (PLAN amendment "2026-12-07: audio input and the M2 reading", Part A)

Values: `config-train.yaml` (config-stopa.yaml's schema plus the keys below; config-stopa.yaml is unchanged and stop E
still pins it). Tests: `src/test_train_model.py` on the Mac's made-up model of `test_stopa.py`. Nothing here was run on
the real model or real data; the counts are arithmetic from the config.

**What changes, only when the config has `audio.features`** (without it every function is stop A's, tested):

- **Second projector (A2, F2):** `stopa_patch.FeatureProjector`, AudioProjector's form (192 to hidden to 3072, tanh
  GELU, its own learned position embedding over 10 tokens), registered as `stopa_audio.feat_projector`, group
  `audio_feature_projector`: (192 x 3072 + 3072) + (3072 x 3072 + 3072) + 10 x 3072 = 10,063,872 parameters; the
  trainable total becomes 626,147,328 (`expected_trainable`, asserted in a test against `config-train.yaml`). Made last
  in `install_audio` (ours), so every stop A module draws the same initial values as without it (tested).
- **S2 inside the model:** float32 buffers `mean` and `std` (192,), read from `audio.features.standardize.stats_file`
  (JSON `{"mean": [192 values], "std": [192 values]}`, the format is ours), refused unless its sha256 equals
  `stats_sha256`; a std below `min_std` (1e-8) is set to 1 as `readout.Standardizer` does
  (`../2026-12-03-encoder-check/src/readout.py` line 201). Applied as (x - mean) / std to the RAW features before the
  MLP. The buffers are not saved (`persistent=False`) and are rebuilt from the config at every install; they stay
  float32 when the model is cast to bf16 (restored from the file's float64 values, ours). The batch and the wire carry
  the raw features, float32 in the store, on the wire and in M0's Harness; in training they may reach the model
  already rounded to bf16 (recalled, not checked: HF Trainer's `_prepare_input` under DeepSpeed), so the dtype and
  device of the first batch's T1 tokens and features are written to `stopa_audio_use.json` (`first_batch_inputs`); the
  standardisation itself is unchanged. `feature_stats` also refuses a stats file whose own `train_ids_sha256` differs
  from the resolved `train.train_ids_sha256` (PR #186 review; a config naming no train ids, the Mac's small ones,
  records "not checked").
- **Audio context:** `cat([T1's 10 projected tokens, the features' 10 projected tokens], dim=1)`, 20 tokens, into the
  unchanged `AudioCrossAttention`. `present` = 0 still zeroes the whole branch (both streams). Zero-initialisation
  holds by construction (the output projection is zero): bit-identical to no audio at step 0 for any finite features,
  ILD-sized values such as 60 included (tested on the made-up model; the real model's re-check is A4's, by
  `stopa_measure.py zeroinit`).
- **Refusals:** with features configured, a batch with T1 tokens but no features is an error whatever `require` says,
  and features without tokens are an error; without features configured, a batch carrying features is refused (ours:
  otherwise they would pass to the release unread).
- **Batch keys** (`stopa_common`): `stopa_audio_feats` (B, 10, 192), and in measurement `stopa_audio_feats_swapped`.
- **Store format 2** (`stopa_patch.AudioStore(root, fmt=2)`, `audio.store.format`): one `<episode_id>.npz` per episode
  with float32 `tokens`, `tokens_swapped` (n, 10, 768) and `feats`, `feats_swapped` (n, 10, 192), one row per converted
  frame; the data hook adds `stopa_audio_feats` (and the swapped pair with `with_swapped`). Format 2 goes with
  `audio.features` and only with it (`store_format`). The store directory: `STOPA_AUDIO_DIR` (wins) or `audio.store.dir`
  or `--audio-dir`. Writing the format-2 files (the join of stop D's kept arrays to the converted frames) is not here.
- **Preflight** (`stopa_patch.preflight_store`): every episode the run will sample, before training: the file exists,
  every array is there, float32, of shape (episode length, 10, 768 or 192), every value finite. Run as
  `stopa_measure.py preflight --config config-train.yaml --audio-dir <store> --data-root <converted dataset> [--only
  <overfit list>] [--out report.json]` (numpy only, runs on the Mac; exit 2 on a failure); and again inside the training
  process, in the mixture dataset's `__init__` after the sampling weights are set (`stopa_runtime.on_lerobot`, writes
  `stopa_preflight.json`, stops the run on a failure).
- **Episode restriction** (`stopa_runtime.restriction`, the overfit restriction's `reweight(..., only)`): with
  `train.train_ids_file` the run samples only the train ids and never a held-out id (`train.heldout_ids_file`); each
  file is refused unless its sha256 equals the config's, and an id in both files is refused. The overfit list
  (`STOPA_ONLY_EPISODES`, from `overfit.episodes_file`) must lie inside the train ids (ours). The sampled set is checked
  against the held-out ids again after reweighting, and (PR #186 review) the data hook gets the held-out ids: a row of
  one drawn while the dataset is in training mode is an error, whatever path the release's sampler took to it; outside
  training mode (M0) they are served. `train_heldout_ids` also refuses unless the split folder's `counts.json`
  (`splitrun`: `heldout_share`, `train_ids_sha256`, `heldout_ids_sha256`) agrees with the resolved values and both id
  lists sit in that folder. With `overfit.episodes_file: split`, `STOPA_ONLY_EPISODES` must have the chosen split's
  `overfit_ids_sha256` (`check_overfit_file`).
- **One value picks the split** (`stopa_common.resolve_split`, in `load_config`): with a top-level `splits` table,
  `train.split` names an entry and its values replace every `from_split` (`train.heldout_share`, the two id files as
  `<dir>/train_ids.txt` and `<dir>/heldout_ids.txt` and their sha256, the stats file and its sha256,
  `m0.frames_per_episode` from `m0_frames_per_episode`); `overfit.episodes_file: split` becomes `<dir>/overfit_ids.txt`
  with `overfit.episodes_sha256` kept for the reader. An unknown name, a value set by hand that differs from the
  split's, or a `from_split` with no table is refused. While `train.split` is pending those values become
  `Unresolved` (ours): a string reading "pending", so every consumer that refuses "pending" refuses it, `exp_path`
  refuses it, and `pending_values` lists `train.split` once for all of them. Configs without `splits` load as before.
- **Saved trainable files** (`stopa_runtime.save_trainable`, the periodic saver, and `stopa_patch.save_trainable`, the
  tests' stand-in): safetensors metadata `stopa_stats_sha256` (the S2 stats file the model was installed with) and
  `stopa_train_split`. `load_trainable_strict` refuses a file whose `stopa_stats_sha256` differs from the installed
  model's; a file without that entry (the release's own final save by `save_model`: the trainable parameters, whose
  metadata we have not read on the Mac; recalled, `save_pretrained` writes only `{"format": "pt"}`) is accepted and the
  report says the stats were not checked from the file (`metadata_check`).
- **Measurements** (`stopa_measure.py`): `zeroinit`, `fits` and `losses` take `--config config-train.yaml`; `fits`
  expects the new total. `swapped` exchanges the ears of both streams (`stopa_audio_tokens_swapped` and
  `stopa_audio_feats_swapped`); `off` is unchanged. `zeroinit` also records `live_features_recorded_only` (with a
  non-zero output projection, zeroing the standardised features moves the loss; ours, recorded, not part of the pass
  rule). `losses` adds A5's two report-only conditions (default with features): `feats_zeroed` (the feature
  projector's input set to zero after the standardisation, i.e. the raw features at the training mean; T1 intact) and
  `t1_zeroed` (T1 tokens zero, features intact); they are listed under `report_only_conditions` and read against no
  bar; the overfit outcome still reads intact against swapped only. `--weights <file>` loads one saved trainable file
  with `stopa_patch.load_trainable_strict`: every trainable parameter present with its shape, nothing else (the
  standardisation buffers are not expected); it returns the counts by group and the file's sha256.

**`config-train.yaml`, the owner's values** (load_config refuses them while pending): `train.split` (h10 or h20, which
fills the eight `from_split` values), `train.max_steps`, `sampling.mode`, `overfit.episodes_file` (pending, "split" or
a path; stop A's 8 overfit episodes are not among stop D's rendered ids, so the store has no features for them) and
`machine.stop_hours`. The tests that check the pending state use a temporary copy with these put back to pending
(`test_train_model.pending_train_config`), so filling them in does not break the suite. The gain block records stop D's frozen gain (`gain_db` -13.395361248929643 and the
sha256 of `results/stopd-v1/gain.json`, the same as `config-stope.yaml`); no code of this build reads it (the store's
arrays were computed with it by stop D), and `stopa_audio.py features`, which reads stop A's provisional gain block,
is not meant to run on this config. `train.batch` 12 is stop A's training batch; whether it still fits is A4's re-check.

## Training build: closed loop with the second stream (PLAN amendment "2026-12-07: audio input and the M2 reading", A3 and A4, R-E)

Values: `config-eval.yaml` (config-stope.yaml's schema; config-stope.yaml is stop E's record and unchanged). Tests:
`src/test_train_closedloop.py` (Mac, made-up inputs, the real functions). Nothing here ran on the machine or with
WNM-3D, E1 or RLR.

**What changes, only when the evaluation config has a `features` block** (config-stope.yaml has none, and every path is
then stop E's: `test_stope.py` passes unchanged):

- **Encoder service** (`stope_audio_service.py serve-encoder`, midasheng environment, where stop D computed the
  features): `EncoderService.tokens` also returns `feats`, stop D's raw `ref/ild_ipd` of the SAME input
  `x = make_input(window x gain, input)` that T1 gets, so ears exchanged swaps both streams (A3) and audio off sends
  both with present 0. `ref_feats` calls what `stopd_audio.ref_episode` called: `features.ref_resample_16k`,
  `features.ref_frames` with the encoder check's `encoders.ref` (read from its sha-pinned config.yaml by
  `feature_settings`, never restated), `stopd_lib.bin_frames` with round(`ref_rate_hz` x `bin_s`) = 100 frames per
  bin; float32 (10, 192). Per query also `feats_sha256` and `t_ref_s` (the reference call alone; `t_encode_s` keeps
  its stop E meaning, make_input and E1 and the bins). `feats_only` is the same path without E1 (used by
  `check-feats`). `feature_settings` refuses: a features block without the stop A config's `audio.features` or the
  reverse, a width or token count that differs from it, `ref_rate_hz` not equal to the reference's rate / hop
  (`features.frame_rates`' rule), a tap other than `ild_ipd` (all ours).
- **Wire** (`stope_lib`): `stope.audio_feats` and `stope.feats_sha256` beside stop E's five keys, both or neither (a
  partial pair, or feature keys without the audio keys, is refused); `pop_wire` re-hashes them (`feats_sha_received`).
- **Client** (`stope_client.Session(features=...)`, from the config's block): refuses an encoder reply whose features
  do not match the configuration; sends them; each query row adds `feats_sha256` and `t_ref_s`.
- **Server** (`stope_server`): with `audio.features` in the stop A config (`server.stopa_config`: config-train.yaml),
  a request without features is refused, a request whose features hash differs from the one sent is refused at
  once (ours; tokens keep stop E's behaviour, read by the join), and `inject` adds `stopa_common.KEY_FEATS`
  (1, 10, 192) beside the tokens; stop A's branch refuses tokens without features too. Without `audio.features` a
  request carrying features is refused. Server rows add `feats_sha_sent` and `feats_sha_received`.
  `eval_weights` refuses a features block and a stop A config that disagree.
- **Variants:** R (released, no hook), Z0 (`install_audio` only: with config-train.yaml the feature projector too; the
  zero-initialised output keeps it equal to R, tested on the made-up model with ILD-sized features), Z (stop E's, kept,
  not in config-eval's order), **T** (`stopa_patch.install`, then `stopa_patch.load_trainable_strict` on
  `server.trained_weights.file`, refused unless the file's sha256 equals `server.trained_weights.sha256`, checked before
  the load and on the load's report; then the release's bf16 cast and the freeze, as Z). Conditions as stop E's
  (`stope_lib.CONDITIONS`: intact, swapped, off, one_channel).
- **Join** (`stope_lib.join_queries(..., features=True)`, from `stope_analyze.py report` when the config has the block):
  also the features hash, client = server sent = server received; without features a row with a features hash is a
  problem (ours). `report` reads a `runs/T/` folder and judges plumbing on the audio variants of the config's order.
- **Launcher:** `stope_run.sh --config FILE` (default config-stope.yaml) passes the file to the check, both services
  (`stope_audio_service.py --config`), the server hook and the client hook; `--variant T` is an audio variant.

**`config-eval.yaml`, values left "pending":** `plan_confirmed` (the evaluation run is not confirmed),
`server.stopa_config_sha256` (config-train.yaml still holds pending values, so its final hash is not known),
`server.trained_weights.file` and `.sha256`, and the rental block (the lead's quote). The episodes, clock, audio
(stop D's gain and its file hash), host check and timing blocks are config-stope.yaml's, unchanged; the per-query
features are not in `stope_lib.estimate` (ours).

**A4's Mac check on real kept data** (not a unit test): `stope_audio_service.py --config config-eval.yaml check-feats
--ids-file <train ids> --stopd-run results/stopd-v1 --out <json>` takes the first id, cuts its windows from stop D's
kept clip with `stopd_audio.episode_windows` (windows.jsonl's `window_end_sample`), runs `feats_only` for two_ear and
swapped, and compares with the kept `ild_ipd__two_ear` and `ild_ipd__swapped` rows (largest absolute difference,
rows bit-identical, mean seconds per call). Run 2026-12-07 on the first id of `results/train-split-v2-h10/train_ids.txt`
(main checkout, `results/train-closedloop-check-v1/`).

## Stop D, the per-step check of T1 (PLAN section 6 "Stop D"; amendments 2026-12-05 "stop D design", "stop D choices", "stop D size and reading" and "stop D keep and overlap")

Values: `config-stopd.yaml`. How to run: `RUN-stopd.md`. Tests: `python3.11 -m unittest test_stopd` (made-up inputs; no
RLR, no encoder weights, no scene files; one test checks the window rules against stop A's `stopa_audio.py`).

| Part | File (`src/`) | Runs where |
|---|---|---|
| Pure parts: kept frames, the pre-roll and window end (stop A's rules restated), the window cut, the level and the fixed gain (S3-6), the bins and forms (S3-5), the host check, the failure rule, the room-disjoint split, the two cross-fitting folds, the step sets, the side helpers and agreements, plain and balanced left/right accuracy with the scene bootstrap and the majority-side share (`lr_block`), section 6's bars and outcome, the occluded reading (metric and one-channel test as parameters) | `stopd_lib.py` | anywhere (numpy) |
| Audio: the run folder's `.gitignore` (`init-run`), the input lists and poses (`inputs`), the check of a machine export against stop C's poses (`poses-check`, exit 5 on a difference), the host check (`hostcheck`, exit 4 on a mismatch), the renders of the main draw and the 1 mm second draw through `stopc_paths.cmd_render` (`render`), the pre-rolled clips, windows and the check against Step 2's saved clip (`clips`), the gain (`gain`), the references and T1 (`features`) | `stopd_audio.py` | lists: Mac; render and clips: Linux x86-64 (RLR), thread caps 1; features: the `midasheng` environment, E1 on the GPU |
| The reading: two-fold cross-fitting over scenes, probes (a) and (b) per feature, form and fold, scores per step set and input with the scene bootstrap over all scenes, section 6, the occluded reading, the first-wavefront estimate, the two-draw agreement, the level after the gain (`report`); the Mac comparison of the two draws with noise-v1's clips (`twodraw-check`); the dry-run tables from saved records with SYNTHETIC features (`dryrun-tables`) | `stopd_analyze.py` | machine and Mac |
| Tests | `test_stopd.py` | anywhere |

Reused, not copied: `stopc_paths.py` and `stopc_noise.py` (renders, the 1 mm lift), `../2026-11-26-step2-audio-check/src/`
(`step2lib.synthesize` for the pre-rolled clip, `render_audio.py`, `make_manifest.py`), `../2026-12-03-encoder-check/src/`
(`features.E1Runner`, `make_input`, `ref_frames`, `ref_resample_16k`; `readout.AzimuthProbe` with `updates`;
`score_azimuth` and its scene bootstrap).

### Run folder `results/stopd-v1/` (main checkout)
- `host_check.json` (committed): the reference and found sha256, passed or not; `hostcheck/` the render of 0710_841546_440.
- `paths/{main,draw2}/`: Step 2's layout (`run_config.json`, `preflight.json`, `episode_records.jsonl`, `timing.json`
  committed; `episodes/`, `clips/` local; `brirs.npy` deleted once the episode's pre-rolled clip is built);
  `render_failures_<draw>.json` (committed): the ear-clipping episodes left out, any other failure.
- `windows/<draw>/`: `windows.jsonl` (one row per kept frame: episode, scene, k, frame, window end, level, line of sight,
  lateral, azimuth, true side, cue side, enclosed; local), `clips/<id>.npy` (pre-rolled two-ear clip; local),
  `clip_check.json` and `clips_meta.json` (committed).
- `gain.json` (committed): the 99th-percentile level and the gain (main draw only).
- `features/<draw>/{e1,ref}/<id>.npz` (local): keys `<feature>__<input>`, shape (windows, 10, dim);
  `features_meta.json` (committed) with timing.
- `poses_check.json`, `export/export_meta.json` (committed, with an export): the export against stop C's pose files;
  `export/poses/` local.
- `split.json` (the two folds), `summary.json` (committed): the measures listed in the PLAN amendment, with the config's sha256, the
  command line and `REPO_COMMIT`; `predictions.jsonl` (local). `report` refuses to overwrite, and writes no
  `summary.json` from SYNTHETIC features.
- `env/`, `manifest.sha256` (committed), `steps.log` (local).

## Stop E, the closed-loop run with audio (PLAN section 6 "Stop E"; amendment "2026-12-06: stop E build and outcome check", PROPOSED)

Values: `config-stope.yaml`; how to run: `RUN-stope.md`. No WNM-3D, GN0 or GN-Bench file is edited: two start-up hooks
(`sitecustomize`, stop A's pattern, generalised in `stope_importhook.py`) wrap the released calls at the pinned commits
(their files' sha256 in `config-stope.yaml` `upstream`). Step 1's server and client settings are used unchanged
(Step 1's `build_commands.py` with Step 1's `config.yaml`), and Step 1's episode filter and timer
(`rung1_hook/rung1_filter.py`) are attached first in every pass.

| Process (environment) | File | What it does |
|---|---|---|
| GN0 client (bae) | `stope_client_hook/sitecustomize.py` -> `stope_client.py` | wraps `GN_Bench.Env.reset` (keeps the env; wraps the simulator's `render_camera_gsplat` to keep the eye and target the renderer gets, as Step 2's `export_poses.py`), `RemoteNavAgent.reset/act/make_stall_recovery_action` (one frame per recorded image: pose to the render service), `RemoteNavClient.request` ("infer" only: window -> encoder -> tokens added under `stope.*` keys) |
| render service (step2audio) | `stope_audio_service.py serve` | per episode Step 2's scene set-up (`render_audio.render_episode` lines 164 to 191, restated: it reads a whole pose file); per frame 1 (start) or 3 sub-steps, one RLR simulate each; `stope_lib.ClosedLoopClip` (= stop A's `preroll_clip`, tested); the 10.08 s window ending after the frame's last sub-step |
| encoder service (midasheng) | `stope_audio_service.py serve-encoder` | the fixed gain (S3-6), `features.make_input` of the condition's input, `E1Runner` T1, `bin_frames` to (10, 768) |
| WNM-3D server (wnm_3d) | `stope_server_hook/sitecustomize.py` -> `stope_server.py` | wraps `WNM3DModel.post_initialize` (stop A's change before the bf16 cast: Z0 audio modules only, Z LoRA + audio + freeze), `openpi_client.msgpack_numpy.unpackb` (pops the `stope.*` keys, re-hashes the tokens) and the action head's `lazy_joint_video_action` (outside stop A's wrapper: injects `stopa_audio_tokens` (1, 10, 768) and `stopa_audio_present`; refuses a forward without audio). Only the process torchrun starts is hooked: it sets `STOPE_HOOKED_PID`, and a Python process it starts is left alone (LOG 2026-12-23) |
| launcher | `stope_run.sh` | one variant: audio services (Z0, Z), server, client, Step 1's banner checks and end record; on exit it stops each started process's whole tree (stope-v1: the server's torchrun outlived a TERM to its wrapper) |
| bookkeeping | `stope_analyze.py` | `init-run`, `pick` (first 10 candidates whose scene builds), `check-config`, `end-record`, `report` (`--summary-out` for a reading again off the machine), `estimate` |
| pure rules | `stope_lib.py`, `stope_ipc.py` | the clock, the clip, hashes, the wire keys, the checks, the proposed rule, the time estimate; the localhost link (key file mode 600) |
| tests | `test_stope.py` | Mac |

**The closed-loop audio clock** (`stope_lib` docstring): frame 0 = sub-step 0 at the start pose, after the pre-roll
(101 copies of its response); frame j >= 1 = sub-steps 3j - 2 to 3j, all at frame j's pose; the window of the query at
frame j ends after sub-step 3j, which is stop A's `window_end_sample(3j, ..., frame_step_end)`: the training window of
converted frame j. In training the two sub-steps before are heard at the reference path's in-between poses; in closed
loop there is none, so they are heard at frame j's pose (ours). The start offset is Step 2's
`default_rng(seed + order position)`, the order position being the id's place in the run's `ids.txt`.

**Per-query proof that the audio arrived:** the client hashes the tokens it sends (`stope_lib.array_sha256`: shape
and float32 bytes) and writes one row per query (`stope_client_queries.jsonl`: episode, query index, frame index, agent
step index, video and audio frames since the last query, window and token sha256, times); the server re-hashes what it
decoded and writes one row per forward (`stope_server_queries.jsonl`: session, query and frame index, sha256 sent and
received, consumed by stop A's branch). `stope_lib.join_queries` requires one server row per client query with equal
hashes, consumed, the frame index equal to the agent's step index, and as many audio frames as video frames since
the last query.

### Run folder `results/stope-v1/` (main checkout)
- `host_check.json` (committed), `hostcheck/`: stop D's host check (`stopd_audio.py hostcheck`), first.
- `scenes_checked.json` (local), `ids.txt` (local), `picked.json` (committed): the 10 ids and the skipped ones.
- `runs/<R|Z0|Z|R2>/`: `gn0/log/<id>.json` (GN0's outcomes; local), `rung1_episodes.jsonl` (Step 1's per-episode
  line with wall time; committed), `run_meta.jsonl` (committed), `launch_*/` (`server.log`, `client.log`,
  `render.log`, `encoder.log` local; `gpu.csv`, `configs.sha256`, `src.sha256`, `hook_status.json` committed),
  and for Z0 and Z `stope_client_queries.jsonl`, `stope_client_frames.jsonl` (poses; local, InteriorGS-derived),
  `stope_client_episodes.jsonl`, `stope_server_queries.jsonl`, `stope_render_frames.jsonl` (local),
  `stope_server_install.json` (committed).
- `summary.json` (committed): per variant finished, times, the audio join; the comparisons Z0, Z, R2 against R and R
  against Step 1; the PROPOSED rule's outcome. `env/`, `manifest.sha256` (committed).

## Training build: the run (RUN-train.md; PLAN amendment 2026-12-07, R-A re-checks and M0)

| What | File | Where it runs |
|---|---|---|
| block scripts, one file each | `src/train_blocks/*.sh`: `vars.sh` (every path and fixed value), `common.sh` (header, trap, dry mode, conda helper, thread caps, tree-kill cleanup), `chain.sh` (the chain itself), `timer.sh` + `endstep.sh` (section 2: the stop from the create time plus `machine.stop_hours`, refused while pending or past), `main.sh` (the chain; an optional start block; `RUN_FAILED` when a block fails without a marker), `setup.sh`, `env_wnm.sh`, `env_gn0.sh` (4, not re-runnable), `dl_wnm.sh`, `dl_gn0.sh` (their downloads, re-runnable: the 429 recovery), `setup_check.sh` (4b to 4d: the resolved split on record, the manifests, the tests; the wait for the upload ends after `machine.upload_wait_min` if the config has it), `data.sh` (5), `recheck.sh`, `trial.sh`, `launch_env.sh` (6), `train.sh`, `gpu_check.sh` (7), `m0.sh` (8), `finish.sh` (9) | machine; Mac in dry mode |
| config values for the blocks | `stopa_measure.py value` (refuses pending; `--allow-pending` for the tests only, printing "pending" for unset or unresolved values) | both |
| pose check against stop D's kept poses | `stopa_measure.py poses-check` (`stopd_audio.compare_pose_files`; exit 5) | machine (wnm_3d) |
| `N_IDS` against the id list | `stopa_measure.py ids-check` (`ids_check`; the list's count and sha256 against its `counts.json`; exit 8) | machine |
| converted ids against the list | `stopa_measure.py keys-check` (exit 7) | machine |
| zero-init rule as amended 2026-12-06 | `stopa_measure.py zeroinit-rule` (`zeroinit_amended`, pure; exit 2) on `zeroinit.json`, `diag.json`, `diag_followup.json` | machine (pure part on the Mac) |
| overfit steps, training guard | `stopa_measure.py steps-for`; `budget` with several `--step` and `--plus-steps --fits --run` | machine |
| overfit outcome as an exit | `stopa_measure.py losses --overfit-outcome --overfit-exit` (exit 6 unless intact below exchanged) | machine |
| M0 frames | `stopa_measure.py losses --pick even` (`pick_even_indices`; the index scan's seconds printed and saved as `index_scan_s`) | machine |
| periodic trainable saves | `stopa_runtime.make_save_callback` (env `STOPA_SAVE_EVERY`, `STOPA_SAVE_KEEP`) | machine (trainer) |
| M0 read-out | `train_m0.py` (pure functions; `--losses --config --out [--visibility]`) | machine, or the Mac on the copied rows |
| tests | `test_train_m0.py`, `test_train_run.py` (Mac and machine), `test_train_blocks.py` (Mac: bash -n, dry walk, every python line through its script's argparse, refusals, a silent block death, the start block and the 429 recovery). Every config they read is a temporary copy (`test_train_model.pending_train_config`: all owner values pending, or all set), never the committed file's current values | |

**Dry mode** (`TRAIN_DRY=1`, `TRAIN_DRY_ROOT` a scratch folder, `TRAIN_DRY_PY` the Mac's python, `TRAIN_DRY_CFG` the config to read): `/workspace` becomes
the scratch folder and the repository is the one the scripts are in; conda, python, pip, hf, vastai, rsync,
nvidia-smi, apt-get, wget, curl, git, sha256sum, nohup and the launcher (through `ext`) are logged to
`<root>/tr/dry.log` (block, working folder, argv, tab-separated) and not run; checks on files the machine would write
(`chk`) pass; captured outputs (`cap`) are the given placeholder; config values are read by `stopa_measure.py value` from
`TRAIN_DRY_CFG` (the test's temporary copy with the five owner values set: split h20, overfit "split", a sampling mode,
`max_steps`, `stop_hours`), so a pending value is refused in the walk exactly as on the machine; `TRAIN_DRY_ZI_TOL`
replaces `ZI_FP32_REL_TOL` (1e-6, planning's) only to test the refusal of "pending"; `TRAIN_DRY_DIE=<block>` makes that
block die without its trap, to test `main.sh`'s `RUN_FAILED`; `TRAIN_DRY_FAKE=<script>` hands every python, sha256sum and external command on to that script after logging it (train-side's chain test). The converter's command line is not checked (the release's script is not on the Mac).

**M0 rows and read-out** (`train_m0.analyse`): rows of `losses.jsonl` paired by (episode, index); a sample without every
condition, or with one twice, is refused. Per sample intact minus swapped and intact minus off (action and dynamics
loss); mean over samples; interval from `scene_bootstrap` (stop D's `lr_block` resampling: `numpy.unique` scenes,
`default_rng(seed)` multinomial counts, `(counts @ sums) / (counts @ ns)`, `np.quantile` at 0.025 and 0.975; the test
checks it equals `lr_block`'s plain interval on 0/1 values). Scene = the id without its last `_<trajectory>`.

### Run folder `results/<RUN>/` (main checkout)
- `steps.log`, `blocks/*.log`, `env/` (pins, freezes, checks, `convert.log`, config copy), markers.
- `ids_check.json`, `poses_check.json`, `keys_check.json`, `preflight.json` (section 5).
- `zeroinit/` (`zeroinit.json`, `diag.json`, `diag_followup.json`, `zeroinit_rule.json`), `fits.json`, `fits.txt`,
  `adapter.json`, `overfit_losses/`, `runs/<fit12|timed|overfit|train>.log` and `.nvidia-smi.csv` (section 6).
- `train_guard.txt`, `gpu_check.txt`, `runs/train/` (`check2_steps.jsonl`, `stopa_sampling.json`,
  `stopa_trainable.json`, `stopa_saves/saves.jsonl`, `model.safetensors`: the final trainable weights, local only),
  `adapter_train.json` (section 7).
- `m0/losses.jsonl`, `m0/losses_summary.json`, `m0/m0.json` (section 8). `manifest.sha256`, `weights_on_machine.txt`.

## Closed-loop decoding of trained weights (audit 2026-12-20)

**What went wrong** (LOG 2026-12-20, PR #237): eval-fs1-r2 started WNM-3D's server with `--model-path
checkpoints/wnm_3d_stage3_release`, and variant T loads train-fs1's trained weights over that model
(`stope_server.load_trained`). WNM-3D reads the statistics it un-normalises actions with from
`<model_path>/experiment_cfg/metadata.json`, so T's outputs were decoded with the release's statistics, not the ones
train-fs1 was trained with.

**Audit.** Every value the server or the inference policy takes from `<model_path>` (`experiment_cfg/conf.yaml`,
`experiment_cfg/metadata.json`, `config.json`; `action_normalization.json` is not read) or from the server's arguments.
Line numbers are WNM-3D 7fe2d5f: `IP` = `gammanav/vln/model/wnm_3d/inference_policy.py`, `SRV` =
`scripts/inference/wnm_3d_server.py`, `COM` = `scripts/inference/wnm_3d_common.py`, `SA` =
`gammanav/vln/data/transform/state_action.py`. "Closed loop" is eval-fs1-r2's T pass (its `server.log` "Metadata:" and
"Inference schedule" lines, `stope_server_install.json`, `stope_server_instruction.json`; main checkout). "Trained" is
`results/train-fs1/runs/train/` (`experiment_cfg/metadata.json`, `experiment_cfg/conf.yaml`, `config.json`,
`action_normalization.json`). "Release" is `results/wnm3d-release-5b8c08dd/` (main checkout, gitignored): its
`action_normalization.json`, and since 2026-12-21 (downloaded with the owner's OK from the Hugging Face repo
TeleEmbodied/WNM-3D at 5b8c08dd52028ef4a29e7b87966f27582032fb4f, folder `wnm_3d_stage3_release/`; git blob sha1
checked against the Hub's tree by the lead) `config.json` (sha256 d84fcf0a3eee6b1376cdc80d7a456444d10b8b2ebf0e88cd873849b211561835),
`experiment_cfg/conf.yaml` (2a0e0e1efe184b8d17be219fc0b432cda8ab59c72b8d0b65b348ad1254c01510) and
`experiment_cfg/metadata.json` (623f9ce09e63632a925ed2af5132320ec809aa8fac5150e987c4ea5b9081d78d). The closed loop read
those three files, so the "Closed loop used" column gives their values, by file and key.

| Item | Read at | Closed loop used | train-fs1 trained with | Verdict |
|---|---|---|---|---|
| action statistics `statistics.action.nav_delta` q01, q99 | IP 94-98, set on the transform at IP 117 (SA 121-127), inverted in `unapply` (IP 133-138, SA 32-35, 146-158) | release metadata.json `interiorgs.statistics.action.nav_delta`: q01 [-0.656, -0.871, -1.105], q99 [1.497, 0.862, 1.276], equal to its action_normalization.json, and the closed-loop steps match those (LOG 2026-12-20) | q01 [-0.410, -0.594, -0.868], q99 [0.613, 0.599, 0.820] (metadata.json equal to action_normalization.json) | differs |
| state statistics `statistics.state.nav_pose` | IP 94-98, 117; normalised on the way in (SA 18-30, 129-144) | release metadata.json `interiorgs.statistics.state.nav_pose`: q01 [-1, -1, -1], q99 [1, 1, 1], min = max = mean = std = 0 | q01 [-1, -1, -1], q99 [1, 1, 1], min = max = 0 (the converted state is all zero) | same as trained |
| video metadata `modalities.video.rgb` | IP 100-105 (resolution replaced by the model's target size), 117; COM 117-120 read again by SRV 770-782 (`raw_resolution`) and COM 123-141 (video transforms reset) | release metadata.json `interiorgs.modalities.video.rgb`: resolution [480, 360], channels 3, fps 3.33 (the server log's raw resolution (480, 360) agrees) | 480 x 360, 3 channels, 3.33 fps | same as trained |
| state and action modality metadata `modalities.state.nav_pose`, `modalities.action.nav_delta` | IP 96-98 (`DatasetMetadata`; `StateActionMetadata` has only `shape`, `gammanav/vln/data/schema/lerobot.py` 132-133) | release metadata.json: shape [3] each, plus `absolute`, `rotation_type`, `continuous` | shape [3] each, without the other three fields | same on the one field the schema reads (`shape`); the other three are not schema fields |
| model class `model._target_` | IP 67-69 | WNM3DModel (the hook's wrap of `WNM3DModel.post_initialize` ran) | WNM3DModel | same as trained |
| `save_lora_only` | IP 70-75 | false ("Loading WNM-3D full checkpoint") | false | same as trained |
| `eval_bf16` | IP 83-85 | release conf.yaml `eval_bf16`: true | true | same as trained |
| eval transform `transforms.interiorgs` (list and parameters) | IP 107-119 | release conf.yaml `transforms.interiorgs`: the same eleven steps and parameters (VideoCrop 0.95, VideoResize 160 x 320 linear, ColorJitter, q99 for state and action, WNM3DTransform max_length 512, max_state_dim 64, max_action_dim 32, action_horizon 8) | as in the release | same as trained: every leaf equal except the two instruction fields (next row) and `tokenizer_path` (row after next) |
| instruction (`WNM3DTransform` default_instruction, always_use_default_instruction) | IP 112, then `stope_instruction.set_on_policy` | "Go to the sound.", true | "Go to the sound.", true | same as trained |
| `WNM3DTransform.state_horizon` | set by the server from `num_state_per_block`: SRV 778, COM 144-156 | 1 | 4 in conf.yaml, with `num_state_per_block` 1 | the release's own server rule, applied to every checkpoint; not a checkpoint value |
| `tokenizer_path` | IP 112 (conf.yaml transforms) | release conf.yaml `transforms.interiorgs.transforms.10.tokenizer_path`: ./checkpoints/umt5-xxl | /workspace/WNM-3D/checkpoints/umt5-xxl | the same file: the server's working directory is /workspace/WNM-3D (`stope_run.sh` 28, 208); an accepted pair in the config |
| modality configs `modality_configs.interiorgs` | IP 121-126 | release conf.yaml `modality_configs.interiorgs`: keys video.rgb, state.nav_pose, action.nav_delta, annotation.language.language_instruction; video eval_delta_indices [0], language delta_indices [0], the others [] | the same keys and indices | same as trained |
| `nav_action_scale` (`train_dataset.dataset_kwargs`; `--nav-action-scale` not given) | COM 70-91 from SRV 801-805; applied at SRV 277 | 4.0 | 4.0 | same as trained |
| `action_horizon` (config.json) | model build IP 75; SRV 223, 508-513 | 8 | 8 | same as trained |
| `num_frames` (config.json) | SRV 224, 440-458 | 33 | 33 | same as trained |
| `num_state_per_block` (config.json) | COM 148 | 1 | 1 | same as trained |
| `target_video_height`, `target_video_width` (config.json) | IP 100-105 | release config.json `action_head_cfg.config.target_video_height`, `.target_video_width`: 160, 320 | 160, 320 | same as trained |
| `max_chunk_size` (config.json; `--max-chunk-size` not given) | SRV 766-767 | release config.json `action_head_cfg.config.diffusion_model_cfg.max_chunk_size`: 4 | 4 | same as trained |
| the rest of config.json (DiT, VAE, VGGT adapter, blocks) | IP 75 | release config.json: every leaf equal to train-fs1's (`transformers_version`, `torch_dtype` and `num_inference_timesteps` included) but five asset paths, `./checkpoints/...` against train-fs1's `/workspace/WNM-3D/checkpoints/...` (DiT, image encoder, text encoder, VAE) and `checkpoints/vggt_omega_1b_512.pt` (VGGT) | as `config.json` | same as trained; the five paths name the same files from the server's working directory /workspace/WNM-3D; accepted pairs in the config |
| sampling: `--num-inference-steps`, DiT cache, CFG | SRV 727-748 (server arguments, Step 1's) | 16 steps, cache 8 of 16, CFG on, scale 5 | config.json `num_inference_timesteps` 4 (a training-time value) | server arguments, the same for every variant; not a checkpoint value. Our open-loop tests ran 4 steps, no cache, CFG off (LOG 2026-12-23) |
| `--history-sampling`, `--history-long-range-anchors` | SRV 93-94, 449-506 | uniform, 8 | dataset `history_sampling` uniform | same as trained |
| `--return-scaled-action`, `--resize-input-to-checkpoint-resolution` | SRV 91-92 | false, false | (not a training setting) | not a trained setting |
| `action_normalization.json` | not read at inference (no reference in IP, SRV or COM) | | written by the trainer | not read |
| trained weights | `stope_server.load_trained` | sha256 61378d67... | the same file | same as trained |
| audio feature standardisation (config-train.yaml) | `stopa_patch.install` | train_feature_stats_h20.json, its sha256, train ids check "equal" | the same | same as trained |

So one item the inference path reads differs (the action statistics, with the rest of
`statistics.action.nav_delta`: max, min, mean, std); everything else in the three files that the inference path reads is
the same as trained, except six asset paths that name the same files (rows above) and the two instruction fields that
`stope_instruction` sets.

**The fix** (`src/stope_ckpt.py`, `src/stope_server.py`, `config-eval-fs1.yaml`). The evaluation config names the
training run's three files beside its weights, each with its sha256: `server.trained_weights.metadata`
(`experiment_cfg/metadata.json`), `.conf` (`experiment_cfg/conf.yaml`) and `.model_config` (`config.json`).
`runtime_from_env` refuses variant T without all three (`eval_checkpoint`). `install` reads them and checks their
sha256 at process start (`stope_ckpt.MetadataSwap`), then, through stop E's import hook, replaces the module-level
`json` of the two WNM-3D modules that read checkpoint metadata (IP 94-98 and COM 117-120) with `stope_ckpt.JsonShim`:
its `load` of a file `<dir>/experiment_cfg/metadata.json` returns the training run's metadata.json, any other file is
read as before. So both readers (the policy's transform, which un-normalises actions and normalises state, and the
server's raw-resolution and video-transform reset) get the training run's statistics and video metadata, and the
release's code runs as written. At the first such read the release folder's `conf.yaml` and `config.json` are compared
with the training run's (rules below; a difference stops the server). Every read goes to
`stope_server_checkpoint.json` (run folder: the release file's sha256, the served file's sha256, the comparison), and
`Runtime.forward` refuses the first forward until both modules have read. Z0, Z and R are unchanged (release weights
with release files). `stope_ckpt.py compare --config CFG --model-path DIR --out JSON` runs the comparison alone on the
machine (exit 9 on a difference) and lists how the two metadata.json files differ.

**What the comparison covers** (PR #238 review). Both the server and the `compare` command read conf.yaml through one
loader, `load_conf_text` (`yaml.safe_load`, no interpolation, whether or not omegaconf is installed); a `${...}`
placeholder in a compared key, on either side, is refused as unresolved. conf.yaml is compared only on what the
inference path reads, each key with the release line that reads it (`stope_ckpt.CONF_TOP`, `MODALITIES`,
`TRANSFORM_FIELDS`; the line is in each row of the report): `model._target_` (IP 67-69), `save_lora_only` (IP 70-75),
`eval_bf16` (IP 83-85, 164-170), `nav_action_scale` (COM 70-91, SRV 277, 801-805), the four `modality_keys` (SRV
219-222, 769), the eval transform's class and the class and order of each step (IP 107-116, base.py 90-108), and per
step the fields its eval-time code reads: the video steps' `apply_to` and `backend`, VideoToTensor `output_on_cuda`,
VideoCrop `scale`, VideoResize `height`, `width`, `interpolation`, `antialias`, StateActionToTensor's dtypes,
StateActionTransform's `normalization_modes`, ConcatTransform's three orders, WNM3DTransform's `formalize_language`,
`max_state_dim`, `max_length`, `tokenizer_path` (file:line per field in `TRANSFORM_FIELDS`; a field left out is filled
with the class default, a class not in the table is compared on every field). Not compared, and listed by name with
the reason in the report's `not_compared`: VideoCrop's height and width and WNM3DTransform's `state_horizon`
(overwritten before use, COM 135-137, 144-156), VideoColorJitter's parameters (no transform in eval mode, video.py
380-381), WNM3DTransform's `language_dropout_prob`, `action_horizon`, `max_action_dim` (training only), the two
instruction fields (set and checked by `stope_instruction`), and every data, output or training-time path of
conf.yaml outside those keys (data roots, `output_dir`, the training copies of the asset paths). config.json is
compared on every key but `transformers_version` and `torch_dtype`; it is what the model is built from (IP 75), so
it may also hold training-only values (for example `num_inference_timesteps`). With the release's config.json on the Mac
(2026-12-21) every such value equals train-fs1's; only the five asset paths below differ.

Asset paths (a key naming "path": in conf_view `tokenizer_path`; in train-fs1's config.json the DiT, image encoder,
text encoder, VAE and VGGT paths) are compared like any key, and each pair is listed in the report's `asset_paths`
with its status (equal, accepted, differs). A differing pair is refused unless `server.trained_weights.accepted_paths`
names it exactly (`{file: conf or model_config, key, release, trained}`). `config-eval-fs1.yaml` names six pairs, the
only differences `compare` found between the release's files and train-fs1's (2026-12-21): `tokenizer_path`
(`./checkpoints/umt5-xxl` against `/workspace/WNM-3D/checkpoints/umt5-xxl`), the DiT, image encoder, text encoder and
VAE paths (`./checkpoints/...` against `/workspace/WNM-3D/checkpoints/...`) and the VGGT path
(`./checkpoints/vggt_omega_1b_512.pt` against `checkpoints/vggt_omega_1b_512.pt`). Why they are accepted: the server
runs with its working directory at `$WNM3D_ROOT`, /workspace/WNM-3D (`stope_run.sh` 28, 208), so each relative release
path names the same file as train-fs1's; and the server reads these values from the release folder's conf.yaml and
config.json anyway (only metadata.json is served from the training run), so the accepted pairs change what is checked,
not what is loaded. Run on the Mac from a folder holding a copy of the config and a `results` link to the main
checkout's: `compare --model-path results/wnm3d-release-5b8c08dd` printed "PASSED: 0 differing, 6 accepted asset paths,
0 ignored, 24 metadata leaves differ (served from the training run)" and exited 0. The 24 metadata leaves are the
action statistics (q01, q99, min, max, mean, std of the three channels) and six fields of the state and action modality
metadata that the schema does not read (audit table).

The pairs and the pin of `WNM-3D/scripts/inference/wnm_3d_common.py` (the second metadata reader, sha256
8b0513d62001171b09b537607b8ecd00d063aa087d3ef2fe8e0fd99bfc8865cc at 7fe2d5f; setup's upstream check, RUN-eval-fs1.md
section 4, now hashes ten files) are added to `config-eval-fs1.yaml` itself rather than a new config: eval-fs1-r2's
config stays in git at e761728 and in that run's `env` copy, and the next eval-fs1 run is a rerun of the same
evaluation with the fix. `stope_instruction.py`'s `ALLOWED_DIFF` allows that one new pin against config-eval.yaml.

**Plumbing reader** (`src/closedloop_plumbing.py`). Applies RUN-eval-fs1.md section 11's pass rule to the plumbing
pass's `runs/T` folder and prints `PLUMBING PASS` or `PLUMBING FAIL: <reasons>` (exit 0 or 5; a missing file, row or
frame is a fail, not a crash). Section 5's `run.sh` runs `compare`, the plumbing pass and the reader before the T
loop, and starts no 279-id pass unless the reader's log line is exactly `PLUMBING PASS`; a comparison exit other than
0 or 9 stops it too. On eval-fs1-r2's mis-decoded intact pass the reader fails on all three rules.

Why this mechanism (ours): the release reads metadata only through `json.load` in those two modules, so replacing that
one name substitutes one file's bytes, sha256-checked, and leaves every line of WNM-3D unchanged; the alternatives were
worse. A new `--model-path` folder holding the release weights with train-fs1's `experiment_cfg/` would also swap the
whole conf.yaml (its `pretrained_model_path`, data paths, training-only keys) unchecked and needs a second copy of the
release on the machine; redoing IP 94-119 after `__init__` would restate release code. The conf.yaml and config.json
items are compared, not replaced: if one differs, which value the trained model should see is the lead's decision, so
the server stops and says which. On the release's files (2026-12-21) none differs but the six accepted asset paths.

**Test** (`src/test_closedloop_decode.py`): made-up release modules restate the two reads, SA's q99 inverse and the
division at SRV 277; train-fs1's and the release's action statistics. `ServedStatistics` uses only stop E's entry
points (`runtime_from_env`, `install`) and asserts the policy un-normalises with the training run's statistics and
`load_checkpoint_metadata` returns them. On e761728 (before the fix) it fails ("the server un-normalises with
statistics other than the training run's", 12 of 12 values differ, largest by 0.221); on the fix it passes.
`CheckpointFiles` covers the refusals (another sha256, a missing file, T only, a release conf.yaml or config.json that
builds differently, a second release folder, an asset path not accepted, a placeholder in a compared key), that the
server and the `compare` command give the same verdict and keys (also with omegaconf importable), that training-only
fields do not refuse, pass-through of other json reads, the forward gate, the report and the `compare` command;
`SheetPlumbing` runs section 5's plumbing lines with stubs (pass, comparison exit 9, 1 and 137, reader fail, crash or
another line, a crashed plumbing pass) and checks they come before any T pass; `PlumbingReader` checks each rule; `FixCheckRun` calls the Mac check's `run()` on made-up files with an accepted pair; `TrainFs1Files` (main checkout only) checks the pinned files against train-fs1's
action_normalization.json.

**Mac check of the decode** (`src/closedloop_decode_fixcheck.py`; output `results/decode-fix-check-v1/decode_fix_check.json`
in the main checkout, counts only). It does not run WNM-3D (not on the Mac): it decodes train-fs1's saved open-loop
predictions (`results/train-fs1/actions/actions.jsonl`, the 544 intact rows) with the statistics `MetadataSwap` serves
from the files the config names, by SA's inverse and SRV 277, after encoding them back with the trainer's own formula;
the pass rule is in its docstring, written before the first run. Run 2026-12-20, and again 2026-12-21 after `run()` was fixed to read only the three pinned files beside the accepted pairs (same output in every field but `command`):

    cd src && /opt/homebrew/bin/python3.11 closedloop_decode_fixcheck.py --config ../config-eval-fs1.yaml --files-base <REPO>/$E --actions <REPO>/$E/results/train-fs1/actions/actions.jsonl --trained-norm <REPO>/$E/results/train-fs1/runs/train/action_normalization.json --release-norm <REPO>/$E/results/wnm3d-release-5b8c08dd/action_normalization.json --out <REPO>/$E/results/decode-fix-check-v1/decode_fix_check.json

Passed: the fixed decode returns the saved predictions exactly (largest difference 0), and its step scale is the
teacher's (median step 0.142 m against 0.143 m; near-zero steps, shorter than 0.15 m / 8, 1.5 % against 0 %; left share
0.503 against 0.471), where the release's statistics give a median step of 0.345 m and a left share of 0.690. A "no move"
output decodes to zero with the fix and to 0.052 m forward with the release's statistics.

## The sampler diagnostic (PLAN amendments 2026-12-23; RUN-sampler-diag.md; run 2026-12-23/24, LOG 2026-12-24)

| File | What it does |
|---|---|
| `config-sampler-diag.yaml` | the three samplers, part A's inputs with their sha256, its bars, time budgets, the rental's values (the word "pending" there makes the setup refuse) |
| `src/sampler_arms.py` | one sampler's settings for the action head (environment variables, read when the head is built) and for Step 1's server config; checks the built head and every logged "full inference" line |
| `src/stopa_measure.py actions` | new options `--sampler-config`, `--sampler`, `--reference`: refuses a sample whose dataset index, teacher block or model input differs from the reference's; an arm starts each sample from the reference's saved CPU random state. Without them the predictions are made as before; every row now also carries `input_sha256`. With a sampler named it sets the server's own compile limits (`configure_torch_dynamo`) and records them |
| `src/stope_run.sh` | new options `--sampler-config`, `--sampler` (T only): Step 1's server config with only the sampler's values changed, kept in the launch folder. Without them nothing changes |
| `src/closedloop_plumbing.py` | the gate's new rule 2 (step and turn limits; the left share is reported only) |
| `src/sampler_read.py` | parts A and B read by the amendment's rules; no ids in its output |
| `src/diag_blocks/` | the machine's setup and run, and part A's three blocks on top of the training blocks. `machine_run.sh <COMMIT> arms` runs S1 and S2 again on a kept S0 |
| `src/sampler_dryrun.py` | the Mac dry run: setup's end and the whole run on a scratch machine, once per outcome |
| `src/test_sampler_diag.py` | the tests |

**Where the head uses the sampler** (WNM-3D 7fe2d5f, `wan_flow_matching_action_tf.py`, read on GitHub, sha256 equal to the config's pin): settings at 64 to 76 and 288 to 330, the log line at 1983 to 1996. Guidance is applied to the video
prediction only (1939 to 1949); the action's prediction is the conditional branch's.

## The stop-signal look (post hoc, 2026-12-24; for PLAN amendment "2026-12-24: PROPOSED ... one retraining that fixes train-fs1's early stop")

`src/stop_signal_look.py` (tests: `src/test_stop_signal_look.py`) reads saved files only and writes counts without ids to `results/stop-signal-look-v1/`. Run on the Mac in `src/`, once per part (`routes`, `probe`, `loops`, `bars`; `probe` takes about 15 min, the others seconds):

    /opt/homebrew/bin/python3.11 stop_signal_look.py --results <REPO>/$E/results --gn-train <REPO>/$E/results/gn-matrix-50a68253/InteriorGS/InteriorGS_train_seen.parquet --gn-dev <REPO>/$E/results/gn-matrix-50a68253/InteriorGS/InteriorGS_test_unseen.parquet --part routes --out <REPO>/$E/results/stop-signal-look-v1/routes.json

- `probe`: windows of all 462 episodes (72 scenes), five folds over scenes; inputs are the newest of the 10 bins, the mean of the bins, and newest minus oldest; logistic regression for the yes/no targets and ridge for log distance, the penalty picked inside each training fold; intervals resample scenes with the fitted scores held fixed.
- `loops`: a block "ends" the episode by the client's rule (GN0 c927781, `remote.py` 1165 to 1178). In eval-fs1-r2, decoded with the wrong statistics, a zero block came out as 0.414 m, so there a block asked for at most 0.5 m is called an end; blocks that were short but not near zero are missed.

## The DAgger retraining: collection and training data (PLAN amendments 2026-12-24, fix (d), item 8; built on the Mac, not run on a machine)

| File | What it does |
|---|---|
| `src/dagger_client.py` | armed after `stope_client.py` when `DAGGER_ROOT` is set: GN0's collector runs unchanged, but only at policy queries; the tokens and features of that query go to `audio/episode_<n>.npz` with a row in `meta/audio_windows.jsonl`; the 32 planned renders are taken out of the pose bookkeeping; the client ends cleanly at `DAGGER_CAP_MIN` |
| `src/stope_run.sh` | new options `--exp-config`, `--dagger-root`, `--cap-min` (T only). Without them nothing changes |
| `src/dagger_windows.py` | the seeded order round the scenes, the 30 longest held-out routes, GN-Bench's settings for train_seen without its shuffle, and the collection's check: `COLLECTION PASS`, `MISS` (under 2,000 windows or 50 scenes) or `BROKEN` (a window whose files, episode or audio do not agree), with the share of labels outside train-fs1's limits |
| `src/dagger_data.py`, `src/stopa_runtime.py` | with `STOPA_WINDOWS_DIR` set, the release's dataset gets the windows folder as a second source; every start of both has the same chance; train-fs1's action statistics replace the computed ones, also in the saved `metadata.json`; the held-out guard covers the windows. Without it nothing changes |
| `config-train-dagger.yaml` | `config-train-fs1.yaml` with another run name and the `windows` block (a test compares the two) |
| `src/test_dagger.py` | the tests |

**The conflict the plan inferred is real.** Without the restore in `dagger_client.py`, `stope_client.py` stops at the frame after the first window ("renderer calls since the previous frame differ in pose (33 calls)").
**Checked against the release's own code** (scratch script, not committed because it needs the upstream files; 2026-12-24): GN0's `agents/remote.py` and `collection/dagger.py` (c927781) and WNM-3D's data package (7fe2d5f), with a made-up simulator, policy, sound and video writer.
17 queries gave 15 windows (none at an episode's first query, as in GN0), each with its own query's audio, and every frame's pose was the agent's. The release's loader then read both sources: all 66 starts were drawn at 0.93 to 1.09 of an even rate in 40,000 draws, a window's labels equal `dagger_windows.py`'s, and the saved statistics are train-fs1's.
What this cannot show: the real renderer, planner, services and video encoder, and the time per window.
**The release repeats its first pass (found in review of #254).** Its loader keeps its workers alive between passes and they keep epoch 0, so the second pass draws the same starts and the same audio-off choices again (the reviewer's test with the release's mixture class and two workers). train-fs1 saved that setting and ended at epoch 1.58, so its second pass very probably repeated too (inferred, not measured).
With an assumed 3,300 windows about 57 % of all starts would be seen in 2,200 steps; with fresh draws about 80 % (calculated). The DAgger training is therefore started with the release's own switch `DATALOADER_PERSISTENT_WORKERS=false`, a second difference from train-fs1.

The two id lists are made in `src/` and stay local (`results/dagger-inputs-v1/`): `dagger_windows.py order --config ../config-train-dagger.yaml --out ...` (377 ids, 58 scenes, sha256 `f1781dc4...`) and `... longest --config ... --gn-train <train_seen parquet> --n 30 --out ...` (30 ids, 10 scenes, sha256 `67955ad7...`).

### The readers of the amendment's item 6 and the gate's fourth rule (2026-12-24)

| File | What it does |
|---|---|
| `config-dagger-checks.yaml` | item 6's bars, the two id lists' sha256, the sampler |
| `src/dagger_read.py` | `a0`, `a1`, `gate`, `b`: each prints `PASS`, `MISS` with the plan's sentence, or `BROKEN` (a file, episode, number, weight file or input is missing or is not the one named, so nothing is read), exits 0, 5 or 6. `a0` and `a1` also refuse a pass with more than 1 % of its steps beyond the plumbing gate's step or turn limits, and list the sizes of the ones beyond when there are fewer (2026-12-24: eval-fs1-r2's mis-decoded passes are refused, sampler-diag-v1's two and eval-fs1-r3's gate pass are not). `starts` makes check B's list on the Mac |
| `src/closedloop_plumbing.py` | with `--routes <test_unseen parquet>`, the fourth rule: at most 3 of the 10 premature, else `EARLY STOP: the early stop is back in the development rooms` and exit 7 (rules 1 to 3 missed: exit 5, as before). Without the option nothing changes but the json's `rule_4: not asked for` |
| `src/test_dagger_read.py` | the tests |

On the saved passes the readers give the counts the amendment quotes (run 2026-12-24): premature 9 of 10 (B1), 9 of 10 (B2), 0 of 10 (released); median route share at own stops 0.26, 0.29, 0.87; released model within 3 m in 5 episodes, all 5 ended by its own stop as a success; blocks that end the episode 14 (S1) and 8 (S2) of 544; train-fs1's targeted reading passes the gate.
Check B's list (local, `results/dagger-inputs-v1/openloop_starts.jsonl`, sha256 `a7153ea1...`): 170 starts where the teacher stops and 340 on the way, from the 85 held-out episodes; made with `dagger_read.py starts --config ../config-dagger-checks.yaml --results <results> --out ...`.

### The DAgger run on one machine (2026-12-24)

`RUN-dagger.md` is the sheet. The setup, data, re-check, instruction and training blocks are train-fs1's; the only edit to them is that `trainfs1_blocks/vars.sh` takes the config's name from `FS1_CFG_NAME` when it is set.

| File | What it does |
|---|---|
| `src/dagger_blocks/` | `main.sh` (the order, the early end, no second start), `loopenv`, `dcheck`, `rooms` (A0, A1), `guard`, `collect`, `train` (the two switches, then train-v1's block), `trained`, `aside`, `gate`, `openloop`, `finish` |
| `src/dagger_machine.py` | the configs' differences and the lists, the upstream pins, the scenes, what the training drew and saved, A1's config with the new weights, the outcome |
| `config-dagger-rooms.yaml` | config-eval-fs1.yaml with the training routes as its ids (377, or the 30 of A0 and A1); A1's copy with the new weights is written on the machine |
| `config-dagger-checks.yaml` "schedule" | the minutes the guards add up |
| `src/dagger_dryrun.py` | the Mac dry run; `results/dagger-dryrun/dryrun-mac.txt` is its transcript |
| `src/test_dagger_run.py` | the tests |

## The near-silent windows, and M1 from the first blocks (PLAN amendments 2026-12-25; Mac only)

| File | What it does |
|---|---|
| `src/near_silent_read.py` | which windows have constant tokens, their level, and the earlier readings split by them; `--floor` counts the encoder's cells at the floor (about 2 minutes on 6 workers); writes `results/near-silent-v1/read.json` |
| `src/near_silent_why.py` | items A and B: the way through the air in the rebuilt mesh, what closes it, what the cue points at; needs the scene files; writes `results/near-silent-v1/why.json`, and with `--local-out` a file with ids that stays local |
| `src/m1_first_block.py` | M1 from eval-fs1-r2's first blocks: checks, known answer, reading; `--checks-only` shows no share; writes `results/m1-first-block-v1/read.json` |
| `src/posthoc_stopd_mlp.py --predictions` | also keeps the MLP's predictions (ids, local) |
| `src/test_near_silent_read.py`, `test_near_silent_why.py`, `test_m1_first_block.py` | the tests |

## The repaired mesh and its check render (PLAN amendment 2026-12-25; `RUN-mesh-check.md`)

| File | What it does |
|---|---|
| `../../src/geometry.py` `opening_linings`, `repaired_excludes` | which boxes the repaired mesh leaves out |
| `src/stopc_paths.py` variant `mesh_rule: repair`; `src/stope_audio_service.py` `audio.mesh_rule: repair` | the same rule for reference paths and for the closed loop; without the key both build the old mesh |
| `src/mesh_check.py` | `air` (a way through the air per episode), `inputs`, `render` (one of the eight conditions), `read` (the bars) |
| `src/mesh_check_blocks/` | the machine's timer, setup and run |
| `src/test_mesh_check.py` | the tests |
| `src/mesh_check_sides.py` | post hoc on mesh-check-v1: which side the repeating sound points at, the gate's and the starts' forecast; writes `sides.json` (no ids) |
| `src/repaired_probe.py` | stop D's probe on mesh-check-v1's repaired clips (level, phase, both; the source's side, the way there), with the known answer and the go / no levels of PLAN amendment 2026-12-25; writes `read.json` (no ids) |
| `src/repaired_detours.py` | beside it: detour groups, the louder ear of a ring's first 10 ms, and the starts by view, acoustic sight and detour; writes `detours.json` and `starts.json` (counts only) |
| `src/test_repaired_probe.py` | tests of both |

## The source beside or behind (PLAN amendment 2026-12-26; `RUN-side-probe.md`)

| File | What it does |
|---|---|
| `src/side_starts.py` | `scan` (every place along the routes: acoustic sight, picture, room to turn; local, holds ids) and `count` (`results/side-starts-v1/counts.json`, no ids); `pick` draws the starts |
| `src/side_floor.py`, `src/test_side_floor.py` | the starts on the simulator's own floor maps (PLAN amendment "the walks on the simulator's floor maps"): `check` (are the maps read right?), `scan` (the test scenes, geometry only), `mark` (the rule on every place and angle; local, holds ids), `count`; the draw in force is in `results/side-starts-v2/` (no ids) |
| `src/side_walks.py` | `inputs` (the walks as pose files, for the sound and the video; with `--floor` tested again on the floor maps after smoothing; with `--test` the test pass's starts, refused if a room is in another set), `perfect` (would a video without any fault pass the video check?), `render` (Linux), `host` (is this machine's sound mesh-check-v1's?) |
| `src/export_walks.py` | the video check: our walks through GN0's collector and WNM-3D's converter |
| `src/side_probe.py` | `features` and `read`: the side at the start, with the amendment's levels |
| `src/side_gate.py` | the gate before the loop: its steps, and how often reading 5 would come out; writes `results/side-starts-v2/gate-development.json` (the set in force, `--set development --most 4 --scenes 93 70 55`; the earlier draw's in `side-starts-v1/`) and `gate.json` (the held-out walks, replaced) (no ids) |
| `src/side_probe_blocks/` | the machine's run; the timer and the audio set-up are `src/mesh_check_blocks/`'s |
| `config-side-probe.yaml` | the render's settings and the video check's limits |
| `src/test_side_starts.py` | the tests |

## The training's data with the source beside or behind (PLAN amendment 2026-12-26; `RUN-side-data.md`)

| File | What it does |
|---|---|
| `src/side_data.py` | on the Mac `inputs` (what goes up; ids, local) and `look` (the ten walks with their sound, checked before the machine is destroyed), and `labels` (what the converter wrote for every walk and route, places and headings, against its own rule); on the machine `layout` (walks and routes in one folder as stop D's), `encoder` (this machine's tokens against stop D's), `fits` (is there time), `store`, `check` |
| `src/side_data_blocks/` | `run.sh` (the routes' sound, and the order of the rest), `video.sh` (GN0, all videos, the converter), `encoder.sh` (MiDasheng's set-up), `features.sh` (features and store) |
| `src/train_blocks/encoder_env.sh` | MiDasheng's environment and model, shared with the driving tests' `loop_blocks/loopenv.sh` |
| `src/export_walks.py` | with `walks: all` and `--exp-config` every walk of every set; `read` finds each walk in one of several converted folders |
| `src/train_data.py` | `write_store`, the store's writer, now shared |
| `config-side-data.yaml` | stop D's audio and features with the hiss, the checks' limits, the ten walks |
| `src/test_side_data.py` | the tests |

## Heading after 2 m (PLAN amendment 2026-12-25; Mac only)

| File | What it does |
|---|---|
| `src/heading_2m.py` | the primary measure's side after 2 m, and its evidence on saved files: the teacher at several distances, train-fs1's walks and queries, the power; writes `results/heading-2m-v1/evidence.json` (no ids) |
| `src/test_heading_2m.py` | the tests |

## The capped loop from our own starts, and the gate's reader (PLAN amendments 2026-12-26; `RUN-side-loop.md`)

| File | What it does |
|---|---|
| `src/walk_cap.py` | ends an episode at the first frame 2 m along the walk or after the 8th query's actions; armed before the client's own hooks, so the last frame is still rendered and logged |
| `src/side_loop.py` | `starts` (the audible starts, in the order of the whole drawn list, as GN-Matrix rows: the donor route's row with our place and heading), `exp-config`, `check` (one condition, and its first inputs against the intact pass), `read` (the bar, the claim, and what is reported beside them) |
| `src/side_loop_blocks/passes.sh` | first 4 starts, then intact, exchanged, off, then the reading; a start that fails twice is set aside and the rest driven on; `SIDE_DRAWN`: the whole drawn list, when some of it was inaudible |
| `config-eval-side.yaml` | config-eval-fs1.yaml with the repaired mesh, the train-side weights and the 262 test starts (the 180 development starts at 59a24306); the rental's values are pending until the owner's yes |
| `src/stope_run.sh --walk-cap` | arms the cap (T with `--exp-config` only). With `--subset-of` the starts keep their place in the whole list, so a resumed one hears the same sound |
| `src/stope_server.py` | each query's row now holds the action head's noise seed |
| `src/heading_2m.py` | `contrast` names the condition it compares with; the 2 m and the 8 queries now come from `walk_cap.py`; a miss with fewer than 77 starts that reach 2 m in both conditions says so (PLAN 2026-12-29) |
| `src/side_loop_blocks/main.sh` and its blocks | the machine's chain: set-up, the sound of the starts and their frozen list (`starts.sh`), checks, recheck, plumbing check, drive, finish; built on `train_blocks/` (set-up, timer, chain) and `loop_blocks/` |
| `src/loop_blocks/` | what the closed-loop machines share: the loop's environments, paths and audio arguments, the host check, and the recheck with its reading (`recheck.sh`, also used by `diag_blocks/`) |
| `src/side_loop_machine.py` | `pack` (the folder the machine gets), `lists` (that folder by hash), `freeze` and `frozen` (the audible starts, fixed by hash before any model), `inputs` (the folder; weights, config and the training's record agree; the trained turn limits) |
| `src/closedloop_plumbing.py` | the turn limits now come from the weights under test; `--early-reported`: rule 4 decides nothing |
| `src/side_loop_machine_dryrun.py` | the Mac dry run of the whole chain and every way it can end; transcript `results/side-loop-dryrun/machine-dryrun-mac.txt` |
| `src/test_side_loop_machine.py` | the tests of the machine's own steps |
| `src/side_sizing.py` | for the training's quote: chance that the test pass reaches the bar, does so in both parts (beside, behind), and gains over silence too, and its driving hours, at one start per room, up to two, and 150 rooms, with rooms as the unit; writes `results/side-sizing-v1/sizing.json` (no ids) |
| `src/test_side_sizing.py` | the tests |
| `src/stall_recount.py` | the note "backing up is not walking": how many of train-fs1's walks reach 2 m without the metres of a stall recovery; writes `results/heading-2m-v1/recovery.json` (no ids) |
| `src/stope_client.py` | a frame's row now says whether a stall recovery moved the robot on from it |
| `src/side_loop_dryrun.py` | the Mac dry run with a made-up room, encoder, simulator and model; `results/side-loop-dryrun/dryrun-mac.txt` is its transcript |
| `config-side-gate.yaml`, `src/targeted_read.py` | the gate on the development walks: one set, no control set, intact and exchanged alone, its own sentence for reading 5, unreadable below 205 steps or 55 scenes. Configs without these keys are read as before |
| `src/test_side_loop.py`, `src/test_targeted.py` | the tests |

## A hiss in both ears (PLAN amendment 2026-12-26)

| File | What it does |
|---|---|
| `src/ear_noise.py` | the one hiss: its level, seed and draw; `with_hiss` for a saved clip, `Running` for a drive (the same samples), `audible` (louder than the hiss) |
| `src/stopd_audio.py` | `heard`: features (MiDasheng's and the level-and-phase ones) are made with the hiss where `audio.ear_noise_dbfs` is set; no older config sets it |
| `src/stope_audio_service.py`, `config-eval-side.yaml` | the driving test's windows carry the hiss; the first frame's log line names its level, and `side_loop.py check` refuses a drive without it |
| `src/side_probe.py`, `src/side_loop.py`, `src/side_gate.py` | "audible" means louder than the hiss; the probe hears it (`--clean` for the score beside); `side_gate.py --windows --steps-out` lists the gate's audible steps |
| `src/ear_noise_trial.py` | what the hiss covers and does to the side probe on mesh-check-v1's saved clips; wrote `results/ear-noise-v1/trial.json` at 802a3100 (no ids) |
| `src/test_ear_noise.py` | the tests |

## Training on the walks beside the routes: train-side (PLAN amendments 2026-12-26; built on the Mac, not run on a machine)

| File | What it does |
|---|---|
| `src/stopa_patch.py` `install_half_draw`, `src/stopa_runtime.py` `half_weights` | `sampling.mode: half_and_half`: every full batch of 12 holds 6 rows from `sampling.half_ids_file` (the walks) and 6 from the other train ids (the routes), the release's own weights kept within each half. The other modes are as before |
| `src/side_train.py` | `split` (the ids of both kinds in one split), `stats --data <side-data-v1>` (the feature statistics of the new store; refused unless `features/ref.json` names the config's hiss and gain and every id has as many rows in `store_meta.json` as frames in the converted folder), `composed` (the composed configuration holds the config's overrides), `trained` (after training: the draw, the batch, fresh draws in every pass, the action statistics, the run's files by hash), `aside` (the weights and their files listed by hash, read-only), `decode` (the gate's weights and statistics are that run's), `reading` (the gate's one sentence and what follows from it), `copied` (the Mac's copy is whole; the destroy line hangs on it) |
| `config-train-side.yaml` | config-train-fs1.yaml with the hiss, the split, the draw, the statistics and no time kept for M0, which is not run (PLAN 2026-12-25 "heading after 2 m", item 7c); a test lists what differs. the stop is the owner's 23 h (2026-12-28) |
| `results/train-split-side-v1/` | the split's counts and sha256 (no ids): 377 routes and 371 walks to train on, 85 and 77 held out |
| `config-side-gate.yaml` | now also the steps' list and its sha256, the development folder, how the losses are taken and their time |
| `src/side_gate_beside.py`, `src/test_side_gate_beside.py` | beside the gate, no bar (PLAN 2026-12-28, "how the walks end"): `list` keeps the gate's steps whose 32-step label does not reach past the source (local, holds ids), `read` gives intact minus exchanged on them from the gate's saved losses, on the Mac |
| `src/side_train_blocks/` | `main.sh` (the order; nothing starts while a value is pending), `head.sh` (what every block and the shared ones are told), `inputs.sh` (the training folder as a link to the converted one, every train id in it once and as long as its audio, the held-out and development folders, the overrides, the composed configuration), `guard.sh` (training + gate + reserve fit, else the run ends), `train.sh` (only after every check; the release's `DATALOADER_PERSISTENT_WORKERS=false`, as the DAgger run, then train-v1's block), `trained.sh`, `aside.sh`, `gate.sh` (runs `gate_read.sh`, the losses on the development walks and their reading; whatever happens there, the run ends normally), `finish.sh`. The run: `RUN-train-side.md` |
| `src/train_blocks/chain.sh` | the start, the order, the markers and the early end, shared by the five `main.sh`. One chain at a time (`chain.lock`); at every end but a refused second start it deletes the tokens if the chain is not done and writes the manifest last, after every log, so a copy can be checked after a failed block too |
| `src/train_blocks/wait_end.sh`, `markers.sh` | the wait for a chain's end, run through ssh: each end marker by itself, then the lock; `endstep.sh` reads the same list of markers |
| `src/train_blocks/chain_stop.sh` | ends a chain that was killed and left its block or its lock: the block and all below it, then the marker, the manifest, the lock |
| `src/trainfs1_blocks/instruction.py` `config_overrides`, `vars.sh` `overrides_ok` | the overrides a config asks for: the two of the instruction, and the statistics' limit if the config has `action_statistics`. The file given to the trainer must hold these and no other |
| `src/stopa_measure.py` `check_statistics` | every measure compares the action statistics it applies with the config and refuses others: the training's own from all episodes, or a `--metadata` whose run counted them |
| `src/side_train_fake.py` | stands for the trainer and the model in the dry chain (below) |
| `src/train_blocks/vars.sh` | the store's folder comes from `TRAIN_INPUTS_NAME` when it is set |
| `src/test_side_train.py` | the tests; `Chain` walks the whole chain on a copied tree with a made-up side-data-v1, once per way it can go: only the trainer, the model's measures and the composed configuration are made up, every check and reader runs on their files |

**How a batch gets its halves.** The release draws each row by itself from the row's index, and the indices of a batch are a shuffle, so weights alone give 6 and 6 only on average. Torch's loader hands a dataset that has `__getitems__` the whole batch's indices; ours goes through them in turn, one half after the other, and the release's `sample_step` draws each row from that half's weights. No file of the release is changed. A training row asked for outside a batch, or drawn from the wrong half, stops the run.
Tested with torch's own loader (two workers, shuffled, two passes) on a made-up dataset that draws as our notes describe the release's (`verified`). The reviewer of #283 ran it on the text of the release's own class (`LeRobotMixtureDataset` and its sampler at the pin, the real id lists, made-up episode lengths and store, 4 workers, 3 passes): of 7,158 batches every full one held 6 and 6, no pass repeated another, no held-out or development walk was drawn. The fit run at batch 12 is the first test on the real data. If one episode of either half is missing from the folder, the run stops when the dataset is built.
**Weighting of the feature statistics** (`audio.features.standardize.weighting`): `every_window` counts each training window once, as train-fs1 did; `halves_alike` gives walks and routes half each, as the draw does. By the walks' lengths the two kinds hold about 12,320 and 13,168 windows, so the two weightings lie close together (counted, not run on the real store).
**The release's action statistics** come from all 748 episodes (`action_statistics.max_episodes`; PLAN, the note at the end of "the source beside or behind"). By default the release takes the first 512 in scene order, 259 walks and 253 routes here; their 1 to 99 % range is within 2.5 % of that of all 748 in each channel (the reviewer of #283, labels rebuilt from the saved poses).
- **The limit** is a third line in the overrides file, `train_dataset.dataset_kwargs.max_stats_episodes`. `composed` reads it back from the launcher's dry run before the training.
- **What was really used is counted** while the release computes it (`stopa_patch.install_statistics_record`), so an episode it skips shows. The count goes to `stopa_action_statistics.json` in the run's folder when the dataset is built, and a run whose statistics are not from all 748 stops there, before its first step.
- **No saved statistics are read.** The release keeps them in `meta/interiorgs_nav_stats.json` without the limit. With `action_statistics` in the config that file is refused if it lies in the folder, and each run and measure removes its own after computing it.
- **Decoding with this run's statistics.** `trained` checks that the saved `metadata.json` and `action_normalization.json` hold the counted statistics and writes the sha256 of the weights, metadata, conf and model config to `trained.json`. `gate.sh` compares the files with it before the losses, and the losses' own record after them. The driving server reads the run's `metadata.json` in place of the release's (`stope_ckpt.py`, the fix after eval-fs1-r2) and, with `config-eval-side.yaml`, now also needs `server.trained_weights.record`, that `trained.json` with its sha256: it refuses files that are not the ones of that run.
