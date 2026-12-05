# Encoder check: code layout and file formats

How the parts of the code fit together. Design and rules: `PLAN.md`; every value: `config.yaml`. Run from `src/` with
`/opt/homebrew/bin/python3.11` on the Mac (tests, placement) or the run environment on the rented machine.

## Parts
| Part | Files (`src/`) | Runs where |
|---|---|---|
| Scenes: room and clip split, still-scene designs (R1 to R3), placement, render from the placement file, listening subset | `still_scenes.py`, `test_still_scenes.py` | split and placement on the Mac (needs the 98 scenes' `structure.json` and `labels.json`, local only); render on Linux x86-64 (RLR) |
| Features: level rule, the three inputs, E1 taps T1 to T3, E2 patches and direction token, the hand-crafted reference | `features.py`, `run_features.py`, `test_features.py` | tests on the Mac (randomly initialised small copies); real runs on the GPU machine |
| Read-out and scoring: probes, measures, bootstrap, reading rules, R4 and known-answer labels | `readout.py`, `run_readout.py`, `test_readout.py` | tests on the Mac (made-up features); real runs on the GPU machine |
| Cue table (descriptive, PLAN amendment 2026-12-04): per R1 render, the ground-truth azimuth beside the level difference, time difference and correlation between the ears | `cue_table.py`, `test_cue_table.py` | tests on the Mac (made-up two-ear signals); the real table on the GPU machine's CPU beside the encoders (RUN.md 2h) |
| B2, post hoc (PLAN amendment 2026-12-05): Spatial-AST's own azimuth head on a run's saved direction tokens, no probe; settings in `../config-b2-sast-head.yaml` | `sast_head.py`, `test_sast_head.py` | Mac CPU (needs the release checkpoint, size and sha256 as `config.yaml`); tests with a made-up head |
| B1, post hoc (PLAN amendment 2026-12-05): the pooled probes retrained at 400 and 800 epochs on main-v1's saved features, compared; settings in `../config-b1-e400.yaml`, `../config-b1-e800.yaml` | `b1_compare.py`, `test_b1_compare.py` (and `run_readout.py`'s `loss_history.jsonl`) | Mac CPU (needs main-v1's features); tests with made-up features |
| Shared | `_paths.py`, `common.py` (config load and refusal, uid helpers) | |

## Scene uid
`<level>-<length>-<set>-<index>`, for example `R2-10-train-0007`, `R1-30-test_30-0123`. Level R1, R2, R3; length 10 or 30;
set train, test_a, test_b, test_30; index 4 digits. R4 keeps the scored run's scene uid (`b_cross-07-hard`); the
known-answer clips keep the bring-up's clip id with the prefix `KA-`.

## scenes.jsonl (committed; listener frame only, nothing in scene coordinates)
One line per still scene:
```
{"uid": "R2-10-train-0007", "level": "R2", "length_s": 10.0, "set": "train", "index": 7,
 "room": "0016_840873", "room_split": "train", "clip_split": "train",
 "sources": [{"source_id": "s0", "class": "dog", "clip_id": "esc_dog_155312",
              "azimuth_deg": 74.2, "distance_m": 2.31, "elevation_deg": 0.0, "start_offset_samples": 12345},
             {...}],
 "place": {"tries": 41, "rooms_skipped": [], "place_s": 0.12}}
```
`azimuth_deg` is `scenelib.relative` of the placed position (+left, 0 ahead, in (-180, 180]), so it is the value the
render uses, not only the drawn one. Ground-truth files written by the render repeat these fields.

## placements.jsonl (local only, InteriorGS-derived)
One line per scene: uid, room, eye, fwd, heading_deg, positions (scene frame) per source, and the sha256 of
`scenes.jsonl` it belongs to. The render refuses a placement file whose hash does not match.

## Audio
`<run>/audio/<uid>.wav`: two-ear float32 at 44.1 kHz, channel 0 = left. R4 reads the scored run's re-render
(`<run>/r4/gen/clips/<scene_uid>_two_ear.wav`); the known-answer clips the bring-up's files.

## Features (`<run>/features/`)
- File list for an extraction: `make_file_lists.py` writes `file_list.jsonl` from `scenes.jsonl`, the known-answer
  `clips.csv` and the R4 ground truth, one line per file: `{"uid", "wav", "inputs": {input: [offsets]}, "frames"}`
  (training files two_ear only; set A three inputs; set B two_ear and one_channel; test_30, R4 and the known-answer
  clips three inputs; the level readout two_ear at 0, -10, +10 dB). `run_features.py` takes each file's inputs and
  offsets from it; `--inputs` and `--offsets` only narrow.
- Pooled: `features/<encoder>/<tap>/<input>/<offset>/pooled.npz` with `uids` (N,) str and `X` (N, D) float32.
  encoder e1 (taps t1, t2, t3), e2 (patches, dirtoken), ref (ild_ipd, ild); input two_ear, swapped, one_channel;
  offset `0`, `m10`, `p10` (dB around the level rule).
- Per frame (two_ear, offset 0 only): `features/<encoder>/<tap>/two_ear/0/frames/<uid>.npy`, (T, D) float32, and
  `frames_meta.json` with the frame rate (E1 T1, T2 25 per second; T3 5 per second; E2 64 per 10.0 s window; ref as its hop).
- `features/<encoder>/gains.jsonl`: per file and input the gain (dB), the RMS before and after, and the peak after.
- `features/<encoder>/timing.json`: seconds per file of the timing batch and of the whole pass.

## Read-out (`<run>/readout/`)
`predictions.jsonl` (per file, source, probe, input and offset, the three seeds as a list) and `summary.json` (per encoder, tap, level, set, length,
input: measures with their intervals, the gate, the reading of PLAN section 6). Committed. A rerun refuses to overwrite
either file. Labels: the outcomes of PLAN section 6 (`R1_R2_pass`, `R1_passes_R2_fails`, `T1_or_T2_pass_T3_fails`,
`T3_passes`, `B_passes_A_fails`, `stop_R1_or_gate_fails`, `reference_fails_R2`), plus `gate_not_run` and
`R1_not_run` when the known-answer clips or R1 were never measured (never read as a failure).
Epochs (PLAN amendment 2026-12-04): `probes.optimizer.epochs` 300 for the pooled probes; `probes.per_frame.optimizer`
(merged over `probes.optimizer`) sets 20 for the per-frame probes. Optional keys, unset: `probes.optimizer.updates` (a
fixed number of updates for the pooled probes), `probes.per_frame.train_frame_stride` and
`probes.per_frame.optimizer.updates` (per-frame probes; the stride-5 / 10,000-update proposal was withdrawn).

## Cue table (`<run>/cues/r1_cues.csv`)
Written once by `cue_table.py --run <run>` (refuses to overwrite; stops if an R1 render is missing). One row per R1 scene
(10 s and 30 s, every set), measured on `audio/<uid>.wav` over the whole clip; sign rule for every cue: positive = the
left ear louder or earlier, as the azimuth (+ left).
```
uid, length_s, set, room, class, azimuth_deg, distance_m        from ground_truth/<uid>.json
ild_db_all, ild_db_lt1k, ild_db_1k_4k, ild_db_gt4k             10 log10(left power / right power): 20 Hz up, 20 Hz to 1 kHz, 1 to 4 kHz, 4 kHz up
itd_ms_low, itd_ms_low_phat                                     cross-correlation peak, 200 to 1,500 Hz, within +-1.2 ms; plain and phase transform
itd_ms_high_phat                                                1,500 to 6,000 Hz, phase transform
r0_200_800, r0_800_2k, r0_2k_6k, r0_6k_16k                      zero-lag correlation between the ears in the band
```
Descriptive only: no bar, no reading rule reads it (PLAN amendment 2026-12-04).

## B2: Spatial-AST's own azimuth head (`results/b2-sast-head-v1/`, post hoc, PLAN amendment 2026-12-05)
`python sast_head.py --checkpoint <finetuned.pth> --run <run> [--out <dir>]`. Loads only `azimuth_head.weight` (360, 768)
and `azimuth_head.bias` (360,) from the checkpoint (size and sha256 against `config.yaml` `encoders.e2.checkpoint`, then
`torch.load(weights_only=True)` with `features.E2_ALLOWED_GLOBALS`), applies them to
`features/e2/dirtoken/<input>/0/pooled.npz` and scores the argmax with `readout.score_azimuth` and `config.yaml` `scoring`.
Groups, inputs, measures and the candidate conventions are in `config-b2-sast-head.yaml`; the primary convention is C1,
fixed in `sast_head.py` (`PRIMARY`; a config naming another primary or another C1 is refused). The output is a run folder
of its own beside the run it reads (default `<run>/../b2-sast-head-v1/`, i.e. `results/b2-sast-head-v1/` for main-v1, so
main-v1's files and manifest are untouched) and must not exist. Measures only: no bar, no label.
- `summary.json`: `meta` (checkpoint path, bytes, sha256 and the keys used; the B2 config's path and sha256; scoring;
  conventions with `primary` and the formula `ours = wrap180(sign * argmax_index + offset_deg)`; files per group and
  input; notes) and `rows`: per group, input and candidate convention, `score_azimuth`'s `lr`, `fb`,
  `median_err_deg`, `flip_share` (each `{mean, lo, hi}`, one prediction per file), `n_items`, `n_lr_scored`,
  `n_expected`, `n_missing`, `primary` and `n_pred_on_axis` (predictions exactly at 0 or 180 degrees, which
  `readout.side` counts as right); one more row per group and input with `convention: null` and `argmax`
  (`n_distinct`, `mode_index`, `mode_share`); a row with `note` when an input's pooled file is missing. `flip_share` is
  against the true side (on the swapped input 1 - its `lr`), so it reverses between C1 and C2. Per group with both
  inputs, one row with `input: "swapped_vs_two_ear"`, `convention: null`, `same_under_every_candidate: true`:
  `side_change` `{mean, lo, hi}` (per file, matched by uid: exchanged-ears side differs from the same file's two-ear
  side; true azimuth scorable for left/right; room bootstrap), `n_items`, `n_lr_scored`, `n_on_axis_left_out` (files
  with a prediction at head index 90 or 270, left out).
- `predictions.jsonl`, one line per group, input and file:
  `{"group", "input", "uid", "room", "true_azimuth_deg", "argmax_index", "max_logit", "pred_azimuth_deg": {"C1": .., "C2": .., "C3": .., "C4": ..}}`.
  `argmax_index` k is k degrees in the release's frame; any other convention is re-derived from it.
- `logits_<input>.npz`: `uids` (N,) str and `logits` (N, 360) float32 for every file of that input's pooled file
  (training files included), not committed (arrays).

## B1: the pooled probes retrained longer (`results/b1-recheck-v1/`, post hoc, PLAN amendment 2026-12-05)
`config-b1-e400.yaml` and `config-b1-e800.yaml` are copies of `config.yaml` with only `probes.optimizer.lr` (1e-3), `probes.optimizer.epochs`
(400, 800) and `probes.per_frame.enabled` (false) changed. `run_readout.py` also writes `loss_history.jsonl` (any run; a rerun refuses to
overwrite it as it does the other two files): one line per probe and seed,
```
{"encoder", "tap", "probe": one_source | per_class | two_slot | count, "level": R1 | R2 | R3 | null (count), "class": <class> | null,
 "seed", "n_train", "epochs", "final_loss", "train_acc", "losses": [mean of the epoch's batch losses, one per epoch]}
```
`final_loss` is the loss on the whole training set after the last epoch (the same number as `summary.json`'s `final_loss`);
`summary.json` `meta` now also holds `pooled_optimizer` and `per_frame_enabled`. `b1_compare.py` (ours) puts the two lengths and
main-v1 side by side: `python b1_compare.py --b1 <results>/b1-recheck-v1 [--main <results>/main-v1/readout] [--epochs 400 800]` writes
`compare.json` there (refuses to overwrite) and prints the table. `compare.json`: `meta` (rule, optimisers, unmatched probe seeds),
`taps` per `enc/tap` (`labels` and `encoder_labels` at `short`, `long`, `main_v1`; `labels_differ_short_long`; `gate`; `reading_parts` as
`R1/two_ear_lr_lower`, `R2/B/passed` ... with the three values; `converged` counts, `by_item` R1_and_gate, R2, R3) and `probes` (per probe and
seed: final losses at both lengths, `difference`, `converged`, training accuracy, `draft_rule_met_short` and `_long`, descriptive). Converged:
`|final_loss_long - final_loss_short| <= 0.01`. Tests: `test_b1_compare.py`; the loss recording and the config copies in `test_readout.py`.

Run on the Mac after the pull request merges (about 35 to 40 minutes in all, timed estimate in the PLAN amendment; `OMP_NUM_THREADS=8` is the
Mac's performance-core count). Every input and output is an absolute path into the MAIN checkout's `results/`, so the commands run the same from
the main checkout's `src/` or from a worktree's `src/` (the config copy comes with the code, so `../config-b1-eNNN.yaml` is the one of the
`src/` you run from). `--known-answer` must be given: its default is taken from the code's own experiment folder, which in a worktree has no
`results/`; `--no-r4` leaves the other results-relative default (R4's ground truth) unused. The output folders must not exist.
```
X=/Users/michaelr808/Desktop/research/research26-27/hear-lab/experiments
OMP_NUM_THREADS=8 /opt/homebrew/bin/python3.11 run_readout.py --scenes $X/2026-12-03-encoder-check/results/main-v1/scenes.jsonl --features $X/2026-12-03-encoder-check/results/main-v1/features --out $X/2026-12-03-encoder-check/results/b1-recheck-v1/e400 --config ../config-b1-e400.yaml --known-answer $X/2026-11-29-midasheng-spatial-bringup/results/bringup-v2/known_answer/clips.csv --no-r4 --device cpu
OMP_NUM_THREADS=8 /opt/homebrew/bin/python3.11 run_readout.py --scenes $X/2026-12-03-encoder-check/results/main-v1/scenes.jsonl --features $X/2026-12-03-encoder-check/results/main-v1/features --out $X/2026-12-03-encoder-check/results/b1-recheck-v1/e800 --config ../config-b1-e800.yaml --known-answer $X/2026-11-29-midasheng-spatial-bringup/results/bringup-v2/known_answer/clips.csv --no-r4 --device cpu
/opt/homebrew/bin/python3.11 b1_compare.py --b1 $X/2026-12-03-encoder-check/results/b1-recheck-v1 --main $X/2026-12-03-encoder-check/results/main-v1/readout
```
Committed from this check: `compare.json` and the two `summary.json` files (`results/.gitignore`); `loss_history.jsonl` and `predictions.jsonl` stay local.
The per-epoch loss is the plain mean of that epoch's batch losses (the last batch of an epoch is smaller and is not weighted up).
