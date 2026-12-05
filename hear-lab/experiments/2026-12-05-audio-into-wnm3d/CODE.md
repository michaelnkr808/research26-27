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

## Stop D, the per-step check of T1 (PLAN section 6 "Stop D"; amendment 2026-12-05 "stop D design")

Values: `config-stopd.yaml`. How to run: `RUN-stopd.md`. Tests: `python3.11 -m unittest test_stopd` (made-up inputs; no
RLR, no encoder weights, no scene files; one test is skipped until stop A's `stopa_audio.py` is on the same branch).

| Part | File (`src/`) | Runs where |
|---|---|---|
| Pure parts: kept frames, the pre-roll and window end (stop A's rules restated), the window cut, the level and the fixed gain (S3-6), the bins and forms (S3-5), the host check, the failure rule, the room-disjoint split with forced test scenes, the step sets, the side helpers and agreements, section 6's bars and outcome, the occluded reading (one-channel test as a parameter) | `stopd_lib.py` | anywhere (numpy) |
| Audio: the run folder's `.gitignore` (`init-run`), the input lists and poses (`inputs`), the host check (`hostcheck`, exit 4 on a mismatch), the renders of the main draw and the 1 mm second draw through `stopc_paths.cmd_render` (`render`), the pre-rolled clips, windows and the check against Step 2's saved clip (`clips`), the gain (`gain`), the references and T1 (`features`) | `stopd_audio.py` | lists: Mac; render and clips: Linux x86-64 (RLR), thread caps 1; features: the `midasheng` environment, E1 on the GPU |
| The reading: the split, probes (a) and (b) per feature and form, scores per step set and input with the scene bootstrap, section 6, the occluded reading, the first-wavefront estimate, the two-draw agreement, the level after the gain (`report`); the Mac comparison of the two draws with noise-v1's clips (`twodraw-check`); the dry-run tables from saved records with SYNTHETIC features (`dryrun-tables`) | `stopd_analyze.py` | machine and Mac |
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
- `split.json`, `summary.json` (committed): the measures listed in the PLAN amendment, with the config's sha256, the
  command line and `REPO_COMMIT`; `predictions.jsonl` (local). `report` refuses to overwrite, and writes no
  `summary.json` from SYNTHETIC features.
- `env/`, `manifest.sha256` (committed), `steps.log` (local).
