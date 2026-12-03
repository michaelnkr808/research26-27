# First scored run: MiDashengLM-Spatial on the three scenarios at 10 s

Item 4 of the baseline evaluation plan's order of work: does the model answer worse on a scene with one of three difficulties (a source that stops and returns, two sources that cross, three sources of one class) than on the same scene without it? Design, predictions and reading rules in `PLAN.md` (fixed before the run). How to run in `RUN.md`. Parameters in `config.yaml`, clips in `clips.yaml`. Progress in `LOG.md`.

**Status:** run scored-v1-gain (2026-12-02, scored-v1's rendered audio at the lead's shared gain of -1 dB) ran all 8,616 model runs after the known-answer check at the scored level passed; all three scenarios are NOT_READABLE because control-scene gates failed (counting in (b) and (c), side in (b)). Scores in `results/scored-v1-gain/model/score_summary.json`; details in LOG.md. The reading of the result is the planning lead's and the lead's. Earlier: run scored-v1 rendered the 360 scenes and stopped at the peak check (+6.83 dB). PROPOSED values (S1 to S6) confirmed by the lead 2026-12-01.

Code (`src/`), all run on the Mac except the model stage:
- `questions.py`: every question and its answer key from the generator's ground-truth records only; the release's cyclic rotations and prompt form through the bring-up's `rotate_options` and `build_prompt` (imported).
- `prepare_run.py`: the scene generator's config with this run's overrides only, and the clip check (quiet-stretch rule, one clip per speaker, at least three non-speech classes).
- `peak_check.py`: the S3 stop between the render and the model, on the files with the shared gain (`config.yaml` `peak_check.shared_gain_db`).
- `known_answer_check.py`: the known-answer check at the scored level (PLAN amendment 2026-12-02, part 2), the bring-up's Part 2 stage (`run_model.py --stages ka --ka-gain-db`) on bringup-v2's 48 clips turned up to the scored batch's largest two-ear peak; `run_scored.py` refuses without its PASS.
- `run_scored.py`: the model stage, the release's own loader and generate function through the bring-up's `run_model.ReleaseModel`, one record per run, both parsers.
- `score.py`: scene and pair values, headlines with percentile bootstrap over pairs, leave-one-clip-out and leave-one-class-out, gates, verdicts, the (b) excess over the (a) floor, secondaries, and the descriptive readout by level (`level_readout`, PLAN amendment 2026-12-02, part 3).
- `dry_pass.py`: listen-v1's committed ground truth through questions, made-up responses and the scorer, reaching every verdict.
- Tests: `cd src && /opt/homebrew/bin/python3.11 -m unittest test_questions test_score test_run_scored`.

The scene generator's changes for this run (per-scenario walk with the clip draw and audibility check before placement, retries in the next scene, the quiet-stretch clip rule, the audibility rule, (c) hard from speech only) are in `../2026-11-29-scene-generator/` (its PLAN amendments of 2026-12-01), each switched on only by this run's config, except the skip of scenes the mesh builder cannot mesh, which applies to every run (listen-v1 is unaffected: every scene it used builds).

Not committed (`results/.gitignore`): rendered audio, placements and responses derived from InteriorGS coordinates, pictures, logs, the input clips. To regenerate them: `RUN.md` with the same commit and clips.

## Limitations known before the run
- The scene pool leaves out the scenes of the frozen order that the mesh builder cannot mesh: seven of the 98, rooms with a non-simple outline (6) and rooms with polyline walls (1); the Mac place-only pass reached six of them (PLAN amendment 2026-12-01; source: the skipped-scene records in `place-only/pairs.jsonl` and `gen/pairs.jsonl`, `scenes_skipped`, `reason` starting "mesh:", and `timing.json` `scene_walk` `skipped_after_last_pair`). The result counts the ones the run actually reached.

## Follow-ups
- Repair `hear-lab/src/geometry.py` for the two cases (non-simple room outlines, polyline walls) so the seven scenes come back. Not this run.
