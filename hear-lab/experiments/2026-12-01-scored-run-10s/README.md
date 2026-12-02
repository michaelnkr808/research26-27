# First scored run: MiDashengLM-Spatial on the three scenarios at 10 s

Item 4 of the baseline evaluation plan's order of work: does the model answer worse on a scene with one of three difficulties (a source that stops and returns, two sources that cross, three sources of one class) than on the same scene without it? Design, predictions and reading rules in `PLAN.md` (fixed before the run). How to run in `RUN.md`. Parameters in `config.yaml`, clips in `clips.yaml`. Progress in `LOG.md`.

**Status:** built, not run. PROPOSED values (S1 to S6) confirmed by the lead 2026-12-01 (`config.yaml` `proposals_confirmed_by_lead: 2026-12-01`; PLAN amendment of that date). The 40 speech clips' WAV hashes are filled (RUN.md step 0b). Next: the place-only pass on the Mac (approved by the lead 2026-12-01), then the rental.

Code (`src/`), all run on the Mac except the model stage:
- `questions.py`: every question and its answer key from the generator's ground-truth records only; the release's cyclic rotations and prompt form through the bring-up's `rotate_options` and `build_prompt` (imported).
- `prepare_run.py`: the scene generator's config with this run's overrides only, and the clip check (quiet-stretch rule, one clip per speaker, at least three non-speech classes).
- `peak_check.py`: the S3 stop between the render and the model.
- `run_scored.py`: the model stage, the release's own loader and generate function through the bring-up's `run_model.ReleaseModel`, one record per run, both parsers.
- `score.py`: scene and pair values, headlines with percentile bootstrap over pairs, leave-one-clip-out and leave-one-class-out, gates, verdicts, the (b) excess over the (a) floor, secondaries.
- `dry_pass.py`: listen-v1's committed ground truth through questions, made-up responses and the scorer, reaching every verdict.
- Tests: `cd src && /opt/homebrew/bin/python3.11 -m unittest test_questions test_score test_run_scored`.

The scene generator's changes for this run (per-scenario walk with the clip draw and audibility check before placement, retries in the next scene, the quiet-stretch clip rule, the audibility rule, (c) hard from speech only) are in `../2026-11-29-scene-generator/` (its PLAN amendment of 2026-12-01), each switched on only by this run's config.

Not committed (`results/.gitignore`): rendered audio, placements and responses derived from InteriorGS coordinates, pictures, logs, the input clips. To regenerate them: `RUN.md` with the same commit and clips.

## Limitations known before the run
- The scene pool leaves out six of the 98 scenes of the frozen order that the mesh builder cannot mesh: rooms with a non-simple outline (5) and rooms with polyline walls (1) (PLAN amendment 2026-12-01; source: the skipped-scene records in `place-only/pairs.jsonl` and `gen/pairs.jsonl`, `scenes_skipped`, `reason` starting "mesh:").

## Follow-ups
- Repair `hear-lab/src/geometry.py` for the two cases (non-simple room outlines, polyline walls) so the six scenes come back. Not this run.
