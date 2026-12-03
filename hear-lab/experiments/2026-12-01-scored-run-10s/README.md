# First scored run: MiDashengLM-Spatial on the three scenarios at 10 s

Item 4 of the baseline evaluation plan's order of work: does the model answer worse on a scene with one of three difficulties (a source that stops and returns, two sources that cross, three sources of one class) than on the same scene without it? Design, predictions and reading rules in `PLAN.md` (fixed before the run). How to run in `RUN.md`. Parameters in `config.yaml`, clips in `clips.yaml`. Progress in `LOG.md`.

**Status:** run scored-v1-gain (2026-12-02) done: all three scenarios NOT_READABLE (control-scene gates failed); see "Result" below. Next step is the lead's decision after the PI meeting of 2026-12-03. PROPOSED values (S1 to S6) confirmed by the lead 2026-12-01.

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

## Result (run scored-v1-gain, 2026-12-02)

Run scored-v1-gain gave the model scored-v1's rendered audio at the lead's shared gain of -1 dB (PLAN amendment 2026-12-02), after the known-answer check at the scored level passed (two-ear 0.993, ears exchanged 0.944, one-channel 0.465 of runs correct; bar 0.90, 0.90, at most 0.60). All 8,616 runs were scored; no parser disagreement, nothing unparsed. Source: `results/scored-v1-gain/model/score_summary.json`, `ka_check.json`; LOG.md 2026-12-02.

**Verdicts: a_gap, b_cross and c_same_class are all NOT_READABLE** (PLAN section 6): gates on the control scenes failed, so no hard-against-control gap is read in any scenario (`verified`, the scorer's output). What the control scenes show is the result:
- **Counting (K).** Plan statistic (mean scene value, control scenes, two-ear, 95 % bootstrap over pairs): one source (a_gap) 1.000 [1.000, 1.000], gate passed; two sources (b_cross) 0.321 [0.217, 0.433] and three sources (c_same_class) 0.129 [0.071, 0.196], both failing the 0.25 bar. Answers by truth, pooled over runs (descriptive, two-ear): with one source the model answers "One" every time on the controls (240 of 240); with two sources "One" about two thirds of the time (163 of 240 on the controls, 160 of 240 on the hard scenes); with three sources "Two" nearly always (205 of 240 on the controls, 239 of 240 on the hard scenes), and never "Three" for three voices (0 of 240 on the hard scenes, which are three speakers by design; 31 of 240 on the controls, three sources of different classes).
- **Which side a named source is on (B1, B2, b_cross).** On the controls near the constant-answer bar: B1 0.564 [0.519, 0.611] against 0.525, B2 0.544 [0.497, 0.594] against 0.508; both gates failed.
- **Swap (B3).** "Yes" about nine times in ten in both variants, pooled over runs (descriptive, two-ear): 113 of 120 on the hard scenes (truth "Yes"), 106 of 120 on the controls (truth "No").
- **Side at the end, one moving source (A1, a_gap).** Gate passed: 0.921 [0.853, 0.977] on the controls against a bar of 0.542.

**Reported without a verdict** (PLAN section 5, mean scene values, two-ear unless named; descriptive, and not read as a gap or a reversal, since (a) and (c) are NOT_READABLE): C1 and C2 (c_same_class) are well above the one-channel input and higher on the hard scenes than on the controls (C1 0.956 hard, 0.748 control; C2 0.920 hard, 0.833 control; one-channel 0.40 to 0.55). A2 (a silence of more than two seconds) is about one half on the hard scenes (0.542) and 0.975 on the controls. No reading beyond that.

**The (b) excess over the (a) floor** is +0.385 [+0.306, +0.452] (the hard scenes' B2 answers name the starting side 0.464 of the time, against 0.079 for (a)'s single moving source). The planning lead's reading of 2026-12-02: the words "identity switch" are not used for (b). (b) is NOT_READABLE: on the controls the model names a named source's side at about the best constant answer, so a starting-side share of 0.464 on the hard scenes is what guessing gives, not a switch. The plan's verdict order puts NOT_READABLE first, and nothing under it is read as a gap. `score.py` still prints "'identity switch' may be used for (b)" whenever the excess interval is above zero; that line is to be fixed by a small pull request (print it only when (b)'s verdict is not NOT_READABLE).

**Readout by level** (descriptive, PLAN amendment 2026-12-02, part 3): 110 scenes whose two-ear file, before the gain, peaks above the largest of the bring-up's 48 known-answer clips (3.4894), 250 not; the answers on the two groups are close (for example b_cross control B2 0.567 against 0.533, c_same_class control K 0.125 against 0.132). Full table: `score_summary.json` `level_readout`.

Cost: one A100 SXM4 80 GB on Vast.ai, 2.10 h, about 2.17 USD (`../../compute/vastai-rentals.csv`). What comes next is the lead's decision after the PI meeting of 2026-12-03.

## Limitations known before the run
- The scene pool leaves out the scenes of the frozen order that the mesh builder cannot mesh: seven of the 98, rooms with a non-simple outline (6) and rooms with polyline walls (1); the Mac place-only pass reached six of them (PLAN amendment 2026-12-01; source: the skipped-scene records in `place-only/pairs.jsonl` and `gen/pairs.jsonl`, `scenes_skipped`, `reason` starting "mesh:", and `timing.json` `scene_walk` `skipped_after_last_pair`). The result counts the ones the run actually reached.

## Follow-ups
- Repair `hear-lab/src/geometry.py` for the two cases (non-simple room outlines, polyline walls) so the seven scenes come back. Not this run.
