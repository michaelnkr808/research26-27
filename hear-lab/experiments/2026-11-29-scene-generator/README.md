# Scene generator: three test scenarios and their controls (10 s)

Item 3 of the baseline evaluation plan's order of work: a generator for the PI's three scenarios (a source stops and comes back; two sources cross; several sources of one class) and their one-difference controls, at 10 s, with a ground-truth record per scene, and one small rented run that renders a handful of scenes for the lead to listen to.

**Results:** listen-v1 (2026-11-30, commit 25730d2): all 12 scenes of the six pairs rendered, 0 errors, preflight 8 of 8 PASS; for listening only, nothing scored. Rendered audio and pictures are local only in the main checkout `results/listen-v1/gen/{clips,topdown}/`; committed records under `results/listen-v1/`. The files are 32-bit float with peaks above full scale (by design, PLAN "mixing"); plain players clip them. Details and cost in `LOG.md` 2026-11-30. Design in `PLAN.md` (PROPOSED values confirmed by the lead 2026-11-29, `config.yaml` `proposals_confirmed_by_lead`), how to run in `RUN.md`, progress in `LOG.md`. Parameters in `config.yaml`, clips in `clips.yaml`.

Code (`src/`): `scenelib.py` (scenario geometry, free space, line of sight, clips, gating, mixing with Step 2's crossfade, ground truth; pure numpy), `rlr_tracks.py` (all RLR calls), `generate_scenes.py` (the command), `pick_scenes.py` (the frozen scene order). Tests run on the Mac: `cd src && /opt/homebrew/bin/python3.11 -m unittest -v test_scenelib test_generate_smoke`.

Reused, not copied: `hear-lab/src/{rlr_binding,geometry,poses,c3lib}.py` and Step 2's `step2lib.py` (angle and side conventions, ITD estimate, crossfade reference) and `make_manifest.py`, imported from `../2026-11-26-step2-audio-check/src/`. No new shared module is added to `hear-lab/src/`: only this experiment uses `scenelib.py` now. When item 4's scored-run experiment needs it, it can move there with `git mv`, as route A's code did.

Clips: six in `clips.yaml`. The SoundSpaces telephone ring is for internal checks and listening only (no stated licence or origin); scored scenes will not be built on it. The five added 2026-11-30 (three LibriSpeech speakers, CC BY 4.0; ESC-50 vacuum and alarm, CC0) come from the literature list (PR #110), PLAN amendment of that date.

2026-12-01: config options for the scored run (per-scenario scene walk with pre-placement clip draw and retries, the quiet-stretch clip rule, the audibility rule, a fixed class for (c) hard), all absent here so the defaults are unchanged; PLAN amendment of that date.

Rerun: RUN.md step 0b (clips) and steps 2 to 5 with commit 25730d2, the same six clips and a new run name; placements are seeded, so the same scenes and poses come back (ray tracing may differ in detail).
