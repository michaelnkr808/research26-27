# Scene generator: three test scenarios and their controls (10 s)

Item 3 of the baseline evaluation plan's order of work: a generator for the PI's three scenarios (a source stops and comes back; two sources cross; several sources of one class) and their one-difference controls, at 10 s, with a ground-truth record per scene, and one small rented run that renders a handful of scenes for the lead to listen to.

**Results:** none yet. Design in `PLAN.md` (PROPOSED values not confirmed; the generator refuses to run until they are), how to run in `RUN.md`, progress in `LOG.md`. Parameters in `config.yaml`, clips in `clips.yaml`.

Code (`src/`): `scenelib.py` (scenario geometry, free space, line of sight, clips, gating, mixing with Step 2's crossfade, ground truth; pure numpy), `rlr_tracks.py` (all RLR calls), `generate_scenes.py` (the command), `pick_scenes.py` (the frozen scene order). Tests run on the Mac: `cd src && /opt/homebrew/bin/python3.11 -m unittest -v test_scenelib test_generate_smoke`.

Reused, not copied: `hear-lab/src/{rlr_binding,geometry,poses,c3lib}.py` and Step 2's `step2lib.py` (angle and side conventions, ITD estimate, crossfade reference) and `make_manifest.py`, imported from `../2026-11-26-step2-audio-check/src/`. No new shared module is added to `hear-lab/src/`: only this experiment uses `scenelib.py` now. When item 4's scored-run experiment needs it, it can move there with `git mv`, as route A's code did.

Clips: only the SoundSpaces telephone ring is in hand, and it is for internal checks and listening only (no stated licence or origin); scored scenes will not be built on it.

<!-- After the run: command to run, commit hash, outcome, where the outputs are, the command that regenerates the local-only files, and links to the LOG entries. -->
