# Step 2: make the sound and check it

**Results:** first batch (`batch1-v1`, 12 episodes, 2026-11-29) **PASS**: 223 of 229 counted steps (line of sight, at least 20 degrees off the median plane) have the correct left/right sign (0.974; bar 0.90 on at least 200). The full set (100 episodes) is not run. Design and pass bar in `PLAN.md` (two amendments of 2026-11-29, both before any episode result), run steps in `RUN.md`, parameters in `config.yaml`, the run in `LOG.md` (entry 2026-11-29).

## batch1-v1 (2026-11-29)
- Where and cost: Vast.ai, 1x RTX 3090 (Oregon, instance 63220208), on-demand, 0.2033 USD/h, 1.26 h, 0.256 USD by the rate (0.287 USD by the credit read before and after). Estimate beforehand: 2 to 3 h.
- Code: branch `hear-lab-step2-audio-check`, audio at 715476d (`results/batch1-v1/render/run_config.json`); setup and pose export at b0efc35.
- Alignment: the re-rendered reference videos are byte-identical to route A check 2's (pixel difference 0).
- Preflight: 8 of 8 right after moving the test source 1 degree toward the front (first try: all-zero responses for an exactly axis-aligned path; PLAN amendment).
- Direction check: 1440 steps; 271 in line of sight; 229 counted; 223 correct; the 6 wrong are steps with no cue in one episode. Occluded steps: 0.33 agree with the true side (no bar). 7 of 12 episodes have no line-of-sight step; in 6 of them the source point is inside another object's box.
- Timing: simulate 0.063 s per step (one source, one binaural listener, threadCount 1 per worker), scene load 0.5 s, about 10 s of audio work per episode; pose export about 1 s per episode.
- Outputs: `results/batch1-v1/` in the main checkout (688 MB, manifest checked); in git only the allow-listed text files. Clips and top-down pictures for the lead's own listen and look: `render/clips/`, `render/topdown/` (local only).
- Regenerate the local files: `RUN.md` steps 2 to 5 at 715476d into a new run folder.

What it is: a ringing telephone at the target object of GN-Bench train_seen episodes, rendered with RLR and a measured head (MIT KEMAR) at the camera pose of every frame of the episode's reference-path video, with a check that the left/right timing cue points to the true side.

## Files
- `episode_order.txt`: the frozen episode order (ids only, 686, balanced visible / not visible), made by `src/pick_episodes.py` from the route A check 3 train_seen table (local only).
- `src/step2lib.py`: the pure-numpy parts (sides and azimuths, the ITD estimate, the counting rule, looping, clip synthesis, downmix, episode pick, tallies and the bar). Tests: `src/test_step2lib.py`, `src/test_render_smoke.py` (the whole audio path with a stand-in for the Linux-only library).
- `src/export_poses.py` (GN0 `bae` environment, GPU): the released reference-path renderer, recording each frame's pose.
- `src/render_audio.py` (Linux, CPU): impulse responses, clips, the direction check, timing. `src/draw_topdown.py`: the pictures. `src/summarize.py`: the verdict and tallies. `src/make_manifest.py`: the sha256 manifest.
- Shared code in `../../src/` (`rlr_binding.py`, `geometry.py`, `poses.py`, `gnbench_copy.py`, `c3lib.py`, moved there from route A on 2026-11-26).

## Outputs and what is in git
Runs go to `results/<what>-v<N>/` in the main checkout. `results/.gitignore` ignores everything except the manifest, the run settings, the per-episode tallies, the summary, the preflight, the export's settings and alignment check, and the environment lists (`PLAN.md` section 8). Clips, impulse responses, videos, poses, per-step records and pictures are InteriorGS-derived and stay on the lead's Mac only, in one copy. To regenerate them: `RUN.md` steps 2 to 5 at the same commit, into a new run folder; the committed manifest lists every file with its size and sha256 so a loss is visible.

## Licences and terms to settle before audio leaves the lab
- MIT KEMAR HRTF (`mit_kemar_normal_pinna.sofa`): the licence is **not verified**. MIT's KEMAR page says the measurements are "made available to the research community"; no formal licence was found (route A, 2026-11-20). Fine inside the lab; settle it before any rendered audio leaves the lab (a paper's supplementary audio, a released dataset). Cite Gardner and Martin 1994.
- SoundSpaces telephone ring: SoundSpaces calls its sounds "copyright-free"; the SoundSpaces code is CC-BY-4.0. No licence file for the sounds themselves was read (`../../data/README.md`, "SoundSpaces sounds").
- InteriorGS-derived outputs (clips, pictures): may appear only as paper figures with a citation (`../../data/README.md`).
- RLR-Audio-Propagation is CC BY-NC 4.0 (`../../data/README.md`).

<!-- After the run: command to run, commit hash, outcome, where the outputs are, and links to the LOG entries. -->
