# MiDashengLM-Spatial bring-up (baseline evaluation plan, item 2)

**Results (2026-11-30, `LOG.md`):** Part 1 reproduced (bringup-v1: the authors' 22 worked examples and their STAR-Bench spatial scores; bringup-v2: the 22 examples again). Part 2 PASS (bringup-v2): on 48 of our renders the model names the side correctly with two ears and with the ears swapped, and falls to about chance (leaning "left") on the one-channel version. Part 3: float32 inference on an A100 takes about a quarter of a second for 10 s of audio and about one second for 120 s, for a 4-token answer (a one-word direction); decoding longer answers costs more per token (not measured); the bfloat16 timing failed with a dtype error. The scene walk (PLAN amendment 2026-11-29) kept 4 of the 21 scenes tried. Design, pass rules and the PROPOSED choices are in `PLAN.md`; every parameter in `config.yaml` (the run refuses while `proposals_confirmed_by_lead` is `pending`); the rental steps in `RUN.md`; the step-by-step record in `LOG.md`.

What it does, in plain words: it gets the released MiDashengLM-Spatial model (Hugging Face `mispeech/midashenglm-spatial`, pinned by commit hash) running exactly as its authors run it, checks that it repeats the answers the authors publish (the 30 worked examples in their repo and, if confirmed, their STAR-Bench spatial rerun), then asks it "left or right?" on 48 renders of our own (telephone ring, RLR engine, MIT KEMAR head, InteriorGS train_seen rooms), with a one-channel control and a left/right-swapped control, and times one inference at 10, 30, 60 and 120 s of audio.

## Files
- `PLAN.md`: question, what was read, the model's input contract, the two reproduction routes, the known-answer test, the cost measurement, PROPOSED choices, predictions.
- `config.yaml`: pins (model revision, shard hashes, code hashes, authors' repo commit, benchmark revision), release settings, pass bars.
- `RUN.md`: machine, setup with pinned versions and hashes, downloads, run, copy-off with a manifest, destroy.
- `src/midasheng_lib.py`: the pure-Python parts (prompts in the release's form, the release's answer parser, the demo and known-answer scoring and verdicts, the position pick, the cost arithmetic). Tests: `src/test_midasheng_lib.py`, `src/test_pipeline_smoke.py` (the whole path with stand-ins for the RLR library and the model).
- `src/render_known_answer.py` (Linux, CPU, the Step 2 audio environment): the 48 clips. `src/run_model.py` (GPU, the release's environment): Part 1A, Part 2 scoring, Part 3 cost. `src/summarize_bringup.py`: the verdicts. `src/fetch.py`: the pinned downloads (model, STAR-Bench spatial subset, the scenes' two small files). `src/check_pins.py`: sha256 check of the downloaded files against `config.yaml`.
- Reused, not copied: `../../src/` (RLR binding, geometry, poses, box helpers) and `../2026-11-26-step2-audio-check/src/` (`step2lib.py`, `render_audio.py` preflight and source loader, `make_manifest.py`).

## Outputs and what is in git
Runs go to `results/<run>/` in the main checkout. `results/.gitignore` ignores everything except the manifest, the run settings, the verdicts, the worked-example answers, the STAR-Bench score files, the known-answer per-run table (scene id, position index, azimuth, condition, rotation, answer) and the cost table. Rendered audio and everything with listener or source positions are InteriorGS-derived and stay on the lead's Mac (`../../data/README.md`).

## Licences and terms
- Model: Apache-2.0 (Hugging Face API, 2026-11-29). Authors' repo: Apache-2.0. The vendored answer parser in `src/midasheng_lib.py` is from that repo, with its source and licence named in the file.
- STAR-Bench: cc-by-nc-4.0 (dataset card). Per-item outputs stay local.
- MIT KEMAR HRTF and the SoundSpaces telephone ring: as Step 2 (`../2026-11-26-step2-audio-check/README.md`); RLR is CC BY-NC 4.0; InteriorGS: `../../data/README.md`.

## Regenerate the files that are not committed
Rendered clips, positions, per-run answer files and the STAR-Bench per-item outputs are local only. To regenerate them: `RUN.md` steps 2 to 7 with the same commit and a new run folder name; the committed `manifest.sha256` lists every file with its size and sha256 so a loss is visible.

<!-- After the run: command to run, commit hash, outcome, where the outputs are, and links to the LOG entries. -->
