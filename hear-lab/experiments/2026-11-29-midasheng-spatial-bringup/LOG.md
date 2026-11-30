# Experiment log: MiDashengLM-Spatial bring-up

Step-by-step record of running this experiment (rentals, errors, reruns, exact numbers). Append-only, newest at the bottom. The direction's `../../LOG.md` keeps short summaries that point here. Entry template: `_standards/04-documentation.md`.

<!-- Entries are added by the experiment lead when the run happens. Skeleton for the run entry:

## YYYY-MM-DD [agent, lead, experiment] (run <name>: <one-line outcome>)
**Approvals.** (the lead's confirmation of the PROPOSED values, the rental OK)
**Compute.** (machine, GPU, price per hour, created, destroyed, hours, cost, the estimate given beforehand)
**Code.** (branch, commit, the pinned revisions as run)
**Steps and issues, in order.**
**Result.** (Part 1A, 1B, 2, 3 verdicts and numbers, from summary.json)
**Timing.**
**Copy-off.** (manifest check)
**Not done.**
-->

## 2026-11-29 [agent, lead, experiment] (bringup-v1: Part 1 reproduced; Part 2 stopped at clip placement; Part 3 not run; instance destroyed)
**Approvals.** P1 to P8 and the rental: the lead's "yes to all" in this window (2026-11-29), after the quote of an A100 80 GB at about 1.10 USD/h, 2 to 3 h, stop at 5 h. The quoted offer was gone; its twin on the same host type was rented (posted in this window before create).

**Compute (Vast.ai).** Offer 44032566, instance 63232722, machine 143173, Czechia, 1x A100 SXM4 80 GB, driver 595.91.07 (CUDA 13.2), 32 effective cores, host reliability 0.9961, on-demand, 150 GB disk, image `nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04`, 1.13 USD/h (dph_total incl. disk). Created 2026-11-29T22:59:09Z, destroyed 2026-11-30T00:15:25Z: 1.27 h, 1.44 USD by the hourly rate. Credit 244.993 USD before create, 242.082 just before destroy, 242.066 20 s after: 2.93 USD by the credit read. The gap to the hourly rate is not explained here (network download of about 37 GB is the likely part, `speculative`; late charges may still settle). Estimate given beforehand: about 3 USD. No instances remain.

**Code.** Commit e22f2c9 on hear-lab-midasheng-bringup (`git archive`).

**Steps.**
1. Setup: the first script stopped after `nvidia-smi | head -4` (SIGPIPE under `set -o pipefail`; the lead's script, not RUN.md); resumed from there. Miniconda installer sha256 checked by the lead against the repo.anaconda.com listing before the run (matches). torch 2.8.0+cu128, torchaudio 2.8.0, transformers 4.57.6, CUDA 12.8, A100. Model at the pinned revision: all pins OK (`env/model-pins.txt`). STAR-Bench: 502 items, 0 audio missing, pins OK. RLR, HRTF, wav hashes OK. 8 of 8 scene files; token removed. Unit tests on the machine: both suites OK.
2. Part 2 render, first try: exit 134 "free(): invalid pointer" with no output (buffered; kept as `render-try1-crash-console.log`). Rerun with `python -X faulthandler -u` into a scratch folder (kept as `known_answer-try2-positions/`, local): preflight 8 of 8 PASS; scene 0168_840093 gave its 2 listener positions; 0754_840890, 0180_840102 and 0358_840577 gave only 1 of 2 each ("only 1 of 2 positions found"); 12 clips rendered, their interaural cue sign matches the true side on 12 (not barred); exit by the PLAN's rule (a scene cannot give its positions: stop, nothing substituted). The first try's crash is most likely the same run aborting at interpreter exit after the stop (`speculative`: the unbuffered rerun printed everything up to the stop and did not crash).
3. Part 1A (demo stage only): **PASS**, 22 of 22 closed-choice items pick the authors' recorded option (bar 20 of 22); 22 of 22 equal the ground truth; 0 of 8 open-ended exact matches (no bar). Generation 0.55 s median per item (includes file load).
4. Part 1B, the authors' `run_starbench.sh` unchanged, MODE=both: **AA 70.25 %, ACR 64.14 %** over 1506 runs and 502 samples, against the published 70.3 and 64.1 (bar: within 5.0 points each): reproduced. Channel-swap report: AA 79.7, ACR 72.56 over 532 runs and 266 samples (published Channel-Swap ACR 72.6; no bar). About 8 min for the standard mode.
5. Not run: Part 2 (the model on our clips) and Part 3 (cost timing), which need the clips. `summarize_bringup.py` not run.

**Decision asked of the lead (in this window, not answered before the session closed):** keep the 48-clip design unchanged and take listener positions by walking further down the same frozen scene order until 8 positions are found (no scene chosen by outcome), as a dated PLAN amendment before any model answer on our clips; the alternative (shorter distance or other angles) changes the test and is not recommended. The instance was destroyed at session close; Part 2 and Part 3 need a new rental (setup about 20 min).

**Copy-off.** Manifest on the machine, rsync to `results/bringup-v1/` in the main checkout (62 MB), `make_manifest.py --check`: manifest OK. Committed: the allow-listed files, scanned first (no tokens, paths, emails, IPs or box-derived counts).

## 2026-11-30 [agent, lead, experiment] (bringup-v2: Part 1A PASS again; Part 2 PASS on 48 clips after the scene walk; Part 3 float32 timed, bfloat16 failed; instance destroyed)
**Approvals.** PLAN amendment 2026-11-29 (scene walk): the lead's "1. yes that sounds fine", passed on verbatim by the planning session. Rental: the user's "yes go for it" in this window (2026-11-29, local) after the quote below; "2. yes go for it" earlier covered the rental in principle, the quote then named the machine.

**Compute (Vast.ai).** Quoted: offer 59858178, A100 SXM4 80 GB, New Jersey, machine 142282, 1.335 USD/h, about 1 h, stop at 2 h. That offer id was gone at create; offer 59858171 on the same machine 142282 at the same price was rented. Instance 63244697, 1x A100 SXM4 80 GB, driver 595.91.07, 16 effective cores, 128 GB RAM, host reliability 0.9978, on-demand, 150 GB disk, image `nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04`, 1.375 USD/h with disk (dph_total). Created 2026-11-30T01:02:12Z, destroyed 01:25:31Z: 0.39 h, 0.53 USD by the hourly rate. Credit 242.031 before create, 241.462 just before destroy, 241.462 20 s after: 0.57 USD by the credit read. Estimate given beforehand: about 1.40 USD (about 1 h). No instances remain.

**Code.** hear-lab-midasheng-bringup: setup and the first render at 1b9b545; the second render and the model stages at 1b02852 (fix below), both by `git archive`.

**Steps and issues, in order.**
1. SSH refused at first: the team account has no saved SSH key; `vastai attach ssh 63244697 <Mac public key>` fixed it (about 3 min lost).
2. Setup (`setup-v2.sh`, kept in the run folder; RUN.md steps 3a, 3b, 3c, 3e, 3f, 3g; 3d STAR-Bench skipped since Part 1B is off): 01:08:07 to 01:16:13Z, 8 min. Added to RUN.md's commands: `conda tos accept` for the two default channels (non-fatal), checks written as explicit comparisons (no `| head` under pipefail). All hashes and pins OK (Miniconda, authors' repo f314b34, demo manifest, model pins OK, RLR commit and library, ldd, HRTF, telephone); torch 2.8.0+cu128, transformers 4.57.6, CUDA 12.8, A100-SXM4-80GB; 48 of 48 scene files (first 24 distinct scenes); no token file left. Unit tests on the machine: bringup 38 OK (skipped=1), Step 2 36 OK.
3. Render, first try (commit 1b9b545): preflight 8 of 8 PASS; scenes 0 to 10 of the order rendered or skipped as designed, then scene 0154_840069 (order index 11) raised "no candidate listener position" (no grid point clears walls and boxes) instead of being skipped: exit 1, nothing substituted. The folder is kept as `known_answer-try1-nocandidate/` (local); its console log was overwritten by a refused rerun (the `--out exists` guard), the lines above are from the session transcript. Fix (commit 1b02852): that case returns a scene error like "only N of 2 positions found", so the walk skips it; geometry only, as the amendment says. Mac unit tests OK before re-upload.
4. Render, second try (1b02852): preflight 8 of 8 PASS; 21 of the 24 allowed scenes tried, **4 kept** (0168_840093, 0710_841546, 0687_841511, 0821_841631; order indices 2, 5, 19, 20), **17 skipped**: 0754_840890, 0180_840102, 0358_840577, 0198_840131, 0682_841506, 0292_840753, 0553_840921 (1 of 2 positions); 0575_840970, 0561_840937, 0280_840772, 0284_840761, 0890_840351, 0817_841276, 0495_840883, 0236_840815, 0619_841193 (0 of 2); 0154_840069 (no candidate position). 48 clips; interaural cue sign matches the true side on 48 of 48 (not barred). Render wall time 40 s. 0168_840093 drew as in bringup-v1 (same seed by order index).
5. Model (`run_model.py --stages demo,ka,cost`, about 6 min in all): GPU check at 6 min found the run already finished (exit 0), so no mid-run utilisation reading.

**Result** (`summary.json`, `known_answer/ka_summary.json`, `cost/cost.json`).
- Part 1A: **PASS**, 22 of 22 closed-choice items match the authors' recorded option (bar 0.90), 22 of 22 correct against the ground truth; 0 of 8 open-ended exact. Part 1B: not rerun (bringup-v1: AA 70.25, ACR 64.14, reproduced). Part 1 verdict as printed: REPRODUCED (1A PASS, 1B NOT_ENABLED); it rests on bringup-v1 for 1B (same pins). Channel-level check (weak evidence on channel order, level only): left-truth items channel 0 louder 8, channel 1 louder 0; right-truth items 1 and 3.
- Part 2: **PASS**. Two-ear 143 of 144 runs correct (0.993, Wilson 95% 0.962 to 0.999; bar 0.90); left/right-swapped 139 of 144 (0.965; bar 0.90, scored against the swapped side); one-channel 70 of 144 (0.486, Wilson 0.406 to 0.567; bar at most 0.60). Two-ear by scene: 1.0, 0.972 (0710_841546), 1.0, 1.0; by azimuth 30/60/90: 0.979, 1.0, 1.0; the one miss answered "ahead". All-rotation ACR two-ear 0.979, swapped 0.917, one-channel 0.313. One-channel answers lean left (105 left, 23 right, 16 ahead), so its near-chance share comes from a bias, not from a coin flip; channel-order rule (reversed) not triggered.
- Part 3 (float32, A100, base clip 0168_840093_p0_az+30, 5 runs each, 4 new tokens): median 0.25 s at 10 s of audio, 0.40 s at 30 s, 0.59 s at 60 s, 1.02 s at 120 s (longer inputs tiled from the 10 s clip); weights 33.7 GB, peak 31.5 to 31.9 GiB allocated as printed. bfloat16: failed with "expected mat1 and mat2 to have the same dtype, but got: float != c10::BFloat16" (recorded as a result per RUN.md; not investigated; the release evaluates in float32).

**Copy-off.** Manifest written on the machine, rsync to `results/bringup-v2/` in the main checkout (364 MB, 96 clip files), `make_manifest.py --check` (run from this branch's copy: the main checkout sits on another branch): manifest OK. Committed: the allow-listed files, scanned first (scan clean).

**Not done / open.** The rentals ledger `hear-lab/compute/vastai-rentals.csv` does not exist yet (owed with the storage follow-up, PR #88); this rental goes into it when it is made. bfloat16 timing failure not looked into. Scene selection note for readers: 4 of 21 scenes qualified, so the kept rooms are the ones with open floor (PLAN amendment, "What this costs the test").
