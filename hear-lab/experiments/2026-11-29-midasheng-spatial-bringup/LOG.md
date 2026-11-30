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
