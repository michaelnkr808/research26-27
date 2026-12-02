# Plan: sizing check for the full-depth model (30 of 30 Wan 2.2 layers)

Written 2026-12-02 by an agent (planning lead) as a design. Design only: no code, no Job, nothing rented, nothing run. Claims are labelled verified (checked against the file named), recalled, or speculative (arithmetic not yet measured). Once the check starts, this design is locked and changes become dated amendments at the bottom (`../../../_standards/04`). Paths are relative to `world-model-stacking-encoders/`. It follows the design of the 8-layer sizing check (`experiments/2026-11-12-pretrained-start-sizing/PLAN.md`); where this file is silent, that design applies.

## In plain words
The user's advisor and PI (meeting of 2026-12-02, the user's report) suggested training one or two encoder configurations at the paper's full depth, 30 layers, instead of our 8. Nobody here has trained the 30-layer model, so its cost is a guess. This check builds the 30-layer model the way a real run would, feeds it a few real cached LIBERO batches on one large rented card, and measures memory and seconds per step. What comes out is a price tag, a run length and a list of cards it fits on, for two ways of training it. It says nothing about whether depth or any encoder helps.

## Why now
- The user, 2026-12-02 in the planning window: "go for that do the $5 check and also estimate the cheaper route". This is the user's yes to planning the check; the rental itself still needs the user's go in the experiment window with the day's price stated first (workspace `CLAUDE.md`, "Rules for every agent"; `STANDARDS.md`, "Paid compute").
- "a 30-layer run is not sized" (`experiments/2026-11-15-pretrained-start-baseline/PLAN.md` line 66, verified).

## Question
For `FastWAMJoint` at keep `0-29` (all 30 Wan 2.2 TI2V-5B video blocks; the action expert at 30 blocks, derived by the same port of Fast-WAM's recipe that the 8-layer runs use), in configurations `none` and `dinov3`:
1. What is the peak GPU memory, and how many seconds does one optimizer step of 128 samples take, under **route A**, the recipe of every run so far ("fp32 weights, bf16 autocast on CUDA, fp32 AdamW", `src/pretrained_train.py` line 559, verified)?
2. The same under **route B**, half-precision weights. Route B is defined by reading, not by this file: the experiment session reads how Fast-WAM at `7faa711` sets the precision of its model, optimizer state and autocast for training, cites file and line, and implements exactly that. If Fast-WAM's own recipe is not half-precision weights, it says so and stops before building route B (the user decides what route B means then).
3. At inference time, what is the peak GPU memory and the seconds per policy call of the rollout forward (`src/rollout.py`'s call path, one call, no simulator), for routes A and B? This says which evaluation cards the 30-layer model fits on.

## Design
- **Code.** `src/pretrained_sizing.py` (the 8-layer check's harness: one process per micro-batch size, micro-steps and full optimizer steps, peak `max_memory_reserved`, a linear fit) with `--keep 0-29`. Depth is already a parameter (`--keep`, `src/pretrained_train.py` line 460 and `pretrained_sizing.py` `parse_keep`, verified). Route B and the inference measurement are new code, by reviewed pull request; route A's path must stay byte-for-byte what the training runs use. Whether the action-expert derivation works at 30 blocks without change is not checked here (speculative: yes, Fast-WAM's own model is 30 blocks).
- **Weights.** All shards of `Wan-AI/Wan2.2-TI2V-5B`'s transformer at the revision the 8-layer runs pin, each sha256-checked against the copy on Nautilus (`data/README.md`; the whole transformer is on Nautilus since PR #32, direction `PLAN.md` line 8, verified).
- **Data.** The 16-episode sizing slice of the 8-layer check (`none` and `dinov3` inputs; `experiments/2026-11-12-pretrained-start-sizing/LOG.md` step 5, verified). No new extraction.
- **Card.** One card with at least 140 GB (H200 class), so route A can be measured at all. Provider is the experiment session's proposal with the day's prices (Vast.ai on the user's own account, Modal, Runpod), stated to the user before the go. The Mac's stored HEAR Lab Vast.ai key is never used.
- **Measurements, per route and configuration.** Load report (parameter counts, what loaded from the file); micro-batch sweep 1, 2, 4, 8, 16 (stop at the first out-of-memory); full optimizer steps of 128 samples at the largest micro-batch that fits; peak memory and seconds per step as the 8-layer check reports them. Then the inference item (question 3).
- **Sanity items** as in the 8-layer check, Step 5: finite loss on real batches, the loss terms present per configuration, and the predict-zero value of the first batch equal between routes A and B to the precision route B allows (reported, not a gate).
- **Test-set use.** None. No rollout in a simulator, no success rate.

## Predictions (speculative; the lead's arithmetic, written before the run)
Basis, all verified in `experiments/2026-11-12-pretrained-start-sizing/LOG.md` (run1, one L40S): 8 layers has 1,681,051,847 trainable parameters (`none`); the sweep fit has intercept 28.90 GiB and slope 0.843 GiB per sample; one 128-sample step takes about 3.9 s (`none`), 4.0 s (`dinov3`).
1. Trainable parameters at 30 layers: about 6.0 billion (5.0 video, 1.0 action), range 5.5 to 6.5.
2. Route A static memory about 90 GiB (16 bytes per parameter), so it fits no 48 GB or 80 GB card at any micro-batch and fits a 141 GB card at micro-batch 4 or 8.
3. Route B static memory about 45 to 50 GiB; with activations it fits a 96 GB card at micro-batch 8 and an 80 GB card at micro-batch 4 at best.
4. Step time scales with depth: 3.75 times the 8-layer time on equal hardware. On an H200 the step is between 6 and 10 s, so a 21,696-step run is between 35 and 60 hours. The H200-over-L40S speed-up (assumed 1.5 to 2.5 times) is the weakest number here.
5. `dinov3` adds a few percent to both, as at 8 layers.
6. Inference: fp32 weights are about 24 GB, so route A does not fit a 24 GB L4; route B does.

## What the numbers are used for (decision rule)
- Hours per run = 21,696 x seconds per step / 3600, plus the measured checkpoint-write overhead of the afm runs scaled by checkpoint size (stated as an estimate). Dollars per run = hours x the day's price of the cheapest card class the route fits, read the same day. Both are reported for route A and route B, for `none` and `dinov3`.
- A route "fits" a card class if its peak at some micro-batch in {4, 8} is under 0.9 of that card's memory (the 8-layer check's rule). Fit on a class other than the measured card is an extrapolation from the linear fit and is labelled so.
- Route B's time on a 96 GB or 80 GB card is **not** measured by this check (only its memory, and its time on the H200). If route B fits under 96 GB, the experiment session states the price of a second short timing rental on that card class; that is a separate go.
- The check decides nothing about the research. It gives the user the cost of "`none` and `dinov3` at 30 layers" for each route. Whether route B is an acceptable recipe change is the user's decision (and a question for the mentor): every 8-layer run used route A, and a 30-layer route B model would differ from them in precision as well as depth.

## Cost and time cap
One rental, at most 90 minutes from creation to destroy and at most $10 in all, storage and data transfer included; the experiment session stops and asks before either line is crossed. A link test in the first two minutes (`experiments/2026-11-30-action-first-frame-mask/vast/RUN-vast.md`, step 4b, PR #121) before anything large is copied. Results are copied off and checked, then the rental is destroyed, not stopped.

## Also asked of the experiment session (read-only, free)
Whether `aria-world` can schedule on Nautilus's large cards. Public Prometheus listed, 2026-12-02 19:47 UTC (verified, the lead's query `count by (modelName) (DCGM_FI_DEV_FB_USED)`): 10 H200 NVL, 10 RTX PRO 6000 Blackwell, 24 H100 80GB, 247 A100 80GB. Listed is not reachable (taints, reservations, priority classes); the answer decides whether a full run could be free.

## Open, for the user
1. Route A or route B for the real runs, after the numbers.
2. Which action mask the 30-layer runs use (all frames as in stage 2, or first frame as in the 2026-11-30 experiment); waits for that experiment's result. It does not change this check (same shapes).
3. Where the 30-layer models are evaluated, after the inference numbers.
4. Paid compute is "Short jobs only" (`STANDARDS.md`). This check is short. A two-day paid training run is not; it would need the user's explicit exception, as the `none` run of 2026-12-01 did.

## Hand-off
The experiment session (`vis-experiment`) writes the code and the run steps by reviewed pull request, states provider, card, the day's price and the total, and runs only on the user's go in its own window. It reports: the two tables (routes A and B by configuration), the fit list by card class, hours and dollars per run, the inference numbers, the Nautilus answer, and the actual dollars spent.

## Not in scope
Any full training run; any evaluation in a simulator; encoders other than DINOv3; depths other than 30; hyperparameter changes.

## Status
Design, 2026-12-02. Nothing run.

## Amendments
None.
