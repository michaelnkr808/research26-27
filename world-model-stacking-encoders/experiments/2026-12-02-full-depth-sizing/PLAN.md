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
2. **Route B, the cheaper route: not built by this check unless the user picks a definition ("Open, for the user", item 1).** The reading came back before this design merged (`experiments/2026-11-15-pretrained-start-baseline/fastwam-reading.md` lines 12, 68 and 80, verified there; relayed by the experiment session 2026-12-02 20:00 UTC): Fast-WAM trains LIBERO on "a single node with 8 GPUs" with DeepSpeed ZeRO-1; the model is built in bf16, and DeepSpeed's bf16 mode keeps an fp32 master copy and fp32 optimizer state (that last part recalled, not checked in DeepSpeed 0.18.7). So "half-precision weights as Fast-WAM does it" saves almost no memory on one card: Fast-WAM fits by spreading the optimizer state over 8 cards, not by a smaller recipe. A one-card recipe that does halve memory (bf16 weights and bf16 AdamW state) is our own, used by neither Fast-WAM nor, as far as it states, the paper. For it this file gives arithmetic only ("Predictions", item 3).
3. At inference time, what is the peak GPU memory and the seconds per policy call of the rollout forward (`src/rollout.py`'s call path, one call, no simulator), with fp32 weights and with the weights cast to bf16 for inference only? For `dinov3` the number includes the DINOv3 encoder, since rollouts compute its features live. This says which evaluation cards the 30-layer model fits on. (Casting a trained fp32 model to bf16 for rollouts would itself be a change from the 8-layer evaluations; it is measured here, not adopted.)

## Design
- **Code.** `src/pretrained_sizing.py` (the 8-layer check's harness: one process per micro-batch size, micro-steps and full optimizer steps, peak `max_memory_reserved`, a linear fit) with `--keep 0-29`. Depth is already a parameter (`--keep`, `src/pretrained_train.py` line 460 and `pretrained_sizing.py` `parse_keep`, verified). The harness builds the action expert fresh at the right shapes, as it did at 8 layers; the training script derives it from the Wan blocks afterwards. Memory and step time do not depend on the values, so the harness's builder is used; the load report still says which. The inference measurement is new code, by reviewed pull request; route A's training-step path must stay byte-for-byte what the harness ran at 8 layers. Whether the derivation works at 30 blocks without change is not checked here (speculative: yes, Fast-WAM's own model is 30 blocks).
- **Weights.** All shards of `Wan-AI/Wan2.2-TI2V-5B`'s transformer at revision `921dbaf3f1674a56f47e83fb80a34bac8a8f203e` (three shards, about 20.0 GB, `data/README.md` line 79, verified), each sha256-checked against the copy on Nautilus (`data/README.md`; the whole transformer is on Nautilus since PR #32, direction `PLAN.md` line 8, verified).
- **Data.** The 16-episode sizing slice of the 8-layer check (`none` and `dinov3` inputs; `experiments/2026-11-12-pretrained-start-sizing/LOG.md` step 5, verified). No new extraction.
- **Card.** One card with at least 140 GB (H200 class), so route A can be measured at all. Provider is the experiment session's proposal with the day's prices (Vast.ai on the user's own account, Modal, Runpod), stated to the user before the go. The Mac's stored HEAR Lab Vast.ai key is never used.
- **Measurements, per configuration (route A).** Load report (parameter counts, what loaded from the file); micro-batch sweep 1, 2, 4, 8, 16 (stop at the first out-of-memory); full optimizer steps of 128 samples at the largest micro-batch that fits; peak memory and seconds per step as the 8-layer check reports them. Then the inference item (question 3).
- **Sanity items** as in the 8-layer check, Step 5: finite loss on real batches, the loss terms present per configuration, and the predict-zero value of the first batch reported.
- **Test-set use.** None. No rollout in a simulator, no success rate.

## Predictions (speculative; the lead's arithmetic, written before the run)
Basis, all verified in `experiments/2026-11-12-pretrained-start-sizing/LOG.md` (run1, one L40S): 8 layers has 1,681,051,847 trainable parameters (`none`); the sweep fit has intercept 28.90 GiB and slope 0.843 GiB per sample; one 128-sample step takes about 3.9 s (`none`), 4.0 s (`dinov3`).
1. Trainable parameters at 30 layers: about 6.0 billion (5.0 video, 1.0 action), range 5.5 to 6.5.
2. Route A static memory about 90 GiB (16 bytes per parameter), so it fits no 48 GB or 80 GB card at any micro-batch and fits a 141 GB card at micro-batch 4, possibly 8 (at 8 the optimizer update's extra memory, scaled to 30 layers, may push the peak over the 0.9 line).
3. The cheaper one-card recipe (bf16 weights, gradients and both AdamW moments, 8 bytes per parameter; our own recipe): static memory about 45 to 50 GiB; with activations it fits a 96 GB card at micro-batch 8 and an 80 GB card at micro-batch 4 at best. With fp32 moments instead it is about 67 GiB and fits neither. Fast-WAM's own recipe on one card (bf16 model, fp32 master copy and fp32 moments, if the recalled part holds) is 14 to 16 bytes per parameter, no cheaper than route A. Not measured by this check. Speculative risk of the bf16-moments recipe: at learning rates of 1e-4 falling to 1e-6, updates smaller than bf16's 8 significant bits are rounded away, so training can stall quietly.
4. Step time scales with depth: 3.75 times the 8-layer time on equal hardware. On an H200 the step is between 6 and 10 s, so a 21,696-step run is between 35 and 60 hours. The H200-over-L40S speed-up (assumed 1.5 to 2.5 times) is the weakest number here.
5. `dinov3` adds a few percent to both, as at 8 layers.
6. Inference: fp32 weights are about 24 GB, so the fp32 model does not fit a 24 GB L4; cast to bf16 (about 12 GB) it does.
7. A route A checkpoint (weights plus both AdamW moments) is about 70 to 100 GB per write, so checkpoint time and disk are a real part of a full run's cost. Not measured here.

## What the numbers are used for (decision rule)
- Hours per run = 21,696 x seconds per step / 3600, plus the measured checkpoint-write overhead of the afm runs scaled by checkpoint size (stated as an estimate). Dollars per run = hours x the day's price of the cheapest card class the route fits, read the same day. Both are reported for route A, for `none` and `dinov3`.
- A route "fits" a card class if its peak at some micro-batch in {4, 8} is under 0.9 of that card's memory (the 0.9 line is the 8-layer check's; micro-batch 8, or 4 with 32 accumulated micro-batches, is the baseline PLAN's rule, `experiments/2026-11-15-pretrained-start-baseline/PLAN.md` line 67, verified). Fit on a class other than the measured card is an extrapolation from the linear fit and is labelled so.
- The check decides nothing about the research. It gives the user the cost of "`none` and `dinov3` at 30 layers" for each route. Whether any cheaper recipe is acceptable is the user's decision (and a question for the mentor): every 8-layer run used route A, and a 30-layer model trained another way would differ from them in precision as well as depth.

## Cost and time cap
One rental, at most 80 minutes from creation to destroy and at most $5 in all (the user's figure), storage and data transfer included; the experiment session stops and asks before either line is crossed, and if its price statement shows $5 cannot cover the check it says so before the go, and the user sets the line. A link test in the first two minutes, before anything large is copied; the test is written into this check's own run steps (it is step 4b of `experiments/2026-11-30-action-first-frame-mask/vast/RUN-vast.md` in PR #121, still open on 2026-12-02). Paid spend this month so far: the Vast.ai `none` run of the 2026-11-30 experiment, projected at about $26 (that experiment's `LOG.md`); `STANDARDS.md` line 54 puts the user's own budget at about $30 a month, and the user reported on 2026-11-29 that the PI reimburses about $100 to $200. Results are copied off and checked, then the rental is destroyed, not stopped.

## Nautilus's large cards (answered, read-only)
Can `aria-world` schedule on Nautilus's large cards? Public Prometheus listed, 2026-12-02 19:47 UTC (verified, the lead's query `count by (modelName) (DCGM_FI_DEV_FB_USED)`): 10 H200 NVL, 10 RTX PRO 6000 Blackwell, 24 H100 80GB, 247 A100 80GB. The experiment session's answer (2026-12-02 20:00 UTC, from `kubectl get nodes` and the namespace's ResourceQuotas; to be recorded in this experiment's `LOG.md`): no. The H200, H100 and A100 nodes offer only named resources, and `aria-world`'s quotas for them are 0; the RTX PRO 6000 Blackwell nodes carry other groups' reservation taints. A free full run would need the namespace admin (the PI) to ask NRP for quota.

## Open, for the user
1. What "the cheaper route" means, since Fast-WAM's own recipe is not cheaper on one card: (a) route A only (the lead's recommendation); (b) also measure our own bf16 recipe in the same rental, memory and step time only; (c) plan Fast-WAM's 8-card ZeRO-1 recipe, a separate and larger piece of work. And whether to ask the PI to request Nautilus quota for the large cards.
2. Which action mask the 30-layer runs use (all frames as in stage 2, or first frame as in the 2026-11-30 experiment); waits for that experiment's result. It does not change this check (same shapes).
3. Where the 30-layer models are evaluated, after the inference numbers.
4. Paid compute is "Short jobs only" (`STANDARDS.md`). This check is short. A two-day paid training run is not; it would need the user's explicit exception, as the `none` run of 2026-12-01 did.

## Hand-off
The experiment session (`vis-experiment`) writes the code and the run steps by reviewed pull request, states provider, card, the day's price and the total, and runs only on the user's go in its own window. It reports: the table (route A by configuration), the fit list by card class, hours and dollars per run, the inference numbers, and the actual dollars spent.

## Not in scope
Any full training run; any evaluation in a simulator; encoders other than DINOv3; depths other than 30; hyperparameter changes.

## Status
Design, 2026-12-02. Nothing run.

## Amendments
None.
