# Plan: the DINOv3 + C-RADIOv4 pair under the action first-frame mask (when the action part may read only the current frame, is the pair below each of its members on LIBERO-Plus?)

2026-12-04 (UTC), written by a design worker of the planning lead (vis-lab stacking-encoders), branch `ffm-pair-plan`, base `b938bd8` (origin/main). **Design only:** no code, no Job, nothing run, no cluster or paid-compute action. A new training experiment under decision 006; not part of the reproduction of liu2026what. Labels: **verified** (read this session in the named file and line), **recalled**, **speculative** (reasoning or arithmetic not measured; predictions are speculative by definition). Paths are relative to `world-model-stacking-encoders/`. "Stage 2 PLAN" and "stage 2 LOG" are `experiments/2026-11-15-pretrained-start-pairings/PLAN.md` and `LOG.md`; "the mask PLAN" and "the mask LOG" are `experiments/2026-11-30-action-first-frame-mask/PLAN.md` and `LOG.md`; "the 2026-12-03 amendment" is the mask PLAN's amendment of that date (line 160 and its sub-items, lines 161 to 172).

Once this experiment's training run starts, this design is locked and changes become dated amendments at the bottom (`../_standards/04` line 12, as the mask PLAN line 5 cites it).

## In plain words

The first-frame mask experiment retrained the no-encoder, DINOv3 and C-RADIOv4 models so that the action part can look only at the current frame, not at the future the model imagines. This plan adds one more training run under exactly that mask: DINOv3 and C-RADIOv4 together, the pair the paper reports as hurting. Its two members and the no-encoder model already exist under the mask, so nothing else is retrained. The question is the project's pairing question asked again under the mask: does the pair come out below DINOv3 alone and below C-RADIOv4 alone on LIBERO-Plus, the direction the paper reports for its own model? One training run, so whatever comes out is a lead, not a finding, and the paper's numbers are never put beside ours, because the mask is not the paper's model.

## Question

On the stage 2 model and recipe with the action first-frame mask as the 2026-11-30 experiment applies it (mask PLAN lines 13 and 40, verified), with the training seed 0 checkpoints of that experiment as the members and baseline:

1. **Primary:** is the LIBERO-Plus success of `dinov3+c-radiov4` below that of `dinov3` alone, and below that of `c-radiov4` alone, under the mask? The reference direction is the paper's own: its DINOv3 + C-RADIOv4 model is below both members, 78.59 against 84.0 and 83.5 (stage 2 PLAN lines 34, 36, 38 and 40, verified there against the paper's tables). Only the sign of the paper's differences is used here; its sizes are not compared with ours (see "Where the method comes from").
2. **Context, not part of any case:** the same comparisons on clean LIBERO (the paper reports no clean number for any pair; stage 2 PLAN line 40, verified).
3. **Stated with every answer, not a gate:** whether DINOv3 alone is above the no-encoder model on LIBERO-Plus under the mask (see "Reading rule").

Why this question: it is the project's research question as the user put it, "Why do some encoder pairings work while others make it worse" (stage 2 PLAN line 21, quoting decision 006 line 11, verified there), asked of the one harmful pairing stage 2 trained (stage 2 PLAN line 17), on the model variant the 2026-11-30 experiment built. The 2026-12-03 amendment says that retraining the pairing question under the first-frame mask is "its own PLAN" (mask PLAN line 167, case L1, verified); this is that PLAN. Its start condition follows the clean result, not case L1: the user's proposal of 2026-12-04, recommended by the lead (see "Start condition").

## Where the method comes from

- **The pairing and its expected direction:** liu2026what Table 10 and Table 1, as transcribed in stage 2 PLAN lines 29 to 40 (verified there). Stage 2's question 1 (line 17) is the same comparison on the joint-mask model.
- **The mask:** Fast-WAM's base model, through the 2026-11-30 experiment's switch (mask PLAN lines 19 and 40; the code, mask LOG lines 8 to 12, verified). Applying it to a two-encoder model is our own step, as it was for single encoders (mask PLAN line 20).
- **A departure from the paper.** liu2026what's model denoises the action jointly with the predicted future features at inference time (mask PLAN line 21, quoting App. B.2, p15, from the paper note). So, as the mask PLAN says for its own results (line 21 and "Limits", line 115), no number from this experiment is compared with the paper's, and nothing here is read as a reproduction or a non-reproduction. The paper's direction is used only as the reference sign for the labels, which is the form stage 2's one-seed report already uses (stage 2 PLAN line 451); the paper's sizes, which stage 2's report put beside its own (line 450), are left out here.
- **Everything else** is the stage 2 pair recipe unchanged (see "Design").

## Seen when this is written

- **The 2026-11-30 experiment, clean LIBERO, evaluation seed 41 pass only (verified, mask LOG lines 200, 201 and 231):** `none` 91.70 (1,834 of 2,000), `dinov3` 92.80 (1,856 of 2,000), `c-radiov4` 93.45 (1,869 of 2,000). The mask LOG computes D_41 = -1.10 (`dinov3`) and -1.75 (`c-radiov4`) and reads no zone from one pass (lines 202, 203 and 232). **The decision to plan the pair (the user's proposal of 2026-12-04 and the lead's recommendation; "Start condition") was made with this seed 41 pass of all three checkpoints seen,** and with nothing of seeds 42 and 43.
- **Stage 2 results (joint mask, seed 0; verified, stage 2 LOG):** clean LIBERO, evaluation seed 41: `none` 92.55, `dinov3` 85.7, `dinov3+c-radiov4` 83.5 (1,670 of 2,000), `c-radiov4` 76.65 (line 992; the pair also line 961). LIBERO-Plus Y with per-pass rates for 41 / 42 / 43: `none` 50.831, `c-radiov4` 44.606 (43.559 / 44.277 / 45.982), `dinov3` 41.741 (49.970 / 34.536 / 40.718) (line 993); `dinov3+c-radiov4` 42.413 (47.827 / 42.672 / 36.740, SD 5.548) (line 1044). The stage 2 imagined-future test and the other stage 2 results are known as well (mask PLAN lines 31 to 33).
- **Not seen:** the clean seed 42 and 43 passes of any first-frame-mask checkpoint (submitted 2026-12-03, mask LOG line 211; some shards running at 04:36Z, line 234; not read), and any LIBERO-Plus rollout under the mask (the Jobs are prepared, not submitted; mask LOG line 224).
- **What the joint-mask numbers say about the comparisons this PLAN reads (arithmetic from the lines above; context, no label is read from them):** pair minus `dinov3` = 42.413 - 41.741 = +0.672, per pass -2.143, +8.136, -3.978; pair minus `c-radiov4` = 42.413 - 44.606 = -2.193, per pass +4.268, -1.605, -9.242. Under the joint mask both comparisons would carry "passes disagree" by the rule below. This design was written with that known.

## Design

### Configuration
One new training run: `dinov3+c-radiov4`, training seed 0, `--action-mask first_frame`.

**Not retrained:** the members `dinov3` and `c-radiov4` and the baseline `none` are the 2026-11-30 experiment's checkpoints: `/mnt/runs/runs/afm-dinov3-s0/model.pt` (sha256 `dc682eb3...474`, mask LOG line 159), `/mnt/runs/runs/afm-c-radiov4-s0/model.pt` (`04fb86cc...357`, line 210) and `/mnt/runs/runs/afm-none-s0/model.pt` (`921a6402...24a`, line 165) (verified). Their clean and LIBERO-Plus passes are the ones that experiment runs; none is rerun for this PLAN.

**Identical to the stage 2 `dinov3+c-radiov4` seed 0 run** (the stage 2 recipe, stage 2 PLAN lines 15 and 105 to 110, verified): data (all four suites, all 1,712 episodes, the cached VAE latents and the DINOv3 and C-RADIOv4 caches), channel order (VAE, then DINOv3, then C-RADIOv4, the config string's order; stage 2 PLAN line 99), input width 2,224 (line 47), per-channel z-score normalisation with training-set statistics stored in `model.pt` (stage 2 PLAN lines 95 and 60), computed from the same caches as the stage 2 pair's, losses and their weights (line 98), the schedule (stage 1's Table 6 and 7 settings: fp32 weights with bf16 autocast, action shift 1.0 and video shift 5.0, accumulation to 128; stage 2 PLAN line 106), 21,696 optimizer steps and the final checkpoint only (line 110), 8 layers, the Wan 2.2 start and its widening (line 96), global batch 128 as micro-batch 8 x 16 accumulation steps, `--micro-batch 8` (stage 2 PLAN line 107 gives stage 1's rule; the stage 2 pair ran at micro-batch 8 throughout, line 503; the mask runs' flags, mask LOG lines 64 and 86); if 8 does not fit on the card the pod lands on, that is a stop for the user, not a quiet drop to 4, card type L40 or L40S (line 220), training seed 0, so the same data order as the stage 2 pair and as the three mask checkpoints (line 108).

**Identical to the three mask checkpoints:** the source commit `92edabcb` they were trained at (mask LOG line 39; the experiment session confirms it or names any later commit and its diff), the image and the `--action-mask first_frame` flag (mask LOG lines 64 and 86, verified), and the other training flags apart from `--config`, `--out` and the checkpoint interval.

**What differs, and only this:**
- Against the stage 2 pair run: the action-to-video attention mask, at training and at inference time, exactly as the 2026-11-30 experiment applies it (action rows: the tokens of latent frame 0 plus all action tokens, nothing of latent frames 1 and 2; video rows identical; mask LOG line 12, verified). Like for like, the noise and timestep draws and the fresh parameters should be the same as the stage 2 pair run's, because the channel count is the same (stage 2 PLAN line 108 read the other way, as the mask PLAN line 30 does; speculative until the first-batch check in "Hand-off" shows it). For the single encoders the start-of-training loss terms other than the action term were bit-equal to stage 2's (mask LOG lines 72 and 93, verified).
- Against the members: the configuration (two encoder sources against one), and with it the input width and therefore the noise, timestep and fresh-parameter draws (stage 2 PLAN line 108). "Paired by training seed" means shared data order only, as in stage 2.
- Job resources, which are not recipe: the stage 2 pair's (host memory 64Gi request / 76Gi limit after PR #74, stage 2 PLAN line 505; checkpoint interval 600 on an L40S, 500 on an L40, and a 65 h cap, stage 2 LOG line 303), not the single encoders'.

### Inference
As the 2026-11-30 experiment (mask PLAN lines 47 to 50, verified): the stage 2 joint inference loop `infer_actions` with the first-frame mask, which the checkpoint carries in its saved config so it cannot be evaluated under the other mask (mask LOG line 10); 10 steps, replan every 10, 30 wait steps, no ensembling, text guidance 1.0, binarized gripper, bf16 autocast.

### Evaluation
- **Clean LIBERO:** the stage 2 clean protocol (stage 2 PLAN line 113): 4 suites, 40 tasks, all 50 init states, 2,000 rollouts per pass, four-suite average; **three passes of the same trained model**, evaluation seeds 41, 42 and 43 (mask PLAN lines 53 and 54). L4 cards only (stage 2 PLAN line 115).
- **LIBERO-Plus:** the full protocol as the 2026-12-03 amendment defines it (mask PLAN line 162, from stage 2 PLAN lines 114 and 118): all 10,030 episodes under each of evaluation seeds 41, 42 and 43, so 30,090 rollouts (arithmetic); the rate of a pass is total successes divided by total evaluated episodes. L4 only.
- **Coverage, as the mask PLAN line 55 and the 2026-12-03 amendment line 162 define it:** a rollout with no record is rerun; still missing after a rerun, it is left out of the denominator and counted; 21 or more of 2,000 missing in a clean pass, or 101 or more of 10,030 in a LIBERO-Plus pass, makes that checkpoint "not available" for the reading.
- **Clean gate G1** (stage 2 PLAN line 184, locked there with the clean pass at 36): the pair's evaluation seed 41 clean pass is checked against 36 before its LIBERO-Plus Job is submitted. Below 36, as stage 2 PLAN line 184 says: the checkpoint gets stage 1's fail-branch diagnosis, which uses no test outcomes (code reading, open-loop actions on training windows, training loss against predict-zero, a unit test). A fault found is handled by stage 2's fault rule (stage 2 PLAN line 188: fixed by PR, the affected runs retrained or re-evaluated, old and new results reported); if the pair then still has no usable checkpoint, the reading state is "not available" ("Reading rule"). If no fault is found, the low clean score is a result: the pair is still scored on LIBERO-Plus and read by the cases below as any other result, with the clean score reported beside it. The pair's LIBERO-Plus evaluation does not otherwise depend on any clean outcome.
- **Order:** pair clean seed 41, then (gate passed) the pair's LIBERO-Plus and its clean seeds 42 and 43 as cards free up. Outcomes are read only when a checkpoint's three passes of a benchmark are complete (mask PLAN line 172).

### Statistic (defined before any result; from stage 2's definitions)
For checkpoint c (all under the mask) and evaluation seed k, in percentage points:
- **Y_k(c)** = the LIBERO-Plus rate of that pass; **Y(c)** = the mean of Y_41, Y_42, Y_43 (stage 2 PLAN line 118; mask PLAN line 164).
- **B_k(c)** = the clean four-suite average of that pass; **S(c)** = the mean of B_41, B_42, B_43 (mask PLAN lines 59 and 60).
- Write **P** for `dinov3+c-radiov4`. For each member m (`dinov3`, `c-radiov4`): **d(P - m) = Y(P) - Y(m)** and the per-pass **d_k(P - m) = Y_k(P) - Y_k(m)**, from unrounded rates. This is stage 2's paired difference with one training seed (d_0, stage 2 PLAN lines 121 and 450), paired by evaluation seed as stage 2's evaluation is (line 123).
- **DINOv3 against no encoder** (stage 2's calibration label, line 452, kept here as context only, not as a gate; see "Reading rule"): **d(`dinov3` - `none`) = Y(`dinov3`) - Y(`none`)** and its per-pass d_k, from the 2026-11-30 experiment's own LIBERO-Plus passes.
- **Clean context:** **S(P) - S(m)** and the per-pass B_k(P) - B_k(m) for each member, and S(P) - S(`none`).
- Point estimates only; no interval, no test, no threshold on size.

## Reading rule (fixed before any run; per comparison, from the point estimates)

- **Direction label** (stage 2 PLAN line 451, verified): for d(P - `dinov3`) and d(P - `c-radiov4`), the paper's sign is negative (stage 2 PLAN line 450: -5.41 and -4.91, arithmetic there), so a negative d is **"same direction as the paper"**, a positive d **"opposite direction"**, exactly 0 **"no difference"**. For d(`dinov3` - `none`) the paper's sign is positive (+9.3, same line). The size is reported in words and numbers, with no bar and no paper number beside it.
- **"passes disagree"** (the 2026-12-03 amendment's label, mask PLAN line 165, carried over with the direction labels as the bands): added to a comparison's label when the three per-pass differences d_k, each labelled by the same rule, do not all carry that comparison's label. With sign labels this means one or two of the three passes point the other way (or are exactly 0).
- **No calibration gate (removed by the planning lead, 2026-12-04).** Stage 2's one-seed report reads its overall line only when DINOv3 alone is above the no-encoder model (stage 2 PLAN line 452), because its calibration condition exists so that a pair result is not read as a reproduction or a non-reproduction when our model does not use DINOv3 as the paper's does (stage 2 PLAN line 19). This PLAN never reads anything as a reproduction or a non-reproduction (the mask is a departure from the paper's model), and on the seed 41 clean pass the single encoders came out level with the no-encoder model ("Seen when this is written"), so a sign-only gate on d(`dinov3` - `none`) could void the reading on a difference of a fraction of a point. d(`dinov3` - `none`) gets its direction label and "passes disagree" by the rules above and is reported under "Also reported"; every overall line below is stated together with it: "with DINOv3 alone above the no-encoder model on LIBERO-Plus under the mask" when its label is "same direction as the paper", otherwise "with DINOv3 alone not above the no-encoder model on LIBERO-Plus under the mask", "passes disagree" added when it applies.
- **Validity gate** (mask PLAN line 77): if the 2026-11-30 experiment's S(`none`) is below 90.0, everything here is reported with the mark "baseline changed by the mask" and no case is claimed.
- **Not available** (mask PLAN line 78; stage 2 PLAN line 456): if any of the four checkpoints is "not available" on clean LIBERO or LIBERO-Plus, or the pair has no checkpoint (a training run that fails its one rerun with the same seed and code, stage 2 PLAN line 109), the comparisons that need it get no label, no case is claimed, and the lead takes it to the user.

## What each outcome leads to (written before any run; exactly one of the three cases applies, checked in this order, and only if the validity gate passes and every checkpoint is available; each overall line is stated together with the DINOv3-against-no-encoder label, as "Reading rule" says)

1. **"Both comparisons in the same direction as the paper, at one training seed":** both d(P - `dinov3`) and d(P - `c-radiov4`) are "same direction as the paper", neither with "passes disagree". A lead only: at one training seed, the pair's three-pass LIBERO-Plus mean under the mask is below each member's three-pass mean. The user decides what follows (for example more training seeds, open item b, or the contrast pair, open item a).
2. **"The paper's direction does not appear under the mask at one training seed":** both comparisons are "opposite direction" or "no difference", neither with "passes disagree". Reported as it is; the user decides what follows.
3. **Anything else:** one comparison in each direction, or any "passes disagree". Reported per comparison with its label and its per-pass differences; the user decides.

In every case: one training seed, so a lead and not a finding; the words stage 2 rules out for a one-seed result are not used (the full list of stage 2 PLAN line 453: "reproduced", "not reproduced", "replicates", "confirms", "consistent with the paper", "significant", "within the noise", "beyond the noise", "harmful", "helpful", "worse than each member alone" as findings, and any claim that one configuration beats another); every number is labelled "one training seed; training-seed noise not measured on this model". No number is compared with the paper's. The stage 2 locked decision rule, its one-seed reporting rule (stage 2 PLAN lines 432 to 488), every stage 2 result and every reading of the 2026-11-30 experiment stand unchanged. Nothing goes into README key findings without the user's sign-off.

## Predictions (written before any run; they carry no consequence)

The lead and this worker have no confident prediction (speculative). Under the joint mask the pair sat between its members on LIBERO-Plus, above `dinov3` and below `c-radiov4`, with passes that point both ways ("Seen when this is written"); if the mask mainly shifts every checkpoint by a similar amount, that mixed picture (case 3) is the likeliest. On clean LIBERO the single encoders rose by far more than their old gaps on the seed 41 pass (mask LOG lines 202 and 232), so the pair may rise as well; nothing measures that.

## Also reported, descriptive only (no bar, no decision made from them)

- d(`dinov3` - `none`) on LIBERO-Plus under the mask, with its direction label (paper sign positive) and "passes disagree" when it applies, and its per-pass d_k; it accompanies every overall line (see "Reading rule") and gates nothing.
- Y_k and B_k of the pair for every pass, with per-suite rates, coverage and the SD over the three passes (not training-seed noise).
- The seven LIBERO-Plus perturbation categories for the pair beside those of its members and `none` under the mask, and beside the stage 2 pair's.
- Y(P) under the mask minus Y(P) under the joint mask (42.413), and the same for S(P) against the joint-mask B_41(P) of 83.5 (like for like on seed 41 too), so the reader sees how far the pair itself moved.
- d(P - m) under the mask beside d(P - m) under the joint mask ("Seen when this is written").
- The pair's final training loss parts (action, VAE, DINOv3, C-RADIOv4) beside the stage 2 pair's.

## Start condition

**Why now and not after case L1.** Running the pair alongside the 2026-11-30 experiment's LIBERO-Plus evaluation, rather than after its case L1, is the user's proposal of 2026-12-04, relayed through the experiment session ("should we start the Pairs"), and recommended by the planning lead on the condition that the nine clean passes are read first. This departs on purpose from the order of the 2026-12-03 amendment, whose case L1 (a LIBERO-Plus outcome) is where it puts the decision to retrain the pair (mask PLAN line 167); the departure is named here. The rest of this section is unchanged by it.

The training Job is submitted only after the 2026-11-30 experiment's nine clean passes have been read and its clean case is known (mask PLAN lines 80 to 84):
- **Clean case 1 (both encoders "close"):** the experiment session prepares the run's Jobs on the user's go and submits each on a further go, both given in the experiment window (preparing and submitting each need the user's go; mask PLAN line 172).
- **Any other clean case, the validity gate failing, or a checkpoint "not available":** the user decides whether this run starts at all; nothing is prepared until then, and preparing and submitting still each need the user's go in the experiment window.

The pair's LIBERO-Plus reading also needs the members' and `none`'s LIBERO-Plus passes under the mask, which the 2026-11-30 experiment runs whatever its clean zones (mask PLAN line 163).

## Seeds

- Training seed 0 for the pair, as its members, `none` and the stage 2 pair (stage 2 PLAN line 253; mask PLAN line 101).
- Evaluation seeds 41, 42, 43 for clean LIBERO and LIBERO-Plus.
- **A standards override is needed.** `../_standards/07` line 9 asks for "at least 3 seeds for any reported comparison" (verified), and `STANDARDS.md` lines 74 and 75 override it for the stage 2 first pass and the 2026-11-30 experiment only (line 32: "only", verified). This experiment reports comparisons from one training seed, under the same terms. Adding that override line to `STANDARDS.md` is the planning lead's, by PR with the user's OK; this worker does not edit that file.

## Limits (stated before any run)

- **One training seed per configuration.** Training-seed variance is unmeasured for every configuration on this model, so any d(P - m) can come partly from it. One checkpoint per member carries both comparisons and the 2026-11-30 experiment's readings too.
- **LIBERO-Plus passes spread widely** on this model under the joint mask (`dinov3` SD 7.768, the pair 5.548; stage 2 LOG lines 993 and 1044), and the per-pass differences of exactly these comparisons pointed both ways there ("Seen when this is written"). "passes disagree" guards against reading a sign from one lucky pass; it does not measure noise.
- **Sign labels have no size bar.** A difference of a fraction of a point gets the same label as one of several points; the size is reported beside it.
- **The design was chosen with test outcomes known:** stage 2's clean and LIBERO-Plus results, the imagined-future test, and the seed 41 clean pass of all three mask checkpoints.
- **The start is conditional on a test outcome** (the clean case of the 2026-11-30 experiment). That is a scope choice made from test outcomes; see "Test-set use".
- **No calibration gate.** The pair is read whether or not DINOv3 alone is above the no-encoder model under the mask (the lead removed stage 2's gate; "Reading rule"). Under the joint mask DINOv3 alone was below `none` on LIBERO-Plus (41.741 against 50.831, stage 2 LOG line 993). If it is not above under the mask either, the pair's labels describe a model that does not gain from DINOv3 alone on LIBERO-Plus, and the overall line says so beside them.
- **No contrast pair.** `dinov3+siglip2` and `siglip2` alone are not trained under the mask (open item a), so selectivity (one pairing hurts, another does not) is not addressed.
- **Not the paper's model** (see "Where the method comes from").

## Test-set use

Clean LIBERO and LIBERO-Plus outcomes of the pair are test-set outcomes: one checkpoint, three passes each, each pass logged at submit in this folder's `LOG.md` with date and checkpoint before any outcome is read. No hyperparameter, checkpoint, step count, threshold or label is chosen from them. **A named exception:** whether this run starts depends on the 2026-11-30 experiment's clean outcomes ("Start condition"), and the design was written with seed 41 of those known; the report says so. **A second named exception:** the planning lead removed stage 2's calibration gate ("Reading rule") on 2026-12-04 with the seed 41 clean pass of all three mask checkpoints already seen, and with the joint-mask LIBERO-Plus results known (DINOv3 alone below `none` there, stage 2 LOG line 993). That is a rule choice made with test outcomes known; the report says so.

## Compute

- **Where.** Nautilus only (free). Training on one 48 GB-class card (L40 or L40S; stage 2 PLAN line 220); evaluation on L4 only. Paid compute is not planned: "Long training stays on Nautilus" (`STANDARDS.md` line 56, verified). Any move off Nautilus would be the user's decision with the price stated first, as for the mask experiment's `none` run (mask PLAN line 155).
- **Training, measured for the stage 2 pair on an L40 (verified, stage 2 PLAN lines 503, 504 and 509):** micro-batch 8, peak reserved 37.16 GiB (0.83 of the card), 7.68 s per step over the whole run with checkpoint writes, 46.33 h of pod time; GPU mean 66.3% under its 2.4-core CPU limit (line 506). Never run on an L40S, so nothing is measured there. The mask moved single-encoder step time little (`dinov3` 6.102 against 6.072 s, `c-radiov4` 6.211 against 6.319 s after 20 steps; mask LOG lines 67 and 88, verified), so about 46 h on an L40 is the working figure (speculative). Queue waits for these cards under the mask were 4.77 and 11.07 h (mask LOG lines 61 and 82), and the mask `none` Job waited about 20 h without starting (mask PLAN line 149).
- **Clean evaluation (joint-mask pair, measured):** four shard pods of 500, each 1.49 to 1.67 h run after 7.27 to 11.62 h queues (stage 2 LOG line 962, verified), so about 6 to 7 L4 pod-hours per pass and about 18 to 20 for three passes (speculative arithmetic; a higher success rate shortens a pass, mask LOG lines 196 and 229).
- **LIBERO-Plus (joint-mask pair, measured):** 151.32 L4 pod-hours over 17 pods for 16 shards (one interrupted attempt included), longest queue 26.12 h (stage 2 LOG line 1031, verified). About the same under the mask (speculative).
- **The 8-GPU gate** (`STANDARDS.md` line 50): shared with the 2026-11-30 experiment's three LIBERO-Plus Jobs, rendered at parallelism 3, 3 and 2, which together already reach 8 (mask LOG line 223, verified). The pair's training pod and evaluation pods count against the same 8; the experiment session keeps our total at or under 8 (by a lower parallelism or by waiting), and asks the user before going over.
- **Disk.** One running job holds about 20 GB and briefly about 40 GB (stage 2 PLAN line 52); the runs volume had 858G free before the mask `none` copy-back (mask LOG line 166). New run folders do not overwrite any stage 2 or mask checkpoint.
- **Every Job needs the user's OK in the experiment window** (direction `CLAUDE.md`, "Approval").

## Hand-off

The experiment session (vis-experiment) prepares the pair's Jobs by reviewed PR and submits them, and does each only on the user's own go in its window: preparing the Jobs and submitting them each need the user's go, one go per Job for submitting (root `CLAUDE.md`, "Rules for every agent"; mask PLAN line 172). Before the training Job:
- **(i)** The training render for `dinov3+c-radiov4` with `--action-mask first_frame` (the mask experiment's `render.sh` covers `none`, `dinov3` and `c-radiov4` only, mask LOG line 27), with the stage 2 pair's resources ("Design"), and a diff of its command and body against the stage 2 pair's rendered Job and against `afm-dinov3-s0`'s that shows only the expected lines.
- **(ii)** The switch's checks (iii) and (iv) shown for a two-source configuration (the action output does not depend on the future video tokens; a two-step training smoke), on the Mac, or the existing test cited if it already covers two sources.
- **(iii)** At the first-minutes check: the `[first batch]` VAE, DINOv3 and C-RADIOv4 loss terms against the stage 2 pair's (expected bit-equal, as for the single encoders), micro-batch fit, step time, host memory, GPU use.
- **(iv) Evaluation renders.** The clean and LIBERO-Plus evaluation Jobs for the pair, rendered with its `=== MODEL` pin (the mask experiment's `render.sh` covers three configurations only, mask LOG line 27; its LIBERO-Plus template comes from stage 2's, mask LOG lines 221 to 223), each with a body diff against the mask experiment's rendered `dinov3` Jobs (`jobs/rendered/job-lp-dinov3-s0.yaml` and the clean `dinov3` render) that shows only the expected lines (name, labels, config, model pin, run and records folders, parallelism, deadlines and the pair's HF Secret use), so the evaluation is shown to be exactly the 2026-11-30 protocol.
- The PR pins the source commit, the run folder name on `stacking-encoders-runs`, the records folder, and where the analysis code for the statistic above lives, and asks the planning lead to confirm them. This folder's `LOG.md` (created by the experiment session) gets the step-by-step record; the planning lead writes the direction `LOG.md` entry.

## Open items for the user (not decided here)

**(a) Also train `dinov3+siglip2` under the mask?** This would add stage 2's contrast pairing (the one the paper reports as helping, stage 2 PLAN line 18), so selectivity could be described. `siglip2` alone was not trained under the mask, so its "below its member" comparison would need a second run.
- Option 1: no, pair only (this PLAN). Cheapest; says nothing about selectivity.
- Option 2: add `dinov3+siglip2` only. One more run of about two days on an L40 (stage 2: 46.83 h, stage 2 PLAN line 509) plus its evaluations; gives the comparison against `dinov3` but not against SigLIP 2 alone.
- Option 3: add `dinov3+siglip2` and `siglip2`. Two more runs and their evaluations; the full stage 2 shape under the mask; competes with the 8-GPU gate for days.
- Recommendation: option 1 now, and decide on 2 or 3 after this pair's result, because the question the user asked is about pairings that make it worse, and without the pair's own sign the contrast has nothing to contrast with. The cost of deciding later is that the choice is then made from a test outcome (a named exception, as in stage 2 PLAN line 457).

**(b) More training seeds later?**
- Option 1: none; report the one-seed lead.
- Option 2: seeds 1 and 2 of the pair and both members (and `none` for the DINOv3-against-no-encoder line), under stage 2's constraint on adding seeds (stage 2 PLAN lines 459 to 466): eight more runs.
- Recommendation: decide after the one-seed result, under stage 2's constraint (seeds added to both sides of a comparison, the decision recorded with seed 0 known). A firm statement about this pair needs three seeds whatever seed 0 shows.

## Sign-off

The planning lead: signed 2026-12-04 (vis-planning; after the read-only review on PR #133). Covers: question, the one run, the members reused, the evaluation, the labels, the cases, the start condition.

The user: 2026-12-04, in the planning window, answering the lead's three points: the override ("what's this about a rule change as a pr feel free to just merge that", PR #134); about two days of training on Nautilus ("that's fine"); open item (a) option 1, the second pair waits for this pair's result ("okay sure"). Open item (b) is left for after the one-seed result, as recommended. Covers: the standards override under "Seeds" and open item (a).

Points for the lead to confirm before sign-off (this worker's choices): the paper's sizes are left out and only its sign is used; stage 2's calibration line is not a gate (the lead removed it on 2026-12-04: this PLAN reads nothing as a reproduction, and with the single encoders level with the no-encoder model on the seed 41 clean pass a sign-only gate could void the reading on a fraction of a point; d(`dinov3` - `none`) is reported with every overall line instead); "passes disagree" uses the sign labels as its bands; the clean gate G1 is applied to the pair's seed 41 pass; the start condition follows the clean case, not case L1 of the 2026-12-03 amendment (the user's proposal of 2026-12-04, recommended by the lead; "Start condition"). The lead confirmed the sign-only labels, "passes disagree" on sign labels, G1 on the pair's seed 41 pass and leaving the 8-GPU arrangement to the experiment session and the user (2026-12-04).

## Amendments

- **2026-12-04 (recorded by vis-experiment, the lead's request; before any Job of this experiment is submitted): the Jobs are prepared before the mask experiment's clean case is known.** On the user's own go in the vis-experiment window, "go prepare the pair" (2026-12-04, about 05:50Z), the experiment session prepared this experiment's Jobs (PR #135) while the mask experiment's clean passes 42 and 43 were still running. This departs from "Start condition", where case 1 has the Jobs prepared after the clean case is known and "nothing is prepared until then" covers the other cases. **Submission is unchanged:** only after the nine clean passes are read, on the user's go per Job; if the clean case is not case 1, or the validity gate fails, or a checkpoint is "not available", the prepared files stay unsubmitted until the user decides whether the run starts at all. Pins confirmed by the planning lead subject to the PR #135 review: source commit `92edabcb`, run folder `/mnt/runs/runs/afm-dinov3-c-radiov4-s0`, records `/mnt/proxy/rollouts/afm/dinov3-c-radiov4-s0/`, analysis `analysis/pair_reading.py`.
