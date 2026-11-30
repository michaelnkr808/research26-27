# Plan: action first-frame mask (when the action part may read only the current frame, do the DINOv3 and C-RADIOv4 models still score below the no-encoder model on clean LIBERO?)

2026-11-30, written by a worker of the planning lead (vis-lab stacking-encoders), branch `stacking-encoders-action-mask-design`, base `25438b6` (origin/main, which contains `e465097`). **Design only:** no code, no Job, nothing run, no cluster or paid-compute action. A new training experiment, diagnostic, under decision 006; not part of the reproduction of liu2026what. Labels: **verified** (read this session in the named file and line), **recalled**, **speculative** (reasoning or arithmetic not measured; predictions are speculative by definition). Paths are relative to `world-model-stacking-encoders/`. "Stage 2 PLAN" and "stage 2 LOG" are `experiments/2026-11-15-pretrained-start-pairings/PLAN.md` and `LOG.md`; "the imagined-future plan" is that folder's `diagnosis/2026-11-25-imagined-future-test-plan.md`; "step2-reading" is `experiments/2026-11-12-pretrained-start-sizing/step2-reading.md`; "the paper note" is `literature/notes/liu2026-what-visual-representations-wams.md`.

Once the first training run of this experiment starts, this design is locked and changes become dated amendments at the bottom (`../_standards/04` line 12, verified).

## In plain words

In our model the action part of the network can look at every video token, including the future frames the model is imagining. The imagined-future test found that the DINOv3 and C-RADIOv4 models act worse than the no-encoder model whenever they are not handed the true future, and just as badly when the future is replaced by noise. That leaves two stories. Either the encoder models learned to lean on the future more than the no-encoder model did, so they learned less about acting from the current frame; or the extra feature channels crowd out what the 8-layer network can learn about the current frame (the user's candidate 1). This experiment retrains three models (no encoder, DINOv3, C-RADIOv4) exactly as before except that the action part may look only at the current frame, as in Fast-WAM's base model. If the encoder models then catch up with the no-encoder model on clean LIBERO, the first story is the lead; if they stay well below, the second is. One training run per model, so whatever comes out is a lead for the next step, not a finding.

## Question

On the stage 2 model and recipe (stage 2 PLAN line 15: Fast-WAM's `FastWAMJoint`, video expert from Wan 2.2 TI2V-5B blocks 0 to 7, 8 layers; verified), when the action tokens may attend only to the first (current) video frame's tokens, as in Fast-WAM's base model, instead of to all video tokens as in `FastWAMJoint`, do the `dinov3` and `c-radiov4` single-encoder models still score below the no-encoder model `none` on clean LIBERO?

Why this question (direction `LOG.md` line 2419, the planning lead's reading of the imagined-future test, speculative there): the test's case 1 came with the label "also present with no future information" for both encoders, so it cannot separate (a) the encoder models learned to lean on the future more than `none` from (b) crowding out (the user's candidate 1, direction `LOG.md` line 2251). Under (a) the encoder models catch up with `none` once the action part cannot read the future; under (b) they do not (direction `LOG.md` line 2421). The other open candidates of the 2026-11-25 hypotheses entry, our feature-pipeline choices where the paper is silent (candidate 3) and the pixel source (candidate 4) (direction `LOG.md` lines 2253 and 2254), are not separated by this experiment.

## Where the method comes from

- **The mask: Fast-WAM's base model.** "In the base model the action tokens attend only to the first video frame (`fw:fastwam.py:415-417`, verified)", whereas `FastWAMJoint` "lets action attend to all video tokens (`fw:fastwam_joint.py:47-48`)" (step2-reading line 76, verified there; repeated at line 106). Fast-WAM has no external encoders (stage 2 PLAN line 86, verified).
- **Our own step:** applying that mask to models whose video tokens also carry encoder channels, inside `FastWAMJoint` and our training and inference code, and using it as a diagnostic. No paper does this, as far as the files read here show.
- **A departure from the paper.** liu2026what's model predicts future features from noise at inference time and, in its default joint denoising, the action is denoised together with them: "At inference, future features are initialized from noise and participate in joint denoising" (App. B.2, p15, quoted in the paper note line 46, verified there). So no number from this experiment is compared with the paper's, and nothing here is read as a reproduction or a non-reproduction.
- **Everything else** is the stage 2 recipe unchanged (stage 2 PLAN "Design", lines 72 to 115, and its amendments).
- **The edges, the gate, the three passes and the choice of encoders** are the planning lead's (see "Sign-off").

## What is known when this is written

- **The mask in our code (verified, `src/proxy_wam.py`).** `_mask` (lines 390 to 393) calls `model._build_mot_attention_mask(video_seq_len=..., action_seq_len=HORIZON, video_tokens_per_frame=tpf, ...)`. The same `_mask` is passed in training (`training_loss`, line 419) and at inference (`infer_actions`, line 456). `build_model` sets `video_attention_mask_mode="first_frame_causal"` (line 381) and `seperated_timestep=True` (line 379); what these two allow for the video rows and the timestep of the first frame is not read here.
- **Training (verified, `training_loss`, lines 396 to 433).** Video and action noise levels are drawn separately (lines 405, 407); the future latent steps are the true future noised at the video level (line 411); latent step 0 is reset to the clean observation (line 413); the video loss is on steps 1 and 2 only, one term per source, plus the action term, all summed at weight 1 (lines 421 to 433). `pretrained_train.py` calls this function (line 133, verified).
- **Inference (verified, `infer_actions`, lines 437 to 465).** Video and actions start from noise and are denoised jointly over 10 steps (`INFER_STEPS = 10`, line 70), latent step 0 reset to the observation before the first step and after every step (lines 452, 464). Rollouts call it directly (`src/rollout.py` line 334) and through a CUDA-graph path (lines 242 and 251) (verified by `grep`, lines not read in full).
- **Pairing with stage 2.** With the same training seed the data order is identical (stage 2 PLAN line 108, verified there), and with the same channel count the noise and timestep draws and the fresh parameters are the same as well (same line, read the other way; speculative until the PR's done check (i) shows it, and only if the mask switch draws no random numbers). So each new run is paired with its stage 2 seed 0 counterpart in everything except the mask (speculative).
- **Stage 2 clean LIBERO results seen (evaluation seed 41 only; stage 2 PLAN line 113).** `none` 92.55 (1,851 of 2,000; stage 2 PLAN line 404, verified there from the stage 1 LOG); `dinov3` 85.7 (473 + 430 + 458 + 353 = 1,714 of 2,000; stage 2 LOG line 845); `c-radiov4`: the LOG prints "B = 76.6%" from 390 + 468 + 339 + 336 = 1,533 of 2,000 (stage 2 LOG line 832), which is 76.65 (arithmetic); this PLAN uses 76.65, as the imagined-future plan does ("What is known", third bullet); `siglip2` 72.9 (stage 2 LOG line 862).
- **Imagined-future test result seen (stage 2 LOG lines 1161 to 1165, verified there from `result.json`).** Case 1. `dinov3`: Q 1.6222, firmly "clearly worse"; G 0.8971, "goes away with the true future"; Q_N 1.7751, label "also present with no future information". `c-radiov4`: Q 1.8107, G 0.9368, Q_N 2.0732, same zones and label. `siglip2`: Q 1.3980, "unclear". The planning lead's reading of it is direction `LOG.md` lines 2417 to 2422.
- Also seen when this is written: the stage 2 LIBERO-Plus results logged in the stage 2 LOG up to its last entry (2026-11-30), including `none` 50.83, `c-radiov4` 44.61 and `dinov3` 41.74 (the imagined-future plan, "What is known", third and fourth bullets). None of them is used below.

## Design

### Configurations
Three training runs, training seed 0: `none`, `dinov3`, `c-radiov4`. `none` is retrained because the mask changes it too.

**The one change.** The action-to-video attention mask: the action tokens attend only to the tokens of video latent step 0 (the current frame), in training and at inference time. Which rows and columns this means beyond the action-to-video block (action to action, action to text and proprio context, video to action, video to video) is kept as `FastWAMJoint` has it today unless Fast-WAM's base mask differs there; the experiment session pins each block in its PR (Hand-off).

**What stays identical to the stage 2 seed 0 runs** (stage 2 PLAN lines 15, 75 to 110, and its amendments): data (all four suites, all 1,712 episodes, the cached latents), caches, encoders, feature channels and their z-score normalisation, channel order, losses and their weights, the schedule, 21,696 optimizer steps and the final checkpoint only (line 110), 8 layers, the Wan 2.2 start and its widening, global batch 128 with micro-batch by stage 1's rule, card type L40 or L40S (line 220). The video expert still predicts the future latents and features in training, with the same loss terms (`training_loss`, lines 421 to 433).

**Why these two encoders.** They are the two that were firmly "clearly worse" in the imagined-future test (stage 2 LOG lines 1162 to 1163). SigLIP 2 ("unclear", line 1164) and the two pairs are left out for time (see "Limits").

### Inference
- **A reading the experiment session pins in code before any evaluation:** under this mask, does the action output depend on the future video tokens at all? It can still depend on them if the first-frame video tokens attend to the future frames inside the video expert (the video rows of the mask, `first_frame_causal`, `proxy_wam.py` line 381), and it can depend on the video timestep if the first frame's tokens are modulated by it (`seperated_timestep=True`, line 379) (both speculative; not read here).
- **Relayed reading (recalled; the experiment session, 2026-11-30, not opened by this worker):** it does not. Under `first_frame_causal` the first-frame tokens attend only to themselves (`fw:wan_video_dit.py:517-521`) and take video timestep 0 (`fw:wan_video_dit.py:553-562`). Done check (iii) confirms it in code before any Job.
- **Decided by the lead (2026-11-30):** rollouts keep the stage 2 joint inference loop, `infer_actions` as today (lines 437 to 465) with the new mask applied (line 456). Skipping the future denoising is not used.
- All other inference settings as stage 2: 10 steps, replan every 10, 30 wait steps, no ensembling, text guidance 1.0, binarized gripper, bf16 autocast (stage 2 PLAN line 114; imagined-future plan "What is known", first bullet).

### Evaluation
- The stage 2 clean LIBERO protocol (stage 2 PLAN line 113): 4 suites, 40 tasks, all 50 init states per task, 2,000 rollouts per pass, four-suite average. On L4 cards only (line 115).
- **Three passes of the same trained model** for each of the three new checkpoints: evaluation seeds 41, 42 and 43, so 6,000 rollouts per checkpoint and 18,000 in total (arithmetic). The evaluation seed sets the starting noise of every policy call and seeds the environment (imagined-future plan, "What is known", fourth bullet).
- Coverage and missing rollouts as stage 2 decided (stage 2 PLAN line 418): a rollout with no record is rerun; still missing after a rerun, it is left out of the denominator and counted; more than 1% missing in a pass (21 or more of 2,000) makes that checkpoint "not available" for the reading (this last clause added by the design worker, confirmed by the lead 2026-11-30).
- LIBERO-Plus is not part of this experiment. Whether to run it is the user's decision after the clean result.

### Statistic (defined before any result)
- For checkpoint c and evaluation seed k: **B_k(c)** = the four-suite average success rate on that pass, in percentage points (stage 2's B, stage 2 PLAN line 124).
- **S(c)** = the mean of B_41(c), B_42(c), B_43(c). The primary number.
- **D(e) = S(`none`) - S(e)**, for e = `dinov3`, `c-radiov4`, all under the new mask. Computed from unrounded rates.
- **The old gaps** (joint mask, stage 2, evaluation seed 41 only; values from "What is known", differences arithmetic): `dinov3`: 92.55 - 85.7 = 6.85, half = 3.425. `c-radiov4`: 92.55 - 76.65 = 15.90, half = 7.95.
- **The encoder-side change, like for like on the evaluation seed 41 pass:** **R(e) = B_41(e, new mask) - B_41(e, old mask)**, where B_41(e, old mask) is the stage 2 joint-mask seed 41 rate (85.7 for `dinov3`, 76.65 for `c-radiov4`; "What is known"). Computed from unrounded rates.
- Also **D_41(e)** = B_41(`none`) - B_41(e), reported beside the old gaps (descriptive).

## Predictions (written before any run; they carry no consequence)

The lead has no confident prediction (speculative). Story (a) predicts that with the action part limited to the current frame, `dinov3` and `c-radiov4` come within about 2 points of `none`. Story (b) predicts that they stay at least half their old gap below `none`, because the backbone still spends itself on the feature channels whatever the action part may attend to.

## Reading rule (fixed before any run; per encoder e, from the point estimates D(e))

- **"closes"** if D(e) <= 2.0 **and** R(e) >= half of e's old gap (3.425 for `dinov3`, 7.95 for `c-radiov4`): the gap is small and the encoder model itself rose by at least half its old gap.
- **"closes by the baseline falling"** if D(e) <= 2.0 and R(e) is below that edge. This is not "closes": case 1 does not apply to it, it goes to case 3, and the report says how much of the old gap came from `none` falling (B_41(`none`, new mask) - 92.55) and how much from the encoder rising (R(e)).
- **"stays"** if D(e) >= half of e's old gap: 3.425 for `dinov3`, 7.95 for `c-radiov4`.
- **"partly closes"** otherwise.
- A negative D(e) (the encoder above `none`) counts as D(e) <= 2.0, so it is "closes" or "closes by the baseline falling" by the encoder-side condition (added by the design worker, confirmed by the lead 2026-11-30).
- **Validity gate.** If S(`none`) under the new mask is below 90.0 (stage 1's pass bar, stage 2 PLAN line 25), the zones are still reported but marked "baseline changed by the mask", and no case below is claimed. With the gate passed and D(e) <= 2.0, an encoder at "closes" has S(e) >= 90.0 - 2.0 = 88.0 (arithmetic).
- If a checkpoint is "not available" (coverage) or has no checkpoint (a training run that fails its one rerun, stage 2 PLAN line 109), every zone that needs it is "not available", and no case is claimed; the lead takes it to the user (added by the design worker, confirmed by the lead 2026-11-30).

## What each outcome leads to (written before any run; exactly one case applies, checked in this order, and only if the validity gate passes)

1. **Both encoders "close"** ("closes by the baseline falling" does not count). Story (a) is the lead: the encoder models' deficit on clean LIBERO goes with the action part's access to the future. The user decides whether the study moves to the first-frame mask (a departure from the paper) for the pairing question.
2. **Both encoders "stay".** The action part's access to the future is not the main cause of the deficit. This does not single out crowding out (story (b)): it remains a lead together with what else is still open in the direction `LOG.md` entry of 2026-11-25 on why performance fell (lines 2250 to 2254), in particular our feature-pipeline choices where the paper is silent (candidate 3, line 2253). The sizes of the old gaps fit that candidate too: DINOv3, which needed the fewest such choices, is the least below `none` (line 2253; old gaps 6.85 against 15.90, "Statistic"). The next design is still on the feature side (for example the DreamWorld read, direction `LOG.md` line 2428, which stays a lead until the user has read that paper).
3. **Anything else**, including any "closes by the baseline falling". Reported as it is, per encoder, with its zone, and for that zone the split of the old gap into `none` falling and the encoder rising; the user decides what follows.

In every case: one training seed per configuration, so a lead and not a finding; the stage 2 locked decision rule, its one-seed reporting rule (stage 2 PLAN amendment 2026-11-18, lines 432 to 488) and every stage 2 result stand unchanged; nothing from this experiment goes into README key findings without the user's sign-off.

**If only the seed 41 pass exists when the user presents on Wednesday 2026-12-02,** it is shown as preliminary, with that label, beside the old seed 41 numbers, and no zone is read from it.

## Also reported, descriptive only (no bar, no decision made from them)

This list was added by the design worker and confirmed by the lead 2026-11-30.

- B_k(c) for every checkpoint and pass, with the per-suite rates and rollout coverage; the spread across the three passes per checkpoint (not training-seed noise).
- D_41(e) beside the old seed 41 gaps, and for every configuration, `none` included, B_41(new mask) - B_41(old mask), so the reader sees which side moved.
- The final training loss parts of each new run (action, VAE channels, encoder channels) beside its stage 2 seed 0 counterpart's.
- The result of done check (iii).

## Seeds

- Training seed 0 for each configuration, as the stage 2 seed 0 runs (stage 2 PLAN line 253), so each new run is paired with its stage 2 counterpart (see "What is known").
- Evaluation seeds 41, 42, 43 for clean LIBERO (this PLAN; stage 2 used 41 only for clean, line 113).
- **A standards override is needed.** `../_standards/07` line 9 asks for "at least 3 seeds for any reported comparison", and the one-seed override in `STANDARDS.md` ("Overrides of general standards") covers the stage 2 first pass only ("The override covers nothing else"). This experiment reports comparisons from one training seed per configuration. Its results are single-training-seed descriptions under the same terms as that override (no claim that one configuration beats another). Adding that override line for this experiment to `STANDARDS.md` is the planning lead's, by PR with the user's OK; this worker may not edit that file.

## Limits (stated before any run)

- **One training seed.** Training-seed variance is unmeasured for every configuration on this model, so any D(e) can come partly from it. One `none` run carries both comparisons (direction `LOG.md` line 2422 makes the same point for stage 2).
- **The edges are our own and uncalibrated:** 2.0 points and one half of the old gap. The old gaps come from one pass each (evaluation seed 41), the new D(e) from three; the edges compare those two on purpose and do not correct for it. From 2,000 rollouts per rate, the binomial standard error is about 0.59 points for `none` at 92.55, 0.78 for `dinov3` at 85.7 and 0.95 for `c-radiov4` at 76.65 (the last two as in stage 2 LOG lines 845 and 832), so about 1.0 point on the `dinov3` old gap and 1.1 on the `c-radiov4` old gap (arithmetic, treating rollouts as independent, which they are not quite: one starting-noise tensor per evaluation seed, imagined-future plan "What is known", fourth bullet). The half-gap edges carry about half of that.
- **DINOv3's zone is fragile.** Its "partly closes" window is only about 1.4 points wide (2.0 to 3.425), and its spread across evaluation seeds was large on LIBERO-Plus: 49.970, 34.536 and 40.718 under seeds 41, 42 and 43, SD 7.768, against 3.041 for `none` and 1.245 for `c-radiov4` (stage 2 LOG lines 954 and 993). Clean LIBERO may spread less, but nothing measures that yet, so a `dinov3` zone near an edge can flip with the passes.
- **The design was chosen with stage 2's test outcomes known** (clean and LIBERO-Plus) and with the imagined-future result known.
- **Clean LIBERO only.** A gap that closes on clean LIBERO says nothing yet about LIBERO-Plus.
- **"stays" does not prove crowding out.** It shows only that the action part's access to the future is not the main cause; our feature-pipeline choices (candidate 3) fit it as well (see case 2).
- **SigLIP 2 and the two pairs are not run** (time), so nothing here speaks for them.
- **The mask also changes what the action part can learn from,** for `none` as well; a change in `none` itself is possible, which is why the validity gate exists.
- **Not the paper's model.** The mask departs from liu2026what's joint denoising (see "Where the method comes from"); no number here is compared with the paper's.

## Test-set use

Clean LIBERO evaluation outcomes are test-set outcomes: three checkpoints, three passes each, each logged at submit in this folder's `LOG.md` with date and checkpoint before any outcome is read. No hyperparameter, checkpoint, step count, threshold or edge is chosen from them. This design itself was written after stage 2's test outcomes (clean and LIBERO-Plus) were read; it is a named design choice made with test outcomes known, and the report says so.

## Compute

- **Where.** Nautilus: training on 48 GB-class cards (L40 or L40S, stage 2 PLAN line 220), three runs in parallel (3 GPUs, under the 8-GPU gate, `STANDARDS.md`, "Compute budget"); clean evaluations on L4 only.
- **Training, measured on the stage 2 recipe.** On an L40S: 23.54 (`none`) and 24.07 (`dinov3`) L40S-hours of training steps per run (Modal L40S, sizing `LOG.md` line 41, verified; steps only, no checkpoint writes or start-up), and about 24.4 h projected for `none` on a Nautilus L40S from 300 timed steps (stage 2 PLAN line 405). `c-radiov4` has not been timed on an L40S. **Every stage 2 run landed on an L40, not an L40S** (stage 2 PLAN line 502), where the pod times were `none` 32.18 h (line 405), `dinov3` 38.42 h and `c-radiov4` 39.43 h, after queue waits of 7.36 to 7.72 h for the single encoders, and those three waits came after 10.7 h Pending in a first try that was deleted (line 509). So "about a day per run" (direction `LOG.md` line 2428) holds only on an L40S; on an L40 it is about a day and a half (speculative, assuming the mask does not change step time).
- **Clean evaluation, measured per pass of 2,000 on the joint-mask checkpoints** (four shard pods of 500): about 4.4 L4 GPU-hours for `none` (stage 2 PLAN line 407), about 5.5 for `dinov3` and 6.2 for `c-radiov4` (line 511; different bases, explained there). Nine passes: about 48 L4 GPU-hours (3 x 4.4 + 3 x 5.5 + 3 x 6.2, speculative arithmetic; slightly low, because the `none` figure leaves out container start-up, line 511; a lower success rate also makes a pass longer). Clean shard pods waited 0.70 to 24.84 h for an L4 in stage 2 (line 498).
- **Wednesday 2026-12-02 (speculative arithmetic).** After the code PR is merged, training takes about one to one and a half days of pod time plus the queue, then the seed 41 pass needs about 1.3 h per shard after its own queue. Even the seed 41 pass of all three checkpoints by Wednesday needs short queues and quick runs; the three-pass result is likely after it.
- **Disk.** Each running job holds about 20 GB of checkpoint and briefly about 40 GB (stage 2 PLAN line 52). New run folders must not overwrite the stage 2 checkpoints (Hand-off). Free space on `stacking-encoders-runs` is checked by the experiment session before submitting.
- **Paid compute is ruled out for this round by the lead (2026-11-30):** the three runs read about 515 GB of caches from Nautilus volumes (the experiment session's recorded figures, relayed and not opened here: VAE 31.4 GB, DINOv3 223.0 GB, C-RADIOv4 250.8 GB; those three sum to 505.2 GB, and the 9.83 GB Wan 2.2 start-weights shard brings it to about 515 GB, arithmetic) and there is no tested way to move them off Nautilus. Any later paid run would need the user's go with the price stated first, and the user's standing rule is "short jobs only" and "long training stays on Nautilus" (`STANDARDS.md`, "Paid compute").
- **Every Job needs the user's OK in the experiment window** (`CLAUDE.md` of this direction, "Approval").

## Hand-off

The experiment session (vis-experiment) makes the code change by reviewed PR, as a switch whose default leaves the stage 2 path unchanged, and runs nothing on the cluster or a paid provider except on the user's own go in its window. Done checks, all before any training Job:
- **(i) Switch off:** outputs (training loss parts and `infer_actions` output) equal the current code's on the same inputs and noise; largest absolute difference reported, expected 0.
- **(ii) Switch on:** the mask's action rows equal Fast-WAM base's for the action rows (`fw:fastwam.py:415-417`, as cited in step2-reading line 76; the PR cites the lines it compared).
- **(iii) Switch on:** perturbing the future video tokens leaves the action output unchanged (largest absolute difference reported, expected 0). If the action output still depends on the future tokens under the mask, that is a stop-and-ask to the planning lead before any Job: the experiment would then not remove the future from the action path.
- **(iv)** A short training smoke run with the switch on, for each of the three configurations or for the widest one, with micro-batch, step time and peak memory logged.

The PR pins every implementation reading this PLAN does not spell out and asks the planning lead to confirm them, at least: each block of the new mask other than action-to-video; whether the first-frame video tokens attend to future frames and whether the video timestep reaches the action output; how the switch reaches training, `infer_actions` and the rollout CUDA-graph path, and how it is stored with the checkpoint (for example in its saved config) so that a checkpoint cannot be evaluated under the other mask; the run folder names on `stacking-encoders-runs`, separate from stage 2's; the source commit, image and card model of each run. This folder's `LOG.md` (created by the experiment session) gets the step-by-step record; the planning lead writes the direction `LOG.md` entry.

## Sign-off

The design (question, three runs, the one change, the evaluation, the reading rule, the gate, the outcomes, the limits) was set by the planning lead on 2026-11-30 under the user's instruction in the planning window that day, as relayed by the lead: "I want you to just go and get this done". That quote is in the planning window chat only and in no file on main yet; it will be recorded in the direction `LOG.md` entry of 2026-11-30 that the lead writes at merge. The encoder-side condition and the "closes by the baseline falling" zone were added by the lead on 2026-11-30 after the PR #112 review; rules added by the design worker are marked as such and were confirmed by the lead the same day. The lead chose the encoders, the three passes, the edges and the gate under that instruction, and the user may change any of them before a run. The standards override under "Seeds" stands only with the user's OK.

## Amendments

- **2026-11-30 (before the first training Job; recorded by vis-experiment, decided by the planning lead 2026-11-30):** done check (iv), the training smoke, is split. The Mac half (two optimizer steps on the tiny model with the switch on, `src/test_action_mask.py` check 4) runs before any Job. The cluster half (micro-batch, step time and peak memory on the real model) is the first optimizer steps of the three real training Jobs, watched, instead of a separate smoke Job. Checks (i) to (iii) all run before any Job, as written.
