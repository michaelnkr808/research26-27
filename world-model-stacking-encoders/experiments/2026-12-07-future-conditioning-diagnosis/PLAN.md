# Plan: future-conditioning diagnosis on existing 8-layer checkpoints (why does letting the action part read the imagined future hurt this small world action model?)

2026-12-07 (written 2026-12-08 UTC), by a worker of the planning lead (vis-lab stacking-encoders), branch `stacking-encoders-future-diagnosis-plan`, base `e4bf189` (origin/main). **Design only:** no code, no Job, nothing run, no cluster or paid-compute action. A diagnostic under decision 006 on checkpoints that already exist; no training. Labels: **verified** (read this session in the named file and line), **recalled** (relayed or remembered, not opened here), **speculative** (reasoning or arithmetic not measured; predictions are speculative by definition). Paths are relative to `world-model-stacking-encoders/`. Short names: "the mask PLAN" and "the mask LOG" are `experiments/2026-11-30-action-first-frame-mask/PLAN.md` and `LOG.md`; "stage 2 PLAN" and "stage 2 LOG" are `experiments/2026-11-15-pretrained-start-pairings/PLAN.md` and `LOG.md`; "the imagined-future plan" is that folder's `diagnosis/2026-11-25-imagined-future-test-plan.md`; "the pair PLAN" is `experiments/2026-12-04-first-frame-mask-pair/PLAN.md`; "Zhou" is Zhou et al., "What Makes World Action Models Generalize? An Empirical Study of Test-Time Future Modeling", arXiv 2609.34981v2 (29 Sep 2026; a preprint, not peer reviewed), read this session as plain text of the arXiv HTML; "the brief" is the planning lead's project brief in the Arbor project folder (not in git), read this session.

Once the first Job of this experiment is submitted, this design is locked and changes become dated amendments at the bottom (`../_standards/04` line 12, as the mask PLAN line 5 cites it).

## In plain words

Our 8-layer model makes its action by looking at a picture of the future that it imagines at the same time. When the action part may only look at the current frame, the encoder models stop being worse than the no-encoder model and even pass it on LIBERO-Plus. So something about reading the imagined future hurts. This experiment asks where, using the models we already have. Part A borrows a trick from Zhou: during the ten clean-up steps of a decision, let the video part clean up the imagined future for only the first t steps, then freeze what the action part sees. At t = 1 the action part sees pure noise where the future would be. If the encoder models catch up with the no-encoder model at t = 1, the harm is in the future the model imagines; if they stay behind, the harm is already in how the action part was trained to use the future positions, whatever is in them. Part B measures, on training clips, how close the imagined future is to the real one, separately for the picture channels and the encoder channels, for both the old models and the current-frame-only models. That tests the user's "crowding" idea: do encoder models imagine the picture worse whatever the action part may look at? No retraining; one training seed per model, so every outcome is a lead and not a finding.

## Question

On the existing training seed 0 checkpoints of the stage 2 joint-mask models (`FastWAMJoint` cut to 8 of 30 layers from Wan 2.2 TI2V-5B, action tokens attend to all video tokens) and the first-frame-mask models:

- **Part A (closed loop, benchmark success).** When the video part is run for only the first t_d of the K = 10 inference steps and what it supplies to the action part is held fixed for the remaining steps, do the `dinov3` and `c-radiov4` joint-mask models still score below the joint-mask `none` model, in particular at t_d = 1, where the future the action part reads is pure noise?
- **Part B (open loop, training clips).** Do the encoder models predict the VAE (picture) channels of the future worse than `none`, under the joint mask and under the first-frame mask?

Why (the brief, lines 42 and 43, the mentor's directions relayed by the user, 2026-12-07; recalled, not in git): the mentor asks to diagnose why reading the future hurts with existing checkpoints (denoising steps, feature prediction quality, true-future interventions), and to isolate three overlapping causes: too few layers, poor future representations, the action part not using them. Each outcome below says which of the three it speaks for or against. Too few layers is not tested here (out of scope: no 16-layer run); the 8-layer outcomes here are the reference for that later comparison.

## Where the method comes from

- **Part A: Zhou Sec. 4.3 and Fig. 2, applied to our models.** Zhou's method, quoted from the text: "We take a model trained under the explicit paradigm and run its video expert for only the first t_denoise of the K steps of the schedule, holding the feature it supplies fixed for the rest of the action chunk, so that c_{t,k} = c_{t,t_denoise} for every k > t_denoise." "It is set at inference alone: nothing is retrained, the weights and the action denoising are those of the explicit paradigm, and t_denoise is the only quantity that varies. At t_denoise = K this recovers Eq. (5), the explicit paradigm itself." "At t_denoise = 1 the video expert is run once, at τ_1 = 1, where y^τ_{t+1:t+T} = ε ~ N(0, I): the future video tokens of Eq. (1) are pure Gaussian noise". The feature is defined in Sec. 3.2: "Let Φ_θ denote the map from the video expert to the representation read by the action expert", with "c_{t,k} = Φ_θ(Y_t^{τ_k})" (Eq. 4). (verified, Zhou text; notation transcribed from the HTML's plain text.)
- **What Zhou found (verified, Zhou Sec. 4.3; Fig. 2 caption: "Success rate (%) on LIBERO-Spatial for a model trained under the explicit paradigm").** "almost all of the gain comes from the first pass ... this single pass outperforms the latent paradigm by 26.44, 8.2, 13.4 and 89.8 points across the four settings. The nine forward passes that follow ... reach at best −1.62, +1.8, +0.8 and +0.8 against it." The sentence does not name the four settings, but the paper names its four generalization settings elsewhere: environmental perturbation (LIBERO-Plus), data efficiency (10-shot), and task generalization without and with video (Sec. 4.1 and Table 1; "the four generalization settings of Tab. 2", Sec. 6.3) (verified). Reading Fig. 2's four numbers as those four settings, measured on LIBERO-Spatial, is our inference (speculative). So Fig. 2 measures each t_denoise against the latent paradigm, a separately trained model. Zhou's Sec. 5.1 turns this into the inference of Simple-WAM: "The video expert makes one forward pass over the sequence with its future video tokens left at Gaussian noise, and the feature it produces conditions all K action steps" (Eq. 7). Sec. 5.2 adds a training change (τ = 1 with probability p = 0.5); that is a training modification and out of scope here.
- **Zhou's latent paradigm is our first-frame mask (verified, Zhou Sec. 4.1):** "The explicit and latent paradigms differ only in a structured attention mask, which decides whether the action tokens may attend to the future video tokens." Zhou's explicit paradigm corresponds to our joint mask. In Zhou's Table 1 (verified), reading the future is better on LIBERO-Plus at full size: explicit 67.72 against latent 53.75 (in distribution on LIBERO 97.75 against 96.85). Our 8-layer no-encoder model goes the other way: joint 50.831 against first-frame 54.94 on LIBERO-Plus (stage 2 LOG line 993; mask README line 5). This is the closest prior result to the question here. Not compared as numbers (different model size; see the next bullet).
- **Part A is an application, not a reproduction.** Our model differs from Zhou's in several ways. It has 8 of 30 layers (the brief, line 11; Zhou's model is 30 layers per its released config, the brief line 41, relayed from the literature session, recalled). In the encoder models, encoder channels are concatenated onto the VAE grid (stage 2). Our video loss weighting also differs: `training_loss` sums one video term per source and the action term, each at weight 1 (`src/proxy_wam.py` lines 441 to 449, verified), and never reads the constructor's `loss_lambda_video=1.0` (line 394). So an encoder model trains two or more video terms against one action term, which is the crowding mechanism of direction `LOG.md` line 2251. Zhou trains with "the video loss weight to λ = 3.0" (Zhou Sec. 6.1, verified; Sec. 6.1 describes Simple-WAM's training, and the text read does not say whether the Sec. 4 models used the same weight). Finally, we evaluate on full four-suite clean LIBERO and LIBERO-Plus, where Fig. 2 uses LIBERO-Spatial. No number from this experiment is compared with Zhou's or with liu2026what's (the mentor: do not compare with the paper at 30 layers; the brief line 43).
- **Part B: our own measurement; no paper does it this way** as far as the files read here show. It is the "imagination error" that the imagined-future plan defined as a descriptive item (line 77: "the mean squared difference between the imagined latent steps 1 and 2 and the true cached ones over the valid future steps, beside the mean square of the true values ... For the VAE channels also the ratio of each encoder checkpoint's error to `none`'s"; verified), now given a reading rule fixed before any run and extended to the first-frame checkpoints. It tests the user's "crowding out" candidate (direction `LOG.md` line 2251, verified: "An 8-layer backbone may spend itself predicting 1,024 or 1,152 feature channels").
- **The edges** are carried over from the mask PLAN (2.0 points and half the old gap, mask PLAN lines 72 to 75 and 165) for Part A. Part B's edges are this worker's, confirmed by the lead on 2026-12-07 (see "Sign-off").

## What is known when this is written

- **Inference in our code (verified, `src/proxy_wam.py` lines 452 to 481).** `infer_actions` starts video latents and actions from noise (or from a given starting noise), sets latent step 0 to the observation, builds the video and action schedules with `steps = INFER_STEPS = 10` (line 71), and in each of the 10 steps calls `model._joint_denoise_core` once on video and action together (lines 474 to 477), steps both schedulers (478, 479) and resets latent step 0 (480). So the action part reads the video tokens through the joint attention of each layer, in the same forward pass, at every step. Rollouts call it eagerly (`src/rollout.py` line 334) and through a CUDA graph (`GraphedInfer`, lines 241 to 251), both under bf16 autocast (verified).
- **The ten video levels (verified, stage 2 LOG line 1135, the imagined-future dry run):** `tv` = 1000.0, 978.26, 952.38, 921.05, 882.35, 833.33, 769.23, 681.82, 555.56, 357.14 (sigma 1.0 to 0.357). So even at full inference the action part never reads a clean future: at step 10 it reads the future at sigma 0.357, and most of the cleaning happens in the last four steps. In training, the share of video noise draws at or below sigma s is s / (5 - 4s) (imagined-future plan line 16, verified there), so about 0.36 of draws lie above sigma 0.9 (1 - 0.9 / 1.4, arithmetic): a near-noise future is common in our training, so t_d = 1 is not outside what the action part saw (speculative).
- **Does the video side read the action side? (verified there, mask LOG line 12, the experiment session's reading of check 2 and the Fast-WAM source):** "video rows identical to the joint mask's ... and no video token sees an action token"; "The first frame's token timestep is forced to 0 (fw:wan_video_dit.py:553-562)". If nothing else in the video stream depends on the action latents or the action timestep, holding the video latents and the video timestep fixed after step t_d holds the per-layer video features the action part reads fixed, which is Zhou's c_{t,k} = c_{t,t_denoise} (speculative until the implementation's done check (iii) shows it).
- **First-frame checkpoints do not read the future (verified, mask LOG line 23, done check (iii)):** with the first-frame mask, the largest absolute change of the action output when only the future video latents, the video timestep or the video starting noise change "is exactly 0, in fp32 and under bf16 autocast". So t_d changes nothing for them and **they are not swept in Part A.**
- **The imagined-future test (verified, imagined-future plan and stage 2 LOG lines 1155 to 1167).** How it was run: 600 training clips (5 episodes per task, 40 tasks, three windows per episode; plan line 24; LOG line 1159), open loop (no simulator, no rollouts), the six joint-mask seed 0 checkpoints, two per-clip noise seeds; metric: squared error of the first 10 actions (six motion dimensions) against the demonstration (plan line 37). Arm I is unmodified `infer_actions`; arm M writes the true future at the schedule's noise level before every step; arm N writes the starting noise z into latent steps 1 and 2 before every step with the video timestep `tv[0]` (plan lines 33 to 35). Statistics: Q = E(e, I) / E(none, I), G = the share of the gap closed by the true future, Q_N = E(e, N) / E(none, N) (plan lines 40 to 42). Result (LOG lines 1162 and 1163): `dinov3` Q 1.6222, G 0.8971, Q_N 1.7751; `c-radiov4` Q 1.8107, G 0.9368, Q_N 2.0732; case 1. Arm N is, up to the done check below, the open-loop form of Part A's t_d = 1 (the same held noise and the same held video timestep), and the encoder models' extra error was there in arm N too (Q_N at or above 1.5).
- **The imagination error, already measured descriptively for the joint-mask checkpoints (verified, stage 2 LOG line 1166):** "Imagination error, VAE channels, ratio to none: dinov3 1.1773, c-radiov4 1.1993, siglip2 1.1540, dinov3+c-radiov4 1.2067, dinov3+siglip2 1.1823; encoder channels, MSE over the true mean square: dinov3 0.5797 / 0.8069, c-radiov4 0.5989 / 0.8879". Part B's joint-mask side is therefore known before this design; its first-frame side is not.
- **Joint-mask benchmark results (seed 0; verified).** Clean LIBERO, evaluation seed 41 only: `none` 92.55, `dinov3` 85.7, `c-radiov4` 76.65 (mask PLAN line 31), `dinov3+c-radiov4` 83.5 (stage 2 LOG line 961). LIBERO-Plus, Y over seeds 41 / 42 / 43: `none` 50.831 (50.229 / 48.136 / 54.128), `c-radiov4` 44.606 (43.559 / 44.277 / 45.982), `dinov3` 41.741 (49.970 / 34.536 / 40.718) (stage 2 LOG line 993), `dinov3+c-radiov4` 42.413 (47.827 / 42.672 / 36.740) (pair LOG line 10). Old gaps: clean seed 41 6.85 and 15.90 (mask PLAN line 62); LIBERO-Plus 9.090 and 6.225 (mask PLAN line 164).
- **First-frame results (seed 0; verified).** Clean, three passes: S(`none`) 90.3833, S(`dinov3`) 90.5167, S(`c-radiov4`) 91.4333, both "closes", clean case 1 (mask LOG lines 315 to 319). LIBERO-Plus three-pass means 54.94 (`none`), 59.38 (`dinov3`), 62.12 (`c-radiov4`), both "closes", case L1 (mask README line 5). The first-frame pair `dinov3+c-radiov4`: trained, clean seed 41 pass 92.80, its other passes and LIBERO-Plus running (the brief line 27; recalled, relayed by the lead, not opened in the pair LOG here).
- **Seen when this is written:** every outcome above. Not seen: any rollout at t_d < K (none exists), any imagination error of a first-frame checkpoint (none exists), the clean passes 42 and 43 of the joint-mask checkpoints (none exists).

## Design

### Part A: denoising-step sweep on the joint-mask checkpoints

**Checkpoints (all joint mask, training seed 0, no retraining).** Required: `none` (`/mnt/proxy/runs/baseline-none-s0/model.pt`), `dinov3` and `c-radiov4` (`/mnt/runs/runs/pairings-<cfgk>-s0/model.pt`; imagined-future plan line 22, verified there). Second wave, descriptive only (no case depends on it; confirmed, see "Sign-off"): `dinov3+c-radiov4`. It is the direction's test case. Its first-frame twin is one training run under the first-frame mask (pair PLAN line 38) and is being evaluated now (the brief line 27, recalled), so this wave completes mask x t_d for the pair. Not run: `siglip2` and `dinov3+siglip2`. They have no first-frame twin to set beside them, `siglip2` was "unclear" in the imagined-future test (stage 2 LOG line 1164), and each LIBERO-Plus sweep cell costs about 110 L4 pod-hours (see "Compute"). They can be added by amendment.

**The one change: t_d.** At inference time, for step k = 1..K (K = 10): steps 1 to t_d are exactly `infer_actions`. For every step k > t_d, the video latents and the video timestep passed to `_joint_denoise_core` are the ones passed at step t_d (its input, not the scheduler's output after it); the action latents, the action timestep, the action scheduler step and the reset of latent step 0 are unchanged. So t_d = 1 holds latent steps 1 and 2 at the starting noise and the video timestep at `tv[0]` = 1000.0 (sigma 1.0) for all ten steps, which is Zhou's t_denoise = 1. t_d = K is the existing inference, unchanged. Holding the video input recomputes the same video features at every held step; caching them would save time but is not needed (and is not done unless done check (iii) fails; see Hand-off).

**t_d values.** Required: t_d = 1 and t_d = K = 10. Intermediates (clean LIBERO only, descriptive; confirmed, see "Sign-off"):
- t_d = 5: from step 6 on, the action part reads the future held at sigma 0.882, the input of step 5.
- t_d = 8: steps 9 and 10 read the step-8 input, so the action part reads sigma 0.682 at steps 8 to 10 (levels from stage 2 LOG line 1135).

The schedule does most of its cleaning in the last steps, so 5 and 8 sit on either side of where the imagined future first takes shape. Their cost is under "Compute".

**What the LIBERO-Plus runs at t_d = 1 add over arm N of the imagined-future test.** Arm N already showed the encoder deficit with a noise future: Q_N 1.7751 and 2.0732 (stage 2 LOG lines 1162 and 1163). But arm N was open loop, on training clips, and measured squared action error against one demonstration. Part A at t_d = 1 is closed loop, so mistakes feed back. It measures task success, the benchmark's own metric. It also runs on perturbed scenes the model never saw, which is where the joint encoder deficit and Zhou's effect both show up. A deficit on familiar clips need not carry over to success in perturbed rollouts, and the reverse holds too (imagined-future plan line 84, "Open loop, familiar inputs").

**Inference settings otherwise as stage 2:** 10 steps, replan every 10, 30 wait steps, no ensembling, text guidance 1.0, binarized gripper (stage 2 PLAN line 114, verified). Bf16 autocast is as in rollouts (`src/rollout.py` line 333; imagined-future plan line 15, verified). Starting noise is `request_noise(eval_seed, channels)` (imagined-future plan line 18). So each pass at t_d = 1 uses the same environments, initial states and starting noise as the t_d = K pass with the same evaluation seed, and the comparison is paired pass by pass.

**Benchmarks, full passes only, no subsets.** Clean LIBERO by the stage 2 protocol (stage 2 PLAN line 113: 4 suites, 40 tasks, 50 init states, 2,000 rollouts per pass, four-suite average; L4 only, line 115). LIBERO-Plus by the stage 2 protocol (line 114: all 10,030 episodes per evaluation seed; rate = total successes over total evaluated episodes, line 118). Coverage as the mask PLAN (lines 55 and 162): a missing rollout is rerun; more than 1% missing in a pass (21 of 2,000, 101 of 10,030) makes that checkpoint "not available".

**Cells (confirmed by the lead, 2026-12-07; see "Sign-off").**

1. **Priority 1, LIBERO-Plus at t_d = 1**, evaluation seeds 41, 42, 43, for `none`, `dinov3`, `c-radiov4`. t_d = K reuses the existing three passes of each (stage 2 LOG line 993).
2. **Clean LIBERO at t_d = 1**, seeds 41, 42, 43, same three checkpoints, **and clean at t_d = K, seeds 42 and 43** (new; stage 2 ran clean under seed 41 only, stage 2 PLAN line 113), so both arms have three passes; t_d = K seed 41 reuses the stage 2 / stage 1 records.
3. **Clean LIBERO at t_d = 5 and t_d = 8**, seeds 41, 42, 43, same three checkpoints (descriptive).
4. **Wave 2 (descriptive):** `dinov3+c-radiov4` at t_d = 1 on LIBERO-Plus (3 passes) and clean (3 passes), plus its clean t_d = K seeds 42 and 43.

Not run: LIBERO-Plus at intermediate t_d (about 110 L4 pod-hours per checkpoint per value; it can follow by amendment if clean shows a shape worth it).

### Part B: future prediction quality (training clips, open loop)

**Data.** Only training windows exist: every stage 2 and first-frame model was trained on all four suites and all 1,712 episodes (mask PLAN line 42, verified there), so there are no held-out demonstrations, and LIBERO-Plus scenes have no demonstrations at all. Part B therefore uses the imagined-future test's 600 training clips, drawn by its rule (imagined-future plan line 24) and built by its input code (line 26), so every checkpoint gets the same clips. This is a limit (see "Limits"), not a choice made for cost.

**Checkpoints.** Joint mask: `none`, `dinov3`, `c-radiov4`, `dinov3+c-radiov4` (rerun in the same Job so both masks are measured by one script on one card; the stored values of stage 2 LOG line 1166 are the check, done check (viii)). First-frame mask: `none`, `dinov3`, `c-radiov4` (`/mnt/runs/runs/afm-<cfg>-s0/model.pt`, pair PLAN line 40, verified there) and `dinov3+c-radiov4` (`/mnt/runs/runs/afm-dinov3-c-radiov4-s0/model.pt`, the brief line 27, recalled).

**Measurement.** Arm I of the imagined-future test (unmodified `infer_actions`, each checkpoint with its own stored mask), noise seeds A = 0 and B = 1 as defined there (plan line 30), bf16 autocast, one batch size, clip order fixed. After the 10 steps, the imagined latent steps 1 and 2 are compared with the true cached ones over the valid future steps:
- **e_VAE(c)** = mean squared error over the 48 VAE channels, all positions, valid future steps, both noise seeds, all clips.
- **e_enc(c, s)** = the same over the channels of encoder source s, reported over the mean square of the true values of those channels (as stage 2 LOG line 1166 does).
- Metric choice: mean squared error in the model's own latent space is the quantity the video loss trains (`training_loss` lines 441 to 444, per source group), and VAE channels are comparable across checkpoints because all use the same VAE latents, which are not z-scored (only encoder sources are: `src/rollout.py` lines 318 to 321, verified); encoder channels are z-scored per configuration and only `none` lacks them, so they have no `none` comparator and are descriptive.

### Statistic (defined before any result)

**Part A.** For joint-mask checkpoint c, benchmark b (clean or LIBERO-Plus), t_d and evaluation seed k: **P_k(c, t_d)** = the success rate of that pass in percentage points (B_k for clean, Y_k for LIBERO-Plus, as the mask PLAN lines 59 and 164); **P(c, t_d)** = the mean over k = 41, 42, 43. Per encoder e (`dinov3`, `c-radiov4`), from unrounded rates:
- **Old gap G(e) = P(none, K) - P(e, K).** LIBERO-Plus: 9.090 for `dinov3` and 6.225 for `c-radiov4` (mask PLAN line 164, verified there). Clean: from the three t_d = K passes (seed 41 existing, seeds 42 and 43 required new cells). The values are not known when this is written; the seed 41 gaps alone are 6.85 and 15.90. A seed-41-only form of the clean rule was considered and not chosen (Sign-off), so it is not defined.
- **Gap at t_d = 1: D1(e) = P(none, 1) - P(e, 1).**
- **Encoder-side change: R1(e) = P(e, 1) - P(e, K).** **Baseline change: N1 = P(none, 1) - P(none, K).**
- Per pass: **d_k(e) = P_k(none, 1) - P_k(e, 1).**

**Part B.** For mask m (joint J or first-frame F) and encoder configuration e: **rho_m(e) = e_VAE(e, m) / e_VAE(none, m)**, also **rho_m^A** and **rho_m^B** from noise seed A or B alone, and a 95% percentile interval from 1,000 bootstrap draws (seed 0) that resample the 40 tasks with replacement and take all clips of a drawn task, numerator and denominator from the same draw (the imagined-future plan's bootstrap, line 43). **Excess x_m(e) = rho_m(e) - 1.**

## Predictions (written before any run; they carry no consequence)

Part A (speculative): the encoder models "stay" at t_d = 1, because arm N of the imagined-future test, the open-loop form of t_d = 1, kept their extra action error (Q_N 1.78 and 2.07). Part B (speculative): the first-frame encoder models also predict the VAE future worse than `none` (crowding), but by less than the joint ones, because in joint training the action loss also reaches the video expert through the future tokens. Neither guess is confident.

## Reading rule (fixed before any run; per encoder e, from point estimates)

**Part A, per benchmark and encoder.** This is the mask PLAN's rule, with "at t_d = 1" in place of "under the new mask". Every edge is one-sided. The zones are checked in this order, and the first that applies is the zone:
1. **"no gap to read"** if G(e) < 4.0 (half the gap would be below the 2.0 edge). Added here; the mask PLAN's old gaps were all above 4. A benchmark with this zone gets no "passes disagree" label.
2. **"stays"** if D1(e) >= G(e) / 2.
3. **"closes at t_d = 1"** if D1(e) <= 2.0 and R1(e) >= G(e) / 2.
4. **"closes by the baseline falling"** if D1(e) <= 2.0 and R1(e) < G(e) / 2.
5. **"partly closes"** otherwise.

A negative D1(e) counts as D1(e) <= 2.0. At G(e) = 4.0 and D1(e) = 2.0 the order gives "stays".
- **"passes disagree"**, a label on one benchmark's zone, computed separately for each benchmark. Each d_k(e) gets a band, checked in the same order: "high" if d_k(e) >= G(e) / 2; else "low" if d_k(e) <= 2.0; else "middle". The label applies when the three passes do not all share one band (mask PLAN line 165).
- Label, no change of zone: **"widens"** if D1(e) >= G(e) + 2.0 (the encoder model loses more than `none` when the future is held at noise).
- **Validity gate:** if P(none, 1) on clean LIBERO is below 90.0 (stage 1's pass bar, as mask PLAN line 77), the zones are reported marked "baseline changed by t_d = 1" and no case is claimed. In that event the baseline label below is the reported outcome: a fall of `none` at t_d = 1 is itself a result about Zhou's Finding 2 at 8 layers.
- **Baseline label (no case):** on each benchmark, N1 is "lower at t_d = 1" if N1 <= -2.0, "higher at t_d = 1" if N1 >= 2.0, and "about the same" otherwise. It gets "passes disagree" if the three paired per-pass differences P_k(none, 1) - P_k(none, K) fall in different ones of those three bands. It says whether Zhou's Finding 2 pattern (the first pass carries almost all of the benefit) holds for our `none` at 8 layers.
- Intermediate t_d (5, 8) and wave 2 are reported without zones.
- A checkpoint "not available" (coverage) makes every zone that needs it "not available"; no case is claimed and the lead takes it to the user.

**Part B, per mask m and encoder e.** All edges are one-sided, and the steps below are applied in order.
- **One noise seed's zone** (s = A or B; thresholds only, no interval): "worse" if rho_m^s(e) >= 1.10; "about the same" if rho_m^s(e) <= 1.05; "unclear" otherwise.
- **Pooled zone:** "worse" if rho_m(e) >= 1.10 and the lower end of the bootstrap interval is above 1.0; "about the same" if rho_m(e) <= 1.05; "unclear" otherwise.
- **Final zone:** the pooled zone if both seed zones equal it, otherwise "unclear". Seed disagreement overrides "worse" and "about the same" alike. For example, rho 1.04 with rho^A 1.07 is "unclear".
- **First-frame against joint**, only for an encoder whose joint final zone is "worse". Checked in this order:
  1. "excess goes away" if the first-frame final zone is "about the same";
  2. "excess carries over" if x_F(e) >= x_J(e) / 2 and both rho_F^A(e) - 1 and rho_F^B(e) - 1 are >= x_J(e) / 2;
  3. "partly" otherwise.

  The order settles the overlap at rho_F = 1.05 when x_J = 0.10. Requiring both seeds keeps a single noisy pooled value from counting as carrying over.

## What each outcome leads to (written before any run; exactly one case per part, checked in order)

**Part A.** No case is claimed unless the validity gate passes and nothing is "not available". LIBERO-Plus is the primary benchmark: it is the priority, and the deficit was largest there under perturbation. Clean must not contradict it. Exactly one case applies to every outcome. A1 and A2 cannot both hold, because they require different LIBERO-Plus zones.

- **A1, the cleaned-up future carries the harm.** Both of these hold for both encoders:
  - On LIBERO-Plus: zone "closes at t_d = 1", without "passes disagree".
  - On clean: zone "closes at t_d = 1", "closes by the baseline falling", "partly closes" or "no gap to read". Not "stays". A clean "passes disagree" is allowed.

  **What it shows:** the joint-mask encoder deficit is carried by the future that the video part cleans up at inference. With a pure-noise future, the encoder models act like `none` or better.

  **Which causes:** it speaks **for** "poor future representations": what the encoder models imagine is what hurts. It speaks **against** "the action part not using them": the action part uses them, to its cost.

  **What it cannot show:** why the imagined future is poor (Part B speaks to that), or whether a deeper model imagines better (cause "too few layers").

  **Leads to:** Zhou's one pass over a noise future (Sec. 5.1) becomes a candidate for the modification step, as its own design.
- **A2, the harm is there without a cleaned-up future.** Both of these hold for both encoders:
  - On LIBERO-Plus: zone "stays", without "passes disagree".
  - On clean: zone "stays", "partly closes" or "no gap to read". Neither "closes at t_d = 1" nor "closes by the baseline falling". A clean "passes disagree" is allowed.

  **What it shows:** with a pure-noise future the encoder models still act below `none`. So the deficit does not reach acting at inference through the content that the video part cleans up. With the mask result (the deficit closes when the model is trained without the action part reading the future), it goes with joint training.

  **What it cannot separate:** two routes, and neither is crowding by the extra channels alone:
  - the action part learned to lean on the future positions;
  - joint training changed the features the action part reads from the current frame (the action loss reaches the video expert's weights through its attention to the future tokens; the route named in B2).

  **Which causes:** it speaks **against** "poor future representations" as the route to acting at inference. On "the action part not using them" it says little. It does not show non-use: the imagined-future test showed the action part uses a true future strongly (error with the true future about 0.003 for every model against 0.0097 to 0.0175 with its own, stage 2 LOG line 1160; G 0.8971 and 0.9368, lines 1162 and 1163). It says nothing on depth.

  **Leads to:** the modification step looks at training-side changes (the first-frame mask is one; others need their own design).
- **A3, none of the above.** Any outcome that passes the gate and the availability condition and is neither A1 nor A2. Examples: an encoder at "closes by the baseline falling", "partly closes" or "no gap to read" on LIBERO-Plus; any "passes disagree" on LIBERO-Plus; encoders in different LIBERO-Plus zones; a clean zone that A1 or A2 excludes. Reported per encoder and benchmark with its zone and labels; the user decides.

**Part B.** No case is claimed unless the six reading checkpoints (`none`, `dinov3` and `c-radiov4` under both masks) have their measurement. The pair checkpoints are descriptive, and their absence blocks nothing. Exactly one case applies.

- **B1. Both encoders have joint final zone "worse" and "excess carries over".** The encoder models imagine the picture worse whatever the action part may read: the worse future goes with the encoder channels (crowding, in its video-prediction form). Speaks **for** "poor future representations" existing in the encoder models. Since the first-frame encoder models act at or above `none` (mask LOG lines 317 and 318, mask README line 5), a worse imagined picture does not by itself harm acting; it can matter only through the action part's reading of the future, which Part A tests.
- **B2. Both encoders have joint final zone "worse" and "excess goes away".** The worse imagined picture goes with joint training, not with the encoder channels alone: **against** crowding as a fixed cost of the extra channels; a possible route (speculative) is the action loss reaching the video expert through the future tokens in joint training.
- **B3, none of the above.** Includes a joint-mask result that does not reproduce stage 2 LOG line 1166's "worse" pattern. Reported as it is; the user decides.

**Together (a reading, not a further rule):** A1 with B1 makes "the encoder models imagine a worse future and the action part reads it" the lead; A2 with B1 makes "the encoder models do imagine worse, but the harm reaches acting through how the action part was trained, not through what it reads" the lead; other pairs are reported as they are. In every case: one training seed per configuration, so a lead and not a finding; no claim that one configuration beats another; every earlier result and rule stands unchanged; nothing goes into README key findings without the user's sign-off; "too few layers" stays untested until the 16-layer step.

## Also reported, descriptive only (no bar, no decision made from them)

- P_k(c, t_d) for every cell, with per-suite (clean) or per-category (LIBERO-Plus) rates and coverage; the spread of the three passes.
- The curve P(c, t_d) over t_d = 1, 5, 8, 10 on clean for each checkpoint, with the held sigma beside each t_d; D(e, t_d) along it.
- Wave 2: the pair's P at t_d = 1 and K, beside its first-frame twin's results when they exist.
- Joint t_d = 1 beside the first-frame models (different training runs, so a description only): is a joint model reading a noise future below a model trained never to read it? This is Zhou's own comparison in Fig. 2 (each t_denoise against the latent paradigm), here at 8 layers and with encoder channels.
- Part B: e_enc per source and mask; the pairs; rho by window position (0, a third, two thirds) and by suite.
- Optional, only if the implementation adds it at no risk to the checks: the error of the model's clean-future estimate at each of the 10 steps (from the velocity prediction), per source group, which shows how fast each model's imagined future approaches the truth; it links Part B to Part A's t_d.

## Seeds

No training. Training seed 0 checkpoints only, the same ones the earlier results come from. Evaluation seeds 41, 42, 43 on both benchmarks. **Standards override:** `../_standards/07` asks for at least three seeds for any reported comparison. Each earlier one-seed override in `STANDARDS.md` ends "The override covers nothing else". This experiment's one-seed comparisons are covered by its own row in `STANDARDS.md` "Overrides of general standards", the row for this experiment added by PR #190 on the user's yes (2026-12-07). The row is in force from that PR's merge; no Job of this experiment is submitted before then.

## Limits (stated before any run)

- **One training seed** for every checkpoint; one `none` run per mask carries every comparison (direction `LOG.md` line 2422 makes the same point).
- **Not Zhou's model**, and t_d at 8 layers with encoder channels says nothing about 30 layers; no number is compared with Zhou's.
- **The held feature equals Zhou's only if the video side does not read the action side** in any path; done check (iii) pins it before any Job.
- **Part A cannot tell content from position at t_d = 1 in one respect:** the action part still attends to the future positions, now filled with noise. "stays" says the cleaned-up content is not the route; it does not say whether the future positions hurt by being read at all (the first-frame models speak to that, but they are different training runs).
- **The clean t_d = K gaps are new**: three-pass clean gaps of the joint models are not known when this is written, so the clean edges are fixed only as a rule (half of G(e)), not as numbers.
- **The edges are our own and uncalibrated** (2.0, half the gap, 4.0; Part B 1.05 and 1.10). LIBERO-Plus passes of the joint `dinov3` spread widely (49.970 / 34.536 / 40.718, stage 2 LOG line 993), so its zone can flip with the passes; "passes disagree" guards it.
- **Part B is open loop on training clips only.** No held-out demonstrations exist and LIBERO-Plus has none; prediction quality in unfamiliar or perturbed states, where the LIBERO-Plus deficit lives, is not measured. A rollout has its own future frames, but they follow the 10 executed actions of a 32-step plan and would need new recording and encoding code; not proposed.
- **Part B measures the final imagined future**, while the action part reads it at sigma 0.357 or noisier (stage 2 LOG line 1135); the optional per-step item speaks to that, descriptively.
- **Latent-space error, not pixels:** the VAE channels are not decoded; a small latent error may or may not matter for a picture.
- **Designed with every outcome known** (see "Test-set use").

## Test-set use

Every Part A rollout is a test-set outcome (clean LIBERO and LIBERO-Plus): each pass is logged at submit in this folder's `LOG.md` with date, checkpoint, t_d and evaluation seed, before any outcome is read. Outcomes of a benchmark are read only when all its required cells are complete, and go to the lead for a recount before any zone is named. No hyperparameter, checkpoint, t_d, threshold or edge is chosen from them; in particular no t_d is picked from these outcomes for any later method claim (a modification built on t_d = 1 is tested in its own design on its own evaluations, and says it was chosen with these outcomes known). **Named exceptions:** this design was written with every stage 2, imagined-future, mask and first-frame outcome known, and with the first-frame pair's clean seed 41 pass known (relayed); the Part A edges are carried over unchanged from the mask PLAN, not tuned, but the choice of benchmark priority, of t_d = 5 and 8, and of Part B's edges was made knowing those results (Part B's joint-mask ratios of 1.15 to 1.21 among them). The new clean t_d = K passes (seeds 42 and 43) are new test-set uses of stage 2 checkpoints. Part B uses training clips only: no test-set use.

## Compute

- **Where.** Nautilus only, L4 cards for every Job (stage 2 PLAN line 115), free. The gate in `STANDARDS.md` line 50: no more than 16 GPUs at once and no sweep of more than 20 Jobs, counting the first-frame pair's running Jobs (16 of 16 GPUs held or pending when this is written; the brief line 27, recalled), so this experiment starts after them or shares the gate. **Every Job needs the user's go typed in the experiment window**, one go per Job. Each pod's queue wait and run time goes in `compute/nautilus-job-times.csv`. No paid compute.
- **Measured rates used (verified there):** clean LIBERO about 4.4 L4 GPU-hours per pass for `none`, 5.5 for `dinov3`, 6.2 for `c-radiov4` (mask PLAN line 125); LIBERO-Plus 109.21 L4 pod-hours for the three passes of `none` (mask PLAN line 171, stage 2 PLAN line 494), with the encoder checkpoints somewhat slower, about 124.5 and 125.8 from their smokes scaled (stage 2 PLAN line 496, speculative there). A pass at t_d = 1 costs about what a t_d = K pass costs, because the joint forward pass still runs at every step (speculative); a lower success rate lengthens a pass (stage 2 PLAN line 511).
- **Per cell (speculative arithmetic from those rates):**
  1. LIBERO-Plus t_d = 1, three checkpoints, three passes: 109.21 + 124.5 + 125.8 = about 360 L4 pod-hours; three Indexed Jobs of 16 shards.
  2. Clean t_d = 1 (3 passes) and t_d = K (2 passes), three checkpoints: 5 x (4.4 + 5.5 + 6.2) = about 81 L4 GPU-hours.
  3. Clean t_d = 5 and 8 (3 passes each), three checkpoints: 6 x 16.1 = about 97 L4 GPU-hours.
  4. Part B: one L4 Job, eight checkpoints, arm I only: under about 3.54 x 8 / 6 = 4.7 h (the imagined-future full run took 3.54 h for six checkpoints with three arms and the rollout-noise item, stage 2 LOG line 1157).
  5. Wave 2 (pair): LIBERO-Plus at least about 126 pod-hours, clean 5 passes at least about 31 (pair rates not measured here; taken as at least `c-radiov4`'s).
  - Wave 1 (items 1 to 4): about 540 L4 GPU-hours; with wave 2 about 700. At 16 cards at once that is at least about 34 h of wall time for wave 1 (540 / 16), and in practice days: stage 2 clean shard pods waited 0.70 to 24.84 h for an L4 (stage 2 PLAN line 498).
- **Order:** Part B and LIBERO-Plus t_d = 1 first (priority), then clean items 2, then 3, then wave 2.
- **Jobs:** one Indexed Job per (checkpoint, t_d, benchmark): wave 1 has 3 LIBERO-Plus Jobs, 12 clean Jobs (3 checkpoints x t_d 1, 5, 8, K) and 1 Part B Job, 16 in all; wave 2 adds 3. Packing is the experiment session's; above 20 Jobs is a stop-and-ask.
- **Out of scope:** 16-layer runs, more training seeds, any change to training.

## Hand-off

The experiment session implements Part A as an inference switch (a `t_d` argument whose default K leaves every path unchanged) and Part B by extending the imagined-future test script in its folder or a copy in this one, by reviewed PR, and runs nothing except on the user's own go in its window. **Done checks for the implementation PR, all before any Job:**
- **(i) t_d = K equals today's inference:** `infer_actions` with t_d = K against the code before the switch, on the same inputs and starting noise, eager and through the CUDA-graph path, fp32 and bf16 autocast; largest absolute difference reported, expected 0. This is what lets the existing t_d = K results be reused.
- **(ii) t_d < K does what it says:** at every step k > t_d the video latents and the video timestep passed equal those of step t_d (asserted); at t_d = 1 the action output equals the imagined-future script's arm N on the same inputs and noise (expected 0).
- **(iii) Holding the inputs holds the features (pin in code):** with the joint mask, changing only the action latents or only the action timestep leaves the video expert's output and every layer's video keys and values unchanged (largest absolute difference reported, expected 0). If it is not 0, the video side reads the action side somewhere, holding the inputs is not Zhou's held feature, and that is a stop-and-ask to the planning lead before any Job (one option: cache the video keys and values of step t_d and replay them; it changes the implementation, not the question).
- **(iv) First-frame checkpoints:** the switch refuses t_d < K for a checkpoint whose stored mask is `first_frame` (it would be a no-op, mask LOG line 23).
- **(v) Records:** t_d is written into every rollout record and the run config; records go to new folders, never into stage 2's; the analysis refuses to mix t_d values in one rate.
- **(vi)** A short rollout smoke at t_d = 1 on one L4 (GPU use and episode time logged), and the source commits of the stage 2 evaluations and of this one with the diff of the inference path between them.
- **(vii)** Part B: each checkpoint loads with its stored mask (asserted), the clip list is identical across checkpoints, and arm I equals `infer_actions` (expected 0), as in the imagined-future done checks.
- **(viii)** Part B: the rerun joint-mask imagination errors against the stored ones (stage 2 LOG line 1166); any difference is reported, and a relative difference above 1% on any ratio is a stop-and-ask (far below the Part B edges).

The PR pins: the checkpoint paths with sha256, the source commit, the image, the card model, batch size, the record folders, and every implementation reading this PLAN does not spell out, for the planning lead to confirm. This folder's `LOG.md` gets the step-by-step record; the planning lead writes the direction `LOG.md` entry.

## Sign-off

The user asked for this plan in the planning window on 2026-12-07 ("yes write the plan", relayed by the lead). The design decisions in the brief to this worker are the planning lead's under that instruction:
- Part A after Zhou Sec. 4.3, with t_d = 1 and K required;
- the three required checkpoints;
- full passes only, with LIBERO-Plus at t_d = 1 as the priority;
- first-frame checkpoints not swept;
- Part B on joint and first-frame checkpoints;
- Nautilus L4 only, and the scope limits.

**Confirmed by the planning lead on 2026-12-07** (relayed to this worker with the review of PR #189). The ten points this worker had left open:
1. t_d = 5 and 8 on clean, three passes each: yes (the user, 2026-12-07, "yes to each").
2. New clean t_d = K passes 42 and 43: confirmed, three passes against three. The seed-41-only alternative is not chosen and so is not defined.
3. The pair `dinov3+c-radiov4` as a descriptive second wave: yes (the user, same message). `siglip2` and `dinov3+siglip2` are not run.
4. LIBERO-Plus as the primary benchmark for the Part A cases, the zone "no gap to read" and the label "widens": confirmed.
5. Part B's edges (1.10, 1.05, half the joint excess), with the per-seed and final-zone rule in "Reading rule": confirmed. They were chosen with the joint ratios of 1.15 to 1.21 known.
6. Part B reruns the joint-mask checkpoints in its own Job (about 2 h more, speculative arithmetic from stage 2 LOG line 1157), with done check (viii): confirmed.
7. The validity gate (clean P(none, 1) >= 90.0), carried over from the mask PLAN: confirmed.
8. The one-seed override row: PR #190 (the user's yes, same message), in force from its merge ("Seeds").
9. The implementation readings to pin: confirmed as written. They are whether the video stream depends on the action side anywhere besides the mask (done check (iii)), and that Zhou's Φ_θ in Eq. 4 is written as a function of the video tokens only. The text read does not say whether Zhou's own video tokens attend to action tokens.
10. Order and gate: confirmed. Part B and LIBERO-Plus t_d = 1 go first, and the experiment waits for or shares the 16 GPUs the first-frame pair holds now.

The user may change any of these before a Job.

## Points for the lead to confirm

None open: all ten were confirmed on 2026-12-07 (see "Sign-off").

## Amendments

### 2026-12-08, planning lead's clarification (written into PR #193 by vis-experiment at the lead's request; no design or rule change)
- **"Done checks for the implementation PR, all before any Job" (Hand-off)** cannot be met literally: (vi) is itself an L4 smoke and (viii) needs the real checkpoints. It means before any EVALUATION Job. The Mac checks come before any Job. Then the smoke Job (the GPU halves of (i) and (iii), and (vi)) and the Part B Job ((vii), (viii)) are the first Jobs, each on the user's go. No Part A evaluation Job is asked for until the smoke's output has been read by the experiment session and sent to the planning lead.
- **Held path through the CUDA graph (review of PR #193):** no pass bar is fixed in advance. `gpu_checks.py` prints, for the same checkpoint and inputs in the same run, the graph-against-eager difference at t_d = 10 beside the ones at t_d 1, 5 and 8; non-finite fails. The numbers go to the planning lead with the smoke report. A held-path difference more than about ten times the t_d = 10 one is a stop-and-ask to the lead before any evaluation Job (the "ten times" is the lead's choice, no source; it gates a question, not a result).
- **Implementation readings 1 to 14** (this folder's LOG.md, 2026-12-08) were confirmed by the planning lead on 2026-12-08, readings 1 to 13 as written and 14 by the rule above. The lead relies on `jobs/render.py` passing `--t-d` for every cell of this experiment, t_d = 10 included, into `rollouts/fcd/<cfgk>-s0/td<T>/`, so every new record carries t_d and none lands in an older folder (verified in `render.py`: the lp and clean derivations both insert `--t-d $TD` and set `ROLL=$R/rollouts/fcd/$CFGK-s$SEED/td$TD`).
- **Still owed in the README write-up:** the descriptive item "joint t_d = 1 beside the first-frame models" ("Also reported"), from the mask experiment's logged values; `analysis/part_a_reading.py` does not read them.
