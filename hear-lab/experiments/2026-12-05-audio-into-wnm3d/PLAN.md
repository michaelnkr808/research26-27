# Plan: Step 3, audio into WNM-3D (part 2 of decision 004): does the adapted model use the sound when the target is out of sight?

**Status:** confirmed 2026-12-05 on the planning lead's reading of the owner's "yes to all 8" (amendment of that date); next stop B. Nothing run.

Written and committed before anything is built, rendered, rented or run. Once the experiment starts this design is not edited: changes go below as dated amendments that say whether any result had been seen.

**Source of the task:** decision record `004` (part 2 of its ladder) and `../../PLAN.md` Next item 1; the planning lead's direction to the experiment specialist, 2026-12-05 (the question, the encoder, the stops before training, the outcomes, the cost rules, the rental lessons), its two additions of the same day on cost (a Cost section; then "use the money on vast" first, the owner's words relayed by the planning lead), and its pointer to the literature specialist's per-step audio note (PR #159). Drafted by a worker of the experiment specialist. Nothing built, rendered, rented or run. Base: main at a6d60c9.

**Labels:** `verified` = read in the named file on 2026-12-05; `recalled` = from memory, not checked; `speculative` = this plan's reading, proposal or arithmetic on unmeasured inputs. Every number cites the file it comes from. Every choice marked **PROPOSED** is the owner's to make; each says what comes from a paper (file and section) and what is ours, and gives a recommendation. Hear-lab's own naming: this is the navigation plan's **Step 3**; part 1 of decision `004` is "the encoder check".

## 1. Question

With one sounding target, does WNM-3D, adapted by the published recipe (LoRA on the backbone plus new audio modules), **use the sound when the target is out of sight**?

One question only. "Uses" is read inside one trained model, by changing only its audio at inference time (section 7). It is not "audio beats no audio" (that needs a no-audio model trained the same way, open decision O3) and not "spatial beats one-channel" (Step 4, decision `001`). The smallest training run that can answer it is what is planned.

Frame: decision `001` (the out-of-sight case is the case the direction is about), decision `002` (WNM-3D, simulated navigation), decision `003` (route A: WNM-3D's own simulator with the RLR sound engine and the MIT KEMAR head), decision `004` part 2, `../../PLAN.md` Next item 1.

## 2. What this leans on (all `verified` in the files named)

- **Step 1** (`../2026-11-21-rung1-wnm3d-baseline/README.md`, `LOG.md` 2026-11-23): the released WNM-3D stage 3 checkpoint, run as released in GN-Bench test_unseen on one H100, reproduces the paper (SR 55.0 on 1,000 episodes against the paper's 53.5). Target not visible at start: SR 52.2 (n 780); visible: 65.0 (n 220). Episodes repeat identically across runs (30 of 30), so with the inference seed fixed (1140) a change in an episode's outcome comes from a changed input. Mean 57.5 s per episode on the H100 (2.3704 USD/h).
- **Step 2** (`../2026-11-26-step2-audio-check/README.md`, `LOG.md` 2026-11-29 and its addendum): a ringing telephone at the target object's box centre, rendered with RLR and KEMAR along 12 train_seen reference paths, gives the correct left/right timing cue in 223 of 229 counted line-of-sight steps (PASS). Behind obstacles the cue agrees with the true side in 383 of 1,169 steps (0.328); most of the rest give no cue (596), and 157 of the 190 wrong-side steps are in the 6 episodes whose source point lies inside another object's box. In 7 of 12 episodes the target is never in acoustic line of sight. Simulate time 0.063 s per step; about 10.1 s of audio work per episode on one worker.
- **Route A check 3** (decision `003`, Context): in 39 of 939 scenes a mirrored frame fits the object boxes better (233 test_unseen episodes, 41 train_seen); the GN-Matrix goal point lies a median 1.26 m from the target's box in test_unseen, more than 3.6 m in a quarter of episodes. GN-Bench counts success within 3.0 m of the goal point (`../2026-11-21-rung1-wnm3d-baseline/PLAN.md`, Settings).
- **Route A check 2** (`../2026-11-20-route-a-checks/LOG.md` 2026-11-21; `../../LOG.md` 2026-11-21, both entries): the released full fine-tune does not fit on one H200 at any batch size from 12 to 1; with the optimizer state offloaded to CPU, batch 12 runs at a median 34.57 s per step; "Trainable parameters in diffusion model: 5,606,692,832".
- **The encoder check** (`../2026-12-03-encoder-check/README.md`, "Results" and "Post hoc checks"; `PLAN.md` sections 1 to 6): MiDashengLM-Spatial's spatial branch output, tap **T1**, passes the gate, one source (R1) and two sources (R2, R3) on both test sets. Its limits are stated in section 4 below.
- **The published recipe** (`../../literature/survey/2026-11-21-new-input-training-recipes.md`): LoRA on the backbone plus new audio modules is the nearest published recipe on WNM-3D's backbone (TalkVerse, Wan2.2-5B: LoRA rank 128 plus fully trained, zero-initialised audio cross-attention on sparse blocks, Q1 table); the one numeric ablation found (OmniAvatar, Wan2.1-14B, Table 3) has a frozen backbone clearly weaker at following audio than LoRA plus new modules (lip-sync score 4.26 against 7.13). WNM-3D itself adds its geometry encoder through a trainable adapter with the backbone trained too (same file, "What WNM-3D itself does"). Not found: a frozen-against-LoRA ablation on Wan2.2-5B, spatial or multichannel audio into any Wan model, an audio adapter on Wan within a budget near ours.
- **WNM-3D's input per query** (`../../literature/survey/2026-11-16-navigation-world-models.md`, WNM-3D entry; `../../literature/survey/2026-11-18-novelty-and-simulator-gap.md`, part 2): K = 33 history frames at 160 x 320, sampled by the inference server uniformly over the whole history by default; it predicts B = 4 blocks of 8 actions and returns the first block, (8, 3) [dx, dy, dyaw]; the released training metadata gives about 3.33 frames per second. The server has no audio path.
- **What published navigation agents get per step** (`../../literature/survey/2026-11-24-goal-sound-in-prior-work.md`, summary table): about 1 s of two-ear audio per step in the SoundSpaces line (SoundSpaces 1.0, SAVi, AV-WaN, NaVLA2's simulator path), 0.25 s per step zero-padded to 1 s in SoundSpaces 2.0's code, 0.15 s per frame in Audio-Visual World Models, one 10 s window in the language-model papers. The literature specialist's note on exactly this (`../../literature/survey/2026-12-05-audio-input-per-step-in-navigation-agents.md`, PR #159, reviewed, not merged when this was written; its labels): the SoundSpaces-style agents (AV-Nav, SAVi, AV-WaN, SAAVN) take a fresh 1 s two-ear clip at every step as a small spectrogram, through a small convolutional network trained from scratch, and keep past audio only through the policy's state or a memory of past encoded observations (SAVi keeps 150); other windows are 0.25 s (SAVN-CE), 0.15 s (the audio-visual world model) and 0.512 s (ADAPT); NaVLA2 feeds Spatial-AST the current step's audio only, window length not found; ADAPT keeps no past audio; **no navigation paper reports targets out of sight separately.** No paper found gives a navigation agent a frozen encoder's 10 s chunk per step, so the bridge in section 4 is ours.

## 3. Design overview (what would run, in order, each paid item on its own yes)

1. Free, on the Mac: stop B (section 6), the code (by pull request with a fresh review), and the reading of the WNM-3D trainer and converter that S3-2, S3-3 and S3-7 need.
2. Small rentals, each with its own quote and the owner's yes: stop A (timed training step), stop C (render diagnostic), stop D (per-step encoder check, which fixes S3-6's gain from its own renders), stop E (a small end-to-end closed-loop run with audio). C and D may share one machine, and A and E another, if both of a pair are approved.
3. A **build rental** (own yes): render the training pool's videos and audio, extract T1 features, convert to WNM-3D's LeRobot format with an audio feature column.
4. The **training run** (own yes, its length fixed before it starts from stop A's measured step time and the owner's money cap, open decision O1).
5. The **open-loop gate** (section 7, M0; on the training machine before it is destroyed).
6. The **closed-loop evaluation** (own yes): the development set of S3-12 under the inference conditions of S3-13. The test set is not touched in Step 3 (O7).

## 4. The audio encoder and what the model is given per step

**Encoder (the planning lead's direction):** MiDashengLM-Spatial, `mispeech/midashenglm-spatial` at `bc0ee48469f2e46925abfc8d4e1abb0534fabda4`, the spatial branch's output **T1** (hook on `spatial_audio_encoder.norm`, `../2026-12-03-encoder-check/src/features.py` `e1_forward_taps`, lines 312 to 346), **frozen**, loaded encoder-only as in the encoder check (`load_e1_weights`). T1 is (B, T, 768) at 25 frames per second; audio over 10.08 s is encoded in separate 10.08 s chunks with no attention across chunks (`../2026-12-03-encoder-check/PLAN.md`, "E1").

**Limits part 1 leaves** (`../2026-12-03-encoder-check/README.md`, "Results", `verified` there):
- T1's pass is **left/right of still sources, on features mean-pooled over a whole clip**, with the listener in place: R1 set A left/right 0.965, R2 set B 0.963, set A 0.919.
- **Front/back is weak:** R1 set A front/back 0.725, 36-class accuracy 0.241, median angular error 14.6 degrees (no bar).
- **The moving scenes (R4) and the per-frame read-out were not readable** (descriptive, E-S10): T1 per-frame left/right 0.858 on the (a) control, 0.717 and 0.638 on the (b) crossing scenes; the level-and-phase reference falls about as far, so the drop is not read as the encoder's alone.
- T1 sees each ear's log-mel level only, no inter-ear phase (`../2026-12-03-encoder-check/PLAN.md`, "E1"), and our renders' level cue is small: median |ILD| 2.30 dB over 1,690 lateral R1 files, right sign in 1,510; the high-band time difference is exactly 0 in 1,074 (`README.md` item 7).
- T1 was shown with the five encoder-check classes (speech, vacuum cleaner, washing machine, alarm clock, dog), not with the telephone ring of S3-8, and under the per-file level rule (-20 dBFS RMS), not the fixed gain of S3-6.
- A navigating listener moves and turns inside any window. **So any per-step use of T1 is a new condition**, not covered by part 1; stop D checks it before training.

**The gap to bridge.** Part 1 passed T1 on 10 s (and 30 s) clips of still sources, mean-pooled over the clip, with the listener in place; the encoder takes 10.08 s chunks; published navigation agents get about 1 s of fresh audio every step (PR #159). S3-4 and S3-5 together say which window, how often it is refreshed, and whether it is per-frame or pooled. **No paper does this; all of it is ours,** except where a line cites one.

**S3-4, window and refresh per query (PROPOSED).** Refresh: **once per policy query**, that is once per returned block of 8 actions (WNM-3D returns one block per query, section 2), not once per action; between queries the agent carries out its block without new audio, as it does without new video. Window: each time the policy is queried, the encoder gets **the most recent 10.08 s of two-ear audio at the agent's ears** (one E1 chunk exactly, so no padding and no chunk boundary). At the start of an episode the 10.08 s before step 0 are rendered with the listener at the start pose (Step 2's rule that the sound has played before the episode starts, `../2026-11-26-step2-audio-check/PLAN.md` section 4). Alternatives: (W1) the same window pooled to one vector; (W3) the last 1 s, as the SoundSpaces line (goal-sound note; PR #159), padded by the release to its chunk length, mostly padding and untested; (W4) all 252 frames as tokens. **Recommendation: this window with S3-5's binning.** From papers: the 1 s fresh window of the SoundSpaces line and the 10 s window of the language-model papers (goal-sound note; PR #159); the 10.08 s chunk is the encoder's own (code). Ours: one full chunk per query, refresh per block, the pre-roll. Past audio beyond 10.08 s is not given (NaVLA2 and ADAPT give none, PR #159; the SoundSpaces agents' longer memory is not copied); WNM-3D's own 33-frame video history covers the whole episode.

**S3-5, features per query (PROPOSED).** T1 per frame over the window (10.08 s x 25 = 252 frames) is mean-pooled into **10 bins of 25 frames (1 s each), the oldest 2 frames dropped**: 10 audio tokens of 768 per query, newest last. Why: the newest bin is about the 1 s of fresh audio published navigation agents get each step (PR #159), the older bins carry the change as the agent turns and moves (a short audio memory, in the place of SAVi's memory of encoded observations), and each bin is a time-mean of T1 frames (the pooled form part 1 validated) over 1 s instead of 10 s. The encoder still sees the full 10.08 s chunk it was built for; only the pooling after it is shorter. That a 1 s pool of T1 inside a 10.08 s chunk carries the side for a moving listener is untested: stop D tests it. Alternatives: W1 (one pooled vector: closest to part 1's condition, but blends every heading of the last 10 s into one direction) or W4 (252 tokens: the per-frame form that part 1 found weakest). **Recommendation: 10 one-second bins.** Ours (no paper bins T1).

**S3-6, level (PROPOSED).** One **fixed gain for every window** (both ears, the whole run), set once **at stop D, from stop D's own windows** (the first renders of this experiment that exist; the training renders come later), so that the 99th percentile of the windows' two-ear RMS is at -20 dBFS (the encoder check's target level, `PLAN.md` E-S5; a high percentile rather than the single loudest window, which one window next to the source would set), then **frozen** in `config.yaml` for the build, training and evaluation. Why not part 1's per-file rule: rescaling every window to the same level would erase the loudness rise as the agent nears the source, which a navigating agent can use. Cost: T1 sees levels below -20 dBFS that part 1 read only descriptively (its level readout at -10 and +10 dB, no bar); stop D measures T1 at the levels the paths produce. Alternative: part 1's per-file rule (the condition T1 passed under, no loudness cue). **Recommendation: one fixed gain.** Ours.

**S3-7, audio and video clock (PROPOSED).** One audio step per video frame of the training data, the audio step length = 1 / the frame rate WNM-3D's training data uses (about 3.33 frames per second by the released metadata, so about 0.3 s, `2026-11-18-novelty-and-simulator-gap.md` part 2). Step 2 rendered at 10 fps from the reference-path collector (`../2026-11-26-step2-audio-check/PLAN.md` section 2), and route A check 2's converter keeps every third frame ("frames 35 = ceil(source/3) 35", `../2026-11-20-route-a-checks/LOG.md` 2026-11-21), so the audio is rendered at the collector's 10 fps and the window ends at the frame the converter keeps. In closed loop, the simulated time per returned action is **not read yet** (GN0 client and WNM-3D server code, a stop B item); the evaluation uses the same step length as training. **Recommendation: as written**, the closed-loop step length fixed from the code read in stop B. Ours.

**S3-8, the sound (PROPOSED).** One sounding target: Step 2's sound as run, the SoundSpaces telephone ring (`sounds/1s_all/telephone.wav`, sha256 in `../2026-11-26-step2-audio-check/config.yaml`), one channel, -14 dBFS RMS, looped from a seeded offset, never stops, at the centre of the target object's box. From papers: the telephone is the SoundSpaces AudioGoal default, -14 dBFS and the box centre are NaVLA2's (goal-sound note; Step 2 PLAN section 4). Ours: Step 2's measures of them. Alternative: one of the encoder-check classes (alarm clock is nearest), which T1 has been read on. **Recommendation: telephone**, with stop D reading T1 on it.

## 5. Model and training

**S3-1, starting point (PROPOSED).** The released stage 3 checkpoint, `TeleEmbodied/WNM-3D` `wnm_3d_stage3_release` at `5b8c08dd52028ef4a29e7b87966f27582032fb4f`, the one Step 1 reproduced. Alternative: the stage 1 checkpoint (the output of WNM-3D's stage I, which itself starts from Wan2.2-TI2V-5B; survey 2026-11-16, WNM-3D entry), whose training objective is the one S3-2 uses. **Recommendation: stage 3**, because it is the best released policy and the one whose closed-loop success we measured; with the LoRA trained, the model with its audio branch switched off is **not** the Step 1 model (it is stage 3 plus a trained LoRA), so Step 1's numbers are a reference, not a control. **Risk, named now:** the stage 3 release came out of WNM-3D's stages II and III (DAgger-style fine-tuning and reinforcement learning, survey 2026-11-16); retraining it with the stage I objective on A* paths may undo some of what those stages added, so the adapted model could fall below Step 1 for reasons that have nothing to do with audio. **How the plan notices it (check written now):** on the development episodes of S3-12, which all have Step 1 results, the adapted model with audio off (in distribution only under O8 (a)) and the no-audio LoRA control (if O3 runs it in Step 3) are compared with the released model on the same ids; success more than 5 points below the released model with McNemar p < 0.05 is read as "the fine-tune degraded the policy", and every audio reading is then reported with that caveat. Ours.

**S3-2, what is trained (PROPOSED).** LoRA rank 128 on the attention projections (query, key, value, output) of every DiT block, plus the new audio modules of S3-3; frozen: VGGT-Omega (as released), the 3D Scene-to-Token Adapter, the video VAE, the text encoder, and the audio encoder. Loss: WNM-3D's stage I objective (offline supervised fine-tuning on A* reference paths), unchanged. bf16. From papers: LoRA plus new audio modules and rank 128 (TalkVerse, OmniAvatar, AstraNav-World, survey Q1 and Q2 tables); stage I's objective (WNM-3D, survey "What WNM-3D itself does"). Ours: which projections get LoRA, freezing the adapter, starting from stage 3. Whether WNM-3D's trainer has a LoRA switch is **not read** (its environment has peft 0.5.0 installed, `../2026-11-21-rung1-wnm3d-baseline/env/main-wnm_3d-pip-freeze.txt`, `verified`; whether its code uses it, not read; a stop B item). **Recommendation: as written.**

**S3-3, the audio modules (PROPOSED).** A two-layer MLP projector from 768 to the backbone's hidden width with a learned position embedding over the 10 audio tokens; in every DiT block, a new audio cross-attention after the existing text cross-attention, output projection **zero-initialised** (so at step 0 the model is the released one). From papers: per-block audio cross-attention after the text cross-attention (MultiTalk, survey Q1), zero-initialised audio cross-attention (TalkVerse, survey Q1). Ours: every block rather than TalkVerse's sparse blocks (its pattern not in the survey), the projector, the position embedding. Alternative: audio tokens as a prefix through an adapter, the way WNM-3D adds its 3D tokens (WNM-3D, survey). **Recommendation: zero-initialised cross-attention**, the published audio pattern on this backbone family.

**S3-17, training length and selection (PROPOSED).** One fixed number of optimizer steps, set before the run from stop A's measured step time and the money cap (open decision O1); the **final checkpoint only** is evaluated, with no checkpoint picked on test results (`../../_standards/07-ml-practices.md`, evaluation hygiene). How many steps an added audio part needs is **unknown**: no published number for this backbone and input (survey: "No source tells how much data a small adapter needs for a conditioning signal as weak as spatial audio"); the nearest reference point, not transferable, is MusicInfuser, 4,000 steps on one A100 for about 20 h, not Wan (survey Q1 table). Alternative: pick a checkpoint by a held-out loss on train_seen episodes (adds evaluation cost; still no test-set selection). **Recommendation: final checkpoint only.** Ours.

**S3-18, settings (PROPOSED).** Learning rate 1e-4 for LoRA and the audio modules (ours; `recalled` as a common LoRA rate; WNM-3D's own full-training rate is 1e-5, survey); the largest batch that fits at stop A, with gradient accumulation if it is below 12 (route A check 2's batch); training seed 0. **Recommendation: as written**, the batch fixed by stop A.

**Data. S3-11, training pool (PROPOSED).** Step 2's frozen train_seen order (`../2026-11-26-step2-audio-check/episode_order.txt`, 686 ids, balanced visible and not visible, the 39 mirrored scenes already left out), after the filters of S3-10; all eligible ids are rendered. If fewer than the training length needs, a new frozen order is drawn from the full train_seen set (a check-3-style table for more rows needs a rental; not planned now). **Recommendation: the 686-id order**; how many survive S3-10 is a stop B count. Ours.

**S3-10, episode filters for training and test (PROPOSED).** (i) Leave out the 39 possibly mirrored scenes (as Step 2 did; Step 1 reports with and without). This **replaces** `../../PLAN.md` Next item 1's "resolving the 39 scenes whose object boxes may be mirrored (needed before any Step 3 data)" with leaving them out, so it needs the owner's word (O5). (ii) Keep only episodes whose GN-Matrix goal point lies within **1.5 m** (horizontal) of the target's box, so that the sound (at the box) and the success point (the goal point) agree and the training does not pair a sound in one place with a reference path to another; the goal point to box distance has a median of 1.26 m in test_unseen (quartiles 0.50 and 3.62 m) and 0.74 m in train_seen (quartiles 0.43 and 1.74 m) (`../2026-11-20-route-a-checks/LOG.md`, check 3 rerun), so a little over half of test_unseen episodes and most of the train_seen ones stay (`speculative` from the quartiles; stop B counts them). (iii) The enclosed-source rule of S3-9. Alternatives for (ii): no filter and count success at the goal point (comparable with Step 1, but a quarter of targets are more than 3.6 m from their success point); count success at the box; put the sound at the goal point (not at the object). **Recommendation: the 1.5 m filter**, with the benchmark's own success count. Ours.

**S3-9, a source inside another object's box (PROPOSED, decided after stops B and C).** Every box that contains the source point is left out of the acoustic mesh, extending Step 2's rule that the target's own box is left out (`../2026-11-26-step2-audio-check/PLAN.md` section 4). Alternatives: drop such episodes; move the source to the top face of its box. **Recommendation: leave the containing boxes out**, if stop C shows the cue returns. Ours.

## 6. Stops before any training (each a numbered stop; nothing is paid until the owner says yes to that stop in the experiment window, with its own quote)

**Stop A. A timed training step of the LoRA set-up.** The number of steps the money buys decides Step 3; the full fine-tune does not fit one H200 (section 2). On one rented card, with the code of S3-2 and S3-3, real audio rendered for route A check 2's 46 converted episodes (Step 2's pipeline) and real T1 features: (1) the loss and the first returned action block at step 0 equal the released model's on one batch (zero-init check, `_standards/07` sanity check 2); (2) short fit tests at batch 1, 2, 4, 8 and 12, recording **peak allocated and peak reserved GPU memory** at each; (3) 50 timed steps after 10 warm-up at the largest batch that fits (the batch training would use) and at batch 1, with the CPU thread caps raised (route A check 2 most likely lost two thirds of each step to a one-thread CPU optimizer, `speculative` there); (4) the size of the saved LoRA and audio-module weights (open decision O4); (5) `_standards/07` sanity check 1: a short overfit run on 8 episodes with audio (capped at 30 minutes), showing that the audio path can move the loss there (the action loss with intact audio below that with ears exchanged on those episodes; if not, training is not asked for); (6) the released model's step-0 action loss on the 46 train_seen episodes beside the same on 10 development episodes, if stop B finds the converter can make A* reference data for test_unseen episodes (otherwise stated as not measured): a much lower loss on the seen scenes says the overlap threat of outcome 4 is real. Reported: seconds per step and per sample, peak memory per batch, GPU utilisation, so that the training run is quoted from a measurement. The peak memory at the training batch also answers whether the set-up would fit on a 48 GB card (section 8) at no extra cost. Quote in section 8.

**Stop E. A small end-to-end closed-loop run with audio** (`_standards/07` sanity check 4; new). The closed-loop audio path is not built: RLR inside the GN-Bench loop at the agent's pose, E1 once per query, an audio input in the inference server (which has none, section 2). Before the training rental, the zero-initialised model of stop A (which acts as the released model) runs 10 development episodes with audio end to end; checked: the episodes finish, the audio reaches the server per query, outcomes equal Step 1's on those ids (zero-init), and the time per episode with audio, which the evaluation quote needs. It can run on stop A's machine if the owner says yes to both (one setup); its own quote otherwise.

**Stop B. Understand before any Step 3 data** (`../../PLAN.md` Next item 1). Free, on the Mac, reading files we hold:
1. **Out-of-sight targets.** On the Step 2 batch's local records and the check 3 tables: for every candidate training and test episode, whether the source point lies inside another object's box, and whether the target is in acoustic line of sight at the start (the line-of-sight test needs the mesh, so for test_unseen this is counted where the scene geometry is on the Mac and otherwise in stop C's rental). The Step 2 finding to explain: behind obstacles the left/right cue was right only about a third of the time, mostly by missing cues (section 2). Output: counts, no bar, and S3-9's choice put to the owner.
2. **The 39 possibly mirrored scenes.** Recount from check 3's `scenes.jsonl` by its rule (as Step 1 and Step 2 did), and confirm none is in the training pool or test set (S3-10 (i)). Resolving which frame is right is not needed if they are left out.
3. **How success is counted when the source sits at the object's box.** From check 3's per-episode table: the distribution of goal-point-to-box distance in the training pool and the test order, how many episodes the 1.5 m filter keeps, and how many test episodes remain for S3-12.
4. **Code reads for the design:** WNM-3D's trainer (a LoRA switch; where the text cross-attention sits; the hidden width), the converter (which frames it keeps, the frame rate), the server and the GN0 client (simulated time per returned action, for S3-7).
Output: an amendment to this plan with the counts, before any rental of stops C or D.

**Stop C. A small render diagnostic of the sound engine (S3-16, PROPOSED; the planning lead's proposal, the design ours; recommendation: run it, CPU only, before any Step 3 data).** Why: the encoder check's level cue is small (median |ILD| 2.30 dB, section 4) against 12.0 dB in free field with the direct sound only at 2 m lateral (Step 2's preflight, `../2026-11-26-step2-audio-check/LOG.md` 2026-11-29), and the listening pass found high-frequency sound largely the same in both ears (`../2026-12-03-encoder-check/LOG.md` 2026-12-04, cue check; its link to the indirect sound `speculative` there). Design: the same scenes rendered **with and without indirect sound** (RLR's `indirect` flag, `../../src/rlr_binding.py` line 65; every other setting as Step 2 and the encoder check, from SoundSpaces 2.0): 100 R1 test scenes at 10 s from the encoder check's placement file (`results/place-v1/`), and the 12 Step 2 batch episodes along their reference paths; plus the same 12 episodes with S3-9's mesh rule. Measured: `../2026-12-03-encoder-check/src/cue_table.py` on the R1 files (ILD per band, low-band and high-band time difference, ear correlation); Step 2's per-step direction check on the paths (line-of-sight and occluded steps). **Read, written now.** The stop rule for training is in the amendment of 2026-12-05 (change 2). The rest stays descriptive, with no pass bar: if the ILD with indirect sound off is clearly larger (median at least twice as large) the small cue comes from the indirect sound at these settings, and the owner chooses between keeping the settings (they are SoundSpaces 2.0's) and a deviation, before any Step 3 data; if not, the small cue comes from elsewhere (the head, the geometry) and is stated as a limit. If S3-9's rule turns enclosed episodes' occluded "no cue" steps into right ones, S3-9 is recommended; otherwise dropping them. CPU only (RLR is a Linux x86-64 library; no GPU work). Cost reference: listen-v1, a CPU rental of this kind, 0.422 h, 0.038 USD (`../../compute/vastai-rentals.csv`).

**Stop D. A check of T1 per step (S3-15, PROPOSED; new, needed because S3-4 to S3-6 are a new condition; the probe is SARL's via the encoder check, the bars are the encoder check's R1 bars, the rest ours; recommendation: run it before training is asked for).** Render the telephone along the first 100 ids of Step 2's order (train_seen reference paths, Step 2's pipeline), take a window per kept frame by S3-4, **fix the gain of S3-6 from these windows first** (the 99th-percentile rule, then frozen), extract T1, bin by S3-5. It runs in this order, before the build rental, and needs nothing that only the build makes. Beside T1, **the hand-crafted references of part 1**, `ref/ild_ipd` (level and phase) and `ref/ild` (level only) (`../2026-12-03-encoder-check/src/features.py` `ref_frames`), binned the same way and read by the same probes, so that a fail can be split into "the encoder" and "the renders on these paths" (part 1's R4 reference fell about as far as T1, `README.md` item 5). Probe as part 1 (SARL's linear 36-class probe with soft labels, the encoder check's amended training length), trained on the windows of half the scenes and tested on the other half (room-disjoint, seeded split), on two-ear, ears-exchanged and one-channel input. Scored on the newest bin and on the mean of the 10 bins, against the true side of the source relative to the heading at the window's end, on Step 2's counted steps (line of sight, at least 20 degrees lateral). Note: the published 1 s clip is a fresh render at the agent's current pose (PR #159); the newest bin here is the last second heard by a moving listener, close to it but not the same. **Bars, written now (ours; the one-source bars are the encoder check's R1 bars):** newest-bin left/right lower 95 % bound (bootstrap over test scenes) at least 0.90, ears exchanged flips at least 0.90, one-channel at most 0.60. Occluded steps, front/back, and the level reached per window are reported without a bar. **Read:** a T1 fail with the references passing is the encoder's on these paths; a fail of both is first read as the renders' (stop C's question). Pass: T1 binned per query carries the side on these paths and training may be planned; fail on the newest bin but pass on the 10-bin mean: the owner chooses between W1 (one pooled vector) and longer bins before training; fail on both: per-step T1 does not carry the side under S3-4 to S3-6 and training is not asked for until the owner decides (another tap, another window, or stopping Step 3). Needs Linux (render) and a GPU (encoder): E1 took 0.21 s per 10 s file in main-v1's timed batch on an A100 (`../2026-12-03-encoder-check/LOG.md` 2026-12-05); Step 2's paths have about 120 frames per episode (1,440 steps over 12 episodes), so at the converter's every third frame about 4,000 windows, about 0.2 h of encoder time on that card (`speculative` arithmetic). It can share stop C's machine if the owner says yes to both (one setup instead of two).

**Rental rules carried in from main-v1** (`../2026-12-03-encoder-check/LOG.md` 2026-12-05 and `README.md` item 8; every rental of this experiment, written into its RUN steps):
- **An on-machine end step.** The first thing started on the machine is a timer that stops the container at the quoted stop time; the last step of the run script stops it when the work ends. On Vast.ai a stopped instance still bills its disk (`../../STANDARDS.md`, Vast.ai), so the Mac copies off and destroys as soon as it can; the stop only caps the GPU hours. How the container stops itself on Vast.ai (exiting its main process, or the instance API from inside) is `recalled` only and is checked in the Vast.ai docs before the first rental. No API key or token is written to the machine for it. main-v1 ran 7.919 h against a 7.2 h stop because the stop timer lived on the Mac when the Mac lost its network.
- **A check before any long unattended wait:** the Mac's link to the machine is tested and the on-machine timer is confirmed running.
- **Thread caps per worker:** every parallel worker runs with OMP, MKL and OpenBLAS threads at 1 (main-v1's first render crashed at the container's pid limit of 7,680 with 30 workers' BLAS threads beside a test run using all 256 visible threads); the training process gets its CPU threads set explicitly (route A check 2's launcher capped them at 1).
- **A pinned torch stack:** the WNM-3D environment as Step 1 (torch 2.8.0+cu129, torchaudio 2.8.0+cu129, torchvision 0.23.0+cu129, deepspeed 0.20.0, flash_attn 2.8.3.post2, peft 0.5.0, `../2026-11-21-rung1-wnm3d-baseline/env/main-wnm_3d-pip-freeze.txt`), the encoder environment as main-v1 (torch 2.8.0); every later `pip install` goes through a constraints file that pins these, and `pip check` runs after (main-v1: an unpinned install pulled torch 2.15.0 over 2.8.0).
- **Copy off and destroy during review waits:** no machine is kept waiting for a reading, a listen or an answer; re-rent after (listen-v1 of the scene generator idled about 10 h, `../../compute/vastai-rentals.csv`).
- Outputs go straight to `results/<what>-v<N>/` in the main checkout and are checked against a manifest before destroy (`../../STANDARDS.md`).

## 7. Measures, the test set, and what each outcome is read as (written before anything runs)

**S3-12, the development set Step 3 is read on, and the test set it leaves untouched (PROPOSED).** Step 3 is a go or no-go for Step 4 and decides its design, so it is not "final reporting" and may not use the test set (`../../_standards/07-ml-practices.md`, evaluation hygiene). Proposed: a **development set frozen now, scene-disjoint from every later reported test set**: the test_unseen episodes among Step 1's first 1,000 ids of its frozen order (`../2026-11-21-rung1-wnm3d-baseline/PLAN.md`, seed 20261121), whose target is **not visible at start** (route A check 3's `visible_primary`, as Step 1), after S3-10; the **first 300** eligible ids (how many are eligible is a stop B count; if fewer than 300, all of them). Every decision before the end (M0's go, M1 and M2's reading, S3-17's length if revisited, Step 4's design) is made on it. Then **every scene that holds a development episode is removed from every test set reported later** (Step 4 and any paper number), and the remaining test_unseen scenes are the test set, touched once, at the end, for final reporting. Why these episodes: they all have the released model's per-episode results from Step 1 (the S3-1 check needs no rerun), and they are in rooms that neither the released model nor ours trained on, which is where the out-of-sight question is asked. Alternative: a development set from held-out train_seen scenes (no test scene used up, but the released model trained in those rooms, `2026-11-18-novelty-and-simulator-gap.md` part 2). Consequence: the final test set is test_unseen without the development scenes, so its numbers are not on the paper's full 5,000 (stated with them). This is open decision O7. Why 300: at a success rate near 50 % a 95 % Wilson interval is about plus or minus 5.7 points (arithmetic), and the paired design below is more sensitive than two independent rates. Touched once per inference condition, logged. Alternative: also 100 visible-start episodes with audio intact, to see that audio does not harm the visible case (against Step 1's 65.0); **recommended only if O1 leaves room**. **Recommendation: the development set as written, the test set kept for the end.** Ours.

**S3-13, the comparison that shows "uses the sound" (PROPOSED).** One trained model, the same episodes, the same inference seed (1140), three inference conditions: **intact** two-ear audio; **ears exchanged** (left and right swapped before the encoder); **audio off** (the audio cross-attention's output set to zero: the stage 3 model with the trained LoRA). Step 1 showed outcomes repeat exactly with the same inputs, so a difference between conditions is caused by the changed input. **Caution:** unless the model saw its audio branch zeroed in training, audio off is an input it never met, and the LoRA was trained with the branch always present, so a drop from intact to audio off can come from the missing branch alone and not from the sound's content. Intact against ears exchanged has no such problem (both are real two-ear audio). How this is handled is open decision O8; under its recommendation the model is trained with the audio branch dropped on a share of samples, so audio off is in distribution, and the primary contrasts are intact against ears exchanged. Optional, on O1: **one-channel** input (the mean of the ears in both channels), which removes direction and keeps loudness. A no-audio model trained the same way is open decision O3. **Recommendation: the three conditions; one-channel only if O1 leaves room.** From decision `001` and `../../STANDARDS.md` (Methods): the no-audio and one-channel versions as the required baselines for any claim of benefit; ours: the inference-time conditions as Step 3's reading.

**S3-14, measures and bars (PROPOSED; ours unless marked).**
- **M0, open-loop gate (on the training machine, before closed loop is paid):** on the training pool's scenes held out **by scene** (a seeded 10 % of its scenes, none of their episodes trained on), the **action part of the stage I loss read alone** (the video part is reported beside it; it can swamp an audio effect on actions), with **the same diffusion noise and timestep per sample in every condition**, intact against ears exchanged (and against audio off when O8 (a) makes it in distribution). If the paired bootstrap 95 % interval (over held-out scenes) of the differences contains 0, closed-loop evaluation is not asked for and the outcome "null at this size" is reported (the owner may still ask for it).
- **M1, the first turn (primary).** On development episodes whose source is at least 20 degrees off the median plane at the start (Step 2's counting rule, `../2026-11-26-step2-audio-check/PLAN.md` section 6): the sign of the net yaw of the first returned block (8 actions), toward the source's side or away. M1 = the fraction toward the source's side. **Bar:** intact minus ears exchanged at least 0.15, with the paired bootstrap 95 % lower bound (over development scenes) above 0. Reported split by acoustic line of sight at the start.
- **M2, success.** GN-Bench success (within 3.0 m of the goal point) and SPL per condition, Wilson intervals; paired McNemar test, intact against ears exchanged, and intact against audio off. **Bar (on in-distribution inputs only):** intact minus ears exchanged at least 5 points with McNemar p < 0.05. Intact against audio off is read with a bar of its own (the same 5 points and p < 0.05) only when O8 (a) put audio off in distribution in training; otherwise it is reported, not read. Also the oracle success, distance to goal and path length (Step 1's set).
- **Recommendation: M0 as the gate, M1 primary, M2 secondary, bars as written.** Ours, except Step 2's 20-degree rule and the standard GN-Bench measures (Step 1).
- Reported beside them, and read only by S3-1's degradation check: Step 1's released model on the same episodes (all development episodes are in Step 1's first 1,000).

**What each outcome is read as:**
1. M1 passes and M2 passes: the adapted model uses the sound's direction, and with the sound's true direction it reaches out-of-sight targets more often than with the direction reversed (ears exchanged), on the development set. Not read as: audio beats a no-audio model trained the same way (O3), or spatial beats one-channel (Step 4).
2. M1 passes, M2 does not: the model turns toward the sound, and this does not turn into more arrivals within the step limit; read with the acoustic line-of-sight split (behind obstacles the cue was mostly missing in Step 2).
3. Ears exchanged is close to intact on M1 and M2, while both beat an **in-distribution** condition without direction (audio off trained in under O8 (a), or one-channel under O8 (b)) by M2's bar: the model uses the sound's presence or loudness, not its direction. This reading is never made from audio off when audio off was not seen in training.
4. Nothing differs (M0 null, or M1 and M2 null): **at this size, with this recipe, the model does not use the sound.** It is not read as "spatial audio cannot help WNM-3D". Reasons this check cannot separate: too few steps or too little data (S3-17 is set by money, not by a known need); weak cues behind obstacles (Step 2); a frozen encoder that sees level only, on a small level cue (section 4); binned windows of a moving listener (stop D covers only line-of-sight steps); adapter capacity; front/back weakness; and **the training pool overlaps the released model's own training data** (the stage 3 release trains on `interiorgs_lerobot_seen` only, `2026-11-18-novelty-and-simulator-gap.md` part 2, and the pool is train_seen), so the model may already fit these A* paths from vision and leave little for the audio branch to learn. Stop A measures the size of that threat (below). What would separate them is named in the report, not run.
5. Intact worse than ears exchanged, or worse than an in-distribution audio off: the audio branch harms; read with O3 if that model exists, otherwise reported as is.
- One training seed reads as a go or no-go for Step 4, not a finding (open decision O2).
- No result is tuned away; a changed measure, rule or set is a new run with an amendment.

## 8. Cost (from measured numbers; unknowns named)

**Measured** (`verified` in the files named):
- Route A check 2, one H200, the released full fine-tune with the optimizer state offloaded to CPU, batch 12: median 34.57 s per step; the GPU about a third busy, about 12 s of GPU work and about 22 s idle per step (the split read from the one-second samples, the cause `speculative`); peak 65.1 GiB allocated (69.91 GB), 76.2 GiB reserved; 27.25 GB allocated at the start of training (49.66 GB with the released, non-offload config). Launch to training start 274 s; first step 115.5 s. The rental: 2.154 h, 8.20 USD by rate at 3.8048 USD/h. (`../2026-11-20-route-a-checks/LOG.md` 2026-11-21; `../../LOG.md` 2026-11-21, diagnosis entry; `../../compute/vastai-rentals.csv`.)
- The paper's training hardware: 16 H100, global batch 192, learning rate 1e-5 (WNM-3D Table 6, App. A.3, survey "What WNM-3D itself does"); GPU-hours and step counts not given in what was read. The released Stage I launcher allows up to 200,000 steps on 8 GPUs (`../../LOG.md` 2026-11-21, diagnosis entry).
- Setup times: about 5 minutes for the WNM-3D environment and about 2 minutes for about 50 GB of downloads on the check 2 host (`../2026-11-20-route-a-checks/LOG.md` 2026-11-21); 40 minutes on Step 1's main rental with the InteriorGS download slowed by rate limits (`../2026-11-21-rung1-wnm3d-baseline/LOG.md` 2026-11-22); about 36 minutes for a GPU machine with the MiDashengLM-Spatial download (`../2026-12-03-encoder-check/PLAN.md` section 8).
- Closed loop without audio: 57.5 s per episode mean on one H100 (Step 1, 1,000 episodes). Audio render: about 10.1 s per episode on one worker (Step 2). E1: 0.21 s per 10 s file on an A100 (main-v1).
- Credit: 223.8998 USD after main-v1 (`../../compute/vastai-rentals.csv`); the PI has not answered the money question (`../../LOG.md` 2026-12-05, second entry). Paper deadline 2027-02-09 (`../../STANDARDS.md`), 66 days from 2026-12-05.

**Vast.ai prices** read by the planning lead with a read-only offer search at 2026-12-05 08:22 UTC (verified hosts, reliability at least 0.98, total USD per hour with Vast's default disk; its file is in the planning lead's scratchpad, not in git). **Offers vanish; every quote is re-read at rental time.** Cheapest single cards: A6000 48 GB 0.442 (Vietnam, download 53 USD per TB) and 0.481 (Denmark, reliability 0.9925); A100 PCIe 80 GB 0.868; A100 SXM4 80 GB 0.936 (Germany, reliability 0.9994); H100 SXM 2.14 (reliability 0.9849) and 2.401 (Germany, 0.9966); H200 3.82 (Romania). Several cards: 2 and 4 A6000 0.80 and 1.60; 2, 4 and 8 A100 1.87, 3.74 and 11.73; 2 H100 4.32; 2, 4 and 8 H200 7.90, 15.79 and 42.11.

**Scenario (a): the released full fine-tune recipe, bounded as far as it can be** (arithmetic; `speculative` wherever it scales):
- On one H200 with CPU offload at the measured speed: 1,000 steps of batch 12 take 1,000 x 34.57 s = 9.6 h, 36.7 USD at 3.82 USD/h. The paper's global batch is 192, 16 times as many samples per step: 1,000 such steps' worth of samples on that set-up is 153.6 h, 587 USD.
- On 8 H200 (42.11 USD/h), if the GPU work were about 1 s per sample (the check 2 reading, `speculative`) and scaled perfectly across 8 cards with no wait (not measured): 1,000 steps of batch 192 = 192,000 s / 8 = 6.7 h, 281 USD.
- Either way one block of 1,000 paper-batch steps costs more than the credit, and the released launcher allows 200,000. Full fine-tuning is out of reach on this budget, as the 2026-11-21 diagnosis said.

**Scenario (b): Step 3's LoRA plus audio modules. It cannot be priced before stop A.** The unknowns: the seconds per sample of a LoRA step (no weight gradients for the backbone and no CPU optimizer, but the same forward and most of the backward); whether batch 12 fits; how each card compares in practice; and above all **how many steps are needed** (unknown, S3-17). For scale only, per 12,000 training samples (1,000 steps at batch 12), assuming a LoRA step costs 0.7 to 1.0 s of H200 GPU time per sample (`speculative`: the measured about 1 s per sample, less the backbone's weight gradients) and a slowdown between a lower guess and the ratio of peak bf16 rates (`recalled` peak rates, about 989 TFLOPS H200, 312 A100, 155 A6000; the lower guesses, 1.5 and 2, and the idea that real ratios are smaller than peak ones are `speculative`, with no source):
- H200 at 3.82 USD/h: 2.3 to 3.3 h, 8.9 to 12.7 USD.
- A100 SXM4 80 GB at 0.936 USD/h, 1.5 to 3.2 times slower: 3.5 to 10.7 h, 3.3 to 10.0 USD.
- A6000 48 GB at 0.481 USD/h, 2 to 6.4 times slower: 4.7 to 21.3 h, 2.2 to 10.3 USD, if it fits at all (below).
So the unknowns leave roughly 2 to 13 USD per 1,000 steps at batch 12 across these cards, and the total is that times a step count nobody has measured. Stop A replaces the first unknowns with a measurement; the step count stays the owner's money decision (O1).

**The rest of Step 3** (arithmetic on measured parts; the audio version's own times unknown until timed):
- Rendering the training pool's audio: 686 x 10.1 s = about 1.9 CPU-hours, minutes on a machine with tens of cores.
- Closed-loop evaluation, S3-12 and S3-13: 3 x 300 episodes at Step 1's 57.5 s = 14.4 h, 34.5 USD at today's cheapest H100 with reliability 0.99 or more (2.401) or 34.1 USD at Step 1's 2.3704. The 57.5 s is Step 1's mean over all episodes; not-visible starts are probably longer (their mean is computed in stop B from Step 1's per-episode table joined with check 3's visible flag). That is the time without audio; the audio version adds the render (0.063 s per simulated step, Step 2) and one E1 pass per query (0.21 s on an A100), both unknown in closed loop until timed. Step 1's GPU was about 45 % busy with one client, so two clients per card might be faster (`speculative`, not measured).
- Stops C and D: CPU render about 0.4 h at a few cents (listen-v1's 0.038 USD); D's encoder time about 0.2 h plus setup on a GPU card.

**Does Step 3 fit a 48 GB card?** Plausible at a small batch, not known. The backbone in bf16 is 5,606,692,832 x 2 bytes = 11.2 GB; check 2 held 27.25 GB on the GPU at the start of training with offload, which includes the other loaded parts in whatever precision the trainer keeps (not read); LoRA at rank 128 on the attention projections and its Adam state are small next to that (`speculative`); activations at batch 12 are at most about 40 GiB (check 2's 65.1 GiB peak less about 25 GiB of loaded model, which also held gradient buffers; `speculative`). So batch 12 most likely does not fit in 48 GB and batch 1 to 4 might. Only stop A's peak memory per batch answers it.

**Stop A's quote** (for the owner's yes in the experiment window; **not approved, nothing rented**). Card, on cost and fit for the training itself: **one A100 SXM4 80 GB**, offer 60123652, Germany, 32 cores, reliability 0.9994, 0.936 USD/h with the default disk, download 2.67 USD per TB. Asked of the machine: **300 GB of disk** (check 2's), **at least 64 GB of RAM** (the encoder check's filter); the disk's price and the RAM are not in the price file and are read at quote time. Why this card: it is the cheapest 80 GB card in the file with **32 or more cores** and reliability 0.99 or more (the A100 PCIe at 0.868 USD/h has 16 cores; the cores matter because the same machine renders audio and converts data), 80 GB leaves room to find the training batch (check 2 peaked at 65.1 GiB allocated), our encoder-check and scored rentals ran on this kind of card, and by the arithmetic above its cost per 1,000 steps is near the A6000's with no risk of not fitting; timing on the card we would train on means the training quote uses a measured number, not a converted one. The faster H100 (Germany, 2.401 USD/h) is the alternative if stop A shows the step count makes hours matter more than price; a time measured on the A100 does not transfer to it. Hours, as a sum of measured setups (each `verified` in its file; the sum and the parts marked `speculative`): check 2 had the WNM-3D environment, checkpoint and VGGT-Omega downloaded and checked about 22 minutes after create (created 01:21:17Z, checksums done 01:43:09Z, `../2026-11-20-route-a-checks/LOG.md` 2026-11-21); but check 2's 48 videos were rendered on another rental and uploaded, so stop A also needs GN0 and the InteriorGS scenes of the 46 episodes and the reference-path render (Step 2's setup with GN0 and RLR took about 10 minutes, `../2026-11-26-step2-audio-check/LOG.md` 2026-11-29; pose export about 1 s per episode), the RLR audio (about 10.1 s per episode on one worker), the MiDashengLM-Spatial environment and download (about 36 minutes, `../2026-12-03-encoder-check/PLAN.md` section 8) and the conversion: about 1.3 h of setup and data in all (`speculative` sum); the zero-init check, five fit tests about 0.5 h (check 2's out-of-memory trials took about 3 minutes each; launch 274 s; `speculative` on this card); 50 timed steps at two batch sizes, unknown, given 1.5 h; the overfit check, capped at 0.5 h. About 3.8 h; **stop at 5 h by the on-machine end step**: at most 5 x 0.936 = 4.68 USD plus about 80 GB of downloads (about 50 GB WNM-3D and VGGT-Omega, check 2; the MiDashengLM-Spatial encoder shards, part of its 32 GB) at 2.67 USD per TB, about 0.21 USD, plus the disk: **under about 5 USD**. Stop E on the same machine would add its 10 episodes (Step 1's 57.5 s per episode without audio; with audio unknown) and the GN-Bench environment; quoted with it if asked.

**If the credit will not cover the training** (after stop A, the owner's decision; the owner, 2026-12-05, relayed by the planning lead: "i think we should use the money on vast thought before asking my PI for his a6000s"): the PI's A6000s are the fallback, raised with the PI then. Stop A's peak memory at the training batch says whether 48 GB is enough. Questions for the PI then: how many cards, 48 GB each, in one machine or several (and the link between them); how we log in and whether containers are allowed; how long we may hold them and who else uses them; free disk (our downloads: about 50 GB for WNM-3D and VGGT-Omega, 32 GB for MiDashengLM-Spatial, plus InteriorGS scenes); internet access for those downloads (two of them need the lead's Hugging Face login); CUDA and driver versions (our stack is torch 2.8.0 with CUDA 12.9). Using them would be a new place to run; `../CLAUDE.md` says Vast.ai first. The other place `../CLAUDE.md` allows is Nautilus, with the owner's agreement (shared namespace, queue waits, `../../_standards/08-compute-nautilus.md` in full); named as an option, not planned. The owner's words above are relayed by the planning lead and are not yet in `../../LOG.md`.

## 9. Open decisions (the owner's; each with a recommendation)

- **O1, the money cap for Step 3** (training plus closed loop), given 223.90 USD of credit and no answer from the PI on money. Options: a cap now; a cap after stop A. **Recommendation:** stops A, C, D and E each get their own quote from a timed basis before the owner's yes (A's is in section 8; C's and D's are written when asked, from listen-v1's and main-v1's measured setups); set the training cap after stop A from its measured step time, keeping at least the closed-loop reference (about 31 to 34 USD) and something for Step 4; raise money for training with the PI on Thursday, as planning suggested.
- **O2, seeds.** `../../_standards/07-ml-practices.md` asks for at least 3 seeds for any reported comparison. Options: three training seeds (three times the training cost); one seed, with Step 3 read as a go or no-go for Step 4 and not reported as a finding, and three seeds at Step 4. **Recommendation: one seed**, labelled so. This relaxes a general rule for Step 3, so it needs the owner's word and an entry in `STANDARDS.md` if accepted.
- **O3, a no-audio model trained the same way** (LoRA on the same data, no audio module). `../../PLAN.md` Next item 1 leaves to this step whether the no-audio version gets the same LoRA training. **Recommendation:** yes, at Step 4, where any claim of benefit needs it (the released checkpoint is not a fair no-audio baseline once the others are fine-tuned on new data); in Step 3 only if O1 leaves room, since Step 3's question is read inside one model.
- **O4, where trained checkpoints are kept** (`../../STANDARDS.md`, "Checkpoint storage location", open, to be set before this step). Options: the LoRA and audio-module weights only, copied into this experiment's gitignored `results/<run>/` in the main checkout (one copy, like the other large files); a private Hugging Face repository (leaves the machine: the owner's OK); a Nautilus volume (needs the cluster). **Recommendation: the main checkout**, if stop A shows the weights are small, with a STANDARDS pull request by planning.
- **O5, the episode filters** (S3-10): leaving out the 39 mirrored scenes **replaces** `../../PLAN.md` Next item 1's "resolve them before any Step 3 data"; the 1.5 m goal-to-box filter and the benchmark's success count. **Recommendation:** as S3-10, with stop B's counts.
- **O6, the order of the stops** (replaced by the amendment of 2026-12-05, change 1; kept as written). **Recommendation:** B first (free); then A (with E on the same machine if both are approved) early, so a measured step time can go to the PI on Thursday; C, then D (D's gain is fixed from its own renders), on one machine after B.
- **O7, the development set and the test set** (S3-12). Options: (a) the not-visible, filtered episodes among Step 1's first 1,000 test_unseen ids as a development set, their scenes removed from every later reported test set, the rest of test_unseen touched once at the end (consequence: later test numbers are not on the paper's full 5,000); (b) a development set from held-out train_seen scenes (no test scene used up; but those rooms are in the released model's training data); (c) read Step 3 on test_unseen and record it as a departure from `_standards/07` (consequence: Step 4 would report on a set already used for a decision). **Recommendation: (a).**
- **O8, "audio off" never seen in training** (S3-13). Options: (a) train with the audio branch zeroed on a fixed share of samples (10 %, `recalled` as usual practice for conditions in diffusion models, not checked in the survey's papers), so audio off is in distribution (consequence: the model also learns to act without audio; no extra cost); (b) add an in-distribution control at inference: audio from another episode of the same scene (real audio, wrong direction) or one-channel (consequence: one more evaluation condition, about a third more evaluation time); (c) put M2's bar on intact against ears exchanged only, the contrast M1 uses (consequence: no extra cost, but no reading of total use of the sound). **Recommendation: (a) and (c) together**: dropout in training, the bars on intact against ears exchanged, audio off read only because (a) made it in distribution; (b)'s one-channel condition if O1 leaves room.

## PROPOSED choices (the owner's)

| # | Choice | From a paper, or ours |
|---|---|---|
| S3-1 | start from the released stage 3 checkpoint; a degradation check against Step 1 on the same ids | ours |
| S3-2 | LoRA rank 128 on every DiT block's attention projections; adapter, VGGT-Omega, VAE, text and audio encoders frozen; stage I loss on A* paths | LoRA plus new modules and rank 128: TalkVerse, OmniAvatar, AstraNav-World (survey 2026-11-21, Q1, Q2); stage I: WNM-3D; module choice and freezing the adapter: ours |
| S3-3 | zero-initialised audio cross-attention after the text cross-attention in every block; MLP projector; position embedding | MultiTalk (placement), TalkVerse (zero-init), survey Q1; every block, projector: ours |
| S3-4 | the most recent 10.08 s per query, pre-roll at the start pose | 1 s and 10 s windows: goal-sound note; 10.08 s: the encoder's chunk; pre-roll: Step 2's rule; ours |
| S3-5 | T1 binned into 10 one-second tokens | ours |
| S3-6 | one fixed gain for every window, set at stop D (99th percentile at -20 dBFS) and frozen | ours (departs from the encoder check's per-file rule) |
| S3-7 | audio steps on the training data's video clock | ours |
| S3-8 | one telephone ring at the box centre, -14 dBFS, looped | SoundSpaces (telephone), NaVLA2 (box centre, -14 dBFS), via Step 2 |
| S3-9 | boxes containing the source left out of the acoustic mesh (after stops B, C) | ours, extending Step 2's rule |
| S3-10 | leave out the 39 mirrored scenes; goal point within 1.5 m of the box | ours |
| S3-11 | training pool: Step 2's 686-id frozen order after the filters | ours |
| S3-12 | a development set (the first 300 not-visible eligible ids among Step 1's first 1,000), its scenes removed from every later test set; the test set touched once at the end (O7) | the visible split: decision 001; ours |
| S3-13 | intact, ears exchanged, audio off at inference (audio off in distribution only under O8 (a)); one-channel optional | the baselines' logic: decision 001, STANDARDS; inference-time form: ours |
| S3-14 | M0 open-loop gate (held out by scene, same noise per sample, action loss alone); M1 first turn (primary, bar 0.15); M2 success, bar on intact against ears exchanged (5 points, McNemar) | ours; Step 2's 20-degree rule |
| S3-15 | stop D's per-step T1 check, with part 1's hand-crafted references, and its bars | SARL's probe via the encoder check; the bars are the encoder check's R1 bars; the rest ours |
| S3-16 | stop C's render diagnostic (indirect on and off, cue_table.py, reading rule) | the planning lead's proposal; design ours |
| S3-17 | a fixed number of steps set from stop A and O1; final checkpoint only | ours |
| S3-18 | learning rate 1e-4, the largest batch that fits, seed 0 | ours (`recalled` common LoRA rate) |

## Not in this step
- Step 4 (the three versions of decision `001` at three seeds), part 3's source-tracking tests (silent target, distractor, same-class sound), the moving-source and two-source cases, a fine-tuned audio encoder, Spatial-AST (parked), WNM-3D's DAgger and reinforcement-learning stages, a second sound class.

**Status:** confirmed 2026-12-05 on the planning lead's reading of the owner's "yes to all 8" (amendment of that date). Nothing built, rendered, rented or run. Next: stop B.

## Amendments
<!-- ### YYYY-MM-DD: what changed, why, and whether any results had been seen yet -->

### 2026-12-05: owner's confirmation and two planning changes; nothing run or seen
**The owner's words, verbatim** (planning window, 2026-12-05, passed on by the planning lead): "yes to all 8 and lets just keep moving for now and think about the deadline later lets just move as fast as we can right now". They answer the planning lead's question "Yes to all of it as recommended, with my two changes?", asked after the plan's choices were listed in plain words in five groups, with yes recommended to all 18 PROPOSED choices and to O1 to O8 as recommended: O1 cap after stop A; O2 one seed, a go or no-go and not a finding; O3 no-audio model at Step 4; O4 weights in the main checkout if small; O5 leave out the 39 scenes; O6 replaced by change 1; O7 option (a); O8 (a) and (c). The planning lead read it as yes to the 18 choices, the eight decisions and the two changes, and told the owner so.

**Status of the choices:** the owner said "yes to all 8"; the planning lead read it as yes to the 18 PROPOSED choices, the eight open decisions as recommended and its two changes, and told the owner so; the owner did not object (planning's reading, as relayed). On that reading: S3-1 to S3-18 **confirmed** as written above; O1 to O5, O7 and O8 **confirmed** as recommended; O6 **replaced** by change 1. Their text above is not rewritten. O2 relaxes `../../_standards/07-ml-practices.md` (three seeds) for Step 3, read as a go or no-go; its `STANDARDS.md` entry is the planning lead's to propose. No stop is approved by this: each still needs its own quote and the owner's yes in the experiment window.

**Change 1, order of the stops (replaces O6).** Stop B first (free, on the Mac); then stops C and A at the same time, each on its own quote and the owner's yes; then stop D; then stop E. Reason (the planning lead's): behind obstacles the Step 2 cue was right in about a third of the steps and mostly missing (section 2), out-of-sight targets are the question, and stop C costs cents.

**Change 2, stop C's stop rule, written now** (the threshold and N are ours). Stop C now has two parts: **descriptive**, the ILD and time-difference reading with indirect sound on and off (`cue_table.py` on the R1 files, as in its paragraph in section 6), with no bar; and **the stop rule** below, on occluded steps along paths, which governs whether training is asked for.
- **Episodes (changed from 12):** at 12 episodes the upper bound would most likely not settle anything, so stop C renders more paths itself: the first ids of Step 2's frozen order (`../2026-11-26-step2-audio-check/episode_order.txt`, the 12 batch episodes first, then the next ids in order) until **150 episodes** have at least one counted occluded step (cap: the first 200 ids). **Why 150 (a precision target, not Step 2's result):** the 95 % interval's half-width should be at most 0.08, so that a true share of 0.42 or less gives an upper bound below 0.50; with episodes as the resampling unit and the worst-case spread of an episode's share (standard deviation 0.5, every episode all right or all wrong), 1.96 x 0.5 / 0.08 = 12.25, squared about 150 episodes. Step 2's own spread was not used.
- **What is reported:** the share of occluded steps with a correct left/right cue, in three renders of the same episodes: indirect sound on (the settings Step 3 would use), indirect sound off, and indirect sound on with S3-9's mesh rule; each also split by enclosed source or not.
- **"Correct cue":** exactly as Step 2's direction check (`../2026-11-26-step2-audio-check/PLAN.md` section 6): the sign of the interaural time difference of the step's two-ear impulse response (onset at 0.1 of the larger ear peak, window 0.25 ms before to 2.0 ms after, signed cross-correlation peak within plus or minus 1.0 ms) equals the true side of the source relative to the listener's heading; a step where the estimate finds no side counts as **not correct** (Step 2's rule).
- **Unit:** steps without line of sight (Step 2's ray test) whose source is at least 20 degrees off the median plane (Step 2's lateral rule), pooled over the episodes. For reference, Step 2's batch at these settings: 360 correct of 1,007 such steps (164 of 620 with the source enclosed, 196 of 387 not; `../2026-11-26-step2-audio-check/LOG.md`, 2026-11-29 addendum), 0.36.
- **Uncertainty:** a 95 % interval from a bootstrap over **episodes** (10,000 resamples; steps of one episode are not independent).
- **Rule, for each of the two renders Step 3 could use without a deviation** (indirect on, with and without S3-9's mesh rule):
  - upper bound **below 0.50**: the render fails the rule;
  - point share **at or above 0.50**: the render passes; no stop, Step 3 goes on;
  - point share below 0.50 with the upper bound at or above 0.50: "not settled"; reported, and the owner is asked before training.
  - If **both** fail: the report states "in these renders the out-of-sight steps mostly carry no correct side cue; loudness and presence remain", and no training is asked for until the owner decides: go on with the question read as loudness and presence; change the sound engine's settings as a stated deviation (for example indirect off, if that render passes); or stop.
  - If **only one** passes, that render's setting is used, and S3-9 follows from it (the mesh rule if the render with it passes, otherwise the plain one).
- **Why 0.50, and that it is not blind:** it is the planning lead's "mostly" taken literally, more than half of the occluded steps without a correct side, counting no-side steps as Step 2 did; it was not tuned. It was set **after** Step 2's 0.36 on the 12 batch episodes was known, and those 12 are part of stop C's set, so the bar is not blind to them; the other 138 or more episodes are unseen. Below one half, a policy relying on the side behind obstacles gets no side or the wrong one more often than the right one. A stricter bar like Step 2's 0.90 for line of sight is not asked, because some loss of cue behind obstacles is physical.
- **Cost change** (from Step 2's measured times, `../2026-11-26-step2-audio-check/README.md` and `LOG.md` 2026-11-29): new paths need the pose export, which runs GN0's renderer on a GPU (about 1.06 s per episode), so stop C is no longer CPU only: a small GPU host like Step 2's (RTX 3090, at least 16 cores, 60 GB disk; 0.2033 USD/h then). Audio: about 10.1 s per episode per render on one worker, so 150 x 3 x 10.1 s = about 1.3 CPU-hours, a few minutes over 16 or more workers; the 100 R1 still scenes twice add little (about 3 s each, listen-v1). With Step 2's setup (about 10 minutes) and the InteriorGS scenes of the new episodes to download (the lead's Hugging Face login, as Step 2), stop C goes from about 0.4 h CPU only to **about 0.8 h** (`speculative` sum), stop at 1.5 h: about 0.3 USD at Step 2's rate, quoted from offers at the time.
- **Stop D runs after stop C,** since D's reading (a T1 fail against the references) depends on C's answer about the renders.
- Nothing was run or seen before this amendment.

### 2026-12-05: stop B results (Mac, free); counts only
Stop B, items 1 to 4 of section 6, run on the Mac on files already held; no rental, no download, no render. **No Step 3 result exists; nothing here was tuned on an outcome.** The development set below was drawn by the rule written in S3-12 before any Step 3 model existed; the released model's Step 1 outcomes on it are quoted only as the S3-1 reference. Code: `src/stopb_lib.py`, `src/stopb_counts.py` (tests `src/test_stopb_lib.py`, 7 pass). Run: `/opt/homebrew/bin/python3.11 src/stopb_counts.py --check3-dir <route A check 3 rerun>/check3_full --step2-order ../2026-11-26-step2-audio-check/episode_order.txt --step2-render <Step 2 batch1-v1>/render --step1-order <Step 1>/results/episode_order.txt --step1-results <Step 1>/results/main/runs/main/rung1_episodes.jsonl --out results/stopb-v1`, all inputs local in the main checkout (input sha256 values in `results/stopb-v1/counts.json`). Outputs in the main checkout's `results/stopb-v1/`: `counts.json` and `manifest.sha256` committed, `dev_set_ids.txt` local. Route A check 3's per-episode tables, `scenes.jsonl` and summaries survive in full on the Mac (`../2026-11-20-route-a-checks/results/2026-11-20-check3-rerun/check3_full/`); what is **not** on the Mac: InteriorGS object boxes and scene meshes (only 4 check 1 scenes' small files, `../../data/README.md`), and the WNM-3D and GN0 code. Every number below is `verified` (computed this session from the named files) unless marked.

**Sanity checks against earlier reports (all match, `verified`):** 39 mirrored scenes, 233 test_unseen and 41 train_seen-sample episodes in them; test_unseen goal-to-box median 1.256 m, train_seen sample 0.741 m (check 3); Step 1's first 1,000: 550 successes, 407 of 780 not visible, 143 of 220 visible, mean 57.52 s per episode (Step 1 README).

**Item 1, out-of-sight targets and enclosed sources.** Countable on the Mac only for the 12 Step 2 batch episodes (their local per-episode records hold the containing boxes and Step 2's ray test): the source point lies inside another object's box in **6 of 12**; the source is in acoustic line of sight at the start in **2 of 12**; 7 of 12 never have line of sight (as Step 2 reported). Cross-tab: all 6 enclosed episodes start without acoustic line of sight, and **4 of them are visible starts** by check 3's camera flag, so for those the target is seen but the direct sound is blocked by the box around it; of the 6 not enclosed, 2 are visible starts with line of sight and 4 are not-visible starts without. No episode has more than one label entry for its target. **Not counted:** the enclosed flag and acoustic line of sight at the start for the 510 training-pool episodes and the 300 development episodes (item 3), because the boxes and meshes are only on rented machines. They are a few seconds per scene of geometry with Step 2's code (`step2lib` box and ray tests) once the scenes are downloaded, so the cheapest place is stop C's machine, which downloads these scenes anyway (`speculative` on time; stop C's RUN steps are another worker's file, so this is a request, not an edit). Meaning for **S3-9**: in the only sample we have, an enclosed source is common (half, `speculative` as a rate for the pool: 12 episodes, picked balanced, not at random from the pool) and it is the main source of wrong-side cues (157 of 190, Step 2 LOG addendum); so dropping enclosed episodes could cost a large share of the data, and the choice still waits for stop C's render with the mesh rule, as S3-9 says.

**Item 2, the 39 possibly mirrored scenes.** Recount by check 3's rule from `scenes.jsonl` (939 scene records): 39 scenes, 233 test_unseen episodes, 41 in the train_seen sample of 1,000. In the training pool (Step 2's 686-id order): **0**. In Step 1's first 1,000 test ids: 42 (left out by S3-10 (i)). In the development set: 0; in the test remainder after filters: 0 (by construction, checked). Meaning for **S3-10 (i) / O5**: leaving them out costs nothing in the training pool and 42 of Step 1's 1,000 ids; resolving the frame is not needed.

**Item 3, goal point against the target's box (S3-10 (ii), 1.5 m).** Goal-to-box distance (0 when the goal point is inside the box), quartiles and median:
- Training pool, 686 ids: median 0.687 m (quartiles 0.400, 1.545); the 1.5 m filter keeps **510** (282 visible starts, 228 not visible; it drops 61 visible and 115 not visible, so the kept pool is no longer balanced).
- Step 1's first 1,000 test_unseen ids: median 1.344 m (quartiles 0.506, 3.592); kept by S3-10 (i) and (ii): 493; not-visible starts kept: **369** of 780.
- All 5,000 test_unseen: kept 2,556 (1,855 not visible); the train_seen sample of 1,000: kept 683. The plan's guess ("a little over half of test_unseen and most of train_seen", `speculative` in S3-10) holds.
- **S3-12 development set:** the first 300 of the 369 eligible not-visible ids in Step 1's order (`dev_set_ids.txt`, local, sha256 in the manifest), in **241 scenes**. The released model on them in Step 1: 165 of 300 successes; mean 65.47 s per episode (median 46.88), against 57.52 s over Step 1's 1,000 and 61.55 s over its 780 not-visible starts (the section 8 item "computed in stop B").
- **Test set left for the end (O7 (a)):** removing the 241 development scenes removes 1,469 of the 5,000 test_unseen episodes; 3,531 remain in 598 scenes, of which **1,432** pass S3-10 (967 not-visible starts, 465 visible) in 416 scenes.
Meaning for **S3-12 / O7**: 300 eligible ids exist, so the set is full size; the cost is that the development set uses 241 of the 839 test_unseen scenes, and the final test set is 1,432 filtered episodes (967 not visible), not the paper's 5,000. The closed-loop arithmetic of section 8 with the development set's own time: 3 x 300 x 65.47 s = 16.4 h, instead of 14.4 h (`speculative`: Step 1's time without audio, on an H100).

**Item 4, code reads (done; same day, after the coordinator put read-only copies of the code on the Mac).** WNM-3D at `7fe2d5f93a8dc4e2a5a2ec6fe174746928ecdcbb` and GN0 at `c92778118542bf1dd7d437855d06e0d822e8361d` (the pins of `../../data/README.md`; HEAD checked), read only, nothing run or imported. Paths below are inside each repo; all `verified` by reading at the pin unless marked.
- **LoRA switch and targets (WNM-3D).** The switch is the action head's `train_architecture`: default `"lora"` in `gammanav/vln/model/wnm_3d/action_head/wan_flow_matching_action_tf.py` line 186 and `gammanav/vln/configs/model/wnm_3d/action_head/wan_flow_matching_action_tf.yaml` line 6, with `lora_rank: 4`, `lora_alpha: 4`, `lora_target_modules: "q,k,v,o,ffn.0,ffn.2"`, `init_lora_weights: "kaiming"` (yaml lines 29 to 34; dataclass lines 179 to 183). The released stage launcher overrides it to `train_architecture=full` (check 2's overrides). When `"lora"`, S3-2 uses the **deferred branch** (`defer_lora_injection=true`, so LoRA goes on after the stage 3 weights load): `inject_lora_after_loading` (`gammanav/vln/model/wnm_3d/action_head/wan_flow_matching_action_tf.py` lines 939 to 965, called from `gammanav/vln/experiment/base.py` lines 533 to 538; this confirms the earlier recalled citation) freezes every action-head parameter (lines 946 to 947), puts peft on the DiT only (`self.model`, lines 948 to 954), **unfreezes the state encoder, the action encoder and the action decoder** (lines 955 to 957), keeps the text encoder, image encoder and VAE frozen (lines 959 to 961), and calls `_set_vggt_geometry_trainable()` (line 962), which keeps the VGGT-Omega aggregator frozen but **makes the VGGT geometry adapter (the 3D Scene-to-Token Adapter) trainable** whenever `use_vggt_geometry_adapter` is on (lines 624 to 631; on in the released launcher, check 2 overrides). The non-deferred branch (lines 898 to 921) does the same. `add_lora_to_model` builds a peft `LoraConfig(r, lora_alpha, init_lora_weights, target_modules=...split(","))` and calls `get_peft_model` (lines 1111 to 1130). Saving: `save_lora_only` keeps only the LoRA state (`base.py` lines 350 to 356); inference loads it with `load_lora` (`gammanav/vln/model/wnm_3d/model.py` line 207) and merges it (`gammanav/vln/model/wnm_3d/inference_policy.py` lines 70 to 80). Target names: `q`, `k`, `v`, `o` are the linear layers of both the self-attention (`gammanav/vln/model/wnm_3d/modules/wan_video_dit_action_casual_chunk.py` lines 171 to 174) and the cross-attention (`gammanav/vln/model/wnm_3d/modules/wan2_1_submodule.py` lines 142 to 145, in `WanSelfAttention`, which both cross-attention classes inherit, lines 150 and 187), so the released LoRA option covers self- and cross-attention and the feed-forward layer (`ffn.0`, `ffn.2`, `gammanav/vln/model/wnm_3d/modules/wan_video_dit_action_casual_chunk.py` lines 1559 to 1563); peft's name matching by suffix is `recalled`. Meaning for **S3-2**: the trainer has a LoRA switch; S3-2 is `train_architecture=lora`, `lora_rank=128`, `lora_alpha` (ours to set), `lora_target_modules` and `defer_lora_injection=true` as overrides (the dry run must confirm). **Two conflicts with S3-2 as written (for the owner or the lead, flagged, not changed):** S3-2 lists the 3D Scene-to-Token Adapter as frozen, but this code trains it (line 962, lines 624 to 631), and the code also trains the state encoder, action encoder and action decoder (lines 955 to 957), which S3-2 does not list; keeping S3-2 exact needs our own freeze after injection. And `q,k,v,o` also matches the cross-attention layers, so S3-2's "attention projections" needs its own target list if it means self-attention only.
- **Where text cross-attention sits; width and depth.** Each `CausalWanAttentionBlock` (`gammanav/vln/model/wnm_3d/modules/wan_video_dit_action_casual_chunk.py` lines 1510 to 1627) runs self-attention (lines 1606 to 1617), then cross-attention on `context` (line 1621, `x = x + self.cross_attn(self.norm3(x), context)`), then the feed-forward layer (lines 1622 to 1623). With `model_type: "ti2v"` the block uses `i2v_cross_attn` (line 1811), `WanI2VCrossAttention` (`wan2_1_submodule.py` lines 187 to 232): the first 257 context tokens are the CLIP image tokens and the rest are text (lines 201 to 202), attended separately and summed (lines 223 to 230). So the "text cross-attention" is the text half of a combined text-and-image cross-attention; S3-3's audio cross-attention goes after line 1621 and before the feed-forward. Width and depth for the Wan2.2 config: `dim: 3072`, `ffn_dim: 14336`, `num_heads: 24`, `num_layers: 30` (`gammanav/vln/configs/model/wnm_3d/action_head/wan_flow_matching_action_tf_wan22.yaml` lines 24 to 32); 30 blocks built at `gammanav/vln/model/wnm_3d/modules/wan_video_dit_action_casual_chunk.py` lines 1812 to 1830. The default action-head config is the 14B shape instead (`dim: 5120`, `num_layers: 40`, `num_heads: 40`, `gammanav/vln/configs/model/wnm_3d/action_head/wan_flow_matching_action_tf.yaml` lines 51 to 58). **Which one the released checkpoint uses:** the released launcher selects the Wan2.2 one (`scripts/train/wnm_3d_base.sh` lines 188 and 195, `data=wnm_3d/interiorgs_wan22`, `model/wnm_3d/action_head=wan_flow_matching_action_tf_wan22`); check 2 built the model with those overrides and loaded all 3,268 stage 3 keys with 0 missing and 0 unexpected (`keycheck.json`); and the server, which builds the model from the checkpoint's own `experiment_cfg/conf.yaml` (`gammanav/vln/model/wnm_3d/inference_policy.py` lines 61 to 62), printed 5,606,692,832 diffusion-model parameters (Step 1 `server.log`), a 5B model, not 14B. The checkpoint's `conf.yaml` itself was not read (not on the Mac), so this is settled by these three pieces of evidence, not by that file. This replaces the `recalled` width and depth.
- **Converter (WNM-3D `scripts/data/convert_interiorgs_to_lerobot.py`).** `--frame-stride`, default 3 ("Keep every Nth source video frame", lines 780 to 783); kept indices `range(0, frame_count, frame_stride)` (line 377), so ceil(source / 3) frames (line 222); output fps = source fps / stride (line 561), 10 / 3 = 3.3333 fps for GN0's 10 fps renders (GN0 `gn0/benchmark/config.py` line 34, `VIDEO_FPS = 10.0`). So a kept frame is 0.3 s and 0.15 m of reference path (0.05 m per rendered frame, Step 2 PLAN section 2).
- **Training actions.** Each training action is the pose change between consecutive kept frames: `actions = xyt[1:] - xyt[:-1]` over frame indices spaced by `action_frame_stride` (`gammanav/vln/data/dataset/lerobot_sharded.py` lines 577 to 606; the stride defaults to `video_frame_stride`, lines 86 to 90, and check 2 ran both at 1), multiplied by `nav_action_scale` (line 606; 4.0 in the server's metadata). **So one training action = one kept frame = 0.3 s and about 0.15 m of reference motion** (this replaces the earlier `speculative` reading).
- **Server and client: simulated time per returned action.** The client queries only when its queue of pending actions is empty (GN0 `gn0/agents/remote.py` lines 349 to 353), keeps up to `action_num` of the returned block (line 533); `action_num` comes from `--max-actions-per-query` (GN0 `gn0/evaluation/remote.py` lines 59 to 63, default 8, passed at line 304; `scripts/evaluation/eval_remote.sh` line 18, `MAX_ACTIONS_PER_QUERY=8`; Step 1 ran 8), and executes one action per environment step (lines 393 to 401, `step_idx += 1`); each nav_delta becomes a direct pose set, new position = current + rotated (dx, dy), new heading = current + dyaw, with no clock, speed or duration (`_nav_delta_to_env_action`, lines 1180 to 1217); per-action clipping by `max_translation` and `max_yaw` (lines 1188 to 1195) is off by default (0 disables it, `gn0/evaluation/remote.py` lines 119 to 130, `eval_remote.sh` lines 48 to 49) and was 0 in Step 1 (`check_settings.py`). **There is no simulated time in closed loop:** one action is one environment step, one rendered frame and one pose jump, with the size of one 0.3 s training action. Meaning for **S3-7**: the closed-loop audio step is one executed action, rendered as 0.3 s of sound at the new pose (the training clock), 8 per query; the length is ours to fix (the code sets none), and 0.3 s is the one consistent with training.

**S3-9, for the owner (after stop C, as written):** "When the sound's source point sits inside another object's box (half of the 12 paths we have, and most of the wrong-side cues), should the containing boxes be left out of the sound engine's walls, the episodes be dropped, or the source be moved to the top of its box?" **Recommendation:** leave the containing boxes out (the plan's S3-9), decided on stop C's render with that rule; drop the episodes only if that render does not bring the cue back, because dropping could cost a large share of the 510-episode pool (`speculative` share until stop C counts it).

Nothing else in the plan is changed by this amendment.

### 2026-12-05: stop C build choices (before any render)

Written before any stop C render was run; nothing of stop C has been rendered or read on real paths yet (the only
numbers seen are Step 2's committed batch tallies, reused by the Mac dry pass). Decided by the experiment agent; these
are implementation choices the earlier amendment (change 2) leaves open, written down here so they cannot move after the
numbers are seen. Code and config: `config-stopc.yaml`, `src/stopc_*.py`, `RUN-stopc.md` (PR #163).

(a) **Which steps are scored.** The occluded steps are fixed once, from the plain mesh's line-of-sight test (Step 2's ray
test, on the render with Step 2's settings), and the same steps are scored in all three renders (indirect on, indirect
off, S3-9's mesh rule). Reason: whether the listener can see the source does not change when our mesh rule leaves the
containing boxes out of the acoustic mesh; only the sound does. Scoring the same steps keeps the three renders
comparable, and it is what section 6 asks ("if S3-9's rule turns enclosed episodes' occluded 'no cue' steps into right
ones"). Each render's own line-of-sight test is reported beside it, descriptive only (`stop_rule.step_set: plain_mesh`;
the other set is `own_los` in `summary.json`).

(b) **One render passes, the other is not settled.** The passing render's setting is used, as the earlier amendment says
("If only one passes, that render's setting is used"); "only one passes" includes the other being not settled. The code
does this (`stopc_lib.combined_reading`); it does not ask. Both passing, or neither passing with at least one not
settled, still goes to the owner as before.

(c) **The machine's own stop.** The machine stops itself 20 minutes after the work ends (or setup or the run fails),
not at once, so the Mac can copy the results off first (a stopped Vast instance keeps no GPU, so restarting it to copy
off can fail). The hard stop does not move: the timer, the first thing started on the machine, stops it 1.5 h after
create whatever else happens (`rental.end_grace_min: 20`, `rental.stop_after_create_h: 1.5`).

(d) **Parts left out to save disk and time.** Step 2's alignment check (re-rendering its 2 alignment episodes to video
and comparing pixels with route A check 2's videos) is skipped: stop C runs the same export code at the same GN0 and
GN-Bench-Tools pins, where Step 2 found the re-rendered videos byte-identical (Step 2 README, "Alignment"); it would need
route A's reference videos and 2 more scenes on the machine. The export's own gates still run on every episode (one
camera call per frame, the pose check, the heading gate, ear height, frame counts), and stop C's first 12 episodes are
compared with Step 2's committed batch tallies (`summary.json` `batch_check`). The impulse responses and the export
videos are deleted after use (stop C reads neither; both regenerate from the commit). Listening clips are kept for the 12
batch episodes only (`renders.keep_clips_first_n: 12`).

Nothing else in the plan is changed by this amendment.

### 2026-12-05: stop C follow-up, render noise test (PROPOSED, not run; owner's yes needed)

Why: stop C's renders repeat exactly on one host but not across hosts (LOG 2026-12-05 stopc-v1), and the stop rule and S3-9 readings rest on the indirect sound, which RLR draws with 500 indirect rays (SoundSpaces 2.0's setting) and no seed control. Written before any of it is run; the measures and readings are fixed here. Inputs: stop C's saved export poses and inputs (no GPU, no new episode selection): **Step 2's 12 batch episodes** (the first 12 ids of Step 2's order, listed in `config-noise.yaml`; the set the cross-host figure of 568 of 1,169 was counted on, so the two-draw figures compare like for like; agreed by the planning lead, 2026-12-05) and the first 10 picked R1 files (R1-10-test_a-0000 to -0009), indirect on, at commit 5a717b6's code plus the small options below.
- **Arm A (same host, process and order):** render the 12 episodes and 10 files with 1, 12, 21 and 30 workers, and with 21 workers in reversed order. Read: if any two conditions differ, the render depends on process state or scheduling (state kept across contexts inside a process), and that is a candidate for the cross-host difference; if all are bit-identical, scheduling is excluded and the host (CPU or its instruction set) remains the candidate, tested by comparing these files with stop C's when the host's CPU differs from stop C's.
- **Arm B (convergence):** the same files at `indirectRayCount` 500, 2,000 and 8,000 (1x, 4x, 16x; `indirectRayDepth` and every other setting unchanged), each as **two different draws**. The two draws are two arm A conditions that differ, if arm A finds any; if one host gives identical draws whatever we do, the second draw is made by moving the listener 1 mm up at every step and file (a change far below one sample of time difference, 0.003 ms against 0.023 ms, that changes the geometry the rays see; ours; a new code option, reviewed before the rental; that it changes the draw is `speculative`).
- **Measures (fixed now), at each ray count:** per-step side agreement between the two draws, separately on occluded and line-of-sight steps (Step 2's side estimate); the right / wrong / no-cue split of the occluded steps for each draw (Step 2's rule, at least 20 degrees lateral); on the R1 files, the |ILD| difference between the two draws (median and largest) and each draw's median |ILD|.
- **Read, by our rules written before the run** (2026-12-05, before any render; ours, not from a paper; the same numbers are in `src/stopc_noise_analyze.py` as LOW_AGREE, HIGH_AGREE, R1_LARGE_DB, R1_SMALL_DB and `gap_closes`). Paths measure: a_k, the share of the 12 episodes' occluded steps whose side agrees between the two draws at k times 500 rays (occluded by the first draw's ray test), and the gap g_k = 1 - a_k. R1 measure: d_k, the median |ILD| difference between the two draws over the 10 files.
  - **"About as low as across hosts":** a_1 at or below **0.60** (across hosts, on the same 12 episodes: 568 of 1,169, 0.486; 0.60 allows about 0.1 above it). **"Already high at 500 rays":** a_1 at or above **0.90**. In between: "between".
  - **"More rays close the gap":** g_4 < g_1, g_16 < g_4, and g_16 at most **half** of g_1 (the same for d_k on R1). g_1 = 0 reads "no gap".
  - **R1:** d_1 at or above **0.5 dB** is "about as large as across hosts" (main-v1 against stop C: 0.73 dB); at or below **0.1 dB** "small"; read beside the on/off difference (median 3.95 dB on stop C's host). R1 is reported beside the paths reading and does not by itself release S3-9 (S3-9 is a paths reading).
  - **Guard (the planning lead's):** the outcomes below apply only when arm B's two draws differ in their audio. The two draws' audio files are compared by sha256 first; if they are bit-identical at every ray count, or agree on every step (the side) at every ray count, or are bit-identical at 1x, the reading is **"no second draw was obtained"**, not "already high at 500 rays", and S3-9 is not released (`second_draw_obtained`, `s3_9_released` in the analysis).
  - **Stated measure, beside the reading:** the 1x agreement between this host's render and stop C's on the same 12 episodes (occluded side agreement) and 10 R1 files (|ILD| difference, audio), next to Step 2's host against stop C's (568 of 1,169, 0.486) (`stopc_noise_analyze.py crosshost`, RUN-noise.md section 5).
  - **Outcomes.** a_1 at least 0.90: the draw is stable at SoundSpaces 2.0's ray count and the cross-host difference is not ordinary draw noise (arm A's result and the host comparison then decide); **S3-9 is released**: its reading in LOG 2026-12-05 stopc-v1 stands and goes to the owner, and the stop rule stays "not settled" as read. a_1 at most 0.60 and the gap closes: stop C's occluded-step shares and the S3-9 shifts are largely draw noise at 500 rays; S3-9 and the stop rule stay held, and the owner chooses whether to render with more rays (a stated deviation from SoundSpaces 2.0), the smallest tested count with a_k at least 0.90 if there is one. a_1 at most 0.60 and the gap does not close: draw noise that 16 times the rays does not fix; held, the owner decides. a_1 between 0.60 and 0.90: partly draw noise; S3-9 held; the owner decides with the numbers.
- **Time and machine (from measured numbers; the sums are `speculative`):** stop C's per-episode times for these 12 episodes run from 6.3 to 40.5 s on its host (195.6 s in all; `results/stopc-v1/paths/indirect_on/timing.json`), about half on Step 2's host (10.1 s against 20.2 s per episode); R1 about 1.1 s per file; a cue table about 21 s; simulation time taken to scale with the ray count (an upper-side assumption). The 12 episodes render in parallel, one process each on 16 cores, so a paths render takes about its slowest episode (0682_841506_233); with 1 worker it takes the sum. At stop C's speed: arm A about 10 minutes, arm B about 32 (the 16x pair about 22); at Step 2's about 6 and 18. With boot, timer and upload (about 6 minutes), setup (stop C's took 18 minutes, and this one is lighter: no GN0, no torch), the reading and copy-off: **about 0.9 to 1.2 h from create.** If arm A finds the one-worker condition differs, the second draw is serial at every ray count and the 16x draw alone takes about 52 minutes: **about 1.4 to 2.2 h**. **Stop at 3.0 h after create** (RUN-noise.md section 7; 2.5 h left too little slack if the cores are slower than stop C's); the timer stops the machine 20 minutes after the work ends, so the stop is a ceiling, not the expected bill. At 0.1 to 0.2 USD/h, about 0.1 to 0.6 USD at most. Host: Linux x86-64, CPU only, at least 16 effective cores, 16 GB RAM, 20 GB disk, image `ubuntu:22.04` or stop C's. AVX-512 is not needed for arm A (a same-host test); a CPU of another family than stop C's (Intel Xeon E5-2699 v4, AVX2) adds a cross-host comparison with stop C's files at no extra cost.

Nothing else in the plan is changed by this note.

### 2026-12-05: owner decisions on S3-3 and S3-2
**The question and the answer** (planning window, 2026-12-05, passed on by the planning lead): the planning lead recommended "11 blocks and freeze" ("Say '11 and freeze' and the timing test can go"); the owner answered "2. sure sounds good". Nothing had been run or seen for Step 3 at this point (stop A not rented; stops B, C and the noise test are about renders and counts, not about these modules).

**S3-3, changed.** The audio cross-attention goes in **11 of the 30 blocks**, indices {0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 29}, each at full model width (3072), replacing "in every DiT block" (which was ours). From the paper: TalkVerse, arXiv 2512.14938, Sec. 5.1 ("Audio layers are injected sparsely at DiT blocks 3k for k = 0, ..., 9, plus the final block") and its supplement's Table 3 (the same eleven indices on Wan2.2-5B's 30 layers, width 3072); read in `../../literature/survey/2026-12-05-audio-cross-attention-placement-and-size.md` section 1. What we do **not** copy from TalkVerse: its per-layer AdaLayerNorm in each injected block, initialising the audio cross-attention from the text cross-attention weights (Sec. 4.1.4), and LoRA on the feed-forward layers ("for all DiT weights"); so "from the paper" here covers only the block list, the full width, and the LoRA rank and alpha below. Unchanged: the two-layer projector from 768 to the width, the learned position embedding over the 10 tokens, and the placement after the existing text (image+text) cross-attention and before the feed-forward (MultiTalk). **Correction of the zero-init attribution** in S3-3 and the PROPOSED table, where it reads "zero-initialised audio cross-attention (TalkVerse)": TalkVerse's paper states a zero-initialised connection (Sec. 4.1.4), but its released 5B config does not apply it (`zero_init = False`, `wan/configs/wan_s2v_5B.py` line 43, survey file above); MusicInfuser (arXiv 2503.14505, Sec. 4.3, "The output projection is initialized with a zero matrix") states and uses it. We keep the zero-initialised output projection because stop A's step-0 check (item 1) needs the model to equal the released one at step 0. Size by this choice (`computed` from the config, `src/stopa_patch.py` `expected_trainable`): 616,083,456 trainable parameters (LoRA 188,743,680; projector 11,833,344; audio cross-attention 11 x 37,773,312 = 415,506,432), about 2.5 GB per float32 save, against 1,333,776,384 and 5.3 GB with every block.

**S3-2, confirmed and its wording fixed.** LoRA rank 128 on q, k, v, o of the self-attention and of the cross-attention in every block, no feed-forward (240 modules). `lora_alpha` **128, from the paper**: TalkVerse uses LoRA rank 128, alpha 128 (Sec. 4.1.4; survey file above, section 1). The state encoder, action encoder, action decoder and the 3D Scene-to-Token Adapter (the VGGT geometry adapter) are all **frozen**, as are VGGT-Omega, the VAE and the text, image and audio encoders. This is done by our own LoRA injection after the stage 3 load (stop A's start-up hook, `src/stopa_runtime.py`, `src/stopa_patch.py` `install`), in place of the release's deferred switch (`defer_lora_injection=true`), which the stop B amendment named and which would unfreeze the encoders, decoder and adapter (its lines 955 to 962); the hook refuses that switch. Same ordering as the deferred branch: weights loaded first, then LoRA. Config: `config-stopa.yaml` `audio.cross_attn.blocks` and `train_released_lora_extras: false`.

**Effect on stop A's quote:** none on the machine, the stop or the total. The trainable part is about half as large (smaller optimizer state and saves), which can only lower peak memory and save time; the quote stands as approved: A100 80 GB, stop 5 h on the machine, cap under about 7 USD by the owner's yes in the experiment window on 2026-12-05 (about 6 USD at the Texas offer 59431039's 1.147 USD/h). This replaces section 8's "under about 5 USD" for stop A. The 48 GB question (section 8) is still answered only by stop A's peak memory; with this choice the optimizer side is about 9.9 GB (16 bytes per trainable parameter, `speculative` arithmetic) instead of about 21 GB.

### 2026-12-05: stop D design (the owner's yes to the design, relayed by the experiment lead; written before anything of stop D is rendered)

**What had been seen when this was written:** stop C's results (LOG 2026-12-05 stopc-v1: the stop rule not settled at
0.479 and 0.497 of occluded steps with a correct side cue; R1 level cue off/on 2.99) and the render noise test's
(LOG 2026-12-05 noise-v1: a 1 mm listener lift keeps the occluded side in 648 of 1,169 steps; the EPYC host reproduces
Step 2's renders bit for bit, stop C's Intel host does not). **No T1 or reference feature of any path window has been
computed.** The Mac dry run of the code used stop C's and the noise test's saved per-step records with made-up
features (no result; RUN-stopd.md section 0). Code, values and run steps: `src/stopd_*.py`, `config-stopd.yaml`,
`RUN-stopd.md`, `CODE.md` "Stop D". The rental needs its own quote and the owner's yes in the experiment window.

**Unchanged from section 6:** the first 100 ids of Step 2's order (train_seen reference paths, Step 2's pipeline); a
window per kept frame by S3-4, the gain of S3-6 fixed from these windows first and then frozen, T1 binned by S3-5;
beside it `ref/ild_ipd` and `ref/ild`, binned the same way and read by the same probes; SARL's probe as part 1, trained
on the windows of half the scenes and tested on the other half (room-disjoint, seeded), on two-ear, ears-exchanged and
one-channel input; scored on the newest bin and the 10-bin mean against the true side at the window's end, on Step 2's
counted line-of-sight steps; the bars (newest-bin left/right lower bound at least 0.90, ears exchanged flip at least
0.90, one-channel at most 0.60) and section 6's "Read".

**1. The occluded steps, read explicitly (all ours).** Steps: occluded test steps at kept frames (no line of sight by
the plain mesh's ray test, as stop C), with the source at least 20 degrees lateral (Step 2's rule). Measure: left/right
accuracy against the true side, the mean over the three probe seeds per step, with a 95 % interval from a bootstrap
over test scenes (10,000 resamples), for (a) the stop D probe as section 6 trains it (every training window) and
(b) a probe trained only on the occluded windows of the training scenes (any direction); each for T1, `ref/ild_ipd`
and `ref/ild`, on two-ear, ears-exchanged and one-channel input, on the newest bin and the 10-bin mean; beside them
Step 2's first-wavefront estimate on the same steps (share right, no side counted as not right, the same bootstrap);
every figure also split by enclosed source (the source point inside another object's box) or not.
**Reading (superseded by "stop D choices" item 4 and "stop D size and reading")** (for the better of (a) and (b), the one with the higher point estimate, ties to (a); on T1 two-ear):
lower 95 % bound at least **0.70**: "T1 carries the side behind obstacles"; upper bound at most **0.60**: "it does
not; behind obstacles the model has loudness and presence"; otherwise "partly", and the owner decides. **Void** unless
the one-channel left/right of the same probe on the same steps is at most 0.60 (`scoring.occluded_rule.one_channel_test`:
`point`, the point estimate, as part 1's R1 rule reads its one-channel bar; or `upper`, the upper bound; set to
`point` in this commit, **planning chooses before the pull request merges**, see the size note below). Ears exchanged
are reported (the flip share), no bar. Both forms are read and reported; the newest bin is named first
(`headline_form`, ours), the 10-bin mean beside it. **These thresholds are ours, set after stop C's 0.479 and the
noise test were known, before any T1 feature on a path was seen.** Picking the better of two probes on the same test
steps favours the reading slightly (ours; stated).
**Size, estimated from stop C's records before the rule was coded** (98 of the 100 ids render; the other two fail with
Step 2's ear-clipping error in stop C; 63 scenes; 3,885 kept windows): with this commit's split (seed 20261206, the
two-draw scenes forced into the test half): 32 test scenes; **1,104 occluded lateral test steps in 28 scenes** (803
with the source enclosed); 225 line-of-sight lateral test steps in 15 scenes. The interval's half-width depends on how
much a probe's correctness clusters by scene: about 0.03 if steps were independent; **about 0.14 if it clusters as
the first-wavefront estimate's does on these same steps** (445 of 1,104 right, 0.403 [0.267, 0.544] in the dry run);
about 0.23 in the worst case (every scene all right or all wrong). At a half-width near 0.14 "carries" needs a point
near 0.84 and "does not" a point near 0.46, while the more common true side on these steps is 0.61 of them (0.71 on
the line-of-sight steps): "does not" is hard to reach, and an upper-bound one-channel test would void most readings
(a one-channel probe at chance has an upper bound near 0.64). The majority-side share is reported beside every set.
These numbers are for planning's choice above; nothing in the rule was changed for them.

**2. The two-draw subset (descriptive, no bar).** Step 2's 12 batch episodes (the first 12 ids, so already in the
100), rendered twice at 500 rays as the noise test did: draw 1 is the main render, draw 2 the same with the listener
1 mm higher at every step; both windowed, scaled by the one gain of S3-6 (fixed from the main draw) and given to T1
and the references (two-ear). Their 11 scenes go to the probe's **test half**. Measured, on kept steps by draw 1's ray
test, occluded (any direction, and lateral) and line of sight (any, and lateral): the share of probe seeds whose
predicted side is the same for the two draws, for (a) and (b), each feature and both forms; beside it the first-
wavefront estimate's agreement on the same steps, and the noise test's 648 of 1,169 (all its 10 fps occluded steps).
**The saved noise-v1 audio is not enough:** its renders kept no impulse responses (stop C's `keep_brirs: false`), and
its clips start at step 0, while every window of the first 34 kept frames of an episode needs the 10.08 s heard
before step 0 at the start pose (S3-4's pre-roll); so both draws are rendered again on stop D's host (about 1 minute).
On the Mac after copy-off the two draws' clips are compared with noise-v1's `a-w21` and `b-x1-d2` by sha256.

**3. The host check, a standing rule from now on:** "Before any render run, re-render Step 2 episode 0710_841546_440
with the run's settings and compare the sha256 of its _two_ear.wav with the reference
22670415f9cde669c82e16250f1ace664776319ad50bd25ae9b65b98729daa49, which Step 2's host and the noise-v1 host both
produced. A host that does not reproduce it is not used, or its use and the mismatch are stated before any result is
read." In stop D it is the first render step, and a failing host is not used: the run stops and writes a marker
(`HOST_MISMATCH`, `RUN_FAILED`) and the lead destroys the instance (RUN-stopd.md section 4). The reference was checked on
the Mac (2026-12-05, `verified`): Step 2's batch1-v1 and noise-v1's `a-w21` clip both have it; stop C's has 76722527...

**4. Settings:** indirect sound on, the plain mesh (S3-9 is not released), everything else as stop C (Step 2's
`config.yaml` and RLR overrides, 500 indirect rays; stop C's pose export of these ids).

**5. Clarification of S3-4 for training (no change):** in training, each sample gets **one** window ending at the
sample's time t (the observation end, frame t, after its own 0.1 s step as stop A builds it), the same as at inference
(refreshed once per query). Training is not teacher forcing, and per-block windows (block k given the window ending at
t + 8k) would leak future audio into training that inference never has. The code read, at WNM-3D 7fe2d5f, as stop A's
`CODE.md` gives it (merged with PR #167, 269afaa; AH = `wan_flow_matching_action_tf.py`, DiT =
`wan_video_dit_action_casual_chunk.py`, LS = `lerobot_sharded.py`, SV = `scripts/inference/wnm_3d_server.py`): no
`clean_x` is passed (DiT 2240, AH 1400 and 1413); one sample is a clean history of 33 frames spread over [0..t] (LS 217)
and frame t, then 4 noised blocks of video and 8 actions with independent noise levels (AH 1298); block k attends to
the history and to the noisy tokens up to its own end (DiT 925 to 1028); at inference the layout is the same, all 4
blocks denoised together from noise (SV 425 to 447, AH 1898), block 1's actions executed and the model queried again
(AH 2013, SV 508 to 513). So blocks 2 to 4 are predicted futures in training and at inference alike, with no audio after t.

**6. Implementation choices (ours, fixed now; `config-stopd.yaml`):** the window ends after the kept frame's own step
(stop A's `frame_step_end`); the gain from the main draw's windows only, applied to every window of both draws; the
probes trained on two-ear only and scored on all three inputs (part 1's E-S16), one probe per feature and form; both
probes trained for 4,800 optimiser updates (part 1's amended pooled length, 300 epochs of ceil(1,000 / 64) batches,
counted in updates), three seeds; the test half is round(0.5 x the scenes) including the forced ones, the rest drawn by
seed 20261206; a T1 fail is read as "the encoder's" when at least one reference passes on the same form, else "first
the renders'"; the ears-exchanged and one-channel bars of section 6 on point estimates (part 1's R1 choices); an
episode whose render fails with Step 2's ear-clipping error is left out and listed (stop C found 0226_840298_114 and
0810_841216_194 among these ids), any other failure stops the run; the pre-rolled clip after the pre-roll must equal
Step 2's saved clip (checked on the 12 kept clips). The window, bin and gain helpers are stop A's rules restated
(`stopa_audio.py`, merged with PR #167); `test_stopd` checks that they agree.

**Measures and outputs, fixed now** (`summary.json`): per feature, form, probe, step set (line of sight; occluded, all,
enclosed, not enclosed) and input: left/right, flip share, front/back and 36-class accuracy with their intervals; the
section 6 reading per feature and form and its outcome; the occluded reading per feature and form, its headline; the
first-wavefront estimate on the same sets; the two-draw agreements; the level per window after the gain (all, line of
sight, occluded); the gain; the test-step counts and majority-side shares. Front/back and the level are reported without
a bar, as section 6 says.

**7. Time and machine (from measured numbers; the sums are `speculative`; RUN-stopd.md section 7):** one A100 (40 or
80 GB; E1's timings are A100 timings), at least 16 effective cores, at least 32 GB RAM, 100 GB disk, the driver at CUDA
12.8 or higher. About 12,100 encoder inputs (3,885 windows x 3 inputs + 484 second-draw windows) at 0.107 to 0.21 s
each on an A100 (main-v1) is 0.35 to 0.7 h; renders about 0.1 h (stop C: 1,747 s of episode time over these 98
episodes, the slowest 139 s, run in parallel); setup about 0.9 h (the audio environment and the 33.5 GB model). **About
1.8 to 2.2 h from create; stop at 3.25 h.** At about 0.9 to 1.35 USD/h, about 1.6 to 3.0 USD, at most about 4.4 USD at
the stop.

Nothing else in the plan is changed by this amendment.

### 2026-12-05: stop D choices (planning's choices, relayed by the experiment lead; before anything of stop D is rendered)

**When and on what:** made after the size check of the design note above, which used stop C's per-step records only
(no feature and no probe output); all ours; fixed before any T1 feature on a path is seen. They replace, in the design
note: the room-disjoint halves and the forced test scenes (item 1 and 2), the "better of (a) and (b)" and the plain
accuracy of the occluded reading (item 1), the size (section 6's 100 ids), and the time (item 7). Everything else in
that note stands. Code and values: `config-stopd.yaml` (`episodes.first_n`, `split`, `scoring.occluded_rule`),
`src/stopd_lib.py` (`crossfit_folds`, `lr_block`, `occluded_reading`), `src/stopd_analyze.py`, `RUN-stopd.md`.

**1. Width.** (i) Two-fold cross-fitting: the scenes are cut into two folds (seeded, as the halves were); each fold's
windows are scored by the probes trained on the other fold, so every scene is tested once, and the bootstrap runs over
all scenes. The two-draw scenes are scored like any other (each pair by the probes that did not train on its scene).
(ii) The size: enough ids of Step 2's order, in order, that the scene-clustered 95 % half-width of the occluded measure
(balanced accuracy, cross-fitted) is at most about 0.08 under the worst-case assumption (every scene all right or all
wrong), capped at 686 (the whole order). Estimated before the rule was applied (`speculative`: scenes from the order;
steps from stop C's records for the first 200 ids, past them resampled from those episodes; half-widths simulated,
30 draws of 2,000 resamples each):

| ids | scenes | occluded side-on steps (all scored) | half-width, worst case | half-width, clustered as the first-wavefront cue | render + export + encoder time (32 cores, one A100) |
|---|---|---|---|---|---|
| 100 | 63 | 1,972 | 0.17 | 0.08 | about 0.5 to 0.9 h |
| 200 | 78 | 3,792 | 0.15 | 0.08 | about 0.8 to 1.5 h |
| 300 | 87 | about 5,800 | 0.14 | 0.07 | about 1.6 to 2.7 h (with the export and its setup) |
| 500 | 89 | about 9,700 | 0.13 | 0.07 | about 2.4 to 4.2 h |
| 686 | 94 | about 12,900 | 0.12 | 0.07 | about 3.1 to 5.4 h |

Step 2's order holds only 94 scenes, and past 200 ids most new episodes fall in scenes already seen, so the worst-case
width shrinks slowly. **Nothing up to 686 reaches about 0.08 under the worst case; 686 reaches about 0.12, and the
rule's cap applies: `episodes.first_n: 686`.** The three-outcome rule stays as it is, with that width stated. Under
the clustering the first-wavefront cue shows (scene intraclass correlation 0.33 on stop C's records), every size
reaches about 0.08. Check on real records (the Mac dry run at the 192 rendered episodes of the first 200 ids,
cross-fitted): the first-wavefront estimate's balanced accuracy on the occluded side-on steps had a half-width of 0.081.
The thresholds 0.70 and 0.60 are unchanged. Section 6's line-of-sight bars are unchanged and read on the same enlarged,
cross-fitted set, with balanced accuracy beside them. The ids past stop C's 200 pose files are exported on the machine
with Step 2's `export_poses.py` as stop C did, and the run stops unless the export reproduces stop C's 200 files bit
for bit (`poses_check.json`, `EXPORT_MISMATCH`).

**2. The occluded measure** is balanced accuracy: the mean of the left steps' and the right steps' left/right accuracy
(each step the mean over the three probe seeds), so a constant guess scores 0.50 whatever the side imbalance. Plain
accuracy and the majority-side share are reported beside every accuracy. The 0.70 and 0.60 thresholds apply to the
balanced accuracy (`occluded_rule.metric: balanced`; `plain` remains a switch).

**3. One-channel void:** the reading is void unless the one-channel balanced accuracy of the same probe on the same steps
is at most 0.60 on its point estimate (`one_channel_test: point`; `upper` remains a switch); its interval is reported.

**4. Headline probe:** (b), trained on the occluded windows (any direction) of the training fold only; (a) is reported
beside it; there is no "better of the two". Probe (b)'s training set per fold: 2,363 and 3,017 windows in the dry run at
200 ids; about 8,900 per fold at 686 (`speculative`, about 17,900 occluded windows in all). A 36-class probe on that is
sensible: about 250 windows per class on average with the soft labels of part 1, more than part 1's pooled 1,000 items;
the 4,800 updates of 64 are about 35 passes over it.

**5. The two draws** are rendered again on stop D's host and compared with noise-v1's clips by sha256 after copy-off, as
built.

**Time and machine:** at 686 ids, one A100 (40 or 80 GB), at least 32 effective cores (16 work, about 0.4 h longer),
at least 64 GB RAM, 200 GB disk, the driver at CUDA 12.8 or higher: **about 4.5 to 7.6 h from create, stop at 11.5 h** (replaced by "stop D keep and overlap": 4.8 to 8.3 h with the clips kept),
about 4 to 10 USD expected at 0.9 to 1.35 USD/h and at most about 16 USD at the stop; E1 is most of it (about 73,300
inputs). At 100 ids: about 1.8 to 2.2 h, stop at 3.25 h, 16 cores, 100 GB. The quote states the billed rate with the
run's disk, from an offer search made with that disk set (RUN-stopd.md section 1).

Nothing else in the plan is changed by this amendment.

### 2026-12-05: stop D size and reading (planning's decisions, relayed by the experiment lead; before anything of stop D is rendered)

**Size: 686 ids, why.** Step 2's order holds 94 scenes and the scene count saturates past about 200 ids, so the width
cannot go much lower inside Step 2's order; and probe (b) gets about 8,900 training windows per fold at 686 ids instead
of about 1,300 at 100 (`speculative`, from stop C's records). The worst-case half-width of about 0.12 (the table in
"stop D choices") is the **planning figure** only: every reading uses the run's actual scene-clustered bootstrap
interval, and its half-width is reported beside every reading (`half_width` in `summary.json`).

**Reading rule** (balanced accuracy, T1 two-ear, probe (b), newest bin as the headline; 0.70 and 0.60 unchanged; the
middle split written now, in this order): "**carries**" when the lower 95 % bound is at least 0.70; "**does not**" when
the upper bound is at most 0.60; "**partly, above guessing**" when the lower bound is above 0.50 (and not carries);
"**not distinguishable from guessing**" when the interval contains 0.50. The last label also covers "no information":
when the interval is too wide for "does not" to be reachable, a probe at chance lands there. The void rule (one-channel
balanced accuracy, point estimate, at most 0.60) stands. Code: `stopd_lib.occluded_reading` (`guess_level: 0.50`), with
tests. When the upper bound is at most 0.60 and the lower bound is above 0.50, the order gives "does not" (ours, from the
order written above; flagged to the lead).

**Kept for Step 3's build** (RUN-stopd.md section 6b): the per-step records, the windows table and every window's
features after the frozen gain, for all rendered ids of the 686, with the manifest, kept only when the host check passed.
The pre-rolled two-ear clips are about 5.1 GB at 686 ids (7.7 MB per episode, float32); they are behind a switch
(`keep_for_step3.two_ear_clips`, off) until the lead says yes to that copy-off size (replaced by "stop D keep and overlap": the switch is on). What a rebuild would still need is
listed there (the S3-6 gain fixed here, the 1.5 m filter to 510, the ear-clipping failures, the join to the training
frames, and the audio itself if training wants audio).

Nothing else in the plan is changed by this amendment.

### 2026-12-05: stop D keep and overlap (planning's decisions, relayed by the experiment lead; before anything of stop D is rendered)

**The overlap case of the reading rule:** "does not" stays first; when the upper bound is at most 0.60 and the lower
bound is above 0.50, the label is "**does not (weakly above guessing)**" (`does_not_weakly_above_guessing`, in code and
tested). This replaces the "flagged to the lead" sentence of "stop D size and reading".

**Two-ear audio kept:** `keep_for_step3.two_ear_clips` is on. The pre-rolled two-ear clips (about 5.1 GB at 686 ids) are
copied off with the features and records into the main checkout's gitignored `results/stopd-v1/` (about 8.4 GB in all),
and every file is listed in the committed `manifest.sha256` with its size and sha256 (hear-lab STANDARDS, "Results
storage"). Time with the larger copy-off: about 4.8 to 8.3 h from create (`speculative`; the Mac's download speed is not
measured, taken as 2 to 5 MB/s); the 11.5 h stop still fits (1.4 times the upper estimate); about 4.3 to 11.2 USD
expected at 0.9 to 1.35 USD/h, at most about 16 USD at the stop. Disk (200 GB) is unchanged.

Nothing else in the plan is changed by this amendment.
### 2026-12-06: stop A zero-init check: the owner's decision (the owner's "1. yes", planning window, 2026-12-06 00:51Z, relayed by the planning lead, hear-planning; the reading of "equal" and the limit below are the leads' wording, passed on by the experiment lead)

**What happened** (stopa-v1, `results/stopa-v1/zeroinit/`): stop A item 1 as written ("the loss and the first returned action block at step 0 equal the released model's") printed **FAIL**. It stays recorded as FAIL as printed. The released model run twice was bit-identical, so the allowed difference was 0. With stop A's change installed, the loss differed by 1.3e-4, action_loss by 3.6e-5 and dynamics_loss by 1.7e-4. In the first action block, action_pred differed by at most 0.0195 and video_pred by at most 0.0703. `restored_equal` was False. Items 2 to 5 ran after it, on the experiment lead's call.

**Diagnosis** (`zeroinit/diag.json`, `zeroinit/diag_followup.json`; `src/stopa_diag.py`, `src/stopa_diag_followup.py`; same batch and seed as the check):
- **Audio modules alone** (with audio, and installed without an audio context): bit-identical to the released model, in the losses and in the action block.
- **LoRA alone:** the same difference as the full change within one build (caveat below). It first appears at block 0's q/k RMS norms. Their inputs (the q and k outputs) are equal in value, and the weights are bit-equal after add_lora_to_model and the cast back (all 997 parameter and buffer tensors of `P.core_model(head)` (the action head's CausalWanModel: the DiT blocks and the modules it holds, such as the state encoder); same dtype, strides and offset).
- **LoRA disabled** (disable_adapters set): the same numbers as LoRA on, so LoRA's own path adds nothing.
- **Likely cause** (`speculative`: from the code, not a recorded dtype): peft 0.5.0's lora.Linear returns `result.to(previous_dtype)`. Under the release's bf16 autocast the projection input is float32, so the wrapped projections return float32 where nn.Linear returned bf16. WanRMSNorm (`type_as(x) * weight`) then skips one bf16 rounding.
- **DiT in float32** (autocast off around its forward): released and LoRA only give identical losses (action_loss differs by 7.5e-9, the others by 0) and identical block-0 attention outputs. The first diagnostic's own float32 attempt (the whole model in float32) failed at once (the release's VAE kept in bf16; `diag.json`), hence the autocast-off DiT.
- **Run-to-run spread (caveat; no conclusion changes):** every comparison is within one model build (same samples, 0863_841785_212 step 14 and 0863_841785_190 step 9, and seed 1234). Between separate loads, the released model's own bf16 loss shifts: 0.282867 (the first diagnostic's two builds), 0.285114 (follow-up, part b) and 0.290006 (follow-up, part c); action_loss 0.102455, 0.102856, 0.103261. So the LoRA wrapper's gap varies by run, about tenfold in action loss: 3.6e-5 (the check), 3.35e-4 (first diagnostic) and 2.16e-4 (follow-up); action_pred max 0.0195, 0.0176 and 0.0313. "LoRA alone gives the same difference as the full change" holds within the first diagnostic's build (`diag.json`: lora_only, both, both without audio context and both restored equal to the last digit), not against the check's own figures. The load-to-load shift of the released model (about 7e-3 in loss) is much bigger than the wrapper's gap.
- **bf16 action-block difference from the LoRA wrapper:** 0.54 % and 0.95 % of the block's max abs value for action_pred on the two diagnostic builds, and 1.3 % for video_pred.

**Decision.** Zero-init is **accepted**, on the condition that the write-up's review confirms these numbers. For stop A item 1, "equal" is read as:
1. bit-identical with the audio modules alone;
2. identical losses with the DiT in float32 and autocast off;
3. the bf16 difference from the LoRA wrapper reported with its cause.

**Limit** (stated with the decision): there is no float32 action-block comparison. The release's torch.compile hit its recompile limit in the inference path with the float32 DiT.

This is a design decision only. It approves no training. Stop E needs its own quote and the owner's yes. Nothing else in the plan is changed by this note.

### 2026-12-06: stop D run departures (stopd-v1; written after the run, before review; each approved as named)

The run is `RUN-stopd.md` at commit 7687eb4 (PR #176) on Vast.ai instance 64335810, LOG 2026-12-06 stopd-v1. These
three departures from the plan and the RUN are part of every stopd-v1 number:

**(3) Pose check field by field** (the experiment lead's option (a), relayed 2026-12-06 before the resume at 04:26:47Z,
with planning's conditions). The RUN's check compared the exported pose files with stop C's by sha256. All 200 shared files differed,
and only in `render_s`, `reset_s` and `video` (wall-clock times and the video path, which differ on every machine). The
run went on with a field-by-field check: identical key sets, every other field exact, no numeric tolerance, only those
three fields ignored. Result `poses_check.json` (committed): 686 ids, 0 missing, 200 compared, 0 differ. The strict
check's output (`poses_check_strict.json`) and the patched check are kept in `results/stopd-v1/` and its `deviation/`
(local; in `manifest.sha256`). The code fix is on branch hear-lab-stopd-posescheck (aa9ff80, in this PR). On the Mac, the
fixed check run against the copied export gives the same result.

**(4) 0273_840788_1768 excluded for a scene-geometry failure before any audio** (the owner's choice "a", 2026-12-06
05:37Z, relayed by the experiment lead). The main render failed on this one episode with
`ValueError('too many values to unpack (expected 2)')` in `geometry.build_scene_mesh` → `assign_holes_to_walls`
(`hear-lab/src/geometry.py` line 256, `p0, p1 = (... for p in w["location"])`). The scene mesh could not be built, so no
audio was rendered for it. It is the only id of scene 0273_840788 among the 686. The failure rule (`episodes.allowed_failure_text`, ear clipping only) is
amended **for this run only**, and narrowly. Beyond ear clipping, the one failure allowed is this id with exactly that
error text. Any other failure, in the main draw or the second, still stops the run (`deviation/check_failures.py`; it
ran after the main render and after the second draw and passed; the second draw had no failures). The record
`deviation/excluded_episodes.json` (local, in the manifest) holds the traceback, reproduced on the machine, and the counts
below. Excluded ids, by reason and by true side. The true side is computed per exported frame with Step 2's
`source_direction` from the listener pose to the target box centre, the same as the render, with no mesh needed. Line
of sight needs the mesh, so it is not given for these ids:

| reason | episodes | majority side left / right | frames left / right |
|---|---|---|---|
| ear clipping (the planned rule) | 37 | 15 / 22 | 925 / 1,807 |
| scene geometry (this amendment) | 1 | 0 / 1 | 0 / 23 |
| all | 38 | 15 / 23 | 925 / 1,830 |

So 648 of the 686 ids were rendered and read. That is 37 ear-clipping leave-outs (5.4 %), more than the 2 to 4 % that
RUN-stopd.md section 6b expected (`computed`).

**(5) The reading re-run with a higher open-file limit** (accepted by the experiment lead, 2026-12-06 07:32Z, as an
environment fix with no method change). Step 7 started at 06:59:48Z and stopped at about 07:00:05Z (the `RUN_FAILED` marker's stamp) with `OSError: [Errno 24] Too many open
files` in `stopd_analyze.load_draw`, which runs before anything of the reading is written (the traceback in `results/stopd-v1-logs/run-resume2.log`;
`cmd_report` writes only after `report()` returns). On the machine at 07:00:41Z, `report-console.log` was 0 bytes and no
`summary.json` existed (seen by `ls`, not saved; the re-run overwrote that log). A first re-run (07:00:58Z) used the wrong environment and failed at `import torch`, also
before any write (log kept as `deviation/run-resume3-wrong-env.log`). The reading was then run at 07:01:31Z with
`ulimit -n 65536` and the code unchanged. Every step-7 output comes from that run: `summary.json` says
`written_utc` 07:05:49Z, and `split.json`, `predictions.jsonl` and `report-console.log` are stamped 07:05:49Z to
07:05:50Z. The Mac's re-run of the reading gives the same labels and intervals.

Operational notes, not departures from the method: one scene file (a `.ply` of scene 0754_840890) was missing after setup and was
re-fetched by hand, and the console log of that setup resume was lost (wrong redirect order; `setup-resume.log` is empty).

The reading rules, bars and labels are unchanged. Nothing else in the plan is changed by this amendment.

### 2026-12-06: stop E build and outcome check (proposed by the stop E build worker; CONFIRMED by the owner, "yes to the stop e check", experiment window 2026-12-06 19:53Z, with choices (a) to (f) as recommended; planning recommended yes)

Written before anything of stop E runs. Code: `CODE.md` "Stop E"; values: `config-stope.yaml` (`plan_confirmed: pending`
until the owner confirms); how to run: `RUN-stope.md`.

**1. The closed-loop audio clock (ours, from the "simulated time per returned action" finding above, S3-7).** One
executed action is one environment step and one frame; its audio is 0.3 s at the new pose, rendered as three 0.1 s
sub-steps (one RLR simulate each, Step 2's step length and crossfade), all at that pose. Frame 0 is one sub-step at the
start pose after the pre-roll (S3-4, stop A's 101 copies). The window of the query at frame j ends after sub-step 3j,
the same end as stop A's training window of converted frame j (`window_end_sample(3j, ..., frame_step_end)`; tested in
`test_stope.py` to equal stop A's `preroll_clip` sample for sample). The difference from training, stated: there the
two sub-steps before frame j's own are heard at the reference path's in-between poses; in closed loop there is no
in-between pose. E1 runs once per query on that window (the fixed S3-6 gain from stop D, `make_input` two-ear, T1,
10 bins), and the tokens go with the request into stop A's audio branch.

**2. Did Step 1's closed-loop outcomes reproduce across separate loads, or only within one?** Across separate loads,
on one physical host (`verified`, from Step 1's files):
- timing run 1 and timing-r2 were two server launches (launch 20261122T034655Z, crashed after 18 episodes, and
  20261122T041840Z, rerun in full under a new run name) on rental 61899040 (`../2026-11-21-rung1-wnm3d-baseline/LOG.md`
  lines 14, 19, 21, 23): the 18 episodes that finished in both had identical success, SPL, oracle success, distance to
  goal, path length and stop reason (line 25). Recounted 2026-12-06 from the hook's per-episode lines: 17 of 17
  identical; the 18th lost its hook line in the crash of line 19, its GN0 file is the one line 25 counted;
- timing-r2 and the main run were separate rentals (61899040, then 62043528) of the same machine 155837, one H100 SXM
  (line 36: "machine 155837 (the timing machine)"): all 30 shared episodes identical in the same six fields (line 69;
  recounted 30 of 30 on 2026-12-06).
Never tested: another host, another GPU type, or the model with anything installed. Stop A adds that the training
forward's loss is not bit-identical between two loads (the zero-init amendment above). So section 6's "outcomes equal
Step 1's on those ids" would compare an A100 run with an H100 run: a difference there could be the host, not the wiring.

**3. The outcome check (replaces section 6's comparison with Step 1; PROPOSED).** In one rental, on the same 10 ids,
each with its own server load and Step 1's settings unchanged: **R** the released model (no hook); **Z0** stop A's audio
modules alone (zero-init output, no LoRA; stop A found this bit-identical to the release within one model build, line 536
of the zero-init amendment, while the release itself shifts between loads, line 541); **Z** stop A's whole change
at step 0 (LoRA rank 128 with B = 0 and the audio modules, frozen); **R2** a second load of the released model, only if
Z0 differs from R. The rule, fixed before the run (`stope_lib.proposed_rule`, `stope_analyze.py report`):
1. *Plumbing (pass or fail):* all 10 episodes finish in Z0 and in Z; for every query of both, exactly one server row
   with the client's token sha256, received unchanged, consumed by stop A's branch, at a frame index equal to the agent's
   step index, with as many audio frames as video frames since the last query.
2. *Z0 equals R (pass or fail):* all 10 episodes identical in the six fields above (exact). If not, R2 runs. R2
   different from R: item 2 is void (this host does not repeat the released model across loads), reported, and the
   lead decides. R2 equal to R: fail; the audio path, or the render and encoder services sharing the GPU in Z0 only (R and R2 run
   without them; whether that alone can change the outcomes is an untested guess), changes the released computation;
   stop and tell the lead.
3. *Z against R (reported, no bar):* the number of episodes whose success differs and whose any field differs, with
   the cause as stop A named it (the bf16 LoRA path). Alternative for the owner: a bar of at most 2 of 10 differing in
   success.
4. *R against Step 1 on the same ids (reported, no bar):* the A100 against the H100.
5. *Time per episode with audio:* Z0's and Z's wall time per episode (Step 1's hook line) against R's, and the audio
   parts per query (window, E1, request); this replaces the evaluation quote's H100 numbers for the A100.

**4. Episodes.** The first 10 of stop B's development ids (`results/stopb-v1/dev_set_ids.txt`, sha256 in the config)
whose scene builds Step 2's mesh, among the first 20, in their order; an id dropped for Step 2's ear-clipping error is
listed (`picked.json`); any other failure stops the run. Step 1's outcomes on the first 10 ids (`verified`,
`rung1_episodes.jsonl` for the outcomes, the launch's `client.log` for the queries): 7 successes, 106 queries.

**5. Machine and time.** Its own rental (stop A's machine is gone): one A100 80 GB (40 GB does not fit: Step 1's server
alone held 36,851 MiB at most on the H100, and Z adds 616 million parameters, and E1 shares the GPU), at least 32 cores,
64 GB RAM, 200 GB disk, CUDA 12.9 driver. About 2.0 to 3.7 h from create (`speculative`, `RUN-stope.md` section 7; the
A100's forward time against the H100's is an untested guess of 1.5 to 3 times); proposed stop 5.5 h; about 120 to 135 GB
of downloads (`speculative`: stop A's rental was billed for 92.9 GB, plus Step 1's 34 GB of test_unseen scenes), whose price goes into the quote.

**6. For the owner (each with the worker's recommendation):** (a) the rule of item 3, recommended as written, with no bar
on Z; (b) the gain: stop D's `gain.json` once stop D is logged, recommended; (c) R2 only when needed, recommended (it
costs one more server load and pass, about 0.2 to 0.4 h); (d) the A100 80 GB, recommended (the H100 would let R compare with Step 1 on
the same GPU type, at a higher price); (e) R and R2 with the render and encoder services running idle beside them, so
that only the audio path differs from Z0: not recommended by default (more launcher code, and Z0 = R already passes
without it), but it would remove the second cause named in item 3's rule 2; (f) a host with an AMD EPYC CPU, recommended
(stop D's host check passed on an EPYC 7713, stop C's Intel host did not reproduce the reference render; the check runs
after setup, so a failing host costs about 1 h).


### 2026-12-06: stop E run departures (stope-v1; written after the run, before review; each approved as named)

The run is `RUN-stope.md` at commit 83429fb on Vast.ai instance 64455537 (offer 53645770, Poland), LOG 2026-12-06
stope-v1. Each departure was approved by the experiment lead before the run went on (planning's conditions are in each
note). None changes a pass, a server or client setting, the episodes, or the rule of the amendment above; each is part
of every stope-v1 number. Notes, scripts and diffs: `results/stope-v1/deviation/` (local, in `manifest.sha256`).
The causes are fixed in the write-up PR (`RUN-stope.md`, "Known from stope-v1").

**(1) Setup's stop E unit-test line** (option 2, about 20:33Z; `deviation/unit-test-line.txt`). PR #182 confirmed
`config-stope.yaml`, and two tests still asserted the unconfirmed state: `test_stope.Config.test_pending_refused`
("SystemExit not raised", line 537) and `test_stope.Hooks.test_server_hook` (rc "0 != 3", line 503). The setup gate
accepted exactly these two failures at those lines, in 28 tests, and every other test passing. Fix: both tests use a
temporary copy of the config with `plan_confirmed: pending`.

**(2) Conda under `set -u`** (option 1, about 20:51Z; `deviation/departure2.txt`). Setup attempt 1 stopped at 20:45Z
on `conda activate wnm_3d`: wnm_3d's `activate.d/~cuda-nvcc_activate.sh` line 41 reads the unset
`NVCC_PREPEND_FLAGS`. An unbound-variable exit skips the ERR trap, so no SETUP_FAILED marker was written. Finished
before the exit: Step 1's setup stages record, apt, conda, env-wnm and env-bae, `init-run` and the departure 1 note.
The resume ran the remaining lines with each `conda activate` and `conda deactivate` between `set +u` and `set -u`.
Fix: `RUN-stope.md` sections 3 and 4 use `cact` / `cdeact`, which do the same.

**(3) The upstream-files check** (about 21:32Z; `deviation/departure3.txt`). Six of the nine
`upstream.files_sha256` values differed from the files at the pins. Both checkouts were at the pinned commits (WNM-3D
7fe2d5f9, GN0 c9277811) with a clean git status. The cause: the build worker hashed copies that had lost each file's
final newline; sha256 of each copy plus a newline equals the machine's hash. No stop E code reads these values at run
time. Setup's last lines were run by hand. Fix: `config-stope.yaml` holds the machine's hashes (`env/upstream.sha256`).

**(4) Thread caps on the host check** (option 1, about 21:36Z; `deviation/departure4.txt`). Run attempt 1 (21:32:56Z)
stopped at its first step: the render refuses unless OMP, OPENBLAS and MKL_NUM_THREADS are all 1
(`stopc_paths.py` lines 48 and 242 to 244), and section 4 set only OMP_NUM_THREADS. Nothing was rendered. The three caps were
put on the host-check command only (stop D exported all three); attempt 1's files went to
`deviation/attempt1-hostcheck/`. The render service was already capped (`stope_run.sh` line 133); planning's condition
recorded each server's and render service's environment (`env/proc-env-*.txt`). Fix: `RUN-stope.md` section 4.

**(5) `stope_run.sh` line 55** (option 1, about 21:38Z; `deviation/departure5.txt`). Run attempt 2 passed the host
check, the scene check and the pick, then stopped before R's server: `--config` is an option of `stope_analyze.py`'s
top-level parser, not of `check-config`. The machine's copy put `--config` first. An argument check of every call in
the run scripts found no other mismatch (`deviation/argcheck.txt`, 0 BAD). Planning's time gate ran before each server
load (`deviation/timegate.py`). Attempt 2's files went to `deviation/attempt2/`, and the run started again from the
host check (21:41:20Z). Fix: `stope_run.sh` line 55, with a test that runs the line's own arguments.

**(6) R's server outlived its pass** (option 1, about 22:01Z; `deviation/departure6.txt`). After R (10 of 10, 21:57:09Z)
`stope_run.sh`'s cleanup sent TERM to the server's bash wrapper only. torchrun and the server worker (their own process
groups) kept port 8000 and about 31.5 GB of GPU memory, so Z0 refused at once. Step 1's `run_eval.sh` has the same
cleanup. A between-pass check (`deviation/stopcheck-6.sh`) stopped the leftover processes and checked ports 8000,
18601 and 18602 closed and the GPU at or below 100 MiB; `run-resume6.sh` kept R and ran Z0 from 22:03:22Z. Planning's
condition: the listener's pid, start time and STOPE_VARIANT and the server's build lines for each pass
(`env/listener-*.txt`, `env/build-*.txt`); R was confirmed a clean load (`deviation/r-clean-load.txt`).

**(6b) The before-Z check stopped the run script** (option 1, about 22:38Z; `deviation/departure6b.txt`). Z0 finished
(10 of 10, 22:21:47Z) and its server outlived the pass as R's had. The check of (6) sent TERM to the leftover server's
process group, which `run-resume6.sh`, its watchers and the Z0 server shared, so all stopped by signal with no marker.
The lead notes that its own instruction in (6) caused this. The check was changed to signal only the leftover
processes' trees, never itself, its ancestors, the run scripts, the watchers or the timer, and tested with dummy
processes; `run-resume6b.sh` kept R and Z0 and ran Z from 22:40:53Z. Z0's outcomes were read only by the report.

Fix for (6) and (6b): `stope_run.sh`'s cleanup collects each started process's whole tree before any signal, sends
TERM, and KILL after 30 s, so a pass ends with its server gone.

Also, not a departure from the method: the Mac's reading again (`RUN-stope.md` section 5) rewrote `summary.json`, and
the manifest check failed until the machine's copy was put back. Fix: `stope_analyze.py report --summary-out`.

The rule, its items and their bars are unchanged. Nothing else in the plan is changed by this amendment.

### 2026-12-07: audio input and the M2 reading (the owner's two decisions, planning window, relayed by the planning lead; written before anything of training is built, rendered, rented or run)

**What had been seen when this was written:** stops A to E and their results (`README.md`; LOG 2026-12-06 stopa-v1, stopd-v1, stope-v1; the direction's `../../LOG.md`, four entries of 2026-12-06) and the literature note `../../literature/survey/2026-12-06-hand-crafted-binaural-cues-and-spatial-encoder-inputs.md` (PR #180). No model has been trained and no development episode has been run with a trained model. For this amendment nothing was trained, rented or rendered and no result file was read; the only thing run is `src/m2_power.py` on the Mac (arithmetic, no data). Labels as the plan's, with `verified` meaning read in the named file, or computed by the named command, for this amendment. Drafted by a worker of the planning lead. Items marked **OPEN** are the owner's; each gives the options, their consequence and a recommendation.

**Part A. The audio input of the first training run.**

**The decision, verbatim.** Planning asked "(1) the encoder alone, or (2) the encoder plus hand-computed level-and-timing features"; the owner answered "sure 2" (planning window, 2026-12-07, relayed by the planning lead). Before that answer, in the same window, planning had told the owner: "'Hand-computed' means a fixed formula produces them ... When I said 'timing' I meant the phase difference." (planning's words, quoted by the planning lead). Read as: the first training run's audio input is the frozen T1 tokens of S3-5 **plus** the hand-computed level-and-phase features `ref/ild_ipd` that stop D read. "Timing" is carried by the phase difference per band (IPD): no separate time-difference (ITD) feature exists in `ref_frames` and none is added. This changes S3-3's input only; S3-1 to S3-18 and O1 to O8 stand unless said below.

**A1. The features, exactly as stop D computed and binned them** (each `verified` by reading the named lines; the training build calls these functions with these values and does not re-implement them):
- **Window:** the same window as T1 (S3-4): the 10.08 s of two-ear audio ending after the kept frame's own 0.1 s step (`src/stopd_lib.py` `window_end_sample` lines 59 to 67, rule `frame_step_end`; `window_samples` lines 52 to 56; `cut_window` lines 70 to 74; `src/stopd_audio.py` `episode_windows` lines 418 to 421; `config-stopd.yaml` lines 45 to 53). Rendered at 44,100 Hz (`../2026-11-26-step2-audio-check/config.yaml` line 73), so 10.08 x 44,100 = 444,528 samples per window.
- **Level and input form:** the window times stop D's frozen S3-6 gain (`results/stopd-v1/gain.json`; `src/stopd_audio.py` `ref_episode` lines 424 to 446, the gain at lines 431 and 438), then `features.make_input` (`../2026-12-03-encoder-check/src/features.py` lines 65 to 78: `two_ear` as rendered, channel 0 left; `swapped`; `one_channel` = the mean of the ears in both channels).
- **Resampled** to 16 kHz with `scipy.signal.resample_poly` (`features.py` `ref_resample_16k`, lines 561 to 568): 444,528 x 160 / 441 = 161,280 samples.
- **Per frame:** `features.ref_frames` (lines 574 to 587) with the encoder check's `encoders.ref` values (`../2026-12-03-encoder-check/config.yaml` lines 97 to 102): `n_fft` 512, `hop` 160, `n_mels` 64, 16 kHz, `f_max` left at its default (half the sample rate, 8 kHz). Periodic Hann window, centred frames with reflect padding (`stft_frames`, lines 549 to 558); mel filters by the torchaudio slaney / htk formula written in numpy (`mel_fbanks`, lines 533 to 546). Per mel band and frame: ILD = 10 log10((left mel power + 1e-10) / (right mel power + 1e-10)) in dB, left louder positive (`REF_EPS`, line 571); and the cos and sin of the phase difference (left minus right), each averaged over the band's FFT bins with the mel filter weights. Tap `ild_ipd` = [ILD | cos | sin], 3 x 64 = **192 values per frame**; 1 + 161,280 / 160 = 1,009 frames, 100 per second (`frame_rates`, line 598; `config-stopd.yaml` line 61, `ref_rate_hz: 100.0`).
- **Binned** by S3-5's rule with 100 frames per bin (`src/stopd_audio.py` line 433, round(100.0 x 1.0); `src/stopd_lib.py` `bin_frames` lines 108 to 116): the oldest 9 frames dropped, the mean of each run of 100 frames, 10 bins, newest last. Per window: **(10, 192)** float32, beside T1's (10, 768) (25 T1 frames per bin, the oldest 2 dropped). T1 drops the oldest 80 ms of the window and the features the oldest 90 ms, so the two sets of bins line up to within about one reference frame, 10 ms (ours, arithmetic).
- **Not standardised by the feature code.** The probe that read them in stop D was: the encoder check's `readout.Standardizer` (`../2026-12-03-encoder-check/src/readout.py` lines 194 to 205; `config.yaml` line 118, `standardize: train_mean_std`) scales each value by the training fold's mean and standard deviation, with a standard deviation below 1e-8 set to 1 (line 201). See sub-choice S in A2.
- **Environment:** stop D computed the reference features in the `midasheng` environment (`RUN-stopd.md` line 304 activates it before step 5, lines 305 to 307; scipy 1.16.3 pinned at line 229 and in `results/stopd-v1/env/midasheng-pip-freeze.txt` line 40). The build names the environment its features come from.
- **Gain and floor:** ILD and IPD are ratios of the two ears, so the gain changes them only through the 1e-10 power floor in very quiet bands. Occluded windows sit at a median of -74.4 dBFS after the gain (the direction LOG, 2026-12-06 second entry). Whether the floor flattens ILD in their quiet bands is not measured (`speculative`). Training and inference use stop D's gain and floor unchanged, so the input is the one stop D read.
- **What stop D read on them** (`verified` in `README.md` and the direction LOG, 2026-12-06 second entry): on occluded steps `ref/ild_ipd` reaches "carries" in three of its four forms (balanced accuracy 0.738 to 0.759), the newest-bin probe (b) "partly, above guessing"; T1's headline is 0.579.
- **Their own readings, read for this amendment** (`verified`: read-only from the main checkout's `results/stopd-v1/summary.json`, gitignored, not copied). With line of sight, newest bin, probe (a), `scores["ild_ipd/newest/a/los/all/two_ear"].lr` 0.923 [0.902, 0.941]; ears exchanged flips 0.914 (`.../swapped` `flip_share`); one-channel 0.517; so the features pass section 6's line-of-sight bars on the newest bin, as T1 did (`section6["ild_ipd/newest"].passed` true; the 10-bin mean does not, lower bound 0.729). **Two draws** (stop D design, item 2): Step 2's 12 batch episodes rendered twice at 500 rays, draw 2 with the listener 1 mm higher at every step, both scaled by the same gain; the measure is the share of probe seeds whose predicted side is the same for the two draws. On the occluded set (`two_draw.sets.occluded`, n 338): `ild_ipd` newest (a) 0.579, newest (b) 0.546, 10-bin mean (a) 0.698, (b) 0.720; T1 the same four 0.694, 0.663, 0.573, 0.515; the first-wavefront cue 0.509. Reading (`speculative`): on occluded steps the features' side from the newest second changes between two renders of the same step in over 40 % of steps, so what they carry there is partly the render's draw, not only the scene.
- **Training data:** stop D kept every window's features for the ids it rendered of Step 2's order ("stop D size and reading", `keep_for_step3`; 648 of 686), one file per episode named by its episode id (`<scene>_<trajectory>`, the key stop A's `AudioStore` uses), one row per kept frame: `ild_ipd__{two_ear, swapped, one_channel}` of shape (n_kept, 10, 192) under `features/main/ref/` and `t1__{two_ear, swapped, one_channel}` of shape (n_kept, 10, 768) under `features/main/e1/` (shapes `verified` on one file). **The training T1 also comes from stop D's kept arrays** (stop D's frozen gain), not from stop A's tokens, which used stop A's provisional gain (`config-stopa.yaml` line 34). The 510-id training pool of S3-11 comes from Step 2's order; the join to the training frames that "stop D size and reading" lists (one window per kept frame, ending where stop A's `AudioStore` row ends) is to be checked by the build (not checked here), and how many of the 510 are among stop D's 38 left-out ids is counted (not counted here).

**A2. How the features enter the model (OPEN).** Common to every option (ours): the features go into the same audio branch as T1 (S3-3 as decided 2026-12-05: zero-initialised audio cross-attention in blocks {0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 29}, after the text cross-attention); no new cross-attention, no change to LoRA. For reference: width 3072; T1's projector has (768 x 3072 + 3072) + (3072 x 3072 + 3072) + 10 x 3072 = 11,833,344 parameters (`src/stopa_patch.py` `expected_trainable`, line 399); trainable total today 616,083,456 (amendment "owner decisions on S3-3 and S3-2"). Counts below are weights and biases of the named layers (ours, arithmetic).
- **F1, ten extra tokens through one linear layer.** The (10, 192) features go through a linear layer 192 to 3072 plus their own learned position embedding over 10 tokens; each audio cross-attention attends to 20 tokens (T1's 10, then these 10). Added: (192 x 3072 + 3072) + 10 x 3072 = 592,896 + 30,720 = **623,616** (0.10 % of the trainable total). Consequence: the smallest separate path; the model first sees a linear map of the features, the kind of read-out stop D's probe made; T1's path is unchanged, and the code change is a second projector and a longer key and value sequence.
- **F2, ten extra tokens through a projector of S3-3's form.** As F1, but a two-layer MLP like T1's (192 to 3072, tanh GELU, 3072 to 3072) plus its own position embedding. Added: (192 x 3072 + 3072) + (3072 x 3072 + 3072) + 10 x 3072 = 592,896 + 9,440,256 + 30,720 = **10,063,872** (1.63 %). Consequence: both streams get the same form of path, so a weak use of one cannot come from a weaker projector; about 0.16 GB more optimiser state at 16 bytes per trainable parameter (the plan's `speculative` figure of 2026-12-05); the same longer key and value sequence as F1.
- **F3, concatenation per second before the one projector.** Each bin's [T1 768 | features 192] = 960 values go into T1's projector, whose first layer becomes 960 to 3072; still 10 tokens. Added: 192 x 3072 = **589,824** (0.096 %). Consequence: the smallest change to stop A's computation (same token count, same attention); but both inputs share one map from the first layer, so a stream cannot be removed at inference, only zeroed inside each token (A5), and T1's and the features' scales meet in one layer (S matters more).
- **Sub-choice S, scaling of the features (ours; for any option).** (S1) none: the features go in as stop D computed them (ILD in dB, cos and sin in [-1, 1]). (S2) a fixed standardisation: the mean and standard deviation of each of the 192 values over the training pool's intact windows, computed once before training (on the Mac, from the kept arrays), frozen in the config and applied unchanged to every condition (384 fixed numbers, not trained), with `readout.Standardizer`'s guard (a standard deviation below 1e-8 set to 1, line 201, so a constant value stays finite and A3's zero-initialisation condition holds); the same form as the probe that read the features in stop D. T1 stays unscaled either way, as in stop A.
- **What the papers do** (the literature note's lines; nothing beyond them), paper by paper. **SAVN-CE** (line 25): interaural level and phase cues together (sine and cosine of the inter-channel phase difference, the inter-channel level difference) with the mean magnitude, from the two ears' STFT (512 points, hop 160), as its audio input, into one small convolutional encoder (three conv layers, one fully connected), whose embedding is concatenated with the visual, action, pose and goal embeddings; an ablation of these cues was not found in what was read (its supplement was not read, note line 65). **BAT / Spatial-AST** (line 47): the cos and sin of the IPD, weighted by the mel filterbank, beside per-ear mel, four channels into one transformer; no ILD; mean angular error without and with IPD 18.57 and 18.16 degrees (joint training), 21.66 and 17.94 (two-stage). **BiSELD** (line 41): an ITD map and then also an ILD map beside two-ear mel spectrograms; no phase; localisation error 17.3, 11.9 and 4.2 degrees on its test set H; how the maps are combined is not stated in the note. **ELSA** (line 48) and **OmniEcho** (line 49): hand-made ambisonic intensity features (not interaural cues) beside a learned branch (ELSA: a separate intensity-vector branch, concatenated with the omni mel branch and passed through an MLP; OmniEcho: a small first-order-ambisonics encoder beside the language model's own audio encoder, which is frozen in stage 3). **From papers:** the cos and sin of the IPD as the phase form (SAVN-CE, BAT); interaural level difference as an input (SAVN-CE, BiSELD); hand-made spatial features beside a learned or frozen audio branch (ELSA, OmniEcho; ambisonic, not interaural). **Ours:** no paper in the note feeds interaural level and phase beside a frozen pretrained encoder; that combination is ours, as are these exact features (`ref_frames`, the encoder check's E-S6), giving them as tokens to the audio cross-attention of a video diffusion backbone, each option's projector, and S.
- **Recommendation: F2 with S2** (ours, untested): the two streams get the same form of path, each stays removable at inference for A5, and the cost, about 1.6 % more trainable parameters, is small beside the LoRA; S2 because ILD in dB spans a wider range than cos and sin (`speculative`, not read) and the probe that found the side in these features read them standardised.

**A3. Inference conditions, audio dropout and zero-initialisation.**
- **Intact:** T1 and the features both from the two-ear window as rendered.
- **Ears exchanged:** the ears are swapped once, before both: T1 of the swapped window and `ref_frames` of the swapped window (the `make_input(..., "swapped")` route stop D used), so both streams carry the reversed side together. For the features this negates ILD and sin and leaves cos (up to float rounding; follows from `ref_frames`). Swapping one stream alone would give the model two disagreeing sides, an input it never met; not done.
- **Audio off:** unchanged. `present` = 0 multiplies the audio cross-attention's output by zero (`src/stopa_patch.py` `AudioCrossAttention.add_to`, lines 123 to 140), which removes both streams at once because both enter through that branch: the stage 3 model with the trained LoRA, in distribution under O8 (a) as before.
- **One-channel** (optional in S3-13): both from the mean of the ears: the features become ILD 0, sin 0 and cos 1 in every band with filter weight (the two ears are equal), a constant; T1 as before.
- **Audio dropout in training** (O8 (a), 10 %, `drop_audio`, lines 409 to 413): unchanged; `present` = 0 drops the whole branch, both streams together. Dropping one stream alone is not proposed (A5).
- **Zero-initialisation:** holds by construction under F1, F2 and F3: the new parameters feed only the keys and values (F1, F2) or the projector input (F3) of audio cross-attentions whose output projection is zero (`src/stopa_patch.py` lines 106 to 108), so at step 0 the branch adds exactly zero whatever the tokens, given finite inputs (the 1e-10 floor keeps ILD finite). The model at step 0 is then stop A's step-0 model; with the audio modules alone it is the released one, which stop A's diagnosis found bit-identical with T1 only. Arithmetic, not run with the new input (`speculative` until A4's re-check).

**A4. Which stops hold.**
- **Stop D holds unchanged:** it measured these features, on these windows, with this gain; the training input is that measurement's input. What a trained model makes of them no stop shows.
- **Stop A:** item 1 (zero-init) holds by construction (A3) but was measured with T1 only: **re-check** on the new input, by the rule as amended 2026-12-06. Items 2 to 4 (memory per batch, step time, saved size): close, not equal; F2 adds about ten million trainable parameters and ten keys and values per audio cross-attention, and batch 12 peaked at 63.4 GiB allocated of 80 (README); that batch 12 still fits and the step time moves little is `speculative`: **re-check** by a fit test and timed steps. Item 5 (the 8-episode overfit check) ran with T1 only and passed its rule by a hair: **re-check** with the new input, its rule unchanged. Item 6 unchanged.
- **Stop E:** rule 2 (Z0 equals R) follows from zero-initialisation on the same host but was measured with T1 only; rule 1 (plumbing) does not cover the new input: the client must compute the (10, 192) features per query and the server must give them to the branch, which is new code: **re-check** both. Rule 5 (time): one `ref_frames` call per query on the CPU, not timed in the loop; derived from stop D (hear-experiment's figure, checked here against `results/stopd-v1/features/main/ref/features_meta.json`): 176.6 s wall for 25,228 windows x 3 inputs = 75,684 window-inputs on 31 workers, about 176.6 x 31 / 75,684 = 0.07 s of CPU per window-input (both taps), small beside the 0.09 s E1 call and the 5.8 to 6.8 s request (derived, not timed in the loop). Rules 3 and 4 were reported without a bar: no re-check.
- **Free, on the Mac, before any rental** (ours): unit tests that the training rows' features, recomputed on the Mac, equal stop D's kept features for the same windows within a stated tolerance (the Mac's numpy and scipy differ from the machine's, so bit-for-bit is not expected there), that the closed-loop client's per-query features equal `ref_frames` on the same window, the projector shapes and the added counts above, and zero-initialisation on a single block with the new tokens. The bit-for-bit comparison with stop D's kept features belongs on the machine, in R-E (a).
- **OPEN, R-A: stop A's re-checks on the new input** (zero-init, fit at batch 12, 50 timed steps, the overfit check). (a) As the first steps of the training rental, the long run started only if they pass: no second setup; about 1.5 h, about 2 USD at 1.27 to 1.495 USD/h (`speculative`: stop A's sheet gave zero-init and fits about 0.5 h, its timed steps took about 22 s each at batch 12, the overfit check is capped at 0.5 h). (b) Their own rental before the training quote: a second setup and download, of the order of stop A's 8.20 USD invoice (`speculative`). (c) Not re-run: the training would start with no sign that the new input can move the loss. **Pre-written fail action (for (a) and (b)):** if a re-check fails its rule, the logs and outputs are copied off and the instance is destroyed; no machine idles while the owner decides. **Recommendation: (a).**
- **OPEN, R-E: stop E's re-check on the new input** (plumbing and Z0 equals R, with the features sent). (a) As the first pass of the evaluation rental, R and Z0 on stop E's 10 development ids before the evaluation episodes: about 0.5 h, about 0.6 USD at 1.27 USD/h (`speculative`: stop E's 73.9 and 88.2 s per episode; Z0 with the features untimed). (b) Its own rental like stop E (4.684 USD by invoice). (c) The Mac tests above only: plumbing without the model; Z0 equals R untested. **Recommendation: (c) before renting, then (a).**

**For the training quote** (hear-experiment's list, not decided here): the 510-id pool written out as a list, and its overlap with stop D's 38 left-out ids counted; the upload of the kept T1 and reference arrays (two_ear, the pool's ids) to the machine, in the setup time and the download cost; S2's 384 numbers computed on the Mac before renting; under F2 the saved trainable file about 40 MB larger (10,063,872 x 4 bytes, ours, arithmetic); the per-query feature time of about 0.07 s CPU above (derived, not timed in the loop); and the training loader changes (a build item): stop A's `AudioStore` reads the keys `tokens` and `tokens_swapped` from one file per episode (`src/stopa_patch.py` lines 416 to 418, the read at lines 436 to 437), while stop D keeps T1 and the features in two directories (`features/main/e1/`, `features/main/ref/`) under `t1__*` and `ild_ipd__*`.

**A5. Report-only inference ablations.** (i) **Features zeroed:** the projector's feature input set to zero **after** the scaling of S (under S2 that is the training-pool mean of each value; under S1 literal zeros), T1 intact. (ii) **T1 zeroed:** the (10, 768) T1 input set to zero, the features intact. Training never zeroes one stream alone (O8 (a) drops both together), so both inputs are **out of distribution**: reported beside intact as descriptive numbers, **never read against a bar**, and not read as "the model uses stream X", since a drop can come from the unseen input alone (S3-13's caution about audio off). Zero is not a physical value of the raw features (one-channel gives cos 1, raw zero gives cos 0). Under F3 they zero part of each token's input; under F1 and F2 a stream's tokens could instead be left out of the keys and values (ours; not proposed). Not proposed either: dropping each stream alone on a share of training samples, which would put these ablations in distribution but changes what the model learns (ours, untested).
- **OPEN, where they run.** (a) Open loop only, at M0 on the training machine (M0's held-out scenes, the same noise per sample, the action loss): minutes (`speculative`). (b) Also in closed loop on the development set: each is one more 300-episode condition, about 300 x 119.2 s = 9.9 h, about 12.6 USD at 1.27 USD/h (`speculative`, stop E's Z time on an A100). (c) Not run. **Recommendation: (a); (b) only if O1 leaves room after the three S3-13 conditions.**

**Part B. The M2 reading.**

**The decision, verbatim.** Planning wrote "I recommend keeping 300 episodes and writing down now that a miss counts as 'not settled' unless the result clearly rules out a 5-point gain"; the owner answered "2. sure that sounds fine" (planning window, 2026-12-07, relayed by the planning lead). Written now, before any trained model exists:
- The development set stays at **300** episodes (S3-12). **M1 stays primary.** **M2's bar is unchanged:** intact minus ears exchanged at least 5 points of success with McNemar p below 0.05.
- **OPEN, the McNemar form** (it defines the bar, so it is fixed now, before any data). S3-14 does not name it, and near the bar the forms disagree: at n 300, 34 against 19 discordant pairs (15 net, exactly 5 points) gives exact two-sided p 0.053 (miss), chi-square without continuity correction 0.039 (pass) and with it 0.054 (miss) (`verified`: computed for this amendment with python3.11). Options: (a) the exact two-sided (binomial) test, which `m2_power.py` uses; (b) chi-square without correction; (c) with correction. Choosing after the data are in would be a forking path. **Recommendation: (a).**
- **When M2 misses its bar,** it is read "**not settled**", unless it clearly rules out a 5-point gain, read "**no gain of 5 points**". **The planning lead's reading of "clearly rules out a 5-point gain"** (the brief's, not the owner's words): the upper bound of the 95 % scene-bootstrap interval of the paired difference (intact minus ears exchanged) below 5 points (below 0.05). "No gain of 5 points" is not "no gain": a smaller gain, even one with McNemar p below 0.05, can lie inside it; the point difference and the McNemar p are reported beside. A pass is read as before.
- **The interval: the paired bootstrap over development scenes**, the method the plan already uses for paired differences (S3-14: M1's "paired bootstrap 95 % lower bound (over development scenes)", M0's "paired bootstrap 95 % interval (over held-out scenes)"). Why this one: it is the plan's own for paired contrasts, and the 300 episodes sit in 241 scenes (stop B), so resampling scenes keeps the episodes of one scene together, which a per-episode interval would not. Fixed now (ours): per development episode, the difference of success with intact and with ears exchanged (-1, 0 or 1; same id, same inference seed 1140); the statistic is its mean over the episodes; the routine is `src/stopd_lib.py` `lr_block`'s (lines 317 to 318): multinomial scene counts, `np.random.default_rng(20261207).multinomial(S, [1/S] x S, size=10000)` with S the number of scenes, each resample's statistic the count-weighted sum of the scenes' summed differences over the count-weighted number of episodes; the percentile interval with `np.quantile`'s default (linear) interpolation at 0.025 and 0.975 (as `lr_block`, line 325). Not `stopc_lib`'s `bootstrap_indices`, which draws episodes with `rng.integers` and gives a different interval at the same seed. The interval is reported whatever M2's outcome. Stated limit: McNemar treats the 300 pairs as independent; the interval does not.
- **An episode without an outcome in one condition** (a crash or a failed run). The plan has no rule for this. Step 1's plan has a run-level one: a crashed run resumes with the same command (GN0 skips finished episodes, `../2026-11-21-rung1-wnm3d-baseline/PLAN.md` line 19) and "a run that did not finish all N episodes gets no verdict (`incomplete`)" (line 55). **OPEN** (ours): (a) Step 1's rule: resume first; if an episode still has no outcome in a condition, M2 gets no reading; (b) resume first; an episode still without an outcome in either condition is left out of both conditions (so McNemar and the interval stay paired), counted and listed, and M2 is read on the rest. **Recommendation: (b)**, with the count reported beside M2.
- **OPEN: the reading grid, M1 by M2** (planning's proposal, to be confirmed by the owner; it replaces, for M2's labels, how outcomes 2 and 4 after S3-14 are read; their text is not edited):
  - M1 passes, M2 passes: outcome 1, unchanged.
  - **Precedence (the planning lead's reading):** a significant difference the wrong way (intact worse than ears exchanged, exact two-sided McNemar p below 0.05) is read by outcome 5 in every row of this grid, before any cell below.
  - M1 passes, M2 "no gain of 5 points": outcome 2 as written ("the model turns toward the sound, and this does not turn into more arrivals within the step limit"), with the line-of-sight split, **only when the paired difference is not significant either way** (exact McNemar p at least 0.05); with a significant gain below 5 points it reads "the model turns toward the sound; arrivals rise, by a gain smaller than 5 points", not outcome 2 (the planning lead's reading).
  - M1 passes, M2 "not settled": "the model turns toward the sound; whether this turns into more arrivals is not settled at 300 episodes"; outcome 2's "does not turn into more arrivals" is not said.
  - M1 does not pass, M2 passes: no existing outcome covers it; reported as is, "more arrivals with the true direction than with it reversed, without a first-turn effect", not read as outcome 1, and read with the line-of-sight split.
  - M1 does not pass, M2 "no gain of 5 points": outcome 4 as written **only when the paired difference is not significant either way** (exact McNemar p at least 0.05); with a significant gain below 5 points it is reported as is, "a gain smaller than 5 points, without a first-turn effect", and outcome 4's bold sentence is not said (the planning lead's reading).
  - M1 does not pass, M2 "not settled": "no sign at the first turn that the model uses the sound's direction; whether arrivals differ is not settled at 300 episodes"; outcome 4's bold sentence is not said on M2's account; its list of reasons applies.
  - **In the two "not settled" cells (the planning lead's reading; the confirmed sentences are not changed):** when the exact McNemar p is below 0.05 with an observed gain below 5 points and the interval's upper bound at or above 5 points, the report says "a significant gain, observed below 5 points" beside the cell's sentence.
  - Outcome 5's first clause ("intact worse than ears exchanged") and outcome 3's "ears exchanged is close to intact on M1 and M2" are read on this same contrast (corrected: an earlier line here said they were on other contrasts); outcome 5 takes precedence as above. Flagged, not redefined: outcome 3's "close to intact" does not say whether an M2 that reads "not settled" (or a significant gain below 5 points) counts as close; and its "by M2's bar" for the in-distribution condition meets the audio-off point below.
  - Step 4: the plan says Step 3 is a go or no-go for Step 4 (S3-12; section 7, "One training seed reads as a go or no-go for Step 4") but does not say which outcomes are a go, so the two new cells change no written go rule.
- **Not extended here:** intact against audio off, which O8 (a) gives the same bar; whether its miss gets the same two labels is open for the lead.

**M2 power** (`verified`: computed by `/opt/homebrew/bin/python3.11 m2_power.py`, run in `src/`; tests `/opt/homebrew/bin/python3.11 -m unittest test_m2_power`, 13 pass, including an exact rational check of the enumeration at n 30 and a second route through the discordant count). Exact enumeration over the trinomial of (intact-only successes, exchanged-only successes, rest) with cell probabilities ((s + d) / 2, (s - d) / 2, 1 - s), s the discordant share and d the true difference; a pass is an observed difference of at least 5 points and an exact two-sided McNemar p below 0.05; the smallest d is searched in steps of 0.005 up to s:

```
P(M2 passes) = P(observed intact minus ears exchanged >= 5 points AND exact two-sided McNemar p < 0.05),
exact over the trinomial (intact-only, exchanged-only, rest); independent pairs assumed.
share = discordant share; d = true difference; n/a = d above the share (impossible).

n    net pairs  share  d=0.05    d=0.075   d=0.1     d=0.15    smallest d with P>=0.80
300         15   0.10     0.532     0.937     0.999       n/a     0.065
300         15   0.20     0.445     0.808     0.973     1.000     0.075
300         15   0.30     0.315     0.626     0.874     0.998     0.095
300         15   0.40     0.247     0.503     0.761     0.984     0.105
369         19   0.10     0.493     0.943     1.000       n/a     0.065
369         19   0.20     0.493     0.860     0.987     1.000     0.070
369         19   0.30     0.382     0.724     0.934     1.000     0.085
369         19   0.40     0.301     0.597     0.847     0.996     0.095
```

- **Assumption:** independent pairs (as the exact McNemar test assumes); scene clustering is not modelled.
- **Cross-check:** planning's separate computation (n 300, share 0.20, d 0.075: 0.808; n 300, share 0.10, d 0.05: 0.532; smallest d at n 300: 0.065, 0.075, 0.095, 0.105) is reproduced to the third decimal.
- At n 369 with a share of 0.10 and d 0.05 the pass chance is lower than at 300 (0.493 against 0.532) because the 5-point bar needs 19 net pairs at 369 (18.45 rounded up) and 15 at 300.
- **Reading (`speculative`):** the discordant share of a trained model's intact against ears-exchanged runs is unknown; stop E's Z against R differed in success on 1 of 10 episodes, a different contrast. If the share is 0.20 or more, M2 passes with a chance of at least 0.80 at 300 only when the true gain is 7.5 points or more.
- **How often a miss can read "no gain of 5 points"** (`speculative`: a normal approximation with independent pairs, not computed by the script): with no true gain, the 95 % half-width of the paired difference is about 1.96 x sqrt(s / 300): about 3.6 points at a share of 0.10, 5.1 at 0.20 and 6.2 at 0.30. So with no gain a miss reads "not settled" about half the time at a share of 0.20, and mostly from a share of about 0.25 up; the scene bootstrap is wider if outcomes cluster by scene.

**OPEN for the owner, from this amendment:** A2 (F1, F2 or F3, and S1 or S2; recommended F2 with S2); R-A (recommended (a), with its fail action); R-E (recommended (c) then (a)); A5's place (recommended (a), (b) only if O1 leaves room); the McNemar form (recommended exact two-sided); an episode without an outcome (recommended (b)); the M1 by M2 reading grid (planning's proposal); and, for the lead, whether intact against audio off gets Part B's two labels. Each rental still needs its own quote and the owner's yes in the experiment window.

**The owner's answers (planning window, 2026-12-07, relayed by the planning lead).** Recorded after the OPEN items above were written; their text above is not rewritten. No model had been trained and nothing had been rented for this amendment when the owner answered.

Planning's question, verbatim, as the owner saw it:

> 1. **How the measurements enter the model:** ten extra tokens through their own adapter, shaped like the encoder's, with fixed rescaling.
> 2. **Rechecks with the new input:** free Mac tests first, then the paid ones as the first steps of the training and evaluation rentals (roughly $3 in total, a rough guess). If one fails, the machine is copied off and destroyed.
> 3. **"Which input did the work" tests:** the quick version only, unless the budget has room for the full one.
> 4. **Audio-on versus audio-off:** gets the same "not settled" reading.
> 5. **The statistical test:** fix the exact form now.
> 6. **The two "not settled" sentences** from my last message.
> 7. **New: an episode that crashes in one condition.** Rerun it first. If it still has no result, drop it from both conditions and report how many were dropped. The alternative is to refuse to read the success measure at all if even one episode is missing, which seems too strict.
>
> "Yes to all" works, or tell me which numbers you'd change.

The two sentences item 6 refers to, verbatim, as the owner saw them: "First-turn measure passes, success measure not settled: 'the model turns toward the sound; whether that leads to more arrivals is not settled at 300 episodes.'" and "First-turn measure fails, success measure not settled: 'no sign at the first turn that the model uses the sound's direction; whether arrivals differ is not settled.' We would not say 'the model does not use the sound' in that case."

Before answering, the owner had been told by planning that the combination of interaural level and phase beside a frozen pretrained encoder is ours and not from a paper, and that out of sight the features' newest-second side changes between two renders in over 40 % of steps (as relayed by the planning lead).

**The owner's answer, verbatim:** "yes to all is fine".

**The planning lead's reading of it, item by item** (the planning lead's reading, as relayed):
1. A2: **F2 with S2**, confirmed.
2. **R-A (a)** with its fail action, and **R-E (c) then (a)**, confirmed as the plan. This is **not** a rental approval: each rental still needs its own quote and the owner's yes in the experiment window.
3. **A5 (a)**; (b) only if O1 leaves room, and then on its own yes.
4. Intact against audio off, where O8 (a) gives it a bar, gets Part B's two labels ("not settled" and "no gain of 5 points"), confirmed; "both labels" is the planning lead's reading of "the same 'not settled' reading". Also the planning lead's reading: the exact two-sided McNemar form, the scene bootstrap as fixed above (with audio off in place of ears exchanged) and the missing-episode rule (b) carry over to intact against audio off.
5. The McNemar form is the **exact two-sided** test, confirmed.
6. The two "not settled" cells of the M1 by M2 grid, confirmed **in the wording the owner saw (quoted above), which governs**. The differences in the grid cells are the planning lead's edits: "this turns into" against "that leads to" in the first sentence; "at 300 episodes" added to the second; and "its list of reasons applies". The cells the owner was not shown, (M1 does not pass, M2 passes) and the mapping of the two "no gain of 5 points" cells onto outcomes 2 and 4, stay the planning lead's reading, not the owner's answer. Outcome 3's flagged ambiguity stays flagged, not decided.
7. An episode without an outcome in one condition: **(b)**, resume first, else left out of both conditions, counted and listed, confirmed.

**Status of the OPEN list above:** confirmed: A2 (F2 with S2), R-A (a) with its fail action, R-E (c) then (a), A5's place (a), the McNemar form (exact two-sided), an episode without an outcome ((b)), the two "not settled" cells of the reading grid (in the owner's wording), and intact against audio off getting Part B's labels. **The planning lead's reading, not yet put to the owner, to be put to the owner before any training result is read:** the cell (M1 does not pass, M2 passes); the two "no gain of 5 points" cells with their significance conditions; the outcome 5 precedence; and the "significant gain, observed below 5 points" sentence beside the "not settled" cells. Still open: outcome 3's wording and the money cap O1, which is asked with the training quote.

Nothing else in the plan is changed by this amendment.

### 2026-12-07: training build notes (hear-experiment; Mac only; written before anything of training is rented or run)

**What had been seen when this was written:** stops A to E and their results, and the amendment above. For this note nothing was trained, rented or rendered. Run on the Mac: `src/train_data.py` (the pool, the splits, S2's numbers, the store, the recompute check), the unit tests of the build, the closed-loop feature check on one kept episode, and arithmetic on stop A's saved overfit losses (`results/stopa-v1/overfit_losses/losses.jsonl`, main checkout). Labels as the plan's; `verified` = read in the named file or computed by the named command for this note. Items marked **OPEN** are the owner's.

**1. The training pool and stop D's left-out ids** (`verified`: `results/train-inputs-v2/counts.json`). The S3-11 pool is 510 ids (282 visible starts, 228 not visible), reproducing stop B. **28 of the 510 are among stop D's 38 left-out ids** (19 visible, 9 not visible), so 482 ids have kept features. **20 of those are too short for the release's converter** (found by the review of PR #186): it drops a video with fewer than 9 frames at stride 3 (`min_output_frames` 9; route A check 2, `../2026-11-20-route-a-checks/LOG.md` 2026-11-21, deviation 4: its two dropped renders have 22 frames, the shortest kept 25), and these 20 have 7 or 8 kept frames in stop D's count (15 visible, 5 not visible). How sure the rule is (the re-check of PR #186 counted route A's renders with ffprobe): the 25-frame render printed `frames=9`, which fits kept frames = one in three counted from the first (9 for 25, 8 for 22 to 24) and no other rounding, and stop D's kept count is that same number for all 482 ids; 10 of the 20 have 23 or 24 frames, a length no route A render had, so their exclusion rests on that reading and not on a render of that length. If the converter keeps a different number than 462, the data block's count check stops the run before training (about 1 to 1.5 h in), it cannot pass silently. **462 ids remain** (248 visible, 214 not visible), in **72 scenes** (`results/train-inputs-v2/counts.json`). The training data is these 462; the 28 are not rendered again (their render failed in stop D: Step 2's ear-clipping error, or for 0273_840788_1768 the scene-geometry error). The id lists are local, as stop B's `dev_set_ids.txt` (their sha256 in `counts.json`).

**2. The store** (`verified`: `results/train-inputs-v2/store_meta.json`, `manifest.sha256`). One file per id with `tokens`, `tokens_swapped` (n, 10, 768) from stop D's `t1__two_ear`, `t1__swapped` and `feats`, `feats_swapped` (n, 10, 192) from `ild_ipd__two_ear`, `ild_ipd__swapped`, copied bit for bit (reloaded and compared); n equals stop D's kept-frame count for every id; every value finite. 462 files, 16,715 windows, 1,284,186,012 bytes. The join to the converted frames (row count equal to the converted episode length) can only be checked on the machine, after the conversion: `stopa_measure.py preflight` does it for every sampled episode before any training step.

**3. M0's held-out scenes: the rule, and the share (OPEN).** Rule (ours; planning's agreement, inside S3-14's "a seeded 10 % of its scenes"): the scenes of the 462 ids, sorted; k = floor(share x scenes + 0.5); `numpy.random.default_rng(20261207).choice(scenes, k, replace=False)`; every episode of a held-out scene is held out. Both shares are built (`train_data.py splitrun`; `results/train-split-v2-h10/counts.json`, `results/train-split-v2-h20/counts.json`, `verified`):
- **10 % (S3-14 as written):** 7 held-out scenes, 44 episodes, 1,454 windows (18 visible, 26 not); trained on 418 episodes in 65 scenes, 15,261 windows (230 visible, 188 not).
- **20 %:** 14 held-out scenes, 85 episodes, 3,547 windows (45 visible, 40 not); trained on 377 episodes in 58 scenes, 13,168 windows (203 visible, 174 not). The same seed's 14 scenes need not contain the 7.
- **Why it is asked** (item 5's arithmetic): M0's interval is a bootstrap over held-out scenes, and with 7 scenes it leaves 0 out almost only when 6 or 7 of the 7 agree in sign. Consequence of 20 %: 41 fewer trained episodes (about 10 % of the data). **Planning's recommendation: 20 %**, asked of the owner by planning; `train.split` (h10 or h20) stays `pending` in `config-train.yaml` until the answer, and that one value picks the id lists, S2's numbers and M0's sample count together (`splits` in the config).

**4. S2's 384 numbers: a stated departure** (planning's agreement, told to the owner). The amendment says "over the training pool's intact windows". They are computed over **the trained ids of the chosen split only** (every window, each of its 10 bins; population standard deviation, as `readout.Standardizer`), so that M0's held-out inputs do not set the scaling. Per split (`verified`, the two `counts.json`): 10 %: 152,610 rows, std of ILD 0.32 to 2.93 dB, of cos 0.096 to 0.354, of sin 0.059 to 0.307; 20 %: 131,680 rows, 0.33 to 2.92, 0.086 to 0.347, 0.056 to 0.286. No standard deviation is below 1e-8 in either, so the guard changes nothing. Files: `src/train_feature_stats_h10.json` and `src/train_feature_stats_h20.json`; each records the sha256 of the trained-id list it was computed over, and the model refuses a file whose list is not the run's.

**5. M0's sample count** (S3-14 fixes none). The only paired losses we have are stop A's overfit read-out: 8 episodes x 8 samples, the same noise per sample, one scene, an overfit model, so their transfer to the trained model is `speculative`. From them (`verified`, computed for this note): intact minus ears exchanged in the action loss has mean -3.3e-6 and per-sample standard deviation 3.8e-5 (1.7 % of the mean action loss, 0.0022; the two conditions correlate 0.9999); the episode means spread 8.2e-6, less than sampling alone gives (1.4e-5), so no episode-level spread is visible; intact minus audio off has mean -2.6e-4, standard deviation 8.1e-4. At that per-sample spread the standard error of the mean over N samples is 3.8e-5 / sqrt(N): 2.0e-6 at N = 352, so a 95 % half-width of about 4e-6, 0.18 % of that action loss; 1.0e-6 and 2e-6 at 1,454. **What this count can and cannot settle** (corrected after the review of PR #186, which pointed out that the first wording compared the standard error with the loss and not with an effect): a mean difference of about 0.2 % of the action loss or more, if the held-out scenes agree; not a smaller one. The only intact minus ears-exchanged difference seen so far (-3.3e-6, from a model that had barely trained) is itself inside that half-width, so it says nothing about the size to expect; audio off moved the loss by 12 %. Every window instead of 8 frames would halve the half-width at about four times the forwards. **Beside that, the number of held-out scenes limits M0** (item 3), and more frames do not help there. Time (`verified` in `results/stopa-v1/steps.log`; the per-forward split is ours): 192 loss forwards took 11.1 min with the model load, about 2.0 to 3.5 s per forward, one sample each.
- **Fixed now, per share** (ours; planning's agreement): every held-out episode; evenly spaced kept frames, **8 per episode at 10 %** (44 x 8 = 352 samples) or **4 per episode at 20 %** (85 x 4 = 340); **1 noise draw**; the same noise and timestep per sample in every condition; conditions intact, ears exchanged, audio off, and A5's two report-only ones. 1,760 or 1,700 forwards, about 1.0 to 1.7 h on the training machine (`speculative`: stop A's per-forward time).
- **A5 (a) is not "minutes":** its two conditions are 704 or 680 of those forwards, about 25 to 40 min (`speculative`, same basis). Its cost is in the training quote.
- The interval: the routine the amendment above fixes for M2 (`stopd_lib.lr_block`'s: multinomial scene counts, 10,000 resamples, seed 20261207, `np.quantile` at 0.025 and 0.975), over held-out scenes, on the per-sample paired difference of the action loss (`src/train_m0.py`).

**6. R-A's overfit re-check: which episodes (OPEN, the owner's; asked by planning).** None of stop A's 8 overfit episodes is among stop D's rendered ids (0 of 8 in `results/stopd-v1/main_ids.txt`; 4 of stop A's 46 are in Step 2's order; `verified`), so the store has no features for them. Options: (a) **8 episodes drawn from the trained ids** of the chosen split (`sorted(numpy.random.default_rng(20261207).choice(len(train_ids), 8, replace=False))`; never from M0's held-out scenes; `overfit_ids.txt` in each split's folder: at 10 %, 8 ids in 8 scenes, 2 visible; at 20 %, 8 ids in 8 scenes, 2 visible), features from the store, the rule unchanged. Consequence: not like for like with stop A's result (other episodes, several scenes instead of one, stop D's gain). (b) stop A's 8, rendered and encoded again on the training machine: RLR, the encoder environment and its 33.5 GB model, and the host check, for a like-for-like comparison. **Recommendation: (a).** `overfit.episodes_file` stays `pending` until the answer (`split` = option (a)).

**7. The free Mac checks of A4** (`verified`; reports in `results/train-inputs-v2/recheck.json` and `results/train-closedloop-check-v1/`, main checkout).
- The features recomputed on the Mac from stop D's kept two-ear clips, with stop D's own `ref_episode`, equal the kept arrays **exactly** for the 3 ids checked (the first, middle and last trained id; largest difference 0.0). The asserted tolerance is 1e-4 absolute (ours, set before the comparison was read). The bit-for-bit check on the machine stays R-E (a)'s.
- The closed-loop encoder service's per-query feature path (without E1) on every window of one trained id (16 windows, two-ear and ears exchanged): all 32 rows bit-identical to the kept arrays.
- **The per-query feature time is not confirmed:** that Mac check took about 0.53 s per call (alone; 1.1 s beside other work), against the 0.07 s of CPU that the amendment above derived from stop D's 31-worker run (derived, never timed alone). It is timed on the machine in R-E (a) (`t_ref_s` per query); at 0.5 s it would add about 8 % to a 6 s request (`speculative`).
- On the made-up model: zero-initialisation with the 20 tokens (bit-identical to no audio at step 0, ILD-sized values included), the counts (10,063,872 added, 626,147,328 trainable in all), the standardisation and its guard, A5's two conditions, the store format and its preflight, the save and strict load round trip, the wire and its hash checks, and that a config without `audio.features` is stop A's and stop E's code unchanged (`src/test_train_model.py`, `src/test_train_closedloop.py`, and stop A's and stop E's tests, unchanged).

**8. The zero-init re-check's float32 tolerance** (planning's value, 2026-12-07, told to the owner; fixed before any run). In the rule as amended 2026-12-06, part 2, "identical losses with the DiT in float32 and autocast off" is read as **each loss's relative difference at most 1e-6**, the observed differences reported beside it. Basis: the accepted amendment already lists stop A's 7.5e-9 in action_loss (7.2e-8 relative) under "identical", so this puts a number on the accepted reading and does not relax it; 1e-6 is float32 rounding size and 100 to 1,000 times below the bf16 wrapper gap (1e-4 to 1e-3). If the re-check exceeds it, R-A's fail action applies (copy off, destroy); it is not loosened on the machine.

**9. No resume after a crash** (hear-experiment's call; stated in the quote). The trainable weights are saved about every hour of training (`save.every_steps`), but no optimizer state, schedule position or sampler state is saved, and the release's trainer code is not on the Mac to show a resume correct. A crash during training means starting again from step 0, on its own yes.

**Still the owner's, with the training quote:** the held-out share (item 3), the overfit episodes (item 6), `sampling.mode` (as they come, or visible and not-visible starts rebalanced), the number of steps and the money cap O1. Nothing in this note approves a rental.

### 2026-12-07: training run values (the owner's words in the experiment window; written before the rental; nothing of training seen)

**The owner's words, verbatim** (experiment window, 2026-12-07, about 21:15Z), to the five numbered asks (merge PR #186; the held-out share; the overfit re-check's episodes; rebalancing; the length and cap): "1. merge 186 2. yeah sure 20% is fine 3. yeah new ones is fine 4. yeah leave it as it comes 5. price seems fine". Item 5 named no length and was not taken as a yes to a rental. Asked again ("Should I rent now for the two-pass run? ... about 20 hours ... the machine stops itself at 22 hours ... at most about 29 USD"; "yes" = rent it, "one pass" = the shorter run), the owner's words: "yeah rent it".

**Values set in one commit** (`config-train.yaml`):
- `train.split: h20` (14 held-out scenes, 85 episodes; 377 trained, 13,168 windows).
- `overfit.episodes_file: split` (item 6's option (a): the 8 ids drawn from the trained ids of h20).
- `sampling.mode: as_they_come` (the trained ids are 203 visible and 174 not visible).
- `train.max_steps: 2200` (hear-experiment's reading of "the two-pass run" for the chosen split: 2 x 13,168 / 12 = 2,195 steps, rounded up; the quote's round figure of 2,400 was written before the split was chosen; `speculative` that one pass of the release's sampler is the window count over the batch). At stop A's 22.225 s per step this is 13.6 h.
- `machine.stop_hours: 22` (the quote's stop). The training guard needs the steps, M0's 120 min and the 30 min reserve before it: at stop A's step time training may start up to 5.9 h after create, at a step 10 % slower up to 4.5 h (about 3 h expected).

**The quote** (read-only search 2026-12-07 21:16Z; account HEAR Lab, credit 207.40 USD, no instance): Vast.ai offer 53645770, one A100 SXM4 80 GB, 32 cores, 126 GB RAM, Poland, reliability 0.998 (stop E's host), 200 GB disk, 1.27 USD/h billed with the disk; download about 65 to 80 GB at 0.0133 USD/GB (`speculative`), about 1 USD; expected about 18.5 to 20 h; at most about 29 USD at the 22 h stop. If the offer is gone: the next A100 80 GB with at least 32 cores and reliability at least 0.99 at or under that price (the owner's standing rule of 2026-12-04), named to the owner.

**Image (ours; RUN-train.md had no create line):** `nvidia/cuda:12.9.1-devel-ubuntu22.04`, the image stop E ran on this host (sshd came up; the wnm_3d environment ran). Both environments bring their own CUDA toolkit by conda.

### 2026-12-08: train-v1 run departures (written after the run, before review; hear-experiment's own calls, none asked first)

The run is `RUN-train.md` on Vast.ai instance 64649510 (offer 53645770, Poland), LOG 2026-12-07/08 and 2026-12-08 train-v1. None changes the model, the data, the config values, a rule or a threshold; each is part of every train-v1 number.

**(1) Setup repair on the same instance** (2026-12-07 about 21:27Z to 21:33Z; `results/train-v1/deviation/departure-1-setup.txt`, first attempt's logs in `blocks/attempt1/`). The first setup, at commit aedaea0, failed 6 min in: `conda install` inside an activated environment re-ran an activation script under `set -u`, and in the bae environment (block `env_gn0`) the solver replaced CPython by a GraalPy build to take a new openssl. Fixed in commit 594055f (scripts only: `cconda`; bae's python and openssl held at stop D's versions), after a dry-run solve on the machine. The run sheet says the install part is not re-runnable and the instance is destroyed; instead the half-built environments were removed and `main.sh` started again from setup on the same instance, with the same stop time and cap. The machine ran commit 594055f; its `config-train.yaml` is identical to aedaea0's.

**(2) A stop for the copy-off restart** (2026-12-08 20:23Z). The instance had stopped itself after the grace, so it was started again as section 9 says. The sheet arms no stop for that restart; one was added (`endstep.sh` with a stop one hour ahead, its log in `/workspace/tr`, outside the run folder). The instance existed 3 min after the restart.

**(3) Two files of section 9's commit list stay local.** The scan found 14 held-out scene ids in `m0/m0.json` and 8 episode ids in `overfit_losses/losses_summary.json`; `results/.gitignore` keeps id-bearing files out of git. Their numbers are in the LOG; the files are in the main checkout's `results/train-v1/`, in `manifest.sha256`.

**Notes, not departures:** the pose export took 64 min against the sheet's 28 (`speculative` estimate); the manifest check's "differs" list also holds `blocks/main-2.log` and `endstep.log`, written after the manifest like `steps.log`.

### 2026-12-08: the M1 by M2 reading grid, the owner's answer to the planning lead's readings (planning window, relayed by the planning lead; written before any M1 or M2 number exists)

Append only: no line above is edited. The status line of the amendment "2026-12-07: audio input and the M2 reading" lists four items as "**The planning lead's reading, not yet put to the owner, to be put to the owner before any training result is read**". This note supersedes that sentence for three of them only, the three the owner was shown (items 1 to 3 below). The fourth, the sentence "a significant gain, observed below 5 points" beside the two "not settled" cells, was not shown to the owner as its own item and **still waits for the owner**.

**State when the owner answered** (2026-12-08, about 20:22Z). No M1 or M2 number exists: the planning lead knows of no quote, rental or run of a closed-loop evaluation of a trained model. The planning lead had seen no result of the first training run (`train-v1`): no M0 number, and no report since about 2026-12-08 00:45Z. As the experiment specialist reported, not checked by planning (`recalled`): that run was rented on 2026-12-07 and was scheduled to end on 2026-12-08 before the owner answered; whether it did was not known to planning. The grid is about M1 and M2 only; M0's rule (S3-12, S3-14) is not touched.

**Planning's question, verbatim, as the owner saw it** (planning window, 2026-12-07 about 21:17Z; repeated by reference on 2026-12-08 about 00:52Z, "yes or no to the three reading rules from my last message. I recommend yes to all three"):

> While that trains I still need a yes or no from you here on the three reading rules, since they have to be fixed before we look at any result. I recommend yes to all three:
>
> 1. If the model does clearly worse with correct ears than with swapped ears, that counts as "audio hurts", whatever else the numbers say.
> 2. If correct ears help by a real but small amount (under 5 points of success rate), we report it as "a gain smaller than 5 points", not as a pass.
> 3. If the first-turn measure misses but the success measure passes, we report exactly that mix and don't call it a pass or a fail.

**The owner's answer, verbatim:** "yes to all is fine".

**The planning lead's reading of it, item by item** (as relayed). In each item the first sentence is what the owner's seen words carry; what follows "The planning lead's mapping" is the planning lead's and not the owner's words. Where the owner's wording and the grid's differ, the owner's governs.
1. **Confirmed by the owner:** when intact does clearly worse than ears exchanged, the result is read as the audio harming, before any other reading. The planning lead's mapping: "clearly worse" is the grid's "exact two-sided McNemar p below 0.05" on M2's contrast; "audio hurts" is outcome 5's "the audio branch harms"; "whatever else the numbers say" is the grid's precedence line (outcome 5 is read in every row, before any other cell).
2. **Confirmed by the owner:** a real gain under 5 points of success is reported as "a gain smaller than 5 points" and is not a pass of M2. The planning lead's mapping: "real" is exact two-sided McNemar p below 0.05; the rule is applied in the two "no gain of 5 points" cells, with the grid's wording there ("the model turns toward the sound; arrivals rise, by a gain smaller than 5 points" when M1 passes; "a gain smaller than 5 points, without a first-turn effect" when M1 does not); in those cells outcome 2 and outcome 4's bold sentence are then not said, so outcomes 2 and 4 are read there only when the paired difference is not significant either way. Limiting the label to those two cells is the planning lead's choice: in the two "not settled" cells the label stays "not settled", and the sentence the planning lead proposed beside it ("a significant gain, observed below 5 points", when the exact McNemar p is below 0.05, the observed gain is below 5 points and the interval's upper bound is at or above 5 points) is the item that still waits for the owner.
3. **Confirmed by the owner:** when M1 does not pass and M2 passes, that mix is reported as it is and is called neither a pass nor a fail. The planning lead's mapping: the grid's cell (M1 does not pass, M2 passes), "more arrivals with the true direction than with it reversed, without a first-turn effect", not read as outcome 1; the grid's "read with the line-of-sight split" is the planning lead's addition, not shown to the owner.

**Still flagged, not decided:** outcome 3's "close to intact" (whether an M2 that reads "not settled", or a significant gain below 5 points, counts as close). This note does not extend the grid to intact against audio off beyond what the 2026-12-07 amendment says, and it writes no go rule for Step 4.

Nothing else in the plan is changed by this note.

### 2026-12-10: two post hoc checks after train-v1 (planning's direction of 2026-12-10, relayed by the planning lead, hear-planning; written before either is computed; Mac only, nothing rented)

**Why:** planning's two-track proposal to the owner (track A: get the navigation model to use the sound; track B: harden stop D's encoder finding so it can carry a smaller paper if A has no effect by about 2027-01-15). Both checks are **post hoc and exploratory**. They change no gate, rule or label already printed (M0's S3-14 reading and stop D's labels stand as printed). Code: `src/posthoc_m0_split.py` (check 1) and `src/posthoc_stopd_mlp.py` (check 2), committed with this note before either is run. Outputs: `results/posthoc-m0-split-v1/` and `results/posthoc-stopd-mlp-v1/` (main checkout, gitignored; the summaries hold no ids and are committed after a scan). Labels as the plan's; "ours" = chosen by hear-experiment for this note.

**What had been seen when this was written:** for check 1, the M0 numbers in LOG 2026-12-08 (the gate, the condition means, and the post hoc description of the one sample 0383_840202_348 at dataset index 3283, step 17: 88.6 % of the summed intact minus ears-exchanged difference; the median per-sample difference; the per-scene means). No split by line of sight, direction or turning has been computed. For check 2, stop D's printed readings (LOG 2026-12-06). **No non-linear probe output on stop D's arrays has been computed or seen.**

**Check 1: where the small M0 difference lives (track A; description only, no pass or fail).**
- Data: `results/train-v1/m0/losses.jsonl` (340 samples x 5 conditions, the action loss). Per sample the paired differences intact minus ears exchanged and intact minus audio off (as `train_m0.differences`).
- Join (ours): sample (episode, step) to stop D's main-draw window row (`results/stopd-v1/windows/main/windows.jsonl`, episode_id and k = step). The store row for a dataset step is the kept-frame index k (`stopa_patch.AudioStore.tokens(dataset, trajectory, step)`; stop D's kept frame k is render frame 3k). Fields: `los` (line of sight by stop C's plain-mesh ray test), `lateral_deg`, `azimuth_deg`, `distance_m`, `enclosed`. Every one of the 340 samples must join, and the joined row's `frame` must equal 3·step, or the check stops and says so.
- The reference action's net yaw (ours; derived from the exported poses, not from the converted action tensors, which were on the training machine only): the loss covers 4 blocks of 8 actions, one per converted frame (`conf.yaml` of train-v1: `num_action_per_block: 8`, `max_chunk_size: 4`, `action_frame_stride: 1`; `inferred` that the 4 blocks span 32 converted frames). Net yaw = the unwrapped change of `world_yaw_deg` in `results/stopd-v1/export/poses/<id>.json` from render frame 3·step to render frame 3·min(step + 32, n_kept − 1) (the sum of the per-frame changes, each wrapped to [−180, 180)). This is the **net** turn (a left-then-right path nets near 0); the total turning (the sum of the absolute per-frame changes) is reported per sample beside it. **Turns** when |net yaw| ≥ 15 degrees (ours). The same over block 1 only (step + 8) is reported beside. Samples whose 32-frame span runs past the episode's last kept frame (where `allow_padding_at_end` pads) are counted and flagged. The release smooths actions (`nav_smooth_window: 7`); the raw pose yaw is not smoothed (stated limit).
- Splits, each reported alone: (a) line of sight against out of sight (`los`, any direction); (b) how far the source is off the median plane, |lateral_deg| in [0, 20), [20, 45), [45, 90] (20 is Step 2's lateral rule; 45 ours); (c) the reference action turns against does not.
- Per cell: samples, episodes and scenes; the mean difference with a 95 % interval from `train_m0.scene_bootstrap` (multinomial scene counts, 10,000 resamples, seed 20261207, as M0); the median; the share of negative samples; the largest-magnitude sample's difference divided by the cell's signed sum, with that sum beside it (the share is large or negative when the sum is near 0 or of the other sign). Every cell **with and without** the sample 0383_840202_348 step 17. A cell with fewer than 3 scenes gets no interval. No bar, no label, no pass or fail.
- What the one sample is: its five conditions' action and dynamics losses, its joined fields, net yaw (full span and block 1), its step against the episode's kept-frame count and whether its span is padded, its visible or not-visible start is not reported (`results/train-split-v2-h20/` and `results/stopb-v1/` hold only aggregate counts; checked by the review of PR #200), and the per-sample differences of the other three samples of its episode.

**Check 2: does a stronger read-out change stop D's occluded reading? (track B)**
- Data, steps, folds and labels exactly as stop D (`stopd_analyze.report`'s): `results/stopd-v1` main draw; two-fold cross-fitting over scenes, seed 20261206; occluded steps = no line of sight and |lateral| ≥ 20 degrees (12,454 test steps in 82 scenes in stop D); true side from `azimuth_deg`; probes trained on two-ear and scored on two-ear, ears exchanged and one-channel input; features T1, `ref/ild_ipd`, `ref/ild`; forms newest bin (headline) and 10-bin mean; probe training sets (b) occluded windows of the training fold, any direction (headline), and (a) every window (beside); scores by `stopd_lib.lr_block` (balanced accuracy, scene bootstrap, 10,000 resamples, seed 20261206); labels by `stopd_lib.occluded_reading` with stop D's rule unchanged (0.70, 0.60, 0.50, the one-channel void at 0.60 on the point).
- **The probe (what is from a paper and what is ours).** From ELSA (arXiv 2409.11369, survey note `literature/survey/2026-12-04-frozen-encoder-spatial-readouts-precedent.md` section 1): a two-layer MLP read-out on frozen embeddings. From SARL (via stop D, unchanged): 36 azimuth classes with Gaussian soft labels (sigma 10 degrees), cross-entropy, Adam at lr 1e-4 with cosine decay, three seeds; features standardised by the training fold. Ours: the hidden width **64** with ReLU (ELSA reports a 32,768-parameter MLP; its widths are not in the survey note, so 64 is ours), no dropout or weight decay, 4,800 updates of batch 64 (stop D's count), the same seeds (0, 1, 2) and seeding (`torch.manual_seed(seed)` before the layers are made). Only the layer changes: everything else is `readout.AzimuthProbe` as stop D ran it.
- **The linear probe is re-run beside it with stop D's code** (same process, same arrays) as a pipeline check: its T1 headline (point and both interval ends) must equal stop D's `summary.json` (`lr` key `t1/newest/b/occluded/all/two_ear`, balanced; printed 0.579 [0.546, 0.609]) within 1e-6, or the check is "not readable" and stops; a failed gate is reported as it is and the tolerance is not changed afterwards (review of PR #200, must-fix 2). Interpreter, fixed now: `/private/tmp/claude-501/s/505337267111/scratchpad/venv-train/bin/python` (torch 2.7.1, numpy 2.2.6, CPU, arm64; another session's scratchpad venv, used read-only). `summary.json` was written on the rental (torch 2.4.0+cu124); the 2026-12-06 Mac re-run (`stopd-v1-logs/summary-mac.json`) matched it to 9 decimals, but which interpreter it used is not recorded; the re-run's figures are compared with `summary-mac.json` beside, without a gate.
- Paired contrasts (ours), on the same steps with the same scene resamples (one multinomial draw, seed 20261206, 10,000), balanced accuracy, two-ear, newest, probe (b): **C1** MLP T1 minus linear T1; **C2** MLP `ild_ipd` minus MLP T1; **C3** MLP `ild` minus MLP T1 (beside).
- **Reading (written now, before any MLP output; on T1 two-ear, newest bin, probe (b), balanced accuracy):**
  1. **Not readable** if the linear re-run does not reproduce stop D's headline (above), or if the MLP on `ild_ipd` (same cell) has a point estimate below the linear `ild_ipd`'s lower bound in stop D's `summary.json` (printed 0.691; then the MLP reads worse than a linear probe on a feature known to hold the side, so it is taken as under-trained, not as evidence).
  2. **Void** if the MLP T1 one-channel balanced point estimate is above 0.60 (stop D's void rule).
  3. **"T1 holds the side non-linearly"** if the MLP T1 label is "carries" (lower bound ≥ 0.70).
  4. **"It does not: a stronger read-out leaves the gap"** if the MLP T1 label is not "carries" and C2's lower bound is above 0.
  5. **"Unsettled"** otherwise (not "carries", and C2's interval reaches 0 or below: the MLP brings T1 close to the level-and-phase features without reaching 0.70).
  Readings 4 and 5 also need **C1's upper bound to be at least 0**; if C1's whole interval lies below 0, the label is **"not readable (the MLP under-reads T1)"**, checked after the void rule and before reading 3 (review of PR #200, must-fix 1).
  The MLP T1 label itself (stop D's five labels), C1 with its interval (whether the MLP reads more than the linear) and every other cell are reported beside, with no bar. Per-probe training accuracy is reported (a capacity check, no bar).
- Limits stated now: one hidden width, one learning rate and one update count; a larger or longer MLP could read more. Reading 4 says only that this probe does not close the gap.

Nothing else in the plan is changed by this amendment.

### 2026-12-10: targeted open-loop test of train-v1 at decision steps (planning's direction on the owner's "yes", planning window, relayed by hear-planning; written before any loss on these steps is computed; nothing rented)

**What it is:** a NEW test, with its own rule, of train-v1's final saved weights (`results/train-v1/runs/train/model.safetensors`, sha256 a7b4e4f9...c4ca; nothing retrained) on the steps of the 85 held-out episodes (split h20, 14 scenes) where the sound's direction should decide the turn. M0's printed reading ("null at this size") stands unchanged. Post hoc in its motivation (check 1's one turn-around sample, n = 1), pre-specified in its rule.

**What had been seen when this was written:** M0's per-sample losses and check 1 (LOG 2026-12-10). The set counts below (geometry only, computed on the Mac 2026-12-10 21:00Z by the selection code before this note; no loss on any of these steps exists). Planning's floor guess was **10 scenes**; the decision set has **9**; the test goes ahead on planning's word (2026-12-10) with the counts known and no loss computed on these steps.

**1. Samples, by geometry alone** (`src/targeted_sets.py`, committed with this note; its output `results/targeted-sets-v1/`: the step list is local (ids), `counts.json` and `manifest.sha256` committed). Every kept step k of every held-out episode, joined to stop D's main-draw window (frame = 3k) and the exported poses, with check 1's definitions unchanged: line of sight = `los`; lateral = `lateral_deg`; the reference's net yaw = the unwrapped change of `world_yaw_deg` from render frame 3k to 3·min(k + 32, last kept frame); block 1 padded when k + 8 is past the last kept frame. M0's 340 samples are kept out of both sets.
- **Decision set:** out of sight, |lateral| ≥ 45 degrees, |net yaw over 32 frames| ≥ 15 degrees, block 1 not padded: **544 steps, 34 episodes, 9 scenes.**
- **Control set:** line of sight, |lateral| < 20 degrees, |net yaw over 32 frames| < 15 degrees: **208 steps, 21 episodes, 9 scenes.**
- Beside: M0's own scored samples that meet the same definitions (42 decision, 24 control), reported from `results/train-v1/m0/losses.jsonl` as they are, not re-scored. The block-1-yaw variants are not used.

**2. The measurement** (as M0, `stopa_measure.py losses`): the train-v1 final weights; one noise draw per sample, the same noise and timestep in every condition (seed + dataset index, M0's rule; the index is that of this run's converted dataset of the 85 held-out ids, so a sample's noise is not M0's); conditions intact, ears exchanged, audio off, level-and-phase zeroed, encoder stream zeroed; the action loss (dynamics loss beside). The machine's GPU model is the training run's (A100 SXM4 80 GB); a different model is named before any result is read.

**3. Primary and its reading (decision set; intact minus ears exchanged, action loss).** The mean over samples with a 95 % interval from `train_m0.scene_bootstrap` (multinomial scene counts, 10,000 resamples, seed 20261207). Two robustness checks, fixed now: (i) **one sample**: the interval again without the single most influential sample (the one whose removal moves the mean furthest toward 0: the most negative difference when the mean is below 0); (ii) **one scene**: the mean of the remaining samples with each of the 9 scenes left out in turn. Read in this order:
1. The interval contains 0: **"no effect shown at decision steps"**.
2. The interval lies above 0: **"the intact audio raises the action loss at decision steps"**.
3. The interval lies below 0, but without the most influential sample its upper end is at or above 0: **"rests on one sample"**.
4. The interval lies below 0, also without that sample, but some leave-one-scene-out mean is at or above 0: **"rests on one scene"**.
5. The interval lies below 0, also without that sample, and every leave-one-scene-out mean is below 0: **"at decision steps the model uses the sound's direction (open loop, held-out scenes of our run, which the released model trained on)"**; only this reading lets the closed-loop evaluation be asked for (its own quote and yes).
Reported beside every reading: the per-scene means and how many of the 9 are below 0; the median; the share of negative samples; the largest sample's share of the summed difference. The **control set** is read by the same five steps and reported, with no consequence. Beside, no bar: intact minus off, minus level-and-phase zeroed, minus encoder stream zeroed, on both sets.

**4. Secondary (open loop, M1's form; descriptive, no bar):** on the decision set, the first action block sampled by the release's inference procedure (`stopa_measure`'s `action_block`, state reset, the fixed inference seed of `measure.seed` + index), intact and ears exchanged. Per sample, the block's net yaw (the sum of its 8 dyaw values); reported: the share of samples whose net yaw has the sign of the source's side (left = azimuth above 0), intact against exchanged, with scene-bootstrap intervals, and the paired difference. **Sign check before it is read:** the reference action block's summed dyaw (from the converted dataset) must agree in sign with the poses' net yaw over the same 8 frames on at least 95 % of the decision samples whose |poses' net yaw| is at least 5 degrees; otherwise the secondary is "not readable" (the sign convention is not confirmed). Included only if the owner says yes to the quote with it (see the quote).

**5. Run sheet:** `RUN-targeted.md` and its blocks (reusing the training run's setup, data and finish blocks for the 85 held-out ids; no training); dry-run on the Mac command by command before any quote is acted on. Raw outputs: `results/targeted-v1/` (local; summaries without ids and the manifest committed).

Nothing else in the plan is changed by this amendment.

### 2026-12-10: targeted test, build choices (hear-experiment; written before anything is rented or any loss on these steps is computed)

Code and run sheet: `RUN-targeted.md`, `config-targeted.yaml`, `src/targeted_blocks/`, `src/targeted_read.py`, `src/test_targeted.py`, and `stopa_measure.py` (`losses --pick listed`, `actions`, `preflight --ids-file`). Choices, each fixed now:
1. **The index map is the eval-mode one** (each listed (episode, step) maps to its first index); **the image transforms are M0's training-mode ones** (`targeted.transforms: train`), so a sample's inputs are built as M0's were. The item is built once per sample and every condition is scored on that same item, so the paired differences are not affected by the transforms' randomness.
2. **train-v1's action normalisation** (`results/train-v1/runs/train/action_normalization.json`, sha256 2363314a...932c) is applied, not one computed from the 85 held-out ids; both are recorded.
3. **Inference noise for the secondary:** the release draws it from a fixed head seed (1140); `actions` sets that seed to measure.seed + index per sample and restores it after.
4. **dyaw is in radians per step**; its sign convention is not confirmed from the local code (the file that sets it is not in the local copy). The PLAN's sign check (item 4 of the amendment above) is the only test of it and decides whether the secondary is readable.
5. **Machine:** one A100 SXM4 80 GB (the training run's GPU model). Setup reuses the training run's blocks unchanged (it downloads all 72 scenes, a few GB more than the 9 needed).
6. **Not changed:** the five readings, the sets, the bootstrap and its seed.

### 2026-12-12: one retraining with a fixed instruction that does not name the goal (train-fs1), gated by the targeted test (planning's direction on the owner's yes to the retraining proposal, planning window, relayed by hear-planning; written before anything of it is built, rented or run)

Append only: no line above is edited. **State when written:** train-v1 and its targeted test (targeted-v1, LOG 2026-12-11, step 5 on the decision set) are done and read; no closed-loop number of any trained model exists; nothing of this retraining is built, rented or run. **Not approved:** this note is the plan; the build (config, overrides, tests, run sheet, Mac dry run) follows by its own reviewed PR, and the rental needs the owner's own words in the experiment window on the quote below.

**Planning's direction, as relayed** (hear-planning, 2026-12-12): one retraining with one change from train-v1, the text instruction replaced by a fixed sentence that does not name the goal object or room, at training and at inference time; same recipe, same steps, same start (the released stage 3 checkpoint), one seed; gated by the decision-step test with the targeted-v1 rules fixed before the run; if it passes, the closed-loop evaluation (M1, M2) on that model; train-v1's closed-loop evaluation stays on hold and its weights are kept.

**Why** (planning's reading; `speculative` here): with the goal named in the text, the model can find the target from the words and the view, and the sound adds little (targeted-v1: a small, consistent effect; the turn toward the source's side mostly survives exchanged ears, LOG 2026-12-11). With a sentence that names nothing, the sound is the only signal that says which object is the goal.

**F1. The change, and how it is made (from the release's code; the switch is the release's, the use is ours).** The release's training transform already has the switch: `WNM3DTransform` (`gammanav/vln/model/wnm_3d/transform/wnm_3d_cotrain.py` at the pinned commit 7fe2d5f, lines 133 to 138 and 219 to 244) replaces the episode's instruction by `default_instruction` whenever `always_use_default_instruction` is true; unlike `language_dropout_prob`, that line is not limited to training (line 237), so it applies in evaluation mode as well. train-v1 ran it as released: `default_instruction: Perform the default behavior.`, `language_dropout_prob: 0.0`, `always_use_default_instruction: false`, `formalize_language` absent (the class default, false) (`results/train-v1/runs/train/experiment_cfg/conf.yaml` lines 171 to 180, `verified`). The release's inference server builds its transform from the `experiment_cfg/conf.yaml` of the model folder it is given (`gammanav/vln/model/wnm_3d/inference_policy.py` lines 60 to 62 and 112 to 118; `scripts/inference/wnm_3d_server.py` lines 4 to 7; `_extract_language`, lines 527 to 538, reads GN-Bench's text, which the transform then replaces when the switch is on). **But our closed-loop server is given the stage 3 release folder** and loads only our trained file on top (`results/stope-v1/runs/*/launch_*/server_argv.txt`; `src/stope_server.py` lines 7 to 12 and 26 to 28; `config-eval.yaml` line 27; found by the PR review), so its transform comes from the release's `conf.yaml`, switch off: **as built, closed loop would give train-fs1 GN-Bench's goal-naming instruction.** The evaluation build therefore sets the two fields on the policy's `WNM3DTransform` in our server hook (`stope_server_hook`), from the evaluation config, before the first request. Our open-loop measures compose the configuration from the launcher (`stopa_measure.py` `Harness`, lines 583 to 614), so they get it once the override is in their composition. No other path carries text to the model (review of PR #211: transform to `text` to collate to `encode_prompt`; the negative prompt for CFG is a fixed string; no cached text embedding).
- **The sentence:** `Go to the sound.` (planning's example, capitalised and with a full stop like the release's own default; it names no object, class or room, and no direction). Alternative: the release's own `Perform the default behavior.` (names nothing, but says nothing about sound). **Recommendation: `Go to the sound.`**
- **How:** two Hydra overrides of the release's own fields on every `WNM3DTransform` in the composed configuration (train-v1's `conf.yaml` holds four: lines 171, 390, 485, 571), `always_use_default_instruction=true` and `default_instruction='Go to the sound.'`, passed to the trainer and to every measure; no line of the release is edited. Checks written now, all refuse the run: (i) before training, the composed configuration has the two values on all four; (ii) after training, the saved `conf.yaml` has them on all four; (iii) a machine unit test with the release's code: the transform built from the saved `conf.yaml` returns `Go to the sound.` for a held-out sample whose own instruction names an object, in training and in evaluation mode; (iv) in the targeted test, the composed measure configuration has the two values; (v) in closed loop (its own build, later), the running server, sent a request whose instruction names an object, logs the text it passes on as `Go to the sound.`, before the first episode.
- **Everything else as train-v1** (`config-train.yaml`, sha256 9173522d...7a02): start (stage 3 release at 5b8c08dd), data and split (h20, the same 85 held-out ids), audio input (T1 plus ILD/IPD, F2, S2), LoRA and audio modules, drop rate 0.10 with drop seed 20261205 (O8 (a)), batch 12, 2,200 steps, learning rate, seed 0, saves, M0 settings. With the same seeds the sample order and the audio-off draws are the same as train-v1's, so the two runs differ only by the text (and GPU non-determinism). A new config file (`config-train-fs1.yaml`) differs from `config-train.yaml` only by the sentence and the run name; a test checks that.

**F2. Episode filter: none added.** The question was whether the source sounds through the whole episode. It does by construction: S3-8's telephone is looped from a seeded offset and never stops, with a 10.08 s pre-roll at the start pose (section 4, S3-4), and every training window comes from stop D's kept renders after S3-9, S3-10 and stop D's exclusions (`train_data.py` lines 250 to 264, `verified`). What a fixed sentence does change: in episodes where the target is never in acoustic line of sight (Step 2: 7 of 12; behind obstacles the cue agreed with the true side in 383 of 1,169 steps), the model gets little goal information from anything, and learns to act without it. A filter to episodes with some line of sight would be a second change from train-v1 and would shrink the pool (count unknown; a stop B style count on the Mac would give it). **Recommendation: no filter** (one change, as directed); the consequence is named in the readings. **For the owner:** say if you want the count first.

**F3. The comparison arms.**
- **On the same model, as S3-13:** intact, ears exchanged, audio off (in distribution, O8 (a): the branch was dropped on 10 % of training samples). With the fixed sentence these read differently: intact against ears exchanged is still "uses the direction" (M1 primary, M2 bar unchanged); intact against audio off now reads "the sound carries the goal at all", since with audio off the model has nothing that names the goal, and audio off itself shows what the model does from the view alone: walking where targets usually are, in rooms of the kind it trained in. So on one model, the "learned where things usually are" alternative is measured by audio off, and "uses the sound" is intact against both.
- **A matched run without audio (same sentence; O3), not needed for the gate or for M1 and M2's readings above, needed for a claim of benefit.** The audio-off condition is a model trained mostly with audio and asked to act without it; a model trained only without audio would put all its training into the view, so it is the fair "no sound" model for "a model with sound reaches out-of-sight targets more often than one trained the same way without it" (`../../STANDARDS.md` Methods; decision `001`; O3, which deferred it to Step 4). How (ours): the same config with the audio drop rate at 1.0, so the audio modules get no gradient and stay at their zero start (a check after training: unchanged from their initial values), which is the stage 3 model plus a LoRA trained on the same samples, sentence and steps. **Recommendation: not now.** Run it if and when a claim of benefit is wanted (Step 4), or now if the owner wants the closed-loop table to carry it; quoted separately below so the owner can choose.

**F4. What changes meaning under the new instruction** (ours; nothing below is re-run):
- **Step 1's numbers are no longer a baseline.** The released model's success (55.0 on 1,000; 52.2 not visible at start; Step 1) was earned with the goal named. They stay as context only.
- **S3-1's degradation check is dropped for this model.** It compared the adapted model with audio off against the released model on the same ids (5 points, McNemar); with a sentence that names nothing, audio off is expected far below the released model by design, so a gap there says nothing about damage from the fine-tune. No replacement is proposed; train-v1 (same recipe, named goal) remains the model that check fits, if its closed loop is ever run.
- **M2, intact against audio off:** the bar is unchanged (5 points, exact McNemar, in distribution under O8 (a)), its reading changes from "the sound adds to the named goal" to "the sound carries the goal". A large gap here is expected if the model uses the sound at all; this contrast no longer separates presence from direction (intact against ears exchanged does that, as before).
- **Outcome 3** (direction not used, presence or loudness used): unchanged in form; it now also covers a model that follows the loudness gradient toward the source.
- **Outcome 4's last threat** (the pool overlaps the released model's training data, so vision may already fit these paths): weaker, not gone. The released model learned these rooms with the goal named; with the fixed sentence the view still shows the room but not which of its objects is the goal (`speculative`).
- **M0 is no longer the gate for this model.** S3-14 makes M0 the gate (null: closed loop not asked for); for train-fs1 the targeted test replaces it (F5) and M0 is reported only, with its rule's wording, no consequence. The targeted test keeps its measures and rules; the effect is read on the new model only. train-v1's figures are reported beside, not compared with a bar (different instruction).
- **Unchanged:** the development set (S3-12), M1's definition and bar, M2's bars and the M1 by M2 grid (2026-12-08), the inference seed 1140, the 300 episodes and their power (2026-12-07).

**F5. The gate (fixed now).** After training, on the same machine: M0 as in train-v1 (reported, no consequence), then the targeted test exactly as PLAN amendment "2026-12-10: targeted open-loop test of train-v1 at decision steps" items 1 to 4 and its build choices ("2026-12-10: targeted test, build choices"), with the frozen step list `results/targeted-sets-v1/steps.jsonl` (sha256 258d25fe...6c04; the 85 held-out ids are the same) and the secondary included, on the new model's final weights instead of train-v1's. **On the training machine, targeted-v1's data block runs first** (the dataset converted from the 85 held-out ids only, as targeted-v1 indexed it; the noise is seed + index, so a dataset of all 462 ids would give other draws). The training guard counts the training, M0, this data block, the targeted losses, the secondary and the reserve before training starts, so a slow host refuses before training instead of stopping mid-gate. Its readings 1 to 5 keep their wording with "the model" meaning train-fs1. **Only reading 5 lets the closed-loop evaluation be asked for** (its own quote and the owner's yes); any other reading is reported as is and closed loop is not asked for (the owner may still ask for it). The weights are copied off in every case and kept with train-v1's.

**F6. Quote (for the owner's yes in the experiment window; not approved, nothing rented).** One A100 SXM4 80 GB (train-v1's card; stop A's batch 12 fit there), at least 32 cores, reliability at least 0.99, 200 GB disk. Cheapest matching offer at 2026-12-12 08:38Z: **65208261**, United Arab Emirates, machine 126194, 32 cores, 126 GB RAM, reliability 0.9979, **1.0689 USD/h with the 200 GB disk**, download 2.67 USD/TB. A different host from train-v1's (Poland, machine 152249, not listed now): its speed is measured by the run's own timed re-check before training, and the training guard refuses to start if the steps do not fit before the stop. Hours from create, as train-v1's and targeted-v1's measured blocks (`verified` in `results/train-v1/steps.log` and `results/targeted-v1/steps.log`; their sum `speculative` on a new host): create to setup done 29.7 min (with train-v1's failed first setup), data 65.4 min, the re-checks of stops A and E 105.0 min (kept: the timed run is the guard's basis on a new host), training 2,200 steps 807.0 min, M0 68.5 min, targeted-v1's data block for the 85 ids 7.2 min, the targeted losses 155.4 min and the secondary 82.7 min (targeted-v1, which also loaded the model), copy-off minutes: **about 22.0 h**; **stop at 25 h** by the on-machine timer. **About 23.5 USD expected, at most 26.7 USD** at 1.0689 USD/h, plus about 77 GB of downloads (train-v1's invoice: 76.9 GB) at 2.67 USD/TB, about 0.21 USD: **under about 27 USD.** Credit 175.04 USD at 08:38Z.
- **Optional, the matched run without audio (F3), on the same machine after the gate, only if the gate reads 5:** a second training and its M0 (no targeted test: it has no audio to exchange), +807.0 + 68.5 min, about 14.6 h, about 15.6 USD more; the stop then 40 h, at most about 43 USD for both. Its check after training: every audio parameter exactly equal to its initial value (with the drop rate at 1.0 the audio output is multiplied by 0, `stopa_patch.py` lines 236 to 239, so every audio parameter gets an exactly zero gradient; review of PR #211). If the gate does not read 5, the machine stops after the copy-off as in the first case. **Recommendation: without it** (F3).
- **Not in this quote, for budgeting only:** the closed-loop evaluation if the gate reads 5: 3 conditions x 300 episodes at stop E's 119.2 s per episode with audio on an A100 is about 29.8 h, about 32 USD at 1.0689 USD/h (`speculative`: stop E's mean on 10 episodes, amendment 2026-12-07 "where they run"); with the matched run, one more 300-episode condition, about 10.6 USD more.

**For the owner** (via the lead): (1) the sentence (recommended `Go to the sound.`); (2) no episode filter (recommended), or a count first; (3) the matched no-audio run now or later (recommended later); (4) yes or no to the quote, after the build PR is merged and dry-run.

Nothing else in the plan is changed by this note.

**The owner's answers** (2026-12-12, planning window, relayed by hear-planning; his words "1. yes 2. yes 3. later"): (1) the sentence `Go to the sound.`; (2) no episode filter; (3) the matched no-audio run later, not part of this rental (after a passing gate, on its own quote and its own yes). The build follows by its own reviewed PR; the rental needs the owner's own words in the experiment window.

### 2026-12-14: eval-fs1's development set is 279 of S3-12's 300 (the owner's "279 is fine", planning window, 2026-12-14, relayed by the planning lead, hear-planning; written before any closed-loop number exists)

Append only: no line above is edited. **State when written:** the first eval-fs1 rental (instance 65764286, LOG
2026-12-14) stopped at its scene check before any episode; no closed-loop number of train-fs1 (or of any trained model)
exists. Nothing is rented by this amendment; the rerun needs its own quote and the owner's yes in the experiment window.

**The decision, as relayed.** Planning asked "Do you want the evaluation rerun on the 279 episodes that build today, with
no code change?"; the owner answered "279 is fine". So: the 279, no change to the mesh code (the curved-wall fix found by
the Mac diagnosis is kept for later, not built); not replacements from outside the set, not a fix of the ear clipping.

**A departure from S3-12, stated.** S3-12 fixes the development set as the first 300 eligible ids (stop B: 300 of 369,
in 241 scenes). For eval-fs1 the set is **the 279 of those 300 whose scenes build Step 2's mesh with the code train-fs1's
audio was rendered with** (`hear-lab/src/geometry.py` as on main; the check is `stope_audio_service.py check-scenes`,
the whole scene, no box left out). **Why:** without the mesh no audio can be rendered for an episode, so those episodes
cannot be run in any condition; the run's own check refused them (LOG 2026-12-14). **Left out:** 21 ids in 17 scenes, 7
ids in 7 scenes with a curved wall (a wall whose `location` has more than two points, which the code reads as one
straight segment: `ValueError('too many values to unpack (expected 2)')`) and 14 ids in 10 scenes whose room outline
the floor triangulation cannot split (`ValueError('ear clipping failed (polygon not simple?)')`, the failure stop E's
pick already skipped). The machine's result and the Mac's run of the same check agree row for row. **Files:** the 279
ids in candidate order (`results/eval-fs1-devset/dev_set_279.txt`, sha256
96d18eec956a514db4337590a9145433a59df5f968c10062d0945f8ba2cdc3c1) and the 21 with their scenes and reasons (`left_out.json`) are local
and gitignored (episode ids); the counts and both sha256 are committed in `results/eval-fs1-devset/counts.json`.

**What holds for the reading** (written now, before any closed-loop number):
- **The same 279 in all three conditions** (intact, ears exchanged, audio off), the same inference seed 1140. Rule (b) of
  2026-12-07 still applies on top: an id still without an outcome after the one resume is left out of every condition,
  counted and listed.
- **Unchanged:** M1's definition and bar (counted on the 279's episodes whose source is at least 20 degrees off the median
  plane at the start); M2's bars (5 points with the exact two-sided McNemar p below 0.05, for both contrasts as F4 reads
  them); the paired scene bootstrap of 2026-12-07 Part B (now over 224 development scenes); the M1 by M2 grid of
  2026-12-08; F4's meanings. The grid's two sentences that say "at 300 episodes" name the set's size; they are said with
  the number actually read (279, or fewer after rule (b)), and that number is reported beside (ours; planning to confirm).
- **The 17 left-out scenes still leave every later test set**, as S3-12 says for every scene that holds a development
  episode: the test-set exclusion stays the 241 development scenes, not the 224 that are read.

**The interval arithmetic restated at 279** (`verified`: computed for this amendment with `/opt/homebrew/bin/python3.11`,
and `m2_power.py --n 279 300` run in `src/`):
- S3-12's "plus or minus 5.7 points" at a success rate near 50 % (1.96 x sqrt(0.25 / n): 5.66 at 300) is **5.87 points
  at 279** (the 95 % Wilson half-width: 5.62 at 300, 5.83 at 279).
- **M2's 5-point bar needs 14 net discordant pairs at 279** (14 / 279 = 5.02 points), against 15 at 300.
- M2's chance to pass (exact enumeration, independent pairs, as 2026-12-07 Part B):

```
n    net pairs  share  d=0.05    d=0.075   d=0.1     d=0.15    smallest d with P>=0.80
279         14   0.10     0.530     0.929     0.999       n/a     0.065
279         14   0.20     0.417     0.777     0.963     1.000     0.080
279         14   0.30     0.292     0.591     0.847     0.996     0.095
279         14   0.40     0.231     0.472     0.728     0.977     0.110
300         15   0.10     0.532     0.937     0.999       n/a     0.065
300         15   0.20     0.445     0.808     0.973     1.000     0.075
300         15   0.30     0.315     0.626     0.874     0.998     0.095
300         15   0.40     0.247     0.503     0.761     0.984     0.105
```

- With no true gain, the 95 % half-width of the paired difference (1.96 x sqrt(s / n), the same normal approximation as
  Part B, `speculative` as a guide) is about 3.7, 5.3 and 6.4 points at discordant shares 0.10, 0.20 and 0.30 (3.6, 5.1
  and 6.2 at 300). So a miss reads "not settled" a little more often than at 300; at a share of 0.20 a true gain of 7.5
  points passes with a chance of 0.78 (0.81 at 300).

**The run change** (its own reviewed PR): the evaluation config's candidates are the frozen 279 list, its sha256 pinned
(`episodes.candidates_file`, `candidates_sha256`, `n` 279, `candidates_first_n` 279); `pick` still needs every one of
them, so any of the 279 failing on the machine stops the run as before. The Mac dry run runs the machine's own scene check
on the same list with the scene files at the pinned InteriorGS revision (279 of 279 build, 2026-12-14). Not checkable on
the Mac without a download: each episode's target box (RUN-eval-fs1.md section 0).

Nothing else in the plan is changed by this amendment.

### 2026-12-16: post hoc check, the turn after every policy query by line of sight (planning's direction on the owner's "yes both are fine", planning window, 2026-12-16, relayed by the planning lead, hear-planning; written before any per-query number is computed; Mac only, nothing rented)

Append only: no line above is edited. **State when written:** eval-fs1-r2 has been read (LOG 2026-12-16 eval-fs1-r2,
PR #226): M1 does not pass, M2 "not settled" against ears exchanged and "no gain of 5 points" against audio off. What had
been computed from the run's files: the first block of every episode (M1), the success fields (M2), the per-condition
query totals in the run's report logs, and a sign check on the intact first blocks. **No turn after any later query has
been computed or looked at**, by hear-experiment or (as relayed) by planning.

**Question** (planning's): is the closed-loop null because the sound's direction is not usable where the model needs it
(behind obstacles), or because the model ignores a usable cue?

**Status: post hoc and descriptive.** No bar; nothing here changes the reading of M1, M2 or the 2026-12-08 grid, and no
result here is a pass or a fail of the step.

**Units and measure** (ours, M1's form applied at every query). Per condition (intact, ears exchanged, audio off), the
same 279 ids. A unit is one policy query: a row of `stope_client_queries.jsonl` with its `frame_index` f. Its block is
the frames from f to the next query's `frame_index` of the same episode, or to the episode's last frame for the last
query; a block with no frame after f is dropped (counted). At f, from `stope_render_frames.jsonl` frame f: the lateral
angle (`lateral_deg`, Step 2's, positive left) and acoustic line of sight (`los`: the segment from the ears to the
source hits no triangle of the mesh; the target box is not in the mesh). **Eligible:** |lateral| at least 20 degrees
(M1's rule). **Toward:** the block's net yaw (the sum of wrapped per-frame yaw changes, yaw from
`stope_client_frames.jsonl` `forward`, as `src/evalfs1_read.py`) has the lateral angle's sign; a net yaw of exactly 0 is
not toward (counted). **Primary:** the share toward, per condition, split by line of sight at f. **Secondary, fixed
now:** the same on blocks whose |net yaw| is at least 15 degrees (the targeted test's turn size), so blocks that barely
turn do not add coin flips; and the share of eligible blocks that turn that much, per condition and stratum. The first
query of each episode is included (it is M1's unit; its line-of-sight subset is 12 episodes).

**Intervals:** the scene bootstrap of 2026-12-07 Part B (`default_rng(20261207)`, 10,000 multinomial resamples of the
224 scenes, linear quantiles at 0.025 and 0.975). One draw of scene counts is applied to all three conditions, so each
resample gives each condition's share (count-weighted queries over count-weighted eligible queries in that stratum) and
the differences intact minus ears exchanged and intact minus audio off. The queries of one episode stay together
because the whole scene is resampled.

**Too few to read:** a stratum (with line of sight, or without) is "too few to read" when, in any of the three
conditions, it has fewer than **100 eligible queries** or they come from fewer than **30 scenes**. The same rule for the
secondary on its own counts.

**What each outcome is read as** (with line of sight = LOS; d_sw = intact minus ears exchanged; d_off = intact minus
audio off; "above 0" = the 95 % interval's lower bound above 0; "contains 0" = the interval holds 0):
1. **LOS d_sw above 0:** with a usable cue the model's turn follows the sound's side more with correct ears than with
   them exchanged: the model uses the direction where the cue is good. Then without LOS: if d_sw there contains 0 or is
   below 0, read "it does not where the source is behind obstacles", which is consistent with the cue behind obstacles
   being the limit (stop D's finding that occluded steps carry a weaker, draw-dependent side); if without LOS d_sw is also
   above 0, read "it uses the direction behind obstacles too", and the closed-loop null is not explained by an unusable
   cue there.
2. **LOS d_sw contains 0:** with line of sight the turn does not follow the sound's side more with correct ears than
   exchanged: the model does not use a cue that is usable there. Read beside the shares: if intact and audio off both
   turn toward the side more than half the time (each interval above 0.5) and d_off contains 0, the view alone can explain
   the turning toward the source where it is in line of sight.
3. **LOS d_sw below 0** (upper bound below 0): with line of sight the model turns toward the side the exchanged ears
   point to: reported as is, as a sign that the audio branch reads the ears reversed or harms there, not as outcome 5
   (that is M2's).
4. **d_off** is reported in every case, read only as what the sound adds beyond the view and the model's habits, not as a
   test of direction (audio off has no direction and no presence).
5. The secondary is read with the same sentences, marked secondary; where it disagrees with the primary, both are
   reported and the primary's sentence is said.

**Known limits** (stated with any report):
- **Not paired after the first query.** From the second query on, the three conditions walk different paths, so the
  units differ between conditions; the comparison is of shares over different sets of queries, not of pairs.
- **Selected by the model's own path.** Which queries have line of sight, and how many, depends on where the model went
  in that condition; a condition that wanders into line of sight more often contributes different situations (for
  example nearer the source, or later in the episode).
- **With line of sight the target may also be in view.** Acoustic line of sight is not visibility, but they overlap; the
  model may turn toward a visible target from the image alone. Audio off is the comparison for what the view (and the
  model's habits) alone does.
- **Queries within an episode are not independent;** the scene bootstrap keeps them together but does not model the
  path's dependence on its own earlier turns.
- One model, one seed, 279 episodes; a share near 0.5 on a narrow lateral band is expected from noise.

**Files:** `src/evalfs1_query_turns.py` (reads `results/eval-fs1-r2/`, writes `results/eval-fs1-r2/query_turns.json`,
no ids), its tests; the reading in the LOG. Its own PR with a fresh reviewer.

Nothing else in the plan is changed by this amendment.

### 2026-12-20: post hoc check, does the teacher turn toward the sound (the A* reference paths), and do pairs for a pairing loss exist (planning's direction on the owner's "sure go for it once we decide on the training change" and his yes to the training change, 2026-12-19 and 2026-12-20 PST, relayed by the planning lead, hear-planning; written before any teacher-turn share, agreement or pair count is computed; Mac only, nothing rented or rendered)

Append only: no line above is edited. **State when written:** the model's side is known: eval-fs1-r2 is read (PR #226:
the first block goes toward the source's side in 113, 106 and 107 of 208 eligible ids) and the per-query check is read
(PR #227). **Computed so far for this check, and nothing else:** (i) WNM-3D's label code was read at the pinned commit
and re-implemented; on the 544 distinct held-out samples of `results/train-fs1/actions/actions.jsonl` (the targeted
test's decision and control samples, whose true training labels were saved as `ref_actions`), labels rebuilt from stop
D's kept poses match the saved ones with a median absolute error per action of 0.005 (dx), 0.009 (dy) and 0.017 rad
(dyaw), and the first block's net yaw has the saved label's sign in 522 of 544 (0.960), in 0.996 of the 458 where the
saved net is at least 5 degrees and in all 426 where it is at least 10 degrees (`verified`, this session); (ii) the
collector's frames are 0.05 m apart along the path (median 0.0498 m over 200 kept pose files). **No teacher turn has been
compared with the sound's side, no model-teacher agreement and no pair has been counted.**

**Question** (planning's): can imitating these A* paths teach "turn toward the sound" at all, and do pairs a pairing loss
(ListenVLA, arXiv 2610.16313) could use already exist in the training data?

**Status: post hoc and descriptive.** No bar; nothing here changes the reading of M1, M2, the 2026-12-08 grid or the
2026-12-16 check, and nothing here is a pass or a fail of the step.

**The teacher** (from code, ours only in the re-implementation). The label the model is trained on for a sample at
converted frame t is WNM-3D's `action.nav_delta` (TeleHuman/WNM-3D at 7fe2d5f, the commit Step 1 ran):
`scripts/data/convert_interiorgs_to_lerobot.py` `resample_path`, `path_headings`, `build_camera_extrinsics` (the
annotation path resampled by arc length to one point per video frame, every third frame kept, heading = direction from
the previous kept point, the start heading at frame 0), then `gammanav/vln/data/dataset/lerobot_sharded.py`
`_compute_navigation_actions` (32 frame-to-frame deltas in the frame of the sample's camera, the points smoothed with
the window-7 kernel twice, yaw = the direction of travel against the first delta). **The teacher's turn** at t is the
sum of the first 8 dyaw (the block the model outputs first); positive is left. Rebuilt in `src/teacher_turns.py`
(functions copied with their file and line), tested against the 544 saved labels (the check above becomes a test).
- **Training ids:** the kept points are stop D's kept collector poses (`results/stopd-v1/export/poses/`, the poses the
  training videos were rendered at), every third frame, start heading = frame 0's world yaw. Limit: the collector's
  points are not the converter's arc-length points exactly (above: sign agreement 0.960 overall, 0.996 at 5 degrees).
- **The 279 evaluation ids** (only if the owner allows the download of GN-Matrix's `InteriorGS_test_unseen.parquet` and
  `InteriorGS_train_seen.parquet` at revision 50a68253, asked 2026-12-21 through the planning lead; otherwise this part
  is reported as not answerable on the Mac): the kept points are the parquet's `path_raster_world` resampled by arc
  length to n frames, n = round(path length / s) + 1 with s the median collector spacing fitted on the 686 stop D ids
  from the train_seen parquet, start heading = `start_facing_heading_degrees`. **Validation, fixed now:** the same
  rebuild from the train_seen parquet on the 544 saved labels must give the saved block's sign in at least 0.99 of those
  with a saved net of at least 5 degrees; if not, the evaluation-id parts are reported as "teacher not validated" and not
  read.
- **Sign check, fixed now:** over the training ids' stop D steps (10 frames per second) at least 1 m from the source, the
  per-frame change in `lateral_deg` regressed on the per-frame change in the collector's world yaw must have a negative
  slope (a left turn brings a source on the left toward the front, so "toward" = the turn's sign equals the lateral
  angle's sign); if positive, "toward" is the opposite sign, stated.

**(a1) The evaluation ids, M1's form.** The 208 ids M1 found eligible (|`lateral_deg`| at least 20 at frame 0 of the
intact run; frame 0 is the start pose in every condition). Toward: the teacher's turn at t = 0 has the lateral angle's
sign; a turn of exactly 0 is not toward. Reported: the teacher's share toward, and per episode teacher toward minus model
toward for each condition (the model's toward as `src/evalfs1_read.py`). Intervals: the scene bootstrap of 2026-12-07
Part B (`default_rng(20261207)`, 10,000 multinomial resamples of the scenes of the ids used, linear quantiles at 0.025
and 0.975), one draw for all quantities. Line of sight at frame 0 is reported (12 ids, too few to read).
**Read as:** teacher minus intact above 0 (lower bound above 0): "the teacher's first turn goes toward the sound's side
more often than the model's"; containing 0: "the teacher's first turn goes toward the sound's side about as often as the
model's"; below 0: "less often than the model's". And the teacher's share: interval above 0.5: "the teacher turns toward
the sound's side more often than not"; containing 0.5: "the teacher's first turn is not tied to the sound's side";
below 0.5: "the teacher turns away more often than toward".

**(a2) The training ids, M1's form.** `train-fs1`'s 377 training ids (`results/train-split-v2-h20/train_ids.txt`;
`results/train-fs1/data-train/preflight.json` restricted_to 377): eligible when |`lateral_deg`| of stop D's step 0 is
at least 20; the teacher's turn at t = 0; share toward, scene bootstrap over the training scenes; read with the share
sentences of (a1).

**(a3) Every training sample.** Every converted frame t of the 377 ids whose first block lies inside the episode
(3(t + 8) at most the last source frame); lateral angle and acoustic line of sight from stop D's step 3t. Eligible:
|lateral| at least 20. Primary: share toward per stratum (with line of sight, without). Secondary: the same on samples
whose |teacher turn| is at least 15 degrees, and the share that turn that much. Too few to read: fewer than 100 eligible
samples or 30 scenes in a stratum. Read with the share sentences of (a1), per stratum. Beside it, the model's per-query
shares of 2026-12-16 (intact) are quoted for comparison only: different episodes, rooms and paths, so no difference or
test is computed.

**(a4) Every reference step of the evaluation ids** (only with the download and a validated teacher). The source is placed
in the start pose's frame from the intact run's frame 0 (`azimuth_deg` and `distance_m`, distance taken as
horizontal), and the lateral angle is recomputed at every converted frame of the rebuilt reference path. Check, fixed
now: placing the source the same way from stop D's step 0 on the training ids, the recomputed lateral has stop D's sign
at every step with |lateral| at least 20 in at least 0.99 of them; if not, (a4) is not read. Line of sight along these
paths needs scene geometry the Mac does not hold, so (a4) has no line-of-sight split. Share toward over all eligible
reference steps, read with the share sentences of (a1).

**(b) Does the model's first turn follow the teacher's?** On the 279 ids and on the 208 eligible, per condition: the share
whose model first-block net yaw has the teacher's turn's sign (0 counts as its own sign). Beside it, the agreement chance
alone gives, p_m p_t + (1 - p_m)(1 - p_t), with p the share turning left over the same ids. Scene bootstrap as above.
Secondary: only ids whose |teacher turn| is at least 5 degrees. **Read as:** interval above the chance agreement: "the
model's first turn follows the teacher's more than chance"; otherwise "not shown to follow the teacher's beyond chance".

**(c) Pairs for a pairing loss** (tolerances ours, fixed now). Samples as in (a3), training ids only. A sample's pose is
the collector pose of its rendered frame 3t (world position and yaw). A **pair** is two samples from different episodes
of the same scene whose positions are within **0.3 m** and whose yaws are within **15 degrees** (nearly the same pose
and view). P1: the sources are on opposite sides (each |lateral| at least 20, opposite signs). P2: P1 and the teacher's
turns differ: opposite signs, each at least 10 degrees. P3: P2 and each teacher turns toward its own source. Counted:
pairs, distinct samples, episodes and scenes in each of P1, P2, P3; the same at a looser **0.5 m and 30 degrees**,
reported only. **Read** (main tolerance, P3): no pair: "no usable pairs exist"; fewer than 100 distinct samples or fewer
than 10 scenes: "few usable pairs exist"; otherwise: "usable pairs exist in number". Limit: "same view" is judged by pose
only (no image comparison); the 33-frame history behind each sample differs between the two episodes.

**Known limits** (stated with any report): the teacher is rebuilt, not read from the training data (validated above);
the evaluation teacher depends on the frame-spacing rule; no line of sight along evaluation reference paths; the teacher's
turn is the change in its direction of travel, and part of what the teacher does at the start is to move sideways with
no turn (its first move's bearing from the facing direction, toward the source's side or not, is reported only); one
model, one seed.

**Files:** `src/teacher_turns.py` (reads the files named above, writes `results/teacher-turns-v1/teacher_turns.json`,
no ids), `src/test_teacher_turns.py`; the reading in the LOG. Its own PR with a fresh reviewer.

Nothing else in the plan is changed by this amendment.

### 2026-12-22: the rerun of train-fs1's closed loop with the trained action statistics, behind a plumbing gate (planning's direction of 2026-12-20 and 2026-12-22, relayed by the planning lead, hear-planning; written before any correctly decoded closed-loop number exists; nothing rented)

Append only: no line above is edited. **State when written:** eval-fs1-r2's server decoded train-fs1's outputs with the
released model's action statistics, so its closed-loop readings are void (LOG 2026-12-20). The fix is on main (PR #238).
**What has been seen:** every void number of eval-fs1-r2: M1, M2, the grid cell, the per-query check, the comparison with the
released model, the step sizes, turn shares and end reasons (LOG 2026-12-20), and PR #236's model side. No reading rule is
changed because of them. The gate's bands (section 11) and the look below were written after the step sizes were seen. **Not approved:** the rental needs the owner's own words in the experiment window on the quote
(RUN-eval-fs1.md section 9).

**1. What the rerun is, and what it replaces.** Run name `eval-fs1-r3` on the Mac. The same weights (sha256
61378d67...19da), the same 279 ids in the same order (sha256 96d18eec...c3c1), the same three conditions (intact, ears
exchanged, audio off), the same sentence and the same inference seed 1140. The one change is that variant T decodes with
train-fs1's own `metadata.json` (RUN-eval-fs1.md section 11). Its readings replace eval-fs1-r2's for:
- **M1**, **M2** and the M1 by M2 grid cell;
- the **per-query check** of amendment 2026-12-16, run again by the same script on the new run.

eval-fs1-r2's numbers stay in the LOG marked void and are not averaged or compared with the rerun as evidence about
train-fs1.

**2. The reading rules are unchanged:** S3-14; 2026-12-07 Part B (exact two-sided McNemar, the paired scene bootstrap with
its fixed seed) and rule (b); the 2026-12-08 grid; 2026-12-12 F4, so **S3-1's degradation check stays dropped for
train-fs1**; 2026-12-14 (the 279); 2026-12-16 for the per-query check, still post hoc and descriptive. A comparison with
the released model, if reported, is descriptive only. **One sentence is still open with the owner** (2026-12-08): "a significant
gain, observed below 5 points" beside a "not settled" M2. It did not arise in eval-fs1-r2 and can here; it is put to the owner
before the rerun is read, and without an answer the numbers are given and the sentence is not said.

**3. The shape: one rental with a gate** (our recommendation; the owner chooses). On one machine: setup, host check,
scene check, the recheck (R and Z0 on the first 10 ids), then the plumbing check (T, intact, the same 10 ids), then the
three 279-id passes only if the log's line is exactly `PLUMBING PASS`. The 10 plumbing episodes are never read as M1 or
M2; those ids run again inside the 279.

| | One rental with a gate | Two rentals |
|---|---|---|
| What the owner's two yeses cover | yes to both: one machine, which goes on by itself after a pass | yes to the check: one machine that ends after it; yes to the 279 later: a second machine |
| Plumbing fails | about 2.6 h billed, about 4.6 USD | the same |
| Plumbing passes | about 35.0 h in all, about 46 USD | about 2.6 h, then about 35.0 h: about 50 USD |

A fail costs the same in both shapes, because setup and about 101 GB of downloads are paid before the check either way.
Two rentals cost about 4.6 USD more on a pass and buy a pause between the check and the large part. Hours are
`speculative` sums of measured blocks, prices are the 2026-12-23 00:08Z search (RUN-eval-fs1.md sections 9 and 10).
**A yes to the check only** means a rental that ends after the check; it does not allow the 279. **A yes to the 279**
holds only behind a `PLUMBING PASS`; after any other line the 279 need a new quote and a new yes.

**4. If the gate does not pass, no machine waits for a decision.** `run.sh` writes `RUN_FAILED` beside the marker that names
the cause (`PLUMBING_FAILED` for the check itself), the Mac job copies the files off, and the machine stops itself 20 minutes later. hear-experiment checks the copy
(manifest and token check), then destroys the instance, before anyone reads the result. The look is on the Mac and free.

**The run stops before the check, or the check has no 10 outcomes with frames** (`SETUP_FAILED`, `HOST_MISMATCH`,
`RECHECK_FAILED`, `CHECKPOINT_DIFFERS`, `CHECKPOINT_COMPARE_FAILED`, a crash or a check (v) refusal in the plumbing pass): not a
reading of the decode. The cause is looked for on the Mac; for `CHECKPOINT_DIFFERS` hear-planning also decides which value the
trained model should see. **One exception, as the run sheet has it:** a `SETUP_FAILED` from a passing Hugging Face download limit
(429) is cleared and setup rerun on the same machine within the stop time (RUN-eval-fs1.md section 4), and is not a stop.

**All 10 have outcomes and frames, and rule 1 or rule 2 of section 11 fails** (which statistics were served; the first step's size and the left share): read as
"the decode is not shown to be right". The cause is looked for on the Mac.

In both cases no rental is asked for until the cause is found and, where it is ours, fixed by its own reviewed PR.

**Only rule 3 fails** (none of the 10 episodes ends by the policy's own stop). This can happen with a right decode: if the
true share of such endings were 1 in 4, 10 episodes would show none with a chance of 0.056 (0.75^10); at Step 1's share for
the released model (641 of 1,000 by `chunk_low_translation`) the chance is below 0.0001. **The look, fixed now:** the
median over the 10 episodes of the horizontal path walked in the first 8 steps (frames 0 to 8,
`stope_client_frames.jsonl`), against 0.5 to 1.5 times the teacher's median 8-step path, 1.141 m
(`results/decode-fix-check-v1/decode_fix_check.json`), so 0.570 to 1.711 m. For scale, on these same 10 ids in
eval-fs1-r2 (`verified`): the released model with the right statistics (Z0) 1.277 m, inside; the mis-decoded T 2.624 m,
outside (2.086 m over all 279). **The look is weak alone:** about 19 % of random draws of 10 mis-decoded episodes have a median
inside the band (found in review). Rule 2's first step separates better (0.352 m against at most 0.214 m), and it has passed here. Reported beside it, with no bar: each episode's end reason, and Z0's on the same ids from the same rental.
- **Inside the band:** "rules 1 and 2 and the look agree with a right decode; the policy did not stop itself in 10 episodes".
  The 279 may then be asked for with rules 1 and 2 as the gate. Rule 3 is fixed in the reader's code, so that needs its own
  reviewed change and a dated amendment first.
- **Outside, or an episode without frame 8:** treated as a rule 2 fail, above.

**Who decides:** hear-experiment runs the look and reports it; hear-planning checks it and recommends; the owner decides
any further rental, on a new quote with a new yes in the experiment window. No threshold is changed after the run.

**5. Known limits.** The gate tests the decode, not whether the policy is good. 10 episodes give a rough left share and a
rough count of endings. One model, one seed. The first-step and 8-step bands compare closed-loop movement, which walls can
shorten, with open-loop teacher steps at decision steps.

**For the owner,** on the quote: (1) yes or no to the plumbing check; (2) yes or no to the 279 ids in three conditions
behind it. Recommended: yes to both, as one rental.

Nothing else in the plan is changed by this amendment.

### 2026-12-23: the sentence "a significant gain, observed below 5 points" is confirmed (the owner's "and yes on the significant gain", planning window, 2026-12-23 about 01:01Z, relayed by the planning lead, hear-planning; written before any correctly decoded closed-loop number exists)

Append only: no line above is edited. This closes the item that amendments 2026-12-08 and 2026-12-22 left open. When M2 reads
"not settled", the exact two-sided McNemar p is below 0.05, the observed gain is below 5 points and the interval's upper
bound is at or above 5 points, the report says "a significant gain, observed below 5 points" beside the cell's sentence
(2026-12-07 Part B, the planning lead's reading, now the owner's). It is not a pass of M2. It holds for the rerun
eval-fs1-r3; in eval-fs1-r2 (void) it did not arise.

Nothing else in the plan is changed by this amendment, and it approves no rental.

### 2026-12-23: PROPOSED, not approved: a small diagnostic rental for train-fs1's early stops (which sampler, or the policy), and a new rule 2 for the plumbing gate (hear-planning's direction; the owner decides; no quote searched, nothing prepared, nothing rented)

Append only: no line above is edited. If the owner says no, this amendment changes nothing but rule 2, which is asked separately at the end.

**0. What was seen before these rules were written.** All of eval-fs1-r2 (279 ids, three conditions, mis-decoded) and the 10 gate
episodes of eval-fs1-r3 with Z0 on the same ids (LOG 2026-12-23), train-fs1's saved open-loop blocks on the 544 decision samples, and the look at them
(`results/plumbing-look-v1/`, `results/gate-rules-v1/`). So every bar below is chosen by someone who knows the gate failed on the left share and that T
stopped early; on those same 10 episodes the new rule 2 passes. No output of train-fs1 under the server's sampler exists outside the closed loop, so
part A's result is unknown to everyone.

**1. The question.** In the gate T stopped itself in all 10 episodes, and 8 of its 35 chunks after the first query were under 0.15 m. Open loop it did so in 1 of 544. Two things
differ between those runs: the sampler, and that the robot drives itself.

| Sampler | Steps | Cache | Text guidance | Used in |
|---|---|---|---|---|
| S0 | 4 | off | off | our open-loop test of train-fs1 |
| S1 | 16 (8 run) | on | off | nowhere yet |
| S2 | 16 (8 run) | on | on, scale 5 | the closed-loop server (Step 1's settings) |

Guidance pushes the output away from the one for a fixed negative text (`wnm_3d_cotrain.py` 320 to 328: picture-quality words, also "static" and "walking backwards"). The audio is the same in both branches
(`stopa_patch.py`, `inferred`: the action head's file is not on the Mac). train-fs1 only ever saw the sentence "Go to the sound.", so what this push does to it is not known.

**2. Part A, open loop, the same inputs under three samplers.** The 544 decision samples, intact and ears exchanged, with `stopa_measure.py actions` exactly as in train-fs1's run (weights, metadata, seed
`measure.seed` + index), changing only the sampler. Each logged "full inference" line must show the arm's settings, else the arm is not read.
Error = mean absolute difference between the predicted and the teacher's first block in the trainer's normalised units (8 steps, 3 channels). It replaces the "action loss" planning
named, because the training loss does not run the sampler and would be the same in all three arms.
- **A0 (S0) must reproduce the saved predictions:** mean absolute difference from them at most 0.014 (a fifth of what exchanging the ears does to the prediction, 0.069), and mean intact error within 0.012 of the
  saved 0.123. How far another host moves these numbers has not been measured, so a miss may be the host. A miss reads **"part A is not readable"**: no other arm is read and no sampler is chosen.
- **A1 (S1) and A2 (S2)** are each read against A0 on the intact samples. An arm **breaks** if either holds:
  1. its mean error is above A0's by at least 0.025 (about 20 %; exchanging the ears costs 0.033), and the 95 % scene-bootstrap interval of the paired difference (as in 2026-12-10 item 3) lies above 0;
  2. at least 28 of 544 chunks (5 %) are under 0.15 m. The smallest teacher chunk in this set is 1.008 m, so each one is wrong; A0 had 1, and the closed loop had 8 of 35.
- Reported, no bar: median step, left share, and the same for the ears-exchanged samples.
- All three arms run with both conditions, whatever A2 shows. The closed-loop result will be read beside the open-loop contrast under the same sampler, which today exists for S0 only. Running A1 only when A2 breaks would save about 2 h but adds a branch to the run sheet, and B2 uses S1 in any case.
- **The intact-against-exchanged contrast per sampler is reported and is not used to choose a sampler.** Choosing the sampler by where the audio shows would be a forking path.

**3. Part B, closed loop on the gate's 10 ids, T intact.** B1: S2 with the fixed hook; this is the plumbing gate, under the rule in item 5. B2: the same with S1. B3, only if A1 also breaks: S0. Per pass, reported with
no bar: end reasons, successes, path length, chunk size by query. Ten episodes cannot settle a difference between passes, and none is a reading of M1 or M2.

**4. What each outcome leads to (fixed now).** The default for the 279 ids is S2, as planned.

| Part A | Reads | Sampler for the 279 ids |
|---|---|---|
| A0 not reproduced | "part A is not readable" | none chosen; back to the Mac, the owner is told |
| A2 does not break | "the sampler is not shown to be the cause": the early stops are the policy or the shift of driving itself (not separated) | S2 |
| A2 breaks, A1 does not | "guidance damages train-fs1's actions, open loop" | S1 |
| A2 and A1 both break | "the server's sampler damages train-fs1's actions, open loop, also without guidance" | S0 |

- A1 breaking alone changes nothing and is reported.
- **If A2 does not break but B1 and B2 look different,** the sampler is not changed by it. It goes to the owner as an open question with the counts, and no quote for the 279 ids is made until the owner has answered.
- **If the sampler stays S2,** the 279 ids would run as planned. M2 is then expected near the floor in all three conditions and M1 carries the reading. The owner hears this before any quote.
- **If the sampler changes,** the closed-loop result describes train-fs1 without the release's guidance or steps. That needs a dated amendment, and the owner is told in plain words. All three conditions share the one sampler,
  so M1 and M2 keep their contrasts and rules; any line beside the released model stays descriptive.
- The chosen sampler's pass in part B must pass the gate before the 279 are asked for.
- Whatever comes out, the 279 ids need their own quote and the owner's own yes. This rental does not start them.

**5. The gate's new rule 2.** It replaces rule 2 of RUN-eval-fs1.md section 11 for every later pass; rules 1 and 3 stay. All three must hold over the 10 episodes:
1. the median first step is between 0.071 and 0.214 m (unchanged);
2. no executed step is above 0.25 m (the trained limits allow 0.214 m forward and sideways together);
3. no executed turn is more than 1.5 degrees beyond the trained limits (11.75 degrees left, 12.43 right).

The left share is still reported, over all turns and over turns above 1 degree, and no longer stops the run. How often each candidate fails in 10,000 random draws of 10 episodes (`verified`, `src/closedloop_gate_rules.py`):

| Candidate | Teacher, open loop | train-fs1, right decode, open loop | eval-fs1-r3's 10, resampled | Mis-decoded eval-fs1-r2 (three conditions) |
|---|---|---|---|---|
| left share above 0.65 (the old part) | 4 % | 7 % | 68 % | 100 % |
| left share above 0.75, turns above 1 degree | 1 % | 2 % | 6 % | 100 % |
| a step above 0.25 m | 0 | 0 | 0 | 100 % |
| a turn 1.5 degrees beyond the limits | 0 | 0 | 0 | 99.4 to 99.9 % |
| first step outside its band | 0 | 0 | 0 | 100 % |
| **proposed rule 2** | **0** | **0** | **0** | **100 %** |

**Its limit:** it catches statistics wider than the trained ones, which is the fault we had, and a badly wrong scale. A decode that is only shifted, inside the limits, can pass it. Rule 1, which checks the file that was served, is what covers that,
and its recording is fixed in PR #244. The right-decode columns are open loop on decision steps (picked because the route turns there) or the 10 episodes that suggested the rule, so 0 means "not seen", not "cannot happen".

**6. Time and cost, a rough size only** (`speculative`; not a quote). Setup with both environments, the 85 held-out episodes' data and the uploads about 1.5 to 2 h; A0 1.5 h (measured on train-fs1's run: 1,088 blocks in 87 min); A1 and A2 about 2 and 2.5 h if a model pass costs
the same as in the server; the recheck 0.55 h and each closed-loop pass about 0.2 h. Together about 8 to 10 h, about 12 to 15 USD at the last machine's price.

**7. Before a rental:** the sampler switch for `stopa_measure.py` and `stope_run.sh`, the new rule 2 in `closedloop_plumbing.py`, a reader for part A and a run sheet with a stop, by a reviewed PR with a Mac dry run; then a quote; then the owner's own yes in the experiment window.

**For the owner:** (1) yes or no to preparing this diagnostic (free; the rental is asked again with a price); (2) yes or no to the new rule 2. Recommended: yes to both.

Nothing else in the plan is changed by this amendment, and it approves no rental.

### 2026-12-23: the diagnostic and the new gate rule 2 are ACCEPTED (the owner's "yeah sure go for it", planning window, relayed by the planning lead, hear-planning, 2026-12-23 04:58Z; written before any part A or part B output exists; no rental approved)

Append only: no line above is edited. The question the owner answered: "Do you want hear-experiment to prepare the diagnostic (free to prepare; the rental, roughly 12 to 15 dollars, gets its own yes on a real price),
with the hard-limit check replacing the left-turn check?" So amendment "2026-12-23: PROPOSED ..." above holds as written: parts A and B, what each outcome leads to, and the gate's new rule 2, which is now the rule in
`closedloop_plumbing.py` and RUN-eval-fs1.md section 11. **The rental is not approved:** it needs the owner's own yes in the experiment window on a real quote.

**A correction to item 1's description, no rule changed** (`verified` in WNM-3D's action head at 7fe2d5f, `wan_flow_matching_action_tf.py` 1939 to 1949, read on GitHub, sha256 equal to the config's pin): text guidance is applied to the
**video** prediction only. The action's own prediction is taken from the branch with the real sentence, without guidance. So guidance reaches the actions only through the future video that is denoised together with them,
not by pushing the actions away from the negative text directly. The outcome sentence "guidance damages train-fs1's actions, open loop" stays; it does not say by which path.

**How the build carries out the rules** (RUN-sampler-diag.md; none of these changes a bar, a sample or an outcome):
1. **Same inputs in the three arms.** The listed samples go through the training transforms (random crop and colour change), which draw from torch's CPU random state. S0 runs exactly as train-fs1's run did and saves that state before
   each sample; S1 and S2 start each sample from S0's saved state. Every row carries a sha256 of the model's input, and an arm whose inputs are not S0's stops and is not read.
2. **A0 is checked as soon as it ends.** After a miss A1 and A2 are not run, which is "no other arm is read" without paying for them. As written, the 0.014 bar is on all saved predictions (both conditions; each is also
   reported) and the 0.012 bar on the intact error. An S0 that was cut short, skipped for time, or holds a prediction that is not a finite number is a miss; an S1 or S2 like that is not read.
3. **Order on the machine:** host check, scene check, recheck (R, Z0), checkpoint comparison, B1, B2, then part A, then B3 if part A's result is S0. A gate fail in B1 or B2 is recorded and does not stop part A, which does not use the closed loop.
4. **One set of environments.** Part A runs in the evaluation machine's `wnm_3d` and `bae` environments. Their freezes differ from train-fs1's machine only in minor packages (deepspeed 0.20.4 against 0.20.0 the largest); the pins of
   torch, flash_attn, transformers, peft, numpy and gsplat are checked at setup. A0's reproduction check covers what is left.
5. **An arm that is not read chooses nothing:** S2 not read, or S2 broken with S1 not read, prints "SAMPLER none" with the reason and goes to the owner.

Nothing else in the plan is changed by this amendment, and it approves no rental.

### 2026-12-24: PROPOSED, not approved: one retraining that fixes train-fs1's early stop (hear-planning's direction on the owner's answer in the experiment window; the owner decides; no quote searched, nothing built, nothing rented)

Append only: no line above is edited. The owner's choices behind it: no 279-id run on train-fs1's weights, one retraining, the stop fix alone, and the auxiliary output stays paused. If the owner says no, this amendment changes nothing.

**In short.** train-fs1 stops early when it drives itself and rarely when it is shown the teacher's route. The proposed fix is DAgger: let train-fs1 drive on the training routes, let the route planner say what it should have done from each place it reached, and train again on the old data plus those corrections.
It keeps a trained stop, so M1 and M2 can be read as written. It fits the credit only if the closed-loop run after it has two conditions instead of three (intact and ears exchanged, without audio off).

**0. What was seen before this was written.** All of eval-fs1-r2 (mis-decoded), eval-fs1-r3's 10 gate episodes, sampler-diag-v1, `results/early-stop-look-v1/` and the look made for this amendment (`src/stop_signal_look.py`, `results/stop-signal-look-v1/`, LOG 2026-12-24 stop-signal look).
**The bars below were chosen knowing them.** In particular the 10 gate ids suggested the measure in item 6. Counts are `verified` and post hoc; readings are `speculative`.

**1. Does the loss count steps past a route's end? Yes** (`verified`, own read of WNM-3D 7fe2d5f, and the precedent note). Their label is exactly "do not move" and the target video repeats the last frame. Only unused action channels are masked.
- 42 % of all action labels in our 377 routes are such steps, and 71 % of the starts have at least one (13 % of the labels in the first block, the part that is driven).
- This alone probably does not explain the stops. The released model learned from the same padding, with nearly as large a share (36 % over all of train_seen, scaled by route length), and stops near the route's end.

**2. What ends an episode, and what M2 can read** (`verified`, GN0 c927781, GN-Bench-Tools 0ce8367). Success needs a STOP within 3 m of the goal. The STOP comes from the model (a block under 0.15 m, or a zero action) or from the harness when the distance to the goal has not changed for more than 16 steps. At 500 steps the episode ends without one and counts as a failure.
- So a model that no longer stops can succeed only by getting stuck near the goal. eval-fs1-r2's 40, 37 and 43 successes were all of that kind.
- **A fix that removes the stop would make M2 as written unreadable.** It would need the oracle success (came within 3 m at any time) or another rule, and that change is the owner's. M1 reads the first block and is not affected.

**3. What a stop could be tied to.**
- The label is already tied to being there: at the end of the 377 routes the source is a median 0.72 m away and within 3 m in 376. It is in acoustic line of sight at the end in 175, and never along the way in 187.
- The audio tells near from far, but only partly. Linear read-outs of the saved features on held-out scenes (area under the curve, 0.5 is guessing, 1 is perfect; 95 % interval over scenes):

| Read out from | Source within 3 m | in sight | out of sight | Route ends within the next block |
|---|---|---|---|---|
| T1 (the encoder stream) | 0.74 [0.71, 0.77] | 0.82 | 0.68 | 0.76 [0.73, 0.78] |
| level and phase differences | 0.60 [0.56, 0.63] | 0.56 | 0.56 | 0.61 [0.58, 0.63] |
| both | 0.75 [0.72, 0.77] | 0.82 | 0.69 | 0.75 [0.73, 0.78] |
| the window's loudness alone | 0.60 [0.56, 0.64] | 0.56 | 0.55 | 0.61 [0.58, 0.64] |
| steps driven so far | 0.52 [0.48, 0.57] | 0.51 | 0.53 | 0.58 [0.55, 0.62] |
| the true distance (for scale) | | | | 0.96 |

- Flagging the 5 % of windows most like an end catches 14 % of the real ones, and about a third of the flags are wrong. One fixed gain is used for every window, so loudness is not normalised away before the encoder. The level and phase stream holds differences between the ears, so absolute loudness largely cancels there.
- **So the features can support a stop near the source, but not a precise one from the sound alone.** No feature change is needed for the fix below, and no fix should be expected to make the sound the main stop signal. A linear read-out of pooled features is a floor for what a trained model could use, not a ceiling.

**4. The four candidate causes, and what the saved files still separate** (10 ids per pass, so weak evidence):

| Cause | What the saved files say |
|---|---|
| Drift off the teacher's route | Fits best, not proven. On the teacher's route (the 544 decision samples, turning steps, so not a random draw) 8 (S2) to 14 (S1) first blocks would end the episode, 1 to 3 %; driving itself, 10 of 35 later queries (B1, S2) and 10 of 32 (B2, S1), about 30 %. But it also stops within 0.5 m of the route (6 of 24, 5 of 23), so distance from the route is not the whole of it: what the camera and history look like after its own driving may differ too |
| Held up, then stops | Little sign of it: 3 of 10 and 3 of 9 queries right after a held-up block end the episode, against 7 of 25 and 7 of 23 otherwise. The released model: 0 of 35 |
| Short training routes | Not separated. Ours are shorter (median 4.4 m; all of train_seen 5.4 m; the 279 ids 8.9 m), yet on the teacher's route long depth does not bring stops (4 of 187 from step 24 on, S2) |
| An instruction that names no goal | Not separated. The released model had a named goal, other weights and no audio, all at once |

Counted here is every block that ends the episode by the client's rule: under 0.15 m in all, or holding one action that is zero to within 0.001. The LOG's earlier open-loop counts (1 and 4 of 544) used the first half of that rule only; 7 of B2's 10 stops are of the second kind. By the full rule S1 and S2 stay under sampler-diag-v1's bar of 28, so its reading does not change.

2 of train-fs1's 20 stops came with the source within 3 m, against 5 of the released model's 7. eval-fs1-r2's files add only a hint, because its drive was mis-decoded: being near the source did not predict a stop there either.

**Two GPU diagnostics were asked about; neither is recommended as a rental of its own.**
- **An open-loop pass of train-fs1** on held-out route ends against mid-route starts: 510 blocks, about 1.2 h, about 1.5 USD on a machine that is already set up. It cannot separate the causes, because the stops appear when the model drives. It is kept only as the "before" half of check B in item 6.
- **Rollouts with the stop rule disabled** (X-Fly's diagnostic): on the 10 gate ids about 0.3 h plus a setup of 2 h or more, about 3 to 4 USD alone. The collection in item 5 already does this on 377 routes: when train-fs1 asks to stop away from the goal, the teacher takes one step and the episode goes on.

**5. Candidate fixes, each as one change from train-fs1.** Sources are in `../../literature/survey/2026-12-23-early-stop-precedent.md`. Costs are for the retraining alone (`speculative`, item 7).

| Fix | From a paper, and ours | M1 / M2 | Rough cost | For and against |
|---|---|---|---|---|
| (a) No stop supervision: mask the padded steps, or leave padded starts out | Masking: ACT, LeRobot's pi0. Leaving out: GR00T, OpenVLA-OFT, DreamZero's default | M1 as is; **M2 needs the owner's new rule** | 26 to 33 USD | Cheapest. Leaving out keeps 3,773 of 13,168 starts, from 166 of 377 routes, and loses the approach to the source. Removes the stop instead of repairing it |
| (b) Longer training routes, matched to the 279 ids | Ours; the note found no paper that tests it | both as written | 30 to 37 USD, new audio and pictures included | train_seen has enough long routes. Lowers the padding share only from 42 % to about 27 %. Changes scenes, routes and stop share at once |
| (c) Keep the stop only where it can be perceived (for example, only ends with the source in sight) | Ours; loudness as a stop cue has weak support (ADAPT, AV-WaN) | both as written | 26 to 33 USD | The label is already tied to nearness (item 3), so little is left to gain, and it drops the stop on 202 of 377 routes |
| **(d) DAgger: add teacher corrections from train-fs1's own driving** | WNM-3D's own Stage II and GN0's collector; with audio, query steps only, and mixed with the old data, ours | both as written | 36 to 46 USD | Addresses the best-fitting cause. On this backbone it raised success (seen 56.7 to 80.7, unseen 43.1 to 49.7) and path length, though unseen SPL fell (41.6 to 38.2). X-Fly's early stops did not fall with DAgger: about flat when it ran one step at a time, and up (3.9 to 21.2 % seen, 4.0 to 37.2 % unseen) when it ran 8, as our client does, where before it never stopped in about half of the seen episodes. They fell only with outcome-based RL after it |

**Recommended: (d).** It is the only one that shows the model the states in which it stops wrongly, with the right action for them. The released model had this step (and a stop reward after it); our fine-tune then trained on teacher routes alone. **It may fail:** the one paper that counted early stops before and after DAgger saw no cut, though its model's main fault at 8 steps was never stopping (about half of the seen episodes), which is not ours.
RL as in WNM-3D's Stage III has better support for early stops but is not built with audio and does not fit the credit.

**What (d) changes, exactly:**
1. **Collection.** train-fs1's final weights drive the 377 training episodes once, intact audio, the server's sampler (S2), in a seeded order, for at most 10 h. GN0's collector runs as in WNM-3D's Stage II recipe: 33 past and 33 planned frames per window, the teacher standing still from 1.5 m before the goal, `dagger_stop_override` on, stall recovery on (also Step 1's setting). **One change to it is ours:** it saves a window at every executed step; we keep only those at policy queries, because only there do the audio features the model was given exist. They are saved with the window. After an overridden stop the teacher moves one step and the model is asked again, so a model that keeps asking to stop costs one query (8 to 10 s) per 0.15 m. The 10 h may therefore run out before the 377 routes are done; the seeded order goes round the scenes so that each is reached early. None of the 85 held-out episodes (14 scenes) and no development episode is used.
2. **Training set.** train-fs1's 13,168 starts plus the collected windows (about 3,000 to 3,600 in 10 h), all drawn with equal chance, so about a fifth of the draws are corrections. WNM-3D's Stage II trains on the corrections alone, from the Stage I weights; we mix instead, so the decision-step behaviour is not trained away.
3. **Everything else is train-fs1's:** start weights (the release, zero-init audio branches), 2,200 steps at batch 12, learning rate, sentence, features, gain, audio-off share, action statistics, seed, held-out split. So the decision-step gate compares two models that differ only in their training examples.
- Two mismatches are accepted. The old routes end at the goal, the corrections stop 1.5 m before it; both are inside the 3 m that count as success. And a stop between 1.5 and 3 m, a success for M2, is overridden and labelled "go on".
- Keeping train-fs1's action statistics clips larger corrections (its limits: 11.75 degrees left, 12.43 right and 0.10 m backward per step; the release's are wider). The clipped share of the collected labels is reported before training.
- Continuing from train-fs1's weights would be nearer to the release's recipe and cheaper, but adds training steps on top of the new data. Not recommended while the question is what the data does.

**6. How we know it worked, before a closed-loop rental is asked for.** A stop is **premature** if the model stops itself before driving half the route's length and more than 3 m from the goal. On the 10 gate ids: train-fs1 9 of 10 in both passes, the released model 0 of 10.

| Check, in order | Bar | A miss leads to |
|---|---|---|
| **A0, before collecting.** train-fs1, closed loop, intact, on the 30 longest held-out routes (10 scenes, 7.4 to 15.1 m) | at least 15 of 30 premature | the problem does not show in these rooms, so the corrections may not contain it: stop, copy off, back to planning (about 4 USD spent) |
| **Collection** | at least 2,000 windows, from at least 50 of the 58 training scenes | no training; copy off, the lead decides |
| **The decision-step gate,** as for train-fs1 (PLAN 2026-12-10, item 3), intact against ears exchanged | reading 5 again. It takes M0's place as the gate (S3-14), as it did for train-fs1; M0 is not run | no closed-loop run is asked for: "the use of the sound is not shown for the new model" |
| **A1, after training.** The same 30 routes with the new weights | at most 9 of 30 premature, and at most half of A0's count | "the retraining did not fix the early stop"; no closed-loop run; back to the owner. The credit left, about 35 to 45 USD, would not pay for another retraining and a closed-loop run |
| **A1, the other way round** | of the episodes that came within 3 m of the goal, at least half end as a success **by the model's own stop**, not the harness's (the 10 gate ids: released model 5 of 5) | "it is not shown to stop where it should"; same consequence. Fewer than 6 episodes that close counts as a miss too |
| **B, open loop,** S2, before and after: all 170 held-out starts where the teacher's first block is under 0.15 m, and 340 seeded starts with at least 8 steps left | after: at most 17 of the 340 (5 %) would end the episode; and the share that would at the 170 no more than 10 points below train-fs1's | reported to the owner with A1; alone it stops nothing, because train-fs1 already looks fine open loop |

Later, on the 279-id rental, **the plumbing gate gets a fourth rule:** at most 3 of the 10 episodes end in a premature stop (train-fs1 9, the released model 0). It is a coarse check: a model that stops prematurely in 30 % of its episodes passes about 65 % of the time, one at 50 % about 17 %. A1 with its 30 episodes is the main one. The median share of the route driven at the model's own stops is reported beside it (released 0.87, train-fs1 0.26 and 0.29). A miss has its own marker and sentence, "the early stop is back in the development rooms", apart from the decode rules: no 279-id pass, copy off, the lead reads.
These checks use rooms the released model trained in. Passing them does not promise the same in the development rooms, which is why the fourth rule exists.

**7. Time and cost, a rough size only** (`speculative`; not a quote).

| Part | Hours | Basis |
|---|---|---|
| train-fs1's run again, create to `WORK_DONE` | 23.9 | LOG 2026-12-14 |
| Second environment for the closed loop | 0.5 | sampler-diag-v1's setup |
| A0 and A1, 30 episodes each | 1.7 | about 90 s per episode, as Z0 |
| Check B, before and after | 2.4 | 8.5 s per block under S2 (1,088 in 2.6 h) |
| Collection | 10 (its cap) | 7.6 to 9.8 s per query in the saved passes, plus the planned frames |
| Converting the windows | 0.5 | guess |
| Left out: M0, the sampled blocks on the decision set, and the gate's three conditions that are only reported | -4.5 | train-fs1's `steps.log` |
| **Together** | **about 34.5** | **about 36 to 46 USD** at 1.04 to 1.29 USD/h with downloads |

This is above the roughly 26 USD planned for a plain retraining. After it, with 81.43 USD of credit:
- three conditions on the 279 ids (about 46 USD): 82 to 92 USD in all. **Does not fit.**
- **intact and ears exchanged only: about 25 h, about 33 USD, so 69 to 79 USD in all.** Fits in the expected case, with 2 to 12 USD left, and no room for a failed rental. If every episode ran as long as a failed one (178 s), this part would be about 40 USD and the sum 76 to 86, which may not fit; the closed-loop quote then needs a stop time inside the credit.

What goes with audio off: outcome reading 3 (the sound's presence or loudness against its direction) and M2's second contrast. M1's bar and M2's main bar compare intact with ears exchanged and stay as written. Better episodes may also last a different time than eval-fs1-r2's, in a direction not known.
If that is too tight, the next thing to give is the size of the closed-loop set, which weakens M2 and is not recommended.

**8. Before a rental (free, on the Mac, by a reviewed PR):** audio in GN0's collector (our audio hook expects the renderer to stay at the agent's pose, and the collector also renders the planned poses, so the two probably conflict: `inferred`, not run) and a store with one feature window per query; the loader's join for those windows; the two-source draw; the premature-stop reader with item 6's bars; the gate's fourth rule; a run sheet with a stop time and a dry run that walks every miss above. Rendered pictures and audio stay out of git. Then a quote, then the owner's own yes in the experiment window.

**For the owner:** (1) yes or no to preparing (d), which is free; the rental is asked again with a price. (2) If yes, is it all right that the closed-loop run after it leaves out the audio-off condition? Recommended: yes to both.

Nothing else in the plan is changed by this amendment, and it approves no rental.

### 2026-12-24: the DAgger retraining is ACCEPTED for preparation, and its closed-loop run may leave out audio off (the owner's "Yeah, yes for both.", planning window, relayed by the planning lead, hear-planning, 2026-12-24; written before anything is built or run; no rental approved)

Append only: no line above is edited. The owner answered the two questions of amendment "2026-12-24: PROPOSED ... one retraining that fixes train-fs1's early stop":
1. **Yes to preparing fix (d), DAgger:** the free build of its item 8 on the Mac, by reviewed PRs. The amendment's collection, training set, checks, bars and what each miss leads to now hold as written.
2. **Yes to leaving out audio off** in the closed-loop run after it: the 279 ids run intact and with the ears exchanged only. So S3-13's third condition, outcome reading 3, the half of outcome reading 5 that compares with audio off, and M2's contrast against audio off are not made for this model. M1's bar and M2's main bar stay as written. This holds for this model's run only.

**The rental is not approved.** The retraining, and later the closed-loop run, each need a real quote and the owner's own yes in the experiment window.

Nothing else in the plan is changed by this amendment.

### 2026-12-24: a decode check on A0 and A1 of the DAgger retraining (set by the planning lead, hear-planning; written before the run; no rental approved)

Append only: no line above is edited. Item 6 of amendment "2026-12-24: PROPOSED ... one retraining that fixes train-fs1's early stop" gets one more reason not to read a pass:
- **Bar:** A0 and A1 are `BROKEN` (not read, neither pass nor miss) when more than 1 % of the executed steps are above 0.25 m or turn more than 1.5 degrees beyond the trained limits. The limits are the plumbing gate's (amendment 2026-12-23). The number of such steps, the episodes they are in and the largest step and turns are always printed; under the bar each one's size is listed too. Value: `rooms.steps_beyond_limits_max_share` in `config-dagger-checks.yaml`.
- **Consequence:** the run stops there and the lead looks at the decode. It says nothing about the model.
- **Whose bar, and when:** ours, from no paper, and chosen today **knowing the saved passes (post hoc)**. Steps beyond a limit there (`verified`, counted 2026-12-24): eval-fs1-r2, decoded with the wrong statistics, 4,394 of 35,193 (intact), 3,908 of 33,468 (swapped) and 3,727 of 32,204 (off), so 11.6 to 12.5 %; the lowest share in 2,000 random draws of 30 episodes from each pass is 8.1 %. Decoded right (eval-fs1-r3's gate pass, sampler-diag-v1's B1 and B2): 0 of 290, 0 of 290 and 0 of 286.
- **Why not "no step at all":** eval-fs1-r2 also holds 4 single jumps of 0.70, 0.74, 0.97 and 2.80 m, in 4 of its 837 episodes, whose cause is not known. At that rate about one in eight 30-episode passes would hold one with a correct decode (calculated; a rough rate, since those passes were mis-decoded).

The plumbing gate's own rule (no executed step beyond the limits, on the 279-id rental) is the owner's and is not changed here.

### 2026-12-24: the DAgger retraining draws afresh in each pass, and its rental stops at 39 h (the owner's "yes to all", experiment window; no rental approved)

Append only: no line above is edited. The owner answered three questions put in the experiment window:
1. **Fresh samples on every training pass: yes.** The run sets the release's switch `DATALOADER_PERSISTENT_WORKERS=false`. With the default the loader repeats its first pass; train-fs1's second pass very probably did (`speculative`). This is a second difference from train-fs1, beside the collected windows, so a change after this retraining cannot be put down to the windows alone.
2. **The stop at 39 h: yes.** `machine.stop_hours` in `config-train-dagger.yaml`.
3. **A price search: yes.** The quote is in `RUN-dagger.md`, section "Time".

**The rental is not approved.** It needs the owner's own yes on that quote.

### 2026-12-25: POST HOC, M1 for train-fs1 is recovered from eval-fs1-r2's first blocks (hear-planning's direction, planning window, 2026-12-25; written before any recovered M1 number or contrast is computed; Mac only, nothing rented)

Append only: no line above is edited.

**What had been seen when this was written.** eval-fs1-r2's void M1: toward the source's side 113 (intact), 106 (ears exchanged) and 107 (audio off) of 208, intact minus ears exchanged 0.034 [0.005, 0.066], and that the mis-decoded model's first block turned left in about 85 % of the episodes. The teacher's first block on the same ids: toward in 149 of 208. The known-answer check in item 3 (hear-planning, and again by hear-experiment). The counts in items 2 and 3, over all 279 ids and three conditions.
**Not computed by anyone:** the share or any contrast of the recovered first blocks. Of single signs, only those of the 10 gate ids in the intact condition are known, because those ids were driven with the right decode.

**1. What is recovered, and why it can be.** eval-fs1-r2 decoded train-fs1's actions with the released model's q01 and q99. Everything after the first executed block is lost with that, because the model then stood where it would not have stood. The first block is not: when it was asked for, nothing had been executed, the model's own inputs were right (`CODE.md`, the audit of 2026-12-20: of everything read from the checkpoint only the action statistics differed), and the decode is one straight line per channel. So each first-block turn is taken back through the release's line and out through train-fs1's: a = 2 (4 d - q01_r) / (q99_r - q01_r) - 1, then d' = ((a + 1) / 2 (q99_t - q01_t) + q01_t) / 4, with d the frame-to-frame yaw in radians.
Everything else of eval-fs1-r2 stays void: M2, the per-query check of 2026-12-16, the model side of the teacher-turn check of 2026-12-20, the comparison with the released model.

**2. What must hold on all 279 ids in all three conditions** (checked by the reader; one failure and nothing is read):
- The ids are the frozen 279, each with one outcome per condition.
- The first query is at frame 0 and step 0, and its tokens and features reached the server as sent (sha256). Intact and exchanged are marked present, audio off absent. Start pose, source angle, line of sight and audio window are the same in the three conditions. The features differ between intact and exchanged.
- The served weights are train-fs1's, the server's arguments and code are the same in the three conditions. **The inference seed was not logged;** that the three conditions share it rests on the same code and arguments, and on item 3 for the intact condition.
- Query 1 is at frame 8, so all 8 actions of the block were executed, and frames 0 to 8 are there.
- **Turns were executed as commanded.** A blocked agent does not move, so a blocked frame could also have lost its turn. The rule: no first-block frame whose heading is exactly the one before (the logged direction, bit for bit). Seen (`verified`): 0 such frames in 3 x 2,232, among them 393, 396 and 402 in which the agent did not move.
- **Clipping.** The release's inverse does not clip (`verified`, read in the release's code). Values beyond +-1 are taken as they are: seen in 9, 5 and 5 frames, the furthest -1.06. If more than 1 % of the frames lay within 0.0001 of +-1 the values would have been cut somewhere we do not know of, and nothing is read.

**3. The entry gate: a known answer.** On the 10 ids that were also driven with the right decode and the same sampler (eval-fs1-r3's gate pass and sampler-diag-v1's B1, intact), the recovered per-frame turns must be within **0.1 degrees** of the driven ones in every one of the 80 frames, and all 10 net turns must have the same sign, in both passes. Ours, post hoc: seen before the bar was set (`verified`), the largest gap is 0.005 degrees over the 67 frames in which eval-fs1-r2 moved and 0.020 over the 13 in which it was blocked. A miss: nothing is read and M1 stays void. No such check exists for the exchanged condition; the decode does not depend on the condition.

**4. The reading, as S3-14 wrote it.** Eligible: the 208 ids whose source is at least 20 degrees off the median plane at frame 0. Toward: the net yaw of the first returned block has the source's side's sign; a net of exactly 0 is not toward. **Bar: intact minus ears exchanged at least 0.15, with the 95 % lower bound above 0**, by the paired bootstrap over scenes as in `src/evalfs1_read.py` (same code, seed and resamples). Reported split by line of sight at the start (12 with, 196 without). Audio off and intact minus audio off are reported, not read.

**5. Reported beside it, with no bar:**
- **Blocks that would have ended the episode.** Decoded right, a first block under 0.15 m, or one with an action near zero, is a stop, and a rerun would have recorded no turn for it or a shorter one. S3-14 says "returned block", so the reading uses the block. Reported: an upper count of the blocks that may have been stops, and M1 again with those counted as not toward. Counted is a block whose commanded length, logged by the client, is at most 0.73 m under the release's decode (every block under 0.15 m would show that), or that holds a frame that turned at most 0.001 rad after recovery and moved at most 0.055 m (an action of zero shows as 0.052 m). The first part misses no block under 0.15 m; the second is a cut of ours, so a block with one near-zero action just above it would be missed.
- The share of left turns per condition, and the teacher's 149 of 208 for scale.
- **M1 split by whether the encoder's tokens are live or constant at the first query** (85 and 123 of the 208 eligible), with the same interval and no bar (hear-planning's addition, before any contrast). At the first query T1's tokens are one and the same constant array in 172 of the 279 episodes (none of the 12 with line of sight), so there only the level-and-phase features tell the two conditions apart (`verified`, hashes counted 2026-12-25).
  **What the constant group is** (found 2026-12-25, before any contrast; `verified` on stop D's saved clips, by `speculative` extension here, since the closed loop saved no audio): in stop D's 25,228 windows the constant ones are the near-silent ones. All 6,289 lie below -130 dBFS after the gain, next to some 200 nearly constant ones; the median line-of-sight window lies at -27.5. The ring is still in them, and Step 2's cue has the true side in about 96 % of the out-of-sight windows down there. Above -100 dBFS it has the true side in about a fifth, the wrong one in somewhat fewer, and none in the rest. The level-and-phase features have no floor for the phase, so they carry a side that, by our estimate, no listener or microphone would get (`speculative`: the renders have no calibrated level). If the constant group of the 279 episodes is the same kind of window, M1 on it is not evidence that the model uses a sound that can be heard. The live group may still hold a few near-silent windows.

**6. What each outcome leads to.** One seed, one model; a go or no-go, not a finding. In every case M2 stays void and no cell of the M1 by M2 grid, nor S3-14's outcome 4, is read.
- **M1 passes:** "at the first turn, in rooms it never saw, train-fs1 turns toward the source's side more often with the ears as they are than exchanged", and the split is given in the same sentence. If the live group's interval does not lie wholly above 0, the sentence adds "and this is not shown where the sound is loud enough for the encoder". Not said: that it arrives more often, or that a retrained model will do the same.
- **M1 does not pass.** One of three sentences, by the interval of intact minus exchanged:
  - it contains 0: "no sign at the first turn that the model uses the sound's direction";
  - it lies above 0 (the mean is under the bar): "a small difference, below the bar", with the live group's sentence as above;
  - it lies below 0: "at the first turn the model turns away from the source's side more often with the ears as they are; not a use of the sound as meant".
  In the first two, if the interval's upper end is 0.15 or more, also "an effect of the bar's size is not excluded".
  It is not read as "the model cannot use the sound".
- **A check of item 2 or the gate of item 3 fails:** nothing is read, M1 stays void, and hear-planning decides.
- **In every case no quote for a retraining is put to the owner on M1 alone.** The near-silent windows are in the training data too; what to do about them comes first, and hear-planning takes that to the owner.

**7. How.** A reader with tests by its own reviewed PR; the reading only after this amendment is merged; a fresh reviewer recounts from the raw files, and hear-planning does too. The report keeps the void M1 beside the recovered one and says which is which.

Nothing else in the plan is changed by this amendment, and it approves no rental.

### 2026-12-25: POST HOC, the near-silent windows: why they exist, and what the audible cue points at out of sight (hear-planning's direction, 2026-12-25; items A and B written before anything in them is computed; Mac only, nothing rented)

Append only: no line above is edited.

**What was found before this was written** (numbers in `results/near-silent-v1/read.json`, reader `src/near_silent_read.py`; post hoc, no rule was fixed beforehand). T1 is one constant array in a quarter of stop D's windows. Those windows are not made quiet by our gain: they lie more than 100 dB below the median line-of-sight window. Step 2's cue still has the source's side in nearly all of them, and in about a fifth to a quarter of the audible out-of-sight ones. The level-and-phase features read the side almost perfectly in the constant windows and weakly in the rest; there T1 reads it about as well. The decision-step gate of train-v1 and train-fs1 passes on the constant windows and shows nothing on the live ones.
**So three earlier sentences do not stand as written:** that level and phase carry the side out of sight (stop D), that a stronger read-out leaves the gap between them and T1 (PR #200), and that at decision steps the model uses the sound's direction (the gate), as far as "the sound" is meant to be one that could be heard.

**Words.** Level: the window's level after stop D's gain. **Quiet:** below -130 dBFS. **Audible:** above -100 dBFS (a name, not a claim about hearing; between the two there are few windows, counted and left out). Out of sight: `los` false. All windows are stop D's main draw. Intervals: 95 %, bootstrap over scenes, 10,000 resamples, seed 20261206.

**A. Why the quiet group exists.**
1. Quiet share of the out-of-sight windows by the `enclosed` field and by distance, and how many episodes are quiet throughout, in part, never.
2. **Is there a way through the air in our acoustic mesh?** The mesh is rebuilt with the render's own code from the pinned scene files, the target's box left out as in the render. Space is cut into cells of 0.05 m; a cell the surface passes through is closed; cells that touch by a face are joined. Three places: the listener, the end of the teacher's walk (at the listener's height), the source. Each out-of-sight window gets one name:
   - **open:** the listener is joined to the source;
   - **boxed in:** the listener is joined to the end of the walk, the source is not;
   - **walk cut:** the listener is not joined to the end of the walk. The teacher walked it, so an opening is missing in the mesh, or a box stands in the way;
   A place whose own cell is closed takes the nearest open cell within 0.15 m; if there is none the window is "not placed" and counted. Repeated with 0.10 m cells; if a name's share moves by more than 0.10 the shares are not read.
   Known answer first: of the line-of-sight windows, at least 95 % must come out open, or the test is not read.
3. **Reading.** The quiet group is "sound through walls only" if at least 80 % of its windows are boxed in or walk cut and at least 80 % of the audible ones are open. Then the larger of the two names says which: boxed in is our source placement (the centre of a box inside other furniture), walk cut is our mesh. If fewer than 80 % of the quiet windows are closed off, an air path exists that the engine did not find or return, and the settings are the suspect.
4. For "walk cut": what the walk crosses first, a wall (and whether `structure.json` has a door or opening within 1 m of the crossing, and whether the mesh report lists it as not cut) or a furniture box (its label).
5. The settings against SoundSpaces 2.0's own, by line. A render is not made: it needs a machine.

**B. What the cue points at in audible out-of-sight windows.** Unit: audible, out of sight, the source at least 20 degrees off the median plane. The cue is Step 2's (`cue_side`), taken at the window's last step.
1. The shares with no cue, the source's side, the other side; and among those with a side, the share on the source's side against 0.5.
2. **The way there:** the point on the teacher's walk 2 m ahead (its end if closer), its azimuth from the listener. Beside it: 1 m and 4 m ahead, and the side of the teacher's net turn over the next 8 and 32 frames of its labels (at least 5 and 15 degrees).
3. **The test:** windows with a cue where the source and the way there lie on opposite sides, each at least 20 degrees off the median plane. Measure: the share in which the cue is on the way's side. Interval above 0.5: "the audible cue points at the way there, not at the source". Below 0.5: "at the source". Holding 0.5: "at neither, as far as shown". Fewer than 100 windows or 10 scenes: not read. The same split by `enclosed`, no bar.
4. **Is it noise?** On stop D's 12 twice-rendered episodes: the share of audible out-of-sight windows with a cue in both draws whose side is the same. No bar.
5. The same test 3 for the sides the saved stop D probes predict (T1 and level and phase, newest second, probe (b)), no bar. They were trained to name the source's side, so they can only lean towards it.

**Consequence of B.** If the cue points at the way there, "toward the source's side" is the wrong yardstick out of sight for M1, for the probes and for the gate, and hear-planning takes that up before anything is trained. Nothing is changed by this amendment itself: M1 keeps its rule.

**C** (options for the quiet windows, their cost, what the papers do) follows A and B as a proposal without a choice. No rental is approved.

### 2026-12-25: the acoustic mesh repaired, and a check render (hear-planning's direction, 2026-12-25; bars written before anything is rendered; the rental needs the owner's own yes on its quote)

Append only: no line above is edited.

**Why.** Many windows are near-silent, most likely at least in part because our mesh closes open doorways and boxes the source in (LOG 2026-12-25). Nothing more is trained on that audio before this is checked.

**1. The repair** (`../../src/geometry.py`, `repaired_excludes`). Three kinds of labelled boxes stay out of the acoustic mesh:
- the target's own box, as before;
- **every other box that contains the source** (S3-9's rule, built for stop C, never used for training);
- **every box that fills a door opening:** it covers at least 90 % of the width and height of a DOOR or OPENING hole, or of a HOLE that runs from the floor to head height, reaches at most 0.10 m past its sides, is at most 0.35 m thick and lies in its plane. The label is not asked: 140 of the 149 are labelled "other", the rest are curtains, partitions, a desk, a wine cabinet and the like, and they go out too. By eye the "other" boxes are open doorways with a frame round them (6 crossings in 3 scenes; more are looked at when a machine is up). Ours: no paper was found that says how it treats door frames or leaves (hear-literature, PR #263).

It uses the scene and the source, never the teacher's path, so the reference-path renders and the closed loop build the same mesh; a test holds them equal. The old mesh stays the default, so earlier runs can be repeated.

**The source stays at the centre of the target's box** (NaVLA2). The precedented alternative, the goal point at 1.5 m height (SoundSpaces 2.0, SAVN-CE), leaves more windows open, but it moves the sound off the object: by a median of 0.8 m, by more than 1.4 m in a quarter of the episodes, and in 58 of 590 it lies inside a box that stays in the mesh. The picture, the instruction and our labels are about the object. The top of the target's box is worse than either (inside another box or at the ceiling in 291 of 590).

Geometry only, on stop D's paths, 0.05 m cells (`verified`; nothing rendered):

| Windows with a way through the air | quiet | audible | line of sight |
|---|---|---|---|
| frames out, source as it was | 24 % | 47 % | 95 % |
| boxes round the source out only | 65 % | 87 % | 95 % |
| **the repair: both** | **88 %** | **88 %** | **95 %** |
| frames out, source at the goal, 1.5 m high | 85 % | 97 % | 99 % |

**The check asked for** (`mesh_check.py air`, `results/mesh-repair-v1/air.json`): in 514 of 590 episodes both ends of the walk have a way through the air to the source; the other 76 are the ones to look at once the sound is rendered. habitat-sim issue 2632 (wrong source coordinates in its audio sensor) does not touch us: we call the engine directly (`rlr_binding.py`), without habitat-sim.

**2. The check render** (`config-mesh-check.yaml`, `RUN-mesh-check.md`). The first 200 episodes of Step 2's order that stop D rendered and whose scene files are on the Mac (70 scenes, 7,565 windows). Old and repaired mesh, 500 and 5,000 rays (the library's default), two draws each (the second with the ears 1 mm higher, as noise-v1): eight renders on one CPU machine. Gain: stop D's.

**Known before the bars were set:** on these windows stop D has 37 % near-silent out of sight and Step 2's time cue on the true side in 0.889 of the line-of-sight windows; on 8 twice-rendered episodes the louder ear was the same in 0.64 of the audible out-of-sight windows; noise-v1 found no clear help from more rays on the old mesh. **Stop C already rendered half of this repair** (boxes round the source out, 143 episodes): the time cue was on the true side in 0.497 [0.424, 0.571] of the out-of-sight steps, "not settled". In its saved clips (11 episodes with out-of-sight steps, counted now, post hoc), 5 had a box taken out: none of their out-of-sight steps stays below -120 dBFS before the gain, against 3 to 100 % of them on the old mesh, and the median level rises by 26 to 116 dB; the other 6 are unchanged (`verified`). So bar 3 is partly foreseeable, and bar 4 has a doubtful prior.

**"In sight" changes with the mesh.** With furniture taken out, about 1,200 of the 5,360 out-of-sight windows come into acoustic line of sight, mostly through furniture that is still in the picture (the reviewer's ray test). So every later split by sight names its mesh, and the `enclosed` field keeps meaning "inside another box in the scene files", also where that box has left the mesh.

**Words.** Out of sight: in neither mesh. Near-silent, audible: as in the amendment above. For the louder ear both the window and its newest second must be audible, in both draws. Louder ear: the sign of the left-right level difference over the window's newest second (T1 is given levels, not phase, so this is the cue it could use). Sides are read at 20 degrees or more off the median plane. Intervals: 95 %, bootstrap over scenes.

**Bars, read in this order:**
1. **Known answer.** The old mesh at 500 rays, draw 1, against stop D on the same windows: line of sight equal in every window, the near-silent share and the line-of-sight cue each within 0.02. A miss: nothing is read.
2. **Rays.** 5,000 are taken if, in the repaired mesh, the share of windows with the same louder ear in both draws rises by at least 0.10 with its interval above 0. Else 500.
3. **The mesh.** At that ray count the repaired mesh is used if at most 10 % of the out-of-sight windows are near-silent, and Step 2's cue in line of sight falls by at most 0.02 against the old mesh.
4. **The side out of sight.** If the louder ear is the same in both draws in at least 80 % of the audible windows, a claim about direction out of sight may be tested on this audio. If not, no such claim may rest on it, whatever a model scores.

Beside them, no bar: the share between -130 and -100 dBFS (a repair that only lifts windows into that band would pass bar 3), seconds per window, the time cue in both draws, how often the louder ear is on the source's side, how many windows came into sight. **And what a microphone noise would cover,** because -100 dBFS is far below one: per mesh and ray count, in and out of sight, the share of windows below -57.4 dBFS after the gain and below 10 dB either side of it; and on the windows above -57.4 only (their newest second too), the louder ear in both draws and the time cue on the true side. The level is 30 dB SPL per ear with the source assumed at 60 dB SPL at 1 m (hear-literature, PR #266; the source level is an assumption). So bars 3 and 4 can pass on sound such a noise would cover; whether a noise is added is decided after this render.

**What follows.** 3 passes: the repaired audio is what a retraining would use. 3 fails on the near-silent share: the windows left are looked at before anything else, and no training is asked for. 4 fails: hear-planning hears it the same day, because it decides which claim the paper can make.

**3. Kept for the gain question.** The two-ear clips of the repaired mesh, draw 1, at both ray counts, as 32-bit floats before any gain. From these the share of the encoder's cells at the floor can be computed on the Mac at any gain, without another rental.

**4. The full renders** need no rental of their own: at 500 rays stop D's 648 episodes took under 5 minutes on 31 cores, so they can be made on the training machine.

Nothing else in the plan is changed by this amendment, and it approves no rental.

### 2026-12-25: heading after 2 m as the primary measure, read in a capped closed loop (IN FORCE from 2026-12-25; hear-planning's direction; written before any training or closed loop on the repaired audio exists; approves no rental)

**The owner's answer.** hear-planning asked in the planning window "Do you want to go with short drives and the 2-metre check for the next run?"; the owner answered "but yes" (2026-12-25, relayed by hear-planning, who reads it as yes to this design: heading after 2 m as the primary measure, the loop capped at 2 m or 8 queries, no early-stop fix, no arrival result from this run). It covers the design only. The retraining and each later rental need their own yes on their own quote. The check render of the mesh amendment was running when this was put in force; none of its numbers had been looked at.

**Why.** M1 reads the first action block, which turned train-fs1 by a median of only about 2 degrees. That block covers about 1.1 m; over it even the teacher turns toward the source in about 0.71 of its routes, and after 2 m it is on the source's side in 0.83. So 2 m gives a direction more room to show. M1 is still reported beside this measure, as written.

**1. The measure.** The straight line from the start to where the walker is once it has walked 2 m; it counts as toward when that point lies on the source's side of the starting heading. Eligible: the source at least 20 degrees off the median plane at the start (M1's rule). **An episode that never reaches 2 m counts as not toward, in every condition**, whatever the cause: a predicted stop, a blocked path, or the query cap. The three causes, and the share that reaches 2 m by the side walked, are reported per condition. Beside it, no bar: the same side at the end of the walk for episodes that stopped after at least 0.5 m.

**It sees the teacher's turning** (stop D's 648 training routes, `verified`; scene-clustered 95 % intervals):

| walked | toward | of |
|---|---|---|
| 0.25 m | 0.687 [0.640, 0.732] | 406 |
| 1 m | 0.758 [0.712, 0.801] | 405 |
| **2 m** | **0.831 [0.786, 0.873]** | 349 |
| 3 m | 0.856 [0.809, 0.901] | 305 |
| 4 m | 0.903 [0.859, 0.944] | 258 |

Out of sight at 2 m: 0.834 [0.788, 0.879] of 302. 2 m and not 4 m, because fewer routes and fewer of the model's walks are that long. The routes behind the 279 development ids agree: at 2 m toward in 0.837 [0.783, 0.887] of the 208 eligible starts, and in 0.837 [0.780, 0.889] of the 196 out of sight (`verified`). The table leaves out routes shorter than 2 m; the measure would count them as not toward, but no eligible development route is that short.

**The contrast and the bar.** Intact minus ears exchanged, paired by episode. Passes when the difference is **at least 0.10 and the lower bound of its scene-clustered 95 % interval is above 0**. M1's bar was 0.15. 0.10 is proposed because a true effect of 0.15 would miss a bar of 0.15 half the time. Whether 0.15 is reached is reported too. A pass says the side of the sound moves the heading; it does not say the model arrives. **What the size means:** the teacher is toward in 0.83, so a model that followed the sound as well as the teacher would show a difference of several tenths. A pass near 0.10 is a weak influence and is worded so.

**The sentences, fixed now** (`src/heading_2m.py`, `sentence`; "underpowered, n usable starts" is added below 120):

| intact minus exchanged | what is said |
|---|---|
| at least 0.10, lower bound above 0 | passes: the side of the sound moves the heading (item 7a adds a condition) |
| lower bound above 0, mean below 0.10 | does not pass: a difference below the bar |
| the interval holds 0 | does not pass: no sign after 2 m that the model uses the sound's direction |
| the whole interval below 0 | does not pass: the walk goes away from the source's side more often with the ears as they are; not a use of the sound as meant |

A miss whose upper bound is 0.10 or more also says that an effect of the bar's size is not excluded. **Intact minus off** has no bar, and stops could earn it as well (item 7a). So "with sound the walk heads to the source's side more often than without" is said only if the lower bound is above 0 over all starts and on the pairs that reach 2 m in both conditions; if only the first holds: "with sound the walk reaches 2 m on the source's side more often; a change of heading is not shown"; otherwise "no gain from sound shown". It says nothing about direction by itself. **M1 beside it:** if M1 passes and this measure does not, it is reported as "a first turn toward the sound that is not carried into the heading after 2 m", and no claim rests on it.

**Power** (`speculative`: independent episodes, normal interval, 100,000 draws; s = the share of pairs that differ, unknown for this measure). Chance to **reach the bar**; to pass, item 7a's condition must hold too, which costs some of it (at 150 starts and 80 % reaching 2 m, a true heading effect of 0.20 reaches the bar in 0.82 and passes in 0.74):

| usable starts | s | no effect | true 0.10 | true 0.15 | true 0.20 |
|---|---|---|---|---|---|
| 73 | 0.25 | 0.03 | 0.41 | 0.76 | 0.97 |
| 73 | 0.45 | 0.03 | 0.26 | 0.51 | 0.76 |
| 120 | 0.25 | 0.02 | 0.53 | 0.89 | 0.99 |
| 120 | 0.45 | 0.03 | 0.39 | 0.71 | 0.93 |
| 150 | 0.25 | 0.01 | 0.53 | 0.92 | 1.00 |
| 150 | 0.45 | 0.03 | 0.46 | 0.80 | 0.97 |

Evidence and code: `src/heading_2m.py`, `results/heading-2m-v1/evidence.json`.

**2. Which starts.** Primary on starts that are out of sight and audible, both on the repaired audio, fixed from the renders before any model is run. Audible: the first query's window above the noise level if a noise is added, else above -100 dBFS after the gain; whether a noise is added, and its level, comes as an amendment after the check render and before any model is run. All other starts are reported apart. Expected: 196 of the 279 are eligible and out of sight on the old mesh, and only 73 of them had live encoder tokens at the start (`verified`; by level the count may differ a little). The check render, on training rooms, gives a first rate; the count itself comes from the repaired renders of these 279 starts, before any model is run. **Below 120, the bar is kept and the reading is called underpowered.**

**3. The capped loop.** An episode ends once 2 m are walked, or when the actions of its 8th query are carried out. Not 4: of train-fs1's 40 correctly decoded walks (30 on A0's training routes, 10 development ids in sampler-diag B1) 32 reach 2 m, and 7 of those need 5 to 7 queries (`verified`). No driving is forced. The paper says the episodes were cut there.

**Three conditions:** intact, ears exchanged, audio off. Off is secondary, without a bar (its sentences: item 1).

**4. Arrivals.** This run gives no success rate, SPL or arrival result, and none may be quoted from it. The early stops remain.

**5. Costs** (`speculative`; 1.07 to 1.33 USD/h; 9.2 s per query and 3.7 s per episode fitted on eval-fs1-r2, 3.5 queries per episode from A0's walks):

| item | hours | USD |
|---|---|---|
| retraining, one seed, with the renders | about 24 | 26 to 32 |
| capped loop, 279 ids, three conditions (off is a third of it), with 2 h setup | about 10.5 | 11 to 14 |
| **together** | about 34.5 | **37 to 46** |
| then: the test pass, 150 usable starts, three conditions (loop 4.5 h; setup, scene check and start renders about 3 h) | about 7.5 | 8 to 10 |
| only if more money comes: a second seed with its own capped loop | about 34.5 | 37 to 46, without a test pass of its own (8 to 10 more) |

**What the 24 h hold:** train-fs1's run took 23.9 h from creation to its end, with M0 and the decision-step gate and its data block inside. M0 (1.3 h) now falls away; the repaired renders (minutes at 500 rays), their encoder features (75 minutes for stop D's 648 episodes) and the count of audible decision steps come in. The two about cancel. So the gate is inside, and nothing is added for it.

Against 78.06 USD: the first run and the test pass fit. The first run and a second seed fit only at the low end. All three do not.

**6. The test pass is the confirming reading.** The 279 ids have been looked at, so their number is the **development reading**. The same measure, contrast and bar are then read once on test scenes no model of ours has been run on (the released model has been, on 126 of the 1,432 episodes, in Step 1). S3-12 leaves 1,432 filtered test episodes in 416 scenes, 967 of them not visible at the start.

- **Sized by usable starts, not by ids.** From the 967 not-visible ids, in Step 1's frozen order of the 5,000 (seed 20261121), scenes that build are kept, the audio of each start is rendered, and starts that are eligible, out of sight and audible (item 2) are kept until there are **150**, or the ids run out; the number reached is then reported with its power. Only those are driven, in the three conditions. If the money allows fewer, the lower number is fixed in the retraining's quote, before any output of the new model is seen.
- **Enough ids?** 70 % of the 279 are eligible and out of sight. If 37 % of those are audible (the old mesh) 150 usable starts take about 570 ids; at 88 % (the open-air share, an upper guess) about 240 (`speculative`). These are old-mesh shares: if starts come into sight on the repaired mesh as windows do (about 22 %), it is about 310 to 735 ids. Whether the test meshes build is not known: their files are not on the Mac; of the 300 development ids 279 built.
- **When it is run.** The development reading passes: yes. It misses with fewer than 120 usable starts: yes, because that miss is underpowered; but "bar reached, heading not shown" goes to the owner first at any size (item 7a). It misses with 120 or more: no, and the miss is the result.
- **If the two disagree,** the test reading is the result, and both are reported.

**The development reading may well be underpowered.** With 73 usable starts, the old mesh's number, a true 0.15 reaches the bar 0.76, 0.61 and 0.51 of the time at s = 0.25, 0.35 and 0.45; with 150, 0.92, 0.87 and 0.80. With no true effect the bar is reached in at most about 3 % (100,000 draws; hear-planning's own simulation agrees).

**Order if money is short:** the first run, then the test pass, then a second seed only if more money comes.

**7. Four rules the review of this amendment asked for** (in force from 2026-12-25). hear-planning asked in the planning window: "Do you want to add the four rules to the plan for the next run, knowing rule 1 costs a bit more than I first said? This doesn't approve any spending." The owner: "sure as long as we have enough  money for it" (relayed by hear-planning, who reads it as yes to (a) to (d)). **The condition:** the first run plus the test pass fit the credit. The credit is read again after the check render and stands in the retraining's quote; if the two no longer fit at the high end, hear-planning is told before that quote goes out. No rental is approved.

- **(a) The bar must not be passed by stops alone.** If exchanged ears only made the model stop more often, the bar could be reached with no change of heading: in 0.42 of simulated readings when 2 m is reached in all intact walks and in 80 % of the exchanged ones and the headings are drawn independently (0.54 when they are the same in both; the first reviewer's simulation). So "the side of the sound moves the heading" is said only if **the same contrast on the pairs that reach 2 m in both conditions also has its lower bound above 0**. That lets such a case through in 0.03. The price: a true heading effect of 0.20 passes in 0.74 instead of 0.82 (`speculative`: 150 starts, independent, 80 % reaching; `guard` in `src/heading_2m.py`). Bar reached but this missed is called "bar reached, heading not shown". It applies to the test reading too. If the development reading ends so, the test pass is not started and it goes to the owner first.
- **(b) The mesh amendment's bars.** Bar 3 missed: nothing is trained. Bar 4 missed: the retraining is not asked for until hear-planning has decided, because no claim about direction out of sight could rest on such sound.
- **(c) The gate before the capped loop** is the decision-step gate, as for train-fs1 (amendment 2026-12-10, item 3, reading 5), read on **the frozen 544 decision steps, minus those in sight on the repaired mesh, minus those whose window is not audible on it** (item 2's rule); boxes are only taken out of the mesh, so a new selection by the same rule gives the same steps. M0 is not run. Before training, the audible held-out decision steps and scenes are counted from the repaired renders, and the number below which the gate is **unreadable** is written down with its power; the frozen set lies in only 9 scenes, on the old mesh 146 of its steps in 6 scenes are audible, and reading 5 needs every leave-one-scene-out mean below 0. If the count on the machine makes it unreadable, **the training still starts**, provided the retraining's quote said so before the owner answered it (hear-planning, 2026-12-25). That quote states in plain words the forecast of audible held-out steps and scenes from the check render against the number below which the gate is unreadable, and that below it the training goes on and the driving test needs the owner's own word. If the forecast itself says "probably unreadable", hear-planning gets it before the quote goes out. Unreadable or missed: no loop is asked for by default; the owner gets the result the same day and may still ask for it (F5's clause).
- **(d) The test set, "touched once" (S3-12, O7).** The confirming pass is that one use. Its starts are closed to any tuning. A second seed, if bought, is driven on the same starts; that is declared now, and how two seeds are read together is written before it is quoted. A later arrival result uses only test **scenes** not driven here; scenes only rendered to see whether a start is audible stay open, because no model output is seen there (hear-planning's clarification of what the owner was asked, "rooms we haven't driven in"). If 150 starts are driven out of the first 240 to 570 ids, about 120 to 125 scenes are used and about 290 remain, with about 890 filtered episodes, 540 of them not visible at the start (`verified` counts of the lists, drawing the 150 at random because the audible ones are not known yet).

### 2026-12-25: a probe on the repaired sound: can the source's side be read out of sight at all? (hear-planning's direction, 2026-12-25; the rule, written and pushed before any feature or probe on the repaired clips is computed; Mac only, nothing rented)

**Why.** mesh-check-v1 missed bar 4, and post hoc the louder ear is on the source's side out of sight no more often than by guessing. The heading measure needs sound that says where the source is. If a probe cannot read the side either, there is no evidence worth paying for a retraining on it. **No quote for the retraining goes out before hear-planning has read this result.**

**Known when this was written:** the reading of mesh-check-v1 and its post hoc sides (LOG 2026-12-25), stop D's probe scores on the old mesh (level and phase, newest second, probe (b): 0.738 out of sight, 0.923 in sight with probe (a)), and that stop D's score out of sight rested partly on near-silent windows.

**1. Data.** mesh-check-v1's saved two-ear clips, repaired mesh, draw 1, at 500 and at 5,000 rays, each read apart. 200 episodes, 70 scenes. Stop D's gain and features unchanged: per one-second bin and mel band the level difference between the ears, and the cosine and sine of their phase difference.

**2. The probe** is stop D's, settings unchanged (linear, 36 azimuth classes, 4,800 updates, seeds 0 to 2, two folds over scenes; the folds are stop D's own, `split.json`). Score: balanced left/right accuracy with a 95 % interval over scenes. The newest second is the headline form, as in stop D; the mean over the 10 bins is reported beside.

**3. Windows.** Tested: out of sight in both meshes, audible (above -100 dBFS after the gain, the window and its newest second), the source at least 20 degrees off the median plane. Trained (probe (b)): the same windows of the other fold's scenes, in any direction. **One departure from stop D, on purpose:** it trained on near-silent windows too; those carry a phase nobody could hear and would teach the probe something else. Stop D's way is reported beside.

**4. Known answer first.** Probe (a), trained on all windows, tested on the windows in sight on the repaired mesh at least 20 degrees off, level and phase together, newest second: two ears **at least 0.85**, ears exchanged at most 0.20, one channel in both ears at most 0.60. Stop D had 0.92, 0.08 and 0.49 with three times the episodes. A miss at a ray count: nothing is read at that ray count.

**5. Features and targets.** Level only, phase only, both. The target that decides is the source's side. Beside it, a probe trained and tested on the way there, the point 2 m ahead on the teacher's walk, tested where that point is at least 20 degrees off.

**6. The decision, on both features, the source's side, newest second, 500 rays** (bar 2 of the mesh amendment stays as read):

| balanced accuracy | what follows |
|---|---|
| at least 0.65, lower bound at least 0.55 | **GO**: hear-planning takes the retraining up again |
| under 0.60 | **NO**: no evidence worth paying for |
| anything else | goes to hear-planning |

Why these levels: a model that followed a cue of accuracy p perfectly would show at most about 2p - 1 between intact and exchanged ears. p = 0.55 is the ceiling at the heading measure's bar of 0.10; 0.60 is a ceiling of 0.20, and no model follows perfectly. **A NO does not mean "no information":** it is one window, a simple probe and 200 episodes. The mean form reaching GO where the newest second does not goes to hear-planning too. If only 5,000 rays reach GO, that goes to hear-planning as a proposal for a post hoc amendment with its cost; nothing is switched.

**7. Beside, no bar:** the score on exchanged ears and on one channel; the first windows of the episodes apart (the heading measure begins there; post hoc lead of hear-planning: the louder ear, mean of the two 5,000-ray draws, is right there in 0.64 [0.52, 0.76] of 87); by whether the source sat inside another box.

**8. Also reported, for a possible other question, which would be the owner's choice:** the engine's diffraction and transmission settings as rendered, and how many starts have the source outside the camera's view but in acoustic line of sight on the repaired mesh, among the 279 development ids and, as far as the files on the Mac allow, the 967 test ids.

**Not covered:** the encoder's own tokens (T1) on the repaired sound; its weights are not on the Mac. Code: `src/repaired_probe.py`.

**9. Detour groups, no bar** (hear-planning's addition, 2026-12-25, written after the probe's features had started and before any score was computed; the levels in item 6 are unchanged). Ground, not reviewed by us: hear-literature reports that without line of sight direction estimates usually point at the doorway or edge, and that one close case (BCNav, arXiv 2609.37084) finds them usable under mild occlusion and random where the way round is more than about twice the straight distance. **Detour ratio** = the horizontal length of the teacher's walk still to go plus the straight horizontal piece from its end to the source, over the straight horizontal distance from the listener to the source. Groups: under 1.5, 1.5 to 2, over 2. Per group, with windows and scenes: the probe (both features, newest second), the louder ear of the newest second and the time cue, against the source's side and against the way there, on the windows of item 3 and on the first windows. The starts are counted in the same groups: 279 development ids and, from check 3's saved route lengths (route over straight distance, camera to box), the 967 test ids. **The first 10 ms:** the telephone rings once a second after half a second of silence, so the saved clips hold clean onsets. The ring used is the last whose full second fits in the window; its arrival is the first 1 ms frame, within 150 ms of the dry onset, whose two-ear energy is 10 dB above the loudest 1 ms frame of the 50 ms before the dry onset. The louder ear of the 10 ms from there is set against the louder ear of the second from there; rings with no such rise are counted as having none. A narrowing to mild detours would be a choice made after seeing this: it would need its own dated amendment, the untouched test scenes and the owner's word, since it changes the question.

### 2026-12-26: the source beside or behind, nothing in between (hear-planning's direction on the owner's "yeah thats fine", planning window, 2026-12-25; written before any sound of these starts is rendered and before any probe or model is read on them; approves no rental and no download)

**The question.** The robot starts with the sounding object outside its picture and nothing between them. Does two-ear sound make it head toward the object? It replaces the out-of-sight question of the amendment "2026-12-25: heading after 2 m", which the probe answered with NO. That amendment stays in force except where item 7 below says so.

**Known when this was written:** the counts (`results/side-starts-v1/counts.json`), the walks' geometry (`walks.json` beside it), and that stop D's probe reads the side in acoustic sight in 0.876 of mesh-check-v1's windows. While the probe's reader was tried out on 70 old starts of mesh-check-v1 in acoustic sight, at any angle and with made-up labels for the parts, it printed 0.77 for the side; item 6's levels were already in the code and were not changed. No sound of a new start exists.

**1. A start.** A point of a GN-Matrix route (every 0.5 m along it) and a heading of our choice, such that:
- the source is at least 2 m away and in acoustic sight: the straight line from the ears to the box's centre is free on the repaired mesh; the route ends within 1.5 m of the source and has at least 2.5 m left;
- the source's box is outside the picture (half width 43 degrees), tested on a grid of points of its surface; with a finer grid one of 716 starts of the first draw shows a sliver of its box (review of #275);
- the route it starts from spreads at least 0.2 m (standard deviation) along both axes of the world. GN-Bench-Tools fits its map from the world to the scene's picture to the episode's own route, each axis by itself and in 32-bit numbers. On a route that hardly moves along one axis that axis' scale is rounding noise, or the identity if it does not move at all, and a robot that leaves the route sees the wrong place or a turned picture. Rebuilt here in the same arithmetic, the map equals 684 of the 686 maps stop D saved to the last bit, the other two within 0.0000005 (`verified`). On all 13,516 of 17,685 routes that pass this rule it turns a heading by less than 0.03 degrees. The rule holds for the test starts too. Of eval-fs1's 279 episodes one had the wrong map by more than 0.05 m one metre beside its route;
- the source lies 60, 75, 90, 105, 120, 135 or 150 degrees to the left or right of the heading;
- **there is as much room to turn the wrong way as the right way:** the same turn, an arc of 0.8 m radius through the same angle and 0.5 m on, clears walls and label boxes by 0.15 m on both sides. Otherwise the open side of the picture would give the source away (hear-planning's point). Only 0.28 to 0.58 of the places with room on the source's side, by angle and split, also have it on the other.

The starts have to be turned by us: no GN-Matrix route starts more than 90 degrees off its own direction, and of the 351 training starts that already have the source out of the picture and in acoustic sight 15 lie between 110 and 160 degrees.

**2. Angles, and which of them the bar is read on** (fixed now). Beside: 60 to 105 degrees. Behind to one side: 120 to 150. **The bar is read on both together, every start with the same weight.** Each of the two parts, and the angles 60 / 75 to 105 / 120 to 135 / 150, are reported with their intervals and without a bar. The sentence "beside or behind" is said only if the lower bound is above 0 in each part; if it is in one only, the sentence names that part.

**Straight behind is left out:** within 20 degrees of 180, left and right trade places with a small turn, the two ears hear nearly the same, and exchanging them changes little. The 20 degrees are not taken from a result of ours: they are the rule this project has used since Step 2 for the line straight ahead (a side is only scored at least 20 degrees off the plane between the ears), applied to the same plane behind the head. Development holds 25 such starts; they are too few to say anything and are not run. The largest angle used, 150, is 30 degrees off.

**Front and back:** a source at 60 and one at 120 degrees differ little between the ears. A model that mixes them up still turns to the right side, only not far enough, so the measure, which scores the side, is not touched by it. How far the model turns is reported by angle.

**3. The starts, drawn once** (seed 20261226; scenes in random order, each start to the part and side with the fewest so far and there to the angle used least; an object only once per split). Walks that would need a sharper turn than any of the teacher's own steps (19.1 degrees per 0.15 m) are dropped and drawn again.

| set | scenes | starts | beside, left / right | behind to one side, left / right |
|---|---|---|---|---|
| training (train-fs1's scenes) | 56 | 391 | 97 / 98 | 98 / 98 |
| held out (train-fs1's 14) | 14 | 81 | 20 / 20 | 20 / 21 |
| development, at most two per scene | 155 | 221 | 67 / 71 | 42 / 41 |
| test | at most 416 | at least 150, one per scene | even | even |

- **The easiest angle weighs most:** 62 of the 138 development starts beside are at 60 degrees, because few places allow a wider turn both ways. The intervals by angle are there to show it.
- **Power** (#267's function, independent starts, `speculative`): with 221 development starts a true difference of 0.15 reaches the bar in 0.94 and 0.86 of the draws (a quarter and 0.45 of the pairs differing), one of 0.10 in 0.48, none in at most 0.01; with 150 test starts 0.92 and 0.80. 221 and 150 are above the 120 below which a reading is called underpowered.
- **Test is an estimate:** its scene files are not on the Mac. At the development share, 155 of 241 scenes, about 265 of the 416 test scenes would give a start (`speculative`). Geometry only is used to draw them; no model and no probe is run on them before the confirming reading. One start per scene uses at least 150 of the 416 test scenes and leaves at most 266 for a later arrival result, where #267's item 7d expected about 290.
- **What the counts rest on:** walls and label boxes, not the simulator's own floor maps. If the owner allows the floor maps to be downloaded, every walk is checked on them, walks that leave the free floor are dropped, and the draw is made again by the same rule before anything is rendered. The tables are then restated in a dated note.

**4. The walks to train on.** WNM-3D learns from walks. A turn on the spot cannot be written in its action format: the labels take the turn from the direction of movement, and the closed loop counts a block of less than 0.15 m as a stop. So a walk leaves along the start's heading, turns on an arc of 0.8 m radius toward the source's side (11 degrees per 0.15 m; the teacher's 99th percentile is 14) and joins the GN-Matrix route 1 to 2.5 m further on. It is smoothed with GN0's own nine-point triangle, resampled every 0.05 m, and the camera's headings follow GN0's rule, made in world coordinates and then taken to the scene's frame, as GN0 does it: rebuilt here, that rule gives all 686 saved pose files of stop D back to 0.00001 degrees (`verified`).

**Which walks: OPEN, the owner chooses** (costs `speculative`, 1.07 to 1.33 USD per hour, the training itself unchanged at 2,200 steps):

| | (i) new walks, beside and behind: **recommended** (hear-planning, hear-experiment) | (ii) GN-Matrix's own walks, beside only |
|---|---|---|
| walks and training windows | 391 walks, 10,370 windows, 1.1 h of video | 124 walks in the same scenes, 3,739 windows |
| against train-fs1's 13,168 windows | 0.79 | 0.28; each would be seen about 3.5 times |
| evaluated on | item 3's starts | the starts at 60 to 105 degrees only; development 152 at one per scene |
| the claim | beside or behind to one side | beside |
| retraining, capped loop and test pass together | about 42 h, 45 to 56 USD | about 39 h, 41 to 52 USD |
| risk | the walks are ours; the video of a walk GN-Matrix does not have is untried (item 5) | few windows, so a miss would say little |

Either way half of every batch comes from these walks and half from train-fs1's 377 routes with the repaired sound, so the model does not forget ordinary walks.

**5. The video check for (i), before any training step** (`src/export_walks.py`, `config-side-probe.yaml`). Six training walks in six scenes, three beside and three behind to one side, are sent through GN0's released collector with only the positions and the first heading replaced, then through WNM-3D's converter. All must hold:
- as many rendered poses and video frames as the walk has; every camera place within 1 mm of the one asked for, every heading within 0.1 degrees;
- the same places within 0.05 m, one map cell, of the frame the sound was made in, so that picture and sound belong together;
- the converter writes every third place of the walk, within 1 mm, so that the action labels are the walk's own. (It spaces a path again by its length. The walks are therefore spaced until that rule leaves them where they are: 0.001 mm on all 693, tested on the Mac.) It has no second spacing to survive: GN0's collector spaces points again only inside `_line_of_sight_positions`, which our replacement leaves out, and renders one frame per place after that (gn0/collection/trajectory_video.py, lines 44 to 48 and 130 to 132 at c927781);
- a released walk sent through the same replacement gives the released collector's video back: mean pixel difference at most 2.0 in the median frame and 10 in the worst (Step 2's limits), as many frames.

Step length and turn limits are already checked on the Mac, for all 693 walks (largest step 0.151 m, largest turn 19.0 degrees). **A video without any fault passes:** its places, GN0's heading rule and the simulator's own map of each episode were put through the check's own code (`side_walks.py perfect`, `results/side-starts-v1/perfect-video.json`). All 472 training and held-out walks pass, places within 0.0006 m and headings within 0.017 degrees (`verified`). The 221 development walks pass too, with guessed corners for the scene's map, because theirs are not on the Mac. Three reviews of #275 found that the earlier versions could not have passed: more than half of the walks failed on the places the converter writes, then 4 of the 6 on the headings, then 1 of the 6 on the map's rounding.
**If it fails:** results and logs are copied off, the machine is destroyed, and it goes back to hear-planning. No switch to (ii), no training, no second try on the same rental.
**Where:** on its own small rental together with the sound for item 6 (`RUN-side-probe.md`), for about 0.20 USD more than the sound alone. As the first stage of the training rental it would cost about 0.10 USD when it passes, but a failure would have paid for the set-up and downloads of the large machine, about 3 USD (train-dagger 3.30, eval-fs1 3.05, both ended right after set-up), and be found weeks later. The poses and labels of all walks are checked again by the same code on the training machine before training starts.

**6. Can the side be read at these starts? The probe, its bar written before anything is rendered** (`src/side_probe.py`). Sound: the repaired mesh, 500 rays, one draw, all 693 walks of item 3 (no test start). Stop D's probe and features, level and phase, newest second. **Tested on the window that ends at the start,** when nothing has moved; trained on the windows of the first 2 m of the walks in the other half of the scenes. First the machine: the first 60 episodes of mesh-check-v1 are rendered again; in acoustic sight, at least 20 degrees off, the time cue's side must agree with the saved render in at least 0.95 of the windows and the level differ by at most 1 dB in the median. Two draws on one machine give 0.972 and 0.45 dB on these 391 windows; on the first 20 episodes alone, the first version of this rule, it was 0.86 dB, too close to the limit (review of #275). **Then the known answer,** with the levels of the probe amendment of 2026-12-25: on the walks' later windows within the first 2 m, in acoustic sight, the source at least 20 degrees off, two ears at least 0.85, ears exchanged at most 0.20, one channel at most 0.60. The 20 degrees are off the plane between the ears, as in the other side readings. If either is missed, nothing is read, the scores at the starts are not even computed, and it goes to hear-planning: a NO must not come from a fault of ours.

| balanced left/right accuracy at the starts | what follows |
|---|---|
| at least 0.80 with its lower bound at least 0.70; **and** each part at least 0.65 with its lower bound at least 0.55; **and** ears exchanged at most 0.30, one channel in both ears at most 0.60 | **GO**: the sound says the side; the quote for the retraining may be written |
| under 0.65 | **NO**: no quote |
| anything else | goes to hear-planning |

Why these levels: a model that follows a cue of accuracy p without fail shows at most about 2p - 1 between intact and exchanged ears. 0.80 allows 0.60, six times the bar, so a model following one time in six would still reach it; 0.65 allows 0.30. They are higher than for the out-of-sight probe because nothing is in the way here and stop D's probe already had 0.88 to 0.92 in sight. Reported beside, no bar: by angle, by set, level only, phase only, the error in degrees. **A GO says a simple probe can read the side from level and phase. It does not say that MiDasheng's tokens carry it or that the model will use it.**

**7. What stays and what changes in "heading after 2 m".**

Stays: the measure (the side of the straight line from the start to the point 2 m on), the loop that ends at 2 m or the 8th query, the bar (intact minus exchanged at least 0.10, lower bound above 0), the condition that the heading itself differs on pairs that reach 2 m, the underpowered rule below 120, the four rules, that no success rate is given, and the test pass as the confirming reading.

Changes:
- **the starts** (its item 2): item 3 above instead of the 279 development ids and the 967 test ids; "eligible" is item 1 above; audible stays as defined there, read from the renders before any model is run;
- **the training set:** item 4 above, with the repaired sound;
- **the gate before the loop** (its item 7c; the set and the limit below are replaced by the amendment "the gate on the development walks") cannot be read on the 544 frozen decision steps, which were picked for being out of sight. It is read instead, with the same five readings and the same consequence, on the 81 held-out walks of item 3, at the steps where the source is still out of the picture and the window is audible (agreed by hear-planning, 2026-12-26). Counted from geometry (`results/side-starts-v1/gate.json`, `src/side_gate.py`): **565 steps in 14 scenes**, 7 per walk in the median. Of these 152 are beside, where 12 of 40 walks have only the first. So the gate rests mostly on "behind to one side".
  - **Steps of one walk are not independent.** The interval resamples whole scenes, so it does not count them as if they were, and 565 steps say much less than 565 separate ones.
  - **Unreadable below 350 steps or below 10 scenes,** the point where a real effect would still be found about every second time. Simulated with train-fs1's own differences, borrowed scene by scene and walk by walk: if the effect were the size it was there, reading 5 would come out in 0.67 of the cases with all 565 steps, in 0.50 with 10 of the 14 scenes, in 0.43 with 8; if it were twice that, in 0.98 or more of all these; with no effect in 0.01 to 0.02. The limit was set and confirmed by hear-planning on 2026-12-26, before any render, and is not moved after them. (Before the second review of #275 this said 0.84 and set the limit at 280 steps: the simulated effect was 14 % too large.) `Speculative` as a forecast: the differences are borrowed from only 9 scenes and 34 episodes, train-fs1's effect came from other steps, and on that run's 168 windows with live tokens it was not shown.
  - **As in #267:** before training, the audible steps and scenes are counted on the renders and written down with this number; the retraining's quote gives the forecast; if it is unreadable the training still starts, provided the quote said so; missed or unreadable, no loop is asked for by default and it goes to the owner the same day, who may still ask for it.
  - **Under (ii)** the set is held-out starts beside only, drawn by the same rule at up to eight per scene: 81 walks and 313 steps in 14 scenes. The chance is then 0.50 with all of them and 0.42 with 12 scenes, so by the same limit, a chance of one half, it is unreadable as soon as a scene is lost: the quote would have to say "probably unreadable";
- **a named secondary reading: the side after the first block** (hear-planning, 2026-12-26). It is M1 as S3-14 defines it, the sign of the turn of the first 8 actions, scored on item 3's starts: the only part of the walk chosen without the source in view. Reported in all three conditions, each share toward the source with its 95 % scene interval, and the two differences, intact minus exchanged and intact minus off, with theirs. **No bar, and no claim rests on it.** M1's old bar of 0.15 and its sentence in #267 are not used for it here;
- **what may be claimed** (planning's call, 2026-12-26; adds a condition to the claim, not to the bar): "two-ear sound makes the robot head toward the source" needs the bar passed **and** intact minus audio off with its lower bound above 0, over all starts and on the pairs that reach 2 m in both. If only the bar passes: "the side of the sound moves the heading; no gain over silence is shown". If only the second holds: no claim about the ears.

**8. The same episodes and the same noise in all three conditions.** One frozen list of starts is driven intact, with ears exchanged and with audio off, in that order, on one machine with one build, and compared start by start. A start that fails to run in one condition is left out of all three and counted. **The noise:** WNM-3D's action head makes a new generator with the fixed seed 1140 for every query, so the first query of a start has the same picture and the same noise in all three conditions and only the sound differs. Later queries use the same noise again, on whatever the robot sees by then. Nothing stops this; the run records the seed per query and compares it across conditions before anything is read. The limit it brings: every result holds for that one noise draw, the release's own. Step 1's repeats were identical in 30 of 30 episodes.

**9. The source comes into the picture on the way.** On the teacher's walks it does so within 2 m in 0.99 of the starts: after 0.25 m in the median beside, after 1.2 m behind to one side. What this does to the reading:
- **The first block is chosen before anything new is seen:** 8 steps of 0.15 m, 1.2 of the 2 m, from the start's picture and the sound alone.
- After that the model may see the object. The instruction is "Go to the sound." and names none, so the picture does not say which object sounds; but it can help the robot go on toward something it has turned to. So the heading after 2 m is not a measure of hearing alone, and the paper says so.
- It cannot make intact and exchanged differ by itself: both begin with the same picture, and whatever is seen later follows from the way the robot turned.
- The side after the first block, which has no such help, is the named secondary reading (item 7).

**A shortcut that is left:** item 1 evens out the room to turn, not everything a room's picture says about where objects stand. It is the same in both conditions, so it cannot pass the bar. It is measured by the audio-off runs: their share toward the source after 2 m against one half.

**10. Whose is what.** WNM-3D's (arXiv 2608.07267 and its release): the model, its weights, action format, training recipe, video collector and converter (GN0), the fixed noise seed. GN-Matrix's: the scenes' routes, targets and end points. SoundSpaces 2.0's: the sound engine and its settings. **Ours, from no paper:** the audio input (PLAN, Step 3), the repaired mesh, the starts and their angles, the room-to-both-sides rule, the arcs, half of every batch from them, the 2 m measure and its bar, the probe's levels, the checks.

**Not decided here:** a microphone noise (#266), the retraining's quote, the test starts. Code: `src/side_starts.py`, `src/side_walks.py`, `src/side_probe.py`, `src/side_gate.py`, `src/export_walks.py`, `src/side_probe_blocks/`.

**Note, 2026-12-26 (hear-planning): all 748 training episodes set the scaling of the actions,** as every training episode did in train-fs1; there the 85 held-out ones did too, because they lay in the same folder, here only the training ones do. This departs from the release's default, the first 512.
It is not a tuning choice: the range from those 512 is within 2.5 % of the range from all 748 in every channel (the review of #283).

**Note, 2026-12-26 (hear-experiment): where poses and labels are checked.** Item 5 says the poses and labels of all walks are checked again on the training machine before training. They are checked before that machine is rented instead: the poses on the data machine, the converted labels of all walks and routes, places and headings, on the Mac (`side_data.py labels`). The training machine checks every file by its hash against what was checked there. No check is dropped.

**Note, 2026-12-26 (hear-planning; no output of the new model exists): what is said about the two parts.** Item 2 stands: the bar is read on all starts together, and "beside or behind" is said only if each part's lower bound of intact minus exchanged is above 0. Added: if only one part shows it, the sentence names that part **and says that the other is not shown** (`side_loop.py` prints it so).

### 2026-12-26: the gate on the development walks

**In short:** the check between training and the driving test (item 7 of "the source beside or behind" above) is read on the development walks instead of the held-out ones. Fourteen rooms would miss a real effect about one time in three; the development starts lie in 155. Agreed by hear-planning on 2026-12-26, before any sound of these starts exists and before any output of the new model. Everything here is geometry and a simulation; no model has been run.

**What replaces what.** In item 7, "the gate before the loop" with its sub-points, only this changes:

- **The set:** the 221 development walks of item 3 alone. Of each walk the **first 4 steps**, or fewer if the source comes into the picture earlier; of these, the ones whose window is not audible (#267's rule) are dropped and **not replaced by later ones**. A step is one decision, 0.15 m of the walk. Four, so that a few long walks do not make up the set: 592 steps in 155 scenes, 266 of them beside (`results/side-starts-v1/gate-development.json`, `src/side_gate.py --set development --most 4`, `verified`). Every one of them has the 8 further steps that keep a sample's first block free of padding (the rule of 2026-12-10); of the 565 held-out steps counted in item 7, 32 do not (found while writing this).
- **The conditions:** intact and ears exchanged. Audio off, the zeroed conditions and the control set of 2026-12-10 are not scored here. `targeted_read.py` still asks for a control set, so its reader is changed, with a test, before the retraining is quoted.
- **The reading:** the five readings and their order are unchanged: action loss, intact minus exchanged, scenes resampled. Reading 5's sentence would be untrue in these rooms, so here it is: **"at decision steps the model uses the sound's direction (open loop, development rooms that neither our run nor the released model trained on, before the source is in the picture)"**.
- **Unreadable below 205 steps or below 55 scenes,** by the same measure as before: there a real effect would be found about every second time. Counted on the renders before training, fixed now, not moved afterwards. It holds under (i) and (ii).
- **Missed or unreadable:** unchanged. No loop is asked for by default, the owner gets the result the same day and may still ask for it; the training still starts if the count makes the gate unreadable, provided the quote said so.

**The held-out walks** are dropped from the gate and no video is made of them. They are not moved into training: the split stays train-fs1's. Their sound is still rendered, because the probe of item 6 uses it.

**How often it would find an effect the size of train-fs1's** (`speculative`):

| | all scenes | 93 scenes | 70 | 55 | no effect |
|---|---|---|---|---|---|
| (i) beside and behind | 0.93 | 0.75 | 0.60 | 0.50 | 0.01 |
| (ii) beside only: 217 walks, 487 steps, 152 scenes | 0.91 | 0.70 | 0.56 | 0.44 | 0.01 |

These are rough sizes. The spread of the differences is borrowed from only 9 scenes and 34 episodes of train-fs1, other steps in other rooms, while the table speaks of up to 155 scenes; and train-fs1's effect was not shown on its 168 steps with live tokens. How many of the starts are audible is not known before the render.

**So item 7's "probably unreadable" under (ii) no longer holds.** It was true of the held-out set. With this gate (ii) is checked nearly as well as (i), and its chances are no reason to choose between them. But the gate's walks turn on our own arcs under both, so **their video needs the video check of item 5 under (ii) as well**; it is not left out there. Under (ii) the gate has up to two starts per scene and the loop item 4's 152, one per scene, so they share only a part of them. The other differences in item 4's table stand.

**Two corrections to the amendment above** (last review of #275): item 9's "within 2 m in 0.99 of the starts" is 0.98 in the final draw, 0.94 on the held-out walks. Item 1's "less than 0.03 degrees" is exact for the 12,274 routes whose map corner stop D saved; for the other 1,242 it rests on guessed corners, and one guess goes above it. The video check is not touched: its walks have saved corners. The test estimate, "about 265", is 268 by the same arithmetic.

**What it costs in evidence.** The gate and the development reading of the loop now share their starts, and the first step of a walk is the loop's first query. The loop is driven only if the gate has passed on them, unless the owner asks for it after a miss. So:

- the two are **not separate evidence** and are never counted as two results;
- the development difference will **tend to come out too large**, because it is only read when the same starts have already shown an effect;
- **the paper rests on the test pass,** whose starts and scenes no model of ours has touched (the released model has been run on 126 of the 1,432 filtered test episodes, in Step 1).

In return the gate is read in rooms that neither our training nor the released model's has used; the held-out rooms are new only to ours.

**What it costs in money** (`speculative`): a scored step took 2.5 s per condition with train-v1 (3,760 in 155.6 min), so about 50 min, and about half an hour for the video and the features of 221 walks: 1.4 to 1.8 USD, against 0.8 to 1.0 for scoring the held-out steps alone. The retraining's quote names it as about 1 USD more, and says whether the 155 rooms have to be downloaded a second time for the loop, which is a rental of its own.

**For the owner:** they agreed to #267's gate as one on held-out decision steps. The change of rooms is hear-planning's and is told to them with the retraining's quote.

### 2026-12-26: backing up is not walking (a note to "heading after 2 m")

**In short:** when the robot is stuck, GN0 moves it back by itself, 8 times 0.08 m, at most twice in a walk, without asking the model. Those metres were counted as walked. From here on they are not. Decided by hear-planning on 2026-12-26, before any model has run on the new starts; found by the review of #277.

- **The rule.** Metres of a stall recovery count neither in the cap nor in the reading. The place at 2 m, the bar of 0.10, the contrast, the 8 queries and "not toward" for a walk that ends short all stay.
- **Where it was found:** on train-fs1's correctly decoded walks (30 on A0's training routes, 10 of sampler-diag B1). In 9 of A0's walks part of the 2 m is backing up, and one of these ends 0.45 m from its start.
- **What it changes there** (`src/stall_recount.py`, `results/heading-2m-v1/recovery.json`, `verified`): **24 of A0's 30 walks reach 2 m within 8 queries instead of 25,** with B1 31 of 40 instead of 32. The side changes in 2 walks. A walk with a recovery needs more queries (two now need all 8). These walks were driven before recoveries were logged, so a recovery is told there by its steps, 0.08 m straight back, at least 3 in a row.
- **Not covered by the rule:** the metres walked forward again after a recovery do count, so a robot that runs into the same wall twice can still reach 2 m.
- **Does the evidence of 2026-12-25 hold?** Yes: the cap was chosen because 32 of 40 walks reach 2 m, now 31. Its power table assumed that 80 % do; at 77.5 % a true heading effect of 0.20 passes at 150 starts in 0.71 instead of 0.74 (`speculative`, the same simulation). The cap stays at 8 queries.
- **Reported beside, no bar:** the measure as first merged, with the recovery metres counted, so that a reader sees whether this rule matters; and per condition how many walks had a recovery and how many ended short, and why. A walk that uses up its 8 queries after a recovery is called "blocked path", one without "query cap": GN0's own "blocked" comes only at the third stall, after 9 queries, which the cap never reaches.
- **A difference between conditions that only walks ending short carry is not a difference of heading.** The condition of item 7a, the pairs that reach 2 m in both, already guards against it.

### 2026-12-26: a hiss in both ears

**Status: in force.** hear-planning asked the owner on 2026-12-26 in the planning window: "Do you approve all three: adding the fixed quiet hiss everywhere, the 115 MB download from Hugging Face to your Mac, and one Vast.ai rental for the audio check and test video costing at most $1?" The answer: "yeah i said yes to the experiment agent" (relayed by hear-planning). What the owner had said in the experiment window was "sure", to a question about the walks, the download and the rental; the hiss stood in the list above that question as hear-planning's to ask. So the hiss rests on the answer in the planning window. Written before any sound of the new starts was made.

**In short:** simulated ears are perfectly quiet, so a model could use differences no microphone would pick up. We add a fixed, faint hiss to each ear, about as loud as a quiet room, everywhere the model or a check listens. It closes the open point of #267 item 2 and of "the source beside or behind".

**1. The hiss.** Gaussian, independent in the two ears, **-44 dBFS on the raw renders, which is -57.4 dBFS after our gain of -13.4 dB**, defined at 44.1 kHz before anything is resampled. That is the level of the note merged with #266: 30 dB SPL per ear if the source is 60 dB SPL at 1 m. **The 60 dB is our assumption;** nothing in the renders is calibrated, and only the distance between the two levels counts. Independent hiss at 30 dB stands for microphone and quiet room together; a real room's noise would be partly the same in both ears.

**2. The same hiss in every comparison.** The seed is fixed per episode and the hiss runs on through the clip or the drive by time. **Which draw:** seed 20261226 with the episode's id, draw 0, the default of `hiss` in `src/ear_noise_trial.py`, everywhere. It is named here after the trial below had shown its three draws, 0 with both controls inside their limits and 1 not; it is the first and the default, not chosen for that, and it is not changed after the render. Intact and exchanged hear the same draw, exchanged with the ears. Audio off stays what it is, the model's switched-off branch, without hiss. **A limit: one draw per episode, in training as well,** because the encoder's features are made once; every result holds for that draw. The model can also recognise a training walk by its hiss. That does not tell it the side elsewhere: the gate, development and test starts have other ids and so other draws, the seed comes from the id and not from the side, and intact and exchanged share it.

**3. Where.** Training, the gate, the probe, the driving test, development and test. The comparison of a machine's sound with mesh-check-v1 stays on the clean sound, as that render has none.

**4. "Audible"** (#267 item 2) becomes: the clean window and its newest second are both above -57.4 dBFS after the gain, instead of -100. The limits below which the gate is unreadable (205 steps, 55 scenes) stay.

**5. The probe's bar does not move,** now or after the render: 0.80 with its lower bound at least 0.70, each part at least 0.65 with at least 0.55, exchanged at most 0.30, one channel at most 0.60, under 0.65 a NO, and the known answer first, all as merged in #275. It is read **with** the hiss; the score without it is reported beside, no bar.

**What the hiss does on sound we already have** (`src/ear_noise_trial.py`, `results/ear-noise-v1/trial.json`, `verified`; mesh-check-v1, repaired mesh, 500 rays; three draws of the hiss):

| | no hiss | proposed | source 10 dB quieter |
|---|---|---|---|
| windows above the hiss, in acoustic sight (3,335) | | 1.000 | 0.999 |
| the same, 2 m or more away and 60 degrees or more off (366) | | 1.000 | 1.000 |
| windows above the hiss, out of sight (4,230) | | 0.916 | 0.836 |
| known answer, two ears (325 windows; needs 0.85) | 0.968 | 0.947 to 0.963 | 0.922 to 0.954 |
| known answer, one channel (at most 0.60) | 0.528 | 0.500 to 0.584 | 0.500 to 0.528 |
| 70 old starts in sight, two ears | 0.772 | 0.795 to 0.807 | 0.783 to 0.807 |
| of these, 20 degrees or more off (31) | 0.892 | 0.935 to 0.967 | 0.943 to 0.952 |
| of these, nearer the middle (39) | 0.667 | 0.673 to 0.705 | 0.669 to 0.697 |

- **A source 10 dB quieter changes little here,** so in sight the result does not hang on the 60 dB we assumed. Out of sight it covers more.
- **What to expect of the probe** (`speculative`). Over all 70 old starts the score lies right at the bar of 0.80, so "goes to hear-planning" is a real possibility and is not a reason to move the bar. But 39 of those starts have the source within 20 degrees of the middle, where left and right are hard to tell, and every new start is at least 21 degrees off. On the 31 old starts that are comparable in this respect the two-ear score is well above the bar. They are few, and most new starts are in rooms the probe has not been tried in.
- **The one-channel control came to 0.584 in one draw,** close to its limit of 0.60. If chance takes it over, nothing is read and it goes to hear-planning, as written.
- **At the starts the controls are close to their limits too.** In draw 1 the one-channel score on the 31 comparable starts was 0.639 (limit 0.60) and the ears-exchanged score on all 70 was 0.304 (limit 0.30; 0.312 without a hiss). With that draw the rule would not have said GO, whatever the two-ear score: a control missed at the starts means "goes to hear-planning". The new starts are many more, so chance should move these scores less (`speculative`).
- The differences between "no hiss" and "hiss" at the starts are within what 70 starts can tell; they do not show that a hiss helps.

**6. What is built now:** one function for the hiss (as in the trial) used by the probe's features, the training and gate features and the render service of the driving test, a test that a drive and a saved clip of the same episode get the same samples, and the new "audible" in `side_probe.py`, `side_loop.py` and the gate's list of steps, which has no level rule yet; the reader of the finished probe of 2026-12-25 (`repaired_probe.py`) keeps its own. No extra rental and no change to the small rental's sound, which is rendered clean.

**From papers and ours.** Independent noise per cochlear (frequency) channel, not per ear, as a check on noiseless training is in Francl and McDermott 2022; adding ambience to simulated recordings is common (list in the note of #266, section 4). The level, the 60 dB, one draw per episode and the new "audible" are ours.

### 2026-12-26: the walks on the simulator's floor maps (the check of item 3 of "the source beside or behind", and the draw in force)

**In short:** in about half of the starts drawn before, the walk itself or the same turn to the wrong side would have touched floor on which the simulator stops the robot. The starts are drawn again on its own floor maps. The rule was written down and agreed with hear-planning before anything was counted with it; no sound, model or probe has been run on any of these starts.

**The owner's choice, same day.** To "Do you want our own curved walks, and may I download the 115 MB of room files from Hugging Face and then rent one small machine for at most $1?" (experiment window) the answer was "sure". So item 4's choice is **(i), our own walks, beside and behind**; the files were downloaded (416 test scenes' `structure.json` and `labels.json`, the floor maps of the 729 scenes of our splits and of the test set: 2,290 files, 114.3 MB); one rental of `RUN-side-probe.md` is approved, at most 1 USD.

**The rule** (read in GN-Bench-Tools at 0ce8367, `GN_Bench_simulator.py`; GN0's test config has `COLLIDABLE: true`):
1. A cell is free as the simulator has it: `occupancy.png` at least 200, and no cell below that within 4 cells of 0.05 m. That is the narrowest of its margins, fixed in its code; on it `step()` stops a moving robot, and a robot that stands in a cell that is not free cannot leave it.
2. Free throughout, every 0.05 m: the walk from the start to where it joins the GN-Matrix route; **the same turn to both sides**, the arcs of item 1; for development and test starts also the first 2 m of the walk. The turn to the other side goes further than item 3 said. Without it the simulator could hold up only the robot that turns the wrong way, and intact and exchanged would differ for a reason that is not hearing.
3. The rest of the walk, GN-Matrix's own route smoothed, is free without the margin.
4. The clearance of 0.15 m to walls and label boxes stays on top; seed, draw and turn limit are unchanged. The drawn walks are tested again after smoothing.

**The maps are read the right way** (`results/side-starts-v2/floor-check.json`, `verified`): all 17,597 GN-Matrix routes of these scenes fall on exactly the cells it lists, and all but 16 are free with the margin throughout. In 3 of 296 scenes the frame the scan had fitted from saved eyes is not the simulator's; none was in the earlier draw, and they are left out.

**What the rule costs** (`floor.json`, `verified`). Of a draw without it, starts (scenes) lost, by the first cause: own side; other side only. The other two causes, the first 2 m only and the rest of the route only, lose none, because after the join the walk is GN-Matrix's own free route.

| set | draw without the rule | lost, own side | lost, other side only | draw with it |
|---|---|---|---|---|
| training | 391 (56) | 118 (46) | 87 (41) | 371 (55) |
| held out | 81 (14) | 27 (10) | 23 (11) | 77 (13) |
| development | 221 (155) | 67 (59) | 54 (50) | 180 (131) |
| test, one per scene | 231 (231) | 75 (75) | 50 (50) | **193 (193)** |

**The draw in force** (`walks.json`, `verified`), after the turn limit:

| set | scenes | starts | beside, left / right | behind to one side, left / right |
|---|---|---|---|---|
| training | 55 | 371 | 94 / 94 | 91 / 92 |
| held out | 13 | 77 | 20 / 21 | 18 / 18 |
| development, at most two per scene | 131 | 180 | 55 / 61 | 32 / 32 |

- **Training:** 9,474 windows instead of 10,370, 0.72 of train-fs1's instead of 0.79; 1.0 h of video.
- **The video check** (`perfect-video.json`): a faultless video of each of the 628 walks passes, now with the development scenes' own map corners instead of guessed ones.
- **The gate** (`gate-development.json`): 461 steps in 131 scenes, 213 of them beside; 68 walks have only one. Far above its limits of 205 steps and 55 scenes, which do not move. An effect of train-fs1's size would be found in 0.88 of the cases with all scenes, 0.70 with 93, 0.59 with 70, 0.46 with 55; no effect in 0.01 (`speculative`, as before).
- **Power on development** (#267's function, `speculative`): with 180 starts a true difference of 0.15 reaches the bar in 0.93 and 0.86 of the draws, one of 0.10 in 0.53 and 0.51, none in at most 0.02. 180 is above the 120 below which a reading is called underpowered.

**Test: at most 193 rooms, not about 265 or 268.** Those numbers (item 3 of "the source beside or behind", and the correction in "the gate on the development walks") were extrapolated from development. Counted from geometry, 231 of the 416 test scenes give a start by item 1, and 193 on the simulator's floor. That is the count before the turn limit, so a few more may drop out when the test starts are drawn. How many starts per room the test pass takes is fixed here, in the PLAN, before any model runs on a test start; it is sized for the retraining's quote.

**Three small gaps, found by the review of #279 and left as they are** (`verified` by its own code; nothing is drawn again for them):
- The two turns are drawn as circles in the scene's frame, which is up to 1.5 % squashed against the simulator's world. Drawn in the world, 6 of the 628 starts have a turn that touches one or two margin cells (3 training, 1 held out, 2 development).
- The places are asked every 0.05 m, the simulator asks every cell on the line between two robot positions. With positions 0.15 m apart, 2 of the 180 development walks cut one margin cell within the first 2 m. The robot would be set back to the last free cell there.
- "4 cells of 0.05 m" does not hold on 4 of the 729 maps, which have cells of 0.01 or 0.1 m (2 development, 2 test). Their frame does not fit the scan's and they are left out. So "at most 193" test rooms leaves out 2 rooms for the map's scale, not for their geometry.

**A limit the paper states:** the rule keeps only places with open floor on both sides of the robot, and so rooms that have such places. The result speaks about those, not about narrow corridors or crowded rooms.

**Whose is what.** The floor maps are InteriorGS's, the free cells and the margin GN-Bench-Tools'. Asking them of both turns and of the first 2 m is ours. Code: `src/side_floor.py`, `src/side_walks.py inputs --floor`.

### 2026-12-28: how the walks end (the owner's look at the ten walks; they stay as they are)

**In short:** most walks do not end facing the source, and some end with it behind the robot. The owner saw it, and the walks are kept. So this training supports no claim that the model learns to stop at the source or to face it. The main reading, the heading after 2 m, is unchanged. Written after side-data-v1 and before any training; Mac only, nothing rented, no rental approved.

**The look.** The owner watched and listened to the first two of the ten walks (planning window, relayed by hear-planning, 2026-12-28): "one is wrong. It faces away from the sound at the end. 2 goes towards the sound." hear-planning told them the other eight need no look, recommended keeping the walks as they are, and asked whether to keep them and have the price checked. The answer: "yes sure". So nothing is trimmed and nothing is made again.

**They are right about the first one.** (The second ends beside its source, 91.5 degrees off at 1.22 m, so it is among the 52 below as well.) In the first the source starts 60 degrees to the left, comes into view, is closest at 1.21 m and lies 178 degrees off at the last window, 1.64 m away. **Why:** only the start of a walk is ours, an arc that turns toward the source and joins a GN-Matrix route. The rest is that route, and it ends near the object, not facing it. GN-Matrix's own routes end the same way.

**How often** (`verified`, counted from the windows and poses of side-data-v1 by hear-planning and again by hear-experiment with separate code; "in view" means within 43 degrees of the heading, "past" means more than 90 degrees off after having been in view):

| set | episodes | source more than 90 degrees off at the last window | windows | windows past the source | episodes with such windows |
|---|---|---|---|---|---|
| walks, training | 371 | 52 | 12,320 | 209 | 62 |
| walks, held out | 77 | 8 | 2,875 | 25 | 11 |
| walks, development | 180 | 23 | 6,150 | 130 | 29 |
| routes, training | 377 | 56 | 13,168 | 266 | 60 |
| routes, held out | 85 | 18 | 3,547 | 66 | 20 |

At 2 m walked, all 628 walks are on the source's side of the starting heading.

**What it means for the main reading.**
- **The heading after 2 m** is read before the ending matters: the loop is cut at 2 m or 8 queries, and in the training walks 2 of the 209 windows past the source lie in the first 2 m.
- **Does "source behind" teach two things?** Hardly. With the source 90 to 160 degrees off, the walk's next 8 steps lead to its side in all 706 training windows where it has not been in view yet, and in 84 of 112 where it has (the straight line from the window to the place 8 steps on, or to the walk's end if that comes first, against the saved camera heading; lines under 0.3 m are left out). In the routes it is 229 of 279 and 135 of 179. The review of #289, taking the line and the heading in its own way, gets 706 of 706, 85 of 110, 237 of 279 and 132 of 179.
- That the endings have only a small effect on the main reading is reasoning from these counts, **not a test**. No training without them is run.

**What it means for the gate.** The 461 steps are the first 4 of a walk, before the source is in view, so none is past it. But the action loss covers the next 32 steps. In 46 of the 461 (19 walks, 18 rooms, 33 of the 46 beside) that stretch reaches past the source; it is never in the first block. It is 174 of the 13,130 label steps that lie on a walk, 1.3 %, or 336 of all 14,752 with the steps after a walk's end, which the loss counts too, 2.3 %. Both conditions are scored against the same label, so it cannot favour one of them by itself; it can blur the difference a little (reasoning, not a test). **The gate, its steps and its limits stay as they are.**

**Beside the gate, without a bar** (agreed by hear-planning, 2026-12-28, before the training): the same difference, intact minus exchanged with its interval over rooms, on the other 415 steps in 121 rooms, 180 of them beside. **No decision rests on it,** whatever it shows and whether or not it agrees with the gate. The list is fixed now: every step of the 461 whose next 32 steps hold no place where the source is past, made by `src/side_gate_beside.py list`. It names rooms, so it stays local; its sha256 is a16be7f2fe23175d857b0423a031cbcc42d2203906bc18091830f6597a8dc36e, which stands in `config-side-gate.yaml` (`beside_the_gate`), and `read` refuses any other list. It is read on the Mac from the gate's saved losses, so the rental does nothing more.

**The limit this sets:** no claim that the model learns to stop at the source or to face it, from this training or its driving tests. How the walks end is described, no more.

### 2026-12-28: the training is approved, and the test pass takes 262 starts (the owner's words in the experiment window; written before the rental and before any model runs on a test start)

**The owner:** "Yes, rent one A100 in Poland for the training at about $1.27 an hour, stop after 23 hours, spend at most $31. Plan the final test with 262 starts."

- **The training** (`RUN-train-side.md`): one rental, one try, the stop 23 h after the create (`machine.stop_hours`), at most 31 USD with traffic. It covers no driving test: the development drive and the test pass are each a rental with its own quote and yes.
- **The size of the test pass is fixed:** 262 starts, up to two per room, a room's second start taken from the other part (beside or behind). The room is the unit of the interval, not the start (`results/side-sizing-v1/sizing.json`). 262 is the count from geometry before the turn limit; if some drop out when the starts are drawn, the number left is what is driven, and it is reported.

### 2026-12-29: before the development drive (written before any loop output of the train-side weights; approves no rental)

Everything here is planning's decision (hear-planning, 2026-12-29), points 1 and 2 on hear-experiment's questions, point 3 on its proposal. The measure, the bar of 0.10, what a pass needs, the 2 m, the 8 queries and the three conditions do not move.

**1. The plumbing check on the 10 ids: rules 1 to 3 end the run, rule 4 is reported and ends nothing.** Rule 4 (at most half of the walks stop early) was written on 2026-12-24 for the drive of the 279 ids after DAgger, whose walks were to go to the end of a route. Here a walk is cut at 2 m, and one that ends short is counted as not toward in every condition, so early stops are part of what is read. The "four rules" that stay in force since 2026-12-26 are (a) to (d) of item 7 there, not these. `closedloop_plumbing.py --early-reported`.

**2. Rule 2's turn limits are those of the weights under test,** read from their own `metadata.json` and `conf.yaml` at the hashes the config names, and no longer train-fs1's, written into the code. The margin of 1.5 degrees and the limits on the steps stay. For the train-side weights (`verified`, computed from the saved statistics):

| | trained limit | the check fails above |
|---|---|---|
| left | 11.90 degrees | 13.40 |
| right | 11.77 degrees | 13.27 |

The machine refuses to run with any weights but the trained ones, sha256 `344c389b956ed66efb4a7373f63705c40e1f50d0926d0bffd0fc2915bf8258b8`: the file, the config and the training's committed record (`results/train-side/trained.json`) must agree.

**3. What early stops can do to the reading.** Of train-fs1's 40 correctly decoded walks 31 reach 2 m within 8 queries (`verified`, amendment "backing up is not walking"); for the new weights the share is not known. The rule "underpowered below 120" counts the starts that were driven, all 180, so it does not see walks that end short: many early stops would end in a plain miss. The chance to pass at 180 starts (`heading_2m.guard`, 40,000 draws, both conditions reaching 2 m equally often and independently, `speculative`):

| walks that reach 2 m | true effect on the heading 0.20 | 0.30 |
|---|---|---|
| 0.775 | 0.79 | 0.99 |
| 0.60 | 0.53 | 0.91 |
| 0.50 | 0.36 | 0.77 |
| 0.40 | 0.20 | 0.53 |
| 0.25 | 0.04 | 0.14 |

So, in the development drive and in the test pass alike:
- **A miss with fewer than 77 starts that reach 2 m in both intact and exchanged** gets the words "few walks reach 2 m: only n of N starts do in both, so a miss says little". 77 is 120 starts at the 0.8 the plan's power assumed, 120 x 0.8 x 0.8. At the expected 0.775 about 108 of 180 would do so.
- **Such a miss does not start the test pass by default. It goes to the owner first,** like "bar reached, heading not shown", and whatever the number of usable starts: early stops would repeat in the test pass. This narrows "When it is run" of 2026-12-25, item 6. A miss without these words stays as written there.
- **How many walks reach 2 m, per condition and in both, is printed for every outcome,** a pass included.
- Many early stops do not end the run. The full price can be spent on a reading that says little, and the quote says so.

**4. The starts** (`src/side_loop.py starts`, local files; `verified`): **180 of the 180 drawn development starts are audible,** in 131 rooms; 116 beside, 64 behind to one side; none is left out. Audible means that the clean sound of the first query's window, and of its newest second, is louder than the hiss (above -57.4 dBFS). The order is fixed (seed 20261226). `ids.txt` sha256 `772873f2fc57671ac99914bd9741277a37f0a03845381ad10db197378cf3aaa2`. None of the plumbing check's 10 ids is a start.

**5. The time guards.** The drive begins only if 342 minutes (the upper end of the sizing, 5.7 h, `speculative`) and 30 of reserve are left before the stop. After the first full pass the other two must fit at the speed so far, with the same reserve, or the run ends there. One or two conditions alone are not read.

### 2026-12-29: the development drive is approved (the owner's words in the experiment window; written before the rental)

**The owner:** "Yes, rent one A100 for the practice driving test, in Poland at about $1.29 an hour, or a matching machine at no more than $1.30 if that one is gone. Stop after 10 hours, spend at most $14.50."

- **One rental** (`RUN-side-loop.md`): the stop 10 h after the create, at most 14.50 USD with traffic. The test pass is a rental with its own quote and yes.
- **The machine:** the quoted offer (machine 152337) is gone from the search of 2026-12-29T21:25Z. The same provider's machine 152249 in Poland is offered with the same card and 32 cores, reliability 0.998, at 1.294 USD/h with 250 GB. It is the one the training ran on.
- Nothing in the measure, the bar or the rules moves.

### 2026-12-30: the starts of the test pass are drawn (written before any model or any sound on a test start; approves no rental)

**In short:** 262 starts in 193 test rooms, drawn from geometry alone and fixed by hash. Three points were open; points 1 and 2 are hear-planning's decisions of 2026-12-30 on hear-experiment's questions, point 3 follows from a rule the reader already has. The measure, the bar of 0.10, what a pass needs, the 2 m, the 8 queries, the three conditions, the weights and the wording rules do not move.

**1. A correction: a room's second start is not always from the other part.** The amendment of 2026-12-28 fixed "262 starts" and "a room's second start taken from the other part". The two do not go together: 262 was counted with the draw that development used, which balances the four combinations of part and side over the whole set and asks nothing of the two starts of one room. Both draws were made (`verified`, after the turn limit and the floor maps):

| draw | starts | rooms | rooms with two | of them one beside and one behind | beside | behind to one side |
|---|---|---|---|---|---|---|
| as in development | **262** | 193 | 69 | 19 | 161 | 101 |
| second start only from the other part | 234 | 193 | 41 | 41 | 155 | 79 |

**The first is in force,** because 262 is the number the owner was shown and approved; the sentence is what is corrected. The choice does not rest on the simulated power, which hardly differs (true difference 0.20: the bar 0.76 to 0.88 against 0.77 to 0.86, `speculative`). The simulation in `results/side-sizing-v1/sizing.json` took every second start from the other part, so its line for "both parts" does not describe this draw. The room stays the unit of the interval. The bar in both parts has no claim of its own beyond what is already written (the printed claim names a part that is not shown).

**2. Which starts are audible is decided on the test machine, before any model runs on a test start.** The walks' sound is rendered there first, with the code and settings of side-probe-v1 (repaired mesh, 500 rays, draw 1), and the rule of 2026-12-26 is applied unchanged: the clean sound of the first query's window, and of its newest second, is louder than the hiss. As in development, the rendered sound begins at another point of the telephone ring than the sound of the drive, so the rule judges the place and the heading, not the very samples the robot will hear. A start that is not audible is not driven; the others keep the order and the places they have in the drawn list (seed 20261226); how many are left out, and their parts and rooms, is written down. The final list is frozen by hash and checked again right before the drive. **More than 10 inaudible starts end the run before any model runs:** development had 0 of 180, so that many would mean a broken render. This is a guard, not a scientific limit; the sound and the levels are then copied off and it goes to hear-planning.

**3. A start the reader would refuse is not drawn.** The reader asks that the source is clearly to one side: at least 20 degrees off the plane between the ears, counted in three dimensions. A source high above the robot and far behind can fail that although its bearing is right. In the first draw two starts did (3.7 and 6.2 m above the ears, 150 degrees behind), and a pass that holds one is "not clean" and ends the run unread. The draw now drops such a start and draws the next, as it does for the turn limit. Development and training are not touched: the smallest angle of a development start is 28.0 degrees.

**The draw** (`results/side-test-starts-v1/counts.json`, `verified`): beside 79 left and 82 right, behind to one side 50 and 51. In 0.969 of the drawn walks the source comes into the picture within 2 m, so the test reading, like development's, is not a measure of hearing alone. No test room is in training, held out, development or the 39 mirrored scenes; the code refuses otherwise. The place where the simulator will put each start, computed from its own map, is at most 0.05 mm from the drawn one; for the 180 development starts the same computation gives the places the drive logged within 0.001 mm.

| file (local, holds ids) | sha256 |
|---|---|
| `ids.txt`, the drawn list in its fixed order | `3693daebe213776f5c68b8518c4bbf8cb50dde5059bab493dd9ce142f7bdbb18` |
| `starts.jsonl`, the places and angles | `af5958401a6b0a35500a61154cda5f4bf82f1cc739741817c1cea8f9724465fc` |
| the manifest of the folder the machine gets | `c88f8460504729f9a5914cf2ffa7789e24745036010aa50c4499648300ae8b30` |

**4. The checks between the passes see no result.** At the end of the exchanged pass, and of the one without audio, the first query's inputs are compared with the intact pass: the same place, heading and sound, other tokens and features with exchanged ears, no audio with "off". A miss ends the run there, before the next pass is paid. In development this was checked only after all three. These checks print whether a pass is clean and how many walks finished, nothing about headings, stops or distances; nothing about the reading is looked at before all three passes have ended.

**5. The time guard:** the drive begins only if 430 minutes and 30 of reserve are left before the stop. 430 is the development drive's real time, 275 minutes for 180 starts, taken to 262 starts (400) and rounded up. After the first full pass the other two must fit at the speed so far, as before.

**The Mac's dry run** uses the drawn starts' places with a made-up robot in a made-up world. It shows that the pieces fit and says nothing about our model.

### 2026-12-31: the test pass is approved (the owner's words in the experiment window; written before the rental)

**The owner:** "Yes, rent one A100 for the final driving test, in Poland at about $1.29 an hour, or a matching machine at no more than $1.30. If none is free now, rent the first one that opens up. Stop after 11 hours, spend at most $16."

- **One rental** (`RUN-side-loop.md`), at most 16 USD with traffic. The yes ends with it.
- **The machine:** neither machine in Poland (152337, 152249) is on offer in the search of 2026-12-31T19:43Z. A matching one is: machine 144644 in Czechia, A100 SXM4 80 GB, 32 cores (EPYC 7513), reliability 0.998, CUDA 13.2, 1.203 USD/h with the 250 GB disk (`verified`, as offered).
- **The stop is set to 10.5 h, not 11:** traffic costs at least twice as much there (26.67 USD/TB down, 40 up). Counted: 104.7 GB down (side-loop-v1's billed 101.0, `verified`, with the image, the checkpoints and the weights in it, and 3.6 for 68 more rooms and the inputs) and 5.4 GB up (its 2.4 taken from 180 to 262 starts, and 1.9 for the clips of the starts' sound), so 2.79 and 0.22, 3.01 USD in all. With 10.5 h at 1.2033 (12.64) the most is 15.65; 11 h would come to 16.25 (the forecast and what follows from it `speculative`). The 0.35 left covers no second download of the checkpoints. The drive must begin by 2.8 h after the create; about 1.75 h are expected (`speculative`).
- **The host:** our models have not run on this machine (by the rental ledger, `verified`). The host check and the recheck of the released model decide on it before the drive, as written.
- Nothing in the starts, the measure, the bar or the rules moves.

**Done (2027-01-01):** the test pass ran once and passes, bar and full sentence (LOG 2027-01-01 side-test-v1; `results/side-test-v1/read.json`). The rental is used up.
