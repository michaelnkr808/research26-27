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
- **Training data:** stop D kept every window's features for the ids it rendered of Step 2's order ("stop D size and reading", `keep_for_step3`; 648 of 686), one file per episode named by its episode id (`<scene>_<trajectory>`, the key stop A's `AudioStore` uses), one row per kept frame: `ild_ipd__{two_ear, swapped, one_channel}` of shape (n_kept, 10, 192) under `features/main/ref/` and `t1__{two_ear, swapped, one_channel}` of shape (n_kept, 10, 768) under `features/main/e1/` (shapes `verified` on one file). **The training T1 also comes from stop D's kept arrays** (stop D's frozen gain), not from stop A's tokens, which used stop A's provisional gain (`config-stopa.yaml` line 34). The 510-id training pool of S3-11 comes from Step 2's order; the join to the training frames that "stop D size and reading" lists (one window per kept frame, ending where stop A's `AudioStore` row ends) is checked, and how many of the 510 are among stop D's 38 left-out ids is counted (not counted here).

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

**For the training quote** (hear-experiment's list, not decided here): the 510-id pool written out as a list, and its overlap with stop D's 38 left-out ids counted; the upload of the kept T1 and reference arrays (two_ear, the pool's ids) to the machine, in the setup time and the download cost; S2's 384 numbers computed on the Mac before renting; under F2 the saved trainable file about 40 MB larger (10,063,872 x 4 bytes, ours, arithmetic); the per-query feature time of about 0.07 s CPU above (derived, not timed in the loop).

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
  - M1 passes, M2 "no gain of 5 points": outcome 2 as written ("the model turns toward the sound, and this does not turn into more arrivals within the step limit"), with the line-of-sight split.
  - M1 passes, M2 "not settled": "the model turns toward the sound; whether this turns into more arrivals is not settled at 300 episodes"; outcome 2's "does not turn into more arrivals" is not said.
  - M1 does not pass, M2 passes: no existing outcome covers it; reported as is, "more arrivals with the true direction than with it reversed, without a first-turn effect", not read as outcome 1, and read with the line-of-sight split.
  - M1 does not pass, M2 "no gain of 5 points": outcome 4 as written.
  - M1 does not pass, M2 "not settled": "no sign at the first turn that the model uses the sound's direction; whether arrivals differ is not settled at 300 episodes"; outcome 4's bold sentence is not said on M2's account; its list of reasons applies.
  - Outcomes 3 and 5 are on other contrasts and unchanged. Flagged, not redefined: outcome 3's "ears exchanged is close to intact on M1 and M2" does not say whether an M2 that reads "not settled" counts as close; and its "by M2's bar" for the in-distribution condition meets the open point below.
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
4. Intact against audio off, where O8 (a) gives it a bar, gets Part B's two labels ("not settled" and "no gain of 5 points"), confirmed.
5. The McNemar form is the **exact two-sided** test, confirmed.
6. The two "not settled" cells of the M1 by M2 grid, confirmed in this amendment's wording. The cells the owner was not shown, (M1 does not pass, M2 passes) and the mapping of the two "no gain of 5 points" cells onto outcomes 2 and 4, stay the planning lead's reading, not the owner's answer. Outcome 3's flagged ambiguity stays flagged, not decided.
7. An episode without an outcome in one condition: **(b)**, resume first, else left out of both conditions, counted and listed, confirmed.

**Status of the OPEN list above:** confirmed: A2 (F2 with S2), R-A (a) with its fail action, R-E (c) then (a), A5's place (a), the McNemar form (exact two-sided), an episode without an outcome ((b)), the two "not settled" cells of the reading grid, and intact against audio off getting Part B's labels. Still open: only outcome 3's wording and the money cap O1, which is asked with the training quote.

Nothing else in the plan is changed by this amendment.
