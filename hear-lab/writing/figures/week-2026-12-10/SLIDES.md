# Deck lines for the 2026-12-10 PI meeting (paste-ready), version 3 (2026-12-08, the first training run added on planning's direction)

Prepared by hear-presentations for hear-planning, due 2026-12-08. Slides 41 to 51 have been in the deck since 2026-12-08 (the owner's OK typed in the presentations window); later deck changes need the owner's OK there too.
Deck order read 2026-12-05: 40 slides, the 12/03 section is slides 27 to 40 (slide 40 = old open decisions). The new section would start at 41; slides 12 to 26 are stale and untouched. Pictures: 01 to 08 in this folder (script src/make_update_figures_1210.py). Layout as the 12/03 section: blank layout, picture, one 9.5 pt text box under it, plain first-person speaker notes.
Wording rules kept: "Part", never "Step"; no "you" or "PI"; none of "identity switch", "easy", "plain" for the scored run's controls; nothing from the PI's 2026-11-26 text; no paper is named (the open literature note is cited as a pull request). Every number is from files on origin/main at c5455af (see README.txt); version 3 adds numbers from hear-lab/LOG.md 2026-12-06 to 2026-12-08 on main (382a0b7) and the experiment write-up PR #196 (not merged on 2026-12-08, merged since; its numbers and the LOG agree), and the per-sample plot from the run's local losses.jsonl (recomputed 2026-12-08: largest sample 88.6 % of the summed difference, median +6.1e-7, 163 of 340 negative, all as in both write-ups).
Version 3 changes: 46 and 48 get new pictures (stale "running" and "open choice" fixed), 49 and 50 are new (the training run), open decisions move to 51 with new cards, likely questions at the end.

## 41. Title
Research Update 12/10/26
Hear Lab

## 42. Plan: one task, four parts (01_plan_four_parts.png)
Text box: Since 12/03 the work is one task, navigation, in four parts, each checked before the next. Part 1 asks whether the audio encoder's output holds each sound's side. Part 2 adds that output to WNM-3D (one training run, a go or no-go). Part 3 runs three navigation tests: the target goes silent, a distractor sound, a same-class sound. Part 4, a fix, comes only if Part 3 shows a failure.
Notes: We put everything on one task, navigation, so that one test measures both a failure and any fix. Part 1 is finished. Part 2 is where we are: checks before any training. Parts 3 and 4 wait.

## 43. Part 1 result (02_encoder_check_taps.png)
Text box: MiDashengLM-Spatial's spatial branch (T1) puts a sound on the correct side in 0.97 of test sounds from unseen rooms and unseen clips (low end 0.94, bar 0.90); the same clips on one channel give 0.51. T2 passes with one sound but misses the bar when two sounds are asked; T3, what the language model receives, fails (0.81). A hand-built level and phase reference scores 0.94. Spatial-AST failed its known-answer check and is parked.
Notes: This asks whether the encoder's output carries which side a sound is on, before any navigation. The spatial branch does. Later in the model the side information weakens, so Part 2 uses the spatial branch's output. Spatial-AST failed its own sanity check on our renders, so I can't say whether that is the encoder or our setup.

## 44. What Part 1 does and does not show (03_encoder_check_limits.png)
Text box: T1 carries left/right for one, two and three sounds that do not move (0.92 to 0.97, unseen clips). It is weaker for front/back (0.73) and for left/right per moment on moving sounds (0.86 for one sound, 0.72 for two), where the hand-built reference falls about as far. All of it is left/right from features averaged over the clip; the moving-sound rows use the scored run's control scenes, whose rooms and clips overlap the training ones.
Notes: So Part 2 starts from an encoder that gives left versus right for fixed sounds in open space, not front versus back and not a reliable track of moving sounds.

## 45. Simulator finding, reworded per planning (04_render_cue_out_of_sight.png)
Text box: With the planned sound-engine settings (SoundSpaces 2.0's), the first-arrival left/right cue of a sound out of sight is right in 0.48 of steps (143 episodes, 11,270 steps; bar 0.50, not settled), and 1.00 with indirect sound switched off. Moving the listener 1 mm changes that side in about 0.45 of out-of-sight steps (0.55 stay the same), and 0.39 at 16 times the rays; with line of sight the side stays the same in 0.97 to 0.98. Over a whole second the two-ear signal still tells the side (slide 47). One machine per panel.
Notes: The cue measured here is the sign of the time lag between the ears in the first 2.25 milliseconds after the sound starts. Behind obstacles that single estimate is unstable. It does not mean the sound has no side information: over a whole second, a hand-computed level-and-phase measure reads the side about three times in four, shown two slides on.

## 46. Part 2 checks (06_part2_checks_v2.png, replaces 06_part2_checks.png)
Text box: Checks before training, all done. Timed step: a training batch of 12 fits one 80 GB card and not a 48 GB one, about 22 s a step. Per-step encoder check: next slide. Ten-episode run, end to end: the whole chain works and silent audio modules change nothing, but a negligible numeric change flipped 1 of 10 outcomes, so results are read over many episodes.
Notes: The timed step told us what training costs and which card it needs. The ten-episode run showed the plumbing works. It also showed that one episode's outcome means nothing alone: a change too small to matter flipped one success. That is why every result from here on is read over many episodes.

## 47. Per-step encoder check (07_per_step_encoder_check.png)
Text box: Per-step check, MiDashengLM-Spatial's spatial branch (T1), newest one-second bin, linear probes only, 648 episodes. With line of sight it names the target's side in 0.93 of steps; out of sight 0.58 (balanced accuracy, label "partly, above guessing", range 0.55 to 0.61). On the same out-of-sight steps a hand-computed level-and-phase measure reads 0.74 and a level-only measure 0.54. Whether a non-linear read-out finds more is untested.
Notes: The two panels use the probe the plan fixed for each. With line of sight: plain accuracy, probe trained on all windows (the probe the plan's bars were set on). Out of sight: balanced accuracy, probe trained on out-of-sight windows only (the plan's headline probe, the one the label belongs to). The all-windows probe gives 0.59, 0.76 and 0.57 out of sight, same label. A trained model's cross-attention is not a linear probe, so this does not say a trained model cannot use the features.

## 48. Why (08_front_end_drops_phase_v2.png, replaces 08_front_end_drops_phase.png)
Text box: From the released code (literature note, PR #180): the spatial branch takes each ear's log-mel power, so it keeps level per ear and drops phase, and no time or phase difference between the ears is computed. Our reading, not tested: this is why its out-of-sight result sits where the level-only measure does. So the first training run fed the encoder's output plus hand-computed level-and-phase features. Hand-crafted binaural cues have precedent in localization and navigation models; feeding them beside a frozen pretrained encoder is ours.
Notes: The code facts come from the literature note. The link to the out-of-sight result is our reading. Papers use these cues as the only audio input or beside spectrograms; none feeds them beside a frozen pretrained encoder, so that combination is ours. I name no papers here.

## 49. First training run (09_train_v1_gate.png)
Text box: Audio added to WNM-3D by the planned recipe: the encoder's tokens plus hand-computed level-and-phase features, about two passes over 377 training episodes, one seed, about 25 USD. The gate, on 14 rooms held out of this training run: action prediction with correct ears against exchanged ears, and against audio off. Both ranges contain zero, so by the rule written before the run this reads "no effect at this size", and the navigation test is not run.
Notes: This run was a go or no-go, not a finding. If the model used the sound, swapping the ears or turning the audio off should make its action predictions worse on rooms this run did not train on. On average they are a little worse, but the range of plausible values includes no difference at all, so the rule we wrote down before the run says stop here. The grey rows zero one audio stream at a time; the model never saw zeroed inputs in training, so they are reported only. Whether the navigation test is run anyway is open.

## 50. Reading the result (10_train_v1_one_sample.png)
Text box: The small average difference comes almost entirely from one sample: one of 340 carries about nine tenths of it, and a typical sample shows none. Zeroing the hand-computed features looks like audio off; zeroing the encoder's tokens changes almost nothing (reported only, inputs never seen in training). This does not show that spatial audio cannot help: the check cannot separate too little training or data, weak cues behind obstacles, and rooms the released model already trained on.
Notes: This is a description after the fact. It does not change the gate. What that one sample is, we do not know yet; whether to look at it is open. The zeroing result hints that what little the model takes from the sound comes through the hand-computed features, but both ranges contain zero and the inputs are out of distribution, so I would not lean on it. The list of reasons comes from the plan, written before the run.

## 51. Open decisions (05_open_decisions_v3.png, replaces 05_open_decisions.png and slide 40's cards)
Text box: New: after a first run with no effect, train longer or on more data, change how the features enter, or first test whether vision alone already solves these routes; and whether the navigation test is run on this model anyway. Also open: measuring the first-arrival cue properly, whether the engine settings may leave SoundSpaces 2.0's, the paper target (Interspeech 2027, deadline 2027-02-09), sound classes, training money.
Notes: The first card is the question for the meeting. The audio-input choice from the last version is settled (slide 48), so it is gone. The navigation-test card is the owner's call and is shown as open, not as a plan.

## Likely questions (for the speaker, not slides)
- "Is the training just too short?" Possibly. Two passes over 377 episodes is small, and the run cannot tell this apart from the other reasons on slide 50. That is the first option on slide 51.
- "Why not run the navigation test anyway?" The rule written before the run says not to on this result, and the test costs real money (about 38 USD estimated, an untested guess). Whether to override it is open.
- "What is the one sample?" Not known yet. Looking at it is free and open; it would describe the run, not change the gate.
- "Does vision alone already solve these routes?" Not tested. If the model reaches the target by sight in most episodes, sound has little to add; that is the third option on slide 51.
- "So the encoder is useless?" No claim either way. Zeroing its tokens changed almost nothing in this model, but that is out of distribution and one seed.
- "Is the loss gap meaningful at all?" It rests on one sample. Without that sample the average gap is a few percent of the action error, and a typical sample shows none.
- "Did the released model already train on these rooms?" The pool overlaps the released model's training data; that is one of the plan's listed reasons the check cannot separate.
