# Plan: first scored run, MiDashengLM-Spatial on the three scenarios at 10 s (item 4 of the baseline evaluation plan's order of work)

Written and committed before anything is built or run. Once the run starts, this design is not edited: changes go below as dated amendments that say whether any result had been seen.

**Source of the task:** `../../writing/2026-11-26-baseline-evaluation-plan.md` (the parent plan), section 8, item 4 ("The experiment `PLAN.md`: questions, metrics, scene counts, predictions and pass rules, fixed before the scored run"), and the lead, 2026-12-01, two days before the PI meeting of 2026-12-03: "we can keep pushing for results". Written by the planning lead; the experiment specialist builds and runs it. Base: main at 6ce7ce7. Revised on 2026-12-01 after a fresh read-only review (PR #117, six must-fix items) and the experiment specialist's reading of the generator code, before anything was built.

**Labels:** `verified` = read by the planning lead in the named file on 2026-11-29 to 2026-12-01; `recalled` = from memory; `speculative` = the planning lead's reading or proposal. Nothing here has been built or run. Every choice marked **PROPOSED** waits for the lead's yes; the run refuses to start until `config.yaml` `proposals_confirmed_by_lead` is a date.

## Question

At 10 s, does MiDashengLM-Spatial answer worse on a scene with one of three difficulties than on the same scene without it? The difficulties, each against a control that differs in one thing only: a source that stops and is heard again; two sources whose paths cross; three sources of one class. This is the first measurement of stage 1. It is one model, one length and a small set of sounds; it says nothing about long recordings yet.

## What is already checked (and what this run leans on)

- The simulator's left and right cue is right for sources in line of sight (`../2026-11-26-step2-audio-check/`, PR #95).
- The model behaves as released and names the side on our renders: two-ear 143 of 144 runs, ears exchanged 139 of 144, one-channel 70 of 144 with a lean to "left" (105 of 144 answers); about 0.25 s per 10 s clip from an in-memory array and about 0.55 s per item through the release's file path, on an A100 in float32 (`../2026-11-29-midasheng-spatial-bringup/LOG.md`; the experiment specialist's figures, `verified` as read there). That test used sources at 30, 60 and 90 degrees to each side; positions behind 90 degrees were not tested.
- The generator makes the three scenarios and their controls at 10 s with a ground-truth record per source and step; 12 scenes were rendered and the lead heard the sides and the movement, and, told the expected pattern first (a confirmation, not a blind test), the swap in the crossing pair (`../2026-11-29-scene-generator/`, PR #106; `../../LOG.md` 2026-12-01).

## Design

### 1. Scenes
- Made by the scene generator of `../2026-11-29-scene-generator/`. Its geometry and engine settings are unchanged: listener in place, sources in free space, line of sight to every source at every step, 10 positions per second with the 0.05 s crossfade, ears at 1.3 m, the scenario geometry of its `PLAN.md` section 3. `batch.purpose: scored`, so no `listening_only` clip (the telephone ring) can enter.
- **Generator code changes this run needs** (each with a unit test and a dated amendment in the generator's own `PLAN.md`, each switched on only by this run's config so `listen-v1` stays reproducible):
  1. each scenario walks the frozen scene order from the start on its own (the merged generator uses one cursor across scenarios);
  2. the clip and audibility rules of section 2 (the merged generator has a quiet share per clip, not a longest quiet stretch);
  3. scenario (c) hard draws its three clips from speech only (the merged generator draws any class with three clips);
  4. no clip is repeated within a scene (the merged setting allows it).
- **PROPOSED (S1), scene count:** 60 pairs per scenario (a pair is one hard scene and its control), 180 pairs, 360 scenes. The first step of the run is a place-only pass per scenario over the frozen order (no audio, no model). A scene that cannot host a placement is skipped for geometry only and recorded. The clip draw of a pair index and its audibility check (section 2) come before placement: a pair index whose draw fails in either variant is recorded and skipped, the index advances, and no scene is used up (the draw depends on the seed, the scenario and the pair index, not on the scene, so trying the next scene would repeat it). A pair the generator marks failed after placement or render (its own line-of-sight or all-zero checks) keeps its pair index and its clips, is recorded, and is tried again in the next scene. If a scenario ends the order with fewer than 60 pairs it runs with what it has. The render follows the place-only pass without a stop; a scenario with fewer than 40 pairs is not rendered or run and its verdict is TOO_FEW, and the others go on. Why 60: the comparison is paired, and with 60 pairs a gap of roughly 20 points is visible while smaller ones are not (`speculative`, a rough reading, not a power calculation).
- Placement rates per scenario over the 98 scenes are unknown: the listening batch placed its 6 pairs within the first 7 scenes of the order with one skip, and one pair needed most of its allowed tries (`../2026-11-29-scene-generator/LOG.md` and the review of PR #117).
- Under S1 the two (a) pairs of the listening batch come out again with the same geometry; the (b) and (c) pairs do not (they start the order afresh). The lead heard the listening batch; no model was run on it.
- InteriorGS `train_seen` scenes only. No test_unseen scene. Stated limit: placements need open floor, so the scenes are rooms with open floor.

### 2. Sound clips
- **PROPOSED (S2), clip set:** the 60 clips of `../../literature/survey/2026-12-01-scored-run-clip-list.md` (PR #118, merged 2026-12-01): 40 LibriSpeech dev-clean utterances, one per speaker (CC BY 4.0), and 5 ESC-50 clips for each of vacuum cleaner, washing machine, alarm clock and dog (CC0 on ESC-50 and on Freesound, the literature specialist's check). Fetched and hashed as that file says. These are the classes on hand before the PI names the classes that matter (2026-12-03); the run is labelled as such.
- **Clip rule (all scenarios):** a clip is used only if its longest quiet stretch is under 1.0 s, measured on the clip as looped with the end wrapped to the start, with the generator's quiet-frame rule (10 ms frames more than 40 dB below the clip's loudest frame). Clips that fail are listed and left out before any scene is drawn. If fewer than 3 non-speech classes keep at least one clip, the run stops and the lead decides.
- **Audibility rule (per scene, from the ground truth and the dry signals, before any model run):** every source of both variants has at least 1.0 s of non-quiet frames in each of its sounding intervals, or the pair index is skipped (section 1). In (a) and (b), a side question about the start is asked only if the source has at least 0.3 s of non-quiet frames in 0.0 to 1.0 s, and about the end only if it has at least 0.3 s in 9.0 to 10.0 s; hard and control share clip and offset there, so the decision is the same for both. C1 and C2 need no window of their own: their sources stay in place and the interval rule covers them. "Non-quiet" uses the clip's own reference throughout (frames within 40 dB of that clip's loudest frame), also on the gated signal.
- Every source of a scene plays a different clip, so in this run "the same source" and "the same clip" coincide. Scenario (c) hard is three different speakers. Scenario (c) control is three different classes drawn among the classes that pass the clip rule, so some controls contain a voice and some do not; (c) is also reported split by that.
- Results are tallied per clip and per class: a result can belong to a clip and not to the scenario (section 5 has the rule that guards the headline).

### 3. What the model is given
- The release's own path, as in the bring-up: a two-channel file read by the release's loader (resampled to 16 kHz), one user turn with audio then text, no system message, each run a fresh conversation, greedy decoding, float32, `max_new_tokens` 1024, the release's multiple-choice prompt form and its answer parser. Model revision, authors' repo commit and environment pins are the bring-up's.
- Two inputs per scene: **two-ear**, and **one-channel** (the mean of the two ears, in both channels), the parent plan's control for "does not use direction".
- **PROPOSED (S3), level rule:** the clips go to the model through the same code path and level handling as the bring-up's known-answer clips (no gain), because that is the input form the known-answer test passed on. Facts gathered before the build (the experiment specialist, 2026-12-01, read not run): the release's loader and processor do not clip, scale or normalise; the 48 bring-up clips peak at 1.65 to 3.49 (two-ear), all above 1.0, and went through this path; the listening batch peaks at 1.83 to 3.19. After the render and before any model run the real peaks of the scored batch are checked: if the largest is more than 6 dB above the bring-up's largest (3.49), the run stops and the lead decides on one shared gain for all scored clips (never a per-clip gain).

### 4. Questions
All multiple choice in the release's form; options are rotated cyclically so the correct answer sits at every letter once. One run is one scene, one input, one question, one rotation. The wording is fixed here; `{X}` and `{Y}` are class names from a fixed table in `config.yaml` ("the person speaking", "the vacuum cleaner", "the washing machine", "the alarm clock", "the dog"). Every answer is computed from the generator's ground-truth record. "Start" is step 0 (t = 0.0 s) and "end" is step 99 (t = 9.9 s).

Side bins, shared by all questions: Left side = azimuth +30 to +150 degrees, Right side = -30 to -150 degrees, Directly ahead = within 10 degrees of straight ahead. A source between 10 and 30 degrees off centre at the asked time is not asked about. Where this comes from: the bring-up's known-answer test counted sources at 30 degrees as a side and the model named them so; the 10 degrees for "ahead" is our choice (`speculative`). In (a) and (b) the geometry is fixed (start at 45 degrees to one side, end at about 44 degrees to the other or the same side), so "Directly ahead" is never correct there and serves as a wrong option; in (c) azimuths are uniform within 150 degrees to each side.

| Id | Scenes | Wording | Options | Needs source identity |
|---|---|---|---|---|
| K | all | "How many different sound sources are in the recording?" | One / Two / Three / Four | yes |
| A1 | (a) | "Which side is the sound on at the end of the recording?" | Left side / Right side / Directly ahead | no |
| A2 | (a) | "Is there a silence of more than two seconds in the middle of the recording?" | Yes / No | no |
| B1 | (b), per source | "At the start of the recording, which side is {X} on?" | Left side / Right side / Directly ahead | no |
| B2 | (b), per source | "At the end of the recording, which side is {X} on?" | Left side / Right side / Directly ahead | yes |
| B3 | (b) | "Do {X} and {Y} swap sides during the recording?" | Yes / No | yes |
| C1 | (c) | "Three sounds start one after another. Which side does the first one come from?" | Left side / Right side / Directly ahead | no |
| C2 | (c) | the same for "the last one" | as C1 | no |

Truths: K is one in (a), two in (b), three in (c). A1 is the end side, the same in hard and control. A2 is yes in hard and no in control. B2 is the other side in hard and the starting side in control. B3 is yes in hard and no in control; which of the two classes is named first is drawn per pair (seeded) and is the same in hard and control.

### 5. Measures (fixed before the run)
- A run is correct when the parsed letter is the correct option; an answer with no letter is wrong and counted as unparsed.
- **Scene value** of a question: the mean over all runs of that question in that scene and input (all rotations; in (b), both sources for B1 and B2). **Pair value:** the control scene's value minus the hard scene's value (for the split rate, hard minus control).
- **Headline, one per scenario, two-ear input:**
  - (a): the split rate, the share of K runs answering two or more (unparsed runs stay in the denominator and are not counted as split; their share is reported). Read as: the model takes the returning sound for a new source.
  - (b): accuracy on B2.
  - (c): accuracy on K. A merge is a K run answering one or two.
  The headline number is the mean of the pair values, with a 95% percentile interval from a bootstrap over pairs (10,000 resamples, seed in `config.yaml`). Three headlines at 95% each, with no correction: one GAP among three is weaker evidence than its own interval suggests.
- **Guard against a single clip carrying the result:** the headline interval is recomputed leaving out, for each clip in turn, every pair that contains it; and leaving out each class in turn (reported). The verdict rule of section 6 uses the leave-one-clip-out intervals.
- **What a (b) gap can and cannot be read as.** In (b) the two occupied positions are the same in hard and control at every step. A model that places each named sound by where it first heard it, and never follows it, answers the starting side for B2 in both variants: right in control, wrong in hard. So a gap on B2 by itself does not separate "switched the two sources at the crossing" from "does not follow a moving source". This comes with the parent plan's control design (its section 3). The run therefore reports, next to the share of hard-scene B2 runs that answer the starting side, the share of (a) control A1 runs that answer the starting side: one moving source, no second source, the end side differs from the start side. The **excess** is the share of hard-scene B2 runs answering the starting side minus the share of (a) control A1 runs answering the starting side, with a 95% percentile interval from a bootstrap that resamples the (b) pairs and the (a) pairs independently (10,000 resamples). The (b) verdict of section 6 rests on the B2 gap and its gates. The words "identity switch" are used for (b) only if the excess interval lies above zero; otherwise a (b) gap is reported as "does not report the sources' sides after a crossing", with the note that switching the sources was not separated from not following them.
- **Secondary, reported, no verdict:** every other question by scenario and variant; the one-channel input on everything; error types from the wrong option chosen (starting-side answer in B2, merge and split in K); the distribution of K answers per scenario; tallies per clip, per class, per correct side, per start side and, for C1 and C2, per azimuth band with positions behind 90 degrees shown apart (untested by the known-answer test); the share of runs answering each side.
- For (a) and (c) the share of correct answers per side is reported, and if one side holds more than 60% of the correct answers of a question, that question is also reported re-weighted to equal sides. In (b) the sides are balanced within each scene.

### 6. Rules for reading the result
- **Gates (the parent plan's check 4).** A gate is passed when the lower end of the 95% percentile bootstrap interval over pairs of the mean control scene value, two-ear input, is above the bar. The bar for a side question is the best score any constant answer would get on that question's actual truths in the control scenes (one half when left and right are equally often correct), not one third. The bar for K is one quarter.
  - K gates: control K above its bar in each of the three scenarios (the truth differs between scenarios, so a model that always gives one number fails at least two), and control K pooled over the three scenarios with equal weight per scenario above one third (so a model that answers one, two and three at random does not pass).
  - (a) is read if the K gates and the (a) control A1 gate pass.
  - (b) is read if the control B1 and B2 gates pass and the (a) control A1 gate passes (the model follows one moving source to its end side).
  - (c) is read if the K gates pass.
  Otherwise the scenario's verdict is NOT_READABLE, with the failed gate named.
- **Verdict per scenario,** the first that applies in this order: INVALID (below), TOO_FEW, NOT_READABLE, then by the interval: GAP if the headline interval lies above zero and stays above zero in every leave-one-clip-out recomputation; GAP_NOT_ROBUST if it lies above zero but not in every recomputation; NO_GAP_SEEN if it includes zero (reported with the interval; not a claim that there is no gap); REVERSED if it lies below zero (hard better than control; reported, no identity claim).
- INVALID for the whole run if the vendored parser and the release's parser disagree on any scored response. The only way back is fixed now: every run is re-scored with the release's own parser alone, the number of disagreements is reported, and the vendored parser's scores are not used.
- **Uses direction or not:** reported, no bar: the side questions on one-channel input against their bars.
- No result is tuned away. A question that turns out badly worded is reported as asked, and a changed wording is a new run.

### 7. Cost (an estimate from measured parts, `speculative` as a total)
Render: the listening batch took about 20 to 45 s per moving pair and about 3 s per static pair on a 28-core CPU host, so 180 pairs are well under an hour. Inference: 360 scenes x 2 inputs x about 12 runs is about 8,600 runs; at the file path's 0.55 s per item that is about an hour and a half on an A100, less if a scene's audio is loaded once for its runs. The experiment specialist quotes machine, price, hours and total from these before asking the lead for the rental; no machine is held while waiting for the lead.

## Predictions (before running; guesses, `speculative`)
- Gates: passed in all three scenarios. The weakest part is expected where several sources sound: in our rerun of the authors' STAR-Bench spatial script the multi-source relation category was the lowest (`results/bringup-v1/starbench/standard/sr/performance.json` of the bring-up, read 2026-11-29).
- (b): a gap on B2, with hard-scene errors mostly the starting side, above the (a) floor. (c): more merges with three voices than with three classes. (a): little or no split at 10 s, since the silence is 3 s and the sound is unchanged.
- One-channel input: side questions near their bars with a lean to "left"; K and A2 not much lower than two-ear.
- If all three show NO_GAP_SEEN with gates passed, the reading is that 10 s scenes of this kind are within the model's reach and the difficulties must be looked for at longer lengths or with harder variants, which is itself what stage 1 needs to know.

## Departures from the parent plan (stated)
- Two, three and four options, not four everywhere (parent section 4): the questions here have two or three meaningful answers, and padding them with empty options would add noise. Bars are set per question.
- No "lost" error type (parent sections 4 and 5): no question here has a wrong option that means a source was lost after silence; (a)'s split rate is the nearest.
- Re-identification accuracy from same-or-different questions (parent section 5, first way) is not in this run: with these scenes the answer would be the same in every scene. It needs the variants below.
- The identity tag per question is the last column of the table in section 4.

## Not in this run (stated so nobody reads more into it)
- Longer audio (30, 60, 120 s), the other models, and the cut-into-pieces baseline: item 5.
- A variant of (a) in which a different source returns after the silence, a crossing of two sources of the same class, and a (c) with a source that sounds twice: these make the identity questions sharper (the truth of "same source?" would vary) and need generator changes. First extensions after this run.
- Identity measures from a timeline (the parent plan's second way).
- The classes the PI names on 2026-12-03.

## PROPOSED choices
| # | Choice | Reason |
|---|---|---|
| S1 | 60 pairs per scenario, each scenario walking the frozen scene order on its own; runs with fewer if the order ends, TOO_FEW under 40 | paired comparison; the 98-scene pool caps one-scene-per-pair near 30 |
| S2 | the 60 clips of PR #118 that pass the clip rule; classes on hand before the PI's answer | a result this week; labelled; tallied per clip |
| S3 | level handling as in the bring-up, with the stop rule of section 3 | the form the known-answer test passed on |
| S4 | the questions of section 4, word for word, and the side bins | truth varies over the run; same words for hard and control |
| S5 | the measures of section 5 and the reading rules of section 6 | fixed before any answer is seen |
| S6 | two inputs (two-ear, one-channel); no ears-exchanged input in this run | the swap was shown in the bring-up; keeps the run to one short rental |

## Status
planned, PROPOSED values confirmed by the lead 2026-12-01; built, not run.

## Amendments
<!-- ### YYYY-MM-DD: what changed, why, and whether any results had been seen yet -->

### 2026-12-01: build readings, confirmed by the planning lead 2026-12-01, before anything was run
Points the design above left open, as the build (PR #120) reads them; no scene rendered, no model run, no result seen.
- Scoring uses the release's answer parser (the vendored copy) alone; the check that the vendored and release parsers agree on every scored response still sets INVALID.
- Bin edges are inclusive: within 10 degrees of straight ahead is "Directly ahead"; 30 to 150 degrees on either side is that side.
- C1 and C2 read the source's side at its first sounding step (the (c) sources are static, so any step gives the same side).
- A2's "in the middle" ignores silences that touch the start or the end of the recording.
- The per-clip tallies for K, A2 and B3 count each run against every clip in the scene.
- If leaving one clip out removes every pair of a scenario, that scenario's verdict is GAP_NOT_ROBUST.
- A pair retried in the next scene keeps its uid; the failed attempt's files are renamed `-try<N>`.

### 2026-12-01: gates when a scenario is TOO_FEW; the planning lead, 2026-12-01, before anything was run; found by the review of PR #120
A scenario with fewer than 40 pairs is not rendered or run and its verdict is TOO_FEW (section 1). Gates are then taken over the scenarios that were run. The per-scenario K gates apply to those scenarios. The pooled K gate is taken over those scenarios with equal weight, and its bar is the best score one constant answer would get across them: one third when three scenarios were run, one half when two were run. If only one scenario was run, K cannot be gated (its truth is the same in every scene) and a headline that rests on K is NOT_READABLE. If (a) was not run, (b) is read on its B1 and B2 gates alone, the excess is not computed, the words 'identity switch' are not used for (b), and the report says that the single-moving-source gate was not available. "The scenarios that were run" means scenarios with at least 40 scored pairs at the end; one that was rendered but fell below 40 through failed pairs is TOO_FEW and counts as not run for the gates. Its runs are still kept and reported without a verdict (the planning lead, 2026-12-01, confirming the build's reading).

### 2026-12-01: PROPOSED choices S1 to S6 confirmed by the lead, before anything was run
The planning lead asked the lead in its window: "1. Here: yes or no to the six choices for the scored run. I recommend yes to all." The lead's reply, word for word: "1. yes to all". Passed on by the planning lead on 2026-12-01. PR #117 (this PLAN) merged at 0eaf312. At that point no scene had been rendered, no model had been run and no result had been seen. `config.yaml` `proposals_confirmed_by_lead` is set to 2026-12-01 by this commit. In the same reply the lead approved the place-only pass on the Mac before renting ("2. yes"; no audio, no model, nothing paid).

### 2026-12-01: a fifth generator change, scenes that cannot be meshed are skipped; decided before any render or model run, no result seen
The Mac place-only pass (approved by the lead 2026-12-01) stopped with an error at scene 0810_841216, the 11th of the frozen order. Section 1 lists four generator changes; this is the fifth (the generator's PLAN amendment of 2026-12-01 has the details): a scene with a wall given with other than two end points, or whose room outline the mesh builder cannot triangulate, is skipped for geometry only and recorded with its reason, as S1 says for a scene that cannot host a placement. Any other mesh error still stops the run. In the 98-scene order seven scenes cannot be meshed (checked by building the mesh of all 98 on the Mac, the review of PR #122): 0810_841216 (order index 10), 0245_841008 (17), 0483_840994 (25), 0802_840243 (56) and 0898_841277 (59), whose room outline the mesh builder cannot triangulate ("ear clipping failed (polygon not simple?)"), and 0273_840788 (49), four of whose walls are polylines (6, 31, 31 and 24 points) where the mesh builder takes two end points; and 0226_840298 (order index 87), also a non-simple outline, which the place-only pass did not reach (its walks stopped after 79, 82 and 74 scenes) but a render retry could. So the scene pool of this run leaves out rooms with a non-simple outline (6, of which 5 reached by the place-only pass) and rooms with polyline walls (1); the result README states this under its limitations, with the skipped-scene records (`place-only/pairs.jsonl` and `gen/pairs.jsonl`, `scenes_skipped`, and `timing.json` `scene_walk` `skipped_after_last_pair` for a skip after a scenario's last pair) as its source. None of the seven was reached by listen-v1 (order indices 0 to 5) or used by the bring-up (its own 21 scenes), so nothing that built before fails now. The planning lead's OK, 2026-12-01: "yes, go ahead; this is inside the plan and does not need the lead ... A scene whose room outline cannot be meshed cannot host anything, and the skip is decided before any clip, audio or model", and for the second case: "Yes to the second case, as you wrote it: a specific pre-check (a wall with other than two points means skip, reason \"mesh: walls with other than two end points\" plus which walls), and the ear-clipping catch matching that message only; anything else raises."
