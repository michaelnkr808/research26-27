# Plan: first scored run, MiDashengLM-Spatial on the three scenarios at 10 s (item 4 of the baseline evaluation plan's order of work)

Written and committed before anything is built or run. Once the run starts, this design is not edited: changes go below as dated amendments that say whether any result had been seen.

**Source of the task:** `../../writing/2026-11-26-baseline-evaluation-plan.md`, section 8, item 4 ("The experiment `PLAN.md`: questions, metrics, scene counts, predictions and pass rules, fixed before the scored run"), and the lead, 2026-12-01, two days before the PI meeting of 2026-12-03: "we can keep pushing for results". Written by the planning lead; the experiment specialist builds and runs it. Base: main at 6ce7ce7.

**Labels:** `verified` = read by the planning lead in the named file on 2026-11-29 to 2026-12-01; `recalled` = from memory; `speculative` = the planning lead's reading or proposal. Nothing here has been built or run. Every choice marked **PROPOSED** waits for the lead's yes; the run refuses to start until `config.yaml` `proposals_confirmed_by_lead` is a date (the rule of the two experiments before this one).

## Question

At 10 s, does MiDashengLM-Spatial answer worse on a scene that needs it to keep track of which source is which than on the same scene without that difficulty? Three difficulties, each against a control that differs in one thing only: a source that stops and is heard again; two sources whose paths cross; three sources of one class. This is the first measurement of stage 1. It is one model, one length and a small set of sounds; it does not say anything about long recordings yet.

## What is already checked (and what this run leans on)

- The simulator's left and right cue is right for sources in line of sight (`../2026-11-26-step2-audio-check/`, PR #95).
- The model behaves as released and names the side on our renders: two-ear 143 of 144 runs, ears exchanged 139 of 144, one-channel 70 of 144 with a lean to "left"; about 0.25 s per 10 s clip on an A100 in float32 (`../2026-11-29-midasheng-spatial-bringup/LOG.md`, 2026-11-30 entry; the experiment specialist's figures, `verified` as read there).
- The generator makes the three scenarios and their controls at 10 s with a ground-truth record per source and step; 12 scenes were rendered and the lead heard the sides, the movement and the swap in the crossing pair (`../2026-11-29-scene-generator/`, PR #106; `../../LOG.md` 2026-12-01).

## Design

### 1. Scenes
- Made by the scene generator of `../2026-11-29-scene-generator/` at the merged commit, with its confirmed settings unchanged: listener in place, sources in free space, line of sight to every source at every step, 10 positions per second with the 0.05 s crossfade, ears at 1.3 m, the scenario geometry of its `PLAN.md` section 3. `batch.purpose: scored`, so no `listening_only` clip (the telephone ring) can enter.
- **PROPOSED (S1), scene count:** 60 pairs per scenario (a pair is one hard scene and its control), 180 pairs, 360 scenes. For this, each scenario walks the generator's frozen scene order from the start on its own, one pair per scene per scenario (the generator's listening batch gave each pair its own scene across scenarios; with 98 scenes that would cap a scenario near 30 pairs). A scene that cannot host a placement is skipped for geometry only and recorded, as now. If a scenario ends the order with fewer than 40 pairs, its verdicts are TOO_FEW and the lead decides. Why 60: the comparison is paired, and with 60 pairs a gap of roughly 20 points in a yes-or-no measure is visible while smaller ones are not (`speculative`, a rough reading, not a power calculation); render and inference cost do not limit it (section 7).
- The two pairs per scenario of the listening batch may come out again as scored pairs (a placement depends only on seed, scenario, pair index and scene). The lead heard them; no model was run on them, so no model outcome has been seen.
- InteriorGS `train_seen` scenes only, the generator's pool. No test_unseen scene. Stated limit: placements need open floor, so the scenes are rooms with open floor (in the bring-up about one scene in five hosted its stricter placement; the generator's own rule placed 12 of 12 within its first 20 scenes).

### 2. Sound clips
- Only clips with a licence that allows scored scenes and sharing renders, from `../../literature/survey/2026-11-30-listening-batch-clip-list.md` (PR #110) and an extension of it asked of the literature specialist on 2026-12-01.
- **PROPOSED (S2), clip set:** speech from at least 10 LibriSpeech dev-clean speakers (one utterance each), and at least 3 other classes from ESC-50 with at least 3 clips each, every clip CC0 or CC-BY on both ESC-50 and Freesound. The classes are the ones on hand before the PI names the classes that matter (2026-12-03); the run is labelled as such. If the extension is not merged in time, the run uses the clips of PR #110 (3 speakers, 2 vacuum cleaners, 2 alarm clocks, 1 dog) and says so in its first line.
- Every source of a scene plays a different clip, so in this run "the same source" and "the same clip" coincide. Scenario (c) hard uses three different speakers.
- Scenario (a) uses only clips whose own longest quiet stretch is under 1.0 s (measured on the dry clip with the generator's quiet-frame rule), so that question A2 has one answer.
- Results are also tallied per clip and per class: with few clips, a result can belong to a clip and not to the scenario.

### 3. What the model is given
- The release's own path, as in the bring-up: two-channel file read by the release's loader (resampled to 16 kHz), one user turn with audio then text, no system message, greedy decoding, float32, `max_new_tokens` 1024, the release's multiple-choice prompt form and its answer parser. Model revision, authors' repo commit and environment pins are the bring-up's.
- Two inputs per scene: **two-ear**, and **one-channel** (the mean of the two ears, in both channels), the plan's control for "does not use direction".
- **PROPOSED (S3), level rule:** the clips go to the model through the same code path and at the same level handling as the bring-up's known-answer clips (no gain), because that is the input form the known-answer test passed on. Before the run, with no model answer on a scored scene seen, the experiment specialist reads the release's audio loader and writes down what it does with samples beyond 1.0, and compares the peak levels of the scored batch with those of the 48 bring-up clips. If the loader hard-clips, or the scored batch's largest peak is more than 6 dB above the bring-up clips' largest peak, the run stops and the lead decides on one shared gain for all scored clips (never a per-clip gain: loudness differences between sources and distances are part of the scene).

### 4. Questions
All multiple choice; options are rotated cyclically so the correct answer sits at every letter once (the release's rotation, as in the bring-up). One run is one scene, one input, one question, one rotation. The question text is fixed here; `{X}` and `{Y}` are class names from a fixed table in `config.yaml` ("the person speaking", "the vacuum cleaner", ...). Every answer is computed from the generator's ground-truth record, never by hand.

Side bins, shared by all questions: Left side = azimuth +30 to +150 degrees, Right side = -30 to -150, Directly ahead = within 30 degrees of straight ahead. A side question about a source whose azimuth at the asked time is within 10 degrees of a bin edge is not asked (decided from the ground truth before any answer).

- **Every scene, K: "How many different sound sources are in the recording?"** One / Two / Three / Four. Truth: one in (a), two in (b), three in (c), so the truth varies over the run.
- **(a) stop and return** (one moving source):
  - A1: "Which side is the sound on at the end of the recording?" Left side / Right side / Directly ahead.
  - A2: "Is there a silence of more than two seconds in the middle of the recording?" Yes / No. Truth: yes in hard, no in control.
- **(b) crossing** (two moving sources of different classes), asked once for each of the two sources:
  - B1: "At the start of the recording, which side is {X} on?" Left side / Right side / Directly ahead.
  - B2: "At the end of the recording, which side is {X} on?" same options. Truth: the other side in hard, the starting side in control.
  - B3 (once per scene): "Do {X} and {Y} swap sides during the recording?" Yes / No.
- **(c) three sources** (three voices in hard, three classes in control), worded by order so hard and control get the same words:
  - C1: "Three sounds start one after another. Which side does the first one come from?" Left side / Right side / Directly ahead.
  - C2: the same for "the last one".

### 5. Measures (fixed before the run)
- A run is correct when the parsed letter is the correct option; an answer with no letter is wrong and counted as unparsed. Accuracy is the share of correct runs; each is reported with its chance level (1/4, 1/3 or 1/2), its Wilson 95% interval, and the share of scenes correct at every rotation.
- **Headline, one per scenario, two-ear input, hard against control, paired by pair:**
  - (a): the split rate, the share of K runs answering two or more. Read as: the model takes the returning sound for a new source.
  - (b): accuracy on B2. An identity switch is a hard-scene B2 run that answers the starting side.
  - (c): accuracy on K. A merge is a K run answering one or two.
  The headline number is the mean over pairs of (control minus hard) for accuracy, or (hard minus control) for the split rate, with a 95% interval from a bootstrap over pairs (10,000 resamples, seed in `config.yaml`).
- **Secondary, reported, no verdict:** every other question by scenario and variant; the one-channel input on everything; error types from the wrong option chosen (switch, merge, split); tallies per clip, per class, per correct side and per start side; the share of runs answering each side (the model leaned to "left" on one-channel input).
- By construction the correct sides are balanced within (b) (each scene asks about a source on each side). For (a) and (c) the share of correct answers per side is reported, and if one side holds more than 60% of the correct answers of a question, that question is also reported re-weighted to equal sides.

### 6. Rules for reading the result
- **Readable or not (the evaluation plan's check 4).** A scenario's headline is read only if the model can do the control: the lower end of the Wilson interval of the control's two-ear accuracy is above chance for (b) B1 and B2, for (c) K, and for (a) K and A1. Otherwise the scenario's verdict is NOT_READABLE: the model fails on the scene for reasons that are not identity.
- **Verdict per scenario:** GAP if the bootstrap interval of the headline lies above zero; NO_GAP_SEEN if it includes zero (reported with the interval; it is not a claim that there is no gap); TOO_FEW under 40 pairs; NOT_READABLE as above; INVALID if the vendored parser and the release's parser disagree on any scored response.
- **Uses direction or not:** reported, no bar: the side questions on one-channel input against their chance level.
- No result is tuned away. A question that turns out badly worded is reported as asked, and a changed wording is a new run.

### 7. Cost (an estimate from measured parts, `speculative` as a total)
Render: the listening batch took about 20 to 45 s per moving pair and about 3 s per static pair on a 28-core CPU host (`../2026-11-29-scene-generator/LOG.md`), so 180 pairs are well under an hour. Inference: about 360 scenes x 2 inputs x about 15 runs is about 11,000 runs at a fraction of a second each on an A100, under an hour with setup the larger part. The experiment specialist quotes machine, price, hours and total from these before asking the lead for the rental; no machine is held while waiting for the lead.

## Predictions (before running; guesses, `speculative`)
- Controls: readable in all three scenarios (single- and two-source side questions are close to what the bring-up tested; the model's weakest published category is relations between several sources).
- (b): a gap on B2, with hard-scene errors mostly the starting side. (c): more merges with three voices than with three classes. (a): little or no split at 10 s, since the gap is 3 s and the sound is unchanged.
- One-channel input: side questions near chance with a lean to "left"; K and A2 not much lower than two-ear.
- If all three show NO_GAP_SEEN with readable controls, the reading is that 10 s scenes of this kind are within the model's reach and the difficulties must be looked for at longer lengths or with harder variants, which is itself what stage 1 needs to know.

## Not in this run (stated so nobody reads more into it)
- Longer audio (30, 60, 120 s), the other models, and the cut-into-pieces baseline: item 5.
- A variant of (a) in which a different source returns after the silence, a crossing of two sources of the same class, and a (c) with a source that sounds twice: these make the identity questions sharper (the truth of "same source?" would vary) and need generator changes. First extensions after this run.
- Identity measures from a timeline (the evaluation plan's second way).
- The classes the PI names on 2026-12-03.

## PROPOSED choices
| # | Choice | Reason |
|---|---|---|
| S1 | 60 pairs per scenario, each scenario walking the frozen scene order on its own; TOO_FEW under 40 | paired comparison; the 98-scene pool caps one-scene-per-pair near 30 |
| S2 | the clip set of section 2, classes on hand before the PI's answer | a result this week; labelled; tallied per clip |
| S3 | level handling as in the bring-up, with the stop rule of section 3 | the form the known-answer test passed on |
| S4 | the questions of section 4, word for word, and the side bins | truth varies over the run; same words for hard and control |
| S5 | the headlines of section 5 and the reading rules of section 6 | fixed before any answer is seen |
| S6 | two inputs (two-ear, one-channel); no ears-exchanged input in this run | the swap was shown in the bring-up; keeps the run to one short rental |

## Status
planned. Not built, not run. PROPOSED values not confirmed.

## Amendments
<!-- ### YYYY-MM-DD: what changed, why, and whether any results had been seen yet -->
