# Novelty check against the test-pass result

Direction: hear-lab. Requested by the planning lead (hear-planning) for the owner, 2027-01-01. Reading only. It updates `2026-12-25-novelty-out-of-view-line-of-sight-claim.md` (#273, #274), which was written before there was a result.

Marks: `verified` = read in the paper in this session; `earlier` = from the notes of 2026-12-24 or 12-25, not reopened; `inference` = our reading, not the paper's words. "Not found" means not found by the searches at the end, not that it does not exist.

## Claim checked

From `../../LOG.md`, fifty-first addendum: a pretrained navigation world action model (WNM-3D), fine-tuned to take two-ear audio and driven closed loop in rooms it was not trained in, with the source starting outside the camera view, nothing blocking it, 60 to 150 degrees to the side: over the first 2 m it heads to the source's side; exchanging the ears at inference sends it to the other side; audio off falls in between (181, 38 and 103 of 262 starts, 193 rooms). One training run. Side only.

## Verdict

- **The whole claim: not found.** `verified` for the papers below, `inference` for the absence.
- **Taken: exchanging the ears of a closed-loop learner turns it the wrong way.** Muñoz Rojas et al. (2612.37237) report exactly this for a simulated robot head that turns but does not travel.
- **Taken: reaching a source that starts out of view with a clear path.** BCNav (2609.37084) does it on a real rover; audio-visual navigation since SoundSpaces (1912.11474) sends agents to sources they cannot see.
- **Taken: a two-ear benefit in a navigation world model** (AVJ-WM, 2611.37579), from retrained variants, offline.
- **Taken: removing the direction input of a moving agent at inference** ("Active Listening", 2612.18140, below).
- **Open in this search:** the three-way inference-time test (intact, exchanged, off, same starts) on an agent that **travels**, on a **pretrained video-generation model that outputs actions**, with the start side controlled and out of view.

## The two questions

**Has anyone exchanged the channels at inference in closed loop and shown the heading flips?** Yes for a turning head, not found for a travelling agent.
2612.37237, section "Reversing the microphones" (`verified`): channels exchanged on trained heads with nothing else changed; the authors write that "Every standard head initially turned away from the speaker". Gaze within 15° of the speaker fell from 0.39 to 0.02 (Table 1), below the unrelated-audio control of 0.08; the correlation between the learned sound map and the seen direction changed sign in all ten heads. The same reversal breaks three fixed controllers (Table 1) and six PPO agents (section 5). Differences from us: learning is frozen during each test, but between tests the head keeps learning with the channels exchanged (the paper's point is that it recovers); the measure is time on target, not which side it went; the control for the exchange is audio from another room. A hearing-off condition (camera only, about 0.16) is reported in section 3, not as a matched arm on the same starts.

**Is the source out of view at the start there?** Not as a controlled condition (`verified`). The main test runs with the camera switched off, from two starting directions; a side analysis takes speech onsets with gaze outside a 15° window (section 3), which is not the same as outside the camera view.

## Closest papers

| Paper | What they did that we do | What we do that they do not | Where |
|---|---|---|---|
| Muñoz Rojas et al., arXiv 2612.37237v1 (22 Dec 2026) | Closed loop, two microphones, exchange at inference turns it away; an audio control; camera-off and camera-only conditions | Travel through rooms; pretrained video action model; out-of-view start by design; silence on the same starts | full text, `verified`; Table 1, sections 3 and 5 |
| Kang et al., BCNav, arXiv 2609.37084v1 (RO-MAN 2026 per the 12-25 note) | Closed loop; "the sound source is deliberately placed outside the depth camera's field of view at the start of the episode" (Sec. V) in real trials | Raw two-ear audio into the model (theirs is eight microphones, a classical estimator and one bearing number); any inference-time exchange or audio-off arm. Their simulation uses random headings with no out-of-view split (Sec. IV-A). Their ablation table has no audio arm; the proportional controller uses the same bearing (Table II(a)) | full text, `verified` |
| Villar-Corrales et al., AVJ-WM, arXiv 2611.37579v1 | Two-ear world model for navigation with a planner, replanning in closed loop; sound goals | Exchange or removal of the ears at inference in its navigation benchmark (ears are swapped only as training augmentation, Table S23); a closed-loop test of what sound contributes (no world model reaches a medium or hard sound goal, Sec. J.9, and the closed-loop column of Table S24 has 2 s image goals only); actions output directly | sections 6, J.1 to J.9, Tables 4, S23, S24, `verified` |
| HearVGo, ICLR 2027 submission, OpenReview 0VS8HvxJyN | Intact, silent and exchanged audio on video-plus-two-ear models | Closed loop; any training on the task; sound as the thing to head to. There the predicted side flips in only 0.26 to 2.11% of cases, across the five models tested (Table 7) | text layer of the owner's PDF; full on 12-25, the abstract, ablation and closing sections reread now |

Table S24 exactly (`verified`, offline sound end goal, success %): full recipe 18.0, without the two-ear loss term 12.7, without both sound changes 6.2. These are separately trained variants, and the goal walks start with the goal in view (Sec. J.2), so it is neither an inference-time test nor an out-of-view one.

## New since 2026-12-25 or missed then

None changes the verdict.

- Mao et al., D2AVN, 2612.30171v1 (18 Dec): audio-visual navigation with binaural or four-channel input. Its tables compare methods and turn parts of the model off (Tables 2 to 4); no channel exchange found. Passages and tables by keyword, `verified`.
- Liu et al., BioAVNav, 2612.01439 (1 Dec): no exchange, mono or audio-off passage found by keyword. Not read through.
- "Active Listening: Learning to Move for Embodied Target Speech Extraction", 2612.18140v2: a moving agent with a microphone array. It zeroes input features at inference, including the spatial (direction) features, and success collapses (Section 9.10, Table 5), so removing the direction cue from a travelling agent at inference is also reported. No channel exchange found. Section 9.10 `verified`, found in review; the rest not read through.
- PhysHear, 2612.38003: four-channel question answering (12-24 note); keyword pass found no exchange.
- ADAPT, 2610.15956: closed-loop audio and depth navigation with four-channel ambisonics; its ablation table (Table 3) removes training parts, not audio channels. By keyword, `verified`.
- OmniEcho, 2609.23407: as on 12-25 (`earlier`).

## The biggest threat, and what a reviewer would say

**2612.37237.** "Swapping the two microphones and watching a closed-loop learner turn the wrong way has been shown, with controls, on the same kind of two-channel input. Your result is that experiment with a large pretrained model and a walking camera."

A second reviewer line needs no new paper: "Audio-visual navigation agents have walked to unseen sources from two-ear sound since 2020; of course exchanging the ears sends yours the other way." The answer to both is that the paper measures whether **this kind of model** uses the side once audio is added to it, not that a robot can (`inference`).

2612.37237 is an arXiv preprint with no venue printed, and its authors say AI systems wrote the code, ran the experiments and drafted the text (its closing statement). It still has to be cited.

## Claim that is safe

> With a source that starts outside the camera view and an unobstructed path, exchanging the two ears at inference time reduced the starts in which a fine-tuned navigation world action model headed to the source's side over its first 2 m from 181 to 38 of 262; we found no earlier report of this test for a travelling agent or a video-generation action model.

"Sends it to the other side" holds for walks that cover the 2 m: 151 of the 189 exchanged-ear walks that do end on the other side (LOG, fifty-first addendum). Do not say it of all 262, since walks that stop early count as not toward.

Keep in the same paragraph: one training run; one sound; side, not angle, finding or stopping; the source usually comes into view within the 2 m, so only the start is out of view.

**Avoid:** "first"; "the first ear-exchange test"; "first to navigate to an unseen sound"; "localises" or "finds" the source; "heads there by hearing alone"; any real-robot reading.

## For the owner to read

- 2612.37237: section "Reversing the microphones" and Table 1.
- BCNav: Sec. V.
- HearVGo: the paragraph before Table 7, and Table 7.

## Searched

- arXiv API, 20 queries, newest first (audio-visual navigation, binaural with robot or navigation, world or action models with audio, channel swap, SoundSpaces, robot audition). 229 distinct records. The index may lag the last days of December.
- alphaXiv discovery, 14 queries; 6 web searches.
- Citing papers from Semantic Scholar for SoundSpaces (conference and arXiv records), SAVi, BCNav, AVJ-WM, AV-CDiT and waypoint navigation (2008.09622). Some calls were rate-limited and retried; the list can lag.
- Keyword pass over the arXiv HTML of 336 candidate papers for exchange, mono and out-of-view wording, with the hits looked at for those that are about robots or agents and audio. 12 candidates had no HTML and were not scanned: 2308.06891, 2301.00964, 2103.06049, 2508.04333, 2307.12129, 1902.05446, 2503.16482, 1908.08160, 1612.06151, 2004.09886, 2604.02781, 2510.02110. A keyword pass can miss a differently worded test.
- Not searched title by title: Interspeech, ICRA, IROS, CoRL, NeurIPS, ICLR. Older robot audition and audio servoing barely searched.
