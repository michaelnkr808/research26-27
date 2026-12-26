# Novelty check: two-ear sound and a source outside the camera's view, nothing in between

Direction: hear-lab. Requested by the planning lead, 2026-12-25, after the owner chose this smaller question for the Interspeech 2027 paper. Reading only.

**Read depth.** "Sections": the relevant passages read, found by keyword; no paper here was read cover to cover. "Lead" means the planning-side literature agent re-read the passage; otherwise a worker read it. "Not found" means not found by the searches at the end, not that it does not exist.

## Claim checked

"A navigation world action model that hears two-ear sound heads toward a source that starts outside the camera's view, with nothing blocking the sound, shown by intact audio, ears exchanged and audio off in closed loop."

## Short answer

- **Not found as a whole:** no paper read has a video-generation action model, two-ear input, this kind of start and those three arms in closed loop.
- **The parts are taken.** Reaching a source that starts out of view has been done on a real robot (BCNav). Exchanging the ears as a test has been done (HearVGo; a simulated robot head). Removing audio at inference has been done (AcousticDiffusion). Two-ear world models for navigation exist (AVJ-WM, AV-CDiT).
- What is left is the controlled closed-loop measurement on this kind of model. It is a measurement claim, not a new ability.

## Closest work

| Work | What it already shows | What is left for us | Read |
|---|---|---|---|
| Kang et al., *BCNav*, arXiv 2609.37084 (RO-MAN 2026) | Real rover; "the sound source is deliberately placed outside the depth camera's field of view at the start" (Sec. V). Table II(b): 100% in a semi-anechoic room (static and moving) and a straight corridor, 70% with obstacles, 20% at a T-junction | Eight microphones and a classical direction estimator; the policy gets depth and one bearing number, not audio; no video generation; no exchange or audio-off arm seen | sections, lead |
| *Exploring Simple Emergent Intelligence through Organic Learning*, Muñoz Rojas et al., arXiv 2612.37237 | Simulated static robot head, two microphones. Channels exchanged on trained heads: "Every standard head initially turned away from the speaker" (section "Reversing the microphones") | Gaze turning only, a tiny custom learner; no navigation, no large model. The turn-away-under-exchange result itself is **not** new | sections, lead |
| *HearVGo*, ICLR 2027 submission, OpenReview 0VS8HvxJyN | Exchanges left and right on 14 zero-shot omni models that output trajectories and reports few reversals | Sound there is a hazard, not the goal; no trained policy. Whether it is closed loop is unknown | **abstract only** (bot check, not bypassed) |
| Villar-Corrales et al., *Predicting Sight and Sound...* (AVJ-WM), arXiv 2611.37579 | Two-ear world model that plans to sounding goals. Its closed-loop out-of-sight goals are in other rooms (Sec. J.2), where no world model reaches a medium or hard sound goal (Sec. J.9). Offline goal walks start with the goal in view (Sec. J.2). Ears are swapped as training augmentation (Table S23) | Out of view but unobstructed; exchange or audio-off at inference; actions output directly | sections, lead |
| Chen et al., *SoundSpaces*, arXiv 1912.11474 (ECCV 2020), and the audio-goal line after it | Policies reach sounding targets outside the visual range in closed loop, with sound added against without | No channel exchange and no split by start angle found in the versions checked; discrete or RL policies | sections, worker |
| Guo et al., *Audio-Visual Rearrangement*, arXiv 2611.30171 | Closed loop, two ears, start azimuths over the full circle (Sec. 5.1); monaural against spatial encoder (Table 3), all success low | No exchange; no split by azimuth or visibility found; not a world action model | sections, worker |
| Zhura et al., *AcousticDiffusion*, arXiv 2609.21792 | Diffusion policy on a real quadruped; audio conditioning removed at inference (Sec. IV-E, Table III) | Removal scored on recorded windows, not in closed loop; four microphones; no exchange | sections, worker |
| Wang et al., *Audio-Visual World Models*, arXiv 2512.00883 | Two-ear video-and-audio world model as lookahead for a pretrained navigation policy, closed loop | The world model does not output the actions; no exchange test seen | sections, worker (and our 2026-11-16 check) |
| Liu et al., *OmniEcho*, arXiv 2609.23407 | Omni model outputs trajectories; closed-loop benchmark; a qualitative robot run to an initially out-of-view alarm (Fig. 20) | Four-channel ambisonics, not two ears; no exchange or audio-off arm in navigation seen | sections, worker |
| NaVLA2, AAAI 2026, doi:10.1609/aaai.v40i22.38886 (see the 2026-12-24 note) | Audio navigation policy; spatial audio raises success against separately trained arms | No within-model exchange found | earlier read; not reopened |

Turning a robot's head or body toward a voice is also an old topic in robot audition (for example Nakadai et al., IROS 2000, doi:10.1109/IROS.2000.893225; **record only, not read**).

## Claim we could defend

> In closed loop, we test whether a video-generation navigation model uses two-ear sound to turn toward a source that starts outside its camera view with a clear acoustic path, by comparing intact audio, exchanged ears and no audio in the same episodes.

If the result is positive: "Intact audio led it toward the source more often than exchanged or absent audio." To our knowledge this has not been reported for a video-generation action model; say "we are not aware of", not "first".

**Avoid:** "first robot (or agent) to navigate to an unseen or out-of-view sound"; "first ear-exchange test"; "hears round corners" or "non-line-of-sight"; "localises the source" (an exchange tests left against right, not front against back or distance); "uses spatial audio like humans"; any real-robot reading.

## Design points for the claim (our inference, no source)

- For a source close to straight behind, turning either way ends up facing it, so exchanged ears should cost little there. Sources near the side are the informative ones. Fix the angle bins before the run and report behind separately.
- "Audio off" shows that sound matters; only the exchange shows that the side matters. Both need the same episodes and noise draws.
- BCNav's 100% in open rooms means reviewers will find reaching such a source easy. The interest is in what this model does with raw two-ear input, so do not sell success rate.

## Searched

- alphaXiv discovery: about 30 queries (audio-visual navigation with start direction or field of view; channel swap and mono or muted ablations; binaural audio in vision-language-action, world action, world and diffusion policy models; sound-following robots; HearVGo; NaVLA2). About 13 web queries, one OpenReview API search.
- Not opened: HearVGo PDF and forum, one other OpenReview PDF (identity unknown), Gan et al. 1912.11684 (no usable text). Seen in search and not opened include 2202.10910, 2603.16086, 2609.38123, 2603.13200.
- Not searched title by title: ICASSP, Interspeech (see the 2026-12-24 scan), ICRA, IROS, CoRL, NeurIPS, ICLR programmes. Older robot-audition and audio-servoing work was barely searched.
