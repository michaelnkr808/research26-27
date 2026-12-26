# Novelty check: two-ear sound and a source outside the camera's view, nothing in between

Direction: hear-lab. Requested by the planning lead, 2026-12-25, after the owner chose this smaller question for the Interspeech 2027 paper. Reading only.

**Read depth.** "Sections": the relevant passages read, found by keyword; only HearVGo was read cover to cover. "Lead" means the planning-side literature agent re-read the passage; otherwise a worker read it. "Not found" means not found by the searches at the end, not that it does not exist.

## Claim checked

"A navigation world action model that hears two-ear sound heads toward a source that starts outside the camera's view, with nothing blocking the sound, shown by intact audio, ears exchanged and audio off in closed loop."

## Short answer

- **Not found as a whole:** no paper read has a video-generation action model, two-ear input, this kind of start and those three arms in closed loop.
- **HearVGo, now read in full, already has all three arms in open loop** (intact, silent, ears exchanged) on general omni models, with a goal that is not the sound.
- **The parts are taken.** A source out of view with a clear path has been reached on a real robot (BCNav). Intact, exchanged and unrelated audio have been compared in a closed sense-and-turn loop (a simulated robot head), the same study also switches hearing off (camera on, so not a matched arm), and HearVGo exchanges ears on large models. Audio has been removed at inference (AcousticDiffusion). Two-ear world models for navigation exist (AVJ-WM, AV-CDiT).
- **What is left, in one sentence:** the closed-loop three-way audio test for **navigation** on a **pretrained video-generation model that outputs actions**. It is a measurement claim, not a new ability, and "nothing in between" narrows the question without being a novelty.

## The two nearest papers, settled from full text (sections)

| | Muñoz Rojas et al. 2612.37237 | Kang et al. 2609.37084 (BCNav) |
|---|---|---|
| Source out of view and unobstructed? | Not a controlled condition. Tests start from two directions; onsets with gaze outside a 15° target window are reported, which is not "outside the camera view". No obstacle is described in the 6 x 5 x 3 m room (our reading) | Out of view in all real trials (Sec. V). Line of sight stated for the straight corridor, implied by the set-up for the empty semi-anechoic room; the T-junction source is round a corner. Simulation uses random headings, with no out-of-view split |
| Ears exchanged at inference, closed loop? | **Yes**: channels exchanged on trained heads, learning then left on; also on three calibrated baselines and six PPO agents | **No** exchange found |
| Measured | Share of speaking time with gaze within 15° of the speaker (camera off); fell to 0.02 to 0.05 after exchange, below unrelated-audio controls; hearing off (camera on) about 16%; time to reach the speaker | Success within 1 m (real: 10 trials per setting) |
| Pretrained world action model? | No: 244-unit hand-built learner, or small RL agents | No: depth policy with a pretrained depth encoder, fed one bearing number |

## Closest work

| Work | What it already shows | What is left for us | Read |
|---|---|---|---|
| Kang et al., *BCNav*, arXiv 2609.37084 (RO-MAN 2026) | Real rover; "the sound source is deliberately placed outside the depth camera's field of view at the start" (Sec. V). Table II(b): 100% in a semi-anechoic room (static and moving) and a straight corridor, 70% with obstacles, 20% at a T-junction; 10 trials per setting, one room and one corridor | Eight microphones and a classical direction estimator; the policy gets depth and one bearing number, not audio; no video generation; no exchange or audio-off arm seen | sections, lead |
| *Exploring Simple Emergent Intelligence through Organic Learning*, Muñoz Rojas et al., arXiv 2612.37237 | Simulated robot head on a fixed base (neck pans and tilts), two microphones. Camera-off test with an unrelated-room audio control; channels exchanged on trained heads, baselines and PPO agents (sections 3 and 5). On trained heads: "Every standard head initially turned away from the speaker" (section "Reversing the microphones") | Trained heads with vision alone reach about 16% gaze on target against 39% by sound alone (Sec. 3), with the camera on, so intact, exchanged and hearing-off are all reported, though not as one matched set. No navigation, no video-generation model. Intact against exchanged against unrelated audio in a closed loop is **not** new | sections, lead |
| *HearVGo: Benchmarking Sound-Conditioned Trajectory Adaptation for Urban Walking*, anonymous ICLR 2027 submission (under review), OpenReview 0VS8HvxJyN | 14 omni models with no task-specific fine-tuning predict ten waypoints once per query (Sec. 3.3, 4.1) toward a goal **independent of the sound source**; sound should change the route. 379 Adapt and 157 Preserve cases in CARLA. Silence replaces both channels (Table 5, gains in a few models only). Ears exchanged on 5 models, with and without RGB-D: the predicted avoidance side flips in 0.26 to 2.11% of Adapt cases (Table 7; a flip counts only if the path's mean offset moves more than 0.25 m to the other side, App. F) | Not closed loop (its limitation, Sec. 5); no training on the task; sound is not the goal; no split by source in or out of the camera's view reported | full text, lead (text layer; figures not examined) |
| Villar-Corrales et al., *Predicting Sight and Sound...* (AVJ-WM), arXiv 2611.37579 | Two-ear world model that plans to sounding goals. Its closed-loop out-of-sight goals are in other rooms (Sec. J.2), where no world model reaches a medium or hard sound goal (Sec. J.9). Offline goal walks start with the goal in view (Sec. J.2). Ears are swapped as training augmentation (Table S23) | Removing its two binaural changes drops offline sound-goal success from 18.0 to 6.2 (Table S24, separately trained variants), so a two-ear benefit in a planning world model is already reported. Left: out of view but unobstructed; exchange or audio-off at inference; actions output directly | sections, lead |
| Chen et al., *SoundSpaces*, arXiv 1912.11474 (ECCV 2020), and the audio-goal line after it | Policies reach sounding targets outside the visual range in closed loop, with sound added against without | No channel exchange and no split by start angle found in the versions checked; discrete or RL policies | sections, worker |
| Guo et al., *Audio-Visual Rearrangement*, arXiv 2611.30171 | Closed loop, two ears, start azimuths over the full circle (Sec. 5.1); monaural against spatial encoder (Table 3), all success low | No exchange; no split by azimuth or visibility found; not a world action model | sections, worker |
| Zhura et al., *AcousticDiffusion*, arXiv 2609.21792 | Diffusion policy on a real quadruped; audio conditioning removed at inference (Sec. IV-E, Table III) | Removal of speech and direction inputs scored separately on a synthetic-navigation validation set (recorded audio, simulated directions), not in closed loop; four microphones; no exchange | sections, worker |
| Wang et al., *Audio-Visual World Models*, arXiv 2512.00883 | Two-ear video-and-audio world model as lookahead for a pretrained navigation policy, closed loop | The world model does not output the actions; no exchange test seen | sections, worker (and our 2026-11-16 check) |
| Liu et al., *OmniEcho*, arXiv 2609.23407 | Omni model outputs trajectories; closed-loop benchmark; a qualitative robot run to an initially out-of-view alarm (Fig. 20) | Four-channel ambisonics, not two ears; no exchange or audio-off arm in navigation seen | sections, worker |
| Fan et al., *ListenVLA*, arXiv 2610.16313 | Replaces the audio of a trained policy at inference with images, instruction, state and noise held fixed (Sec. IV-D) | Manipulation, one channel, predicted actions; a precedent for the paired design | earlier note; reviewer |
| NaVLA2, AAAI 2026, doi:10.1609/aaai.v40i22.38886 (see the 2026-12-24 note) | Audio navigation policy; spatial audio raises success against separately trained arms | No within-model exchange found | earlier read; not reopened |

Turning a robot's head or body toward a voice is also an old topic in robot audition (for example Nakadai et al., IROS 2000, doi:10.1109/IROS.2000.893225; **record only, not read**).

## Claim we could defend

> In closed loop, we test whether a video-generation navigation model uses two-ear sound to turn toward a source that starts outside its camera view with a clear acoustic path, by comparing intact audio, exchanged ears and no audio in the same episodes.

If the result is positive: "Intact audio led it toward the source more often than exchanged audio, and more often than no audio." It must beat both: beating silence alone does not show the side is used. State how "toward" is scored. To our knowledge this has not been reported for a video-generation action model; say "we are not aware of", not "first".

**Avoid:** "first robot (or agent) to navigate to an unseen or out-of-view sound"; "first ear-exchange test"; "hears round corners" or "non-line-of-sight"; "localises the source" (an exchange tests left against right, not front against back or distance); "uses spatial audio like humans"; any real-robot reading.

## Design points for the claim (our inference, no source)

- For a source close to straight behind, turning either way ends up facing it, so exchanged ears should cost little there. Sources near the side are the informative ones. Fix the angle bins before the run and report behind separately.
- "Audio off" shows that sound matters; only the exchange shows that the side matters, and silence may be an unfamiliar input. Use the same episodes and noise draws (ListenVLA holds them fixed this way).
- BCNav's 100% in one semi-anechoic room and one straight corridor (10 trials each) means reviewers will find reaching such a source easy. The interest is in what this model does with raw two-ear input, so do not sell success rate.

## Searched

- alphaXiv discovery: about 30 queries (audio-visual navigation with start direction or field of view; channel swap and mono or muted ablations; binaural audio in vision-language-action, world action, world and diffusion policy models; sound-following robots; HearVGo; NaVLA2). About 13 web queries, one OpenReview API search.
- **Added 2026-12-25, ICASSP 2025 and 2026, titles only:** all records Crossref returns under the two proceedings names (3,310 and 4,589; not checked against the official programme), matched by keyword (navigation, embodied, robot, agent with sound, binaural, interaural, ear or channel swap, world model, vision-language-action). No title was about audio-visual or sound-goal navigation or a channel-exchange test. **One agent acts on two-ear sound** (missed by the first keyword pass, found in review): Ledder, Qin and van der Heijden, *Audio-Driven Reinforcement Learning for Head-Orientation in Naturalistic Environments*, ICASSP 2025, doi:10.1109/ICASSP49660.2025.10890108, arXiv 2409.10048 (read in full): a small deep Q-network turns a simulated head toward a talker from stereo speech, talkers in the frontal half, closed loop; no camera, no navigation, no exchange or audio-off arm. It does not change what is left. Other titles' abstracts were not read, and a title scan can miss such work.
- **Added 2026-12-25, four papers earlier only seen (arXiv HTML, abstract region and keyword passages):** Yu et al., *Sound Adversarial Audio-Visual Navigation*, 2202.10910 (a binaural agent against a second sound that attacks it; no ear exchange found); *HEAR*, 2603.16086 (sound for manipulation, not direction toward a goal); *HelixWorld*, 2609.38123 (generates stereo sound from camera actions, so sound is an output); *Navig-AI-tion*, 2603.13200 (spatial audio cues for 12 human walkers). None changes what is left.
- HearVGo: the owner supplied the PDF on 2026-12-25; it is not in the repo.
- Not opened: HearVGo forum page, one other OpenReview PDF (identity unknown), Gan et al. 1912.11684 (no usable text).
- Not searched title by title: Interspeech (see the 2026-12-24 scan), ICRA, IROS, CoRL, NeurIPS, ICLR programmes. Older robot-audition and audio-servoing work was barely searched.
