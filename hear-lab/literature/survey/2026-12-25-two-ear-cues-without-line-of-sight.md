# Which two-ear cues still tell a source's side without line of sight

Direction: hear-lab. Requested by the planning lead (hear-planning), 2026-12-25. Reading only. The project figures this answers (louder ear on the source's side about half the time out of sight; arrival-time cue right in about 0.78 of the one window in six that has it) are planning's, not rechecked here.

"Verified" means the passage named was read this session. Most papers were read by section or abstract, as marked. Anything about our own case is inference.

## Short answer

1. Without line of sight, direction estimates tend to point at the doorway, edge or reflecting wall, not at the source. No paper found measures "louder ear on the source's side".
2. Level differences shrinking toward zero and turning noisy in reverberation is measured, and onset or first-arrival cues (first 5 to 10 ms) doing better is what that predicts. A long-window level cue at chance is plausibly normal. Chance at every level of occlusion, or bad results with line of sight, would point to a bug.
3. Our diffraction and transmission settings match what SoundSpaces 2.0 users run. No report found that they change direction cues out of sight, and no check of those cues against measurement: unvalidated, not shown wrong.

## A. Estimates and cues
### 1. Direction estimates without line of sight
Real recordings first. "Verified" = I read the passage this session.
- **Schulz et al. 2021, RA-L, arXiv 2007.15739** (sections; real, outdoor T-junctions, 56-mic car array, 1 s windows). Verified: "strongest direction" baseline scores 0.64 on 4 classes against 0.92 for a classifier trained on the whole direction pattern; per-class overlap (Jaccard) for left/right only 0.11/0.28 against 0.79/0.87. While hidden, the main peak is the reflection on the opposite wall; it moves to the car once visible. So side information exists, but the naive "strongest" cue can be on the WRONG side.
- **BCNav 2026, arXiv 2609.37084** (sections; same engine family as ours). Verified, simulated (8,000 pairs, 16 Replica scenes, 8-mic circle, SRP-PHAT): mean error 11.4 deg in sight, 37.3 out of sight (median 26.4); within 15 deg 77.7% against 36.6%. Detour ratio (walking distance / straight line) 1.1-1.3 stays usable, above 2.0 is effectively random. Verified, real robot: straight corridor 100% success, T-junction corner 20% (10 trials each), bearings pointing at walls and changing fast. Array phase method, not two-ear ILD.
- **An et al. 2018/ICRA 2019, arXiv 1809.07524** (sections; real 7 x 7 x 3 m room, robot array). Verified: modelling the edge as a virtual source cuts error for a hidden moving source from 1.83 to 0.95 m. This needs a map; the raw bearing leads to the edge.
- **Homin 2026, arXiv 2612.02041** (sections; 7-mic glasses, simulated floors plus three real walks). Verified: states that with the direct path blocked the earliest arrival points at an edge or surface, not the source. Array baselines used 5 ms after onset; on the real walks they averaged 4.3-7.7 m error and never got within 1 m.
- **Huang et al. 1999, Robotics and Autonomous Systems, doi 10.1016/S0921-8890(99)00002-0** (record confirmed; read only a third-party summary plus a project page, not the paper). Secondhand: onset-based robot first localizes the doorway edge, goes there, then re-localizes.
- **McKenzie et al. 2022, JASA 152:1871, doi 10.1121/10.0014178** (abstract; real rooms, blindfolded). Verified: people place the opening between two rooms within about 1 m. Supports "the opening is audible", but does not test source side.

**Which two-ear cue still gives side?** Speculative ranking (no two-ear, no-line-of-sight comparison found): first-arrival time/phase, best but often absent and points to the opening; ILD on the first few ms, same target; long-window ITD, only if coherence is high; long-window ILD, weakest. DRR and coherence say WHEN to trust a cue, not which side.

### 2. Long-window level against onset cues
- **Shinn-Cunningham, Kopco, Martin 2005, JASA 117:3100** (sections; measured KEMAR responses, classroom, sources up to 1 m). Verified: reverberation fills in the far ear and cuts ILD, by up to about 20 dB for a side source at 1 m. A strong early wall reflection gives even a frontal source a small consistent ILD, and can also break the ITD peak. This is with line of sight and very close, so our cases should be worse (inference).
- **Ihlefeld & Shinn-Cunningham 2011, JASA 130:324** (sections). Verified: as DRR falls, ILD becomes less reliable and biased to zero; mean ITD stays put but gets noisier, and may be useless at very low DRR. Direct part defined as the first 10 ms.
- **Devore et al. 2009, Neuron, PMC2693331** (sections; cat neurons plus human listening). Verified: direction coding is better in the first 50 ms than in 51-400 ms; human judgements fit a 100-200 ms integration window.
- **Rakerd & Hartmann 2010, JASA 128:3052, PMC3003727** (sections; KEMAR in rooms). Verified: ITD usefulness tracks coherence; at coherence 0.2 (mid band) listeners were only slightly above chance.
- **Rakerd & Hartmann 1985 and 1986, doi 10.1121/1.392474 and 10.1121/1.394282** (abstracts; tones, one reflector). Verified: reflections can create large misleading ILDs; onsets help even when up to 100 ms long; without them listeners are misdirected by steady-state cues.
- **Faller & Merimaa, JASA 2004 and DAGA paper** (sections; model). Verified: keep cues only at instants of high coherence; 10 ms decaying windows. **Dietz et al. 2013, PNAS, PMC3773782** (abstract): timing is read on the rising part of each modulation cycle.
- **Windows used:** about 5-10 ms for the direct part, 10 ms for cue selection, 50 ms for "early", 100-200 ms for human integration. Long averages mainly measure the room.

### 3. What this predicts for our numbers
- **ILD about 0.5:** expected for heavily occluded cases. For all occluded cases pooled it is on the pessimistic side but not abnormal, since the ILD can favour the doorway or a wall. (Speculative: inferred from the above.)
- **Timing 0.78 in one in six windows:** direction expected, exact value not checkable. If the other windows are guesses, overall side accuracy is only about 0.55 (arithmetic: 0.78/6 + 0.5 x 5/6). Windows from one episode are correlated, so put the uncertainty on episodes, not windows.
- **Simulator caveat, arXiv 2206.08312** (sections). Verified: late reverberation is an energy envelope filled with random-phase noise, with approximate diffraction added. The DRR check covers one apartment, 7 positions, 250-4000 Hz, not left/right cues. So the engine's two-ear cues out of sight are unvalidated as far as I found. BCNav also reports lower array error on real audio than on its (reduced-ray) renders.

### 4. Cheap checks (existing impulse responses where possible)
1. **Right target, right subset.** Score both cues against true source side AND the side of the first leg of the shortest path (doorway/edge); drop near-midline cases; split by line of sight and detour ratio (1.1-1.3, 1.3-2, above 2). Normal: high in sight, falling with detour, better against the doorway. Bug: flat 0.5 everywhere, or bad in sight.
2. **Early-only ILD and head flip.** ILD above about 1.5 kHz from the first 5-10 ms after first arrival against the full response. Normal: early beats full. Then rotate the head 180 deg at the same spot: the sign should flip. A sign that stays put means an ear-gain or channel bug; a sign consistently below chance in sight means swapped ears. (The checks are my proposal, not from a paper.)


## B. Diffraction and transmission
### Settings in code (verified, lines read; none of these sets maxDiffractionOrder)
- RLR header @4fd446b4 L612-624: sourceRayDepth 10, maxDiffractionOrder 10, direct/indirect/diffraction/transmission true, temporalCoherence false, indirect rays 5000, source rays 200. L151: diffraction "makes occlusion smoother".
- habitat-sim @57ee4941 docs/AUDIO.md L45-57: same numbers, but says transmission default is false (disagrees with the header).
- sound-spaces @287184fd (continuous_simulator.py L118-125, simulator.py L155-162), SAVN-CE @c6fc4303 (savnce_simulator.py L468-473), ENMuS @2cf856cd (sen/simulator.py L172-182): materials off, 500 rays, coherence on, transmission on, diffraction left at default.
- SonicSim @a96e6a55 (SonicSim_rir.py L181-187, L283-297): diffraction on, transmission on, 50,000 rays, materials on.
- NaVLA2: per the earlier survey it sets neither rays nor transmission (not re-opened).
- Ours (verified): experiments/2026-11-26-step2-audio-check, config echoed in results/batch1-v1/render/preflight.json and run_config.json: diffraction true, order 10, materials false, KEMAR SOFA.

### Reports and validation
- SoundSpaces 2.0, arXiv 2206.08312 (sections 3, 5.2 and supplement passages): diffraction is new (Schissler 2021 method), energy-based, applied probabilistically at built edges; transmission likewise by material coefficient. Real-data check: 7 positions in one apartment, omni mic, only RT60 and direct-to-reverberant ratio, after fitting materials. No binaural or direction check; occlusion of the 7 positions not stated in what I read.
- Schissler, Mückl, Calamia 2021, doi:10.1145/3450626.3459751: not opened (ACM refused the fetch). A search summary says its library was checked against BRAS measurements; unverified.
- sound-spaces#97: a user asks how far diffraction is modelled; the reply read covers reverberation only. #106: diffraction source is closed, one flag turns it on. #146: sources are omnidirectional.
- rlr-audio-propagation#10: built-in HRTF is CIPIC 048 mirrored (we load KEMAR, so not our case).
- habitat-sim#2632 (open): AudioSensor passes source coordinates [1],[2],[3]. Verified present at v0.3.3 and 57ee4941, absent at v0.2.2, v0.2.3, v0.3.0. We call RLR directly (RLRA_SetSourcePosition), so it does not apply.

### Is it normal? (physics support)
- Raghuvanshi and Snyder 2018, doi:10.1145/3197517.3201339 (PDF, abstract and intro read): initial arrival direction comes from multiply-diffracted paths, sound streams through portals, and the first arrival determines perceived direction. Their example: a listener outside a hall localises the open door. Verified as their statement; applying it to our number is inference. It does not cover level difference between ears specifically.
- Speculative: transmission adds a second path along the straight line, so with occlusion the two ears can be pulled both ways. Materials off means one default material everywhere; I did not find its transmission coefficient.

### Test that would settle it (suggestion)
- Score louder ear and arrival time against the side of the first path segment (next shortest-path corner or doorway), not the source. If agreement recovers well above half, the simulation is behaving. If not, re-render a few occluded poses with transmission off, and with diffraction off, and compare.


## Searched and limits

- Cues: 19 web queries (no line of sight, corner and doorway, robot audition, level and reverberation, precedence, coherence, coupled rooms, audio-visual navigation, SoundSpaces validation), 3 alphaXiv queries, Europe PMC, Crossref and OpenAlex records.
- Settings: GitHub issue search in sound-spaces, rlr-audio-propagation and habitat-sim; 2 alphaXiv and 5 web queries.
- ISCA Archive not searched. "Not found" is not "nobody did it".
