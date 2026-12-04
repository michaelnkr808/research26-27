# Prior work on three source-tracking difficulties as navigation tests (2026-12-04)

Direction: hear-lab. Requested by the planning lead (hear-planning) on 2026-12-04, for decision record 004, after the PI meeting of 2026-12-03. Reading only: arXiv PDFs turned into text with pdftotext and read with keyword search and section reads (one worker per paper group, plus my own reading of ADAPT, NaVLA2 and the spot checks listed at the end). Nothing downloaded except the papers. Labels: `verified` = read in the paper text; `inferred` = my reading; "not found" = searched and absent (keywords listed per paper in the working files, not in the repo). Page numbers are not available in the text, so places are given as section, table or figure numbers. Venues are given only where the paper prints them or where a later paper cites them (marked "per citation"). Several table headers came out scrambled in extraction; numbers below were checked against sentences in the text, and the exceptions are flagged.

The three tasks, as the lead wrote them: (a) the target sound goes silent for a stretch and the agent has to remember where it was; (b) a second, distractor sound is present, including one that moves or crosses the target's path; (c) several sources of the same class sound and only one is the goal.

## Short answer

- **(a) Done as audio-visual navigation with reinforcement-learning agents, two-ear audio, SoundSpaces on Matterport3D.** Semantic Audio-Visual Navigation (SAVi, arXiv 2012.11583) and its continuous-environment follow-up SAVN-CE (arXiv 2603.19660). Each episode has one silent period after the start, not repeated on and off bursts (inferred from the episode definition; see section 1).
- **(b) Done, with reinforcement-learning agents, two-ear audio.** Moving target and random distractors: Catch Me If You Hear Me (2111.14843). One learned, moving, invisible attacker: Sound Adversarial AVN (2202.10910, ICLR 2022). One static distractor: SAVi, AV-WaN, CAVEN, SAVN-CE. In an audio vision-language-action model: ADAPT (2610.15956), localized machinery sounds, most attached to moving vehicles, plus diffuse noise, in Unity industrial scenes with first-order ambisonics. A distractor that crosses the target's path: not found.
- **(c) Not found in what I read.** BioAVNav (2612.01439) has several simultaneous sounds with one target category, but its "same-class" distractors are visual objects; the text does not say the audio distractors share the target's class. Catch Me, SAVi, CAVEN, SAVN-CE and AV-WaN pick a distractor sound different from the target's; SAAVN's attacker draws from the same set as the target (Def 3 (4)), so it can coincide by chance, but no experiment isolates that; BioAVNav does not say.
- **World action models, video-generation navigation models, audio vision-language-action models on any of the three:** only ADAPT, and only on (b). No world model was tested on (a), (b) or (c).
- **Audio encoders:** every reinforcement-learning agent read learns a small convolutional network on a two-ear spectrogram from scratch. Pretrained audio encoders appear only in the vision-language-action and language-model agents (NaVLA2, ADAPT, RAO-Nav).

## 1. Situation (a): the goal sound stops, short or sporadic

### SAVi, "Semantic Audio-Visual Navigation", arXiv 2012.11583v2 (Chen, Al-Halah, Grauman)
- Venue: not printed; CVPR 2021 per citation by RAO-Nav and LH-AVLN.
- Simulator and scenes: SoundSpaces on Matterport3D, 85 scenes, 0.5M / 500 / 1000 episodes train / val / test, test scenes unseen (Sec 4.4, Sec 5). 21 object categories; sounds from freesound.org, clips averaging 81 s (Sec 3).
- Audio: two-ear (Sec 3: "two-channel audio waveforms"); "a binaural audio clip of 1s, represented as two 65 x 26 spectrograms" (Sec 4.4). Sample rate and head-related transfer function: not stated (searched kHz, Hz, HRTF).
- Agent: deep reinforcement-learning policy (DD-PPO) with a transformer over a persistent memory of past observations (memory size 150), plus a goal descriptor (location and category) carried forward: "When sound stops (i.e., the sound intensity becomes zero), the agent maintains its latest estimate Dt by simply transforming the previous descriptor based on the pose change" (Sec 4.2).
- What is silent: the sound plays for an "acoustic phase" whose length is "randomly sampled from a Gaussian of mean 15s and deviation 9s, clipped for a minimum 5s and maximum 500s" (Sec 3). One window per episode starting at step 0 (inferred from "acoustic phase").
- Measured: success, SPL (success weighted by path length), SNA, distance to goal, and success-when-silent (SWS, "the fraction of successful episodes when the agent reaches the goal after the end of the acoustic event", Sec 5).
- Headline: Table 1, unheard sounds: SAVi success 24.8, SWS 14.7; best baseline SWS 8.5. Text: "our model improves the success-when-silent (SWS) metric by a large margin".
- Audio encoder: a CNN trained from scratch (Sec 4.1, Sec 4.4); the category classifier is trained on 3.5M spectrogram-category pairs and frozen.

### SAVN-CE, "Semantic Audio-Visual Navigation in Continuous Environments", arXiv 2603.19660 (Zeng et al.)
- Venue: not printed; CVPR 2026 per citation by LH-AVLN. Not on the lead's list.
- Simulator: SoundSpaces 2.0 on Habitat, Matterport3D; 16 kHz, 0.25 s per step (Sec 2); SAVi's episode set; free movement (0.25 m forward, 15 degree turns).
- Audio: two-ear waveforms convolved with the room response at every step, accumulated; four feature channels (mean magnitude, sine and cosine of the inter-channel phase difference, inter-channel level difference) (Sec 4.1). Head-related transfer function: not stated.
- Agent: reinforcement learning (DD-PPO then PPO) with a memory-augmented goal network, MAGNet: a scene memory (150) and an episodic goal memory (128) (Sec 4.2). Trained about 14 days on 4 GPUs (Sec 5.1).
- What is silent: "the goal neither emits sound at the beginning nor persists until the end of an episode" (Sec 1); onset uniform in [0, 5] s, duration Gaussian mean 15 s, sd 9 s (Sec 2). Despite the word "intermittently" in the abstract, the dataset has one window per episode (inferred from the episode definition); the Sec 1 motivation also mentions goals that go "silent due to large temporal gaps (e.g., intermittent creaking" sounds, so gaps inside a sound's own audio are possible.
- Headline (Table 1, clean): MAGNet success 37.7, SWS 10.6; SAVi 25.6; Oracle1 (goal known only while sounding) 41.4; Oracle2 (goal location kept to the end) 75.0. Text: "the limited duration of the goal sound significantly constrains navigation performance".
- Audio encoder: three convolutional layers and a fully connected layer, trained from scratch (Sec 4.1).

### AVLEN, arXiv 2210.07940 (Paul, Roy-Chowdhury, Cherian; NeurIPS 2022, printed in the footer) and CAVEN, arXiv 2306.04047 (Liu, Paul, Chatterjee, Cherian)
- Both reuse SAVi's dataset and the same sound-duration rule (AVLEN Sec 5; CAVEN App A1). Two-ear audio; agents are hierarchical reinforcement-learning policies that can ask an oracle for a language hint. AVLEN's addition over SAVi is the "when to ask" policy; the memory for silence is SAVi's. AVLEN also has an appendix on robustness to silence duration (not read in detail). Table 1: AVLEN success 36.1 against SAVi 33.9 on heard sounds, 26.2 against 24.8 on unheard; with ground-truth action hints 48.2 and 36.7. CAVEN Table 1: 48.4 heard and 42.0 unheard with language feedback. CAVEN's Table 2 figure of 21.3 is with an oracle giving language feedback; the other rows in that comparison have none. CAVEN says its audio encoder only as "a binaural audio encoder"; architecture not described in the text read.

### Others read for (a)
- LH-AVLN (2607.03920, no venue): unfinished goals take turns sounding, so a goal's sound is usually off; this is intermittence by design but not the SAVi definition; full-mission success is at most about 2 to 3 percent for every method (Table 2), so it gives little signal. Agents: a training-free map-and-planner pipeline (PAG-Nav) with an acoustic memory, and baselines. The text names AVLEN as a baseline but Table 2 has no AVLEN row.
- RAO-Nav (2609.32224, no venue): a frozen omni language model scores sound categories; direction comes from a separate localizer plug-in that follows SAVi's design. On silence: "When no new audio is observed, we retain the previous estimate instead of forcing a new prediction" (Sec 3.3). No analysis by silence length.
- SoundSpaces (1912.11474, ECCV 2020 per citation): the sound plays all episode, moving targets are listed as future work.
- Fully continuous sounds in: Catch Me If You Hear Me ("emitted throughout the whole episode", Sec V-B), SAAVN (target continuous).
- ADAPT lists "intermittent targets" as something real environments contain and leaves it to future work (Limitations).

## 2. Situation (b): distractor, moving target or moving distractor

### Catch Me If You Hear Me, arXiv 2111.14843v4 (Younes, Honerkamp, Welschehold, Valada; IEEE Robotics and Automation Letters, printed)
- Simulator: Habitat and SoundSpaces, Replica and Matterport3D; Replica 9/4/5 scenes, Matterport3D 59/10/12; the 102 sounds split 73/11/18 (Sec V-A).
- Audio: two-ear, 16 kHz (Matterport3D) and 44.1 kHz (Replica), STFT window 512 hop 160, spectrogram (65, 26, 2) on Matterport3D (Sec III). Head-related transfer function: not stated.
- Agent: reinforcement learning (PPO), waypoint planner on a depth-built map, recurrent memory, new "Spatial Audio Encoder" learned from scratch (Sec IV-D).
- What is tested: the target moves: it "follows the shortest path towards the goal and with a probability of 30% moves to the next node" (Sec IV-A). Distractors (Sec IV-C, Algorithm 1): "For each step, we randomize the distractor location and whether the distractor is audible. The distractor sound is drawn uniformly random from all training sounds, excluding the current target sound." A second sound is overlaid at the target position (a different clip). So the distractor teleports; it does not travel along paths (inferred from Algorithm 1). Moving target and distractors are tested together (Table V).
- Headline: clean-trained model on complex audio: "the performance of the model trained on clean audio scenarios drops significantly across all settings and metrics, often more than 50%" (Supp S.2). Table V (dynamic, complex test, unheard success): Ours+complex 58.9 Replica, 84.1 Matterport3D; AV-WaN+complex 51.5 and 70.3.
- Note: the distractor never has the target's own sound, so same-class confusion is excluded by design. (The "whole episode" quote is from Sec V-A or V-B; the location in the text is two-column interleaved, so I do not pin it.)
- The master thesis arXiv 2201.04279 (Younes) has the same pipeline and adds ablations; nothing for (a) to (c). Read in part (abstract, Sec 5.3, Sec 6.8, contents).
- FSAAVN (2210.01353, no venue printed): moving target with the same 30 percent rule; no distractor experiments.
- 2610.14077 (Li and Yu, October 2026): reuses Catch Me's setup; its Catch Me baseline numbers are identical to Catch Me's own tables, so copied, not rerun (verified by comparing numbers).

### Sound Adversarial Audio-Visual Navigation, arXiv 2202.10910 (Yu, Huang, Sun, Chen, Wang, Liu; ICLR 2022, printed)
- Simulator: SoundSpaces on Replica (main tables) and Matterport3D (appendix). Two-ear audio, 44.1 kHz and 16 kHz.
- Agent: reinforcement learning (PPO) on AV-Nav, convolutional encoders trained from scratch, GRU memory (Sec 3.2, App D). The attacker is a second learned policy with its own recurrent network, trained together with the agent.
- What is tested: Definition 3, App A (the attacker's category comes from the same set as the target's, "Only the set to which the non-target sound category belongs is the same as the set to which the target sound source category belongs", so a same-category attacker is possible; no experiment isolates it): one non-target source whose position, volume and category are chosen at each step; "The position of the target sound source is fixed in an episode" (Def. 2). The attacker draws from 101 sounds and "has no physical entity. It is like an invisible ghost." Crossing the target's path: not analysed (searched cross, crossing). Conclusion: "we only assume one sound attacker and have not studied the scenario with two and more attackers" (Sec 5).
- Headline: Table 1 clean Replica: AV-Nav SPL 0.721; Table 2 full attacker: AV-Nav 0.389, SAAVN-trained 0.552. "the agent trained in a clean environment becomes disabled in an acoustically complex environment" (Sec 1).

### Static distractor
- SAVi Table 2 (unheard target plus unheard distractor): SAVi success 11.8 against 24.8 without distractor; best baseline 4.2. The agent is given the target category as a one-hot input "for this setting to be well-defined". Supplement 7.5: a distractor "similar (e.g., Cabinet and Creak) or much louder (e.g., Horn)" is harder.
- SAVN-CE Table 1, distracted: MAGNet success 19.3, SAVi 18.5; new metric DSR (episodes ending at the distractor).
- AV-WaN, arXiv 2008.09622 (ICLR 2021, printed), Sec 4: one unheard distractor at a random location; with distractors the best baseline gets 71.7 and 53.3 SPL on Replica and Matterport3D against AV-WaN's 83.1 and 70.9. The text and Table 1 disagree on one Replica unheard number (not resolved).
- CAVEN Table 2 (distractor, unheard): CAVEN 21.3 success, AVLEN 14.0, SAVi 11.8, AV-WaN 3.0.

### In an audio vision-language-action model: ADAPT, arXiv 2610.15956 (Huang et al., no venue printed)
- Simulator: DarkNav-Bench, built on IndustryNav (Unity industrial scenes, dynamic workers and equipment); Steam Audio spatialisation; 24 scenes, 10 seen and 14 unseen (Sec 3). Audio: four-channel first-order ambisonics plus an egocentric depth map; no colour image given to the agent.
- Agent: a Qwen2.5-Omni-7B multimodal backbone (Sec 5, text near Table 1) with a spatial audio adapter from SPUR added to the audio encoder (Sec 4), trained in three stages (spatial adaptation, supervised fine-tuning, PPO with a shared backbone).
- Distractor motion and level (App B, Localized Noise Construction): 190 localized sources across the 24 scenes, 4 to 18 per scene; "117 are attached to objects that move during an episode" (AGVs, forklifts, reach trucks), the other 73 static; poses updated every step; one mono loop per equipment category. The appendix table of source levels gives the target well above the equipment (about 95 dB against 62 to 72 dB, as read by the reviewer; I did not re-read that table), a chirp against steady hums, and says one equipment type (the AGV) has energy overlapping the target's band. Whether a moving source crosses the target's path: not analysed.
- Setting: Clean (target chirp only), Prop (adds reflection, occlusion, transmission), DN (diffuse machine-noise background from the MIMII recordings, set by signal-to-noise ratio), LN (adds "localized, object-associated sound sources ... spatially structured distractors that may overlap with or compete against the target signal", including "sounds generated by moving robots or equipment", Sec 3). Target: a stationary emitter playing a chirp; "Each item sound has a specific source location".
- Headline: Table 2, unseen scenes, success: Clean 90.60, Prop 81.60, DN 62.00, LN 60.00. The abstract: "retains 60.0% success under the most challenging Localized Noise setting".
- What is not covered, in its own words (Limitations): "real industrial environments may contain intermittent targets, previously unseen signals, and distractors with stronger spectral or temporal similarity to the navigation beacon. Future extensions can diversify target waveforms, number of targets, source levels, temporal patterns, and distractor characteristics". The distractors are different sounds from the beacon.

## 3. Situation (c): several same-class sources, one is the goal

Not found as a clean test. Closest:
- BioAVNav, arXiv 2612.01439v1 (Liu et al., 1 December 2026, no venue printed): Matterport3D, Habitat and SoundSpaces (version 1 by citation, inferred); two-ear audio; audio clips from BeDAViN (Shi et al., AAAI 2025). "In each episode, multiple sound events are simultaneously active, with one sound category specified as the navigation target and the remaining sound sources serving as task-irrelevant distractors." Test set: "approximately 5.8 same-class visual distractors and 2.9 audio distractors per episode on average", where "Visual same-class distractors refer to non-target objects sharing the target category" (Experiments, Scenario Configurations). Whether an audio distractor shares the target's class is not stated. Agent: DD-PPO reinforcement learning, a congruency gate over audio-visual pairs plus a multi-scale spatial memory; audio network (convolutions, bidirectional recurrent layer, attention) trained from scratch (Method). Table 1: BioAVNav success 50.4, best baseline ENMuS3 43.2, AV-Nav 26.1, SAVi 18.9; four-room subset 41.5 against 31.6. No silent-target or moving-source case.
- Multi-goal AV navigation with a sound direction map, arXiv 2308.00219 (Kondoh and Kanezaki, no venue printed): SoundSpaces 2.0 on Replica, two-ear audio at 44.1 kHz, reinforcement learning. Several sources sound at once but all are goals. Success of plain AV-Nav falls from 0.503 (one goal) to 0.179 (two) and 0.107 (three) (Table I). A "same sounds against different sounds" test (Table IV, two goals): 0.193 same, 0.181 different. Table V: two goals that are the same telephone clip, overlapping or alternating in time: success 0.792 when overlapping against 0.735 when not; the text says it is harder "when the same sound is played alternately" because "it may be judged that one sound is coming and going". This touches (a) and (c) (same-class sound, heard from places in turn) but all sources are goals, so "only one is the goal" is still not found.
- Shi et al., "Towards audio-visual navigation in noisy environments: a large-scale benchmark dataset and an architecture considering multiple sound-sources" (AAAI 2025; cited in BioAVNav, SAVN-CE and 2610.14077): the benchmark (BeDAViN) and agent (ENMuS3) most likely to bear on (c). **Not read; I could not find it on arXiv. Flag for the owner to read.**
- Statements by other authors about this literature, not checked by me: FSAAVN says earlier methods "can only deal with single sound target that stays at the same position".
- SoundSpaces 2.0 "distractor settings": not found as such in the papers I read; the papers that use SoundSpaces 2.0 (SAVN-CE, 2308.00219, Audio-Visual World Models, LH-AVLN) use their own distractor definitions or none.

## 4. World action models, video-generation navigation models, audio vision-language-action models

Builds on the notes of 2026-11-16, 2026-11-18 and 2026-11-19 (Part C); nothing there contradicted.
- Audio-Visual World Models (2512.00883): an action-conditioned audio-visual diffusion transformer, initialised from a pretrained navigation world model, used for lookahead on top of an AV-Nav policy. One stationary looping ringtone per scene; trajectories keep a distance to avoid silence ("maintain a reasonable distance from the source to prevent silent recordings"); moving sources and richer events are future work. Its supplement "mixed-source" test draws one source category per scene; not several simultaneous sources. Covers none of (a) to (c).
- BinauralVAE (arXiv 2609.06837): spatial audio reconstruction for world models; no navigation test; no distractor or silence setting found.
- NaVLA2 (AAAI-26, PDF text): a vision-language-audio-action model with a CLAP branch on a mono downmix and a Spatial-AST branch on two-ear audio (Table 2 ablation: spatial only success 0.258, semantic only 0.219). Keyword search of the PDF text (distract, silen, intermittent, multiple sound, moving, noise, interfer, memory) found no distractor or stopping-sound setting; its memory is past video frames, not audio (11-19 note). It chains up to five audio-referenced landmarks per episode (reviewer's reading); whether earlier ones keep sounding is not stated.
- ADAPT: section 2 above; (b) only.
- LH-AVLN and RAO-Nav: section 1; training-free or zero-shot agents, not VLAs.

## 5. Open: not found in what I read

- (c) with audio of the same class as the target, as a navigation test: not found, searched in the papers above by keyword (same class, multiple sound, several sound, multi-source) and in arXiv title and abstract searches for audio-visual navigation with distractor, multi-source, intermittent, sound stops, omni, world model. Shi et al. (AAAI 2025) not read.
- A source that stops and starts several times (repeated bursts) as a test of memory: not found as a defined task; SAVi and SAVN-CE have one window per episode, and 2308.00219 Table V has the same clip alternating between goals.
- A distractor whose path crosses the target's: not found; Catch Me's distractor teleports, SAAVN's attacker moves step by step but crossing was not analysed.
- Any world action model or video-generation navigation model tested on (a), (b) or (c): not found; Audio-Visual World Models and BinauralVAE do not.
- Any audio vision-language-action model tested on (a) or (c): not found.
- Head-related transfer function: not stated in any paper read.

## 6. Audio encoders: pretrained or from scratch

- From scratch (small convolutional network on a two-ear log spectrogram): SAVi, SAVN-CE, AVLEN (inferred from SAVi), Catch Me, SAAVN, AV-WaN, FSAAVN, BioAVNav, 2308.00219, 2610.14077, and the other Xinjiang papers read (2509.21377, 2609.17421, 2609.17420). CAVEN: not described. Mao et al. (arXiv 2206.00393, a short paper, no venue printed) show such an encoder overfits its training sounds, and a contrastive loss gives about 13 points of SPL (abstract); it does not test a pretrained encoder.
- Pretrained: NaVLA2 (CLAP and Spatial-AST); ADAPT (Qwen2.5-Omni-7B audio encoder with a SPUR spatial adapter, 4-channel ambisonics input); RAO-Nav (the omni model hears the audio for category scores; the localizer is a separate trained plug-in whose training is not clear from the text).
- Audio-Visual World Models: a SoundStream codec trained on its own data (AVW-4k), so a generic neural codec, not a semantic or spatial pretrained encoder.
- Relevance to our scored run (preliminary, inference): the navigation papers that test distractors mostly use small encoders trained on their own scenes, so they say little about whether an off-the-shelf audio-language model survives two sources; ADAPT is the one case where a pretrained omni model plus a spatial adapter was trained and tested under added sources (60 percent success with localized distractors).

## What I did not check

- Shi et al. (AAAI 2025, BeDAViN and ENMuS3); the code repositories of every paper; supplementary files other than what the arXiv PDFs contain.
- The thesis arXiv 2201.04279 beyond its abstract, Sec 5.3, Sec 6.8 and contents.
- Venues: only where printed or cited, as marked.
- ADAPT's training details beyond Secs 3 and 4 and Table 2; RAO-Nav's localizer training.
- Table columns that came out scrambled were realigned by row order and checked against the text; SAVN-CE Table 1 and LH-AVLN Table 2 are the least certain, 2609.17421's Matterport3D rows were not copied.
- This note was not yet reviewed by a separate reviewer when written; the PR comment says what the reviewer checked.
