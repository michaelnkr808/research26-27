# What audio the agent gets at each step in published audio-visual navigation work (2026-12-05)

Direction: hear-lab. Requested by the planning lead (hear-planning) on 2026-12-05 for part 2 of decision 004 (audio into WNM-3D), as input to the experiment specialist's plan for what the model is given per navigation step. No recommendation is made here.

Method: the papers' arXiv PDFs (NaVLA2 from the authors' PDF, Hear You Are from the CVPR open-access PDF) were turned into text with pdftotext and searched by keyword and read by section. Three sonnet workers did the first extraction (one per paper group); I then re-opened the passages behind every number and quote marked "checked" below. Labels: `verified` = I re-read the quoted passage in the paper text; `worker` = extracted by a worker from the paper text, not re-read by me; `inferred` = my reading, the paper does not say it; "not found (searched: ...)" = absent from the text I had. Places are given as section, table or figure; page numbers are not available in the text. Several two-column tables came out scrambled and are flagged. Versions read: ADAPT v1, SAVN-CE v1, BioAVNav v1, RAO-Nav v1, HLR-LLM v1, Audio-Visual World Models v4 (4 August 2026), Catch Me v4, LH-AVLN v2; the other arXiv papers were the current versions on 2026-12-05 (version number not recorded); NaVLA2 and Hear You Are were read from the authors' and the CVPR open-access PDFs, which print no arXiv version, and their venue and author lists were not checked here.

## Short answer

- **Window and refresh.** The SoundSpaces-style agents with a stated window (SoundSpaces' AV-Nav, SAVi, AV-WaN, SAAVN) take a fresh 1 s binaural clip at every step, as a log-magnitude spectrogram of 65 x 26 (Matterport3D) or 65 x 65 (Replica) with the two ears stacked. AVLEN and Catch Me use the same spectrogram sizes (Catch Me's Replica one is 65 x 69) but do not state the clip duration; CAVEN states neither. The clip is the first second of the sound as rendered at the agent's current pose (`verified`, SoundSpaces Sec. 5 "Sensory inputs"; SAVi Sec. 4.4). Newer or different setups: 0.25 s per step in SAVN-CE, 0.15 s in the audio-visual world model, 0.512 s in ADAPT.
- **Ears.** Two ears everywhere except ADAPT (four-channel first-order ambisonics) and NaVLA2 (two ears plus a mono downmix of the same signal for a second branch). No navigation paper names the head-related transfer function it used. Hear You Are (question answering) says only "the default Head Related Transfer Function (HRTF) provided by SoundSpaces2.0", without naming it; HLR-LLM does not name one for its synthetic set (its real STARSS23 data uses the "CIPIC subject-048 HRTF convention", App. A.3).
- **Encoder.** Small convolutional networks trained from scratch on the spectrogram in every reinforcement-learning agent. A pretrained audio encoder appears in NaVLA2 (CLAP and Spatial-AST), ADAPT (the Qwen2.5-Omni audio tower plus a spatial adapter, frozen while the adapter is trained), RAO-Nav (a frozen Qwen2.5-Omni or Baichuan-Omni model scores sound categories; its direction comes from a separate SAVi-style localizer), and the two PI-linked question-answering papers (frozen Spatial-AST; HLR-LLM also uses Qwen2.5-Omni's mono audio encoder).
- **Joining audio to vision.** Concatenation of per-modality vectors into a recurrent or transformer policy in all the reinforcement-learning agents; audio tokens placed in one prompt with the image or depth in the language-model agents; shared token sequence in the world model.
- **Audio memory.** Mostly through the policy's hidden state or a memory of past encoded observations (SAVi and followers keep 150). RAO-Nav's language model is given the accumulated audio of steps 1 to i and the action history (Sec. 3.2, `verified`). ADAPT keeps no past audio in the setting read (`verified`, App. E.4, the zero-shot setting; its Sec. 4.4 keeps the last 8 actions as text). NaVLA2's training sample holds past video frames and the current audio only (`verified`, stage-3 sample format).
- **Targets out of sight, reported separately: not found** in any of the navigation papers. The closest items are listed in section 3.

## 1. Per paper

### SoundSpaces, arXiv 1912.11474 (Chen et al.), the AV-Nav agent
- Window: "By using the first 1000 milliseconds of audio as input", STFT window 512 and hop 160 samples, 16 000 Hz (Matterport) or 44 100 Hz (Replica); both axes downsampled by 4 and log taken, giving 65 x 65 x 2 or 65 x 26 x 2 (Sec. 5, "Sensory inputs", `verified`).
- Ears: binaural, converted from second-order ambisonics (Sec. 3; Supp 8.1, 8.2; `worker`). HRTF: not found (searched: HRTF).
- Encoder: small convolutional network from scratch ("conv 8 x 8, conv 4 x 4, conv 3 x 3 and a linear layer", Sec. 5, `worker`), trained with PPO.
- Refresh and memory: an input at every step (`inferred` from the policy's form pi(a_t | o_t, h_{t-1})); past audio only through the recurrent state. Step size 0.5 m (Replica), 1 m (Matterport) (`worker`).
- Fusion: audio and visual vectors "concatenated to the relative displacement vector and transformed by a gated recurrent unit" (Sec. 5, `worker`).

### SAVi, arXiv 2012.11583 (Chen, Al-Halah, Grauman)
- Window: "At each time step, the agent receives a binaural audio clip of 1s, represented as two 65 x 26 spectrograms" (Sec. 4.4, `verified`). The sound lasts about 15 s per episode (Sec. 3).
- Encoder: simplified ResNet-18, trained from scratch; the category classifier is pre-trained on 3.5M spectrogram-category pairs and frozen (Sec. 4.4, `verified`).
- Refresh and memory: every step; a memory of the last 150 encoded observations "matching the frequency of policy updates" (Sec. 4.4, `verified`); a goal descriptor carried forward while silent (Sec. 4.1).
- Fusion: per-step vector [image, binaural, pose, previous action] stored in the memory and passed through a transformer encoder; a decoder attends to it conditioned on the goal descriptor (Sec. 4.1, 4.3, `worker`).

### AV-WaN, arXiv 2008.09622 (Chen et al., ICLR 2021)
- Window: one-second clip, same STFT recipe as SoundSpaces (Supp 6.4 "Spectrogram Details", `verified`). Binaural (Sec. 3.2).
- Encoder: 3-layer convolutional network to a 512-d embedding, from scratch (Supp 6.5, `worker`); the policy's GRU is bidirectional with 512 hidden units.
- Refresh: sound received at each time step, but the policy acts only at waypoint steps and a planner takes several low-level steps in between (`worker`, inferred from Sec. 3). Memory: an acoustic memory map (moving average of direct-sound intensity at visited places) plus a GRU.
- Fusion: "We concatenate the three vectors g_t, b_t and a_t" (occupancy map, spectrogram, acoustic memory) into a GRU (Sec. 3.3, `worker`).

### AVLEN, arXiv 2210.07940 and CAVEN, arXiv 2306.04047
- AVLEN: "binaural audio clip as 65 x 26 spectrograms" (Sec. 4 implementation details, App. B); duration not stated, the shape matches SAVi's 1 s (`inferred`). Memory 150 for the goal and question policies, 3 for the language policy (`worker`). Fusion: concatenated observation tuple into a transformer, goal descriptor at the decoder, language hints added through CLIP embeddings (Sec. 3, `worker`). Encoder: not stated, follows SAVi (`inferred`).
- CAVEN: window, spectrogram size and encoder: not found (searched: spectro, 65, 26, audio clip, kHz, STFT, hop, waveform); it defers to SAVi.

### Catch Me If You Hear Me, arXiv 2111.14843 (Younes et al.)
- STFT window 512, hop 160; 16 000 Hz (Matterport3D), 44 100 Hz (Replica); spectrogram (65, 26, 2) or (65, 69, 2) (Sec. III, `worker`). Clip duration per step: not found (searched: second, per step, duration).
- Fresh audio at each observation; the policy emits waypoints that skip several observations (`worker`). Encoder: small convolutional networks from scratch plus a new "Spatial Audio Encoder" (Table I; Sec. IV-D).
- Fusion: early fusion; the depth-built geometric map is channel-concatenated with the encoded audio features and convolved, then a GRU (Sec. IV-D, Fig. 2, `worker`).

### SAAVN, arXiv 2202.10910 (Yu et al., ICLR 2022)
- One-second clip, 65 x 65 x 2 or 65 x 26 x 2, same STFT recipe (Appendix, `worker`); binaural via binaural room impulse responses; encoder from scratch.
- Fusion: concatenation e = [f_I(I_t), f_B(B_t)] into a GRU (Sec. 3.3); Appendix K.6 Table 17 (Replica, the full-attacker setting) compares fusion types: concatenation SPL 0.552, SR 0.716; element-wise multiplication SPL 0.592, SR 0.768, higher than concatenation (`verified` by the reviewer).

### SAVN-CE, arXiv 2603.19660 (Zeng et al.)
- "16 kHz audio sampling rate with a 0.25 s simulation step, corresponding to 4,000 audio samples per step"; the residual reverberation of earlier steps is accumulated so the audio is continuous across steps (task and dataset section, `verified` for the 0.25 s and the accumulation).
- Four feature channels: mean magnitude spectrogram, sine and cosine of the inter-channel phase difference, inter-channel level difference; 512-point FFT, hop 160 (Sec. 4.1, `worker`). Encoder: three convolutional layers and a fully connected layer from scratch.
- Memory: scene memory of 150 encoded observations and a goal memory of 128 steps (the sizes are in the experiments section, implementation details; "from scratch" for the audio encoder is my reading of the text, not a sentence I found). Fusion: concatenated observation embedding (visual, action, pose, audio, goal) into a transformer encoder-decoder (Sec. 4.1, 4.3, `worker`).

### BioAVNav, arXiv 2612.01439 (Liu et al.)
- Window, rate and spectrogram: not found (searched: sample rate, kHz, STFT, spectrogram, window, hop, second, clip, waveform). Binaural. Audio network of convolutions, a bidirectional LSTM and attention (Eq. 4), trained status not stated. Fusion: concatenated observation o_t = [z_V; z_A; g_cons; position; previous action] (Eq. 18), a congruency gate, and cross-attention retrieval from a multi-scale spatial memory (`worker`).

### LH-AVLN, arXiv 2607.03920 and RAO-Nav, arXiv 2609.32224
- LH-AVLN: binaural, rendered "according to the relative pose between the agent and the currently active source" (Sec. 3.2); window and rate: not found. PAG-Nav is training-free; it writes estimated audio direction and intensity into a map memory and adds an audio term to a frontier score (Sec. 4.1, 4.2); the estimator is not specified in the text read. The baseline MAV-Nav uses a convolutional network on a "spatial audio feature map".
- RAO-Nav: a frozen omni language model (Qwen2.5-Omni-7B or Baichuan-Omni-7B) scores sound categories from "the accumulated audio observations and action history" (Sec. 3.2, `verified`); a separate "Localization Expert following [SAVi]" gets 65 x 26 two-channel spectrograms; audio is refreshed after each executed action or "None if no new audio is observed", and then the previous estimate is kept with temporal smoothing (Sec. 3, Fig. 2 caption, `worker`/reviewer-checked). Fusion: the language model reasons over candidate waypoints from the localizer, a semantic map and historical RGB, and a compiler executes the choice (`worker`; whether that counts as late fusion is my reading). The window the language model receives: not found.

### NaVLA2, AAAI-26 (Fan et al.), the audio vision-language-action model
- "Both audio and visual observations are updated at each time step" (Sec. 3.4, `verified` for the sentence). Binaural audio from two microphones at the agent's height, SoundSpaces 2.0 room responses convolved with Freesound clips (Sec. 3.4, `worker`). Window length, sample rate: not found (searched: second, duration, clip, kHz, spectrogram, mel, hop, window; the PDF text has no appendix).
- Encoder: CLAP (semantic, fed a mono downmix) and Spatial-AST (spatial, fed the binaural signal), each followed by a two-layer MLP adapter; whether the two audio encoders are frozen is not stated (Sec. 4.1, 4.2, `worker`).
- Fusion: "The resulting semantic and spatial embeddings are then concatenated to form the final audio representation" (Sec. 4.1, `verified`); the audio then enters the Vicuna-7B language model in an interleaved per-step prompt with the instruction, the current RGB image and a video of K past RGB frames (Fig. 3, Sec. 4; the template box is scrambled in the text, `worker`). Past audio is not in the prompt (`verified`: the stage-3 sample format is I, O^v_{0:t-1}, O^v_t, O^a_t, A, so audio appears for the current step only).
- Table 2 (audio ablation; row labels read from the order of the check marks, `worker`): neither branch SR 0.206, SPL 0.162; semantic only 0.219, 0.168; spatial only 0.258, 0.201; both 0.272, 0.196. The spatial-only row agrees with 0.258 in the 2026-12-04 note (`verified`).

### ADAPT, arXiv 2610.15956 (Huang et al.), the audio navigation model closest to a language-model backbone
- "We use 24 frames per observation, resulting in T_a = 24 x 1024 = 24576 samples, corresponding to a 0.512 s observation window", sampled at 48 kHz, "the agent remains stationary while a fixed temporal window of consecutive audio frames is recorded" at each decision step (App. B, `verified` for 0.512 s; the remaining wording `worker`).
- Four-channel first-order ambisonics (Sec. 3, App. A); the target is a looped chirp, 500 to 900 Hz over 50 ms (App. B, `worker`).
- Encoder: Qwen2.5-Omni-7B audio tower plus a spatial audio adapter from SPUR (Sec. 4.1). In stage 1 the audio encoder, vision encoder, projectors and language model are frozen and only the adapter and a direction head are trained; in stage 2 the adapter keeps training, with LoRA (rank 8) on the decoder; in stage 3 (PPO) the adapter is frozen (App. E.1, E.2, E.3; the stage 3 point from the reviewer, `worker`).
- Refresh and memory: one window per decision step; the last 8 actions go in the text prompt (Sec. 4.4); "No previous audio or depth observations are retained" (App. E.4, `verified`).
- Fusion: FOA audio, a depth image and text in one prompt to the language model; the action is read from the final prompt token (App. C.1); the order of audio and depth tokens is not stated (`worker`). The agent has no colour image (`worker`, quote "the agent has no access to RGB observations").

### Audio-Visual World Models, arXiv 2512.00883 v4 (a world model, not an agent)
- "a 0.15-second binaural audio segment sampled at 16 kHz", time-aligned with each 128 x 128 frame; one step is a 0.15 m move or a 10 degree turn; context of 4 frames (main-text dataset section for the 0.15 s, `verified`; the supplement for the encoder). Audio encoder: "we trained a SoundStream ... on AVW-4k", with one block removed for short clips (supplement, `verified` for the sentence); the main text calls the two encoders "pre-trained and frozen" (Sec. "Model Architecture", `verified` that the sentence exists). So it is a codec trained on the paper's own data, not a general pretrained encoder (`inferred`).
- Fusion: per-modality adaptors, then visual and audio tokens concatenated into one sequence with shared attention and separate per-modality feed-forward experts; actions enter through adaptive layer normalisation (`worker`).
- Planning use: the navigation policy is the continuous AV-Nav agent of Chen et al. 2022; the world model scores candidate actions by a k-step rollout (Table 4, `verified`). Table 4: baseline AV-Nav SPL 45.08; with the world model at B = 3, k = 4: 45.70, at k = 5: 47.38; "Oracle WM" 51.02 and 51.98 (the table came out interleaved; read as pairs).

### The two PI-linked papers (question answering, not navigation; one static clip per question)
- Hear You Are, CVPR 2026 (Ryu, Chung, Harwath): "a 10-second audio binaural waveform sampled at 32 kHz" (Sec. 5.1); a 360 degree panorama; frozen Spatial-AST ("kept frozen throughout the entire training process"), Q-Former with 64 audio query tokens, Qwen2-7B-Instruct with LoRA rank 16; audio and image tokens go to the language model with the question text, order not stated in the text. No refresh, no memory. HRTF: "the default Head Related Transfer Function (HRTF) provided by SoundSpaces2.0" (Sec. 3, `worker`).
- HLR-LLM, arXiv 2610.21588 (Kim Sung-Bin et al.): two-channel waveform at 32 kHz, window 1024, hop 320, 128 mel bins (Sec. 4.3); clip length of the synthetic set not found (searched: second, duration, clip length, trim, crop), real STARSS23 data cut into 10 s clips (App. A.3); frozen Spatial-AST plus a spatial audio resampler and a trained MLP projector, Qwen2.5-Omni's mono audio encoder on the channel average, language model with LoRA rank 16; input X = [question, vision, audio, spatial audio] (Sec. 4.1, `worker`).

## 2. What the table of choices looks like (summary, `inferred` from section 1)

| Setting | Window per step | Ears | Audio encoder | Joined to vision by |
|---|---|---|---|---|
| SoundSpaces, SAVi, AV-WaN, SAAVN, Catch Me | 1 s | two | small CNN, scratch | concatenation, then GRU or transformer |
| SAVN-CE | 0.25 s (reverb carried over) | two | small CNN, scratch | concatenation into transformer |
| NaVLA2 | not found | two plus mono downmix | CLAP, Spatial-AST (freeze not stated) | audio tokens in one LLM prompt with current image and past frames |
| ADAPT | 0.512 s | four-channel ambisonics | Qwen2.5-Omni audio tower plus adapter | one LLM prompt with depth |
| Audio-visual world model | 0.15 s | two | SoundStream trained on its data | one token sequence |

## 3. Targets out of sight or behind obstacles, reported separately

Not found as a labelled split in any navigation paper read. What exists:
- SoundSpaces Fig. 4 caption (qualitative, no numbers): the PointGoal agent is "unable to figure out the target is actually located in another room", while audio agents leave the room at once (`worker`). Table 4 of its supplement is an audio-feature ablation (spectrogram against intensity only), not a visibility split.
- SAVN-CE: no visibility split; a success-against-geodesic-distance curve (Fig. 5b, no numbers in the text) and a silent-period analysis (Tab. 2) (`worker`). BioAVNav Table 1: success by number of rooms to cross, BioAVNav 63.5 (one room), 64.4 (two), 49.4 (three), 41.5 (four), 31.3 (five); best baseline ENMuS3 56.7, 58.8, 41.3, 31.6, 25.0 (`worker`; the paper motivates audio as "non-line-of-sight information when the target is occluded, around a corner, or in another room" (Introduction) and says the target "is often invisible from the current viewpoint", but the split is by rooms to cross, not by visible against hidden, so it is the nearest item and not a visibility split).
- LH-AVLN: says audio is for "non-line-of-sight search" (Sec. 4, `verified`) but reports no split; the extra success measure OSR in its Table 2 is not a visibility split (Table 2 scrambled).
- SAVi, AVLEN, CAVEN, RAO-Nav and the others report success-when-silent, which is about the sound being off, not about the target being hidden.
- ADAPT: the agent has no colour image, so every target is out of sight by construction (`inferred`); its "Prop" setting adds occlusion, transmission and reflection in the acoustics (Table 1 seen scenes: Clean 97.70 success, Prop 91.33; unseen Table 2: 90.60, 81.60; `worker`, not re-read). It does not compare visible with hidden targets.
- Question answering, not navigation: Hear You Are Table 4 splits "invisible audio" from visible (trained and tested on R+B+Q, R+M+Q, B+Q, M+Q): Q3 three-field accuracy for an invisible source 59.52, 47.29, 34.14, 18.45, against 69.73, 66.52, 32.40, 18.67 for a visible one; Q4 direction-of-arrival accuracy for an invisible source 41.18, 16.71, 11.18, 11.76, against 65.68, 59.03, 12.86, 12.43 (`verified` against the table rows; column header checked in the table caption). Its text: "When the sound source is invisible, R+B+Q shows a clear advantage" over R+M+Q (Sec. 5.3, `verified`). HLR-LLM Table 4 has a "Hidden source" task (answers include "adjacent room", "behind the wall", "behind a specific object"): HLR-LLM 67.23, Qwen2.5-Omni with vision and mono 51.24, chance 20.00 (`worker`).

## What I did not check

- Shi et al. (AAAI 2025, BeDAViN and ENMuS3), still not read (as in the note of 2026-12-04); the code of every paper; appendices not in the arXiv PDFs; NaVLA2's appendix (not in the PDF I had).
- Items marked `worker` were extracted from the text by a worker and not re-read by me; I re-read the passages for the 1 s windows (SoundSpaces, SAVi, AV-WaN), the ADAPT window and no-audio-memory sentences, the SAVN-CE step, the world-model segment and SoundStream sentences, the NaVLA2 fusion sentence and its Table 2 spatial-only row, the LH-AVLN sentence and the Hear You Are table.
- Numbers from scrambled tables (AVWM Table 4, BioAVNav Table 1, NaVLA2 Table 2 row order, LH-AVLN Table 2) were read in extracted order and should be checked against the PDFs before they go into a plan.
- No venue is asserted beyond what the paper prints.
- Fact-check review: a fresh read-only reviewer checked the note against the paper texts; its corrections are applied (PR comment lists them).
