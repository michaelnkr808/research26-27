# MiDashengLM-Spatial: what it was trained and evaluated on (reading note, 2026-12-02)

Asked by the planning lead (hear-planning), 2026-12-02, for the PI meeting of 2026-12-03. Question: is our first scored run's result (one source localised well, but two or three sources undercounted and the side of a named source near the constant-answer level at 10 s) expected from how the model was trained and evaluated?

Read in full text: MiDashengLM-Spatial, arXiv 2610.11156v1 (Xiaoai Plus, Dasheng Team, Xiaomi; Technical Report, 8 Oct 2026), all sections and Appendices A and B (PDF text, pdftotext). The model card (huggingface.co/mispeech/midashenglm-spatial, README, 3.5 kB): read; it says nothing on training data or limits. STAR-Bench, arXiv 2510.24693v2 (Liu et al., ICLR 2026): read in the passages on the spatial reasoning task, data curation and Table 6, not the whole paper. Labels: **verified** = read in the cited place; **inference** = mine.

## Short answer

1. Training data were mixtures, not only single-source clips: scenes of 30 to 60 s with several events placed on a timeline, **at most 3 overlapping at once** (Sec 5.1). Each event is a single-source clip, spatialised alone. Nothing is said about same-class sources.
2. Counting and "which side is one named source on while others sound" are evaluated only on the authors' own synthetic test sets (Appendix B.3, Table 7), not on a public benchmark. Counting is the model's weakest category and drops sharply with overlap.
3. STAR-Bench's spatial subset does contain multi-source items (a "multi-source spatial relation" subcategory, simultaneous sources). The MiDashengLM-Spatial paper reports only the overall spatial-reasoning score, not that subcategory.
4. The authors state that the model is weaker on complex scenes with several overlapping sources, and that counting is hardest (Sec 5.3, App B.1, B.3). There is no separate limitations section.

Inference (mine): undercounting with two or three sources is consistent with the paper's own Spatial Counting result on overlapping scenes. The paper has no number to compare "named source's side near the constant-answer level" with; its closest items (source-to-direction localisation, OV2) are still well above chance on its own synthetic data (details below), so a near-chance result on our renders is not what the paper's numbers would predict, although our task, rendering engine and head differ.

## 1. Training data for spatial audio

- **Mixtures, up to 3 overlapping sources** (verified). Sec 3.1: "dry clips drawn from audio-text corpora ... are arranged on a timeline with randomized onsets; each event is then rendered either as a static source at a fixed position ... or as a moving source by applying time-varying convolution with a sequence of RIRs along its trajectory". Sec 5.1: "we first identify samples containing only a single sound event" (using Qwen3-32B and Qwen3-Omni-30B-A3B), then spatialise each event; "In total, we synthesize 1 million audio clips and 6 million question-answer (QA) pairs, corresponding to approximately 13,000 hours of binaural audio. Each clip has a duration of 30-60 seconds ... The maximum number of overlapping sources is 3." (not stated how the 2 and 3 overlaps are distributed.)
- **Length**: 30 to 60 s, truncated to 60 s, 16 kHz (Sec 5.1). So 10 s scenes are shorter than anything in the spatial training data (inference from those numbers).
- **Rendering**: image-source RIRs (Pyroomacoustics) and an HRTF "selected from the ARI database", binaural (Sec 5.1; Sec 3.1 says RIRs come from the image source method). Our scenes use RLR with MIT KEMAR, so the rendering differs (inference). Whether room-sized reverberation or rendering mismatch explains anything is not tested in the paper.
- **Source material**: audio and music captioning corpora (ACAVCaps, LP-MusicCaps, AudioCaps) and LibriSpeech for speech (Sec 5.1). Speech scenes also use dialogue corpora such as AliMeeting for content questions (Sec 3.2).
- **Same-class sources**: not stated; the words "same class" appear only in a reference title.
- **Stage I** pre-trains the spatial encoder (Spatial-Dasheng) as a sound event localisation and detection model on these synthetic scenes, with a multi-ACCDOA output of N tracks "each detecting at most a single event", trained with permutation-invariant loss (Sec 4.1, 4.3; N is not given in the text I read). **Stage II** aligns it to language with scene descriptions and QA; **Stage III** fine-tunes on everything including monaural corpora (duplicated to two channels), "with an emphasis on spatial QA pairs" (Sec 4.3, 5.1).
- **Question types in training** (Appendix A.3, Table 4): source localisation (direction of a described sound, e.g. "front-left", 3 or 4 options; above or below), motion trajectory, and group-level relations including a same-side question ("Are {sound} and {sound} on the same side (left or right) of the listener?", answers Yes / No / Uncertain), "Which sound is more to the left / further in front / closer to the listener?", and **Spatial Counting: "How many sound sources are on the {dir} side / How many people speak from your {dir} throughout the scene?"** (counts per side, not a total). Sources are identified in the questions by a short semantic description, never by an id.

## 2. Counting and named-source side: where evaluated, with what score

Only on the authors' synthetic test sets, in Appendix B.3 (Table 7, text "Spatial Audio Question-Answering Evaluation") and B.1 (Table 5); not on STAR-Bench or MMAU-Pro. The Table 7 model "was trained through Stage III using only the multichannel corpus, without any additional monaural training data" (so not necessarily the released checkpoint; inference).

OV1 = scenes "without source overlap"; OV2 = "two overlapping sources and, as a consequence of the data construction, more sound events and a larger amount of scene-level context" (App B.3). Accuracy, model | random:

| Category (Table 7) | OV1 | OV2 |
|---|---|---|
| Source-to-Direction Localization | 87.6 \| 28.9 | 79.0 \| 29.1 |
| Direction-to-Source Identification | 86.1 \| 26.2 | 63.7 \| 25.0 |
| Multi-Source Spatial Relation | 83.5 \| 33.3 | 71.5 \| 33.3 |
| Spatial Counting | 65.2 \| 25.0 | 39.5 \| 25.0 |
| Overall | 80.6 \| 28.8 | 66.9 \| 28.8 |

Their reading (App B.3): "The decline on OV2 indicates that spatial reasoning becomes more difficult when acoustic cues from concurrent sources are entangled"; "Spatial Counting is the most challenging category, with accuracy decreasing from 65.2% to 39.5%, the largest drop among the seven categories." Note the counting question is per side, and the options are quantised directions, not a binary left/right; the random baselines here are 25 to 33%, so the comparison with our constant-answer level is not like for like (inference).

Localisation left-right on non-overlapping static sources only: Spatial-Dasheng 94.7 and MiDashengLM-Spatial 94.5 F-score (Table 6, App B.2; the MiDashengLM-Spatial model there is the one "after Stage II", not the final Stage III model).

## 3. STAR-Bench's spatial subset

- Spatial reasoning has 502 questions in three subcategories (Sec 3.2.2; Fig. 4 shows "Spatial Reasoning, Questions 502, Category 3"): **single-source static localization** ("identify the direction of a target sound source among multiple static sources"), **multi-source spatial relation** ("relative spatial relationships among multiple simultaneous sound sources ... comparing the placement of two speakers"), **dynamic trajectory tracking** (moving sources) (Sec 3.2.2). So yes, multi-source items exist, and the benchmark says earlier benchmarks were "often restricted to single-source localization" (Sec 2). The number of sources in the multi-source items is "two speakers" in the paper's example; the maximum is not stated in the text I read.
- STAR-Bench itself reports the three subcategories separately: Table 6 (App D) gives Single-Source Static Localization, Multi-Source Spatial Relation and Dynamic Trajectory Tracking for each evaluated model, native and channel-wise input; for example MiDashengLM (mono-trained) 43.1, 45.4 and 46.2 AA on native input; random 33.3. It was written before MiDashengLM-Spatial.
- **MiDashengLM-Spatial's paper reports only the overall STAR-Bench spatial-reasoning (SR) numbers** (Table 2): accuracy 70.3 (random 33.3, human 73.7), option-swap all-correct rate 64.1, channel-swap all-correct rate 72.6. Per-subcategory scores for it are **not stated**. STAR-Bench's holistic spatio-temporal reasoning tasks (which include the spatial subcategories) source candidate data from "large-scale, real-world audio libraries" (Sec 3.3); its foundational perception task is synthesised with Pyroomacoustics and the MIT KEMAR SOFA file (App B.2). Sec 3.3 describes the pipeline as combining "procedural synthesis with real-world data collection"; which spatial items are recorded or rendered I did not establish.
- The paper says its SR benefit is larger on STAR-Bench than MMAU-Pro because STAR-Bench "directly targets spatial reasoning" (Sec 5.4).

## 4. Stated limits on overlapping or multiple sources

- Sec 5.3: "MiDashengLM-Spatial performs well on coarse-grained spatial attributes and relatively simple scenes, but remains less effective at capturing fine-grained spatial details and reasoning over complex scenes with multiple overlapping sources."
- App B.1 (Table 5 text): "Performance generally declines as scene complexity increases, particularly in the presence of overlapping or moving sources." On non-overlapping scenes: event recall above 70%, motion-state accuracy above 88%, static match above 50%, temporal order above 96%; exact motion trajectories below 20% (Sec 5.3).
- App B.3 (quoted above): OV2 decline and counting.
- No separate limitations section; no statement about same-class sources, identity over time, scenes shorter than 30 s, or other head or rendering engines (**not stated**).

## 5. What the authors released (added 2026-12-03, asked by the lead on PI-meeting day)

Checked 2026-12-03 by reading the paper text, the model card, the GitHub repo tree and README (via the GitHub API), the Hugging Face model and dataset lists of the `mispeech` account, and the repo's one issue. Nothing was downloaded.

- **Stated release (abstract):** "The source code and model checkpoint are available at" github.com/xiaomi-research/midashenglm-spatial and huggingface.co/mispeech/midashenglm-spatial. Licence: Apache-2.0 (model card, "License"; repo LICENSE).
- **(a) Data pipeline code (Pyroomacoustics + ARI HRTF synthesis, QA generation, Sec 3.1, 5.1, App A.3): not found.** The repo (last push 2026-10-15) holds `example/inference.py`, demo clips (`example/demo/`, six task folders), `eval/` and `scripts/` for MMAU-Pro and STAR-Bench only, `requirements.txt`, README. No synthesis or QA-generation code. The README only describes the pipeline in a bullet ("Scalable spatial-scene synthesis ... 1M spatial acoustic scenes (~13,000 hours) ... 6M fact-verified QA pairs"). I found no "planned" statement in the paper, README or issues.
- **(b) The synthetic OV1/OV2 test sets (App B.3, Table 7): not found.** The repo's eval scripts take MMAU-Pro and STAR-Bench, which the README tells users to download from their own Hugging Face pages. The paper gives no link or release plan for OV1/OV2 (I searched the text for release, available, github, huggingface). The `mispeech` account lists four datasets (speechocean762, MECAT-Caption, MECAT-QA, xares_llm_data); none is this. A Hugging Face dataset search for "midashenglm" returned only a third party's training logs and latents sets, nothing from the authors; "spatial-dasheng" returned nothing.
- **(c) Training data (1M scenes, 6M QA pairs): not found**, same places. Described only in the paper and README.
- **Not checked:** the authors' demo page (jinbo-hu.github.io/midashenglm-spatial-demo), ModelScope (modelscope.cn/models/midasheng/midashenglm-spatial, linked from the README), any repo or Hugging Face change after the 2026-12-03 check, and private or gated pages.
- The repo has three issues; none concerns a data or code release. #1 asks about tracking moving sources (the authors reply that positions are given as natural-language direction phrases), #2 is a Hugging Face staff post offering a demo (still open), and #3 asks about the PSELDNets baseline (the authors say it was trained from scratch on their binaural data, with no fine-tuning on EasyCom, MRSSound or STARSS23).

### Answer options in the QA templates (App A.3, Table 4, verbatim)

- Counting: "Q: How many sound sources are on the {dir} side / How many people speak from your {dir} throughout the scene? A: 0 / 1 / 2 /..." The paper does not list the count options. Table 7 gives the random-guess accuracy for Spatial Counting as 25.0, which suggests four options (my inference).
- {dir}: "a quantized direction phrase (e.g., front-left)" (Table 4 caption). The full set of phrases is not listed. Example options in A.3 include "To your front-right", "Directly to your left", "To your back-right", "To your front-left".
- Same side: "Are {sound} and {sound} on the same side (left or right) of the listener? A: Yes / No / Uncertain". Table 7's random baseline for the Multi-Source Spatial Relation category is 33.3, but that category mixes templates with different answer sets, so I do not infer an option count for this question.
- General: "each item is multiple-choice with three or four options" (A.3), after which an LLM rephrases question, options and answer, so the wording a model sees in the authors' data can differ from the templates.

## What I could not check

- Numbers of overlapping sources inside STAR-Bench's multi-source items (not in the passages read).
- Which checkpoint the Table 7 numbers belong to relative to the released one (the paper says multichannel-only Stage III for Table 7).
- Whether the released inference code applies any fixed prompt or chunking beyond what the paper says (not read here).
- STAR-Bench was read in the spatial-reasoning parts, not in full; the MiDashengLM-Spatial paper was read in full.
