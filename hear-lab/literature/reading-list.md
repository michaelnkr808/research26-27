# Reading list

What has been read for this direction, and by whom. Citation details live in `references.bib`; this file only tracks reading status. Paper notes are the lead's own and are not written by agents.

## Read by the lead
Reported as read by the lead on 2026-11-15, corrected by the lead on 2026-11-19 (SAIL had been listed by mistake and was removed; WNM-3D added). Titles, authors, and identifiers were checked on 2026-11-15 against the arXiv listing or the publisher page. The venue in the last column is as the lead gave it, and is marked where it was also confirmed from a primary page.

| Key | Paper | Identifier | Venue |
|---|---|---|---|
| `fan2026navla` | NaVLA²: A Vision-Language-Audio-Action Model for Multimodal Instruction Navigation | doi:10.1609/aaai.v40i22.38886 | AAAI 2026 as the lead gave it; the publisher page shows the AAAI proceedings, volume 40, dated 2026-03-14 |
| `lee2025deepasa` | DeepASA: An Object-Oriented Multi-Purpose Network for Auditory Scene Analysis | arXiv:2509.17247 | NeurIPS 2025 (confirmed, arXiv comment field) |
| `chen2026rmsaqa` | RMS-AQA: A Two-Stage Spatial Audio Question Answering Benchmark for Real-World Domestic Environments | arXiv:2610.00935 | ICASSP 2027 Grand Challenge (confirmed, challenge site); preprint, not peer reviewed |
| `huang2026wnm` | WNM-3D: A World Navigation Model with 3D Scene Conditioning for Closed-Loop VLN | arXiv:2608.07267 | arXiv preprint, not peer reviewed (survey file D) |

## Read by agents
- `chen2026rmsaqa`: the planning lead read the v1 web version and the baseline code repository's README on 2026-11-15, for planning the first task only (benchmark format, metric, baseline, compute). Not a full study of the paper.

- The papers in `survey/` (PRs #49 and #50, 2026-11-16) were opened by survey workers and reviewers, with the read depth recorded per paper in each survey file. Most were read in part, for the survey's questions only. None of them counts as read by the lead.

## To read
Rewritten 2026-12-05 by the literature specialist at the planning lead's request, by the current steps: decision `004` parts 1 to 3 (`decisions/004-wam-navigation-with-source-tracking.md`) and `experiments/2026-12-05-audio-into-wnm3d/PLAN.md` (confirmed 2026-12-05). It replaces the 2026-11-21 table, whose lead candidate (Spatial-AST) was dropped on 2026-12-05. Nothing here is marked read: only the lead says what they have read. Identifiers were checked on 2026-12-05 against the arXiv API (title, authors, comment field), except where a row says otherwise. "Sections" are from the arXiv text of each paper (numbers as printed or, where the extraction lost them, the section's name); the lead need not read the rest. In the last column, "paper" is what the paper did and "ours" is what the plan adds. Reading order is the order in which the plan's results depend on the papers. Why each paper matters beyond this table: the survey files named in the rows.

### Part 1, encoder check (done 2026-12-05; read to understand what the result rests on)
| # | Paper | Identifier | Used by | Sections to read | Paper vs ours |
|---|---|---|---|---|---|
| 1 | MiDashengLM-Spatial (`hu2026midashenglmspatial`) | arXiv 2610.11156 | The encoder in parts 1 and 2: its spatial branch output (T1), frozen | 4.1 Spatial-Dasheng, 4.2 HSSC (short), 5.2 and Table 1 (what the encoder alone was scored on); skip 5.4 and the appendices; `survey/2026-12-02-midasheng-spatial-training-and-evaluation.md` has the rest | Paper: a spatial audio encoder trained for detection and direction of overlapping sources, joined to a language model. Ours: use only the encoder's output, frozen, in 10.08 s chunks, as a navigation input; never done in the paper |
| 2 | Probing Spatial Structure in Pretrained Audio Representations, SARL (`chen2026sarl`) | arXiv 2606.05544, Interspeech 2026 | Part 1's read-out: a probe on frozen features | 3 Methodology (3.1 to 3.3), 4.1 and 4.2 (input format and training paradigm effects) | Paper: frozen encoders, features averaged over time, a linear probe, one source per clip. Ours: two sources, our renders, pass bars written before the run (the planning lead's design, not from a paper); `survey/2026-12-04-frozen-encoder-spatial-readouts-precedent.md` |

### Part 2, audio into WNM-3D (the navigation plan's Step 3; next)
| # | Paper | Identifier | Used by | Sections to read | Paper vs ours |
|---|---|---|---|---|---|
| 3 | WNM-3D, read again (`huang2026wnm`; already read once) | arXiv 2608.07267 | The model audio is added to | 3.1, 3.2, 3.3 (what the model takes in and how it is trained), 3.4 (the adapter whose pattern audio copies), 3.5 and 4.5 (training stages), Appendix A.1 and A.3 | Paper: video, 3D tokens and actions in one flow-matching model. Ours: everything about audio; WNM-3D has no audio path |
| 4 | GN0 / GN-Bench (`li2026gn0`) | arXiv 2606.03682 | WNM-3D's simulator, scenes and success rule (route A) | 4 GN-Bench (4.1, 4.2), 6.1 and 6.2 (set-up and simulated results); 3.4 and 3.5 only if the episode rules are in question | Paper: the benchmark. Ours: running RLR sound inside its scenes and a 1.5 m goal-to-box filter |
| 5 | SoundSpaces 2.0 (`chen2022soundspaces2`) | arXiv 2206.08312 | The sound engine (RLR) for every render; stop C's result turns on its settings | 3.1 and 3.5 (engine, high-speed against high-quality), 5.1 to 5.3 (accuracy, real-measurement check, continuous task), supplement 7.2, 7.3, 7.9; then `survey/2026-12-05-soundspaces-direction-noise-and-agent-reliance.md` (PR #174) | Paper: an engine checked against RT60 and DRR at 7 positions in one apartment; direction is not validated. Ours: the cue test on out-of-sight steps (stop C) |
| 6 | TalkVerse (`wang2025talkverse`) | arXiv 2512.14938 | The recipe: LoRA plus new audio cross-attention on Wan2.2-5B, the nearest match to WNM-3D's backbone | 4.1.1 Audio Condition Injection, 5.1 Implementation Details, 5.3 Ablations (LoRA against full fine-tuning), 7.1 Training Details and 7.5 (Table 3, hyper-parameters) | Paper: speech-driven talking video; LoRA rank 128 on the DiT; audio cross-attention in sparse blocks, joined to the DiT through a zero-initialised linear layer. Ours: spatial two-ear audio, navigation actions, every block, ten tokens per query |
| 7 | OmniAvatar (`gan2025omniavatar`) | arXiv 2506.18866 | Evidence that LoRA plus audio modules beats a frozen backbone | 3.3 LoRA-based DiT Optimization; Table 3 (ablation: frozen DiT against LoRA) | Paper: the ablation on Wan2.1-14B, speech. Ours: nothing; it is the only numeric frozen-against-LoRA comparison found (`survey/2026-11-21-new-input-training-recipes.md`) |
| 8 | World Action Models are Zero-shot Policies, DreamZero (`ye2026world`) | arXiv 2602.15922 | The backbone family WNM-3D builds on | 3.1 Model Architecture; Appendix C (model and training details) | Paper: a joint video-and-action model. Ours: none; background for what the base model is |
| 9 | SoundSpaces 1.0 (`chen2020soundspaces`) and Learning to Set Waypoints, AV-WaN (`chen2021learning`) | arXiv 1912.11474 (ECCV 2020); arXiv 2008.09622 (ICLR 2021) | How published agents get audio per step (about 1 s each step) and what a direction-only agent does | SoundSpaces 1.0: the experiments' audio-as-spatial-sensor question (O.2) and its intensity-only ablation; AV-WaN: 3.3 and Supplement 6.7.2 (the direction-only baseline) | Papers: small networks trained from scratch on a fresh 1 s clip per step. Ours: a frozen 10.08 s encoder chunk pooled into ten 1 s tokens per query; `survey/2026-12-05-audio-input-per-step-in-navigation-agents.md` |

### Part 3, source-tracking navigation tests (after part 2 reports)
| # | Paper | Identifier | Used by | Sections to read | Paper vs ours |
|---|---|---|---|---|---|
| 10 | Semantic Audio-Visual Navigation, SAVi (`chen2021semantic`) | arXiv 2012.11583 (CVPR 2021 per citation) | The goal sound that stops (silent target); the success-when-silent measure | 3 (the sound's schedule), 4.2 Goal Descriptor Network, 5 and Table 1 | Paper: reinforcement-learning agent with a memory and a goal estimate. Ours: ask the same of a world action model |
| 11 | Semantic Audio-Visual Navigation in Continuous Environments, SAVN-CE (`zeng2026savnce`) | arXiv 2603.19660, CVPR 2026 | Same case in SoundSpaces 2.0 | 3, 4.2 (the goal memory), 5.2 (Table 1: oracle rows) | Paper: same task with continuous movement. Ours: as row 10 |
| 12 | Catch Me If You Hear Me (`younes2023catch`) and Sound Adversarial Audio-Visual Navigation (`yu2022sound`) | arXiv 2111.14843; arXiv 2202.10910 | The distractor and moving-sound cases | Catch Me: III Problem Statement, V Experimental Evaluation; Sound Adversarial: the introduction and its method section (section numbers not checked) | Papers: reinforcement-learning agents with moving or adversarial sounds. Ours: a world action model; the same-class case was not found in prior work (`survey/2026-12-04-source-tracking-as-navigation-prior-work.md`) |
| 13 | ADAPT (`huang2026adapt`) | arXiv 2610.15956 | The one audio vision-language-action model with a distractor test | 4 Method | Paper: static machinery sounds in industrial scenes. Ours: as row 12 |

### Step 4 and the novelty comparison (after part 2)
| # | Paper | Identifier | Used by | Sections to read | Paper vs ours |
|---|---|---|---|---|---|
| 14 | Audio-Visual World Models (`wang2025audio`) | arXiv 2512.00883 | Closest prior work: a world model with audio | Methodology; Experiments and Results; Planning with an Audio-Visual World Model (section numbers lost in extraction) | Paper: audio-visual dynamics and planning on its own data. Ours: spatial audio into a navigation model, scored on success |

### Can wait
| Paper | Identifier | Why not now |
|---|---|---|
| MultiTalk (`kong2025multitalk`) | arXiv 2505.22647 | The per-block audio cross-attention pattern; TalkVerse (row 6) shows the same for our backbone |
| BAT / Spatial-AST (`zheng2024bat`) | arXiv 2402.01591, ICML 2024 | Spatial-AST was parked on 2026-12-05 (failed the encoder check's gate); read Sec 4.1 and Table 3 only if it comes back |
| AURA (`han2026aura`) | arXiv 2611.13687 | The one paper with two sources on frozen features (preprint); read only for part 1's follow-up |
| Hear You Are (Ryu, Chung, Harwath; CVPR 2026) | open-access PDF on openaccess.thecvf.com; not in the bib | A frozen Spatial-AST plus a projector for a language model; the PI linked it; not our encoder or model |
| Hear, Localize, and Reason | arXiv 2610.21588, NeurIPS 2026 (comment field); not in the bib | Same; the PI linked it |
| Wan: Open and Advanced Large-Scale Video Generative Models | arXiv 2503.20314 | The video generator under WNM-3D; background |
| VGGT-Omega | citation not checked (WNM-3D's reference list) | WNM-3D's frozen 3D encoder; comes with WNM-3D |
| pi-AVAS (ICCV 2025) | citation not checked | Precedent for route A's pipeline; only if route A is revisited |
| OmniEcho (`liu2026omniecho`), SPUR (`sakshi2025spur`), JAEGER (`liu2026jaeger`) | in `references.bib` | Other encoder candidates; only if T1 is replaced |

Already read by the lead and still in use: WNM-3D (base model, decided) and NaVLA2 (the uncontrolled spatial-against-mono table we position against).

### Dropped from the read-first list
- DeepASA and RMS-AQA (read by the lead earlier): not used by the current plan (RMS-AQA parked; its baseline's spatial branch is one more encoder candidate).
- AstraNav-World (`chen2025astranav`), the Cosmos 3 technical report (`nvidia2026cosmos`), S2A2 (`hiratsuka2026s2a2`), the World Action Models survey (`wang2026world`): no method of theirs is in the plan; still fine as background.

File letters for the survey files: A `survey/2026-11-16-audio-in-robot-policies.md`, B `survey/2026-11-16-spatial-audio-in-embodied-ai.md`, C `survey/2026-11-16-world-action-models.md`, D `survey/2026-11-16-navigation-world-models.md`, E `survey/2026-11-16-spatial-audio-navigation-data.md`.
