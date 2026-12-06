# Novelty check: predicting and explaining which frozen visual encoders work together (2026-11-18)

**Owner:** literature lead session. Requested by planning (user's question, 2026-11-17: "is predicting what visual encoders will work together and why a novel research direction"), user OK in the literature window 2026-11-18.
**Status:** leads, not citations (nothing here has been read in full by the user). Absence claims are speculative.
**Method:** a sonnet searcher ran 25 searches (Part B, abstract-level mostly); a separate opus reviewer re-opened every hit, checked quotes against the arXiv HTML full text, ran 36 more searches of its own and a full-text scan of 147 WAM/video-policy papers since 2026-10-09 for citations of liu2026what (Part A, which supersedes Part B wherever they disagree). Planning ran its own search blind; compare at the end.
**Pending:** per the PR rule, this verdict goes to main by pull request with a fresh fact-check reviewer before anything cites it. Committed on the PR #103 branch; awaiting the merge.

**Plain-words verdicts (full text in Part A, section "Part 3. Verdicts")**
- Q1 prediction: done in nearby fields (set-level scores before training in image classification and segmentation, pair-level alignment prediction, a frequency-based pair pick in video diffusion). Not found for pairs or sets of frozen visual encoders in a robot policy or world action model. In world action models, only single-backbone predictors exist (Chun, S2).
- Q2 explanation: done in nearby fields, correlational or theoretical only. Not found as a causal or tested explanation for two frozen encoders fused as inputs in a world action model.
- Q3 our setting: little. One citer of liu2026what found (WorldStream, passing mention). Nearby: 2610.19825 (input vs target encoder pairings, three training seeds), LaLa-World (DINOv2+DINOv3 pair), Flex-pi streams. No replication of a pairing result inside a video-diffusion world action model.
- Correction to the searcher: its "nothing on seed-to-seed variation" claim is withdrawn (2610.19825 App. B.1 has three-seed results).

---

# Part A. Reviewer report (authoritative)

# Independent review of novelty-search.md (2026-11-18 session)

Reviewer method. Every hit in novelty-search.md was re-opened with curl (no summarising tool): arxiv.org/abs meta tags for title/authors/date, and the arxiv.org/html full text (tags stripped, LaTeX alttext kept) for every quote and claim. All 27 linked arXiv IDs plus liu2026what have HTML full text except OpenWAM (2609.07398, "No HTML for '2609.07398'"), so most "abstract only" reads in the file were upgraded to full-text checks here. No PDFs or code downloaded. Repo untouched (read-only rg of the repo to see which papers are already known).

Labels: CONFIRMED / WRONG (correction given) / UNCHECKED. "Read depth" = what I read this session.

## Part 1. Per-hit verification

Metadata (title, first authors, submission date) CONFIRMED for every arXiv ID in the file: 2608.17490, 2609.18041, 2606.03879, 2507.03262 (v1 4 Jul 2025, v4 13 Feb 2026), 2610.05413, 2111.13011, 2207.03036, 2010.06866, 2610.19825, 2607.28993, 2609.07398, 2609.27455, 2609.38163, 2608.05903, 2606.12217, 2606.03188, 2606.13674, 2611.19559, 2608.10860, 2610.30120, 2610.08183, 2610.04913, 2611.17334, 2611.20000, 2409.19425, 2509.09547, 2610.28827.

### H1 KAGES, 2608.17490 (Liu, Jiang; 18 Aug 2026). Read depth: full HTML, grep-level on all claims.
- "downstream performance is non-monotonic in the number of fused encoders": CONFIRMED (Fig. 1 caption and Sec. 1 wording).
- Type I "a new encoder repeats information already captured", Type II "injects task-irrelevant cues": CONFIRMED verbatim (Fig. 1 caption).
- "training-free but not label-free", never trains a downstream classifier per subset: CONFIRMED (Sec. 3).
- Set-level greedy utility: CONFIRMED; note the objective's denominator contains explicit pairwise between-encoder kernel cross-terms, so it does carry pair information inside a set score.
- Settings image classification, retrieval, frozen-LLM fusion: CONFIRMED (abstract, App. A.4). No robotics: CONFIRMED (no "robot" in text).
- Does not cite liu2026what: CONFIRMED on full text (no "2610.13024", no "world action").
- Extra: main tables use five seeds (Reproducibility paragraph).

### H2 CUES, 2609.18041 (Liao, Lee, Ren, Hung, Lee, Wang; 16 Sep 2026). Read depth: full HTML (file said abstract only).
- Quote "consistent with a diversity--interference trade-off": CONFIRMED.
- Set scored from single-encoder performance profiles via category- and task-level Pearson correlations, no fusion training during selection, 5-fold CV: CONFIRMED.
- Clarification (not in file): the "single-encoder evaluations" require training each single encoder with the LLM (frozen SmolLM2-135M + LoRA + adapter), so CUES is fusion-training-free, NOT training-free. "Before training" applies only to the fused candidates.
- Structure: anchor + complement pair, then an optional "divergent" third encoder gated by correlation thresholds; so it is pair-then-set, not purely set.
- Q2: CONFIRMED that no deeper causal mechanism is given; only correlation-cluster reasoning.
- Lead the file missed: CUES ref [15] Wong et al. 2025 (ASRU), "Diversity and complementarity of speech encoders across diverse tasks in a multi-modal large language model", described by CUES as an output-level diversity metric for encoder complementarity. UNCHECKED (not opened; no arXiv ID in the reference).

### H3 Beyond Encoder Accumulation, 2606.03879 (Ding, Zhang, Xie, Sun, Chen, Wang; 2 Jun 2026). Read depth: full HTML.
- "Pairing the two highest-Capacity encoders is suboptimal": CONFIRMED (abstract).
- All 31 subsets retrained on Cambrian-1 (about 20k GPU-hours), Eagle-X5 channel-concat testbed: CONFIRMED.
- Singleton rank vs score Pearson r = 0.89: CONFIRMED (Fig. 5A). Partner delta-rank tracks pair score within ConvNeXt-anchored pairs: CONFIRMED. Pool-level r = 0.67: CONFIRMED.
- "better-conditioned optimisation regime": WORDING ONLY. Text says "a higher-rank projector input may correspond to a more well-conditioned forward signal" and "We do not directly measure optimiser-level quantities, so this remains a representation-level correlate". Substance CONFIRMED.
- App. A.7 proxy PID (shared 0.55 to 0.85 of CKA, unique about 0.02 or less, synergy about zero, "mostly additive rather than strongly synergistic"): CONFIRMED verbatim.
- Fitted on trained models, not a pre-training predictor: CONFIRMED. The key pair predictor (partner delta-rank) needs joint training by construction.
- Extra the file should cite: (a) "parameter-efficient encoder configurations remain hard to identify before training" (Sec. 1), an author statement that the pre-training question is open; (b) inference-time masking and retraining "disagree on which two-encoder combination is best", i.e. a cheap post-hoc proxy picked a different best pair than retraining.
- No WAM citation: CONFIRMED (mentions world models only generically: NVIDIA 2025, Assran 2025).

### H4 Investigating Redundancy, 2507.03262 (Wang, Mao, Chen, +8). Read depth: full HTML (file said abstract only).
- "we show this assumption often fails in practice": CONFIRMED. Up to 16% gain on one category from masking: CONFIRMED.
- CUR/IG computed post hoc on trained models: CONFIRMED.
- The unverified "open challenge" sentence: WRONG wording, right substance. Actual Limitations text: "a priori prediction of multi-encoder MLLM performance (e.g., scaling laws for encoder count) remains unresolved. Our CUR/IG metrics quantify redundancy post-hoc but not upfront encoder selection".
- "Q2: observational only, no mechanism": WRONG (too strong). Full text offers (i) negative CUR "likely introducing conflicting signals that the fusion mechanism cannot resolve" (speculative), (ii) an attention-distribution KL analysis showing one encoder (EVA-02 / ConvNeXt) dominates attention, (iii) a Discussion attributing redundancy to representational convergence (Platonic Representation Hypothesis, shared web-scale data). All correlational, no intervention beyond masking.

### H5 RAVEL, 2610.05413 (Yang, Tang, Wang, +3; 4 Oct 2026). Read depth: full HTML.
- "RAVEL, a training-free method based on cross-modal nearest-neighbor retrieval": CONFIRMED.
- Single encoders only, MLLM setting: CONFIRMED (no multi-encoder or pair evaluation found).
- Header label "CKA-X" and the search-summary "supervised variant ... gradient-boosted ensemble": WRONG / not in paper (no "CKA-X", "gradient", "boost" anywhere in full text). Drop both.

### H6 Agostinelli et al., 2111.13011. Read depth: full HTML, method section.
- Quote and 6.0% / 2.5% relative mIoU over 17 datasets: CONFIRMED.
- Set-level (fixed ensemble size S), before fine-tuning: CONFIRMED.
- "Whether computed from frozen features: page does not say": RESOLVED. Metrics use source-model PREDICTIONS from a single forward pass, no training (LEEP family). MS-LEEP reduces exactly to the sum of single-model LEEPs ("taking the best source models according to the single-model metric"); E-LEEP scores the averaged prediction. The ensembles are late-fusion output averages of separately fine-tuned models, not feature concatenation. No pair-interaction term in MS-LEEP.

### H7 SFDA, 2207.03036. Read depth: full HTML Sec. 4.3.
- Quote "SFDA can easily select multiple pre-trained models for the model ensemble": CONFIRMED.
- "Abstract does not say how the set score works; complementarity score not confirmed": WRONG (now confirmed). Sec. 4.3 defines a complementarity score: project each model's frozen features to a shared Fisher space, stack them, and score model m by the drop in nuclear norm (rank relaxation) when m is masked out; combined with per-model SFDA into an ensemble score. Computed from frozen features before fine-tuning; set-level, top-k ensembles; image classification. This is a pre-training complementarity score and it is rank-based, which lines up with H3's rank story. Stronger Q1 precedent than the file states.

### H8 Mustafa et al., 2010.06866. Read depth: full HTML incl. App. C.6.
- Quote: CONFIRMED. kNN pre-selection then Caruana greedy on validation cross-entropy of fine-tuned models: CONFIRMED.
- Missed detail: App. C.6 tried a greedy kNN selection that "aimed to pick pre-trained models that would ensemble well together" before fine-tuning; "The greedy approach does not give any clear benefits", small test drop, attributed to little data. A documented negative result for a pre-training complementarity selector.

### H9 What Matters for World Modeling in VLAs, 2610.19825 (Ma, Chen, Xu, +10; 14 Oct 2026). Read depth: full HTML App. B.1 to B.3.
- Quotes "2D semantic representations offer robust, cross-paradigm gains", "paradigm-dependent": CONFIRMED.
- Six encoders, four paradigms: CONFIRMED as stated.
- Table B.3 numbers (DINOv3-in / V-JEPA-target 0.6 below matched; V-JEPA-in / DINOv3-target 2.9 below matched, WM-MoT): CONFIRMED.
- "Seeds not stated in visible text": WRONG. Table B.3 is "replicated across three random seeds" (3-seed mean ± std on OOD). App. B.1 is a 3-training-seed replication (seeds 42, 100, 2024; full 50k-step runs) that includes "Representation Ranking Stability (DINOv3 vs. SigLIP)": DINOv3 leads SigLIP in every seed, by a larger margin in WM-MoT than in WM-Align. B.1 also replicates a representation-specific negative transfer (WM-Ext with V-JEPA 2.1 below action-only baseline on LIBERO-Plus) across seeds, called "a reproducible property of the architecture-representation pairing".
- Scope note: in WM-Ext the mixed pairing V-JEPA-in / DINOv3-target is ABOVE homogeneous V-JEPA (+2.2), so "homogeneous best" holds for WM-MoT only (the file did scope it to WM-MoT; keep that scope).
- Q2 mechanism wording: CONFIRMED for both quotes; add the B.3 attribution text: cross-space pairings "incur an alignment cost" (static spatial vs temporal video features) and WM-Ext negative transfer "is primarily governed by the supervisory target representation". Correlational plus a 2x2 factorial isolation; no deeper causal test.
- Missed detail: App. B.2 adds a frozen DINOv3 current-frame stream to all paradigms (an encoder added on top of the VLM's own visual input): small gains for each paradigm. This is an "add an encoder" combination result in robot world modelling.
- Does not cite liu2026what: CONFIRMED on full text.
- Not concatenation of encoders on a latent grid: CONFIRMED.

### H10 group. Read depth: full HTML grep for each quote and for 2610.13024 (none cite it, CONFIRMED for all with HTML; OpenWAM has no HTML, so its citation status is UNCHECKED).
- ST-WAM 2607.28993: quote CONFIRMED verbatim; frame-triplet diagnosis CONFIRMED.
- OpenWAM 2609.07398: abstract-level claims UNCHECKED beyond the abstract (no HTML); the "DINOv3 w/ SVAE" search summary stays unverified.
- LeWAM 2609.27455: quote CONFIRMED (abstract: "predictive embeddings from Joint-Embedding Predictive Architecture (JEPA) encoders better support action generation than compressed VAE latents"). AdaFuse combines layers of ONE encoder, not encoders. Single-encoder comparison CONFIRMED.
- ReWAM 2609.38163: quote CONFIRMED. One frozen DINOv3-L backbone; "combines" refers to layer aggregation.
- Robust-WAM 2608.05903: VAE latents "fragile" under visual shift, semantic latents can't use VGM pretraining: CONFIRMED.
- AGRA 2606.12217: "representation mismatch", attention analysis + causal interventions: CONFIRMED; one alignment target at a time (DINOv2 or SigLIP), not pairs.
- ResWAM 2611.19559: residual in frozen DINOv3 space has higher rank: CONFIRMED.
- Flex-pi 2608.10860: frozen VAE encodes RGB and pointmaps; DINO is a separate stream (LayerNorm + linear adapters, "DINO features do not share that space"): CONFIRMED. MISSED: Sec. 4.5 input-stream ablation in a WAM, streams added cumulatively (video, video + DINO, video + DINO + pointmap): adding DINO helped and adding pointmaps on top helped more. Cumulative, not factorial; separate streams, not channel concatenation; seed count not stated in the grep.
- ALPS 2610.30120: "fifteen public encoders", all frozen, single encoders: CONFIRMED.
- Compact Robot Policies 2610.08183: single-extractor ablations on LIBERO: CONFIRMED (abstract and text).
- GeoSem-WAM, RepWAM: no encoder-pair scoring found in full text; CONFIRMED as context only.
- R^2-WAM 2610.04913: CONFIRMED unrelated (repair-and-reject post-training). Note: liu2026what's own method is also named R²-WAM in some search summaries; two different papers.

### H11 group.
- Unbundling Multimodal Vision Encoding 2611.17334: CONFIRMED (abstract and full-text grep).
- What Matters for Cross-Modal Alignment 2611.20000: quoted phrase "predicts whether paired data is needed": WRONG as a quote (not in text). Abstract: when the shared-subspace variance fraction is small "alignment needs image-text pairs, and random-matrix theory predicts how many pairs are needed". Paraphrase substance OK; drop the quote marks.
- Maniparambil et al. 2409.19425: previously unverified claim now CONFIRMED (Sec. 4.1, 5.1): linear CKA computed on COCO image-caption embeddings, before projector training, is used to select (vision encoder, text encoder) pairs; "CKA can effectively predict which encoder pairs will align well with projector training". Pair-level and before training, but the target is cross-modal alignment ease (high similarity = good), the opposite logic from fusion complementarity.
- Align4Gen 2509.09547 (Lee, Jeong, Kim, Ceylan, Ye): file said "single encoders". PARTLY WRONG. Besides the single-encoder IICR metric (which the paper says can "estimate the expected performance without the need to experimentally evaluate all features"), it chooses the DINOv2 + SAM2.1 Hiera pair because their frozen features capture different frequency bands (FFT log-magnitude analysis, computed before training) and concatenates them as the alignment target for a video DiT; ablation: concatenation beats two separate mapper MLPs. A before-training pair rationale in video diffusion. Whether other pairs were compared: UNCHECKED.
- WorldStream 2610.28827: "page is unrelated ... treat as noise": WRONG on the citation point. It DOES cite liu2026what (reference [11], full author list, arXiv:2610.13024), inside a list citation in Sec. 1 ("interactive visual environments ... [5-13]"). It is a genuine but passing citer about 3D world generation, with nothing on encoder pairs. The Semantic Scholar endpoint (re-queried raw this session) returns exactly this one citer.

### liu2026what itself (2610.13024), context check. Read depth: full HTML App. E.3.
- "the same source can help one combination but harm another": CONFIRMED (abstract and Sec. 1).
- Composition results use "one fixed trained checkpoint" per combination; the ± SD is evaluation-seed variability only (seeds 41-43). So its help/hurt composition claims rest on single training runs. Relevant to Q3's replication question.

## Part 2. Reviewer's own searches (36 queries/lookups, all different from the file's 25)

arXiv API (export.arxiv.org, abstract/title field search), 26 queries:
1 abs:"encoder complementarity" (1 hit, speech, irrelevant). 2 "complementary" + "vision encoders" + "predict" (10, none relevant). 3 "multiple vision encoders" + robot/policy/action (1: H4). 4 "vision foundation models" + fusion + manipulation (5, none). 5 "mixture of vision encoders" (Eagle, MOVE, 2501.06986; MLLM). 6 "encoder combination" (noise). 7 "world action model" + SigLIP/RADIO (0). 8 "multi-encoder" + "vision-language-action" (0). 9 DINOv3 + SigLIP + robot + fusion (0). 10 PID + encoders (none relevant). 11 negative transfer + foundation model + fusion (0). 12 feature fusion + frozen + redundan + encoders (0). 13 "vision encoders" + combination + predict (2605.01325 GW model selection, single models). 14 multi-teacher + teacher selection + vision (0). 15 agglomerative + teachers + interference (0). 16 VLA + DINOv2 + SigLIP + ablation (0). 17 feature concatenation + pretrained + degrade (0). 18 complementarity + pretrained models + ensemble + without training (0). 19 diffusion policy + visual encoders + combin (OpenVLA etc.). 20 latent world model + vision encoder + DINOv3 (0). 21 ti:"multiple vision encoders" (H4). 22 "encoder selection" + multimodal (none). 23 "representation interference" + encoders (none). 24 dominant + vision encoders + fusion + imbalance (none). 25 "pretrained visual representations" + manipulation + combining (none). 26 "multiple visual foundation models" + robot (0).
Caveat: the arXiv API phrase index returned surprisingly few hits (e.g. 9 total for "multiple vision encoders"), so these are weak absence evidence on their own.

Citation checks:
27-28 Semantic Scholar citations, raw JSON: 2610.13024 -> 1 citer (WorldStream). 2507.03262 -> 6 citers (H3, Scope 2510.12974, ViewSparsifier, others unrelated). 2607.28993 (ST-WAM) -> 14 WAM citers incl. liu2026what itself. 2608.17490, 2606.03879, 2610.19825 -> 0 citers indexed. 2609.18041, 2610.29168 -> HTTP 429 (rate limit), UNCHECKED.
29 Full-text citation scan (the strongest check): listed every arXiv paper matching "world action model(s)", "world-action model", video diffusion + policy + robot, video generation + robot + action, posted 2026-10-09 to 2026-11-17 (147 papers after de-duplication), fetched each arxiv.org/html full text (145 had HTML; 2610.18774 and 2610.18568 did not) and grepped for "2610.13024" or its title. Result: zero citers of liu2026what among them (two false-positive regex hits checked by hand). Same scan for DINOv3 together with SigLIP/RADIO found three papers, one relevant (LaLa-World, below).

WebSearch (6): "predicting complementarity of pretrained vision encoders before fusion training pairwise"; "which pairs of vision foundation models are complementary feature fusion study 2026 arXiv"; "robot policy fusing DINOv3 and SigLIP 2 features ablation hurts"; "world action model multiple visual encoders combined channel concatenation latent"; quoted liu2026what title + "follow-up"; "synergy redundancy between frozen encoders predicts fusion gain". Leads opened below.

Plus opened from the file's "not opened" list: SigLino 2512.20157, Can World Models Benefit VLMs 2510.00855.

### Missed hits (per-hit format)

M1. LaLa-World: Scaling Latent World Models with Natural Language Actions. Song, Gu, Park, Nam, et al. 20 Oct 2026. https://arxiv.org/abs/2610.27851 . Read depth: full HTML App. C.5 and Table D.
- Finding: compares frozen DINOv2-S/14, DINOv3-L/16, SigLIP2-So400m/14 and DINOv2-S/14 + DINOv3-L/16 (one predictor receives both and predicts both). "Our encoder ablations suggest that DINOv2-S/14 and DINOv3-L/16 provide complementary information for planning"; the pair "increases the average to 63.0, although improvements are not uniform across benchmarks".
- Pairs or sets: one pair. Before training or fitted: fitted (each configuration trained). Setting: JEPA-style latent world model for planning across ten robot/sim benchmarks (not a video-DiT WAM, not VAE-grid concat). Mechanism: none beyond "complementary information". Cites liu2026what: no. Not in repo.

M2. How Representational Priors Shape Generalization in World Action Models. Chun, Jeong, Kim. 21 Oct 2026. https://arxiv.org/abs/2610.29168 . Read depth: abstract + full-text grep. ALREADY KNOWN in repo (decisions/004, plan-validity review), but the novelty file should name it under Q1.
- Finding: "nuisance orthogonality" of the backbone's frozen representation, measured "in advance of training as a policy", "is associated with stronger robustness to visual variations after WAM training, enabling policy generalization measurable prospectively".
- Single backbones, before training, WAMs. Mechanism: geometric (nuisance suppression). No combinations in text.

M3. Sensorimotor Alignment (S2). Xie, Qian, Lan, et al. 22 Oct 2026. https://arxiv.org/abs/2610.31670 . Read depth: abstract. ALREADY KNOWN in repo.
- Finding: training-free S2 "correlates positively with downstream robot task success across model families" and "can also identify promising ... VLM backbones before costly fine-tuning". Single models, before training, VLA/WAM. No combinations.

M4. Scaling of Wireless Foundation Models via Representation Diversity and Multi-Branch Architectures. Mohamed, Aboulfotouh, Abou-Zeid. 3 Oct 2026. https://arxiv.org/abs/2610.04289 . Read depth: full HTML Sec. IV-C to IV-E.
- Finding: fuses frozen MAE / JEPA / SimCLR encoders; Sec. IV-C "Pairwise Complementarity" enumerates the three pairs ("MAE + SimCLR emerges as the strongest pair overall ... JEPA + SimCLR is consistently the weakest pair"); pairwise CKA, probe weight mass, leave-one-branch-out, and a subspace analysis ("much of the added benefit retained in components orthogonal to the reconstruction representation subspace").
- Pairs: yes. Fitted (probes trained per configuration); CKA computed but not shown to predict pair rank. Setting: wireless signals. Mechanism: correlational (subspace orthogonality, MAE's distinct subspace).

M5. Beyond alignment: synergistic integration is required for multimodal cell foundation models. Richter, Zimmermann, Hall, Theis, Raghavan, Winter, Amini, Crawford. bioRxiv, posted 24 Feb 2026. https://www.biorxiv.org/content/10.64898/2026.02.23.707420v2 . Read depth: abstract only.
- Finding: Synergistic Information Score (PID-based) "quantifies the information gain achievable only through cross-modal interactions" for fusing frozen unimodal experts; "tasks dominated by linear redundancies are sufficiently served by unimodal baselines".
- Pairs of modalities (image + expression), frozen encoders; whether SIS is computed before fusion training: UNCHECKED. Setting: computational biology. Mechanism: theory (alignment objectives collapse to linear redundancy).

M6. SigLino, 2512.20157 (Chaybouti, Narayan, Dahou, et al.; v1 23 Dec 2025). Read depth: abstract + full-text grep. Verifies the file's unopened item: SigLIP2 + DINOv3 multi-teacher distillation; on referring segmentation multi-teacher 54.72 vs DINOv3-only 45.06 vs SigLIP2-only 40.69 (Table 6). Pair, fitted (distillation trained), general vision; not frozen-feature fusion, not robotics.

M7. Can World Models Benefit VLMs for World Dynamics? 2510.00855 (1 Oct 2025). Read depth: full-text grep. Reports Prism-SigLIP-7B vs Prism-DinoSigLIP-7B baseline rows: the fused DINO+SigLIP model is higher on some spatial sub-scores and lower on others (e.g. one VSR subset 48.98 vs 55.10). Incidental mixed help/hurt for a DINO+SigLIP pair in a VLM; no analysis. Not robotics.

M8. What Matters in Designing World Action Models: An Empirical Study. Tang, Wang, Cen, +9. 21 Sep 2026. https://arxiv.org/abs/2609.24048 . Read depth: full HTML Sec. IV-B.
- Eight single visual latents (DINOv3, SAM3, Image-VAE, Video-VAE, V-JEPA, VGGT, DA3, Qwen3-VL); explanation by temporal structure (inter-frame latents better ID, framewise better OOD), supported by action-decodability probes and frame-swap perturbations. Single encoders only, fitted, WAM. Useful as a Q2-style mechanism study for single representations in WAMs. Does not cite liu2026what.
- (Added 2026-12-05, full HTML Sec. III-B, IV-A, IV-B, V.) The attention-structure comparison (Sec. IV-A: Joint vs Uncond, Bidirectional vs Action-to-Video, interventions) is built in the Fast-WAM framework (ref [4], Sec. III-B), so on its video latent (latent not named in the text; Fast-WAM uses the Wan2.2 video VAE, inferred). The latent comparison (Sec. IV-B) is built in a different framework, LDA-1B (ref [10]). The two are never crossed: the future-access result is shown on one latent only. Depth and model size are not varied anywhere; probes read Blocks 0, 7, 15 of a single model; Sec. V calls the study "moderate-scale".
- Companion: Zhou et al. 2609.34981 (Simple-WAM), explicit vs latent WAM, Sec. 4.1 and 6.1: Wan2.2-5B video DiT plus its video VAE only, no vision encoder or non-VAE latent; the only substitutes for future tokens are learnable queries and zeros (Tab. 3b). One size (Wan2.2-5B, 30 + 30 layers per released configs/model/simplewam.yaml); Sec. 7 says larger scale is open.

M9. Lead only: Wong et al. 2025 (ASRU), speech-encoder diversity/complementarity in an MLLM (from CUES ref [15]). UNCHECKED.

Checked and not relevant: Memory Without Curation 2610.14406 (DINOv3 vs SigLIP compared, no mixed configuration), Patch Policy 2607.18236 (DINOv2+SigLIP appears only as the OpenVLA-OFT baseline row), Rethinking MoVE 2501.06986 (MLLM encoder pairs with tiling, fitted), Fusion to Enhance 2509.00664, DBCF 2609.34720 (CLIP+DINOv3 deepfake), Robot Meta-Frames 2611.14365, Reconstruction or Semantics 2605.06388 (single latents), 2605.01325 (single-model selection).

## Part 3. Verdicts

Q1, predicting which frozen-encoder combinations work before or without full training.
Done in nearby fields, at set level or for other kinds of "pair". Set-level, before fusion training: SFDA's rank-based complementarity score (image classification ensembles, frozen features), Agostinelli MS-LEEP/E-LEEP (segmentation ensembles, prediction-level), KAGES (classification/retrieval, label-aware kernel alignment with pairwise cross-terms), CUES (audio-LLM, needs trained single-encoder runs). Pair-level before training: Maniparambil (CKA predicts which vision/text pair aligns, alignment not fusion) and Align4Gen (frequency-complementarity rationale for one DINOv2 + SAM2.1 pair in video diffusion, not a validated predictor). One documented negative: Mustafa's pre-fine-tuning greedy complementarity selection gave no clear benefit. In WAMs, prospective predictors exist only for single backbones (Chun 2610.29168, S2 2610.31670). Narrowest supported claim: no paper found that scores or predicts, before training, which pairs or sets of frozen visual encoders help or hurt when fused into a robot policy, VLA or WAM (speculative absence, scope = the file's 25 searches plus this review's 36 and the 147-paper full-text scan).

Q2, explaining why a combination helps or hurts, with mechanism and evidence.
Done in nearby fields, correlational or theoretical only: KAGES (gain vs finite-sample cost theory, redundancy vs task misalignment), H3 (projector-input rank, proxy PID says pairs are mostly additive), H4 (attention dominance, representational convergence), wireless 2610.04289 (subspace orthogonality), SIS bioRxiv (PID theory). Closest in robotics: 2610.19825's 2x2 input-vs-target encoder factorial over 3 training seeds, explained as an "alignment cost" between feature spaces and a target-governed negative transfer. That is about an input encoder paired with a prediction-target encoder, not two frozen encoders fused as inputs. Narrowest claim: no causal or interventional explanation found for why a pair of frozen visual encoders fused as inputs helps or hurts in a WAM or video-model policy (speculative absence).

Q3, encoder pairings in WAMs / video-model policies since liu2026what, citers, multi-seed replications.
Little, and none replicating liu2026what. Only one citer found (WorldStream, passing mention, unrelated topic); the 147-paper full-text scan of WAM/video-policy papers since 2026-10-09 found no others. Nearby combination results: 2610.19825 (input/target pairings and an added DINOv3 stream, with 3-seed replication of encoder rankings in VLA world modelling), LaLa-World (DINOv2 + DINOv3 pair in a latent world model, helps on average but not uniformly, fitted, single configuration), Flex-pi (cumulative video, +DINO, +pointmap streams in a WAM). liu2026what's own composition results come from one trained checkpoint per combination. Narrowest claim: no multi-training-seed replication of a frozen-encoder PAIR result inside a video-diffusion WAM was found; multi-seed replication of single-encoder rankings in VLA world modelling does exist (2610.19825 App. B.1), so the file's absence claim "Nothing found on seed-to-seed variation of encoder rankings" must be withdrawn.


---

# Part B. Searcher report (superseded where Part A disagrees)

# Novelty search: predicting and explaining which frozen-encoder combinations help (2026-11-18 session)

Method: 25 WebSearch queries (standard mode) plus about 35 WebFetch page opens. Everything below was opened this session. Unless marked "full text", I read only the arXiv abstract page (via a fetch tool that summarises the page; quotes are as returned by it, not re-checked against the PDF). No PDFs or code downloaded. Repo untouched except this file. Skipped as already known: liu2026what (2610.13024), Guo et al. 2605.16864, C-RADIOv4 2601.17237, and the reading-list files (measures: conditional probing, OSBORN 2309.02429, CKA, LEEP, LogME, TransRate, "One does not fit all" 2210.06379, etc.; fusion: Eagle, Cambrian-1, Theia, CoME-VL, SigLino-adjacent RADIO papers, grafting diagnostic 2606.14153, etc.; wam-context: DINO-WM, Fast-WAM, etc.).

Bottom line (labels: verified = page opened this session):
- Q1 PREDICTION: partial precedents exist in other fields, none in world action models or robot policies. Closest: KAGES (2608.17490, frozen encoders, set-level, label-aware, before training, classification), CUES (2609.18041, audio-language, scores a SET from single-encoder profiles, no fusion training), Agostinelli 2111.13011 (ensemble transferability, segmentation). No paper found that predicts which PAIRS of frozen visual encoders help or hurt when concatenated into a video-diffusion/WAM latent grid.
- Q2 EXPLANATION: mechanisms with evidence exist elsewhere (redundancy vs task misalignment with theory in 2608.17490; rank/optimization correlate in 2606.03879; diversity-interference in 2609.18041), all correlational or theoretical, none in a WAM.
- Q3: no paper found that cites liu2026what and tests pairs. 2610.19825 tests mixed encoder pairings (input encoder vs target encoder) in a VLA world-modelling setup, not channel concatenation.

## Hits

### H1. When More Foundation Models Means Less: Diagnosing and Addressing Multi-View Fusion Failure (KAGES)
- Authors: Yibo Liu, Bowen Jiang. Submitted 18 Aug 2026. https://arxiv.org/abs/2608.17490 . Read: abstract page + HTML full text (partial; reference list truncated).
- Finding: "We show that downstream performance is non-monotonic in the number of fused encoders" (abstract); proposes KAGES, greedy ordering of frozen encoders by marginal gain in set-level centred kernel-target alignment.
- Q1: scores one encoder at a time but conditional on the already-chosen set (set-level utility). Label-aware ("training-free but not label-free"). Computed before any downstream classifier is trained. Setting: image classification, retrieval, frozen-LLM fusion. No pair test in the visible text, no robotics.
- Q2: yes, with theory. Two failure types: Type I redundancy ("a new encoder repeats information already captured"), Type II task-model misalignment ("injects task-irrelevant cues"). Gain-vs-cost account: Bayes gain is a conditional mutual information; helps only when gain exceeds finite-sample excess-risk cost; OLS noise-tail theory; empirical peak-then-decline on five datasets. Does not cite liu2026what in the visible text (reference list truncated, so not confirmed).

### H2. Correlation-Guided Encoder Selection for Multi-Encoder Large Audio-Language Models (CUES)
- Authors: Pei-Jun Liao, Hung-Shin Lee, Wenze Ren, Kuo-Hsuan Hung, Hung-yi Lee, Hsin-Min Wang. 16 Sep 2026. https://arxiv.org/abs/2609.18041 . Read: abstract page only.
- Finding: "Rather than a failure to scale, this divergence is consistent with a diversity--interference trade-off."
- Q1: scores a candidate SET via task/category-level Pearson correlation between encoders' performance profiles. Computed from single-encoder evaluations, no fusion training during selection, validated by 5-fold CV on held-out splits. Setting: audio-language models (not vision). Closest pre-training analogue to the user's question.
- Q2: names a diversity-interference trade-off (inverted-U on broad audio tasks, steady decline on text generation). Abstract gives no deeper causal mechanism.

### H3. Beyond Encoder Accumulation: Measuring Encoder Roles in Multi-Encoder VLMs
- Authors: Wei Ding, Yudong Zhang, Ruobing Xie, Xingwu Sun, Jiansheng Chen, Yu Wang. 2 Jun 2026. https://arxiv.org/abs/2606.03879 (HTML v1 also read, full text).
- Finding: "Pairing the two highest-Capacity encoders is suboptimal" (abstract); retrains all 31 subsets of five encoders on Cambrian-1; best pairs combine a high-Capacity anchor with a complement.
- Q1: scores single encoders (Capacity = standalone, Necessity = drop on removal) and pools/pairs. FITTED ON TRAINED MODELS (all 31 subsets retrained; per-encoder pre-projector effective rank measured on retrained checkpoints, full text). So not a pre-training predictor. Setting: VLM, Eagle-X5/Cambrian suite.
- Q2: yes, correlational. Proposed: higher-rank, less-collapsed projector inputs give a better-conditioned optimisation regime at the encoder-projector interface; evidence: singleton rank vs score r = 0.89, partner rank change tracks pair score, pool-level r = 0.67; no intervention; authors say optimiser-level quantities were not measured. Appendix A.7 proxy information decomposition from CKA: shared term largest (about 0.55 to 0.85 of CKA), unique about 0.02 or less, synergy about zero; "pairwise complementarity in Eagle-X5 therefore looks mostly additive rather than strongly synergistic"; caveat: channel-concatenation with a single decoder, CKA-level proxy only. Does not cite liu2026what or any WAM paper (full-text reference list checked).

### H4. Investigating Redundancy in Multimodal LLMs with Multiple Vision Encoders
- Authors: Yizhou Wang, Song Mao, Yang Chen, et al. (11 authors). 2025, ICLR 2026. https://arxiv.org/abs/2507.03262 . Read: abstract page only.
- Finding: challenges the assumption that "diverse pretraining objectives yield complementary visual signals"; "we show this assumption often fails in practice." Masking some encoders gave up to 16% higher accuracy on one task category.
- Q1: single-encoder metrics (Conditional Utilization Rate, Information Gap) from systematic masking of TRAINED models, diagnostic, not pre-training. (A search-engine summary said predicting performance before training is "an open challenge" in this paper; I did not verify that sentence on the page.)
- Q2: observational only (encoders with negative CUR, task-specific specialisation); no mechanism stated on the abstract page. **[CORRECTED in Part A: "no mechanism" is too strong; full text has a speculative conflicting-signals explanation and an attention-KL analysis, see H4 in Part A]**

### H5. A Strong Baseline for Evaluating Vision Encoders in MLLMs (RAVEL) **[CORRECTED in Part A: "CKA-X" is not in the paper; drop it]**
- Authors: Yilin Yang, Jun-Tao Tang, Kengyi Wang, Siyuan Su, Gaoyong Luo, Mingda Chen. 4 Oct 2026. https://arxiv.org/abs/2610.05413 . Read: abstract page only.
- Finding: "RAVEL, a training-free method based on cross-modal nearest-neighbor retrieval" to predict downstream MLLM performance.
- Q1: single encoders, training-free (computed before MLLM training), VLM setting. No pairs on the page. (Search summary says a supervised variant maps CKA to reference encoders + cross-modal compatibility to predicted performance with a gradient-boosted ensemble; that detail not confirmed on the abstract page.) **[CORRECTED in Part A: the "supervised variant / gradient-boosted ensemble" remark is not in the paper (no "gradient" or "boost" in the full text); drop it]**
- Q2: none.

### H6. Transferability Metrics for Selecting Source Model Ensembles
- Authors: Andrea Agostinelli, Jasper Uijlings, Thomas Mensink, Vittorio Ferrari. 2021/2022. https://arxiv.org/abs/2111.13011 . Read: abstract page only.
- Finding: "we aim at predicting performance on the target dataset using a computationally efficient transferability metric"; selected ensembles beat two baselines by 6.0% and 2.5% relative mean IoU over 17 datasets.
- Q1: scores ENSEMBLES (sets) of source models, before fine-tuning each ensemble; semantic segmentation. Whether the metric is computed from frozen features: page does not say. Q2: no mechanism on page.

### H7. Not All Models Are Equal: Predicting Model Transferability in a Self-challenging Fisher Space (SFDA)
- Authors: Wenqi Shao, Xun Zhao, Yixiao Ge, Zhaoyang Zhang, Lei Yang, Xiaogang Wang, Ying Shan, Ping Luo. 2022 (ECCV). https://arxiv.org/abs/2207.03036 . Abstract only.
- Finding: "SFDA can easily select multiple pre-trained models for the model ensemble."
- Q1: scores single models (frozen features, before fine-tuning), claims extension to ensembles; abstract does not say how the set score works. Image classification. Q2: only a diversity rationale (self-challenging on hard examples). (The search-engine summary mentioned a complementarity score; not confirmed on the abstract page.) **[CORRECTED in Part A: SFDA does define a complementarity score (Sec. 4.3, Eq. 8: drop in nuclear norm when a model is masked), now confirmed]**

### H8. Deep Ensembles for Low-Data Transfer Learning
- Authors: Basil Mustafa, Carlos Riquelme, Joan Puigcerver, André Susano Pinto, Daniel Keysers, Neil Houlsby. 2020. https://arxiv.org/abs/2010.06866 . Abstract only.
- Finding: "the nature of pre-training itself is a performant source of diversity."
- Q1: ranks single pretrained models by nearest-neighbour accuracy before fine-tuning; greedy ensemble step then uses validation cross-entropy of FINE-TUNED models. Image classification (VTAB). Q2: brief claim only.

### H9. What Matters for World Modeling in Vision-Language-Action Models?
- Authors: Qisen Ma, Yixiang Chen, Yuan Xu, et al. (13 authors). 14 Oct 2026. https://arxiv.org/abs/2610.19825 (HTML full text partly read).
- Finding: "2D semantic representations offer robust, cross-paradigm gains" and effectiveness "is paradigm-dependent."
- Q3 (closest to our setting): six frozen encoders (ImageVAE, WanVAE, DINOv3, SigLIP, VGGT, V-JEPA 2.1) in four integration paradigms on a VLA. No concatenation of encoders in the visible text. A factorial ablation (Table B.3) pairs an INPUT encoder with a different TARGET encoder: homogeneous pairings were best for WM-MoT, mixed pairings lowered OOD success (e.g. DINOv3 input with V-JEPA 2.1 target 0.6 points below matched; V-JEPA 2.1 input with DINOv3 target 2.9 below matched). Seeds not stated in visible text. **[CORRECTED in Part A: seeds ARE stated: Table B.3 is a 3-seed replication and App. B.1 uses seeds 42, 100, 2024]**
- Q2: partial: "a predictive world model naturally operates within a homogeneous semantic feature space"; "distinct architectures route predictive gradients through different submodules" (appendix). Q1: no predictor. Does not cite 2610.13024 (visible text).

### H10. ST-WAM, OpenWAM, LeWAM, Rethinking Representations (ReWAM), Robust-WAM, AGRA, GeoSem-WAM, RepWAM, ALPS, Flex-pi, ResWAM, Compact Robot Policies (all abstract pages, Q3 context)
None score or predict combinations; none mention liu2026what on the page (no reference lists shown).
- ST-WAM, Wang et al., 31 Jul 2026, https://arxiv.org/abs/2607.28993 : uses frozen DINOv3 plus Wan-VAE latents together (separate branches). "DINOv3 features remain more stable across visual shifts while better preserving task-state distinctions than Wan-VAE latents." Mechanism: pixel-generative supervision mixes state change with task-irrelevant visuals (frame-triplet diagnosis). Explains single-encoder choice, not why a pair helps/hurts.
- OpenWAM, Y. Wang et al., 7 Sep 2026, https://arxiv.org/abs/2609.07398 : controlled design-choice study including visual representation; abstract gives principles ("a sufficiently capable generative backbone and a compact, information-rich latent space"), nothing on pairs. (A search summary claimed "DINOv3 w/ SVAE nearly on par with Wan2.2-VAE"; not verified on the page.)
- LeWAM, Fang et al., 23 Sep 2026, https://arxiv.org/abs/2609.27455 : compares single encoders; "predictive embeddings from JEPA encoders better support action generation". No combinations.
- ReWAM, Jiang et al., 29 Sep 2026, https://arxiv.org/abs/2609.38163 : "neither reconstruction fidelity nor pre-trained perceptual features alone ensure effective policy learning"; representation shaping, not pair scoring.
- Robust-WAM, Yan et al., 6 Aug 2026, https://arxiv.org/abs/2608.05903 : keeps VAE path, adds semantic foresight alignment; argues VAE latents are fragile under visual shift while semantic latents lose generative pretraining.
- AGRA, Qiu et al., 10 Jun 2026, https://arxiv.org/abs/2606.12217 : aligns video-diffusion hidden states to one frozen encoder; mechanism "representation mismatch" with attention analysis and causal interventions (one encoder, not pairs).
- GeoSem-WAM, Ma et al., 2 Jun 2026, https://arxiv.org/abs/2606.03188 ; RepWAM, Wang et al., 11 Jun 2026, https://arxiv.org/abs/2606.13674 ; ResWAM, Fan et al., 14 Nov 2026, https://arxiv.org/abs/2611.19559 (frozen DINOv3 residual target; a feature-rank argument for the residual target, not for pairs); Flex-pi, Yan et al., 11 Aug 2026, https://arxiv.org/abs/2608.10860 (frozen VAE for RGB + pointmaps, DINO semantics as separate stream); ALPS, Liu et al., 21 Oct 2026, https://arxiv.org/abs/2610.30120 (15 encoders compared singly, one new unified encoder); Compact Robot Policies Need Fine-Grained Visual Representations, Chen et al., 6 Oct 2026, https://arxiv.org/abs/2610.08183 (single-encoder ablations on LIBERO).
- Note: a different paper "R^2-WAM: Repair-and-Reject Post-Training for World Action Models" (arXiv 2610.04913) appeared in a search for liu2026what's method name. Titles only, not opened; it is NOT shown to be related.

### H11. Peripheral, opened, not close
- Unbundling Multimodal Vision Encoding (Brown et al., 12 Nov 2026) https://arxiv.org/abs/2611.17334 : no predictor; encoder trained from scratch matches pretrained one. Abstract only.
- What Matters for Cross-Modal Alignment (Sun et al., 15 Nov 2026) https://arxiv.org/abs/2611.20000 : zero-pair alignment of two frozen encoders; shared-subspace variance fraction "predicts whether paired data is needed" **[CORRECTED in Part A: this phrase is not in the paper, so it is not a quote; the abstract says random-matrix theory predicts how many pairs are needed]**; about aligning modalities, not combining encoders. Abstract only.
- Harnessing Frozen Unimodal Encoders for Flexible Multimodal Alignment (Maniparambil et al., CVPR 2025) https://arxiv.org/abs/2409.19425 : CKA-style similarity to select encoder pairs for alignment (vision-text). Abstract does not say how scored; I did not verify the search summary's claim that CKA predicts alignment before training.
- Improving Video Diffusion Transformer Training by Multi-Feature Fusion and Alignment from Self-Supervised Vision Encoders (Lee et al., 2025) https://arxiv.org/abs/2509.09547 : new metric scoring single encoders (discriminability, temporal consistency) for video diffusion alignment; abstract only.
- WorldStream https://arxiv.org/abs/2610.28827 : opened because an API-summary listed it as a citer of 2610.13024; page is unrelated (3D world planner). Treat as noise. **[CORRECTED in Part A: WRONG on the citation point; WorldStream cites 2610.13024 as ref [11] in a list citation in Sec. 1]**

## Seen in search results, NOT opened (do not cite without opening)
SigLino 2512.20157 (SigLIP2+DINOv3 multi-teacher; search summary quoted multi-teacher beating single-teacher, unverified), ACTok (ECCV 2026), GRAFT 2610.02597, RADIOv2.5, FastPID 2509.20840 (modality-competition scheduling), CKA-frozen-encoder-selection GitHub repo (pathology logit fusion), What Matters / DINO-world 2507.19468, SenseFuse 2609.20475, Can World Models Benefit VLMs 2510.00855 (DINO-SigLIP combined vs DINOv2 in a VLM).

## Searches run (25) and outcome
1. predict combinations of frozen vision encoders without training complementarity: found CKA-based alignment papers (H11), RAVEL.
2. multi-encoder VLM encoder selection complementarity before training: found H3, H4, H5, H2.
3. liu2026what 2610.13024: confirmed page exists; no citer list.
4. WAM encoder features concatenated onto VAE latent DINOv3 Wan 2.2: found ST-WAM, OpenWAM, LeWAM, LaWAM; none concatenate.
5. transferability estimation ensemble selection: H6, H7, OSBORN (known).
6. why combining vision encoders hurts mechanism: H3, H4, Cambrian, Scope.
7. multi-teacher distillation teacher selection: only generic KD teacher-selection results (nothing on frozen visual encoders). Found nothing relevant.
8. representation complementarity measure concatenation gain: nothing relevant.
9. robot policy multiple pretrained encoders negative transfer: nothing on pairs.
10. video diffusion policy DINOv3 SigLIP 2 fusion: nothing on pairs.
11. citing liu2026what, helps/hurts: GeoSem-WAM, Awesome-World-Model list, no citers with pair studies.
12. feature concatenation foundation models redundancy: H1.
13. VLA SigLIP DINOv2 fusion ablation: OpenVLA (known), grafting diagnostic (known).
14. model soup / ensemble diversity predicts gain: soups, H8 (no pretraining-representation predictor).
15. WAM representation alignment encoder choice: H10 items.
16. multi-encoder fusion hurts gradient conflict: generic multimodal gradient papers (modality competition, already in reading list), H1.
17. "What Visual Representations..." cited: RepWAM, ReWAM, Awesome lists; not confirmed citers.
18. WAM frozen encoder concat DINOv3 SigLIP LIBERO: H9, ALPS, Flex-pi, ResWAM, MiniWAM (not opened).
19. CKA predicts encoder pairs fusion robot: H1, Maniparambil; no robot study.
20. multi-seed replication encoder choice robot policy: nothing relevant (absence). Nothing found on seed-to-seed variation of encoder rankings. **[CORRECTED in Part A: the absence claim is withdrawn; 2610.19825 App. B.1 has three-seed results (see line 12)]**
21. multiple VFMs fused into video diffusion world model: DINO-world, SigLino, 2509.09547.
22. information-theoretic complementarity (PID) of encoders: H3 appendix is the only encoder-pair hit.
23. agglomerative multi-teacher which combination helps: SigLino/RADIO/ACTok; no predictive study found.
24. proxy PID CKA encoder pairs: located in H3 (confirmed full text).
25. R2-WAM follow-ups: no encoder-pair follow-up found.
Also: Semantic Scholar citations endpoint for 2610.13024 via the fetch tool returned a single citer (WorldStream, unrelated); this was passed through a summarising tool so it is weak evidence. A full citation check was NOT done (no Google Scholar / arXiv full-text search).

## Absence claims supportable by these searches (scope: the 25 queries above, arXiv/web, to 2026-11-17)
- Not found: any pre-training score predicting which PAIRS of frozen visual encoders help or hurt when concatenated, in WAMs or robot policies.
- Not found: a multi-seed replication of encoder-pairing results in WAMs.
- Not found: a paper citing liu2026what that tests encoder pairs.
- Caveat: most pages read at abstract level; absence claims for specific method details inside bodies are weaker.


---

# Part C. Extra leads from planning's blind search (2026-11-18, not re-checked by the literature reviewer)

Quotes below are planning's, relayed by message. Source record: planning's scratch file novelty-lead-blind-2026-11-18.md (not in the repo). Planning corrected its list afterwards: only M2-REPA and "PixelDense" are new; the three items marked "already covered" below were in the earlier repo lists or in Part B. Treat as leads until a reviewer opens each link. Planning's verdicts agree with Part A on all three questions.

- 2605.01896v2, Xiao et al., "Divide and Conquer: Decoupled Representation Alignment for Multimodal World Models" (M2-REPA). Planning read the HTML: "naively applying multiple foundation models simultaneously to existing REPA frameworks leads to feature conflicts that hinder training optimization, yielding negligible benefits (Tab. 1)"; DINOv2 + DepthAnythingV2 combined gives "marginal gains or even slight degradation compared to individual usage". RGB-depth video generation, alignment loss, no robot actions. Q2: a conflict claim for two foundation models in a video world model, asserted and engineered around, not tested as a mechanism (planning's reading).
- (already covered, earlier lists) 2203.12221, Huang et al., "Modality Competition" (ICML 2022 per search listing). Theory for why a jointly trained multi-stream network can be worse than the best single stream. Abstract only. Q2, neighbouring theory.
- (already covered) 2309.02429 (OSBORN, ICCV 2023 per listing): ensemble transferability score with a "cohesiveness" term between source models. Abstract only. Q1, set-level, before fine-tuning. Already in the repo reading list (measures, rank 4).
- (already covered) 2606.14153, Zeng and She: encoder winners do not transfer across VLA backbone scale; "seed-sensitive near-tie band", 2 to 3 seeds per cell. Abstract only. Already in the repo (fusion 4). Relevant to the Q3 seed point.
- "PixelDense": unverified, from a search summary only, no arXiv ID (flat sum of four teachers below the best single teacher; separate streams with an orthogonality penalty).
- Extra quotes for H3 (Ding et al. 2606.03879), from planning: discussion proposes estimating Capacity, Necessity and rank dynamics "with minimal retraining—for instance via lightweight surrogates from pretrained encoders' pre-projector geometry (mutual rank, CKA, PID)". App. A.8: "Findings are calibrated to channel-concatenation fusion, the Vicuna-7B decoder, and a single five-encoder pool". (Not checked by the reviewer; the reviewer did read 2606.03879 in full text, so quick to verify.)
- Corrections planning made to its own record: it had said 2610.19825 had no combination result (weak grep; Part A is right), and that no validated before-training pair or set score exists in any field (too strong given KAGES and SFDA).
