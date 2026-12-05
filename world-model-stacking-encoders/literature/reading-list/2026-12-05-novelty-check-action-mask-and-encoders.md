# Novelty check: action attention to imagined future, encoder-feature prediction, and encoder pairs in world action models (literature lead, 2026-12-05)

**Status:** leads, not citations (the user has read none of these). Requested by planning (-vis-planning) on the user's word "check if anyone else has already done what we are trying recently". Goes to main by PR with a fact-check reviewer before anything cites it.
**Labels:** *verified* = read in the arXiv HTML full text this session (text only; figures and tables drawn as images not seen); *abstract-only* = only the abstract part of the HTML read; *speculative* = my inference.
**What "ours" is (from planning):** (1) in Fast-WAM's joint model (8 of 30 layers), frozen DINOv3 / C-RADIOv4 features concatenated onto the VAE grid (as in liu2026what, 2610.13024) scored well below no-encoder on clean LIBERO; with the action tokens limited to the current frame (Fast-WAM's base mask) retrained encoder models were level with no-encoder (one run each). (2) Decision 006: why some pairs help and others hurt.

## Verdict in one paragraph
Nobody I found has done our exact experiment (same model, encoder channels on the VAE grid, two action masks compared). But the *mask half* is well covered in 2026: several papers vary what the action part may read of the imagined future and report effects, and the direction differs by benchmark (reading the future hurts in-distribution and helps under shift, in the closest study). On the *encoder half*, one paper (Phoenix) shows a DINOv3 feature channel next to the VAE scoring below VAE alone, and one (DreamWAM) states our suspected mechanism as a design reason without testing it. Nothing explains why a specific encoder *pair* helps or hurts beyond liu2026what.

## (a) Varying what the action part may read (current frame vs imagined future): FOUND SOMETHING CLOSE
Closest first.

1. **What Matters in Designing World Action Models: An Empirical Study**, arXiv 2609.24048 (verified, Sec. I intro, Sec. IV-A, IV-B).
   - Compares six video-action attention structures. Matched pairs (Joint vs Uncond; Bidirectional vs Action-to-Video) differ only in whether action tokens can read the generated future video. Sec. IV-A: "On the full LIBERO-Plus OOD benchmark, the route-enabled variants outperform their matched controls by 16.14% and 14.93%, whereas the same route-enabled variants underperform their controls by 2.33% and 4.00% on ID RoboCasa-GR1." Their summary: future-video access is "associated with improved OOD performance but not with ID gains".
   - Takeaway 1.1 (Sec. IV-A): corrupting future *content* with noise "changes action predictions by less than 1%", reversing the *temporal order* hurts much more; "policies rely primarily on the temporal organization of generated futures, not their exact content". This resembles our "replace the future with noise changes little" test.
   - Intro bullet: "in ID setting, however, auxiliary world modeling objectives generally degrade performance".
   - Sec. IV-B: eight latent types compared one at a time (DINOv3, SAM3, VGGT, V-JEPA, VAE...); framewise latents (including DINOv3) did better OOD, inter-frame ones better ID.
   - **Differs from ours:** one latent per model, no encoder-on-VAE concatenation, benchmark is RoboCasa-GR1 (ID) and LIBERO-Plus (OOD), not clean LIBERO; no claim about encoders making the imagined future worse.
2. **What Makes World Action Models Generalize? Test-Time Future Modeling**, arXiv 2609.34981 (verified, Sec. 4.2, 4.3, Table 1).
   - "Explicit" (action reads the future tokens) vs "latent" (Fast-WAM style). In-distribution LIBERO 97.75 vs 96.85 (comparable); LIBERO-Plus 67.72 vs 53.75; Sec. 4.3: running the video expert once with a fully noised future recovers nearly all of the gain.
   - **Differs:** no encoder features; sign is opposite to ours for the mask (reading even a noised future helps under shift); clean LIBERO shows no harm from reading it.
3. **iWAM**, arXiv 2611.33141 (verified, Sec. 4, Tables 2 and 3). FastWAM-style (current observation only) vs IDM-style (action conditioned on imagined future): DROID unseen tasks 9.2% vs 96.7% in simulation; LIBERO-PRO gap small (44.5 vs 51.6 averaged, joint training). "In-distribution" gap 0.9% relative. **Differs:** no encoders; backbone Wan2.2-5B like ours.
4. **Understanding and Mitigating the Video-Action Generalization Gap via Temporal Ratio**, arXiv 2607.08127 (verified, Sec. 1). Defines Temporal Ratio, "the attention mass assigned by the action head to future latent frames relative to the anchored current frame", reports it predicts compositional generalization and varies with task phase. A measurement tool we could reuse; not a mask intervention. No encoders.
5. **Utility-WAM**, arXiv 2610.39367 (abstract-only). Compares future-conditioned and future-free paths of one checkpoint: +0.8 LIBERO, -0.8 RoboTwin average, but "future-induced negative transfer" on precision tasks (up to 54 points on one task). Body not read. No encoders.
6. **DINO-WAM**, arXiv 2611.41489 (verified, Sec. 4.3 "Effect of Action-World Attention", Fig. 3). Structured mask that keeps predicted DINOv2 future features from being read by the action vs an unmasked joint variant: LIBERO average 97.6 (masked), 95.7 (joint), 94.2 (action-only). Text: "future-feature prediction is most effective when used as an auxiliary training signal". This is the nearest match to "mask removes harm of predicted features". **Differs:** features are *predicted targets*, not encoder channels fused on the VAE grid; DINOv2 only; clean LIBERO, one setup.
7. **MT-WAM**, arXiv 2609.21474 (verified, Sec. IV-C1). Letting action queries attend to the visual-feature-stream tokens lowers LIBERO-Plus overall from 73.7% to 70.9%; removing that stream lowers it to 68.8%. Same pattern as DINO-WAM: feature stream helps through training, hurts if the action reads it.
8. **SeGo-WAM**, arXiv 2611.35609 (verified: abstract and conclusion; ablation tables not read). Attention "visibility mask" limits the action expert to DINOv3 and depth latents; "exposing RGB latents to the action expert degrades performance, particularly under distribution shift". Cites liu2026what. **Differs:** masks by stream, not by frame; encoders are in the action path.

**Not found:** any paper that retrains *with encoder channels fused to the VAE grid* under two action masks and compares them (our experiment), or that reports encoder models falling to no-encoder level once action sees only the current frame.

## (b) Predicting or denoising semantic features hurts the future or the actions: FOUND SOMETHING PARTLY CLOSE
- DINO-WAM Fig. 3/4 (above): joint generation of DINOv2 features is worse than masked; residual targets "substantially degrade the joint-generation variant, reducing its performance below the action-only baseline" (Sec. 4.3, verified).
- MT-WAM Sec. IV-C1 (above): action attending to feature tokens hurts.
- **Phoenix**, arXiv 2611.24938 (verified, Sec. 4.3 Q1, Table 5). Appearance VAE kept, an encoder's features compressed to 48 channels and predicted alongside, post-trained without pretraining, LIBERO-Plus total: VAE only 76.9; with DINOv3 74.4; with V-JEPA 2.1-L 83.2; with VGGT 78.3. So DINOv3 next to the VAE is below VAE-only here, other encoders help. This is the same direction as liu2026what's harmful encoder, from another group. No explanation is given for DINOv3 in the passages I read; seeds not stated in what I read. (Differs: PCA-compressed, own model, LIBERO-Plus not clean LIBERO.)
- **DreamWAM**, arXiv 2608.04996 (verified, Method, "Gated residual modeling"): "Concatenating them as additional denoising channels would expose the entire VideoDiT stream to target statistics defined by external encoders ... can therefore interfere with the video-generation prior inherited from pretraining." That is a design rationale close to our "feature channels crowd out" candidate. I did not find an ablation testing concatenation against their gated branch (regex search of the HTML; not a full read). It cites DreamWorld.
- Reconstruction or Semantics?, arXiv 2605.06388 (verified, Sec. 4.5): semantic latents "miss geometry and contact", reconstruction latents hallucinate task semantics; world-model setting, each encoder alone.
- **Not found:** a paper showing that denoising semantic features degrades the *predicted future frames* and that this is what hurts the action.

## (c) Why combining two encoders helps or hurts in a WAM/VLA: NOTHING FOUND beyond liu2026what
- Looked for: multi-encoder fusion in world models, WAMs, VLAs, complementarity/redundancy (arXiv API queries; see search log). Phoenix Table 5 and DINO-WAM Table 4 (verified; DINOv2 97.6 vs SigLIP 95.0 vs V-JEPA 2 93.8 under the mask, gap narrower under joint generation) compare encoders one at a time, not pairs. 2609.24048 Sec. IV-B compares eight single latents.
- The earlier 2026-11-18 novelty note (Part A, reviewer) still stands for VLA-side multi-encoder papers; I did not re-run that part.

## (d) Citers of liu2026what and Fast-WAM
- liu2026what (2610.13024): Semantic Scholar lists three citers today (SeGo-WAM 2611.35609, Phoenix 2611.24938, WorldStream 2610.28827). A full-text scan of 77 HTML papers (2026 WAM papers from my searches) found only Phoenix by id or title. SeGo-WAM cites it as "R2-WAM (Liu et al., 2026a), which compares external visual representations" (Related Work, verified). Phoenix Sec. 2 lists it among "concurrent studies [that] examine ... integration of external representations" (verified). Neither tests our questions. S2 may lag arXiv.
- Fast-WAM (2603.16666): Semantic Scholar lists about 660 citers; I screened titles and read the ones above. Those that probe (a) are items 1 to 8.
- WorldStream passing mention was already recorded in the 2026-11-18 note.

## Does the DreamWorld note (2026-11-27) change?
No fact in it changes. Two new papers build on DreamWorld: DreamWAM (2608.04996, rationale above) and Phoenix (2611.24938, cites it; passage not read).

## What I could not check
- Figures and image tables in every paper. Utility-WAM body, ProWAM, ForeWAM, FRED, ARPS, RelayWAM, Robust-WAM, GeoSem-WAM, UniFlowWAM and about 200 other Fast-WAM citers were not read in full (titles or abstract only).
- Whether seeds or repeat runs exist behind the tables quoted; I did not look.
- No PDF or paywalled papers were needed; all read from arXiv HTML. No AI summaries used.
- Search was arXiv API keyword queries (about 32), Semantic Scholar citer lists for 3 papers, and title screening. Absence claims above are limited to that.

## Flag for the user to read herself or himself (leads only)
2609.24048 Sec. IV-A (the matched route-enabled pairs); 2611.41489 Sec. 4.3 (masked vs joint); 2611.24938 Table 5 (DINOv3 below VAE-only).
