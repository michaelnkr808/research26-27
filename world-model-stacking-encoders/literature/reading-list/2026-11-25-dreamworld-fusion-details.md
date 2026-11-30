# DreamWorld (Tan et al., 2026), arXiv 2603.00466: fusion details (literature lead, 2026-11-25)

**Status:** a lead, not a citation (the user has not read it). Read by the literature lead in the arXiv HTML full text on 2026-11-25 (section names, no page numbers). Requested by planning (-68) for the channel-wise concatenation questions in experiments/2026-11-15-pretrained-start-pairings/PLAN.md rows 1-10. Goes to main by PR #103; a fact-check reviewer passed it with the fixes made in follow-up commits. Still a lead until the user has read it.

**What the paper is:** text-to-video on Wan2.1-T2V-1.3B (LoRA, 2,000 steps, 32k WISA videos, 480x832, 81 frames); three sources (RAFT optical flow as RGB through the Wan VAE, DINOv2, VGGT); no robot actions. liu2026what says its channel-wise design follows it (App. B.2).

| Item | DreamWorld says | Where |
|---|---|---|
| Checkpoints | DINOv2 and VGGT named, no sizes | Sec 3.1, 4.1 |
| Encoder input resolution | not stated | |
| Resize to VAE grid | "spatially interpolated and temporally pooled"; method not stated | Sec 3.2 |
| Time matching | "temporally pooled", not detailed; flow stream goes through the Wan VAE | Sec 3.2, App. B |
| Normalization | scalar mean and std over all dimensions, eps 1e-6 (Eq 5), then PCA to 8 channels for DINOv2 and VGGT. Flow: App. B says it is rendered as RGB and encoded by the frozen Wan VAE (16 channels, no PCA), total input 48 channels (16 VAE + 16 flow + 8 + 8); Sec 3.2 lists z_temporal among the PCA outputs, so the paper contradicts itself | Sec 3.2, App. B ("Feature Extraction and Alignment"), Sec 4.4 |
| Widened projections | W_in+ = [W_in, 0], new weights zero (Eq 7); output expanded symmetrically (Eq 8) | Sec 3.3, App. B |
| Loss | L_vae + sum of annealed feature terms (Eq 9), cosine anneal from 0.2 to 0 (Eq 10), "Consistent Constraint Annealing"; MSE axes not stated | Sec 3.3 |
| Order | [z_vae, z_temporal, z_semantic, z_spatial] (Eq 6, 7) | Sec 3.2, 3.3 |
| Features-only variant | none found; z_vae always kept | |
| Code | abstract: "Code is available at Github"; link https://github.com/ABU121111/DreamWorld (HTTP 200 on a header check, repo read later, see "Code read" below) | abstract |

**Quotes:** Sec 3.2 "Raw video foundation model (VFM) outputs are spatially interpolated and temporally pooled to align with the latent dimensions." Eq 5 normalization "where mu and sigma are the scalar mean and standard deviation across all dimensions". Sec 3.3 "The weights corresponding to Z_world are initialized to zero, ensuring that the initial model behavior exactly matches the original pre-trained Wan2.1." Sec 3.3 CCA "gradually relaxes these weights to zero". Sec 4.4: PCA dimension 8 best; higher "complicates the joint feature integration".

**Why it matters for us (my reading, speculative):** DreamWorld compresses each source to 8 channels by PCA and anneals the feature loss to zero; in App. D Table E.1 the "Fixed World-Loss Weight" row (80.76 / 67.85 / 78.19) scores about half a point below the "No World Loss (Baseline)" row (81.26 / 68.47 / 78.71). That baseline row is identical to the plain fine-tuned Wan2.1-T2V-1.3B(FT.) row of Table 1, so it is the fine-tuned model without world features, not features concatenated with the loss off. Single run, no seeds stated. The paper's own text cites "Table E.2" for this comparison, but E.2 is the guidance-configuration table. liu2026what does not mention PCA or annealing for channel-wise concatenation, so our wide, unannealed, weight-1 feature loss may differ from both papers.

**Not found:** a variant that predicts encoder features with the VAE latents removed, in DreamWorld or liu2026what (text search only; figures are images).

## Code read (2026-11-25, user's yes in the literature window)
Repo https://github.com/ABU121111/DreamWorld, shallow clone read in the scratchpad, nothing run. Not checked: that it is the version behind the paper's numbers.
- Checkpoints: DINOv2 ViT-B/14 with registers (ckpt/dinov2_vitb14_reg4_pretrain.pth); VGGT last aggregated-token layer minus 5 leading tokens; RAFT raft-things.
- Input size: DINOv2 840x1456 (grid 60x104, equal to the VAE grid, so no spatial resize); VGGT 420x728 (grid 30x52, bilinear upsample to 60x104, no antialias).
- Time: frame 0 kept, other 80 frames averaged in groups of 4, 21 latent steps.
- Normalization: DINOv2 per-channel z-score from PCA stats, pre-fitted PCA to 8, then per-video per-channel standardisation; VGGT per-video per-channel standardisation. The paper's Eq 5 says one scalar mean and std; the code does not match that sentence. PCA for VGGT not located.
- Init: new weights and biases zero in both input and output projections.
- Loss: each term is (weight x squared error).mean() in finetune/trainer/sft_trainer/trainer.py lines 464-467, where weight is a per-sample timestep weight from utils.prepare_loss_weights, broadcast over elements (shared by all four terms; its definition was not opened); total = vae + w*(dino + vggt + flow), same w for all, w = 0.2 * cosine from 1 to 0 over training.
- Order: code is [VAE, DINO, VGGT, flow]; paper Eq 6 lists [flow, DINO, VGGT].
