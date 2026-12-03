# Full-depth sizing check (30 of 30 layers)

A short, capped check of what one training run of the pretrained-start world action model costs at the paper's full depth: Fast-WAM's joint model with all 30 Wan 2.2 TI2V-5B layers, measured on one large rented card for a handful of training steps on real cached LIBERO batches, under the current precision recipe, plus memory at inference time. It produces a cost, a run length and a list of cards that fit, not a research finding. Design in `PLAN.md`.

Status (2026-12-03): run fd-run1 done on one Modal H200 (PR #128); details, labels and every number in `LOG.md` (2026-12-03 entries), raw files in `results/fd-run1/` (main checkout, not in git).

## Results (fd-run1, 2026-12-03)

- **Training, route A, all 30 layers, configs none and dinov3 (measured):** even a micro-batch of 1 peaks at about 124 GB on the 150 GB H200. By the PLAN's 0.9 rule (135.1 GB) only micro-batches 1 and 2 fit; 4 and 8 ran but sit above the line; 16 ran out of memory. At micro-batch 2 an optimizer step of 128 samples takes about 16.9 s (none) and 16.5 s (dinov3); at 4 about 8.35 s.
- **What a full run would take (speculative arithmetic, 21,696 steps as stage 2, checkpoint writes left out):** about 101 h on one H200 at micro-batch 2 (about $578 at the 2026-12-03 rates), about 50 h at 4 and about 32 h at 8 (derived step time), the last two above the 0.9 rule. Route A at this depth does not fit an 80 GB or 48 GB card as it is.
- **Inference (measured, random weights):** one policy call takes about 0.23 to 0.27 s at batch 1 on the CUDA-graph path, needing about 36 to 41 GiB with fp32 weights and about 13 to 18 GiB with bf16 weights.
- **Cost of the check:** $1.82 itemized, covered by Modal's Starter credit.
