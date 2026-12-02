# Full-depth sizing check (30 of 30 layers)

A short, capped check of what one training run of the pretrained-start world action model costs at the paper's full depth: Fast-WAM's joint model with all 30 Wan 2.2 TI2V-5B layers, measured on one large rented card for a handful of training steps on real cached LIBERO batches, under the current precision recipe and under half-precision weights. It produces a cost, a run length and a list of cards that fit, not a research finding. Design in `PLAN.md`.

Status (2026-12-02): design only. No code, no run, no result.
