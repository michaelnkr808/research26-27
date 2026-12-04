# Experiment log: encoder check

Step-by-step record (code reads, builds, rentals, errors, exact numbers). Append-only, newest at the bottom. The direction's `../../LOG.md` keeps short summaries that point here. Entry template: `_standards/04-documentation.md`.

## 2026-12-03 [agent, hear-experiment] (PLAN drafted; the two encoders' code read; nothing run)
**Asked by** the planning lead, 2026-12-03: whether the released weights and code give per-frame encoder features before the language model, for MiDashengLM-Spatial and Spatial-AST, then a draft PLAN by pull request. No rental, no run, no weights.
**Read.** MiDashengLM-Spatial: `config.json`, `configuration_midashenglm_spatial.py`, `modeling_midashenglm_spatial.py`, `processing_midashenglm_spatial.py`, `spatial_audio_encoder.py`, `preprocessor_config.json`, `model.safetensors.index.json` fetched from Hugging Face at revision bc0ee48469f2e46925abfc8d4e1abb0534fabda4 into the scratchpad (code and config only, no weights); the six hashed files match the bring-up's `config.yaml` pins. Spatial-AST: `README.md`, `LICENSE`, `spatial_ast.py`, `utils/stft.py`, `data/dataset.py`, `scripts/inf.sh` at a5638035e9a4dd3da3d4a23873af719062710586; the checkpoint's dataset `zhisheng01/SpatialAudio` read through the Hugging Face API (revision c531a88b8334182d463ab013db420c02eb907036, `gated: false`, `SpatialAST/finetuned.pth` listed). What they show is in `PLAN.md`, "What the two encoders give". Sent to the planning lead the same day.
**Read-out precedent:** the literature specialist's note (PR #139), taken into `PLAN.md` section 5.
**Not done.** The owner's answers; code; the Mac dry pass; any rental.
