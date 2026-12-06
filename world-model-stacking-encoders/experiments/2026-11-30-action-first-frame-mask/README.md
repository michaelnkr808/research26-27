# Action first-frame mask (diagnostic, stacking encoders)

**Question:** when the action tokens may attend only to the current video frame, as in Fast-WAM's base model, do the DINOv3 and C-RADIOv4 single-encoder models still score below the no-encoder model on clean LIBERO?

**Status (2026-12-06):** all three training runs done; all nine clean LIBERO passes and all nine LIBERO-Plus passes (three checkpoints, 30,090 rollouts each, none missing) collected and read. Clean: validity gate passed, DINOv3 and C-RADIOv4 both "closes", clean case 1 (`LOG.md` 2026-12-04T10:14Z). LIBERO-Plus: both encoder models above the no-encoder model in every pass (three-pass means 59.38 and 62.12 against 54.94; under the old joint mask they were 41.74 and 44.61 against 50.83), both "closes" with no "passes disagree", so case L1 (lead's reading, second count in `LOG.md` 2026-12-06T21:00Z). One training seed each: a lead, not a finding. The pair is being retrained under the mask (`../2026-12-04-first-frame-mask-pair`). No Job of this experiment remains on Nautilus.

See `PLAN.md` for the design, the reading rule fixed before any run, and the hand-off.
