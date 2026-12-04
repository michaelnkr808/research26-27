# Action first-frame mask (diagnostic, stacking encoders)

**Question:** when the action tokens may attend only to the current video frame, as in Fast-WAM's base model, do the DINOv3 and C-RADIOv4 single-encoder models still score below the no-encoder model on clean LIBERO?

**Status (2026-12-04):** all three training runs done; all nine clean LIBERO passes collected and read. Validity gate passed (no-encoder three-pass mean 90.38, bar 90.0); DINOv3 and C-RADIOv4 both "closes" under the PLAN's reading rule (three-pass means 90.52 and 91.43, against 90.38 for the no-encoder model; their old seed 41 gaps were 6.85 and 15.90 points), so clean case 1 (lead's reading, second count in `LOG.md` 2026-12-04T10:20Z). One training seed each: a lead, not a finding. LIBERO-Plus for the three checkpoints running on Nautilus (PLAN Amendments 2026-12-03/04).

See `PLAN.md` for the design, the reading rule fixed before any run, and the hand-off.
