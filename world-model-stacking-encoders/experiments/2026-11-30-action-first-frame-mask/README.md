# Action first-frame mask (diagnostic, stacking encoders)

**Question:** when the action tokens may attend only to the current video frame, as in Fast-WAM's base model, do the DINOv3 and C-RADIOv4 single-encoder models still score below the no-encoder model on clean LIBERO?

**Status (2026-11-30):** switch code and job files in review (PR); done checks (i) to (iii) passed on the Mac (`LOG.md`); no Job yet.

See `PLAN.md` for the design, the reading rule fixed before any run, and the hand-off.
