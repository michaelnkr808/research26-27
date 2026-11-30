# Experiment log: scene generator (three scenarios, 10 s)

Step-by-step record of running this experiment (rentals, errors, reruns, exact numbers). Append-only, newest at the bottom. The direction's `../../LOG.md` keeps short summaries that point here. Entry template: `_standards/04-documentation.md`.


## 2026-11-30 [agent, lead, experiment] (listen-v1: 12 scenes rendered, 0 errors; instance destroyed; idle wait far over the quote)
**Approvals.** Clips: the lead's "yeah that sounds fine on the literature picking", relayed by planning (PLAN amendment 2026-11-30). Rental: the user's "yes go for it" in this window after the quote below. Render: the user's "go for it" in this window after the place-only look (RUN.md step 5 stop).

**Compute (Vast.ai, HEAR Lab account checked).** Quoted: offer 59601940, GTX 1080 (render is CPU only), Germany, 8 cores, 64 GB RAM, reliability 0.9982, 0.0465 USD/h, "about an hour, roughly 5 cents, stop at two hours regardless". That offer was gone at create; offer 56474788 was rented instead: GTX 1070, New Zealand, machine 154405, 28 cores (Xeon E5-2680 v4), 31 GB RAM, 30 GB disk used of the overlay, reliability 0.9962, 0.0485 USD/h offer, 0.0578 USD/h with disk (dph_total). Instance 63294019, created 2026-11-30T08:51:43Z, destroyed 19:42:59Z: 10.85 h, 0.63 USD by the hourly rate. Credit 241.329 just after create, 240.702 just before destroy, 240.699 20 s after: 0.63 USD by the credit read. **Deviation:** the quote said about 1 h and a stop at 2 h. Setup and the dry run took about 25 min; the instance then waited idle about 10 h for the place-only look (the RUN.md stop), which this session could not act on between turns. It was not stopped at 2 h. Cost is about 12 times the quote, still under 1 USD. No instances remain.

**Code.** hear-lab-scene-generator at 25730d2 (REPO_COMMIT=25730d2), by `git archive`.

**Steps, in order.**
1. SSH key attached to the instance (team account has none saved).
2. Setup (`setup-scenegen.sh`, RUN.md steps 3a to 4): started 08:54:04Z. Miniconda py311_26.9.4-1 hash OK, Python 3.11.18, RLR commit 4fd446b and library hash OK, ldd OK, HRTF size and hash OK, 6 clip hashes listed in `env/clips.sha256`; unit tests 27 OK; 40 of 40 scene files (first 20 of the frozen order, `env/scenes-first20.txt`); token removed, no token file left.
3. Place-only dry run: exit 0, 12 of 12 scenes placed, about 27 s. Copied to the main checkout `results/listen-v1/place-only/`; nothing committable. The six top-down pictures were looked at (paths and sources in open space; in c_same_class-00 one source sits behind a wall line on the flattened map, accepted by the line-of-sight check, likely through a doorway; some paths cross low boxes on the flat map). Shown to the user, who said "go for it".
4. Render (`--workers 6`, 19:39:13Z): preflight 8 of 8 PASS (ITD +0.726 ms left, -0.726 ms right after the move, at headings 0, 90, 180, 270). Placements identical to the dry run (same scenes, tries and clips; b_cross-00 skipped 0757_840087, no valid listener pose). Exit 0, 12 rendered, 0 pair errors, wall 69.0 s (placement phase 25.0 s). Per pair: a_gap-00 26.5 s, a_gap-01 20.0 s, b_cross-00 33.3 s, b_cross-01 44.0 s, c_same_class-00 2.8 s, c_same_class-01 3.1 s.
5. Clips per pair: a_gap-00 telephone (listening_only); a_gap-01 vacuum; b_cross-00 telephone + vacuum; b_cross-01 vacuum + ls_251; c_same_class-00 hard 3 speech, control vacuum + ls_1272 + telephone; c_same_class-01 hard 3 speech, control vacuum + alarm + ls_251.
6. Interval checks (`scenes.jsonl`): dry signal outside its intervals 0.0 in every track; a_gap silent stretch after the first 0.5 s at -72 dB (a_gap-00) and -70 dB (a_gap-01) relative to the sounding level; c_same_class silent stretches -64 to -79 dB (the -305 to -312 dB values are tracks silent from the start).
7. Levels: files are 32-bit float, 44.1 kHz, 10 s, as PLAN section "mixing" sets (nothing renormalised, nothing clips in storage). Peaks are above full scale: two-ear files 1.83 to 3.19, one-channel 0.92 to 2.73 (measured on the Mac). A normal player will clip these on playback. Raised with the lead; no listening copies made yet.
8. Manifest on the machine (119 entries), rsync to the main checkout `results/listen-v1/`, `make_manifest.py --check`: "manifest OK". Token files absent before destroy.
9. Committed the 32 allow-listed files (manifest, 5 gen records, 12 ground truth, 6 tracks, 8 env); secrets scan clean. Local only: `gen/clips/` (24 wav), `gen/topdown/` (6 png), `gen/local/`, logs, `place-only/`, `inputs/`.

**Still owed.** The rentals ledger `hear-lab/compute/vastai-rentals.csv` (not on this branch) for this and the bringup-v2 rental.

**Next step.** The lead listens to `results/listen-v1/gen/clips/*.wav` (after a decision on playback level) and looks at `gen/topdown/*.png`.

**Listening copies (2026-11-30, after the entry above; planning's yes).** Made on the Mac from `results/listen-v1/gen/clips/*.wav` into `results/listen-v1-listening-copies/` (local only, ignored by `results/.gitignore`; a sibling of the run folder so the run's manifest check stays "manifest OK"). One shared gain for all 24 files: x 0.279659 (-11.07 dB), so the batch's loudest peak (3.186921, b_cross-00-hard two-ear) sits at -1 dBFS; 16-bit PCM, 44.1 kHz, no clipping. Names end in `_LISTENING-COPY_16bit.wav`; `GAIN.txt` there records the same. The renders and the run manifest are unchanged. RUN.md step 5 now says to destroy the instance during the lead's look and rent again for the render.
