Week of the 2026-12-10 PI meeting: the update since 2026-12-03. Prepared 2026-12-05 for planning (due 2026-12-08). In the deck since 2026-12-08 (slides 41 to 51).
Each picture is padded onto a white 1920 x 1080 canvas; the slide's text box sits in the white strip under it. Lines and notes: SLIDES.md.

Pictures, by proposed slide (the 12/03 section ends at slide 40)
  42 plan, four parts                 01_plan_four_parts.png
  43 Part 1 result                    02_encoder_check_taps.png
  44 what Part 1 does not show        03_encoder_check_limits.png
  45 simulator finding                04_render_cue_out_of_sight.png
  46, 47 reserved (timed training step, per-step encoder check): no picture yet
  48 open decisions                   05_open_decisions.png
Script: src/make_update_figures_1210.py (vis-aria-depth venv python, output folder as the argument).

Numbers (all read from origin/main files on 2026-12-05, none recomputed):
02: experiments/2026-12-03-encoder-check/README.md "Results (main-v1)" items 1 to 3 and 5. R1 set A (unseen rooms, unseen clips, 300 scenes, 10 s), two-ear left/right and lower end of the 95 % range: T1 0.965 (0.938), T2 0.931 (0.902), T3 0.811 (0.783), ref/ild_ipd 0.942 (0.915); one-channel 0.514, 0.526, 0.490, 0.490. Bar 0.90 on the lower end (item 1 header).
03: same README. T1: R1 set A 0.965; R2 set A 0.919; R3 set A 0.917; R1 set A front/back 0.725; per-frame R4 table (item 5): a_gap-control 0.858, b_cross-control 0.717. Reference: R1 0.942, R2 set A 0.894, R3 set A 0.860, R4 0.836 and 0.657. MY READING, to confirm: the two R4 rows are the scored run's control scenes for case a (one moving sound) and case b (two moving sounds).
04 left: experiments/2026-12-05-audio-into-wnm3d/LOG.md stop C entry: indirect_on 5,396 right / 1,498 wrong / 4,376 no cue of 11,270 (share 0.479, 95 % 0.398 to 0.559, not_settled); indirect_off 11,245 / 0 / 25 (0.998, reported only). One RTX 3090 host.
04 right: same LOG, noise test entry (EPYC host, Step 2's 12 episodes): occluded side agrees between the two draws 648, 720, 715 of 1,169 at 500, 2,000, 8,000 rays; line of sight 267, 263, 262 of 271. Cross-host: 568 of 1,169 occluded steps agree between stop C's host and Step 2's host.
Settings text: literature/survey/2026-12-05-soundspaces-direction-noise-and-agent-reliance.md (PR #174) and the planning LOG 2026-12-05 fifth entry.
05: PLAN.md "For the PI" and decision 004 Consequences.

Added 2026-12-06 (planning's addendum; main at c5455af). Proposed slides now 42 to 49:
  46 Part 2 checks (timed step, per-step check, ten-episode run: running, no result)   06_part2_checks.png
  47 per-step encoder check            07_per_step_encoder_check.png
  48 why: front end drops phase        08_front_end_drops_phase.png
  49 open decisions (7 cards)          05_open_decisions.png   (replaces the 6-card version)
04 retitled to "first-arrival cue" (correction 1).
Numbers: 06 from experiments/2026-12-05-audio-into-wnm3d/README.md (stop A: batch 12 on 80 GB, median step 22.22 s, 1.23 GB saved weights). 07 from results/stopd-v1/summary.json on main: probe (a) (trained on all windows, section 6's probe), newest bin, two-ear: line of sight left/right T1 0.930 [0.908, 0.949], ild_ipd 0.923 [0.902, 0.941], ild 0.858 [0.821, 0.887]; out of sight balanced accuracy T1 0.588 [0.552, 0.622], ild_ipd 0.759 [0.717, 0.797], ild 0.571 [0.537, 0.603]. The headline probe (b), trained on out-of-sight windows only: 0.579, 0.738, 0.538 (README, LOG). 08 from the open literature note PR #180 as quoted in hear-lab/LOG.md 2026-12-06 third entry (I did not read the note itself; it was not on main on 2026-12-08, PR #180 has merged since).

Fix 2026-12-06 (planning): 07 out-of-sight bars are the headline probe (b): 0.579 [0.546, 0.609], 0.738 [0.691, 0.782], 0.538 [0.506, 0.568]; line of sight stays on probe (a). Probe (a) out-of-sight values are in the slide 47 notes.

Added 2026-12-08 (planning's direction, the first training run train-v1). Proposed slides now 42 to 51. Script: src/make_trainv1_figures_1210.py <outdir> <results/train-v1/m0/losses.jsonl> (/opt/homebrew/bin/python3.11 -I).
  46 Part 2 checks, all done          06_part2_checks_v2.png
  48 why, input now chosen            08_front_end_drops_phase_v2.png
  49 first training run, the gate     09_train_v1_gate.png
  50 reading the result               10_train_v1_one_sample.png
  51 open decisions (7 cards)         05_open_decisions_v3.png
Numbers: 09 from experiments/2026-12-05-audio-into-wnm3d/LOG.md 2026-12-08 (PR #196): intact minus swapped -0.000383564 [-0.000921956, 5.53716e-06]; minus off -0.000317604 [-0.000785261, 1.08636e-05]; minus feats_zeroed -0.000316193 [-0.000796952, 1.91695e-05]; minus t1_zeroed -3.93787e-06 [-1.32304e-05, 2.16946e-06]; equal to hear-lab/LOG.md 2026-12-08 (382a0b7) at its rounding. 10 drawn from the local losses.jsonl (no ids drawn): 340 samples, largest 0.8862 of the sum, median 6.07e-7, mean without it -4.38e-5, 163 negative. 46 from hear-lab/LOG.md 2026-12-06 fourth entry. 25 USD: invoice 25.233 (may not be final).

In the deck since 2026-12-08 (the owner's "go" in the presentations window): HEAR Lab Slides slides 41 to 51 (41 title, 42 to 51 as SLIDES.md version 3), object ids u1210_title and u1210_s42 to u1210_s51.
Superseded by a later version, do not paste: 05_open_decisions.png (use 05_open_decisions_v3.png), 06_part2_checks.png (use 06_part2_checks_v2.png), 08_front_end_drops_phase.png (use 08_front_end_drops_phase_v2.png).
