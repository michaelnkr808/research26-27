# Experiment log: Step 3, audio into WNM-3D (part 2 of decision 004)

Step-by-step record of running this experiment (rentals, errors, reruns, exact numbers). Append-only, newest at the bottom. The direction's `../../LOG.md` keeps short summaries that point here. Entry template: `_standards/04-documentation.md`.

## 2026-12-05 [agent, hear-experiment worker] (PLAN drafted; nothing run)
**Did:** wrote `PLAN.md` from the planning lead's direction of 2026-12-05 and its additions (cost section; Vast.ai first, the PI's A6000s only as a fallback; the per-step audio note, PR #159). Read only: no rental, no render, no download, no run on real data. Base: main at a6d60c9.
**Not verified:** WNM-3D's trainer, converter and server code were not read (stop B item 4); Vast.ai prices are the planning lead's read-only search of 2026-12-05 08:22 UTC, not re-read; PR #159 was not merged when read.
**Review fixes (PR #160, the fresh review's must-fix and should-fix items, same day, nothing run):** S3-1's reason corrected and a degradation check against Step 1 written; audio off made in distribution or not read (O8); Step 3 read on a development set scene-disjoint from every later test set (O7); stop D fixes S3-6's gain from its own renders and has part 1's hand-crafted references; M0 held out by scene with the same noise per sample and the action loss alone; sanity checks 1 (overfit, in stop A) and 4 (stop E); the train_seen overlap named as a threat to a null; stop A's quote with disk, RAM, cores and setup summed from measured setups (5 h stop, under about 5 USD).
**Next:** a fresh review by pull request (the experiment specialist), then the owner's answers to S3-1 to S3-18 and O1 to O6.

## 2026-12-05 [agent, hear-experiment worker] (owner's confirmation recorded; stop order and stop C's rule)
PLAN amendment "2026-12-05: owner's confirmation and two planning changes": the owner's yes to S3-1 to S3-18 and O1 to O8 as recommended (passed on by the planning lead), O6 replaced by the new order (B; C and A together; D; E), and stop C's stop rule (occluded steps with a correct Step 2 cue, upper 95 % episode-bootstrap bound below 0.50 = "loudness, not direction"). Nothing run or seen.
**Next:** stop B on the Mac.
