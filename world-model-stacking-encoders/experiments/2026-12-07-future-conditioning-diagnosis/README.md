# Future-conditioning diagnosis on the 8-layer models (stacking encoders)

**Question (PLAN "Question"):** why do the DINOv3 and C-RADIOv4 models score below the no-encoder model (`none`) when the action part may read the imagined future? Part A: is the gap still there when the future the action part reads is pure noise (t_d = 1)? Part B: do the encoder models imagine the picture part of the future worse than `none`?

**Status (2026-12-28):** the required cells of Part A and all of Part B are done and read. **Part A claims no case:** the validity gate failed, because `none` at t_d = 1 averages 88.883 on clean LIBERO, under the bar of 90.0. In that event the PLAN reports the baseline instead: `none` is "lower at t_d = 1" on clean LIBERO (-3.367) and "about the same" on LIBERO-Plus (+0.243), both with "passes disagree". **Part B gives case B1.** One training seed per checkpoint: a lead, not a finding. Planned and not run: t_d = 5 and 8 on clean LIBERO, and the pair (its t_d = 1 passes and its clean passes 42 and 43 at t_d = 10). No Job of this experiment is running.

See `PLAN.md` for the design and the reading rule fixed before any run, `RUN.md` for the steps, `LOG.md` for the record of every Job.

## In plain words

The model imagines the future in ten clean-up steps. At t_d = 10 the action part reads that future as it gets cleaner (the normal inference). At t_d = 1 it reads pure noise where the future would be. Nothing is retrained.

- **With a noise future, both encoder models still score below `none`, in every pass and on both benchmarks.** The rule allows no conclusion from this, because `none` itself fell under the bar on clean LIBERO.
- **`none` lost about three points on clean LIBERO at t_d = 1 and stayed about the same on LIBERO-Plus.** Its three passes differ in size on clean LIBERO and in direction on LIBERO-Plus.
- **On average the two encoder models moved in opposite directions, but not in every pass.** DINOv3 averaged higher with the noise future on both benchmarks, C-RADIOv4 lower.
- **Both encoder models imagine the picture worse than `none`**, whether or not the action part may read the future (Part B).

## Part A reading (verified: the script's output, unedited)

`analysis/part_a_reading.py` (sha256 `8f9e7cc3c00f`), run once on 2026-12-28 on one final log per shard (a pod log, except three C-RADIOv4 shards read back from the volume, see "Data notes"). Rates are success rates in percent: clean LIBERO over 2,000 rollouts per pass, LIBERO-Plus over 10,030. Differences are in percentage points. Passes 41, 42 and 43 are three evaluation seeds of the same trained model. The full output, with the per-suite and per-category rates, is `analysis/part-a-reading-2026-12-28.txt` (sha256 `9acf1fec5742`).

```
[one training seed per checkpoint; a lead, not a finding]
Part A: t_d sweep on the joint-mask checkpoints (PLAN Reading rule; printed values rounded to 3 decimals, compared unrounded)
clean c-radiov4         t_d  1: pass 41 77.250 (1545/2000, missing 0), pass 42 79.250 (1585/2000, missing 0), pass 43 73.500 (1470/2000, missing 0); mean 76.667; checkpoint /mnt/runs/runs/pairings-c-radiov4-s0
clean c-radiov4         t_d 10: pass 41 76.650 (1533/2000, missing 0), pass 42 83.650 (1673/2000, missing 0), pass 43 84.850 (1697/2000, missing 0); mean 81.717; checkpoint /mnt/runs/runs/pairings-c-radiov4-s0
clean dinov3            t_d  1: pass 41 83.600 (1672/2000, missing 0), pass 42 79.250 (1585/2000, missing 0), pass 43 80.800 (1616/2000, missing 0); mean 81.217; checkpoint /mnt/runs/runs/pairings-dinov3-s0
clean dinov3            t_d 10: pass 41 85.700 (1714/2000, missing 0), pass 42 65.850 (1317/2000, missing 0), pass 43 80.250 (1605/2000, missing 0); mean 77.267; checkpoint /mnt/runs/runs/pairings-dinov3-s0
clean none              t_d  1: pass 41 91.650 (1833/2000, missing 0), pass 42 87.200 (1744/2000, missing 0), pass 43 87.800 (1756/2000, missing 0); mean 88.883; checkpoint /mnt/proxy/runs/baseline-none-s0
clean none              t_d 10: pass 41 92.550 (1851/2000, missing 0), pass 42 90.100 (1802/2000, missing 0), pass 43 94.100 (1882/2000, missing 0); mean 92.250; checkpoint /mnt/proxy/runs/baseline-none-s0
lp    c-radiov4         t_d  1: pass 41 39.472 (3959/10030, missing 0), pass 42 45.344 (4548/10030, missing 0), pass 43 41.635 (4176/10030, missing 0); mean 42.150; checkpoint /mnt/runs/runs/pairings-c-radiov4-s0
lp    c-radiov4         t_d 10: pass 41 43.559 (4369/10030, missing 0), pass 42 44.277 (4441/10030, missing 0), pass 43 45.982 (4612/10030, missing 0); mean 44.606; checkpoint /mnt/runs/runs/pairings-c-radiov4-s0
lp    dinov3            t_d  1: pass 41 43.529 (4366/10030, missing 0), pass 42 47.647 (4779/10030, missing 0), pass 43 45.773 (4591/10030, missing 0); mean 45.650; checkpoint /mnt/runs/runs/pairings-dinov3-s0
lp    dinov3            t_d 10: pass 41 49.970 (5012/10030, missing 0), pass 42 34.536 (3464/10030, missing 0), pass 43 40.718 (4084/10030, missing 0); mean 41.741; checkpoint /mnt/runs/runs/pairings-dinov3-s0
lp    dinov3+c-radiov4  t_d 10: pass 41 47.827 (4797/10030, missing 0), pass 42 42.672 (4280/10030, missing 0), pass 43 36.740 (3685/10030, missing 0); mean 42.413; checkpoint /mnt/runs/runs/pairings-dinov3-c-radiov4-s0
lp    none              t_d  1: pass 41 50.638 (5079/10030, missing 0), pass 42 53.031 (5319/10030, missing 0), pass 43 49.551 (4970/10030, missing 0); mean 51.073; checkpoint /mnt/proxy/runs/baseline-none-s0
lp    none              t_d 10: pass 41 50.229 (5038/10030, missing 0), pass 42 48.136 (4828/10030, missing 0), pass 43 54.128 (5429/10030, missing 0); mean 50.831; checkpoint /mnt/proxy/runs/baseline-none-s0
lp: baseline N1 = P(none, 1) - P(none, 10) = 0.243 'about the same', 'passes disagree' (per pass 0.409 / 4.895 / -4.576)
lp dinov3: G 9.089, D1 5.424, R1 3.908, d_k 7.109 / 5.384 / 3.779 (bands ['high', 'high', 'middle']), zone 'stays', 'passes disagree' [baseline changed by t_d = 1]
lp c-radiov4: G 6.225, D1 8.923, R1 -2.456, d_k 11.167 / 7.687 / 7.916 (bands ['high', 'high', 'high']), zone 'stays', 'widens' [baseline changed by t_d = 1]
clean: baseline N1 = P(none, 1) - P(none, 10) = -3.367 'lower at t_d = 1', 'passes disagree' (per pass -0.900 / -2.900 / -6.300)
clean dinov3: G 14.983, D1 7.667, R1 3.950, d_k 8.050 / 7.950 / 7.000 (bands ['high', 'high', 'middle']), zone 'stays', 'passes disagree' [baseline changed by t_d = 1]
clean c-radiov4: G 10.533, D1 12.217, R1 -5.050, d_k 14.400 / 7.950 / 14.300 (bands ['high', 'high', 'high']), zone 'stays' [baseline changed by t_d = 1]
validity gate (clean P(none, 1) >= 90.0): FAILED
case: no case: validity gate failed, clean P(none, 1) below 90.0 ('baseline changed by t_d = 1')
```

The planning lead's own count of the six new clean t_d = 10 passes and its arithmetic for the clean lines, made before this run, equal the script's (relayed, 2026-12-28). It counted the t_d = 1 cells when each was complete (clean: direction `LOG.md`, 2026-12-25; LIBERO-Plus: `results/lp/<config>-td1/recount-lead-*.txt`, `none` 2026-12-11, `dinov3` 2026-12-14, `c-radiov4` 2026-12-19).

**How to read the lines (PLAN "Statistic", "Reading rule").** G is the gap to `none` at t_d = 10, D1 the gap at t_d = 1, R1 how far the encoder model itself moved, N1 how far `none` moved, d_k the gap at t_d = 1 pass by pass. "stays" means D1 is at least half of G. "widens" means D1 is at least G + 2.0. "passes disagree" means the three passes do not fall in one band. Because the gate failed, every zone carries the mark "baseline changed by t_d = 1" and supports no case.

**Three cautions on the DINOv3 lines.**
- "stays" holds by 0.175 points only (D1 7.667 against G / 2 = 7.492).
- G rests much on one low pass: DINOv3 at t_d = 10 scored 85.70 / 65.85 / 80.25, so its per-pass gaps are 6.85 / 24.25 / 13.85. Pass 42 is also its lowest on LIBERO-Plus (34.536). All four shards of that clean pass are low (64.8 to 67.0, the lead's count), so this looks like the pass's starting noise and not a broken shard (speculative).
- Its average rise at t_d = 1 (R1) comes mostly from that same pass 42: per pass -2.10 / +13.40 / +0.55 on clean LIBERO and -6.44 / +13.11 / +5.05 on LIBERO-Plus (arithmetic on the rates above).

## Part B reading (verified there: `LOG.md` 2026-12-10T11:37Z)

rho is the encoder model's error on the VAE (picture) channels of the imagined future over that of `none`, on 600 training clips, with a 95% bootstrap interval over tasks.

| Model | Joint mask | First-frame mask | Zones |
|---|---|---|---|
| dinov3 | 1.1773 [1.1609, 1.1962] | 1.1724 [1.1551, 1.1927] | worse, worse; excess carries over |
| c-radiov4 | 1.1993 [1.1828, 1.2181] | 1.1814 [1.1637, 1.2009] | worse, worse; excess carries over |
| dinov3+c-radiov4 (descriptive) | 1.2067 [1.1900, 1.2249] | 1.1875 [1.1709, 1.2057] | none given |

The errors on the encoder channels are in `LOG.md`, same entry; rho by window position and by suite is in `results/partb/result.json` (not in git).

**Case B1:** the encoder models imagine the picture worse whatever the action part may read. The first-frame encoder models imagine it worse too and still act at or above `none`, so a worse picture does not by itself harm acting (PLAN, case B1). One training seed per checkpoint.

## Also reported, descriptive only (no zone, no decision made from it)

**The joint-mask models with a noise future, beside the models trained never to read the future.** These are different training runs. Three-pass means; differences are joint at t_d = 1 minus first-frame, per pass in brackets. First-frame counts are those of `../2026-12-04-first-frame-mask-pair/README.md`; the differences are arithmetic on the counts.

| Model | Clean, joint t_d = 1 | Clean, first-frame | Difference (41 / 42 / 43) | LIBERO-Plus, joint t_d = 1 | LIBERO-Plus, first-frame | Difference (41 / 42 / 43) |
|---|---|---|---|---|---|---|
| none | 88.883 | 90.383 | -1.500 (-0.05 / -3.65 / -0.80) | 51.073 | 54.935 | -3.862 (-1.54 / -4.12 / -5.93) |
| dinov3 | 81.217 | 90.517 | -9.300 (-9.20 / -8.75 / -9.95) | 45.650 | 59.379 | -13.729 (-14.85 / -11.97 / -14.37) |
| c-radiov4 | 76.667 | 91.433 | -14.767 (-16.20 / -10.15 / -17.95) | 42.150 | 62.124 | -19.973 (-23.28 / -16.66 / -19.98) |

## Limits

- **No Part A case.** The gate was fixed before any run. The outcome neither supports nor rules out that the cleaned-up future carries the harm.
- **One training seed per checkpoint** (`STANDARDS.md`, the override row for this experiment), and one `none` run per mask carries every comparison (PLAN "Limits"). Training-seed noise is not measured. No claim that one configuration beats another.
- **The edges are our own and uncalibrated** (2.0 points, half the gap; 1.05 and 1.10 in Part B).
- **t_d = 1 does not remove the future positions,** it fills them with noise. It cannot say whether reading them at all does harm.
- **Not Zhou et al.'s model:** 8 layers, and encoder channels beside the picture channels. No number here is compared with theirs.
- **Part B is open loop on training clips.** No held-out demonstrations exist.
- **Depth is not tested here;** that is `../2026-12-10-sixteen-layer-runs`.

## Test-set use

Every Part A pass is a test-set outcome, logged at submit in `LOG.md` before any outcome was read, and read only after the lead's recount. No checkpoint, t_d, threshold or edge was chosen from them. The design was written with the earlier stage 2 and first-frame outcomes known (PLAN "Test-set use"). The `none` and `dinov3` passes 42 and 43 at t_d = 10 also enter the 16-layer experiment's clean check as its 8-layer reference, by a rule its PLAN fixed before they were read (line 75).

## Data notes

- **C-RADIOv4 on LIBERO-Plus, t_d = 1:** the records of shards 7, 13 and 14 were read back from the Nautilus volume, because their pod logs were deleted before they were saved (`LOG.md` 2026-12-18). The volume's copies of the other 13 shards equal what their pods printed.
- **Resubmitted clean Jobs:** a shard printed by two pods has the same records sha256 in both logs; one is read. Three first attempts of `none` on LIBERO-Plus did not finish and are left out.
- **Reused passes at t_d = 10:** clean pass 41 from stage 1 (`none`) and stage 2 (the encoders); all LIBERO-Plus passes from stage 2, checked by the script against the rates in stage 2's log.

## Where it ran and what it cost

Nautilus, namespace `aria-world`, one NVIDIA L4 per pod, free. About 450 L4 pod-hours by `../../compute/nautilus-job-times.csv`: LIBERO-Plus 368, clean LIBERO 78, Part B with its dry run and the smoke 4. No paid compute.

## Reproduce the reading

```
/opt/homebrew/bin/python3.11 -I analysis/part_a_reading.py --results results/reading-2026-12-28 --pins results/reading-2026-12-28/PINS.json
```

`results/` is on the Mac and not in git; RUN.md step 12 says what goes in the folder. Tests: `analysis/test_part_a_reading.py`.
