# DINOv3 + C-RADIOv4 pair under the action first-frame mask (stacking encoders)

**Question (PLAN "Question"):** when the action part may read only the current frame, is the LIBERO-Plus success of the DINOv3 + C-RADIOv4 pair below that of DINOv3 alone, and below that of C-RADIOv4 alone? The members and the no-encoder model are the 2026-11-30 experiment's checkpoints (`../2026-11-30-action-first-frame-mask`); this experiment trained the pair only.

**Status (2026-12-09):** the one training run is done; the pair's three clean LIBERO passes (2,000 rollouts each) and three LIBERO-Plus passes (10,030 rollouts each) are complete with none missing; the reading script ran in one run on all four checkpoints and both benchmarks and printed **case 3** (PLAN "What each outcome leads to": "Anything else ... Reported per comparison with its label and its per-pass differences; the user decides"). One training seed per configuration: a lead, not a finding. What follows is the user's decision. No Job of this experiment remains on Nautilus.

See `PLAN.md` for the design, the reading rule fixed before any run and the limits; `RUN.md` for the Job steps; `LOG.md` for the step-by-step record.

## Reading (verified: the script's output, unedited)

`analysis/pair_reading.py` (sha256 `6af5b5e6e366...`, run at `origin/main` `fd3ca0d`; RUN.md step 7), on the records bodies cut from the saved pod logs of the pods that exited 0 (each body's sha256 and byte count checked against its "=== FILE" line; 112 files, 144,360 records = 4 checkpoints x (6,000 clean + 30,090 LIBERO-Plus)). Rates are success rates in percent: clean LIBERO over 2,000 episodes per pass, LIBERO-Plus over all 10,030 perturbed episodes per pass; the three passes (evaluation seeds 41, 42, 43) are three passes of the same trained model. Differences are in percentage points.

```
clean pair: pass 41 92.800 (1856/2000, missing 0), pass 42 87.850 (1757/2000, missing 0), pass 43 88.900 (1778/2000, missing 0); mean 89.850 [one training seed; training-seed noise not measured on this model]
clean dinov3: pass 41 92.800 (1856/2000, missing 0), pass 42 88.000 (1760/2000, missing 0), pass 43 90.750 (1815/2000, missing 0); mean 90.517 [one training seed; training-seed noise not measured on this model]
clean c-radiov4: pass 41 93.450 (1869/2000, missing 0), pass 42 89.400 (1788/2000, missing 0), pass 43 91.450 (1829/2000, missing 0); mean 91.433 [one training seed; training-seed noise not measured on this model]
clean none: pass 41 91.700 (1834/2000, missing 0), pass 42 90.850 (1817/2000, missing 0), pass 43 88.600 (1772/2000, missing 0); mean 90.383 [one training seed; training-seed noise not measured on this model]
lp pair: pass 41 59.212 (5939/10030, missing 0), pass 42 58.933 (5911/10030, missing 0), pass 43 60.927 (6111/10030, missing 0); mean 59.691 [one training seed; training-seed noise not measured on this model]
lp dinov3: pass 41 58.375 (5855/10030, missing 0), pass 42 59.621 (5980/10030, missing 0), pass 43 60.140 (6032/10030, missing 0); mean 59.379 [one training seed; training-seed noise not measured on this model]
lp c-radiov4: pass 41 62.752 (6294/10030, missing 0), pass 42 62.004 (6219/10030, missing 0), pass 43 61.615 (6180/10030, missing 0); mean 62.124 [one training seed; training-seed noise not measured on this model]
lp none: pass 41 52.173 (5233/10030, missing 0), pass 42 57.149 (5732/10030, missing 0), pass 43 55.484 (5565/10030, missing 0); mean 54.935 [one training seed; training-seed noise not measured on this model]
clean context, no label: S(pair) - S(dinov3) = -0.667; per pass 41 0.000, 42 -0.150, 43 -1.850 [one training seed; training-seed noise not measured on this model]
clean context, no label: S(pair) - S(c-radiov4) = -1.583; per pass 41 -0.650, 42 -1.550, 43 -2.550 [one training seed; training-seed noise not measured on this model]
clean context, no label: S(pair) - S(none) = -0.533; per pass 41 1.100, 42 -3.000, 43 0.300 [one training seed; training-seed noise not measured on this model]
LIBERO-Plus d(pair - dinov3) = 0.312; per pass 41 0.837, 42 -0.688, 43 0.788: opposite direction, passes disagree [one training seed; training-seed noise not measured on this model]
LIBERO-Plus d(pair - c-radiov4) = -2.433; per pass 41 -3.539, 42 -3.071, 43 -0.688: same direction as the paper [one training seed; training-seed noise not measured on this model]
LIBERO-Plus d(dinov3 - none) = 4.443; per pass 41 6.201, 42 2.473, 43 4.656: same direction as the paper [one training seed; training-seed noise not measured on this model]
G1: B_41(pair) = 92.800 against 36 [one training seed; training-seed noise not measured on this model]
CASE 3: Anything else: reported per comparison with its label and per-pass differences; the user decides, with DINOv3 alone above the no-encoder model on LIBERO-Plus under the mask. d(dinov3 - none) = 4.443 [one training seed; training-seed noise not measured on this model]
```

Output sha256 `b161b85eea5f...` (local copy `results/reading/pair_reading.out.txt`, not in git). The planning lead reports that its own run of the script, on bodies it cut itself, printed the same lines and that its recount of the pair's LIBERO-Plus records matched (recalled: the lead's messages of 2026-12-09, recorded in `LOG.md` of that date and in the direction `LOG.md` entry merged at `fd3ca0d`; this session did not see the lead's output).

**How to read the labels (PLAN "Reading rule").** Only the sign of the paper's differences is used: negative for the pair against each member, positive for DINOv3 against no encoder. "passes disagree" is added when the three per-pass differences do not all carry the label of the mean difference. No number here is compared with the paper's: the first-frame mask is a departure from the paper's model, so this folder makes no statement about whether the paper's result holds on the paper's model.

## Also reported, descriptive only (no bar, no label, no decision made from them)

These are the items of PLAN "Also reported, descriptive only". Every number below is printed by `analysis/pair_also_reported.py` (this PR; output sha256 `a7c3a657705b...`, local copy `results/reading/pair_also_reported.out.txt`) and carries the script's tag, [one training seed; training-seed noise not measured on this model; descriptive, no label]. The SD is over the three passes of one trained model; it is not training-seed noise.

**The pair's passes, coverage and pass SD.** Every number in this table: [one training seed; training-seed noise not measured on this model; descriptive, no label]

| Benchmark | Pass 41 | Pass 42 | Pass 43 | Mean | SD over passes (population / sample) | Records | Missing |
|---|---|---|---|---|---|---|---|
| clean LIBERO | 92.800 | 87.850 | 88.900 | 89.850 | 2.130 / 2.608 | 6000 | 0 in every pass |
| LIBERO-Plus | 59.212 | 58.933 | 60.927 | 59.691 | 0.882 / 1.080 | 30090 | 0 in every pass |

**The pair's per-suite rates.** Every number in this table: [one training seed; training-seed noise not measured on this model; descriptive, no label]

| Benchmark, suite | Pass 41 | Pass 42 | Pass 43 | Mean | Records per pass |
|---|---|---|---|---|---|
| clean LIBERO, libero_spatial | 92.800 | 91.200 | 95.200 | 93.067 | 500 |
| clean LIBERO, libero_object | 99.800 | 97.600 | 93.000 | 96.800 | 500 |
| clean LIBERO, libero_goal | 94.800 | 85.200 | 87.000 | 89.000 | 500 |
| clean LIBERO, libero_10 | 83.800 | 77.400 | 80.400 | 80.533 | 500 |
| LIBERO-Plus, libero_spatial | 62.490 | 65.570 | 74.063 | 67.374 | 2402 |
| LIBERO-Plus, libero_object | 71.962 | 73.431 | 66.243 | 70.545 | 2518 |
| LIBERO-Plus, libero_goal | 61.405 | 53.686 | 58.935 | 58.008 | 2591 |
| LIBERO-Plus, libero_10 | 41.088 | 43.509 | 45.137 | 43.245 | 2519 |

**LIBERO-Plus by perturbation category, three-pass mean (first-frame mask unless the column says otherwise).** The last column is the stage 2 pair (joint mask, `../2026-11-15-pretrained-start-pairings`), read from its saved records; the script's totals for it equal the stage 2 LOG's (Y = 42.413, per pass 47.827 / 42.672 / 36.740; stage 2 LOG line 1044). Every number in this table: [one training seed; training-seed noise not measured on this model; descriptive, no label]

| Perturbation category (records per pass) | pair | dinov3 | c-radiov4 | none | pair, joint mask (stage 2) |
|---|---|---|---|---|---|
| Background Textures (1076) | 59.201 | 63.879 | 48.916 | 35.781 | 28.594 |
| Camera Viewpoints (1599) | 36.085 | 29.185 | 50.052 | 31.332 | 22.368 |
| Language Instructions (1537) | 57.341 | 61.830 | 61.006 | 57.515 | 42.594 |
| Light Conditions (1142) | 82.633 | 86.369 | 84.734 | 78.225 | 65.995 |
| Objects Layout (1525) | 67.585 | 68.678 | 69.596 | 69.421 | 56.699 |
| Robot Initial States (1550) | 50.624 | 53.871 | 47.075 | 47.505 | 40.731 |
| Sensor Noise (1601) | 70.747 | 61.378 | 75.453 | 65.688 | 42.744 |
| All 10,030 episodes | 59.691 | 59.379 | 62.124 | 54.935 | 42.413 |

**How far the pair itself moved between the masks (first-frame minus joint; script lines, unedited).**

- first-frame minus joint, lp pair: per pass 41 11.386, 42 16.261, 43 24.187; mean over first-frame passes 59.691 minus mean over joint passes 42.413 (3 joint passes) = 17.278 [one training seed; training-seed noise not measured on this model; descriptive, no label]
- first-frame minus joint, clean pair: per pass 41 9.300; mean over first-frame passes 89.850 minus mean over joint passes 83.500 (1 joint pass) = 6.350 [one training seed; training-seed noise not measured on this model; descriptive, no label] (stage 2 ran one clean pass of the pair, evaluation seed 41: 83.5, stage 2 LOG line 961; the like-for-like figure is the pass 41 difference)

**The two comparisons under each mask (script lines, unedited).** The joint-mask lines are computed from stage 2's saved records; PLAN "Seen when this is written" gives the same figures from rounded rates (+0.672 and -2.193), so the last digit can differ.

- LIBERO-Plus d(pair - dinov3), first-frame mask = 0.312; per pass 41 0.837, 42 -0.688, 43 0.788 [one training seed; training-seed noise not measured on this model; descriptive, no label]
- LIBERO-Plus d(pair - dinov3), joint mask = 0.671; per pass 41 -2.144, 42 8.136, 43 -3.978 [one training seed; training-seed noise not measured on this model; descriptive, no label]
- LIBERO-Plus d(pair - c-radiov4), first-frame mask = -2.433; per pass 41 -3.539, 42 -3.071, 43 -0.688 [one training seed; training-seed noise not measured on this model; descriptive, no label]
- LIBERO-Plus d(pair - c-radiov4), joint mask = -2.193; per pass 41 4.267, 42 -1.605, 43 -9.242 [one training seed; training-seed noise not measured on this model; descriptive, no label]

**Training loss parts of the pair, the last logged training line of each run (script lines, unedited; one logged step each, so not a smoothed final loss).**

- training log first-frame-pair, last [train line: step 21600, loss 1.8162, loss/vae 0.17876, loss/dinov3 0.71494, loss/c-radiov4 0.89584, loss/action 0.02667 (one logged step, not an average) [one training seed; training-seed noise not measured on this model; descriptive, no label]
- training log joint-pair, last [train line: step 21600, loss 1.81102, loss/vae 0.18475, loss/dinov3 0.70972, loss/c-radiov4 0.88915, loss/action 0.0274 (one logged step, not an average) [one training seed; training-seed noise not measured on this model; descriptive, no label]

**DINOv3 against no encoder** is the last comparison line of the reading above; it accompanies the case line and gates nothing (PLAN "Reading rule").

## Limits and test-set use (PLAN "Limits", "Test-set use")

- **One training seed per configuration (verified, PLAN "Seeds").** Training-seed variance is not measured for any configuration on this model, so each difference above can come partly from it. The same member checkpoints carry both comparisons and the 2026-11-30 experiment's readings.
- **Sign labels have no size bar (verified, PLAN "Reading rule").** A difference of a fraction of a point gets the same label as one of several points.
- **Not the paper's model (verified, PLAN "Where the method comes from").** The mask changes the model at training and at inference time.
- **No contrast pair (verified, PLAN "Limits").** `dinov3+siglip2` was not trained under the mask, so nothing here says whether one pairing differs from another.
- **Test-set use (verified against `LOG.md`'s submit entries and PLAN "Test-set use").** Clean LIBERO and LIBERO-Plus outcomes are test-set outcomes: one checkpoint, three passes each, each pass logged at submit in `LOG.md` before any outcome was read; no hyperparameter, checkpoint, step count, threshold or label was chosen from them. Two named exceptions, as the PLAN states them: (1) whether this run started depended on the 2026-11-30 experiment's clean outcomes, and the design was written with its seed 41 clean pass known; (2) the planning lead removed stage 2's calibration gate on 2026-12-04 with that seed 41 clean pass and the joint-mask LIBERO-Plus results known (both exceptions: verified as the PLAN's text; the events themselves are recalled from the PLAN).
- **Two pods of the LIBERO-Plus Job failed and were retried by the Job (verified, saved pod logs and pod JSON)** (shard 5, out of host memory; shard 12, a CUDA initialization error), and shard 12 was also evicted once with its node. Shard 12's final file holds 210 records written before the eviction and 1,670 written by its last pod, with the same model pin; no record is duplicated or missing (`LOG.md` 2026-12-08 and 2026-12-09).

## Reproduce the numbers

```
/opt/homebrew/bin/python3.11 -I analysis/pair_reading.py --clean pair=DIR --clean dinov3=DIR --clean c-radiov4=DIR --clean none=DIR \
    --lp pair=DIR --lp dinov3=DIR --lp c-radiov4=DIR --lp none=DIR
/opt/homebrew/bin/python3.11 -I analysis/pair_also_reported.py <the same --clean and --lp arguments> \
    --joint-clean pair=DIR --joint-lp pair=DIR --joint-lp dinov3=DIR --joint-lp c-radiov4=DIR \
    --train-log first-frame-pair=FILE --train-log joint-pair=FILE
```

The first-frame-mask DIRs hold the records bodies cut from the saved pod logs (this folder's and the 2026-11-30 experiment's gitignored `results/`); the joint-mask DIRs are stage 2's saved `results/{clean,lp}/<config>-s0/records`. Tests: `analysis/test_pair_reading.py`, `analysis/test_pair_also_reported.py` (synthetic records).
