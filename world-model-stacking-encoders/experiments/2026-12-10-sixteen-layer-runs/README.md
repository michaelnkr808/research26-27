# Sixteen-layer runs (stacking encoders)

**Question (PLAN "Question"):** at 8 layers the DINOv3 model loses much more than the VAE-only model (`none`) when its action part may read the imagined future. Is that extra loss smaller when the same recipe has 16 layers? The primary reading is LIBERO-Plus; clean LIBERO is a check.

**Status (2026-12-29):** the four 16-layer models are trained (one training seed each) and the check on clean LIBERO is read. **The clean zone is "partly shrinks".** Both `none` models pass the validity gate, and the evaluation card matches the earlier one. **No case of the PLAN is claimed:** a case needs LIBERO-Plus, where no outcome is opened yet. LIBERO-Plus is being scored on Nautilus, `none` with the joint mask first. One training seed per model: a lead, not a finding.

See `PLAN.md` for the design and the reading rule fixed before any run, `RUN.md` and `RUN-eval.md` for the steps, `LOG.md` for the record of every Job.

## In plain words

There are two models, one with only the VAE and one with DINOv3 added, each trained twice. With the joint mask the action part may read the future the model imagines. With the first-frame mask it may read only the current frame. The number of interest is how many more points the DINOv3 model loses than the VAE-only model when it may read the future.

- **On clean LIBERO that extra loss is about four points at 16 layers, against about fifteen at 8.** It is smaller in each of the three evaluation passes, and it is not gone by the rule.
- **About half of those four points is the VAE-only model gaining from the future, not the DINOv3 model losing.** At 16 layers the DINOv3 model scores 2.0 points lower with the joint mask than with the first-frame mask, and the VAE-only model 2.0 points higher. At 8 layers these were 13.3 lower and 1.9 higher.
- **All four 16-layer models score higher than their 8-layer versions.** The DINOv3 model with the joint mask rose most.
- **Scores near 100% leave little room for gaps.** Part of the smaller gap may only be that ceiling. LIBERO-Plus is harder, which is one reason it is the reading that counts.

## Clean LIBERO reading (verified: the script's output, unedited)

`analysis/depth_reading.py clean` (sha256 `895290195c17`), run once on 2026-12-29 on one pod log per shard, after the planning lead's own recount of the same 48 logs. Rates are success rates in percent over 2,000 rollouts per pass; differences are in percentage points. Passes 41, 42 and 43 are three evaluation seeds of the same trained model. In the names, `j` is the joint mask and `f` the first-frame mask. This is the file `analysis/clean-reading-2026-12-29.txt` (sha256 `d7023b482c1b`); the values are also in `analysis/clean-report.json` (sha256 `1afbc82a48bd`).

```
bridge, 8 layers on A100 80 GB, 4 environments, none-j: pass 41 92.650 (1853/2000, missing 0) [one training seed: a lead, not a finding]
bridge none-j: 0.100 against pass 41 on the L4 (92.550) [one training seed: a lead, not a finding]
bridge, 8 layers on A100 80 GB, 4 environments, none-f: pass 41 91.400 (1828/2000, missing 0) [one training seed: a lead, not a finding]
bridge none-f: -0.300 against pass 41 on the L4 (91.700) [one training seed: a lead, not a finding]
bridge, 8 layers on A100 80 GB, 4 environments, dinov3-j: pass 41 85.600 (1712/2000, missing 0) [one training seed: a lead, not a finding]
bridge dinov3-j: -0.100 against pass 41 on the L4 (85.700) [one training seed: a lead, not a finding]
bridge, 8 layers on A100 80 GB, 4 environments, dinov3-f: pass 41 92.450 (1849/2000, missing 0) [one training seed: a lead, not a finding]
bridge dinov3-f: -0.350 against pass 41 on the L4 (92.800) [one training seed: a lead, not a finding]
BRIDGE: matches
clean, 16 layers, none-j: pass 41 97.350 (1947/2000, missing 0), pass 42 96.800 (1936/2000, missing 0), pass 43 97.000 (1940/2000, missing 0); mean 97.050 [one training seed: a lead, not a finding]
clean, 16 layers, none-f: pass 41 95.850 (1917/2000, missing 0), pass 42 94.550 (1891/2000, missing 0), pass 43 94.850 (1897/2000, missing 0); mean 95.083 [one training seed: a lead, not a finding]
clean, 16 layers, dinov3-j: pass 41 96.000 (1920/2000, missing 0), pass 42 90.250 (1805/2000, missing 0), pass 43 94.350 (1887/2000, missing 0); mean 93.533 [one training seed: a lead, not a finding]
clean, 16 layers, dinov3-f: pass 41 97.400 (1948/2000, missing 0), pass 42 94.850 (1897/2000, missing 0), pass 43 94.350 (1887/2000, missing 0); mean 95.533 [one training seed: a lead, not a finding]
clean, 8 layers, none-j: pass 42 90.100 (1802/2000, missing 0), pass 43 94.100 (1882/2000, missing 0); mean 92.100 [one training seed: a lead, not a finding]
clean, 8 layers, dinov3-j: pass 42 65.850 (1317/2000, missing 0), pass 43 80.250 (1605/2000, missing 0); mean 73.050 [one training seed: a lead, not a finding]
GATE: S(none-j) = 97.050, S(none-f) = 95.083 against 90.0: passed [one training seed: a lead, not a finding]
clean H: 16 layers 3.967 (2.900 / 6.850 / 2.150), 8 layers 15.117 (7.950 / 21.400 / 16.000) [one training seed: a lead, not a finding]
clean G: 16 layers 3.517 (1.350 / 6.550 / 2.650), 8 layers 14.983 (6.850 / 24.250 / 13.850) [one training seed: a lead, not a finding]
clean F: 16 layers -0.450 (-1.550 / -0.300 / 0.500), 8 layers -0.133 (-1.100 / 2.850 / -2.150) [one training seed: a lead, not a finding]
clean U: 16 layers 1.967 (1.500 / 2.250 / 2.150), 8 layers 1.867 (0.850 / -0.750 / 5.500) [one training seed: a lead, not a finding]
clean zone: "partly shrinks"; U at 16 layers: about the same, "passes disagree" (the check, not the reading)
first clean report written: clean-report.json; commit it now
NO CASE YET: LIBERO-Plus is not read in this stage
```

The lead's counts, means and contrasts, made before this run, equal the script's (relayed, 2026-12-29).

**The four models at both depths, three-pass means.** The script prints only the new 8-layer passes 42 and 43. The 8-layer means below add pass 41 (92.55 and 85.70) for the joint mask, and are the PLAN's reference values for the first-frame mask.

| Model | Mask | 8 layers | 16 layers |
|---|---|---|---|
| none | joint | 92.250 | 97.050 |
| dinov3 | joint | 77.267 | 93.533 |
| none | first-frame | 90.383 | 95.083 |
| dinov3 | first-frame | 90.517 | 95.533 |

**How to read the lines (PLAN "Statistic", "Reading rule").** G is `none` minus `dinov3` under the joint mask, F the same under the first-frame mask, and H = G - F is the extra loss. U is `none` joint minus `none` first-frame. Brackets give passes 41 / 42 / 43.
- **Zone:** "partly shrinks" means H at 16 layers is over 2.0 and under half of H at 8 layers (15.117 / 2 = 7.558). It also needs U above the VAE-only edge (1.867 - 2.0 = -0.133), which 1.967 is. The mean and all three passes lie in the band, so there is no "passes disagree" on the zone. That is narrow: pass 43 (2.150) is over the 2.0 edge by three rollouts of 2,000.
- **Gate:** both 16-layer `none` models must average at least 90.0.
- **U** is a label beside the reading. It is "about the same", and its passes fall in different bands.
- **Bridge:** the four 8-layer models, scored once more on the A100, lie within 0.35 points of their earlier scores on the L4 (allowed: 2.0).

## Limits

- **No case yet, and clean LIBERO cannot give one.** By the PLAN it is reported and screens the LIBERO-Plus reading; it does not decide.
- **One training seed per model** (`STANDARDS.md`, the override row for this experiment). Training-seed noise is not measured. No claim that one configuration beats another.
- **Rates near the ceiling squeeze every gap.** Under the joint mask the models fail 2.95% (`none`) against 6.47% (`dinov3`) of rollouts at 16 layers, and 7.75% against 22.73% at 8 layers. Counted as a ratio of failures the gap shrinks less than it does in points: about 2.2 times against 2.9. This comparison is not in the PLAN; it was added after the reading, as description only.
- **The 8-layer value is itself uneven:** H at 8 layers is 7.950 / 21.400 / 16.000 by pass. The edges use its mean and do not correct for that spread.
- **A new card type:** the 8-layer models were scored on an L4, the 16-layer ones on 80 GB A100s, bridged by one clean pass of each 8-layer model. The bridge covers neither LIBERO-Plus nor 16 layers.
- **More layers and different training dynamics come together:** same number of steps and same schedule at both depths (PLAN "Limits"). The micro-batch is 4 at 16 layers and 8 at 8 layers, with the same global batch.
- **H can move because the VAE-only model moves.** The rule catches only a fall in U of 2.0 points or more, so U is reported beside it.
- **The edges are our own and uncalibrated** (2.0 points, half of the 8-layer value).
- **Only `none` and `dinov3`.** Nothing here speaks for C-RADIOv4 or a pair, and no number is compared with a 30-layer one.

## Not done yet

- LIBERO-Plus for all four models, three passes each. Each model's outcome is opened only when its three passes are complete and the lead has recounted them.
- The PLAN's "Also reported" tables (`analysis/also_reported.py`): per suite, and training losses beside the 8-layer runs.
- The L40 bridge pass of `none` with the joint mask is complete, saved and not opened. The A100 reading does not use it.

## Test-set use

Every pass is a test-set outcome. The 16-layer and bridge passes were logged at submit in `LOG.md` before any outcome was read. The 8-layer joint-mask passes 42 and 43 are the diagnosis experiment's test-set use and are logged in `../2026-12-07-future-conditioning-diagnosis/LOG.md`; they ran after this design was written, and the PLAN fixed how they enter. The 12 clean passes were opened together, after all were complete. The 8-layer reference and its edges were logged before that (`LOG.md` 2026-12-28T12:15Z). No checkpoint, setting or edge was chosen from these outcomes. The design was written with the 8-layer outcomes known (PLAN "Test-set use").

## Where it ran and what it cost

Nautilus, namespace `aria-world`, one 80 GB A100 per pod, free. By `../../compute/nautilus-job-times.csv`, in A100 pod-hours: training 249.4 for the four models (both `none` runs stopped once on a GPU error of their node and resumed from a checkpoint, 8 and 300 steps back), the bridge 10.1, the smokes 0.8, the 12 clean passes 39.1. The L40 bridge pass took 2.3 L40 pod-hours. LIBERO-Plus is running and not counted. No paid compute. The Job of `none`, joint mask, seed 41 failed at its last shard because pods could not fetch the code, and was resubmitted once (`LOG.md` 2026-12-27T05:20Z and 05:48Z); no count is affected.

**Versions.** Training: commit `98ea709d659101b60be6125dd2d85ff1ab17a8b8`. Evaluation: source files of commit `6cd1ad341621962cb086755d82dcd8321f19e4f8`, pod scripts of commit `33df9f79ad2f3ed495bf05d223c6deef5d096b70`. Checkpoints: `/mnt/runs/runs/l16-<cell>-s0/model.pt` on the Nautilus volume, sha256 in `analysis/clean-report.json` (`pins16`). Record of the bridge outcome: `LOG.md` 2026-12-26T20:10Z; of this reading: 2026-12-29T09:54Z.

## Reproduce the reading

```
R=results
/opt/homebrew/bin/python3.11 -I analysis/depth_reading.py clean \
  --bridge none-j=$R/eval-a100/bridge/none-j --bridge none-f=$R/eval-a100/bridge/none-f \
  --bridge dinov3-j=$R/eval-a100/bridge/dinov3-j --bridge dinov3-f=$R/eval-a100/bridge/dinov3-f \
  --pins16 $R/eval-a100/PINS16.json \
  --clean none-j=$R/eval-a100/clean/none-j --clean none-f=$R/eval-a100/clean/none-f \
  --clean dinov3-j=$R/eval-a100/clean/dinov3-j --clean dinov3-f=$R/eval-a100/clean/dinov3-f \
  --clean8 none-j=$R/clean8/none-j --clean8 dinov3-j=$R/clean8/dinov3-j
```

`results/` is on the Mac and not in git. Once `analysis/clean-report.json` exists, a rerun that gives the same values says so and one that differs stops. A second clean reading needs `--after-outcome` and is description only. Tests: `analysis/test_depth_reading.py`.
