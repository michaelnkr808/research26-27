# Action first-frame mask: Job steps

Written 2026-11-30 by vis-experiment. These are the stage 2 steps (`../../2026-11-15-pretrained-start-pairings/jobs/RUN-stage2-train.md` and `RUN-stage2-eval.md`) with this experiment's names; where a step says "as stage 2", the stage 2 file holds the detail. **Every Job needs the user's go in the vis-experiment window** (one go for the three training Jobs; one per evaluation Job).

## Names (all new; nothing of stage 1 or stage 2 is read for writing, resumed or overwritten)

| what | training | clean evaluation |
|---|---|---|
| Job | `stacking-encoders-afm-train-<cfg>-s0` | `stacking-encoders-afm-clean-<cfg>-s0-e<41,42,43>` |
| label | `experiment=stacking-afm` | same, plus `evalseed` |
| ConfigMap | `stacking-encoders-afm-train-src` (7 keys) | `stacking-encoders-afm-eval-src` (11 keys) |
| run folder | `/mnt/runs/runs/afm-<cfg>-s0` on `stacking-encoders-runs` | read-only mount of the same |
| records | | `/mnt/proxy/rollouts/afm/<cfg>-s0/clean-e<seed>-shard<i>of4-try<T>.jsonl` |

`<cfg>` is `none`, `dinov3` or `c-radiov4` (render.sh refuses anything else). Stage 2's folders are `pairings-<cfg>-s0` and stage 1's `baseline-none-s0`; the `afm-` prefix keeps them apart.

## Training (three Jobs, in parallel)

1. Source commit `$C` = the merge of the switch PR on `main`. From the repository root, with `P=world-model-stacking-encoders/src`: `git diff 2a9c058 $C -- $P/pretrained_sizing.py $P/action_expert_init.py $P/diagnostics.py $P/t5_cache.py $P/setup_env.sh` and the same from `c2a2e16` (stage 2's dinov3 and c-radiov4 training commits) print nothing; the `pretrained_train.py` and `proxy_wam.py` diff is the switch PR's only.
2. Create `stacking-encoders-afm-train-src` from `$C`'s 7 files (`--dry-run=server` first), read each key back against `git show $C:...` (as stage 2 step 3). Never edit it while a training Job of this experiment exists.
3. Caps: GPUs held or Pending by our pods plus 3 at most 8; free space on `stacking-encoders-runs` at least 40 GB x 3 (read from the last pod's `df` line or a small read-only pod, asked first).
4. `./render.sh train <cfg> --commit $C` for each config; `remaining FILL_ placeholders:` empty; `grep -cE '^ +[0-9a-f]{64}  '` prints 11; no sleep, toleration or priorityClass. Commit the rendered files.
5. `kubectl create --dry-run=server -f`, then `kubectl create -f`. Note the creation times in `LOG.md`.
6. Watch the first optimizer steps (they are the smoke, done check (iv); lead 2026-11-30): micro-batch fit (peak reserved under 0.9 x card memory at micro-batch 8), `[projection]` against the cap, data wait, GPU use, `MODE: fresh`, the flags line with `--action-mask first_frame`, host memory: as stage 2 step 8. A pod still Pending 2 h after creation: tell the lead.
7. At the end: the `=== MODEL` sha256 per run goes into `LOG.md`; logs saved to `../results/`; ledger rows; Jobs deleted after their logs are saved.

## Clean evaluation (per checkpoint and evaluation seed; seed 41 first for all three)

1. ConfigMap `stacking-encoders-afm-eval-src` from `$C`'s 11 eval keys, read back (as stage 2). From the repository root: `git diff 2a9c058 $C -- $P/rollout.py $P/lp_eval.py $P/t5_cache.py $P/diagnostics.py $P/extract_fastwam.py $P/extract_features.py $P/fastwam_data.py $P/setup_env.sh $P/setup_sim.sh $P/env_bundle.sh` (stage 2's clean-eval commit) prints nothing, and the `proxy_wam.py` diff is the switch only, so the evaluation code is stage 2's apart from the mask. The env bundle key must still print `9182f8131559`.
2. `./render.sh clean <cfg> <evalseed> --model-sha <=== MODEL sha256> --commit $C`. Log the submit (date, checkpoint, evaluation seed) in `LOG.md` before reading any outcome (PLAN "Test-set use").
3. Server dry run, create. The pod aborts unless the checkpoint's `config.json` carries `"action_mask": "first_frame"`, and unless `model.pt` matches the rendered sha256.
4. Coverage and reruns as PLAN "Evaluation". Records, logs, ledger, delete.
