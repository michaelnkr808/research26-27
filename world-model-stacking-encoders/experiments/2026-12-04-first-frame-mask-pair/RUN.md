# DINOv3 + C-RADIOv4 under the first-frame mask: Job steps

Written 2026-12-04 by vis-experiment (PLAN "Hand-off"). The Jobs are the first-frame-mask experiment's (`../2026-11-30-action-first-frame-mask/jobs/`): its `render.sh` takes the config `dinov3+c-radiov4` since this PR, with the stage 2 pair's resources. **Preparing and submitting each need the user's go in the vis-experiment window; nothing is submitted before the nine clean passes of the mask experiment are read** (PLAN "Start condition").

## Pinned (for the planning lead to confirm)

- **Source commit** `$C` = `92edabcb56b63180b1a9292a742f556dac254219`, the three mask checkpoints' (PLAN "Design"). This PR changes no file in either ConfigMap (only `src/test_action_mask.py`, a Mac test).
- **Run folder** `/mnt/runs/runs/afm-dinov3-c-radiov4-s0` on `stacking-encoders-runs` (new; no stage 2 or mask folder is touched).
- **Records** `/mnt/proxy/rollouts/afm/dinov3-c-radiov4-s0/`: `clean-e<41,42,43>-shard<i>of4-try<T>.jsonl` and `lp-shard<i>of16-try<T>.jsonl`.
- **Jobs** `stacking-encoders-afm-train-dinov3-c-radiov4-s0`, `stacking-encoders-afm-clean-dinov3-c-radiov4-s0-e<k>`, `stacking-encoders-afm-lp-dinov3-c-radiov4-s0`; label `experiment=stacking-afm`, `config=dinov3-c-radiov4`.
- **Analysis** `analysis/pair_reading.py` (this folder): Y_k / B_k per pass with coverage, the means, d(P - m) and per pass, the direction labels and "passes disagree", d(dinov3 - none). Checked on stage 2's joint-mask LIBERO-Plus records (LOG).

## Training (one Job)

1. ConfigMap `stacking-encoders-afm-train-src` from `$C`'s 7 files (it was deleted after the three mask trainings, mask LOG 2026-12-03 01:35Z), server dry run first, every key read back against `git show $C:...` (mask RUN.md training steps 1 and 2).
2. GPUs held or Pending by our pods + 1 at most 16 (the direction's gate since STANDARDS PR #142; this line said 8 when written). Free space on `stacking-encoders-runs` at least 40 GB.
3. The rendered `jobs/rendered/job-train-dinov3-c-radiov4-s0.yaml` (re-render only if `$C` changes). Log the submit, server dry run, create.
4. First-minutes check (Hand-off (iii)): `MODE: fresh`, the flags line with `--action-mask first_frame` and `--config dinov3+c-radiov4`, the `[first batch]` VAE, DINOv3 and C-RADIOv4 loss terms against the stage 2 pair's log (expected bit-equal), micro-batch 8 fits (peak reserved under 0.9 x card memory; otherwise a stop for the user, not a drop to 4), step time and projection against the 65 h cap, host memory, GPU use.
5. At the end: `=== MODEL` sha256 into `LOG.md`, log to `results/train-logs/`, ledger row, Job deleted.

## Evaluation (after training; one go per Job)

6. Clean seed 41 first: `./render.sh clean dinov3+c-radiov4 41 --model-sha <sha> --parallel <P> --commit $C`; gate G1 on it (36; PLAN "Evaluation"). Then LIBERO-Plus (`./render.sh lp dinov3+c-radiov4 --model-sha <sha> --parallel <P> --commit $C`) and clean 42 and 43, as cards free up under the 8-GPU gate. Each submit logged before any outcome; coverage, logs, ledger and delete as the mask RUN.md.
7. Reading only when all three passes of all four checkpoints are complete on both benchmarks, in one run: `/opt/homebrew/bin/python3.11 -I analysis/pair_reading.py --clean pair=DIR --clean dinov3=DIR --clean c-radiov4=DIR --clean none=DIR --lp pair=DIR --lp dinov3=DIR --lp c-radiov4=DIR --lp none=DIR [--g1-no-fault]`, DIRs holding the records bodies saved from the pod logs (one checkpoint per DIR). It applies the coverage rule, the validity gate, G1, the labels and prints exactly one case or why there is none. Tests: `analysis/test_pair_reading.py` (synthetic records).

## Two Jobs, one run: the A6000 twin and the claim (2026-12-05)

- **Why:** the L40 Job waited from 2026-12-04 10:33Z with no free L40 / L40S in the usable set (LOG 2026-12-04T18:36Z, 2026-12-05T09:06Z). On the user's go a twin asks for an RTX A6000 (`jobs/rendered/job-train-dinov3-c-radiov4-s0-a6000.yaml` in the mask experiment; its header lists every change from the L40 render). Card set in the pair PLAN amendment of 2026-12-05 (the lead's).
- **One OUT folder, one run:** both Jobs write `/mnt/runs/runs/afm-dinov3-c-radiov4-s0`. The claim lines in both (the mask experiment's `jobs/job-train.template.yaml`, rendered; the same lines in the twin) run before MODE and before anything in OUT: `mkdir $OUT.claim` (atomic on CephFS) and write the pod's Job name (downward API label `batch.kubernetes.io/job-name`) to `$OUT.claim/job`. A pod of the same Job name goes on (a retry, or a Job recreated under that name). A pod of the other Job, a claim folder whose `job` file is missing or empty, or an empty JOB_NAME: exit 21 (FailJob), nothing written in OUT. The script prints one `CLAIM:` line naming the case.
- **No Job removes the claim.** It is removed only by hand, with a LOG line saying why (for example the claiming Job failed for good and a new Job of the other name must run).
- **Submit:** both Jobs are deleted and recreated from these renders (the user's go, one per Job), only while neither pod has a node. If one has a node by then, that Job is the run, the other is deleted and not recreated (lead, 2026-12-05).
- **Watcher (convenience, not the guard):** `results/watcher/pair-race-watcher-v2.sh` in the main checkout deletes the Job still without a node once the other has one, so the loser does not sit in the queue (LOG 2026-12-05T09:09Z).
- **Checks (2026-12-05, PR):** the claim lines run in a local bash harness against a temp folder: no claim -> took it, exit 0; claim by self -> going on, exit 0; claim by the other Job -> exit 21; claim folder with no `job` file, or an empty one -> exit 21 (fails closed); empty JOB_NAME -> exit 21; 20 runs of both Jobs started at once on one folder -> exactly one exit 0 each time. Server dry run of both renders under temporary names (the real names exist).
