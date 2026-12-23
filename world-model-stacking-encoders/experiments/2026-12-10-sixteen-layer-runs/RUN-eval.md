# Sixteen-layer runs: evaluation Job steps

Written 2026-12-23. Nothing here has been submitted. **Every Job needs the owner's own yes, one per Job** (workspace `CLAUDE.md`, "Rules for every agent"). Option E1: 48 GB Nautilus cards, fp32 weights with bf16 autocast, as in every 8-layer evaluation. "The PLAN" is this folder's `PLAN.md`; paths are relative to this folder. Training Jobs: `RUN.md`.

## The Jobs, in the order they may run

| stage | Jobs | what each does | may be submitted when |
|---|---|---|---|
| bridge | 4 (`bridge <cell>`) | an 8-layer checkpoint, one clean pass at evaluation seed 41 on the 48 GB card (4 shards of 500) | the owner's yes |
| smoke | 1 per configuration (`smoke none-j`, `smoke dinov3-j`) | a 16-layer checkpoint, timing-only: 40 clean and 28 LIBERO-Plus episodes, no outcome computed | its training run ended; the owner's yes |
| clean | 12 (`clean <cell> <seed>`) | one clean pass of a 16-layer checkpoint (4 shards of 500) | the bridge was read and says "matches"; the smoke's GPU use is at or above 40%; the owner's yes |
| LIBERO-Plus | 4 (`lp <cell>`) | the three passes, 10,030 episodes under seeds 41, 42, 43 (16 shards) | as clean; its outcome is read after all 12 clean passes (PLAN "Order of reading") |

Cells: `none-j`, `dinov3-j` (joint mask), `none-f`, `dinov3-f` (first-frame mask), the names `analysis/depth_reading.py` uses.

- **"bridge fails" stops everything after it** until the owner has chosen among the PLAN's options for case V. The bridge is read first, with `analysis/depth_reading.py bridge`.
- **GPU use under 40% after raising `--envs`** on the 48 GB card is a stop for the owner (PLAN step 8).
- **Gate:** at most 16 GPUs and 20 Jobs, all of ours counted. The four training runs hold 4 GPUs.

## What the Jobs are made of

- **Protocol: the 8-layer evaluation's own templates**, `../2026-11-30-action-first-frame-mask/jobs/job-{clean,lp}-eval.template.yaml` and `../2026-11-15-pretrained-start-pairings/jobs/job-smoke.template.yaml`, by exact replacements in `jobs/render_eval.py`, each asserted. Same episodes, evaluation seeds, order, 4 environments, CUDA graph, image and environment bundle (`9182f8131559`).
- **Code:** no ConfigMap and no script in the Job object. The init container checks 11 evaluation files (and the LIBERO-Plus episode list for `lp`) out of the public repository at `EVAL_COMMIT` = `6cd1ad341621962cb086755d82dcd8321f19e4f8`, and the pod script at the script commit `$S`; one sha256 over the files is checked first (exit 19). Against the commit of the finished 8-layer clean shards of the diagnosis (3d2a1cb) only `rollout.py` differs, by `--expect-layers` (PR #247).
- **What differs from the 8-layer Jobs, all of it:**
  1. Card: `NVIDIA-L40` or `NVIDIA-L40S` in place of `NVIDIA-L4`. The pod prints `CARD ...` and stops (15) on another one.
  2. `--expect-layers 8` for the bridge, `16` for the rest; every record carries `layers` and `action_mask`.
  3. The mask check compares the checkpoint's `config.json` with the cell, for both masks (exit 13).
  4. Records in `/mnt/proxy/rollouts/l16/<stage>/<cell>/`, logs `/mnt/proxy/logs/l16-<stage>-<cell>-...`; no folder of an earlier experiment.
  5. A shard whose records are complete ends after the checkpoint hash, before the restore and the model load (the LIBERO-Plus template did this before the hash; the clean one not at all).
  6. Clean shards no longer end each other: `maxFailedIndexes` 4 in place of 0, so a rollout that keeps raising costs its own shard only.
  7. Host memory for 16 layers 36Gi / 43Gi in place of 28Gi / 33Gi: `model.pt` is about 13.1 GB against 6.7 to 6.8 GB (speculative until the smoke prints it).
  8. Job deadline: 7 days of queue in place of 20 h; TTL 7 days in place of 1.
- **Time caps:** twice the timing-only time of a shard, as at 8 layers. The bridge uses the L4 rates of the 8-layer smokes (215 episodes per hour for `none`, 145 for `dinov3`); clean and LIBERO-Plus need `--rate` from the 16-layer smoke. A cap that is hit costs a retry that resumes.

## Steps

1. **Mac checks**, from this folder: `python3.11 jobs/test_render_eval.py` and `python3.11 -I analysis/test_depth_reading.py`, both "all ok".
2. **Script commit:** `S=$(git log -1 --format=%H origin/main -- jobs/eval_clean_pod.sh jobs/eval_lp_pod.sh jobs/eval_smoke_pod.sh)`. The scripts are derived: change `render_eval.py`, run `render_eval.py script`, commit.
3. **Render:** `python3.11 jobs/render_eval.py bridge none-j --script-commit $S`, and so on. The four bridge files are in `jobs/rendered/`. The others need the `=== MODEL` sha256 of the training log (`--model-sha`), which exists when a run has ended, so they are rendered then.
4. **Before each submit:** `python3.11 ../../compute/code_from_git.py check FILE` says ok; NRP's `nrp_preflight.py FILE` ends in `RESULT=ok`; `kubectl create --dry-run=server -f FILE` passes; no Job of the same name exists; the gate holds. Then `kubectl create -f FILE`. The `LOG.md` entry names date, checkpoint and evaluation seed before any outcome is read.
5. **First minutes** of the first pod of each Job: `kubectl logs POD -c code` shows two `code: commit ... checked out` lines; the pod log shows `CARD`, `env bundle key: 9182f8131559`, `DEPTH <n> layers in both experts, fp32 weights`. After about 15 and 60 minutes: the `[gpu]` samples. The bridge has no smoke before it, so its GPU use on the bigger card is first seen here: under 40% over the rollout phase goes to the owner.
6. **Smoke, read:** GPU memory (`[gpu]` samples), `[gpu-summary]` of each rollout phase, `[cgroup]` lines, the card, and the rate: episodes divided by the pass's wall time, for LIBERO-Plus weighted by cell size as in `../2026-11-15-pretrained-start-pairings/jobs/lp_timing_rate.py`.
7. **Each finished pod:** save its log and pod JSON the same day into `results/eval/<stage>/<cell>/` (one folder for all evaluation seeds of a cell: `depth_reading.py` reads one folder per cell), one log per shard, that of the last attempt. Ledger row. A failed shard's log goes to `results/eval/<stage>/<cell>-failed/`.
8. **A rollout that raises** fails its shard's pod; Kubernetes reruns the shard twice, which reruns that rollout. If it still raises, the lead reads the error text and keys, the records file is copied from the volume next to the log, and the log is named with `--errors-read` (header of `depth_reading.py`, R11).
9. **Reading:** `depth_reading.py bridge`, then `clean` (its report `analysis/clean-report.json` is committed at once), then `full`. The lead recounts before any case is named.

## Readings for the planning lead to confirm

- **E-a.** L40 and L40S both count as "the 48 GB card"; a stage may run on both, and each log names its card.
- **E-b.** The smoke runs once per configuration, on the joint-mask checkpoint; both masks read the same network, and a first-frame cell can be rendered too.
- **E-c.** `maxFailedIndexes` 4 for clean (difference 6), so that the coverage rule decides about a raising rollout, not the Job.
- **E-d.** The bridge runs before any smoke, so its GPU use is watched in its first hour, not measured beforehand.

## Not tested

A run on a real card; the memory, speed and GPU use of a 16-layer model on an L40; the size and time of the checkout with the 2.1 MB episode list on a node; the server dry run of these files (it contacts the cluster and belongs to step 4).
