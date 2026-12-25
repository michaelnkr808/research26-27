# Sixteen-layer runs: evaluation Job steps

Written 2026-12-23; the A100 was added 2026-12-25. Submitted so far: the L40/L40S bridge Job `none-j` only (`LOG.md`). **Every Job needs the owner's own yes, one per Job** (workspace `CLAUDE.md`, "Rules for every agent"). Option E1: 48 GB Nautilus cards or the 80 GB A100, fp32 weights with bf16 autocast, as in every 8-layer evaluation. "The PLAN" is this folder's `PLAN.md`; paths are relative to this folder. Training Jobs: `RUN.md`.

## The Jobs, in the order they may run

| stage | Jobs | what each does | may be submitted when |
|---|---|---|---|
| bridge | 4 (`bridge <cell>`) | an 8-layer checkpoint, one clean pass at evaluation seed 41 on the chosen card (4 shards of 500) | the owner's yes |
| smoke | 1 per configuration (`smoke none-j`, `smoke dinov3-j`) | a 16-layer checkpoint, timing-only: 40 clean and 28 LIBERO-Plus episodes, no outcome computed | the bridge was read and says "matches" (PLAN steps 7 and 8); its training run ended; the owner's yes |
| clean | 12 (`clean <cell> <seed>`) | one clean pass of a 16-layer checkpoint (4 shards of 500) | as smoke; the smoke's GPU use is at or above 40%; the owner's yes |
| LIBERO-Plus | 4 (`lp <cell>`) | the three passes, 10,030 episodes under seeds 41, 42, 43 (16 shards) | as clean; its outcome is read after all 12 clean passes (PLAN "Order of reading") |

**The card is chosen once** (PLAN, amendment of 2026-12-25): `--card l40` (L40 or L40S) or `--card a100` for the bridge and for every 16-layer Job, with the same `--envs`. `depth_reading.py` stops on a mix. The owner's go for the first A100 bridge Job makes it the A100. No L40/L40S bridge outcome is opened before the card is fixed, nor, once it is the A100, before the A100 bridge has been read, unless the owner goes back to the L40/L40S after an A100 stop before any outcome.

**Training comes before A100 evaluation** (PLAN, same amendment): our A100 evaluation pods, pending ones included, never number more than the training runs that have ended. Count both at each submit: `kubectl -n aria-world get jobs` for the `stacking-encoders-l16-train-*` Jobs that are Complete (or gone after a Complete that `LOG.md` records, or given up by the owner), and add the new Job's `parallelism` to our A100 evaluation pods. A bridge or clean Job has 2 pods, a smoke 1, a LIBERO-Plus Job 4 (`--parallel` lowers it). While a training run is unfinished, look at its pod at every check: if a replacement stays Pending and an evaluation pod of ours holds an A100, stop and tell the lead; ending an evaluation pod is the owner's call.

Cells: `none-j`, `dinov3-j` (joint mask), `none-f`, `dinov3-f` (first-frame mask), the names `analysis/depth_reading.py` uses.

- **"bridge fails" stops everything after it** until the owner has chosen among the PLAN's options for case V. The bridge is read first, with `analysis/depth_reading.py bridge`.
- **GPU use under 40% after raising `--envs`** on the chosen card is a stop for the owner (PLAN step 8). Records and logs carry the number of environments (`envs<N>`), so a Job with another `--envs` starts afresh. Another number of environments than the bridge's needs a bridge with that number first, which is a second try and the owner's choice if a bridge outcome was already read (PLAN, amendment of 2026-12-25), and is one more difference from the 8-layer evaluations, to be named in the reading.
- **Gate:** at most 16 GPUs and 20 Jobs, all of ours counted, pending pods too. Count at every submit. On 2026-12-23 the four training runs and the six clean diagnosis Jobs are already at 16, so a bridge Job waits until some of those have ended, or the owner is asked about the gate. The two places that `none-j` and `none-f` free when their training ends go to the first A100 bridge Job, on the owner's go, before the diagnosis's c-radiov4 evaluation seed 43 Job (PLAN, amendment of 2026-12-25).
- **The first bridge Job goes alone.** Its GPU use over the rollout phase is read after about an hour; the other three follow only if it is above 40%. NRP allows a user at most 4 pods outside its usage ranges at once (`../../../_standards/08-compute-nautilus.md` line 51), and a faster card waits longer for the simulator (speculative; on the L4 the `none-j` clean pass at seed 41 ran at 72 to 73% over the whole pod). It is a `none` cell, `none-j`: with no encoder on the GPU it is the likelier one to fall under 40% (speculative).

## What the Jobs are made of

- **Protocol: the 8-layer evaluation's own templates**, `../2026-11-30-action-first-frame-mask/jobs/job-{clean,lp}-eval.template.yaml` and `../2026-11-15-pretrained-start-pairings/jobs/job-smoke.template.yaml`, by exact replacements in `jobs/render_eval.py`, each asserted. Same episodes, evaluation seeds, order, 4 environments, CUDA graph, image and environment bundle (`9182f8131559`).
- **Code:** no ConfigMap and no script in the Job object. The init container checks 11 evaluation files (and the LIBERO-Plus episode list for `lp`) out of the public repository at `EVAL_COMMIT` = `6cd1ad341621962cb086755d82dcd8321f19e4f8`, and the pod script at the script commit `$S`; one sha256 over the files is checked first (exit 19). How it differs from the code of the 8-layer passes is difference 9 below.
- **What differs from the 8-layer Jobs, all of it:**
  1. Card: `NVIDIA-L40` or `NVIDIA-L40S` in place of `NVIDIA-L4`, or with `--card a100` one `nvidia.com/a100` of the two 80 GB products (quota `a100-limit`, 4). The pod prints `CARD ...` and stops (15) on another one.
  2. `--expect-layers 8` for the bridge, `16` for the rest; every record carries `layers` and `action_mask`.
  3. The mask check compares the checkpoint's `config.json` with the cell, for both masks (exit 13). A missing file reads as the joint mask and the log says so; the sha256 pin and the `action_mask` in every record, taken from `model.pt`, cover that case.
  4. Records in `/mnt/proxy/rollouts/l16/<stage>/<cell>/envs<N>/`, logs `/mnt/proxy/logs/l16-<stage>-<cell>-envs<N>-...` (the L40 files of script commit `60b9d4d5` have no `envs` part; they run 4); for the A100 `l16-a100` in place of `l16` in both and in the Job name, so no file or name is shared between the cards; no folder of an earlier experiment.
  5. A shard whose records are complete ends after the checkpoint hash, before the restore and the model load (the LIBERO-Plus template did this before the hash; the clean one not at all).
  6. Clean shards no longer end each other: `maxFailedIndexes` 4 in place of 0, so a rollout that keeps raising costs its own shard only.
  7. Host memory for 16 layers 36Gi / 43Gi in place of 28Gi / 33Gi: `model.pt` is about 13.1 GB against 6.7 to 6.8 GB (speculative). The smoke prints the largest process memory it saw (`[cgroup] anon max`, sampled every 5 s, model load included); `memory.peak` counts the page cache too and sat at the limit at 8 layers.
     CPU (4) and memory (28Gi / 33Gi at 8 layers) stay as on the L4 for both cards. Measured on the diagnosis's L4 pods (2026-12-25): clean pods used 1.6 to 2.2 cores on average (36 pod logs) and at most 2.4 over five minutes, LIBERO-Plus pods 2.3 to 2.8 (46 pod logs); process memory of clean pods reached 13.0 GiB (Prometheus `container_memory_rss`; no reading left for the LIBERO-Plus pods), and the rest up to the limit is page cache. A faster card asks the simulators for more CPU per second (speculative); the first bridge Job shows it (`pod cpu` in the `resources` lines).
  8. Job deadline: 7 days of queue in place of 20 h; TTL 7 days in place of 1.
  9. Code. The four L4 passes the bridge is compared with ran on three older commits: `none-j` on 2b9d39ce, `dinov3-j` on 2a9c0583, both first-frame cells on 92edabcb. Against all three, `rollout.py`, `proxy_wam.py` and `lp_eval.py` differ; against 2b9d39ce also `extract_fastwam.py` and `extract_features.py`. The diffs were read (2026-12-23) and none changes an action when `--t-d` is not given: the `t_d` switch and its checks (without it the loop is the old one), the mask option (its default is the old mask), the depth check and the two new record fields, flushes before file renames, table code that rollouts do not call, and the DINOv3 download pinned to the revision that was the repository's head since 2025-08-19 (the comment in `extract_features.py`). That is a reading of the code, not a run: if the bridge fails, the code is a second suspect beside the card, and rerunning a cell on an L4 with this code would separate them.
- **Time caps:** twice the timing-only time of a shard, as at 8 layers. The bridge uses the L4 rates of the 8-layer smokes (215 episodes per hour for `none`, 145 for `dinov3`); clean and LIBERO-Plus need `--rate` from the 16-layer smoke. A cap that is hit costs a retry that resumes.

## Steps

1. **Mac checks**, from this folder: `python3.11 jobs/test_render_eval.py` and `python3.11 -I analysis/test_depth_reading.py`, both "all ok".
2. **Script commit:** `S=$(git log -1 --format=%H origin/main -- jobs/eval_clean_pod.sh jobs/eval_lp_pod.sh jobs/eval_smoke_pod.sh)`. The scripts are derived: change `render_eval.py`, run `render_eval.py script`, commit.
3. **Render:** `python3.11 jobs/render_eval.py bridge none-j --card a100 --script-commit $S`, and so on (`--card` is required). The four bridge files of each card are in `jobs/rendered/` (`job-a100-bridge-*` for the A100; the L40 files were rendered before `--card` existed, from script commit `60b9d4d5`, and are kept as submitted; a resubmit of one uses that same file, so that it finds its records). The others need the `=== MODEL` sha256 of the training log (`--model-sha`), which exists when a run has ended, so they are rendered then.
4. **Before each submit:** `python3.11 ../../compute/code_from_git.py check FILE` says ok; NRP's `nrp_preflight.py FILE` ends in `RESULT=ok`; `kubectl create --dry-run=server -f FILE` passes; no Job of the same name exists; the gate holds. Then `kubectl create -f FILE`. The `LOG.md` entry names date, checkpoint and evaluation seed before any outcome is read.
5. **First minutes** of the first pod of each Job: `kubectl logs POD -c code` shows two `code: commit ... checked out` lines; the pod log shows `CARD`, `env bundle key: 9182f8131559`, `DEPTH <n> layers in both experts, fp32 weights`. After about 15 and 60 minutes: the `[gpu]` samples. The bridge has no smoke before it, so its GPU use on the bigger card is first seen here: under 40% over the rollout phase goes to the owner.
6. **Smoke, read:** GPU memory (`[gpu]` samples), `[gpu-summary]` of each rollout phase, `[cgroup]` lines, the card, and the rate: episodes divided by the pass's wall time, for LIBERO-Plus weighted by cell size as in `../2026-11-15-pretrained-start-pairings/jobs/lp_timing_rate.py`.
7. **Each finished pod:** save its log and pod JSON the same day into `results/eval/<stage>/<cell>/` (`results/eval-a100/<stage>/<cell>/` for the A100; one folder for all evaluation seeds of a cell: `depth_reading.py` reads one folder per cell), one log per shard, that of the last attempt. Ledger row. A failed shard's log goes to `<cell>-failed/` beside the cell's folder, a bridge at another number of environments to `<cell>-envs<N>/`.
8. **A rollout that raises** fails its shard's pod; Kubernetes reruns the shard twice, which reruns that rollout. If it still raises, the lead reads the error text and keys, the records file is copied from the volume next to the log, and the log is named with `--errors-read` (header of `depth_reading.py`, R11).
9. **Reading:** `depth_reading.py bridge`, then `clean` (its report `analysis/clean-report.json` is committed at once), then `full`. The lead recounts before any case is named. After a reading, `analysis/also_reported.py outcomes` prints the PLAN's "Also reported" tables from the same records (it opens only what that reading's report holds); its `training` stage needs only training logs and may run when a run ends.

## Readings for the planning lead to confirm

- **E-a.** L40 and L40S both count as one card type, and so do the SXM4 and the PCIe 80 GB A100; a stage may run on both of a type, and each log names its card.
- **E-b.** The smoke runs once per configuration, on the joint-mask checkpoint; both masks read the same network, and a first-frame cell can be rendered too.
- **E-c.** `maxFailedIndexes` 4 for clean (difference 6), so that the coverage rule decides about a raising rollout, not the Job.
- **E-d.** The bridge runs before any smoke, so its GPU use is not measured beforehand: the first bridge Job goes alone and its GPU use, not its outcome, is read before the other three.

## Known and left as is

- A depth or precision mismatch makes `rollout.py` exit 1, so Kubernetes retries it twice although it cannot succeed. The sha256 pin comes first, so this needs a wrongly pinned checkpoint.

## Not tested

A run on a real card; whether the simulator draws on an A100 (EGL) in this image; the memory, speed and GPU use of a rollout pod on an L40 or an A100; the size and time of the checkout with the 2.1 MB episode list on a node; the server dry run of these files (it contacts the cluster and belongs to step 4).
