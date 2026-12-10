# Two-card check of the 16-layer split: Job steps

Written 2026-12-10 by a vis-experiment worker from `../PLAN.md`, amendment "2026-12-10, planning lead" (line 171 onward), sections 3, 5 and 6. Nothing here has been rendered for submission, created on the cluster or submitted. The Job needs the user's go typed in the vis-experiment window, with the card type named, the GPU gate question asked and the 2.5 h pod limit stated (step 5). Labels: verified (read in the file and line named, or run this session), relayed (passed on by the lead), recalled (memory, not re-read today), speculative (arithmetic or a guess). Paths are from this folder unless they say otherwise.

## Time against the 2.5 h pod limit (read this first)

In plain words: on two L40S the check should take a bit under two hours, which leaves room under the 2.5 h limit. It can run past the limit if the runs volume is in one of its slow spells while part 2 writes its two large checkpoints, and on two L40 cards the margin is thinner still. If the limit is reached, the pod stops in the middle of part 2 (most likely during `none`), and the driver still prints what it has and the SUMMARY (the TERM path, not tested on the Mac). The design is not trimmed for this; the choice is the lead's (reading 2).

Estimate per phase on two L40S (all speculative arithmetic; the sources are measured):

| Phase | Typical | Slow end | Basis |
|---|---|---|---|
| card check, pip | 1 min | 1 min | pip 25 s: `../../2026-11-15-pretrained-start-pairings/results/train/dinov3-s0/stacking-encoders-pairings-train-dinov3-s0-2cflk.log` lines 39 and 41 (verified) |
| Wan staging and sha256, 3 shards (20.0 GB) | 3.5 min | 4 min | 2 shards (about 10 GB) staged in 60 s and checked by 98 s, same log lines 46 and 53 (verified), doubled |
| slice copy and MANIFEST check (3.8 GB) | 1 min | 3 min | the runs volume read a 6.83 GB file in 4 min 34 s on a bad day (`../../2026-11-15-pretrained-start-pairings/LOG.md` line 502, verified), about 25 MB/s |
| part 1, per configuration | 22 min | 34 min | below |
| part 2, per configuration | 17 min | 37 min | below |
| FILE blocks and SUMMARY | 1 min | 1 min | small files only |
| **Total, both configurations** | **about 1 h 25 min to 1 h 55 min** | **about 2 h 35 min** | the 2.5 h limit is 150 min |

Part 1 per configuration (8 layers, one card or the split pair, micro-batch 4, global batch 128): the state process (8-layer sweep from Wan, 40 to 59 s on one L40S, read this session from `../../2026-11-12-pretrained-start-sizing/results/run1/run.log` lines 25 to 63, whose launcher took 371 s for both configurations, `../../2026-11-12-pretrained-start-sizing/LOG.md` line 26, verified); five recorded runs of 5 steps at about 5 s per step (3.907 and 3.994 s at micro-batch 8, sizing `LOG.md` line 37, verified, times 1.29 for micro-batch 4, PLAN line 227) plus process start, the state load and about 14 GB of records each, about 1 to 1.5 min each, plus 27 GB of local checkpoint for A1 and S1 (fd16-run1 wrote 52.5 GB in 76 s to local disk, `../LOG.md` line 134, verified); four resume runs of 2 steps, about 0.5 to 1 min each; the model.pt check, 1 to 2 min; the verdict reading 68 GB of records from local disk, 3 to 6 min (no measurement); five trainer runs at 1 to 2 min each (a Wan load like the state process, 3 steps, a 20.5 GB checkpoint for the first legs, a 20.5 GB load into RAM for the second legs); two trainer compares at 1.5 to 2 min each (a rebuild of the start plus two model.pt reads).

Part 2 per configuration (16 layers on the split pair), from fd16-run1 on one A100 (`../results/fd16-run1/train.log` in the main checkout, gitignored, lines 1 to 63, read this session: the dinov3 long run's checkpoint line came at 525 s, line 30, and the launcher took 1,631 s for both configurations, line 63): the sweep from Wan and three more sweep points, 2 to 3.5 min; the global-batch steps at 8 (if it ran), 4 and 2, 3 to 4.5 min at the PLAN's predicted 10.1 to 11.3 s per step on two L40S (PLAN line 227, speculative there); the long run of 50 timed steps, 8.4 to 9.4 min under the 600 s budget; the checkpoint of about 52.5 GB to the runs volume, about 1.6 min at the usual 20.48 GB in 34 to 39 s (`../../2026-11-15-pretrained-start-pairings/results/train/dinov3-c-radiov4-s0/stacking-encoders-pairings-train-dinov3-c-radiov4-s0-dj992.log` lines 239, 373 and 506, verified), or 16 to 22 min in a slow spell (the same volume wrote 20.48 GB in 380 to 505 s, `../../2026-12-04-first-frame-mask-pair/results/train-logs/stacking-encoders-afm-train-dinov3-c-radiov4-s0-27w72.log` lines 1210, 1362 and 1512 in the main checkout, read this session).

On two L40 cards (8-layer step 6.211 s against 3.9 s on an L40S, PLAN line 227): part 1 grows by about 10 min in total, and part 2's long run is cut by its 600 s budget (about 35 of 50 steps, reported as `long_steps_run`), so the total is about 1 h 35 min to 2 h 10 min typical and over 2.5 h at the slow end (speculative). A6000 and A40: no step time measured for this model.

## Disk

Pod-local (`/work`, emptyDir 140Gi, ephemeral request 128Gi, limit 150Gi): Wan 20.0 GB (`../../../data/README.md` line 79, verified) and the slice 3.8 GB (3,794,624 KiB, `../LOG.md` line 84, verified) stay for the whole run. Part 1's peak per configuration is about 113 GB (105 GiB, speculative): the state 20.5 GB (`../../2026-11-15-pretrained-start-pairings/LOG.md` line 658, verified, 20.48 GB for the 8-layer ckpt.pt) plus five record sets of about 13.65 GB each (relayed, PLAN line 217, "about 14 GB per run"), or, earlier, two record sets plus one harness checkpoint pair (27.3 GB: ckpt 20.5 GB and model.pt 6.8 GB, the same LOG line) plus one resume record set. The driver orders the runs to keep only one checkpoint pair at a time, deletes each resume run's shards as soon as its record.json is saved, deletes the records and the state before the trainer runs, and empties the configuration's folder at its end. The trainer part holds about 61 GB (two checkpoints and three model.pt). Part 2 holds the 16-layer state, 39.4 GB (`../LOG.md` line 134, verified), on pod-local disk. The driver writes the measured peak to `disk-peak.txt` and prints it in the exit lines.

Runs volume (`/mnt/runs/sizing/fd16-split-check-try<N>/`): part 2's checkpoint and model.pt, about 52.5 GB while they exist, written, timed and deleted by the harness; the rest is JSON, text and per-command logs, a few MB.

## Pinned inputs

- Source commit `$C`: the commit that holds this folder and the split code (two_card_split.py, step_records.py and the harness and trainer changes of PR #205). The renderer reads every ConfigMap key from `$C` (`render_split_check.py` `KEYS`, 11 keys: the 9 src files plus `split_check.sh` and `split_check_tools.py`), and the pod checks each key's sha256 against the manifest (exit 19).
- Image `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime` and `setup_env.sh` (pip pins, Fast-WAM `7faa711`), as every training Job.
- Wan 2.2 TI2V-5B at `/mnt/proxy/models/Wan-AI/Wan2.2-TI2V-5B`: three shards, index and config, each checked against its sha256 in `split_check.sh` (the values of `../vast/stage_wan.py` lines 28 to 30 and `../../2026-11-30-action-first-frame-mask/jobs/job-train.template.yaml` lines 283 to 286, verified). Sixteen layers read all three shards.
- Slice `/mnt/runs/sizing/fd16-slice`, checked in the pod against its own `MANIFEST.sha256` (69 lines, `../LOG.md` line 84, verified).
- Card types and the torch name each pod expects (`EXPECT_CARD`): l40 "NVIDIA L40", l40s "NVIDIA L40S", a6000 "NVIDIA RTX A6000", a40 "NVIDIA A40". Seen as strings in saved logs (`../../2026-10-16-fastwam-step-bench/results/job.log`, torch's name for the A6000; `../../2026-10-27-proxy-calibration/results/logs/train-wave1c-dinov3-s0-a40-bj6bf.log`, nvidia-smi's for the A40; the L40 and L40S names in the pairing logs; verified as strings, that torch gives the A40 the same name as nvidia-smi is recalled).
- Results `/mnt/runs/sizing/fd16-split-check-try<N>/`; the driver refuses a folder that exists (exit 11). ConfigMap `stacking-encoders-fd16-split-check-src`. Job `stacking-encoders-fd16-split-check-try<N>`, label `experiment=stacking-fd16`.

## Steps

### 1. Mac checks

From this folder, one at a time:

    <python with torch 2.7.1 and Fast-WAM 7faa711> test_split_check_mac.py
    /opt/homebrew/bin/python3.11 test_render_split_check.py
    bash -n split_check.sh

and from `world-model-stacking-encoders/src`, one at a time, `test_two_card_split.py` and `test_step_records.py` with the same python. `test_render_split_check.py` reads `HEAD`, so it runs after the commit.

### 2. ConfigMap from the commit, with read-back

    C=<the 40-hex commit>
    python3.11 render_split_check.py configmap --commit $C --dir <scratchpad>/cm-$C

It writes the 11 files from `git show $C:<path>`, prints each sha256 and the kubectl commands. Run the create with `--dry-run=server -o yaml` first, then without. If a ConfigMap of that name exists from an earlier try (made by this session), delete it first; nothing else may be touched. Read back:

    kubectl -n aria-world get configmap stacking-encoders-fd16-split-check-src -o json > <scratchpad>/cm.json
    python3.11 render_split_check.py readback --commit $C --json <scratchpad>/cm.json

It must print `READBACK OK: all 11 keys equal commit $C`.

### 3. Render

    python3.11 render_split_check.py job --card <l40|l40s|a6000|a40> --commit $C --try <N>

It writes `rendered/job-fd16-split-check-<card>-try<N>.yaml` and refuses an existing file. The four card types differ only in the gpu.product line, the GPU resource name and `EXPECT_CARD` (check 3 of `test_render_split_check.py`).

### 4. Server dry run

    kubectl apply --dry-run=server -f rendered/job-fd16-split-check-<card>-try<N>.yaml

No error and no admission warning. Limits against requests: memory 38/32, cpu 2.4/2, ephemeral 150/128, all within 1.2 times.

### 5. The ask to the owner (vis-experiment window)

One message, with:
- the card type and why (the PLAN leaves it to the user, line 195 onward; L40S has the measured 8-layer fit and the fastest measured step);
- the GPU gate: the direction's GPUs and Jobs in `aria-world` counted from kubectl at that moment, plus 2 GPUs and 1 Job for this check, against 16 GPUs and 20 Jobs (`../../../STANDARDS.md` line 50; PLAN line 252). If the count goes over, the question to go over is in the same message;
- the limits: 2.5 h pod deadline from the pod's start, 48 h Job deadline from creation, and the plain statement from "Time against the 2.5 h pod limit" that the slow end can run past 2.5 h;
- the queue: a two-card pod may wait a day or more (PLAN decision item 8, line 245); at 24 h the session tells the user, nothing is cancelled automatically;
- that a failed or lost pod is not rerun without the user's word (backoffLimit 0).

Only the user's own go in that window counts; an OK relayed by another agent does not.

### 6. Submit

    kubectl create -f rendered/job-fd16-split-check-<card>-try<N>.yaml

Write the time in `../LOG.md`. Look at the queue at most every 20 to 30 minutes, no loop.

### 7. First-minutes check

As soon as the pod runs, read its log once (`kubectl -n aria-world logs job/stacking-encoders-fd16-split-check-try<N> | head -80`):
- `=== FD16 SPLIT CHECK`, then 11 `OK` lines for `/src`;
- the nvidia-smi table with two cards of one name, the two `[cards]` lines with the torch totals and the 0.9 lines, `[check] pre-cards: pass two '<name>' cards`, all within the first minute (`first-minute card check done at t=...`);
- a few minutes later: `[check] pre-disk`, `pre-wan` (5 files), `pre-slice` (69 lines), then `=== PHASE p1-dinov3-state`.

Stops in these minutes and what they mean: exit 19 the ConfigMap changed after the render (redo steps 2 to 4); 21 the cards differ or are not the type rendered; 11 the results folder exists (a new try number); 10 an environment fault in the manifest; 12 or 13 staging or a sha256 mismatch on the volumes; 14 the node's disk; 15 pip. Each is a stop and a report to the user, no rerun without the user's word.

During part 2, read DCGM utilization per card for the pod from NRP's public Prometheus (`DCGM_FI_DEV_GPU_UTIL`, `_standards/08-compute-nautilus.md` line 54) over the timed window the driver writes (`p2/<cfg>/timed-start.txt` plus `window_s` in `p2-report-<cfg>.json`); a node with no DCGM series is named as such (the same file, line 62). The pod's own nvidia-smi figure is in the report beside it.

### 8. What to read, in this order

1. The last line, `=== exit N`. 0: every check passed. 1: a check failed or a step did not finish. 143: a deadline or signal stopped it. Other codes: step 7.
2. `=== SUMMARY`. Its first line says `PART 1 FAILED` when any part 1 check failed; then, by PLAN decision item 1 (line 238), part 2 is not used for any run, and the rest is read for the report only.
3. `checks.txt` (a FILE block): one line per check, pass or fail.
4. Part 1, per configuration: `p1/<cfg>/verdict-table-<cfg>.txt` (each quantity, D, F and the rule by step, the ten worst tensors of the gradients and the updates), then `verdict-<cfg>.json`; `resume-compare-A1.json` and `resume-compare-S1.json` (reading 1); `model-check-S1.json`; `trainer-compare-a.json` and `trainer-compare-b.json` (the judged step 3, the resume step printed, the ten worst tensors); `records/*.json` (per-step scalars and hashes of every run).
5. Part 2, per configuration: `p2/<cfg>/p2-report-<cfg>.json` (per card: peak reserved by micro-batch against 0.9 of that card's torch total, margins in GB, the under-1.5 GB flag, the largest micro-batch that fits both cards; the global-batch steps; the long run's seconds per step and steps run; the checkpoint and model.pt write times and sizes; placement; parameters per card, for dinov3 against 1,693,031,424 and 1,591,248,071 from PLAN line 180; GPU use per card over the timed steps); the first-batch loss beside fd16-run1's `sanity-dinov3.json` (main checkout, `../results/fd16-run1/`), for information only; then `measure-<cfg>.json`.
6. The exit lines: `[gpu-summary]` per phase and card, `[cgroup] memory.peak` (the first host-memory reading at 16 layers), `[disk] peak use`.
7. Then the decision rule (PLAN lines 232 to 245), in its order.

### 9. Copy-off and checks

Into the main checkout's `experiments/2026-12-02-full-depth-sizing/results/split-check-try<N>/` (gitignored):

    kubectl -n aria-world logs job/stacking-encoders-fd16-split-check-try<N> > pod.log
    kubectl -n aria-world get job stacking-encoders-fd16-split-check-try<N> -o yaml > job-status.yaml
    kubectl -n aria-world get pod -l job-name=stacking-encoders-fd16-split-check-try<N> -o yaml > pod-status.yaml

Split the FILE blocks out of `pod.log` into files and check each against the sha256 and byte count in its header line (a few lines of python3.11: for each `=== FILE <name> sha256 <h> bytes <n>` take the lines up to `=== END <name>`, drop the one newline the driver adds after the file, compare). Every block must match. A mismatch means the log was cut; the folder on the runs volume is then the fallback, copied by a pod-to-destination Job (exec copies have failed before), which needs its own go. The per-command logs are in the pod log and in `/mnt/runs/sizing/fd16-split-check-try<N>/logs/`.

### 10. Ledger row

Append to `../../../compute/nautilus-job-times.csv` (header, line 1: `pod,job,experiment,gpus,node,created_utc,container_started_utc,ended_utc,queue_wait_h,run_h,phase,note`): the pod name, the Job, `2026-12-02-full-depth-sizing`, 2, the node, the Job's creation time, the container's `startedAt` and `finishedAt` from `pod-status.yaml`, the queue wait and run time in hours from those, the pod phase, and a note with the card type and the exit code. All read from kubectl, nothing estimated (`../../../CLAUDE.md`, "Ledger").

### 11. Delete

    kubectl -n aria-world delete job stacking-encoders-fd16-split-check-try<N>
    kubectl -n aria-world delete configmap stacking-encoders-fd16-split-check-src

Only after step 9's checks pass. The results folder on the runs volume is small and stays as the record. No GPU pod is left running.

## What this check does not cover

- A resume after a real preemption hours into a run (PLAN line 216).
- The harness resume against an uninterrupted run's step 6 (reading 1): the check compares the split pair with one card from the same saved state instead.
- The 16-layer trainer path: part 2 runs the harness only, as fd16-run1 did.
- Any card type other than the one measured (PLAN prediction 5, line 230), and memory creep past 50 steps.
- DCGM readings, which come from Prometheus outside the pod, read by the session.
- What the Mac dry run cannot show, printed at the end of `test_split_check_mac.py` (CUDA, the real sizes and times, the real inputs, the cluster, the pod-deadline path).

## Implementation readings for the lead

1. **The harness resume (PLAN line 213) cannot be run as written with the merged code.** `src/pretrained_sizing.py` `longrun` always starts its batch plan and its draws at step 0 (lines 801 and 802, `plan_batches(data, m, n_steps * k, args.seed)`, verified) and has no step offset or resume mode, so a run that loads the state saved after step 5 trains on the batches and draws of steps 1 and 2, not step 6, and no uninterrupted run reaches the same batch. What is built (no code change): A1 and S1 keep their checkpoint (`--ckpt-dir`, `--keep-ckpt`); each checkpoint serves as the state of two more runs of 2 recorded steps (the warm-up and 1 timed), one on the split pair and one on card 0; `resume-compare` judges the split one against the one-card one, both steps, by part 1's loss rule with F from part 1's verdict (largest over its steps), plus the batch, draw and start hashes. This shows that a state saved on either layout loads and steps the same on both, not that it continues a run exactly. Options: (a) accept this reading; (b) add a step offset to `longrun` in its own reviewed PR and a 6-step uninterrupted reference run; (c) drop the harness resume and rely on the trainer resume legs, which do test a resume against a straight run.
2. **Time.** The slow end of the estimate is past the 2.5 h pod limit (section above). Options: keep the design and accept the risk of losing the end of part 2; run part 2 as a second Job; or raise the pod limit, which narrows the margin to NRP's 180-minute idle look (PLAN line 221).
3. **Records stay on pod-local disk only.** The PLAN allows `/mnt/runs` when the node cannot give the local disk (line 217); the driver has no such path, because reading 68 GB of records per configuration from the runs volume at its slow single-stream speed (about 25 MB/s, see the time table) would take most of an hour. The ephemeral request is 128Gi, which some 48 GB nodes may not offer; the pod then stays pending.
4. **The trainer compare's start.** The trainer saves no start, so the update rule's start is rebuilt by `pretrained_train.build_and_init` from the straight run's config.json on its device (card 0). If the rebuild differed from the real start, the rule would be looser, never tighter; the report also gives the count of bit-equal tensors and the largest parameter difference per tensor.
5. **F for the trainer compare** comes from part 1's verdict, which used a constant learning rate; the trainer runs its own schedule (warm-up, lr 3e-5 at step 0 in the dry run). The loss and parts are judged at step 3 only; the gradient norm is reported, not judged (the PLAN names the loss and parts). The trainer runs use its defaults (global batch 128, 10 epochs, 16 buffer episodes, 32 read threads) with `--micro-batch 4 --seed 0 --keep 0-7`.
6. **Host memory** 32Gi / 38Gi is the 8-layer resume value (`../../2026-11-30-action-first-frame-mask/jobs/job-train.template.yaml` lines 77 and 78); no 16-layer run measured host memory (`../LOG.md` line 68, reading 11). The exit lines print `memory.peak`.
7. **One state per configuration, made once** by the sweep from Wan at micro-batch 1 on card 0; A1, A2, A3, S1, S2 and the resume runs are fresh processes. `--long-steps 4` records 5 steps (`OPT_WARMUP + long_steps`, `src/pretrained_sizing.py` line 801, verified; the dry run's verdict compares 5 steps).
8. **Wan staging** copies all three shards to pod-local disk for both parts (8 layers need fewer), for one code path.
9. **GPU sampler** is nvidia-smi's own loop (`-l 5`) in the background, no `sleep`; the timed window starts at the `[longrun] step 1/` line (the end of the warm-up step) and lasts the sum of the timed steps plus the median assembly time per step.
10. **Retries:** backoffLimit 0 and no pod failure policy, so a preempted pod ends the Job instead of starting again (PLAN item 8). A twin Job on a second card type is not built; it would need another Job name and the claim guard of PR #165.
11. **Part 2's flags** are fd16-run1's with `--ms 1,2,4,8` (fd16-run1 also ran 16; the PLAN's part 2 names 1 to 8, line 219), one launcher per configuration, and the split flags.
12. **`EXPECT_CARD`** stops a pod on a card name other than the rendered type in its first minute; the names come from saved logs (pinned inputs), and a wrong name costs one queue wait.
