# Two-card check of the 16-layer split: two Jobs, step by step

Written 2026-12-10 and restructured 2026-12-11 by a vis-experiment worker from `../PLAN.md`, amendment "2026-12-10, planning lead" (line 171 onward), sections 3, 5 and 6, and its 2026-12-11 clarification (PLAN line 210: two Jobs, each on the user's own go). Nothing here has been rendered for submission, created on the cluster or submitted. Labels: verified (read in the file and line named, or run this session), relayed (passed on by the lead), recalled (memory, not re-read today), speculative (arithmetic or a guess). Paths are from this folder unless they say otherwise.

**The order.** Job 1 is part 1: the 8-layer equality runs, the harness item and the trainer legs. Job 2 is part 2: the 16-layer measurement with the placement check. Since the PLAN amendment of 2026-12-19 ("Job 2 of the two-card check may be submitted before the re-check's verdict") Job 2 may be asked for and submitted while the re-check of part 1 is Pending, running or unread; it is still its own Job on the owner's own go, typed in the experiment window (section "Job 2 beside the re-check" below). What does not change is the order of reading: decision item 8 (PLAN line 246) first; then item 1 (line 239), on the re-check's verdict; items 2 to 7 (lines 240 to 245) are read from Job 2 only after the re-check's verdict is a pass and the planning lead has read it. If part 1 failed, item 1 decides and part 2 is not used for any run. The driver runs one part per Job (`PART` 1 or 2, required; anything else stops it with exit 10).

## Time and disk per Job

In plain words: each Job now fits well inside its own 2.5 h pod limit, even at the slow end. All figures are speculative arithmetic from the measured sources below, for two L40S.

| | Job 1 (part 1) | Job 2 (part 2) |
|---|---|---|
| setup: card check, pip, Wan, slice | 6 min typical, 8 slow | the same |
| the part, both configurations | 46 min typical, 94 slow | 34 min typical, 74 slow |
| FILE blocks and SUMMARY | 1 min | 1 min |
| **total, against 150 min** | **about 53 min, slow end about 103 min** | **about 41 min, slow end about 83 min** |
| peak pod-local disk | about 113 GB (105 GiB); request 128Gi, limit 150Gi, /work 140Gi | about 63 GB (59 GiB); request 72Gi, limit 86Gi, /work 80Gi |
| on the runs volume | a few MB | about 52.5 GB while part 2's checkpoint exists, then deleted |

On two L40 cards (8-layer step 6.211 s against 3.9 s on an L40S, PLAN line 228): Job 1 about 63 min typical and 113 at the slow end; Job 2 about 46 and 88, its long run cut by the 600 s budget to about 35 of 50 steps (reported as `long_steps_run`). A6000 and A40: no step time measured for this model.

Sources, per phase:
- Setup. pip 25 s (`../../2026-11-15-pretrained-start-pairings/results/train/dinov3-s0/stacking-encoders-pairings-train-dinov3-s0-2cflk.log` lines 39 and 41, verified); two Wan shards (about 10 GB) staged in 60 s and checked by 98 s (same log, lines 46 and 53, verified), doubled for three shards (20.0 GB), about 196 s; the slice (3.8 GB) copied at the runs volume's slow single-stream speed of about 25 MB/s, about 150 s (the sha256 read of a model.pt took 4 min 34 s, `../../2026-11-15-pretrained-start-pairings/LOG.md` line 502, and a model.pt is 6.83 GB, line 658 of the same LOG, verified). With pip, about 6 min.
- Part 1, per configuration, 23 min typical and 47 slow. The state process, 40 to 59 s (the 8-layer sweep from Wan on one L40S, read this session in `../../2026-11-12-pretrained-start-sizing/results/run1/run.log` lines 25 to 63; that launcher took 371 s for both configurations, `../../2026-11-12-pretrained-start-sizing/LOG.md` line 26, verified). Five recorded runs of 5 steps at about 5 s per step (3.907 and 3.994 s at micro-batch 8, sizing LOG line 37, verified, times 1.29 for micro-batch 4, PLAN line 228), with process start, the state load and about 14 GB of records each: 1 to 1.5 min each. A1's and S1's local checkpoints, 27 GB each (fd16-run1 wrote 52.5 GB in 76 s to local disk, `../LOG.md` line 134, verified). Four resume runs of 2 steps, 0.5 to 1 min each. The model.pt check, 1 to 2 min. The verdict: it makes five comparisons (three pairs of one-card runs for F, then S1 and S2 against A1), each reading two record sets of about 14 GB (PLAN line 218) (`src/step_records.py` `verdict`, lines 223 and 224, verified), so about 140 GB read from local disk, with little of it held in page cache under the 38Gi memory limit. At 0.69 GB/s, the local-disk rate fd16-run1 measured for writes (52.5 GB in 76 s, `../LOG.md` line 134, verified; a read is assumed no slower), that is about 3.4 min, so 4 to 6 min with the comparisons; on a node disk of about 150 MB/s it is about 15 min (speculative, not measured). Five trainer runs, 1 to 2 min each. Two trainer compares, 1.5 to 2 min each. The one-card load of leg b's model.pt, 1 to 2 min; the layout checks, seconds.
- Part 2, per configuration, 17 min typical and 37 slow, from fd16-run1 on one A100 (`../results/fd16-run1/train.log` in the main checkout, gitignored, read this session: the dinov3 checkpoint line at 525 s into its long run, line 30; the launcher took 1,631 s for both configurations, line 63). Sweep from Wan and three more sweep points, 2 to 3.5 min. Global-batch steps at 8 (if it ran), 4 and 2, 3 to 4.5 min at the PLAN's predicted 10.1 to 11.3 s per step on two L40S (PLAN line 228, speculative there). The long run, 8.4 to 9.4 min under its 600 s budget. The checkpoint, about 52.5 GB to the runs volume: about 1.6 min at the usual 20.48 GB in 34 to 39 s (`../../2026-11-15-pretrained-start-pairings/results/train/dinov3-c-radiov4-s0/stacking-encoders-pairings-train-dinov3-c-radiov4-s0-dj992.log` lines 239, 373 and 506, verified), or 16 to 22 min in a slow spell (20.48 GB in 381 to 505 s: `../../2026-12-04-first-frame-mask-pair/results/train-logs/stacking-encoders-afm-train-dinov3-c-radiov4-s0-27w72.log` lines 1210, 1362 and 1512, 504.7, 434.5 and 412.2 s, and line 2369, 381.1 s, in the main checkout, read this session).
- Disk, Job 1. Wan 20.0 GB (`../../../data/README.md` line 79, verified) and the slice (3,794,624 KiB, `../LOG.md` line 84, verified) stay for the whole Job. The peak per configuration: the 8-layer state 20.5 GB (`../../2026-11-15-pretrained-start-pairings/LOG.md` line 658, verified, 20.48 GB for the 8-layer ckpt.pt) plus five record sets of about 14 GB (relayed, PLAN line 218), or, earlier, two record sets, one harness checkpoint pair of 27.3 GB (ckpt 20.5 GB and model.pt 6.8 GB, the same LOG line) and one resume record set. The driver keeps one checkpoint pair at a time, deletes each resume run's shards once its record.json is saved, deletes the records and the state before the trainer runs (about 61 GB), and empties the configuration's folder at its end.
- Disk, Job 2. Wan and the slice, plus the 16-layer state, 39.4 GB (`../LOG.md` line 134, verified), on pod-local disk; part 1's records are never there. The checkpoint and model.pt go to the runs volume, are timed and are deleted by the harness.

The driver writes the measured peak to `disk-peak.txt` and prints it in its exit lines.

**Host memory at 16 layers is unmeasured** (at the lead's request). Both Jobs ask for 32Gi / 38Gi, the 8-layer resume value (`../../2026-11-30-action-first-frame-mask/jobs/job-train.template.yaml` lines 77 and 78); no run has measured host memory at 16 layers (`../LOG.md` line 68, reading 11). An out-of-memory kill is read as "the check failed" (decision item 8), not as a result about the split, in either of its two forms: the whole pod killed, which shows as `OOMKilled` in `pod-status.yaml` with no `=== exit` line in the log; or only one step's process killed, which shows as that step ending with exit 137 (or a Python child killed by signal 9) while the pod goes on and prints its exit lines. Each Job's exit lines print `memory.peak`, and Job 2's is the first reading at 16 layers.

## Pinned inputs (both Jobs)

- Source commit `$C`: a commit on main (or this branch) that holds this folder and the split code of PR #205 (merged as `bfef2da`). The renderer reads the 12 ConfigMap keys from `$C` (`render_split_check.py` `KEYS`: 10 src files, `pairs_rule.py` added 2026-12-15 for the re-check, plus `split_check.sh` and `split_check_tools.py`; Job 1 ran with the 11 keys before that); each pod checks every key's sha256 against its manifest (exit 19). One ConfigMap serves both Jobs if `$C` is the same.
- Image `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime` and `setup_env.sh` (pip pins, Fast-WAM `7faa711`).
- Wan 2.2 TI2V-5B at `/mnt/proxy/models/Wan-AI/Wan2.2-TI2V-5B`: three shards, index and config, checked against the sha256 values in `split_check.sh` (from `../vast/stage_wan.py` lines 28 to 30 and `../../2026-11-30-action-first-frame-mask/jobs/job-train.template.yaml` lines 283 to 286, verified).
- Slice `/mnt/runs/sizing/fd16-slice`, checked against its own `MANIFEST.sha256` (69 lines, `../LOG.md` line 84, verified).
- Card types and the torch name each pod expects (`EXPECT_CARD`): l40 "NVIDIA L40", l40s "NVIDIA L40S", a6000 "NVIDIA RTX A6000", a40 "NVIDIA A40" (strings seen in `../../2026-10-16-fastwam-step-bench/results/job.log` for the A6000, torch's name; `../../2026-10-27-proxy-calibration/results/logs/train-wave1c-dinov3-s0-a40-bj6bf.log` for the A40, nvidia-smi's; the pairing logs for L40 and L40S; that torch names the A40 as nvidia-smi does is recalled).
- Jobs `stacking-encoders-fd16-split-check-p1-<card>` and `stacking-encoders-fd16-split-check-p2-<card>`, label `experiment=stacking-fd16` and `part`. Results `/mnt/runs/sizing/fd16-split-check-p<part>-<card>-try<N>/`; the driver refuses a folder that exists (exit 11). ConfigMap `stacking-encoders-fd16-split-check-src`.
- Each Job: pod deadline 9,000 s (2.5 h) from the pod's start, Job deadline 172,800 s (48 h) from creation, backoffLimit 0, ttl 604,800 s (7 days; neither `_standards/08` nor the PLAN sets one, so the copy-off does not race it; the copy-off still happens the same day the pod ends).

## Job 1: part 1 (8-layer equality, harness item, trainer legs)

### 1.1 Mac checks

From this folder, one at a time:

    <python with torch 2.7.1 and Fast-WAM 7faa711> test_split_check_mac.py
    /opt/homebrew/bin/python3.11 test_render_split_check.py
    bash -n split_check.sh

and from `world-model-stacking-encoders/src`, one at a time, `test_two_card_split.py` and `test_step_records.py` with the same python. The render test reads `HEAD`, so it runs after the commit. The Mac dry run covers both Jobs (one run each).

### 1.2 ConfigMap from the commit, with read-back

    C=<the 40-hex commit>
    python3.11 render_split_check.py configmap --commit $C --dir <scratchpad>/cm-$C

It writes the 12 files from `git show $C:<path>`, prints each sha256 and the kubectl commands. Create with `--dry-run=server -o yaml` first, then without. If a ConfigMap of that name exists from an earlier try made by this session, delete it first, but never while any Job that mounts it exists (Job 1, Job 2 or the re-check; `kubectl -n aria-world get jobs -l experiment=stacking-fd16` must be empty): with such a Job present, stop and tell the planning lead. Nothing else may be touched. Read back:

    kubectl -n aria-world get configmap stacking-encoders-fd16-split-check-src -o json > <scratchpad>/cm.json
    python3.11 render_split_check.py readback --commit $C --json <scratchpad>/cm.json

It must print `READBACK OK: all 12 keys equal commit $C`.

### 1.3 Render

    python3.11 render_split_check.py job --part 1 --card <l40|l40s|a6000|a40> --commit $C --try <N>

It writes `rendered/job-fd16-split-check-p1-<card>-try<N>.yaml` and refuses an existing file.

### 1.4 Server dry run

    kubectl apply --dry-run=server -f rendered/job-fd16-split-check-p1-<card>-try<N>.yaml

No error and no admission warning. Limits against requests: memory 38/32, cpu 2.4/2, ephemeral 150/128, all within 1.2 times.

### 1.5 The ask to the owner (vis-experiment window)

One message, with:
- the card type and why (the PLAN leaves it to the user, line 195 onward; L40S has the measured 8-layer fit and the fastest measured step);
- the gate: the Part A Job holds 16 GPUs (relayed by the lead) and this Job adds 2, so 18 against the 16-GPU line (`../../../STANDARDS.md` line 50; PLAN line 253), plus the Job count against 20; the session reads both counts from kubectl at that moment and asks to go over in the same message;
- the limits: 2.5 h pod deadline from the pod's start, 48 h Job deadline from creation; the estimate (about 53 min, about 103 at the slow end);
- the queue: a two-card pod may wait a day or more (PLAN line 246); at 24 h the session tells the user, nothing is cancelled automatically;
- that a failed or lost pod is not rerun without the user's word (backoffLimit 0), and that an out-of-memory kill counts as a failed check;
- that Job 2 is a separate ask on the owner's own go (since the PLAN amendment of 2026-12-19 it may be asked for before part 1's verdict is read; its numbers are used only after a pass).

Only the user's own go in that window counts; an OK relayed by another agent does not.

### 1.6 Submit

    kubectl create -f rendered/job-fd16-split-check-p1-<card>-try<N>.yaml

Write the time in `../LOG.md`. Look at the queue at most every 20 to 30 minutes, no loop.

### 1.7 First-minutes check

As soon as the pod runs, read its log once (`kubectl -n aria-world logs job/stacking-encoders-fd16-split-check-p1-<card> | head -80`):
- `=== FD16 SPLIT CHECK part 1`, then 12 `OK` lines for `/src`, and `PART=1` in the settings line;
- the line `index, name, memory.total, pci.bus_id` and two card lines of one name, the two `[cards]` lines with the torch totals and the 0.9 lines, `[check] pre-cards: pass two '<name>' cards`, all within the first minute (`first-minute card check done at t=...`);
- a few minutes later: `[check] pre-disk`, `pre-wan` (5 files), `pre-slice` (69 lines), then `=== PHASE p1-dinov3-state`.

Stops and what they mean: exit 19 the ConfigMap changed after the render (redo 1.2 to 1.4); 21 the cards differ or are not the type rendered; 22 nvidia-smi did not answer within 120 s, or torch did not read the cards within 300 s (a faulty GPU node; the pod stops instead of waiting out its 2.5 h); 11 the results folder exists (a new try number); 10 an environment fault in the manifest (PART included); 12 or 13 staging or a sha256 mismatch on the volumes; 14 the node's disk; 15 pip. Each is a stop and a report to the user, no rerun without the user's word.

### 1.8 What to read, in this order

1. The last line, `=== exit N`: 0 every check passed; 1 a check failed or a step did not finish; 143 a deadline or a signal (the driver first stops the running step and prints `[stop]` lines); other codes, 1.7. An out-of-memory kill is decision item 8 in either form: `OOMKilled` in `pod-status.yaml` with no exit line, or a step that ended with exit 137 (or a child killed by signal 9) in a pod that printed its exit lines (see "Host memory").
2. `=== SUMMARY`. Its first line says `PART 1 FAILED (decision item 1; Job 2 is not asked for)` if any part 1 check failed. That line is the driver's text at commit 5b88496f, written before the PLAN amendment of 2026-12-19; it is now read as "decision item 1 decides and part 2 is not used for any run".
3. `checks.txt`: one line per check.
4. Per configuration: `p1/<cfg>/verdict-table-<cfg>.txt` (each quantity's D, F and rule by step, and the ten worst tensors of the gradients and of the updates), then `verdict-<cfg>.json`; `resume-compare-A1.json` and `resume-compare-S1.json` (the harness item, reading 1); `model-check-S1.json` and `model-check-trainer-b.json` (the trainer's split-written model.pt loaded on one card); `layout-checks.json` (each run's layout as the run recorded it, and the verdict's step count); `trainer-compare-a.json` and `trainer-compare-b.json` (the judged step 3, the resume step printed, the ten worst tensors); `records/*.json` (per-step scalars and hashes of every run).
5. The exit lines: `[gpu-summary]` per phase and card, `[cgroup] memory.peak`, `[disk] peak use`.
6. Decision item 1, then item 8 if the Job failed or never ran.

### 1.9 Copy-off and checks

The same day the pod ends, into the main checkout's `experiments/2026-12-02-full-depth-sizing/results/split-check-p1-<card>-try<N>/` (gitignored); the pod log and pod status are saved first:

    kubectl -n aria-world logs job/stacking-encoders-fd16-split-check-p1-<card> > pod.log
    kubectl -n aria-world get job stacking-encoders-fd16-split-check-p1-<card> -o yaml > job-status.yaml
    kubectl -n aria-world get pod -l job-name=stacking-encoders-fd16-split-check-p1-<card> -o yaml > pod-status.yaml

Split the FILE blocks out of `pod.log` and check each against the sha256 and byte count in its header (a few lines of python3.11: for each `=== FILE <name> sha256 <h> bytes <n>` take the lines up to `=== END <name>`, drop the one newline the driver adds, compare). Every block must match. A mismatch means the log was cut; the folder on the runs volume is the fallback, copied by a pod-to-destination Job (exec copies have failed before), which needs its own go.

**Then, before anything from Job 2 is read or relayed:** send the planning lead both `verdict-<cfg>.json`, both `verdict-table-<cfg>.txt`, the resume, model and trainer compare JSONs, `checks.txt` and the SUMMARY, and wait for the lead's reading.

### 1.10 Ledger row

Append to `../../../compute/nautilus-job-times.csv` (header, line 1: `pod,job,experiment,gpus,node,created_utc,container_started_utc,ended_utc,queue_wait_h,run_h,phase,note`): the pod, the Job, `2026-12-02-full-depth-sizing`, 2, the node, the Job's creation time, the container's `startedAt` and `finishedAt` from `pod-status.yaml`, the queue wait and run time in hours from those, the pod phase, and a note with "part 1", the card type and the exit code. All read from kubectl, nothing estimated (`../../../CLAUDE.md`, "Ledger").

### 1.11 Delete

    kubectl -n aria-world delete job stacking-encoders-fd16-split-check-p1-<card>

Only after 1.9's checks pass. Keep the ConfigMap if Job 2 or the re-check will use the same commit or still exists; otherwise delete it. The results folder on the runs volume is small and stays. No GPU pod is left running.

## Job 2: part 2 (16-layer measurement)

Changed by the PLAN amendment of 2026-12-19: Job 2 may be asked for and submitted while the re-check is Pending, running or unread. Its own go from the owner, typed in the experiment window; the same card type as Job 1 (L40) unless the owner says otherwise; the same 2.5 h pod limit and 48 h Job deadline; decision item 8 applies to it as before.

### 2.0 Job 2 beside the re-check (PLAN amendment 2026-12-19)

- **Different paths on the runs volume, and neither Job deletes the other's files (by reading `split_check.sh` at commit 5b88496f).** Each Job has its own results folder, rendered into `RES`: `/mnt/runs/sizing/fd16-split-recheck-<card>-try<N>` and `/mnt/runs/sizing/fd16-split-check-p2-<card>-try<N>`. The driver makes it with `mkdir "$RES"` and stops with exit 11 if it exists (lines 122 and 123), so neither can enter the other's. Every write on the runs volume is under the Job's own `$RES` (the driver's log, checks, reports and per-step logs: for example lines 125 to 130, 162, 232 to 250, 267 and 268; part 2's report and checkpoint folder `$RES/p2/<cfg>`, lines 518 to 529; the re-check's reports under `$RES/rc/<cfg>`, line 972). Every delete is either under the pod's own local disk (`$WORK`: lines 221, 427, 455, 512, 544 and the re-check's 692 to 1075) or part 2's own checkpoint folder `$RES/p2/<cfg>/ckpt` (lines 223 to 226; the harness removes the two checkpoint files itself, `src/pretrained_sizing.py` lines 987 and 988). `SLICE_SRC` (`/mnt/runs/sizing/fd16-slice`) and `WAN_SRC` are only read and copied to local disk (the slice at lines 118 and 366, Wan at 119 and 349). The proxy volume is mounted read-only. A fresh read-only review of this section (2026-12-19) searched the driver, `split_check_tools.py` and the `src` modules they call and found no write or delete outside these. The two Jobs mount the same ConfigMap read-only.
- **Free space on the runs volume for both at once.** What each needs there at its peak: the re-check writes reports only (JSON, text, CSV and logs; its record sets and checkpoints stay on the pod's local disk); Job 2 about 52.5 GB (48.9 GiB) while part 2's checkpoint and model.pt exist (the table above); each 16-layer training run up to 85.6 GiB with a 100 GiB guard in its own script (`../../2026-12-10-sixteen-layer-runs/RUN.md`, "Free-space guard"); the nine clean LIBERO Jobs of the diagnosis write their records to the proxy volume and only read the runs volume. So with two 16-layer runs: about 49 + 171 = 220 GiB; with four: about 391 GiB. What stays after each finished 16-layer run (52.55 GB, 48.9 GiB) is not added: it is less than that run's own peak, so the four-run figure also covers the two pairs run one after the other. Last reading of the volume: 1 TiB, 233.6 GiB used, 790.4 GiB free (Job 1's pod log, 2026-12-11, `df` line 43 of `results/split-check-p1-l40-try1/pod.log`; verified there). Nothing of this direction has written a checkpoint there since (speculative: read from the LOGs, not from the volume; no pod is running to read it now, and public Prometheus has no series for the claim). **Fresh reading:** the first pod of either Job prints `df -Pk "$WORK" "$RES"` (line 325) before staging; read it at the first-minutes check, and if the runs volume has less than 400 GiB free, tell the planning lead before any 16-layer run is submitted.
- **Both Jobs ask for two L40 on one node,** so they compete for the same pairs of cards; the amendment accepts that.
- **The ConfigMap** is shared with the re-check: it is read back before the submit and never replaced or deleted while either Job exists.
- **If Job 2 finishes before the re-check's verdict has been read:** do 2.9's copy-off and its completeness checks only (the exit line is present, every FILE and FILEGZ block checks against its sha256 and byte count, the file list is whole), write the ledger row and the LOG entry with the pod's times, its phase and that the files are saved and checked. The first-minutes check (2.7) and the pod's GPU use against NRP's 40% line are operating checks and are done as written; the DCGM series over the timed window is saved into the results folder and is under the same hold. A Job 2 that never ran, or whose pod was lost before the driver printed its exit line, has no measurement to hold: that is decision item 8 and is told to the planning lead at once (the pod's phase and times may always be recorded). Do not relay any measurement of Job 2 (the SUMMARY, `checks.txt`, `p2-report-<cfg>.json`, `measure-<cfg>.json`, the exit lines' memory and GPU figures, the DCGM figures of the timed window) to the planning lead or the owner, do not write one into a LOG, and name no class, route or run from them, until the planning lead has read the re-check and decision item 1 is settled. If the re-check fails, Job 2's measurement stays on record and is used for no run.

### 2.1 Mac checks

As 1.1, on the commit Job 2 will use (if it is still `$C`, the earlier run stands).

### 2.2 ConfigMap with read-back

If `$C` is unchanged and the ConfigMap still exists, read it back again (1.2's read-back) and go on. Otherwise as 1.2, except while the re-check Job exists: then the ConfigMap is neither replaced nor deleted, and a Job 2 on another commit, or a read-back that fails, is a stop to tell the planning lead (2.0).

### 2.3 Render

    python3.11 render_split_check.py job --part 2 --card <the card type> --commit $C --try <N>

It writes `rendered/job-fd16-split-check-p2-<card>-try<N>.yaml`. Against the part 1 manifest of the same card, only the Job name, the part label, `PART`, `RES`, the ephemeral-storage request and limit and the `/work` limit differ (check 4 of `test_render_split_check.py`).

### 2.4 Server dry run

    kubectl apply --dry-run=server -f rendered/job-fd16-split-check-p2-<card>-try<N>.yaml

Limits against requests: memory 38/32, cpu 2.4/2, ephemeral 86/72, all within 1.2 times.

### 2.5 The ask to the owner (vis-experiment window)

As 1.5: the card type (the same type as Job 1 unless the user says otherwise; a fit holds only for the card type measured, PLAN line 231), the gate (this Job adds 2 GPUs and 1 Job; both counts read from kubectl at that moment), the 2.5 h pod limit and 48 h Job deadline, the estimate (about 41 min, about 83 at the slow end), the queue, no rerun without the user's word, and that host memory at 16 layers is unmeasured, an out-of-memory kill counting as a failed check.

### 2.6 Submit

    kubectl create -f rendered/job-fd16-split-check-p2-<card>-try<N>.yaml

Time in `../LOG.md`; queue looks at most every 20 to 30 minutes.

### 2.7 First-minutes check

As 1.7, with `=== FD16 SPLIT CHECK part 2` and `PART=2`, and after staging `=== PHASE p2-dinov3` and the launcher's first `=== launcher: sweep config=dinov3 m=1 (from Wan)` line. The launcher's output is printed into the pod log line by line as it runs (and kept in `logs/p2-<cfg>-launch.log` on the runs volume), so its `[load]`, `[sweep ...]`, `[longrun]` and `[ckpt]` lines and any child error show in `kubectl logs`.

During the long runs, read DCGM utilization per card for the pod from NRP's public Prometheus (`DCGM_FI_DEV_GPU_UTIL`, `_standards/08-compute-nautilus.md` line 54) over the timed window the driver writes (`p2/<cfg>/timed-start.txt` plus `window_s` in `p2-report-<cfg>.json`); a node with no DCGM series is named as such (the same file, line 62). The pod's own nvidia-smi figure is in the report beside it.

### 2.8 What to read, in this order

Only once 2.0 allows it: the re-check's verdict is a pass and the planning lead has read it. Before that, only item 1's exit line is looked at, for completeness.

1. `=== exit N`, as in 1.8.
2. `=== SUMMARY` and `checks.txt`.
3. Per configuration, `p2/<cfg>/p2-report-<cfg>.json`: per card, peak reserved by micro-batch against 0.9 of that card's torch total, margins in GB, the under-1.5 GB flag, the largest micro-batch that fits both cards; the global-batch steps; the long run's seconds per step and steps run; the checkpoint and model.pt write times and sizes on the runs volume; placement; parameters per card (dinov3 against 1,693,031,424 and 1,591,248,071, PLAN line 180); GPU use per card over the timed steps. Beside it, the first-batch loss against fd16-run1's `sanity-dinov3.json` (main checkout, `../results/fd16-run1/`), for information only. Then `measure-<cfg>.json`.
4. The exit lines: `[gpu-summary]`, `[cgroup] memory.peak` (the first host-memory reading at 16 layers), `[disk] peak use`.
5. Decision items 2 to 7 (PLAN lines 240 to 245) in their order, and item 8 if the Job failed or never ran.

### 2.9 Copy-off and checks

As 1.9, with `p2` in the names, into `results/split-check-p2-<card>-try<N>/`. The results go to the lead with the decision item they point to, but only once the re-check's verdict is a pass and the lead has read it (2.0).

### 2.10 Ledger row

As 1.10, note "part 2".

### 2.11 Delete

    kubectl -n aria-world delete job stacking-encoders-fd16-split-check-p2-<card>
    kubectl -n aria-world delete configmap stacking-encoders-fd16-split-check-src

Only after 2.9's checks pass. The ConfigMap is deleted only when neither the re-check Job nor Job 2 exists any more. No GPU pod is left running.

## The re-check of part 1 (PART=recheck)

Added 2026-12-15 by a vis-experiment worker from `../PLAN.md`, amendment "2026-12-14, planning lead (re-check of part 1 ...)", sections 4 to 13, its Outcomes (a) to (e) and Sign-off 12 (option (ii)) and 13 (yes), and the 2026-12-10 amendment's section 3 and decision items 1 and 8. It is its own Job, never Job 1's: Job `stacking-encoders-fd16-split-recheck-<card>`, results `/mnt/runs/sizing/fd16-split-recheck-<card>-try<N>/` (the driver refuses a folder that exists, exit 11). Job 2 (part 2) still runs with `PART=2` and, since the PLAN amendment of 2026-12-19, may be asked for before this Job's verdict is read (section 2.0); its numbers are used only after this Job passes and the planning lead has read it. Nothing here has been rendered for submission, created on the cluster or submitted.

### The order (`split_check.sh`, `recheck`; verified, read in the driver)

Preflight and staging as Job 1. Then per configuration, `dinov3` first, then `none`:
1. The state process, as in Job 1 (one state per configuration, shared by both arms).
2. The remaining-time check before the configuration's arm: at least 3,975 s left. Remaining time is 9,000 s - 300 s - (seconds since the container started); the 300 s is a fixed allowance for the time between the pod's start and the container's start (the image pull), because the pod's own start time is not readable inside the pod. The thresholds (3,975, 3,300, 1,100 s) are unchanged by the allowance.
3. Phase 0a, the warn-only pass: one recorded two-step run on card 0 with `--deterministic warn-only` and the two-step run guard (195 s); its warnings go to `det-warnings-<cfg>.txt`, its `record.json` is kept and its record set deleted. Descriptive only; the two attention warnings of PLAN section 4 are expected.
4. Phase 0b, the gate: A1 (with its checkpoint), A2, A3, each a fresh strict process with `CUBLAS_WORKSPACE_CONFIG=:4096:8` set for that process only, run guards 320, 250 and 250 s; `step_records.py bitequal A1 A2 A3`. The gate passes only if all three finish inside their guards and every recorded quantity is bit-equal. The gate tool exiting nonzero is decision item 8 (nothing was compared), not a gate failure. Each configuration runs its own gate.
5. Gate passed, the primary arm: the harness resume runs from A1's state (strict, 195 s guards), S1 strict with its checkpoint (320 s), the model.pt check, the resume runs from S1's state, S2 strict (250 s); P1 (`hard`), P2 (`bitequal S1 S2 --floors-against A1`), P3 (`p3`); the harness item by P3's floors. The trainer item: T1 and T2 strict straight 3-step runs (125 s guards), bit-equal in every computed history scalar and every model.pt key (`trainer-bitequal`); legs a and b strict (125 s guards); each second leg's resume line; legs a and b against T1 by P3 (`trainer-compare --p3`); leg b's steps 1 and 2 bit-equal to T1; leg b's model.pt loaded on one card. If T1 and T2 differ, or a strict trainer run raises or passes its guard, only the trainer item falls to the repeats-arm trainer design, after a remaining-time check of 1,100 s. If S1, S2 or a strict harness resume run raises or passes its guard (Outcomes (a)), the primary arm is abandoned (its record copies go to `rc/<cfg>/abandoned-primary/`) and the configuration runs the repeats arm after a remaining-time check of 3,300 s.
6. Gate failed, the repeats arm (after its 3,300 s check): Job 1's settings, no deterministic flag and no CUBLAS variable (the driver refuses to start with the variable set, exit 10): A1 S1 A2 S2 A3 S3 A4 S4 A5 S5, the harness resume runs right after A1 and S1, S1's model.pt check; `step_records.py hard` on the ten runs; `pairs_rule.py harness` (`pairs-<cfg>.json`, `rule-<cfg>.json`) while all ten record sets are on `/work`, then the record sets are deleted; the harness item with F the largest difference among the one-card pairs. The trainer item: T1 to T5 straight, legs a1 a2 b1 b2 (each leg's `ckpt.pt` deleted once its second half has run), the resume lines, b1's and b2's model.pt loads, the `--start` file rebuilt in the Job with `build_and_init` from T1's config.json (`trainer-start`), `pairs_rule.py trainer` and its `alias_hard_fail`. All nine trainer runs (each straight run and each leg's fresh first half, also when they run as the trainer fallback) carry `--start-hash`, so each writes `start_params_sha256` into its `load.json` (a resumed second half writes none and the leg's folder keeps its first half's value). Hard item `rc-<cfg>-trr-start-hash`: each of the nine values equals the rebuilt start's hash; a missing value or a mismatch fails it, listed per run in `trainer-start-<cfg>.json` and the SUMMARY.
7. The layout checks of every recorded run and trainer run; the configuration's work folder deleted.

A remaining-time check that fails stops the driver at once: it saves what it has, prints its SUMMARY with "NO VERDICT: decision item 8" and ends with exit 30 (decision item 8, no partial verdict). A run that is not strict, or a tool, that exits nonzero is handled the same way (PLAN Outcomes (e)): the driver records `<run>-exit` as `stop` with the run's name, its exit code and its last log lines, saves the last 40 lines as `stop-<run>-log-tail.txt`, keeps every table already written and ends with exit 30; it gives no verdict even for a configuration that had finished, whose tables are marked descriptive. A fail is only a check that ran and did not pass, or a hard item; a strict run that raises or passes its guard is Outcomes (a) as above. Other exits: 0 part 1 passes (Outcomes (d)); 1 part 1 fails (Outcomes (e), decision item 1); 143 a signal or the pod deadline (item 8); the preflight codes as in 1.7. Every recorded run and trainer run carries `--attn-probe`.

### Time and disk (PLAN amendment 2026-12-14, section 6; the PLAN's own arithmetic, speculative there)

- Pod 9,000 s from the pod's start, Job 172,800 s from creation. Staging 349 s (Job 1, verified there).
- Primary arm per configuration: about 1,210f + 370 s, 26 min at f = 1 and 57 min at f = 2.5 (f, the slowdown of strict mode against Job 1, is not measured anywhere); with the trainer fallback 1,024f + 1,187 s, 3,747 s at f = 2.5. Gate failing: 995 s at f = 2.5 before the repeats arm. Repeats arm per configuration about 2,980 s.
- The longest ordinary path, both gates failing at f = 2.5 and both repeats arms running: 8,299 s, 701 s under the pod limit. Paths where a strict run fails late are ended by the remaining-time checks as item 8.
- On that path the check before `none`'s repeats arm clears by only about 34 s (the reviewer's arithmetic from section 6, speculative inputs): 9,000 - 300 - (349 staging + 3,975 for `dinov3` + 47 for `none`'s state + 995 for its gate at f = 2.5) = 3,334 s against 3,300 s. A slower staging or a slower `dinov3` arm ends that path as decision item 8 about 1.5 h into the pod.
- Disk: the repeats arm's peak per configuration 168.4 GiB (staging 22.2 + state 19.1 + ten record sets 127.1); request 192Gi, limit 230Gi (1.198 times), `/work` 220Gi; the driver's preflight asks for 170 GiB free on `/work`. The repeats-arm trainer about 98.5 GiB.
- Primary arm, in this driver's order (speculative arithmetic from section 2's per-item figures, mine): A1's checkpoint pair stays until the gate is decided, and A2 and A3 exist before S1, so the peak is during S1's harness resume runs: 22.2 + 19.1 + four record sets 50.8 + S1's checkpoint pair 25.4 + one resume record set 12.7 = 130.2 GiB, about 130 GiB. This differs from PLAN section 6's "about 105 GiB" (Job 1's order); the lead has accepted the difference. It is under the 192Gi request and under the repeats arm's 168.4 GiB.
- Host memory: Job 1's `memory.peak` reached the 38Gi limit through page cache without a kill (PLAN section 6); `pairs_rule.py` reads one shard per run at a time. The exit lines and `cgroup.txt` give `memory.peak`.

### Mac checks, ConfigMap, render, server dry run

As 1.1 to 1.4, with these differences. The Mac dry run (`test_split_check_mac.py`, cases 6 to 18) covers the re-check at 8 tiny layers. Its dry-run-only hooks are listed in reading 12 below. The ConfigMap now has 12 keys (`pairs_rule.py` added), so Job 1's ConfigMap does not serve this Job: it is made again from the new commit, and the read-back must print `READBACK OK: all 12 keys equal commit $C`. Render:

    python3.11 render_split_check.py job --part recheck --card <l40|l40s|a6000|a40> --commit $C --try <N>

It writes `rendered/job-fd16-split-recheck-<card>-try<N>.yaml`. Server dry run as 1.4; limits against requests: memory 38/32, cpu 2.4/2, ephemeral 230/192, all within 1.2 times.

### The ask to the owner (vis-experiment window)

One message, as 1.5, naming:
- the card type, and that it is the type Job 1 ran on unless the owner says otherwise;
- the GPU count: a Part A Job holds 16 GPUs until about 2026-12-17 to 2026-12-19 (relayed by the lead, PLAN section 6), and this Job's 2 cards on top make 18 against the 16-GPU line (`../../../STANDARDS.md` line 50, as the PLAN cites it); the go must name going over, or the re-check waits until the count allows it; the counts are read from kubectl at that moment;
- the limits (2.5 h pod, 48 h Job) and the time (26 to 57 min per configuration in the primary arm, the longest ordinary path 8,299 s), and that on that path the check before `none`'s repeats arm clears by about 34 s with the 300 s allowance (speculative inputs), so a slow staging ends it as decision item 8;
- the disk request (192Gi / 230Gi), which fewer 48 GB nodes may meet, so the queue may be longer (speculative, PLAN section 6);
- that a failed or lost pod, a remaining-time stop or an out-of-memory kill is decision item 8 and is not rerun without the owner's word;
- that Job 2 is a separate ask on the owner's own go (it may be queued beside this Job since the PLAN amendment of 2026-12-19; its numbers are used only after this Job passes and the planning lead has read it).

### First-minutes check

As 1.7, with `PART=recheck` in the settings line, 12 `OK` lines for `/src`, then `=== PHASE rc-dinov3-state`, `[check] rc-dinov3-state: pass` and `[check] rc-dinov3-time-arm: pass`, then `=== PHASE rc-dinov3-W`.

### What to read, in this order

1. `=== exit N` (0, 1, 30, 143, or a preflight code).
2. `=== SUMMARY`: its first line is "PART 1 PASSES (Outcomes (d))", "PART 1 FAILED (Outcomes (e) ...)" or "NO VERDICT: decision item 8 ...". Then per configuration: the arm and why, the trainer design and why, any Outcomes (a), the gate per quantity, the warn-only warnings, P1 to P3 with every non-bit-equal item (primary) or the hard items, T_obs, T2_obs, u1, u2, p and the section 5 figures (repeats), the harness and trainer items, the start hash, Sign-off 12 (ii) or 13 lines when they apply, every run's attention backend, time per phase, disk peak, `memory.peak`.
3. `recheck-verdict.json` and `checks.txt` (statuses pass, fail, info for arm decisions and reported items, stop for a remaining-time check or a run or tool that exited nonzero; a `stop-<run>-log-tail.txt` beside them for the latter).
4. Per configuration, `rc/<cfg>/`: `gate-<cfg>.json`, `det-warnings-<cfg>.txt`; primary: `p1-`, `p2-`, `p3-<cfg>.json`, `resume-compare-A1.json` and `-S1.json`, `trainer-bitequal-<cfg>.json`, `trainer-compare-a.json` and `-b.json`, `trainer-b-steps12-<cfg>.json`; repeats: `hard-`, `pairs-`, `rule-<cfg>.json`, `resume-compare-*.json`; repeats trainer: `trainer-start-`, `trainer-pairs-`, `trainer-rule-<cfg>.json`; both: `model-check-*.json`, `layout-checks.json`, `records/*.json`, `rows/*.json`, `trainer/*` (histories and attention-backend files).
5. Decision item 1, or item 8.

### Copy-off, ledger, delete

As 1.9 to 1.11, with `recheck` in the names, into `results/split-check-recheck-<card>-try<N>/` (main checkout, ignored by git): `pod.log`, `job-status.yaml`, `pod-status.yaml`, then every file block split out of `pod.log` and checked against its sha256 and byte count. Small files are plain `=== FILE <name> sha256 <h> bytes <n>` blocks as in Job 1. Files over 100 KB, the per-run `records/*.json` copies and the pairs tables (`pairs-<cfg>.json`, `trainer-pairs-<cfg>.json`, which the PLAN wants copied off) are `=== FILEGZ <name> sha256 <h of the raw bytes> bytes <raw size>` blocks: the lines up to `=== END <name>` are base64 of the gzip of the file. Decode each with `python3.11 -c 'import base64, gzip, sys; sys.stdout.buffer.write(gzip.decompress(base64.b64decode(sys.stdin.read())))' < block.b64 > <name>` and check the sha256 and byte count against the marker line. This keeps the log small: the Mac dry run's worst case (both configurations in the repeats arm) wrote about 3.3 MB, against 11.8 MB with every file in plain text. The SUMMARY's last line gives the driver log's byte count. If `pod.log` does not start with the first-minutes lines above (the kubelet rotated the container log and kept only the last part), or a block's bytes do not check, the blocks before the cut are gone from `pod.log`; the files are then copied from the results folder on the runs volume (`/mnt/runs/sizing/fd16-split-recheck-<card>-try<N>/`, which also holds `split-check.log`), which needs its own CPU copy Job and the owner's go. Read the real gap between the pod's start and the container's start from kubectl, the pod's `status.startTime` against the container's `status.containerStatuses[0].state` (`running.startedAt` or `terminated.startedAt`), from the saved `pod-status.yaml`; it goes into the report to the lead and into the ledger note, beside the fixed 300 s allowance the remaining-time checks assumed. Ledger note "re-check", the card type, the exit code and that gap. Delete the Job only after every block checks.

### What to send the planning lead

The SUMMARY, `recheck-verdict.json`, `checks.txt`, the pod-start to container-start gap read from kubectl (against the 300 s allowance), any `stop-<run>-log-tail.txt`, and per configuration the gate JSON and warn-only file, then the files of the arm it ran (primary: P1, P2, P3, the harness and trainer JSONs; repeats: the hard items, `rule-<cfg>.json` and `pairs-<cfg>.json`, the trainer rule, start and pairs files), `phases.txt`, the disk peak, `memory.peak`, and the ledger row. The lead reads them before decision item 1 is read again (PLAN section 9).

### Readings taken in the build (for the lead)

1. **The start hash of the repeats-arm `--start` file: settled.** `pretrained_train.py --start-hash` (merged from `fd16-split-recheck-build`, f3413a44) makes a fresh run write `start_params_sha256` into `load.json`: `step_records.tensors_hash` over every parameter as `build_and_init` leaves it, fp32 on the host, in parameter order. The driver passes it on all nine repeats-arm trainer runs, and `trainer-start` compares each run's value with the rebuilt start's hash, per run.
2. The gate's "run guard" is the wall time of each process from its start; a run that ends inside its guard but at or past it by the clock counts as past it.
3. "Every scalar of history.jsonl" for the two strict straight runs is the computed scalars: loss, each loss part, grad_norm, lr and micro_batch of every step; the step's times, data wait and memory peaks are left out (they are measurements of the machine).
4. The harness item in strict mode judges the loss, each part and the gradient norm by P3's floors (`resume-compare` with F = 0), as Job 1's harness item judged all three.
5. Outcomes (a) covers a strict run that raises or passes its guard. A run that is not strict, or a tool, that exits nonzero (a repeats-arm run, the state process, the gate tool, a compare tool) is decision item 8 (Outcomes (e)), not a fail: the driver stops as at a remaining-time stop, exit 30, no partial verdict, tables kept and marked descriptive. A tool that exits 0 but whose result does not pass is a fail. A NaN or inf in any compared value makes its tool refuse (nonzero exit, so item 8), and the error names every run holding one and every run holding none: `step_records.py` (bitequal, hard, p3: step scalars of every run read first; p3 also the tensor differences), `pairs_rule.py` (scalars of all runs; tensors per tensor, the first one in reading order), and `split_check_tools.py` resume-compare, trainer-compare and trainer-bitequal. The one exception, for the lead to confirm: the warn-only pass W (phase 0a, descriptive only) exiting nonzero or passing its 195 s guard is recorded as `info` and the gate still runs.
6. (ruled by the planning lead, 2026-12-15) A run that does not produce what the next step needs is decision item 8 whatever its exit code, since nothing was compared: a state process with no state file, a trainer leg's first half with no ckpt.pt (strict or not), and a strict or non-strict A1 or S1 with no checkpoint before its resume runs. If the process exited 0 (or 3 for a leg's first half) the stop line says so in plain words: a harness fault to find before any rerun. A strict run that raises or passes its guard is still Outcomes (a).
7. On abandoning the primary arm (Outcomes (a)), every file the primary arm wrote under `rc/<cfg>/` (the record copies, those of the warn-only pass and the gate runs included, S1's model.pt check, any other table) moves to `rc/<cfg>/abandoned-primary/`, except the gate JSON, the warn-only warnings file, `rows/` and `trainer/`, so the repeats arm writes its own tables fresh.
8. A hard item that fails before an arm is abandoned (for example S1's model.pt check) still fails the configuration.
9. The remaining-time checks count from the container's start (`POD_T0`, set first thing in the manifest) and subtract a fixed 300 s allowance for the time between the pod's start and the container's start (the pod's own start time is not readable inside the pod). The real gap is read from kubectl at copy-off and reported; if it was over 300 s the checks overstated the time left by the difference.
10. The gate's strict A1 to A3 record copies are kept as `A1` to `A3` when the gate passes and as `GA1` to `GA3` when it fails. A run stopped by its guard can still leave a full record: `record.json` is written whole at the end of the recorded steps, before A1's checkpoint write, so an A1 stopped during its checkpoint keeps it. The driver copies whatever record each gate run left (none if it was stopped before the end of its steps) and includes it in the layout checks; it is not used for the gate decision, which a stopped run fails anyway.
11. The pod log carries large files as FILEGZ blocks (gzip and base64; over 100 KB, the record copies and the pairs tables) and small files as plain FILE blocks; every file also stays on the runs volume under RES. The SUMMARY ends with the driver log's byte count.
12. Dry-run-only hooks (refused on a real run, exit 10): `DRY_FAULTS` with `guard:<cfg>:<run>=<s>`, `notime:<check>`, `p2:<cfg>`, `hard:<cfg>`, `exit:<run>` (skips one command `run()` would start, exit 7), `raise:<run>` (skips one strict run in `run_g`, exit 1, as a raise), `gate:<cfg>` (one gradient element of A2's record moved, so the gate fails by unequal records), `rule:<cfg>` (one gradient tensor of each repeats S run scaled by 1.01), `starthash:<cfg>` (T3's recorded start hash changed), `nostate:<cfg>` and `nockpt:<cfg>:<run or leg>` (the state file or checkpoint removed after its process), and `POD_DEADLINE_S`; `split_check_tools.py dry-fault` refuses unless `SPLIT_CHECK_DRY_RUN=1`.

## What the check does not cover

- A resume after a real preemption hours into a run (PLAN line 217).
- The harness resume against an uninterrupted run's step 6 (reading 1).
- The 16-layer trainer path: Job 2 runs the harness only, as fd16-run1 did.
- Any card type other than the one measured (PLAN line 231), and memory creep past 50 steps.
- DCGM readings, which come from Prometheus outside the pod.
- What the Mac dry run cannot show, printed at the end of `test_split_check_mac.py` (CUDA, the real sizes and times, the real inputs, the cluster; the TERM path is tested there under macOS bash 3.2, not bash 5).

## Implementation readings for the lead

1. **The harness item (PLAN line 210 (i); the original wording is line 214): settled.** The harness cannot run "step 6 against an uninterrupted run": `src/pretrained_sizing.py` `longrun` always starts its batches and draws at step 0 (lines 801 and 802, verified on main `bfef2da`). The item is as built: the states A1 and S1 saved after step 5 each start two runs of 2 recorded steps, one split and one on card 0, judged by part 1's loss rule with F from part 1 (largest over its steps), plus the batch, draw and start hashes. Settled on the user's word ("yes to both") in the planning lead's window, relayed by the lead on 2026-12-11, and written into the PLAN as line 210.
2. **Two Jobs: settled** at the same time (PLAN line 210). The driver's path where part 2 ran after a failed part 1 is removed; each Job has its own SUMMARY and its own disk request.
3. **Records stay on pod-local disk only.** The PLAN allows `/mnt/runs` when the node cannot give the local disk (line 218); the driver has no such path, because reading about 140 GB of records per configuration back from the runs volume at about 25 MB/s would take about an hour and a half. Job 1 asks for 128Gi of ephemeral storage, which some 48 GB nodes may not offer; the pod then stays pending.
4. **The trainer compare's start.** The trainer saves no start, so the update rule's start is rebuilt by `pretrained_train.build_and_init` from the straight run's config.json on its device (card 0). If the rebuild differed from the real start, the rule would be looser, never tighter; the report gives the count of bit-equal tensors and the largest parameter difference per tensor.
5. **F for the trainer compare** comes from part 1's verdict, which used a constant learning rate; the trainer runs its own schedule (warm-up, lr 3e-5 at step 0 in the dry run). The loss and parts are judged at step 3; the gradient norm is reported, not judged. The trainer runs use its defaults (global batch 128, 10 epochs, 16 buffer episodes, 32 read threads) with `--micro-batch 4 --seed 0 --keep 0-7`.
6. **Host memory** at 16 layers is unmeasured; both Jobs ask for the 8-layer 32Gi / 38Gi, and an out-of-memory kill is a failed check under item 8 (see "Time and disk per Job").
7. **One state per configuration, made once** by the sweep from Wan at micro-batch 1 on card 0; A1, A2, A3, S1, S2 and the resume runs are fresh processes. `--long-steps 4` records 5 steps (`OPT_WARMUP + long_steps`, `src/pretrained_sizing.py` line 801; the dry run's verdict compares 5 steps).
8. **Wan staging** copies all three shards to pod-local disk in both Jobs (8 layers need fewer), for one code path.
9. **GPU sampler** is nvidia-smi's own loop (`-l 5`) in the background, no `sleep`; the timed window starts at the `[longrun] step 1/` line (the end of the warm-up step) and lasts the sum of the timed steps plus the median assembly time per step.
10. **Retries:** backoffLimit 0 and no pod failure policy, so a preempted pod ends its Job instead of starting again (PLAN item 8). A twin Job on a second card type is not built; it would need the claim guard of PR #165.
11. **Job 2's flags** are fd16-run1's with `--ms 1,2,4,8` (fd16-run1 also ran 16; the PLAN's part 2 names 1 to 8, line 220), one launcher per configuration, and the split flags.
12. **`EXPECT_CARD`** stops a pod on a card name other than the rendered type in its first minute; the names come from saved logs (pinned inputs), and a wrong name costs one queue wait.
13. **Job names carry no try number** (as asked: `...-p1-<card>`, `...-p2-<card>`); the results folder does. A second try of the same part and card needs the earlier Job deleted first (1.11, 2.11).
14. **Additions beyond the PLAN's wording (2026-12-11 review of PR #209), for the lead:** the one-card load of the trainer's leg b `model.pt`, written on the split layout (`p1-<cfg>-model-check-trainer-b`, beside the harness `model.pt` check); each run's layout read from what the run recorded (`record.json` meta for the nine harness runs, the trainer's `config.json` and `config-resume-step2.json` for its legs; `p1-<cfg>-layouts` and `p1-<cfg>-trainer-layouts`); the verdict's step count (`p1-<cfg>-verdict-steps`, 5).
15. **A TERM** (the pod deadline) makes the driver stop the running step's whole process group (TERM, then KILL after 30 s, inside the pod's 120 s grace), print its exit lines and SUMMARY, and remove `RES/p2/<cfg>/ckpt` if a checkpoint was left there; it removes nothing outside its own `RES` and `/work`. The Mac dry run tests this under macOS bash 3.2; the pod runs bash 5.
16. **Time limits on the first-minute card check:** 120 s for nvidia-smi and 300 s for the torch card read, exit 22. The parameter-count check of Job 2 takes its expected counts from `EXPECT_PPC` (default the PLAN's dinov3 counts, line 180), so the dry run takes the same path with the tiny model's counts.
