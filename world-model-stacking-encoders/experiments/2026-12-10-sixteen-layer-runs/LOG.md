# LOG: sixteen-layer runs

## 2026-12-20T05:15Z [agent] The J pair (none, dinov3) submitted as opportunistic A100 Jobs; both Pending. PR #233 merged
- **Owner (experiment window, about 04:46Z):** "merge 233", "go on the 16-layer none J run on an A100 at opportunistic priority", "go on the 16-layer dinov3 J run on an A100 at opportunistic priority" (three of five lines pasted together). Held until the lead's PR #231 (PLAN "Amendments", the third entry of 2026-12-19: route T2 at `priorityClassName: opportunistic`, J pair first) was on main: merged 2026-12-20T05:07:45Z as a951658e on the owner's "merge 231" in the planning window. The owner's planning-window decision of 2026-12-19 about 07:35Z (relayed by the lead): the opportunistic route while the quota is 0, the J pair first, never `opportunistic2`.
- **Worst case, stated to the owner in the experiment window before the submits (04:50Z):** free; one A100 each; about 50 h of training each if undisturbed; any other pod can preempt at any time, each preemption losing up to 300 steps (about 41 min) plus setup and requeue; the number of preemptions is unknown; finishing by 2026-12-23 unlikely; gate 15 of 16 GPUs.
- **PR #233 (verified):** merged 2026-12-20T05:08:26Z, merge commit `$C` = 1245bc2be13683fc5d21aebf22ecd546631eaf56, head d3f89435 (the lead's "nothing more" at that head). `git diff d3f89435 $C` over `jobs/`, `RUN.md` and `src/`: empty.
- **Step 1, Mac checks at `$C` (verified, worktree detached at `$C`):** `jobs/test_render.py` "all ok"; `pytest -q test_pretrained_train_l16.py test_fit_watch.py` "10 passed"; `test_pretrained_train.py` and `test_two_card_split.py` "all checks passed"; `git diff --stat af0e220 $C -- world-model-stacking-encoders/src`: four files added (fit_watch.py, test_fit_watch.py, test_pretrained_train_l16.py, test_ckpt_sigterm.py), nothing else.
- **Step 2, caps and space (verified, kubectl):** gate before these two (05:12:03Z): 11 Jobs, 11 unfinished pods, 13 GPUs held or pending; with them 13 Jobs against 20, 15 GPUs against 16. Quota `a100-limit`: hard 0, used 0 (04:44Z); not needed for this class. Node read (04:47Z, `kubectl get nodes`, region us-west, the two 80 GB products): eight nodes without a blocking taint, driver major 620 on each: nautilus-it-gpu07, gpu08.fullerton.edu, rci-nrp-gpu-05.sdsu.edu (PCIe, 4 cards each); node-1-1, 1-3, 1-4, 2-2, 2-3.sdsc.optiputer.net (SXM4, 8 each). node-1-2 and node-2-4 carry `nautilus.io/hardware=large-gpu:NoSchedule`; rci-nrp-gpu-06 and 07 carry the csu-tide reservation. Free space on `stacking-encoders-runs`: last reading 790.4 GiB free (sizing Job 1's pod log, 2026-12-11); no fresh reading (no pod of ours mounts it read-write now); two runs need 200 GB by the step's rule.
- **Step 3, ConfigMap (verified):** `stacking-encoders-l16-train-src` created 2026-12-20T05:11:27Z (uid ba8f5bdc-f367-422b-8c7f-81d6548fcea0; server dry run first) from the 9 files of `git show $C:world-model-stacking-encoders/src/<key>`; read back: 9 keys, each sha256 equal to `git show`.
- **Step 4, renders (verified):** `jobs/render.py train none J --commit $C --priority opportunistic` and the same for dinov3: "remaining FILL_ placeholders: none"; 14 sha256 lines in each; outside comments exactly one `priorityClassName: opportunistic` line, no toleration. Files committed to main at d31b3371: `jobs/rendered/job-train-none-j-s0-opportunistic.yaml` (sha256 3269f3eefdbe52d4d194acdb15a8e748927ee33e3a1fdf2015a5f3ba169e94ee) and `jobs/rendered/job-train-dinov3-j-s0-opportunistic.yaml` (sha256 40c3a56524091bd67f3f230e0f2ec48cceefc4a1bdf99522d79e2dddc2d43fe8). The two differ only in the config name, the deadlines, TRAIN_TIMEOUT_S and host memory.
  - **Reading for the lead:** step 4 says "no sleep ... outside comments"; the rendered script has one `sleep 2` inside `claim_stop` (the afm template's claim guard, before its exit). It is not an idle hold; the render is as reviewed. Not changed.
- **Step 5, server dry run (verified, 05:11Z):** each "created (server dry run)", no warning, no quota error.
- **Step 6, submitted (verified, kubectl):** both created 2026-12-20T05:12:16Z.
  - `stacking-encoders-l16-train-none-j-s0`, uid 0929625f-6395-428f-b46e-53d3769badf1; none, mask J (`--action-mask all`), training seed 0, keep 0-15, micro-batch 4, 21,696 steps, ckpt-every 300; 1 `nvidia.com/a100`, memory 40Gi / 48Gi; pod limit 370,800 s; Job deadline 1,018,800 s = 2027-01-01T00:12:16Z; out `/mnt/runs/runs/l16-none-j-s0`.
  - `stacking-encoders-l16-train-dinov3-j-s0`, uid 77bd33b9-faf0-4bbe-9370-c094a1109872; dinov3, mask J, training seed 0, same flags; memory 48Gi / 56Gi; pod limit 374,400 s; Job deadline 1,022,400 s = 2027-01-01T01:12:16Z; out `/mnt/runs/runs/l16-dinov3-j-s0`.
  - Both: `priorityClassName: opportunistic` (read back from the pods), backoffLimit 3, FailJob on the script's exit codes, Ignore on DisruptionTarget, ttl 604,800 s. Copies of the manifests in `results/<job>/` (main checkout, not committed).
- **State at 05:12:26Z (verified):** pods `stacking-encoders-l16-train-none-j-s0-r82h5` and `stacking-encoders-l16-train-dinov3-j-s0-5z8vc` Pending, no node; scheduler: "2 Insufficient cpu, 3 Insufficient memory, 7 Insufficient nvidia.com/a100 ... 8 No preemption victims found for incoming pod".
- **Not yet seen on a real pod (carried from the PR):** the image's bash and awk with the TERM trap, a real preemption's pod JSON, that the Ignore rule keeps a preemption out of `backoffLimit`, a 16-layer resume and its host memory, setup and requeue times.
- **Compute used:** none (both Pending).
- **Next step:** one-shot checks on the owner's "status" (no watcher). Pending over 2 h: tell the lead with the PodScheduled message and the free 80 GB A100 count (step 6). When a pod runs: step 7's first-minutes reads (FIT verdict, projection, GPU use against 40%, host memory), step 8 at the first checkpoint. At the first preemption: pod JSON (exit code, phase, DisruptionTarget), `status.failed`, the resume lines; the first real resume's host memory goes to the lead before the run is left alone. Pod log and pod JSON saved at every check. The F pair renders from the same `$C` and waits on the owner's own go.

## 2026-12-20T23:10Z [agent] Neither J run has started; the Jobs replaced their Pending pods four times without counting a failure
- **Asked by:** the lead's read request of 23:02Z (the owner's "status" in the planning window).
- **State (verified, kubectl 2026-12-20T23:06Z):** both Jobs active 1, `status.failed` absent (0), `uncountedTerminatedPods` empty, `terminating` 0. Pods now: `stacking-encoders-l16-train-none-j-s0-5q8gk` created 21:20:03Z and `stacking-encoders-l16-train-dinov3-j-s0-5rl55` created 21:47:59Z, both Pending, no node; scheduler: "1 Insufficient cpu ... 3 or 4 Insufficient memory ... Insufficient nvidia.com/a100".
- **Pod history (verified, public Prometheus `kube_pod_info`, `kube_pod_status_phase`, `kube_pod_deletion_timestamp` at 1-minute steps, 05:10Z to 23:08Z):**
  - none: `-r82h5` Pending 05:13Z to 10:36Z, phase Failed seen at 10:37Z, deletion timestamp 2026-12-20T10:36:56Z; `-d5j4g` Pending 10:38Z to 10:55Z; `-zv9fx` Pending 10:57Z to 21:19Z; `-5q8gk` Pending since 21:20Z.
  - dinov3: `-5z8vc` Pending 05:13Z to 21:47Z; `-5rl55` Pending since 21:48Z.
  - No pod of either Job was ever bound to a node: no `node` label in `kube_pod_info`, no `kube_pod_container_state_started`, no running series, no DCGM series.
- **What removed them: not known.** The pods ended while Pending and unbound; the Kubernetes events (1 h TTL) are gone and Prometheus has no `kube_pod_status_reason` for them. That `status.failed` stayed 0 fits the podFailurePolicy Ignore rule on `DisruptionTarget` (an API eviction or a deletion that sets that condition) but the condition itself was not seen (speculative). This is not a training preemption: no step ran, nothing was written to the run folders, no resume.
- **First-pod reads not possible yet:** no FIT verdict, no step, no free-space print, no resume, no preemption of a running pod.
- **Ledger:** four rows (the removed pods; queue time only, run 0) from Prometheus.
- **Compute used:** none.
- **Next step:** at the next "status": the pods' state; if a pod has started, the first-minutes reads (RUN.md step 7) and the free-space line; at the first preemption of a running pod, its pod JSON (exit code, phase, DisruptionTarget) and `status.failed`. If pods keep being removed while Pending, read the events within the hour after a replacement to learn the reason.

## 2026-12-21T00:40Z [agent] Cause seen: the dinov3 pod was bound to an A100 and preempted half a second later; still no pod has started
- **Asked by:** the owner's "status" in this window (2026-12-20 16:39 PST).
- **Seen in the events (verified, `kubectl get events` at 00:39Z, default-scheduler):** `stacking-encoders-l16-train-dinov3-j-s0-5rl55` "Successfully assigned aria-world/... to node-1-4.sdsc.optiputer.net" at 2026-12-20T23:47:17.391Z, then "Preempted by pod b7e6a96d-c932-443d-b16e-adc134a30c8f on node node-1-4.sdsc.optiputer.net" at 23:47:17.924Z. Its two volumes attached at 23:47:18Z; no container start (Prometheus `kube_pod_container_state_started` none). The Job created `-hgqd4` at 23:47:37Z. `status.failed` still 0 on both Jobs.
- **Reading (the cause of this one is known; the earlier four are not, but fit the same pattern, speculative):** a card on one of the open 80 GB nodes frees, the scheduler binds our opportunistic pod to it, and within a second a waiting pod of higher priority (the quota-class A100 queue; 34 such pods were Pending on 2026-12-19) preempts it. While that queue is non-empty our pods may rarely keep a card. The Ignore rule on `DisruptionTarget` kept all five removals out of `backoffLimit` 3 (verified for the counter; the condition itself not read on a pod).
- **State (verified, 00:39Z):** none `-5q8gk` Pending since 21:20:03Z; dinov3 `-hgqd4` Pending since 23:47:37Z; scheduler "3 Insufficient memory, 8 Insufficient nvidia.com/a100 ... 8 No preemption victims found". No FIT verdict, no step, no free-space print, no resume yet. Quota `a100-limit` still 0.
- **Ledger:** one row for `-5rl55` (queue 2.00 h, run 0).
- **Next step:** told to the lead for the owner. Nothing changed on the Jobs.

## 2026-12-22T00:05Z [agent] Both J Jobs deleted in the ConfigMap cleanup; neither ever trained
- The namespace restriction and the cleanup are in the diagnosis LOG entry of the same time. `stacking-encoders-l16-train-none-j-s0` and `-dinov3-j-s0` were deleted about 2026-12-21T19:03Z with ConfigMap `stacking-encoders-l16-train-src` (not by this session). Neither had a pod start a container; nothing was written to `/mnt/runs/runs/l16-*` except possibly the claim directory (not read). At 18:56Z the dinov3 Job was on its sixth pod (`-zrztb`, Pending). No resubmit until the code comes from the volume or the image.

## 2026-12-23T00:59Z [agent] PR #240 merged; the four 16-layer Jobs submitted at normal priority
- **Go:** the owner in the planning window, passed on by the lead (message of 2026-12-23T00:57Z, quoting "can you tell it to merge and start on the four 16 layer runs"): merge of PR #240 and one Job each for none J, dinov3 J, none F, dinov3 F. Nothing else is covered.
- **Code from git (PR #240, merge commit 6ba670fc9848aaf0cf7453c6c383a93ea8294fba, 2026-12-23T00:57:32Z):** no ConfigMap and no script in the manifest; an init container checks 10 files out of the public repository into /src, one sha256 over them is compared with the render (exit 19). Reviewed: no must-fix, three should-fix, all fixed, "clean" at d64c57c02908bd8d571f83f80833813eddaa1337.
- **`$C` for the four runs: 98ea709d659101b60be6125dd2d85ff1ab17a8b8** (CODE_SHA256 4be60040db327faaf1469105361da01d1fc4072040d30bc4fc5b9e9e86486f61); `src/` identical to 1245bc2b.
- **A100 quota (verified, kubectl):** `a100-limit` hard 4, used 0 at 2026-12-23T00:10Z (0 at 2026-12-22T01:13Z), so the quota route is used and not the opportunistic one.
- **Before the submit (verified, this session, main at 6ba670fc):** `jobs/test_render.py` "all ok"; NRP preflight 0.3.0 RESULT=ok on the four files; server dry run created all four, no warning; no Job or pod of ours in the namespace; eight nodes without a blocking taint in us-west with an 80 GB A100 and driver 620. Free space on the runs volume: 790 GiB, the last Prometheus sample within 10 days, not a fresh read (the pod's own guard reads it).
- **Submitted (kubectl create, normal priority, one A100 each):**
  - `stacking-encoders-l16-train-none-j-s0`, uid f10b4125-9ded-4f9e-af1f-34446351da43, 00:58:14Z, file sha256 9494667949a5dd822693453d13bf8a17c114ed4c9b6b804820bc59d5a701431b, pod `-kmxq5`
  - `stacking-encoders-l16-train-dinov3-j-s0`, uid 61de1704-7d25-44f8-a75b-e357af0e7c3b, 00:58:15Z, aa8eb5bee16ae361009d6f069eca474db5269b0e6a93c1a9ec58487a6a0e0412, pod `-l9l7t`
  - `stacking-encoders-l16-train-none-f-s0`, uid 4149433b-86ba-4d56-bae7-9d859ff7ba4e, 00:58:15Z, b9cf91003adef5c384b28d917633f2fae3de8fed5600022d0275c8da2998e410, pod `-vklm7`
  - `stacking-encoders-l16-train-dinov3-f-s0`, uid 4bd2b037-4e07-4aa3-9615-510cbd5a11e3, 00:58:16Z, d4fe2ee1f32bd736d501014638eea1e7d7756b7a064abb8d6cc3907c5b45f2bb, pod `-mrtw9`
- **State at 00:59:01Z:** the quota admitted all four (used 4 of 4); all four Pending, "4 Insufficient memory, 7 Insufficient nvidia.com/a100" among the nodes that match.
- **Not exercised yet:** the `alpine/git:2.45.2` image and the subPath mount on a real pod; the first pod's init container is the first test. If it fails: tell the lead before resubmitting anything.
- **Compute used:** none so far. **Next step:** the first-minutes read of each run (RUN.md step 7) to the lead; ledger rows once a pod starts.

## 2026-12-23T03:32Z [agent] none J is training: the first 16-layer run on Nautilus; the other three wait
- **Start (verified, kubectl):** pod `stacking-encoders-l16-train-none-j-s0-kmxq5` on node-1-4.sdsc.optiputer.net (A100-SXM4-80GB); created 00:58:14Z, scheduled 03:20:10Z, init container 03:20:24 to 03:20:29Z, main container started 03:20:32Z. Queue wait 2.37 h (created to container start).
- **Init container, first time on a real pod:** exit 0, "code: commit 98ea709d659101b60be6125dd2d85ff1ab17a8b8 checked out"; the image was already on the node; the subPath mount and the hash check passed, 10 hashes printed. So the checkout from git works on the cluster.
- **First minutes (verified, the pod log; RUN.md step 7):** `CARD NVIDIA A100-SXM4-80GB -> --ckpt-every 300`; `CLAIM: took`; `MODE: fresh`; 791 GiB free on the runs volume (need 100); 5 Wan files OK, staging and sha256 111 s; FLAGS with `--micro-batch 4 --first-batch-report --keep 0-15 --action-mask all`; "micro-batch 4 x 32".
- **FIT: pass** at 70,250,397,696 B against the line 76,610,823,782 B (0.9 x 85,123,137,536 B): 0.825 of the card's torch total.
- **Loss:** first batch 4.080 at start (predict-zero 2.898); step 0 4.080, step 25 2.085; gradient norm 26.3 to 4.8. Early warm-up steps, no reading.
- **Time:** 8.495 s/step (steps 2 to 20), inside 7.71 to 10.8 s, so the interval 300 stands; 51.20 h for 21,696 steps without the checkpoint writes, against the cap of 101 h. Data wait 0.1 s in 20 steps.
- **GPU use:** 93 to 98% in the pod's 30 s samples from 03:24:32Z to 03:31:32Z (NRP's line is 40%).
- **Host (public Prometheus, about 03:32Z):** working set at most 20,193,783,808 B (18.8 GiB of the 40Gi request); CPU 1.02 cores of the request.
- **Expected end (arithmetic, speculative):** 03:22:50Z + 51.2 h + 72 checkpoint writes at the 64 s measured in the sizing (1.3 h) = about 2026-12-25T08Z, if the pod is not interrupted. First checkpoint (step 300) about 04:07Z; its write time and the host memory around it are still to be read (RUN.md step 8).
- **The other three** (dinov3 J, none F, dinov3 F): Pending at 03:31:44Z, 2.6 h in.
- **Watching:** at the lead's request one read-only kubectl read of our four pods every 20 min, up to 12 h, ends on any change; no model turns while it waits.
- **Compute used:** one A100 on Nautilus from 03:20Z (free). **Next step:** the first checkpoint's read; the first-minutes read of the next run that starts.

## 2026-12-23T05:33Z [agent] none F and dinov3 J are training too; none J passed its first checkpoints; dinov3 F still waits
- **none F, start (verified, kubectl):** pod `-vklm7` on node-1-3.sdsc.optiputer.net (A100-SXM4-80GB); created 00:58:15Z, scheduled 04:53:18Z, init container 04:53:25 to 04:53:31Z exit 0 (commit 98ea709d checked out), main container 04:55:07Z. Queue wait 3.95 h.
- **none F, first minutes (verified, pod log):** hash check passed; CLAIM took; MODE fresh; 754 GiB free; Wan files OK in 107 s; `--action-mask first_frame`. **FIT: pass** at 70,250,397,696 B against 76,610,823,782 B. 8.454 s/step (steps 2 to 20), 50.95 h without writes, cap 101 h; data wait 0.6 s. Loss 4.048 at step 0, 2.034 at step 25, 0.783 at step 100. GPU 93 to 98% (the 30 s samples 05:02:38Z to 05:11:08Z). Host working set 18.7 GiB of 40Gi at 05:20Z, about 1.0 core.
- **dinov3 J, start (verified, kubectl):** pod `-l9l7t` on nautilus-it-gpu07.fullerton.edu (A100 80GB PCIe); created 00:58:15Z, scheduled 05:05:42Z, init container 05:05:55 to 05:06:01Z exit 0 (same commit), main container 05:07:07Z. Queue wait 4.15 h.
- **dinov3 J, first minutes (verified, the log on the volume; `kubectl logs` of this node lags by minutes):** hash check passed; CLAIM took; MODE fresh; 754 GiB free; Wan files OK in 62 s; `--action-mask all`, in_dim 1072. **FIT: pass** at 70,936,166,400 B against 76,610,823,782 B. Loss 5.294 at step 0, 3.692 at step 25, 2.516 at step 99. Host working set at most 35.3 GiB of the 48Gi request (05:08Z to 05:32Z).
- **dinov3 J is slower than its median step (verified, 100 step lines):** median 9.222 s/step, mean of steps 1 to 99 9.912 s, 9.95 s of wall time per step. Nine steps were slow: step 0 (10.98 s after 48.4 s of data wait), 10 (34.0 s), 30 to 33 (19.1, 21.1, 18.4, 14.6 s), 51, 72, 95 (11.0 to 12.2 s). Data wait is near 0 in all but step 0, so the time is inside the step while the GPU idles. GPU 77% on average over the 29 samples from 05:17:38Z, 9 of them under 70%. The trainer's "after 20 steps" line (10.478 s/step, 63.15 h) includes the 34 s step.
  - **Cause not established.** The container was held back by its CPU limit (2400m) in the same minutes (Prometheus `container_cpu_cfs_throttled_seconds_total`, 3-minute rate up to 2.1 at 05:16Z, 1.05 at 05:18Z, 1.04 at 05:22Z; 0 on both none pods), which fits the feature-reading threads competing with the training process (speculative). It does not touch the training math: batches are the same for any thread count. dinov3 F has the same limits and may do the same.
  - Not over any line: NRP's 40%, the 7.71 to 10.8 s interval range, the 102 h cap. Nothing changed on the Job.
- **none J, checkpoints (verified, pod log):** "step 300 written ... in 71.4s"; "[projection] with checkpoint writes: ... 8.483 s/step over 299 steps; full run ... = 51.12 h compute + 72 writes x 71.4 s = 52.55 h"; step 600 written in 66.4 s. Host working set around the first write (04:08Z): 20.3 GiB before, 20.9 GiB at 04:08Z, 11.2 GiB at 04:09Z (page cache let go), resident 9.1 GiB throughout; 1-minute samples, a shorter peak would not show. 895 steps in the history, median 8.408 s; loss 0.383 at step 700.
- **Expected ends (arithmetic, speculative, no interruption):** none J about 2026-12-25T08Z, none F about 09:20Z, dinov3 J between 14:15Z (median pace) and 18:40Z (pace of the first 100 steps).
- **dinov3 F:** Pending at 05:12Z, 4.2 h in. One new wait started 05:20Z, same terms (one read every 20 min, 12 h; also ends if one of the three stops Running).
- **Ledger:** rows for none F and dinov3 J. Logs in `results/<job>/` (main checkout, not committed).
- **Compute used:** three A100s on Nautilus (free): from 03:20Z, 04:55Z and 05:07Z. **Next step:** first minutes of dinov3 F; dinov3 J's step-300 line and pace with that read.

## 2026-12-23T08:22Z [agent] All four 16-layer runs are training
- **dinov3 F, start (verified, kubectl):** pod `-mrtw9` on rci-nrp-gpu-05.sdsu.edu (A100 80GB PCIe); created 00:58:16Z, scheduled 07:52:17Z, init container 07:52:28 to 07:52:34Z exit 0, main container 07:54:36Z. Queue wait 6.94 h.
- **dinov3 F, first minutes (verified, the log on the volume):** hash check passed; CLAIM took; MODE fresh; 681 GiB free; Wan files OK in 167 s; `--action-mask first_frame`, in_dim 1072. **FIT: pass** at 70,936,166,400 B against 76,610,823,782 B. Loss 5.256 at step 0, 3.649 at step 25, 2.642 at step 100. Median 10.353 s/step, mean of steps 1 to 104 10.721 s, 10.74 s of wall time per step; the trainer's "after 20 steps" line: 10.631 s/step, 64.07 h without writes. This card is slower per step than dinov3 J's (median 9.22 s), also a PCIe A100; why is not known. GPU 78.7% on average over the 38 samples 08:02:07Z to 08:20:37Z.
- **dinov3 J (verified):** step 1,115. Last 300 steps: mean 9.311, median 9.213 s/step. GPU 85.2% on average over the last hour (120 samples, 07:21Z to 08:20Z; 20 under 70%, checkpoint writes included). CPU throttling (Prometheus, 10-minute rate) 0.07 to 0.19 from 06:00Z on, after 1.11 at 05:50Z. Checkpoint writes 193.8, 177.7, 173.7 s, against 61 to 85 s on the two none pods; the trainer's projection with writes at step 300: 62.97 h. At the pace since then about 60.5 h (arithmetic).
- **The slow steps follow the data order (verified):** in both dinov3 runs steps 10, 30, 51, 72 and 95 are slow (dinov3 F: 15.8, 17.4, 20.1, 17.5, 19.8 s), and dinov3 J has gone on with one step of 10.2 to 12.0 s about every 20 steps. Same seed, same plan, different nodes. That fits the loader taking in the next group of episodes (16 per buffer) and competing for the CPU (speculative). dinov3 J's extra ones (31 to 33) were not repeated. It changes time, not the batches.
- **none J, none F (verified):** step 1,889 and 1,242 at 08:00Z; last 300 steps 8.581 and 8.646 s/step on average; GPU 93.0% and 92.2% over the last hour, checkpoint writes included.
- **Host memory (verified, cgroup files and Prometheus):** `oom` and `oom_kill` 0 on all four. The working set has touched 50.4 GiB (dinov3 J, limit 56Gi) and 43.6 GiB (none F, limit 48Gi, one sample at 05:43Z in a checkpoint write), but that counts file cache; the process memory (rss) is at most 28.2 GiB in the dinov3 pods and 9.4 GiB in the none pods.
- **Lead's lines (message of 05:34Z), checked at 08:21Z:** projection with writes under 80 h, GPU above 60% over the hour, no run stopped: none crossed. dinov3 F has less than an hour of samples and no checkpoint yet.
- **Expected ends (arithmetic, speculative, no interruption):** none J about 2026-12-25T08:40Z, none F about 10:20Z, dinov3 J about 17:00Z, dinov3 F about 2026-12-26T04:20Z (its writes taken as dinov3 J's 180 s).
- **Ledger:** row for dinov3 F. Logs in `results/<job>/` (main checkout, not committed).
- **Compute used:** four A100s on Nautilus (free), the whole quota. **Next step:** no wait is running now (nothing left Pending); the lead says whether one is wanted for the ends. When a run ends: `=== MODEL` sha256, logs, ledger end and run time.

## 2026-12-23T10:05Z [agent] PLAN step 4 done: the reading script and the evaluation's depth check are merged; all four runs still training
- **PR #248 (merge 7fd85a8a, head 8f2aea3d): `analysis/depth_reading.py` and its test.** Stages bridge, clean, full; exact fractions; exactly one case. Verified on the Mac: `test_depth_reading.py` "all ok" (10 groups, synthetic numbers and logs); the `reference` stage counts the saved 8-layer records to exactly the successes written in the script (8 clean and 12 LIBERO-Plus passes). Written before any 16-layer outcome exists. The reviewer's own implementation from the PLAN text agreed on all its random and on-edge inputs.
  - **Readings the PLAN leaves open: R1 to R11 in the script's header, confirmed by the lead** (two comments on the PR). The ones to remember when running it: the first COMPLETE clean stage writes `analysis/clean-report.json`, never overwritten and to be committed at once, and the full stage takes only that file; clean J passes 42 and 43 that arrive later are description only (`--after-outcome`); a log with raised rollouts is read only when named with `--errors-read`, after the lead has read its error text and keys, each missing rollout having raised twice.
- **PR #247 (merge 6cd1ad34, head c1392430): `src/rollout.py --expect-layers N`.** No new depth setting was needed: the model is built from the checkpoint's own config, fp32 weights with bf16 autocast at any depth. The flag refuses another depth, a config that disagrees with the weights, or non-fp32 weights, and writes `layers` and `action_mask` into every record. Without it, records and action chunks equal those of `rollout.py` at c2447680 on the same tiny 8-layer checkpoint (verified, CPU). Not tested: bf16 autocast and CUDA graphs at 16 layers, memory, speed and GPU use on an L40 (the timing smoke).
- **What the evaluation pod script must do (not written):** `--expect-layers 16` (8 for the bridge), keep rollout.py's "finished:" line, print the errors file.
- **Open for a follow-up PR, due before the LIBERO-Plus stage:** the PLAN's "Also reported" (per suite, per category, training losses) and the reviewers' nits (a test that changes only the pins; the `--no-clean8` wording; compare action mask and checkpoint before a resume; tests for t_d reaching the policy and for experts of different depth).
- **Runs, one read at 10:04Z (verified, kubectl and the logs on the volume):** all four Running, 0 restarts. Pace is the mean of the last 300 steps, GPU the mean of the last 120 samples (about 09:05Z to 10:04Z, checkpoint writes included).
  - none J: step 2,744; 8.428 s/step; GPU 92.3%. none F: step 2,097; 8.534 s/step; GPU 92.6%. Both: no CPU throttling.
  - dinov3 J: step 1,736; 9.323 s/step; GPU 86.7%; writes 199.4 and 191.6 s at steps 1,200 and 1,500; throttling 0.07 to 0.20 over the last two hours.
  - dinov3 F: step 661; 10.724 s/step (median 10.423); GPU 73.7%, 27 of 120 samples under 70%; throttling 0.11 to 0.43. First checkpoint written in 85.1 s; its projection with writes 66.94 h; step 600 in 100.6 s.
  - The lead's lines (80 h, 60% over an hour, no run stopped): none crossed.
- **Expected ends (arithmetic from the wall time of the last 300 steps, speculative, no interruption):** none J about 2026-12-25T07:55Z, none F 10:05Z, dinov3 J 17:35Z, dinov3 F 2026-12-26T03:00Z.
- **Watching:** one quiet wait since 08:22Z (a kubectl read every 20 min, up to 12 h; ends when one of the four stops Running).
- **Compute used:** the four A100s on Nautilus (free). No Job file made, nothing submitted. **Next step:** the owner's word on the evaluation Jobs (bridge check, timing smoke, clean, LIBERO-Plus) and on the clean t_d = 1 resubmits; the follow-up PR.

## 2026-12-23T18:00Z [agent] PR #249 merged: the evaluation Job files, bridge check first; nothing submitted
- **Asked by:** the lead, 2026-12-23 about 17:35Z, on the owner's OK to prepare them. Each Job still needs the owner's own yes.
- **What:** merge commit 8c60ca35a326a80362c0290944ab23af0599c195. `jobs/render_eval.py` renders bridge, smoke, clean and LIBERO-Plus Jobs from the 8-layer evaluations' own templates; pod scripts `jobs/eval_{clean,lp,smoke}_pod.sh` and the evaluation code come from GitHub (script commit 60b9d4d50f7c6f119b496fccb948e54f127c9a8b, code commit 6cd1ad341621962cb086755d82dcd8321f19e4f8), no ConfigMap. Steps, order and all nine differences from the 8-layer Jobs: `RUN-eval.md`.
- **Ready:** the four bridge files in `jobs/rendered/job-bridge-<cell>-s0-e41.yaml` (8-layer checkpoints, one clean pass at evaluation seed 41, 4 shards, L40 or L40S). The 16-layer files need the `=== MODEL` sha256 of a finished training run, and clean and LIBERO-Plus also the smoke's rate.
- **Order:** first bridge Job `none-j` alone, its GPU use read after about an hour; then the other three; no 16-layer evaluation Job, smoke included, before the bridge is read as "matches".
- **Checks (verified, Mac):** `jobs/test_render_eval.py` all ok (24 Jobs; the pod scripts run with a stand-in simulator and read back by `analysis/depth_reading.py`); NRP preflight RESULT=ok. Fresh read-only reviewer: five should-fix, fixed; clean at 4e6823a9; one RUN-eval.md line changed after it.
- **Not tested:** a real card (memory, speed, GPU use of either depth on an L40), the server dry run, bash 5 with the GNU tools.
- **Waits on:** room under the 16-GPU gate (four training runs plus six clean diagnosis Jobs count 16 now), the lead's word on readings E-a to E-d in `RUN-eval.md`, and the owner's yes per Job.
- **State at 18:00Z (verified, kubectl):** the four training pods Running, 0 restarts; the 12 clean diagnosis pods Pending.
- **Compute used:** none for this work. **Next step:** the first bridge Job on the owner's yes; the "Also reported" PR, due before the LIBERO-Plus stage.

## 2026-12-23T18:18Z [agent] First bridge Job submitted: none-j, clean LIBERO, evaluation seed 41, on a 48 GB card
- **Go:** the owner's yes, passed on by the lead (2026-12-23, about 18:15Z), to the lead's question whether to submit the four 8-layer check Jobs, "with the first one going now even though it takes us to 18 GPUs, over your limit of 16, and the other three only after its GPU use looks fine and they fit within 16". Answer, word for word: "yeah sure if you think thajts a good idea". The exception to the 16-GPU gate covers this one Job.
- **Test-set use, logged before any outcome is read:** clean LIBERO, 2,000 rollouts, evaluation seed 41; checkpoint `/mnt/proxy/runs/baseline-none-s0/model.pt` (8 layers, joint mask, training seed 0, sha256 b25e63e61d6297d523eb75f9e334f179e5faac58c06aaa81da92d4ca3fcdc732).
- **Job (verified, kubectl):** `stacking-encoders-l16-bridge-none-j-s0-e41`, uid e21d9f6a-1e9f-454d-a5ed-e1270ab36684, created 2026-12-23T18:17:32Z, 4 shards, 2 at a time, L40 or L40S. File `jobs/rendered/job-bridge-none-j-s0-e41.yaml` as merged in PR #249 (sha256 44dbe75221b0). Deadline 684,000 s after creation (about 2026-12-31T16:17Z); TTL 7 days after it ends.
- **Checks before the submit (verified):** code check ok, NRP preflight RESULT=ok, server dry run passed, no Job of that name; 10 Jobs and 16 GPUs before, 11 Jobs and 18 GPUs after, pending pods counted.
- **State at 18:17Z:** both pods Pending; the scheduler finds 7 nodes that match and none with a free GPU.
- **Next step:** first minutes of the first pod (RUN-eval.md step 5); its GPU use over the rollout phase after about an hour. Under 40%: nothing more is submitted and the lead takes it to the owner. Above 40%: dinov3-j, none-f and dinov3-f, each only when it fits within 16 GPUs and 20 Jobs. When all four are complete: `depth_reading.py bridge`, output to the lead, who recounts. No smoke or other 16-layer evaluation Job on this yes.

## 2026-12-23T18:21Z [agent] PR #250 merged: the PLAN's "Also reported" tables, before any 16-layer outcome
- **What:** merge commit a276d612b524f38ebe0779bdb7f954616eff2bfc. `analysis/also_reported.py`: rates per suite and per LIBERO-Plus category beside 8 layers, dinov3 above or below none by mask, depth and pass, and the final training losses, cards, micro-batch and wall time. Description only. It opens only records that a report of `depth_reading.py` has already read. This was the PR due before the LIBERO-Plus stage.
- **Readings D1 to D6 (script header), confirmed by the lead.** In a write-up lead with the mean loss over the ten steps 20,700 to 21,600, not the last step (one batch). No decision about a run is made from training losses.
- **Same batches at both depths (verified in the code and the logs):** for one configuration, clips, noise and noise levels are drawn for the whole batch of 128 before it is split into micro-batches of 8 or 4; the drawing code is the same in the commits of all eight runs.
- **Also in the PR:** tests for the reviewers' open points (pins changed alone, `--t-d` reaching the policy, experts of different depth). Left out, agreed with the lead: a mask and checkpoint check before a resume, because `rollout.py` stays pinned for the evaluation Jobs.
- **Checks:** the analysis tests pass on the Mac; run on the saved 8-layer records and logs only. Fresh reviewer, two looks: one must-fix, fixed; the last small changes (one sentence, three tests, which snapshot of a pod is read) came after the second look.
- **Compute used:** none. **Next step:** as in the entry of 18:18Z.

## 2026-12-24T07:02Z [agent] Training none F stopped at step 10,508 on a GPU error of its node; the Job made a new pod, which waits for an A100 and will resume from step 10,500
- **What happened (verified):** pod `stacking-encoders-l16-train-none-f-s0-vklm7` on node-1-3.sdsc.optiputer.net ended 2026-12-24T06:47:43Z with exit 1 after 25.88 h: `RuntimeError: CUDA error: unspecified launch failure` right after step 10,508. Last checkpoint: step 10,500, written in 82.9 s at about 06:46Z (`ckpt.pt`, 39,110,803,041 bytes). Lost: 8 steps.
- **Fault check (PLAN "Runs", stage 2 PLAN line 109):** not our code or memory, as far as the records show. Prometheus lists five pods of four other namespaces on the same node, on GPUs 1, 2, 3, 5 and 7, that ended with "Error" in the same minute (06:47 to 06:48Z); ours was on GPU 4. No ECC errors recorded; the Xid metric reads the same value before and after, so it says nothing. GPU memory in use was 67.5 GB as in every step, GPU use 92.4% on average over the training phase. The cause on the node is not known to us.
- **Resume:** the exit code is a retry in the Job's rules, so Kubernetes made pod `...-none-f-s0-k9tx4` at 06:47:53Z by itself (backoffLimit 3; `status.failed` 1). This is the one rerun the fault rule allows. It is Pending: its old GPU went to another user.
- **Saved (verified):** the pod itself is gone, so its log comes from the proxy volume, read with `kubectl exec ... cat` in our running none J pod: `results/stacking-encoders-l16-train-none-f-s0/volume-log-vklm7.log`, sha256 37ecff503fba, equal on both sides.
- **The others at 06:59Z:** none J, dinov3 J, dinov3 F Running, 0 restarts. Bridge none-j Pending, never started.
- **Next step:** when k9tx4 starts: `MODE: resume`, "resuming from ... at step 10500", the FIT line and the first steps; count the resume in the results. A second stop goes to the lead and the owner.

## 2026-12-24T08:22Z [agent] Training none F resumed from step 10,500, on the same node but another GPU
- **Pod (verified, kubectl and its log):** `stacking-encoders-l16-train-none-f-s0-k9tx4`, created 06:47:53Z, container started 07:58:40Z (1.18 h in line), on node-1-3.sdsc.optiputer.net again, NVIDIA A100-SXM4-80GB at bus 40:00.0. The stopped pod had bus 8B:00.0 on this node.
- **Same run (verified):** init container exit 0; commit 98ea709d659101b60be6125dd2d85ff1ab17a8b8, the same ten source-file hashes and the same training flags as the first pod, `--action-mask first_frame` included; CLAIM held by this Job; `MODE: resume`; "resuming from /mnt/runs/runs/l16-none-f-s0/ckpt.pt at step 10500"; `FIT: pass`.
- **The resume repeats the old step (verified):** step 10,500 gives loss 0.19453 and grad_norm 0.222 in both pods' logs, to the digits printed.
- **Lost:** 8 steps of training, and about 1.27 h from the old pod's end to the new pod's first step.
- **Differs from the first pod:** peak reserved memory 73,888,956,416 B against 70,250,397,696 B; under the fit line of 76,610,823,782 B.
- **Pace:** 8.79 s/step at step 10,600; GPU use mostly 87 to 98% since the first step. Expected end about 2026-12-25T12:15Z (arithmetic: 11,095 steps at 8.79 s plus an 83 s write every 300 steps; speculative, no interruption).
- **Risk:** the cause of the 06:47Z fault on node-1-3 is still unknown to us, and this pod is on that node. A second stop goes to the lead and the owner.
- **The others at 08:21Z (verified):** none J (step 11,800), dinov3 J (9,600), dinov3 F (7,900) Running, 0 restarts. Bridge none-j Pending, never started.
- **Next step:** a kubectl read every 20 min; first minutes of the bridge when it starts; each training run's end. Compute: the four A100s on Nautilus (free); nothing submitted.

## 2026-12-25T04:19Z [agent] Four training runs going on; checkpoint writes have become slow, so the ends move back by hours
- **State (verified, kubectl and pod logs, 04:18Z):** all four Running, 0 restarts. none J step 19,400; none F 18,100; dinov3 J 16,100; dinov3 F 14,000.
- **Slow writes (verified):** the last six checkpoint writes took 441 to 581 s (none J), 436 to 577 s (none F), 638 to 849 s (dinov3 J), 461 to 622 s (dinov3 F), against 61 to 200 s on 2026-12-23. Step time is about unchanged (8.4, 8.5, 9.4 and 10.7 s). Cause not known; the runs wait during a write, nothing is lost.
- **GPU use, mean of the last 120 samples (about an hour):** 84.5, 81.7, 66.1 and 65.0%. The lead's line is 60% over an hour: not crossed.
- **Expected ends (arithmetic from the wall time of the last 600 steps, writes included; speculative):** none J 2026-12-25T10:40Z, none F 14:25Z, dinov3 J 23:00Z, dinov3 F 2026-12-26T07:15Z. All under the 80 h line.
- **Bridge none-j:** both pods Pending since 2026-12-23T18:17Z, never started.
- **Next step:** unchanged; a kubectl read every 20 min. Nothing submitted or changed.

## 2026-12-25T06:22Z [agent] Training none J stopped at step 20,100 on a GPU error of its node and resumed by itself from step 19,800
- **What happened (verified, pod log):** pod `stacking-encoders-l16-train-none-j-s0-kmxq5` on node-1-4.sdsc.optiputer.net ended 2026-12-25T06:11:20Z, exit 1, after 50.85 h: `RuntimeError: CUDA error: unspecified launch failure`, raised while the checkpoint of step 20,100 was copied off the GPU. That write did not finish (`ckpt.pt.tmp` 38.9 of 39.1 GB); `ckpt.pt` is step 19,800. Lost: 300 steps.
- **Fault check:** the same error and picture as none F on node-1-3 on 2026-12-24. Prometheus lists pods of three other namespaces on node-1-4 that ended with an error in the same minute (06:12Z sample), on GPUs 2 and 7 for two of them; ours was on GPU 5. GPU memory was 67.5 GB as before. No ECC count is available for the node. The cause on the nodes is not known to us; both are SDSC A100 SXM nodes.
- **Resume (verified):** pod `stacking-encoders-l16-train-none-j-s0-qmjzb`, created 06:11:30Z, container started 06:11:55Z, on node-1-4 again, bus D0:00.0 (91:00.0 before). Init container exit 0; commit 98ea709d659101b60be6125dd2d85ff1ab17a8b8; the same ten source-file hashes and training flags, `--action-mask all` included; CLAIM held by this Job; `MODE: resume`; "resuming from ... at step 19800". Step 19,800 gives loss 0.18234 and grad_norm 0.11875 in both pods' logs. Step 19,818 reached at 06:21Z, peak reserved 73,888,956,416 B, under the fit line of 76,610,823,782 B; the "FIT: pass" line itself was not in the log yet.
- **Fault rule:** this is none J's one rerun; none F has used its own (2026-12-24). A second stop of either goes to the lead and the owner. Job `status.failed` 1, backoffLimit 3.
- **Expected end:** about 2026-12-25T11:25Z (arithmetic: 1,895 steps at 8.4 s plus six writes of about 400 s; speculative, no interruption).
- **Reading the results later:** `history.jsonl` and the logs hold steps 19,800 to 20,099 twice (none F: 10,500 to 10,507); the later copy belongs to the finished model.
- **The others at 06:19Z:** none F step 18,800, dinov3 J 16,700, dinov3 F 14,500, Running, 0 restarts; GPU use over the last hour 84, 74 and 67%. Bridge none-j Pending.
- **Saved:** `results/stacking-encoders-l16-train-none-j-s0/` (`kmxq5-pod-log.log`, pod JSONs, `qmjzb-first-minutes.log`). **Next step:** each run's end; a kubectl read every 20 min. Compute: the four A100s on Nautilus (free); nothing submitted.

## 2026-12-25T09:13Z [agent] The bridge check can run on the 80 GB A100: files merged (PR #268), nothing submitted; training goes on
- **What changed (PR #268, reviewed clean at e6b7bfe896928c8032d1d8f36be26e85347ee4e0):** PLAN amendment of 2026-12-25: one card type and one number of environments for the bridge and every 16-layer evaluation; the 2.0-point rule and the four reference values are unchanged. `render_eval.py --card l40|a100`, records and logs apart by card and by number of environments, `depth_reading.py` stops on a mix. Four files `jobs/rendered/job-a100-bridge-*-s0-e41.yaml`, script commit 33df9f79ad2f3ed495bf05d223c6deef5d096b70.
- **Checked (verified):** the three test files all ok; code check ok, NRP preflight RESULT=ok and server dry run passed on the four files. Not tested: a pod on an A100 (drawing, GPU use).
- **The owner's go (typed to the lead 2026-12-25T09:08Z, passed on by the lead):** ONE Job, `stacking-encoders-l16-a100-bridge-none-j-s0-e41`, 2 pods, once this PR is merged and training none J and none F are both Complete, before the diagnosis's c-radiov4 e43. With this go the card of option E1 is the A100; no L40/L40S bridge outcome has been opened (no such pod has started). Not covered: the other three A100 bridge Jobs, any smoke or 16-layer evaluation, ending the pending L40 Job.
- **Training at 09:08Z (verified, kubectl and pod logs):** all four Running, no new stop. Step of 21,696: none J 20,800, none F 19,700, dinov3 J 17,500, dinov3 F 15,300. GPU use over the last hour 82, 83, 73 and 70%. Expected ends (speculative, no interruption): 2026-12-25T11:45Z, 14:20Z, 23:00Z, 2026-12-26T07:15Z.
- **Queue:** L40/L40S bridge `none-j` Pending since 2026-12-23T18:17Z, never started.
- **Next step:** none J's end: save its log, `=== MODEL` sha256, ledger; the same for none F; then recount GPUs and Jobs and submit the one A100 bridge Job. GPU use over its rollout phase after about an hour; under 40% goes to the lead. Compute today: the four A100s on Nautilus (free).

## 2026-12-25T11:43Z [agent] Training none J is finished: the first 16-layer model exists; the other three go on
- **End (verified, kubectl):** Job `stacking-encoders-l16-train-none-j-s0` Complete at 2026-12-25T11:36:50Z; pod `...-qmjzb` exit 0 after 5.41 h (step 19,800 to 21,696). With the first pod's 50.85 h that is 56.26 h of A100 time, under the 80 h line.
- **Model (verified, pod log):** `/mnt/runs/runs/l16-none-j-s0/model.pt`, 13,037,134,874 bytes, 3,259,109,575 parameters, sha256 e390ff6db21fa64295a7d9e0a4bbdc8ebc5188ebf7e164e9a4d22e18203cecbd. `FIT: pass`. `config.json` and `config-resume-step19800.json` have the same sha256 (97a4dd88f612). `history.jsonl` holds steps 19,800 to 20,099 twice; the later copy belongs to this model.
- **Saved:** `results/stacking-encoders-l16-train-none-j-s0/qmjzb-pod-log.log` (sha256 549e33c24513), `qmjzb-pod-final.json`, `job-final.json`. TTL deletes the finished Job at 2027-01-01T11:36Z.
- **No outcome:** no rollout of this model has been run; none may be before the 8-layer check on the A100 has been read.
- **Slower checkpoint writes, still going on (verified from the logs):** none J's last six writes took 410 to 540 s, none F's last six 444 to 667 s, dinov3 J's 678 to 851 s, dinov3 F's 461 to 662 s, against 61 to 200 s on 2026-12-23. Training waits during a write. That the shared volume itself got slower is inferred, not measured.
- **GPU use of dinov3 F fell to 58.4% over the hour to 11:21Z** (64.7% over 3 h, 66.8% over 6 h), one write of 662 s and many pauses of 30 s to 2 min; between pauses the GPU is at about 94%. The other three in that hour: dinov3 J 67.4%, none J 73.0%, none F 75.3%. The lead's decision (11:22Z): leave it running, do not change how often it saves. New report line for the two dinov3 runs: one hour under 50% or 3 h under 60%. none F keeps 60% over an hour.
- **The others at 11:43Z:** none F, dinov3 J, dinov3 F Running, 0 restarts.
- **Next step:** none F's end (expected about 14:20Z, speculative). Then the one A100 bridge Job `stacking-encoders-l16-a100-bridge-none-j-s0-e41`, after a live recount of GPUs, Jobs and A100 pods. Compute: A100s on Nautilus (free); nothing submitted in this entry.

## 2026-12-25T15:05Z [agent] Training none F is finished; the one A100 bridge Job is submitted
- **None F's end (verified, kubectl):** Job `stacking-encoders-l16-train-none-f-s0` Complete at 2026-12-25T14:48:15Z; pod `...-k9tx4` exit 0 after 30.83 h (step 10,500 to 21,696). With the first pod's 25.88 h that is 56.71 h of A100 time, under the 80 h line.
- **Model (verified, pod log):** `/mnt/runs/runs/l16-none-f-s0/model.pt`, 13,037,134,938 bytes, sha256 a3537c48d885cc216100847beefdf4ad0a4f86f544a8e5768ad5e4e2712d1ab1. `FIT: pass`. `config.json` and `config-resume-step10500.json` have the same sha256 (bfa5de3957d4). `history.jsonl` holds steps 10,500 to 10,507 twice; the later copy belongs to this model. Not rolled out.
- **Saved:** `results/stacking-encoders-l16-train-none-f-s0/k9tx4-pod-log.log` (sha256 3e517d516efc), `k9tx4-pod-final.json`, `job-final.json`. TTL deletes the finished Job at 2027-01-01T14:48Z. Its last six checkpoint writes took 440 to 785 s (same slow writes as in the 11:43Z entry).
- **Go for the bridge Job:** the owner's yes typed to the lead 2026-12-25T09:08Z ("yes sure but how'd the 16 layer go"), passed on by the lead; it covers this one Job. Both conditions are met: PR #268 merged after a clean review, none J and none F both Complete.
- **Test-set use, logged before any outcome is read:** 2026-12-25, clean LIBERO, 2,000 rollouts, evaluation seed 41, t_d as in the file (the bridge setting of RUN-eval.md); checkpoint `/mnt/proxy/runs/baseline-none-s0/model.pt` (8 layers, joint mask, training seed 0, sha256 b25e63e61d6297d523eb75f9e334f179e5faac58c06aaa81da92d4ca3fcdc732).
- **Job (verified, kubectl):** `stacking-encoders-l16-a100-bridge-none-j-s0-e41`, uid 08731f96-b451-48ea-8ec4-0ae9808c1fbe, created 2026-12-25T15:05:06Z, 4 shards, 2 at a time, one A100 80 GB each, 4 environments. File `jobs/rendered/job-a100-bridge-none-j-s0-e41.yaml` as merged in PR #268 (sha256 d9985bb7587a). Deadline 684,000 s after creation (2027-01-02T13:05Z); TTL 7 days after it ends.
- **Checks before the submit (verified):** code check ok, NRP preflight RESULT=ok, server dry run passed, no Job of that name. Before: 13 GPUs and 8 unfinished Jobs of ours, pending pods counted; after: 15 GPUs and 9 Jobs. A100 quota 2 of 4 in use before, 4 of 4 with these two pods, which equals the two ended training runs.
- **State:** both pods Pending; the scheduler finds no free A100 it may use.
- **Training at 15:05Z (verified, pod logs):** dinov3 J step 19,300, dinov3 F 17,100, Running, 0 restarts; GPU use over the last hour 66.8 and 70.5%, over 3 h 68.9 and 70.3%. Expected ends (speculative): 2026-12-25T23:00Z and 2026-12-26T06:45Z.
- **Next step:** first minutes of the first bridge pod (RUN-eval.md step 5); GPU use over the rollout phase after about an hour; under 40% goes to the lead. The other three A100 bridge Jobs need a new yes from the owner. Compute: A100s on Nautilus (free).

## 2026-12-25T16:07Z [agent] A100 bridge none-j: first shard done, its GPU use is above the line; no outcome read
- **First pod (verified, kubectl and its log):** `stacking-encoders-l16-a100-bridge-none-j-s0-e41-0-lm4lk` on node-2-2.sdsc.optiputer.net (A100-SXM4-80GB), 0.30 h in line, started 2026-12-25T15:23:14Z, exit 0 at 16:00:05Z (0.61 h). Commits 6cd1ad341621962cb086755d82dcd8321f19e4f8 and 33df9f79ad2f3ed495bf05d223c6deef5d096b70 checked out, env bundle key 9182f8131559, checkpoint sha256 b25e63e61d62 equals the pinned value, `DEPTH 8 layers in both experts, fp32 weights, action mask all`, 4 environments, `MODE: fresh`. LIBERO draws on this card.
- **GPU use over the rollout phase (15:29 to 16:00Z): 66.4%**, mean of 62 samples (`[gpu-summary]`). The line is 40%. The shard ended after half an hour of rollouts, so this is its whole rollout phase, not an hour.
- **Records (verified, structure only):** 500 of 500 rollouts, 0 errors, no double key, evaluation seed 41 in every row, records equal to the printed sha256.
- **Memory:** the cgroup peak reads the 33 GiB limit, but that is page cache; Prometheus gives 9.9 GiB resident at 15:46Z. No restart.
- **The rest:** shard 1 runs on node-1-3 since 2026-12-25T15:54:26Z; shard 2 Pending; shard 3 not made yet.
- **Saved:** `results/eval-a100/bridge/none-j/` (log, `code` log, pod JSON); ledger row.
- **Next step:** the other three shards. The other three A100 bridge Jobs wait for the owner's yes. `depth_reading.py bridge` only when all four Jobs are complete.

## 2026-12-25T17:47Z [agent] The first A100 bridge Job (none-j) is complete; GPU use 64 to 66% in every shard; no outcome read
- **Job (verified, kubectl):** `stacking-encoders-l16-a100-bridge-none-j-s0-e41` Complete at 2026-12-25T17:33:28Z, 4 of 4 shards, no failed pod; 2.45 A100 hours over the four pods, 0.58 to 0.65 h each. All four on A100-SXM4-80GB (node-2-2 and node-1-3), 4 environments.
- **GPU use over the rollout phase (`[gpu-summary]`):** shard 0 66.4%, shard 1 64.6%, shard 2 63.7%, shard 3 66.1%. The line is 40%.
- **Records (verified, structure only):** 500 of 500 in every shard, exit 0, no row with an error, no double key within a shard, evaluation seed 41, records equal to the printed sha256; same commits, env bundle key 9182f8131559, checkpoint b25e63e61d62 and `DEPTH 8 layers` line as shard 0.
- **Saved:** logs and pod JSONs in `results/eval-a100/bridge/none-j/`, the `code` logs and the Job's JSON in `none-j-code/` beside it, because `depth_reading.py` reads every `*.log` of a cell's folder. TTL deletes the Job at 2027-01-01T17:33Z. Ledger rows added.
- **Places:** 13 GPUs and 8 unfinished Jobs of ours now. c-radiov4 e43 is not submitted: with it we would be at 15 and no bridge Job would fit beside it within 16 (the lead's order: bridge first).
- **Next step:** the other three A100 bridge Jobs wait for the owner's yes; nothing is read before all four are complete.

## 2026-12-25T19:02Z [agent] The other three A100 bridge Jobs have the owner's yes; dinov3-j is submitted, two wait for places
- **Go:** typed by the owner to the lead in the planning window (2026-12-25T19:00Z) and passed on by the lead: "yeah sure", to "Do you want me to tell the experiment agent to submit the other three A100 Jobs of the 8-layer check on Nautilus (DINOv3 with the joint mask, no added encoder with the first-frame mask, and DINOv3 with the first-frame mask), each as soon as there's room?" It covers one submit each of `dinov3-j`, `none-f` and `dinov3-f` at evaluation seed 41, before the diagnosis's c-radiov4 e43. Not covered: any smoke or 16-layer evaluation, ending the pending L40 Job.
- **Test-set use, logged before any outcome is read:** 2026-12-25, clean LIBERO, 2,000 rollouts, evaluation seed 41, `--t-d` not given (the default of the 8-layer passes); checkpoint `/mnt/runs/runs/pairings-dinov3-s0/model.pt` (8 layers, DINOv3, joint mask, training seed 0, sha256 81356eb8c77e99cd5fb8bfe6264e3df57c849a5b28f0627a58e66d988d4d59fa).
- **Job (verified, kubectl):** `stacking-encoders-l16-a100-bridge-dinov3-j-s0-e41`, uid 7e8f2145-4190-446b-8615-01bb4c878225, created 2026-12-25T19:01:08Z, 4 shards, 2 at a time, one A100 80 GB each, 4 environments. File as merged in PR #268 (sha256 ffe2d3279863). Both pods Pending at 19:01Z.
- **Checks before the submit (verified):** code check ok, preflight RESULT=ok, server dry run passed, for all three files; no Job of those names. Before: 13 GPUs, 8 unfinished Jobs, pending pods counted; after: 15 GPUs, 9 Jobs. A100 quota 2 of 4 before; our evaluation pods 2 for 2 ended training runs.
- **16-layer evaluation files render (verified; nothing submitted, nothing committed):** smoke, clean at seeds 41, 42, 43 and LIBERO-Plus for `none-j` and `none-f` on `--card a100`, script commit 33df9f79ad2f3ed495bf05d223c6deef5d096b70, with the model hashes of the two finished runs (e390ff6db21f, a3537c48d885). All ten pass the code check, the preflight and the server dry run; `jobs/test_render_eval.py` says all ok. The smoke file of `none-j` is final (sha256 3ca475b29df4). The clean and LIBERO-Plus files were rendered with a made-up `--rate 100`, which only sets their time caps; they must be rendered again with the rate the smoke measures.
- **Next step:** first minutes of dinov3-j; its shards' GPU use, under 40% is a stop to the lead; then `none-f` and `dinov3-f` as places open (our evaluation pods never above the ended training runs). No bridge outcome is opened before all four are complete.


## 2026-12-25T22:50Z [agent] A100 bridge dinov3-j is complete, none-f is submitted; one L40 bridge shard ran too; no outcome read
- **dinov3-j (verified, kubectl):** `stacking-encoders-l16-a100-bridge-dinov3-j-s0-e41` Complete at 2026-12-25T22:48:15Z, 4 of 4 shards, no failed pod; 2.94 A100 hours over the four pods. All on A100-SXM4-80GB, 4 environments. GPU use over the rollout phase (`[gpu-summary]`): 72.1, 73.2, 77.4 and 73.8% (shards 0 to 3). The line is 40%.
- **Records (verified, structure only):** 500 of 500 in every shard, exit 0, no row with an error, no double key within a shard, evaluation seed 41, records equal to the printed sha256; env bundle key 9182f8131559, checkpoint 81356eb8c77e, `DEPTH 8 layers in both experts, fp32 weights, action mask all`.
- **Saved:** `results/eval-a100/bridge/dinov3-j/` (logs) and `dinov3-j-code/` (`code` logs, pod and Job JSON); ledger rows. TTL deletes the Job 7 days after it ended.
- **none-f submitted (verified, kubectl),** under the owner's yes of 2026-12-25T19:00Z: `stacking-encoders-l16-a100-bridge-none-f-s0-e41`, uid 2df4453e-a77e-4dd9-889e-7f4e8a60dd97, created 2026-12-25T22:49:03Z, 4 shards, 2 at a time, one A100 80 GB each, 4 environments. File as merged in PR #268 (sha256 13ca37b026ab). Code check ok, preflight RESULT=ok, server dry run passed, no Job of that name.
- **Test-set use, logged before any outcome is read:** 2026-12-25, clean LIBERO, 2,000 rollouts, evaluation seed 41, `--t-d` not given (the default of the 8-layer passes); checkpoint `/mnt/runs/runs/afm-none-s0/model.pt` (8 layers, no added encoder, first-frame mask, training seed 0, sha256 921a640297d3661c5577492f91d7f4b0d7bcf9fd6e326819932a7686bcb3824a).
- **Count:** before 12 GPUs and 8 unfinished Jobs, pending pods counted; after none-f 14 and 9; after the diagnosis's c-radiov4 e43, which fits beside it, 16 and 10. A100 quota 4 of 4; our evaluation pods 2 for 2 ended training runs.
- **L40 bridge none-j:** shard 0 (`stacking-encoders-l16-bridge-none-j-s0-e41-0-9nxf2`) got an L40 on rci-tide-gpu-03.sdsu.edu at 2026-12-25T22:11:53Z after two days in line and ended at 22:46:35Z, exit 0, 500 of 500, 0 errors, GPU 65.2% over the rollouts. Its log is saved in `results/eval/bridge/none-j/` and its outcome is not opened: the A100 bridge is read first (PLAN amendment 2026-12-25). Shards 1 and 2 are Pending.
- **Next step:** none-f's first minutes; `dinov3-f` when at most one of our evaluation pods is left and dinov3 J has ended, or when none is left. `depth_reading.py bridge` only when all four are complete.


## 2026-12-25T23:11Z [agent] Training dinov3 J is finished; three of the four 16-layer runs are done
- **End (verified, kubectl):** Job `stacking-encoders-l16-train-dinov3-j-s0` Complete at 2026-12-25T22:51:56Z; pod `...-l9l7t` exit 0 after 65.75 h in one piece, no restart, under the 80 h line.
- **Model (verified, pod log):** `/mnt/runs/runs/l16-dinov3-j-s0/model.pt`, 13,137,833,086 bytes, sha256 a8b5dd779b20f1bbe6c0fece5416ca6bbf26525a73aeffac36ff8fca0527ca10. "steps 0-21695 done", `MODE: fresh`, `FIT: pass`, peak reserved 70,936,166,400 B. Not rolled out.
- **GPU use over the whole pod:** 79.2%, mean of the 7890 `[gpu]` samples in its log. 72 checkpoint writes, 169.3 to 957.2 s.
- **Saved:** `results/stacking-encoders-l16-train-dinov3-j-s0/l9l7t-pod-log.log` (sha256 3b58e53a86e2), `l9l7t-pod-final.json`, `job-final.json`; ledger row filled. TTL deletes the finished Job at 2027-01-01T22:51Z.
- **Bridge:** none-f's two pods are Pending. 15 GPUs and 9 unfinished Jobs of ours; 2 evaluation pods for 3 ended runs. `dinov3-f` needs two places under both limits, so it goes in when at most one evaluation pod is left.
- **Next step:** dinov3 F, still training; none-f's first minutes; then `dinov3-f`.


## 2026-12-26T01:12Z [agent] The fourth A100 bridge Job (dinov3-f) is submitted; three of four none-f shards are done; no outcome read
- **dinov3-f submitted (verified, kubectl),** under the owner's yes of 2026-12-25T19:00Z: `stacking-encoders-l16-a100-bridge-dinov3-f-s0-e41`, uid 0407dd1e-583d-4d04-966c-d3b4aedcd2bc, created 2026-12-26T01:11:58Z, 4 shards, 2 at a time, one A100 80 GB each, 4 environments. File as merged in PR #268 (sha256 73507c73f002). Code check ok, preflight RESULT=ok, server dry run passed, no Job of that name.
- **Test-set use, logged before any outcome is read:** 2026-12-26 (UTC), clean LIBERO, 2,000 rollouts, evaluation seed 41, `--t-d` not given (the default of the 8-layer passes); checkpoint `/mnt/runs/runs/afm-dinov3-s0/model.pt` (8 layers, DINOv3, first-frame mask, training seed 0, sha256 dc682eb3b36fdb0c6e73da05c6a3975d06af7006c7ed067596ac7af60c3f0474).
- **Count:** 13 GPUs and 9 unfinished Jobs before, pending pods counted; 15 and 10 after. A100 quota 4 of 4; our evaluation pods 3 for 3 ended training runs.
- **none-f, shards 0 to 2 (verified, pod logs; structure only):** exit 0, 500 of 500 each, no row with an error, no double key, evaluation seed 41, records equal to the printed sha256; checkpoint 921a640297d3, env bundle key 9182f8131559, `action mask first_frame`, A100-SXM4-80GB. GPU use over the rollout phase 69.0, 74.8 and 72.3%; 0.60 to 0.61 h each. Shard 3 is Pending.
- **Saved:** `results/eval-a100/bridge/none-f/` and `none-f-code/`; ledger rows, with c-radiov4 e42 shard 3 of the diagnosis (t_d = 10, exit 0, 500 of 500, records checks clean, GPU 90.8%).
- **Training dinov3 F:** Running, 0 restarts, step 20,100 written, GPU 70.8% over the last hour.
- **Next step:** none-f's shard 3 and dinov3-f; when all four Jobs are complete, tell the lead and run `depth_reading.py bridge`; the lead recounts before the outcome is named.

## 2026-12-26T20:09Z [agent] All four 16-layer runs and all four A100 bridge Jobs are complete; the bridge reading was run and is with the lead for the recount
- **Gap:** nothing was watched or saved between 01:12Z and 20:07Z: the experiment session had stopped. No pod failed in that time and every log was still there.
- **Training dinov3 F (verified, kubectl and pod log):** Job `stacking-encoders-l16-train-dinov3-f-s0` Complete at 2026-12-26T06:35:17Z; pod `...-mrtw9` exit 0 after 70.68 h in one piece, no restart. `FIT: pass`, `MODE: fresh`, "steps 0-21695 done". `/mnt/runs/runs/l16-dinov3-f-s0/model.pt`, 13,137,833,150 bytes, sha256 1e502b2fbe3247976bace90b569f3f19e10a28d320fa368e5bf97016ce4b3cbd. GPU 72.8% over the whole pod (8481 samples); 72 checkpoint writes, 74.3 to 661.8 s. Not rolled out. TTL deletes the Job at 2027-01-02T06:35Z.
- **Bridge Jobs (verified, kubectl):** none-f Complete 2026-12-26T01:50:20Z, dinov3-f 12:06:00Z, 4 of 4 shards each, no failed pod.
- **Records (verified, structure only, the five shards not logged before):** exit 0, 500 of 500, no row with an error, no double key, evaluation seed 41, records equal to the printed sha256, 8 layers and the first-frame mask in every row, env bundle key 9182f8131559, checkpoints 921a640297d3 and dc682eb3b36f, both commits checked out. GPU use over the rollout phase: none-f shard 3 63.5%; dinov3-f 76.7, 75.4, 80.5 and 71.2%. dinov3-f's shards 0 to 2 ran on an A100 80GB PCIe, the other thirteen bridge shards on A100-SXM4-80GB; both count as one card type (RUN-eval.md, reading E-a).
- **Reading run:** `analysis/depth_reading.py bridge` on the four folders of `results/eval-a100/bridge/` (main at 0f87d6166297; `analysis/test_depth_reading.py` all ok before it), report in `results/eval-a100/bridge/bridge-report.json`. **The outcome is not named here until the lead has recounted.**
- **L40 bridge none-j:** shard 1 ended too (17:15:21Z, 500 of 500, records checks clean, GPU 64.8%); outcome not opened. Shards 2 and 3 are Pending.
- **Saved:** `results/eval-a100/bridge/none-f/`, `dinov3-f/` and their `-code/` folders, `results/stacking-encoders-l16-train-dinov3-f-s0/`, `results/eval/bridge/none-j/`; ledger rows. The structure check script is now `~/.cache/vis-lab/tools/chk_eval_log.py` on the Mac (the earlier one was in a scratch folder that was cleared); it prints no outcome.
- **Next step:** the lead's recount, then the outcome. No smoke and no 16-layer evaluation Job without the owner's own yes.

## 2026-12-26T20:10Z [agent] Bridge outcome: matches. The A100 scores of the four 8-layer checkpoints are within 0.35 points of the L4 ones
- **Reading (verified, `analysis/depth_reading.py bridge`, run 20:09Z on the 16 saved pod logs):** clean LIBERO, evaluation seed 41, 2,000 rollouts each, none missing, against pass 41 on the L4; the edge is 2.0 points.
  - none-j 92.65 (1853) against 92.55: +0.10
  - dinov3-j 85.60 (1712) against 85.70: -0.10
  - none-f 91.40 (1828) against 91.70: -0.30
  - dinov3-f 92.45 (1849) against 92.80: -0.35
- **Recount by the lead (its own script, same logs; passed on 2026-12-26):** the same four counts; the same 2,000 episodes in each cell, no duplicates, no errors, the right checkpoint sha256, mask, 8 layers, evaluation seed 41, 4 environments.
- **Cards:** three dinov3-f shards (0 to 2) ran on an A100 80GB PCIe, the other thirteen on A100-SXM4-80GB. They count as one card type (RUN-eval.md, reading E-a, confirmed by the lead).
- **What it covers:** clean LIBERO at 8 layers on one training seed per cell; not LIBERO-Plus and not 16 layers (PLAN, "Limits").
- **What it allows:** the A100 with 4 environments is the card for the 16-layer evaluations. The smokes (`none-j`, `dinov3-j`) come next; the lead is asking the owner. Not approved, nothing submitted.
- **Not opened:** the L40 bridge shards and the clean t_d = 10 passes of the diagnosis, which wait until none e42 and e43 are complete.

## 2026-12-26T20:36Z [agent] The two 16-layer smokes are submitted (none-j and dinov3-j, timing only)
- **Go:** typed by the owner to the lead (2026-12-26) and passed on by the lead: "okay on testing the 16-layer models", in answer to the lead's question about exactly these two Jobs. No clean or LIBERO-Plus scoring Job is covered.
- **Jobs (verified, kubectl):** one A100 80 GB, 4 environments, 1 pod each; 40 clean and 28 LIBERO-Plus episodes, `--timing-only`, so no outcome is computed.
  - `stacking-encoders-l16-a100-smoke-none-j-s0`: uid f618b945-4482-4350-b6b2-bde47f2f6fbe, created 2026-12-26T20:36:21Z, file sha256 3ca475b29df4, checkpoint `/mnt/runs/runs/l16-none-j-s0/model.pt` (e390ff6db21f)
  - `stacking-encoders-l16-a100-smoke-dinov3-j-s0`: uid f8ee4528-8ed2-447d-963e-0d4bc0825702, created 2026-12-26T20:36:23Z, file sha256 0dc1abf6dba2, checkpoint `/mnt/runs/runs/l16-dinov3-j-s0/model.pt` (a8b5dd779b20)
- **Checks before the submit (verified):** script commit 33df9f79ad2f; code check ok, preflight RESULT=ok, server dry run passed, no Job of those names. Before: 5 GPUs and 3 unfinished Jobs of ours, pending pods counted; after: 7 and 5. A100 quota 2 of 4. All four training runs have ended.
- **State:** both pods Pending. Files kept in `results/eval-a100/smoke/rendered/`.
- **Next step:** GPU use over the rollout phases (under 40% is a stop to the lead), peak GPU and host memory, episodes per hour; then the clean and LIBERO-Plus files with the measured rates, checked, not submitted.

## 2026-12-26T22:46Z [agent] Smoke dinov3-j done: 4 environments fit, GPU use above 40% in both phases; smoke none-j has started
- **dinov3-j (verified, pod log):** pod `...-st5jd` on node-1-3 (A100-SXM4-80GB), created 2026-12-26T20:36:23Z, started 20:43:39Z, exit 0 at 21:08:53Z (0.42 h). Both commits checked out, env bundle key 9182f8131559, model sha equal to the pin, 16 layers, 40 and 28 records, no error. Timing only: the records hold no outcome.
- **GPU use over the rollout phases:** clean 71.3% (21 samples), LIBERO-Plus 61.1% (19 samples).
- **Memory:** GPU peak 26376 MiB (30 s samples); host `anon max` 26,559,012,864 bytes (5 s samples) under a limit of 43Gi; `memory.peak` 46,169,374,720 bytes, the limit itself, page cache included.
- **Rate, wall time of the pass, model load included:** clean 232.6 episodes per hour (40 in 619 s), LIBERO-Plus 177.2 (28 in 569 s); weighted by cell size 255.3 (`lp_timing_rate.py`), so the lower, 177, is the LIBERO-Plus rate for the caps.
- **none-j:** pod `...-25djn` started on node-1-4 (A100-SXM4-80GB) at about 22:45Z after about 2.1 h Pending; both commits checked out, env bundle key right, its model sha check still running at this entry.
- **Saved:** `results/eval-a100/smoke/dinov3-j/` and `dinov3-j-code/`; ledger row. The Job's TTL deletes it at about 2027-01-02T21:08Z.
- **Next step:** the same reading for none-j, then the clean and LIBERO-Plus files, checked, not submitted.

## 2026-12-26T23:12Z [agent] Both smokes are read: GPU use above 40%, 4 environments fit; the 16 scoring files are rendered and checked, none submitted
- **none-j (verified, pod log):** pod `...-25djn` on node-1-4 (A100-SXM4-80GB), created 2026-12-26T20:36:21Z, started 22:45:05Z, exit 0 at 23:09:10Z (0.40 h). Commits, env bundle key, model sha and 16 layers right, 40 and 28 records, no error, timing only.
- **Both smokes side by side (verified):**
  - GPU use over the rollout phases: none-j clean 71.3%, LIBERO-Plus 69.2%; dinov3-j 71.3%, 61.1%
  - GPU memory peak: none-j 24857 MiB, dinov3-j 26376 MiB
  - host `anon max`: 26,209,824,768 and 26,559,012,864 bytes, limit 43Gi
  - clean, episodes per hour of the pass: 256.2 (40 in 562 s) and 232.6 (40 in 619 s)
  - LIBERO-Plus: raw 203.6 and 177.2, weighted by cell size 276.6 and 255.3 (`lp_timing_rate.py`)
- **Rates in the files:** clean 256 (none) and 232 (dinov3); LIBERO-Plus 203 and 177, the lower of raw and weighted. The first-frame cells use their configuration's joint-mask rate (reading E-b).
- **Pod-hours, upper bound (arithmetic from the timing-only rates, every episode at its step limit):** clean pass 7.8 (none) and 8.6 (dinov3); LIBERO-Plus, three seeds, weighted 108.8 and 117.9, raw 147.8 and 169.8.
- **Pod-hours, expected (speculative):** on the L4 the finished 8-layer Jobs took 0.32 to 0.48 of the clean bound and 0.70 to 0.80 of the weighted LIBERO-Plus bound (ledger run hours of the pairings and afm Jobs). The same shares give about 3 to 4 per clean pass and 80 to 90 per LIBERO-Plus Job.
- **Rendered, not submitted:** 12 clean files (4 shards, parallel 2) and 4 LIBERO-Plus files (16 shards, parallel 4), `--card a100`, script commit 33df9f79ad2f, in `results/eval-a100/clean/rendered/` and `lp/rendered/`. `test_render_eval.py` all ok; for each file the code check exits 0, preflight RESULT=ok, server dry run passed; no Job of those names exists. sha256: `job-a100-clean-dinov3-f-s0-e41.yaml` 45eb06c821e0, `job-a100-clean-dinov3-f-s0-e42.yaml` f0326268ac5f, `job-a100-clean-dinov3-f-s0-e43.yaml` 8e55eaa9020b, `job-a100-clean-dinov3-j-s0-e41.yaml` d06440bd7b1a, `job-a100-clean-dinov3-j-s0-e42.yaml` 6ea980778e16, `job-a100-clean-dinov3-j-s0-e43.yaml` fd2f9839b62b, `job-a100-clean-none-f-s0-e41.yaml` 988cbeef169b, `job-a100-clean-none-f-s0-e42.yaml` a3a8bbad5738, `job-a100-clean-none-f-s0-e43.yaml` e35808e59da4, `job-a100-clean-none-j-s0-e41.yaml` bcca0509814b, `job-a100-clean-none-j-s0-e42.yaml` f3ba6c6fdffe, `job-a100-clean-none-j-s0-e43.yaml` ab203ea0cd55, `job-a100-lp-dinov3-f-s0.yaml` 3571fb9a33e7, `job-a100-lp-dinov3-j-s0.yaml` 877f5f5e447c, `job-a100-lp-none-f-s0.yaml` b4546f7083ac, `job-a100-lp-none-j-s0.yaml` db36e2bd1959.
- **What fits at once:** the A100 quota (4, 0 in use) binds: two clean Jobs, or one LIBERO-Plus Job. With our 4 pending pods that is 8 of 16 GPUs; all 16 Jobs together would be 18 of 20.
- **Saved:** `results/eval-a100/smoke/none-j/` and `none-j-code/`; ledger row. TTL deletes the Job at about 2027-01-02T23:09Z.
- **Next step:** the owner's yes for the scoring Jobs, which the lead asks for. Clean first; LIBERO-Plus outcomes are read only after all 12 clean passes.

## 2026-12-27T00:22Z [agent] The owner's OK for all 16 scoring Jobs; the first two clean Jobs are submitted
- **Go:** typed by the owner to the lead and passed on by the lead (2026-12-26 PST): "Yeah, I approve both", for the 12 clean Jobs `stacking-encoders-l16-a100-clean-<cell>-s0-e<41|42|43>` and the 4 LIBERO-Plus Jobs `stacking-encoders-l16-a100-lp-<cell>-s0`. One OK per Job: a failed or expired Job is not resubmitted without asking the lead first; the templates' own pod retries are fine.
- **Order (lead):** clean first, two Jobs at once, the next when one ends; LIBERO-Plus one at a time, none-j, dinov3-j, none-f, dinov3-f, the first when the clean Jobs no longer need all 4 A100 places. No further LIBERO-Plus Job starts between "12 clean complete" and the lead's word on the clean reading.
- **Reading:** no clean outcome before all 12 are complete, then `depth_reading.py clean`, its output to the lead unnamed for the recount. No LIBERO-Plus outcome before that reading.
- **Test-set use, logged before any outcome is read:** clean LIBERO, 2,000 rollouts each, no `--t-d`, training seed 0, 16 layers:
  - `...-clean-none-j-s0-e41`: evaluation seed 41, checkpoint e390ff6db21f, file sha256 bcca0509814b, uid b82305ff-5b87-4641-91c0-6d6fa043c5b7, created 2026-12-27T00:21:45Z
  - `...-clean-dinov3-j-s0-e41`: evaluation seed 41, checkpoint a8b5dd779b20, file sha256 d06440bd7b1a, uid 9c404a32-b746-4010-9582-88c7acbbbbc4, created 2026-12-27T00:21:47Z
- **Checks before each submit (verified):** the file equals the sha256 logged at 23:12Z, code check ok, preflight RESULT=ok, server dry run passed, no Job of that name. Count after: 8 GPUs and 4 unfinished Jobs, A100 quota 4 of 4.
- **Watching:** `~/.cache/vis-lab/tools/wait_jobs.py` on the Mac, one blocking `kubectl wait` per Job and a pod read every 20 minutes.
- **Next step:** first-minutes check when the pods start; then the next clean Job as each one ends (none-f e41, dinov3-f e41, then seeds 42 and 43 in the same cell order).

## 2026-12-27T05:20Z [agent] Clean dinov3-j e41 is complete; none-j e41 failed at its last shard: the GitHub repository is private, so pods cannot fetch their code. No outcome opened
- **Complete (verified, kubectl):** dinov3-j e41 at 2026-12-27T04:25:40Z, 4 of 4 shards.
- **Shards ended (verified, structure only):** none-j-s0-e41-0 (PCIe, 0.77 h, GPU 76.4%); none-j-s0-e41-1 (SXM4, 0.77 h, GPU 81.7%); none-j-s0-e41-3 (PCIe, 0.67 h, GPU 84.4%); dinov3-j-s0-e41-0 (SXM4, 0.89 h, GPU 85.2%); dinov3-j-s0-e41-1 (SXM4, 0.89 h, GPU 78%); dinov3-j-s0-e41-2 (SXM4, 0.88 h, GPU 78.2%); dinov3-j-s0-e41-3 (SXM4, 0.90 h, GPU 79.7%). Each: exit 0, 500 of 500, records equal to the printed sha256, right checkpoint sha, 16 layers, mask and evaluation seed in every row, no double key, no row with an error, env bundle key 9182f8131559.
- **Failed:** `stacking-encoders-l16-a100-clean-none-j-s0-e41` at 05:17:13Z, `FailedIndexes` 2. Its three pods (2mcl5, 9r2j8, fb96x, all on nautilus-it-gpu07, 05:11 to 05:17Z) ended in the `code` init container, five checkout attempts each: "could not read Username for 'https://github.com'". No rollout ran; shards 0, 1 and 3 are done and saved.
- **Cause (verified 05:17Z):** the repository michaelnkr808/research26-27 is PRIVATE; without a login its page answers 404 and `git ls-remote` asks for a user name. Pods fetch without a login. The last good checkout was the pod started at 03:37Z on the same node; the repository's `updatedAt` is 04:30:39Z, so it was probably changed then (speculative). Who changed it and why is not known here; not touched.
- **Reach:** every Job of ours that starts a pod now fails the same way: the other 10 clean Jobs, the 4 LIBERO-Plus Jobs, the none e42 resubmit of the diagnosis, and the L40 bridge none-j's shards 2 and 3, which are still Pending.
- **Not submitted:** none-f e41 and everything after it. No Job of ours holds an A100.
- **Saved:** `results/eval-a100/clean/<cell>/`, `<cell>-code/` and `none-j-failed/`; ledger rows for the seven finished shards.
- **Next step:** the owner decides how pods get the code (repository public again, or the pinned files on our Nautilus volume). none-j e41 is not resubmitted without asking the lead first.

## 2026-12-27T05:48Z [agent] The repository is public again; none-j e41 is resubmitted and none-f e41 submitted, on the owner's words in this window
- **Go (typed by the owner in the experiment window, 2026-12-26 PST):** "Yes, the repo is public again. Delete and resubmit once each the two dead Jobs in aria-world, stacking-encoders-l16-a100-clean-none-j-s0-e41 and stacking-encoders-fcd-clean-none-s0-td10-e42 (that one with four places). Then submit the remaining ten 16-layer LIBERO Jobs, two at a time, and the four LIBERO-Plus Jobs, one at a time, in the order vis-planning gave."
- **Code route (verified 05:41Z):** an anonymous `git fetch` of commits 6cd1ad341621, 33df9f79ad2f and 8198afd96432 works. No file was changed.
- **none-j e41:** the failed Job (uid b82305ff-5b87-4641-91c0-6d6fa043c5b7) deleted, its pods gone, logs of shards 0, 1, 3 saved before; resubmitted once from the same file (sha256 bcca0509814b): uid db315fd3-1ba1-4e76-ac85-2eab6e032cf1, created 2026-12-27T05:46:34Z. Shards 0, 1 and 3 find their records complete and end without a rollout; only shard 2 runs. This was its one resubmit.
- **Submitted, test-set use logged before any outcome is read:** `stacking-encoders-l16-a100-clean-none-f-s0-e41`, clean LIBERO, 2,000 rollouts, evaluation seed 41, no `--t-d`, checkpoint a3537c48d885, file sha256 988cbeef169b, uid 5227b475-22d1-4acb-bddb-0101172a808d, created 2026-12-27T05:46:37Z. Checks as at 00:22Z passed for both.
- **Count:** 10 GPUs, 4 unfinished Jobs, A100 4 of 4.
- **Next step:** the next clean Job as each one ends (dinov3-f e41, then seeds 42 and 43).

## 2026-12-27T06:39Z [agent] 16-layer scoring: 2 of 12 clean Jobs complete; next submitted; no outcome opened
- **Shards ended (verified, structure only):** none-j-s0-e41-2 (SXM4, 0.77 h, GPU 80.3%); none-f-s0-e41-1 (SXM4, 0.81 h, GPU 76.8%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Resubmitted shards that had their records already:** none-j-s0-e41-0, none-j-s0-e41-1, none-j-s0-e41-3; nothing run, logs in the `-code` folder.
- **Clean Jobs complete:** dinov3-j-s0-e41, none-j-s0-e41.
- **Submitted, test-set use logged before any outcome is read:** `stacking-encoders-l16-a100-clean-dinov3-f-s0-e41`, clean LIBERO, 2,000 rollouts, evaluation seed 41, no `--t-d`, checkpoint 1e502b2fbe32, file sha256 45eb06c821e0, uid 5966be58-8f85-484c-b075-c605c1375962, created 2026-12-27T06:39:35Z. Code check, preflight and server dry run passed. Go: the owner's words of 05:48Z.
- **Count:** 10 GPUs, 4 unfinished Jobs, A100 4 of 4.

## 2026-12-27T09:56Z [agent] 16-layer scoring: 4 of 12 clean Jobs complete; next submitted; no outcome opened
- **Shards ended (verified, structure only):** none-f-s0-e41-0 (SXM4, 0.78 h, GPU 80.4%); none-f-s0-e41-2 (SXM4, 0.78 h, GPU 75.4%); none-f-s0-e41-3 (SXM4, 0.81 h, GPU 76.5%); dinov3-f-s0-e41-0 (SXM4, 0.87 h, GPU 80.2%); dinov3-f-s0-e41-2 (SXM4, 0.79 h, GPU 80.5%); dinov3-f-s0-e41-3 (SXM4, 0.79 h, GPU 78.3%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-j-s0-e41, none-f-s0-e41, none-j-s0-e41.
- **Submitted, test-set use logged before any outcome is read:** `stacking-encoders-l16-a100-clean-none-j-s0-e42`, clean LIBERO, 2,000 rollouts, evaluation seed 42, no `--t-d`, checkpoint e390ff6db21f, file sha256 f3ba6c6fdffe, uid 9486d733-2791-40c6-adf0-6e3b42bab522, created 2026-12-27T09:55:30Z. Code check, preflight and server dry run passed. Go: the owner's words of 05:48Z.
- **Count:** 8 GPUs, 3 unfinished Jobs, A100 2 of 4.

## 2026-12-27T09:56Z [agent] 16-layer scoring: 4 of 12 clean Jobs complete; next submitted; no outcome opened
- **Shards ended (verified, structure only):** dinov3-f-s0-e41-1 (SXM4, 0.83 h, GPU 76.5%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-j-s0-e41, none-f-s0-e41, none-j-s0-e41.
- **Submitted, test-set use logged before any outcome is read:** `stacking-encoders-l16-a100-clean-dinov3-j-s0-e42`, clean LIBERO, 2,000 rollouts, evaluation seed 42, no `--t-d`, checkpoint a8b5dd779b20, file sha256 6ea980778e16, uid 9c8b3451-4a27-4bf4-b0cd-709de84a5458, created 2026-12-27T09:56:26Z. Code check, preflight and server dry run passed. Go: the owner's words of 05:48Z.
- **Count:** 10 GPUs, 4 unfinished Jobs, A100 4 of 4.

## 2026-12-27T13:12Z [agent] 16-layer scoring: 5 of 12 clean Jobs complete; next submitted; no outcome opened
- **Shards ended (verified, structure only):** none-j-s0-e42-0 (SXM4, 0.76 h, GPU 78.5%); none-j-s0-e42-1 (SXM4, 0.79 h, GPU 78.1%); none-j-s0-e42-2 (SXM4, 0.75 h, GPU 81%); dinov3-j-s0-e42-0 (SXM4, 0.92 h, GPU 83%); dinov3-j-s0-e42-1 (SXM4, 0.93 h, GPU 80.6%); dinov3-j-s0-e42-2 (SXM4, 0.91 h, GPU 85.7%); dinov3-j-s0-e42-3 (SXM4, 0.90 h, GPU 83.7%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-j-s0-e41, dinov3-j-s0-e42, none-f-s0-e41, none-j-s0-e41.
- **Submitted, test-set use logged before any outcome is read:** `stacking-encoders-l16-a100-clean-none-f-s0-e42`, clean LIBERO, 2,000 rollouts, evaluation seed 42, no `--t-d`, checkpoint a3537c48d885, file sha256 a3a8bbad5738, uid 5a389d98-3a42-4889-a236-f0ab623fbf03, created 2026-12-27T13:12:02Z. Code check, preflight and server dry run passed. Go: the owner's words of 05:48Z.
- **Count:** 7 GPUs, 4 unfinished Jobs, A100 3 of 4.

## 2026-12-27T13:12Z [agent] L40 bridge none-j: 3 of 4 shards done, outcome not opened
- **Shard 3 (verified, structure only):** L40, exit 0, 500 of 500, records equal to the printed sha256, checkpoint b25e63e61d62, 8 layers, joint mask, evaluation seed 41, no error row, GPU 68.0% over the rollout phase. Saved in `results/eval/bridge/none-j/`.
- **Open:** shard 2 is Pending; the Job's deadline is 2026-12-31T16:17Z.

## 2026-12-27T13:23Z [agent] 16-layer scoring: 6 of 12 clean Jobs complete; next submitted; no outcome opened
- **Shards ended (verified, structure only):** none-j-s0-e42-3 (SXM4, 0.79 h, GPU 83.4%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-j-s0-e41, dinov3-j-s0-e42, none-f-s0-e41, none-j-s0-e41, none-j-s0-e42.
- **Submitted, test-set use logged before any outcome is read:** `stacking-encoders-l16-a100-clean-dinov3-f-s0-e42`, clean LIBERO, 2,000 rollouts, evaluation seed 42, no `--t-d`, checkpoint 1e502b2fbe32, file sha256 f0326268ac5f, uid 80d4401a-32af-4d05-9972-186fa7348b48, created 2026-12-27T13:23:03Z. Code check, preflight and server dry run passed. Go: the owner's words of 05:48Z.
- **Count:** 8 GPUs, 4 unfinished Jobs, A100 4 of 4.

## 2026-12-27T23:56Z [agent] 16-layer scoring: 7 of 12 clean Jobs complete; next submitted; no outcome opened
- **Shards ended (verified, structure only):** none-f-s0-e42-0 (SXM4, 0.84 h, GPU 82.8%); none-f-s0-e42-1 (PCIe, 0.72 h, GPU 80.6%); dinov3-f-s0-e42-0 (PCIe, 0.80 h, GPU 84.1%); dinov3-f-s0-e42-1 (SXM4, 0.87 h, GPU 86.2%); dinov3-f-s0-e42-2 (PCIe, 0.80 h, GPU 84.3%); dinov3-f-s0-e42-3 (PCIe, 0.78 h, GPU 88.8%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-f-s0-e42, dinov3-j-s0-e41, dinov3-j-s0-e42, none-f-s0-e41, none-j-s0-e41, none-j-s0-e42.
- **Submitted, test-set use logged before any outcome is read:** `stacking-encoders-l16-a100-clean-none-j-s0-e43`, clean LIBERO, 2,000 rollouts, evaluation seed 43, no `--t-d`, checkpoint e390ff6db21f, file sha256 ab203ea0cd55, uid f26788dc-88c8-48b4-b339-7940505ddf99, created 2026-12-27T23:56:36Z. Code check, preflight and server dry run passed. Go: the owner's words of 05:48Z.
- **Count:** 7 GPUs, 4 unfinished Jobs, A100 4 of 4.

## 2026-12-28T02:50Z [agent] Why the A100 pods wait: no usable free card, and little CPU left when one frees; read-only, nothing changed
- **Asked by the lead.** Pending: none-f e42 shards 2 and 3 (since 2026-12-27T14:13Z and 14:37Z), none-j e43 shards 0 and 1 (since 23:56Z).
- **Now (verified, public Prometheus and the pods' scheduling conditions):** the 8 A100s that look free are on reserved nodes (rci-nrp-gpu-07, csu-tide, 4; pas.macc, nrp-llm, 4). Our rules match 8 open us-west nodes with 52 cards, all requested. Scheduler: 8 Insufficient nvidia.com/a100, 8 Insufficient cpu, 4 Insufficient memory.
- **Since 14:13Z (verified):** 115 pods of other namespaces started on those 8 nodes, 97 with a request under 4 CPU. In 751 minute samples a card was free in 63; free with room for 4 CPU and 36Gi in 1, for 4 CPU and 26Gi in 1, for 3 CPU and 30Gi in 1, for 2 CPU and 30Gi in 5. The sampling misses gaps under a minute.
- **Our use (verified, clean shards):** CPU about 2.2 on average, 3.2 at the 5-minute peak, no throttling; memory rss at most 22.9 GiB.
- **Not proposed:** 2 CPU (limit 2.4 would throttle the peaks; effect unmeasured) and the us-central nodes (42 more 80 GB cards, also full; `_standards/08` keeps compute in the storage's region). The files stay as they are.

## 2026-12-28T02:51Z [agent] The pod's CPU limit is a scoring setting: do not change it within the comparison; the 2-CPU trial is dropped
- **Decision (lead):** no 2-CPU trial for none-j e43; every scoring file stays at 4 CPU (limit 4.8). A setting that differs in one cell or one seed is not worth a thin queueing gain. Nothing was deleted or resubmitted.
- **Threads (verified, read in `src/rollout.py` at 6cd1ad341621):** `--torch-threads` defaults to `pod_cpus()` (lines 443 and 840), the cgroup quota rounded down, and `eval_clean_pod.sh` does not set the flag. Limit 4.8 gives 4 threads in the main process; limit 2.4 would give 2.
- **Batching (verified, same file, line 722):** an inference batch runs when every busy simulator waits, or once the oldest request has waited `gather_s` (default 0.05 s). Slower simulators can change how requests are grouped; the grouping depends on wall time at 4 CPU too.
- **Not affected (verified by reading):** number of environments, 1 thread per simulator process, seeds and starting noise per call, step limits, job order.
- **Effect on outcomes (speculative, not tested):** last digits of an action may change, so single episodes may flip.
- **If the request must change later:** pin `--torch-threads` in the pod script and change every cell and seed of the comparison together.

## 2026-12-28T10:13Z [agent] 16-layer scoring: 8 of 12 clean Jobs complete; next submitted; no outcome opened
- **Shards ended (verified, structure only):** none-f-s0-e42-2 (PCIe, 0.70 h, GPU 79.4%); none-f-s0-e42-3 (SXM4, 0.83 h, GPU 75.1%); none-j-s0-e43-0 (PCIe, 0.67 h, GPU 84.8%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-f-s0-e42, dinov3-j-s0-e41, dinov3-j-s0-e42, none-f-s0-e41, none-f-s0-e42, none-j-s0-e41, none-j-s0-e42.
- **Submitted, test-set use logged before any outcome is read:** `stacking-encoders-l16-a100-clean-dinov3-j-s0-e43`, clean LIBERO, 2,000 rollouts, evaluation seed 43, no `--t-d`, checkpoint a8b5dd779b20, file sha256 fd2f9839b62b, uid 40ac846a-a287-4ff2-ac20-c85e71e7022e, created 2026-12-28T10:13:58Z. Code check, preflight and server dry run passed. Go: the owner's words of 05:48Z.
- **Count:** 6 GPUs, 4 unfinished Jobs, A100 4 of 4.

## 2026-12-28T12:12Z [agent] 16-layer scoring: 8 of 12 clean Jobs complete; no outcome opened
- **Shards ended (verified, structure only):** none-j-s0-e43-2 (SXM4, 0.76 h, GPU 79.5%); dinov3-j-s0-e43-0 (SXM4, 1.02 h, GPU 72.5%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-f-s0-e42, dinov3-j-s0-e41, dinov3-j-s0-e42, none-f-s0-e41, none-f-s0-e42, none-j-s0-e41, none-j-s0-e42.
- **Count:** 5 GPUs, 3 unfinished Jobs, A100 4 of 4.

## 2026-12-28T12:15Z [agent] The clean 8-layer reference is the three-pass one; its edges, written before any 16-layer clean outcome is opened
- **Which values (PLAN line 75):** the joint-mask passes 42 and 43 of both 8-layer checkpoints exist (diagnosis, t_d 10, recounted by the lead today), so the clean reading uses the three-pass means: pass 41 from stage 2, passes 42 and 43 from the diagnosis. The pass-41-only fallback is not used.
- **The two checkpoints (verified, `depth_reading.py`'s own `tally` on the pod logs, 2,000 of 2,000 each):** none 1802 and 1882 (90.100, 94.100), dinov3 1317 and 1605 (65.850, 80.250); equal to the lead's recount.
- **8 layers, clean (verified, same script; passes 41 / 42 / 43):** Gc_8 14.983 (6.850 / 24.250 / 13.850), Fc_8 -0.133 (-1.100 / 2.850 / -2.150), Hc_8 15.117 (7.950 / 21.400 / 16.000), Uc_8 1.867 (0.850 / -0.750 / 5.500).
- **Edges:** Hc_8 / 2 = 7.558, Gc_8 / 2 = 7.492, VAE-only edge Uc_8 - 2 = -0.133. One training seed.
- **Script:** no change needed. `depth_reading.py clean` takes the passes with `--clean8 none-j=DIR --clean8 dinov3-j=DIR`; the folders are `results/clean8/none-j/` and `results/clean8/dinov3-j/` (8 pod logs each, copies). `test_depth_reading.py`: all ok.
- **State:** 8 of 12 clean 16-layer Jobs complete; no 16-layer clean outcome opened, no `clean-report.json` exists.

## 2026-12-28T13:23Z [agent] 16-layer scoring: 9 of 12 clean Jobs complete; next submitted; no outcome opened
- **Shards ended (verified, structure only):** none-j-s0-e43-1 (SXM4, 0.76 h, GPU 78.1%); none-j-s0-e43-3 (PCIe, 0.67 h, GPU 83.5%); dinov3-j-s0-e43-1 (PCIe, 0.76 h, GPU 87.4%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-f-s0-e42, dinov3-j-s0-e41, dinov3-j-s0-e42, none-f-s0-e41, none-f-s0-e42, none-j-s0-e41, none-j-s0-e42, none-j-s0-e43.
- **Submitted, test-set use logged before any outcome is read:** `stacking-encoders-l16-a100-clean-none-f-s0-e43`, clean LIBERO, 2,000 rollouts, evaluation seed 43, no `--t-d`, checkpoint a3537c48d885, file sha256 e35808e59da4, uid dbe11b16-4357-4f11-b1b2-830ce5f43768, created 2026-12-28T13:23:02Z. Code check, preflight and server dry run passed. Go: the owner's words of 05:48Z.
- **Count:** 5 GPUs, 3 unfinished Jobs, A100 4 of 4.

## 2026-12-28T19:06Z [agent] 16-layer scoring: 10 of 12 clean Jobs complete; next submitted; no outcome opened
- **Shards ended (verified, structure only):** none-f-s0-e43-0 (PCIe, 0.71 h, GPU 82.6%); none-f-s0-e43-1 (SXM4, 0.79 h, GPU 80%); none-f-s0-e43-2 (PCIe, 0.71 h, GPU 85.7%); none-f-s0-e43-3 (SXM4, 0.83 h, GPU 78.7%); dinov3-j-s0-e43-3 (PCIe, 0.78 h, GPU 86.3%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-f-s0-e42, dinov3-j-s0-e41, dinov3-j-s0-e42, none-f-s0-e41, none-f-s0-e42, none-f-s0-e43, none-j-s0-e41, none-j-s0-e42, none-j-s0-e43.
- **Submitted, test-set use logged before any outcome is read:** `stacking-encoders-l16-a100-clean-dinov3-f-s0-e43`, clean LIBERO, 2,000 rollouts, evaluation seed 43, no `--t-d`, checkpoint 1e502b2fbe32, file sha256 8e55eaa9020b, uid 499df831-543f-4050-a110-94347cce49b8, created 2026-12-28T19:06:11Z. Code check, preflight and server dry run passed. Go: the owner's words of 05:48Z.
- **Count:** 4 GPUs, 3 unfinished Jobs, A100 3 of 4.

## 2026-12-29T03:49Z [agent] 16-layer scoring: 10 of 12 clean Jobs complete; next submitted; no outcome opened
- **Shards ended (verified, structure only):** dinov3-f-s0-e43-0 (SXM4, 0.96 h, GPU 80.5%); dinov3-f-s0-e43-2 (SXM4, 0.86 h, GPU 81.6%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-f-s0-e42, dinov3-j-s0-e41, dinov3-j-s0-e42, none-f-s0-e41, none-f-s0-e42, none-f-s0-e43, none-j-s0-e41, none-j-s0-e42, none-j-s0-e43.
- **Submitted, test-set use logged before any outcome is read:** `stacking-encoders-l16-a100-lp-none-j-s0`, LIBERO-Plus, 10,030 episodes under evaluation seeds 41, 42 and 43, no `--t-d`, checkpoint e390ff6db21f, file sha256 db36e2bd1959, uid 1003b52f-4f10-4bbc-bb0b-2d456013caad, created 2026-12-29T03:49:51Z. Code check, preflight and server dry run passed. Go: the owner's words of 05:48Z.
- **Count:** 7 GPUs, 3 unfinished Jobs, A100 7 of 4.

## 2026-12-29T03:50Z [agent] LIBERO-Plus none-j waits behind the clean shards; L40 bridge none-j complete, not opened
- **LIBERO-Plus none-j:** submitted when each remaining clean shard had its pod (dinov3-j e43 shard 2; dinov3-f e43 shards 1 and 3, all Pending), so it cannot take their places. The lead agreed to this start. "A100 7 of 4" in the entry above is demand, not use: the quota holds the namespace at 4, so the Job has one pod (shard 0, Pending) and its controller is refused the other three until clean shards end. File unchanged.
- **L40 bridge `none-j` e41:** shard 2 ended (0.58 h, GPU 67.5%), so the Job is complete, 4 of 4. Structure only: exit 0, 500 of 500, sha256 equal, checkpoint b25e63e61d62, 8 layers, mask all, no error row. The four logs are in `results/eval/bridge/none-j/`; no outcome opened, and the A100 reading does not use it.
- **Next:** at 12 of 12 clean, send the lead the paths first; `depth_reading.py clean` runs only after the lead's recount.

## 2026-12-29T06:43Z [agent] 16-layer scoring: 11 of 12 clean Jobs complete; no outcome opened
- **Shards ended (verified, structure only):** dinov3-f-s0-e43-1 (PCIe, 0.91 h, GPU 77%); dinov3-f-s0-e43-3 (SXM4, 0.85 h, GPU 81.4%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-f-s0-e42, dinov3-f-s0-e43, dinov3-j-s0-e41, dinov3-j-s0-e42, none-f-s0-e41, none-f-s0-e42, none-f-s0-e43, none-j-s0-e41, none-j-s0-e42, none-j-s0-e43.
- **Count:** 5 GPUs, 2 unfinished Jobs, A100 5 of 4.

## 2026-12-29T09:52Z [agent] 16-layer scoring: 12 of 12 clean Jobs complete; no outcome opened
- **Shards ended (verified, structure only):** dinov3-j-s0-e43-2 (SXM4, 0.86 h, GPU 86.8%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-f-s0-e42, dinov3-f-s0-e43, dinov3-j-s0-e41, dinov3-j-s0-e42, dinov3-j-s0-e43, none-f-s0-e41, none-f-s0-e42, none-f-s0-e43, none-j-s0-e41, none-j-s0-e42, none-j-s0-e43.
- **Count:** 4 GPUs, 1 unfinished Jobs, A100 4 of 4.

## 2026-12-29T09:54Z [agent] Clean reading at 16 layers: zone "partly shrinks", gate passed; no case until LIBERO-Plus
- **Order kept:** the lead recounted the 12 passes from the 48 logs first; then `depth_reading.py clean` (sha256 895290195c17) ran once. Its first report is `analysis/clean-report.json` (sha256 1afbc82a48bd), its output `analysis/clean-reading-2026-12-29.txt`. All 12 success counts and the contrasts equal the lead's.
- **Verified, one training seed, three evaluation passes each:** `none-j` 97.050, `none-f` 95.083, `dinov3-j` 93.533, `dinov3-f` 95.533. Gate: both `none` models over 90.0.
- **Contrasts, 16 layers (per pass 41 / 42 / 43), 8 layers after:** H 3.967 (2.900 / 6.850 / 2.150), 15.117; G 3.517 (1.350 / 6.550 / 2.650), 14.983; F -0.450 (-1.550 / -0.300 / 0.500), -0.133; U 1.967 (1.500 / 2.250 / 2.150), 1.867.
- **Zone:** H lies between 2.0 and half of the 8-layer H (7.558) in the mean and in each pass: "partly shrinks". U: "about the same", "passes disagree"; it is the check, not the reading.
- **Limits:** one training seed per model; rates near the ceiling squeeze every gap (failures under J 2.95% against 6.47% at 16 layers, 7.75% against 22.73% at 8 layers); A100 is a new card type, bridged (MATCHES).
- **Not claimed:** any case of the PLAN. That needs LIBERO-Plus, of which no outcome is opened.
- **Next step:** README by reviewed PR; LIBERO-Plus `none-j` goes on.

## 2026-12-29T09:59Z [agent] README merged (PR #290): the clean LIBERO reading, no case
- **Review:** clean at a2a8525dcfd6, with its own recount of the 48 logs equal to ours; its optional points taken in 2da3b67f1a93.
- **Split of the extra loss (arithmetic on the three-pass means):** joint against first-frame mask, `dinov3` -2.000 and `none` +1.967 at 16 layers; -13.250 and +1.867 at 8. So about half of H at 16 layers comes from the `none` side.
- **Narrow:** pass 43 (H 2.150) is over the 2.0 edge by three rollouts of 2,000.
- **Correction:** `analysis/clean-report.json` and the output file reached main in e3483c7b, a minute after the entry above that names them, not with it.
- **Next step:** LIBERO-Plus `none-j` goes on; its GPU use is checked at the end of its first shard.

## 2026-12-29T16:53Z [agent] 16-layer scoring: 12 of 12 clean Jobs complete; no outcome opened
- **Shards ended (verified, structure only):** lp-none-j-s0-0 (PCIe, 4.16 h, GPU 79.6%); lp-none-j-s0-1 (PCIe, 6.12 h, GPU 61.6%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-f-s0-e42, dinov3-f-s0-e43, dinov3-j-s0-e41, dinov3-j-s0-e42, dinov3-j-s0-e43, none-f-s0-e41, none-f-s0-e42, none-f-s0-e43, none-j-s0-e41, none-j-s0-e42, none-j-s0-e43.
- **Count:** 4 GPUs, 1 unfinished Jobs, A100 4 of 4.

## 2026-12-29T23:53Z [agent] 16-layer scoring: 12 of 12 clean Jobs complete; no outcome opened
- **Shards ended (verified, structure only):** lp-none-j-s0-2 (SXM4, 5.46 h, GPU 68.6%); lp-none-j-s0-4 (PCIe, 4.26 h, GPU 81.2%); lp-none-j-s0-5 (SXM4, 5.73 h, GPU 67.4%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-f-s0-e42, dinov3-f-s0-e43, dinov3-j-s0-e41, dinov3-j-s0-e42, dinov3-j-s0-e43, none-f-s0-e41, none-f-s0-e42, none-f-s0-e43, none-j-s0-e41, none-j-s0-e42, none-j-s0-e43.
- **Count:** 4 GPUs, 1 unfinished Jobs, A100 4 of 4.

## 2026-12-30T06:54Z [agent] 16-layer scoring: 12 of 12 clean Jobs complete; no outcome opened
- **Shards ended (verified, structure only):** lp-none-j-s0-10 (PCIe, 4.04 h, GPU 82.2%); lp-none-j-s0-3 (SXM4, 5.94 h, GPU 63%); lp-none-j-s0-6 (PCIe, 5.94 h, GPU 63.3%); lp-none-j-s0-7 (SXM4, 5.60 h, GPU 68.4%); lp-none-j-s0-8 (SXM4, 5.32 h, GPU 68.2%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-f-s0-e42, dinov3-f-s0-e43, dinov3-j-s0-e41, dinov3-j-s0-e42, dinov3-j-s0-e43, none-f-s0-e41, none-f-s0-e42, none-f-s0-e43, none-j-s0-e41, none-j-s0-e42, none-j-s0-e43.
- **Count:** 4 GPUs, 1 unfinished Jobs, A100 4 of 4.

## 2026-12-30T07:26Z [agent] LIBERO-Plus: the owner OKs an overlap at each run's tail
- **Go:** asked "Is it OK to start each next LIBERO-Plus run on Nautilus while the last few pieces of the previous one are still finishing?", with the A100 count never over four; the owner typed "yes" in this session. This changes "one at a time" in the 05:48Z go for `dinov3-j`, `none-f` and `dinov3-f`; one OK per Job and all stops stay.
- **How it is used:** the next Job goes in once every shard of the previous one has a pod, so it takes no place from it. The namespace quota (4 A100) caps the total.
- **State:** `none-j` 10 of 16 shards complete, 2 running, 2 pending, 2 not made yet; A100 4 of 4, so nothing is submitted now.

## 2026-12-30T11:06Z [agent] 16-layer scoring: 12 of 12 clean Jobs complete; next submitted; no outcome opened
- **Shards ended (verified, structure only):** lp-none-j-s0-11 (PCIe, 4.14 h, GPU 81.9%); lp-none-j-s0-12 (SXM4, 5.38 h, GPU 66.9%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-f-s0-e42, dinov3-f-s0-e43, dinov3-j-s0-e41, dinov3-j-s0-e42, dinov3-j-s0-e43, none-f-s0-e41, none-f-s0-e42, none-f-s0-e43, none-j-s0-e41, none-j-s0-e42, none-j-s0-e43.
- **Submitted, test-set use logged before any outcome is read:** `stacking-encoders-l16-a100-lp-dinov3-j-s0`, LIBERO-Plus, 10,030 episodes under evaluation seeds 41, 42 and 43, no `--t-d`, checkpoint a8b5dd779b20, file sha256 877f5f5e447c, uid 73769ea3-da1c-4bc2-99d5-5556f9b25430, created 2026-12-30T11:06:30Z. Code check, preflight and server dry run passed. Go: the owner's words of 05:48Z.
- **Count:** 8 GPUs, 2 unfinished Jobs, A100 8 of 4.
- **Overlap note:** go for `dinov3-j` is the owner's words of 05:48Z on 2026-12-27 together with the owner's "yes" of 2026-12-30 07:2xZ to the overlap. `none-j` has a pod for each of its 16 shards (12 complete, 4 running) and holds all four places; `dinov3-j` gets its first pod when one ends. The count above adds up what the two Jobs may ask for (4 + 4); the namespace quota keeps the A100s in use at 4 at most.

## 2026-12-30T15:02Z [agent] 16-layer scoring: 12 of 12 clean Jobs complete; no outcome opened
- **Shards ended (verified, structure only):** lp-none-j-s0-13 (SXM4, 6.15 h, GPU 63.3%); lp-none-j-s0-14 (SXM4, 5.74 h, GPU 62.8%); lp-none-j-s0-15 (PCIe, 4.16 h, GPU 83.3%); lp-none-j-s0-9 (SXM4, 6.13 h, GPU 62.8%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-f-s0-e42, dinov3-f-s0-e43, dinov3-j-s0-e41, dinov3-j-s0-e42, dinov3-j-s0-e43, none-f-s0-e41, none-f-s0-e42, none-f-s0-e43, none-j-s0-e41, none-j-s0-e42, none-j-s0-e43.
- **Count:** 4 GPUs, 1 unfinished Jobs, A100 4 of 4.
- **LIBERO-Plus `none-j` complete (verified, structure only):** Job completed 2026-12-30T15:01:26Z. Over the 16 logs together: 30,090 records, no key twice, 10,030 per evaluation seed (41, 42, 43), the same episodes under each. No pod failed. Logs in `results/eval-a100/lp/none-j/`, `SHA256SUMS` sha256 7add6e211ce2. No outcome opened; the lead recounts first. TTL deletes the Job on 2027-01-06T15:01Z, logs saved.
- **`dinov3-j`:** four shards made, all waiting for a card.
- **LIBERO-Plus `none-j` read after the lead's recount (verified; description only, no zone, no case, no part of H):** 6,705 / 6,494 / 6,740 of 10,030 under evaluation seeds 41 / 42 / 43 = 66.849 / 64.746 / 67.198, mean 66.265 (pooled 19,939 of 30,090). My count from the 16 raw logs equals the lead's count in every pass; the lead wrote the mean as 66.264, a rounding of the same counts. The 8-layer `none` J reference: 50.229 / 48.136 / 54.128, mean 50.831. One training seed at each depth.

## 2026-12-31T05:02Z [agent] 16-layer scoring: 12 of 12 clean Jobs complete; no outcome opened
- **Shards ended (verified, structure only):** lp-dinov3-j-s0-2 (SXM4, 6.24 h, GPU 70%); lp-dinov3-j-s0-3 (SXM4, 7.24 h, GPU 64.9%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-f-s0-e42, dinov3-f-s0-e43, dinov3-j-s0-e41, dinov3-j-s0-e42, dinov3-j-s0-e43, none-f-s0-e41, none-f-s0-e42, none-f-s0-e43, none-j-s0-e41, none-j-s0-e42, none-j-s0-e43.
- **Count:** 4 GPUs, 1 unfinished Jobs, A100 4 of 4.

## 2026-12-31T12:02Z [agent] 16-layer scoring: 12 of 12 clean Jobs complete; no outcome opened
- **Shards ended (verified, structure only):** lp-dinov3-j-s0-4 (SXM4, 7.06 h, GPU 65.8%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-f-s0-e42, dinov3-f-s0-e43, dinov3-j-s0-e41, dinov3-j-s0-e42, dinov3-j-s0-e43, none-f-s0-e41, none-f-s0-e42, none-f-s0-e43, none-j-s0-e41, none-j-s0-e42, none-j-s0-e43.
- **Count:** 4 GPUs, 1 unfinished Jobs, A100 4 of 4.

## 2026-12-31T19:02Z [agent] 16-layer scoring: 12 of 12 clean Jobs complete; no outcome opened
- **Shards ended (verified, structure only):** lp-dinov3-j-s0-0 (SXM4, 6.82 h, GPU 66.6%); lp-dinov3-j-s0-1 (SXM4, 6.86 h, GPU 68.4%); lp-dinov3-j-s0-6 (SXM4, 6.60 h, GPU 69.4%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-f-s0-e42, dinov3-f-s0-e43, dinov3-j-s0-e41, dinov3-j-s0-e42, dinov3-j-s0-e43, none-f-s0-e41, none-f-s0-e42, none-f-s0-e43, none-j-s0-e41, none-j-s0-e42, none-j-s0-e43.
- **Count:** 4 GPUs, 1 unfinished Jobs, A100 4 of 4.

## 2027-01-01T02:03Z [agent] 16-layer scoring: 12 of 12 clean Jobs complete; no outcome opened
- **Shards ended (verified, structure only):** lp-dinov3-j-s0-5 (SXM4, 6.47 h, GPU 71.6%); lp-dinov3-j-s0-8 (SXM4, 6.37 h, GPU 70.4%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-f-s0-e42, dinov3-f-s0-e43, dinov3-j-s0-e41, dinov3-j-s0-e42, dinov3-j-s0-e43, none-f-s0-e41, none-f-s0-e42, none-f-s0-e43, none-j-s0-e41, none-j-s0-e42, none-j-s0-e43.
- **Count:** 4 GPUs, 1 unfinished Jobs, A100 4 of 4.

## 2027-01-01T09:04Z [agent] 16-layer scoring: 12 of 12 clean Jobs complete; no outcome opened
- **Shards ended (verified, structure only):** lp-dinov3-j-s0-10 (PCIe, 4.81 h, GPU 84.8%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-f-s0-e42, dinov3-f-s0-e43, dinov3-j-s0-e41, dinov3-j-s0-e42, dinov3-j-s0-e43, none-f-s0-e41, none-f-s0-e42, none-f-s0-e43, none-j-s0-e41, none-j-s0-e42, none-j-s0-e43.
- **Count:** 4 GPUs, 1 unfinished Jobs, A100 4 of 4.

## 2027-01-01T16:05Z [agent] 16-layer scoring: 12 of 12 clean Jobs complete; no outcome opened
- **Shards ended (verified, structure only):** lp-dinov3-j-s0-11 (SXM4, 6.72 h, GPU 68.7%); lp-dinov3-j-s0-12 (PCIe, 5.01 h, GPU 79.6%); lp-dinov3-j-s0-7 (SXM4, 6.40 h, GPU 68.1%). Each: exit 0, all declared records there and equal to the printed sha256, right checkpoint sha, 16 layers and the cell's mask in every row, no double key, no row with an error, env bundle key 9182f8131559; clean shards 500 of 500 at the Job's evaluation seed. GPU is the mean over the rollout phase.
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-f-s0-e42, dinov3-f-s0-e43, dinov3-j-s0-e41, dinov3-j-s0-e42, dinov3-j-s0-e43, none-f-s0-e41, none-f-s0-e42, none-f-s0-e43, none-j-s0-e41, none-j-s0-e42, none-j-s0-e43.
- **Count:** 4 GPUs, 1 unfinished Jobs, A100 4 of 4.

## 2027-01-01T16:05Z [agent] 16-layer scoring: 12 of 12 clean Jobs complete; next submitted; no outcome opened
- **Clean Jobs complete:** dinov3-f-s0-e41, dinov3-f-s0-e42, dinov3-f-s0-e43, dinov3-j-s0-e41, dinov3-j-s0-e42, dinov3-j-s0-e43, none-f-s0-e41, none-f-s0-e42, none-f-s0-e43, none-j-s0-e41, none-j-s0-e42, none-j-s0-e43.
- **Submitted, test-set use logged before any outcome is read:** `stacking-encoders-l16-a100-lp-none-f-s0`, LIBERO-Plus, 10,030 episodes under evaluation seeds 41, 42 and 43, no `--t-d`, checkpoint a3537c48d885, file sha256 b4546f7083ac, uid d1ce69f9-5251-4087-aebf-f22f0eb90444, created 2027-01-01T16:05:38Z. Code check, preflight and server dry run passed. Go: the owner's words of 05:48Z.
- **Count:** 8 GPUs, 2 unfinished Jobs, A100 8 of 4.
