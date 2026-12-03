# LOG: 2026-12-02 full-depth sizing check

## 2026-12-02 20:00Z [agent, vis-experiment] Can aria-world use Nautilus's large cards? No (read-only)

- **How read (verified, 2026-12-02 ~20:00Z):** `kubectl get nodes -o json` (allocatable resources, labels, taints of every node whose `nvidia.com/gpu.product` names H200, H100, A100 or RTX PRO 6000) and `kubectl get resourcequota -n aria-world -o yaml`.
- **H200 NVL, H100 80GB, A100 (40 and 80 GB):** these nodes advertise the cards only as named resources (`nvidia.com/h200`, `nvidia.com/h100`, `nvidia.com/a100`); generic `nvidia.com/gpu` is 0 or absent on them. aria-world's ResourceQuotas `h200-limit`, `h100-limit`, `a100-limit` (and `gh200-limit`) set requests and limits to "0". So a pod of ours cannot get one. H200 nodes: hcc-nrp-sec-c1109.unl.edu (4, no taint), hd200-01.ts.fresnostate.edu (2, reservation fresno), k8s-h200-01.csus.edu (4, reservation nrp-llm).
- **RTX PRO 6000 Blackwell (96 GB):** named resource `nvidia.com/rtx6000bw` (no aria-world quota on it), but all three nodes carry other groups' reservation taints: bw6600-01 and bw6600-02.ts.fresnostate.edu (`nautilus.io/reservation=fresno:NoSchedule`, 4 each), gpu-03.csusb.edu (`reservation=csusb`, 2).
- **Meaning:** a free 30-layer run on Nautilus would need the namespace admin (the PI) to ask NRP for quota on one of these resources. Until then the sizing check and any 30-layer run go to paid compute.

## 2026-12-02 21:02 to 23:12Z [agent, vis-experiment] Run attempt 1: stopped at RUN step 1 (slice copy); nothing ran on Modal

- **Go:** the user's "go" in the experiment window (about 21:02Z), after provider Modal, card H200, the day's prices and the total were stated. Rates re-read 21:02Z (`modal billing rates`): H200 $4.54/h, CPU $0.0473/core/h, memory $0.008/GiB/h, volumes $0.09/GiB/month; `modal billing summary`: $0.00 this month.
- **Step 1 (Nautilus):** ConfigMap stacking-encoders-full-depth-slice-src and Pod stacking-encoders-full-depth-slice created 21:02:44Z (main at 27e2571); node rci-nrp-cpu-04.sdsu.edu; script start 21:07:42Z, `=== READY` 21:21:10Z. 16 episodes (seed 0, pool 1,712, 4 suites, 15 tasks, 2,686 frames), `models/Wan2.2_VAE.safetensors: OK` (sha256 0e913a2c...0996), slice and chunks 3.7G each, 47 pieces. Log: results/slice-pod.log (main checkout).
- **Copy to the Mac failed:** `kubectl exec` streams were reset over and over ("connection reset by peer" and "unexpected EOF" from the API server 67.58.53.148, from the Mac at 169.233.119.6). Whole 84 MB pieces: 18 of 47 arrived and matched SHA256SUMS. 8 MiB ranged reads: almost all failed (6 tries each). 1 MiB reads with 12 in parallel: 1,072 of 2,320 parts before the pod's window, 39 failing 8 tries. Small commands kept working. Partial pieces stay in ~/stacking-data/full-depth-slice (not used).
- **Stopped** at 23:12Z; pod and ConfigMap deleted 23:12Z. Nothing ran on Modal; $0 spent. DINOv3 snapshot staged on the Mac (~/stacking-data/dinov3-snapshot, model.safetensors sha256 dcb2e451...8179 equals its blob name).
- **Next (paused by the user, who suspects their own connection):** retry later with a fresh pod; send the files one by one (resumable by sha256) instead of tar pieces. The user's go is unused.

## 2026-12-03T06:15Z [agent, vis-experiment] Step 1 retry as a Nautilus Job that pushes straight to Modal

- **Go:** the user's "go for the 30 layer copy job" in this window (after the route was stated: a small Nautilus Job that pushes the slice from the pod to Modal, then the Modal run as priced on 2026-12-02).
- **New file job-slice-to-modal.yaml** (branch full-depth-slice-to-modal, PR): same slice build as pod-slice.yaml (make_sizing_slice.py --n 16 --seed 0, dinov3, VAE with pin and MANIFEST line), then `modal volume put stacking-sizing /work/sizing-slice/ data/sizing-slice` from the pod, then a read-back (`modal volume get`) with every MANIFEST line checked. Token: the Mac's afm-copy profile (expires 2026-12-04 18:23Z) as Secret stacking-encoders-full-depth-modal-token, deleted right after the Job. Volume before: only `results`; `data/sizing-slice` absent (ls exit 1).
- DINOv3 still goes Mac to the volume (RUN.md step 2, 1.2 GB from ~/stacking-data/dinov3-snapshot, already checked against its blob sha256); that link is Mac to Modal, not Mac to the Nautilus API server.

## 2026-12-03 06:15 to 06:25Z [agent, vis-experiment] Step 1 (Job) and step 2 done: slice and DINOv3 on the volume

- **Job stacking-encoders-full-depth-slice-to-modal** (pod -2xwm8, nautilus-it-cpu07.fullerton.edu): created 06:15:53Z, started 06:15:54Z, complete 06:22:37Z. `modal token info`: workspace minarami, token afm-copy (expires 2026-12-04 18:23:17Z). Slice as attempt 1 (16 episodes, dinov3), `models/Wan2.2_VAE.safetensors: OK`; MANIFEST 69 lines, all OK in the pod; 3,794,516 KiB put in 49 s (75 MiB/s); volume layout `data/sizing-slice/{dinov3,vae,meta,models,t5,MANIFEST.sha256,slice.json}` (not nested); read back in 20 s, all 69 lines OK, 70 files. `=== SLICE ON MODAL PASSED 06:22:34Z`. Log: results/slice-to-modal.log (main checkout), token scan 0 hits.
- **Cleanup:** Secret deleted 06:25Z (right after the Job), Job and ConfigMap deleted; none left. Ledger row added.
- **Step 2, DINOv3:** `modal volume put` from ~/stacking-data/dinov3-snapshot/ea8dc286... (1,184,152 KiB) in 82 s (about 14.7 MB/s, Mac to Modal); ls shows config.json, model.safetensors, preprocessor_config.json under hf/hub/models--facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/ea8dc286.... The weights pin is checked in step 4.
- **Step 0 re-read 06:25Z:** H200 $4.54/h, CPU $0.0473/core/h, memory $0.008/GiB/h, volumes $0.09/GiB/month; billed this month $0.00. Same as 2026-12-02, so the ceiling stays about $4.6 under the $5 cap; the user's go of 2026-12-02 (unused) covers the run.
- **Where the Modal steps run from:** the afm-run worktree, detached at origin/main (src/ and modal_app.py there equal main; the main checkout is on an old branch with this folder untracked). Results fetched into the worktree are copied to the main checkout's results/ right after the fetch.

## 2026-12-03 06:26Z [agent, vis-experiment] Step 3 refused by Modal before any container: disk request out of bounds; fix

- `modal run modal_app.py::stage` built the small image (3 s), then stopped locally: `InvalidError('Function disk request out of bounds: 204800 MiB. Must be between 524288 and 3145728 MiB.')` (app ap-QEDinHV8ucr4kylrubzobS stopped, 0 tasks; nothing ran). RUN.md step 4 had left the server's limits to be read on the day.
- **Fix (PR #128):** `EPHEMERAL_DISK_MIB = None`, so run_sizing uses Modal's default disk (the 8-layer containers had 512 GiB free without asking, RUN.md step 4); the at-start check (stop under 160 GiB free) stays. Chosen over requesting 524,288 MiB so no disk request can add a charge. The Modal steps run from PR #128's pushed head (modal_app.py differs from main by this line only); the lead and the user see it in the PR.
