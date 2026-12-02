# How to run the full-depth sizing check (Modal, one H200)

Code: `src/pretrained_sizing.py` (the 8-layer check's training harness, unchanged), `src/full_depth_infer.py` (inference cost of one policy call through `rollout.py`'s classes, new), `modal_app.py` here (volume, images, CPU staging and preflight, the GPU run, fetch), `pod-slice.yaml` here (the data slice plus the VAE file, built on Nautilus). Design: `PLAN.md` (route A and the inference item only; route B is not built).

Nothing below runs without the user's go in the experiment session's window, given after that session states the provider (Modal), the card (H200), the day's hourly prices and the estimated total (step 0; workspace `CLAUDE.md` "Rules for every agent"; `STANDARDS.md` "Paid compute"). Step 1 changes Nautilus (a CPU pod and a ConfigMap) and needs the user's OK for that too. Steps 3, 4 and 5 start Modal containers and bill (3 and 4 on CPU only, 5 on the H200); step 2 moves data into a volume that bills storage.

Choices this run uses (fixed by the lead, 2026-12-02): blocks 0-29 kept, tagged `all 30 (PI suggestion 2026-12-02)` in every training results file; configs `none` and `dinov3`; micro-batch sweep 1, 2, 4, 8, 16; seed 0; route A precision (fp32 weights, bf16 autocast, fp32 AdamW), as at 8 layers. The inference step builds the 30-layer model with random values (the cost of a call does not depend on them), with fp32 weights and with the weights cast to bf16, eager and CUDA-graph paths, batch sizes 1, 4 and 16.

All commands run from this folder (`world-model-stacking-encoders/experiments/2026-12-02-full-depth-sizing/`) in the main checkout (after this code is merged), never in a git worktree: the run and the fetch write `results/<run-id>/` next to `modal_app.py`, and `git worktree remove` deletes files git ignores or has not been told about. The Modal CLI 1.6.4 is logged in (`modal profile current` shows the user's workspace).

Run id: `fd-run1` (a rerun takes `fd-run2`, and so on). On the volume this check's results live under `results/full-depth/<run-id>/`, apart from the 8-layer check's `results/run1/` on the same volume, so neither the run's refusal of an existing run id nor the fetch can touch the 8-layer files. Locally they land in this folder's `results/<run-id>/`.

## Caps and how they are enforced
PLAN "Cost and time cap": at most 80 minutes and at most $5 in all, storage and transfer included.
- **Time.** Each Modal function has a hard timeout: `stage_weights` 900 s (15 min), `preflight` 600 s (10 min), `run_sizing` 2,520 s (42 min), 67 minutes of function time in all; with about 5 minutes of container start and image pull for the GPU container (outside its timeout, not measured for this image) about 72 minutes, inside 80. Inside `run_sizing`: the pin checks of the Wan files and the VAE file; then training first, the `pretrained_sizing.py` launcher under `timeout --signal=TERM --kill-after=60 <T>`, with T = 2,520 s minus the time already used, a 120 s margin, 420 s reserved for inference and the 60 s kill-after; then `full_depth_infer.py` under `timeout --signal=TERM --kill-after=30 <I>`, with I = 2,520 s minus the time used by then minus the 120 s margin, so at least 420 s, and more if training ends early. Training goes first because it is the main measurement and the long one; inference is short and needs only its reserve.
- **Dollars.** At the rates read 2026-12-02 20:07 UTC (H200 $4.54/h, CPU $0.0473/core/h, memory $0.008/GiB/h; re-read in step 0): the GPU container is H200 $4.54 + 8 cores x $0.0473 + 96 GiB x $0.008 = $5.69/h; over its 2,520 s timeout plus about 300 s of container start and image pull that is about $4.46. Staging (2 cores, 4 GiB, $0.13/h) at most about $0.04 with its start, preflight (4 cores, 32 GiB, $0.45/h) at most about $0.11 with its start; volume storage of about 26 GiB for a day is a few cents at the $0.09/GiB/month read 2026-11-15 (re-read in step 0). True ceiling about $4.6, inside $5. Whether image builds bill is read on the day.
- **No retries without asking.** A step that fails is not rerun before the session tells the user what failed and what a rerun adds to the time and the total (a rerun of step 5 alone could pass $5). The session checks `modal app list` after each step: nothing from `stacking-encoders-full-depth-sizing` may still be running (`modal app stop <app id>` if it is).

## Link test: deviation from PLAN, for the lead to confirm
PLAN asks for a link test in the first two minutes (step 4b of the Vast.ai runbook in PR #121). That test checks a rented machine's network before a large copy to it. Here nothing large is copied to a rented machine by us: Modal pulls the Wan weights from Hugging Face itself (step 3), and the slice and DINOv3 go Mac to the Modal volume, which is storage, not a running rental (step 2). So the Vast.ai link test does not apply. Instead step 2 logs the put rate (MB/s) of each upload and step 3 logs the download rate of each Wan file; a rate that would push step 3 past its 15-minute timeout (under about 25 MB/s for 20 GB, leaving time for the hashing) shows in the first shard's line. This is a deviation from PLAN's link test, confirmed by the lead on 2026-12-02 (PLAN Amendments).

## 0. Day's price (no compute)
```
modal billing rates
modal billing summary
```
Note in this folder's `LOG.md`, with the date and time: the H200, CPU, memory and volume rates, and the credit left (the summary shows the month's total against the Starter credit). Recompute the worst case above with the day's rates and state it with the card and provider to the user before the go. If it is over $5, say so and let the user set the line.

## 1. Data slice and VAE file from Nautilus (cluster change; CPU pod; RUN-slice loop)
The 2026-11-12 slice and weights were deleted from the volume, so the slice is built again, the same way (same script, `--n 16 --seed 0`, DINOv3, so the same 16 episodes), plus `models/Wan2.2_VAE.safetensors` (1,409,401,152 bytes, checked in the pod against the proxy round's pin and given a line in `MANIFEST.sha256`). From `world-model-stacking-encoders/`:
```
kubectl get pods,pvc,configmaps -n aria-world                                      # read-only
mkdir -p experiments/2026-12-02-full-depth-sizing/results
kubectl create configmap stacking-encoders-full-depth-slice-src -n aria-world --from-file=src/make_sizing_slice.py
kubectl apply -f experiments/2026-12-02-full-depth-sizing/pod-slice.yaml
kubectl logs stacking-encoders-full-depth-slice -n aria-world                      # read-only; wait for "=== READY"
kubectl logs stacking-encoders-full-depth-slice -n aria-world > experiments/2026-12-02-full-depth-sizing/results/slice-pod.log
```
The log must show `models/Wan2.2_VAE.safetensors: OK` (the pin check) and the appended MANIFEST line. Then copy the pieces to the Mac exactly as `experiments/2026-11-12-pretrained-start-sizing/RUN-slice.md` steps 5 and 6 do (the per-piece sha256 loop, three tries each, then reassemble, `tar.sha256` and `shasum -a 256 -c MANIFEST.sha256` inside the extracted folder), with two changes: the pod is `stacking-encoders-full-depth-slice`, and the Mac folder is `~/stacking-data/full-depth-slice/` (outside every git worktree, so no `git worktree remove` can delete it). After the copy, `~/stacking-data/full-depth-slice/slice/` holds `meta/`, `vae/`, `dinov3/`, `t5/`, `models/Wan2.2_VAE.safetensors`, `slice.json`, `MANIFEST.sha256`, and every MANIFEST line prints `OK`.

Delete the pod and the ConfigMap at once, as soon as the copy is verified (they must not sit idle):
```
kubectl delete pod stacking-encoders-full-depth-slice -n aria-world
kubectl delete configmap stacking-encoders-full-depth-slice-src -n aria-world
kubectl get pods,configmaps -n aria-world                                          # read-only: both gone
```

## 2. Volume put: slice and DINOv3 (no compute; storage bills)
The volume `stacking-sizing` exists (2026-11-14) and holds only `results/` of the 8-layer check:
```
modal volume ls stacking-sizing
```
The slice (about 4 GB), timed so the put rate goes in the LOG (MB/s = `du -sk` x 1.024 / 1000 / seconds):
```
du -sk ~/stacking-data/full-depth-slice/slice
time modal volume put stacking-sizing ~/stacking-data/full-depth-slice/slice/ data/sizing-slice
modal volume ls stacking-sizing data/sizing-slice
modal volume ls stacking-sizing data/sizing-slice/models
```
Normal: `meta`, `vae`, `dinov3`, `t5`, `models`, `slice.json`, `MANIFEST.sha256`, and `Wan2.2_VAE.safetensors` under `models`. If they appear one level deeper (`data/sizing-slice/slice/...`), remove with `modal volume rm -r stacking-sizing data/sizing-slice` and repeat the put with the trailing `/`.

DINOv3 from the Mac's Hugging Face cache, into the volume's `HF_HOME` layout (`/vol/hf/hub/...`; the run image sets `HF_HOME=/vol/hf` and `HF_HUB_OFFLINE=1`, so no token goes to Modal). The snapshot's files are symlinks into `blobs/`, so copy them with the links followed into a staging folder first, check the weights file against its blob name (the blob of an LFS file is named by its sha256), then put:
```
D=~/.cache/huggingface/hub/models--facebook--dinov3-vitl16-pretrain-lvd1689m
REV=ea8dc2863c51be0a264bab82070e3e8836b02d51
mkdir -p ~/stacking-data/dinov3-snapshot && cp -RL $D/snapshots/$REV/ ~/stacking-data/dinov3-snapshot/$REV/
ls -la ~/stacking-data/dinov3-snapshot/$REV                      # config.json, preprocessor_config.json, model.safetensors (regular files)
readlink $D/snapshots/$REV/model.safetensors                     # ../../blobs/<sha256>
shasum -a 256 ~/stacking-data/dinov3-snapshot/$REV/model.safetensors   # must equal that <sha256>
du -sk ~/stacking-data/dinov3-snapshot/$REV
time modal volume put stacking-sizing ~/stacking-data/dinov3-snapshot/$REV/ hf/hub/models--facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/$REV
modal volume ls stacking-sizing hf/hub/models--facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/$REV
```
Record both put rates and sizes in `LOG.md`. The weights file's size (1,212,559,808 bytes) and sha256 (its blob name, `dcb2e451...8179`) are pinned in `modal_app.py` (`DINOV3_WEIGHTS_PIN`) and checked on the volume in step 4, together with the offline load.

## 3. Stage the Wan 2.2 weights (CPU only, bills CPU time; at most 15 minutes)
```
modal run modal_app.py::stage 2>&1 | tee results/stage.log
```
This first `modal run` also builds both images (the small Hugging Face image, and the run image: Python 3.11, torch 2.7.1 + torchvision 0.22.1 CUDA 12.8 wheels, the rest of `experiments/2026-10-27-proxy-calibration/requirements.txt` including transformers 4.57.6, Fast-WAM `7faa711` from its tarball with the pinned sha256, `--no-deps`), since `modal run` creates every function of the app (`experiments/2026-11-12-pretrained-start-sizing/RUN.md` step 4). Later steps reuse the cached images.

Downloads from Hugging Face `Wan-AI/Wan2.2-TI2V-5B` (Apache-2.0, public) at revision `921dbaf3f1674a56f47e83fb80a34bac8a8f203e` the index, `config.json` and all three DiT shards (about 20.0 GB), prints each file's MB/s, and checks every file's size and sha256 against the pins in `modal_app.py` (`WAN_PINS`: shards 1 and 3, index and config from `experiments/2026-11-30-action-first-frame-mask/jobs/job-vast-copy-up.yaml`; shard 2 from `experiments/2026-11-12-pretrained-start-sizing/results/wan22-dit-download.log`). Any mismatch raises and writes no manifest. Copy the per-file MB/s and the total into `LOG.md`.

## 4. Preflight (CPU only, on the run image; at most 10 minutes)
```
modal run modal_app.py::check 2>&1 | tee results/check.log
```
Normal output: a JSON with `transformers` 4.57.6, `hf_hub_offline` `1`, the Wan revision with `"pins": "all match"`; for `none` and `dinov3` the slice's suites, 16 episodes and dims (`dinov3: 1024`); `vae_file` with `matches_pin: true` and `opened`; `dinov3_weights_file` with `matches_pin: true`; `dinov3` with `loaded_commit` `ea8dc2863c51be0a264bab82070e3e8836b02d51` and grid `[1, 14, 14, 1024]` (loaded offline from the volume); the instruction the inference step will use; `local_disk_free_gib` of this CPU container (for information: the GPU function requests its own disk, below). Stop and report on any error.

Local disk of the GPU container: `run_sizing` requests `ephemeral_disk=204800` MiB (200 GiB; Modal 1.6.4's `app.function` takes `ephemeral_disk` in MiB, `modal/app.py` line 914, read 2026-12-02; the client does no range check, so the server's limits and whether it bills extra are read on the day) and stops at its start if under 160 GiB are free (the saved 30-layer model plus AdamW state is about 72 GB). The 8-layer check's containers had 512 GiB free without asking.

## 5. The run (one H200, bills GPU, CPU and memory; at most 42 minutes after the container starts)
Commit first: `run` refuses uncommitted changes in `src/` or `modal_app.py` (the results name the commit, passed in as `SRC_GIT_COMMIT`), and refuses a run id that already has results on the volume.
```
modal run --detach modal_app.py::run --run-id fd-run1
```
`--detach` keeps the run going if the terminal disconnects; the fetch at the end then doesn't happen, so use step 6.

Order inside the one container (8 CPU cores as the 8-layer check, so step times compare; 96 GiB memory so the about 72 GB saved state stays in page cache between the sweep's processes): `nvidia-smi`; the local-disk check (stops if under 160 GiB); the Wan files against the manifest and pins and the VAE file against its size and sha256 (stops before any measurement if one differs); then FIRST the `pretrained_sizing.py` launcher, under its limit (see Caps), with `--keep 0-29 --keep-tag "all 30 (PI suggestion 2026-12-02)" --configs none,dinov3 --ms 1,2,4,8,16 --seed 0` (per config: the sweep from m = 1, stopping at the first `oom` or `error`, the m = 1 process loading Wan and writing `load-<config>.json` and `sanity-<config>.json`; then the full optimizer steps of 128 samples at m*, retried once at m*/2 if needed; `experiments/2026-11-12-pretrained-start-sizing/RUN.md` step 6 describes the harness); THEN `full_depth_infer.py launch` with the time left (4 processes: `none` and `dinov3` x fp32 and bf16 weights; each runs eager and CUDA-graph calls at batch 1, 4 and 16; rows to `results/full-depth/fd-run1/infer/rows.jsonl` on the volume as each ends, `summary.json` after each process with every planned row, `not run` for a process that never started). `run.log` holds every line, and the volume is committed every 2 minutes, so a run stopped by a limit keeps what it has.

Watch (optional, no extra billing): `modal app logs <app id>` or `modal dashboard`. When the function returns or hits its timeout the app stops; confirm with `modal app list`.

## 6. Fetch the results (no compute)
```
modal run modal_app.py::fetch --run-id fd-run1
```
From the main checkout, never a worktree (see the top of this file). It reads `results/full-depth/fd-run1/` on the volume and keeps any local file that already exists. Results land in this folder's `results/fd-run1/`: `infer/rows.jsonl`, `infer/summary.json`, `measure-none.json`, `measure-dinov3.json`, `load-*.json`, `sanity-*.json`, `rows/` and `run.log`. A rerun uses a new run id (`_standards/03`).

## 7. Cost after the run (estimated vs actual dollars in LOG.md)
```
modal billing report --for today --show-resources --resolution h
modal billing summary
```
The report splits the day's cost by resource (H200, CPU, memory); the summary shows the month against the Starter credit. Billing data may lag the run (recalled, not checked); if a figure is missing, read it again later and note when it was read. Write the actual total next to the step 0 estimate.

## 8. Clean up
After the results are fetched, checked and logged, delete the volume's data so it stops billing storage:
```
modal volume rm -r stacking-sizing wan
modal volume rm -r stacking-sizing data
modal volume rm -r stacking-sizing hf
modal volume ls stacking-sizing                  # only results/ left (the 8-layer run1 and full-depth/)
```
The slice pod and its ConfigMap on Nautilus were already deleted in step 1, right after the copy. The Mac copies under `~/stacking-data/` (slice, DINOv3 staging folder) can be deleted once the run is logged; the Mac's own Hugging Face cache is untouched.
