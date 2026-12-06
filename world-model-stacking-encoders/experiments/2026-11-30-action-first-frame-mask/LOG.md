# LOG: action first-frame mask

## 2026-11-30 [agent, vis-experiment] switch code, done checks (i) to (iii) and the Mac half of (iv), job files

**What:** the code switch the PLAN's Hand-off asks for, on branch `stacking-encoders-action-mask-switch` (base `7c47873`, origin/main), by PR. Nothing run on the cluster or a paid provider.

**Code (verified, read in this session's diff):**
- `src/proxy_wam.py`: `build_model(..., action_mask="all")`; `ACTION_MASKS = ("all", "first_frame")`, any other value raises `ValueError`; the value is set on the model as `model.action_mask`. `_mask` returns Fast-WAM base's `FastWAM._build_mot_attention_mask` (fw:fastwam.py:397-418) when it is `first_frame`, and `FastWAMJoint`'s own (fw:fastwam_joint.py:28-49) otherwise. `_mask` is the one mask used by `training_loss` and `infer_actions`, and rollouts reach it through `infer_actions` both eagerly and inside the CUDA graph (`GraphedInfer._run`), so one attribute sets training and inference.
- `src/pretrained_train.py`: `--action-mask {all,first_frame}`, default `all`. Only a non-default value is written: into `model_kw` (so into `model.pt` `config["model_kw"]`, `config.json` and `run_identity`, which refuses a resume under the other mask) and as a top-level `action_mask` key of `config.json`. A default run writes exactly what it wrote before (test_none_invariance, test_train_save_fsync: raw bytes identical).
- `rollout.Policy.load` rebuilds with `PW.build_model(cfg["in_dim"], device, **cfg["model_kw"])` (unchanged), so a checkpoint is always evaluated under the mask it was trained with; code from before the switch raises `TypeError` on a `first_frame` checkpoint instead of evaluating it under the wrong mask.

**Mask blocks under `first_frame` (verified, check 2 and fw source):** video rows identical to the joint mask's, exact (check 2); within them frame-0 tokens see only frame-0 tokens (`first_frame_causal`, fw:wan_video_dit.py:517-521; asserted in check 2) and no video token sees an action token. Action rows: the 98 tokens of latent frame 0 plus all 32 action tokens (130 of 326 keys), nothing of latent frames 1 and 2. The text and proprio context does not go through this mask (it is passed as `context` / `context_mask` beside it, `_joint_denoise_core` call in check 3), so it is unchanged. The first frame's token timestep is forced to 0 (fw:wan_video_dit.py:553-562), so the video timestep does not reach frame-0 tokens.

**Done checks, Mac CPU** (`src/test_action_mask.py`, Python 3.11 venv in the session scratchpad with FastWAM 7faa711 installed --no-deps, torch 2.11.0 CPU, numpy 2.2.6 as the cluster's setup_env.sh pins; the Mac's own numpy 1.26 fails the existing step_generator, a Mac-only environment issue):
```
1 ok: switch off equals proxy_wam.py at 25438b6: state dict, mask, loss 7.961875 and all 139 gradients, infer_actions (exact)
2 ok: masks; 98 tokens per latent frame, 294 video + 32 action tokens; switch on = FastWAM._build_mot_attention_mask (action rows: 130 of 326 keys), switch off = FastWAMJoint's (all 326)
3: largest |change| of the action output when only the future video changes: switch on core 0, infer_actions 0 (bf16 autocast: 0, 0); switch off core 0.0259, infer_actions 0.0253
3 ok: switch on, the action output does not depend on the future video tokens (exact, fp32 CPU)
4 ok: training smoke, 2 optimizer steps with --action-mask first_frame, exit 0, losses [3.25788, 3.50252]; model.pt config carries the mask and rebuilds strictly; default run's model_kw unchanged ['action_hidden', 'head_dim', 'heads', 'hidden', 'layers']; largest weight difference between the two runs 0.0004
all ok
```
- (i) switch off equals the code before the switch, exact (check 1). (ii) switch on equals Fast-WAM base's mask, exact (check 2). (iii) switch on: largest absolute change of the action output when only the future video latents, the video timestep or the video starting noise change is exactly 0, in fp32 and under bf16 autocast; with the switch off it is about 0.025, so the check can see a dependence (check 3). No stop-and-ask.
- (iv) Mac half: two optimizer steps on the tiny model with `--action-mask first_frame`, exit 0, finite losses, mask stored and rebuilt strictly (check 4). The cluster half (micro-batch, step time, peak memory on the real model) is the first optimizer steps of the real Jobs, watched (the lead, 2026-11-30).
- Regression: test_proxy_wam, test_pretrained_train, test_pretrained_train_sources, test_none_invariance (config `none` bit-identical to the stage 1 code in 25 items), test_train_save_fsync: all pass.

**Job files (`jobs/`):** `job-train.template.yaml` and `job-clean-eval.template.yaml` generated from stage 2's by exact string replacements (each checked for its count); `render.sh` (train and clean, configs none, dinov3, c-radiov4, training seed 0, evaluation seed 41 to 43); `RUN.md`. Run folders `/mnt/runs/runs/afm-<cfg>-s0` on `stacking-encoders-runs`, records `/mnt/proxy/rollouts/afm/<cfg>-s0/`; stage 2's `pairings-<cfg>-s0` and stage 1's `baseline-none-s0` are never written. Test renders of all kinds looked at; the training script differs from stage 2's only in names, the out folder and `--action-mask first_frame`.

**Source against stage 2 (verified, git diff --stat in this session):** from stage 2's training commits (`2a9c058` dinov3, `c2a2e16` c-radiov4, from stage 2's rendered manifests) to this branch, the 7 training keys differ only in `pretrained_train.py` and `proxy_wam.py` (the switch); from stage 2's clean-eval commit `2a9c058`, the 11 eval keys differ only in `proxy_wam.py` (the switch).

**Review:** fresh read-only reviewer (Opus) on PR #114: no must-fix; three should-fixes applied (RUN.md diffs against stage 2's real commits with full paths, a dated PLAN amendment for the cluster half of check (iv), the "1 ok" line pasted here). The planning lead confirmed the six pinned readings on the PR.

**Known difference from stage 1's none command (read, not tested; the lead agreed 2026-11-30):** afm-none-s0 runs with `--first-batch-report` (stage 2's template, CHANGES item 3), stage 1's full run did not. By reading (pretrained_train.py lines 626-639) it assembles plan[0] on its own, uses the keyed `draw_step(seed, 0)` and runs no-grad forwards before step 1, so it does not change the training stream. The two FLAGS lines go here at the first-minutes check.

**Next:** reviewer comment on the PR, the lead's confirmation of the pinned readings, the user's merge; then the three training Jobs on the user's go (given 2026-11-30 in this window: "3. go").

## 2026-11-30 [agent, vis-experiment] three training Jobs submitted

- PR #114 merged by the user's word in this window ("merge pr 114"), merge commit `92edabcb56b63180b1a9292a742f556dac254219` = source commit `$C` of all three runs. RUN.md step 1 diffs (verified): from `2a9c058` and from `c2a2e16` the five unchanged training keys print nothing; `pretrained_train.py` and `proxy_wam.py` differ by the switch only.
- ConfigMap `stacking-encoders-afm-train-src` created from `$C` (server dry run first); all 7 keys read back equal to `git show $C:...` (sha256).
- Rendered `jobs/rendered/job-train-{none,dinov3,c-radiov4}-s0.yaml` with `--commit $C`: no FILL_ left, 11 pinned hashes each, `--action-mask first_frame` on the command, out `/mnt/runs/runs/afm-<cfg>-s0` on `stacking-encoders-runs` (free 896G at the last reading, `df` in the imagined-future pod's log, 2026-11-30). Caps: no other pod of ours in the namespace, so 3 GPUs.
- Created (server dry run first), creation times from kubectl: `stacking-encoders-afm-train-none-s0` 2026-11-30T22:23:25Z, `stacking-encoders-afm-train-dinov3-s0` 22:23:25Z, `stacking-encoders-afm-train-c-radiov4-s0` 22:23:26Z. All three pods Pending at creation. The design is locked once the first one starts training.

## 2026-12-01 [agent, vis-experiment] all three training pods still Pending after 2 h

- kubectl at 00:27:00Z (2026-12-01): `stacking-encoders-afm-train-{none,dinov3,c-radiov4}-s0` pods all Pending, no node, about 2 h 04 min after creation. Read every 10 min from 22:27Z by one blocking watcher; Pending at every reading.
- PodScheduled message (same for all three): "0/536 nodes are available: 1 Insufficient memory, 225 node(s) had untolerated taint(s), 24 node(s) were unschedulable, 280 node(s) didn't match Pod's node affinity/selector, 3 Insufficient cpu, 7 Insufficient nvidia.com/gpu ... 7 No preemption victims found". So the wait is for a free L40/L40S, not a manifest error. Stage 2's training pods waited about 7 h for the same cards (recalled from stage 2's ledger).
- The planning lead told (their 2-h Pending request). Jobs left as they are; nothing changed.

## 2026-12-01 [agent, vis-experiment] capacity read for the planning lead (read-only; no Job changed)

- Asked by the planning lead (the user asked whether it is time for paid compute). The three pods still Pending at 02:33Z.
- **Public Prometheus, 02:33Z, us-west, driver 615** (allocatable minus requests of Running/Pending/Unknown pods; init containers not counted, so it overstates free room): no open node has a free 48 GB-plus card and 2 free CPUs. A40: `bak-hpc1.csub.edu` 2 of 8 free, 0.6 CPU free; `k8s-usra-01` 0 of 2. RTX A6000: `k8s-a6000-01.csus.edu` 3 of 8 free, 1.5 CPU; `nrp-01.csumb.edu` 1 of 8, 1.1 CPU; `cenic-nrp1.hpc.cpp.edu` 4 of 4 free but taint `nautilus.io/testing=true:NoSchedule`. H100 (exp-19-09 to 12), A100 80GB (open nodes), Quadro RTX 8000: 0 free. RTX PRO 6000 Blackwell and H200: free only on `nautilus.io/reservation` nodes. A40 and A6000 are advertised as named resources (`nvidia_com_a40`, `nvidia_com_rtxa6000`), so a Job requesting `nvidia.com/gpu` never lands there.
- **Nodes matching our rule:** open `rci-tide-gpu-01` to `06` (L40, 23 cards) and `bak-hpc2.csub.edu` (L40S, 4): all 27 cards requested. `rci-tide-gpu-07` to `17` (L40) carry `nautilus.io/reservation=csu-tide:NoSchedule`.
- **Against stage 2's second try** (2026-11-20, 7.4 to 7.7 h queue): same node rule and 2 CPU / 2400m. Difference: `dinov3` and `c-radiov4` request 40Gi / 48Gi (stage 2's render after `ebabfd1`); stage 2's single-encoder second try ran at 32Gi / 38Gi. `none` 32Gi / 38Gi as stage 2. The matching L40 nodes have 225 to 387Gi free, so memory is not what blocks; the GPU is.
- Step time of this model has been measured only on L40 (stage 2) and in stage 1's L40S sizing; on A40 / A6000 it is not measured.

## 2026-12-01 [agent, vis-experiment] afm-dinov3-s0 started; first-minutes check passes

- **Session gap:** this session was down from about 03:00 to 03:28 UTC; the planning lead reopened it at the user's word. The blocking watcher died with it, and the session scratchpad (with the old worktree) was cleared; a fresh worktree from `origin/main` (`fe1d7ba`) was made. While restoring it, `git worktree prune` also dropped the stale record of one hear-lab scratchpad worktree whose folder was already gone (metadata only; branch `hear-lab-claude-md-compute` untouched).
- **Start (verified, kubectl):** pod `stacking-encoders-afm-train-dinov3-s0-md5n8` created 2026-11-30T22:23:26Z, scheduled 03:08:12Z on `rci-tide-gpu-01.sdsu.edu`, container started 2026-12-01T03:09:51Z (queue 4.77 h), 0 restarts. `none` and `c-radiov4` still Pending at 03:29Z. The design is locked from this start.
- **First-minutes check (verified, pod log read 03:28Z, about 16 min in; Prometheus 03:29Z):**
  - `CARD NVIDIA L40 -> --ckpt-every 500`; `MODE: fresh`; 7 `/src` and 4 Wan `: OK` lines; `PVC free: 896 GiB`. Phases: setup 03:09:51, stage-wan 03:10:19, train 03:12:08.
  - FLAGS (this run): `python /src/pretrained_train.py --feats /mnt/proxy/feats --suites libero_spatial,libero_object,libero_goal,libero_10 --t5 /mnt/proxy/feats/t5 --config dinov3 --seed 0 --wan-dir /work/wan/Wan2.2-TI2V-5B --micro-batch 8 --first-batch-report --action-mask first_frame --ckpt-every 500 --out /mnt/runs/runs/afm-dinov3-s0`
  - FLAGS (stage 2 `pairings-dinov3-s0`, saved log): the same except no `--action-mask first_frame` and out `/mnt/runs/runs/pairings-dinov3-s0`.
  - Micro-batch fit: `peak_reserved_bytes` 39,113,981,952 (36.4 GiB) from step 1, under 0.9 x the L40's 48 GB; `[gpu]` 37,839 MiB used. Pass.
  - `[projection] after 20 steps: 6.102 s/step ... full run of 21696 steps = 36.77 h`, against the 63 h cap. Pass. (Stage 2 dinov3: 6.072 s/step, 36.60 h.)
  - Data wait: 16.08 s at step 0 (startup), then 0.001 to 0.018 s per step against about 6 s; ratio under 0.01. Pass.
  - GPU: 24 `[gpu]` samples 03:16:51 to 03:28:21, mean 81.4%; mostly 92 to 100% with a 0% sample about every 3 min. Stage 2 dinov3's train mean was 80.3%. Above the 40% rule.
  - Host memory (Prometheus, main container): RSS 23.54 GiB, working set 29.13 GiB (max 30.63 GiB over 20 min), against 40Gi request / 48Gi limit. CPU 1.13 cores (10-min rate) of 2. Pass.
  - Checkpoint write time: not yet (first write at step 500, about 52 min in).
- **`[first batch]` loss at start beside stage 2 `pairings-dinov3-s0` (same initial model; the mask has no weights):** vae 2.5724155008792877 and dinov3 1.6089568175375462, both bit-equal to stage 2; predict_zero bit-equal in every term; action 1.9604345336556435 here against 1.957844264805317 in stage 2, total 6.141806781291962 against 6.13921657204628. Only the action term moves, as expected when only the action rows of the mask change. Step 0 loss 6.14201 (stage 2: 6.13911).
- **Ledger:** start row added (ended_utc and run_h at the end).
- **Watcher:** one blocking watcher on the two Pending pods restarted.

## 2026-12-01 [agent, vis-experiment] afm-dinov3-s0 checkpoint writes (the last item of its first-minutes check)

- Pod log read 05:43Z (verified): `[ckpt] step 500 written to /mnt/runs/runs/afm-dinov3-s0/ckpt.pt in 37.8s`; `[projection] with checkpoint writes: ... 6.247 s/step over 499 steps; full run of 21696 steps = 37.65 h compute + 43 writes x 37.8 s = 38.10 h` (stage 2 dinov3: 38.8 s, 37.77 h); step 1000 written in 35.1 s. 0 restarts. Under the 63 h cap. `none` and `c-radiov4` still Pending at 05:43Z.

## 2026-12-01 [agent, vis-experiment] afm-c-radiov4-s0 started; first-minutes check passes; watcher fault

- **Start (verified, kubectl):** pod `stacking-encoders-afm-train-c-radiov4-s0-hpsjl` created 2026-11-30T22:23:26Z, scheduled 09:26:11Z on `rci-tide-gpu-05.sdsu.edu`, container started 2026-12-01T09:27:46Z (queue 11.07 h), 0 restarts. `none` still Pending at 10:06Z (11.7 h).
- **Watcher fault:** the blocking watcher did not end on this start (it printed the pod Running in its last block and "no change"). Cause, tested at 10:06Z: the shell's `grep` wrapper returns no match for `grep -qv ' Pending$'` on piped input where `/usr/bin/grep` matches. So the start was found at 10:06Z, 40 min late; the check below was read then. The next watcher uses `/usr/bin/grep`.
- **First-minutes check (verified, pod log read 10:06Z, about 37 min in; Prometheus 10:06Z):**
  - `CARD NVIDIA L40 -> --ckpt-every 500`; `MODE: fresh`; 7 `/src` and 4 Wan `: OK`; `PVC free: 877 GiB`. Phases: setup 09:27:46, stage-wan 09:28:11, train 09:29:33.
  - FLAGS (this run): `... --config c-radiov4 --seed 0 --wan-dir /work/wan/Wan2.2-TI2V-5B --micro-batch 8 --first-batch-report --action-mask first_frame --ckpt-every 500 --out /mnt/runs/runs/afm-c-radiov4-s0`; stage 2 `pairings-c-radiov4-s0` (saved log): the same except no `--action-mask first_frame` and its own out folder.
  - Micro-batch fit: `peak_reserved_bytes` 39,095,107,584 (36.4 GiB) from step 1, under 0.9 x 48 GB; `[gpu]` 37,821 MiB. Pass.
  - `[projection] after 20 steps: 6.211 s/step ... full run = 37.43 h` against the 63 h cap (stage 2 c-radiov4: 6.319 s/step, 38.08 h). Pass.
  - Data wait: 12.06 s at step 0 (startup), then about 0.001 s per step. Pass.
  - GPU: 71 `[gpu]` samples from 09:31, mean 69.9% (0% about every 3 min, as in dinov3); stage 2 c-radiov4 train mean 79.1%.
  - Host memory (Prometheus, main container): RSS 24.64 GiB, working set 30.35 GiB (max 33.90 GiB over 40 min) against 40Gi / 48Gi; CPU 1.18 cores of 2. Pass.
  - Checkpoint write: first at step 500, not yet.
- **`[first batch]` loss at start beside stage 2 `pairings-c-radiov4-s0` (same initial model):** vae 2.9412795081734657 and c-radiov4 1.916622519493103 bit-equal; predict_zero bit-equal in every term; action 1.6404903009533882 here against 1.7454480156302452, total 6.498392343521118 against 6.603350102901459. Only the action term moves, as with dinov3.
- **Ledger:** start row added.
- **Watcher (10:17Z):** the replacement watcher ended at once on a pattern of mine that left out the pod-name suffix (a false "changed"; no pod had changed). Fixed and tested on the live pod list (3 when nothing changed, 2 with a faked start), then restarted. The grep diagnosis above re-tested on the live list: the wrapper `grep -qv` gives no match, `/usr/bin/grep` matches.

## 2026-12-01 [agent, vis-experiment] afm-c-radiov4-s0 checkpoint writes; status 12:08Z

- Pod log read 12:08Z (verified): `[ckpt] step 500 written to /mnt/runs/runs/afm-c-radiov4-s0/ckpt.pt in 39.3s`; `[projection] with checkpoint writes: ... 6.338 s/step over 499 steps; full run = 38.19 h compute + 43 writes x 39.3 s = 38.66 h` (stage 2 c-radiov4: 38.83 h); step 1000 in 37.4 s. Under the 63 h cap. dinov3 at step 5000. `none` still Pending (13.7 h).

## 2026-12-01 [agent, vis-experiment] read-only answer to the lead: what afm-none-s0 would need on a rented L40 (nothing prepared)

- **Reads (verified, `ceph.dir.rbytes` read through `kubectl exec` in the running dinov3 pod, 12:09Z; code: `config_sources("none") = []`, `VAE_DIRS = ("vae", "vae_b")`):** `/mnt/proxy/feats/meta` 0.02 GB, `feats/vae` 13.53 GB, `feats/vae_b` 17.82 GB, `feats/t5` 1.63 GB (whole folder; training uses part of it), Wan 2.2 TI2V-5B shards 00001 (9.83 GB) and 00003 (0.18 GB) plus index and config (the job stages only these). Total about 43.0 GB, against 757.74 GB for all of `feats`.
- **Back:** `model.pt` (stage 1 none's size not re-read; stage 2 single-encoder model.pt 6.84 GB) and `config.json` must land in `/mnt/runs/runs/afm-none-s0/` for the clean-eval pod, which checks the rendered sha256 and `"action_mask": "first_frame"`.
- **Copy speed:** off-cluster transfer unmeasured. On-cluster CephFS reads measured: 82 to 88 MB/s (one CPU pod, 16 threads, cache checks 2026-11-18/19), 174 MB/s with 8 threads (read bench, 2026-10). No tested path off the cluster exists (kubectl cp via the Mac, a private HF repo, or NRP S3 would each be first-time).
- **Other inputs:** the 7 `/src` files at `92edabc` (sha256-pinned), `setup_env.sh` pip pins and FastWAM `7faa711` from GitHub (public), the image `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime` (CUDA 12.8 needs driver 570 or later; ours run on driver 615). Wan weights could come straight from the public HF repo with the pinned sha256. Training `none` needs no HF token or other secret.
- **PodScheduled (12:10Z):** "0/536 nodes are available: 1 Insufficient memory, 226 untolerated taint(s), 24 unschedulable, 279 didn't match affinity, 4 Insufficient cpu, 7 Insufficient nvidia.com/gpu". Prometheus: all 27 matching cards are held (2 by our runs); several other namespaces' pods on those nodes started 0.1 to 3 h ago, so cards turn over, but nothing read predicts when ours gets one.

## 2026-12-01 [agent, vis-experiment] afm-none-s0 moves to a rented Vast.ai L40S (user's own account); rental and copy-up started

- **Decisions (the user, this window):** Modal (PR #115, merged, unused; nothing created on Modal; the user's afm-copy Modal token expires 2026-12-04) replaced by Vast.ai on the user's own account, not HEAR Lab's ("don't use the HEAR lab's credits"). Prices read 18:27 to 18:31Z: Modal L40S $1.95/h (about $61, about $31 after credits), Runpod secure L40S $1.09/h (L40S community out of stock), Vast L40S from $0.501/h incl. 200 GB. Vast path: PR #116 (Opus reviewer 2 MUST-FIX + Codex 1 MUST-FIX, all fixed and re-checked), merged by the lead as 6ce7ce7.
- **Account (verified 18:44Z):** `HOME=~/.vastai-vislab vastai show user`: username "VIS Lab", credit 25.0 (the CLI's default home still answers "HEAR Lab", untouched). The user signed in with two-factor in that separate home.
- **Offer change (Ontario to Japan):** offer 58400682 (L40S, Ontario CA, $0.501/h incl. 200 GB, read 18:31Z and named in the PR #116 report) was no longer listed at the 18:44Z re-read with the user's key; the cheapest L40S then was Japan at $0.637/h (the L40s in Vietnam were $0.559/h but slower: stage 1's L40 step time 5.036 s gives about 31.5 h, about $17.6). Projection for this instance: 26 h (24.2 h compute at stage 1's L40S 4.018 s/step + about 1.8 h of setup, copy in, checkpoint writes and copy out) x $0.637 = $16.56, + bandwidth (43 GB in + about 27 GB out at $0.67/TB) about $0.05: about $16.6. Stop and ask above $20 stands; the first-minutes report gives the projected total.
- **Go:** the user's "go for it" (18:45Z) to my line "renting offer 24964705 at $0.637/hour (about $16.50 in total), the cluster copy-up job with its temporary SSH key, and the copy-back job at the end"; 24964705 was gone at rent time; the user's "yes" (18:49Z) to the same-price offer 24964748 in the same place.
- **Rental (verified, vastai show instances):** instance 63556513, offer 24964748, created 18:49:55Z; L40S 46,068 MiB, driver 610.57.04, Japan (JP), machine 39312, host 269862, Xeon Gold 6430 (32 effective cores), 253 GB memory limit, 200 GB disk (Samsung NVMe), Ubuntu 22.04, image pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime, on demand (is_bid false), $0.637/h ($0.60 GPU + $0.037 disk), bandwidth $0.67/TB each way. Direct SSH 61.206.39.5:20110; host key pinned (~/.ssh/vis-afm-vast.known_hosts).
- **Instance checks (verified 19:00Z):** /opt/conda/bin/python, torch 2.7.1+cu128, CUDA 12.8, GPU visible (via /root/image-env.sh from the onstart line); / 200 GB free; /dev/shm 62 GB. The 7 /src files from 92edabc: sha256 equal to the Job's pins. job-script.sh sha256 26ac5491... = the live Nautilus Job's args[0] (kubectl jsonpath, 18:41Z); job-env.sh 17a9ba65...; run_with_retries.sh 1f2e7cb4...; same on the instance.
- **Copy-up:** Secret stacking-encoders-afm-vast-ssh (one-purpose key + known_hosts) and Job stacking-encoders-afm-vast-copy-up (jobs/rendered/job-vast-copy-up.yaml) created 19:01:30Z after a server dry run; pod scheduled on pas.losa2.net.internet2.edu. Nautilus none Job still Pending (20 h), not yet suspended (RUN-vast step 7).

## 2026-12-01 [agent, vis-experiment] Vast instance 63556513 (Japan) destroyed: its link delivered about 2 MB/s; copy never finished; nothing trained

- **Copy-up 1** (Job stacking-encoders-afm-vast-copy-up, pod lqg6p on pas.losa2.net.internet2.edu, created 19:01:30Z, started 19:04:05Z): hashed 3,313 files / 43,011,430,100 bytes in 586 s, Wan pins OK, then one tar|ssh stream: about 2.4 MB/s at 20:17Z (instance-side du), falling to near zero about 20:40Z (lead, Prometheus); 10.92 GB on the instance at 20:53Z. Waited for the user's answer (asked 20:18Z); log saved to results/vast/copy-up-1.log (no key text), Job deleted 22:18Z.
- **Copy-up 2** (the user's "yes parallel copy", about 22:17Z; jobs/job-vast-copy-up2.yaml, 8 parallel streams, only missing or short files; pod qkbsz on prp-gpu-2.t2.ucsd.edu, created 22:18:21Z, started 22:28:10Z after the image pull): re-hashed in 690 s; 2,106 files already there, 1,208 files / 31,978,222,745 bytes to send; combined rate 0.18 MB/s (22:47 to 22:50Z).
- **Cause (verified 22:51Z):** from the instance, the PyTorch CDN downloaded at 1.7 MB/s (34.7 MB in 20 s) and huggingface.co did not answer in 25 s; Vast listed 352 Mbps down for this host. The host's link, not Nautilus or the stream count.
- **Destroyed** on the user's "destroy the japan machine": `vastai destroy instance 63556513` at 22:59:20Z (the first call without -y aborted at its prompt), `show instances` empty after. Secret stacking-encoders-afm-vast-ssh deleted 22:58Z (verified NotFound), Job copy-up2 deleted after its log was saved (results/vast/copy-up-2.log, no key text). Rental 18:49:55 to 22:59:20Z = 4.16 h x $0.637 = about $2.65 + bandwidth under $0.01 (estimate); credit 25.0 before, 22.35035848 read 23:00Z (Vast settles charges over time; final figure to be read again).
- No training ran; the Nautilus none Job is untouched (Pending, never suspended). Next: the user chooses UK Vast (lead), Modal (mine) or waiting; RUN-vast now has a link test before any copy (branch afm-vast-linktest, 48e83c9, PR to follow).

## 2026-12-01/02 [agent, vis-experiment] afm-none-s0 on a rented UK Vast L40S: link test, copy, start, first-minutes check

- **Go:** the user's "go for uk vast" (about 23:00Z; they will top up the Vast credit after the start). Instance 63587728, offer 48510582, created 23:01:27Z: L40S 46,068 MiB, driver 595.71.05 (CUDA 13.2), United Kingdom (machine 146191, host 466982), AMD EPYC 7402P (48 threads visible, 16 effective cores), 146 GB memory limit, 200 GB disk, Ubuntu 22.04, image pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime, on demand, $0.882/h incl. disk, bandwidth $4/TB in, $6.67/TB out. Direct SSH 194.69.165.2:50267, host key pinned (~/.ssh/vis-afm-vast-uk.known_hosts).
- **Link test (RUN-vast step 4b, verified 23:04Z):** PyTorch CDN 40.2 MB/s (1,039,389,795 B in 25.9 s), huggingface.co 125 MB/s. Pass (bar about 20 MB/s). Torch 2.7.1+cu128, CUDA 12.8, GPU visible; /src 7 files and job-script.sh / job-env.sh / run_with_retries.sh sha256 as on the Japan instance (pins equal).
- **Copy (verified):** Secret + Job stacking-encoders-afm-vast-copy-up-uk (copy-up2 rendered for this host; PR #121, Opus review: no MUST-FIX) created 23:05:38Z on pas.reno.net.internet2.edu; hashing 1,108 s and the Wan pin check about 9 min on that node's slow CephFS reads; 8 streams sent all 3,313 files (43,011,430,100 B) in 1,361 s, 60.9 MB/s combined measured on the instance at 23:37 to 23:38Z; instance check 185 s: "INSTANCE CHECK: every file OK", "INSTANCE FILES: 3313", "=== BYTE CHECK PASSED: 3313 files, every sha256 equal" (00:02:32Z). Secret deleted at once (00:03Z), log saved (results/vast/copy-up-uk.log, no key text), Job deleted. Ledger rows for the three copy pods.
- **Race and launch:** the Nautilus none pod still Pending at 00:03Z (25 h); Job stacking-encoders-afm-train-none-s0 suspended 00:03:13Z (spec.suspend true, its pod gone); kept suspended until the first checkpoint write is seen, then deleted. Launched `run_with_retries.sh` 00:03:20Z (attempt 1).
- **First-minutes check (verified, /root/afm/attempt-1.log and /mnt/proxy/logs/afm-none-s0-20261202-000320.log, read 00:13Z):** banner and env as the Job; 7 /src ": OK"; `CARD NVIDIA L40S -> --ckpt-every 700`; `MODE: fresh`; 4 Wan ": OK" (staging + sha256 48 s); FLAGS `... --config none --seed 0 --wan-dir /work/wan/Wan2.2-TI2V-5B --micro-batch 8 --first-batch-report --action-mask first_frame --ckpt-every 700 --out /mnt/runs/runs/afm-none-s0`, the same as stage 1's none sanity FLAGS line except `--action-mask first_frame`, `--ckpt-every 700` and the out folder (that line had `--max-steps 20`, `/work/out/first-batch`). 1,712 episodes, 277,713 frames, 40 tasks, in_dim 48; load 231 loaded, 226 derived, 6 fresh, max |diff| 0.
  - Fit: peak_reserved_bytes 38,470,156,288 (35.8 GiB) from step 1, under 0.9 x 46,068 MiB; [gpu] 37,221 MiB. Pass.
  - Speed: `[projection] after 20 steps: 3.975 s/step ... full run of 21696 steps = 23.96 h` (stage 1 Nautilus L40S 4.018 s/step). Pass.
  - Data wait 1.32 s at step 0, then 3e-05 to 8e-05 s per step. Pass.
  - GPU: [gpu] samples 99 to 100% from 00:06Z. Host: trainer RSS 9.5 GiB, CPU 1.01 cores (ps, 00:13Z). Pass.
  - Checkpoint write: first at step 700 (about 00:50Z), not yet.
  - `[first batch]` against stage 1's none sanity (c0ad302, Nautilus L40, driver 615, default mask): predict_zero bit-equal in every term (2.8983758091926575, 1.7385327741503716, 1.159843023866415); vae 3.0033286660909653 against 3.0036653131246567 (not bit-equal; different card, driver and commit; cause not tested); action 1.6477597206830978 against 1.6651545353233814 (the mask moves it).
- **Price:** Japan instance about $2.65 (destroyed). UK: 23.96 h compute + 30 writes + about 1.2 h before the start + about 0.5 h copy-back = about 26 h x $0.882 = about $22.9 + bandwidth about $0.35; about $26 for afm-none-s0 on Vast in all, under the lead's about $28 line. Credit 22.35 at the start runs out about 25 h after 23:01Z, so the user must top up before about 2026-12-03 00:00Z.

## 2026-12-02 [agent, vis-experiment] afm-none-s0 on Vast: first checkpoint; Nautilus none Job deleted; credit topped up

- **Checkpoint (verified, the instance's full log, read 01:32Z):** `[ckpt] step 700 written to /mnt/runs/runs/afm-none-s0/ckpt.pt in 51.1s`; `[projection] with checkpoint writes: ... 3.999 s/step over 699 steps; full run of 21696 steps = 24.10 h compute + 30 writes x 51.1 s = 24.53 h`. ckpt.pt 20,173,391,841 bytes. Step 1,299 at 01:32Z. Expected end about 2026-12-03 00:36Z.
- **Launch session:** the SSH session that started the wrapper stayed open and dropped at 00:31:58Z (exit 255); training was not affected (nohup; trainer and logs advancing at 00:32Z, step 415).
- **Race closed:** Nautilus Job stacking-encoders-afm-train-none-s0 (suspended since 00:03:13Z, its pod never scheduled in 25.7 h) deleted 01:32:39Z (verified NotFound). Ledger row added. The Vast run won.
- **Credit:** the user added $5 (about 00:15Z); `show user` credit 24.99 at 01:32Z, about 28 h at $0.882/h, past the expected end and copy-back.
- **Watcher:** the first watcher's checkpoint trigger never fired (my pattern; it kept printing the line) and was stopped at 01:32Z; a replacement watches attempts and the log tail every 20 min.

## 2026-12-02 01:35Z [agent, vis-experiment] Handoff: what runs and what is next

- **Running:** Vast instance 63587728 (UK, user's "VIS Lab" account) trains afm-none-s0, expected end about 2026-12-03 00:36Z. Vast CLI: `HOME=~/.vastai-vislab vastai ...` (never the default home: HEAR Lab). SSH: `ssh -i ~/.ssh/vis-afm-vast -p 50267 -o UserKnownHostsFile=~/.ssh/vis-afm-vast-uk.known_hosts -o StrictHostKeyChecking=yes root@194.69.165.2`. Progress: /root/afm/attempts.log, /mnt/proxy/logs/afm-none-s0-20261202-000320.log. Nautilus: afm-train-dinov3-s0 (end about 2026-12-02 17:00Z) and afm-train-c-radiov4-s0 (end about 2026-12-03 00:10Z).
- **At each Nautilus end:** === MODEL sha256, logs to results (main checkout, gitignored), /usr/bin/grep scan for hf_, ledger ended_utc and run_h, delete the Job, tell the lead.
- **At the Vast end (vast/RUN-vast.md step 10; the user's go already covers it):** "=== MODEL <sha>" and "=== exit 0" in attempts/attempt-1.log; check runs-volume space; Secret (key + ~/.ssh/vis-afm-vast-uk.known_hosts); render jobs/job-vast-copy-back.yaml with VAST_HOST 194.69.165.2, VAST_PORT 50267, EXPECT_MODEL_SHA; it brings ckpt.pt too; pass "=== COPY-BACK PASSED"; delete the Secret at once; save and scan its log; delete the Job; copy /mnt/proxy/logs and /root/afm/*.log from the instance to results/vast/instance-logs; `vastai destroy instance 63587728 -y`; show instances empty; read credit; LOG actual dollars; delete ~/.ssh/vis-afm-vast*; tell the lead. Copy-back is the slow-link risk: if under about 20 MB/s, say so; never destroy before the files are on Nautilus and checked.
- **Then:** ConfigMap stacking-afm-train-src delete when all three are done; evaluation ConfigMap and clean eval seed 41 for the three (each eval Job needs the user's go). PR #121 (copy-up2 + link test) open: 3 SHOULDs to fix (print failing files and delete them before a rerun; RUN step 6 names copy-up2; the rendered copy points at the Japan host).

## 2026-12-02 17:45Z [agent, vis-experiment] afm-dinov3-s0 done on Nautilus

- **End (verified, kubectl logs):** pod stacking-encoders-afm-train-dinov3-s0-md5n8 (L40, rci-tide-gpu-01.sdsu.edu) Succeeded, exit 0 at 2026-12-02T17:34:53Z; last step 21695; `=== MODEL dc682eb3b36fdb0c6e73da05c6a3975d06af7006c7ed067596ac7af60c3f0474  /mnt/runs/runs/afm-dinov3-s0/model.pt`, `=== exit 0`. Run 38.42 h after a 4.77 h queue (ledger row filled).
- **Logs:** results/train-logs/afm-dinov3-s0.log in the main checkout (16,725 lines; /usr/bin/grep for hf_ and PRIVATE KEY: none). Job deleted 17:45Z.
- **Still running:** afm-c-radiov4-s0 on Nautilus (step 17,900 at 17:45Z, end about 2026-12-03 01:00Z); afm-none-s0 on the Vast machine (attempt 1, step 15,700 at 17:45Z, end about 2026-12-03 00:30Z). Vast credit 19.84 at 07:23Z, enough for the rest and the copy-back.

## 2026-12-03 01:35Z [agent, vis-experiment] afm-none-s0 done on Vast, copied back, instance destroyed; afm-c-radiov4-s0 done on Nautilus

- **none on Vast (verified, /root/afm on instance 63587728):** attempt 1 only, `=== attempt 1 exit 0 Thu Dec  3 00:29:27 UTC 2026`; `=== MODEL 921a640297d3661c5577492f91d7f4b0d7bcf9fd6e326819932a7686bcb3824a  /mnt/runs/runs/afm-none-s0/model.pt`. model.pt 6,724,568,202 B; ckpt.pt 20,173,391,841 B (last write 2026-12-02 23:42Z).
- **Copy-back (verified):** Secret stacking-encoders-afm-vast-ssh created 00:37:58Z; Job stacking-encoders-afm-vast-copy-back (rendered with VAST_HOST 194.69.165.2, VAST_PORT 50267, EXPECT_MODEL_SHA above; server dry run OK) on rci-nrp-cpu-03.sdsu.edu, container 00:39:50Z to 01:31:23Z. Every file's sha256 checked (`model.pt: OK` and the rest), `action_mask first_frame config none seed 0`, `=== COPY-BACK PASSED Thu Dec  3 01:31:23 UTC 2026`. /mnt/runs/runs/afm-none-s0 now holds model.pt, ckpt.pt, config.json, first-batch.json, history.jsonl, load.json, train.json. Runs volume had 858G free before. Secret deleted 01:31Z (right after the pass); log saved to results/vast/copy-back.log (no key text, /usr/bin/grep); Job deleted 01:33Z. Ledger row added.
- **Instance logs:** /mnt/proxy/logs and /root/afm copied to results/vast/instance-logs (6.0 MB; scanned, no key text).
- **Destroyed:** `vastai destroy instance 63587728 -y` 01:33Z; `show instances` returns []. ~/.ssh/vis-afm-vast* deleted.
- **Cost (verified from credit reads):** credit 22.35 at the UK start + $5 top-up = 27.35; 3.65 after destroy, so the UK instance cost $23.70 (about 26.5 h at $0.882/h plus bandwidth). With the Japan instance (about $2.65) afm-none-s0 cost about $26.35 on Vast, against the estimate of about $26 and the lead's $28 line.
- **c-radiov4 on Nautilus:** Job stacking-encoders-afm-train-c-radiov4-s0 Complete at 2026-12-03T01:11:01Z (Job completionTime, succeeded 1). Its pod was already gone when read at 01:33Z, so kubectl logs and the `=== MODEL` line could not be read; the training log is on the proxy volume (/mnt/proxy/logs/afm-c-radiov4-s0-*.log) and must be read from the next pod that mounts it (the eval Job) before evaluation. Ledger: run 39.72 h after an 11.07 h queue. Job deleted 01:34Z.
- **Cleanup:** all three trainings are done, so ConfigMap stacking-encoders-afm-train-src deleted 01:34Z.
- **Next:** read c-radiov4's MODEL sha from its volume log; evaluation ConfigMap and clean eval seed 41 for none, dinov3, c-radiov4 (each eval Job needs the user's go). The user paused new work on 2026-12-02 23:13Z.

## 2026-12-03T03:30Z [agent, vis-experiment] Clean evaluation submit: none, evaluation seed 41

- User's go in the vis-experiment window ("yeah test it now", after being told the next step is the clean LIBERO evaluation and each evaluation Job needs a go). Read as the go for this one Job, the first of the nine (seed 41 first; PLAN "Evaluation").
- Submitting (test-set use, logged before any outcome): checkpoint /mnt/runs/runs/afm-none-s0/model.pt, sha256 921a640297d3661c5577492f91d7f4b0d7bcf9fd6e326819932a7686bcb3824a (=== MODEL line, verified again by the copy-back Job), evaluation seed 41, Job stacking-encoders-afm-clean-none-s0-e41, 4 L4 shards, parallel 4, try 1.
- RUN.md clean step 1 (verified): from 2a9c058 to C = 92edabcb the ten unchanged eval keys diff empty; proxy_wam.py is the switch only (23+/7-); env bundle key 9182f8131559. ConfigMap stacking-encoders-afm-eval-src created from C's 11 keys.
- Render: jobs/render.sh clean none 41 --model-sha 921a6402... --commit C: cap 16,800 s, pod 19,200 s, Job 151,200 s; 11 pinned hashes; no FILL_ left; no HF token for none.
- GPUs held by our pods before submit: 0 (+4 = 4, under the 8 gate).

## 2026-12-03T03:45Z [agent, vis-experiment] Clean evaluation submit: dinov3, evaluation seed 41

- User's go in this window ("go for it", answering "go for dinov3 and c-radiov4 seed 41"). Covers this Job and the c-radiov4 seed 41 Job.
- Submitting (test-set use, logged before any outcome): checkpoint /mnt/runs/runs/afm-dinov3-s0/model.pt, sha256 dc682eb3b36fdb0c6e73da05c6a3975d06af7006c7ed067596ac7af60c3f0474 (=== MODEL line, LOG 2026-12-02), evaluation seed 41, Job stacking-encoders-afm-clean-dinov3-s0-e41, 4 L4 shards at parallel 2 (none e41 holds 4, c-radiov4 e41 will hold 2: 8 at most), try 1. Render: cap 24,900 s, pod 27,000 s, Job 180,000 s; 11 pinned hashes; HF token Secret mounted.
- c-radiov4 e41: its === MODEL line is still to be read from /mnt/proxy/logs (its pod was gone before logs were read); rendered and submitted once read.

## 2026-12-03T06:53Z [agent, vis-experiment] Hand-off: seed 41 evaluations queued

- At 2026-12-03T06:53Z all six pods are still Pending (no free L4, "Insufficient nvidia.com/gpu"): none e41 (4 shards, created 03:30:40Z) and dinov3 e41 (2 at a time, created 03:45:31Z).
- **Next:** as soon as one shard is Running, `kubectl exec` into it, read `=== MODEL` from /mnt/proxy/logs/afm-c-radiov4-s0-*.log, then render c-radiov4 e41 with `--parallel 2` and that sha, log the submit here, then submit it. The user's go ("go for it", about 03:45Z) already covers this one Job. Then, per Job at its end: records coverage, logs to results/, ledger rows, delete. Report seed 41 to the lead. Seeds 42 and 43 each need a new go.
- Our GPUs when all three run: 4 + 2 + 2 = 8 (the gate).

## 2026-12-03T19:05Z [agent, vis-experiment] Clean evaluation seed 41 done for none and dinov3; collected, ledger, Jobs deleted

- **Jobs (verified, kubectl):** stacking-encoders-afm-clean-none-s0-e41 and stacking-encoders-afm-clean-dinov3-s0-e41 both Complete 4/4; all 8 pods exit 0, try 1, no retries. Pods 1.05 to 1.19 h each on L4 (nautilus-it-gpu05/06.fullerton.edu) after 1.44 to 10.50 h queues; 8 ledger rows added (times from kubectl get pod). GPU means per shard 74.4 to 85.9% ([gpu-summary] all).
- **Pins (verified, pod logs):** none `=== MODEL 921a6402...24a`, dinov3 `=== MODEL dc682eb3...474`, each equal to the rendered pin.
- **Coverage (verified):** 2,000 of 2,000 records per checkpoint, 2,000 unique (suite, episode, instruction) keys, all records config/eval_seed 41/clean50 as expected; no .errors.jsonl in any shard; the sha256 of each records body re-computed on the Mac equals the pod's `=== FILE` line (8 of 8). No reruns needed.
- **B_41 (verified, four-suite average, 500 per suite):**
  - none: 91.70 (1,834/2,000); libero_10 82.8, goal 92.0, object 99.6, spatial 92.4.
  - dinov3: 92.80 (1,856/2,000); libero_10 85.0, goal 95.6, object 99.2, spatial 91.4.
- **Arithmetic (PLAN "Statistic"):** D_41(dinov3) = 91.70 - 92.80 = -1.10. R(dinov3) = 92.80 - 85.7 = +7.10. none moved 92.55 -> 91.70 against its stage 2 joint-mask seed 41 pass (-0.85).
- **Validity gate:** defined on S(none), the mean of three passes, so not read yet. On seed 41 alone B_41(none) = 91.70 is at or above 90.0 (provisional, one pass).
- **Logs:** results/clean-e41/ in the main checkout (8 pod logs with the records; /usr/bin/grep for hf_ tokens and PRIVATE KEY: none). Jobs deleted 19:03Z; `get jobs,pods -l experiment=stacking-afm` returns nothing.
- **c-radiov4 e41 not submitted:** no shard was caught Running to read its `=== MODEL` line from /mnt/proxy/logs/afm-c-radiov4-s0-*.log. Reading it now needs a new small pod that mounts the volume, a new cluster object: asked the user in this window. The 03:45Z go covers the evaluation Job itself.
- **Next:** the c-radiov4 sha read (on the user's OK), then c-radiov4 e41. Seeds 42 and 43 need a new go each.

## 2026-12-03T19:10Z [agent, vis-experiment] c-radiov4 sha read; clean evaluation submits: c-radiov4 e41, and seeds 42 and 43 for all three

- **c-radiov4 sha (verified):** the user said "go read the C-RADIOv4 fingerprint" in this window. Bare pod stacking-encoders-afm-read-cr-sha (busybox:1.36, 100m CPU / 128Mi, no GPU, stacking-encoders-proxy mounted read-only; server dry run OK) on k8s-haosu-23.sdsc.optiputer.net, 19:04:38Z to 19:04:40Z, Succeeded. From /mnt/proxy/logs/afm-c-radiov4-s0-20261201-092746.log: `=== MODEL 04fb86cc0ba0fd6e7cc42ac44333f8a40a92f582190f874063c2c914f3a91357  /mnt/runs/runs/afm-c-radiov4-s0/model.pt`, then `=== exit 0`. Pod log in results/read-cr-sha.log; pod deleted; ledger row added.
- **Goes:** c-radiov4 e41 by the user's "go for it" (about 03:45Z). Seeds 42 and 43 by the user's "go for seeds 42 and 43 also" (this window, about 19:05Z), read as the six Jobs none, dinov3, c-radiov4 x seeds 42, 43 (PLAN "Evaluation": three passes per checkpoint).
- **Submitting (test-set use, logged before any outcome), 7 Jobs, each 4 L4 shards, try 1, commit C = 92edabcb56b63180b1a9292a742f556dac254219, ConfigMap stacking-encoders-afm-eval-src (created 2026-12-03T03:30:29Z):**
  - stacking-encoders-afm-clean-c-radiov4-s0-e41, parallel 2 (cap 25,200 s, pod 27,600 s, Job 183,600 s).
  - stacking-encoders-afm-clean-{none,dinov3,c-radiov4}-s0-e{42,43}, parallel 1 each.
  - Pins: none 921a6402...24a, dinov3 dc682eb3...474, c-radiov4 04fb86cc...357. Each render: no FILL_ left, 11 pinned hashes, HF token Secret only for the encoder configs, no tolerations or priority class.
- **GPU gate:** our GPUs held before submit 0; at most 2 + 6 x 1 = 8 at once (the 8 gate). Jobs open: 7 (under 20). With parallel 1, each seed 42/43 Job runs its shards one at a time; queue waits, not run time, set the end.

## 2026-12-03T23:01Z [agent, vis-experiment] LIBERO-Plus Jobs prepared (not submitted), by PR

- User's go in this window ("yeah go prepare that", answering "go prepare LIBERO-Plus" = build the Jobs and open the PR; submitting needs a separate go per Job). PLAN Amendments 2026-12-03 (the lead, PR #130).
- **New:** `jobs/job-lp-eval.template.yaml`, derived from stage 2's LIBERO-Plus template by exact replacements: Job name and labels, records under `rollouts/afm/<cfg>-s0/`, ConfigMap `stacking-encoders-afm-eval-src`, the mask guard (exit 13) as the clean template, banner. Stage 2's episode-list ConfigMap `stacking-encoders-pairings-lp-subset` is mounted read-only (exists, created 2026-11-19; the pod checks its sha256).
- `render.sh lp <cfg> --model-sha SHA --parallel P`: 16 shards, stage 2's arithmetic, LIBERO-Plus rates from stage 2's rendered Jobs (none 166, dinov3 140, c-radiov4 135; caps only). RUN.md "LIBERO-Plus" steps.
- **Rendered (verified):** `jobs/rendered/job-lp-{none,dinov3,c-radiov4}-s0.yaml` at C = 92edabcb56b63180b1a9292a742f556dac254219, parallel 3, 3, 2, the === MODEL pins of the clean Jobs. No FILL_ left, 11 pinned hashes, no tolerations or priorityClass, `kubectl apply --dry-run=client` OK. Body diff against stage 2's `job-lp-dinov3-s0.yaml`: only name, labels, parallelism, Job deadline, TAG, records folder, banner, ConfigMap name, the proxy_wam.py hash (the switch, as in the clean Jobs), the mask guard, commit, model pin and RUN_DIR.
- Nothing created on Nautilus. Submit after the nine clean passes, on the user's go per Job.
- Review (vis-planning, PR #131): no must-fix; S1 and S2 (template header comments on when to render and where the model pins come from) fixed as change items G and H; files re-rendered; this entry's stamp corrected from 23:05Z to the commit time.

## 2026-12-04T04:40Z [agent, vis-experiment] Clean evaluation seed 41 done for c-radiov4; collected, ledger, Job deleted

- **Job (verified, kubectl):** stacking-encoders-afm-clean-c-radiov4-s0-e41 Complete 4/4 at 2026-12-04T04:01:33Z; all 4 pods exit 0, try 1, MODE fresh, no retries; pin `04fb86cc...357` equal in every pod. Pods 1.01 to 1.21 h on L4 (nautilus-it-gpu05/06.fullerton.edu) after 0.49 to 5.83 h queues; 4 ledger rows. GPU means 77.0 to 88.1%.
- **Coverage (verified):** 2,000 of 2,000 records, 2,000 unique keys, all c-radiov4/41/clean50; no .errors.jsonl; records-body sha256 equal to the pods' `=== FILE` lines (4 of 4). No reruns.
- **B_41(c-radiov4) (verified):** 93.45 (1,869/2,000); libero_10 88.6, goal 92.2, object 100.0, spatial 93.0.
- **Arithmetic (PLAN "Statistic"):** D_41(c-radiov4) = 91.70 - 93.45 = -1.75. R(c-radiov4) = 93.45 - 76.65 = +16.80. No zone is read on seed 41 alone (S needs all three passes).
- **Logs:** results/clean-e41/ (4 more pod logs; /usr/bin/grep for hf_ tokens and PRIVATE KEY: none). Job deleted 04:40Z.
- **Other clean Jobs at 04:36Z:** c-radiov4 e42 2/4, none e42 1/4, dinov3 e42 1/4, none e43 2/4 (one shard Running in each of these four); c-radiov4 e43 and dinov3 e43 0/4, Pending.

## 2026-12-04T07:20Z [agent, vis-experiment] Clean evaluation seed 43 done for none; collected, ledger; Job kept until the lead's recount

- **Session:** new vis-experiment session (the old one closed). Cluster read at 06:45Z (kubectl, read-only): 13 of 24 seed 42/43 shards Succeeded, 6 Running, 5 not started, no failed pods, no retries; nothing of ours left to clean. The finished pods' logs and pod JSON were saved at once to results/clean-e42/ and results/clean-e43/ (protection against pod loss).
- **Job (verified, kubectl):** stacking-encoders-afm-clean-none-s0-e43 Complete 4/4; all 4 pods exit 0, try 1, restartCount 0; pin `921a6402...24a` in every pod. Pods 0.96 to 1.06 h on L4 (nautilus-it-gpu05/06.fullerton.edu) after 0.01 to 5.17 h queues; 4 ledger rows. GPU means 81.7 to 86.5% ([gpu-summary] all).
- **Coverage (verified):** 2,000 of 2,000 records, 2,000 unique (suite, episode, instruction) keys, all none/43/clean50; no .errors.jsonl; records-body sha256 equal to the pods' `=== FILE` lines (4 of 4). No reruns.
- **B_43(none) (verified, four-suite average, 500 per suite):** 88.60 (1,772/2,000); libero_10 78.8, goal 86.6, object 94.4, spatial 94.6.
- **Not read:** no zone and no validity-gate reading (S(none) needs seed 42 too).
- **Logs:** results/clean-e43/ in the main checkout (pod logs with the records + pod JSON; /usr/bin/grep for hf_ tokens and PRIVATE KEY: none). **Job kept** until the lead confirms the recount from results/ (lead's order, 2026-12-04), then deleted.
- **Also this session:** PR #121 review fixes pushed (e156f59), merged by the lead (a5d6831). The user asked to raise the direction's GPU gate to 16 ("yeah 16 is fine"); the lead is preparing the STANDARDS PR and a PLAN amendment so LIBERO-Plus need not wait for the nine clean passes. Nothing submitted.

## 2026-12-04T07:31Z [agent, vis-experiment] LIBERO-Plus submits: none, dinov3, c-radiov4 (test-set use, logged before any outcome)

- **Go:** the user's "go for the 3" in this window (answering the ask for a go per LIBERO-Plus Job for none, dinov3 and c-radiov4). Covers these three Jobs. Allowed before the nine clean passes finish by the mask PLAN amendment of 2026-12-04 (PR #143) and the 16-GPU gate (STANDARDS, PR #142), both merged at b8d2b14. Rule from that amendment: no LIBERO-Plus outcome is counted or reported before the lead confirms the nine clean passes are read; shards are collected and stored as they finish.
- **Checkpoints and pins:** /mnt/runs/runs/afm-none-s0/model.pt 921a640297d3661c5577492f91d7f4b0d7bcf9fd6e326819932a7686bcb3824a; /mnt/runs/runs/afm-dinov3-s0/model.pt dc682eb3b36fdb0c6e73da05c6a3975d06af7006c7ed067596ac7af60c3f0474; /mnt/runs/runs/afm-c-radiov4-s0/model.pt 04fb86cc0ba0fd6e7cc42ac44333f8a40a92f582190f874063c2c914f3a91357. Evaluation seeds 41, 42, 43; all 10,030 LIBERO-Plus episodes per seed (30,090 rollouts per checkpoint).
- **Jobs (rendered files on main from PR #131, unchanged):** stacking-encoders-afm-lp-none-s0 (16 Indexed shards, parallel 3, Job deadline 745,200 s), stacking-encoders-afm-lp-dinov3-s0 (16, parallel 3, 864,000 s), stacking-encoders-afm-lp-c-radiov4-s0 (16, parallel 2, 1,098,000 s); try 1; commit C = 92edabcb56b63180b1a9292a742f556dac254219; each pin present, no FILL_, no tolerations or priorityClass outside comments; server dry run OK for all three.
- **RUN step 2 (verified):** ConfigMap stacking-encoders-afm-eval-src (created 2026-12-03T03:30:29Z): all 11 keys sha256-equal to src/ at C. stacking-encoders-pairings-lp-subset exists (created 2026-11-19T18:52:21Z).
- **GPU gate:** our pods not finished before submit 5 (clean seed 42/43 shards, 1 GPU each); +8 = 13, under 16. Jobs open: 5 clean + 3 = 8 (under 20).
- **Next:** 15-minute GPU check on the first LIBERO-Plus pods; collect shards to results/lp/<cfg>-s0/ as they finish.

## 2026-12-04T07:35Z [agent, vis-experiment] Clean evaluation seed 42 done for none and c-radiov4; collected, ledger; Jobs kept until the lead's recount

- **Jobs (verified, kubectl):** stacking-encoders-afm-clean-none-s0-e42 and stacking-encoders-afm-clean-c-radiov4-s0-e42 Complete 4/4 (kubectl wait, 07:32Z); all 8 pods exit 0, try 1, restartCount 0; pins none `921a6402...24a`, c-radiov4 `04fb86cc...357` in every pod. Pods 1.01 to 1.36 h on L4 (nautilus-it-gpu05/06.fullerton.edu) after 0.09 to 6.94 h queues; 8 ledger rows. GPU means 76.3 to 87.6% ([gpu-summary] all).
- **Coverage (verified):** 2,000 of 2,000 records per checkpoint, 2,000 unique keys, all <cfg>/42/clean50; no .errors.jsonl; records-body sha256 equal to the pods' `=== FILE` lines (8 of 8). No reruns.
- **B_42 (verified, four-suite average, 500 per suite):**
  - none: 90.85 (1,817/2,000); libero_10 79.4, goal 93.0, object 98.8, spatial 92.2.
  - c-radiov4: 89.40 (1,788/2,000); libero_10 79.6, goal 86.4, object 98.6, spatial 93.0.
- **Arithmetic only (no zone, no gate reading before the lead's recount):** none now has all three passes: 91.70, 90.85, 88.60; S(none) = 5,423 / 6,000 = 90.38.
- **Logs:** results/clean-e42/ in the main checkout (pod logs with the records + pod JSON; /usr/bin/grep for hf_ tokens and PRIVATE KEY: none). Both Jobs kept until the lead confirms the recount. Job stacking-encoders-afm-clean-none-s0-e43 deleted 07:21Z after the lead's recount (1,772/2,000 confirmed).
- **Still running:** dinov3 e42 (3/4), dinov3 e43 (1/4), c-radiov4 e43 (2/4).

## 2026-12-04T07:36Z [agent, vis-experiment] Seed 42 recount confirmed; validity gate passed (lead); two Jobs deleted

- The lead confirmed none e42 (1,817/2,000 = 90.85) and c-radiov4 e42 (1,788/2,000 = 89.40) from the eight raw logs in results/clean-e42/.
- **Validity gate (read by the lead 2026-12-04 07:33 UTC):** S(none) = 5,423 / 6,000 = 90.38, at least 90.0 (PLAN line 77): passed. No zone is read until dinov3 e42, dinov3 e43 and c-radiov4 e43 are in; the LIBERO-Plus no-read rule stays until then.
- Jobs stacking-encoders-afm-clean-none-s0-e42 and stacking-encoders-afm-clean-c-radiov4-s0-e42 deleted (07:33Z).

## 2026-12-04T08:35Z [agent, vis-experiment] Clean evaluation seed 42 done for dinov3; collected, ledger; Job kept until the lead's recount. LIBERO-Plus GPU checks.

- **Job (verified, kubectl):** stacking-encoders-afm-clean-dinov3-s0-e42 Complete 4/4; all 4 pods exit 0, try 1, restartCount 0; pin `dc682eb3...474` in every pod. Pods 1.14 to 1.35 h on L4 (nautilus-it-gpu05/06.fullerton.edu) after 0.00 to 7.55 h queues; 4 ledger rows. GPU means 79.3 to 89.5% ([gpu-summary] all).
- **Coverage (verified):** 2,000 of 2,000 records, 2,000 unique keys, all dinov3/42/clean50; no .errors.jsonl; records-body sha256 equal to the pods' `=== FILE` lines (4 of 4). No reruns.
- **B_42(dinov3) (verified, four-suite average, 500 per suite):** 88.00 (1,760/2,000); libero_10 79.4, goal 88.0, object 93.8, spatial 90.8. No zone read (dinov3 e43 and c-radiov4 e43 not in).
- **Logs:** results/clean-e42/ in the main checkout (/usr/bin/grep for hf_ tokens and PRIVATE KEY: none). Job kept until the lead confirms the recount.
- **LIBERO-Plus 15-minute GPU checks (verified, pod [gpu] lines, mean of the last 20 samples, about 10 min):** none-s0 shard 1 59.8%, shard 2 79.7%, c-radiov4-s0 shard 1 75.8% (read 07:51Z); dinov3-s0 shard 0 94.9% with `=== MODEL dc682eb3...474` (read 08:11Z). All L4 on nautilus-it-gpu05/06. No LIBERO-Plus outcome read.

## 2026-12-04T09:55Z [agent, vis-experiment] Clean evaluation seed 43 done for c-radiov4; collected, ledger; Job kept until the lead's recount

- **Job (verified, kubectl):** stacking-encoders-afm-clean-c-radiov4-s0-e43 Complete 4/4; all 4 pods exit 0, try 1, restartCount 0; pin `04fb86cc...357` in every pod. Pods 1.10 to 1.26 h on L4 (nautilus-it-gpu05/06.fullerton.edu) after 0.00 to 9.68 h queues; 4 ledger rows. GPU means 83.9 to 87.3% ([gpu-summary] all).
- **Coverage (verified):** 2,000 of 2,000 records, 2,000 unique keys, all c-radiov4/43/clean50; no .errors.jsonl; records-body sha256 equal to the pods' `=== FILE` lines (4 of 4). No reruns.
- **B_43(c-radiov4) (verified, four-suite average, 500 per suite):** 91.45 (1,829/2,000); libero_10 87.2, goal 88.2, object 96.4, spatial 94.0. No zone read (dinov3 e43 not in: 3/4, last shard running).
- **Logs:** results/clean-e43/ in the main checkout (/usr/bin/grep for hf_ tokens and PRIVATE KEY: none). Job kept until the lead confirms the recount.
- Job stacking-encoders-afm-clean-dinov3-s0-e42 deleted 08:31Z after the lead's recount (1,760/2,000 confirmed).

## 2026-12-04T10:15Z [agent, vis-experiment] Clean evaluation seed 43 done for dinov3 (the ninth clean pass); collected, ledger; Job kept until the lead's recount

- **Job (verified, kubectl):** stacking-encoders-afm-clean-dinov3-s0-e43 Complete 4/4; all 4 pods exit 0, try 1, restartCount 0; pin `dc682eb3...474` in every pod. Pods 1.07 to 1.13 h on L4 (nautilus-it-gpu05/06.fullerton.edu) after 0.00 to 10.34 h queues; 4 ledger rows. GPU means 86.5 to 89.1% ([gpu-summary] all).
- **Coverage (verified):** 2,000 of 2,000 records, 2,000 unique keys, all dinov3/43/clean50; no .errors.jsonl; records-body sha256 equal to the pods' `=== FILE` lines (4 of 4). No reruns.
- **B_43(dinov3) (verified, four-suite average, 500 per suite):** 90.75 (1,815/2,000); libero_10 80.8, goal 89.0, object 98.6, spatial 94.6.
- **All nine clean passes are now collected.** No zone read here; the nine-pass reading is the lead's.
- **Logs:** results/clean-e43/ in the main checkout (/usr/bin/grep for hf_ tokens and PRIVATE KEY: none). Job kept until the lead confirms the recount.
- Job stacking-encoders-afm-clean-c-radiov4-s0-e43 deleted 09:52Z after the lead's recount (1,829/2,000 confirmed).
- **LIBERO-Plus:** the three Jobs run (active 3/3/2), no failed pods. No outcome read (no-read rule in force).

## 2026-12-04T10:14Z [agent, vis-experiment] Clean reading: nine passes, second independent count; both encoders "closes"; clean case 1 (lead's reading)

- **Lead's reading (vis-planning, 2026-12-04 about 10:15 UTC, all nine passes recounted from results/clean-e41, -e42, -e43):** validity gate passed; dinov3 "closes"; c-radiov4 "closes"; clean case 1 (both encoders "close"). One training seed each, so a lead and not a finding; nothing goes into README key findings without the user's sign-off.
- **Second, independent count (this session, `analysis/clean_reading.py` on the same raw pod logs; each pass asserted: exactly 4 pod logs, each records body's sha256 equal to its `=== FILE` line, 2,000 records, 2,000 unique (suite, episode, instruction) keys, 500 per suite, all <cfg>/<seed>/clean50 with train_seed 0; one `=== MODEL` pin per configuration, the same on all three passes: none 921a6402, dinov3 dc682eb3, c-radiov4 04fb86cc. The pin, train_seed, sha256 and four-log checks and the gate-failure branch were added to the script after the PR #146 review, 10:16Z; the rerun printed the same numbers):**

  | checkpoint | pass | successes | B_k | libero_10 | goal | object | spatial |
  |---|---|---|---|---|---|---|---|
  | none | 41 | 1,834 | 91.70 | 414 | 460 | 498 | 462 |
  | none | 42 | 1,817 | 90.85 | 397 | 465 | 494 | 461 |
  | none | 43 | 1,772 | 88.60 | 394 | 433 | 472 | 473 |
  | dinov3 | 41 | 1,856 | 92.80 | 425 | 478 | 496 | 457 |
  | dinov3 | 42 | 1,760 | 88.00 | 397 | 440 | 469 | 454 |
  | dinov3 | 43 | 1,815 | 90.75 | 404 | 445 | 493 | 473 |
  | c-radiov4 | 41 | 1,869 | 93.45 | 443 | 461 | 500 | 465 |
  | c-radiov4 | 42 | 1,788 | 89.40 | 398 | 432 | 493 | 465 |
  | c-radiov4 | 43 | 1,829 | 91.45 | 436 | 441 | 482 | 470 |

- **Statistic (PLAN "Statistic", unrounded rates):** S(none) = 90.3833 (5,423/6,000); S(dinov3) = 90.5167 (5,431/6,000); S(c-radiov4) = 91.4333 (5,486/6,000).
  - Validity gate: S(none) >= 90.0: passed.
  - dinov3: D = 90.3833 - 90.5167 = -0.1333; R = 92.80 - 85.7 = 7.10 (edge 3.425); D_41 = -1.10 (old seed 41 gap 6.85). D <= 2.0 and R >= edge: **"closes"**.
  - c-radiov4: D = 90.3833 - 91.4333 = -1.05; R = 93.45 - 76.65 = 16.80 (edge 7.95); D_41 = -1.75 (old seed 41 gap 15.90). D <= 2.0 and R >= edge: **"closes"**.
  - Both "closes" (neither "closes by the baseline falling"): case 1 by the PLAN's order. Equal in every number to the lead's count in the direction `LOG.md` entry "2026-12-04 [agent, lead, planning] (fourth entry: the nine clean passes under the first-frame mask are read; clean case 1)" (merge 32910aa on main).
- **Descriptive (PLAN "Also reported"):** spread across the three passes (sample SD of B_k): none 1.60, dinov3 2.41, c-radiov4 2.03 (evaluation-seed spread, not training-seed noise). B_41(new mask) - B_41(old mask): none 91.70 - 92.55 = -0.85, dinov3 +7.10, c-radiov4 +16.80, so the encoder models rose and the no-encoder model moved little. Final training loss parts and done check (iii) are not restated here (training entries 2026-12-02/03 above; LOG 2026-11-30).
- **Limits (PLAN "Limits"):** one training seed per configuration; the 2.0-point and half-gap edges are our own and uncalibrated; the old gaps come from one pass, the new D from three.
- Job stacking-encoders-afm-clean-dinov3-s0-e43 deleted 10:13Z after the lead's recount (1,815/2,000 confirmed). No clean Job of this experiment remains.
- **Now:** the LIBERO-Plus no-read rule is lifted (lead); a checkpoint's LIBERO-Plus outcome is read only when its three passes are complete, and goes to the lead for a recount before any case is named. The pair training Job (2026-12-04-first-frame-mask-pair) has its start condition met (clean case 1) and waits for the user's go in this window.

## 2026-12-04T10:20Z [agent, vis-experiment] Hand-off: LIBERO-Plus running, pair waits for the user's go

- **Running (Nautilus, aria-world):** stacking-encoders-afm-lp-none-s0 (parallel 3), -dinov3-s0 (3), -c-radiov4-s0 (2); 16 Indexed shards each, all three evaluation seeds inside each Job; no shard finished or failed at 10:16Z. 15-minute GPU checks passed (entry 08:35Z). Our GPUs: 8 of 16. No clean Job remains.
- **Reading rules:** the clean reading is done (case 1, PR #146), so the LIBERO-Plus no-read rule is lifted, but a checkpoint's LIBERO-Plus outcome is read only when all 16 shards (three passes) are done, and goes to the lead for a recount before any case is named.
- **Per LIBERO-Plus Job at its end (jobs/RUN.md "LIBERO-Plus" step 6):** pod logs to results/lp/<cfg>-s0/ in the main checkout at once (with pod JSON for the ledger); per-shard and per-seed record counts against ceil(30,090/16) or one fewer; .errors.jsonl; rerun failed indexes with the same rendered file; 101 or more of 10,030 missing in one pass = "not available"; ledger rows; LOG via branch + merge commit (no plain commits on main, _standards/05); report to the lead; delete the Job only after the lead's recount.
- **Pair (experiments/2026-12-04-first-frame-mask-pair, Jobs from PR #135):** start condition met (clean case 1). Waits for the user's go typed in the vis-experiment window; asked 10:14Z, no answer yet. On the go: log the submit, server dry run, create; 15-minute first-minutes check as the mask training runs (micro-batch 8 must fit; a drop to 4 is a stop for the user). Our GPUs would be 9 of 16.
- **Tools this session used:** a one-shot bash watcher (scratchpad, 20-minute checks, exits on the first event); not running now. Lead (vis-planning) asked for no checks on its account until a LIBERO-Plus checkpoint is complete or the pair go is given.

## 2026-12-05T09:27Z [agent, vis-experiment] Hand-off: LIBERO-Plus running, pair training Pending (two Jobs, claim guard)

- **LIBERO-Plus (Nautilus, aria-world):** complete shards none 10/16, dinov3 9/16, c-radiov4 5/16; 0 failed pods, 0 rollout errors seen. Every finished shard's pod log and pod JSON saved to `results/lp/<cfg>-s0/` in the main checkout (untracked; /usr/bin/grep scan for hf_ tokens and PRIVATE KEY: none). No outcome read. Queue waits for L4s of up to about 4.7 h between shards on 2026-12-04/05. Rough finish (speculative, no new waits): none about 2026-12-05 21Z, dinov3 about 2026-12-06 02Z, c-radiov4 about 2026-12-06 20Z.
- **At each LIBERO-Plus Job's end:** jobs/RUN.md "LIBERO-Plus" step 6 (counts per shard and per evaluation seed, .errors.jsonl, reruns, "not available" rule, ledger rows for every shard pod, report to the lead for the recount, delete the Job after it). Ledger rows for the LIBERO-Plus shard pods are not written yet (pod JSON saved for them).
- **Pair training:** see the pair experiment's LOG (2026-12-05 entries): both Jobs recreated 09:23Z with the claim guard (PR #165); both Pending (L40: no free card; A6000: CPU). When one pod starts: check its `CLAIM:` line, then the first-minutes check (pair RUN.md step 4, on an A6000 also step time and micro-batch fit; the cap is 80 h there). The other Job ends failed (exit 21) and is deleted when seen; ledger rows for both.
- **Watcher:** `experiments/2026-12-04-first-frame-mask-pair/results/watcher/pair-race-watcher-v2.sh` (pid 51102, main checkout, heartbeat every 10 min in its .log). A convenience only; it survives /clear, stops on /close or a Mac restart, and nothing depends on it.

## 2026-12-05T21:20Z [agent, vis-experiment] LIBERO-Plus none-s0 complete (16/16) and counted; to the lead for the recount

- **Job (verified, kubectl):** stacking-encoders-afm-lp-none-s0 16/16 succeeded at 21:15Z, 0 failed pods, no rerun. Every shard pod exit 0, `[errors] no .errors.jsonl` in all 16. Pin `=== MODEL 921a6402...` in every pod (the clean passes' none pin).
- **Logs:** all 16 pod logs and pod JSON in `results/lp/none-s0/` in the main checkout (untracked; /usr/bin/grep for hf_ tokens and PRIVATE KEY: none). Shard logs since 09:52Z saved as each pod finished (event watcher, below).
- **Count (this session, scratchpad `lp_count.py` on the 16 pod logs; each records body's sha256 and line count equal to its `=== FILE` line):** 30,090 records, 30,090 unique (suite, episode_id, eval_seed) keys, every shard 1,880 or 1,881 (ceil(30,090/16) or one fewer), all config none / train_seed 0. Per evaluation seed: 41: 10,030 records, 0 missing, 5,233 successes, Y_41 = 52.173; 42: 10,030, 0 missing, 5,732, Y_42 = 57.149; 43: 10,030, 0 missing, 5,565, Y_43 = 55.484. Mean of the three = 54.935. Coverage rule: 0 missing in every pass, so available. No case read here; the recount and any reading are the lead's.
- **Ledger:** 16 rows (one per shard pod; queue = created to container start, from the saved pod JSON).
- **Job kept** until the lead confirms the recount, then deleted.
- **Lead recount matched** (vis-planning, 21:17Z, its own parse of the 16 pod logs, not `lp_count.py`): 30,090 records, 30,090 unique keys, 0 duplicates; 10,030 per evaluation seed, the same 10,030 episodes in each; shards 10 x 1,881 + 6 x 1,880; Y_41 5,233/10,030 = 52.173, Y_42 5,732 = 57.149, Y_43 5,565 = 55.484, Y = 54.935 (SD 2.532); Y - 50.831 = +4.104 (PLAN Baseline line; no zone or case, encoders not complete).
- Job stacking-encoders-afm-lp-none-s0 deleted 21:17Z after the lead's recount.
- **Still running:** dinov3-s0 15/16, c-radiov4-s0 9/16 (0 failed), pair training (step 3,800 of 21,696 at 20:24Z). Event watcher (scratchpad `afm-watch.sh`, the user's ask 09:52Z) relaunched after each event.

## 2026-12-06T02:05Z [agent, vis-experiment] LIBERO-Plus dinov3-s0 complete (16/16) and counted; to the lead for the recount

- **Job (verified, kubectl):** stacking-encoders-afm-lp-dinov3-s0 16/16 succeeded at 02:02Z (last shard pod finished 01:58:33Z), 0 failed pods, no rerun. Every shard pod exit 0, `[errors] no .errors.jsonl` in all 16. Pin `=== MODEL dc682eb3...` in every pod (the clean passes' dinov3 pin).
- **Logs:** all 16 pod logs and pod JSON in `results/lp/dinov3-s0/` in the main checkout (untracked; /usr/bin/grep for hf_ tokens and PRIVATE KEY: none).
- **Count (this session, scratchpad `lp_count.py`; each records body's sha256 and line count equal to its `=== FILE` line):** 30,090 records, 30,090 unique (suite, episode_id, eval_seed) keys, every shard 1,880 or 1,881, all config dinov3 / train_seed 0. Per evaluation seed: 41: 10,030 records, 0 missing, 5,855 successes, Y_41 = 58.375; 42: 10,030, 0 missing, 5,980, Y_42 = 59.621; 43: 10,030, 0 missing, 6,032, Y_43 = 60.140. Mean of the three = 59.379. Coverage: 0 missing in every pass, available. No zone or case read here; the recount and any reading are the lead's.
- **Ledger:** 16 rows (one per shard pod; queue = created to container start, from the saved pod JSON).
- **Job kept** until the lead confirms the recount, then deleted.
- **Lead recount matched** (vis-planning, 02:03Z, its own parse of the 16 pod logs): 30,090 records, 30,090 unique keys, 0 duplicates; 10,030 per pass, the same episode set in all three passes and the same as none-s0; one config, one checkpoint (/mnt/runs/runs/afm-dinov3-s0), one subset_id 91072e5da8499c99; 16 pod JSONs Succeeded, exit 0. Y_41 5,855/10,030 = 58.375, Y_42 5,980 = 59.621, Y_43 6,032 = 60.140, Y = 59.379. Zone (lead's reading, PLAN Amendment 2026-12-03): DL = 54.935 - 59.379 = -4.443, RL = 59.379 - 41.741 = +17.638 (edge 4.545), per-pass d_k -6.202 / -2.472 / -4.656: dinov3 "closes", no "passes disagree". No case named until c-radiov4 is complete and recounted.
- Job stacking-encoders-afm-lp-dinov3-s0 deleted 02:03Z after the lead's recount.
- **Still running:** c-radiov4-s0 10/16 (0 failed; parallel 2, left as is on the user's word "we can just wait", 2026-12-05), pair training (step 5,900 of 21,696 at 01:35Z).

## 2026-12-06T20:45Z [agent, vis-experiment] LIBERO-Plus c-radiov4-s0 complete (16/16) and counted; to the lead for the recount

- **Job (verified, kubectl):** stacking-encoders-afm-lp-c-radiov4-s0 16/16 succeeded (last shard pod finished 20:36:26Z, seen 20:41Z), 0 failed pods, no rerun. Every shard pod exit 0, `[errors] no .errors.jsonl` in all 16. Pin `=== MODEL 04fb86cc...` in every pod (the clean passes' c-radiov4 pin). Ran at parallel 2 throughout (left as is on the user's word, 2026-12-05).
- **Logs:** all 16 pod logs and pod JSON in `results/lp/c-radiov4-s0/` in the main checkout (untracked; /usr/bin/grep for hf_ tokens and PRIVATE KEY: none). Shards saved as each pod finished (event watcher).
- **Count (this session, scratchpad `lp_count.py`; each records body's sha256 and line count equal to its `=== FILE` line):** 30,090 records, 30,090 unique (suite, episode_id, eval_seed) keys, 0 duplicates, every shard 1,880 or 1,881, all config c-radiov4 / train_seed 0. Per evaluation seed: 41: 10,030 records, 0 missing, 6,294 successes, Y_41 = 62.752; 42: 10,030, 0 missing, 6,219, Y_42 = 62.004; 43: 10,030, 0 missing, 6,180, Y_43 = 61.615. Mean of the three = 62.124. Coverage: 0 missing in every pass, available. No zone or case read here; the recount and any reading are the lead's.
- **Ledger:** 16 rows (one per shard pod; queue = created to container start, from the saved pod JSON).
- **Job kept** until the lead confirms the recount, then deleted.
- **Still running:** pair training (step 13,700 of 21,696 at about 19:50Z, 0 restarts). Event watcher (scratchpad `afm-watch.sh`) relaunched.
- **Lead recount matched** (vis-planning, 20:42Z, its own parse of the 16 pod logs): 30,090 records, 30,090 unique keys, 0 duplicates; 10,030 per pass, the same episode set in all three passes and the same as none-s0; one config, one checkpoint (/mnt/runs/runs/afm-c-radiov4-s0), one subset_id 91072e5da8499c99; 16 pod JSONs Succeeded, exit 0. Y_41 6,294/10,030 = 62.752, Y_42 6,219 = 62.004, Y_43 6,180 = 61.615, Y = 62.124. The lead's reading (zones and case) is recorded in the LIBERO-Plus reading entry, by PR.
- Job stacking-encoders-afm-lp-c-radiov4-s0 deleted 20:43Z after the lead's recount. No LIBERO-Plus Job of this experiment remains.

## 2026-12-06T21:00Z [agent, vis-experiment] LIBERO-Plus reading: all three checkpoints complete and recounted; both encoders "closes", no "passes disagree"; case L1 (lead's reading)

- **Lead's reading (vis-planning, 2026-12-06 20:42 UTC, all three checkpoints recounted from results/lp/<cfg>-s0/; PLAN Amendment 2026-12-03):** dinov3 "closes", c-radiov4 "closes", no "passes disagree"; clean validity gate passed and clean case 1 applied (2026-12-04T10:14Z entry, PR #146); no checkpoint "not available" on clean LIBERO or LIBERO-Plus: **case L1**. One training seed each, so a lead and not a finding; nothing goes into README key findings without the user's sign-off.
- **Second, independent count (this session, `analysis/lp_reading.py` on the same raw pod logs, 48 in all; asserted per checkpoint: 16 pod logs, shards 0 to 15 once each, each records body's sha256 and line count equal to its `=== FILE` line, `=== exit 0` and no .errors.jsonl in every log, one `=== MODEL` pin equal to the checkpoint's clean-pass pin, 30,090 records and 30,090 unique (suite, episode_id, eval_seed) keys, one (libero_plus, config, train_seed 0, checkpoint, subset_id 91072e5da8499c99), 10,030 records per pass; and the same 10,030 (suite, episode_id) in all nine passes). Equal in every number to the lead's recount.**

  | checkpoint | pin | pass 41 | pass 42 | pass 43 | missing per pass | Y | SD over passes |
  |---|---|---|---|---|---|---|---|
  | none | 921a6402 | 5,233 = 52.173 | 5,732 = 57.149 | 5,565 = 55.484 | 0 / 0 / 0 | 54.935 | 2.532 |
  | dinov3 | dc682eb3 | 5,855 = 58.375 | 5,980 = 59.621 | 6,032 = 60.140 | 0 / 0 / 0 | 59.379 | 0.907 |
  | c-radiov4 | 04fb86cc | 6,294 = 62.752 | 6,219 = 62.004 | 6,180 = 61.615 | 0 / 0 / 0 | 62.124 | 0.578 |

  (successes of 10,030 = Y_k, in percentage points.) Coverage: 0 of 10,030 missing in every pass, so every checkpoint is available (1% line: 101 or more).
- **Per suite (three passes pooled, successes / rollouts):** none: libero_10 3,038/7,557 = 40.201, libero_goal 3,826/7,773 = 49.222, libero_object 4,799/7,554 = 63.529, libero_spatial 4,867/7,206 = 67.541. dinov3: 3,537 = 46.804, 4,371 = 56.233, 5,156 = 68.255, 4,803 = 66.653. c-radiov4: 3,683 = 48.736, 4,302 = 55.345, 5,657 = 74.887, 5,051 = 70.094.
- **Statistic and zones (PLAN Amendment 2026-12-03, unrounded rates):**
  - Baseline line: Y(none) - 50.831 = +4.104 (no pass bar on LIBERO-Plus; the clean validity gate passed).
  - dinov3: DL = 54.935 - 59.379 = -4.443 (at or below 2.0); RL = 59.379 - 41.741 = +17.638 (edge 4.545); d_k = -6.201 / -2.473 / -4.656, all three at or below 2.0, one band: **"closes"**, no "passes disagree".
  - c-radiov4: DL = 54.935 - 62.124 = -7.188 (at or below 2.0); RL = 62.124 - 44.606 = +17.518 (edge 3.1125); d_k = -10.578 / -4.855 / -6.132, one band: **"closes"**, no "passes disagree".
  - **Case L1, in the PLAN's words:** "The single-encoder deficit of this 8-layer model goes with the action part's access to the imagined future on both benchmarks (a lead, one training seed). The user decides whether the pairing question (DINOv3 + C-RADIOv4 against DINOv3 alone, stage 2 PLAN line 17) is retrained under the first-frame mask, as its own PLAN." That decision is already in flight: the pair is being retrained under the mask (experiment 2026-12-04-first-frame-mask-pair, started on clean case 1; training step 13,700 of 21,696 at about 19:50Z).
- **Also reported, descriptive only (no bar, no decision made from them):**
  - **Each encoder against none:** both encoders above none in Y and in every pass (dinov3 by 2.5 to 6.2 points per pass, c-radiov4 by 4.9 to 10.6; the negatives of d_k). Under the joint mask (stage 2 seed 0) both were below none (Y 41.741 and 44.606 against 50.831).
  - **The seven perturbation categories** (three passes pooled, successes / rollouts; the stage 2 joint-mask value beside it, verified from stage 2 LOG.md lines 811 (none), 956 (dinov3) and 918 (c-radiov4), not recomputed; the rollout count per category is the same as stage 2's):

    | category | rollouts | none new | none old | dinov3 new | dinov3 old | c-radiov4 new | c-radiov4 old |
    |---|---|---|---|---|---|---|---|
    | Background Textures | 3,228 | 1,155 = 35.78 | 20.57 | 2,062 = 63.88 | 31.94 | 1,579 = 48.92 | 33.21 |
    | Camera Viewpoints | 4,797 | 1,503 = 31.33 | 26.16 | 1,400 = 29.18 | 21.64 | 2,401 = 50.05 | 24.54 |
    | Language Instructions | 4,611 | 2,652 = 57.51 | 69.66 | 2,851 = 61.83 | 47.65 | 2,813 = 61.01 | 51.70 |
    | Light Conditions | 3,426 | 2,680 = 78.23 | 68.97 | 2,959 = 86.37 | 62.78 | 2,903 = 84.73 | 59.55 |
    | Objects Layout | 4,575 | 3,176 = 69.42 | 72.15 | 3,142 = 68.68 | 54.54 | 3,184 = 69.60 | 60.24 |
    | Robot Initial States | 4,650 | 2,209 = 47.51 | 57.16 | 2,505 = 53.87 | 38.58 | 2,189 = 47.08 | 42.77 |
    | Sensor Noise | 4,803 | 3,155 = 65.69 | 38.35 | 2,948 = 61.38 | 38.60 | 3,624 = 75.45 | 41.72 |

    Under the new mask, dinov3 is above none on four categories (Background Textures, Language Instructions, Light Conditions, Robot Initial States) and below on three (Camera Viewpoints, Objects Layout, Sensor Noise); c-radiov4 is above none on six and below on Robot Initial States. Against the joint mask, every encoder category rose; none rose on four and fell on three (Language Instructions, Robot Initial States, Objects Layout).
  - The spread across the three passes per checkpoint (SD in the table above) is evaluation-seed spread, not training-seed noise.
- **Limits (PLAN "Limits" and Amendment 2026-12-03):** one training seed per configuration, and one none run carries both comparisons; the 2.0-point and half-gap edges are our own and uncalibrated; the 2.0 edge was carried over from clean LIBERO and is tight at LIBERO-Plus levels (every d_k here is below 0, so no pass sits near it); the decision to run LIBERO-Plus and this rule were made with the clean seed 41 pass of none and dinov3 seen; the design was chosen with stage 2's test outcomes known. Not the paper's model: as the PLAN says, no number here is compared with the paper's.
- **Test-set use:** LIBERO-Plus outcomes of three checkpoints, three passes each, logged at submit (entries 2026-12-04) before any outcome was read; read only when each checkpoint's three passes were complete; nothing chosen from them.
