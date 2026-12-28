# LOG: future-conditioning diagnosis (t_d sweep and future prediction quality)

## 2026-12-08T06:50Z [agent, vis-experiment] Implementation written and checked on the Mac (by PR; no Job prepared, rendered or submitted)

- **Go:** the user in the vis-experiment window, 2026-12-08 about 06:15Z: "carry on from your hand-off in the pair LOG; the seed repeats are parked." The hand-off's item 2 is this implementation PR. No cluster go asked or given.
- **Who:** one worker (opus, own worktree, no kubectl) from main at 5468297, branch `exp-fcd-impl`, commit 07a076f; this entry and the test runs below are the session's.
- **Test environment (verified): scratchpad `venv-train`, Python 3.11, pins of `experiments/2026-10-27-proxy-calibration/requirements.txt` (torch 2.7.1, numpy 2.2.6), FastWAM 7faa711 installed `--no-deps -e` from the tarball the user downloaded with a `!` command (sha256 43102a7c1d207f0a4a691991b6562d8b2dcfbc09b6b22b5a52ecc7c6b6f81520, `shasum -c` OK). The workers could not run the Fast-WAM-dependent tests (no Fast-WAM on the Mac) and reported BLOCKED; the session ran them after the environment was built.**
- **What was built (verified, `git diff --stat 5468297`):** `src/proxy_wam.py` (`check_t_d`, `infer_actions(t_d=None)`: None or 10 runs the original loop; 1 <= t_d < 10 passes the video latents and video timestep of step t_d at every later step, a clone, while the action latents, action timestep, both scheduler steps and the reset of latent step 0 run as before); `src/rollout.py` (`--t-d` through Policy and GraphedInfer; `t_d` in every record only when the flag is given; the records file name must carry `td<t_d>`; stage 2's and the mask experiment's records folders refused; `<out>.run-config.json` plus a `RUN CONFIG` log line); `src/lp_eval.py` (`rows_t_d`, `--t-d`: one rate never mixes t_d values); in this folder `future_quality.py` (Part B), `gpu_checks.py` (the smoke Job's checks), `jobs/render.py` (derives lp, clean, smoke and partb Jobs from the merged templates, refuses cells the PLAN does not list), `analysis/part_a_reading.py`, `RUN.md`, and four test files.
- **Done checks run on the Mac (verified, this session, CPU, tiny random model built from Fast-WAM's own code):**
  - (i) `test_t_d_switch.py`: "infer_actions(t_d=None) and (t_d=10) equal proxy_wam.py at 5468297, eager fp32 and bf16 autocast (CPU), joint and first-frame masks, 1 and 2 sources: largest absolute difference 0". The CUDA-graph half of (i) needs a GPU: `gpu_checks.py` in the smoke Job.
  - (ii) same file: "for t_d 1..9 every step k > t_d gets the video latents and timestep of step t_d (exact) ... t_d = 1 vs imagined-future arm N (fp32 and bf16 autocast): largest absolute difference 0".
  - (iii) same file: "fp32, changing only the action latents or only the action timestep changes no video-expert output (largest 0); bf16 autocast largest 0" (57 video-expert modules, 59 outputs, 16 hooked q/k/v/o projections; 1 and 2 encoder sources; the action prediction does change, 0.02 to 5.99). So on the tiny model the video side does not read the action side, and holding the inputs holds the features. The same check on a real checkpoint is in `gpu_checks.py`.
  - (iv) same file and `test_t_d_records.py`: t_d 1..9 refused for a first_frame model, in `infer_actions` and in `Policy` before any episode; 0, 11, -1, 2.5, True, '1' refused.
  - (v) `test_t_d_records.py`: "records without --t-d equal the records of rollout.py at BASE (normal and timing-only); with --t-d every record carries t_d"; name, folder, mixed-file and resume refusals; lp_eval refuses mixed or other t_d.
  - (vii) logic only, on fake checkpoints: `test_future_quality.py` "all ok" (zones, cases B1 to B3, the (viii) arithmetic, end to end on 8 fake checkpoints with their stored masks). (vii) and (viii) on the real checkpoints are the Part B Job.
  - `analysis/test_part_a_reading.py`: "all ok" (7 tests: zones in order and edges, bands, cases, counts, refusals, missing cells).
  - Earlier tests still pass at this commit: `src/test_action_mask.py` (all ok), `src/test_rollout.py` (all checks passed), `src/test_lp_eval.py` (all checks passed), `src/test_proxy_wam.py` (all checks passed), `src/test_none_invariance.py` (config none bit-identical to the stage 1 code in 25 items), `../2026-11-15-pretrained-start-pairings/diagnosis/test_imagined_future_test.py` (19 tests passed).
- **Not checkable on the Mac, and what checks it:** (i) through the CUDA graph, (iii) on a real checkpoint, (vi) GPU use and episode time: the smoke Job (`gpu_checks.py`; RUN.md says what it prints). (vii) and (viii) on real checkpoints: the Part B Job. **Reading of "all before any Job":** (vi) is itself an L4 smoke and (viii) needs the real checkpoints, so these two run as the first Jobs, each on the user's go, and no evaluation Job is asked for before the smoke's checks are read. For the planning lead to confirm.
- **Implementation readings for the planning lead to confirm (also in RUN.md):** (1) records carry `t_d` only when `--t-d` is given, so t_d = K reuse cells and new t_d = K passes without the flag write records as before; (2) stage 2's records count as t_d = 10, and only in t_d = 10 cells; (3) clean rates are the four-suite average; (4) duplicate keys are refused; (5) the run config is a sidecar file plus a log line; (6) the optional per-step item is not added; (7) the joint-mask guard lets through a checkpoint with no `config.json` or no `action_mask` key (the sha256 pin and the refusal at load still apply); (8) Part B uses all 600 clips, and check (viii) uses the old kept-clip mask with its 1% stop on all seven stored values, not only the ratios; (9) `part_a_reading.py` does not read the first-frame comparison values; (10) the smoke is 40 timing-only clean episodes on `dinov3`; (11) Part B keeps the 6 h cap.
- **Not done:** no Job rendered into the repo, nothing submitted, no checkpoint sha256 read on Nautilus (the PR's pins of checkpoint paths with sha256, image and card are filled at render time, on the user's go for each Job).
- **Next step:** review and merge of this PR; then, on the user's go, the smoke Job (one L4) and the Part B Job, sharing the 16-GPU gate with the pair's evaluations.
- **Added 07:05Z, after the independent review of PR #193 (verdict "merge after fixes"; the comment is on the PR):** fixed in commit 22438bf and rerun by the session in the same environment (all exit 0). (1) `jobs/render.py` no longer renders clean t_d 5 or 8 for the pair; `jobs/test_render.py`: "render.py accepts exactly the PLAN's 50 (checkpoint, benchmark, t_d, seed) cells". (2) `analysis/part_a_reading.py` reads the reused stage 2 LIBERO-Plus t_d = 10 passes from `../2026-11-15-pretrained-start-pairings/results/lp/<cfgk>-s0/` with stage 2's own per-shard selection (a copy of `lp_final.py`'s rule, tested equal to `lp_final.py` on made-up logs with a failed try), and refuses unless the recomputed per-pass rates equal the stage 2 LOG's (lines 993 and 1044): "stage 2 reused LIBERO-Plus cells: all four reproduce the stage 2 LOG's per-pass rates" (verified; these are outcomes already in the stage 2 LOG, no new test-set read). (3) `--t-d` also refuses stage 1's records folder (`/rollouts/baseline-clean-eval/`). (4) `gpu_checks.py` adds the held path through the CUDA graph against eager for t_d 1, 5, 8 (not run: no GPU here). (5) check (iii) now asserts each of the 16 hooked projections ran in every forward (min 1, max 1); largest difference still 0. (6) RUN.md: the Part B dry run's GPU-use summary is read before the full Part B Job is asked for (speculative concern: checkpoint loads of 424 to 691 s each may pull average GPU use toward NRP's 40% bar).
- **More readings for the planning lead:** (12) `none`'s reused LIBERO-Plus logs are the 16 at the top of `none-s0/` (the ones its 2026-11-22 tally counted), same rule and LOG check; (13) a duplicated (suite, episode, eval seed) key in a reused pass is refused (stage 2's script only counted them; the four real passes have none); (14) the held-path graph-against-eager line has no pass bar, as `profile_policy.py` sets none (only non-finite actions fail it): say if a bar is wanted before the smoke Job.
- **Added 07:08Z, the planning lead's answer (cross-session message, 2026-12-08):** readings 1 to 13 confirmed as written; the reading of "all before any Job" confirmed (before any evaluation Job; smoke and Part B are the first Jobs, each on the user's go; no Part A evaluation Job is asked for before the smoke's output is read and sent to the lead); reading 14: no bar fixed in advance, the t_d = 10 graph-against-eager figure printed beside t_d 1, 5, 8 (added to `gpu_checks.py`'s held-path line by the session; `py_compile` ok, not run: no GPU), and more than about ten times the t_d = 10 figure is a stop-and-ask to the lead. Written into the PLAN's "Amendments" at the lead's request. Checked for the lead (verified, `jobs/render.py` lines 147 to 160): every lp and clean cell, t_d = 10 included, gets `--t-d $TD` and `ROLL=$R/rollouts/fcd/$CFGK-s$SEED/td$TD`; no path of this experiment runs a rollout without `--t-d`. Not a go for any Job.

## 2026-12-08T23:12Z Smoke Job submitted (dinov3, t_d = 1) [agent]

- **Go:** the user, typed in the experiment window at about 23:03Z: "and go on the daignosis and sizing jobs" (after my standing ask for the diagnosis smoke Job and the sizing CPU slice Job, one go for each). This entry is the diagnosis smoke Job only. No evaluation Job is asked for before this Job's output is read and sent to the lead (PLAN amendment 2026-12-08).
- **Gate checked (verified):** STANDARDS line 50, more than 16 GPUs at once is stop-and-ask. At submit: the pair's LIBERO-Plus Job holds 8 active pods (parallelism 8), this Job asks 1 L4: 9. The STANDARDS override row of PR #190 is merged (2026-12-08T02:30Z).
- **Source commit `$C`** = `3d2a1cb5ba7b7c33ea3a84526ba980be4d37d178` (the merge commit of PR #193, RUN.md "Pinned"). Files of `src/` named in the ConfigMap and this folder are unchanged from `$C` to main at 4069155 (`git diff --stat`: only the sizing files of PR #194 differ).
- **RUN.md Mac checks, rerun at the merged code before the render (verified, the session's `venv-train`, torch 2.7.1, Fast-WAM 7faa711; every script's last line):** `test_t_d_switch.py` "all ok" ((iii) largest 0 in fp32 and under bf16 autocast; (iv) refusals); `test_t_d_records.py` "all ok"; `test_future_quality.py` "all ok"; `analysis/test_part_a_reading.py` "all ok" (the four reused stage 2 LIBERO-Plus cells reproduce the stage 2 LOG's per-pass rates); `jobs/test_render.py` "all ok" (exactly the PLAN's 50 cells); `src/test_action_mask.py` "all ok"; `src/test_rollout.py` and `src/test_lp_eval.py` "all checks passed"; `../2026-11-15-pretrained-start-pairings/diagnosis/test_imagined_future_test.py` "19 tests passed". `jobs/render.py derive`: lp 305 lines, clean 264, smoke 277, partb 301, every replacement matched.
- **Done check (vi), source part (verified, grep of `SRC_GIT_COMMIT` in the stage 2 pod logs in git, then `git diff`):** the stage 2 evaluations (clean, LIBERO-Plus and smoke pod logs of `../2026-11-15-pretrained-start-pairings/results/`, 160 logs) ran source commit `2a9c058312efc14a3d65d9563007627c1243a82b`. `git diff 2a9c058 $C -- src/proxy_wam.py src/rollout.py`: 2 files, 151 insertions, 22 deletions. It has TWO parts, not only the switch: (a) `2a9c058` to BASE `5468297`, `proxy_wam.py` only: the `action_mask` option of the first-frame mask experiment (default "all" = the joint mask; a model without the attribute counts as "all"; `rollout.py` identical at both commits); (b) BASE to `$C`: the t_d switch (`proxy_wam.py` 50 lines, `rollout.py` 93). So against stage 2 the inference path differs by the switch plus the mask option, which is off for the joint checkpoints (`test_action_mask.py` item 4, "default run's model_kw unchanged"; `test_none_invariance.py` at PR #193). The full diff is below.
- **ConfigMap `stacking-encoders-fcd-smoke-src` (created 23:10Z, label experiment=stacking-fcd):** 13 keys, each file written from `git show` (11 from `$C:src/`, `gpu_checks.py` from `$C` this folder, `proxy_wam_base.py` = `git show 5468297:.../src/proxy_wam.py`), server dry run first, then every key read back from the cluster and its sha256 equal to git's (verified). sha256, first 12 hex: rollout.py 20c2367a6525, lp_eval.py 96efd9cbfe5e, proxy_wam.py 94052be0ea15, t5_cache.py 61181a74af88, diagnostics.py 7af1f7aa2d59, extract_fastwam.py 1d7ea0295501, extract_features.py f334c5604f31, fastwam_data.py 81993810937d, setup_env.sh 880c47cbe741, setup_sim.sh bf9651099926, env_bundle.sh f3017146fd7e, gpu_checks.py 3457823c87dc, proxy_wam_base.py 9c21f31d53e3. The same hashes are rendered into the manifest (the pod exits 19 on a difference).
- **Render:** `python3.11 jobs/render.py smoke dinov3 --commit $C`: "smoke dinov3 seed 0 t_d 1: gpu_checks.py, then 40 timing-only clean episodes (seed 41), cap 3600 s, envs 4, checkpoint /mnt/runs/runs/pairings-dinov3-s0 (81356eb8c77e)", no FILL_ placeholder left. Manifest sha256 `543f172bafd9b0026a942a3ffd5d0d83a048255f69510ccdf70fabf38a2599b8`, copy kept in the main checkout's `results/smoke/job-smoke-dinov3-s0-td1.yaml` (gitignored).
- **Submitted 2026-12-08T23:10:37Z (kubectl, namespace aria-world; server dry run first):** Job `stacking-encoders-fcd-smoke-dinov3-s0-td1`, one pod `-0-drvxz`, one NVIDIA L4, 4 CPU / 28Gi (limits 4800m / 33Gi), image pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime, pod deadline 7,200 s, Job deadline 86,400 s (counts queue time), FailJob exit codes 2, 3, 10, 13, 15, 19, 21, pod disruptions ignored. Records (timing-only, no outcome): `/mnt/proxy/rollouts/fcd/dinov3-s0/smoke/smoke-td1-e41-try1.jsonl`.
- **State at 23:11Z:** Pending. It waits in the same L4 pool (nautilus-it-gpu05 and gpu06) as the pair's LIBERO-Plus Job, which has 5 pods Pending; when it starts is not known. If the 24 h Job deadline passes while it is Pending, the Job fails without having run anything (then: tell the user, a resubmit is a new go).
- **Test-set use:** the smoke's 40 episodes use test-set inputs but are timing-only (no outcome in the records, never read as a rate).
- **Next step:** RUN.md step 5 on the pod log (every (i) and (iii) line, the held-path line with the t_d 10 figure beside it, (vi), RUN CONFIG, the 40 records, the rollout phase's GPU use), numbers to the lead, ledger row, log to `results/smoke/`, Job and ConfigMap deleted.

Full diff for done check (vi), `git diff 2a9c058312efc14a3d65d9563007627c1243a82b 3d2a1cb5ba7b7c33ea3a84526ba980be4d37d178 -- world-model-stacking-encoders/src/proxy_wam.py world-model-stacking-encoders/src/rollout.py`:

```diff
diff --git a/world-model-stacking-encoders/src/proxy_wam.py b/world-model-stacking-encoders/src/proxy_wam.py
index 7fdc1d9..27a7e69 100644
--- a/world-model-stacking-encoders/src/proxy_wam.py
+++ b/world-model-stacking-encoders/src/proxy_wam.py
@@ -50,6 +50,7 @@ import torch
 import torch.nn.functional as F
 
 from fastwam.models.wan22.action_dit import ActionDiT
+from fastwam.models.wan22.fastwam import FastWAM
 from fastwam.models.wan22.fastwam_joint import FastWAMJoint
 from fastwam.models.wan22.mot import MoT
 from fastwam.models.wan22.wan_video_dit import WanVideoDiT
@@ -68,6 +69,7 @@ VAE_DIRS = ("vae", "vae_b")   # the VAE cache was split across two folders (extr
 TEXT_DIM, FREQ_DIM = 4096, 256
 DELTA_DIMS = 6                # action dims 0-5 are deltas (Fast-WAM delta_action_dim_mask), 6 is the gripper
 INFER_STEPS = 10              # App. E.3
+ACTION_MASKS = ("all", "first_frame")   # build_model(action_mask=...); "all" is the paper's joint model (stage 2)
 
 
 # ---------------------------------------------------------------------------
@@ -369,10 +371,15 @@ class LatentsOnly(torch.nn.Module):
     temporal_downsample_factor, upsampling_factor = 4, 16
 
 
-def build_model(in_dim, device, hidden=384, action_hidden=128, layers=8, heads=3, head_dim=128):
+def build_model(in_dim, device, hidden=384, action_hidden=128, layers=8, heads=3, head_dim=128, action_mask="all"):
     """FastWAMJoint at small size. Ratios as Fast-WAM's config: action width = video width / 3, FFN 14336/3072 x
     (video) and 4x (action), equal heads and head dim in both experts (MoT requires it). Head dim 128 as Wan; Wan's 3D
-    RoPE splits it (d - 2 (d // 3), d // 3, d // 3) and needs d // 3 even."""
+    RoPE splits it (d - 2 (d // 3), d // 3, d // 3) and needs d // 3 even.
+    action_mask: which video tokens the action tokens attend to (see _mask). "all" (default) is FastWAMJoint's mask, the
+    paper's joint model, used by every run before 2026-11-30; "first_frame" is Fast-WAM base's mask (the diagnostic of
+    experiments/2026-11-30-action-first-frame-mask). Weights and their shapes are the same either way."""
+    if action_mask not in ACTION_MASKS:
+        raise ValueError(f"action_mask {action_mask!r}: expected one of {ACTION_MASKS}")
     assert (head_dim // 3) % 2 == 0, f"head_dim {head_dim}: Wan 3D RoPE needs head_dim // 3 even (e.g. 24, 48, 96, 128)"
     video = WanVideoDiT(hidden_dim=hidden, in_dim=in_dim, ffn_dim=round(hidden * 14336 / 3072), out_dim=in_dim,
                         text_dim=TEXT_DIM, freq_dim=FREQ_DIM, eps=1e-6, patch_size=PATCH, num_heads=heads,
@@ -382,15 +389,24 @@ def build_model(in_dim, device, hidden=384, action_hidden=128, layers=8, heads=3
     action = ActionDiT(hidden_dim=action_hidden, action_dim=7, ffn_dim=4 * action_hidden, text_dim=TEXT_DIM,
                        freq_dim=FREQ_DIM, eps=1e-6, num_heads=heads, attn_head_dim=head_dim, num_layers=layers)
     mot = MoT({"video": video, "action": action})
-    return FastWAMJoint(video, action, mot, vae=LatentsOnly(), text_dim=TEXT_DIM, proprio_dim=8, device=device,
-                        torch_dtype=torch.float32, video_train_shift=5.0, video_infer_shift=5.0,
-                        action_train_shift=1.0, action_infer_shift=1.0, loss_lambda_video=1.0, loss_lambda_action=1.0)
+    model = FastWAMJoint(video, action, mot, vae=LatentsOnly(), text_dim=TEXT_DIM, proprio_dim=8, device=device,
+                         torch_dtype=torch.float32, video_train_shift=5.0, video_infer_shift=5.0,
+                         action_train_shift=1.0, action_infer_shift=1.0, loss_lambda_video=1.0, loss_lambda_action=1.0)
+    model.action_mask = action_mask
+    return model
 
 
 def _mask(model, batch_size, device):
+    """Joint [video + action] attention mask (True = may attend), used in training and at inference time.
+    model.action_mask "all" (default; a model without the attribute counts as "all"): FastWAMJoint's own mask, action
+    rows see every video token (fw:fastwam_joint.py:28-49). "first_frame": Fast-WAM base's own method, called on this
+    model, action rows see the action tokens and the first latent frame's video tokens only (fw:fastwam.py:397-418).
+    The video rows are the same in both (video_expert.build_video_to_video_mask, first_frame_causal)."""
     tpf = (GRID[0] // PATCH[1]) * (GRID[1] // PATCH[2])
-    return model._build_mot_attention_mask(video_seq_len=LATENT_T * tpf, action_seq_len=HORIZON,
-                                           video_tokens_per_frame=tpf, device=device)
+    kw = dict(video_seq_len=LATENT_T * tpf, action_seq_len=HORIZON, video_tokens_per_frame=tpf, device=device)
+    if getattr(model, "action_mask", "all") == "first_frame":
+        return FastWAM._build_mot_attention_mask(model, **kw)
+    return model._build_mot_attention_mask(**kw)
 
 
 def training_loss(model, bt, slices, draws=None):
@@ -434,12 +450,37 @@ def training_loss(model, bt, slices, draws=None):
 
 
 @torch.no_grad()
-def infer_actions(model, current, context, context_mask, proprio, steps=INFER_STEPS, seed=None, noise=None):
+def check_t_d(model, t_d, steps=INFER_STEPS):
+    """Validate the t_d switch (experiments/2026-12-07-future-conditioning-diagnosis, PLAN "The one change: t_d").
+    None (default) and steps mean every step runs as before. 1 <= t_d < steps holds the video input of step t_d for
+    the later steps; refused for a model whose stored mask is first_frame (its action rows never see the future video
+    tokens, so t_d would change nothing; PLAN Hand-off (iv)). Returns t_d (None stays None)."""
+    if t_d is None:
+        return None
+    if isinstance(t_d, bool) or int(t_d) != t_d or not 1 <= int(t_d) <= steps:
+        raise ValueError(f"t_d {t_d!r}: expected an integer in 1..{steps} (or None for {steps})")
+    t_d = int(t_d)
+    if t_d < steps and getattr(model, "action_mask", "all") == "first_frame":
+        raise ValueError(f"t_d {t_d} < {steps} refused: the model's stored action mask is first_frame (its action rows "
+                         f"see only the first latent frame, so holding the future video changes nothing)")
+    return t_d
+
+
+@torch.no_grad()
+def infer_actions(model, current, context, context_mask, proprio, steps=INFER_STEPS, seed=None, noise=None, t_d=None):
     """Normalized action chunks (B, HORIZON, 7), as FastWAMJoint.infer_action: video and actions start from noise and
     are denoised jointly over `steps` steps, the first latent step reset to the observation after every step.
     current: (B, C, 1, 14, 28) observed latents with source channels already z-scored. noise: optional starting noise
     (video (B, C, LATENT_T, 14, 28), action (B, HORIZON, 7)), so rollouts can draw it per episode, independent of
-    which episodes share a batch; otherwise drawn from `seed`."""
+    which episodes share a batch; otherwise drawn from `seed`.
+    t_d (experiments/2026-12-07-future-conditioning-diagnosis, after Zhou et al. Sec. 4.3): None (default) or steps =
+    the loop above, unchanged. 1 <= t_d < steps: steps 1..t_d as above; at every step k > t_d the video latents and the
+    video timestep passed to _joint_denoise_core are the ones passed at step t_d (its input, not the scheduler's output
+    after it), while the action latents, the action timestep, both scheduler steps and the reset of latent step 0 run as
+    before (the video scheduler's output after step t_d is not read again). t_d = 1 holds latent steps 1 and 2 at the
+    starting noise and the video timestep at tv[0]. Refused (ValueError) when t_d < steps and model.action_mask is
+    first_frame (check_t_d)."""
+    t_d = check_t_d(model, t_d, steps)
     B, C = current.shape[:2]
     dev = current.device
     if noise is not None:
@@ -454,8 +495,25 @@ def infer_actions(model, current, context, context_mask, proprio, steps=INFER_ST
     tv, dv = model.infer_video_scheduler.build_inference_schedule(steps, device=dev, dtype=lat.dtype)
     ta, da = model.infer_action_scheduler.build_inference_schedule(steps, device=dev, dtype=a.dtype)
     mask = _mask(model, B, dev)
-    for t_v, d_v, t_a, d_a in zip(tv, dv, ta, da):
-        pv, pa = model._joint_denoise_core(latents_video=lat, latents_action=a, timestep_video=t_v.expand(B),
+    if t_d is None or t_d >= steps:
+        for t_v, d_v, t_a, d_a in zip(tv, dv, ta, da):
+            pv, pa = model._joint_denoise_core(latents_video=lat, latents_action=a, timestep_video=t_v.expand(B),
+                                               timestep_action=t_a.expand(B), context=ctx, context_mask=cmask,
+                                               attention_mask=mask, fuse_vae_embedding_in_latents=True,
+                                               action_condition=None)
+            lat = model.infer_video_scheduler.step(pv, d_v, lat)
+            a = model.infer_action_scheduler.step(pa, d_a, a)
+            lat[:, :, 0:1] = current
+        return a
+    held = None                                   # (video latents, video timestep) passed at step t_d
+    for k, (t_v, d_v, t_a, d_a) in enumerate(zip(tv, dv, ta, da), start=1):
+        if k <= t_d:
+            lat_in, tv_in = lat, t_v
+            if k == t_d:
+                held = (lat.clone(), t_v.clone())     # a copy: later steps may write lat in place
+        else:
+            lat_in, tv_in = held
+        pv, pa = model._joint_denoise_core(latents_video=lat_in, latents_action=a, timestep_video=tv_in.expand(B),
                                            timestep_action=t_a.expand(B), context=ctx, context_mask=cmask,
                                            attention_mask=mask, fuse_vae_embedding_in_latents=True,
                                            action_condition=None)
diff --git a/world-model-stacking-encoders/src/rollout.py b/world-model-stacking-encoders/src/rollout.py
index e48690a..2222db7 100644
--- a/world-model-stacking-encoders/src/rollout.py
+++ b/world-model-stacking-encoders/src/rollout.py
@@ -243,12 +243,15 @@ class GraphedInfer:
     on first use into one shared memory pool. Replay runs the captured kernels on the inputs copied into the graph's
     static tensors; profile_policy.py checks its actions against the eager path."""
 
-    def __init__(self, model):
+    def __init__(self, model, t_d=None):
         self.model, self.graphs, self.pool = model, {}, torch.cuda.graph_pool_handle()
+        self.t_d = t_d                      # PW.infer_actions(t_d=...); None = every step as before
 
     def _run(self, current, ctx, cmask, prop, lat, a):
         with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
-            return PW.infer_actions(self.model, current, ctx, cmask, prop, noise=(lat, a))
+            if self.t_d is None:
+                return PW.infer_actions(self.model, current, ctx, cmask, prop, noise=(lat, a))
+            return PW.infer_actions(self.model, current, ctx, cmask, prop, noise=(lat, a), t_d=self.t_d)
 
     def _capture(self, args):
         static = [x.clone() for x in args]
@@ -279,23 +282,28 @@ class GraphedInfer:
 class Policy:
     """A trained proxy checkpoint (proxy_wam.py model.pt) with its training normalization."""
 
-    def __init__(self, model, cfg, featurize, t5_dir, device, cuda_graph=False):
+    def __init__(self, model, cfg, featurize, t5_dir, device, cuda_graph=False, t_d=None):
         self.model, self.cfg, self.featurize, self.t5_dir, self.device = model.eval(), cfg, featurize, t5_dir, device
+        # t_d switch (experiments/2026-12-07-future-conditioning-diagnosis): None = every inference step as before;
+        # PW.check_t_d refuses t_d < K for a model whose stored mask is first_frame, here before any episode runs
+        self.t_d = PW.check_t_d(self.model, t_d)
         self.sources = cfg["sources"][1:]
         self.a_norm = PW.MinMax(cfg["action_norm"]["lo"], cfg["action_norm"]["hi"])
         self.s_norm = PW.MinMax(cfg["state_norm"]["lo"], cfg["state_norm"]["hi"])
         self.fstats = {s: (torch.tensor(m, device=device), torch.tensor(sd, device=device))
                        for s, (m, sd) in cfg["feature_stats"].items()}
         self.ctx, self.noise = {}, {}
-        self.graphed = GraphedInfer(self.model) if cuda_graph else None
+        self.graphed = GraphedInfer(self.model, self.t_d) if cuda_graph else None
 
     @classmethod
-    def load(cls, run_dir, t5_dir, vae_path, device, cuda_graph=False):
+    def load(cls, run_dir, t5_dir, vae_path, device, cuda_graph=False, t_d=None):
         ck = torch.load(Path(run_dir) / "model.pt", map_location="cpu", weights_only=False)
         cfg = ck["config"]
         model = PW.build_model(cfg["in_dim"], device, **cfg["model_kw"])
         model.load_state_dict(ck["model"])
-        return cls(model.to(device), cfg, Featurizer(cfg["sources"][1:], vae_path, device), t5_dir, device, cuda_graph)
+        PW.check_t_d(model, t_d)            # refuse before the featurizer loads its encoders
+        return cls(model.to(device), cfg, Featurizer(cfg["sources"][1:], vae_path, device), t5_dir, device, cuda_graph,
+                   t_d)
 
     def context(self, instruction):
         import t5_cache
@@ -331,7 +339,10 @@ class Policy:
         else:
             use_amp = torch.device(dev).type == "cuda"
             with torch.autocast(device_type=torch.device(dev).type, dtype=torch.bfloat16, enabled=use_amp):
-                a = PW.infer_actions(self.model, current, ctx, cmask, prop, noise=noise)
+                if self.t_d is None:
+                    a = PW.infer_actions(self.model, current, ctx, cmask, prop, noise=noise)
+                else:
+                    a = PW.infer_actions(self.model, current, ctx, cmask, prop, noise=noise, t_d=self.t_d)
         return to_exec(self.a_norm.inverse(a.float().cpu().numpy()))
 
 
@@ -548,18 +559,57 @@ def worker_main(conn, env_spec, mujoco_gl, timing_only=False):
 # Main process: job queue and batched inference
 # ---------------------------------------------------------------------------
 
-def record(job, res, config, train_seed, checkpoint):
+def record(job, res, config, train_seed, checkpoint, t_d=None):
+    """One JSON record. t_d (the --t-d switch) is written into the record only when it was given, so a run without
+    --t-d writes exactly the records it wrote before the switch."""
+    extra = {} if t_d is None else {"t_d": int(t_d)}
     if "success" not in res:        # timing-only result: no outcome field, so lp_eval cannot read or score the file
         assert job["benchmark"] in (lp_eval.LP, lp_eval.CLEAN), job["benchmark"]
         return {"benchmark": job["benchmark"], "suite": job["suite"], "episode_id": int(job["episode_id"]),
                 "category": job["category"], "config": config, "train_seed": int(train_seed),
                 "eval_seed": int(job["eval_seed"]), "checkpoint": str(checkpoint), "subset_id": job["subset_id"],
                 "timing_only": True, "steps": res["steps"], "instruction": res["instruction"],
-                "wall_s": res["wall_s"], "worker_peak_rss_mb": res.get("worker_peak_rss_mb")}
+                "wall_s": res["wall_s"], "worker_peak_rss_mb": res.get("worker_peak_rss_mb"), **extra}
     row = lp_eval.result_row(job["benchmark"], job["suite"], job["episode_id"], job["category"], config, train_seed,
                              job["eval_seed"], checkpoint, job["subset_id"], res["success"])
     return {**row, "steps": res["steps"], "instruction": res["instruction"], "wall_s": res["wall_s"],
-            "final_state": res["final_state"], "worker_peak_rss_mb": res.get("worker_peak_rss_mb")}
+            "final_state": res["final_state"], "worker_peak_rss_mb": res.get("worker_peak_rss_mb"), **extra}
+
+
+# Records folders the t_d runs must never write into (stage 2's and the first-frame mask experiment's).
+T_D_FORBIDDEN_DIRS = ("/rollouts/pairings/", "/rollouts/afm/", "/rollouts/baseline-clean-eval/")   # stage 2, the
+#   mask experiment, stage 1 (none's clean seed 41): every records folder a reused t_d = K cell of the future-conditioning
+#   diagnosis lives in, and the mask experiment's (test_t_d_records.py checks the list against the reused cells' Jobs)
+
+
+def check_t_d_out(out, t_d):
+    """With --t-d: the records file name carries "td<t_d>", the file is not in stage 2's or the mask experiment's
+    records folders, and an existing file holds only records of this t_d. Without --t-d: an existing file must hold
+    no record that carries a t_d (one rate never mixes t_d values). Raises SystemExit."""
+    out = Path(out)
+    if t_d is not None:
+        if not re.search(rf"(^|[^0-9a-z])td{int(t_d)}(?![0-9])", out.name):
+            raise SystemExit(f"--t-d {t_d}: the records file name {out.name} must carry 'td{int(t_d)}'")
+        bad = [d for d in T_D_FORBIDDEN_DIRS if d in str(out.resolve()) + "/" or d in str(out) + "/"]
+        if bad:
+            raise SystemExit(f"--t-d {t_d}: {out} is in a records folder of another experiment ({bad[0]})")
+    if out.exists():
+        for line in out.read_text().splitlines():
+            if line.strip():
+                got = json.loads(line).get("t_d")
+                if got != (None if t_d is None else int(t_d)):
+                    raise SystemExit(f"{out} holds a record with t_d {got}, this run has t_d {t_d}: one file, one t_d")
+
+
+def write_run_config(out, cfg):
+    """With --t-d: <out>.run-config.json, the run's settings (t_d among them), written once; a resume must have the same
+    settings (else SystemExit). The same JSON is printed on one 'RUN CONFIG' line for the pod log."""
+    p = Path(str(out) + ".run-config.json")
+    text = json.dumps(cfg, sort_keys=True)
+    if p.exists() and p.read_text() != text:
+        raise SystemExit(f"{p} holds other settings than this run's: use the same flags or a new --out")
+    p.write_text(text)
+    return p, text
 
 
 def done_keys(path, timing_only=None):
@@ -763,6 +813,11 @@ def main():
                     "replaces --subset and --clean")
     s2.add_argument("--monitor-s", type=float, default=600.0, help="log GPU, CPU and memory use every this many "
                     "seconds (0 = off)")
+    s2.add_argument("--t-d", type=int, default=None, help="denoising step after which the video input to the joint "
+                    "forward pass is held (proxy_wam.infer_actions t_d; 1..10). Omitted: every step as before and no "
+                    "t_d in the records. Given: written into every record and <out>.run-config.json; the --out name "
+                    "must carry 'td<t_d>'; refused for a first_frame-mask checkpoint when < 10 "
+                    "(experiments/2026-12-07-future-conditioning-diagnosis)")
     s2.add_argument("--out", required=True, help="JSONL, one writer per file")
     args = p.parse_args()
     t0 = time.time()
@@ -847,13 +902,29 @@ def main():
         all_jobs = make_jobs(sub, args.clean, clean, tuple(int(x) for x in args.eval_seeds.split(",")), args.clean_seed)
     jobs = order_jobs(all_jobs, args.order_seed)[i::n]
     check_resume(jobs, args.out, args.timing_only)      # before the model load: a mixed-mode file fails fast
+    check_t_d_out(args.out, args.t_d)
     torch.set_num_threads(args.torch_threads)
-    policy = Policy.load(args.run_dir, args.t5, args.vae_path, args.device, cuda_graph=args.cuda_graph)
+    if args.t_d is None:
+        policy = Policy.load(args.run_dir, args.t5, args.vae_path, args.device, cuda_graph=args.cuda_graph)
+    else:
+        policy = Policy.load(args.run_dir, args.t5, args.vae_path, args.device, cuda_graph=args.cuda_graph,
+                             t_d=args.t_d)
     cfg = policy.cfg
     log(f"checkpoint {args.run_dir}: config {cfg['config']} seed {cfg['seed']} commit {cfg['git_commit']}; "
         f"{len(jobs)} jobs in shard {i}/{n}, order seed {args.order_seed}; torch threads {args.torch_threads}, cuda graph {args.cuda_graph}, timing only {args.timing_only}")
     meta = {"config": cfg["config"], "train_seed": int(cfg["seed"]), "checkpoint": str(args.run_dir)}
     Path(args.out).parent.mkdir(parents=True, exist_ok=True)
+    if args.t_d is not None:
+        meta["t_d"] = int(args.t_d)
+        run_cfg = {"t_d": int(args.t_d), "infer_steps": PW.INFER_STEPS, "run_dir": str(args.run_dir),
+                   "config": cfg["config"], "train_seed": int(cfg["seed"]),
+                   "action_mask": cfg["model_kw"].get("action_mask", "all"), "subset": args.subset,
+                   "eval_seeds": args.eval_seeds, "clean": args.clean, "clean_seed": args.clean_seed,
+                   "order_seed": args.order_seed, "shard": args.shard, "cuda_graph": bool(args.cuda_graph),
+                   "timing_only": bool(args.timing_only), "lp_timing_shard": args.lp_timing_shard,
+                   "out": str(args.out)}
+        _, text = write_run_config(args.out, run_cfg)
+        log(f"RUN CONFIG {text}")
     n_rec, n_err = run_jobs(jobs, policy.act, args.envs, args.out, meta, log=log, gather_s=args.gather_s,
                             timing_only=args.timing_only, monitor_s=args.monitor_s)
     if n_err:
```

## 2026-12-09T03:26Z Smoke Job done: every check passed; numbers for the lead; Job and ConfigMap deleted [agent]

All lines below are verified: read from the pod log saved as `results/smoke/stacking-encoders-fcd-smoke-dinov3-s0-td1-0-drvxz.log` in the main checkout (sha256 38b84ce23779, 34,572 bytes; no token string in it), with the pod JSON and job.json beside it.

- **Pod:** `-0-drvxz` on nautilus-it-gpu06 (NVIDIA L4, driver 615.71.09), created 2026-12-08T23:10:37Z, container 2026-12-09T02:21:58Z to 02:44:01Z (queue 3.19 h, run 0.37 h), exit 0. `SRC_GIT_COMMIT=3d2a1cb5ba7b7c33ea3a84526ba980be4d37d178`; all 13 ConfigMap keys "OK" against the rendered hashes; env bundle key 9182f8131559; `=== MODEL 81356eb8c77e...d59fa`, "model.pt sha256 equals the pinned value".
- **gpu_checks.py, as printed** (header: "checkpoint /mnt/runs/runs/pairings-dinov3-s0: config dinov3, in_dim 1072, mask all"):
  - `(i) eager B=1: t_d None 0, t_d 10 0`; `(i) graph B=1: t_d None 0, t_d 10 0`; `(i) graph vs eager B=1: 0`
  - `(i) held path graph vs eager B=1: t_d None 0, t_d 10 0, t_d 1 0, t_d 5 0, t_d 8 0`
  - `(i) eager B=4: t_d None 0, t_d 10 0`; `(i) graph B=4: t_d None 0, t_d 10 0`; `(i) graph vs eager B=4: 0`
  - `(i) held path graph vs eager B=4: t_d None 0, t_d 10 0, t_d 1 0, t_d 5 0, t_d 8 0`
  - `(iii) only the action latents changed, fp32: video-expert modules 183, largest |change| 0, video prediction 0, action prediction 18.2`
  - `(iii) only the action timestep changed, fp32: video-expert modules 183, largest |change| 0, video prediction 0, action prediction 7.64`
  - `(iii) control: future video changed: 46.7`
  - `(iii) only the action latents changed, bf16 autocast: video-expert modules 183, largest |change| 0, video prediction 0, action prediction 18.3`
  - `(iii) only the action timestep changed, bf16 autocast: video-expert modules 183, largest |change| 0, video prediction 0, action prediction 7.64`
  - `(iii) control: future video changed: 46`
  - `(vi) infer_actions ms per call, B=4, graph: t_d None 1048.9, t_d 1 1052.0`
  - `GPU CHECKS OK`
- **Against RUN.md step 5:** every (i) line is 0 (eager and CUDA graph, t_d None and 10, against the BASE loop). The held path through the CUDA graph against eager is 0 at t_d 1, 5 and 8, beside 0 at t_d None and 10, so the lead's "more than about ten times the t_d 10 figure" stop does not arise (0 against 0). Every (iii) line is 0 with the control above 0 (46.7 and 46), and the action prediction does change (18.2, 7.64), so the zeros are not a dead path. (vi): the switch costs 3.1 ms on 1,049 ms per call (0.3%).
- **RUN CONFIG, as printed (the lead asked for it):** `RUN CONFIG {"action_mask": "all", "clean": 1, "clean_seed": 41, "config": "dinov3", "cuda_graph": true, "eval_seeds": "41,42,43", "infer_steps": 10, "lp_timing_shard": null, "order_seed": -1, "out": "/mnt/proxy/rollouts/fcd/dinov3-s0/smoke/smoke-td1-e41-try1.jsonl", "run_dir": "/mnt/runs/runs/pairings-dinov3-s0", "shard": "0/1", "subset": null, "t_d": 1, "timing_only": true, "train_seed": 0}`. The line before it: "checkpoint /mnt/runs/runs/pairings-dinov3-s0: config dinov3 seed 0 commit c2a2e1644573b126b0a083bbdccaabd02474525a" (the checkpoint's own training commit, as stage 2's train logs carry).
- **Rollout (timing only, no outcome):** "finished: 40 records, 0 errors in 754s (191 episodes/h); 1025 policy calls, mean batch 1.9, policy busy 90%". Records file `smoke-td1-e41-try1.jsonl`: body sha256 equal to its "=== FILE" line (5e0d98c000e7), 15,009 bytes, 40 lines, 40 unique (suite, episode, seed) keys, 10 per suite, every record `"t_d": 1` and `timing_only`, no `success` key in any record; mean episode wall time 73.3 s. "[errors] no .errors.jsonl for this shard".
- **GPU use (NRP's 40% rule):** `[gpu-summary] rollout-envs4: 26 samples, mean 91.6%`; gpu-checks 94.8%; restore 0.0% (5 samples, the environment unpack); all 78.9%. So `--envs 4` stays (stage 1 rule: raise only under 40%). GPU memory max 16,422 of 23,034 MiB.
- **One thing to know, not a failure:** `[cgroup] memory.peak 35085529088 bytes` = 32.68 GiB against the pod's 33Gi limit (99%). At exit: anon 1.7 MB, page cache 21.3 GB, so the peak is mostly page cache, which the kernel gives back under pressure (speculative that it would always do so in time). The template's memory values are stage 2's, unchanged; whether stage 2's pods sat as close is not read here. For the lead: say if the evaluation Jobs should ask for more memory; that would be a template change.
- **Cleanup (verified, kubectl at 03:24Z):** Job `stacking-encoders-fcd-smoke-dinov3-s0-td1` and ConfigMap `stacking-encoders-fcd-smoke-src` deleted; nothing with fcd in its name is left in aria-world. The 40 timing records stay on the volume at `/mnt/proxy/rollouts/fcd/dinov3-s0/smoke/`. Ledger row added.
- **Not done:** no Part B Job, no evaluation Job: each needs the user's go in this window, and the lead reads these numbers first (PLAN amendment 2026-12-08).
- **Next step:** the lead's reading of this entry; then, on the user's go, the Part B dry run (RUN.md step 6).

## 2026-12-09T04:10Z The lead's reading of the smoke; Part B dry-run Job submitted [agent]

- **The lead's reading of the smoke (cross-session message, 2026-12-09 03:30Z, on the raw pod log, sha256 38b84ce23779 equal to mine):** passes RUN.md step 5 on every line; no template change for memory (the cgroup peak at the 33Gi limit is the usual state of these evaluation pods in the saved stage 2, mask and pair logs, and they finished; keeping stage 2's template keeps the new cells on the reused cells' pod settings); if a diagnosis pod is ever OOMKilled (host memory, not CUDA), stop and tell the lead before any rerun. The gate "the lead reads the smoke before any evaluation Job is asked for" is met: the Part B dry run, then the full Part B Job after its done-check lines and gpu-summary are read, and the Part A evaluation Jobs (LIBERO-Plus at t_d = 1 first) may each be asked of the user, each its own go, the pair's LIBERO-Plus pods counted against the 16-GPU gate. Also the lead, 2026-12-08 23:20Z: RUN.md step 3's sentence "differs only by the switch" is looser than the diff (the 23:12Z entry is the exact account); to be fixed at the next PR that touches RUN.md.
- **Go:** the user, typed in the experiment window at about 04:07Z: "yeah you can go on the L4 dry run" (after my ask for the Part B dry-run Job: one L4, about an hour or two by my estimate, checks the measurement on all eight models, no result yet). This is a go for the dry run only, not for the full Part B Job or any evaluation Job.
- **Gate (verified, kubectl):** the pair's LIBERO-Plus Job has 6 active pods (4 Running, 2 Pending); with this Job's 1 L4: 7 of 16.
- **ConfigMap `stacking-encoders-fcd-partb-src` (created 04:08Z, label experiment=stacking-fcd):** 10 keys from `git show $C:` with `$C` = 3d2a1cb (`future_quality.py` from this folder, `imagined_future_test.py` from `../2026-11-15-pretrained-start-pairings/diagnosis/`, and `rollout.py`, `lp_eval.py`, `proxy_wam.py`, `t5_cache.py`, `diagnostics.py`, `setup_env.sh`, `setup_sim.sh`, `env_bundle.sh` from `src/`). Server dry run first; every key read back from the cluster with sha256 equal to git's and to the hash rendered into the manifest (verified). First 12 hex: future_quality.py 14f4a52a4f6f, imagined_future_test.py dc1f6bdae152, the other eight as in the 23:12Z entry.
- **Render:** `python3.11 jobs/render.py partb --mode dryrun --commit $C`: "partb mode dryrun, try 1, eight checkpoints", no FILL_ placeholder left; manifest sha256 `eab2a32afb73e66b8ce2fe9a363c03f3780bbc316d7c3bd6526d57f7fe7f3be5`, copy in the main checkout's `results/partb-dryrun/job-partb-dryrun.yaml`.
- **Submitted 2026-12-09T04:08:41Z (server dry run first):** Job `stacking-encoders-fcd-partb-dryrun`, pod `-p9n2g`, one NVIDIA L4, 4 CPU / 16Gi (limits 4800m / 19Gi), pod deadline 25,200 s, Job deadline 79,200 s (counts queue time), FailJob exit codes 2, 3, 4, 10, 13, 15, 19, one retry otherwise. Eight checkpoints with their sha256 pins (RUN.md "Pinned"). Output `/mnt/proxy/future-quality/fcd-partb-dryrun-try1-<date>/`. Test-set use: none (training clips only, no simulator).
- **State at 04:09Z:** Pending, in the same L4 pool as the pair's last pieces.
- **Next step (RUN.md step 6):** read the dry run's done-check lines (stored mask per checkpoint as its row says, arm I against `infer_actions` 0, clip list identical, no statistic) and its `[gpu-summary]` lines (say which phase is low before the full Job is asked for); ledger row; log to `results/partb-dryrun/`; delete the Job (the ConfigMap stays for the full Part B Job if the user gives that go, otherwise it is deleted). Numbers to the lead.

## 2026-12-09T06:35Z Part B dry run done: done checks pass; GPU use and memory read before the full Job is asked for [agent]

Verified lines are read from the pod log saved as `results/partb-dryrun/stacking-encoders-fcd-partb-dryrun-p9n2g.log` in the main checkout (sha256 cdb8cf24c1bb, 29,087 bytes), with the pod JSON, job.json and `result.json` (cut from the log; body sha256 7f024f70b9d0 equal to its "=== FILE" line, 12,767 bytes).

- **Pod:** `-p9n2g` on nautilus-it-gpu06 (L4), created 04:08:41Z, container 05:25:39Z to 06:28:22Z (queue 1.28 h, run 1.05 h), exit 0. `$C` 3d2a1cb; the 10 ConfigMap keys OK; "the eight model.pt sha256 equal the pinned values" (the eight `=== MODEL` lines equal RUN.md "Pinned"); "[test] rc 0, 3470 s wall".
- **Done checks, as printed (`=== DONE CHECKS (PLAN Hand-off (vii))`):** for each of J:none, J:dinov3, J:c-radiov4, J:dinov3+c-radiov4: "stored mask all (asserted), arm I vs infer_actions largest absolute difference 0 (expected 0)"; for each of F:none, F:dinov3, F:c-radiov4, F:dinov3+c-radiov4: "stored mask first_frame (asserted), arm I vs infer_actions largest absolute difference 0 (expected 0)"; "clip list identical across the eight checkpoints: True (8 clips run); clips without a valid action step in the first 10: 0". In `result.json`: `pipeline_checks.mask` stored = model for all eight; `inputs` max_abs_diff 0.0 for all eight; `data_stats` every flag True; `arm_I_vs_infer_actions` 0.0 for seeds A and B in all eight; "dry_run_note": "statistics computed on 8 clips and withheld" (no statistic in the file: no e_VAE, e_enc, rho, zone or case key). RUN.md step 6's dry-run reading is met.
- **Time per checkpoint (verified, the "ready in" and "batch 1/1" lines):** load 271 / 160 / 479 / 647 s (J: none, dinov3, c-radiov4, dinov3+c-radiov4) and 416 / 507 / 524 / 283 s (F, same order): mean 411 s. The one batch of 8 clips: 11.8 / 16.0 / 29.0 / 23.9 and 9.6 / 19.4 / 15.7 / 19.7 s (a first batch, with its file reads and warm-up).
- **Memory (verified, result.json `timing` and the trap):** child VmHWM 14.80 to 14.95 GB per checkpoint, RssAnon at the end 8.29 to 8.54 GB; `[cgroup] memory.peak 20401094656 bytes` = 19.0 GiB, the pod's limit, with anon 1.7 MB and page cache 5.7 GB at exit, so the peak is page cache. These equal stage 2's imagined-future FULL run on the same template (its LOG line 1157: child VmHWM 14.74 to 15.01 GB, cgroup peak 20.40 GB, no OOM), so no memory change is proposed for the full Job. GPU peak allocated 10.7 to 11.3 GB of the L4's 23.
- **GPU use (verified):** `[gpu-summary] test: 116 samples, mean 1.8%`; `model-sha-and-restore: 10 samples, mean 0.0%`; `all: 126 samples, mean 1.6%`. The low phase is the whole test phase of a dry run: about 55 of its 58 minutes were the eight checkpoint loads and about 2.4 minutes were the eight batches (two 100% samples, at 06:05:09Z and 06:23:10Z, fall in batches). As RUN.md step 6 expected, this does not predict the full run.
- **What the full run's GPU use may be (speculative, arithmetic from measured points; for the lead and the user before the go):** stage 2's full imagined-future run did 9 sample passes per clip at a batch median of 18.2 to 19.5 s and loads of 424 to 691 s, and its test phase averaged 68.6% (LOG line 1157), which puts the GPU near 97% while batches run. Part B does 2 passes per clip (arm I, seeds A and B), so a steady batch may take about 2/9 of that, about 4 to 5 s, and 75 batches about 5 to 6 minutes per checkpoint, beside a load of about 7 minutes. That gives a test-phase mean of roughly 40 to 45%, and the whole Job about 1.7 to 2 h. So the full Part B Job would sit near NRP's 40% line, not clearly above it, because half of its time is checkpoint loading from CephFS. The steady batch time is not measured (the dry run has only a first batch), so the real figure could be lower or higher. Nothing in the Job can change this without a code change (for example loading the next checkpoint while the current one computes), which is the lead's call.
- **Cleanup (verified, kubectl):** Job `stacking-encoders-fcd-partb-dryrun` deleted after the log, pod JSON and job.json were saved. ConfigMap `stacking-encoders-fcd-partb-src` is KEPT for the full Part B Job (same 10 keys; deleted with that Job, or at once if the user says no). The dry run's output folder `/mnt/proxy/future-quality/fcd-partb-dryrun-try1-20261209-052539/` stays on the volume. Ledger row added.
- **Not done:** the full Part B Job (needs the user's go, asked with the GPU-use note above). No evaluation Job.
- **Next step:** the user's go for the full Part B Job; in parallel the lead's view on the 40% question.

## 2026-12-09T21:14Z [agent] Full Part B Job submitted (logged at submit, before any outcome).
- **Go:** the owner, typed in the vis-experiment window on 2026-12-09 at about 21:12Z: "yeah go for the full part b job as well". Asked with the GPU-use note of the 06:35Z entry (test-phase mean projected near NRP's 40% line because checkpoint loads take about half the run; speculative). The lead's view (its message of 06:35Z): as rendered, no prefetch change; if the Job still runs at 2.5 h with its GPU average under 40%, tell the lead and do not stop it on that ground alone.
- **Job (verified):** `stacking-encoders-fcd-partb-full`, created 2026-12-09T21:12:50Z, uid 7739d315; pod `-wbwfh` Pending at 21:12:59Z. One L4, 4 CPU / 16Gi (limits 4800m / 19Gi), as the dry run. Rendered with `jobs/render.py partb --commit 3d2a1cb` at `origin/main` `86881b8` (no change under `jobs/`, `RUN.md` or `src/` since the dry run's render at `4069155`: `git diff --stat` empty); manifest sha256 `19c598413076` (copy in `results/partb/job-partb-full.yaml`). Its diff against the dry-run manifest is five lines: the header comment, the Job name, the two `mode` labels and `MODE` "full".
- **ConfigMap (verified before the submit):** `stacking-encoders-fcd-partb-src` (kept from the dry run), 10 keys, each sha256 equal to `git show 3d2a1cb:<file>`. Server dry run "created (server dry run)", then created.
- **Gate:** our GPUs held or Pending before this Job: 0; with it: 1 (gate 16).
- **Test-set use:** none; Part B reads held-out training-distribution clips, no simulator (PLAN). Outputs to `/mnt/proxy/future-quality/fcd-partb-full-try1-<date>/`.
- **Next step (RUN.md step 7):** GPU look about 15 minutes after start; at the end, exit 4 or any "(viii)" relative difference above 1% is a stop-and-ask; otherwise `result.json` to `results/partb/`, the numbers and the SUMMARY line to the lead before anyone names the case; ledger row; delete the Job and the ConfigMap.

**Added 2026-12-10T00:40Z [agent]: hand-off while the full Part B Job waits in the queue.**
- **State (verified, kubectl):** `stacking-encoders-fcd-partb-full` pod `-wbwfh` still Pending since 2026-12-09T21:12:50Z (about 3.5 h). Last scheduler event: "4m52s Warning FailedScheduling pod/stacking-encoders-fcd-partb-full-wbwfh 0/537 nodes are available: 1 Insufficient cpu, 2 Insufficient nvidia.com/gpu, 22 node(s) were unschedulable, 226 node(s) had untolerated taint(s),". Only the two L4 nodes match the Job, and other tenants hold them. Job deadline 79,200 s from creation (2026-12-10T19:12Z); pod deadline 25,200 s from its start.
- **Nothing else of this session runs:** the pair's LIBERO-Plus Job is deleted (PR #198 merged), the sizing rental is destroyed (sizing LOG 2026-12-09T22:33Z). ConfigMaps kept: `stacking-encoders-fcd-partb-src` (this Job's) and `stacking-encoders-afm-eval-src`.
- **For whoever picks this up (a fresh session included):** start `results/tools`-style watcher `fcd-watch.sh` (scratchpad; it saves the pod log and pod JSON into `results/partb/` when the pod ends) or do one-shot checks. When the pod starts: one GPU look about 15 minutes in. At the end, RUN.md step 7: exit 4 or any "(viii)" relative difference above 1% is a stop-and-ask; otherwise cut `result.json` from the log (sha256 against its "=== FILE" line) into `results/partb/`, send the numbers and the SUMMARY case line to the lead (the lead names the case), add the ledger row, delete the Job and the ConfigMap. The lead's guard: if the Job still runs at 2.5 h with its GPU average under 40%, tell the lead; do not stop it on that ground alone. A finished Job stays 24 h (`ttlSecondsAfterFinished`), so its log can still be saved in that window.
- **Not yet asked of the owner:** the Part A evaluation Jobs (one go each), which wait for this Job by the session's own ordering, and an option if the L4 queue stays stuck (a twin Job on another card type would be a change to the plan's L4-only rule, so it is the lead's and the owner's call).

## 2026-12-10T07:24Z [agent] Full Part B Job replaced with the same manifest and a 4-day Job deadline (logged at submit, before any outcome).
- **Why:** the first submit's pod `-wbwfh` stayed Pending from 2026-12-09T21:12:51Z for 10.2 h and never started: both L4 nodes that match the Job were full (Prometheus at 07:19Z: 16 of 16 GPUs requested by other namespaces on nautilus-it-gpu05 and on nautilus-it-gpu06; scheduler "2 Insufficient nvidia.com/gpu"). Its Job deadline of 79,200 s would have failed it at 2026-12-10T19:12Z.
- **Go:** the owner, typed in the vis-experiment window at about 07:22Z: "replace with a longer deadline" (the lead's recommendation of 07:25Z by its own clock: no twin on another card, because `future_quality.py` refuses another card and (viii) compares against L4 numbers). Not a go for any Part A Job.
- **Old Job deleted (verified):** `stacking-encoders-fcd-partb-full` uid 7739d315 at 07:23:27Z, pod still Pending (its JSON in `results/partb/stacking-encoders-fcd-partb-full-wbwfh.pending.pod.json`, the Job's in `job-first-submit.json`). No container ever started; no output folder was written by it.
- **New Job (verified):** same name, created 2026-12-10T07:23:40Z, uid 44c1132b, pod `-dw7rl` Pending. Manifest sha256 `21de308b741f` (`results/partb/job-partb-full-deadline4d.yaml`): the first submit's rendered file with one spec line changed by hand, Job `activeDeadlineSeconds` 79200 -> 345600 (4 days; this session's choice of length), plus one comment line saying so; `diff` shows only those two. Pod deadline, resources, image, command, `MODE` "full" unchanged. ConfigMap `stacking-encoders-fcd-partb-src` read back again before the submit: 10 keys, each sha256 equal to git at `3d2a1cb`. Server dry run, then created.
- **Gate:** our GPUs held or Pending: 1 (gate 16). **Test-set use:** none.
- **Next step:** unchanged (the hand-off line above): GPU look 15 minutes after start, RUN.md step 7 at the end.

## 2026-12-10T11:37Z [agent] Full Part B Job done: exit 0, every done check passed, result.json saved. The script's lines are below unedited; the case is the lead's to name.
- **Pod (verified, saved pod JSON and log in `results/partb/`, log sha256 `0eaf361ba30a`):** `stacking-encoders-fcd-partb-full-dw7rl` on nautilus-it-gpu06, created 07:23:40Z, container 09:15:06Z to 11:35:39Z, exit 0 ("=== exit 0"; "[test] rc 0, 7876 s wall"). Queue 1.86 h (after the first submit's 10.18 h), run 2.34 h. Output `/mnt/proxy/future-quality/fcd-partb-full-try1-20261210-091506/`. Eight "=== MODEL" lines, the pair's 73fd18ce among them.
- **Done checks (vii) (verified, log lines 450 to 459):** all eight "stored mask <all | first_frame> (asserted), arm I vs infer_actions largest absolute difference 0 (expected 0)"; "clip list identical across the eight checkpoints: True (600 clips run); clips without a valid action step in the first 10: 0".
- **Done check (viii) (verified; the stop-and-ask line is 1%):** every relative difference against stage 2 LOG line 1166 is at most 0.0046%:
  - vae_ratio dinov3: stored 1.1773, rerun 1.177311, relative difference 0.0009%
  - vae_ratio c-radiov4: stored 1.1993, rerun 1.199308, relative difference 0.0007%
  - vae_ratio dinov3+c-radiov4: stored 1.2067, rerun 1.206679, relative difference 0.0017%
  - enc_mse dinov3: stored 0.5797, rerun 0.579673, relative difference 0.0046%
  - enc_true_mean_square dinov3: stored 0.8069, rerun 0.806906, relative difference 0.0007%
  - enc_mse c-radiov4: stored 0.5989, rerun 0.598911, relative difference 0.0018%
  - enc_true_mean_square c-radiov4: stored 0.8879, rerun 0.887905, relative difference 0.0005%
- **SUMMARY, the script's lines unedited (verified; "[one training seed per checkpoint; a lead, not a finding]"):**
  - J:dinov3: rho 1.1773 [1.1609, 1.1962] (A 1.1808, B 1.1739); seed zones worse / worse, pooled worse, final 'worse'
  - J:c-radiov4: rho 1.1993 [1.1828, 1.2181] (A 1.2018, B 1.1968); seed zones worse / worse, pooled worse, final 'worse'
  - J:dinov3+c-radiov4: rho 1.2067 [1.1900, 1.2249] (A 1.2110, B 1.2024) (descriptive)
  - F:dinov3: rho 1.1724 [1.1551, 1.1927] (A 1.1805, B 1.1645); seed zones worse / worse, pooled worse, final 'worse', vs joint: excess carries over
  - F:c-radiov4: rho 1.1814 [1.1637, 1.2009] (A 1.1840, B 1.1787); seed zones worse / worse, pooled worse, final 'worse', vs joint: excess carries over
  - F:dinov3+c-radiov4: rho 1.1875 [1.1709, 1.2057] (A 1.1877, B 1.1872) (descriptive)
  - case: B1: B1: both encoders 'worse' under the joint mask and 'excess carries over': the encoder models imagine the picture worse whatever the action part may read (crowding, in its video-prediction form).
- **Per-checkpoint errors, the script's lines unedited:**
  - J:none: vae mse 0.20313 (true mean square 0.69979)
  - J:dinov3: vae mse 0.23915 (true mean square 0.69979); dinov3 mse 0.57967 (true mean square 0.80691)
  - J:c-radiov4: vae mse 0.24362 (true mean square 0.69979); c-radiov4 mse 0.59891 (true mean square 0.8879)
  - J:dinov3+c-radiov4: vae mse 0.24511 (true mean square 0.69979); dinov3 mse 0.74467 (true mean square 0.80691); c-radiov4 mse 0.96161 (true mean square 0.8879)
  - F:none: vae mse 0.20554 (true mean square 0.69979)
  - F:dinov3: vae mse 0.24098 (true mean square 0.69979); dinov3 mse 0.61148 (true mean square 0.80691)
  - F:c-radiov4: vae mse 0.24282 (true mean square 0.69979); c-radiov4 mse 0.63425 (true mean square 0.8879)
  - F:dinov3+c-radiov4: vae mse 0.24408 (true mean square 0.69979); dinov3 mse 0.75186 (true mean square 0.80691); c-radiov4 mse 0.97046 (true mean square 0.8879)
- **result.json (verified):** cut from the log, sha256 `cb00ed34c07b...` and 128,815 bytes equal to its "=== FILE" line; saved as `results/partb/result.json`.
- **GPU use (verified, "[gpu-summary]"):** test phase 263 samples, mean 34.9%; restore phase 19 samples, 0.0%; all 282 samples, 32.5%. Below the 40 to 45% projected on 2026-12-09 (speculative then): each checkpoint spent about 6 to 15 minutes loading at 0% and about 5 minutes at 100% (pattern read at 09:41Z and 11:15Z). The pod ran 2.34 h, under the 2.5 h at which the lead asked to be told, and under NRP's 180-minute minimum for the idle list (the lead's reading of the portal code). Told to the lead with this entry.
- **Memory (verified, "[cgroup]"):** memory.peak 20,401,094,656 B (19.0 GiB, the limit; page cache as in the dry run: "file 8793722880 (page cache)", anon 1.7 MB at exit).
- **Test-set use:** none (held-out training-distribution clips, no simulator).
- **Cleanup (verified, kubectl):** Job `stacking-encoders-fcd-partb-full` and ConfigMap `stacking-encoders-fcd-partb-src` deleted after the log, pod JSON, `job.json` and `result.json` were saved. Left in aria-world from this session: ConfigMap `stacking-encoders-afm-eval-src` only. Ledger row in this commit.
- **Not done:** no reading in words by this session; the SUMMARY case line goes to the lead first (its message of 2026-12-09 06:35Z, point 4).
- **Next step:** the lead reads `result.json`; the Part A evaluation Jobs each need the owner's go.

## 2026-12-10T19:23Z [agent] Submit: first Part A Job, LIBERO-Plus at t_d = 1 for `none` (test-set use, logged at submit, before any outcome)
- **Go:** the owner, typed in the vis-experiment window at about 19:17Z: "go for the first part A job". Read as the first Job of RUN.md step 9 and PLAN Part A cell 1 in their listed order (none, dinov3, c-radiov4): LIBERO-Plus at t_d = 1 for `none`. It covers this one Job; `dinov3` and `c-radiov4` each need their own go.
- **Before it (verified):** the smoke was read by the lead (entry 2026-12-09T04:10Z) and Part B is done (entry 2026-12-10T11:37Z; the lead's recount is in the direction LOG, 0bd9488).
- **Mac checks rerun before the render (verified, this session, `venv-train`; each script's last line):** `test_t_d_switch.py`, `test_t_d_records.py`, `test_future_quality.py`, `analysis/test_part_a_reading.py`, `jobs/test_render.py`, `src/test_action_mask.py` "all ok"; `src/test_rollout.py`, `src/test_lp_eval.py` "all checks passed"; `test_imagined_future_test.py` "19 tests passed"; `jobs/render.py derive` every replacement matched. The 11 evaluation files are unchanged from `$C` to the render worktree's head 86881b8 (`git diff --stat`: only the sizing files and this LOG differ).
- **ConfigMap `stacking-encoders-fcd-eval-src` (created 19:21:47Z, label experiment=stacking-fcd):** 11 keys, each written from `git show 3d2a1cb:world-model-stacking-encoders/src/<key>`; server dry run first; read back from Nautilus, every key's sha256 equal to git's (verified). First 12 hex: rollout.py 20c2367a6525, lp_eval.py 96efd9cbfe5e, proxy_wam.py 94052be0ea15, t5_cache.py 61181a74af88, diagnostics.py 7af1f7aa2d59, extract_fastwam.py 1d7ea0295501, extract_features.py f334c5604f31, fastwam_data.py 81993810937d, setup_env.sh 880c47cbe741, setup_sim.sh bf9651099926, env_bundle.sh f3017146fd7e. The same 11 hashes are in the manifest (each found once; the pod exits 19 on a difference).
- **Render (verified):** `python3.11 jobs/render.py lp none --t-d 1 --parallel 16 --commit 3d2a1cb5ba7b7c33ea3a84526ba980be4d37d178`: "lp none seed 0 t_d 1: 16 shards, parallel 16, rate 166/h, cap 81600 s, pod 84000 s, Job 324000 s, envs 4, try 1, checkpoint /mnt/proxy/runs/baseline-none-s0 (b25e63e61d62)", no FILL_ placeholder left. Manifest sha256 `7b847b0f20a1adb8a428ad28eb7e46a09b08aff7b29c48db9fcd584ac34d9fa2`, copy in `results/lp/none-td1/job-lp-none-s0-td1.yaml` (gitignored). `diff` against the pair's submitted LIBERO-Plus manifest (mask experiment's template): header, Job name, labels (experiment, config, td), parallelism, the two deadlines, TAG, ROLL and OUT (new folder), banner, ConfigMap name and its three changed hashes (rollout.py, lp_eval.py, proxy_wam.py), the inverted mask guard, `--t-d $TD`, SRC_GIT_COMMIT, EXPECT_MODEL_SHA, CONFIG, CFGK, TD, RUN_DIR, no HF_TOKEN (config none), ROLLOUT_CAP_S. Nothing else.
- **Parallelism 16 is this session's packing choice** (PLAN "Compute": "Packing is the experiment session's"): nothing else of this direction is on Nautilus, so the whole gate goes to this Job.
- **Gate (verified, STANDARDS line 50):** our pods before the submit: 0. With this Job: 16 GPUs held or pending, the gate's limit (more than 16 is stop-and-ask). So no other GPU Job of this direction can be added while all 16 are active without asking first.
- **Submitted 2026-12-10T19:22:05Z (kubectl, namespace aria-world; server dry run first):** Job `stacking-encoders-fcd-lp-none-s0-td1`, uid d3f83f16, Indexed, 16 completions, parallelism 16, `backoffLimitPerIndex` 2, FailJob exit codes 2, 10, 13, 15, 19, 21, one NVIDIA L4 per pod (us-west, driver above 569), 4 CPU / 28Gi (limits 4800m / 33Gi), image pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime, pod deadline 84,000 s, Job deadline 324,000 s (90 h from creation = 2026-12-14T13:22Z, queue time included), `ttlSecondsAfterFinished` 86,400. Records: `/mnt/proxy/rollouts/fcd/none-s0/td1/lp-td1-shard<i>of16-try1.jsonl` with `.run-config.json`.
- **State at 19:22:16Z (verified):** 16 pods Pending. The two L4 nodes were full at 07:19Z today (16 of 16 on each), and the Part B pod waited 1.86 h after its resubmit; when these start is not known. If the Job deadline passes with shards unfinished, the records stay on the volume and a resubmit resumes them (a new go).
- **Test-set use (planned, PLAN "Test-set use"):** LIBERO-Plus, all 10,030 episodes x evaluation seeds 41, 42, 43 (30,090 rollouts), checkpoint /mnt/proxy/runs/baseline-none-s0/model.pt, sha256 b25e63e6... (`none`, training seed 0, joint mask), inference with t_d = 1. No outcome exists or has been read when this is written.
- **Watching:** `results/lp/fcd-lp-watch.sh` (copy of the scratchpad watcher; saves each finished pod's log and pod JSON into `results/lp/none-td1/`).
- **Next step:** first-minutes check on the first Running shard (RUN CONFIG line with "t_d": 1, model pin, GPU use, episodes per hour, memory); then per shard: exit 0, body sha256, coverage; ledger rows; delete the Job when 16 of 16 are saved. Counts go to the lead for the recount; no zone or case from this session. The ConfigMap stays for the other Part A Jobs.

**Added 2026-12-10T23:22Z [agent]: first-minutes check of the Part A Job (LIBERO-Plus at t_d = 1, `none`), shard 0.**
- **Pod (verified, kubectl and the pod log read at 21:58Z and 23:22Z):** `stacking-encoders-fcd-lp-none-s0-td1-0-mm479` on nautilus-it-gpu06, container started 2026-12-10T21:31:08Z (2.15 h after the Job was created), 0 restarts.
- **Start-up lines (verified):** `SRC_GIT_COMMIT=3d2a1cb5...`; all 11 ConfigMap keys "OK"; env bundle key 9182f8131559; "=== MODEL b25e63e6..." and "model.pt sha256 equals the pinned value"; "checkpoint config.json: present, no first_frame mask"; "MODE: fresh"; `RUN CONFIG` with `"t_d": 1`, `"action_mask": "all"`, `"eval_seeds": "41,42,43"`, `"shard": "0/16"`; "1881 jobs, 0 already in ...lp-td1-shard0of16-try1.jsonl, 1881 to run on 4 envs". Rollout phase began 21:43:57Z (restore: untar 126 s, debs and assets 379 s).
- **Progress (verified, the pod's own progress line at 4,793 s of rollout):** 393 done, 0 errors, 301 episodes/h, policy busy 84%, cgroup memory now/peak 34.64 / 35.43 GB (the peak equals the 33Gi limit, as in the pair's LIBERO-Plus pods: page cache). At that rate a shard of 1,881 takes about 6.3 h (arithmetic). No success count is read here.
- **GPU (verified, the pod's 30 s samples):** 100% in nearly every sample from 21:46Z on (the last 20 samples at 21:58Z: 17 at 100, the others 18, 80 and 64).
- **Queue (verified, kubectl at 23:22Z):** 1 Running, 15 Pending, 4.0 h after the submit. With one card the 16 shards would need about 100 h, more than the Job's 90 h deadline (arithmetic); nothing to do unless the queue stays like this, and then it is the owner's call (the records stay on the volume and a resubmit resumes).
- **Watcher:** restarted at 21:33Z in the mode that wakes on a finished or failed pod.
- **Test-set use:** as logged at the submit; no outcome read.

**Added 2026-12-11T00:33Z [agent]: hand-off, Part A Job still mostly queued.**
- **State (verified, kubectl):** `stacking-encoders-fcd-lp-none-s0-td1`: 15 Pending    1 Running OPEN UNKNOWN (shard 0 running since 21:31Z on gpu06). Job deadline 2026-12-14T13:22Z.
- **For whoever picks this up:** start `results/lp/fcd-lp-watch.sh` with `COLLAPSE=1` (it saves each finished pod's log and pod JSON into `results/lp/none-td1/` and exits on a finished or failed pod). Per finished shard: "=== exit 0", the records body's sha256 against its "=== FILE" line (`../2026-12-04-first-frame-mask-pair/results/tools/cut_bodies.py` does this), 1,881 or 1,880 records with `"t_d": 1`, a ledger row. When 16 of 16 are saved: counts to the lead for the recount, then delete the Job (ConfigMap `stacking-encoders-fcd-eval-src` stays for the other Part A Jobs). If the queue stays at one card, tell the owner before the deadline: the options are theirs.
- **Related, read-only (PR #206, open, waits for the owner's "merge 206"):** `experiments/2026-12-10-lp-pass-spread/`: the evaluation seed fixes one starting noise for a whole pass. This Job uses the same seeds and noise rule as stage 2, so its passes pair with the t_d = 10 passes by seed; nothing in this Job changes.

**Added 2026-12-11T02:35Z [agent]: three running shards of the Part A Job evicted when nautilus-it-gpu06 was tainted; replacements queued.**
- **What happened (verified, saved pod JSON and kubectl events):** at 2026-12-11T02:32:19Z to 02:32:20Z the three Running pods, all on nautilus-it-gpu06 (shard 0 `-0-mm479` since 21:31:08Z, shard 2 `-2-qnmwq` since 01:02:30Z, shard 8 `-8-tgbk9` since 01:16:22Z), got condition DisruptionTarget "DeletionByTaintManager: Taint manager: deleting due to NoExecute taint"; containers ended 02:33:06Z to 02:33:09Z, exit 143. Not something in our Job: the node was tainted (why is not visible to a namespace member; public Prometheus shows the node Ready and schedulable at 02:34Z).
- **Job (verified):** the Job's pod failure policy ignores disruptions, so no index failed; replacement pods `-0-z8pp4`, `-2-8s6k6`, `-8-6shxh` were created at about 02:33Z. At 02:34Z: 16 Pending, 0 Running, 0 complete.
- **Records:** written to the volume as each episode ends (`/mnt/proxy/rollouts/fcd/none-s0/td1/lp-td1-shard<i>of16-try1.jsonl`); a replacement pod resumes from them (`rollout.py`, "N already in"). Shard 0 had run 5.0 h at about 300 episodes/h (its progress line at 23:05Z: 393 done), so most of its 1,881 should be on the volume (speculative until the replacement's "already in" line is read).
- **Logs:** "unable to retrieve container logs" for all three (the containers are gone); the saved `.log` files hold only that sentence. Kept from shard 0: its first 148 log lines (`...-0-mm479.partial-2158Z.log`) and a tail read at 23:22Z (`...partial-tail-2322Z.log`). Shards 2 and 8 have no log. The final logs with the records between "=== FILE" and "=== END" come from the pods that finish each shard.
- **Ledger:** three rows in this commit (queue 2.15 h, 5.67 h, 5.90 h; run 5.03 h, 1.51 h, 1.28 h; from the pod JSON).
- **Test-set use:** no outcome read.
- **Next step:** watcher restarted; on each replacement's start read its "already in" line; the rest as in the hand-off above.

**Added 2026-12-11T05:13Z [agent]: Part A Job, shard 0 complete (1 of 16); 13 shards Running on nautilus-it-gpu06 after the node came back.**
- **Shard 0 (verified, saved log and pod JSON in `results/lp/none-td1/`):** replacement pod `-0-z8pp4`, container 02:51:47Z to 05:12:36Z, "=== exit 0", "1881 jobs, 1370 already in ..., 511 to run" (so the evicted pod's records were kept, as expected in the entry above), model pin b25e63e6, `RUN CONFIG` t_d 1. Records body `lp-td1-shard0of16-try1.jsonl`: sha256 e01792915c8d... and 942,809 bytes equal to its "=== FILE" line, 1,881 rows, every row `"t_d": 1`, 0 duplicate keys, "[errors] no .errors.jsonl for this shard". Rows per evaluation seed 41 / 42 / 43: 623 / 624 / 634. GPU: "[gpu-summary] rollout-envs4: 252 samples, mean 73.1%". No success count read here.
- **Job (verified, kubectl at 05:13Z):** 1 complete, 13 Running (all on nautilus-it-gpu06), 2 Pending, 0 failed indexes. Pod states and container start times: 0-z8pp4 Succeeded 2026-12-11T02:51:47Z nautilus-it-gpu06; 1-6ft42 Running 2026-12-11T02:51:36Z nautilus-it-gpu06; 10-jldtx Running 2026-12-11T02:51:42Z nautilus-it-gpu06; 11-qh6mn Running 2026-12-11T02:51:38Z nautilus-it-gpu06; 12-l7mdb Running 2026-12-11T02:51:34Z nautilus-it-gpu06; 13-z4j4s Running 2026-12-11T02:51:45Z nautilus-it-gpu06; 14-9r558 Running 2026-12-11T02:51:45Z nautilus-it-gpu06; 15-xhwv4 Running 2026-12-11T02:51:47Z nautilus-it-gpu06; 2-8s6k6 Pending None -; 3-t87pp Running 2026-12-11T02:51:37Z nautilus-it-gpu06; 4-dtf5j Running 2026-12-11T02:51:47Z nautilus-it-gpu06; 5-vfxbw Running 2026-12-11T02:51:43Z nautilus-it-gpu06; 6-khlj9 Running 2026-12-11T02:51:45Z nautilus-it-gpu06; 7-kvf98 Running 2026-12-11T02:51:44Z nautilus-it-gpu06; 8-6shxh Pending None -; 9-dhsrr Running 2026-12-11T02:51:41Z nautilus-it-gpu06.
- **Ledger:** shard 0's replacement row in this commit (queue 0.31 h, run 2.35 h).
- **Next step:** as before; the 13 running shards should end about 6 to 7 h after their starts (arithmetic from 300 episodes/h).

**Added 2026-12-11T10:27Z [agent]: Part A Job, 14 of 16 shards complete and verified; shards 2 and 8 Running.**
- **Thirteen more shards (1, 3 to 7, 9 to 15), verified from the saved logs and pod JSON in `results/lp/none-td1/`:** each "=== exit 0" and pod exit 0; each ran its whole shard in one pod ("N jobs, 0 already in"); model pin b25e63e6; `RUN CONFIG` t_d 1; each records body's sha256 and byte count equal to its "=== FILE" line; rows 1,881 for shards 1 to 9 and 1,880 for shards 10 to 15; every row `"t_d": 1`; 0 duplicate keys; "[errors] no .errors.jsonl" in each. Container run time 6.74 to 7.30 h; GPU "[gpu-summary] rollout-envs4" means 81.1% to 84.9%. No success count read here.
- **Per shard (file sha256 first 12, rows per evaluation seed 41/42/43):** 1: ad90295b788e, 635/640/606; 3: 45bcb13f4b7b, 634/624/623; 4: 5d32e6260df1, 626/629/626; 5: 8f026dc623e0, 641/629/611; 6: c091251a61d9, 617/599/665; 7: 11947636b4bf, 625/615/641; 9: 54ef7589c5bc, 620/621/640; 10: eb0b24f221ff, 624/642/614; 11: e6d4dd0e7cca, 650/589/641; 12: 221da884034d, 600/617/663; 13: 503c58d68171, 656/644/580; 14: cbb5cf3baf62, 648/633/599; 15: 50ba3c44d89b, 650/601/629.
- **Job (verified, kubectl at 10:26Z):** 14 complete, 2 Running (container start and node: 2-8s6k6 2026-12-11T09:50:41Z nautilus-it-gpu05; 8-6shxh 2026-12-11T09:55:23Z nautilus-it-gpu06), 0 Pending, 0 failed indexes. Both resume from the evicted pods' records.
- **Ledger:** thirteen rows in this commit (from the pod JSON).
- **Next step:** when shards 2 and 8 are saved and verified: counts to the lead for the recount, then delete the Job (ConfigMap `stacking-encoders-fcd-eval-src` stays).

**Added 2026-12-11T15:15Z [agent]: Part A Job (LIBERO-Plus, t_d = 1, `none`) complete, 16 of 16 shards saved and verified; Job deleted; counts sent to the lead for the recount.**
- **Shards 2 and 8 (verified, saved logs and pod JSON):** replacement pods `-2-8s6k6` (container 09:50:41Z to 15:03:24Z, nautilus-it-gpu05) and `-8-6shxh` (09:55:23Z to 15:13:24Z, nautilus-it-gpu06); "=== exit 0"; resumed with 393 and 353 records already on the volume ("1881 jobs, 393 already in", "1881 jobs, 353 already in"); bodies' sha256 (88ba66ef8b4b..., 50c167d45469...) and byte counts equal to their "=== FILE" lines; 1,881 rows each, all `"t_d": 1`, 0 duplicate keys, no `.errors.jsonl`; GPU "[gpu-summary] rollout-envs4" means 83.6% and 86.1%.
- **Whole Job (verified, `count_fcd_none_td1.py` over the 16 saved bodies, output in `results/lp/none-td1/counts-by-seed.txt`):** 16 records files, 30,090 rows, 30,090 unique (suite, episode_id, eval_seed), t_d [1], config `none`, checkpoint `/mnt/proxy/runs/baseline-none-s0`, 0 rows with an error. Counted by the experiment session from the records, for the lead's recount; not a reading: seed 41 successes 5079 of 10030 rate 50.638; seed 42 successes 5319 of 10030 rate 53.031; seed 43 successes 4970 of 10030 rate 49.551. Per suite and seed: seed 41 libero_10 923 of 2519; seed 41 libero_goal 1193 of 2591; seed 41 libero_object 1494 of 2518; seed 41 libero_spatial 1469 of 2402; seed 42 libero_10 945 of 2519; seed 42 libero_goal 1218 of 2591; seed 42 libero_object 1629 of 2518; seed 42 libero_spatial 1527 of 2402; seed 43 libero_10 968 of 2519; seed 43 libero_goal 1192 of 2591; seed 43 libero_object 1288 of 2518; seed 43 libero_spatial 1522 of 2402.
- **Test-set use:** this is the experiment's planned Part A cell for `none` on LIBERO-Plus (three passes of the same trained model, evaluation seeds 41, 42, 43); no zone or case named here.
- **Timeline:** submitted 2026-12-10T19:22:05Z; first pod 21:31Z; three pods evicted by a node taint at 02:32Z on 12-11; 13 shards ran 02:51Z to about 10:10Z; last shard ended 15:13:24Z (19.9 h after the submit).
- **Cleanup (verified):** `job.json` and `pods-final.json` saved, then `kubectl delete job stacking-encoders-fcd-lp-none-s0-td1`; no fcd pod left. ConfigMaps `stacking-encoders-fcd-eval-src` and `stacking-encoders-afm-eval-src` kept. Records stay on the volume under `/mnt/proxy/rollouts/fcd/none-s0/td1/`.
- **Ledger:** two rows in this commit; all 19 pods of this Job now have rows.
- **Next step:** the lead's recount; the other Part A Jobs (LIBERO-Plus for `dinov3` and `c-radiov4`, the clean cells, wave 2) each need the user's own go.

## 2026-12-12T08:32Z [agent] Submit: second Part A Job, LIBERO-Plus at t_d = 1 for `dinov3` (test-set use, logged at submit, before any outcome)
- **Go:** the owner, typed in the vis-experiment window at about 08:29Z: "go dinov3 part a job", after my ask (16 L4s, the same setup as the `none` Job, a Job limit of about four days) and the lead's recommendation of this cell as the next one (its message of 2026-12-11 15:17Z, not a go). It covers this one Job; `c-radiov4` and every later cell need their own go.
- **Before it (verified):** the `none` cell is complete and recounted by the lead (entries of 2026-12-11); the Job of that cell is deleted.
- **Mac checks:** not rerun. The source commit (`3d2a1cb5ba7b7c33ea3a84526ba980be4d37d178`) and the render worktree (head 86881b8) are the ones of the `none` Job, whose entry (2026-12-10T19:23Z) lists the suites run on them.
- **ConfigMap `stacking-encoders-fcd-eval-src` (the one made for the `none` Job, not recreated):** read back from Nautilus at 08:31Z; all 11 keys have the sha256 of `git show 3d2a1cb:world-model-stacking-encoders/src/<key>` and of the manifest's own list (verified; the pod exits 19 on a difference).
- **Render (verified):** `python3.11 jobs/render.py lp dinov3 --t-d 1 --parallel 16 --commit 3d2a1cb5ba7b7c33ea3a84526ba980be4d37d178`: "lp dinov3 seed 0 t_d 1: 16 shards, parallel 16, rate 140/h, cap 96800 s, pod 99000 s, Job 370800 s, envs 4, try 1, checkpoint /mnt/runs/runs/pairings-dinov3-s0 (81356eb8c77e)", "remaining FILL_ placeholders: none". Manifest sha256 `9e01cd27be07244b03f5552846c4ca63e6cd4f755a4420e78440404cf1ab97cb`, copy in `results/lp/dinov3-td1/job-lp-dinov3-s0-td1.yaml` (gitignored). `diff` against the submitted `none` manifest: the header line, the one @HFTOKEN header comment, Job name, the two label lines (config), the two deadlines, EXPECT_MODEL_SHA, CONFIG, CFGK, RUN_DIR, the HF_TOKEN secret reference (DINOv3 is gated; `none` had none), ROLLOUT_CAP_S. Nothing else.
- **The deadlines are the render tool's, longer than the `none` Job's** because its rate for `dinov3` is 140 episodes per hour against 166: pod 99,000 s (was 84,000), Job 370,800 s = 103 h (was 324,000 = 90 h). My ask to the owner said "four-day limit"; 103 h is 4.3 days. Not edited by hand; said to the owner in the submit message.
- **Gate (verified, kubectl at 08:31Z):** our pods and Jobs before the submit: 0. With this Job: 16 GPUs held or pending, at the gate's line (more than 16 is stop-and-ask), 1 Job against 20.
- **Submitted 2026-12-12T08:31:17Z (kubectl, namespace aria-world; server dry run first, "created (server dry run)", no warning):** Job `stacking-encoders-fcd-lp-dinov3-s0-td1`, uid 1ed2438e-5962-41cd-8098-3c6d3db54021, Indexed, 16 completions, parallelism 16, `backoffLimitPerIndex` 2, one NVIDIA L4 per pod, 4 CPU / 28Gi (limits 4800m / 33Gi), ephemeral 50Gi / 58Gi, pod deadline 99,000 s, Job deadline 370,800 s (ends 2026-12-16T15:31Z, queue time included), `ttlSecondsAfterFinished` 86,400. Records: `/mnt/proxy/rollouts/fcd/dinov3-s0/td1/lp-td1-shard<i>of16-try1.jsonl` with `.run-config.json`.
- **State at 08:31:26Z (verified):** 16 pods Pending; scheduler on shard 0: "0/537 nodes are available: 2 Insufficient cpu, 2 Insufficient nvidia.com/gpu, 227 node(s) had untolerated taint(s), 23 node(s) were unschedulable, 285 node(s) didn't match Pod's node affinity/selector". When they start is not known (the `none` shards waited 0.3 to 7.4 h).
- **Test-set use (planned, PLAN "Test-set use"):** LIBERO-Plus, all 10,030 episodes x evaluation seeds 41, 42, 43 (30,090 rollouts), checkpoint /mnt/runs/runs/pairings-dinov3-s0/model.pt, sha256 81356eb8c77e99cd5fb8bfe6264e3df57c849a5b28f0627a58e66d988d4d59fa (`dinov3`, training seed 0, joint mask), inference with t_d = 1. No outcome exists or has been read when this is written.
- **Watching:** the scratchpad watcher loop (saves each finished pod's log and pod JSON into `results/lp/dinov3-td1/`); a fresh session must restart it (`fcd-lp-loop.sh`).
- **Next step:** first-minutes check on the first Running shard (RUN CONFIG line with "t_d": 1, model pin, GPU use, episodes per hour, memory); then per shard: exit 0, body sha256, coverage; ledger rows; counts by seed to the lead (no zone or case from this session); delete the Job when 16 of 16 are verified.

## 2026-12-12T10:32Z [agent] dinov3 Part A Job: first shard running, first-minutes check passes (no outcome read)
- **Start (verified, kubectl):** shard 0 (pod `stacking-encoders-fcd-lp-dinov3-s0-td1-0-cxp9f`) Running on `nautilus-it-gpu05.fullerton.edu` from about 10:15Z, 1 h 44 min after the submit; 15 shards Pending at 10:26Z.
- **First-minutes check (verified, its pod log at 10:32Z):** banner "config dinov3 seed 0, shard 0/16 ... AT t_d 1"; 11 of 11 source files "OK"; "=== MODEL 81356eb8c77e99cd5fb8bfe6264e3df57c849a5b28f0627a58e66d988d4d59fa" (the pin); subset list "OK"; restore 139 s untar plus 386 s; RUN CONFIG line with "t_d": 1, "config": "dinov3", "action_mask": "all", "infer_steps": 10, "eval_seeds": "41,42,43"; "1881 jobs, 0 already in ..., 1881 to run on 4 envs"; GPU at 100 %, 16,232 MiB at 10:31:52Z. Episodes per hour: not printed yet.
- **Watching:** the watcher loop runs as a background task of this session and saves finished pods' logs and pod JSON into `results/lp/dinov3-td1/`. A fresh session restarts it with the scratchpad's `fcd-lp-loop.sh` (it ends after 6,000 s or when no shard is Running, and must be started again while shards are Pending or Running).
- **Hand-off, all of vis-lab's compute:** this Job is the only thing on Nautilus (16 GPUs held or pending, at the gate's line); nothing is rented. The two-card check waits on the owner's decision under item 1 of the sizing PLAN (sizing LOG, 2026-12-11T19:30Z); its ConfigMap `stacking-encoders-fd16-split-check-src` is kept.
- **Next step:** per finished shard: exit 0, body sha256, coverage (`chk_fcd_shard.py`); ledger rows from the saved pod JSON; when 16 of 16 are verified, counts by seed to the lead (no zone or case from this session), then delete the Job. Evicted pods are replaced by the Job and resume from the records.

## 2026-12-12T18:45Z [agent] dinov3 Part A Job: shard 0 done and verified, 3 running, 12 still Pending (no outcome read)
- **Shard 0 (verified, saved log and pod JSON in `results/lp/dinov3-td1/`, `chk_fcd_shard.py`):** pod `-0-cxp9f` on nautilus-it-gpu05, container 10:15:23Z to 18:37:56Z (8.38 h), "=== exit 0"; "1881 jobs, 0 already in"; "=== MODEL 81356eb8c77e" (the pin); RUN CONFIG t_d 1; records body sha256 (5633493e4d7c...) and byte count (948,457) equal to its "=== FILE" line; 1,881 rows (seed 41: 623, seed 42: 624, seed 43: 634), all `"t_d": 1`, 0 duplicate keys, 0 rows with an error, "[errors] no .errors.jsonl for this shard"; "[gpu-summary] rollout-envs4: 978 samples, mean 83.8%". Successes not counted.
- **Slower than the `none` shards (verified):** 8.38 h for 1,881 rollouts against 5.2 to 6.8 h for the `none` shards. The pod deadline (99,000 s = 27.5 h) has room.
- **State at 18:39Z (verified, kubectl):** Job status active 15, succeeded 1, failed indexes none. Running: shard 1 (`-1-jhm69`, gpu06, container from 10:46:15Z), shard 2 (`-2-nn87n`, gpu06, from 13:38:34Z), shard 5 (`-5-7bg7s`, gpu05, from 17:20:50Z). 12 Pending, scheduler: "0/537 nodes are available: 1 Insufficient memory, 2 Insufficient cpu, 2 Insufficient nvidia.com/gpu, ..." (the two L4 nodes are full). Four starts in the first 10 h; if the queue stays like this the Job ends well after 2026-12-13 (speculative); the Job deadline is 2026-12-16T15:31Z.
- **Watcher (verified, its output file):** the loop's watcher ran from the first-minutes check until it saved shard 0 at 18:39:15Z, then the loop ended on its 6,000 s limit (exit 2). It now runs through the scratchpad's `fcd-lp-until-done.sh`, which restarts `fcd-lp-loop.sh` until the Job has no active pod (exit 0), a pod is in an unexpected state (exit 4), or the Job cannot be read 6 times (exit 5). A fresh session starts that script again.
- **Ledger:** one row in this commit (shard 0: queue 1.74 h, run 8.38 h).
- **Next step:** unchanged: per finished shard the same check and a ledger row; when 16 of 16 are verified, counts by seed to the lead (no zone or case from this session), then delete the Job.

## 2026-12-13T20:40Z [agent] dinov3 Part A Job: 12 of 16 shards done and verified, 4 Pending, none Running; watcher stopped by the Mac (no outcome read)
- **Done (verified, saved logs and pod JSON in `results/lp/dinov3-td1/`, `chk_fcd_shard.py` on each):** shards 0-3, 5, 8-13, 15. Every one: pod phase Succeeded, "=== exit 0", "N jobs, 0 already in" (no resume, no eviction so far), "=== MODEL 81356eb8c77e" (the pin), RUN CONFIG t_d 1, one records file whose body sha256 and byte count equal its "=== FILE" line, all rows `"t_d": 1`, 0 duplicate keys, 0 rows with an error, "[errors] no .errors.jsonl for this shard". Rows: 22,567 in the 12 files (1,881 in shards 0-3, 5, 8, 9; 1,880 in shards 10-13, 15). Successes not counted.
- **Per shard after shard 0 (verified):** shard 1 `-1-jhm69` gpu06 12-12T10:46Z to 12-12T18:46Z, 1881 rows, sha a5e72ee4a8a9, 945994 bytes, GPU 85.1%; shard 2 `-2-nn87n` gpu06 12-12T13:38Z to 12-12T21:18Z, 1881 rows, sha 269f612c144a, 947208 bytes, GPU 88.0%; shard 3 `-3-glk9c` gpu06 12-13T03:27Z to 12-13T11:25Z, 1881 rows, sha ccbfdaef83ae, 946738 bytes, GPU 84.4%; shard 5 `-5-7bg7s` gpu05 12-12T17:20Z to 12-13T01:21Z, 1881 rows, sha 82bd4cf2a7de, 946555 bytes, GPU 87.0%; shard 8 `-8-ql7xb` gpu05 12-13T01:32Z to 12-13T08:58Z, 1881 rows, sha c315bd1345bf, 947885 bytes, GPU 86.9%; shard 9 `-9-rffp8` gpu05 12-12T19:05Z to 12-13T03:04Z, 1881 rows, sha d7241939c7ce, 947960 bytes, GPU 85.9%; shard 10 `-10-fhtcg` gpu05 12-13T10:30Z to 12-13T18:06Z, 1880 rows, sha 8cbaa625868b, 948187 bytes, GPU 87.6%; shard 11 `-11-x77sv` gpu05 12-13T03:59Z to 12-13T11:52Z, 1880 rows, sha 2a92358213e8, 947118 bytes, GPU 87.8%; shard 12 `-12-8vsgl` gpu06 12-12T19:07Z to 12-13T02:32Z, 1880 rows, sha bdf59736a4ae, 947326 bytes, GPU 87.9%; shard 13 `-13-txbtw` gpu06 12-12T21:20Z to 12-13T05:15Z, 1880 rows, sha 30b03567d281, 948943 bytes, GPU 85.1%; shard 15 `-15-kfqbs` gpu05 12-13T11:28Z to 12-13T19:12Z, 1880 rows, sha ca05d57ac8d4, 946727 bytes, GPU 87.7%.
- **Times (verified, pod JSON):** run 7.42 to 8.38 h per shard; queue wait 1.74 to 26.95 h.
- **State at 20:35Z (verified, kubectl):** Job status active 4, succeeded 12, completed indexes "0-3,5,8-13,15", failed indexes none. Pending: 14-t22lx, 4-rzfgh, 6-q9c24, 7-6dlxx; none Running. Scheduler on them: "Unschedulable: 0/537 nodes are available: 1 Insufficient memory, 2 Insufficient nvidia.com/gpu, 22 node(s) were unschedulable, 230 node(s) had untolerated taint(s), 283 node(s) didn't match Pod's node affinity/selector. no new claims to deallocate, preemption: 0/537 nodes ar".
- **Watcher (verified, its task notice and output file):** `fcd-lp-until-done.sh` saved every finished pod up to shard 15 (19:13:56Z), then Claude Code stopped it because the Mac was critically low on memory while the session was idle. Not a fault of the script. Not restarted: the notice says to start it again only when asked. Without it, logs of pods that finish stay readable on Nautilus until the Job is deleted (ttl 86,400 s after the Job ends); only an evicted pod's partial log would be lost, and its records are on the volume.
- **Ledger:** 11 rows in this commit; all 12 finished pods now have rows.
- **Next step:** the 4 Pending shards (4, 6, 7, 14) need L4s; Job deadline 2026-12-16T15:31Z. When they end: the same check, ledger rows, counts by seed to the lead (no zone or case from this session), then delete the Job. A fresh session: one `kubectl get pods` for the Job, save the log and pod JSON of each finished pod not yet in `results/lp/dinov3-td1/`, and start the watcher only on the owner's word.

## 2026-12-14T21:20Z [agent] dinov3 Part A Job (LIBERO-Plus, t_d = 1) complete: 16 of 16 shards saved and verified; Job deleted; counts sent to the lead for the recount
- **Last four shards (verified, logs read with one `kubectl logs` each at 21:13Z, pod JSON saved, `chk_fcd_shard.py`):** shard 4 `-4-rzfgh` gpu06 12-14T02:21Z to 12-14T10:25Z, 1881 rows, sha 3e42254517cc, 946891 bytes, GPU 86.7%; shard 6 `-6-q9c24` gpu06 12-14T10:15Z to 12-14T18:02Z, 1881 rows, sha bbc691215b34, 947810 bytes, GPU 86.7%; shard 7 `-7-6dlxx` gpu06 12-14T02:01Z to 12-14T09:57Z, 1881 rows, sha 5c9172f6e242, 949196 bytes, GPU 85.6%; shard 14 `-14-t22lx` gpu06 12-14T08:42Z to 12-14T16:14Z, 1880 rows, sha 25f418e274fd, 947726 bytes, GPU 87.6%. Each: pod phase Succeeded, "=== exit 0", "N jobs, 0 already in", "=== MODEL 81356eb8c77e" (the pin), RUN CONFIG t_d 1, body sha256 and byte count equal to the "=== FILE" line, all rows `"t_d": 1`, 0 duplicate keys, 0 rows with an error, "[errors] no .errors.jsonl for this shard".
- **Whole Job (verified, `count_fcd_dinov3_td1.py` over the 16 saved bodies, output in `results/lp/dinov3-td1/counts-by-seed.txt`):** 16 records files, 30,090 rows, 30,090 unique (suite, episode_id, eval_seed), t_d [1], config `dinov3`, checkpoint `/mnt/runs/runs/pairings-dinov3-s0`, 0 rows with an error. Counted by the experiment session from the records, for the lead's recount; not a reading: seed 41 successes 4366 of 10030 rate 43.529; seed 42 successes 4779 of 10030 rate 47.647; seed 43 successes 4591 of 10030 rate 45.773. Per suite and seed: seed 41 libero_10 636 of 2519; seed 41 libero_goal 958 of 2591; seed 41 libero_object 1530 of 2518; seed 41 libero_spatial 1242 of 2402; seed 42 libero_10 577 of 2519; seed 42 libero_goal 1150 of 2591; seed 42 libero_object 1624 of 2518; seed 42 libero_spatial 1428 of 2402; seed 43 libero_10 609 of 2519; seed 43 libero_goal 1194 of 2591; seed 43 libero_object 1348 of 2518; seed 43 libero_spatial 1440 of 2402.
- **Test-set use:** this is the experiment's planned Part A cell for `dinov3` on LIBERO-Plus (three passes of the same trained model, evaluation seeds 41, 42, 43); no zone or case named here.
- **Timeline (verified, pod JSON and Job status):** submitted 2026-12-12T08:31:17Z; first pod 10:15Z; Job completion time 2026-12-14T18:02:41Z (57.5 h after the submit). No eviction, no retry: 16 pods for 16 shards. Run 7.42 to 8.38 h per shard (125.4 L4-hours in all); queue wait 1.74 to 49.73 h, because the 32 L4s were held by other namespaces (Prometheus at 2026-12-14T00:24Z: 32 of 32 requested, none by aria-world).
- **Watcher:** stayed off after the Mac stopped it on 12-13; the last four logs were collected by a one-shot check on the owner's "status". Nothing was lost.
- **Cleanup (verified):** `job.json` and `pods-final.json` saved, then `kubectl delete job stacking-encoders-fcd-lp-dinov3-s0-td1` at 21:14Z; no stacking-encoders pod or Job left in aria-world. ConfigMaps `stacking-encoders-fcd-eval-src` (for the later cells), `stacking-encoders-fd16-split-check-src` and `stacking-encoders-afm-eval-src` kept. Records stay on the volume under `/mnt/proxy/rollouts/fcd/dinov3-s0/td1/`.
- **Ledger:** four rows in this commit; all 16 pods of this Job have rows.
- **Hand-off, all of vis-lab's compute:** nothing of vis-lab runs on Nautilus and nothing is rented. The two-card check waits on the owner's decision under item 1 of the sizing PLAN.
- **Next step:** the lead's recount of this cell; the other Part A Jobs (LIBERO-Plus for `c-radiov4`, the clean cells, wave 2) each need the user's own go.

## 2026-12-14T21:17Z [agent] Submit: third Part A Job, LIBERO-Plus at t_d = 1 for `c-radiov4` (test-set use, logged at submit, before any outcome)
- **Go:** the owner, typed in the vis-experiment window at about 21:15Z: "yep go on the next cell", in answer to my message that the next cell, C-RADIOv4 on LIBERO-Plus, needs its own go (same 16 L4s, two to three days expected because of the queue). It covers this one Job; the clean cells and wave 2 need their own goes. The lead's message of 21:20Z (recount of the `dinov3` cell, recommending this cell next) says itself it is not a go.
- **Before it (verified):** the `dinov3` cell is complete, its Job deleted (entry of 21:20Z above), and recounted by the lead (direction LOG on main c8c8a57).
- **Mac checks:** not rerun. The source commit (`3d2a1cb5ba7b7c33ea3a84526ba980be4d37d178`) is the one of the `none` and `dinov3` Jobs. The render worktree of those Jobs had lost files in the scratchpad, so a fresh detached worktree at the same commit 86881b8 was made (`git diff 86881b8 origin/main` shows no change under this experiment's `jobs/`).
- **ConfigMap `stacking-encoders-fcd-eval-src` (the one made for the `none` Job, not recreated):** read back from Nautilus at 21:16Z; all 11 keys have the sha256 of `git show 3d2a1cb:world-model-stacking-encoders/src/<key>`, and each of those sha256 is in the rendered manifest (verified; the pod exits 19 on a difference).
- **Render (verified):** `python3.11 jobs/render.py lp c-radiov4 --t-d 1 --parallel 16 --commit 3d2a1cb5ba7b7c33ea3a84526ba980be4d37d178`: "lp c-radiov4 seed 0 t_d 1: 16 shards, parallel 16, rate 135/h, cap 100400 s, pod 102600 s, Job 381600 s, envs 4, try 1, checkpoint /mnt/runs/runs/pairings-c-radiov4-s0 (3a6ce690e34d)", "remaining FILL_ placeholders: none". Manifest sha256 `8b323546257e7fd9c24d3c41e178ba12545b2d0038a91b923075424cbf0daef8`, copy in `results/lp/c-radiov4-td1/job-lp-c-radiov4-s0-td1.yaml` (gitignored). `diff` against the submitted `dinov3` manifest: the header line, Job name, the two label lines (config), the two deadlines, EXPECT_MODEL_SHA, CONFIG, CFGK, RUN_DIR, ROLLOUT_CAP_S. Nothing else.
- **Deadlines are the render tool's** (rate 135 episodes per hour for `c-radiov4`): pod 102,600 s = 28.5 h, Job 381,600 s = 106 h. Not edited by hand.
- **Gate (verified, kubectl at 21:16Z):** our pods and Jobs before the submit: 0. With this Job: 16 GPUs held or pending, at the gate's line (more than 16 is stop-and-ask), 1 Job against 20.
- **Submitted 2026-12-14T21:16:24Z (kubectl, namespace aria-world; server dry run first, "created (server dry run)", no warning):** Job `stacking-encoders-fcd-lp-c-radiov4-s0-td1`, uid 06e5341b-4483-4959-ad89-ead13a19346f, Indexed, 16 completions, parallelism 16, `backoffLimitPerIndex` 2, one NVIDIA L4 per pod, 4 CPU / 28Gi (limits 4800m / 33Gi), ephemeral 50Gi / 58Gi, pod deadline 102,600 s, Job deadline 381,600 s (ends 2026-12-19T07:16Z, queue time included), `ttlSecondsAfterFinished` 86,400. Records: `/mnt/proxy/rollouts/fcd/c-radiov4-s0/td1/lp-td1-shard<i>of16-try1.jsonl` with `.run-config.json`.
- **State at 21:16:33Z (verified):** 16 pods Pending; scheduler: "0/537 nodes are available: 2 Insufficient cpu, 2 Insufficient nvidia.com/gpu, 22 node(s) were unschedulable, 241 node(s) had untolerated taint(s), 272 node(s) didn't match Pod's node affinity/selector". When they start is not known (the `dinov3` shards waited 1.7 to 49.7 h).
- **Test-set use (planned, PLAN "Test-set use"):** LIBERO-Plus, all 10,030 episodes x evaluation seeds 41, 42, 43 (30,090 rollouts), checkpoint /mnt/runs/runs/pairings-c-radiov4-s0/model.pt, sha256 3a6ce690e34d1123fb9ff32d9b4519ed3cc52450ac5fc181c61ca24f9ed8adab (`c-radiov4`, training seed 0, joint mask), inference with t_d = 1. No outcome exists or has been read when this is written.
- **Watching:** no background watcher (the Mac stopped the last one for low memory on 12-13 and the owner has not asked for it again). Finished pods keep their logs on Nautilus until the Job is deleted; each "status" from the owner runs a one-shot check that saves the log and pod JSON of every finished pod into `results/lp/c-radiov4-td1/`.
- **Hand-off, all of vis-lab's compute:** this Job is the only vis-lab thing on Nautilus; nothing is rented. The two-card check waits on the owner's decision under item 1 of the sizing PLAN.
- **Next step:** first-minutes check on the first Running shard at the next check (RUN CONFIG line with "t_d": 1 and "config": "c-radiov4", model pin, GPU use); then per shard: exit 0, body sha256, coverage (`chk_fcd_shard.py`); ledger rows; counts by seed to the lead (no zone or case from this session); delete the Job when 16 of 16 are verified.

## 2026-12-15T19:51Z [agent] C-RADIOv4 LIBERO-Plus cell (t_d = 1): 6 of 16 shards finished and verified
- **State (verified, kubectl at 19:49Z):** Job `stacking-encoders-fcd-lp-c-radiov4-s0-td1`: 6 pods Succeeded, 5 Running, 5 Pending, 0 failed, all on the two open L4 nodes. Running: 1 (gpu05, from 2026-12-15T13:15:27Z), 12 (gpu06, from 2026-12-15T16:18:58Z), 2 (gpu06, from 2026-12-15T14:42:09Z), 3 (gpu06, from 2026-12-15T19:15:44Z), 6 (gpu05, from 2026-12-15T14:58:33Z). Pending: shards 5, 7, 10, 13, 14.
- **Per finished shard (verified, `results/lp/tools/chk_fcd_shard.py` on the saved pod log; log and pod JSON in `results/lp/c-radiov4-td1/`, gitignored; no token or key pattern in any log):**
  - shard 9 (`stacking-encoders-fcd-lp-c-radiov4-s0-td1-9-mf6sk`, nautilus-it-gpu05): container 2026-12-15T00:07:42Z to 2026-12-15T08:29:44Z, exit 0, 1881 rows (seeds 41/42/43: 620/621/640), body sha256 0933340d1324, 959558 bytes, 0 duplicate keys, 0 rows with an error field, model pin 3a6ce690e34d, t_d 1, GPU use 85.2% mean over the whole pod
  - shard 4 (`stacking-encoders-fcd-lp-c-radiov4-s0-td1-4-nrjmr`, nautilus-it-gpu05): container 2026-12-15T04:28:18Z to 2026-12-15T12:43:41Z, exit 0, 1881 rows (seeds 41/42/43: 626/629/626), body sha256 f71179dc4b10, 958172 bytes, 0 duplicate keys, 0 rows with an error field, model pin 3a6ce690e34d, t_d 1, GPU use 86.1% mean over the whole pod
  - shard 11 (`stacking-encoders-fcd-lp-c-radiov4-s0-td1-11-b85hw`, nautilus-it-gpu06): container 2026-12-15T06:34:19Z to 2026-12-15T14:38:35Z, exit 0, 1880 rows (seeds 41/42/43: 650/589/641), body sha256 f2a06a445670, 958430 bytes, 0 duplicate keys, 0 rows with an error field, model pin 3a6ce690e34d, t_d 1, GPU use 87.0% mean over the whole pod
  - shard 15 (`stacking-encoders-fcd-lp-c-radiov4-s0-td1-15-qsctb`, nautilus-it-gpu05): container 2026-12-15T10:13:18Z to 2026-12-15T18:17:53Z, exit 0, 1880 rows (seeds 41/42/43: 650/601/629), body sha256 55aab02a2d2d, 958180 bytes, 0 duplicate keys, 0 rows with an error field, model pin 3a6ce690e34d, t_d 1, GPU use 86.6% mean over the whole pod
  - shard 0 (`stacking-encoders-fcd-lp-c-radiov4-s0-td1-0-mxcjr`, nautilus-it-gpu05): container 2026-12-15T10:50:36Z to 2026-12-15T19:15:57Z, exit 0, 1881 rows (seeds 41/42/43: 623/624/634), body sha256 7be1ba12eb7e, 959884 bytes, 0 duplicate keys, 0 rows with an error field, model pin 3a6ce690e34d, t_d 1, GPU use 85.4% mean over the whole pod
  - shard 8 (`stacking-encoders-fcd-lp-c-radiov4-s0-td1-8-2ms68`, nautilus-it-gpu06): container 2026-12-15T11:25:04Z to 2026-12-15T19:27:25Z, exit 0, 1881 rows (seeds 41/42/43: 585/674/622), body sha256 da7c556dbf1e, 959373 bytes, 0 duplicate keys, 0 rows with an error field, model pin 3a6ce690e34d, t_d 1, GPU use 88.3% mean over the whole pod
- **Ledger:** six rows added to `compute/nautilus-job-times.csv`, times from the saved pod JSONs.
- **Not done, on purpose:** no count over the cell (10 shards are missing), no outcome read, no zone or case named.
- **Watching:** no background watcher; one-shot checks on the owner's "status".
- **Next step:** at each check save and verify the newly finished shards; at 16 of 16 count with `count_fcd_lp_td1.py` (expect 30,090 rows, 10,030 per seed), send the counts by seed to the lead, then delete the Job (keep ConfigMap `stacking-encoders-fcd-eval-src`).

## 2026-12-16T08:33Z [agent] C-RADIOv4 LIBERO-Plus cell (t_d = 1): 13 of 16 shards finished and verified
- **Owner (experiment window, 08:32Z):** asked for the status of both Jobs.
- **State (verified, kubectl at 08:32Z):** Job `stacking-encoders-fcd-lp-c-radiov4-s0-td1`: 13 pods Succeeded, 2 Running (shard 14 on gpu05 from 2026-12-16T05:47:12Z, shard 7 on gpu06 from 06:41:43Z), 1 Pending (shard 13), 0 failed.
- **Newly finished shards (verified as in the 12-15 entry; logs and pod JSONs in `results/lp/c-radiov4-td1/`, gitignored; no token or key pattern in any log):**
  - shard 1 (`stacking-encoders-fcd-lp-c-radiov4-s0-td1-1-knbxl`, nautilus-it-gpu05): container 2026-12-15T13:15:27Z to 2026-12-15T21:38:09Z, exit 0, 1881 rows (seeds 41/42/43: 635/640/606), body sha256 73f01f9302f7, 957526 bytes, 0 duplicate keys, 0 rows with an error field, model pin 3a6ce690e34d, t_d 1, GPU use 86.7% mean over the whole pod
  - shard 2 (`stacking-encoders-fcd-lp-c-radiov4-s0-td1-2-zqhn9`, nautilus-it-gpu06): container 2026-12-15T14:42:09Z to 2026-12-15T22:29:23Z, exit 0, 1881 rows (seeds 41/42/43: 596/649/636), body sha256 0d8ff5ffd130, 958373 bytes, 0 duplicate keys, 0 rows with an error field, model pin 3a6ce690e34d, t_d 1, GPU use 88.5% mean over the whole pod
  - shard 6 (`stacking-encoders-fcd-lp-c-radiov4-s0-td1-6-4hkkk`, nautilus-it-gpu05): container 2026-12-15T14:58:33Z to 2026-12-15T22:59:22Z, exit 0, 1881 rows (seeds 41/42/43: 617/599/665), body sha256 8596869f4708, 959129 bytes, 0 duplicate keys, 0 rows with an error field, model pin 3a6ce690e34d, t_d 1, GPU use 88.0% mean over the whole pod
  - shard 12 (`stacking-encoders-fcd-lp-c-radiov4-s0-td1-12-dct7d`, nautilus-it-gpu06): container 2026-12-15T16:18:58Z to 2026-12-16T00:12:30Z, exit 0, 1880 rows (seeds 41/42/43: 600/617/663), body sha256 fc2f83efb0bd, 958827 bytes, 0 duplicate keys, 0 rows with an error field, model pin 3a6ce690e34d, t_d 1, GPU use 88.1% mean over the whole pod
  - shard 3 (`stacking-encoders-fcd-lp-c-radiov4-s0-td1-3-6gc2d`, nautilus-it-gpu06): container 2026-12-15T19:15:44Z to 2026-12-16T03:45:03Z, exit 0, 1881 rows (seeds 41/42/43: 634/624/623), body sha256 0f17168b8b8f, 958005 bytes, 0 duplicate keys, 0 rows with an error field, model pin 3a6ce690e34d, t_d 1, GPU use 85.4% mean over the whole pod
  - shard 10 (`stacking-encoders-fcd-lp-c-radiov4-s0-td1-10-t7gfw`, nautilus-it-gpu05): container 2026-12-15T20:06:45Z to 2026-12-16T04:10:54Z, exit 0, 1880 rows (seeds 41/42/43: 624/642/614), body sha256 f87f511ad71b, 959635 bytes, 0 duplicate keys, 0 rows with an error field, model pin 3a6ce690e34d, t_d 1, GPU use 87.0% mean over the whole pod
  - shard 5 (`stacking-encoders-fcd-lp-c-radiov4-s0-td1-5-sszjf`, nautilus-it-gpu05): container 2026-12-15T22:59:27Z to 2026-12-16T07:13:06Z, exit 0, 1881 rows (seeds 41/42/43: 641/629/611), body sha256 6b9562303d9d, 957885 bytes, 0 duplicate keys, 0 rows with an error field, model pin 3a6ce690e34d, t_d 1, GPU use 86.5% mean over the whole pod
- **Ledger:** seven rows added to `compute/nautilus-job-times.csv`, times from the saved pod JSONs.
- **Not done, on purpose:** no count over the cell (3 shards are missing), no outcome read, no zone or case named.
- **Next step:** unchanged: at 16 of 16 count with `count_fcd_lp_td1.py`, counts by seed to the lead, then delete the Job.

## 2026-12-18T06:45Z [agent] C-RADIOv4 LIBERO-Plus cell: Job finished 16 of 16 and was removed by its 24 h TTL before the last three pod logs were saved (this session's miss)
- **What happened (verified, public Prometheus, read 2026-12-18T06:43Z):** Job `stacking-encoders-fcd-lp-c-radiov4-s0-td1` reached 16 succeeded at 2026-12-16T21:55:07Z (`kube_job_status_completion_time`, `kube_job_status_succeeded` 16). Its `ttlSecondsAfterFinished` is 86,400, so Nautilus deleted the Job and its pods about 2026-12-17T21:55Z. kubectl at 2026-12-18T06:42Z lists no such Job or pod.
- **The miss:** the owner's next "status" came on 2026-12-18T06:42Z, after the TTL. At the 2026-12-16T20:28Z check this session saw shards 7 and 14 finished and did not save their logs then (it logged them as owed), and it did not warn the owner that the finished Job's logs would be gone 24 h after the last shard. Pod logs and pod JSONs of shards 7, 13 and 14 are lost. The 13 other shards are saved and verified (entries of 12-15 and 12-16).
- **What is not lost (the 12-14 submit entry, verified there):** each shard wrote its records to the proxy volume, `/mnt/proxy/rollouts/fcd/c-radiov4-s0/td1/lp-td1-shard<i>of16-try1.jsonl` with `.run-config.json`. Nothing on the volume has been read by this session since; that the three files are complete is not verified.
- **The three pods (verified, Prometheus):** shard 7 `-7-4g75d` gpu06, container 2026-12-16T06:41:43Z to 14:55:05Z; shard 14 `-14-xx25n` gpu05, 05:47:12Z to 13:55:15Z; shard 13 `-13-clck5` gpu05, 13:35:29Z to 21:55:04Z; terminated reason Completed for each. Lost with the logs: the exit line, the body sha256, the row count, the model pin line and the GPU-use summary of these three.
- **Ledger:** three rows added from Prometheus, record count marked not read.
- **No count, no outcome read, no zone or case named.** The cell stands at 13 of 16 shards verified.
- **Next step:** a small CPU-only Job that reads the three record files and their run configs from the proxy volume (read-only) and prints them with sha256, so the three shards can be verified and the cell counted. It needs the owner's go and the lead's word on how it is built (reviewed PR or an existing volume-read manifest). ConfigMap `stacking-encoders-fcd-eval-src` is kept.

## 2026-12-18T23:59Z [agent] C-RADIOv4 LIBERO-Plus cell: shards 7, 13 and 14 read back from the volume, check passed, cell counted at 16 of 16
- **Go:** the owner in this window, 2026-12-18 about 23:55Z (15:55 PST): "merge 228 and go on the volume read job".
- **Merge (verified):** PR #228 merged 2026-12-18T23:55:33Z, merge commit `80a9c76381eeabeefc7c9b6fe62e0fa90edabb30`; the experiment folder at the merge commit equals the reviewed head f3efdcc5 (empty diff).
- **Gate at the go (verified, kubectl 23:55Z):** 0 GPUs held or pending by this direction, 0 unfinished Jobs (one failed Job object, the expired re-check). The read Job asks for no GPU.
- **Job (verified):** manifest `jobs/job-lp-volume-read-c-radiov4-td1.yaml` from the merge commit (sha256 923e0ded5bb7), server dry run ok, created 2026-12-18T23:56:05Z as `stacking-encoders-fcd-lp-c-radiov4-s0-td1-volread` (uid c1b08d81-d10c-4a8e-8231-310982eb8cb2). Pod `stacking-encoders-fcd-lp-c-radiov4-s0-td1-volread-dcqn5` on rci-tide-cpu-02.sdsu.edu, container 23:56:20Z to 23:57:57Z, exit 0, both volumes mounted read-only. Job Complete at 23:58:00Z.
- **Saved the same check (verified):** `results/lp/c-radiov4-td1/stacking-encoders-fcd-lp-c-radiov4-s0-td1-volread-dcqn5.log` (2,896,814 bytes, ends `=== exit 0`), `stacking-encoders-fcd-lp-c-radiov4-s0-td1-volread-dcqn5.pod.json`, `stacking-encoders-fcd-lp-c-radiov4-s0-td1-volread.job.yaml`.
- **Checker (verified, `check_volume_read.py` from the merge commit, `--expect-rows 7:1881,13:1880,14:1880`, exit 0, output in `results/lp/c-radiov4-td1/volume-read-check.txt`):** "saved shards whose volume file equals what the pod printed: 13 of 13"; "VOLUME READ CHECK PASSED: shards [7, 13, 14] are taken from the volume ({7: 1881, 13: 1880, 14: 1880})". No DIFFERENCE line.
- **The three shards, as read from the volume (verified):**
  - shard 7: `lp-td1-shard7of16-try1.jsonl`, 1881 rows (seeds 41/42/43: 625/615/641), sha256 56ee63f3669e, 960460 bytes, file mtime 2026-12-16T14:55:02Z, run config mtime 2026-12-16T06:47:57Z, 0 duplicate keys, 0 rows with an error field, t_d 1
  - shard 13: `lp-td1-shard13of16-try1.jsonl`, 1880 rows (656/644/580), sha256 26e554ea5a0f, 960350 bytes, file mtime 2026-12-16T21:55:00Z, run config mtime 2026-12-16T13:40:15Z, 0 duplicate keys, 0 rows with an error field, t_d 1
  - shard 14: `lp-td1-shard14of16-try1.jsonl`, 1880 rows (648/633/599), sha256 17a411db0f53, 959112 bytes, file mtime 2026-12-16T13:55:11Z, run config mtime 2026-12-16T05:52:52Z, 0 duplicate keys, 0 rows with an error field, t_d 1
  - Each file's mtime falls inside its pod's container window from Prometheus (entry of 2026-12-18T06:45Z): shard 7 06:41:43Z to 14:55:05Z, shard 13 13:35:29Z to 21:55:04Z, shard 14 05:47:12Z to 13:55:15Z.
- **Model file on the volume (verified):** `/mnt/runs/runs/pairings-c-radiov4-s0/model.pt`, sha256 3a6ce690e34d1123fb9ff32d9b4519ed3cc52450ac5fc181c61ca24f9ed8adab, 6,837,853,614 bytes, mtime 2026-11-22T04:41:51Z (before the eval Job's creation 2026-12-14T21:16:24Z); its first 12 hex equal the pin the 13 saved pod logs printed.
- **What stays lost for shards 7, 13 and 14:** their pod logs and pod JSONs, so their own exit line, the model pin line each pod printed, and the GPU-use summary. Their records and run configs are the volume's copies, not the pods' printed bodies; the tie to the run is the checker's tests above, not a pod log.
- **Count over the cell (verified, `count_fcd_lp_td1.py` over the folder, in `counts-by-seed.txt`):** 16 files with a records body, 30090 rows, 30090 unique (suite, episode_id, eval_seed), t_d [1], config c-radiov4, errors 0.
  - seed 41 successes 3959 of 10030 rate 39.472
  - seed 42 successes 4548 of 10030 rate 45.344
  - seed 43 successes 4176 of 10030 rate 41.635
- **Cleanup:** the read Job deleted 2026-12-18T23:58:40Z after the check passed (this session created it). ConfigMap `stacking-encoders-fcd-eval-src` kept.
- **Ledger:** one row for the read pod (queue wait 15 s, run 97 s, from the saved pod JSON).
- **Not done, on purpose:** no outcome read, no zone or case named. The lead recounts first.
- **Next step:** the lead's recount of this cell from the folder; any further Part A Job needs its own go.

## 2026-12-19T07:30Z [agent] Part A clean LIBERO at t_d = 1: nine Jobs submitted (none, dinov3, c-radiov4 x evaluation seeds 41, 42, 43); all Pending
- **Owner (experiment window, about 07:25Z):** "yes to all", in answer to this session's list of three lines: delete the expired re-check job and resubmit it on the L40; go on the nine clean t_d 1 jobs (none, dinov3 and c-radiov4, evaluation seeds 41, 42 and 43); merge 230 once the lead confirms it has nothing more. The lead had said one message naming all nine is enough if the owner types it.
- **Passes logged at submit, before any outcome is read (PLAN "Seeds"); each is one pass of the same trained model (training seed 0), 2,000 clean LIBERO rollouts in 4 shards of 500:**
  - `stacking-encoders-fcd-clean-none-s0-td1-e41`: submitted 2026-12-19T07:27:09Z, checkpoint none seed 0 /mnt/proxy/runs/baseline-none-s0 (model.pt sha256 b25e63e61d6297d523eb75f9e334f179e5faac58c06aaa81da92d4ca3fcdc732), t_d 1, evaluation seed 41; uid 49b68a3c-e789-4762-84cf-b51de3860cdf; manifest sha256 c316698f7d28c6f5895aff95843ed693a37518756d3ebcc266a65483bd84e2db; Job deadline 2026-12-21T11:27:09Z.
  - `stacking-encoders-fcd-clean-none-s0-td1-e42`: submitted 2026-12-19T07:27:09Z, checkpoint none seed 0 /mnt/proxy/runs/baseline-none-s0 (model.pt sha256 b25e63e61d6297d523eb75f9e334f179e5faac58c06aaa81da92d4ca3fcdc732), t_d 1, evaluation seed 42; uid 181f7e96-5a1b-47ae-95dd-8c45b02361e7; manifest sha256 98c37b7f657009d8c151f96b4400e822bd8d6589eee6c976f25ab9b6e88f67cc; Job deadline 2026-12-21T11:27:09Z.
  - `stacking-encoders-fcd-clean-none-s0-td1-e43`: submitted 2026-12-19T07:27:10Z, checkpoint none seed 0 /mnt/proxy/runs/baseline-none-s0 (model.pt sha256 b25e63e61d6297d523eb75f9e334f179e5faac58c06aaa81da92d4ca3fcdc732), t_d 1, evaluation seed 43; uid 693773a5-f231-4e21-aa89-d8dfb8be8f8f; manifest sha256 3cdf067f173b84abf2553de9fcdf37cbde917bb061833a363bfade23bdf03216; Job deadline 2026-12-21T11:27:10Z.
  - `stacking-encoders-fcd-clean-dinov3-s0-td1-e41`: submitted 2026-12-19T07:27:11Z, checkpoint dinov3 seed 0 /mnt/runs/runs/pairings-dinov3-s0 (81356eb8c77e99cd5fb8bfe6264e3df57c849a5b28f0627a58e66d988d4d59fa), t_d 1, evaluation seed 41; uid 0d66d7ae-51ea-4245-8772-e06f036a994f; manifest sha256 b2b2742c5711db49d3537cff5aee97e1eac49aca01854fe0da14def178640dd0; Job deadline 2026-12-22T00:27:11Z.
  - `stacking-encoders-fcd-clean-dinov3-s0-td1-e42`: submitted 2026-12-19T07:27:12Z, checkpoint dinov3 seed 0 /mnt/runs/runs/pairings-dinov3-s0 (81356eb8c77e99cd5fb8bfe6264e3df57c849a5b28f0627a58e66d988d4d59fa), t_d 1, evaluation seed 42; uid ed1403d7-938e-4644-aade-d8c03a6bd345; manifest sha256 c7fab3c98906501a442f81f56965e6a2e710d5e865b31168eedcd073fdbb0a1f; Job deadline 2026-12-22T00:27:12Z.
  - `stacking-encoders-fcd-clean-dinov3-s0-td1-e43`: submitted 2026-12-19T07:27:13Z, checkpoint dinov3 seed 0 /mnt/runs/runs/pairings-dinov3-s0 (81356eb8c77e99cd5fb8bfe6264e3df57c849a5b28f0627a58e66d988d4d59fa), t_d 1, evaluation seed 43; uid 1fb60858-4b98-4713-9315-cd1c28f26ac0; manifest sha256 a6fc1709b7d58e647c2019634152ea1e02828cefda9f05eecc8dd9e8a08228be; Job deadline 2026-12-22T00:27:13Z.
  - `stacking-encoders-fcd-clean-c-radiov4-s0-td1-e41`: submitted 2026-12-19T07:27:13Z, checkpoint c-radiov4 seed 0 /mnt/runs/runs/pairings-c-radiov4-s0 (3a6ce690e34d1123fb9ff32d9b4519ed3cc52450ac5fc181c61ca24f9ed8adab), t_d 1, evaluation seed 41; uid 3fc9a2ca-1f7e-4179-afa7-9d5b9d7c60c8; manifest sha256 50f7d0096df399c2f1ad7ec47f7f2b9449f63eacd843307f7c6922e97cd6bba9; Job deadline 2026-12-22T01:27:13Z.
  - `stacking-encoders-fcd-clean-c-radiov4-s0-td1-e42`: submitted 2026-12-19T07:27:14Z, checkpoint c-radiov4 seed 0 /mnt/runs/runs/pairings-c-radiov4-s0 (3a6ce690e34d1123fb9ff32d9b4519ed3cc52450ac5fc181c61ca24f9ed8adab), t_d 1, evaluation seed 42; uid 5d65c489-5e8f-4006-88e7-48fabdeb0a8d; manifest sha256 b785367a398355fc5af8903553b845a2dba6b4dbe71aa950edff9e171786f5e9; Job deadline 2026-12-22T01:27:14Z.
  - `stacking-encoders-fcd-clean-c-radiov4-s0-td1-e43`: submitted 2026-12-19T07:27:15Z, checkpoint c-radiov4 seed 0 /mnt/runs/runs/pairings-c-radiov4-s0 (3a6ce690e34d1123fb9ff32d9b4519ed3cc52450ac5fc181c61ca24f9ed8adab), t_d 1, evaluation seed 43; uid 65fa9485-430f-4a29-b76a-b14a03d571e0; manifest sha256 8de89f2327b709f1dc0dcc7be531b182b9744f06514b5a9b084aad9f3eb543d6; Job deadline 2026-12-22T01:27:15Z.
- **Source (verified):** commit `$C` = 3d2a1cb5ba7b7c33ea3a84526ba980be4d37d178; `render.py clean <cfg> <seed> --t-d 1 --parallel 1 --commit $C` run in a worktree at af0e220b (origin/main at the render; `render.py derive` passed: "clean: derived, 264 lines"); each file byte-equal to the render of 2026-12-19T05:05Z; "remaining FILL_ placeholders: none". Copies of the nine manifests in `results/clean/<cfgk>-td1-e<k>/` (gitignored).
- **Settings as rendered:** 1 NVIDIA L4 per pod, parallelism 1, completions 4, envs 4, try 1, cpu 4 / 4800m, memory 28Gi / 33Gi, ephemeral 50Gi / 58Gi; rollout cap / pod deadline / Job deadline: none 16,800 / 19,200 / 187,200 s, dinov3 24,900 / 27,000 / 234,000 s, c-radiov4 25,200 / 27,600 / 237,600 s; `ttlSecondsAfterFinished` 86,400 (the Job and its pod logs are deleted 24 h after the Job finishes). Records go to `/mnt/proxy/rollouts/fcd/<cfgk>-s0/td1/clean-td1-e<k>-shard<i>of4-try1.jsonl`.
- **ConfigMap `stacking-encoders-fcd-eval-src` (the one made for the `none` LIBERO-Plus Job, not recreated):** read back from Nautilus at 07:26Z; all 11 keys have the sha256 of `git show 3d2a1cb:world-model-stacking-encoders/src/<key>`, and each sha256 is in the rendered manifest once (verified; the pod exits 19 on a difference).
- **Server dry run (verified, 07:27Z):** each of the nine: "created (server dry run)", no warning. Then `kubectl create -f`.
- **Gate (verified, kubectl at 07:27:03Z, before the submits):** 1 Job in the namespace (the re-check, 1 Pending pod asking for 2 L40). With the nine at parallelism 1: 11 GPUs held or pending against 16, 10 Jobs against 20.
- **State at 07:27:27Z (verified):** nine pods Pending (shard 0 of each), no node. Scheduler: "2 Insufficient nvidia.com/gpu ... 287 node(s) didn't match Pod's node affinity/selector": the two open L4 nodes have no free card now. When they start is not known.
- **Watching:** no background watcher. One-shot checks on the owner's "status". At each check every newly finished pod's log and pod JSON are saved into `results/clean/<cfgk>-td1-e<k>/` in that same check. A Job that finishes with no check in the following 24 h loses its pod logs (the records stay on the volume); the owner is told this and asked for a "status" at least once a day.
- **Compute used so far:** none (all Pending).
- **Hand-off, vis-lab on Nautilus now:** ten Jobs, all this session's: these nine and `stacking-encoders-fd16-split-recheck-l40` (resubmitted 2026-12-19T07:26:11Z, sizing LOG). Nothing rented.
- **Next step:** per finished shard: "=== exit 0", the records body's sha256 against its "=== FILE" line, 500 records with `"t_d": 1` and the cell's evaluation seed, the `RUN CONFIG` line, `[gpu-summary]`, a ledger row. When a pass has 4 of 4 saved and checked: `job.json` and `pods-final.json` saved, the Job deleted, the folder path to the lead. The lead recounts before any zone or case is named. Other Part A cells (clean t_d 10 seeds 42 and 43, t_d 5 and 8, wave 2) each wait on their own go.

## 2026-12-20T04:45Z [agent] Part A clean LIBERO at t_d = 1: status check, 9 of 36 shards finished and saved, 1 running, the rest waiting for an L4
- **Asked by:** the owner's "status" in this window (2026-12-19 20:44 PST) and the lead's read request of 04:45Z (states only).
- **State (verified, kubectl 2026-12-20T04:44Z):** nine Jobs, none finished, none failed, `status.failed` 0 on each. Shards succeeded per Job: none e41 2, e42 1, e43 2; dinov3 e41 1, e42 1, e43 0; c-radiov4 e41 2, e42 0, e43 0. One pod Running: `stacking-encoders-fcd-clean-dinov3-s0-td1-e43-0-5ft4h` on nautilus-it-gpu06 since 2026-12-20T03:53:08Z (its last `[gpu]` lines at 04:45Z read 78 to 100%). Eight pods Pending, scheduler: "2 Insufficient nvidia.com/gpu" (the two open L4 nodes have no free card).
- **Saved in this check (verified):** pod log and pod JSON of each of the nine finished pods, into `results/clean/<cfgk>-td1-e<k>/<pod>.log` and `<pod>.pod.json` (gitignored); 0 token or key patterns in any log. Checked with `results/lp/tools/chk_fcd_shard.py`:
  - c-radiov4 e41 shard 0 (`stacking-encoders-fcd-clean-c-radiov4-s0-td1-e41-0-ww2n2`, nautilus-it-gpu05): container 2026-12-19T10:32:22Z to 2026-12-19T11:59:11Z, exit 0, 500 rows (evaluation seed 41: 500), body sha256 f09a1ee40e6e equals the "=== FILE" line, 237102 bytes, 0 duplicate keys, 0 rows with an error field, model pin 3a6ce690e34d, RUN CONFIG t_d 1, rows t_d [1], GPU use 85.8% mean over the whole pod, log 268755 bytes
  - c-radiov4 e41 shard 1 (`stacking-encoders-fcd-clean-c-radiov4-s0-td1-e41-1-xngld`, nautilus-it-gpu05): container 2026-12-19T12:28:33Z to 2026-12-19T13:52:57Z, exit 0, 500 rows (evaluation seed 41: 500), body sha256 4688c9bb7728 equals the "=== FILE" line, 237139 bytes, 0 duplicate keys, 0 rows with an error field, model pin 3a6ce690e34d, RUN CONFIG t_d 1, rows t_d [1], GPU use 86.5% mean over the whole pod, log 268056 bytes
  - dinov3 e41 shard 0 (`stacking-encoders-fcd-clean-dinov3-s0-td1-e41-0-4jvsq`, nautilus-it-gpu06): container 2026-12-19T23:48:03Z to 2026-12-20T01:01:28Z, exit 0, 500 rows (evaluation seed 41: 500), body sha256 065d0c54b90d equals the "=== FILE" line, 234070 bytes, 0 duplicate keys, 0 rows with an error field, model pin 81356eb8c77e, RUN CONFIG t_d 1, rows t_d [1], GPU use 84.8% mean over the whole pod, log 261940 bytes
  - dinov3 e42 shard 0 (`stacking-encoders-fcd-clean-dinov3-s0-td1-e42-0-ncmh8`, nautilus-it-gpu05): container 2026-12-19T12:42:47Z to 2026-12-19T14:04:33Z, exit 0, 500 rows (evaluation seed 42: 500), body sha256 d30a143a0d2a equals the "=== FILE" line, 234210 bytes, 0 duplicate keys, 0 rows with an error field, model pin 81356eb8c77e, RUN CONFIG t_d 1, rows t_d [1], GPU use 88.3% mean over the whole pod, log 264701 bytes
  - none e41 shard 0 (`stacking-encoders-fcd-clean-none-s0-td1-e41-0-ff45c`, nautilus-it-gpu06): container 2026-12-19T12:37:54Z to 2026-12-19T13:36:23Z, exit 0, 500 rows (evaluation seed 41: 500), body sha256 de8abc861a69 equals the "=== FILE" line, 232608 bytes, 0 duplicate keys, 0 rows with an error field, model pin b25e63e61d62, RUN CONFIG t_d 1, rows t_d [1], GPU use 82.1% mean over the whole pod, log 256596 bytes
  - none e41 shard 1 (`stacking-encoders-fcd-clean-none-s0-td1-e41-1-tksrm`, nautilus-it-gpu05): container 2026-12-19T18:24:06Z to 2026-12-19T19:23:49Z, exit 0, 500 rows (evaluation seed 41: 500), body sha256 941c2b2ca647 equals the "=== FILE" line, 232609 bytes, 0 duplicate keys, 0 rows with an error field, model pin b25e63e61d62, RUN CONFIG t_d 1, rows t_d [1], GPU use 83.5% mean over the whole pod, log 256905 bytes
  - none e42 shard 0 (`stacking-encoders-fcd-clean-none-s0-td1-e42-0-xv4fd`, nautilus-it-gpu06): container 2026-12-19T14:26:57Z to 2026-12-19T15:30:47Z, exit 0, 500 rows (evaluation seed 42: 500), body sha256 8a3f0b34e8fc equals the "=== FILE" line, 232636 bytes, 0 duplicate keys, 0 rows with an error field, model pin b25e63e61d62, RUN CONFIG t_d 1, rows t_d [1], GPU use 85.0% mean over the whole pod, log 257959 bytes
  - none e43 shard 0 (`stacking-encoders-fcd-clean-none-s0-td1-e43-0-rz6dj`, nautilus-it-gpu06): container 2026-12-19T15:31:00Z to 2026-12-19T16:33:48Z, exit 0, 500 rows (evaluation seed 43: 500), body sha256 5f8c73c1558b equals the "=== FILE" line, 232655 bytes, 0 duplicate keys, 0 rows with an error field, model pin b25e63e61d62, RUN CONFIG t_d 1, rows t_d [1], GPU use 85.0% mean over the whole pod, log 257721 bytes
  - none e43 shard 1 (`stacking-encoders-fcd-clean-none-s0-td1-e43-1-fgf6m`, nautilus-it-gpu06): container 2026-12-19T19:57:03Z to 2026-12-19T21:00:47Z, exit 0, 500 rows (evaluation seed 43: 500), body sha256 9ebbebff5f55 equals the "=== FILE" line, 232669 bytes, 0 duplicate keys, 0 rows with an error field, model pin b25e63e61d62, RUN CONFIG t_d 1, rows t_d [1], GPU use 82.3% mean over the whole pod, log 257992 bytes
  - each log: one `=== exit 0` line, "500 jobs, 0 already in ..., 500 to run", one records file block, "[errors] no .errors.jsonl for this shard".
- **Pace (verified times, speculative projection):** first container start 2026-12-19T10:32Z; 9 shards finished and 1 running in the 18.2 h since, about 0.6 L4 cards on average. 26 shards are not started. At this pace they need roughly 50 h; the Job deadlines are 2026-12-21T11:27Z (none), 2026-12-22T00:27Z (dinov3), 2026-12-22T01:27Z (c-radiov4), 31 to 45 h from this check. Some passes may hit their Job deadline before 4 of 4. Told to the owner and the lead; no change to any Job without the owner's line.
- **Ledger:** nine rows added to `compute/nautilus-job-times.csv`, times from the saved pod JSONs.
- **Compute used so far by the nine Jobs:** 10.58 L4-hours in finished pods, plus the running pod.
- **Other state (verified, same check):** `stacking-encoders-fd16-split-recheck-l40` pod `-r4xlw` Pending since 2026-12-19T07:26:11Z (no node with two free L40), Job deadline 2026-12-21T07:26Z. Quota `a100-limit` hard 0, used 0. PRs #231, #232, #233 OPEN (heads 9ef09f7f, c4afd5d4, d3f89435). No line from the owner in this window between 2026-12-19T08:10Z and this "status".
- **Not done, on purpose:** no count, no outcome read, no zone or case named. No Job deleted (no pass is at 4 of 4).
- **Next step:** unchanged. At each "status": save every newly finished pod in the same check; at 4 of 4 for a pass, `job.json` and `pods-final.json`, delete the Job, folder path to the lead. A finished Job's logs are deleted 24 h after it finishes.

## 2026-12-20T23:10Z [agent] Part A clean LIBERO at t_d = 1: status check, two passes at 4 of 4 (c-radiov4 e41, none e42) saved and their Jobs deleted; 16 of 36 shards done
- **Asked by:** the lead's read request of 23:02Z (the owner's "status" in the planning window); states only.
- **State (verified, kubectl 2026-12-20T23:06Z):** `status.failed` 0 on all nine Jobs. Shards succeeded: none e41 2, e42 4 (Complete 2026-12-20T16:20:58Z), e43 2; dinov3 e41 2, e42 1, e43 1; c-radiov4 e41 4 (Complete 2026-12-20T20:02:34Z), e42 0, e43 0. Running: `stacking-encoders-fcd-clean-dinov3-s0-td1-e43-1-sf9ws` on nautilus-it-gpu05 since 22:12:38Z (`[gpu]` 100% at 23:09Z). Pending: one pod in each of the six other Jobs; scheduler "2 Insufficient nvidia.com/gpu".
- **Saved in this check (verified):** pod log and pod JSON of the seven newly finished pods into `results/clean/<cfgk>-td1-e<k>/`; 0 token or key patterns; checked with `results/lp/tools/chk_fcd_shard.py`:
  - c-radiov4 e41 shard 2 (`stacking-encoders-fcd-clean-c-radiov4-s0-td1-e41-2-v6qht`, nautilus-it-gpu05): container 2026-12-20T06:07:39Z to 2026-12-20T07:35:10Z, exit 0, 500 rows (evaluation seed 41: 500), body sha256 036dae9b0434 equals the "=== FILE" line, 237093 bytes, 0 duplicate keys, 0 rows with an error field, model pin 3a6ce690e34d, RUN CONFIG t_d 1, rows t_d [1], GPU use 89.0% mean over the whole pod, log 269144 bytes
  - c-radiov4 e41 shard 3 (`stacking-encoders-fcd-clean-c-radiov4-s0-td1-e41-3-7rnrv`, nautilus-it-gpu05): container 2026-12-20T18:40:18Z to 2026-12-20T20:02:31Z, exit 0, 500 rows (evaluation seed 41: 500), body sha256 1e24fe2a8b11 equals the "=== FILE" line, 237083 bytes, 0 duplicate keys, 0 rows with an error field, model pin 3a6ce690e34d, RUN CONFIG t_d 1, rows t_d [1], GPU use 87.1% mean over the whole pod, log 267290 bytes
  - dinov3 e41 shard 1 (`stacking-encoders-fcd-clean-dinov3-s0-td1-e41-1-8tq94`, nautilus-it-gpu06): container 2026-12-20T09:05:25Z to 2026-12-20T10:22:13Z, exit 0, 500 rows (evaluation seed 41: 500), body sha256 3a1fda3ff595 equals the "=== FILE" line, 234053 bytes, 0 duplicate keys, 0 rows with an error field, model pin 81356eb8c77e, RUN CONFIG t_d 1, rows t_d [1], GPU use 85.8% mean over the whole pod, log 262931 bytes
  - dinov3 e43 shard 0 (`stacking-encoders-fcd-clean-dinov3-s0-td1-e43-0-5ft4h`, nautilus-it-gpu06): container 2026-12-20T03:53:08Z to 2026-12-20T05:11:38Z, exit 0, 500 rows (evaluation seed 43: 500), body sha256 eaadeb729258 equals the "=== FILE" line, 234227 bytes, 0 duplicate keys, 0 rows with an error field, model pin 81356eb8c77e, RUN CONFIG t_d 1, rows t_d [1], GPU use 85.6% mean over the whole pod, log 263572 bytes
  - none e42 shard 1 (`stacking-encoders-fcd-clean-none-s0-td1-e42-1-qflz9`, nautilus-it-gpu05): container 2026-12-20T05:26:18Z to 2026-12-20T06:31:31Z, exit 0, 500 rows (evaluation seed 42: 500), body sha256 2e1070ae720f equals the "=== FILE" line, 232652 bytes, 0 duplicate keys, 0 rows with an error field, model pin b25e63e61d62, RUN CONFIG t_d 1, rows t_d [1], GPU use 85.3% mean over the whole pod, log 258235 bytes
  - none e42 shard 2 (`stacking-encoders-fcd-clean-none-s0-td1-e42-2-kf9tq`, nautilus-it-gpu06): container 2026-12-20T06:31:51Z to 2026-12-20T07:38:55Z, exit 0, 500 rows (evaluation seed 42: 500), body sha256 5d2d17f709d9 equals the "=== FILE" line, 232660 bytes, 0 duplicate keys, 0 rows with an error field, model pin b25e63e61d62, RUN CONFIG t_d 1, rows t_d [1], GPU use 86.2% mean over the whole pod, log 258934 bytes
  - none e42 shard 3 (`stacking-encoders-fcd-clean-none-s0-td1-e42-3-vcb62`, nautilus-it-gpu06): container 2026-12-20T15:16:43Z to 2026-12-20T16:20:54Z, exit 0, 500 rows (evaluation seed 42: 500), body sha256 59133da95787 equals the "=== FILE" line, 232600 bytes, 0 duplicate keys, 0 rows with an error field, model pin b25e63e61d62, RUN CONFIG t_d 1, rows t_d [1], GPU use 81.8% mean over the whole pod, log 257916 bytes
- **Two passes complete (verified):** `results/clean/c-radiov4-td1-e41/` and `results/clean/none-td1-e42/` each hold 4 pod logs and pod JSONs (shards 0 to 3, each checked as above or in the entry of 2026-12-20T04:45Z), `job.json` (succeeded 4, failed 0) and `pods-final.json` (4 pods, indexes 0 to 3, all Succeeded). Jobs `stacking-encoders-fcd-clean-c-radiov4-s0-td1-e41` and `stacking-encoders-fcd-clean-none-s0-td1-e42` deleted 2026-12-20T23:09Z (this session created them); no pod of either left. The folder paths go to the lead for the recount.
- **Pace and deadlines (times verified, projection speculative):** 7 shards finished since the check of 04:45Z (18.4 h), 9 in the 18.2 h before; all on the two L4 nodes (gpu05, gpu06). Left: 19 shards not started plus 1 running. Job deadlines: none e41 and e43 2026-12-21T11:27Z (12.3 h away, 2 shards each); dinov3 2026-12-22T00:27Z (e41 2, e42 3, e43 2 after the running one); c-radiov4 2026-12-22T01:27Z (e42 and e43 4 each, none started). At the pace so far about 6 more shards fit before the none deadline and about 12 before the last; several passes will likely expire before 4 of 4. Their finished shards stay on the proxy volume and their logs are saved here. Told to the lead; no change to any Job without the owner's line.
- **Ledger:** seven rows added to `compute/nautilus-job-times.csv`, times from the saved pod JSONs.
- **Not done, on purpose:** no count, no outcome read, no zone or case named.
- **Next step:** at each "status": save newly finished pods in the same check; at 4 of 4, `job.json` and `pods-final.json`, delete the Job, folder path to the lead. When a Job reaches its deadline: save `job.json` and every pod, then tell the lead which shards exist.

## 2026-12-21T00:40Z [agent] Part A clean LIBERO at t_d = 1: status check, one more shard saved; 17 of 36 done, 2 running
- **Asked by:** the owner's "status" in this window (2026-12-20 16:39 PST).
- **State (verified, kubectl 2026-12-21T00:39Z):** `status.failed` 0 on all seven open Jobs. Shards succeeded: none e41 2, e43 2; dinov3 e41 2, e42 1, e43 2; c-radiov4 e42 0, e43 0 (plus the two complete passes, Jobs deleted 2026-12-20T23:09Z). Running: `...-none-s0-td1-e43-2-f8tmk` on gpu06 since 00:03:23Z; `...-c-radiov4-s0-td1-e43-0-gr286` on gpu05 since 00:35:32Z. Pending: none e41 shard 2, dinov3 e41 shard 2, e42 shard 1, e43 shard 2, c-radiov4 e42 shard 0.
- **Saved and checked (verified):** `results/clean/dinov3-td1-e43/stacking-encoders-fcd-clean-dinov3-s0-td1-e43-1-sf9ws.log` and `.pod.json`: container 2026-12-20T22:12:38Z to 2026-12-20T23:33:54Z on nautilus-it-gpu05, exit 0, 500 rows (evaluation seed 43: 500), body sha256 6777316aea17 equals the "=== FILE" line, 234247 bytes, 0 duplicate keys, 0 rows with an error field, model pin 81356eb8c77e, RUN CONFIG t_d 1, GPU use 87.9% mean; 0 token patterns. One ledger row.
- **No configuration complete yet** (none 1 of 3 passes, dinov3 0 of 3, c-radiov4 1 of 3).
- **Deadlines unchanged:** none e41 and e43 2026-12-21T11:27Z; dinov3 2026-12-22T00:27Z; c-radiov4 2026-12-22T01:27Z. If a pass expires: per the lead's read of PLAN line 59 (message of 2026-12-20T23:22Z), the same Job is resubmitted under the same name from the same render (commit 3d2a1cb, --try 1) after the expired one is deleted, resuming from the records files; each needs the owner's own lines in this window.

## 2026-12-22T00:05Z [agent] NRP restricted aria-world over ConfigMaps; every Job and ConfigMap of this direction was deleted (not by this session); state checked
- **Trigger (relayed by the lead, 2026-12-21T18:55Z):** NRP User Support emailed all aria-world members (2026-12-21 10:25 PST): the namespace is restricted, no new pods, because of data stored in ConfigMaps (NRP: 154 ConfigMaps, 48.9 MB; etcd filled). Policy: Kubernetes objects are not storage; code must live on a PVC, S3 or the image.
- **Snapshot read by this session at 2026-12-21T18:56Z (verified, kubectl):** 154 ConfigMaps, 47.8 MB of data: 19 `stacking-encoders-*` (this direction's, 2.96 MB), 134 `vissam-*` (not created by vis-lab sessions; 44.84 MB), 1 `kube-root-ca.crt`. Every key of our 19 has a git blob in this repository; the two gzip subsets (`pairings-lp-subset`, `proxy-subset-full`) decompress to a JSON that is a git blob. Our Jobs' command/args/env: 8.6 to 8.8 kB per clean Job, 14.2 kB per 16-layer Job, 2.4 kB per two-card Job (embedded scripts). Quotas `reached-quota`, `high-priority-ban`, `low-priority-ban` at pods 0 (the restriction). A private copy of that snapshot (cms.json, jobs.json, pods.json) is at `~/.cache/vis-lab/aria-world-snapshot-2026-12-21T1856Z/` (outside git, mode 600).
- **Saved by this session at 18:56Z before the deletes (verified, each checked with `chk_fcd_shard.py`):** ten finished clean pods:
  - c-radiov4 e42 shard 0 (`stacking-encoders-fcd-clean-c-radiov4-s0-td1-e42-0-p88bp`, nautilus-it-gpu05): 2026-12-21T03:47:00Z to 2026-12-21T05:13:54Z, exit 0, 500 rows (seed 42), body sha256 33a221590d3b equals its "=== FILE" line, 0 duplicate keys, 0 error rows, model pin 3a6ce690e34d, t_d 1, GPU 87.6%
  - c-radiov4 e43 shard 0 (`stacking-encoders-fcd-clean-c-radiov4-s0-td1-e43-0-gr286`, nautilus-it-gpu05): 2026-12-21T00:35:32Z to 2026-12-21T02:05:53Z, exit 0, 500 rows (seed 43), body sha256 f3ce5b488418 equals its "=== FILE" line, 0 duplicate keys, 0 error rows, model pin 3a6ce690e34d, t_d 1, GPU 88.4%
  - c-radiov4 e43 shard 1 (`stacking-encoders-fcd-clean-c-radiov4-s0-td1-e43-1-4gtgn`, nautilus-it-gpu06): 2026-12-21T08:08:05Z to 2026-12-21T09:41:48Z, exit 0, 500 rows (seed 43), body sha256 0f630ffe5d4a equals its "=== FILE" line, 0 duplicate keys, 0 error rows, model pin 3a6ce690e34d, t_d 1, GPU 87.2%
  - c-radiov4 e43 shard 2 (`stacking-encoders-fcd-clean-c-radiov4-s0-td1-e43-2-dhq77`, nautilus-it-gpu05): 2026-12-21T16:14:38Z to 2026-12-21T17:46:42Z, exit 0, 500 rows (seed 43), body sha256 6205a8e50178 equals its "=== FILE" line, 0 duplicate keys, 0 error rows, model pin 3a6ce690e34d, t_d 1, GPU 88.0%
  - dinov3 e41 shard 2 (`stacking-encoders-fcd-clean-dinov3-s0-td1-e41-2-mss9l`, nautilus-it-gpu05): 2026-12-21T13:36:17Z to 2026-12-21T14:51:54Z, exit 0, 500 rows (seed 41), body sha256 791ce52f1741 equals its "=== FILE" line, 0 duplicate keys, 0 error rows, model pin 81356eb8c77e, t_d 1, GPU 84.7%
  - dinov3 e42 shard 1 (`stacking-encoders-fcd-clean-dinov3-s0-td1-e42-1-rb8pn`, nautilus-it-gpu06): 2026-12-21T01:09:58Z to 2026-12-21T02:33:41Z, exit 0, 500 rows (seed 42), body sha256 7dde9c8ceac9 equals its "=== FILE" line, 0 duplicate keys, 0 error rows, model pin 81356eb8c77e, t_d 1, GPU 87.2%
  - dinov3 e43 shard 2 (`stacking-encoders-fcd-clean-dinov3-s0-td1-e43-2-rnrd5`, nautilus-it-gpu05): 2026-12-21T06:38:35Z to 2026-12-21T07:57:23Z, exit 0, 500 rows (seed 43), body sha256 256cb8c4d0df equals its "=== FILE" line, 0 duplicate keys, 0 error rows, model pin 81356eb8c77e, t_d 1, GPU 85.9%
  - none e41 shard 2 (`stacking-encoders-fcd-clean-none-s0-td1-e41-2-4bshm`, nautilus-it-gpu05): 2026-12-21T07:57:36Z to 2026-12-21T08:56:10Z, exit 0, 500 rows (seed 41), body sha256 7fdcfb7fe391 equals its "=== FILE" line, 0 duplicate keys, 0 error rows, model pin b25e63e61d62, t_d 1, GPU 82.4%
  - none e43 shard 2 (`stacking-encoders-fcd-clean-none-s0-td1-e43-2-f8tmk`, nautilus-it-gpu06): 2026-12-21T00:03:23Z to 2026-12-21T01:07:15Z, exit 0, 500 rows (seed 43), body sha256 aaeaea7d93b3 equals its "=== FILE" line, 0 duplicate keys, 0 error rows, model pin b25e63e61d62, t_d 1, GPU 84.4%
  - none e43 shard 3 (`stacking-encoders-fcd-clean-none-s0-td1-e43-3-gkq9w`, nautilus-it-gpu05): 2026-12-21T02:41:46Z to 2026-12-21T03:46:53Z, exit 0, 500 rows (seed 43), body sha256 c181294b4c06 equals its "=== FILE" line, 0 duplicate keys, 0 error rows, model pin b25e63e61d62, t_d 1, GPU 80.8%
  plus `job.json` and `pods-final.json` of `stacking-encoders-fcd-clean-none-s0-td1-e43` (Complete 2026-12-21T03:46:56Z, 4 of 4) and `-none-s0-td1-e41` (Failed DeadlineExceeded 2026-12-21T11:27:10Z, 3 of 4), and the expired re-check's status (`../2026-12-02-full-depth-sizing/results/split-check-recheck-l40-try1/job-status-expired-2026-12-21.yaml`; DeadlineExceeded 2026-12-21T07:26:12Z, never scheduled).
- **The deletes (verified from Prometheus and kubectl; who ran them: the owner says a Codex agent, not this session):** between about 2026-12-21T19:03Z and 19:05Z all 11 of our Jobs were deleted and, by 2026-12-22T00:01Z, 153 ConfigMaps: all 19 of ours AND all 134 `vissam-*`. Left: 1 ConfigMap (`kube-root-ca.crt`), 0 Jobs, 0 pods in the namespace. Secrets, PVCs and our volumes untouched (`stacking-encoders-features`, `-proxy`, `-runs` present).
- **Lost by the deletes:** four clean shards killed mid-run about 55 min in (`...c-radiov4-s0-td1-e42-1-wshxq`, `...c-radiov4-s0-td1-e43-3-4qvtl`, `...dinov3-s0-td1-e41-3-ll76j`, `...dinov3-s0-td1-e43-3-kkz4s`; started 18:08Z on nautilus-it-gpu03, last seen Running 19:03 to 19:04Z, terminated reason Error); their pod logs were not saved. Their partial records are in the shard files on the proxy volume and resume on a resubmit (same render, --try 1).
- **Clean pass state (shards finished with saved, checked logs):** none e41 3 of 4 (expired), e42 4, e43 4; dinov3 e41 3, e42 2, e43 3; c-radiov4 e41 4, e42 1, e43 3. Configuration `none`: e42 and e43 complete, e41 needs shard 3.
- **Ledger:** ten rows (finished pods) and four rows (killed pods, end from Prometheus at 1-minute steps).
- **Not done, on purpose:** no count, no outcome read. Nothing resubmitted: the namespace is restricted, and per the lead no vis-lab Job runs again until its code comes from the volume or the image (to be planned by PR).

## 2026-12-23T03:50Z [agent] PR #243 merged: the clean Jobs take their code from GitHub; nothing submitted
- **What:** merge commit 11ca644503d5db10c4ae4a7f17199063d9f1a659 (2026-12-23T03:47:55Z). No ConfigMap and no script in the clean Job: the 11 evaluation files come from 3d2a1cb5ba7b7c33ea3a84526ba980be4d37d178 (pinned in `render.py`), the pod script `jobs/clean_pod.sh` from the script commit `$S` = 8198afd9643226b0643916b19245bfad3e01b633; one sha256 over the 12 files is checked in the pod (exit 19). TTL 7 days instead of 24 h.
- **Same code as the finished shards (verified):** all 27 saved shard logs name 3d2a1cb; the nine submitted Job files list the 11 hashes of that commit; rendered again, they differ from the new render only in the way the code arrives, three env values and the TTL. So a cut pass can go on under the same Job name with `--try 1`.
- **Review:** three passes by a fresh read-only reviewer; no must-fix; two should-fix (the two-card clock; a success flag that did nothing), fixed; clean at 8f593f19736fe8a642a3f861f985c1ee8fe30a2d. On main after the merge: the four test scripts pass, NRP preflight 0.3.0 RESULT=ok on all 38 clean cells, no warning.
- **Not tested:** a clean Job on a real pod, a server dry run. The same image and mount ran for the first 16-layer pod on 2026-12-23T03:20Z (that LOG).
- **`lp`, `smoke`, `partb`** renders refuse `--commit` until their code comes from git too.
- **Next step:** the nine missing shards (none e41 1; dinov3 e41 1, e42 2, e43 1; c-radiov4 e42 3, e43 1; six Jobs) on the owner's go per Job.

## 2026-12-23T17:46Z [agent] Part A clean LIBERO at t_d = 1: the six Jobs with missing shards submitted; all pods waiting for an L4
- **Go:** the owner's OK for these six Jobs, passed on by the lead (2026-12-23, about 17:35Z). Test-set use: clean LIBERO, three checkpoints of training seed 0, evaluation seeds as in the names.
- **Submitted (verified, kubectl; created 2026-12-23T17:38:09Z to 17:38:14Z),** rendered on main from code commit 3d2a1cb5ba7b7c33ea3a84526ba980be4d37d178 and script commit 8198afd9643226b0643916b19245bfad3e01b633, `--try 1`, `--parallel 2`:
  - `stacking-encoders-fcd-clean-none-s0-td1-e41`: uid a8904064-4f31-45f6-9938-b83d517e45f6; file sha256 96ce24d01106; still to run: shard 3 (0 to 2 were finished)
  - `stacking-encoders-fcd-clean-dinov3-s0-td1-e41`: uid 9ee94a3c-1858-48de-a5e3-de9203aa25f0; file sha256 e5620a916231; still to run: shard 3 (0 to 2 were finished)
  - `stacking-encoders-fcd-clean-dinov3-s0-td1-e42`: uid 932e1ba0-7135-4e4b-9f39-d80916600ed8; file sha256 14df34d92711; still to run: shards 2 and 3 (0 and 1 were finished)
  - `stacking-encoders-fcd-clean-dinov3-s0-td1-e43`: uid d384a204-360f-40d2-b937-cbc032577729; file sha256 610f9b6fd247; still to run: shard 3 (0 to 2 were finished)
  - `stacking-encoders-fcd-clean-c-radiov4-s0-td1-e42`: uid 3e1a4697-8ede-4a34-8951-94f4f9b3ac97; file sha256 cbfaa516b574; still to run: shards 1 to 3 (0 was finished)
  - `stacking-encoders-fcd-clean-c-radiov4-s0-td1-e43`: uid 9077619b-093f-44b5-843b-630985faabe1; file sha256 75e3bfe8e98c; still to run: shard 3 (0 to 2 were finished)
- **Resumed passes:** same names, checkpoints, seeds and records files as the Jobs deleted on 2026-12-21, so each pass counts as one. The four shards cut on 2026-12-21 go on from their partial records. The 15 shards of these six passes that were already finished get a short pod that reprints their records; the recount takes one log per shard.
- **Checks before the submit (verified):** `jobs/test_render.py` all ok; `compute/code_from_git.py check` ok, NRP preflight RESULT=ok and the server dry run passed on all six files; no Job of these names existed. With the four 16-layer training Jobs: 10 Jobs, at most 16 GPUs, which is the gate's limit.
- **State at 2026-12-23T17:46Z (verified):** all 12 pods Pending, no node assigned. Job deadlines about 2026-12-25T11:38Z (none), 19:38Z (dinov3), 20:38Z (c-radiov4). A finished Job and its logs are deleted by the cluster 7 days after it ends.
- **Not done, on purpose:** no count, no outcome read.
- **Next step:** first pod: `kubectl logs POD -c code` (two "checked out" lines), env bundle key 9182f8131559, `MODE: resume` where records exist. Save each finished pod's log and pod JSON into `results/clean/<cfgk>-td1-e<k>/`, ledger rows; tell the lead when a configuration has its three passes.

## 2026-12-24T03:10Z [agent] Part A clean LIBERO at t_d = 1: 1 of the 9 missing shards finished, dinov3 evaluation seed 41 at 4 of 4; 8 shards wait for an L4
- **State (verified, kubectl 2026-12-24T03:08Z):** no failed pod. Shards succeeded per Job: none e41 2; dinov3 e41 4 (Complete 2026-12-24T01:56:46Z), e42 1, e43 0; c-radiov4 e42 1, e43 0. No pod Running, 10 Pending.
- **New rollouts:** only dinov3 e41 shard 3 (276 records existed, 224 run, container 23:52:38Z to 00:19:48Z on nautilus-it-gpu06, GPU use 83.1% on average over the rollout phase). The other seven finished pods found 500 of 500 records and reprinted them, about 5 to 7 minutes each at 0% GPU use.
- **Saved in this check (verified):** log, `code` container log and pod JSON of the eight pods in `results/clean/<cfgk>-td1-e<k>/` (gitignored), and `job-e41-20261223.json` for dinov3 e41. Checked with `chk_fcd_shard.py`: exit 0, file hash as printed, 500 rows, t_d 1, the one evaluation seed of the name, no repeated key, no error field, in each. 0 token patterns. Each `code` log has its two "checked out" lines.
- **Still to run:** none e41 shard 3; dinov3 e42 shards 2 and 3, e43 shard 3; c-radiov4 e42 shards 1 to 3, e43 shard 3. Eight more reprint pods stand in the same queue. No configuration has its three passes in this resubmit yet.
- **Deadlines:** 2026-12-25T11:38Z (none), 19:38Z (dinov3), 20:38Z (c-radiov4). dinov3 e41 is deleted by the cluster with its logs about 2026-12-31T01:56Z.
- **Not done, on purpose:** no count, no outcome read. **Ledger:** eight rows. **Next step:** the same check at the next status; tell the lead when a configuration has its three passes.

## 2026-12-25T04:19Z [agent] Part A clean LIBERO at t_d = 1: DINOv3 and C-RADIOv4 have all three passes; none lacks one shard, which is running
- **State (verified, kubectl 04:18Z):** dinov3 e41, e42, e43 and c-radiov4 e42, e43 Complete, 4 of 4 each (c-radiov4 e41 was done before the resubmit). none e41 at 3 of 4: shard 3 Running since 03:44:51Z, 163 of 500 records at 04:18:50Z; about 05:05Z to the end at that pace (speculative), deadline 11:38Z. No clean pod Pending or failed.
- **Missing shards:** 8 of the 9 finished. New rollouts since the last entry: dinov3 e42 shards 2 and 3 (500 each) and e43 shard 3 (311); c-radiov4 e42 shard 1 (328), shards 2 and 3 (500 each) and e43 shard 3 (328). GPU use over the rollout phase 86 to 91% on L4s. The other seven new pods reprinted finished records.
- **Saved (verified):** log, `code` log and pod JSON of 14 pods in `results/clean/` (gitignored). `chk_fcd_shard.py` on each: exit 0, file hash as printed, 500 rows, t_d 1, one evaluation seed, no repeated key, no error field.
- **Passes (verified, from the saved logs):** 2,000 unique rollout keys in each pass of dinov3 and c-radiov4 (e41 to e43) and of none e42 and e43; where a shard was printed twice the keys are the same.
- **Not done, on purpose:** no count, no outcome read; the lead recounts first. **Ledger:** 14 rows.
- **Cluster deletes the Jobs and logs 7 days after each end:** dinov3 e41 2026-12-31T01:56Z, e43 17:48Z, e42 18:09Z, c-radiov4 e42 23:11Z, e43 2027-01-01T00:26Z.
- **Next step:** save and check none e41 shard 3 when it ends, then tell the lead that none is complete.

## 2026-12-25T04:43Z [agent] Part A clean LIBERO at t_d = 1: all nine passes complete, ready for the lead's recount
- **Last shard (verified):** none e41 shard 3, pod `stacking-encoders-fcd-clean-none-s0-td1-e41-3-x6dw4`, 500 rollouts, 03:44:51Z to 04:43:02Z on nautilus-it-gpu06 (L4), exit 0, GPU use 86.7% over the rollout phase. `chk_fcd_shard.py`: file hash as printed, 500 rows, t_d 1, evaluation seed 41, no repeated key, no error field. Log, `code` log, pod and Job JSON saved in `results/clean/none-td1-e41/`.
- **Passes (verified, from the saved logs):** none, dinov3 and c-radiov4, evaluation seeds 41 to 43: 2,000 unique rollout keys in each. All six resubmitted Jobs Complete, none reached its deadline; the cluster deletes none e41 about 2027-01-01T04:43Z.
- **Not done, on purpose:** no count, no outcome read. **Ledger:** one row. **Next step:** the lead recounts, none (the validity gate) first, then dinov3 and c-radiov4.

## 2026-12-25T08:56Z [agent] Part A clean LIBERO at t_d = 10 (full inference), evaluation seeds 42 and 43: five of the six Jobs submitted, all pods waiting for an L4
- **Go:** the owner's OK, typed to the lead in the planning window and passed on by the lead (2026-12-25T08:54Z), for six Jobs (PLAN Part A "Cells" item 2): five now, c-radiov4 e43 once it fits within 16 GPUs. It includes one delete and resubmit with `--try 1` per Job that reaches its deadline; a second one goes back to the lead.
- **Test-set use:** clean LIBERO, 2,000 rollouts per pass, stage 2 joint-mask checkpoints of training seed 0 (none b25e63e61d62, dinov3 81356eb8c77e, c-radiov4 3a6ce690e34d), t_d = 10, evaluation seeds as in the names. Known when this is written: the lead's recount of the t_d = 1 passes (direction LOG 2026-12-25 04:45 UTC).
- **Submitted (verified, kubectl),** rendered on main from code commit 3d2a1cb5ba7b7c33ea3a84526ba980be4d37d178 and script commit 8198afd9643226b0643916b19245bfad3e01b633, `--try 1`, `--parallel 2`, 4 shards each:
  - `stacking-encoders-fcd-clean-none-s0-td10-e42`: created 08:55:16Z, uid 4e0fb9c5-2dd2-498f-b290-18862888e45d, file sha256 0369ea537648, deadline 2026-12-27T02:55Z
  - `stacking-encoders-fcd-clean-none-s0-td10-e43`: created 08:55:17Z, uid 8a7d745c-b9df-4264-a6ba-ded82439713c, file sha256 e5188f144c3e, deadline 2026-12-27T02:55Z
  - `stacking-encoders-fcd-clean-dinov3-s0-td10-e42`: created 08:55:18Z, uid 278715d6-d1e3-49ae-918d-39e5c87d3a8d, file sha256 1a3d97125f81, deadline 2026-12-27T10:55Z
  - `stacking-encoders-fcd-clean-dinov3-s0-td10-e43`: created 08:55:18Z, uid 8d4066bb-cfde-43b1-9aa9-17915db9f8cd, file sha256 dd61fd73f3b0, deadline 2026-12-27T10:55Z
  - `stacking-encoders-fcd-clean-c-radiov4-s0-td10-e42`: created 08:55:19Z, uid eeef2c30-f4fc-4e0d-8f8d-061f39b2ddf2, file sha256 c6174f2c6a23, deadline 2026-12-27T11:55Z
- **Checks before the submit (verified):** `jobs/test_render.py` all ok; `compute/code_from_git.py check` ok, NRP preflight RESULT=ok and the server dry run passed on all six files. The rendered none e42 file differs from its t_d = 1 twin only in the name, the td label and the TD value.
- **Limit (verified, counted live before the submit):** 4 training and 2 pending bridge pods, so 16 GPUs with these ten, and 10 unfinished Jobs. c-radiov4 e43 (file sha256 a641fe6c0c75) needs two GPUs to come free, and goes after the first A100 bridge Job of the 16-layer runs (the lead, 2026-12-25T09:08Z).
- **State at 08:55Z (verified):** all ten pods Pending, no node assigned. The deadline counts the time in the queue.
- **Not done, on purpose:** no count, no outcome read.
- **Next step:** first pod: two "checked out" lines, env bundle key 9182f8131559. Save each finished pod's log and pod JSON into `results/clean/<cfgk>-td10-e<k>/`, ledger rows. The lead recounts when all six are complete.

## 2026-12-25T11:43Z [agent] First pod of the clean t_d = 10 Jobs has started
- **Pod (verified, kubectl and its log):** `stacking-encoders-fcd-clean-none-s0-td10-e43-1-hxc9t` on nautilus-it-gpu06.fullerton.edu (L4), created 2026-12-25T08:55:17Z, container started 11:27:32Z (2.54 h in line). Init container exit 0, commits 3d2a1cb5ba7b7c33ea3a84526ba980be4d37d178 and 8198afd9643226b0643916b19245bfad3e01b633 checked out; checkpoint sha256 b25e63e61d62 equals the pinned value; env bundle key 9182f8131559; t_d 10, evaluation seed 43, shard 1 of 0 to 3; `MODE: fresh`. It was still setting up at 11:43Z; no outcome was read.
- **The other nine pods** are Pending. **Next step:** each pod's log and records check when it ends; c-radiov4 e43 after the A100 bridge Job of the 16-layer experiment.

## 2026-12-25T15:05Z [agent] Five shards of the clean t_d = 10 Jobs are done; logs saved, no outcome read
- **Done (verified, pod logs):** none e43 shards 1, 2, 3 and dinov3 e42 shards 0, 1: exit 0, 500 of 500 rollouts each, no records from before, records file equal to its printed sha256, t_d 10 and the right evaluation seed in every row, no double key, no row with an error. Checkpoints b25e63e61d62 and 81356eb8c77e. GPU use over the rollout phase 84 to 91%. Run time 0.94 to 0.98 h (none) and 1.53 to 1.59 h (dinov3) per shard.
- **Saved:** logs, `code` logs and pod JSONs in `results/clean/none-td10-e43/` and `results/clean/dinov3-td10-e42/`; five ledger rows.
- **Still to run:** none e43 shard 0, dinov3 e42 shards 2 and 3, all of none e42, dinov3 e43 and c-radiov4 e42; nine pods Pending. c-radiov4 e43 is not submitted: it needs two places and we count 15 of 16 GPUs.
- **Next step:** submit c-radiov4 e43 when the count leaves room for its two pods. The lead recounts when all six are complete.


## 2026-12-25T22:50Z [agent] c-radiov4 e43 at t_d = 10 submitted, the sixth Job; ten shards done; no outcome read
- **Go:** the owner's OK for the six Jobs (2026-12-25T08:54Z, passed on by the lead); this one waited for two places.
- **Test-set use, logged before any outcome is read:** clean LIBERO, 2,000 rollouts, evaluation seed 43, t_d = 10, checkpoint c-radiov4 joint mask, training seed 0 (3a6ce690e34d).
- **Submitted (verified, kubectl):** `stacking-encoders-fcd-clean-c-radiov4-s0-td10-e43`, uid dc95f61d-c25c-40c6-ba44-774e94ccb6da, created 2026-12-25T22:49:14Z, file sha256 a641fe6c0c75, deadline 183,600 s after creation (2026-12-28T01:49Z). Code check ok, preflight RESULT=ok, server dry run passed; it differs from the e42 file only in the name, the seed label and EVAL_SEED. Count after: 16 GPUs, 10 unfinished Jobs.
- **Done since 15:05Z (verified, pod logs):** dinov3 e43 shards 0 and 1, dinov3 e42 shard 2, c-radiov4 e42 shards 0 and 2: exit 0, 500 of 500 each, no records from before, records equal to the printed sha256, t_d 10 and the right evaluation seed in every row, no double key, no row with an error. GPU use over the rollout phase 88 to 91%. Run time 1.34 to 1.55 h per shard. That makes 10 of 24 shards.
- **Saved:** `results/clean/dinov3-td10-e43/`, `dinov3-td10-e42/`, `c-radiov4-td10-e42/`; ledger rows.
- **Still to run:** none e42 (all), none e43 shard 0, dinov3 e42 shard 3, dinov3 e43 shards 2 and 3, c-radiov4 e42 shards 1 and 3, c-radiov4 e43 (all).
- **Next step:** save each shard as it ends; the lead recounts when all six are complete.

## 2026-12-26T20:09Z [agent] Four of the six clean t_d = 10 Jobs are complete; only no-added-encoder shards are left; no outcome read
- **Complete (verified, kubectl):** dinov3 e42 (2026-12-26T01:49:30Z), dinov3 e43 (04:09:56Z), c-radiov4 e43 (09:48:14Z), c-radiov4 e42 (15:14:05Z), 4 of 4 shards each, no failed pod.
- **Records (verified, structure only, the nine shards ended since the last entry, and c-radiov4 e42 shard 3):** exit 0, 500 of 500, records equal to the printed sha256, t_d 10 and the right evaluation seed in every row, no double key, no row with an error, env bundle key 9182f8131559. GPU use over the rollout phase 87 to 92%. 20 of 24 shards are done.
- **Left:** none e42 shards 0 and 2 (Pending) and 3 (no pod yet), none e43 shard 0 (Pending). Both Jobs reach their deadline at 2026-12-27T02:55Z, queue time included; a shard runs about one hour. e42 will probably miss it, since it needs three more shards at two at a time; e43 makes it only if its pod starts by about 01:50Z (both speculative). On a miss: save the logs, delete the expired Job and submit it once more with `--try 1`, as the owner's OK of 2026-12-25T08:54Z covers, once per Job.
- **Saved:** logs, `code` logs and pod JSONs in `results/clean/<cfg>-td10-e<k>/`; ledger rows.
- **Next step:** the last four shards; the lead recounts when all six are complete.

## 2026-12-26T22:46Z [agent] Clean t_d = 10: none e43 is complete, five of six Jobs done; none e42 has two shards left; no outcome read
- **Complete (verified, kubectl):** none e43 at 2026-12-26T21:47:21Z, 4 of 4 shards, no failed pod. none e42 shard 0 ended at 21:30:43Z.
- **Records (verified, structure only, none e42 shard 0 and none e43 shard 0):** exit 0, 500 of 500, records equal to the printed sha256, t_d 10 and the right evaluation seed in every row, no double key, no row with an error, env bundle key 9182f8131559. GPU use over the rollout phase 90.1 and 88.5%. 22 of 24 shards are done.
- **Left:** none e42 shards 2 and 3, both Pending. The Job's deadline is 2026-12-27T02:55Z; a shard runs about one hour, so both make it only if they start by about 01:50Z (speculative). On a miss: the plan of the 20:09Z entry.
- **Saved:** logs, `code` logs and pod JSONs in `results/clean/none-td10-e42/` and `none-td10-e43/`; ledger rows.
- **Next step:** the last two shards; the lead recounts when all six are complete.

## 2026-12-27T05:20Z [agent] Clean t_d = 10: none e42 expired with two shards missing; not resubmitted yet; no outcome read
- **Expired (verified, kubectl):** 2026-12-27T02:55:16Z, `DeadlineExceeded`, uid 4e0fb9c5-2dd2-498f-b290-18862888e45d. Shards 0 and 1 are done and saved, 2 and 3 never got an L4. 22 of 24 shards of the six Jobs are done. The Job object's JSON is saved in `results/clean/none-td10-e42/`.
- **Resubmit:** the lead settled `--parallel 4` in place of 2 (same shards, seed, code and records files; deadline 42 h). The delete of the expired Job was refused by auto mode, and the owner has been asked in the experiment window. Nothing deleted, nothing submitted.
- **Also in the way:** the GitHub repository is private now, so a new pod could not fetch its code (sixteen-layer `LOG.md`, same time).
- **Next step:** the owner's yes for the delete and an answer on the code route, then the one resubmit.

## 2026-12-27T05:48Z [agent] Clean t_d = 10: none e42 deleted and resubmitted once, with four places; no outcome read
- **Go:** typed by the owner in the experiment window (2026-12-26 PST): "Delete and resubmit once each the two dead Jobs in aria-world, [...] and stacking-encoders-fcd-clean-none-s0-td10-e42 (that one with four places)."
- **Deleted (verified):** the expired Job, uid 4e0fb9c5-2dd2-498f-b290-18862888e45d; its pods were gone before the submit. Logs of shards 0 and 1 and the Job's JSON were saved before.
- **Submitted (verified, kubectl):** same name, uid 4a0a9d87-db30-4094-8ebf-4b7f62cde513, created 2026-12-27T05:46:55Z, file sha256 6bd79d735298, `--try 1`; it differs from the first file only in `parallelism`, 4 in place of 2 (and the header line that says so). Same checkpoint (b25e63e61d62), evaluation seed 42, t_d 10. Deadline 151,200 s, 2026-12-28T23:46Z. Code check ok, preflight RESULT=ok, server dry run passed.
- **Expected:** shards 0 and 1 find their 500 records and run no new episode; shards 2 and 3 run.
- **This was its only resubmit:** another expiry or failure goes to the lead.

## 2026-12-27T13:12Z [agent] none e42 at t_d 10, resubmit: shard 1 found its records and ended; shards 0, 2 and 3 Pending
- **Shard 1 (verified, pod log):** exit 0 after 0.09 h, no rollout; its log is in `results/clean/none-td10-e42/resubmit/`, outside the reading folder, so the shard is counted once.
- **Open:** shards 0, 2 and 3 wait for a GPU; the Job's deadline is 2026-12-28T23:46Z. The six t_d 10 passes stay unopened.

## 2026-12-27T23:57Z [agent] none e42 at t_d 10, resubmit: shards 0 and 1 done, shards 2 and 3 Pending
- **Shard 0 (verified, Job status and Prometheus):** index 0 is complete; the pod ran 6.5 minutes on nautilus-it-gpu06 and ended Completed at 2026-12-27T13:51:07Z. It was removed from the cluster before its log was saved; by whom is not known here. The run was too short for a rollout pass, so it found its records as shard 1 did (inferred, no log). Nothing is lost for the reading: the log of the pod that ran the 500 episodes was saved on 2026-12-26.
- **Open:** shards 2 and 3 wait for a GPU; the Job's deadline is 2026-12-28T23:46Z. The six t_d 10 passes stay unopened.

## 2026-12-28T10:14Z [agent] none e42 at t_d 10: 3 of 4 shards done, shard 3 Pending, outcome not opened
- **Shard 2 (verified, structure only):** exit 0, 500 of 500, records equal to the printed sha256, checkpoint b25e63e61d62, t_d 10 and evaluation seed 42 in every row, no error row, GPU 86.9% over the rollout phase. Saved in `results/clean/none-td10-e42/`.
- **Open:** shard 3 waits for a GPU and needs about 1.1 h; the Job's deadline is 2026-12-28T23:46Z. This was its one resubmit.

## 2026-12-28T12:12Z [agent] All six t_d 10 clean passes are complete, 24 of 24 shards; none opened
- **none e42 (verified, kubectl):** complete at 2026-12-28T12:12:30Z, before its deadline. Shard 3: exit 0, 500 of 500, records equal to the printed sha256, checkpoint b25e63e61d62, t_d 10 and evaluation seed 42 in every row, no error row, GPU 91.3% over the rollout phase.
- **Reading folders:** `results/clean/<none|dinov3|c-radiov4>-td10-e<42|43>/`, four pod logs each. The two reruns of finished none e42 shards are not in them: shard 1's log is in `none-td10-e42/resubmit/`, shard 0's was not saved.
- **Next step:** the lead recounts; no outcome is read before that.

## 2026-12-28T12:16Z [agent] Part A read with `part_a_reading.py`: the validity gate failed, so no case; both encoders still trail on clean LIBERO at t_d = 1
- **Go:** the lead recounted the six t_d 10 passes and released them (2026-12-28). One training seed per checkpoint: a lead, not a finding.
- **Run (verified):** `part_a_reading.py` (sha256 8f9e7cc3c00f), its test script all ok, `--results results/reading-2026-12-28`: one final pod log per shard, copied from `results/lp` and `results/clean` (three killed first attempts of none on LIBERO-Plus left out; shards printed by two pods had the same records sha256), clean pass 41 at t_d 10 from the stage 1 and stage 2 folders. Pins of the four checkpoints in its `PINS.json`. Output: `part-a-reading.txt` and `.json` there.
- **Clean, successes of 2,000 (passes 41 / 42 / 43), no rollout missing:** none t_d 1 1833 / 1744 / 1756 (mean 88.883), t_d 10 1851 / 1802 / 1882 (92.250); dinov3 1672 / 1585 / 1616 (81.217), 1714 / 1317 / 1605 (77.267); c-radiov4 1545 / 1585 / 1470 (76.667), 1533 / 1673 / 1697 (81.717). Equal to the lead's recount.
- **Validity gate:** 88.883 < 90.0, FAILED. No case is claimed; every zone carries "baseline changed by t_d = 1".
- **Clean baseline:** N1 -3.367, "lower at t_d = 1", "passes disagree" (-0.900 / -2.900 / -6.300).
- **Clean zones:** dinov3 G 14.983, D1 7.667, R1 +3.950, edge 7.492: "stays", by 0.175 points, "passes disagree" (d 8.050 / 7.950 / 7.000); c-radiov4 G 10.533, D1 12.217, R1 -5.050: "stays", passes agree (14.400 / 7.950 / 14.300), under the "widens" edge 12.533.
- **LIBERO-Plus zones, same run (cells read on 2026-12-14 and 2026-12-19):** N1 +0.243; dinov3 G 9.089, D1 5.424: "stays", "passes disagree"; c-radiov4 G 6.225, D1 8.923: "stays", "widens".
- **Spread:** dinov3 at t_d 10 is 85.70 / 65.85 / 80.25 on clean; pass 42 is also its lowest on LIBERO-Plus (49.970 / 34.536 / 40.718). Its clean gap G rests much on that pass: per pass 6.850 / 24.250 / 13.850.
- **Not run:** t_d 5 and 8, and the pair at t_d 1 (each waits on its own go).
- **Next step:** the README by reviewed pull request.

## 2026-12-28T12:20Z [agent] README merged (PR #288): Part A no case, Part B case B1
- **Review:** clean at 641de2eb2975, no must-fix; its six optional points taken in 9781974a6532, no number changed. Tests all ok; the reader's rerun is byte-equal to `analysis/part-a-reading-2026-12-28.txt`.
- **Not run:** t_d 5 and 8 on clean LIBERO, and the pair (t_d 1, and clean passes 42 and 43 at t_d 10). Each needs its own go.
- **Next step:** none here for this session; what follows is the lead's and the owner's.
