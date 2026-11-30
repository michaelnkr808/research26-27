# Imagined-future test: steps for the experiment session

Written 2026-11-30 by a worker on the Mac. Nothing here has been run on the cluster and no kubectl command was used. Two Jobs, one L4 each: `jobs/job-imagined-future-test-dryrun.yaml` (Job `stacking-encoders-pairings-imagined-future-test-dryrun`) first, then `jobs/job-imagined-future-test.yaml` (Job `stacking-encoders-pairings-imagined-future-test`). Both run `diagnosis/imagined_future_test.py run`, which implements the merged plan `diagnosis/2026-11-25-imagined-future-test-plan.md` (Design, statistics, reading rule, outcome cases, descriptive items including the rollout-noise draws) as written. Paths are relative to this experiment folder unless they start with `src/` (= `world-model-stacking-encoders/src/`); `$C` is the source commit. Labels: **verified** (read in the code or a committed file this session, or run on the Mac), **recalled**, **speculative**.

**Each submit needs the user's go in the experiment session's window.** State before asking, per Job: one L4 GPU; dry run about 30 to 60 min of pod time, mostly loading six checkpoints (speculative); full run about 2.5 to 4.5 h (speculative, arithmetic in the manifest header; the dry run's per-batch time replaces it); the full run keeps the GPU busy with batched inference while a checkpoint runs, so its GPU mean should be well above the dry run's (speculative; check the `[gpu]` lines about 15 min into the `test` phase); reads the caches on `stacking-encoders-proxy` and the six checkpoints (none on `stacking-encoders-proxy`, five on `stacking-encoders-runs`, read-only); writes one new dated folder under `/mnt/proxy/imagined-future-test/` and a log under `/mnt/proxy/logs/`, nothing else. Test-set use: none (training clips only, plan "Test-set use").

## Steps

1. **The user's go**, after the statement above (dry run first; the full run is a second go or the same go with the dry run named as its gate, the user's choice).
2. **Source commit** `$C`: a clean, pulled `main` that contains this branch (the script is merged before either Job runs, plan Hand-off): `git rev-parse HEAD`. Rerun the Mac tests there, from the repository root: `/opt/homebrew/bin/python3.11 -I -m pytest world-model-stacking-encoders/experiments/2026-11-15-pretrained-start-pairings/diagnosis/test_imagined_future_test.py` (19 tests).
3. **ConfigMap** `stacking-encoders-pairings-imagined-src`, 9 keys: `imagined_future_test.py` (from `diagnosis/`) and, from `src/`, rollout.py's top-level import chain (`rollout.py lp_eval.py proxy_wam.py t5_cache.py diagnostics.py`) plus the env-bundle scripts (`setup_env.sh setup_sim.sh env_bundle.sh`, unchanged, so the bundle key stays `9182f8131559`). No encoder or VAE code is needed: the features come from the caches. From `jobs/`:
   ```
   S=../../../src
   K="rollout.py lp_eval.py proxy_wam.py t5_cache.py diagnostics.py setup_env.sh setup_sim.sh env_bundle.sh"
   kubectl create configmap stacking-encoders-pairings-imagined-src -n aria-world --from-file=imagined_future_test.py=../diagnosis/imagined_future_test.py $(for f in $K; do printf -- '--from-file=%s=%s/%s ' $f $S $f; done) --dry-run=server
   ```
   then the same without `--dry-run=server`. Read each key back and compare with `$C`:
   ```
   P=world-model-stacking-encoders
   for f in imagined_future_test.py $K; do
     g=$P/src/$f; [ $f = imagined_future_test.py ] && g=$P/experiments/2026-11-15-pretrained-start-pairings/diagnosis/$f
     a=$(kubectl get configmap stacking-encoders-pairings-imagined-src -n aria-world -o jsonpath="{.data.${f//./\\.}}" | shasum -a 256 | cut -c1-64)
     b=$(git show $C:$g | shasum -a 256 | cut -c1-64)
     [ "$a" = "$b" ] && echo "ok $f" || echo "DIFF $f"
   done
   ```
   Any `DIFF`: stop.
4. **Render** both manifests (from this experiment folder). The script's hash comes from `diagnosis/`, the others from `src/` (render.sh only knows `src/`, so this is by hand, as the first-frame check's step 4):
   ```
   P=world-model-stacking-encoders
   K="imagined_future_test.py rollout.py lp_eval.py proxy_wam.py t5_cache.py diagnostics.py setup_env.sh setup_sim.sh env_bundle.sh"
   for J in job-imagined-future-test-dryrun job-imagined-future-test; do
     Y=jobs/rendered/$J.yaml
     sed "s/{name: SRC_GIT_COMMIT, value: FILL_AT_SUBMIT}/{name: SRC_GIT_COMMIT, value: $C}/" jobs/$J.yaml > $Y
     for f in $K; do
       g=$P/src/$f; [ $f = imagined_future_test.py ] && g=$P/experiments/2026-11-15-pretrained-start-pairings/diagnosis/$f
       h=$(git show $C:$g | shasum -a 256 | cut -c1-64)
       sed "s/FILL_SHA_$f /$h /" $Y > $Y.tmp && mv $Y.tmp $Y
     done
     grep -c "value: $C}" $Y           # must print 1
     grep -c FILL_ $Y                  # must print 0
     grep -cE '^ +[0-9a-f]{64}  ' $Y   # must print 9
   done
   ```
   Commit the rendered files as submitted.
5. **Dry run.** Check our running GPU count first (at most 8, `STANDARDS.md`). `kubectl create --dry-run=server -f jobs/rendered/job-imagined-future-test-dryrun.yaml`, then `kubectl create -f ...`. Note the creation time (queue wait and run time go into `compute/nautilus-job-times.csv`, from kubectl or Prometheus). One check about 20 min after it starts running, no loop. Save the log from the pod at once:
   ```
   mkdir -p results/imagined-future-test
   P=$(kubectl get pods -n aria-world -l job-name=stacking-encoders-pairings-imagined-future-test-dryrun -o name | head -1)
   kubectl logs $P -n aria-world > results/imagined-future-test/dryrun-${P#pod/}.log
   kubectl get job stacking-encoders-pairings-imagined-future-test-dryrun -n aria-world -o yaml > results/imagined-future-test/dryrun-job-status.yaml
   ```
   **What to read** in the `=== DONE CHECKS` block (the plan's Hand-off done checks) and in `result.json` (between `=== FILE result.json` and `=== END result.json`; it must hold no statistic, only `statistics_keys`):
   - arm I against `proxy_wam.infer_actions` on the same inputs, noise and autocast: largest absolute difference **0** for all six checkpoints (`pipeline_checks.arm_I_vs_infer_actions`; any other value already stopped the run with exit 3);
   - the ten `tv` levels, each with its sigma and the share of training draws at or below it (`pipeline_checks.schedule.<config>.tv_levels`; the same for all six: `schedule_same_for_all_checkpoints`). The plan says how the levels are spaced is not readable in this repo; report them as printed;
   - `add_noise` at the schedule's smallest level against the cached future: whether the schedule has a fully clean level (`has_clean_level`; with a 10-step schedule starting at the top it is expected not to, speculative), the smallest level and the largest absolute difference there, beside the difference at t = 0 (expected 0 for a flow-matching `add_noise`, speculative);
   - one clip's inputs (clip 0: observation latents per source, proprio, action chunk and its padding mask) against the cache files read directly, per checkpoint (`pipeline_checks.inputs`; anything above 1e-4 already stopped the run);
   - `data_stats` all true (the Data object's action, state and feature statistics equal each checkpoint's config), `configs` (each checkpoint's config, seed 0, sources, suites, recorded feats and t5 paths, git commit), `n_tasks` 40, `n_clips_full_draw` (600 if every task has 5 episodes), `tasks_with_fewer_than_5_episodes` (none expected), `clip_list_equal_across_checkpoints` true;
   - `timing.configs`: per checkpoint the load time, the batch time, the GPU peak and the host memory: `host_memory_after_load` and `host_memory_at_end` (the checkpoint's child process: VmRSS, its peak VmHWM, RssAnon, RssFile, and the pod cgroup's memory.current and memory.peak, in GB) and `host_memory_after_checkpoint_parent` (the parent once that child has exited; memory.current there should be back near the parent's own size, which is what the child-process fix is for); the trap's `[cgroup] memory.peak` and `anon`. Memory is requests 16Gi / limits 19Gi: dry run try 1 was OOMKilled at the first-frame check's 14Gi, because one checkpoint holds about 7 GB of host memory during its load and try 1 kept it after the checkpoint ended (LOG 2026-11-30); each checkpoint now runs in its own child process, so it is returned. If the peak comes near 19Gi, re-render with more memory before the full run and say so in the LOG. The `[gpu-summary]` lines.
   **Anything off: stop and ask the user; do not run the full Job.**
6. **Full-run time from the dry run.** About 6 x (`load_s` + 75 x `batch_s_median`) from `timing.configs` (the dry run's one batch also ran the two `infer_actions` checks, and `batch_s_median` includes the wait for that batch's own file reads, which the full run does one batch ahead, so it overstates a batch), plus the sha/restore phase from the PHASE lines. The dry run reads only about three episodes per checkpoint, so it does not measure the full run's reads (about 175 to 280 GB over the six checkpoints, speculative, manifest header): if the full run's batches turn out read-bound, it is slower than this formula says, mostly for the two pairs. If that is above the full manifest's `CHECK_CAP_S` (21,600 s), re-render a larger cap and pod deadline (timing only, no number of the test is involved) and say so in the LOG.
7. **Full run.** Same as step 5 with `jobs/rendered/job-imagined-future-test.yaml` (Job `stacking-encoders-pairings-imagined-future-test`). Check the `[gpu]` lines once about 15 min into the `test` phase. Each checkpoint's per-clip metrics are also written to `metrics-<cfgk>.json` in the output folder as soon as that checkpoint ends (full run only), and the trap prints them into the log when there is no `result.json` (a late failure), so a lost pod keeps the checkpoints already done. Save the log, then cut the result out of it and check its hash (the trap prints the file, then one newline, then the END line):
   ```
   L=results/imagined-future-test/full-<pod>.log
   awk '/^=== END result.json/{p=0} p{print} /^=== FILE result.json/{p=1}' $L | perl -pe 'chomp if eof' > results/imagined-future-test/result.json
   shasum -a 256 results/imagined-future-test/result.json   # must equal the sha256 on the "=== FILE result.json" line
   ```
8. **Spearman on the Mac** (descriptive; the committed clean records are in the repo, not on the volume): `/opt/homebrew/bin/python3.11 -I world-model-stacking-encoders/experiments/2026-11-15-pretrained-start-pairings/diagnosis/imagined_future_test.py correlate --result <experiment>/results/imagined-future-test/result.json --out <experiment>/results/imagined-future-test/spearman.json`. It reads the `none` records under `../2026-11-15-pretrained-start-baseline/results/clean-eval/records/` and each single encoder's under `results/clean/<e>-s0/records/` (verified present in git), matches tasks by (suite, instruction), and writes the result's sha256 into its output.
9. **Read it against the plan's reading rule** (fixed before the run; nothing here changes it). In `result.json` `statistics`:
   - `reading.<encoder>` for the three single encoders: `Q` with `Q_interval` (2.5th to 97.5th percentile of 1,000 task-level draws), `Q_A`, `Q_B`, `zone` (Q <= 1.2 about the same, >= 1.5 clearly worse, else unclear), `better_than_none` (Q <= 1 / 1.2), `firm` and `not_firm_because`, `treated_as` (a not-firm zone is treated as unclear), `G` (only where the zone is clearly worse), `step2` (only where firmly clearly worse: >= 2/3 goes away, <= 1/3 stays, else attribution unclear), `Q_N` and `labels` ("also present with no future information" when Q_N >= 1.5 in step 2).
   - `outcome`: exactly one of the plan's cases 1 to 4, checked in that order, with the plan's next step in words. The next step itself is the lead's and the user's, not this script's.
   - `pairs_descriptive`: Q, Q_A, Q_B, Q_N, G and the Q interval of the two pairs; no zone, no reading, no case.
   - Descriptive, no bar and no decision (`descriptive`): `E_table` (every arm, noise seed A, B and both, first 10 and all 32 steps, 6 and 7 dimensions, gripper sign agreement), `none_I_B_over_A`, `recovery_share`, `imagination_error` (per checkpoint and source group, with the VAE ratio to none), `per_task` (with `spearman.json` from step 8), `by_window`, `rollout_noise` (E(c, I) under request_noise 41 / 42 / 43, largest over smallest, per task, beside the same ratio between noise seeds A and B). Also `n_dropped`, `n_clips_padded_future`, the clip list and the per-clip errors.
   - The printed `=== SUMMARY` block in the log repeats the reading in short form.
   The result goes in the stage 2 `LOG.md` and a short README in this folder, with every number, `$C`, the image, the pins in `result.json` `pins` (six checkpoint paths with sha256, meta files and `t5/_meta.json` with sha256, batch size, card model), and the Jobs' times (plan Hand-off); nothing goes into README key findings without the user's sign-off.
10. **Delete** both Jobs after their logs are saved (`kubectl delete job <name> -n aria-world`, graceful, never `--force`) and the ConfigMap (`kubectl delete configmap stacking-encoders-pairings-imagined-src -n aria-world`). The output folders on the PVC stay.

## Exit codes (`=== exit <rc>`; podFailurePolicy fails the Job at once on 2, 3, 10, 13, 15, 19; backoffLimit 1)

| rc | Meaning | What to do |
|---|---|---|
| 0 | done | steps 5 to 9 |
| 3 | a pipeline check failed (`CHECK FAILED` line): a checkpoint config that is not the expected seed 0 run of its config, Data statistics that differ from the config, a clip list or padding mask that differs between checkpoints, not 40 tasks, a batch size that does not divide the clips, arm I differing from `infer_actions`, an input differing from its cache file by more than 1e-4, not an L4, an existing output folder | read the line; stop and ask the user; change nothing on the PVC |
| 2 | the script failed (traceback, or bad arguments), or a checkpoint's child process was killed (the log says "ended with exit code -9": most likely host OOM; no retry) | read the traceback, fix by PR, ask before resubmitting |
| 10 | not rendered, or MODE wrong | re-render (step 4) |
| 13 | a model.pt sha256 differs from the pin | stop and ask the user |
| 15 | a model.pt is missing | stop and ask |
| 19 | a `/src` key differs from the rendered hash | re-read the ConfigMap (step 3), re-render (step 4) |
| 16 | the sha step (2,700 s) or the test (`CHECK_CAP_S`) timed out; retried once in a new pod (a new dated folder, nothing overwritten) | read the PHASE and `[ift ...]` lines; ask the user before raising a cap |
| 1 | Python died outside main, the env restore failed, or `nvidia-smi` failed (a faulty node); retried once | read the log |
| DeadlineExceeded | pod over its deadline, or Job over 22 h from creation (queue included) | ask the user |

## Plan item to implementation

All functions are in `diagnosis/imagined_future_test.py`; the tests are in `diagnosis/test_imagined_future_test.py` (Mac, a small deterministic stand-in model with FastWAMJoint's inference interface, synthetic data; Fast-WAM's modules replaced by empty stand-ins for the import only).

| Plan item | What it says (short) | Implemented by | Tested on the Mac by |
|---|---|---|---|
| Checkpoints | seed 0 of the six configs, each with its own config; reading rule on the three single encoders, pairs descriptive | `CONFIGS`, `SINGLE`, `PAIRS`; `run` (torch.load mmap, `check_config`, `PW.build_model(cfg["in_dim"], **cfg["model_kw"])` + `load_state_dict` + `eval` as `rollout.Policy.load`); manifests (paths, sha256, exit 13) | `test_run_end_to_end_on_fake_checkpoints` |
| Clips | tasks by (suite, instruction); one `default_rng(0)`; `permutation(n)[:5]` sorted by id; windows 0, n // 3, 2n // 3; clip index order; same clips for every checkpoint | `draw_clips`, `clip_identity`; `run` (40 tasks, identical list per checkpoint, exit 3) | `test_clip_draw_order_rng_and_windows`, `test_data_path_input_check_and_run_batch` |
| Inputs | `proxy_wam.Data` with the checkpoint's suites and sources, `to_device`, `context_dev` as `train()`; stats equal the config; observation = `latents[:, :, 0:1]` | `run` (`Data.load_file` + `Data.assemble`, the training Loader's path), `check_data_stats`, `run_batch` | `test_data_path_input_check_and_run_batch` |
| Precision and batching | bf16 autocast as `Policy.act`, eager, one batch size, clip-index order, one card model | `autocast_ctx`, `run_batch`; `run` (batch size divides the clips, L4 check) | `test_run_end_to_end_on_fake_checkpoints` (CPU: autocast off) |
| Starting noise | generator k seeded by `SeedSequence([s, i, k]).generate_state(1)[0]`; k = 0 VAE then action; k = 1, 2, 3 dinov3, c-radiov4, siglip2; A = 0, B = 1 | `gen_seed`, `clip_noise`, `batch_noise`, `ENC_GEN`, `NOISE_SEEDS` | `test_noise_generators_per_seed_sequence` |
| Arm I | unmodified `infer_actions` | `denoise(arm="I")`, op for op; `run_batch(check_arm_i=True)` compares with `PW.infer_actions` | `test_arm_I_equals_infer_actions_bit_for_bit`, `test_data_path_input_check_and_run_batch` |
| Arm M | before every step latent steps 1-2 := `train_video_scheduler.add_noise(x, z, tv[k])`, same z; timestep tv[k]; padding written as it is | `denoise(arm="M")` | `test_arms_M_and_N_write_only_latent_steps_1_and_2` |
| Arm N | latent steps 1-2 := z before every step; timestep tv[0] | `denoise(arm="N")` | same test |
| All arms | action schedule unchanged; both scheduler steps every step; step 0 reset | `denoise` | same test (scheduler step counts, timesteps, step 0) |
| Action error | dims 0-5, valid steps among the first 10; a clip with none dropped everywhere; E over clips and both seeds | `masked_sq_error`, `clip_metrics`, `clip_err`, `statistics` (`keep`) | `test_action_error_masks_dims_and_padded_steps`, `test_Q_G_QN_and_bootstrap` |
| Q, Q_A, Q_B, Q_N, G | as written; G only for a step-1 "clearly worse" encoder | `statistics` (`block`), `gap_share` | `test_Q_G_QN_and_bootstrap`, `test_gap_share_and_spread` |
| Bootstrap | 1,000 draws, seed 0, 40 tasks with replacement, all clips of a drawn task, a task twice counts twice, same draw for numerator and denominator | `boot_counts`, `Boot`, `interval` | `test_Q_G_QN_and_bootstrap` |
| Reading rule step 1 | zones, better-than-none label, firmness | `zone`, `read_encoder` | `test_zones_edges_and_better_label`, `test_firmness_rules` |
| Reading rule step 2 | G zones, Q_N label | `g_zone`, `read_encoder` | same tests |
| Outcome cases | exactly one, checked in order 1 to 4 | `outcome_case`, `OUTCOME_TEXT` | `test_outcome_cases_in_order` |
| Also reported: E table | every arm, seed, 10 and 32 steps, 6 and 7 dims, gripper sign share | `statistics` (`E_table`), `gripper_agreement`, `exec_gripper_sign` | `test_gripper_sign_agreement_as_rollout_binarizes` |
| Also reported: B over A | E(none, I) seed B / seed A | `statistics` (`none_I_B_over_A`) | `test_Q_G_QN_and_bootstrap` |
| Also reported: recovery share | (E(N) - E(I)) / (E(N) - E(M)), not where the denominator is not positive | `statistics` (`recovery_share`) | `test_Q_G_QN_and_bootstrap` |
| Also reported: imagination error | after arm I, per checkpoint and source group, over valid future steps, beside the true mean square; VAE ratio to none | `imagination_sums`, `statistics` (`imagination_error`) | `test_imagination_sums_masks_padded_future_steps` |
| Also reported: per task, Spearman | Q(e) by task; Spearman with the clean success drop | `statistics` (`per_task`); `correlate`, `task_success`, `spearman`, `rankdata` (Mac, step 8) | `test_Q_G_QN_and_bootstrap`, `test_correlate_on_fake_records` |
| Also reported: by window | Q(e) at windows 0, one third, two thirds | `statistics` (`by_window`) | `test_Q_G_QN_and_bootstrap` |
| Also reported: rollout noise | arm I under `rollout.request_noise(s, channels)`, s = 41, 42, 43, the same tensor for every clip; largest over smallest, per task; beside it A vs B | `rollout_batch_noise`, `run_batch` (`I_R41` ...), `statistics` (`rollout_noise`), `spread` | `test_rollout_noise_is_request_noise_for_every_clip`, `test_Q_G_QN_and_bootstrap` |
| Padded future count, dropped clips | counted in the report | `run` (`pad10`, `padf`), `statistics` | `test_run_end_to_end_on_fake_checkpoints` |
| Hand-off: arm I check | largest absolute difference, expected 0 | `run_batch` + `run` (exit 3 if not 0), `print_done_checks` | `test_data_path_input_check_and_run_batch`, `test_run_end_to_end_on_fake_checkpoints` |
| Hand-off: add_noise check | clean level if any, else the smallest level with the difference | `schedule_check`, `print_done_checks` | `test_data_path_input_check_and_run_batch` |
| Hand-off: tv levels | each with its share of training draws at or below | `schedule_check`, `print_done_checks` | same test |
| Hand-off: inputs vs cache | one clip's observation latents, proprio, action chunk against the cache files | `input_check` | `test_data_path_input_check_and_run_batch` |
| Reads (review, not in the plan) | the next batch's episode files read by a thread pool while the GPU runs; batches and order unchanged | `prefetched_host_batches` (reference: `serial_host_batches`), `--read-threads` / `READ_THREADS` 8 | `test_prefetched_batches_equal_serial_batches` |
| Partial results (review, not in the plan) | each checkpoint's per-clip metrics saved as it ends | `save_checkpoint_metrics`, `checkpoint_metrics_path`; the trap prints them when `result.json` is missing | `test_run_end_to_end_on_fake_checkpoints` |
| Memory (fix after dry run try 1, not in the plan) | each checkpoint's whole work in its own spawned child process, one at a time, so its host and GPU memory are returned when it exits; host memory after each load and at each end in `timing.configs.<c>` | `checkpoint_work`, `checkpoint_in_child`, `host_memory`; `--in-process` (Mac test only) | `test_child_process_path_equals_in_process_path` |
| Hand-off: dry run on 8 clips | sizes the Job | `run --dry-run`; `job-imagined-future-test-dryrun.yaml` | `test_run_end_to_end_on_fake_checkpoints` |
| Hand-off: pins | commit, image, six checkpoints with sha256, cache and T5 meta files with sha256, batch size, card | manifests (env, header, sha256 checked in the pod); `run` (`pins`) | `test_run_end_to_end_on_fake_checkpoints` |
| Predictions, Limits, Test-set use, Compute, Sign-off | no computation | not code | n/a |

## Readings taken where the plan leaves a choice (marked PLAN READING in the code; please confirm or tell me to change)

1. **The dry run's 8 clips are clip indices 0 to 7 of the full draw**, so their noise is the full run's. They come from the first task in (suite, instruction) order (a `libero_10` task, since "libero_10" sorts first), about three episodes. Another reading (8 clips spread over tasks) would test more tasks but use clip indices the full run gives other noise.
2. **The dry run withholds every statistic** (result.json holds pins, done checks and timings only), as the first-frame check's dry run did, so no number of the test exists before the full run (plan Hand-off: "before any number is read").
3. **A task is (suite, instruction)**, and the run stops (exit 3) unless there are exactly 40, the plan's count.
4. **Done check 1 runs on every batch of the dry run and on the first batch of each checkpoint in the full run**, both noise seeds; any nonzero difference stops the run (exit 3), since arm I would then not be what a rollout does. The full run checks only the first batch to save time.
5. **The inputs check** compares clip 0 for each checkpoint and stops above an absolute difference of 1e-4 (a wiring error); smaller differences are printed. The plan names no tolerance.
6. **The training-draw share** of a level uses sigma = timestep / `num_train_timesteps` of the training video scheduler and its own shift: sigma / (shift - (shift - 1) sigma), which is the plan's s / (5 - 4s) at shift 5. The script assumes inference and training timesteps are in the same units (both schedulers are Fast-WAM's; not readable in this repo) and prints the raw timesteps so the session can see it.
7. **add_noise check**: `has_clean_level` says whether any `tv` level is 0; the smallest level and its difference are always printed, and the difference at t = 0 beside them.
8. **One fixed batch size, default 8**, which must divide both the dry run's 8 clips and the full run's clip count (exit 3 otherwise), so no batch is smaller than the others.
9. **Firmness**: "the bootstrap interval of Q includes 1.0" is lo <= 1.0 <= hi.
10. **G** is computed for an encoder whose step-1 zone is "clearly worse", firm or not (reported), and read in step 2 only when firm. Its interval uses every finite bootstrap draw, also draws whose own denominator is not positive; those are counted (`G_draws_nonpositive_denominator`). The rule uses only the point estimate.
11. **The Q_N label** is attached only where step 2 applies (the plan lists it under step 2); Q_N is reported for every encoder and pair.
12. **E(c, arm)** is the mean over kept clips of the per-clip mean of the two noise seeds (the same as the mean over all clip x seed pairs, since both seeds have the same clips). The bootstrap resamples the tasks that have at least one kept clip, in clip-draw task order.
13. **Gripper sign**: the executed sign as `rollout.to_exec` computes it (denormalize with the training statistics, g -> 2g - 1, flip, sign), for output and demonstration, as the share of valid steps where they agree, on the first 10 and on all 32 steps.
14. **Imagination error**: pooled over all valid (clip, future latent step, channel, cell) values of the kept clips and both noise seeds, after arm I's last step; the mean square of the true values over the same positions; for the VAE group also each checkpoint's error over none's.
15. **Rollout noise**: "the same ratio between noise seeds A and B" is the larger of E(c, I) under A and under B over the smaller, overall and per task.
16. **The pairs** get Q, Q_A, Q_B, Q_N, G (where its denominator is positive) and the Q interval, descriptively.
17. **Spearman** is computed on the Mac by a separate `correlate` command (the committed clean records are not on the cluster volume), for the three single encoders, tasks matched by (suite, instruction); its output is a second JSON with the result's sha256.
18. **Paths**: Data reads `--feats` and `--t5` from the command line (the training Jobs' `/mnt/proxy/feats` and `/mnt/proxy/feats/t5`); the paths each checkpoint's config recorded are kept in `pipeline_checks.configs` for comparison, not enforced.
19. **Model loading**: `torch.load(mmap=True)`, then `rollout.Policy.load`'s build (`PW.build_model`, `load_state_dict`, `.to(device)`, `.eval()`), without its Featurizer (no encoder or VAE is loaded). The card check requires the device name to be exactly "NVIDIA L4" (an L40 or L40S is refused).
20. **Per-checkpoint metrics files are written in the full run only**, since the dry run writes no number of the test; the Mac end-to-end test covers the writing path.

## What could not be confirmed on the Mac

- **Every Hand-off done check on the real model and data**: arm I's equality with `infer_actions` under bf16 autocast on the L4, the real schedulers' `tv` levels and `add_noise`, the inputs check against the real caches, the timings and memory. The Mac tests run the same code on a small stand-in model on the CPU (autocast off) and a synthetic cache in `extract_fastwam.py`'s layout; the real checks happen in the dry run (step 5). GPU kernels are expected to give the same result for the same inputs twice in one process (speculative); if not, done check 1 stops the run and the session asks the user.
- **Fast-WAM's scheduler interface** (`build_inference_schedule`, `step`, `add_noise(x, noise, t)` with t of shape (B,), `shift`, `num_train_timesteps`) is the one `proxy_wam.py` and `pretrained_train.py` already call (verified in those files); Fast-WAM itself is not on the Mac.
- **Host memory**: first sized as the first-frame check (12Gi / 14Gi); dry run try 1 was OOMKilled at 14Gi on the second checkpoint's load (verified, LOG 2026-11-30: about 7 GB of host memory held during one checkpoint's load and kept after it ended). Now 16Gi / 19Gi (the limit within 1.2x the request, `_standards/08`), with each checkpoint in its own spawned child process (`checkpoint_in_child`) so its memory is returned when it exits. That the memory is returned in the pod is not testable on the Mac (no /proc, no cgroup); the dry run's `timing.configs.<c>.host_memory_*` and the trap's peak show it. The Mac test checks that the child-process path and the in-process path (`--in-process`, the same `checkpoint_work`) give the same `result.json` apart from timing, and that a child's CheckFailed is exit 3 and any other child failure, or a killed child, exit 2.
- **The none checkpoint's sha256** (`b25e63e6...`) and the two pairs' are from the committed smoke logs' `=== MODEL` lines (verified in those files); the single encoders' from `job-first-frame-check.yaml`.
