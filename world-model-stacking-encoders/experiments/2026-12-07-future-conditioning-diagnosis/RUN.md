# Future-conditioning diagnosis: Job steps

Written 2026-12-07 by a vis-experiment worker (PLAN "Hand-off"). Nothing here has been rendered for submission or submitted. **Every Job needs the user's go typed in the vis-experiment window, one go per Job** (PLAN "Compute"), and none is submitted before the STANDARDS override row of PR #190 is merged (PLAN "Seeds"). The 16-GPU gate and the 20-Job stop-and-ask count this experiment's Jobs with the first-frame pair's.

## Pinned (for the planning lead to confirm)

- **Base** (the code before the switch): `5468297f7ea74e7b93b8a8e071c8c9b6481d60ac`. Done check (i) compares against `src/proxy_wam.py` at this commit.
- **Source commit** `$C`: the merge commit of this PR (it holds the switch in `src/proxy_wam.py`, `src/rollout.py`, `src/lp_eval.py`, and this folder's `future_quality.py` and `gpu_checks.py`). It was filled at render with `--commit $C`; since 2026-12-23 the clean render pins `3d2a1cb` itself and the other kinds refuse `--commit` (next items).
- **Image** `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime`, env bundle `9182f8131559` (the stage 2 evaluation image and bundle, unchanged; the templates check the bundle key).
- **Card** NVIDIA L4 for every Job (stage 2 PLAN line 115); `future_quality.py` refuses another card.
- **Checkpoints, joint mask (Part A and Part B)**, sha256 from the stage 2 imagined-future Job header (verified there from the pods' `=== MODEL` lines):
  - none `/mnt/proxy/runs/baseline-none-s0` `b25e63e61d6297d523eb75f9e334f179e5faac58c06aaa81da92d4ca3fcdc732`
  - dinov3 `/mnt/runs/runs/pairings-dinov3-s0` `81356eb8c77e99cd5fb8bfe6264e3df57c849a5b28f0627a58e66d988d4d59fa`
  - c-radiov4 `/mnt/runs/runs/pairings-c-radiov4-s0` `3a6ce690e34d1123fb9ff32d9b4519ed3cc52450ac5fc181c61ca24f9ed8adab`
  - dinov3+c-radiov4 `/mnt/runs/runs/pairings-dinov3-c-radiov4-s0` `e88083e7cd4794c06840e17228ce9815f37e37d05ac7ad450f231d5ea718a70a`
- **Checkpoints, first-frame mask (Part B only)**, sha256 from the mask experiment's rendered Jobs (`EXPECT_MODEL_SHA`, from its training pods' `=== MODEL` lines):
  - none `/mnt/runs/runs/afm-none-s0` `921a640297d3661c5577492f91d7f4b0d7bcf9fd6e326819932a7686bcb3824a`
  - dinov3 `/mnt/runs/runs/afm-dinov3-s0` `dc682eb3b36fdb0c6e73da05c6a3975d06af7006c7ed067596ac7af60c3f0474`
  - c-radiov4 `/mnt/runs/runs/afm-c-radiov4-s0` `04fb86cc0ba0fd6e7cc42ac44333f8a40a92f582190f874063c2c914f3a91357`
  - dinov3+c-radiov4 `/mnt/runs/runs/afm-dinov3-c-radiov4-s0` `73fd18cea8f0756a76ff3cd2062f7e3970b9f1385393f9b319f74ac3958aff54`
- **Records** `/mnt/proxy/rollouts/fcd/<cfgk>-s0/td<T>/`: `lp-td<T>-shard<i>of16-try<N>.jsonl` and `clean-td<T>-e<k>-shard<i>of4-try<N>.jsonl`, each with `<file>.run-config.json`. Smoke: `/mnt/proxy/rollouts/fcd/<cfgk>-s0/smoke/`. `rollout.py` refuses `--t-d` into `rollouts/pairings/` or `rollouts/afm/`, a file name without `td<T>`, and a file holding another t_d.
- **Part B output** `/mnt/proxy/future-quality/fcd-partb-<mode>-try<N>-<date>/result.json`.
- **Batch size** Part B 8 (as the imagined-future test); rollouts 4 envs (the stage 2 and mask default).
- **Jobs** (`jobs/render.py`; label `experiment=stacking-fcd`): `stacking-encoders-fcd-smoke-<cfgk>-s0-td1`, `stacking-encoders-fcd-partb-<mode>`, `stacking-encoders-fcd-lp-<cfgk>-s0-td1`, `stacking-encoders-fcd-clean-<cfgk>-s0-td<T>-e<k>`.
- **Code of the clean Jobs, from 2026-12-23** (NRP policy: Kubernetes objects are not storage): the init container checks the 11 evaluation files out of the public repository at `3d2a1cb5ba7b7c33ea3a84526ba980be4d37d178` (`render.py` `CLEAN_COMMIT`, the commit every finished clean shard ran) and the pod script `jobs/clean_pod.sh` at the script commit `$S`; the main container compares one sha256 over the 12 files with the rendered `CODE_SHA256` (exit 19, FailJob) before it runs the script. `jobs/clean_pod.sh` is derived (`render.py script`); change `render.py`, never the script. Nothing is staged and nothing is left on the cluster.
- **ConfigMaps (history; NRP forbids them for code, none may be created again).** `render.py` refuses `--commit` for `lp`, `smoke` and `partb`; one of these that is still to run first gets its code from git as `clean` does. They were: `stacking-encoders-fcd-eval-src` (the 11 evaluation keys), `stacking-encoders-fcd-smoke-src` (the 11, `gpu_checks.py`, and `proxy_wam_base.py` = `git show 5468297:world-model-stacking-encoders/src/proxy_wam.py`), `stacking-encoders-fcd-partb-src` (the imagined-future test's 9 keys, with `diagnosis/imagined_future_test.py` from `$C`, plus `future_quality.py`). Each key's sha256 is rendered into its manifest; the pod exits 19 on a difference.

## Mac checks (before any render for submission)

1. `/opt/homebrew/bin/python3.11 test_t_d_switch.py` (done checks (i) to (iv) on a tiny real FastWAMJoint; needs Fast-WAM 7faa711 installed, as `src/test_action_mask.py`), `test_t_d_records.py` ((v)), `test_future_quality.py` (Part B arithmetic, reading rule and the run path on fake checkpoints), `analysis/test_part_a_reading.py`; and the existing `src/test_action_mask.py`, `src/test_rollout.py`, `src/test_lp_eval.py`, `../2026-11-15-pretrained-start-pairings/diagnosis/test_imagined_future_test.py`. If (iii) prints a nonzero largest difference: stop, ask the planning lead (PLAN Hand-off (iii)).
2. `python3.11 jobs/render.py derive` (every derivation's exact replacements still match the templates).
3. Done check (vi), source part: the stage 2 evaluations' source commit (`SRC_GIT_COMMIT` in their pod logs) and `$C`, and `git diff <stage2> $C -- world-model-stacking-encoders/src/proxy_wam.py world-model-stacking-encoders/src/rollout.py`, pasted into `LOG.md`: the inference path differs only by the switch.

## Smoke (one Job, the user's go)

4. (As it was run; a new one needs the change above first.) ConfigMap `stacking-encoders-fcd-smoke-src` from `$C` (server dry run first; every key read back against `git show`). `python3.11 jobs/render.py smoke dinov3 --commit $C` (an encoder checkpoint: the slower path). Log the submit.
5. Read the pod log: every `(i)` line 0 (eager and CUDA graph, t_d None and 10, against the BASE loop); the `(i) held path graph vs eager` line (GraphedInfer(t_d) against eager infer_actions(t_d) for t_d 1, 5 and 8, beside the t_d None and t_d 10 figures of the same checkpoint and inputs in the same run; no pass bar fixed in advance, as `src/profile_policy.py` reports graph vs eager; non-finite fails; all the numbers go to the planning lead with the smoke report, and a held-path difference more than about ten times the t_d 10 one is a stop-and-ask to the lead before any evaluation Job: the lead's rule of 2026-12-08, the "ten times" its own choice with no source, gating a question and not a result); every `(iii)` line 0 with the control above 0, `GPU CHECKS OK`; the `(vi)` timing line; the `RUN CONFIG` line with `"t_d": 1`; 40 timing-only records each with `"t_d": 1`; `[gpu-summary]` for the rollout phase at or above 40% (otherwise raise `--envs` and say so before the evaluation Jobs, stage 1 rule). Ledger row, logs to `results/smoke/`, Job deleted.

## Part B (one Job, the user's go; priority with item 1)

6. (As it was run; a new one needs the change above first.) ConfigMap `stacking-encoders-fcd-partb-src` from `$C`. Dry run first: `render.py partb --mode dryrun --commit $C`; read the done-check lines (stored mask per checkpoint as its row says, arm I vs `infer_actions` 0, clip list identical, no statistic). Then `render.py partb --commit $C`.
   - Before the full Part B Job is asked for, read the dry run's `[gpu-summary]` lines (NRP's 40% GPU-use rule). Speculative: the eight checkpoint loads (stage 2's imagined-future full run spent 424 to 691 s per checkpoint load, its LOG line 1157) may dominate a short run, so a low dry-run average may not predict the full run; say which phase is low when asking for the full Job.
7. Exit 4, or any `(viii)` relative difference above 1% in the `=== DONE CHECK (viii)` lines: stop-and-ask, read nothing further. Otherwise `result.json` (cut from the log, sha256 against its `=== FILE` line) to `results/partb/`; the `=== SUMMARY` case line is the PLAN's Part B case.

## Part A evaluations (one Job per line, one go each, in the PLAN's order)

8. (As it was run, LIBERO-Plus only; a new one needs the change above first.) ConfigMap `stacking-encoders-fcd-eval-src` from `$C`.
9. (As it was run; see step 8.) LIBERO-Plus t_d 1: `render.py lp <cfg> --t-d 1 --parallel P --commit $C` for none, dinov3, c-radiov4 (wave 2: dinov3+c-radiov4).
10. Clean: `render.py clean <cfg> <seed> --t-d T --parallel P --script-commit $S` for T = 1 (seeds 41, 42, 43) and T = 10 (seeds 42, 43); then T = 5 and 8 (seeds 41, 42, 43). `render.py` refuses any other (t_d, seed) cell. `$S` is a commit on origin/main that holds the derived `clean_pod.sh` (`git log -1 --format=%H origin/main -- jobs/clean_pod.sh`). Before the submit: `python3.11 ../../compute/code_from_git.py check <file>` says ok (it refuses every older Job file), NRP's `nrp_preflight.py <file>` ends in `RESULT=ok`, and the server dry run passes. First minutes: `kubectl logs <pod> -c code` shows two `code: commit ... checked out` lines; the pod log shows the 12 hashes, `env bundle key: 9182f8131559`, and `MODE: resume` where the shard has a records file. A checkout from GitHub that fails five times (about 100 s when each try fails at once) fails that pod; the shard is retried twice (`backoffLimitPerIndex` 2), then the whole Job fails (`maxFailedIndexes` 0). The records are safe and resume, but a new submit needs a new go.
    - **Passes cut short by the cleanup of 2026-12-21** go on under the same Job name with `--try 1`, so each shard resumes from its own records file. `LOG.md` gets both Job uids and which shards each wrote. A pass counts as one pass only if code commit, checkpoint sha256, evaluation seed and records files are the same and every rollout key is present exactly once; the planning lead recounts before anything is named.
11. Each Job: coverage, logs to `results/lp/<cfgk>-td<T>/` and `results/clean/<cfgk>-td<T>-e<k>/` (the pod logs, which carry the records between `=== FILE` and `=== END` and the `RUN CONFIG` line), ledger row, delete.
12. Reading, only when every required cell is complete: `/opt/homebrew/bin/python3.11 -I analysis/part_a_reading.py --results DIR --pins PINS.json`. What it reads from where:
   - LIBERO-Plus at t_d = 1 (and the pair's): this experiment's 16 shard pod logs per checkpoint, copied to `DIR/lp/<cfgk>-td1/`.
   - LIBERO-Plus at t_d = 10: not from DIR. Stage 2's three passes, read in place from `../2026-11-15-pretrained-start-pairings/results/lp/<cfgk>-s0/` (in git) by stage 2's own final-attempt selection, mirrored from that folder's `lp_final.py` (candidates: its pod logs and `volume/pairings-lp-*.log`; for none, the 16 logs at the top of `none-s0/`, which its `tally-lead-2026-11-22.txt` counted). The per-pass rates it recomputes must equal the stage 2 LOG's (line 993 for none, dinov3, c-radiov4; line 1044 for the pair), or it refuses. Checked on the Mac: all four reproduce the recorded rates.
   - Clean at t_d = 1, 5, 8 and at t_d = 10 seeds 42 and 43: this experiment's 4 shard pod logs per pass, in `DIR/clean/<cfgk>-td<T>-e<k>/`.
   - Clean at t_d = 10 seed 41: the existing pod logs, copied to `DIR/clean/<cfgk>-td10-e41/`: stage 2's for dinov3, c-radiov4 and the pair, stage 1's for none.
   Records written before the switch carry no t_d field and their logs no `RUN CONFIG` line; the script accepts such records only in t_d = 10 cells.

## Records read back from the volume: shards 7, 13 and 14 of the c-radiov4 LIBERO-Plus t_d 1 cell

Why (verified, `LOG.md` entry of 2026-12-18): the Job `stacking-encoders-fcd-lp-c-radiov4-s0-td1` finished 16 of 16 at 2026-12-16T21:55:07Z and its 24 h TTL removed the Job and its pods before the pod logs of shards 7, 13 and 14 were saved. The other 13 shard logs are in `results/lp/c-radiov4-td1/`. Each shard also wrote its records to the proxy volume (`/mnt/proxy/rollouts/fcd/c-radiov4-s0/td1/lp-td1-shard<i>of16-try1.jsonl` with `.run-config.json`, step 9's render). For this cell only, the records of these three shards are read from those files. This is the same data from the place the pods wrote it, not a rerun and not a stand-in. Lost for good for the three: the pod's exit line, its `=== MODEL` line and its `[gpu-summary]` lines (public Prometheus gives terminated reason Completed for each).

13. The read (one CPU-only Job, the user's go): `jobs/job-lp-volume-read-c-radiov4-td1.yaml`, Job `stacking-encoders-fcd-lp-c-radiov4-s0-td1-volread`. No GPU, no ConfigMap (the script is in the manifest), both volumes mounted read-only (the script stops with exit 20 unless `/proc/mounts` says `ro` for each), image `python:3.11-slim`, 500m / 512Mi, pod deadline 1 h, TTL 7 days. Server dry run first. It prints, in this order:
    - `=== LIST` every file of the cell's folder (name, bytes, mtime);
    - `=== VOLUME <name> sha256 <h> bytes <b> lines <n> mtime <t>` for all 16 shard files (exit 30 if one is missing);
    - all 16 run configs between `=== SIDECAR <name> sha256 <h> bytes <b> mtime <t>` and `=== SIDECAR-END <name>`;
    - `=== VOLUME-MODEL sha256 <h> ...` for `/mnt/runs/runs/pairings-c-radiov4-s0/model.pt` as it is on the volume now (the run config carries no model pin, so this line is what ties the three shards' `run_dir` to the pin; it is not the pod's own `=== MODEL` line);
    - the records of shards 7, 13 and 14 between the pod logs' own `=== FILE <name> sha256 <h> bytes <b> lines <n>` and `=== END <name>`;
    - `[errors] no .errors.jsonl on the volume ...` only after it has looked for an errors file of the three shards (exit 32 if there is one), then `=== exit 0`.
    The run configs are not printed between `=== FILE` markers: `analysis/part_a_reading.py` `parse_log` takes every `=== FILE` block as a shard's records and refuses a shard index that appears twice, so a run config there would make the unchanged reader refuse the cell.
14. Save the pod log (shell redirection) and the pod JSON into `results/lp/c-radiov4-td1/` as `<pod>.log` and `<pod>.pod.json`, the same day. Then, before any count:

        /opt/homebrew/bin/python3.11 -I jobs/check_volume_read.py --cell-dir results/lp/c-radiov4-td1 --volume-log results/lp/c-radiov4-td1/<pod>.log --expect-rows 7:1881,13:1880,14:1880

    It must print `VOLUME READ CHECK PASSED`. It checks: for each of the 13 saved shards, the volume file's sha256, bytes and line count equal the pod log's `=== FILE` line, and the volume's run config equals the pod log's `RUN CONFIG` line; the model file's sha256 equals the one pin of the 13 pod logs; for 7, 13 and 14, the volume folder holds no other file of the shard (a second try, an errors file), the printed body matches its `=== FILE` and `=== VOLUME` lines, has the full shard's row count (1,881 for shards 0 to 9, 1,880 for 10 to 15, as `analysis/part_a_reading.py` states for stage 2), has no duplicated (suite, episode, eval seed) key and no error field, carries the cell's t_d and config and the same `checkpoint` and `train_seed` as the saved shards' rows, and its run config equals the saved shards' with only `shard` and `out` changed. Any `DIFFERENCE` line: stop, tell the planning lead, count nothing. With the check passed, the folder holds 14 logs and `part_a_reading.py` reads it unchanged (the volume log has no `=== MODEL` and no `RUN CONFIG` line of its own; the 13 pod logs supply both).
15. The count, the LOG entry and every later result of this cell name shards 7, 13 and 14 as read from the volume, with what is lost. Ledger row for the read pod; delete the Job after the check passes.

Two habits from this loss, for every Job of this run sheet: the log and pod JSON of a finished shard are saved at the check that first sees it finished, never left for a later one; and when the last shard of a Job is running, the owner is told the latest clock time at which the logs can still be saved (the last shard's end plus the Job's TTL).

Mac test: `/opt/homebrew/bin/python3.11 jobs/test_volume_read.py` (the pod's script cut out of the manifest and run on a made-up volume; its log through the unchanged `parse_log`; the checker on equal and on differing volumes; the three stops).

## Implementation readings (this PLAN does not spell them out; for the planning lead)

1. Records carry `t_d` only when `--t-d` is given; without it every record and file is byte-for-byte as before (test_t_d_records.py against `rollout.py` at BASE).
2. Stage 2's records count as t_d = 10.
3. The run config is a sidecar `<out>.run-config.json` plus a `RUN CONFIG` line in the pod log; a resume with other settings is refused.
4. The joint mask guard accepts a checkpoint whose `config.json` is missing or has no `action_mask` key (stage 2's may predate it); the sha256 pin fixes the checkpoint and `rollout.py` refuses t_d < 10 for a first_frame model at load.
5. Part B computes e_VAE over all 600 clips (the PLAN statistic); done check (viii) recomputes the stored joint values over the imagined-future test's kept clips (a valid action step among the first 10), as that test computed them, and its 1% stop is applied to all seven stored values (the VAE ratios, the encoder MSEs and the true mean squares), not only the ratios.
6. Part B's descriptive breakdowns (by clip window and suite) are ratios of the per-group e_VAE, without intervals.
7. The smoke's rollout is 40 timing-only clean episodes (one per task, seed 41) on dinov3; the PLAN says "a short rollout smoke".
9. The reused stage 2 LIBERO-Plus passes are read by a mirror of `lp_final.py` (it is a script, not importable); the Mac test runs `lp_final.py` itself on made-up logs with a failed try, an interrupted attempt and a duplicated final log, and checks the mirror picks the same bodies and counts. For none the candidate logs are the 16 at the top of `none-s0/` (lp_final.py's glob would not see its volume-style logs there); the same per-shard rule applies and the rates are checked against LOG line 993.
10. The reader refuses a duplicated (suite, episode, eval seed) key in a reused pass; `lp_final.py` only counted duplicates. All four reused passes have none.
11. The pair has no clean t_d 5 or 8 cells (PLAN Part A "Cells" item 4); `render.py` refuses them and `jobs/test_render.py` checks the accepted cells equal the PLAN's.
8. Rollout caps use stage 2's per-config timing rates; a t_d = 1 pass that succeeds less runs longer (PLAN "Compute"), so a cap hit resumes on retry rather than being re-rendered.
