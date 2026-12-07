# Training build: the run (Step 3 training, M0 read-out)

The training run of the build (PLAN amendment 2026-12-07: F2 with S2, R-A re-checks, M0) on one rented GPU machine.
Every block is a file under `src/train_blocks/`, sent with the code by `git archive` of one commit, so the machine runs
exactly `<COMMIT>`; every path and fixed value is in `vars.sh`, every decided value is read from `config-train.yaml`
(`stopa_measure.py value`, which refuses a value left `pending`). The whole sequence walks on the Mac in dry mode
(`test_train_blocks.py`). Nothing here renders audio, runs the RLR renderer, MiDashengLM or E1: the audio inputs are
the store built on the Mac (`results/train-inputs-v1/`).

Placeholders: `<offer>` (the Vast.ai offer), `<STOP_AT>` (the hard stop, epoch seconds, from the quote), `<RUN>` (run
name, e.g. train-v1), `<COMMIT>`, `<port>`, `<host>`, `<SPLIT>` (the folder named by `train.train_ids_file`:
`train-split-h10` or `train-split-h20`), `<MAIN>` (the main checkout), `$X` =
`hear-lab/experiments/2026-12-05-audio-into-wnm3d`, `B` = `/workspace/tr/repo/$X/src/train_blocks`, `O` =
`/workspace/tr/out/<RUN>`. The number of steps is `train.max_steps` (the owner's).

**Any failure** ends in a marker (`SETUP_FAILED`, `RUN_FAILED`, `RECHECK_FAILED`; `EXPORT_MISMATCH` or `GPU_LOW`
beside `RUN_FAILED` when that is the cause) after the trap has written the manifest of what exists; the timer stops the
machine `machine.grace_after_done_min` later. Go to section 9: copy off, then the lead destroys.

## 0. On the Mac, before renting

    cd <MAIN>/$X/src
    /opt/homebrew/bin/python3.11 stopa_measure.py value --config ../config-train.yaml --key train.max_steps   # refuses while anything is pending
    grep '^ZI_FP32_REL_TOL=' train_blocks/vars.sh                                    # the lead's number, not "pending"
    /opt/homebrew/bin/python3.11 -m unittest test_train_m0 test_stopa test_train_model test_train_run test_train_blocks
    cd .. && (cd results/train-inputs-v1 && shasum -a 256 -c --quiet manifest.sha256) && (cd results/<SPLIT> && shasum -a 256 -c --quiet manifest.sha256) && echo INPUTS-OK
    vastai show user                                                                   # the HEAR Lab team account

The config's pending values must be set first, in one commit (`<COMMIT>`): `train.max_steps`, `train.heldout_share`
and, for 20 %, the four id-file values (`config-train.yaml` comment), `sampling.mode`, `overfit.episodes_file`
(`results/<SPLIT>/overfit_ids.txt`), and `ZI_FP32_REL_TOL` in
`vars.sh`. Gated access with the saved token (stop A's section 0): VGGT-Omega and InteriorGS each answer 302 to a HEAD
request with the token (403: stop and tell the owner). Tokens never go into the repo or a command line on the machine.

## 1. Machine

`<offer>`: one A100 80 GB (stop A fitted batch 12 there: `results/stopa-v1/fits.json`, fit12 peak 63.4 GiB allocated,
75.6 GiB reserved), at least 32 cores, reliability at least 0.99, 200 GB disk (ours: "Disk" below). The quote states
the hourly price with the disk, the download price times "Download" below, the hours from "Time" and `<STOP_AT>`.

## 2. The stop timer first (before any other upload and before the token)

    ssh -p <port> root@<host> mkdir -p /workspace/tr/repo
    cd <MAIN> && git archive --format=tar <COMMIT> $X/src/train_blocks | ssh -p <port> root@<host> 'tar -x -C /workspace/tr/repo'
    GRACE_S=$(( $(/opt/homebrew/bin/python3.11 $X/src/stopa_measure.py value --config $X/config-train.yaml --key machine.grace_after_done_min) * 60 ))
    ssh -p <port> root@<host> bash $B/timer.sh <RUN> <STOP_AT> $GRACE_S

`timer.sh` is stop A's 2a and 2b: the per-instance key from the container's start-up environment into a mode-600 file
(never on a command line), the vastai 1.11.0 CLI, `show instance` must say running, then `endstep.sh` started with
nohup. It stops the instance at `<STOP_AT>`, or the grace after `WORK_DONE` or any `*_FAILED`, unless the Mac holds
`$O/COPYING`. **If timer.sh fails, the lead destroys the instance at once** (nothing goes to a machine without a stop).

## 3. Upload

**3a, before setup** (seconds): the code of one commit, the id lists, stop D's kept poses, the token; then the chain.

    cd <MAIN> && git archive --format=tar <COMMIT> hear-lab/src $X hear-lab/experiments/2026-11-26-step2-audio-check \
      hear-lab/experiments/2026-12-03-encoder-check hear-lab/experiments/2026-11-29-midasheng-spatial-bringup \
      hear-lab/experiments/2026-11-29-scene-generator hear-lab/experiments/2026-12-01-scored-run-10s \
      hear-lab/experiments/2026-11-20-route-a-checks | ssh -p <port> root@<host> 'tar -x -C /workspace/tr/repo'
    cd <MAIN>/$X
    rsync -av --exclude store --exclude manifest.sha256 --exclude counts.json -e "ssh -p <port>" results/train-inputs-v1/ root@<host>:/workspace/tr/repo/$X/results/train-inputs-v1/
    rsync -av --exclude manifest.sha256 --exclude counts.json -e "ssh -p <port>" results/<SPLIT>/ root@<host>:/workspace/tr/repo/$X/results/<SPLIT>/
    rsync -av -e "ssh -p <port>" results/stopd-v1/export/poses/ root@<host>:/workspace/tr/inputs/stopd/export/poses/
    ssh -p <port> root@<host> 'umask 077 && cat > /dev/shm/hft' < ~/.cache/huggingface/token    # tmpfs only; setup deletes it
    ssh -p <port> root@<host> "nohup bash $B/main.sh > /workspace/tr/out/<RUN>/blocks/main.log 2>&1 < /dev/null &"

**3b, while setup runs:** the store (482 files, 1,296,417,732 bytes), then the marker setup waits for.

    rsync -av -e "ssh -p <port>" results/train-inputs-v1/store/ root@<host>:/workspace/tr/repo/$X/results/train-inputs-v1/store/
    ssh -p <port> root@<host> touch /workspace/tr/UPLOAD_DONE

The committed manifests came with the code; the uploads are checked against them on the machine (4c), not against
copies sent beside them. Stop D's kept poses are checked against `results/stopd-v1/manifest.sha256` (committed).

## 4. Setup (block `setup`, first in `main.sh`)

`env_wnm` (route A check 2 RUN.md steps 2 and 4 with stop A's pins and constraints file: WNM-3D 7fe2d5f, the stage 3
release, Wan and T5 files, VGGT-Omega, sha256 list and VGGT's size) and `env_gn0` (stop D's "with an export" setup:
pinned Miniconda, GN0 c927781 with GN-Bench-Tools 0ce8367, `bae` with its pins, the train_seen parquet and its sha256,
the InteriorGS files of the scenes of the 482 ids, one more pass for any file missing after the first) run side by
side. Then the token is deleted and its absence checked, 4c waits for `UPLOAD_DONE` and checks the store, the split
and the kept poses against the committed manifests (`sha256sum -c`) and the store's file count, and 4d runs
`test_stopa test_train_model test_train_m0 test_train_run` with real torch. Look from the Mac about 45 minutes in:
`tail -5 $O/steps.log; ls $O/*_FAILED $O/*DONE`. A Hugging Face 429: as stop A, `rm $O/SETUP_FAILED`, wait, rerun.

## 5. Data (block `data`)

5a: `export_poses.py` (Step 2's, as stop D) with videos for the 482 ids of `available_ids.txt` in that order, in
`bae` from GN0's root, into `/workspace/tr/export` (never copied off). 5b: `stopa_measure.py poses-check`: every id's
exported pose file against stop D's kept one, field by field (`stopd_audio.compare_pose_files`, the export's own
timings and video path ignored); any difference or missing file: `EXPORT_MISMATCH`, stop. 5c: WNM-3D's converter
(route A check 2 step 5, paths only changed) on the export's videos into `data/interiorgs_lerobot_train`; its
`[DONE] episodes=482`. 5d: `keys-check` (every id converted once, none more) and `preflight` (every episode the run
will sample joined to the store: rows, shapes, finite values); a bad join stops here.

## 6. R-A re-checks (block `recheck`; each rule printed in `steps.log` before its result, a marker after)

1. **Zero-init**, the rule as amended 2026-12-06: `zeroinit` (stop A's measurement; its own exit recorded only),
   `stopa_diag.py --dtypes bfloat16`, `stopa_diag_followup.py`, then `zeroinit-rule`: (1) the audio modules alone
   bit-identical in the three losses and the first action block; (2) LoRA only against the release with the DiT in
   float32: each loss's relative difference at most `ZI_FP32_REL_TOL` (the lead's); (3) the bf16 difference of the
   whole change reported; and the live audio and live LoRA checks. Marker `RECHECK_ZEROINIT_PASSED`.
2. **Fit at batch 12**: 3 steps (`train.fit_steps`), peak memory in `fits.json`; out of memory stops the run (a
   smaller batch is the lead's call). `RECHECK_FIT_PASSED`.
3. **Timed**: 10 warm-up then 50 timed steps (cap `schedule.timed_cap_min`); `fits.json` row `timed`.
   `RECHECK_TIMED_DONE`.
4. **Overfit** (the plan's rule unchanged): the 8 ids of `overfit.episodes_file`, as many steps as
   `overfit.cap_minutes` hold at the timed median, the cap as a guard; then `losses --overfit-outcome --overfit-exit`:
   intact below ears exchanged (mean over the 8 of intact minus exchanged action loss negative; no margin), else stop.
   `RECHECK_OVERFIT_PASSED`, then `RECHECK_DONE`.

Any failure: `RECHECK_FAILED`, the manifest, the chain stops; the Mac copies off and the lead destroys.

## 7. Training (block `train`)

First a guard: `train.max_steps` steps at the timed median plus `schedule.budgets_min.m0` plus `reserve_min` must fit
before `<STOP_AT>`, else `RUN_FAILED` before training starts. Then one trainer run: `train.max_steps` steps at batch
12, learning rate 1e-4, seed 0 (launcher variables from the config), only the train ids (`stopa_runtime.restriction`;
a held-out id sampled stops the run), audio dropout `audio.drop_rate` (10 %), DeepSpeed zero2, `SAVE_STRATEGY=no` as
stop A. The trainable weights (bf16, the parameters with requires_grad) go to `runs/train/stopa_saves/step-<N>.safetensors`
every `save.every_steps` (160: 59 minutes at stop A's 22.225 s median, so a crash loses at most about an hour; ours),
the newest `save.keep_last` (2) kept, and at the end the release's own save writes `runs/train/model.safetensors`.
GPU use: `machine.gpu_check_after_min` (5) minutes after the first logged step, the mean utilisation over the last
minute (`gpu_check.sh`) must be at least `machine.gpu_check_min_util` (50 %), else the training is stopped
(`GPU_LOW`). Check from the Mac at that point too: `cat $O/gpu_check.txt`.

**Restart.** The release's trainer code (WNM-3D's `base.py`) is not on the Mac and was not read for this sheet. What is
known: with `SAVE_STRATEGY=no` the trainer writes no checkpoint with optimizer state (route A check 2 PLAN, verified
2026-11-20); our periodic files hold the bf16 trainable weights only. **The optimizer state cannot be resumed**: no Adam
moments, no float32 master weights, no learning-rate schedule position, no sampler or random-number state is saved.
With this build a crash means starting again from step 0. Starting from the last saved weights instead would need a
loader this build does not have and would restart the warm-up and cosine schedule; that is the lead's decision, not
built here.

## 8. M0 (block `m0`)

`stopa_measure.py losses --weights runs/train/model.safetensors` on the held-out ids (`train.heldout_ids_file`),
`m0.frames_per_episode` of the held-out share (8 at 10 %, 4 at 20 %) kept frames per id evenly spaced (`--pick even`: over the distinct steps the release's
sampler reaches for the id within `m0.max_scan` indices; ours), one noise draw per sample with the same noise and
timestep for every condition (seed + index), conditions intact, swapped, off and A5's feats_zeroed and t1_zeroed. Then
`train_m0.py`: per held-out sample the paired differences of the action loss, intact minus swapped and intact minus off
(dynamics loss beside), the mean over samples with a 95 % interval from stop D's scene bootstrap (10,000 resamples,
seed 20261207). **Gate (S3-14):** the interval of intact minus swapped contains 0: "null at this size: closed-loop
evaluation is not asked for"; otherwise the interval says which way. Intact minus off is read the same way; A5's two
are reported only. `m0/m0.json` also has the per-scene table and how many scenes agree in sign.

## 9. Manifest, copy-off, end

The machine part (`finish`): the config copy and sha256, `vars.sh` copy, listings, `weights_on_machine.txt`, the
manifest, `WORK_DONE`. On the Mac, into the main checkout (O4: the final trainable file comes too; the periodic saves,
the overfit and timed weights, the export, videos and converted data stay behind):

    ssh -p <port> root@<host> touch /workspace/tr/out/<RUN>/COPYING
    rsync -av --include 'runs/train/model.safetensors' --exclude '*.safetensors' --exclude 'global_step*' \
      -e "ssh -p <port>" root@<host>:/workspace/tr/out/<RUN>/ <MAIN>/$X/results/<RUN>/
    rsync -av -e "ssh -p <port>" root@<host>:/workspace/tr/out/<RUN>/endstep.log <MAIN>/$X/results/<RUN>/
    cd <MAIN>/$X && /opt/homebrew/bin/python3.11 ../2026-11-26-step2-audio-check/src/make_manifest.py results/<RUN> --check | /usr/bin/grep -v '^missing '
    ssh -p <port> root@<host> 'ls ~/.cache/huggingface/token /dev/shm/hft; rm -f /workspace/tr/out/<RUN>/COPYING'   # both absent

The "missing" lines must be exactly the excluded weight files; "differs" or "not listed" only for `steps.log`, the
last block's log and `WORK_DONE` (written after the manifest, as stop A). If the machine stopped itself, `vastai start
instance <id>` first. Then the lead: `vastai show user`, `echo y | vastai destroy instance <id>`, `vastai show
instances`, `vastai show user`, the ledger row and the LOG entry. Committed after a scan: `fits.json`,
`zeroinit/zeroinit_rule.json`, `overfit_losses/losses_summary.json`, `m0/m0.json`, `steps.log`; never poses, videos
or weights.

## Time (each figure names its measured run; sums and scalings are `speculative`)

| Part | Figure | Source |
|---|---|---|
| WNM-3D environment and downloads | 8.1 min (downloads 5.1 min) | stopa-v1 `steps.log` 21:56:18 to 22:04:26, `env/downloads_*.txt` |
| GN0, bae, scenes | 0.3 to 0.5 h, `speculative` | RUN-stopd.md section 7 (stop C's figure, 94 scenes) |
| Pose export with videos, 482 ids | about 29 min, `speculative` | stopd-v1 export and check of 686 ids, 41.6 min (03:43:01 to 04:24:36), scaled |
| Converter | about 2 min, `speculative` | stopa-v1 converted 46 episodes in about 10 s |
| Dry run and zero-init | 4.4 min | stopa-v1 22:20:27 to 22:24:48 (model build 144 s) |
| Diagnostic, follow-up | at most 9.9 min (two dtypes there, bf16 here), 7.8 min | stopa-v1 23:01:53 to 23:11:46, 00:00:33 to 00:08:22 |
| Fit at 12 | 5.6 min | stopa-v1 22:29:22 to 22:35:00 |
| Timed, 60 steps | 26.9 min; median 22.225 s per step at batch 12 | stopa-v1 timed12 |
| Overfit run | 37.0 min | stopa-v1 23:11:46 to 23:48:44 (30 min cap, load, the first losses attempt) |
| Overfit losses | 11.1 min for 192 forwards with the build; about 17 min for 5 conditions, `speculative` | stopa-v1 23:49:25 to 00:00:33 |
| Training | max_steps x 22.225 s + about 4.7 min start | stopa-v1 timed12 (26.9 min for 60 steps); F2's own median comes from 6.3 |
| M0 | about 82 min, `speculative` | about 1,760 forwards at stopa-v1's 2.72 s each past the 144 s build |

Without the training: about 4.3 to 4.5 h from create (`speculative`: the rows above plus about 0.1 h for boot, timer
and upload and about 0.2 h for the copy-off of about 1.3 GB at 2 to 5 MB/s, the Mac's speed not measured). With it:
add about 4.7 min plus max_steps x 22.225 s. `<STOP_AT>` is set from the quote; the guard in section 7 refuses to start a training that
cannot finish with M0 before it.

## Disk (200 GB, ours)

Checkpoints about 48.8 GiB (stopa-v1 `env/checkpoint_sizes.txt`: stage 3 26G, Wan2.2 14G, Wan2.1 CLIP 4.5G, VGGT-Omega
4.3G, umt5 21M; VGGT-Omega is 4,576,706,117 bytes); the two environments, not measured; scenes of 72 scenes about 2.9 GB
(`speculative`, stop C's 3.8 GB for 94 scaled); videos about 1.0 GB (`speculative`: route A check 2's 48 renders are
100 MB); the converted dataset, not measured; the store 1.30 GB and kept poses 0.05 GB; weights 626,147,328 parameters x
2 bytes (bf16) = 1.25 GB per file, at most five at once (two periodic saves, the final, the overfit's, one timed or fit
before its deletion), about 6.3 GB. Known parts about 64 GB; 200 GB leaves room for the unmeasured ones.

## Download (for the quote; GB at the offer's download price)

Checkpoints about 52 GB (48.8 GiB, measured); parquet twice, small; scenes about 2.9 GB (`speculative`); the two
environments' packages, not measured (`speculative`: 10 to 25 GB); our upload about 1.35 GB (store 1.30, poses 0.05,
code). About 65 to 80 GB in all (`speculative`). stopa-v1 downloaded 92.9 GB with three environments and the encoder.
