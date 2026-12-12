# train-fs1: one retraining with a fixed instruction, then M0 and the targeted test on the same machine (PLAN amendment 2026-12-12)

The run of PLAN amendment "2026-12-12: one retraining with a fixed instruction that does not name the goal (train-fs1)",
F1 to F6 and the owner's answers, on one rented GPU machine. **Not approved: nothing here is rented or run.** The rental
needs the owner's own words in the experiment window on the quote (F6). This sheet only says how the PLAN's rules are
run; it changes none of them.

What runs, in order, on one machine: train-v1's setup, data and re-checks (`RUN-train.md` sections 4 to 6), a training
exactly as train-v1 with one change, M0 as train-v1 (reported only, F4), then targeted-v1's data block for the 85
held-out ids, the targeted losses and the secondary exactly as targeted-v1 (`RUN-targeted.md` sections 5 to 7) on the
new final weights. The one change: two Hydra overrides of the release's own fields, passed to every launch of the
release's trainer and therefore to every measure that composes its configuration from the launcher's dry run:

    model_specific_transform.always_use_default_instruction=true
    model_specific_transform.default_instruction='Go to the sound.'

Both values come from the `instruction` section of `config-train-fs1.yaml` (`trainfs1_blocks/instruction.py
overrides`). No line of the release is edited. No no-audio run, no closed-loop server change (F3, the owner's answer 3;
F1 check (v) belongs to the closed-loop build).

Code: `config-train-fs1.yaml` (a copy of `config-train.yaml` that differs only in `run_name: train-fs1`, the
`instruction` section and `machine.stop_hours`, pending until the owner's yes; a test and the machine both check
that), `src/trainfs1_blocks/` (`main.sh` and its own blocks, which source `train_blocks/common.sh`,
`targeted_blocks/vars.sh` and their own `vars.sh`; `instruction.py`, the checks), `src/test_train_fs1.py`. The
chain runs train-v1's blocks `setup`, `setup_check`, `data`, `recheck`, `train`, `m0` and targeted-v1's `data`
unchanged. Threading the overrides took four small additive changes to `train_blocks/`: `vars.sh` reads the config
named by `TRAIN_CFG_NAME` (default `config-train.yaml`); `launch_env.sh` reads the overrides file named by
`WNM_OVERRIDES_FILE` into `HYDRA_EXTRA` (unset: empty, as train-v1; set but missing or empty: it returns 1);
`trial.sh` and `recheck.sh` 6a append `HYDRA_EXTRA` to the launcher's arguments (the release's launcher passes
`"$@"` to `experiment.py` after its own Hydra arguments: `scripts/train/wnm_3d_stage2.sh` and `wnm_3d_base.sh` at
7fe2d5f), and `trial.sh` stops if `launch_env.sh` fails. `trainfs1_blocks/main.sh` exports both variables, so a
block reached by any other chain runs as train-v1 did. `stopa_measure.py` is not changed: it composes from the dry-run
log, which now carries the two overrides.

Placeholders: `<offer>`, `<CREATED>` (the Mac's `date +%s` right after `vastai create instance` returned),
`<COMMIT>`, `<port>`, `<host>`, `<MAIN>` (the main checkout), `$X` =
`hear-lab/experiments/2026-12-05-audio-into-wnm3d`, `TRB` = `/workspace/tr/repo/$X/src/train_blocks`, `F` =
`/workspace/tr/repo/$X/src/trainfs1_blocks`, `O` = `/workspace/tr/out/train-fs1`. The run name is `train-fs1` (the
timer's argument and `run_name` of the config must agree; `fs1_check` refuses otherwise).

**Any failure** ends in a marker (`SETUP_FAILED`, `RUN_FAILED`, `RECHECK_FAILED`; `EXPORT_MISMATCH` or `GPU_LOW`
beside `RUN_FAILED` when that is the cause) after the trap has written the manifest; a block that dies without its
trap gets `RUN_FAILED` from `main.sh`. The timer stops the machine 45 min (`machine.grace_after_done_min`) after
`WORK_DONE` or a failure marker. Then section 11: copy off (the weights too, whatever failed), then the lead destroys.

## 0. On the Mac, before renting

**The one commit (`<COMMIT>`) sets exactly one value: `machine.stop_hours` in `config-train-fs1.yaml`**, the hours
of the quote the owner says yes to: **27 h is quoted** (the lead's decision of 2026-12-12; "Time" says why not F6's 25 h). Nothing else is
hand-edited; `config-train.yaml` and `config-targeted.yaml` stay as train-v1 and targeted-v1 ran them (sha256
9173522d...7a02 and a8d8f765...b0e5, both checked on the machine).

    cd <MAIN>/$X/src
    /opt/homebrew/bin/python3.11 stopa_measure.py value --config ../config-train-fs1.yaml --key machine.stop_hours   # refuses while pending
    /opt/homebrew/bin/python3.11 trainfs1_blocks/instruction.py config-diff --config ../config-train-fs1.yaml --base ../config-train.yaml
    shasum -a 256 ../config-train.yaml ../config-targeted.yaml   # 9173522d5a84773d7be8fdf3048d807ac41d37982a72197c70cf3f3763367a02, a8d8f765cb29329c674f877429bd8f3ffbcc7fc8099dc432a96c576faeffb0e5
    /private/tmp/claude-501/s/505337267111/scratchpad/venv-train/bin/python -m unittest test_train_fs1 test_targeted test_train_blocks
    cd .. && (cd results/train-inputs-v2 && shasum -a 256 -c --quiet manifest.sha256) && (cd results/train-split-v2-h20 && shasum -a 256 -c --quiet manifest.sha256) && shasum -a 256 results/targeted-sets-v1/steps.jsonl results/targeted-sets-v1/m0_beside.jsonl && echo INPUTS-OK
    vastai show user                                   # the HEAR Lab team account

The two sha256 printed must be config-targeted.yaml's `targeted.steps_sha256` and `m0_beside_sha256`. Gated access with the saved token as RUN-train.md section 0 (VGGT-Omega and InteriorGS answer 302
to a HEAD request). Tokens never go into the repo or a command line on the machine.

**Dry run on the Mac, 2026-12-12, command by command** (`test_train_fs1.TestWalk` and `TestRefusals`: `TRAIN_DRY=1`
walks `train_blocks/timer.sh` and then `trainfs1_blocks/main.sh` on a copy of `config-train-fs1.yaml` with
`machine.stop_hours: 25`; every external command is logged, not run; every python line the blocks log is parsed with
the called script's own argparse, `test_train_blocks.parse_with_real_parser`):

| Block | Command (as the blocks run it) | Mac check | Result |
|---|---|---|---|
| all | `bash -n` on the 10 files of `trainfs1_blocks/` and on every file of `train_blocks/` and `targeted_blocks/` | `TestWalk.test_bash_n` | clean |
| all | no comment lines (and no docstrings) in `trainfs1_blocks/` (`.sh` and `instruction.py`) | `test_no_comments_in_new_code` | none |
| timer | `train_blocks/timer.sh train-fs1 <CREATED> <HOURS> <GRACE>` before anything else | step order: `timer 2 hard stop`, `2a`, `2b`, `timer armed` before `main block setup`; refusals of a pending or past stop in `test_train_blocks.TestRefusals` | armed first |
| setup, setup_check, data | `train_blocks/setup.sh`, `setup_check.sh`, `data.sh` unchanged (462 ids, `--n 462`) | markers and steps in the walk | pass |
| setup_check | every `val` on `config-train-fs1.yaml` refuses while `stop_hours` is pending | `TestRefusals.test_pending_stop_refuses` | `SETUP_FAILED`, no launch |
| fs1_check | `run_name` against the timer's run; `config-train.yaml` and `config-targeted.yaml` sha256; `instruction.py config-diff` (run for real in the walk); `instruction.py overrides > $TR/fs1_overrides.txt` (two lines); the step lists against their manifest; `python -m unittest test_train_fs1.TestInstruction test_targeted.TestRead test_targeted.TestMeasureHelpers` | `test_overrides_file`; `test_config_without_the_instruction_refuses`, `test_another_changed_key_refuses` (`train.max_steps` 2000), `test_run_name_mismatch_refuses` | pass; each refusal `SETUP_FAILED` before any launch |
| recheck | `train_blocks/recheck.sh` unchanged except the launcher line: `env DRY_RUN=true ... bash scripts/train/wnm_3d_stage2.sh <two overrides>` | `test_overrides_on_every_launch`: the last two arguments of each launch are exactly the two override strings | pass |
| recheck, train | `trial.sh` launches `fit12`, `timed`, `overfit`, `train`, each ending in the two overrides | same test (six launches: `dryrun`, `fit12`, `timed`, `overfit`, `train`, `dryrun-targeted`) | pass |
| launch_env | the overrides file read by `/bin/bash` 3.2 under `set -u`; unset: no extra argument; missing or empty: return 1 | `TestQuoting.test_launch_env_reads_the_file_in_bash_3` | pass |
| instr_pre | check (i): `instruction.py composed --wnm3d-root $WNM --dry-run-log $O/dryrun.log --config ...`; then `instruction.py saved` on the trainer's own saved conf.yaml of `fit12`, `timed`, `overfit` | parsed; logic in `TestInstruction` | pass |
| guard | `instruction.py guard --config ... --targeted-config config-targeted.yaml --fits $O/fits.json --run timed --plus-steps 2200 --tdata-min 15 --stop-at $STOP_AT` | parsed; `TestGuardCommand`: refuses a stop where `stopa_measure.py budget --step m0 --plus-steps` (train.sh's own guard) would run | pass |
| train | `train_blocks/train.sh` unchanged | walk | pass |
| instr_post | check (ii): `instruction.py saved --conf $O/runs/train/experiment_cfg/conf.yaml`; check (iii): `FS1_SAVED_CONF=... python -m unittest test_train_fs1.TestMachineInstruction`, then `grep -qx OK` (a skipped test prints `OK (skipped=1)` and is refused) | parsed; the class skips on the Mac (no release code) | pass |
| m0 | `train_blocks/m0.sh` unchanged: `losses --weights $O/runs/train/model.safetensors --dry-run-log $O/dryrun.log --pick even --per-episode 4 ...`, `train_m0.py` | `test_measure_lines` | pass |
| aside | `instruction.py summary` on `m0/losses_summary.json` (M0's composition had both overrides); `M0_DONE` checked, then `sha256sum m0/losses.jsonl > env/m0-losses.sha256`; `instruction.py beside-check` (every beside sample in train-fs1's M0, else the readings run without the beside: `M0_BESIDE_OK` absent); `mv` of the 462-id export, its converted dataset and the data reports | `test_measure_lines` (the sha256 after `train_m0.py`, before `beside-check`; four `mv`, the export and dataset first); `TestBeside.test_beside_check` | pass |
| tdata | `targeted_blocks/data.sh` unchanged: `export_poses.py ... --order heldout_ids.txt --n 85`, `poses-check`, converter, `keys-check`, `preflight --ids-file` | step order, `--n 85` | pass; the converter line is skipped as in test_train_blocks |
| tlosses | `budget --step losses`; sha256 of the new weights, metadata and normalisation on record; launcher dry run with the two overrides into `dryrun-targeted.log`; check (iv): `instruction.py composed` on that log; `stopa_measure.py losses ... --dry-run-log $O/dryrun-targeted.log --weights $O/runs/train/model.safetensors --pick listed --steps-file ... --index-mode eval --listed-transforms train --metadata $O/runs/train/experiment_cfg/metadata.json --conditions intact,swapped,off,feats_zeroed,t1_zeroed --out $O/targeted`; `instruction.py summary` on its `losses_summary.json`; `sha256sum -c env/m0-losses.sha256`, then `targeted_read.py --config config-targeted.yaml --m0-losses $O/m0/losses.jsonl --m0-beside ... --m0-note "train-fs1's own M0 samples, ..."` | `test_measure_lines` (the check before each reading; never train-v1's M0 file), `test_command_order`; `TestBeside.test_reading_labels_the_beside_as_train_fs1s` (the summary's `m0_beside` note) | pass |
| tactions | `budget --step actions` (skip semantics as targeted-v1); `stopa_measure.py actions ... --action-normalization $O/runs/train/action_normalization.json`; `instruction.py summary`; `targeted_read.py ... --actions` | same | pass |
| finish | three config copies and their sha256, three `vars.sh` copies, the overrides file, listings, `make_manifest.py $O` | parsed | pass |
| main | unknown start block refused; start at `fs1_check` skips setup; start at `tlosses` without the overrides file: the launcher's dry run refuses (`missing or empty`), `RUN_FAILED`, no loss computed | `TestRefusals.test_start_block` | pass |

Unit tests, 2026-12-12, `/private/tmp/claude-501/s/505337267111/scratchpad/venv-train/bin/python -m unittest ...` in
`src/`: `test_train_fs1 test_targeted test_train_blocks` "Ran 74 tests", "OK (skipped=1)" (the skip is
`TestMachineInstruction`, machine only); `discover` "Ran 338 tests", "OK (skipped=1)" (the 19 errors of 2026-12-10,
missing scipy and msgpack, no longer occur in this venv). `test_train_fs1` alone: "Ran 35 tests", "OK (skipped=1)".

**The override path, checked on the Mac** (the pinned release's config files, `gammanav/vln/configs/data/wnm_3d/interiorgs_wan22.yaml`
and `model/wnm_3d/transform/wnm_3d_cotrain.yaml` at 7fe2d5f). The four WNM3DTransform nodes of train-v1's saved
`conf.yaml` (lines 171, 390, 485, 571) are one node, `model_specific_transform`, and three list entries
`- ${model_specific_transform}` that resolve to it (`transform_interiorgs.transforms[10]`, and through
`transforms.interiorgs` and `train_dataset.all_transforms` the same list). Merged with OmegaConf 2.3.1 (the version
Hydra 1.3 uses; Hydra itself is not on the Mac) and updated as Hydra applies an override (`OmegaConf.update(...,
merge=True)`): overriding the two fields of `model_specific_transform` gives both values on all four resolved nodes,
each still a full WNM3DTransform; overriding them by index path (`transform_interiorgs.transforms.10.default_instruction=...`)
replaces the interpolation by a bare dict with only the overridden keys and no `_target_`, so three of the four nodes
stop being transforms (`verified` with OmegaConf; whether Hydra raises or composes that broken config is not tested
here, `speculative`). So the build overrides the source node only, and check (i) refuses both failure shapes (a node
without the values, a node that is no longer a WNM3DTransform; `TestInstruction.test_index_path_override_shape_refused`).
The two override strings survive the launcher's `printf ' %q'` and route A check 2's `overrides_from_dry_run` unchanged
(`TestQuoting`, real bash and the real parser).

## 1. Machine

`<offer>`: one A100 SXM4 80 GB (train-v1's and targeted-v1's card), at least 32 cores, reliability at least 0.99,
200 GB disk. F6's offer at 2026-12-12 08:38Z: 65208261 (machine 126194), 1.0689 USD/h with the 200 GB disk, download
2.67 USD/TB; a different host from train-v1's, so the re-checks' timed run measures its speed and the guard (section 7)
decides before training. Image and commands as RUN-train.md section 1, run name `train-fs1`:

    vastai show user                                               # HEAR Lab; anything else or a 2FA prompt: stop
    vastai create instance <offer> --image nvidia/cuda:12.9.1-devel-ubuntu22.04 --disk 200 --ssh --direct
    CREATED=$(date +%s)
    mkdir -p <MAIN>/$X/results/train-fs1 && vastai show instance <id> --raw > <MAIN>/$X/results/train-fs1/instance.json   # never uploaded, never committed
    vastai attach ssh <id> "$(cat ~/.ssh/id_ed25519.pub)"
    vastai ssh-url <id>

If the host never gets sshd or stays in loading for 10 minutes, the lead destroys it and takes the next offer under the
owner's standing rule.

## 2. The stop timer first (before any other upload and before the token)

    cd <MAIN>
    HOURS=$(/opt/homebrew/bin/python3.11 $X/src/stopa_measure.py value --config $X/config-train-fs1.yaml --key machine.stop_hours)   # refuses while pending
    GRACE_S=$(( $(/opt/homebrew/bin/python3.11 $X/src/stopa_measure.py value --config $X/config-train-fs1.yaml --key machine.grace_after_done_min) * 60 ))
    ssh -p <port> root@<host> mkdir -p /workspace/tr/repo
    git archive --format=tar <COMMIT> $X/src/train_blocks | ssh -p <port> root@<host> 'tar -x -C /workspace/tr/repo'
    ssh -p <port> root@<host> bash $TRB/timer.sh train-fs1 $CREATED $HOURS $GRACE_S

`timer.sh` is train-v1's, unchanged (RUN-train.md section 2). **If timer.sh fails, the lead destroys the instance at
once.**

## 3. Upload

**3a, before setup** (small): the code of one commit, the id lists, the step lists, stop D's kept poses, the token; then the chain. The `mkdir -p` before
the poses is targeted-v1's departure 1 (rsync does not create the parent; LOG 2026-12-11).

    cd <MAIN> && git archive --format=tar <COMMIT> hear-lab/src $X hear-lab/experiments/2026-11-26-step2-audio-check \
      hear-lab/experiments/2026-12-03-encoder-check hear-lab/experiments/2026-11-29-midasheng-spatial-bringup \
      hear-lab/experiments/2026-11-29-scene-generator hear-lab/experiments/2026-12-01-scored-run-10s \
      hear-lab/experiments/2026-11-20-route-a-checks | ssh -p <port> root@<host> 'tar -x -C /workspace/tr/repo'
    cd <MAIN>/$X
    R=/workspace/tr/repo/$X/results
    rsync -av --exclude store --exclude manifest.sha256 --exclude counts.json -e "ssh -p <port>" results/train-inputs-v2/ root@<host>:$R/train-inputs-v2/
    rsync -av --exclude manifest.sha256 --exclude counts.json -e "ssh -p <port>" results/train-split-v2-h20/ root@<host>:$R/train-split-v2-h20/
    rsync -av --exclude manifest.sha256 --exclude counts.json -e "ssh -p <port>" results/targeted-sets-v1/ root@<host>:$R/targeted-sets-v1/
    ssh -p <port> root@<host> mkdir -p /workspace/tr/inputs/stopd/export
    rsync -av -e "ssh -p <port>" results/stopd-v1/export/poses/ root@<host>:/workspace/tr/inputs/stopd/export/poses/
    ssh -p <port> root@<host> 'umask 077 && cat > /dev/shm/hft' < ~/.cache/huggingface/token    # tmpfs only; setup deletes it
    ssh -p <port> root@<host> "nohup bash $F/main.sh > /workspace/tr/out/train-fs1/blocks/main.log 2>&1 < /dev/null &"

**3b, while setup runs:** the store (462 files, 1,284,186,012 bytes), then the marker `setup_check` waits for. Run both
lines in one awaited command on the Mac, so `UPLOAD_DONE` cannot be left unwritten (targeted-v1's departure 2: about 26
idle minutes).

    rsync -av -e "ssh -p <port>" results/train-inputs-v2/store/ root@<host>:$R/train-inputs-v2/store/ && ssh -p <port> root@<host> touch /workspace/tr/UPLOAD_DONE

No weights are uploaded: the run trains its own.

## 4. Setup (blocks `setup`, `setup_check`, `fs1_check`)

`setup` and `setup_check` are train-v1's, unchanged (RUN-train.md section 4: both environments with train-v1's pins and
departure-1 fixes, the downloads, the token dropped, the store, split and kept poses against the committed manifests,
the 462 store files, the unit tests with real torch). The same "not re-runnable" list and Hugging Face 429 recovery
apply, with `$F/main.sh setup_check` as the restart (never `$TRB/main.sh`: it would run the chain as train-v1).

`fs1_check` (4e, ours): the blocks read `config-train-fs1.yaml` (else refused); its `run_name` equals the timer's run;
`config-train.yaml`'s sha256 equals `config-targeted.yaml`'s `train_config_sha256` (train-v1's) and
`config-targeted.yaml`'s equals a8d8f765...b0e5 (targeted-v1's, `trainfs1_blocks/vars.sh`); `instruction.py
config-diff`: the config differs from `config-train.yaml` only in `run_name`, `instruction` and
`machine.stop_hours`, the switch is `true` and the sentence holds no character the override cannot carry
(`config_diff.json`); the two override lines written to `/workspace/tr/fs1_overrides.txt` and printed in `steps.log`;
`steps.jsonl` and `m0_beside.jsonl` against their manifest and `config-targeted.yaml`; the pure unit tests (`env/unit-tests-fs1.txt`). Look from the Mac about 45 minutes in:
`tail -5 $O/steps.log; ls $O/*_FAILED $O/*DONE`.

## 5. Data (block `data`)

train-v1's block, unchanged (RUN-train.md section 5): the 462 ids exported, checked against stop D's kept poses,
converted into `data/interiorgs_lerobot_train`, keys and preflight.

## 6. Re-checks (block `recheck`)

train-v1's block (RUN-train.md section 6), its rules unchanged; the launcher's dry run (6a) and the fit, timed and
overfit trials now carry the two overrides, so zero-init, the fit, the timing and the overfit check run on the
configuration the training will use. `dryrun.log` (6a) is what M0 composes from.

## 7. Check (i) and the guard (blocks `instr_pre`, `guard`)

**Check (i)** (F1 (i), printed in `steps.log` before its result): `instruction.py composed` composes the configuration
from `dryrun.log` exactly as `stopa_measure.compose` does (the launcher's overrides, then the release's
`apply_action_overrides`), resolves it as the trainer saves it (`OmegaConf.save(..., resolve=True)`, `base.py` lines
414 and 602), and refuses unless the WNM3DTransform nodes are exactly the four of train-v1's `conf.yaml`
(`model_specific_transform`, `train_dataset.all_transforms.interiorgs.transforms.10`,
`transform_interiorgs.transforms.10`, `transforms.interiorgs.transforms.10`), each with
`always_use_default_instruction: true` and `default_instruction: Go to the sound.`, and the two override strings are
among the composed overrides (`instruction_pre.json`). Beside it, the same check on the trainer's own saved
`conf.yaml` of the `fit12`, `timed` and `overfit` runs (`instruction_pre_<run>.json`). Any failure: `RUN_FAILED`
before training.

**Guard** (F5): `train.max_steps` (2,200) at the timed median, plus `schedule.budgets_min.m0` (120, config-train),
plus the targeted data block (15 min, ours: about twice targeted-v1's measured 7.2 min), plus the targeted losses and
the secondary (180 and 150, config-targeted), plus the reserve (30) must fit before the stop; else `RUN_FAILED` before
training (`fs1_guard.txt`). train.sh's own narrower guard (training, M0, reserve) runs after it, unchanged.

## 8. Training and checks (ii), (iii) (blocks `train`, `instr_post`)

Training: train-v1's block, unchanged (RUN-train.md section 7: 2,200 steps at batch 12, lr 1e-4, seed 0, the train
ids only, audio drop 0.10 with drop seed 20261205, saves every 160 steps, the last 2 kept, the GPU check). **A crash
cannot be resumed** (RUN-train.md section 7, "Restart").

**Check (ii)** (F1 (ii)): `instruction.py saved` on `runs/train/experiment_cfg/conf.yaml`, the same rule as check (i)
(`instruction_post.json`). **Check (iii)** (F1 (iii)): `python -m unittest test_train_fs1.TestMachineInstruction` with
the release's code on the machine: for each of the four nodes of the saved `conf.yaml`, the transform built from it
(`hydra.utils.instantiate`, as the trainer builds it) is given the first held-out id of the converted dataset whose
own instruction (`meta/episodes.jsonl`, `tasks`) is not the sentence, and `_prepare_language` must return `Go to the
sound.` after `train()` and after `eval()`; as a control the same node with the switch off returns the episode's own
instruction in eval mode (`instruction_unit.json`, with the id and its instruction; local only). The block refuses
unless the test's last line is exactly `OK` (`env/instruction-unit.txt`). Either failing: `RUN_FAILED`, no M0, no
targeted test; the weights are still copied off (section 11).

## 9. M0 (block `m0`; reported only, F4)

train-v1's block, unchanged (RUN-train.md section 8), on `runs/train/model.safetensors`, composed from `dryrun.log`
(both overrides). Its rule's wording is printed as in train-v1; for train-fs1 it has no consequence (F4: the targeted
test is the gate).

## 10. The targeted test (blocks `aside`, `tdata`, `tlosses`, `tactions`)

**aside** (ours): first `instruction.py summary` on `m0/losses_summary.json` (M0's composed overrides held both
strings). Then train-fs1's own M0 losses for the readings' "M0 beside" (the lead's decision of 2026-12-12: the reading
says "M0's own samples"): with `M0_DONE` present, their sha256 is written to `env/m0-losses.sha256` (it cannot be pinned
before the run), and `instruction.py beside-check` confirms every row of `m0_beside.jsonl` is among this M0's samples
(`M0_BESIDE_OK`; M0 picks the same steps as train-v1's when the sampler and dataset are the same, `speculative`; if not,
both readings run without the beside, which has no consequence, and `steps.log` says so). Then the 462-id export (`/workspace/tr/export` to `export-train`), its converted dataset
(`data/interiorgs_lerobot_train` to `...-train`) and the data block's reports and logs (to `$O/data-train/`) are moved
aside, so targeted-v1's data block runs unchanged into the same names: the dataset of the 85 held-out ids only, indexed
as targeted-v1 indexed it (F5: the noise is seed + index), under the folder name the launcher's overrides already carry.

**tdata**: `targeted_blocks/data.sh`, unchanged (RUN-targeted.md section 5).

**tlosses** (RUN-targeted.md section 6 with the new model): the losses guard (`budget --step losses`, 180 + 30 min);
the sha256 of train-fs1's `model.safetensors`, `experiment_cfg/metadata.json` and `action_normalization.json` on
record, with whether the last two equal train-v1's (`config-targeted.yaml`'s `metadata_sha256` and
`action_normalization_sha256`; train-v1 wrote identical files in its fit, timed, overfit and training runs,
`results/train-v1/manifest.sha256`, so they are expected equal; recorded, no consequence); the launcher's dry run with
the two overrides into `dryrun-targeted.log`; **check (iv)** (F1 (iv)): `instruction.py composed` on that log, the same
rule as check (i) (`instruction_targeted.json`); then

    stopa_measure.py losses --config config-train-fs1.yaml ... --dry-run-log $O/dryrun-targeted.log --weights $O/runs/train/model.safetensors \
      --pick listed --steps-file results/targeted-sets-v1/steps.jsonl --index-mode eval --listed-transforms train \
      --metadata $O/runs/train/experiment_cfg/metadata.json --conditions intact,swapped,off,feats_zeroed,t1_zeroed --out $O/targeted

and `instruction.py summary` on its `losses_summary.json` (the measure's own composed overrides). Before the reading, `sha256sum -c env/m0-losses.sha256` (a changed M0 file refuses). The reading (`targeted_read.py`,
`config-targeted.yaml`, the PLAN's five steps printed first) is targeted-v1's, with `--m0-losses $O/m0/losses.jsonl` and
`--m0-note` labelling the beside in `read.json` and `summary.json` as train-fs1's own M0 samples; "the model" is
train-fs1 (F5). Only reading 5 lets the closed-loop evaluation be asked for.

**tactions** (RUN-targeted.md section 7): the secondary as targeted-v1 (`targeted.secondary: true` in
config-targeted.yaml, F5 "the secondary included"), with train-fs1's `action_normalization.json` and metadata, the
same `summary` check on `actions_summary.json`, and the same M0 check and label before its reading.

## 11. Finish, copy-off with the weights, end

`finish` (machine): copies and sha256 of `config-train-fs1.yaml`, `config-train.yaml` and `config-targeted.yaml`, the
three `vars.sh`, the overrides file, listings, `weights_on_machine.txt`, the manifest, `WORK_DONE`. On the Mac, into
the main checkout; **the final weights come in every case** (F5), also after a failure marker:

    ssh -p <port> root@<host> touch /workspace/tr/out/train-fs1/COPYING
    rsync -av --include 'runs/train/model.safetensors' --exclude '*.safetensors' --exclude 'global_step*' \
      -e "ssh -p <port>" root@<host>:/workspace/tr/out/train-fs1/ <MAIN>/$X/results/train-fs1/
    rsync -av -e "ssh -p <port>" root@<host>:/workspace/tr/out/train-fs1/endstep.log <MAIN>/$X/results/train-fs1/
    cd <MAIN>/$X && shasum -a 256 results/train-fs1/runs/train/model.safetensors && /opt/homebrew/bin/python3.11 ../2026-11-26-step2-audio-check/src/make_manifest.py results/train-fs1 --check | /usr/bin/grep -v '^missing '
    ssh -p <port> root@<host> 'ls ~/.cache/huggingface/token /dev/shm/hft; rm -f /workspace/tr/out/train-fs1/COPYING'   # both absent

The weights' sha256 must equal the line of `env/fs1-weights.sha256` (written before the targeted losses). The "missing"
lines must be exactly the excluded weight files; "differs" or "not listed" only for `steps.log`, the last block's log
and `WORK_DONE`. If the machine stopped itself, `vastai start instance <id>` first. Then the lead: `vastai show user`,
`echo y | vastai destroy instance <id>`, `vastai show instances`, the ledger row and the LOG entry. To commit after a scan
for ids (`results/.gitignore` needs `train-fs1` lines first, as it has for train-v1 and targeted-v1): `fits.json`,
`zeroinit/zeroinit_rule.json`, `steps.log`, `manifest.sha256`, `config_diff.json`, `instruction_pre.json`,
`instruction_post.json`, `instruction_targeted.json`, `targeted/summary.json`, `actions/summary.json`; never
`instruction_unit.json`, `beside_check.txt`, `env/m0-losses.sha256`, `m0/m0.json`, `losses.jsonl`, `read.json`, `actions.jsonl`, poses, videos or weights.

## Choices made here (the lead's to confirm before the quote)

1. **Overrides on the source node, not index paths** (accepted by the lead, 2026-12-12). The three list entries are
   interpolations of `model_specific_transform`; an index-path override replaces each by a bare dict without `_target_`
   (OmegaConf 2.3.1, "The override path" in section 0), while overriding the source node gives both values on all four
   resolved nodes. Checks (i), (ii) and (iv) verify all four nodes, and refuse a node that is no longer a WNM3DTransform.
2. **The config is chosen by an exported variable** (`TRAIN_CFG_NAME`), so train-v1's blocks run unchanged on it; every
   fs1 block refuses a config other than `config-train-fs1.yaml`, and `fs1_check` refuses a run name other than the
   config's.
3. **M0 beside: train-fs1's own M0 samples** (the lead's decision, 2026-12-12), checked by the sha256 taken after
   `M0_DONE` and labelled in the summaries (`targeted_read.py --m0-note`, a new optional argument; without it the label
   is targeted-v1's). train-v1's M0 file is not uploaded.
4. **train-fs1's own metadata and action normalisation** (as targeted-v1 used the trained run's own), with equality to
   train-v1's recorded.
5. **The targeted data block's budget, 15 min** (ours, accepted by the lead: about twice targeted-v1's measured 7.2 min).
6. **Aside instead of new folder names**, so targeted-v1's data block and the launcher's overrides stay unchanged.

## Time (each figure names its measured run; sums and scalings are `speculative`)

| Part | Figure | Source |
|---|---|---|
| Create to setup_check done | 29.7 min (with train-v1's failed first setup) | train-v1: created 21:19:45Z (`stop at` minus 22 h in `steps.log`), `main block data` 21:49:27Z |
| fs1_check | under 1 min, `speculative` | its parts are hash checks and pure unit tests |
| Data, 462 ids | 65.4 min | train-v1 `steps.log` 21:49:27Z to 22:54:49Z |
| Re-checks | 105.0 min | train-v1 22:54:49Z to 00:39:47Z |
| Check (i), guard | about 2 min, `speculative` | one composition without the model (stopa-v1's 144 s model build includes one) and three yaml reads |
| Training, 2,200 steps | 806.9 min (median 21.830 s per step at batch 12) | train-v1 `main block train` 00:39:47Z to `training done` 14:06:42Z; `train_guard.txt` |
| Checks (ii), (iii) | about 1 min, `speculative` | a yaml read; four transforms built (tokenizer load) |
| M0 | 68.5 min | train-v1 14:06:42Z to 15:15:14Z |
| Aside | seconds | four `mv` on one disk |
| Targeted data, 85 ids | 7.2 min | targeted-v1 `steps.log` 22:49:36Z to 22:56:48Z |
| Targeted losses | 155.6 min, plus about 1 min for check (iv), `speculative` | targeted-v1 22:56:48Z to 01:32:24Z (14 s of it waiting for the uploaded weights) |
| Secondary | 82.7 min | targeted-v1 01:32:24Z to 02:55:07Z |
| Finish, copy-off with the weights | about 5 min, `speculative` | train-v1 copied 1,262,349,088 bytes in 2.4 min (LOG 2026-12-08) |

**From create: about 22.2 h** at train-v1's and targeted-v1's pace (the measured rows sum to 1,321.0 min, 22.0 h, as F6;
about 10 more minutes for the new checks and the copy-off). A slower host stretches mostly the training row.

**The stop and the guard: 27 h quoted** (the lead's decision, 2026-12-12). The guard runs about 3.4 h after create at
train-v1's pace (29.7 + 65.4 + 105.0 min plus about 2) and needs 800.4 min of training at 21.830 s, plus 120 + 15 + 180
+ 150 min of budgets, plus the 30 min reserve: 1,295.4 min. So it passes only with a stop of at least about 24.96 h
after create at train-v1's pace. F6's 25 h would leave it about 2.5 min of slack: a timed median about 0.3 % slower, or
a few minutes more in setup, would make it refuse before training (by its design, F5), after about 3.4 h, about 3.6 USD.
At 27 h it passes a median up to about 25.2 s (about 15 % slower than train-v1's) or that much extra time elsewhere
before training. The budgets are targeted-v1's and train-v1's (the measured blocks took 68.5, 155.6 and 82.7 min against
120, 180 and 150). `machine.stop_hours` stays pending until the owner's yes; the commit then sets 27.

**Quote** (offer 65208261, machine 126194, one A100 SXM4 80 GB, 32 cores, reliability 0.9979, 1.0689 USD/h with the 200
GB disk, download 2.67 USD/TB, PLAN F6 at 2026-12-12 08:38Z; a new search before the rental may find it gone): **expected
about 23.7 USD** (about 22.2 h x 1.0689) plus about 0.21 USD of downloads (77 GB); **at most 27 x 1.0689 = 28.86 USD plus
about 0.21 USD, about 29.1 USD**, by the on-machine stop.

## Disk (200 GB, as train-v1)

As RUN-train.md "Disk" (known parts about 64 GB, measured and scaled there), plus the 85-id export and dataset kept
beside the 462-id ones: about 0.37 GB (targeted-v1 `env/data-sizes.txt`: videos 219 MB, converted 150 MB); train-v1's
462-id ones 982 MB and 688 MB (train-v1 `env/data-sizes.txt`). The training's weight files as RUN-train.md (at most
five of 1.25 GB at once).

## Download (for the quote)

About 77 GB (train-v1's invoice: 76.9 GB, LOG 2026-12-08, with the same environments, checkpoints and 72 scenes and a
re-run part of setup), at 2.67 USD/TB about 0.21 USD (F6). Upload from the Mac about 1.33 GB plus the code (store 1.28 GB,
kept poses 0.05 GB, the step lists 234 KB). Copy-off about 1.3 GB (the weights 1.25 GB, logs and
json).
