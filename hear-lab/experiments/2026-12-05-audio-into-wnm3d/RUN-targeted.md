# Targeted test of train-v1 at decision steps: the run (PLAN amendment 2026-12-10)

The test of PLAN amendment "2026-12-10: targeted open-loop test of train-v1 at decision steps" on one rented GPU
machine: train-v1's final weights (`results/train-v1/runs/train/model.safetensors`, sha256 a7b4e4f9...c4ca, nothing
retrained) measured on the 752 listed steps of the 85 held-out episodes (`results/targeted-sets-v1/steps.jsonl`:
decision 544, control 208; 49 episodes). **Not approved yet: nothing here is rented or run.** The PLAN's rules are not
changed here; this sheet only says how they are run.

The machine reuses the training run's blocks wherever they fit (`src/train_blocks/`: `common.sh`, `vars.sh`,
`timer.sh`, `endstep.sh`, `setup.sh` with `env_wnm.sh`, `env_gn0.sh`, `dl_wnm.sh`, `dl_gn0.sh`, `launch_env.sh`,
`gpu_check.sh`, unchanged, so train-v1's departure-1 fixes come with them: `cconda` and bae's python 3.10.22 and
openssl 3.6.5 held, PLAN amendment "2026-12-08: train-v1 run departures"). Its own blocks are in
`src/targeted_blocks/` (`vars.sh`, `main.sh`, `setup_check.sh`, `data.sh`, `losses.sh`, `actions.sh`, `finish.sh`);
each sources `train_blocks/common.sh` (dry mode, the ERR trap and its markers, `set +u` around conda) and then
`targeted_blocks/vars.sh`. The model, measure seed and audio settings are read from `config-train.yaml` exactly as
train-v1 ran it (its sha256 9173522d...7a02 is checked on the machine); this run's own values are in
`config-targeted.yaml` (read with `tval`, which is `stopa_measure.py value` on that file and refuses a value left
`pending`).

Placeholders: `<offer>`, `<CREATED>` (the Mac's `date +%s` right after `vastai create instance` returned), `<RUN>`
(targeted-v1), `<COMMIT>`, `<port>`, `<host>`, `<MAIN>` (the main checkout), `$X` =
`hear-lab/experiments/2026-12-05-audio-into-wnm3d`, `TRB` = `/workspace/tr/repo/$X/src/train_blocks`, `TGB` =
`/workspace/tr/repo/$X/src/targeted_blocks`, `O` = `/workspace/tr/out/<RUN>`.

**Any failure** ends in a marker (`SETUP_FAILED`, `RUN_FAILED`; `EXPORT_MISMATCH` beside `RUN_FAILED` when the poses
differ) after the trap has written the manifest; a block that dies without its trap gets `RUN_FAILED` from `main.sh`.
The timer stops the machine `machine.grace_after_done_min` (45) after `WORK_DONE` or a failure marker. Then section 9.

## 0. On the Mac, before renting

**The one commit (`<COMMIT>`) sets two values in `config-targeted.yaml`**, both from the quote the owner says yes to:

1. `targeted.secondary`: `true` (the quote with the secondary, PLAN item 4) or `false` (primary only).
2. `machine.stop_hours`: the hours of the quote (section "Time"); section 2 arms the stop from it.

Two values are set already and are the lead's to confirm (see "Choices" below): `targeted.index_mode: eval` and
`targeted.transforms: train` (PLAN "targeted test, build choices", item 1). Nothing else is hand-edited.

    cd <MAIN>/$X/src
    for k in targeted.secondary machine.stop_hours targeted.index_mode targeted.transforms; do /opt/homebrew/bin/python3.11 stopa_measure.py value --config ../config-targeted.yaml --key $k; done   # refuses while any value is pending
    shasum -a 256 ../config-train.yaml                       # 9173522d5a84773d7be8fdf3048d807ac41d37982a72197c70cf3f3763367a02 (train_config_sha256)
    /private/tmp/claude-501/s/505337267111/scratchpad/venv-train/bin/python -m unittest test_targeted test_stopa test_train_m0 test_train_blocks
    cd .. && (cd results/train-split-v2-h20 && shasum -a 256 -c --quiet manifest.sha256) && shasum -a 256 results/targeted-sets-v1/steps.jsonl results/train-v1/runs/train/model.safetensors && echo INPUTS-OK
    vastai show user                                         # the HEAR Lab team account

Gated access with the saved token (stop A's section 0): VGGT-Omega and InteriorGS each answer 302 to a HEAD request
with the token. Tokens never go into the repo or a command line on the machine.

**Dry run on the Mac, 2026-12-10, command by command** (`test_targeted.TestBlocks` and `TestRefusalsAndSwitch`:
`TRAIN_DRY=1` walks `train_blocks/timer.sh` and then `targeted_blocks/main.sh` on a copy of `config-targeted.yaml`
with the two values set; every external command is logged, not run, and every python line the blocks log is parsed
with the called script's own argparse, `test_train_blocks.parse_with_real_parser`):

| Block | Command (as the blocks run it) | Mac check | Result |
|---|---|---|---|
| all | `bash -n` on the 7 files of `targeted_blocks/` | `TestBlocks.test_bash_n` | clean |
| all | no comment lines in `targeted_blocks/` | `test_no_comments_in_blocks` | none |
| timer | `train_blocks/timer.sh <RUN> <CREATED> <HOURS> <GRACE>` before anything else; refuses a pending or past stop | step order (`timer 2a`, `timer 2b` before `main block setup`); `test_train_blocks.TestRefusals` | armed first; refusals pass |
| setup | `train_blocks/setup.sh` (env_wnm, env_gn0, dl_wnm, dl_gn0, unchanged) | markers `ENV_*`, `DL_*`, `SETUP_ENVS_DONE` in the walk | pass |
| setup | conda inside the blocks: `cact`/`cdeact`/`cconda` (`set +u` around activate and install) | from `common.sh` (departure 1) | reused unchanged |
| setup_check | `stopa_measure.py value` on config-train.yaml and config-targeted.yaml (`val`, `tval`) | the walk reads every value | pass; committed file (pending) refuses: `SETUP_FAILED` (`test_committed_config_refuses_until_set`) |
| setup_check | `sha256sum -c` of config-train.yaml, the split, the 85 store lines, kept poses, sets, train-v1 files | logged (stub) | in order |
| setup_check | `python -m unittest test_stopa test_train_m0 test_targeted.TestRead test_targeted.TestMeasureHelpers` | module files exist | pass |
| data | `export_poses.py --step2-config ... --order heldout_ids.txt --n 85 --out $EXPORT` | parsed by its argparse | pass |
| data | `stopa_measure.py poses-check --ids heldout_ids.txt ...` | `build_parser` | pass |
| data | `convert_interiorgs_to_lerobot.py ... --num-workers 8` | not on the Mac (train-v1 ran the same line, `results/train-v1/env/convert.log`) | skipped, as test_train_blocks |
| data | `stopa_measure.py keys-check`, `preflight --ids-file heldout_ids.txt` | `build_parser` | pass |
| losses | `stopa_measure.py budget --config config-targeted.yaml --step losses --stop-at $STOP_AT` | `build_parser` | pass |
| losses | launcher `DRY_RUN=true` (as RUN-train 6a) | logged | in order |
| losses | `stopa_measure.py losses ... --weights model.safetensors --pick listed --steps-file steps.jsonl --index-mode eval --listed-transforms train --metadata metadata.json --conditions intact,swapped,off,feats_zeroed,t1_zeroed --out $O/targeted` | `build_parser`; arguments asserted | pass |
| losses | `targeted_read.py --losses ... --steps ... --config config-targeted.yaml --m0-losses ... --m0-beside ... --out ... --summary ...` | its `build_parser` | pass |
| actions | `budget --step actions`, then `stopa_measure.py actions ... --set decision --conditions intact,swapped --action-normalization action_normalization.json ...`, then `targeted_read.py ... --actions` | `build_parser` | pass; with `secondary: false` none of these runs (`test_secondary_off_skips_the_actions`) |
| finish | `make_manifest.py $O` | its argparse | pass |
| main | start block argument; unknown block refused; start at `losses` | `test_start_block_and_failed_marker` | pass |

Paths are pinned in `train_blocks/vars.sh` (machine) and `targeted_blocks/vars.sh` (`TCFG`, `TOUT`, `TACT`); the
interpreters on the machine are the two conda environments of train-v1 (`$MF/envs/wnm_3d`, `$GMC/envs/bae`).

Unit tests, 2026-12-10, `/private/tmp/claude-501/s/505337267111/scratchpad/venv-train/bin/python -m unittest discover`
in `src/`: "Ran 303 tests", "FAILED (errors=19)". The 19 errors are the same 19 on a clean copy of the commit before
this work (276 tests, the same 19): the venv has no scipy and no msgpack (stop C noise, stop D, stop E, closed-loop
tests) and `torch.utils.checkpoint` is not imported in one stop A test. `test_targeted` alone: "Ran 27 tests", "OK" (re-run after the review fixes, 2026-12-10).

## 1. Machine

`<offer>`: one A100 SXM4 80 GB (the training run's model; PLAN item 2: a different model is named before any result is
read), at least 32 cores, reliability at least 0.99, 200 GB disk (as train-v1; "Disk" below). Image and commands as
RUN-train.md section 1, run name `targeted-v1`. The quote states the hourly price with the disk, the download price
times "Download" below, and the hours from "Time"; those hours are `machine.stop_hours`.

## 2. The stop timer first (before any other upload and before the token)

    CREATED=$(date +%s)          # on the Mac, right after `vastai create instance` returned: <CREATED>
    cd <MAIN>
    HOURS=$(/opt/homebrew/bin/python3.11 $X/src/stopa_measure.py value --config $X/config-targeted.yaml --key machine.stop_hours)   # refuses while pending
    GRACE_S=$(( $(/opt/homebrew/bin/python3.11 $X/src/stopa_measure.py value --config $X/config-targeted.yaml --key machine.grace_after_done_min) * 60 ))
    ssh -p <port> root@<host> mkdir -p /workspace/tr/repo
    git archive --format=tar <COMMIT> $X/src/train_blocks | ssh -p <port> root@<host> 'tar -x -C /workspace/tr/repo'
    ssh -p <port> root@<host> bash $TRB/timer.sh targeted-v1 $CREATED $HOURS $GRACE_S

`timer.sh` is the training run's, unchanged (RUN-train.md section 2): it refuses a stop that is pending, not positive
or already past, writes `/workspace/tr/stop_at`, installs the vastai CLI, and starts `endstep.sh`, which stops the
instance at the hard stop or 45 min after `WORK_DONE` or any `*_FAILED`, unless the Mac holds `$O/COPYING`. **If
timer.sh fails, the lead destroys the instance at once.**

## 3. Upload

**3a, before setup** (small): the code of one commit, the id lists, the step lists, train-v1's small files, stop D's
kept poses, the token; then the chain.

    cd <MAIN> && git archive --format=tar <COMMIT> hear-lab/src $X hear-lab/experiments/2026-11-26-step2-audio-check \
      hear-lab/experiments/2026-12-03-encoder-check hear-lab/experiments/2026-11-29-midasheng-spatial-bringup \
      hear-lab/experiments/2026-11-29-scene-generator hear-lab/experiments/2026-12-01-scored-run-10s \
      hear-lab/experiments/2026-11-20-route-a-checks | ssh -p <port> root@<host> 'tar -x -C /workspace/tr/repo'
    cd <MAIN>/$X
    R=/workspace/tr/repo/$X/results
    rsync -av --exclude store --exclude manifest.sha256 --exclude counts.json -e "ssh -p <port>" results/train-inputs-v2/ root@<host>:$R/train-inputs-v2/
    rsync -av --exclude manifest.sha256 --exclude counts.json -e "ssh -p <port>" results/train-split-v2-h20/ root@<host>:$R/train-split-v2-h20/
    rsync -av --exclude manifest.sha256 --exclude counts.json -e "ssh -p <port>" results/targeted-sets-v1/ root@<host>:$R/targeted-sets-v1/
    ssh -p <port> root@<host> mkdir -p $R/train-v1/m0 $R/train-v1/runs/train/experiment_cfg $R/train-inputs-v2/store
    rsync -av -e "ssh -p <port>" results/train-v1/m0/losses.jsonl root@<host>:$R/train-v1/m0/
    rsync -av -e "ssh -p <port>" results/train-v1/runs/train/experiment_cfg/metadata.json root@<host>:$R/train-v1/runs/train/experiment_cfg/
    rsync -av -e "ssh -p <port>" results/train-v1/runs/train/action_normalization.json root@<host>:$R/train-v1/runs/train/
    rsync -av -e "ssh -p <port>" results/stopd-v1/export/poses/ root@<host>:/workspace/tr/inputs/stopd/export/poses/
    ssh -p <port> root@<host> 'umask 077 && cat > /dev/shm/hft' < ~/.cache/huggingface/token    # tmpfs only; setup deletes it
    ssh -p <port> root@<host> "nohup bash $TGB/main.sh > /workspace/tr/out/targeted-v1/blocks/main.log 2>&1 < /dev/null &"

`available_ids.txt` of train-inputs-v2 goes up because the reused `dl_gn0.sh` reads it (the scenes of all 462 ids).

**3b, while setup runs: the store of the 85 held-out ids** (272,496,810 bytes, the sum of the 85 files on the Mac),
then the marker `setup_check` waits for. Timed, so the weights' arrival can be predicted:

    date -u; rsync -av --stats --files-from=<(sed 's/$/.npz/' results/train-split-v2-h20/heldout_ids.txt) -e "ssh -p <port>" results/train-inputs-v2/store/ root@<host>:$R/train-inputs-v2/store/; date -u
    ssh -p <port> root@<host> touch /workspace/tr/UPLOAD_DONE

**3c, right after 3b: the weights** (1,252,389,288 bytes), then the marker the losses block waits for. **Risk:** the
Mac's upload was measured at about 0.5 MB/s with drops (`2026-12-01-scored-run-10s/LOG.md`: 1.8 GB in about 76 min,
two dropped links); at that rate this file takes about 42 min. If the link drops, run the same rsync again
(`--partial` keeps what arrived). The losses block does not start before `WEIGHTS_DONE` and checks the file's sha256
first, so a partial file cannot be measured.

    date -u; rsync -av --partial --stats -e "ssh -p <port>" results/train-v1/runs/train/model.safetensors root@<host>:$R/train-v1/runs/train/; date -u
    ssh -p <port> root@<host> touch /workspace/tr/WEIGHTS_DONE

## 4. Setup (blocks `setup` and `setup_check`)

`setup` is `train_blocks/setup.sh` unchanged (RUN-train.md section 4: both environments side by side with train-v1's
pins and departure-1 fixes, the downloads, the token dropped); the same "not re-runnable" and Hugging Face 429
recovery apply, with `$TGB/main.sh setup_check` as the restart. It downloads the scenes of all 462 ids (72 scenes),
not only the 14 held-out ones, because the reused `dl_gn0.sh` reads train-inputs-v2's list (its 4f took 3.4 min in
train-v1, `steps.log` 21:45:49Z to 21:49:10Z).

`setup_check` (ours): the token absent; on record in `steps.log` the split, the held-out ids' sha256 (85 ids), the
steps file's, the weights', config-train.yaml's, the index mode, transforms, conditions and the secondary switch;
config-train.yaml's sha256 equal to `train_config_sha256`; after `UPLOAD_DONE` the split against its committed
manifest, the 85 store files against train-inputs-v2's committed manifest (exactly 85 lines, 85 files), stop D's kept
poses against its manifest, `steps.jsonl` and `m0_beside.jsonl` against targeted-sets-v1's manifest and the config,
train-v1's `m0/losses.jsonl`, `metadata.json` and `action_normalization.json` against train-v1's committed manifest
and the config; then the unit tests with real torch (`env/unit-tests.txt`). Look from the Mac about 25 minutes in:
`tail -5 $O/steps.log; ls $O/*_FAILED $O/*DONE`.

## 5. Data (block `data`, the 85 held-out ids only)

5: the held-out list (`train.heldout_ids_file` of config-train.yaml, split h20) against `train.heldout_ids_sha256`
and 85 distinct ids. 5a: Step 2's `export_poses.py` with videos for those 85 in that order (bae, GN0's root, stop D's
command), 85 pose files. 5b: `poses-check` field by field against stop D's kept files (`EXPORT_MISMATCH` on any
difference). 5c: WNM-3D's converter, paths only changed (route A check 2 step 5), `[DONE] episodes=85`; the dataset
keeps train-v1's folder name `data/interiorgs_lerobot_train` so the launcher's overrides are the same as M0's. 5d:
`keys-check` (each of the 85 converted once, none more) and `preflight --ids-file` on exactly these 85 ids (the new
switch: the config's train-id restriction would otherwise leave nothing to check).

## 6. Primary: the targeted losses and their reading (block `losses`)

6: a guard (`budget --step losses`: 180 min plus the 30 min reserve must fit before the stop, else `RUN_FAILED`
before any loss). 6a: waits for `WEIGHTS_DONE`, then the weights' sha256 against the config and train-v1's manifest.
6b: the released launcher's dry run (the overrides the measurement rebuilds, as RUN-train.md 6a). 6c, PLAN item 2:

    stopa_measure.py losses --config config-train.yaml ... --weights results/train-v1/runs/train/model.safetensors \
      --pick listed --steps-file results/targeted-sets-v1/steps.jsonl --index-mode eval --listed-transforms train \
      --metadata results/train-v1/runs/train/experiment_cfg/metadata.json \
      --conditions intact,swapped,off,feats_zeroed,t1_zeroed --out $O/targeted

`--pick listed` (new): each `(episode, step)` row of the steps file is mapped to its dataset index, the first index
whose `key_of` gives it, and any row without one is refused before the model loads (`listed_indices`); every row of
`losses.jsonl` carries its `set`. One noise draw per sample with the same noise and timestep in every condition
(`measure.seed` + index, M0's rule, `forward_cond` unchanged); the index is this run's converted dataset's, so a
sample's noise is not M0's (PLAN item 2). GPU use is logged to `$O/losses.nvidia-smi.csv`; a few minutes in, from the
Mac: `ssh ... bash $TRB/gpu_check.sh $O/losses.nvidia-smi.csv 50`.

6d, PLAN item 3, printed in `steps.log` before the result: `targeted_read.py` reads the decision set's intact minus
ears exchanged (action loss) in the PLAN's order with `train_m0.scene_bootstrap` (10,000 resamples, seed 20261207):
(1) the interval contains 0; (2) it lies above 0; (3) it lies below 0 but without the most influential sample (the
most negative difference when the mean is below 0) its upper end is at or above 0; (4) below 0 also without it, but
a leave-one-scene-out mean at or above 0; (5) otherwise, the only reading that lets the closed-loop evaluation be asked
for. Beside every reading: the per-scene means and how many are below 0, the median, the share of negative samples,
the largest sample's share of the summed difference. The control set is read by the same five steps, no consequence.
Beside, no bar: intact minus off, minus level-and-phase zeroed, minus encoder stream zeroed on both sets, and the
dynamics loss's intact minus swapped. M0's own beside samples (42 decision, 24 control) are read from
`results/train-v1/m0/losses.jsonl` joined to `m0_beside.jsonl` by episode and step, as M0 scored them. Output:
`$O/targeted/read.json` (with ids, local) and `summary.json` (ids removed; committed).

## 7. Secondary (block `actions`, only with `targeted.secondary: true`)

PLAN item 4, descriptive, no bar. A guard first (`budget --step actions`: 150 min plus the reserve; if it no longer
fits, the secondary is skipped with `ACTIONS_SKIPPED` and the run goes on to finish). Then, in a separate process so
the primary's outputs are already safe:

    stopa_measure.py actions --config config-train.yaml ... --weights ... --steps-file ... --set decision \
      --conditions intact,swapped --action-normalization results/train-v1/runs/train/action_normalization.json \
      --index-mode eval --listed-transforms train --metadata ... --out $O/actions

Per decision sample (544) and condition: the first action block of the release's inference path
(`Harness.action_block`, state reset), with the action head's own noise seed set to `measure.seed` + index for that
call and restored after (the release draws inference noise from the head's `seed`, not from torch's global seed: see
"Release code facts"); its 8 actions decoded to physical units with train-v1's `action_normalization.json`, their
summed dyaw; and the reference block (the dataset item's first 8 actions, decoded the same way) and its summed dyaw.
Then `targeted_read.py --actions`: the sign check (the reference's summed dyaw against the poses' net yaw over the
same 8 frames, `net_yaw_block1_deg` of the steps file, on decision samples with |net yaw| at least 5 degrees; at
least 95 % agreement, else "not readable"), and if readable the share of samples whose net yaw has the sign of the
source's side (left = azimuth above 0), intact and exchanged, with scene-bootstrap intervals, and their paired
difference. Output `$O/actions/read.json` and `summary.json`.

## 8. Finish (block `finish`)

Copies of both configs with their sha256 and of both `vars.sh`, the listing, the manifest (`make_manifest.py`),
`WORK_DONE`.

## 9. Copy-off and end

    ssh -p <port> root@<host> touch /workspace/tr/out/targeted-v1/COPYING
    rsync -av -e "ssh -p <port>" root@<host>:/workspace/tr/out/targeted-v1/ <MAIN>/$X/results/targeted-v1/
    cd <MAIN>/$X && /opt/homebrew/bin/python3.11 ../2026-11-26-step2-audio-check/src/make_manifest.py results/targeted-v1 --check
    ssh -p <port> root@<host> 'ls ~/.cache/huggingface/token /dev/shm/hft; rm -f /workspace/tr/out/targeted-v1/COPYING'   # both absent

Nothing large is produced on the machine (the run folder holds logs, json and the GPU csv; the uploaded weights live
under the repo copy and are not copied back). "differs" or "not listed" only for `steps.log`, the last block's log and
`WORK_DONE`. If the machine stopped itself, `vastai start instance <id>` first. Then the lead: `vastai show user`,
`echo y | vastai destroy instance <id>`, `vastai show instances`, the ledger row and the LOG entry. Committed after a
scan for ids: `targeted-v1/manifest.sha256`, `targeted-v1/targeted/summary.json`, `targeted-v1/actions/summary.json`
(un-ignored by name in `results/.gitignore`, which lets only one folder level through by pattern); never `losses.jsonl`,
`read.json` or `actions.jsonl` (ids).

## Release code facts (WNM-3D 7fe2d5f; the local partial copy `/private/tmp/claude-501/s/638720628580/scratchpad/wnm3d-code/WNM-3D`)

- **dyaw, units and channel:** the training run's `runs/train/action_normalization.json` (written by the release's
  trainer in train-v1): channel order `dx_m, dy_m, dyaw_rad`, q99 normalisation, `nav_action_scale` 4.0, decode
  `delta = (((a + 1) / 2) (q99 - q01) + q01) / nav_action_scale`; so dyaw is in radians per action step, after the
  scale. The server says the same: `scripts/inference/wnm_3d_server.py:21-22` ("action.nav_delta: (8, 3) physical
  [dx, dy, dyaw]") and `:277` (physical = scaled / nav_action_scale); the first block only is executed
  (`:508-513`); `gammanav/vln/model/wnm_3d/inference_policy.py:133-138` undoes the normalisation.
- **How nav_delta is built:** by the dataset class `gammanav.vln.data.dataset.lerobot_sharded.ShardedLeRobotSingleActionChunkDatasetInteriorGS`
  (train-v1 `experiment_cfg/conf.yaml`: `nav_action_scale: 4.0`, `nav_smooth_window: 7`, `nav_smooth_passes: 2`)
  from the converted camera extrinsics. **That file is not in the local copy**, so the sign of dyaw is not read from
  code here. What the converter gives it: headings `atan2(dy, dx)` of the path, unwrapped, in radians
  (`scripts/data/convert_interiorgs_to_lerobot.py:303-316`); camera-to-world columns [lateral, up, forward] with
  forward = (cos h, sin h, 0) (`:319-337`); or, when GN0's frame sidecars exist, the renderer's camera_to_world
  transposed to column vectors (`:340-366`, chosen at `:514-537`). The PLAN's sign check (item 4) is the test of the
  convention; a fetch of the dataset file from GitHub was refused by the permission check on 2026-12-10.
- **Inference noise:** `WANPolicyHead.__init__` sets `self.seed = 1140`
  (`gammanav/vln/model/wnm_3d/action_head/wan_flow_matching_action_tf.py:289`), and the inference path draws both the
  video and the action noise with it (`generate_noise`, `:1498-1501`; calls `:1826-1837`), so `torch.manual_seed` in
  `stopa_measure.action_block` does not change that noise. `actions` sets the head's `seed` to `measure.seed` +
  index for each call, as PLAN item 4 asks, and restores it. The block returned is `noisy_input_action[:, :8]`
  (`:2013-2017`).
- **Index to step:** `gammanav/vln/data/dataset/lerobot.py:779-848`: in training mode a sample is a hash of
  (epoch, index, seed); with `training: false` index i is `all_steps[i]` (every step once; `__len__` `:866-875`);
  the mixture also sets its transforms to train or eval mode (`:658-663`).
- **Normalisation statistics:** the dataset is built with `compute_statistics: true` (conf.yaml), and the mixture
  merges each dataset's metadata into its transforms (`lerobot.py:1103-1127`). A dataset of the 85 held-out ids would
  compute its own action statistics; train-v1's were computed on all 462 (`experiment_cfg/metadata.json`).

## Choices made here and differences from M0 (the lead's to confirm before the quote)

1. **Index mode `eval`, transforms `train`** (the lead's instruction; transforms set to `train` by the PLAN's build choices, item 1, so a sample's inputs are built as M0's were): the mixture is built with `training: false`, so each listed step
   has exactly one index and the noise seed is `measure.seed` + that index. This also puts the release's transforms in
   eval mode. M0 ran in training mode, whose transforms include `VideoCrop` (mode random) and `VideoColorJitter`
   (conf.yaml); whether eval mode turns these off is in the transform code, which is not in the local copy. So the
   video input of a sample can differ from what M0's protocol would give it. `targeted.transforms: train` keeps the
   eval index map with training-mode transforms; `targeted.index_mode: train` uses M0's sampler (first index within
   `--max-scan`) for both.
2. **train-v1's normalisation applied** (`--metadata`): the 85-id dataset's own statistics would rescale the action
   targets and the model's action space against training; the run sets train-v1's `metadata.json` on the transforms
   and records both sets of statistics and whether they are equal (`losses_summary.json`, `listed.metadata`).
3. **Scenes:** setup downloads all 72 scenes (the training run's `dl_gn0.sh` unchanged) rather than the 14 held out.

## Time (each figure names its measured run; sums and scalings are `speculative`)

| Part | Figure | Source |
|---|---|---|
| Create to timer armed | 1.8 min | train-v1: created 21:19:45Z (LOG 2026-12-07/08), `timer armed` 21:21:34Z (`steps.log`) |
| Setup (both environments, downloads, setup_check) | 15.8 min | train-v1 `steps.log` 21:33:37Z to 21:49:27Z (second attempt) |
| Pose export, 85 ids | about 11.8 min, `speculative` | train-v1 export of 462 ids 21:49:28Z to 22:53:46Z (64.3 min), scaled by 85/462 |
| Poses check, converter, keys, preflight | at most 1.1 min, `speculative` | train-v1 22:53:46Z to 22:54:49Z for 462 ids |
| Store upload (0.27 GB) | 5.9 to 9.1 min, `speculative` | 0.5 MB/s (scored-run-10s LOG) to 0.78 MB/s (train-v1: 1,284,186,012 bytes arrived between 21:21:34Z and 21:49:12Z, a lower bound on its speed) |
| Weights upload (1.25 GB) | 27 to 42 min, `speculative`; more if the link drops | the same two rates |
| Losses: 752 samples x 5 conditions = 3,760 forwards | about 152 min (2.5 h), `speculative` | M0: 1,700 forwards 14:06:44Z to 15:15:14Z (68.5 min, with the model build, weights load and a 20.1 s scan), scaled by 3,760/1,700 |
| Reading, finish | under 1 min | train-v1 finish 15:15:14Z to 15:15:19Z; the bootstrap is seconds on the Mac |
| Secondary: 544 samples x 2 blocks = 1,088 calls | 40 to 141 min plus about 3 min build, `speculative` (unmeasured at batch 1) | the release's inference call at batch 2 took 20.96 s (first), 7.75 s, 4.40 s (train-v1 `blocks/recheck.log`) and 19.88, 7.65, 4.51 s (stopa-v1 `blocks/measure.log`); range taken as 2.2 s (half the fastest batch-2 call) to 7.75 s per call; model build 144 s (stopa-v1, RUN-train "Time") |
| Copy-off and destroy | about 5 min, `speculative` | train-v1 copied 1.26 GB in 2.4 min; this run's folder is small |

The losses block can start when both the data block (about 31 min after create) and the weights (about 35 to 53 min
after create at the two rates, store first) are there. **Primary only: about 3.2 to 3.5 h from create**
(`speculative`); a stop of 5 h leaves the losses guard (180 + 30 min at about 0.9 h) room. **With the secondary:
about 3.9 to 5.9 h from create** (`speculative`); the secondary's guard (150 + 30 min) needs a stop of at least about
6.4 h to run at all; 7 h would be the matching stop. A slower upload or dropped links move everything later by the
same amount.

## Disk (200 GB, as train-v1)

Checkpoints about 48.8 GiB (stopa-v1 `env/checkpoint_sizes.txt`, as RUN-train); the two environments, not measured
(train-v1's `df` was read before setup only: 4.7 GB used); the 72 scenes about 2.9 GB (`speculative`, RUN-train);
videos about 0.18 GB and the converted data about 0.13 GB (`speculative`: train-v1 `env/data-sizes.txt`, 982 MB and
688 MB for 462 ids, scaled by 85/462); the store 0.27 GB, the weights 1.25 GB, kept poses 0.05 GB (the Mac's files).
Known parts about 54 GB; 200 GB leaves room for the unmeasured ones.

## Download (for the quote)

About 77 GB: train-v1's invoice counted 76.9 GB of download (LOG 2026-12-08) with the same environments, checkpoints
and 72 scenes; that run also re-ran part of setup after its first failure, so this is more likely high than low
(`speculative`). Upload from the Mac about 1.6 GB (store 0.27, weights 1.25, poses 0.05, code and small files).
