#!/bin/bash
export TRAIN_CFG_NAME=config-train-side.yaml FS1_CFG_NAME=config-train-side.yaml TRAIN_INPUTS_NAME=side-data-v1
BLOCK=side_inputs KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../trainfs1_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
is_side_cfg
rm -f $O/INPUTS_OK
step "the training folder: a link to the converted walks and routes, every train id converted once, none more, each as long as its audio, no saved action statistics in it"
place_folder $INPUTS/lerobot/train $DATA
cact $MF wnm_3d
cd $X/src
python stopa_measure.py keys-check --data-root $DATA --ids $(val train.train_ids_file --path) --out $O/keys_check.json
python stopa_measure.py preflight --config $CFG --audio-dir $STORE --data-root $DATA --out $O/preflight.json
sidepy overrides --config $CFG > $OVR
step "the overrides given to the trainer and to every measure: $(tr '\n' ' ' < $OVR)"
need_dir $WNM
( cd $WNM && export WNM_OVERRIDES_FILE=$OVR && source $TB/launch_env.sh && ext env DRY_RUN=true PER_DEVICE_BS=1 MAX_STEPS=60 OUTPUT_DIR=$O/runs/dryrun-inputs bash scripts/train/wnm_3d_stage2.sh ${HYDRA_EXTRA[@]+"${HYDRA_EXTRA[@]}"} ) > $O/dryrun-inputs.log 2>&1
python side_train.py composed --config $CFG --wnm3d-root $WNM --dry-run-log $O/dryrun-inputs.log --out $O/composed.json | tee -a $O/steps.log
touch $O/INPUTS_OK; step "inputs OK"
