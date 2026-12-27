#!/bin/bash
export TRAIN_CFG_NAME=config-train-side.yaml FS1_CFG_NAME=config-train-side.yaml TRAIN_INPUTS_NAME=side-data-v1
BLOCK=side_train KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../trainfs1_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
is_side_cfg
bash $B/inputs.sh
[ -f $O/INPUTS_OK ] || { step "the inputs' checks ended without a word: no training"; false; }
export WNM_OVERRIDES_FILE=$OVR DATALOADER_PERSISTENT_WORKERS=false
step "the training draws half of every batch from the walks and half from train-fs1's routes, afresh in every pass (the release's persistent workers off: with them the second pass repeats the first)"
bash $TB/train.sh
cact $MF wnm_3d
cd $X/src
python side_train.py trained --config $CFG --run $O/runs/train --out $O/trained.json | tee -a $O/steps.log
touch $O/TRAINED_OK
