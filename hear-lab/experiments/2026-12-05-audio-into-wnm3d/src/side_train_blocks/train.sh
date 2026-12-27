#!/bin/bash
BLOCK=side_train KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/head.sh"
is_side_cfg
for m in INPUTS_OK RECHECK_DONE INSTR_PRE_PASSED GUARD_DONE; do [ -f $O/$m ] || { step "$m is not there: no training"; false; }; done
[ ! -f $O/ENDED ] || { step "this run has ended: no training"; false; }
overrides_ok
place_folder $INPUTS/lerobot/train $DATA
export DATALOADER_PERSISTENT_WORKERS=false
step "the training draws half of every batch from the walks and half from train-fs1's routes, afresh in every pass (the release's persistent workers off: with them the second pass repeats the first)"
bash $TB/train.sh
