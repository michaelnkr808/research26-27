#!/bin/bash
BLOCK=trained KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/head.sh"
is_side_cfg
cact $MF wnm_3d
cd $X/src
step "after training. RULE: half of every batch from the walks and half from the routes, afresh in every pass, and the action statistics from every training episode, as saved with the weights"
python side_train.py trained --config $CFG --run $O/runs/train --out $O/trained.json | tee -a $O/steps.log
touch $O/TRAINED_OK
