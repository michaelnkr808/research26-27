#!/bin/bash
BLOCK=trained KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../trainfs1_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
is_dagger_cfg
cact $MF wnm_3d
cd $X/src
step "after training. RULE: the run drew from both sources with equal chance per start, afresh in every pass, and saved train-fs1's action statistics"
real dagger_machine.py trained --run $O/runs/train --collection $O/collection.json --config $CFG --fs1 $FS1RUN --sha-out $NEWSHA --out $O/trained.json | tee -a $O/steps.log
touch $O/TRAINED_OK
