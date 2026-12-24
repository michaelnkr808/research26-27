#!/bin/bash
BLOCK=trained KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../trainfs1_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
is_dagger_cfg
cact $MF wnm_3d
cd $X/src
step "after training. RULE: the run drew from both sources with equal chance per start, and saved train-fs1's action statistics"
python dagger_machine.py trained --run $O/runs/train --collection $O/collection.json --config $CFG --fs1 $FS1RUN --out $O/trained.json | tee -a $O/steps.log
sha256sum $FWTS $FMETA $FNORM > $O/env/dagger-weights.sha256
touch $O/TRAINED_OK
