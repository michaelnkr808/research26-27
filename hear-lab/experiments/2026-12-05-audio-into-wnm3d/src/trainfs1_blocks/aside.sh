#!/bin/bash
BLOCK=aside KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
cact $MF wnm_3d
cd $X/src
step "M0's measure configuration carried the two overrides (m0/losses_summary.json)"
python $FS1PY summary --summary $O/m0/losses_summary.json --config $CFG | tee -a $O/steps.log
step "aside: the 462-id export, its converted dataset and the data block's reports moved aside, so targeted-v1's data block runs unchanged into the same names"
chk test ! -e $EXPORT_TRAIN
chk test ! -e $DATA_TRAIN
mkdir -p $DTR/env
ext mv $EXPORT $EXPORT_TRAIN
ext mv $DATA $DATA_TRAIN
ext mv $O/ids_check.json $O/poses_check.json $O/keys_check.json $O/preflight.json $O/DATA_DONE $DTR/
ext mv $O/env/convert.log $O/env/data-sizes.txt $DTR/env/
touch $O/ASIDE_DONE; step "aside done"
