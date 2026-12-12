#!/bin/bash
BLOCK=aside KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
cact $MF wnm_3d
cd $X/src
step "M0's measure configuration carried the two overrides (m0/losses_summary.json)"
python $FS1PY summary --summary $O/m0/losses_summary.json --config $CFG | tee -a $O/steps.log
chk test -f $O/M0_DONE
sha256sum $FM0 > $FM0SHA
step "M0 beside: train-fs1's own M0 losses, sha256 taken after M0_DONE: $(cut -d' ' -f1 $FM0SHA)"
bc=0; python $FS1PY beside-check --m0-losses $FM0 --beside $(tval targeted.m0_beside_file --path) > $O/beside_check.txt 2>&1 || bc=$?
cat $O/beside_check.txt >> $O/steps.log
case $bc in
  0) touch $O/M0_BESIDE_OK ;;
  3) step "M0 beside: some beside samples are not in train-fs1's M0; the targeted readings run without the beside (no consequence)" ;;
  *) step "beside-check failed, exit $bc"; false ;;
esac
step "aside: the 462-id export, its converted dataset and the data block's reports moved aside, so targeted-v1's data block runs unchanged into the same names"
chk test ! -e $EXPORT_TRAIN
chk test ! -e $DATA_TRAIN
mkdir -p $DTR/env
ext mv $EXPORT $EXPORT_TRAIN
ext mv $DATA $DATA_TRAIN
ext mv $O/ids_check.json $O/poses_check.json $O/keys_check.json $O/preflight.json $O/DATA_DONE $DTR/
ext mv $O/env/convert.log $O/env/data-sizes.txt $DTR/env/
touch $O/ASIDE_DONE; step "aside done"
