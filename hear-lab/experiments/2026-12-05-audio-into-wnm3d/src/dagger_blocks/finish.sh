#!/bin/bash
BLOCK=finish KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../trainfs1_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
cp $CFG $CHK $ROOMS $TCFG $O/env/
if [ -f $A1CFG ]; then cp $A1CFG $O/env/; fi
cp $OVR $O/env/overrides.txt
cd $X/src
cact $MF wnm_3d
real dagger_machine.py outcome --out-dir $O | tee -a $O/steps.log
cdeact
ls -la $O/runs > $O/runs_listing.txt 2>&1 || true
python3 $S2/src/make_manifest.py $O
touch $O/WORK_DONE; step "work done (the timer stops the machine after the grace unless the Mac holds COPYING)"
