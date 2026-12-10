#!/bin/bash
BLOCK=finish KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
cp $CFG $O/env/config-train.yaml.txt
cp $TCFG $O/env/config-targeted.yaml.txt
sha256sum $CFG $TCFG > $O/env/configs.sha256
cp $TB/vars.sh $O/env/train-vars.sh.txt
cp $B/vars.sh $O/env/targeted-vars.sh.txt
ls -la $O $O/targeted > $O/listing.txt 2>&1 || true
python3 $S2/src/make_manifest.py $O
touch $O/WORK_DONE; step "work done (the timer stops the machine after the grace unless the Mac holds COPYING)"
