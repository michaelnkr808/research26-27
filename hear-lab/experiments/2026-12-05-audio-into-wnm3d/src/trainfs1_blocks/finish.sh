#!/bin/bash
BLOCK=finish KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
cp $CFG $O/env/config-train-fs1.yaml.txt
cp $X/config-train.yaml $O/env/config-train.yaml.txt
cp $TCFG $O/env/config-targeted.yaml.txt
sha256sum $CFG $X/config-train.yaml $TCFG > $O/env/configs.sha256
cp $TB/vars.sh $O/env/train-vars.sh.txt
cp $TGB/vars.sh $O/env/targeted-vars.sh.txt
cp $B/vars.sh $O/env/trainfs1-vars.sh.txt
cp $OVR $O/env/overrides.txt
ls -la $O/runs > $O/runs_listing.txt
find $O/runs \( -name '*.safetensors' -o -name 'global_step*' \) | sort > $O/weights_on_machine.txt
python3 $S2/src/make_manifest.py $O
touch $O/WORK_DONE; step "work done (the timer stops the machine after the grace unless the Mac holds COPYING)"
