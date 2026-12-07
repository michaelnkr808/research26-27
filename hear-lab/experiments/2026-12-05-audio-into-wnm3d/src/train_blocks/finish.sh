#!/bin/bash
# Section 9 (machine part): configuration copy and hash, listings, the manifest, WORK_DONE (the timer stops the machine
# machine.grace_after_done_min after it unless the Mac holds COPYING).
BLOCK=finish KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cp $CFG $O/env/config-train.yaml.txt
sha256sum $CFG > $O/env/config-train.sha256
cp $B/vars.sh $O/env/train-vars.sh.txt
ls -la $O/runs > $O/runs_listing.txt
find $O/runs \( -name '*.safetensors' -o -name 'global_step*' \) | sort > $O/weights_on_machine.txt
python3 $S2/src/make_manifest.py $O
touch $O/WORK_DONE; step "work done (the timer stops the machine after the grace unless the Mac holds COPYING)"
