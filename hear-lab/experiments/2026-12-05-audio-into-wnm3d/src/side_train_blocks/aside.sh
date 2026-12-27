#!/bin/bash
BLOCK=aside KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/head.sh"
is_side_cfg
cact $MF wnm_3d
cd $X/src
python side_train.py aside --trained $O/trained.json --run $O/runs/train --root $O --out $O/env/weights.sha256 | tee -a $O/steps.log
touch $O/ASIDE_DONE; step "the weights are set aside: they can be copied off from now on, whatever the gate does"
