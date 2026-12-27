#!/bin/bash
BLOCK=side_gate KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/head.sh"
is_side_cfg
cact $MF wnm_3d
cd $X/src
rm -f $O/GATE_READ $O/gate.json
step "the gate. RULE (PLAN amendment 2026-12-26, the gate on the development walks): only reading 5 lets the driving test be asked for by default; a miss, too few steps or a failed measurement leaves the weights as they are and ends the run normally"
rc=0; bash $B/gate_read.sh > $O/blocks/gate_read.log 2>&1 || rc=$?
[ -f $O/GATE_READ ] || { touch $O/GATE_FAILED; real side_train.py reading --exit $rc --out $O/gate.json; }
step "$(cat $O/gate.txt)"
touch $O/GATE_DONE
