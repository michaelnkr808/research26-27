#!/bin/bash
G=$1
BLOCK=$G KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../trainfs1_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
cact $MF wnm_3d
cd $X/src
STEPS="--step after_training --step heldout_data --step gate --step rooms_after --step finish"
case $G in collect_guard) STEPS="--step collection --step collection_check $STEPS" ;; train_guard) ;; *) echo "usage: guard.sh collect_guard|train_guard"; exit 2 ;; esac
MAXS=$(val train.max_steps)
step "time. RULE: what is left to the end of A1 (without check B), with $MAXS training steps at $TIMED_RUN's median, and the reserve must fit before the stop; else the run ends here"
made fits --out $O/fits.json
rc=0; real stopa_measure.py budget --config $CHK $STEPS --plus-steps $MAXS --fits $O/fits.json --run $TIMED_RUN --stop-at $STOP_AT > $O/$G.txt 2>&1 || rc=$?
LINE=$(tail -n 1 $O/$G.txt)
case $rc in
  0) step "$LINE" ;;
  1) case "$LINE" in SKIP*) end_here "TIME: $LINE" ;; *) step "$LINE"; false ;; esac ;;
  *) step "$LINE"; false ;;
esac
if [ $G = collect_guard ]; then touch $O/COLLECT_GUARD_DONE; else touch $O/TRAIN_GUARD_DONE; fi
