#!/bin/bash
BLOCK=drive KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/head.sh"
is_loop_cfg
cd $X/src
cact $MF bae
step "time. RULE: the three passes ($(val schedule.budgets_min.drive) min) and the reserve must fit before the stop, else the run ends here"
fits_or_end drive_guard --config $CFG --step drive
if [ -f $O/ENDED ]; then touch $O/DRIVE_DONE; exit 0; fi
step "THE DRIVE. RULE (PLAN amendments 2026-12-25, 2026-12-26 and 2026-12-30): every audible start until 2 m walked or 8 queries, intact, exchanged, off; the reading and its bar are side_loop.py read's"
real side_loop_machine.py frozen --starts $STARTS 2>&1 | tee -a $O/steps.log
export SIDE_STOP_AT=$STOP_AT GN0_ROOT=$GN0 SIDE_DRAWN=$D/ids.txt
if [ "$DRY" = 1 ]; then export SIDE_PY=${TRAIN_DRY_PY:?} SIDE_PASS=${LOOP_DRY_PASS:?}; fi
rc=0; bash $B/passes.sh $DRIVE $STARTS $CFG $(cat $TR/commit) -- $AUDIO_ARGS || rc=$?
cdeact
case $rc in
  0) grep -E '^(the .* reading:|reached 2 m|intact against|CLAIM)' $DRIVE/steps.log | tee -a $O/steps.log; cp $DRIVE/read.json $O/read.json ;;
  5|6|7) end_here "THE DRIVE IS NOT READ (exit $rc): $(grep ENDED $DRIVE/steps.log | tail -n 1 | cut -d' ' -f2-)" ;;
  *) step "passes.sh exited $rc"; false ;;
esac
touch $O/DRIVE_DONE
