#!/bin/bash
BLOCK=guard KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
cact $MF wnm_3d
cd $X/src
MAXS=$(val train.max_steps)
step "guard. RULE (PLAN amendment 2026-12-12 F5): $MAXS steps at $TIMED_RUN's median + the M0 budget + the targeted data budget ($FS1_TDATA_BUDGET_MIN min) + the targeted losses' and the secondary's budgets + the reserve must fit before the stop, else training is not started"
grc=0; python $FS1PY guard --config $CFG --targeted-config $TCFG --fits $O/fits.json --run $TIMED_RUN --plus-steps $MAXS --tdata-min $FS1_TDATA_BUDGET_MIN --stop-at $STOP_AT > $O/fs1_guard.txt 2>&1 || grc=$?
cat $O/fs1_guard.txt >> $O/steps.log
[ $grc -eq 0 ] || { step "TIME: training, M0 and the targeted test do not fit before the stop (fs1_guard.txt): not started"; false; }
touch $O/GUARD_PASSED; step "guard passed"
