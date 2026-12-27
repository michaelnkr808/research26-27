#!/bin/bash
BLOCK=guard KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/head.sh"
is_side_cfg
cact $MF wnm_3d
cd $X/src
MAXS=$(val train.max_steps)
step "time. RULE: $MAXS training steps at $TIMED_RUN's median on this machine, the $(tval schedule.budgets_min.training_overrun) min it may run over that, the gate's $(tval schedule.budgets_min.losses) min and the reserve of $(tval schedule.reserve_min) min must fit before the stop; else there is no training and the run ends here"
fits_or_end guard --config $TCFG --step losses --step training_overrun --plus-steps $MAXS --fits $O/fits.json --run $TIMED_RUN
touch $O/GUARD_DONE
