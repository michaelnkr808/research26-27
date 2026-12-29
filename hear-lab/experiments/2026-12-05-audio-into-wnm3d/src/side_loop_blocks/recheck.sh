#!/bin/bash
BLOCK=recheck KIND=RECHECK; source "$(dirname "${BASH_SOURCE[0]}")/head.sh"
is_loop_cfg
cd $X/src
N=$(val episodes.recheck_n)
step "RECHECK. RULE (R-E (a), PLAN amendment 2026-12-07; stop E's rules 1 and 2): the released model without (R) and with our untrained audio parts (Z0) on the plumbing check's $N ids; the run goes on only if Z0 finished all with 0 audio problems and equals R on every episode and field; R2 runs only to tell void from fail"
cact $MF bae
real stope_analyze.py --config $CFG init-run $O/recheck
cp $D/plumbing_ids.txt $O/recheck/ids.txt
recheck_pass loop_pass real $O/recheck $CFG $N $(cat $TR/commit) $AUDIO_ARGS
cdeact
[ -z "$RECHECK_SAYS" ] || { step "RECHECK FAILED: $RECHECK_SAYS"; false; }
touch $O/RECHECK_DONE; step "RECHECK PASSED"
