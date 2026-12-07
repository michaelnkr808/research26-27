#!/bin/bash
# The whole run on the machine, in order (RUN-train.md sections 4 to 9). Started by the Mac after section 3a:
#   nohup bash $B/main.sh [start block] > $O/blocks/main.log 2>&1 < /dev/null &
# The optional start block (one of BLOCKS) resumes the chain there after a recovery (section 4: a Hugging Face 429).
# Each block has its own log, trap and markers; a block counts as done only with exit 0 AND its done marker. If a block
# fails without writing a *_FAILED marker (a death that skips its trap, e.g. an unbound variable under set -u), main
# writes RUN_FAILED, so the timer never waits for the hard stop.
BLOCK=main KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
BLOCKS="setup setup_check data recheck train m0 finish"
START=${1:-setup}
case " $BLOCKS " in *" $START "*) ;; *) step "unknown start block '$START' (one of: $BLOCKS)"; exit 2 ;; esac
if ls $O/*_FAILED >/dev/null 2>&1; then
  step "a *_FAILED marker exists ($(ls $O/*_FAILED | xargs -n1 basename | tr '\n' ' ')): read it, remove it, then start again"; exit 2
fi
done_marker() {   # what each block leaves when it ends well; exit 0 alone does not count (bash 3.2 exits 0 on an
  case $1 in       # unbound variable when an EXIT trap runs, the Mac test found)
    setup) echo SETUP_ENVS_DONE ;; setup_check) echo SETUP_DONE ;; data) echo DATA_DONE ;; recheck) echo RECHECK_DONE ;;
    train) echo TRAIN_DONE ;; m0) echo M0_DONE ;; finish) echo WORK_DONE ;;
  esac
}
run_block() {
  local mk; mk=$(done_marker $1); rm -f $O/$mk
  step "block $1"
  bash $B/$1.sh > $O/blocks/$1.log 2>&1 || return $?
  [ -f $O/$mk ] || { step "block $1 ended without $mk"; return 99; }
}
go=0
for b in $BLOCKS; do
  [ "$b" = "$START" ] && go=1
  [ $go = 1 ] || continue
  run_block $b || {
    rc=$?
    ls $O/*_FAILED >/dev/null 2>&1 || { touch $O/RUN_FAILED; step "block $b exited $rc without a marker: RUN_FAILED written"; }
    step "block $b failed (exit $rc): see blocks/$b.log and the *_FAILED marker; chain stopped"; exit 1
  }
done
step "chain done"
