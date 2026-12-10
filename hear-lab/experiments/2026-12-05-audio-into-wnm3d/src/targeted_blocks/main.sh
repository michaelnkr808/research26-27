#!/bin/bash
BLOCK=main KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
BLOCKS="setup setup_check data losses actions finish"
START=${1:-setup}
case " $BLOCKS " in *" $START "*) ;; *) step "unknown start block '$START' (one of: $BLOCKS)"; exit 2 ;; esac
if ls $O/*_FAILED >/dev/null 2>&1; then
  step "a *_FAILED marker exists ($(ls $O/*_FAILED | xargs -n1 basename | tr '\n' ' ')): read it, remove it, then start again"; exit 2
fi
done_marker() {
  case $1 in
    setup) echo SETUP_ENVS_DONE ;; setup_check) echo SETUP_DONE ;; data) echo DATA_DONE ;; losses) echo LOSSES_DONE ;;
    actions) echo ACTIONS_DONE ;; finish) echo WORK_DONE ;;
  esac
}
script_of() { if [ "$1" = setup ]; then echo $TB/setup.sh; else echo $B/$1.sh; fi; }
run_block() {
  local mk; mk=$(done_marker $1); rm -f $O/$mk
  step "block $1"
  bash $(script_of $1) > $O/blocks/$1.log 2>&1 || return $?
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
