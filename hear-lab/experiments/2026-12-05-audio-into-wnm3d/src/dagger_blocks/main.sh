#!/bin/bash
export TRAIN_CFG_NAME=config-train-dagger.yaml FS1_CFG_NAME=config-train-dagger.yaml
BLOCK=main KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../trainfs1_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
export WNM_OVERRIDES_FILE=$OVR
BLOCKS="setup setup_check loopenv dcheck a0 data recheck instr_pre collect_guard collect train_guard train instr_post trained aside tdata gate a1 openloop finish"
START=${1:-setup}
case " $BLOCKS " in *" $START "*) ;; *) step "unknown start block '$START' (one of: $BLOCKS)"; exit 2 ;; esac
if ls $O/*_FAILED >/dev/null 2>&1; then
  step "a *_FAILED marker exists ($(ls $O/*_FAILED | xargs -n1 basename | tr '\n' ' ')): read it, remove it, then start again"; exit 2
fi
if [ -f $O/ENDED ]; then step "this run has ended ($(cat $O/ENDED)); it is not started again"; exit 2; fi
unset STOPA_WINDOWS_DIR
done_marker() {
  case $1 in
    setup) echo SETUP_ENVS_DONE ;; setup_check) echo SETUP_DONE ;; loopenv) echo LOOPENV_DONE ;; dcheck) echo DCHECK_DONE ;;
    a0) echo A0_DONE ;; data|tdata) echo DATA_DONE ;; recheck) echo RECHECK_DONE ;; instr_pre) echo INSTR_PRE_PASSED ;;
    collect_guard) echo COLLECT_GUARD_DONE ;; collect) echo COLLECT_DONE ;; train_guard) echo TRAIN_GUARD_DONE ;; train) echo TRAIN_DONE ;;
    instr_post) echo INSTR_POST_PASSED ;; trained) echo TRAINED_OK ;; aside) echo ASIDE_DONE ;; gate) echo GATE_DONE ;; a1) echo A1_DONE ;;
    openloop) echo OPENLOOP_DONE ;; finish) echo WORK_DONE ;;
  esac
}
script_of() {
  case $1 in
    setup|setup_check|data|recheck|train) echo $TB/$1.sh ;;
    instr_pre|instr_post) echo $X/src/trainfs1_blocks/$1.sh ;;
    tdata) echo $TGB/data.sh ;;
    a0|a1) echo $B/rooms.sh $1 ;;
    collect_guard|train_guard) echo $B/guard.sh $1 ;;
    *) echo $B/$1.sh ;;
  esac
}
run_block() {
  local mk; mk=$(done_marker $1); rm -f $O/$mk
  step "block $1"
  if [ $1 = train ]; then
    STOPA_WINDOWS_DIR=$WIN bash $(script_of $1) > $O/blocks/$1.log 2>&1 || return $?
  else
    bash $(script_of $1) > $O/blocks/$1.log 2>&1 || return $?
  fi
  [ -f $O/$mk ] || { step "block $1 ended without $mk"; return 99; }
}
go=0
for b in $BLOCKS; do
  [ "$b" = "$START" ] && go=1
  [ $go = 1 ] || continue
  if [ -f $O/ENDED ] && [ $b != finish ]; then continue; fi
  run_block $b || {
    rc=$?
    ls $O/*_FAILED >/dev/null 2>&1 || { touch $O/RUN_FAILED; step "block $b exited $rc without a marker: RUN_FAILED written"; }
    step "block $b failed (exit $rc): see blocks/$b.log and the *_FAILED marker; chain stopped"; exit 1
  }
done
step "chain done"
