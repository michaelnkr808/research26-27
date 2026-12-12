#!/bin/bash
export TRAIN_CFG_NAME=config-train-fs1.yaml
BLOCK=main KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
export WNM_OVERRIDES_FILE=$OVR
BLOCKS="setup setup_check fs1_check data recheck instr_pre guard train instr_post m0 aside tdata tlosses tactions finish"
START=${1:-setup}
case " $BLOCKS " in *" $START "*) ;; *) step "unknown start block '$START' (one of: $BLOCKS)"; exit 2 ;; esac
if ls $O/*_FAILED >/dev/null 2>&1; then
  step "a *_FAILED marker exists ($(ls $O/*_FAILED | xargs -n1 basename | tr '\n' ' ')): read it, remove it, then start again"; exit 2
fi
done_marker() {
  case $1 in
    setup) echo SETUP_ENVS_DONE ;; setup_check) echo SETUP_DONE ;; fs1_check) echo FS1_CHECK_DONE ;; data|tdata) echo DATA_DONE ;;
    recheck) echo RECHECK_DONE ;; instr_pre) echo INSTR_PRE_PASSED ;; guard) echo GUARD_PASSED ;; train) echo TRAIN_DONE ;;
    instr_post) echo INSTR_POST_PASSED ;; m0) echo M0_DONE ;; aside) echo ASIDE_DONE ;; tlosses) echo LOSSES_DONE ;;
    tactions) echo ACTIONS_DONE ;; finish) echo WORK_DONE ;;
  esac
}
script_of() {
  case $1 in
    setup|setup_check|data|recheck|train|m0) echo $TB/$1.sh ;;
    tdata) echo $TGB/data.sh ;;
    *) echo $B/$1.sh ;;
  esac
}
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
