#!/bin/bash
export TRAIN_CFG_NAME=config-train-fs1.yaml
BLOCK=main KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
export WNM_OVERRIDES_FILE=$OVR
BLOCKS="setup setup_check fs1_check data recheck instr_pre guard train instr_post m0 aside tdata tlosses tactions finish"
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
source $TB/chain.sh
run_chain "${1:-setup}"
