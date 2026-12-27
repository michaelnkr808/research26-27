#!/bin/bash
BLOCK=main KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/head.sh"
BLOCKS="setup setup_check inputs recheck instr_pre guard train instr_post trained aside gate finish"
done_marker() {
  case $1 in
    setup) echo SETUP_ENVS_DONE ;; setup_check) echo SETUP_DONE ;; inputs) echo INPUTS_OK ;; recheck) echo RECHECK_DONE ;;
    instr_pre) echo INSTR_PRE_PASSED ;; guard) echo GUARD_DONE ;; train) echo TRAIN_DONE ;; instr_post) echo INSTR_POST_PASSED ;;
    trained) echo TRAINED_OK ;; aside) echo ASIDE_DONE ;; gate) echo GATE_DONE ;; finish) echo WORK_DONE ;;
  esac
}
script_of() {
  case $1 in
    setup|setup_check|recheck) echo $TB/$1.sh ;;
    instr_pre|instr_post) echo $SRC/trainfs1_blocks/$1.sh ;;
    *) echo $B/$1.sh ;;
  esac
}
source $TB/chain.sh
is_side_cfg
nothing_pending $CFG $TCFG
run_chain "${1:-setup}"
