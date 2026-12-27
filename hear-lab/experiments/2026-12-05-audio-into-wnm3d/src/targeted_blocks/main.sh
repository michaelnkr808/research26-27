#!/bin/bash
BLOCK=main KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
BLOCKS="setup setup_check data losses actions finish"
done_marker() {
  case $1 in
    setup) echo SETUP_ENVS_DONE ;; setup_check) echo SETUP_DONE ;; data) echo DATA_DONE ;; losses) echo LOSSES_DONE ;;
    actions) echo ACTIONS_DONE ;; finish) echo WORK_DONE ;;
  esac
}
script_of() { if [ "$1" = setup ]; then echo $TB/setup.sh; else echo $B/$1.sh; fi; }
source $TB/chain.sh
run_chain "${1:-setup}"
