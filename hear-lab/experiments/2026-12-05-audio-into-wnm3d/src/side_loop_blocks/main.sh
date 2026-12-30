#!/bin/bash
BLOCK=main KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/head.sh"
BLOCKS="setup loopenv starts check recheck plumbing drive finish"
done_marker() {
  case $1 in
    setup) echo SETUP_ENVS_DONE ;; loopenv) echo LOOPENV_DONE ;; starts) echo STARTS_DONE ;; check) echo CHECK_DONE ;; recheck) echo RECHECK_DONE ;;
    plumbing) echo PLUMBING_DONE ;; drive) echo DRIVE_DONE ;; finish) echo WORK_DONE ;;
  esac
}
script_of() {
  case $1 in
    setup) echo $TB/setup.sh ;;
    loopenv) echo $X/src/loop_blocks/loopenv.sh ;;
    *) echo $B/$1.sh ;;
  esac
}
source $TB/chain.sh
is_loop_cfg
nothing_pending $CFG
run_chain "${1:-setup}"
