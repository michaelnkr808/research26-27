#!/bin/bash
BLOCK=gate KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../trainfs1_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
is_dagger_cfg
cact $MF wnm_3d
cd $X/src
STEPS=$(tval targeted.steps_file --path)
CONDS=intact,swapped
step "dry run of the released launcher with the two overrides (the configuration the measurement rebuilds)"
need_dir $WNM
( cd $WNM && source $TB/launch_env.sh && ext env DRY_RUN=true PER_DEVICE_BS=1 MAX_STEPS=60 OUTPUT_DIR=$O/runs/dryrun-targeted bash scripts/train/wnm_3d_stage2.sh ${HYDRA_EXTRA[@]+"${HYDRA_EXTRA[@]}"} ) > $TDRY 2>&1
chk grep -q "interiorgs_data_root=data/$DATA_NAME" $TDRY
python $FS1PY composed --wnm3d-root $WNM --dry-run-log $TDRY --config $CFG --out $O/instruction_targeted.json | tee -a $O/steps.log
step "the decision-step losses of the new weights, intact and ears exchanged only (the three conditions that are only reported are left out, PLAN amendment 2026-12-24 item 7)"
python stopa_measure.py losses --config $CFG --wnm3d-root $WNM --dry-run-log $TDRY --audio-dir $STORE --weights $FWTS --pick listed --steps-file $STEPS \
  --index-mode $(tval targeted.index_mode) --listed-transforms $(tval targeted.transforms) --metadata $FMETA --conditions $CONDS --out $TOUT
made targeted --out $TOUT --fs1 $X/results/train-fs1/targeted --run $O/runs/train --conditions $CONDS
fs1py summary --summary $TOUT/losses_summary.json --config $CFG | tee -a $O/steps.log
real targeted_read.py --losses $TOUT/losses.jsonl --steps $STEPS --config $TCFG --conditions $CONDS --out $TOUT/read.json --summary $TOUT/summary.json | tee -a $O/steps.log
step "the decision-step gate. RULE (item 6): reading $(cval gate.reading) again (PLAN 2026-12-10 item 3), else no closed-loop run is asked for"
rc=0; real dagger_read.py gate --config $CHK --targeted $TOUT/read.json --losses $TOUT --weights $(cat $NEWSHA) --out $O/gate.json > $O/gate.log 2>&1 || rc=$?
step "$(tail -n 1 $O/gate.log)"
case $rc in 0|5) ;; *) false ;; esac
touch $O/GATE_DONE
