#!/bin/bash
export TRAIN_CFG_NAME=config-train-side.yaml FS1_CFG_NAME=config-train-side.yaml TRAIN_INPUTS_NAME=side-data-v1
BLOCK=side_gate KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../trainfs1_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
is_side_cfg
cact $MF wnm_3d
cd $X/src
STEPS=$(tval targeted.steps_file --path); DEV=$(tval targeted.data_dir --path); IDS=$(tval targeted.episodes_file --path); CONDS=$(tval targeted.conditions)
echo "$(tval targeted.steps_sha256)  $STEPS" | sha256sum -c --quiet
step "the weights and the action statistics are this training's own, by hash (trained.json)"
python side_train.py decode --trained $O/trained.json --run $O/runs/train | tee -a $O/steps.log
step "the development walks: each converted once, none more, and their audio in the store"
python stopa_measure.py keys-check --data-root $DEV --ids $IDS --out $O/gate_keys_check.json
python stopa_measure.py preflight --config $CFG --audio-dir $STORE --data-root $DEV --ids-file $IDS --out $O/gate_preflight.json
grc=0; python stopa_measure.py budget --config $TCFG --step losses --stop-at $STOP_AT > $O/losses_guard.txt 2>&1 || grc=$?
cat $O/losses_guard.txt >> $O/steps.log
[ $grc -eq 0 ] || { step "TIME: the gate's losses do not fit before the stop (losses_guard.txt): not started"; false; }
step "dry run of the released launcher with the two overrides (the configuration the measurement rebuilds)"
need_dir $WNM
( cd $WNM && export WNM_OVERRIDES_FILE=$OVR && source $TB/launch_env.sh && ext env DRY_RUN=true PER_DEVICE_BS=1 MAX_STEPS=60 OUTPUT_DIR=$O/runs/dryrun-targeted bash scripts/train/wnm_3d_stage2.sh ${HYDRA_EXTRA[@]+"${HYDRA_EXTRA[@]}"} ) > $TDRY 2>&1
python $FS1PY composed --wnm3d-root $WNM --dry-run-log $TDRY --config $CFG --out $O/instruction_targeted.json | tee -a $O/steps.log
step "the losses at the development walks' steps, conditions $CONDS, with the training's own action statistics"
python stopa_measure.py losses --config $CFG --wnm3d-root $WNM --dry-run-log $TDRY --audio-dir $STORE --data-root $DEV --weights $FWTS --pick listed --steps-file $STEPS \
  --index-mode $(tval targeted.index_mode) --listed-transforms $(tval targeted.transforms) --metadata $FMETA --conditions $CONDS --out $TOUT
python side_train.py decode --trained $O/trained.json --run $O/runs/train --summary $TOUT/losses_summary.json | tee -a $O/steps.log
python targeted_read.py --losses $TOUT/losses.jsonl --steps $STEPS --config $TCFG --out $TOUT/read.json --summary $TOUT/summary.json | tee -a $O/steps.log
touch $O/GATE_DONE
