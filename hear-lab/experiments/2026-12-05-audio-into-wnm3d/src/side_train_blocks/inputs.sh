#!/bin/bash
BLOCK=side_inputs KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/head.sh"
is_side_cfg
run_name_ok
rm -f $O/INPUTS_OK
cact $MF wnm_3d
cd $X/src
step "the gate's list of steps is the one counted for the plan (sha256)"
echo "$(tval targeted.steps_sha256)  $(tval targeted.steps_file --path)" | sha256sum -c --quiet
step "the training folder: a link to the converted walks and routes, every train id converted once, none more, each as long as its audio, no saved action statistics in it"
place_folder $INPUTS/lerobot/train $DATA
python stopa_measure.py keys-check --data-root $DATA --ids $(val train.train_ids_file --path) --out $O/keys_check.json | tee -a $O/steps.log
python stopa_measure.py preflight --config $CFG --audio-dir $STORE --data-root $DATA --out $O/preflight.json | tee -a $O/steps.log
step "what is read after the training: the held-out folder (one sample for the instruction's check) and the development walks with their audio (the gate)"
DEV=$(tval targeted.data_dir --path); IDS=$(tval targeted.episodes_file --path)
python stopa_measure.py keys-check --data-root $FS1_HELD_DATA --ids $(val train.heldout_ids_file --path) --out $O/heldout_keys_check.json | tee -a $O/steps.log
fs1py own-instruction --config $CFG --data-root $FS1_HELD_DATA --ids $(val train.heldout_ids_file --path) | tee -a $O/steps.log
python stopa_measure.py keys-check --data-root $DEV --ids $IDS --out $O/gate_keys_check.json | tee -a $O/steps.log
python stopa_measure.py preflight --config $CFG --audio-dir $STORE --data-root $DEV --ids-file $IDS --out $O/gate_preflight.json | tee -a $O/steps.log
fs1py overrides --config $CFG > $OVR
step "the overrides given to the trainer and to every measure: $(tr '\n' ' ' < $OVR)"
need_dir $WNM
( cd $WNM && source $TB/launch_env.sh && ext env DRY_RUN=true PER_DEVICE_BS=1 MAX_STEPS=60 OUTPUT_DIR=$O/runs/dryrun-inputs bash scripts/train/wnm_3d_stage2.sh ${HYDRA_EXTRA[@]+"${HYDRA_EXTRA[@]}"} ) > $O/dryrun-inputs.log 2>&1
python side_train.py composed --config $CFG --wnm3d-root $WNM --dry-run-log $O/dryrun-inputs.log --out $O/composed.json | tee -a $O/steps.log
touch $O/INPUTS_OK; step "inputs OK"
