#!/bin/bash
BLOCK=check KIND=SETUP; source "$(dirname "${BASH_SOURCE[0]}")/head.sh"
is_loop_cfg
cd $X/src
step "5a the uploads: the lists and the weights must be the ones on record"
wait_upload $(val rental.upload_wait_min)
cact $MF bae
real side_loop_machine.py inputs --config $CFG --inputs $D --run-name "$(cat $TR/run_name)" --out $O/inputs.json 2>&1 | tee -a $O/steps.log
python dagger_machine.py upstream --config $CFG --wnm-root $WNM --gn0-root $GN0 2>&1 | tee -a $O/steps.log
real stope_instruction.py training-instruction --config $CFG --train-config $X/config-train-side.yaml > $O/env/training-instruction.txt 2>&1
real side_loop.py exp-config --base $GN0/configs/gn_bench/interiorgs/test_unseen.yaml --parquet $D/starts.parquet --out $D/exp-config.yaml
rc=0; real stope_ckpt.py compare --config $CFG --model-path $WNM/checkpoints/wnm_3d_stage3_release --out $O/env/checkpoint_compare.json > $O/env/checkpoint_compare.txt 2>&1 || rc=$?
if [ $rc -eq 9 ]; then touch $O/CHECKPOINT_DIFFERS; step "CHECKPOINT DIFFERS: the release folder builds differently from the trained run's files (env/checkpoint_compare.json)"; fi
[ $rc -eq 0 ]
( python -m unittest test_side_loop test_heading_2m test_stope test_side_loop_machine ) > $O/env/unit-tests.txt 2>&1
cdeact
cact $MF step2audio
host_check
step "S the scene check. RULE: the rooms of every start and of the plumbing check's ids must build the repaired mesh"
python stope_audio_service.py --config $CFG check-scenes --ids $D/available_ids.txt --scenes-root $SCENES --rlr-root $RLR --out $O/env/scenes_checked.json
made scenes --out $O/env/scenes_checked.json --ids $D/available_ids.txt
real dagger_machine.py scenes --checked $O/env/scenes_checked.json --ids $D/available_ids.txt 2>&1 | tee -a $O/steps.log
cdeact
touch $O/CHECK_DONE; step "the checks before the first pass are done"
