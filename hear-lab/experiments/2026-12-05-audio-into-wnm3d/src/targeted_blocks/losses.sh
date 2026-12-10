#!/bin/bash
BLOCK=losses KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
cact $MF wnm_3d
cd $X/src
W="--config $CFG --wnm3d-root $WNM --dry-run-log $O/dryrun.log --audio-dir $STORE"
CONDS=$(tval targeted.conditions); IMODE=$(tval targeted.index_mode); TMODE=$(tval targeted.transforms)
STEPS=$(tval targeted.steps_file --path); WTS=$(tval targeted.weights_file --path); META=$(tval targeted.metadata_file --path)
step "6a the weights (section 3c) against config-targeted.yaml"
until [ -f $TR/WEIGHTS_DONE ]; do sleep 30; done
step "6 guard: the losses' budget and the reserve must fit before the stop"
grc=0; python stopa_measure.py budget --config $TCFG --step losses --stop-at $STOP_AT > $O/losses_guard.txt 2>&1 || grc=$?
cat $O/losses_guard.txt >> $O/steps.log
[ $grc -eq 0 ] || { step "TIME: the targeted losses do not fit before the stop (losses_guard.txt): not started"; false; }
echo "$(tval targeted.weights_sha256)  $WTS" | sha256sum -c --quiet
( cd $X/results/train-v1 && awk '$3 == "runs/train/model.safetensors" {print $1 "  " $3}' manifest.sha256 | sha256sum -c --quiet ) > $O/env/weights-check.txt 2>&1
step "6b dry run of the released launcher (the overrides the measurement rebuilds; as RUN-train.md 6a)"
need_dir $WNM
( cd $WNM && source $TB/launch_env.sh && ext env DRY_RUN=true PER_DEVICE_BS=1 MAX_STEPS=60 OUTPUT_DIR=$O/runs/dryrun bash scripts/train/wnm_3d_stage2.sh ) > $O/dryrun.log 2>&1
chk grep -q "interiorgs_data_root=data/$DATA_NAME" $O/dryrun.log
start_bg nvidia-smi --query-gpu=$SMI_FIELDS --format=csv -l 1 > $O/losses.nvidia-smi.csv
SMI=${BGPIDS##* }
step "6c targeted losses: train-v1's final weights, the listed steps at their first dataset index (index mode $IMODE, transforms $TMODE, the training run's metadata applied), one noise draw per sample (seed + index), conditions $CONDS"
python stopa_measure.py losses $W --weights $WTS --pick listed --steps-file $STEPS --index-mode $IMODE --listed-transforms $TMODE --metadata $META --conditions $CONDS --out $TOUT
kill $SMI 2>/dev/null || true
step "6d reading. RULE (PLAN amendment 2026-12-10 item 3, decision set, intact minus ears exchanged, action loss, 95 % scene bootstrap, 10,000 resamples, seed 20261207): 1 the interval contains 0: no effect shown at decision steps; 2 above 0: the intact audio raises the action loss at decision steps; 3 below 0 but without the most influential sample its upper end is at or above 0: rests on one sample; 4 below without it but some leave-one-scene-out mean at or above 0: rests on one scene; 5 otherwise: at decision steps the model uses the sound's direction (open loop, held-out scenes of our run, which the released model trained on). Control set read the same way, no consequence"
python targeted_read.py --losses $TOUT/losses.jsonl --steps $STEPS --config $TCFG --m0-losses $(tval targeted.m0_losses_file --path) --m0-beside $(tval targeted.m0_beside_file --path) --out $TOUT/read.json --summary $TOUT/summary.json | tee -a $O/steps.log
touch $O/LOSSES_DONE; step "losses done"
