#!/bin/bash
BLOCK=tlosses KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
is_fs1_cfg
cact $MF wnm_3d
cd $X/src
W="--config $CFG --wnm3d-root $WNM --dry-run-log $TDRY --audio-dir $STORE"
CONDS=$(tval targeted.conditions); IMODE=$(tval targeted.index_mode); TMODE=$(tval targeted.transforms)
STEPS=$(tval targeted.steps_file --path)
step "6 guard: the losses' budget and the reserve must fit before the stop"
grc=0; python stopa_measure.py budget --config $TCFG --step losses --stop-at $STOP_AT > $O/losses_guard.txt 2>&1 || grc=$?
cat $O/losses_guard.txt >> $O/steps.log
[ $grc -eq 0 ] || { step "TIME: the targeted losses do not fit before the stop (losses_guard.txt): not started"; false; }
step "6a train-fs1's final weights, metadata and action normalisation on record (sha256), and whether the last two equal train-v1's"
sha256sum $FWTS $FMETA $FNORM > $O/env/fs1-weights.sha256
cat $O/env/fs1-weights.sha256 >> $O/steps.log
step "metadata as train-v1's: $(grep -c "^$(tval targeted.metadata_sha256) " $O/env/fs1-weights.sha256 || true); action normalisation as train-v1's: $(grep -c "^$(tval targeted.action_normalization_sha256) " $O/env/fs1-weights.sha256 || true)"
step "6b dry run of the released launcher with the two overrides (the configuration the measurement rebuilds)"
need_dir $WNM
( cd $WNM && source $TB/launch_env.sh && ext env DRY_RUN=true PER_DEVICE_BS=1 MAX_STEPS=60 OUTPUT_DIR=$O/runs/dryrun-targeted bash scripts/train/wnm_3d_stage2.sh ${HYDRA_EXTRA[@]+"${HYDRA_EXTRA[@]}"} ) > $TDRY 2>&1
chk grep -q "interiorgs_data_root=data/$DATA_NAME" $TDRY
step "check (iv). RULE (F1, check (iv)): the targeted measure's composed configuration has always_use_default_instruction true and default_instruction '$(fs1py sentence --config $CFG)' on all four WNM3DTransform nodes; else RUN_FAILED"
python $FS1PY composed --wnm3d-root $WNM --dry-run-log $TDRY --config $CFG --out $O/instruction_targeted.json | tee -a $O/steps.log
start_bg nvidia-smi --query-gpu=$SMI_FIELDS --format=csv -l 1 > $O/losses.nvidia-smi.csv
SMI=${BGPIDS##* }
step "6c targeted losses: train-fs1's final weights, the listed steps at their first dataset index (index mode $IMODE, transforms $TMODE, train-fs1's metadata applied), one noise draw per sample (seed + index), conditions $CONDS"
python stopa_measure.py losses $W --weights $FWTS --pick listed --steps-file $STEPS --index-mode $IMODE --listed-transforms $TMODE --metadata $FMETA --conditions $CONDS --out $TOUT
kill $SMI 2>/dev/null || true
python $FS1PY summary --summary $TOUT/losses_summary.json --config $CFG | tee -a $O/steps.log
step "6d reading. RULE (PLAN amendment 2026-12-10 item 3, kept by amendment 2026-12-12 F5 with the model meaning train-fs1; decision set, intact minus ears exchanged, action loss, 95 % scene bootstrap, 10,000 resamples, seed 20261207): 1 the interval contains 0: no effect shown at decision steps; 2 above 0: the intact audio raises the action loss at decision steps; 3 below 0 but without the most influential sample its upper end is at or above 0: rests on one sample; 4 below without it but some leave-one-scene-out mean at or above 0: rests on one scene; 5 otherwise: at decision steps the model uses the sound's direction (open loop, held-out scenes of our run, which the released model trained on); only 5 lets the closed-loop evaluation be asked for. Control set read the same way, no consequence. M0 beside: train-v1's own M0 samples, as targeted-v1"
python targeted_read.py --losses $TOUT/losses.jsonl --steps $STEPS --config $TCFG --m0-losses $(tval targeted.m0_losses_file --path) --m0-beside $(tval targeted.m0_beside_file --path) --out $TOUT/read.json --summary $TOUT/summary.json | tee -a $O/steps.log
touch $O/LOSSES_DONE; step "losses done"
