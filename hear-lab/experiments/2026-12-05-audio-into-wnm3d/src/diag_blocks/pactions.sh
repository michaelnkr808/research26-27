#!/bin/bash
ARM=$1
BLOCK=pactions_$ARM KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../trainfs1_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
is_fs1_cfg
cact $MF wnm_3d
cd $X/src
grc=0; python stopa_measure.py budget --config $DCFG --step $ARM --stop-at $STOP_AT > $O/guard_$ARM.txt 2>&1 || grc=$?
cat $O/guard_$ARM.txt >> $O/steps.log
if [ $grc -ne 0 ]; then step "$ARM SKIPPED: its budget and the reserve no longer fit before the stop"; touch $O/${ARM}_SKIPPED; exit 0; fi
REF=$(dval part_a.reference_file --path)
[ "$ARM" = S0 ] || REF=$DACT/S0/actions.jsonl
mkdir -p $DACT
start_bg nvidia-smi --query-gpu=$SMI_FIELDS --format=csv -l 5 > $O/$ARM.nvidia-smi.csv
SMI=${BGPIDS##* }
step "$ARM: train-fs1's first action block on the $(dval part_a.set) set as in train-fs1's block 7, sampler $ARM of config-sampler-diag.yaml; same dataset index, teacher block and (S1, S2) model input as $REF, else it stops"
python stopa_measure.py actions --config $CFG --wnm3d-root $WNM --dry-run-log $TDRY --audio-dir $STORE --weights $DWTS --steps-file $(dval part_a.steps_file --path) --set $(dval part_a.set) --conditions $(dval part_a.conditions) --action-normalization $(dval part_a.action_normalization_file --path) --index-mode $(tval targeted.index_mode) --listed-transforms $(tval targeted.transforms) --metadata $DMETA --sampler-config $DCFG --sampler $ARM --reference $REF --out $DACT/$ARM > $DACT/$ARM.log 2>&1
kill $SMI 2>/dev/null || true
python $FS1PY summary --summary $DACT/$ARM/actions_summary.json --config $CFG | tee -a $O/steps.log
touch $O/${ARM}_DONE; step "$ARM done"
