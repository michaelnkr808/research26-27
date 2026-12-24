#!/bin/bash
BLOCK=openloop KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../trainfs1_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
is_dagger_cfg
cact $MF wnm_3d
cd $X/src
step "check B, open loop, before and after. RULE (item 6): reported only; it stops nothing"
rc=0; real stopa_measure.py budget --config $CHK --step openloop --stop-at $STOP_AT > $O/openloop_guard.txt 2>&1 || rc=$?
step "$(tail -n 1 $O/openloop_guard.txt)"
if [ $rc -eq 1 ]; then step "check B SKIPPED: too little time before the stop"; touch $O/OPENLOOP_SKIPPED $O/OPENLOOP_DONE; exit 0; fi
[ $rc -eq 0 ]
LIST=$(cval open_loop.starts_file --path)
blocks_of() {
  python stopa_measure.py actions --config $CFG --wnm3d-root $WNM --dry-run-log $TDRY --audio-dir $STORE --weights $2/model.safetensors --steps-file $LIST \
    --set $(cval open_loop.set) --conditions intact --action-normalization $2/action_normalization.json --index-mode $(tval targeted.index_mode) \
    --listed-transforms $(tval targeted.transforms) --metadata $2/experiment_cfg/metadata.json --sampler-config $SAMPLERS --sampler $(cval open_loop.sampler) $3 --out $O/openloop/$1 || return 1
  made blocks --name $1 --out $O/openloop/$1 --starts $LIST --run $2
}
rc=0; { blocks_of before $FS1RUN "" && blocks_of after $O/runs/train "--reference $O/openloop/before/actions.jsonl"; } || rc=$?
if [ $rc -ne 0 ]; then step "check B NOT READ: its measurement ended with exit $rc (blocks/openloop.log)"; touch $O/OPENLOOP_DONE; exit 0; fi
rc=0; real dagger_read.py b --config $CHK --before $O/openloop/before --after $O/openloop/after --starts $LIST --weights $(cat $NEWSHA) --out $O/b.json > $O/b.log 2>&1 || rc=$?
step "$(tail -n 1 $O/b.log)"
touch $O/OPENLOOP_DONE
