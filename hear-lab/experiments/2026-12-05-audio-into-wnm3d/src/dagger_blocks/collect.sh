#!/bin/bash
BLOCK=collect KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../trainfs1_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
is_dagger_cfg
cd $X/src
CAP=$(val windows.cap_min)
step "collection. RULE (PLAN amendment 2026-12-24, items 5 and 6): train-fs1 drives the 377 training routes once, intact, at most $CAP min; at least $(val windows.min_windows) windows from at least $(val windows.min_scenes) scenes, else no training"
cact $MF bae
python stope_analyze.py --config $ROOMS init-run $O/collection
mkdir -p $O/collection
cp $LISTS/collect_ids.txt $O/collection/ids.txt
rc=0; loop_pass --variant T --condition intact --config $ROOMS --run-root $O/collection --ids $O/collection/ids.txt --repo-commit $(cat $TR/commit) --exp-config $EXPCFG \
  --dagger-root $WIN --cap-min $CAP $AUDIO_ARGS || rc=$?
CLIENT=$rc
step "the collection ended with exit $rc: $(cat $WIN/collection_end.json 2>/dev/null || echo 'before its cap')"
rc=0; real dagger_read.py drive --config $CHK --run $O/collection/runs/T --out $O/drive.json > $O/collection/drive.log 2>&1 || rc=$?
step "$(tail -n 1 $O/collection/drive.log); $(grep '^{' $O/collection/drive.log || true)"
[ $rc -eq 0 ]
cdeact
cact $MF wnm_3d
rc=0; real dagger_windows.py check --config $CFG --root $WIN --forbid $DEVIDS --client-exit $CLIENT --out $O/collection.json > $O/collection/check.log 2>&1 || rc=$?
cdeact
LINE=$(tail -n 1 $O/collection/check.log)
grep -v '^COLLECTION' $O/collection/check.log >> $O/steps.log || true
case $rc in
  0) step "$LINE" ;;
  5) end_here "$LINE; no training, the lead decides" ;;
  *) step "$LINE"; false ;;
esac
touch $O/COLLECT_DONE
