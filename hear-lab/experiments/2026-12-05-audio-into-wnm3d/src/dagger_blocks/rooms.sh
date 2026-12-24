#!/bin/bash
N=$1
case $N in a0) UPPER=A0 ;; a1) UPPER=A1 ;; *) echo "usage: rooms.sh a0|a1"; exit 2 ;; esac
BLOCK=rooms_$N KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../trainfs1_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
is_dagger_cfg
cd $X/src
IDS=$LISTS/rooms_ids.txt
if [ $N = a0 ]; then
  C=$ROOMS; EXTRA=""
  step "A0. RULE (PLAN amendment 2026-12-24, item 6): train-fs1, closed loop, intact, the 30 longest held-out routes: at least $(cval rooms.premature_before_min) of 30 premature, else the run ends here"
else
  C=$A1CFG; EXTRA="--a0 $O/a0.json --weights $(cat $NEWSHA)"
  cact $MF bae
  real dagger_machine.py a1-config --base $ROOMS --run $O/runs/train --out $A1CFG
  python stope_ckpt.py compare --config $A1CFG --model-path $WNM/checkpoints/wnm_3d_stage3_release --out $O/env/checkpoint_compare_a1.json
  cdeact
  step "A1. RULE (item 6): the same 30 routes with the new weights: at most $(cval rooms.premature_after_max) of 30 premature and at most half of A0's count; and of the episodes within 3 m of the goal (at least $(cval rooms.came_near_min)) at least half a success by the model's own stop"
fi
cact $MF bae
python stope_analyze.py --config $C init-run $O/$N
mkdir -p $O/$N
cp $IDS $O/$N/ids.txt
rc=0; loop_pass --variant T --condition intact --config $C --run-root $O/$N --ids $O/$N/ids.txt --repo-commit $(cat $TR/commit) --exp-config $EXPCFG $AUDIO_ARGS || rc=$?
step "$UPPER: the pass ended with exit $rc"
real stope_analyze.py --config $C report --run $O/$N > $O/$N/report.log 2>&1
grep -q "^\[T\] finished 30 of 30; queries [0-9]*, audio problems 0$" $O/$N/report.log || { step "$UPPER BROKEN: the pass or its audio is not whole ($(grep '^\[T\]' $O/$N/report.log || echo 'no line'))"; false; }
rc=0; real dagger_read.py $N --config $CHK --run $O/$N/runs/T --ids $O/$N/ids.txt --gn $GNP $EXTRA --out $O/$N.json > $O/$N/read.log 2>&1 || rc=$?
cdeact
LINE=$(tail -n 1 $O/$N/read.log)
case $rc in
  0) step "$LINE" ;;
  5) if [ $N = a0 ]; then end_here "$LINE"; else step "$LINE"; fi ;;
  *) step "$LINE"; false ;;
esac
touch $O/${UPPER}_DONE
