#!/bin/bash
BLOCK=a1 KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../trainfs1_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
is_dagger_cfg
cd $X/src
cact $MF bae
real dagger_machine.py a1-config --base $ROOMS --run $O/runs/train --out $A1CFG
python stope_ckpt.py compare --config $A1CFG --model-path $WNM/checkpoints/wnm_3d_stage3_release --out $O/env/checkpoint_compare_a1.json
step "A1. RULE (PLAN amendment 2026-12-24, item 6): the 30 longest held-out routes with the new weights: at most $(cval rooms.premature_after_max) of 30 premature and at most half of A0's saved count (amendment 2026-12-25); and of the episodes within 3 m of the goal (at least $(cval rooms.came_near_min)) at least half a success by the model's own stop"
python stope_analyze.py --config $A1CFG init-run $O/a1
mkdir -p $O/a1
cp $LISTS/rooms_ids.txt $O/a1/ids.txt
rc=0; loop_pass --variant T --condition intact --config $A1CFG --run-root $O/a1 --ids $O/a1/ids.txt --repo-commit $(cat $TR/commit) --exp-config $EXPCFG $AUDIO_ARGS || rc=$?
step "A1: the pass ended with exit $rc"
real stope_analyze.py --config $A1CFG report --run $O/a1 > $O/a1/report.log 2>&1
grep -q "^\[T\] finished 30 of 30; queries [0-9]*, audio problems 0$" $O/a1/report.log || { step "A1 BROKEN: the pass or its audio is not whole ($(grep '^\[T\]' $O/a1/report.log || echo 'no line'))"; false; }
rc=0; real dagger_read.py a1 --config $CHK --run $O/a1/runs/T --ids $O/a1/ids.txt --gn $GNP --weights $(cat $NEWSHA) --out $O/a1.json > $O/a1/read.log 2>&1 || rc=$?
cdeact
grep '^A1' $O/a1/read.log | while read -r LINE; do step "$LINE"; done
case $rc in 0|5) ;; *) false ;; esac
touch $O/A1_DONE
