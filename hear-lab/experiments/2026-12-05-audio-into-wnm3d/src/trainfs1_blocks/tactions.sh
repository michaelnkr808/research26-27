#!/bin/bash
BLOCK=tactions KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
SEC=$(tval targeted.secondary)
if [ "$SEC" != true ]; then step "7 secondary not included (targeted.secondary $SEC)"; touch $O/ACTIONS_DONE; exit 0; fi
is_fs1_cfg
cact $MF wnm_3d
cd $X/src
grc=0; python stopa_measure.py budget --config $TCFG --step actions --stop-at $STOP_AT > $O/actions_guard.txt 2>&1 || grc=$?
cat $O/actions_guard.txt >> $O/steps.log
if [ $grc -ne 0 ]; then step "7 secondary SKIPPED: its budget and the reserve no longer fit before the stop (actions_guard.txt)"; touch $O/ACTIONS_SKIPPED $O/ACTIONS_DONE; exit 0; fi
W="--config $CFG --wnm3d-root $WNM --dry-run-log $TDRY --audio-dir $STORE"
IMODE=$(tval targeted.index_mode); TMODE=$(tval targeted.transforms); SET=$(tval targeted.primary_set)
STEPS=$(tval targeted.steps_file --path)
step "7 secondary (PLAN amendment 2026-12-10 item 4, kept by 2026-12-12 F5): the first action block on the $SET set, conditions $(tval targeted.secondary_conditions), the action head's inference seed measure.seed + index, train-fs1's action normalisation"
python stopa_measure.py actions $W --weights $FWTS --steps-file $STEPS --set $SET --conditions $(tval targeted.secondary_conditions) --action-normalization $FNORM --index-mode $IMODE --listed-transforms $TMODE --metadata $FMETA --out $TACT
python $FS1PY summary --summary $TACT/actions_summary.json --config $CFG | tee -a $O/steps.log
step "7 reading. RULE (item 4, descriptive, no bar): the reference block's summed dyaw must agree in sign with the poses' net yaw over the same 8 frames on at least 95 % of decision samples with |poses' net yaw| at least 5 degrees, else not readable; then the share of samples turning toward the source's side (left = azimuth above 0), intact against exchanged, scene-bootstrap intervals, and the paired difference"
python targeted_read.py --losses $TOUT/losses.jsonl --steps $STEPS --config $TCFG --m0-losses $(tval targeted.m0_losses_file --path) --m0-beside $(tval targeted.m0_beside_file --path) --actions $TACT/actions.jsonl --out $TACT/read.json --summary $TACT/summary.json | tee -a $O/steps.log
touch $O/ACTIONS_DONE; step "actions done"
