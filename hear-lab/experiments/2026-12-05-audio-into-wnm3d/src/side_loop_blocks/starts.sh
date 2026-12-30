#!/bin/bash
BLOCK=starts KIND=SETUP; source "$(dirname "${BASH_SOURCE[0]}")/head.sh"
is_loop_cfg
cd $X/src
step "5a the folder of drawn starts must be the one on record"
cact $MF bae
real side_loop_machine.py lists --config $CFG --inputs $D --run-name "$(cat $TR/run_name)" 2>&1 | tee -a $O/steps.log
cdeact
cact $MF step2audio
host_check
step "S the scene check. RULE: the rooms of every start and of the plumbing check's ids must build"
python stope_audio_service.py --config $CFG check-scenes --ids $D/available_ids.txt --scenes-root $SCENES --rlr-root $RLR --out $O/env/scenes_checked.json
made scenes --out $O/env/scenes_checked.json --ids $D/available_ids.txt
real dagger_machine.py scenes --checked $O/env/scenes_checked.json --ids $D/available_ids.txt 2>&1 | tee -a $O/steps.log
step "5b the sound of the drawn starts. RULE (PLAN amendment 2026-12-30): before any model runs on one, a start whose first window or its newest second is not above the hiss is left out; more than $(val episodes.inaudible_max) of them end the run"
SOUNDS=$O/starts-sound
( caps 1; export REPO_COMMIT=$(cat $TR/commit)
  python side_walks.py render --inputs $D --run $SOUNDS --rlr-root $RLR --hrtf $HRTF --sound $D/telephone.wav --workers $(val rental.render_workers) ) > $O/blocks/starts-render.log 2>&1
made starts --ids $D/ids.txt --out $SOUNDS/windows/repaired-r500-d1/windows.jsonl
cdeact
cact $MF bae
real side_loop.py starts --inputs $D --windows $SOUNDS/windows/repaired-r500-d1/windows.jsonl --gn-matrix $ROUTES --set test --out-dir $STARTS > $O/blocks/starts-list.log 2>&1
real side_loop.py exp-config --base $GN0/configs/gn_bench/interiorgs/test_unseen.yaml --parquet $STARTS/starts.parquet --out $STARTS/exp-config.yaml
rc=0; real side_loop_machine.py freeze --config $CFG --inputs $D --starts $STARTS > $O/starts.txt 2>&1 || rc=$?
cdeact
LINE=$(tail -n 1 $O/starts.txt)
case $rc in
  0) step "$LINE" ;;
  5) end_here "THE STARTS: $LINE; no model ran, the lead decides" ;;
  *) step "$LINE"; false ;;
esac
touch $O/STARTS_DONE
