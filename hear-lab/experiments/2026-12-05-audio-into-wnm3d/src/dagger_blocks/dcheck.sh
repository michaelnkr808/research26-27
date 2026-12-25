#!/bin/bash
BLOCK=dcheck KIND=SETUP; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../trainfs1_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
is_dagger_cfg
RN=$(val run_name)
[ "$RN" = "$(cat $TR/run_name)" ] || { step "run_name $RN of config-train-dagger.yaml is not this machine's run $(cat $TR/run_name)"; false; }
cact $MF wnm_3d
cd $X/src
step "4i the configs and lists on record"
echo "$TCFG_SHA  $TCFG" | sha256sum -c --quiet
echo "$(tval targeted.steps_sha256)  $(tval targeted.steps_file --path)" | sha256sum -c --quiet
real dagger_machine.py inputs --config $CFG --base $X/config-train-fs1.yaml --rooms $ROOMS --eval-config $X/config-eval-fs1.yaml --checks $CHK --out $O/env/inputs.json | tee -a $O/steps.log
fs1py overrides --config $CFG > $OVR
[ "$(count_lines $OVR)" = 2 ] || { step "the overrides file $OVR does not hold two lines"; false; }
cdeact
cact $MF bae
python dagger_machine.py upstream --config $ROOMS --wnm-root $WNM --gn0-root $GN0 | tee -a $O/steps.log
real dagger_windows.py exp-config --base $GN0/configs/gn_bench/interiorgs/test_unseen.yaml --out $EXPCFG
python stope_ckpt.py compare --config $ROOMS --model-path $WNM/checkpoints/wnm_3d_stage3_release --out $O/env/checkpoint_compare_collection.json
( python -m unittest test_stope test_dagger.Hook test_dagger.Inputs test_dagger_read ) > $O/env/unit-tests-dagger.txt 2>&1
cdeact
cact $MF wnm_3d
( python -m unittest test_dagger.Check test_dagger.Draw test_sampler_diag.Arms ) > $O/env/unit-tests-dagger-data.txt 2>&1
cdeact
cact $MF step2audio
step "H host check: Step 2 episode 0710_841546_440 with the run's settings (stop D's command). RULE: the reference render's sha256, else this host is not used"
hrc=0; OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python stopd_audio.py hostcheck --run $O --poses-dir $X/results/evalfs1-inputs/poses --scenes-root $LOOP/scenes-hc \
  --rlr-root $RLR --hrtf $HRTF --sound $SOUND --workers 1 || hrc=$?
if [ $hrc -eq 4 ]; then touch $O/HOST_MISMATCH; step "HOST MISMATCH: this host does not reproduce the reference render (host_check.json)"; fi
[ $hrc -eq 0 ]
step "S the scene check. RULE: every one of the 377 training and 30 held-out routes' scenes must build Step 2's mesh"
cat $LISTS/collect_ids.txt $LISTS/rooms_ids.txt > $O/env/loop_ids.txt
python stope_audio_service.py --config $ROOMS check-scenes --ids $O/env/loop_ids.txt --scenes-root $SCENES --rlr-root $RLR --out $O/env/scenes_checked.json
made scenes --out $O/env/scenes_checked.json --ids $O/env/loop_ids.txt
real dagger_machine.py scenes --checked $O/env/scenes_checked.json --ids $O/env/loop_ids.txt | tee -a $O/steps.log
cdeact
touch $O/DCHECK_DONE; step "the DAgger run's checks done"
