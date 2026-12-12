#!/bin/bash
# Section 6: R-A's re-checks in order (PLAN amendment 2026-12-07 A4), each rule printed before its result and a marker
# after it. Any failure: RECHECK_FAILED (the trap), the manifest, and the run stops; the Mac copies off and destroys.
BLOCK=recheck KIND=RECHECK; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cact $MF wnm_3d
M="python $X/src/stopa_measure.py"
W="--config $CFG --wnm3d-root $WNM --dry-run-log $O/dryrun.log --audio-dir $STORE"
BATCH=$(val train.batch)
TCAP=$(val schedule.timed_cap_min)
WARM=$(val train.timed_warmup); TSTEPS=$(val train.timed_steps)
FITSTEPS=$(val train.fit_steps)
OCAP=$(val overfit.cap_minutes); OPER=$(val overfit.per_episode_eval)
OVERFIT=$(val overfit.episodes_file --path)     # absolute: the losses command changes into the WNM-3D folder

step "6a dry run of the released launcher (the overrides the measurements rebuild)"
need_dir $WNM
( cd $WNM && source $B/launch_env.sh && ext env DRY_RUN=true PER_DEVICE_BS=1 MAX_STEPS=60 OUTPUT_DIR=$O/runs/dryrun bash scripts/train/wnm_3d_stage2.sh ${HYDRA_EXTRA[@]+"${HYDRA_EXTRA[@]}"} ) > $O/dryrun.log 2>&1
grep -o 'train_architecture=[^ ]*\|learning_rate=[^ ]*\|seed=[^ ]*\|deepspeed=[^ ]*\|bf16=[^ ]*\|pretrained_model_path=[^ ]*\|interiorgs_data_root=[^ ]*' $O/dryrun.log | tee -a $O/steps.log || true
chk grep -q 'train_architecture=full' $O/dryrun.log
chk grep -q "interiorgs_data_root=data/$DATA_NAME" $O/dryrun.log
cd $X/src

step "6b zero-init. RULE (PLAN amendment 2026-12-06, stop A zero-init: the owner's decision): (1) bit-identical with the audio modules alone, losses and first action block; (2) identical losses with the DiT in float32 and autocast off, read as relative difference at most $ZI_FP32_REL_TOL; (3) the bf16 difference of the whole change reported; and the live audio and live LoRA checks"
case "$ZI_FP32_REL_TOL" in pending|"") step "ZI_FP32_REL_TOL is pending: refused (planning fixed it at 1e-6, vars.sh)"; false ;; esac
zrc=0; $M zeroinit $W --out $O/zeroinit || zrc=$?
step "stop A's original zero-init rule exit $zrc (0 pass, 2 differs, 4 action block not compared): recorded only, the amended rule decides"
case $zrc in 0|2|4) ;; *) step "zero-init measurement failed, exit $zrc"; false ;; esac
python $X/src/stopa_diag.py $W --dtypes bfloat16 --out $O/zeroinit > $O/blocks/diag.out 2>&1
python $X/src/stopa_diag_followup.py $W --out $O/zeroinit > $O/blocks/diag_followup.out 2>&1
$M zeroinit-rule --zeroinit-dir $O/zeroinit --fp32-rel-tol $ZI_FP32_REL_TOL --out $O/zeroinit/zeroinit_rule.json | tee -a $O/steps.log
touch $O/RECHECK_ZEROINIT_PASSED; step "6b zero-init PASSED by the amended rule"

step "6c fit at batch $BATCH. RULE (A4): $FITSTEPS steps at batch $BATCH end without running out of memory; peak memory recorded"
frc=0; bash $B/trial.sh fit$BATCH $BATCH $FITSTEPS || frc=$?
find $O/runs/fit$BATCH -name '*.safetensors' -delete 2>/dev/null || true
case $frc in
  0) ;;
  10) step "batch $BATCH does NOT fit (OOM): stop (a smaller batch changes the plan: the lead's)"; false ;;
  *) step "fit$BATCH exit $frc: stop"; false ;;
esac
$M fits --config $CFG --runs-dir $O/runs --out $O/fits.json fit$BATCH:$BATCH:0 | tee -a $O/steps.log
touch $O/RECHECK_FIT_PASSED; step "6c fit PASSED"

step "6d timed run. RULE: $WARM warm-up then $TSTEPS timed steps at batch $BATCH (cap $TCAP min); the median sets the overfit steps and the training guard"
bash $B/trial.sh $TIMED_RUN $BATCH $((WARM + TSTEPS)) STOPA_TIME_CAP_MIN=$TCAP
$M fits --config $CFG --runs-dir $O/runs --out $O/fits.json fit$BATCH:$BATCH:0 $TIMED_RUN:$BATCH:$WARM | tee -a $O/steps.log
$M adapter --run-dir $O/runs/$TIMED_RUN --out $O/adapter.json
find $O/runs/$TIMED_RUN -name '*.safetensors' -delete 2>/dev/null || true
touch $O/RECHECK_TIMED_DONE; step "6d timed run done"

step "6e overfit. RULE (PLAN stop A item 5, unchanged): on the 8 episodes of $OVERFIT, the action loss with intact audio below that with the ears exchanged (mean over the episodes of intact minus exchanged negative; no margin); as many steps as $OCAP minutes hold at the timed median, the cap as a guard"
N=$(cap 1 $M steps-for --fits $O/fits.json --run $TIMED_RUN --minutes $OCAP)
bash $B/trial.sh overfit $BATCH $N STOPA_ONLY_EPISODES=$OVERFIT STOPA_TIME_CAP_MIN=$OCAP
$M losses $W --trained $O/runs/overfit --episodes $OVERFIT --per-episode $OPER --overfit-outcome --overfit-exit --out $O/overfit_losses | tee -a $O/steps.log
touch $O/RECHECK_OVERFIT_PASSED; step "6e overfit PASSED (intact below exchanged)"
touch $O/RECHECK_DONE; step "re-checks done"
