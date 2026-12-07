#!/bin/bash
# Section 7: the training run. train.max_steps steps at batch train.batch, lr and seed from the config, only the train
# ids (stopa_runtime.restriction), audio dropout audio.drop_rate; the trainable weights saved every save.every_steps
# (stopa_runtime.make_save_callback; save.keep_last kept) and at the end (the release's model.safetensors).
# GPU use checked machine.gpu_check_after_min minutes after the first logged step.
# A crash during training cannot be resumed (PLAN note 2026-12-07 item 9): no optimizer, schedule or sampler state is
# saved; a restart is from step 0 and needs its own yes.
BLOCK=train KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cact $MF wnm_3d
cd $X/src
BATCH=$(val train.batch); MAXS=$(val train.max_steps)
EVERY=$(val save.every_steps); KEEP=$(val save.keep_last)
AFTER=$(val machine.gpu_check_after_min); MINU=$(val machine.gpu_check_min_util)
step "7 guard: $MAXS steps at $TIMED_RUN's median + the M0 budget + the reserve must fit before the stop"
grc=0; python stopa_measure.py budget --config $CFG --step m0 --plus-steps $MAXS --fits $O/fits.json --run $TIMED_RUN --stop-at $STOP_AT > $O/train_guard.txt 2>&1 || grc=$?
cat $O/train_guard.txt >> $O/steps.log
[ $grc -eq 0 ] || { step "TIME: training and M0 do not fit before the stop (train_guard.txt): not started"; false; }
step "7 training: $MAXS steps at batch $BATCH, saves every $EVERY steps (last $KEEP kept)"
start_bg bash $B/trial.sh train $BATCH $MAXS STOPA_SAVE_EVERY=$EVERY STOPA_SAVE_KEEP=$KEEP
TPID=${BGPIDS##* }
gpu_watch() {
  if [ "$DRY" = 1 ]; then dlog gpu_check.sh $O/runs/train.nvidia-smi.csv $MINU; return 0; fi
  until [ -s $O/runs/train/check2_steps.jsonl ]; do sleep 20; kill -0 $TPID 2>/dev/null || return 0; done
  sleep $((AFTER * 60))
  if bash $B/gpu_check.sh $O/runs/train.nvidia-smi.csv $MINU > $O/gpu_check.txt 2>&1; then
    step "GPU check: $(cat $O/gpu_check.txt)"
  else
    step "GPU check: $(cat $O/gpu_check.txt): training stopped"; touch $O/GPU_LOW; kill_tree $TPID
  fi
}
gpu_watch &
GWP=$!; BGPIDS="$BGPIDS $GWP"
trc=0; wait $TPID || trc=$?
wait $GWP 2>/dev/null || true
[ ! -f $O/GPU_LOW ] || { step "GPU_LOW: the GPU was idle a few minutes in (gpu_check.txt)"; false; }
[ $trc -eq 0 ] || { step "training exit $trc (runs/train.log)"; false; }
chk test -s $O/runs/train/model.safetensors
python stopa_measure.py adapter --run-dir $O/runs/train --out $O/adapter_train.json
ls -la $O/runs/train $O/runs/train/stopa_saves > $O/train_listing.txt 2>&1 || true
touch $O/TRAIN_DONE; step "training done"
