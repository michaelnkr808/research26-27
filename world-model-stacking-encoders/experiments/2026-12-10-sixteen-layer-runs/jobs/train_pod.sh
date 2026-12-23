set -euo pipefail
SMI=""; OWN=0; DECLARED=0
fail() { DECLARED=1; exit $1; }
R=/mnt/proxy; TAG=l16-$CFGK-$MK-s$SEED; D=$(date +%Y%m%d-%H%M%S)
OUT=$RUN_ROOT/$TAG
WSRC=$R/models/Wan-AI/Wan2.2-TI2V-5B; WAN=/work/wan/Wan2.2-TI2V-5B
LOG=$R/logs/$TAG-$D.log; GPUCSV=$R/logs/$TAG-gpu-$D.csv
SMALL="config.json load.json"
BIG="train.json history.jsonl"
mkdir -p $R/logs $RUN_ROOT
# pod stdout keeps steps 1-25 (first-minutes check) and every 100th step; the PVC log keeps every step
exec > >(tee -a $LOG | awk '{ if (match($0, /^\[train +[0-9]+s\] \{"step": [0-9]+,/)) { s = substr($0, RSTART, RLENGTH); sub(/^.*"step": /, "", s); n = s + 0; if (n > 25 && n % 100 != 0) next } print; fflush() }') 2>&1
TEE=$!
echo "=== SIXTEEN-LAYER TRAINING (Wan blocks $KEEP, --action-mask $ACTION_MASK): config $CONFIG seed $SEED, 21,696 steps, micro-batch $MICRO_BATCH, out $OUT; full log on the PVC: $LOG"; date -u
echo "SRC_GIT_COMMIT=$SRC_GIT_COMMIT CONFIG=$CONFIG CFGK=$CFGK SEED=$SEED MICRO_BATCH=$MICRO_BATCH KEEP=$KEEP ACTION_MASK=$ACTION_MASK MK=$MK FIT_STEPS=$FIT_STEPS TRAIN_TIMEOUT_S=$TRAIN_TIMEOUT_S CKPT_A100=$CKPT_A100 RUN_ROOT=$RUN_ROOT"
[[ "$SEED" =~ ^[0-9]+$ && -n "$CONFIG" && "$CFGK" = "$(echo "$CONFIG" | tr '+' '-')" ]] || { echo "ABORT: CONFIG '$CONFIG' / CFGK '$CFGK' / SEED '$SEED' not rendered consistently"; fail 10; }
[[ "$SRC_GIT_COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "ABORT: SRC_GIT_COMMIT is not a 40-hex commit (not filled at submit?)"; fail 10; }
[[ "$KEEP" = 0-15 && "$MICRO_BATCH" = 4 && ( "$ACTION_MASK $MK" = "all j" || "$ACTION_MASK $MK" = "first_frame f" ) ]] || { echo "ABORT: KEEP '$KEEP' / MICRO_BATCH '$MICRO_BATCH' / ACTION_MASK '$ACTION_MASK' / MK '$MK' not rendered consistently (16 layers, micro-batch 4, mask all/j or first_frame/f)"; fail 10; }
echo "/src = commit $SRC_GIT_COMMIT of the public repository, checked against CODE_SHA256 $CODE_SHA256 before this script started (RUN.md); its files:"
( export LC_ALL=C; cd /src && sha256sum * )
CARD=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) || { echo "ABORT: nvidia-smi failed (a faulty GPU node; retryable)"; exit 1; }
case "$CARD" in
  *A100*80GB*) CKPT_EVERY=$CKPT_A100 ;;
  *) echo "ABORT: card '$CARD' is not an A100 80GB: no checkpoint interval is set for it and micro-batch 4 was measured on an 80 GB A100 only"; fail 15 ;;
esac
echo "CARD $CARD -> --ckpt-every $CKPT_EVERY (baseline rule: the multiple of 100 steps closest to 45 min at the measured A100 step time; RUN.md)"
# CLAIM (pair PLAN amendment 2026-12-05): one Job per OUT folder. Taken before MODE and before OUT is touched; no Job removes it.
CLAIM=$OUT.claim
claim_stop() { echo "$2"; echo "$(date -u +%FT%TZ) $2" >> $LOG || true; echo "$2" 2>/dev/null > /dev/termination-log || true; sleep 2; [ $1 = 21 ] && fail 21; exit $1; }
[ -n "${JOB_NAME:-}" ] || claim_stop 21 "ABORT: CLAIM: JOB_NAME is empty (downward API); failing closed, nothing written"
if mkdir $CLAIM 2>/dev/null; then
  { echo "$JOB_NAME" > $CLAIM/job.tmp && mv $CLAIM/job.tmp $CLAIM/job; } || { rm -f $CLAIM/job.tmp; rmdir $CLAIM 2>/dev/null || true; claim_stop 1 "ABORT: CLAIM: storage error writing $CLAIM/job; removed the nameless claim this pod had just made; retryable"; }
  echo "CLAIM: took $CLAIM for Job $JOB_NAME"
elif [ ! -d $CLAIM ]; then
  claim_stop 1 "ABORT: CLAIM: storage error: mkdir $CLAIM failed and it does not exist (parent missing, volume full, I/O or permission error); retryable, nothing written"
else
  HOLDER=$(cat $CLAIM/job 2>/dev/null || true)
  if [ -z "$HOLDER" ]; then claim_stop 21 "ABORT: CLAIM: $CLAIM exists but names no Job ($CLAIM/job missing or empty); failing closed, nothing written"
  elif [ "$HOLDER" = "$JOB_NAME" ]; then echo "CLAIM: $CLAIM is held by this Job ($JOB_NAME): a retry or a recreate under the same name; going on"
  else claim_stop 21 "ABORT: CLAIM: $CLAIM is held by Job $HOLDER, not this Job ($JOB_NAME); nothing written"; fi
fi
MODE=fresh
if [ -f $OUT/model.pt ] && [ -f $OUT/train.json ]; then
  MODE=complete
elif [ -f $OUT/ckpt.pt ]; then
  MODE=resume
elif [ -d $OUT ] && [ -n "$(ls -A $OUT)" ]; then
  STALE=$OUT.stale-$D
  echo "STALE: $OUT exists with files but no ckpt.pt (a pod lost before its first checkpoint); moving it to $STALE (nothing deleted):"
  ls -la $OUT || true
  mv $OUT $STALE
fi
echo "MODE: $MODE"
if [ $MODE = resume ] || [ $MODE = complete ]; then ls -la --time-style=full-iso $OUT || true; fi
AV=$(df -BG --output=avail $RUN_ROOT | tail -1 | tr -dc 0-9)
case $MODE in fresh) NEED=100;; resume) NEED=60;; *) NEED=5;; esac
echo "PVC free: ${AV} GiB on the volume of $RUN_ROOT (need $NEED for mode $MODE; RUN.md also needs 100 GB per running Job before submit)"
[ "$AV" -ge "$NEED" ] || { echo "ABORT: PVC has ${AV} GiB free, under the $NEED GiB this mode needs"; fail 14; }
mkdir -p $OUT /work/wan $WAN
OWN=1
: > $GPUCSV
phase() { echo "=== PHASE $1 $(date -u +%H:%M:%S)"; echo "#phase $1" >> $GPUCSV; }
finish() {
  rc=$?; set +e
  case $rc in 2|10|13|14|15|18|19|20|21|22) [ "$DECLARED" = 1 ] || { echo "[exit] code $rc came from a tool, not a decision of this script; reporting 1"; rc=1; } ;; esac
  [ -n "$SMI" ] && { kill $SMI 2>/dev/null; wait $SMI 2>/dev/null; }
  echo "#phase end" >> $GPUCSV
  awk -F', ' 'BEGIN{p="start"} /^#phase/{p=$0; sub(/^#phase /,"",p); next} {v=$2; sub(/ %/,"",v); s[p]+=v; n[p]++; S+=v; N++} END{for(k in n) printf "[gpu-summary] %s: %d samples, mean %.1f%%\n", k, n[k], s[k]/n[k]; if(N) printf "[gpu-summary] all: %d samples, mean %.1f%%\n", N, S/N}' $GPUCSV
  echo "[cgroup] memory.peak $(cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo n/a) bytes, memory.current $(cat /sys/fs/cgroup/memory.current 2>/dev/null || echo n/a) bytes"
  echo "[cgroup] $(grep -E '^anon ' /sys/fs/cgroup/memory.stat 2>/dev/null || echo 'anon n/a') (bytes, at exit); $(grep -E '^file ' /sys/fs/cgroup/memory.stat 2>/dev/null || echo 'file n/a') (page cache)"
  if [ "$OWN" = 1 ]; then
    for f in $SMALL $(cd $OUT && ls config-resume-step*.json 2>/dev/null); do
      if [ -f $OUT/$f ]; then
        echo "=== FILE $f sha256 $(sha256sum < $OUT/$f | cut -d' ' -f1) bytes $(stat -c %s $OUT/$f)"
        cat $OUT/$f; echo
        echo "=== END $f"
      fi
    done
    for f in $BIG; do
      if [ -f $OUT/$f ]; then
        echo "=== BIGFILE $f sha256 $(sha256sum < $OUT/$f | cut -d' ' -f1) bytes $(stat -c %s $OUT/$f) (full file on the PVC: $OUT/$f; last 3 lines follow)"
        tail -n 3 $OUT/$f | cut -c1-400
        echo "=== END $f"
      fi
    done
    ls -la $OUT
    df -h $R $RUN_ROOT
  fi
  date -u; echo "=== exit $rc"
  exec 1>&- 2>&-; wait $TEE 2>/dev/null
  exit $rc
}
trap finish EXIT
trap 'echo "[signal] SIGTERM: the pod is being deleted or preempted; stopping the trainer; exit 143"; kill -TERM ${TP:-} ${FW:-} 2>/dev/null || true; exit 143' TERM
nvidia-smi || { echo "ABORT: nvidia-smi failed (a faulty GPU node; retryable)"; exit 1; }
nproc; df -h $R /work
if [ $MODE = complete ]; then
  echo "COMPLETE: model.pt and train.json already exist in $OUT; no training, only the model.pt sha256"
  phase model-sha
  ls -la $OUT/model.pt
  MSHA=$(timeout --kill-after=60 900 sha256sum $OUT/model.pt) || { echo "ABORT: model.pt sha256 failed or timed out (900 s)"; exit 16; }
  echo "=== MODEL $MSHA"
  echo "=== done"
  exit 0
fi
phase setup
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 30 > >(tee -a $GPUCSV | sed -u 's/^/[gpu] /') &
SMI=$!
rc=0; timeout --kill-after=60 1800 bash /src/setup_env.sh > /work/pip-env.log 2>&1 || rc=$?
[ $rc = 0 ] || { tail -50 /work/pip-env.log; [ $rc = 124 ] && echo "ABORT: pip setup timed out (1800 s)"; [ $rc = 124 ] && exit 16; exit 1; }
cp /work/pip-env.log $R/logs/pip-env-$TAG-$D.log
phase stage-wan
stage() {
  local f=$1 n mib per i pids=""
  n=$(stat -c %s "$WSRC/$f"); mib=$(( (n + 1048575) / 1048576 )); per=$(( (mib + 15) / 16 ))
  : > "$WAN/$f"
  for i in $(seq 0 15); do
    timeout --kill-after=30 900 dd if="$WSRC/$f" of="$WAN/$f" bs=1M skip=$((i * per)) seek=$((i * per)) count=$per conv=notrunc status=none &
    pids="$pids $!"
  done
  for i in $pids; do
    wait $i || { rc=$?; echo "ABORT: a dd of $f failed (rc $rc; 124 = timed out after 900 s)"; [ $rc = 124 ] && exit 16; exit 12; }
  done
  [ "$(stat -c %s "$WAN/$f")" = "$n" ] || { echo "ABORT: staged $f is $(stat -c %s "$WAN/$f") bytes, source $n"; exit 12; }
  echo "staged $f $n bytes"
}
T0=$(date +%s)
stage diffusion_pytorch_model-00001-of-00003.safetensors
stage diffusion_pytorch_model-00002-of-00003.safetensors
stage diffusion_pytorch_model-00003-of-00003.safetensors
cp $WSRC/diffusion_pytorch_model.safetensors.index.json $WSRC/config.json $WAN/ || { echo "ABORT: copy of the Wan index/config failed"; exit 12; }
echo "staging took $(( $(date +%s) - T0 )) s"
( cd $WAN && timeout 600 sha256sum -c - <<'EOF'
720b06c4ade5e87c1246bba8ac95b664c638749cd9b102cf84d823bb44c026a1  diffusion_pytorch_model-00001-of-00003.safetensors
09ec5ef720d8396f6cfa51fbdcbdb2327e37722afd6e89fd38f1e7e5e782c283  diffusion_pytorch_model-00002-of-00003.safetensors
6306f7894c345de9093ad588771c2abfaeb668a81f7a6d9a918bd26ba3568e49  diffusion_pytorch_model-00003-of-00003.safetensors
bfa2337f1163e195d24151a72298daf34a620543898109be47e414c8daa5b3fe  diffusion_pytorch_model.safetensors.index.json
d1fea36899d00c2501b836c13ad65af56e2f9529ba622e50886d3f5c3e6c02bc  config.json
EOF
) || { rc=$?; [ $rc = 124 ] && { echo "ABORT: the Wan sha256 check timed out (600 s)"; exit 16; }; echo "ABORT: staged Wan files do not match the sha256 in the download log"; fail 13; }
echo "staging + sha256 took $(( $(date +%s) - T0 )) s"
COMMON="--feats $R/feats --suites libero_spatial,libero_object,libero_goal,libero_10 --t5 $R/feats/t5 --config $CONFIG --seed $SEED --wan-dir $WAN --micro-batch $MICRO_BATCH --first-batch-report --keep $KEEP --action-mask $ACTION_MASK"
phase train
echo "FLAGS: python /src/pretrained_train.py $COMMON --ckpt-every $CKPT_EVERY --out $OUT   (mode $MODE; look for 'resuming from' in the log)"
FIT_TOTAL=$(python -c 'import torch; print(torch.cuda.get_device_properties(0).total_memory)') || { echo "ABORT: torch could not read the card's total memory (a faulty GPU node; retryable)"; exit 1; }
echo "FIT: $CARD torch total $FIT_TOTAL B; the first $FIT_STEPS optimizer steps of this pod must peak at or under 0.9 x it at micro-batch $MICRO_BATCH (PLAN difference 2 and step 6; /src/fit_watch.py), else exit 22"
rm -f /work/fit-stop /work/fit-verdict
T1=$SECONDS; rc=0
timeout --kill-after=60 $TRAIN_TIMEOUT_S python /src/pretrained_train.py $COMMON --ckpt-every $CKPT_EVERY --out $OUT &
TP=$!
python /src/fit_watch.py --pid $TP --log $LOG --total $FIT_TOTAL --fraction 0.9 --count $FIT_STEPS --stop-file /work/fit-stop --verdict-file /work/fit-verdict 2>&1 &
FW=$!
wait $TP || rc=$?
wait $FW || true
if [ -f /work/fit-stop ]; then echo "ABORT: FIT: peak reserved over 0.9 x the card's torch total at micro-batch $MICRO_BATCH ($(cat /work/fit-stop)); micro-batch 4 is common to the four runs (PLAN difference 2): a stop for the user, not a change"; fail 22; fi
grep -q -E '^FIT: (pass|STOP):' /work/fit-verdict 2>/dev/null || echo "FIT: NO VERDICT, tell the planning lead before reading anything from this run"
case $rc in
  0) ;;
  2) fail 2 ;;
  124) echo "ABORT: the training step hit its $TRAIN_TIMEOUT_S s timeout"; fail 18 ;;
  137) if [ $(( SECONDS - T1 )) -ge $TRAIN_TIMEOUT_S ]; then echo "ABORT: the training step hit its $TRAIN_TIMEOUT_S s timeout (killed after the grace)"; fail 18; fi; exit 137 ;;
  1) if tail -n 300 $LOG | grep -q -E 'CUDA out of memory|OutOfMemoryError'; then echo "ABORT: CUDA out of memory at micro-batch $MICRO_BATCH on $CARD (PLAN difference 2: micro-batch 4 for all four runs; not fitting is a stop for the user, not a change; a retry would repeat it)"; fail 20; fi; exit 1 ;;
  *) exit $rc ;;
esac
phase model-sha
ls -la $OUT/model.pt
MSHA=$(timeout --kill-after=60 900 sha256sum $OUT/model.pt) || { echo "ABORT: model.pt sha256 failed or timed out (900 s)"; exit 16; }
echo "=== MODEL $MSHA"
echo "=== done"
