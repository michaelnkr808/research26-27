set -euo pipefail
SMI=""; MEM=""; DECLARED=0
fail() { DECLARED=1; exit $1; }
R=/mnt/proxy; TAG=$FAMILY-smoke-$CELL-envs$ENVS-try$SMOKE_TRY; D=$(date +%Y%m%d-%H%M%S)
RUN=$RUN_DIR
ROLL=$R/rollouts/$FAMILY/$KIND/$CELL/envs$ENVS
OUT_CLEAN=$ROLL/smoke-clean-try$SMOKE_TRY.jsonl; OUT_LP=$ROLL/smoke-lp-timing-try$SMOKE_TRY.jsonl
OUTS=""; [ "$CLEAN_SMOKE" = 1 ] && OUTS="$OUTS $OUT_CLEAN $OUT_CLEAN.errors.jsonl"; [ "$LP_TIMING" = 1 ] && OUTS="$OUTS $OUT_LP $OUT_LP.errors.jsonl"
LOG=$R/logs/$TAG-$D.log; GPUCSV=$R/logs/$TAG-gpu-$D.csv
mkdir -p $R/logs $ROLL
exec > >(tee -a $LOG) 2>&1
TEE=$!
: > $GPUCSV
phase() { echo "=== PHASE $1 $(date -u +%H:%M:%S)"; echo "#phase $1" >> $GPUCSV; }
finish() {
  rc=$?; set +e
  case $rc in 2|10|13|15|19|21) [ "$DECLARED" = 1 ] || { echo "[exit] code $rc came from a tool, not a decision of this script; reporting 1"; rc=1; } ;; esac
  [ -n "$SMI" ] && { kill $SMI 2>/dev/null; wait $SMI 2>/dev/null; }
  echo "#phase end" >> $GPUCSV
  awk -F', ' 'BEGIN{p="start"} /^#phase/{p=$0; sub(/^#phase /,"",p); next} {v=$2; sub(/ %/,"",v); s[p]+=v; n[p]++; S+=v; N++} END{for(k in n) printf "[gpu-summary] %s: %d samples, mean %.1f%%\n", k, n[k], s[k]/n[k]; if(N) printf "[gpu-summary] all: %d samples, mean %.1f%%\n", N, S/N}' $GPUCSV
  [ -n "$MEM" ] && kill $MEM 2>/dev/null
  echo "[cgroup] anon max $(cat /work/anon-max 2>/dev/null || echo n/a) bytes (5 s samples)"
  echo "[cgroup] memory.peak $(cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo n/a) bytes, memory.current $(cat /sys/fs/cgroup/memory.current 2>/dev/null || echo n/a) bytes"
  echo "[cgroup] $(grep -E '^anon ' /sys/fs/cgroup/memory.stat 2>/dev/null || echo 'anon n/a') (bytes, at exit); $(grep -E '^file ' /sys/fs/cgroup/memory.stat 2>/dev/null || echo 'file n/a') (page cache)"
  for f in $OUTS; do
    if [ -f $f ]; then
      echo "=== FILE $(basename $f) sha256 $(sha256sum < $f | cut -d' ' -f1) bytes $(stat -c %s $f) lines $(wc -l < $f)"
      cat $f   # timing-only records: job key, wall time, fixed steps, errors; no outcome (rollout.py --timing-only)
      echo "=== END $(basename $f)"
    fi
  done
  for f in $OUTS; do case $f in *.errors.jsonl) [ -f $f ] && echo "[errors] $(basename $f) EXISTS: read it";; esac; done
  date -u; echo "=== exit $rc"
  exec 1>&- 2>&-; wait $TEE 2>/dev/null
  exit $rc
}
trap finish EXIT
echo "=== SIXTEEN-LAYER RUNS, TIMING-ONLY SMOKE: cell $CELL, $LAYERS layers; clean pass (40 clean tasks x trial 0) $CLEAN_SMOKE, LIBERO-Plus timing shard (one episode per suite x category cell, 28) $LP_TIMING; checkpoint $RUN/model.pt -> $ROLL"; date -u
echo "SRC_GIT_COMMIT=$SRC_GIT_COMMIT SMOKE_TRY=$SMOKE_TRY ENVS=$ENVS CUDA_GRAPH=$CUDA_GRAPH PASS_CAP_S=$PASS_CAP_S"
[[ "$CLEAN_SMOKE$LP_TIMING" =~ ^[01][01]$ && "$CLEAN_SMOKE$LP_TIMING" != 00 ]] || { echo "ABORT: CLEAN_SMOKE '$CLEAN_SMOKE' / LP_TIMING '$LP_TIMING' must be 0 or 1, not both 0"; fail 10; }
[[ "$SRC_GIT_COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "ABORT: SRC_GIT_COMMIT is not a 40-hex commit (not filled at submit?)"; fail 10; }
[[ "$EXPECT_MODEL_SHA" =~ ^[0-9a-f]{64}$ ]] || { echo "ABORT: EXPECT_MODEL_SHA is not a sha256 (not rendered from the training log's === MODEL line?)"; fail 13; }
[[ "$SEED" =~ ^[0-9]+$ && -n "$CONFIG" && "$CFGK" = "$(echo "$CONFIG" | tr '+' '-')" ]] || { echo "ABORT: CONFIG '$CONFIG' / CFGK '$CFGK' / SEED '$SEED' not rendered consistently"; fail 10; }
case "$KIND:$LAYERS" in bridge:8|smoke:16|clean:16|lp:16) ;; *) echo "ABORT: KIND $KIND with LAYERS $LAYERS"; fail 10 ;; esac
echo "/src: files of commit $SRC_GIT_COMMIT and the pod script of commit $SCRIPT_GIT_COMMIT, checked against CODE_SHA256 $CODE_SHA256 before this script started:"
( export LC_ALL=C; cd /src && sha256sum * )
echo "env bundle key: $(cat /src/setup_env.sh /src/setup_sim.sh /src/env_bundle.sh | sha256sum | cut -c1-12) (the prebuilt bundle is 9182f8131559)"
[ -f $RUN/model.pt ] || { echo "ABORT: $RUN/model.pt is missing (did the training Job succeed? is RUN_DIR right?)"; fail 15; }
ls -la $RUN/model.pt
HAS=all; if [ -f $RUN/config.json ] && grep -q '"action_mask": *"first_frame"' $RUN/config.json; then HAS=first_frame; fi
[ "$HAS" = "$ACTION_MASK" ] || { echo "ABORT: $RUN/config.json carries action mask $HAS, this Job is for $ACTION_MASK"; fail 13; }
echo "checkpoint config.json: action mask $HAS$([ -f $RUN/config.json ] || echo " (no config.json there: read as all; the records carry the mask stored in model.pt)")"
for f in $OUT_CLEAN $OUT_LP; do if [ -e $f ]; then echo "MODE: resume $(basename $f) ($(wc -l < $f) lines already)"; fi; done
nvidia-smi || { echo "ABORT: nvidia-smi failed (a faulty GPU node; retryable)"; exit 1; }
CARD=$(nvidia-smi --query-gpu=name --format=csv,noheader); echo "CARD $CARD"
case "$FAMILY:$CARD" in l16:*L40*|l16-a100:*A100*80GB*) ;; *) echo "ABORT: $CARD is not the card of the $FAMILY Jobs"; fail 15 ;; esac
nproc; df -h $R /work
phase model-sha
MSHA=$(timeout --kill-after=60 900 sha256sum $RUN/model.pt) || { echo "ABORT: model.pt sha256 failed or timed out (900 s)"; exit 16; }
echo "=== MODEL $MSHA"
[ "${MSHA%% *}" = "$EXPECT_MODEL_SHA" ] || { echo "ABORT: model.pt sha256 ${MSHA%% *} differs from the pinned $EXPECT_MODEL_SHA (the training log's === MODEL line)"; fail 13; }
echo "model.pt sha256 equals the pinned value"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 30 > >(tee -a $GPUCSV | sed -u 's/^/[gpu] /') &
SMI=$!
( m=0; while sleep 5; do a=$(awk "/^anon /{print \$2}" /sys/fs/cgroup/memory.stat) || a=0; if [ "${a:-0}" -gt "$m" ]; then m=$a; echo $m > /work/anon-max; fi; done ) > /dev/null 2>&1 &
MEM=$!
phase restore
. /src/env_bundle.sh restore    # as the smoke and the proxy's rollout Jobs; sourced, so it cannot be wrapped in `timeout`; a failure exits via set -e
GRAPH=""; [ "$CUDA_GRAPH" = 1 ] && GRAPH="--cuda-graph"
BASE="--run-dir $RUN --t5 $R/feats/t5 --vae-path $R/models/Wan2.2_VAE.safetensors --tasks $R/lp_tasks.json --timing-only $GRAPH --expect-layers $LAYERS --monitor-s 600 --shard 0/1"
pass() {   # $1 name, $2 records file, rest: the pass's own flags; timing-only, so no outcome is computed or logged
  local name=$1 out=$2 rc=0 T1; shift 2
  phase rollout-$name-envs$ENVS
  echo "FLAGS: python /src/rollout.py run $BASE $* --envs $ENVS --out $out"
  T1=$SECONDS
  timeout --kill-after=60 $PASS_CAP_S python /src/rollout.py run $BASE "$@" --envs $ENVS --out $out 2>&1 | sed "/using task orders/d" || rc=$?
  echo "[pass] $name: rc $rc, $(( SECONDS - T1 )) s wall, $(wc -l < $out 2>/dev/null || echo 0) records"
  case $rc in
    0) ;;
    2) echo "ABORT: rollout.py exited 2 (argparse: a bad flag, deterministic)"; fail 2 ;;
    124) echo "ABORT: the $name pass hit its $PASS_CAP_S s cap (records so far are in the file; a retry resumes)"; exit 16 ;;
    137) if [ $(( SECONDS - T1 )) -ge $PASS_CAP_S ]; then echo "ABORT: the $name pass hit its $PASS_CAP_S s cap (killed after the grace)"; exit 16; fi; exit 137 ;;
    *) exit $rc ;;
  esac
}
if [ "$CLEAN_SMOKE" = 1 ]; then pass clean $OUT_CLEAN --clean 1; fi
if [ "$LP_TIMING" = 1 ]; then
  CLS=$SIM_DIR/LIBERO-plus/libero/libero/benchmark/task_classification.json
  echo "faa87cce3e3ba434da01df7c77523a391b5f2912e4774330b0aa1be5f6a999e6  $CLS" | sha256sum -c - || { echo "ABORT: task_classification.json differs from the one data/README.md records"; fail 21; }
  pass lp-timing $OUT_LP --lp-timing-shard $CLS --clean-seed 41
fi
echo "=== done"
