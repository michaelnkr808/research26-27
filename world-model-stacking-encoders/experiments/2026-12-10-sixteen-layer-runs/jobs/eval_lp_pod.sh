set -euo pipefail
SMI=""; DECLARED=0
fail() { DECLARED=1; exit $1; }
R=/mnt/proxy; TAG=$FAMILY-$KIND-$CELL-envs$ENVS-shard${SHARD}of${NSHARDS}-try$EVAL_TRY; D=$(date +%Y%m%d-%H%M%S)
RUN=$RUN_DIR
ROLL=$R/rollouts/$FAMILY/$KIND/$CELL/envs$ENVS
OUT=$ROLL/lp-shard${SHARD}of${NSHARDS}-try$EVAL_TRY.jsonl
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
  echo "[cgroup] memory.peak $(cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo n/a) bytes, memory.current $(cat /sys/fs/cgroup/memory.current 2>/dev/null || echo n/a) bytes"
  echo "[cgroup] $(grep -E '^anon ' /sys/fs/cgroup/memory.stat 2>/dev/null || echo 'anon n/a') (bytes, at exit); $(grep -E '^file ' /sys/fs/cgroup/memory.stat 2>/dev/null || echo 'file n/a') (page cache)"
  for f in $OUT $OUT.errors.jsonl; do
    if [ -f $f ]; then
      echo "=== FILE $(basename $f) sha256 $(sha256sum < $f | cut -d' ' -f1) bytes $(stat -c %s $f) lines $(wc -l < $f)"
      # the records body (it holds test outcomes) is printed only on exit 0; a failed pod's log shows the header only (PR #48 review S1)
      if [ "$f" = "$OUT.errors.jsonl" ] || [ $rc = 0 ]; then cat $f; else echo "(records body not printed: pod exit $rc; the file is on the PVC at $f)"; fi
      echo "=== END $(basename $f)"
    fi
  done
  if [ -f $OUT.errors.jsonl ]; then echo "[errors] $(basename $OUT).errors.jsonl EXISTS: read it before any outcome"; else echo "[errors] no .errors.jsonl for this shard"; fi
  date -u; echo "=== exit $rc"
  exec 1>&- 2>&-; wait $TEE 2>/dev/null
  exit $rc
}
trap finish EXIT
echo "=== SIXTEEN-LAYER RUNS, LIBERO-PLUS EVALUATION, $KIND (test-set use): cell $CELL, $LAYERS layers, shard ${SHARD}/${NSHARDS} of the 30,090 rollouts (10,030 episodes x eval seeds 41, 42, 43), checkpoint $RUN/model.pt -> $OUT"; date -u
echo "SRC_GIT_COMMIT=$SRC_GIT_COMMIT SHARD=$SHARD NSHARDS=$NSHARDS EVAL_TRY=$EVAL_TRY ENVS=$ENVS CUDA_GRAPH=$CUDA_GRAPH ROLLOUT_CAP_S=$ROLLOUT_CAP_S"
[[ "$SRC_GIT_COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "ABORT: SRC_GIT_COMMIT is not a 40-hex commit (not filled at submit?)"; fail 10; }
[[ "$EXPECT_MODEL_SHA" =~ ^[0-9a-f]{64}$ ]] || { echo "ABORT: EXPECT_MODEL_SHA is not a sha256 (not rendered from the training log's === MODEL line?)"; fail 13; }
[[ "$SHARD" =~ ^[0-9]+$ && "$NSHARDS" =~ ^[0-9]+$ && "$SHARD" -lt "$NSHARDS" ]] || { echo "ABORT: SHARD '$SHARD' is not an index of NSHARDS '$NSHARDS'"; exit 1; }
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
if [ -e $OUT ]; then echo "MODE: resume (records file exists, $(wc -l < $OUT) lines already)"; else echo "MODE: fresh"; fi
nvidia-smi || { echo "ABORT: nvidia-smi failed (a faulty GPU node; retryable)"; exit 1; }
CARD=$(nvidia-smi --query-gpu=name --format=csv,noheader); echo "CARD $CARD"
case "$FAMILY:$CARD" in l16:*L40*|l16-a100:*A100*80GB*) ;; *) echo "ABORT: $CARD is not the card of the $FAMILY Jobs"; fail 15 ;; esac
nproc; df -h $R /work
phase model-sha
MSHA=$(timeout --kill-after=60 900 sha256sum $RUN/model.pt) || { echo "ABORT: model.pt sha256 failed or timed out (900 s)"; exit 16; }
echo "=== MODEL $MSHA"
[ "${MSHA%% *}" = "$EXPECT_MODEL_SHA" ] || { echo "ABORT: model.pt sha256 ${MSHA%% *} differs from the pinned $EXPECT_MODEL_SHA (the training log's === MODEL line)"; fail 13; }
echo "model.pt sha256 equals the pinned value"
EXP=$(( (30090 - SHARD + NSHARDS - 1) / NSHARDS ))   # jobs[SHARD::NSHARDS] of the 30,090
# unique job keys (rollout.py job_key: benchmark, suite, episode_id, eval_seed), so a duplicated line cannot count twice;
# an unreadable line makes the count 0 and the shard runs normally (rollout.py then resumes or refuses the file)
NKEYS=0
if [ -f $OUT ]; then
  NKEYS=$(python3 -c 'import json, sys; print(len({(r["benchmark"], r["suite"], int(r["episode_id"]), int(r["eval_seed"])) for r in (json.loads(x) for x in open(sys.argv[1]) if x.strip())}))' $OUT 2>/dev/null || echo 0)
fi
if [ -f $OUT ] && [ ! -f $OUT.errors.jsonl ] && [ "$NKEYS" -ge "$EXP" ]; then
  echo "COMPLETE: $OUT already holds $NKEYS unique job keys of $EXP; nothing to run (a resubmit after another shard failed)"; exit 0
fi
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 30 > >(tee -a $GPUCSV | sed -u 's/^/[gpu] /') &
SMI=$!
echo "9f4baa42a971bdfad148e19629c08ce74443aa4f2fe0b1512b512ec4649177b2  /src/full-subset.json" | sha256sum -c - || { echo "ABORT: full-subset.json differs from the committed episode list (subset_id 91072e5da8499c99)"; fail 21; }
phase restore
. /src/env_bundle.sh restore    # as the smoke and the proxy's rollout Jobs; sourced, so it cannot be wrapped in `timeout`; a failure exits via set -e
GRAPH=""; [ "$CUDA_GRAPH" = 1 ] && GRAPH="--cuda-graph"
COMMON="--run-dir $RUN --t5 $R/feats/t5 --vae-path $R/models/Wan2.2_VAE.safetensors --tasks $R/lp_tasks.json --subset /src/full-subset.json --eval-seeds 41,42,43 --clean 0 --order-seed 0 $GRAPH --expect-layers $LAYERS --monitor-s 600 --shard $SHARD/$NSHARDS"
phase rollout-envs$ENVS
echo "FLAGS: python /src/rollout.py run $COMMON --envs $ENVS --out $OUT"
T1=$SECONDS; rc=0
timeout --kill-after=60 $ROLLOUT_CAP_S python /src/rollout.py run $COMMON --envs $ENVS --out $OUT 2>&1 | sed "/using task orders/d" || rc=$?
case $rc in
  0) ;;
  2) echo "ABORT: rollout.py exited 2 (argparse: a bad flag, deterministic)"; fail 2 ;;
  124) echo "ABORT: the rollout pass hit its $ROLLOUT_CAP_S s cap (records so far are in the file; a retry resumes)"; exit 16 ;;
  137) if [ $(( SECONDS - T1 )) -ge $ROLLOUT_CAP_S ]; then echo "ABORT: the rollout pass hit its $ROLLOUT_CAP_S s cap (killed after the grace; a retry resumes)"; exit 16; fi; exit 137 ;;
  *) exit $rc ;;
esac
echo "=== done"
