#!/bin/bash
# fd16_measure.sh: the measurements of the 16-layer sizing check, in order (RUN-vast-16.md section 10; PLAN amendment
# 2026-12-08, measurements 1 to 6). Run on the machine after SETUP_DONE, the DINOv3 copy and the slice push:
#   nohup bash /root/fd16/vast/fd16_measure.sh > /root/fd16/logs/measure.out 2>&1 < /dev/null &
# Its pid goes to $FD/measure.pid, so the timer's soft stop can end the whole tree. Reads RUN_ID and COMMIT from
# $FD/env.sh. Results: $FD/out/$RUN_ID/ (refused if it exists: results are never overwritten).
#   1. nvidia-smi; the slice's MANIFEST (every line), the Wan files against the pins, fd16_preflight.py;
#   2. training (measurements 1, 2, 3, 5, 6): pretrained_sizing.py launch, keep 0-15, configs none and dinov3, sweep
#      1 2 4 8 16 (16 only if 8 is under the 0.9 line), the global-batch step timed at every ok m >= 2, 50 timed steps
#      at the largest m that fits with the peak after each, the checkpoint and model.pt written and timed, the extras;
#   3. inference (measurement 4): full_depth_infer.py launch, 16 layers, batches 1 4 8 16, fp32 and bf16 weights, eager
#      and CUDA graph, both configs;
#   4. RESULTS.sha256 over every result file, then MEASURE_DONE (both steps exit 0) or MEASURE_FAILED (exit codes in
#      exit-codes.txt; the results so far stay).
# A failed or killed step does not stop the next one (the inference rows are worth having if training fails); a soft
# stop ends both (the timer kills the tree).
# Overrides for a dry run only: FD, PY, SRC, SLICE, WAN, DEVICE, TRAIN_EXTRA, INFER_EXTRA, SKIP_PREFLIGHT=1.
set -Eeuo pipefail
FD=${FD:-/root/fd16}; PY=${PY:-python}; SRC=${SRC:-$FD/src}; DEVICE=${DEVICE:-cuda}
SLICE=${SLICE:-/root/data/sizing-slice}; WAN=${WAN:-/root/wan/Wan2.2-TI2V-5B}
KEEP=0-15; KEEP_TAG="first 16 (mentor 2026-12-07)"
mkdir -p "$FD/logs"; LOGF=$FD/logs/measure.log
. "$FD/vast/fd16_lib.sh"
. "$FD/env.sh"                                   # RUN_ID, COMMIT
case "${RUN_ID:-}" in ''|*/*|*' '*) say "ABORT: RUN_ID '${RUN_ID:-}' unset or not a plain name"; exit 10 ;; esac
case "${COMMIT:-}" in [0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]*) ;; *) say "ABORT: COMMIT '${COMMIT:-}' is not a git hash"; exit 10 ;; esac
OUT=$FD/out/$RUN_ID
[ ! -e "$OUT" ] || { say "ABORT: $OUT exists (results are never overwritten; use a new RUN_ID)"; exit 10; }
mkdir -p "$OUT"
echo $$ > "$FD/measure.pid"
CHILD=""
cleanup() { local rc=$?; trap - EXIT; [ -n "$CHILD" ] && kill_tree $CHILD; exit $rc; }
trap cleanup EXIT
trap 'say "MEASURE: terminated by a signal"; touch "$FD/MEASURE_FAILED"; exit 143' TERM
if [ -f /root/image-env.sh ]; then set +u; . /root/image-env.sh; set -u; fi
caps "${THREADS:-8}"
export HF_HOME=${HF_HOME:-/root/hf} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 SRC_GIT_COMMIT=$COMMIT

run_step() {   # name, then the command; runs it in the background so a TERM reaches this script, tees its output
  local name=$1 rc=0; shift
  say "=== $name: $*"
  ( "$@" ) > "$OUT/$name.log" 2>&1 &
  CHILD=$!
  wait $CHILD || rc=$?
  CHILD=""
  tail -5 "$OUT/$name.log" | tee -a "$LOGF"
  echo "$name $rc" >> "$OUT/exit-codes.txt"
  say "=== $name exit $rc"
  return 0
}

say "1 preflight (run $RUN_ID, commit $COMMIT)"
nvidia-smi > "$OUT/nvidia-smi.txt" 2>&1 || say "nvidia-smi failed (exit $?)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv >> "$OUT/nvidia-smi.txt" 2>&1 || true
( cd "$SLICE" && sha256sum -c --quiet MANIFEST.sha256 ) || { say "ABORT: the slice differs from its MANIFEST"; touch "$FD/MEASURE_FAILED"; exit 13; }
say "slice: all $(wc -l < "$SLICE/MANIFEST.sha256") MANIFEST lines OK"
$PY "$FD/vast/stage_wan.py" --out "$WAN" --check-only > "$OUT/wan-check.log" 2>&1 || { say "ABORT: Wan files differ from the pins"; touch "$FD/MEASURE_FAILED"; exit 13; }
if [ "${SKIP_PREFLIGHT:-0}" != 1 ]; then
  $PY "$FD/vast/fd16_preflight.py" --src "$SRC" --slice "$SLICE" --fd "$FD" --out "$OUT/preflight.json" > "$OUT/preflight.log" 2>&1 \
    || { tail -20 "$OUT/preflight.log"; say "ABORT: preflight failed"; touch "$FD/MEASURE_FAILED"; exit 13; }
fi
say "preflight passed"

cd "$SRC"
run_step train $PY pretrained_sizing.py launch --feats "$SLICE" --wan-dir "$WAN" --configs none,dinov3 \
  --keep "$KEEP" --keep-tag "$KEEP_TAG" --ms 1,2,4,8,16 --sweep-stop-above-line --optstep-every-ok --optstep-min-m 2 \
  --long-steps 50 --ckpt-dir "$FD/ckpt" --report-extras --out "$OUT" --state-dir "$FD/state" --device "$DEVICE" \
  --seed 0 ${TRAIN_EXTRA:-}
run_step infer $PY full_depth_infer.py launch --slice "$SLICE" --vae-path "$SLICE/models/Wan2.2_VAE.safetensors" \
  --layers 16 --keep-tag "$KEEP_TAG" --batches 1,4,8,16 --configs none,dinov3 --weights fp32,bf16 \
  --paths eager,cuda_graph --out "$OUT/infer" --device "$DEVICE" --seed 0 ${INFER_EXTRA:-}
cd "$OUT"
find . -type f ! -name RESULTS.sha256 | LC_ALL=C sort | while read -r f; do sha256sum "$f"; done > RESULTS.sha256
say "RESULTS.sha256: $(wc -l < RESULTS.sha256) files"
if [ "$(awk '$2 != 0' exit-codes.txt | wc -l)" -eq 0 ]; then touch "$FD/MEASURE_DONE"; say "MEASURE DONE"
else touch "$FD/MEASURE_FAILED"; say "MEASURE FAILED: $(tr '\n' ' ' < exit-codes.txt)"; fi
