#!/bin/bash
# fd16_measure.sh: the measurements of the 16-layer sizing check, in order (RUN-vast-16.md section 9; PLAN amendment
# 2026-12-08, measurements 1 to 6). Run on the machine after SETUP_DONE, the DINOv3 copy and the slice push:
#   nohup bash /root/fd16/vast/fd16_measure.sh > /root/fd16/logs/measure.out 2>&1 < /dev/null &
# Its pid goes to $FD/measure.pid, so the timer's soft stop can end the whole tree. Reads RUN_ID and COMMIT from
# $FD/env.sh. Results: $FD/out/$RUN_ID/ (refused if it exists: results are never overwritten).
#   1. nvidia-smi; the slice's MANIFEST (every line), the Wan files against WAN_PINS, fd16_preflight.py;
#   2. training (measurements 1, 2, 3, 5, 6): pretrained_sizing.py launch, keep 0-15, configs none and dinov3, sweep
#      1 2 4 8 always, 16 only if 8 is under the 0.9 line; the global-batch step timed at every ok m >= 2; the long run
#      at the largest m that fits, at most 50 timed steps and at most LONG_BUDGET_S (600) s per config (fewer steps are
#      reported as long_steps_run); the checkpoint and model.pt written and timed; the extras;
#   3. inference (measurement 4): full_depth_infer.py launch, 16 layers, batches 1 4 8 16, fp32 and bf16 weights, eager
#      and CUDA graph, both configs;
#   4. RESULTS.sha256 over every result file, then MEASURE_DONE (both steps exit 0) or MEASURE_FAILED.
# Time rule: the training step runs under `timeout` ending INFER_RESERVE_S (900) s before the soft stop by time
# ($FD/soft_at, written by the armed timer on the machine's clock); the launcher ends cleanly on that TERM and keeps
# what it measured, so the inference step always gets its reserve. A real run (DEVICE=cuda) refuses to start without
# $FD/soft_at. A failed or cut training step does not stop the inference step.
# Dry run on the Mac ONLY (FD16_DRY_RUN=1, DEVICE=cpu): FD, PY, SRC, SLICE, WAN, TRAIN_EXTRA, INFER_EXTRA,
# SKIP_PREFLIGHT=1, TEST_PINS (a test-only pin table for stage_wan.py). With DEVICE=cuda every one of these dry-run
# switches is refused, so the real command line cannot pick one by accident.
set -Eeuo pipefail
FD=${FD:-/root/fd16}; PY=${PY:-python}; SRC=${SRC:-$FD/src}; DEVICE=${DEVICE:-cuda}
SLICE=${SLICE:-/root/data/sizing-slice}; WAN=${WAN:-/root/wan/Wan2.2-TI2V-5B}
KEEP=0-15; KEEP_TAG="first 16 (mentor 2026-12-07)"
INFER_RESERVE_S=${INFER_RESERVE_S:-900}; LONG_BUDGET_S=${LONG_BUDGET_S:-600}
mkdir -p "$FD/logs"; LOGF=$FD/logs/measure.log
. "$FD/vast/fd16_lib.sh"
DRYSET="${SKIP_PREFLIGHT:-}${TRAIN_EXTRA:-}${INFER_EXTRA:-}${TEST_PINS:-}"
if [ "$DEVICE" = cuda ]; then
  [ -z "$DRYSET" ] && [ "${FD16_DRY_RUN:-0}" != 1 ] || { say "ABORT: a dry-run switch is set on a real (cuda) run"; exit 10; }
  [ "$INFER_RESERVE_S" = 900 ] && [ "$LONG_BUDGET_S" = 600 ] || { say "ABORT: INFER_RESERVE_S / LONG_BUDGET_S changed on a real run"; exit 10; }
else
  [ "${FD16_DRY_RUN:-0}" = 1 ] || { say "ABORT: DEVICE=$DEVICE without FD16_DRY_RUN=1"; exit 10; }
fi
. "$FD/env.sh"                                   # RUN_ID, COMMIT
case "${RUN_ID:-}" in ''|*/*|*' '*) say "ABORT: RUN_ID '${RUN_ID:-}' unset or not a plain name"; exit 10 ;; esac
case "${COMMIT:-}" in [0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]*) ;; *) say "ABORT: COMMIT '${COMMIT:-}' is not a git hash"; exit 10 ;; esac
if [ "$DEVICE" = cuda ] && [ ! -s "$FD/soft_at" ]; then say "ABORT: $FD/soft_at missing (the timer is not armed)"; exit 10; fi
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

run_step() {   # name, then the command; in the background so a TERM reaches this script; output to $OUT/<name>.log
  local name=$1 rc=0; shift
  say "=== $name: $*"
  ( "$@" ) > "$OUT/$name.log" 2>&1 &
  CHILD=$!
  wait $CHILD || rc=$?
  CHILD=""
  tail -5 "$OUT/$name.log" | tee -a "$LOGF"
  echo "$name $rc" >> "$OUT/exit-codes.txt"
  say "=== $name exit $rc$( [ $rc = 124 ] && echo ' (its time limit: the launcher kept what it measured)')"
  return 0
}

say "1 preflight (run $RUN_ID, commit $COMMIT, device $DEVICE)"
nvidia-smi > "$OUT/nvidia-smi.txt" 2>&1 || say "nvidia-smi failed (exit $?)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv >> "$OUT/nvidia-smi.txt" 2>&1 || true
( cd "$SLICE" && sha256sum -c --quiet MANIFEST.sha256 ) || { say "ABORT: the slice differs from its MANIFEST"; touch "$FD/MEASURE_FAILED"; exit 13; }
say "slice: all $(wc -l < "$SLICE/MANIFEST.sha256") MANIFEST lines OK"
PINARG=""; [ -n "${TEST_PINS:-}" ] && PINARG="--test-pins $TEST_PINS"
$PY "$FD/vast/stage_wan.py" --out "$WAN" --check-only $PINARG > "$OUT/wan-check.log" 2>&1 || { cat "$OUT/wan-check.log"; say "ABORT: Wan files differ from the pins"; touch "$FD/MEASURE_FAILED"; exit 13; }
if [ "${SKIP_PREFLIGHT:-0}" != 1 ]; then
  $PY "$FD/vast/fd16_preflight.py" --src "$SRC" --slice "$SLICE" --fd "$FD" --out "$OUT/preflight.json" > "$OUT/preflight.log" 2>&1 \
    || { tail -20 "$OUT/preflight.log"; say "ABORT: preflight failed"; touch "$FD/MEASURE_FAILED"; exit 13; }
fi
say "preflight passed"

TO=()
if [ -s "$FD/soft_at" ]; then
  T=$(( $(cat "$FD/soft_at") - $(date +%s) - INFER_RESERVE_S ))
  say "training limit $T s (soft stop by time at machine epoch $(cat "$FD/soft_at") minus $INFER_RESERVE_S s for inference)"
  if [ "$T" -le 60 ]; then say "no time left for training before the inference reserve: training skipped"; echo "train skipped" >> "$OUT/exit-codes.txt"; fi
  TO=(timeout --signal=TERM --kill-after=60 "$T")
fi
cd "$SRC"
if ! grep -q '^train skipped' "$OUT/exit-codes.txt" 2>/dev/null; then
  run_step train ${TO[@]+"${TO[@]}"} $PY pretrained_sizing.py launch --feats "$SLICE" --wan-dir "$WAN" --configs none,dinov3 \
    --keep "$KEEP" --keep-tag "$KEEP_TAG" --ms 1,2,4,8,16 --sweep-stop-above-line --optstep-every-ok --optstep-min-m 2 \
    --long-steps 50 --long-budget-s "$LONG_BUDGET_S" --ckpt-dir "$FD/ckpt" --report-extras --out "$OUT" \
    --state-dir "$FD/state" --device "$DEVICE" --seed 0 ${TRAIN_EXTRA:-}
fi
run_step infer $PY full_depth_infer.py launch --slice "$SLICE" --vae-path "$SLICE/models/Wan2.2_VAE.safetensors" \
  --layers 16 --keep-tag "$KEEP_TAG" --batches 1,4,8,16 --configs none,dinov3 --weights fp32,bf16 \
  --paths eager,cuda_graph --out "$OUT/infer" --device "$DEVICE" --seed 0 ${INFER_EXTRA:-}
cd "$OUT"
find . -type f ! -name RESULTS.sha256 | LC_ALL=C sort | while read -r f; do sha256sum "$f"; done > RESULTS.sha256
say "RESULTS.sha256: $(wc -l < RESULTS.sha256) files"
if [ "$(awk '$2 != 0' exit-codes.txt | wc -l)" -eq 0 ]; then touch "$FD/MEASURE_DONE"; say "MEASURE DONE"
else touch "$FD/MEASURE_FAILED"; say "MEASURE FAILED: $(tr '\n' ' ' < exit-codes.txt)"; fi
