# Sourced first by every block script, after it sets BLOCK (its name) and KIND (SETUP, RUN or RECHECK).
# Stop A's header (RUN-stopa.md 2c) with: the dry mode, the thread caps, the conda helper, and the tree-kill cleanup.
source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
O=$TR/out/$(cat $TR/run_name); STOP_AT=$(cat $TR/stop_at)
mkdir -p $O/blocks $O/env
set -Eeuo pipefail
# on any failure: drop the token (setup only), write the marker the timer watches, then the manifest of what exists
trap 'rc=$?; echo "$(date -u +%FT%TZ) $BLOCK FAILED (exit $rc) at line $LINENO: $BASH_COMMAND" | tee -a $O/steps.log; if [ "$BLOCK" = setup ]; then rm -f $HFT; fi; touch $O/${KIND}_FAILED; python3 $S2/src/make_manifest.py $O > /dev/null || true' ERR
step() { echo "$(date -u +%FT%TZ) $BLOCK $*" | tee -a $O/steps.log; }

# ---------------------------------------------------------------- dry mode (TRAIN_DRY=1): every external command logged
DRY=${TRAIN_DRY:-0}
dlog() {   # one write per line, so background stubs (nvidia-smi in trial.sh) cannot interleave with it
  local a line="DRY"$'\t'"$BLOCK"$'\t'"$PWD"
  for a in "$@"; do line="$line"$'\t'"$a"; done
  printf '%s\n' "$line" >> $TR/dry.log
}
dry_fake() { [ -z "${TRAIN_DRY_FAKE:-}" ] || "${TRAIN_DRY_PY:?}" "$TRAIN_DRY_FAKE" "$@"; }
if [ "$DRY" = 1 ]; then
  conda() { dlog conda "$@"; }
  python() { dlog python "$@"; dry_fake python "$@"; }
  python3() { dlog python3 "$@"; dry_fake python "$@"; }
  pip() { dlog pip "$@"; }
  hf() { dlog hf "$@"; }
  vastai() { dlog vastai "$@"; }
  rsync() { dlog rsync "$@"; }
  nvidia-smi() { dlog nvidia-smi "$@"; }
  nvcc() { dlog nvcc "$@"; }
  apt-get() { dlog apt-get "$@"; }
  wget() { dlog wget "$@"; }
  curl() { dlog curl "$@"; }
  git() { dlog git "$@"; }
  sha256sum() { dlog sha256sum "$@"; [ -z "${TRAIN_DRY_FAKE:-}" ] || { dry_fake sha256sum "$@"; return; }; [ -t 0 ] || cat > /dev/null; }   # drains a pipe (no SIGPIPE upstream)
  nohup() { dlog nohup "$@"; }
  stdbuf() { dlog stdbuf "$@"; [ -z "${TRAIN_DRY_FAKE:-}" ] || { shift; "$@"; }; }
  lscpu() { dlog lscpu "$@"; }
  free() { dlog free "$@"; }
  df() { dlog df "$@"; }
  nproc() { dlog nproc "$@"; }
  timeout() { dlog timeout "$@"; }
fi
# an external command called by path or through bash/env (dry: logged, not run)
ext() { if [ "$DRY" = 1 ]; then dlog "$@"; dry_fake "$@"; else "$@"; fi; }
# a check on a file the machine's commands write (dry: logged, passes)
chk() { if [ "$DRY" = 1 ]; then dlog chk "$@"; else "$@"; fi; }
# one config value (stopa_measure.py value, which refuses a value left pending). Dry: the call is logged and the value
# read by the Mac's python (TRAIN_DRY_PY) from the same config (TRAIN_DRY_CFG: a copy with the owner's values set).
val() {
  if [ "$DRY" = 1 ]; then
    dlog python $X/src/stopa_measure.py value --config $CFG --key "$@"
    ${TRAIN_DRY_PY:?TRAIN_DRY_PY must name the Mac python in dry mode} $X/src/stopa_measure.py value --config $CFG --key "$@"
  else
    $WPY $X/src/stopa_measure.py value --config $CFG --key "$@"
  fi
}
# a captured output of a machine command (dry: the given placeholder)
cap() { local ph=$1; shift; if [ "$DRY" = 1 ]; then dlog "$@"; echo "$ph"; else "$@"; fi; }
# conda: cact <conda root> <env> (set +u around activate: conda's scripts read unset variables)
cact() { if [ "$DRY" = 1 ]; then dlog cact "$@"; return 0; fi; set +u; source $1/etc/profile.d/conda.sh; conda activate $2; set -u; }
cdeact() { if [ "$DRY" = 1 ]; then dlog cdeact; return 0; fi; set +u; conda deactivate; set -u; }
# conda install inside an activated environment: conda's shell function re-runs the activation scripts afterwards, and
# cuda-nvcc's reads an unset variable (NVCC_PREPEND_FLAGS), which under set -u ended env_wnm with no marker (train-v1,
# first setup, 2026-12-07). Same guard as cact.
cconda() { set +u; conda "$@"; set -u; }
# thread caps (RUN-stopa.md section 7: train.threads for the training side; 1 per worker for the export)
caps() { export OMP_NUM_THREADS=$1 MKL_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 NUMEXPR_NUM_THREADS=$1 RAYON_NUM_THREADS=$1 OPENCV_FOR_THREADS_NUM=$1; }
ulimit -n 65536 2>/dev/null || ulimit -n 8192 2>/dev/null || true   # stop D's reading stopped at 1024 open files
hub() {
  local n log=$O/env/hub-$BLOCK.log
  for n in $(seq 12); do
    if "$@" 2>&1 | tee $log; then return 0; fi
    if grep -qE '40[13] Client Error|GatedRepoError|LocalTokenNotFoundError' $log; then step "the Hub does not let this token in: not tried again"; return 1; fi
    step "the Hub refused or broke off, try $n of 12"
    [ $n = 12 ] || sleep ${HUB_WAIT_S:-330}
  done
  return 1
}
wait_upload() {
  local began; began=$(date +%s)
  until [ -f $TR/UPLOAD_DONE ]; do
    if [ $1 != none ] && [ $(( $(date +%s) - began )) -ge $(( $1 * 60 )) ]; then step "the upload has not arrived within $1 min (upload_wait_min)"; return 1; fi
    sleep ${UPLOAD_POLL_S:-30}
  done
}
# a directory the machine's setup creates (dry: made empty so the block can cd into it)
need_dir() { if [ "$DRY" = 1 ]; then mkdir -p "$1"; fi; }

# ---------------------------------------------------------------- started processes and their whole trees (stope_run.sh)
BGPIDS=""
start_bg() { "$@" & BGPIDS="$BGPIDS $!"; }
descendants() {   # the pid and all its descendants, by parent pid (bash 3.2 compatible)
  local all="$1" new="$1" kids p
  while [ -n "$new" ]; do
    kids=""
    for p in $new; do kids="$kids $(ps -eo pid=,ppid= | awk -v p="$p" '$2 == p {print $1}')"; done
    new="$(echo $kids)"
    [ -n "$new" ] && all="$all $new"
  done
  echo $all
}
kill_tree() {     # TERM every process of the trees, 30 s, then KILL what is left
  local tree="" alive="" p i
  for p in "$@"; do [ -n "$p" ] && tree="$tree $(descendants "$p")"; done
  tree="$(echo $tree)"
  [ -z "$tree" ] && return 0
  kill -TERM $tree 2>/dev/null || true
  for i in $(seq 1 30); do
    alive=""; for p in $tree; do kill -0 "$p" 2>/dev/null && alive="$alive $p"; done
    [ -z "$alive" ] && break
    sleep 1
  done
  [ -n "$alive" ] && { echo "still alive after TERM and 30 s, KILL:$alive"; kill -KILL $alive 2>/dev/null || true; }
  return 0
}
cleanup() { local rc=$?; trap - EXIT; kill_tree $BGPIDS; exit $rc; }
trap cleanup EXIT

# dry walk only: TRAIN_DRY_DIE=<block> makes that block die the way stop E's did (an unbound variable under set -u,
# which skips the ERR trap and writes no marker), so the test can check main.sh's RUN_FAILED fallback
if [ "$DRY" = 1 ] && [ "${TRAIN_DRY_DIE:-}" = "$BLOCK" ]; then : "$TRAIN_DRY_UNBOUND_FOR_THE_TEST"; fi
