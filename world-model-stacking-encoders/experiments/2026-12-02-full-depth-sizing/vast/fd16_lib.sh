# fd16_lib.sh: shared shell helpers for the 16-layer sizing check on Vast (RUN-vast-16.md). Sourced, not run.
# Works in bash 3.2 (the Mac dry run) and bash 5 (the machine).

# thread caps for every numeric library (the lesson of the stop E rental: uncapped pools oversubscribe the cores)
caps() {
  export OMP_NUM_THREADS=$1 MKL_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 NUMEXPR_NUM_THREADS=$1 \
         VECLIB_MAXIMUM_THREADS=$1 RAYON_NUM_THREADS=$1 TOKENIZERS_PARALLELISM=false
}

# a time-stamped line to stdout and to $LOGF (if set)
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "${LOGF:-/dev/null}"; }

# "pid ppid" for every process: from /proc on Linux (procps may be missing in the image), else ps (the Mac)
pid_ppid() {
  if [ -r /proc/1/status ]; then
    awk '/^PPid:/ {n = split(FILENAME, a, "/"); print a[3], $2}' /proc/[0-9]*/status 2>/dev/null
  else
    ps -eo pid=,ppid=
  fi
}

# the pid and all its descendants
descendants() {
  local all="$1" new="$1" kids p table
  table="$(pid_ppid)"
  while [ -n "$new" ]; do
    kids=""
    for p in $new; do kids="$kids $(echo "$table" | awk -v p="$p" '$2 == p {print $1}')"; done
    new="$(echo $kids)"
    [ -n "$new" ] && all="$all $new"
  done
  echo $all
}

# TERM every process of the trees, wait up to KILL_WAIT_S (30) seconds, then KILL what is left
kill_tree() {
  local tree="" alive="" p i
  for p in "$@"; do [ -n "$p" ] && tree="$tree $(descendants "$p")"; done
  tree="$(echo $tree)"
  [ -z "$tree" ] && return 0
  kill -TERM $tree 2>/dev/null || true
  for i in $(seq 1 "${KILL_WAIT_S:-30}"); do
    alive=""
    for p in $tree; do kill -0 "$p" 2>/dev/null && alive="$alive $p"; done
    [ -z "$alive" ] && break
    sleep 1
  done
  [ -n "$alive" ] && { echo "still alive after TERM, KILL:$alive"; kill -KILL $alive 2>/dev/null || true; }
  return 0
}
