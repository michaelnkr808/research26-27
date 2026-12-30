#!/bin/bash
# usage: passes.sh ROOT STARTS_DIR CONFIG COMMIT -- the audio arguments of stope_run.sh (absolute paths)
# One short pass on FIRST starts, then every start intact, with exchanged ears and without audio, in that order, then the reading. A pass that is not
# clean ends the run. The client stops at a start that fails; that start is tried once more, and if it fails again it is set aside, the rest is driven
# on, and it is left out of all three conditions (PLAN amendment 2026-12-26, item 8). More than ASIDE starts set aside, or more
# than TRIES further tries, in a condition end the run.
# SIDE_DRAWN: the whole list the starts were taken from, if some were left out as inaudible: every start keeps its place in it, and with it its sound's start.
# exit 0 read, 5 a pass did not run, 6 a check said no, 7 no time for the passes left
set -eEuo pipefail
[ $# -ge 5 ] && [ "$5" = -- ] || { echo "usage: passes.sh ROOT STARTS_DIR CONFIG COMMIT -- AUDIO_ARGS"; exit 2; }
ROOT=$1; D=$2; CFG=$3; COMMIT=$4; shift 5
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=${SIDE_PY:-python}; PASS=${SIDE_PASS:-$HERE/stope_run.sh}; FIRST=${SIDE_FIRST:-4}; ASIDE=${SIDE_ASIDE:-3}; TRIES=${SIDE_TRIES:-10}; STOP_AT=${SIDE_STOP_AT:-}; RESERVE=${SIDE_RESERVE_S:-1800}; DRAWN=${SIDE_DRAWN:-$D/ids.txt}
for p in "$ROOT" "$D" "$CFG" "$DRAWN"; do [ "${p:0:1}" = / ] || { echo "$p is not an absolute path"; exit 2; }; done
[ ! -e "$ROOT" ] || { echo "$ROOT exists; never overwritten"; exit 2; }
for f in starts.parquet ids.txt starts.jsonl exp-config.yaml; do [ -s "$D/$f" ] || { echo "no $D/$f"; exit 2; }; done
[ -s "$DRAWN" ] || { echo "no $DRAWN"; exit 2; }
WHOLE=(); cmp -s "$DRAWN" "$D/ids.txt" || WHOLE=(--subset-of "$DRAWN")
mkdir -p "$ROOT"
cd "$HERE"
step() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ROOT/steps.log"; }
count() { wc -l < "$1" | tr -d ' '; }
drive() {
  local root=$1 condition=$2; shift 2
  "$PY" stope_analyze.py --config "$CFG" init-run "$root"
  RC=0; bash "$PASS" --variant T --condition "$condition" --config "$CFG" --run-root "$root" --ids "$root/ids.txt" --repo-commit "$COMMIT" \
    --exp-config "$D/exp-config.yaml" --walk-cap "$@" || RC=$?
}
check() {
  local rc=0
  "$PY" side_loop.py check "$@" --starts "$D/starts.jsonl" 2>&1 | tee -a "$ROOT/steps.log" || rc=$?
  [ $rc -eq 0 ] || { step "ENDED: a pass is not clean, nothing is read"; exit 6; }
}
step "the first $FIRST starts, intact: does a pass begin and end as written"
mkdir -p "$ROOT/first/intact"
head -n "$FIRST" "$D/ids.txt" > "$ROOT/first/intact/ids.txt"
drive "$ROOT/first/intact" intact --subset-of "$DRAWN" "$@"
check --root "$ROOT/first" --condition intact --ids "$ROOT/first/intact/ids.txt" --out "$ROOT/first.json" --left "$ROOT/first.left"
if [ $RC -ne 0 ] || [ -s "$ROOT/first.left" ]; then step "ENDED: the first starts did not all run (exit $RC)"; exit 5; fi
LONG=0; BEGAN=$(date +%s)
for C in intact exchanged off; do
  if [ $LONG -gt 0 ] && [ -n "$STOP_AT" ]; then
    T=$(date +%s); NEED=$(( (T - BEGAN) * (3 - LONG) / LONG + RESERVE ))
    [ $((T + NEED)) -le "$STOP_AT" ] || { step "ENDED: no time: the passes left need $((NEED / 60)) min with the reserve, $(( (STOP_AT - T) / 60 )) are left before the stop"; exit 7; }
  fi
  LONG=$((LONG + 1))
  S=$C; [ $C != exchanged ] || S=swapped
  LEFT="$ROOT/$C.left"; GONE="$ROOT/$C.aside"; NOW="$ROOT/$S"; SUBSET=(${WHOLE[@]+"${WHOLE[@]}"}); N=0; LAST=""; DEAD=0
  : > "$GONE"
  cp "$D/ids.txt" "$ROOT/$C.next"
  step "all starts, $C"
  while :; do
    mkdir -p "$NOW"
    mv "$ROOT/$C.next" "$NOW/ids.txt"
    drive "$NOW" $S ${SUBSET[@]+"${SUBSET[@]}"} "$@"
    step "$C: the pass ended with $RC"
    check --root "$ROOT" --condition $C --out "$ROOT/$C.json" --left "$LEFT" --aside "$GONE"
    [ -s "$LEFT" ] || break
    HEAD=$(head -n 1 "$LEFT")
    if [ ! -e "$NOW/runs/T/stope_client_queries.jsonl" ]; then
      DEAD=$((DEAD + 1)); LAST=""
      [ $DEAD -lt 2 ] || { step "ENDED: $C: the client did not begin, twice"; exit 5; }
      step "$C: the client did not begin; once more"
    else
      DEAD=0
    fi
    if [ $DEAD -gt 0 ]; then
      :
    elif [ "$HEAD" = "$LAST" ]; then
      echo "$HEAD" >> "$GONE"; LAST=""
      step "$C: the client ended twice at the same start, which is set aside ($(count "$GONE") so far); the client's log says why"
      [ "$(count "$GONE")" -le "$ASIDE" ] || { step "ENDED: $C: more than $ASIDE starts failed twice"; exit 5; }
      tail -n +2 "$LEFT" > "$LEFT.rest"; mv "$LEFT.rest" "$LEFT"
      [ -s "$LEFT" ] || break
    else
      LAST=$HEAD
    fi
    [ $N -lt "$TRIES" ] || { step "ENDED: $C: $TRIES further tries were not enough"; exit 5; }
    N=$((N + 1)); NOW="$ROOT/$S-resume$N"; SUBSET=(--subset-of "$DRAWN")
    step "$C: $(count "$LEFT") starts without an outcome, go on with them"
    cp "$LEFT" "$ROOT/$C.next"
  done
done
rc=0; "$PY" side_loop.py read --root "$ROOT" --starts "$D/starts.jsonl" --out "$ROOT/read.json" 2>&1 | tee -a "$ROOT/steps.log" || rc=$?
[ $rc -eq 0 ] || { step "ENDED: not read"; exit 6; }
step "done"
