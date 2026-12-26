#!/bin/bash
# usage: passes.sh ROOT STARTS_DIR CONFIG COMMIT -- the audio arguments of stope_run.sh
# One short pass on FIRST starts, then every start intact, with exchanged ears and without audio, in that order, then the reading. A pass that is not
# clean ends the run. Starts without an outcome are driven once more, and one that fails again is left out of all three (PLAN amendment 2026-12-26, item 8).
# exit 0 read, 5 a pass did not run, 6 a check said no
set -eEuo pipefail
[ $# -ge 5 ] && [ "$5" = -- ] || { echo "usage: passes.sh ROOT STARTS_DIR CONFIG COMMIT -- AUDIO_ARGS"; exit 2; }
ROOT=$1; D=$2; CFG=$3; COMMIT=$4; shift 5
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=${SIDE_PY:-python}; PASS=${SIDE_PASS:-$HERE/stope_run.sh}; FIRST=${SIDE_FIRST:-4}
[ ! -e "$ROOT" ] || { echo "$ROOT exists; never overwritten"; exit 2; }
for f in starts.parquet ids.txt starts.jsonl exp-config.yaml; do [ -s "$D/$f" ] || { echo "no $D/$f"; exit 2; }; done
mkdir -p "$ROOT"
cd "$HERE"
step() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ROOT/steps.log"; }
drive() {
  local root=$1 condition=$2; shift 2
  "$PY" stope_analyze.py --config "$CFG" init-run "$root"
  RC=0; bash "$PASS" --variant T --condition "$condition" --config "$CFG" --run-root "$root" --ids "$root/ids.txt" --repo-commit "$COMMIT" \
    --exp-config "$D/exp-config.yaml" --walk-cap "$@" || RC=$?
}
check() {
  local rc=0
  "$PY" side_loop.py check "$@" --starts "$D/starts.jsonl" | tee -a "$ROOT/steps.log" || rc=$?
  [ $rc -eq 0 ] || { step "ENDED: a pass is not clean, nothing is read"; exit 6; }
}
step "the first $FIRST starts, intact: does a pass begin and end as written"
mkdir -p "$ROOT/first/intact"
head -n "$FIRST" "$D/ids.txt" > "$ROOT/first/intact/ids.txt"
drive "$ROOT/first/intact" intact --subset-of "$D/ids.txt" "$@"
check --root "$ROOT/first" --condition intact --ids "$ROOT/first/intact/ids.txt" --out "$ROOT/first.json" --left "$ROOT/first.left"
if [ $RC -ne 0 ] || [ -s "$ROOT/first.left" ]; then step "ENDED: the first starts did not all run (exit $RC)"; exit 5; fi
for C in intact exchanged off; do
  S=$C; [ $C != exchanged ] || S=swapped
  step "all starts, $C"
  mkdir -p "$ROOT/$S"
  cp "$D/ids.txt" "$ROOT/$S/ids.txt"
  drive "$ROOT/$S" $S "$@"
  step "$C: the pass ended with $RC"
  check --root "$ROOT" --condition $C --out "$ROOT/$C.json" --left "$ROOT/$C.left"
  if [ -s "$ROOT/$C.left" ]; then
    step "$C: $(wc -l < "$ROOT/$C.left" | tr -d ' ') starts without an outcome, once more"
    mkdir -p "$ROOT/$S-resume1"
    cp "$ROOT/$C.left" "$ROOT/$S-resume1/ids.txt"
    drive "$ROOT/$S-resume1" $S --subset-of "$D/ids.txt" "$@"
    step "$C: the second try ended with $RC"
    check --root "$ROOT" --condition $C --out "$ROOT/$C.json" --left "$ROOT/$C.left"
  fi
done
rc=0; "$PY" side_loop.py read --root "$ROOT" --starts "$D/starts.jsonl" --out "$ROOT/read.json" | tee -a "$ROOT/steps.log" || rc=$?
[ $rc -eq 0 ] || { step "ENDED: not read"; exit 6; }
step "done"
