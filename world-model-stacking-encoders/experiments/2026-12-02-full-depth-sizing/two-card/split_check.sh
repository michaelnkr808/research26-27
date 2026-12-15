#!/bin/bash
# The in-pod driver of the two-card check: experiments/2026-12-02-full-depth-sizing/PLAN.md, amendment 2026-12-10,
# sections 3 and 5, and its 2026-12-11 clarification (two Jobs); the steps around it in RUN-two-card-check.md.
# PART (1, 2 or recheck, required) picks the Job: 1 runs preflight and part 1, 2 runs preflight and part 2, recheck runs
# preflight and the re-check of part 1 (PLAN.md amendment 2026-12-14, sections 4 to 6 and 9; Sign-off 12 option (ii)
# and 13).
#   preflight  two cards of one name, torch totals, the /src hashes (checked by the manifest before this script), the
#              Wan files and the slice staged on pod-local disk and checked against their sha256
#   part 1     dinov3 then none, 8 layers, split 0-3 | 4-7: one state, A1 A2 A3 on card 0, S1 S2 on the split pair,
#              the verdict, the harness resume runs, the model.pt check, the trainer resume across layouts
#   part 2     dinov3 then none, 16 layers, split 0-7 | 8-15: the launcher in split mode as fd16-run1 ran it
#   recheck    dinov3 then none, 8 layers, split 0-3 | 4-7: one state; the remaining-time check; the warn-only two-step
#              run; the gate (A1 A2 A3 strict); then the arm the gate picks: primary (S1 S2 strict, P1 to P3, the
#              harness item, the strict trainer item or its fallback) or repeats (A1 S1 .. A5 S5, the hard items, the
#              all-pairs rule, the harness item, the repeats trainer item); every run with --attn-probe
# Each part is its own Job with its own SUMMARY; Job 2 is asked for only after Job 1 passes and the lead has read it.
# Exit: 0 every check passed; 1 a check failed or a step did not finish; 10 the environment or an argument is wrong;
# 11 the results folder exists; 12 staging failed; 13 a staged file differs from its sha256; 14 too little disk;
# 15 the Python setup failed; 21 the two cards differ, or are not the card type rendered; 22 nvidia-smi or the torch
# card read did not answer in time; 30 a remaining-time check stopped the re-check (decision item 8, no verdict);
# 143 stopped by a signal (the running step's process group is stopped first). The re-check also ends 1 when part 1
# fails (Outcomes (e)) and 30 when a configuration did not finish.
set -euo pipefail

T0=$(date +%s)
DRY=${SPLIT_CHECK_DRY_RUN:-0}
PART=${PART:-}
DECLARED=0
SAMPLER=""
CHILD=""
STATE=preflight

die() { echo "ABORT: $2"; DECLARED=$1; exit $1; }
now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
phase() {
  echo "=== PHASE $1 $(now) t=$(( $(date +%s) - T0 ))s"
  if [ -n "${GPUCSV:-}" ] && [ -f "$GPUCSV" ]; then echo "#phase $1 $(date +%s)" >> "$GPUCSV"; fi
  if [ "$PART" = recheck ] && [ -n "${RES:-}" ] && [ -d "$RES" ]; then echo "$1 $(date +%s)" >> "$RES/phases.txt"; fi
}

DRY_VARS="DEVICES KEEP8 SPLIT8 KEEP16 SPLIT16 MS16 M8 LONG_STEPS8 LONG_STEPS16 BUDGET16 HARNESS_EXTRA TRAIN_EXTRA
 WAN_PINS_FILE SKIP_PIP SKIP_CARDS NEED_WORK_GB CONFIGS NVSMI CARD_TIMEOUT_S TORCH_CARD_TIMEOUT_S EXPECT_PPC
 POD_DEADLINE_S DRY_FAULTS"
case "$PART" in 1|2|recheck) ;; *) die 10 "PART must be 1 or 2 or recheck, got '$PART'";; esac
if [ "$DRY" = 1 ]; then
  echo "DRY RUN (SPLIT_CHECK_DRY_RUN=1): sizes and devices may come from the environment; refused on CUDA devices"
  case "${DEVICES:-}" in *cuda*|"") die 10 "a dry run needs DEVICES set to non-CUDA devices, got '${DEVICES:-}'";; esac
elif [ "$DRY" = 0 ]; then
  for v in $DRY_VARS; do
    if [ -n "${!v+x}" ]; then die 10 "$v is set; it is a dry-run setting and a real run takes none"; fi
  done
else
  die 10 "SPLIT_CHECK_DRY_RUN must be 0 or 1, got '$DRY'"
fi

DEVICES=${DEVICES:-cuda:0,cuda:1}
D0=${DEVICES%%,*}
KEEP8=${KEEP8:-0-7}
SPLIT8=${SPLIT8:-4}
KEEP16=${KEEP16:-0-15}
SPLIT16=${SPLIT16:-8}
MS16=${MS16:-1,2,4,8}
M8=${M8:-4}
LONG_STEPS8=${LONG_STEPS8:-4}
LONG_STEPS16=${LONG_STEPS16:-50}
BUDGET16=${BUDGET16:-600}
HARNESS_EXTRA=${HARNESS_EXTRA:-}
TRAIN_EXTRA=${TRAIN_EXTRA:-}
SKIP_PIP=${SKIP_PIP:-0}
SKIP_CARDS=${SKIP_CARDS:-0}
case "$PART" in
  1) NEED_WORK_GB=${NEED_WORK_GB:-110};;
  2) NEED_WORK_GB=${NEED_WORK_GB:-62};;
  *) NEED_WORK_GB=${NEED_WORK_GB:-170};;
esac
POD_DEADLINE_S=${POD_DEADLINE_S:-9000}
POD_T0=${POD_T0:-$T0}
DRY_FAULTS=${DRY_FAULTS:-}
GUARD_CKPT_S=320
GUARD_REC_S=250
GUARD_TWO_S=195
GUARD_TRAIN_S=125
POD_START_ALLOWANCE_S=300
NEED_ARM_S=3975
NEED_REPEATS_S=3300
NEED_TFALLBACK_S=1100
STRICT="env CUBLAS_WORKSPACE_CONFIG=:4096:8"
CONFIGS=${CONFIGS:-dinov3 none}
NVSMI=${NVSMI:-nvidia-smi}
CARD_TIMEOUT_S=${CARD_TIMEOUT_S:-120}
TORCH_CARD_TIMEOUT_S=${TORCH_CARD_TIMEOUT_S:-300}
EXPECT_PPC=${EXPECT_PPC:-dinov3=1693031424,1591248071}
KEEP_TAG="first 16 (mentor 2026-12-07)"
PY=${PY:-python}
SRC=${SRC:-/src}
WORK=${WORK:-/work}

for v in RES SLICE_SRC WAN_SRC SRC_GIT_COMMIT EXPECT_CARD; do
  [ -n "${!v:-}" ] || die 10 "$v is not set"
done
[[ "$SRC_GIT_COMMIT" =~ ^[0-9a-f]{40}$ ]] || die 10 "SRC_GIT_COMMIT is not a 40-hex commit: '$SRC_GIT_COMMIT'"
[[ "$M8" =~ ^[0-9]+$ && "$LONG_STEPS8" =~ ^[0-9]+$ && "$LONG_STEPS16" =~ ^[0-9]+$ && "$SPLIT8" =~ ^[0-9]+$ \
   && "$SPLIT16" =~ ^[0-9]+$ && "$NEED_WORK_GB" =~ ^[0-9]+$ && "$CARD_TIMEOUT_S" =~ ^[0-9]+$ \
   && "$TORCH_CARD_TIMEOUT_S" =~ ^[0-9]+$ && "$POD_DEADLINE_S" =~ ^[0-9]+$ && "$POD_T0" =~ ^[0-9]+$ ]] \
  || die 10 "a size or time setting is not a whole number"
if [ "$PART" = recheck ] && [ -n "${CUBLAS_WORKSPACE_CONFIG+x}" ]; then
  die 10 "CUBLAS_WORKSPACE_CONFIG is set in the driver's environment; the re-check sets it for each deterministic process only"
fi
[[ "$EXPECT_PPC" =~ ^[a-z0-9_-]+=[0-9]+,[0-9]+( [a-z0-9_-]+=[0-9]+,[0-9]+)*$ ]] \
  || die 10 "EXPECT_PPC must read 'config=card0,card1 ...', got '$EXPECT_PPC'"
for f in pretrained_sizing.py pretrained_train.py two_card_split.py step_records.py proxy_wam.py \
         action_expert_init.py diagnostics.py t5_cache.py setup_env.sh split_check_tools.py pairs_rule.py; do
  [ -f "$SRC/$f" ] || die 10 "$SRC/$f missing"
done
for t in sha256sum dd seq awk find wc df du; do
  command -v $t > /dev/null || die 10 "the tool $t is missing"
done
[ -d "$SLICE_SRC" ] && [ -f "$SLICE_SRC/MANIFEST.sha256" ] || die 10 "slice $SLICE_SRC or its MANIFEST.sha256 missing"
[ -d "$WAN_SRC" ] || die 10 "Wan folder $WAN_SRC missing"
[ "$(echo $CONFIGS)" = "dinov3 none" ] || [ "$DRY" = 1 ] || die 10 "CONFIGS must be 'dinov3 none'"

mkdir -p "$(dirname "$RES")"
mkdir "$RES" 2> /dev/null || die 11 "results folder $RES exists (or cannot be made); a new try needs a new TRY"
if [ "$PART" = recheck ]; then PDIR=rc; else PDIR=p$PART; fi
mkdir -p "$RES/logs" "$RES/$PDIR" "$WORK"
CHECKS=$RES/checks.txt
GPUCSV=$RES/gpu.csv
: > "$CHECKS"
: > "$GPUCSV"
exec > >(tee -a "$RES/split-check.log") 2>&1
TEEPID=$!

record() { echo "$1 $2 ${3:-}" >> "$CHECKS"; echo "[check] $1: $2 ${3:-}"; }

jpass() {
  "$PY" -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("pass") is True else 1)' "$1"
}

with_timeout() {
  local secs=$1 pid i=0 rc=0
  shift
  "$@" &
  pid=$!
  while kill -0 "$pid" 2> /dev/null; do
    if [ $i -ge "$secs" ]; then kill -KILL "$pid" 2> /dev/null; return 124; fi
    sleep 1
    i=$((i + 1))
  done
  wait "$pid" || rc=$?
  return $rc
}

run() {
  local name=$1 rc=0
  shift
  echo "=== RUN $name $(now): $*"
  if [ "$DRY" = 1 ] && has_fault "exit:$name"; then
    echo "[dry-fault] DRY RUN ONLY: $name is not run and ends with exit 7" | tee "$RES/logs/$name.log"
    return 7
  fi
  set -m
  ( set +m; set -o pipefail; "$@" 2>&1 | tee "$RES/logs/$name.log" ) &
  CHILD=$!
  set +m
  wait "$CHILD" || rc=$?
  CHILD=""
  echo "=== RUN $name exit $rc ($(( $(date +%s) - T0 ))s)"
  return $rc
}

file_blocks() {
  local f n
  find "$RES" -type f \( -name '*.json' -o -name '*.txt' -o -name '*.csv' \) ! -path '*/ckpt/*' | LC_ALL=C sort |
  while IFS= read -r f; do
    n=$(wc -c < "$f" | tr -d ' ')
    if [ "$PART" = recheck ] && { [ "$n" -gt 102400 ] || case $f in */records/*|*pairs-*.json) true;; *) false;; esac; }; then
      echo "=== FILEGZ ${f#$RES/} sha256 $(sha256sum < "$f" | cut -d' ' -f1) bytes $n"
      "$PY" -c 'import base64, gzip, sys; sys.stdout.write(base64.encodebytes(gzip.compress(open(sys.argv[1], "rb").read(), 9, mtime=0)).decode())' "$f"
      echo "=== END ${f#$RES/}"
    else
      echo "=== FILE ${f#$RES/} sha256 $(sha256sum < "$f" | cut -d' ' -f1) bytes $n"
      cat "$f"; echo
      echo "=== END ${f#$RES/}"
    fi
  done
}

gpu_phase_summary() {
  [ -s "$GPUCSV" ] || return 0
  awk -F', ' 'BEGIN{p="start"} /^#phase/{split($0, a, " "); p=a[2]; next}
    NF>=4 {v=$3; sub(/ %/,"",v); k=p" card "$2; s[k]+=v; n[k]++}
    END{for (k in n) printf "[gpu-summary] %s: %d samples, mean %.1f%%\n", k, n[k], s[k]/n[k]}' "$GPUCSV" | LC_ALL=C sort
}

stop_children() {
  local i=0 p
  if [ -n "$CHILD" ]; then
    echo "[stop] stopping the running step, process group $CHILD"
    kill -TERM -- "-$CHILD" 2> /dev/null
    while kill -0 -- "-$CHILD" 2> /dev/null && [ $i -lt 30 ]; do sleep 1; i=$((i + 1)); done
    if kill -0 -- "-$CHILD" 2> /dev/null; then
      echo "[stop] process group $CHILD still running after 30 s: KILL"
      kill -KILL -- "-$CHILD" 2> /dev/null
    fi
    wait "$CHILD" 2> /dev/null
    echo "[stop] the running step ended after $i s"
    CHILD=""
  fi
  for p in $(jobs -p); do kill "$p" 2> /dev/null; done
  [ -n "$SAMPLER" ] && kill "$SAMPLER" 2> /dev/null
}

finish() {
  local rc=$?
  set +e
  trap - EXIT TERM INT
  case $rc in 10|11|12|13|14|15|21|22|30) [ "$DECLARED" = "$rc" ] || { echo "[exit] code $rc came from a tool, not this script; reporting 1"; rc=1; } ;; esac
  stop_children
  phase end
  echo "=== PHASE cleanup: state $STATE"
  rm -rf "$WORK/p1" "$WORK/p2state" "$WORK/rc" "$WORK/wan" "$WORK/slice"
  for c in $CONFIGS; do
    if [ -d "$RES/p2/$c/ckpt" ]; then
      ls -la "$RES/p2/$c/ckpt"
      rm -rf "$RES/p2/$c/ckpt"
      echo "[cleanup] removed $RES/p2/$c/ckpt, a checkpoint folder this Job left on the runs volume"
    fi
  done
  gpu_phase_summary
  echo "[cgroup] memory.peak $(cat /sys/fs/cgroup/memory.peak 2> /dev/null || echo n/a) bytes, memory.current $(cat /sys/fs/cgroup/memory.current 2> /dev/null || echo n/a) bytes"
  echo "[cgroup] $(grep -E '^anon ' /sys/fs/cgroup/memory.stat 2> /dev/null || echo 'anon n/a') (bytes, at exit); $(grep -E '^file ' /sys/fs/cgroup/memory.stat 2> /dev/null || echo 'file n/a') (page cache)"
  echo "[disk] peak use of $WORK: $(cat "$RES/disk-peak.txt" 2> /dev/null || echo n/a)"
  if [ "$PART" = recheck ]; then
    echo "memory.peak $(cat /sys/fs/cgroup/memory.peak 2> /dev/null || echo n/a) bytes" > "$RES/cgroup.txt"
    "$PY" "$SRC/split_check_tools.py" recheck-summary --checks "$CHECKS" --res "$RES" --configs "$CONFIGS" \
      --out-json "$RES/recheck-verdict.json" --out-text "$RES/summary.txt"
    file_blocks
    echo "=== SUMMARY"
    cat "$RES/summary.txt" 2> /dev/null || echo "no summary was written"
    echo "driver log: $(wc -c < "$RES/split-check.log" | tr -d ' ') bytes when this line was printed, about (the FILE and FILEGZ blocks before it included)"
    echo "=== END SUMMARY"
    OVERALL=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["overall"])' "$RES/recheck-verdict.json" \
      2> /dev/null || echo unknown)
    if [ $rc = 0 ]; then
      case "$OVERALL" in pass) rc=0;; fail) rc=1;; item8) rc=30;; *) rc=1;; esac
      [ "$STATE" = done ] || rc=1
    fi
  else
    file_blocks
    "$PY" "$SRC/split_check_tools.py" summary --part "$PART" --checks "$CHECKS" --res "$RES" --configs "$CONFIGS"
    if [ $rc = 0 ] && grep -qv ' pass ' "$CHECKS"; then rc=1; fi
    if [ $rc = 0 ] && [ "$STATE" != done ]; then rc=1; fi
  fi
  echo "[checks] $(grep -c ' pass ' "$CHECKS") pass, $(grep -vc ' pass ' "$CHECKS") not pass"
  echo "$(now) === exit $rc"
  exec 1>&- 2>&-
  wait "$TEEPID" 2> /dev/null
  exit $rc
}
trap finish EXIT
trap 'echo "=== SIGNAL received $(now): stopping"; exit 143' TERM INT

disk_mark() {
  local used
  used=$(du -sk "$WORK" 2> /dev/null | awk '{print $1}')
  echo "[disk] $1: $WORK holds $(( used / 1048576 )) GiB ($used KiB)"
  if [ ! -f "$RES/disk-peak.txt" ] || [ "$used" -gt "$(cut -d' ' -f1 "$RES/disk-peak.txt")" ]; then
    echo "$used KiB at $1" > "$RES/disk-peak.txt"
  fi
}

phase preflight
echo "PART=$PART SRC_GIT_COMMIT=$SRC_GIT_COMMIT RES=$RES SLICE_SRC=$SLICE_SRC WAN_SRC=$WAN_SRC EXPECT_CARD='$EXPECT_CARD' DEVICES=$DEVICES"
echo "sizes: 8 layers $KEEP8 split $SPLIT8 micro-batch $M8 long-steps $LONG_STEPS8; 16 layers $KEEP16 split $SPLIT16 ms $MS16 long-steps $LONG_STEPS16 budget $BUDGET16 s; configs $CONFIGS"
echo "cores $(getconf _NPROCESSORS_ONLN)"
for f in $(cd "$SRC" && ls); do [ -f "$SRC/$f" ] && echo "[src] $(sha256sum < "$SRC/$f" | cut -d' ' -f1)  $f"; done

command -v "$NVSMI" > /dev/null || die 21 "nvidia-smi missing"
NV=$RES/nvidia-smi-cards.csv
rc=0
with_timeout "$CARD_TIMEOUT_S" "$NVSMI" --query-gpu=index,name,memory.total,pci.bus_id --format=csv,noheader \
  > "$NV" 2> "$RES/logs/nvidia-smi-cards.err" || rc=$?
[ $rc != 124 ] || die 22 "nvidia-smi did not answer within $CARD_TIMEOUT_S s (a faulty GPU node)"
[ $rc = 0 ] || { cat "$RES/logs/nvidia-smi-cards.err"; die 21 "nvidia-smi failed with exit $rc (a faulty GPU node)"; }
echo "index, name, memory.total, pci.bus_id"
cat "$NV"
N=$(wc -l < "$NV" | tr -d ' ')
[ "$N" = 2 ] || die 21 "nvidia-smi lists $N cards, not 2"
NAMES=$(cut -d, -f2 "$NV" | sort -u | wc -l | tr -d ' ')
[ "$NAMES" = 1 ] || die 21 "the two cards differ in name: $(cut -d, -f2 "$NV" | tr '\n' ';')"
SMINAME=$(head -1 "$NV" | cut -d, -f2 | sed 's/^ *//; s/ *$//')
if [ "$SKIP_CARDS" = 1 ]; then
  [ "$DRY" = 1 ] || die 10 "SKIP_CARDS outside a dry run"
  record pre-cards pass "nvidia-smi lists two '$SMINAME' cards; the torch read skipped (dry run, no CUDA)"
else
  rc=0
  with_timeout "$TORCH_CARD_TIMEOUT_S" "$PY" "$SRC/split_check_tools.py" cards --devices "$DEVICES" --out "$RES/cards.json" \
    > "$RES/logs/cards.log" 2>&1 || rc=$?
  cat "$RES/logs/cards.log"
  [ $rc != 124 ] || die 22 "torch did not read the cards within $TORCH_CARD_TIMEOUT_S s"
  [ $rc = 0 ] || die 21 "torch reads two different cards, or fails to read them (exit $rc)"
  GOT=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["cards"][0]["name"])' "$RES/cards.json")
  [ "$GOT" = "$EXPECT_CARD" ] || die 21 "the cards are '$GOT', the manifest was rendered for '$EXPECT_CARD'"
  record pre-cards pass "two '$GOT' cards"
fi
"$NVSMI" --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 5 >> "$GPUCSV" \
  2> "$RES/logs/nvidia-smi-sampler.err" &
SAMPLER=$!
echo "first-minute card check done at t=$(( $(date +%s) - T0 ))s"

phase setup
if [ "$SKIP_PIP" = 1 ]; then
  [ "$DRY" = 1 ] || die 10 "SKIP_PIP outside a dry run"
  echo "pip setup skipped (dry run)"
else
  rc=0
  bash "$SRC/setup_env.sh" > "$RES/logs/pip-env.log" 2>&1 || rc=$?
  [ $rc = 0 ] || { tail -50 "$RES/logs/pip-env.log"; die 15 "setup_env.sh failed (exit $rc)"; }
  tail -1 "$RES/logs/pip-env.log"
fi
"$PY" -c 'import torch, fastwam; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())' \
  || die 15 "torch or fastwam does not import"

phase disk
df -Pk "$WORK" "$RES"
FREE_GB=$(df -Pk "$WORK" | awk 'NR==2{print int($4/1048576)}')
[ "$FREE_GB" -ge "$NEED_WORK_GB" ] || die 14 "$WORK has $FREE_GB GiB free, the check needs $NEED_WORK_GB"
record pre-disk pass "$FREE_GB GiB free on $WORK"

phase stage-wan
WAN=$WORK/wan
mkdir -p "$WAN"
if [ -n "${WAN_PINS_FILE:-}" ]; then
  PINS=$(cat "$WAN_PINS_FILE")
else
  PINS="720b06c4ade5e87c1246bba8ac95b664c638749cd9b102cf84d823bb44c026a1  diffusion_pytorch_model-00001-of-00003.safetensors
09ec5ef720d8396f6cfa51fbdcbdb2327e37722afd6e89fd38f1e7e5e782c283  diffusion_pytorch_model-00002-of-00003.safetensors
6306f7894c345de9093ad588771c2abfaeb668a81f7a6d9a918bd26ba3568e49  diffusion_pytorch_model-00003-of-00003.safetensors
bfa2337f1163e195d24151a72298daf34a620543898109be47e414c8daa5b3fe  diffusion_pytorch_model.safetensors.index.json
d1fea36899d00c2501b836c13ad65af56e2f9529ba622e50886d3f5c3e6c02bc  config.json"
fi
stage() {
  local f=$1 n mib per i pids="" p
  [ -f "$WAN_SRC/$f" ] || die 12 "$WAN_SRC/$f missing"
  n=$(wc -c < "$WAN_SRC/$f" | tr -d ' ')
  mib=$(( (n + 1048575) / 1048576 )); per=$(( (mib + 15) / 16 ))
  : > "$WAN/$f"
  for i in $(seq 0 15); do
    dd if="$WAN_SRC/$f" of="$WAN/$f" bs=1048576 skip=$((i * per)) seek=$((i * per)) count=$per conv=notrunc status=none &
    pids="$pids $!"
  done
  for p in $pids; do wait $p || die 12 "a dd of $f failed"; done
  [ "$(wc -c < "$WAN/$f" | tr -d ' ')" = "$n" ] || die 12 "staged $f differs in size from the source ($n bytes)"
  echo "staged $f $n bytes"
}
TS=$(date +%s)
for f in $(echo "$PINS" | awk '{print $2}'); do stage "$f"; done
echo "Wan staging took $(( $(date +%s) - TS )) s"
( cd "$WAN" && echo "$PINS" | sha256sum -c - ) || die 13 "a staged Wan file differs from its pinned sha256"
echo "Wan staging + sha256 took $(( $(date +%s) - TS )) s"
record pre-wan pass "$(echo "$PINS" | wc -l | tr -d ' ') files match their pins"

phase stage-slice
SLICE=$WORK/slice
TS=$(date +%s)
cp -R "$SLICE_SRC" "$SLICE" || die 12 "copy of the slice failed"
NM=$(wc -l < "$SLICE/MANIFEST.sha256" | tr -d ' ')
( cd "$SLICE" && sha256sum -c --quiet MANIFEST.sha256 ) || die 13 "the staged slice differs from its MANIFEST.sha256"
echo "slice staging + check took $(( $(date +%s) - TS )) s; $NM MANIFEST lines OK; $(du -sk "$SLICE" | awk '{print $1}') KiB"
record pre-slice pass "$NM MANIFEST lines OK"
disk_mark staged

H="$SRC/pretrained_sizing.py"
TR="$SRC/pretrained_train.py"
TOOLS="$SRC/split_check_tools.py"

keep_record_json() {
  find "$1" -type f ! -name record.json -delete
}

part1() {
  local c=$1 P=$WORK/p1/$1 R1=$RES/p1/$1 ok=1 rc name st EXTRA
  local COM="--config $c --feats $SLICE --wan-dir $WAN --keep $KEEP8 --out $P/out --seed 0 $HARNESS_EXTRA"
  local SPL="--split-devices $DEVICES --split-layer $SPLIT8"
  local LR="longrun --m $M8 $COM"
  local RECN="$c-longrun-m$M8"
  mkdir -p "$P" "$R1/records" "$R1/rows"
  phase "p1-$c-state"
  run "p1-$c-state" "$PY" "$H" sweep $COM --m 1 --from-wan --row-file "$P/out/rows/state.json" --state-dir "$P/state" \
    --device "$D0" || { record "p1-$c-state" fail "the state process failed"; return 1; }
  [ -f "$P/state/state-$c.pt" ] || { record "p1-$c-state" fail "no state file"; return 1; }
  record "p1-$c-state" pass "$(wc -c < "$P/state/state-$c.pt" | tr -d ' ') bytes"

  for st in A1 S1; do
    phase "p1-$c-$st"
    EXTRA=""
    [ $st = S1 ] && EXTRA="$SPL"
    run "p1-$c-$st" "$PY" "$H" $LR --long-steps "$LONG_STEPS8" --record-dir "$P/rec/$st" --row-file "$P/out/rows/$st.json" \
      --state-dir "$P/state" --device "$D0" $EXTRA --ckpt-dir "$P/ck/$st" --keep-ckpt \
      || { record "p1-$c-$st" fail "exit"; return 1; }
    record "p1-$c-$st" pass
    disk_mark "p1-$c-$st"
    if [ $st = S1 ]; then
      phase "p1-$c-model-check"
      rc=0
      run "p1-$c-model-check" "$PY" "$TOOLS" model-check --model-pt "$P/ck/S1/model-$c.pt" --ckpt "$P/ck/S1/ckpt-$c.pt" \
        --device "$D0" --out "$R1/model-check-S1.json" || rc=$?
      if [ $rc = 0 ] && jpass "$R1/model-check-S1.json"; then record "p1-$c-model-check" pass
      else record "p1-$c-model-check" fail "S1 model.pt"; ok=0; fi
    fi
    phase "p1-$c-resume-$st"
    mkdir -p "$P/rs$st"
    ln "$P/ck/$st/ckpt-$c.pt" "$P/rs$st/state-$c.pt"
    for name in "R${st}split" "R${st}one"; do
      EXTRA=""
      [ "$name" = "R${st}split" ] && EXTRA="$SPL"
      rc=0
      run "p1-$c-$name" "$PY" "$H" $LR --long-steps 1 --record-dir "$P/rec/$name" --row-file "$P/out/rows/$name.json" \
        --state-dir "$P/rs$st" --device "$D0" $EXTRA || rc=$?
      disk_mark "p1-$c-$name"
      if [ $rc = 0 ]; then
        keep_record_json "$P/rec/$name"
        cp "$P/rec/$name/$RECN/record.json" "$R1/records/$name-record.json"
        record "p1-$c-$name" pass
      else record "p1-$c-$name" fail "exit $rc"; ok=0; fi
    done
    rm -rf "$P/rs$st" "$P/ck/$st"
  done

  for name in A2 A3 S2; do
    phase "p1-$c-$name"
    EXTRA=""
    case $name in S*) EXTRA="$SPL";; esac
    rc=0
    run "p1-$c-$name" "$PY" "$H" $LR --long-steps "$LONG_STEPS8" --record-dir "$P/rec/$name" \
      --row-file "$P/out/rows/$name.json" --state-dir "$P/state" --device "$D0" $EXTRA || rc=$?
    if [ $rc = 0 ]; then record "p1-$c-$name" pass; else record "p1-$c-$name" fail "exit $rc"; ok=0; fi
  done
  disk_mark "p1-$c-all-records"
  for name in A1 A2 A3 S1 S2; do
    if [ -f "$P/rec/$name/$RECN/record.json" ]; then cp "$P/rec/$name/$RECN/record.json" "$R1/records/$name-record.json"; fi
  done
  cp "$P"/out/rows/*.json "$R1/rows/" 2> /dev/null || true

  phase "p1-$c-verdict"
  rc=0
  run "p1-$c-verdict" "$PY" "$SRC/step_records.py" --one-card "$P/rec/A1/$RECN" "$P/rec/A2/$RECN" "$P/rec/A3/$RECN" \
    --split "$P/rec/S1/$RECN" "$P/rec/S2/$RECN" --out "$R1/verdict-$c.json" || rc=$?
  if [ $rc = 0 ] && jpass "$R1/verdict-$c.json"; then record "p1-$c-verdict" pass
  else record "p1-$c-verdict" fail "see verdict-$c.json"; ok=0; fi
  if [ -f "$R1/verdict-$c.json" ]; then
    "$PY" "$TOOLS" verdict-table --verdict "$R1/verdict-$c.json" --top 10 > "$R1/verdict-table-$c.txt"
    cat "$R1/verdict-table-$c.txt"
  fi
  rm -rf "$P/rec" "$P/state"
  disk_mark "p1-$c-records-deleted"

  for st in A1 S1; do
    rc=0
    run "p1-$c-resume-compare-$st" "$PY" "$TOOLS" resume-compare --resumed "$R1/records/R${st}split-record.json" \
      --reference "$R1/records/R${st}one-record.json" --verdict "$R1/verdict-$c.json" \
      --out "$R1/resume-compare-$st.json" || rc=$?
    if [ $rc = 0 ] && jpass "$R1/resume-compare-$st.json"; then record "p1-$c-resume-compare-$st" pass
    else record "p1-$c-resume-compare-$st" fail "split against one card from $st's saved state"; ok=0; fi
  done

  phase "p1-$c-trainer"
  local T="$TR --feats $SLICE --t5 $SLICE/t5 --config $c --wan-dir $WAN --keep $KEEP8 --seed 0 --micro-batch $M8 --device $D0 $TRAIN_EXTRA"
  local TO=$P/tr leg fspl sspl want
  mkdir -p "$TO"
  rc=0
  run "p1-$c-train-straight" "$PY" $T --max-steps 3 --out "$TO/straight" || rc=$?
  if [ $rc = 0 ]; then record "p1-$c-train-straight" pass; else record "p1-$c-train-straight" fail "exit $rc"; ok=0; fi
  for leg in a b; do
    if [ $leg = a ]; then fspl="$SPL"; sspl=""; else fspl=""; sspl="$SPL"; fi
    rc=0
    run "p1-$c-train-$leg-1" "$PY" $T --max-steps 3 --ckpt-every 2 --stop-after 2 $fspl --out "$TO/$leg" || rc=$?
    if [ $rc = 3 ] && [ -f "$TO/$leg/ckpt.pt" ]; then record "p1-$c-train-$leg-1" pass "exit 3 as --stop-after gives"
    else record "p1-$c-train-$leg-1" fail "exit $rc (3 expected), ckpt.pt $( [ -f "$TO/$leg/ckpt.pt" ] && echo present || echo missing)"; ok=0; continue; fi
    rc=0
    run "p1-$c-train-$leg-2" "$PY" $T --max-steps 3 --ckpt-every 2 $sspl --out "$TO/$leg" || rc=$?
    want="resuming from $TO/$leg/ckpt.pt at step 2"
    [ -n "$sspl" ] && want="$want on the split layout $DEVICES at layer $SPLIT8"
    if [ $rc = 0 ] && grep -qF "$want" "$RES/logs/p1-$c-train-$leg-2.log" \
       && { [ -n "$sspl" ] || ! grep -qF "on the split layout" "$RES/logs/p1-$c-train-$leg-2.log"; }; then
      record "p1-$c-train-$leg-2" pass "printed: $want"
    else record "p1-$c-train-$leg-2" fail "exit $rc; wanted the line '$want'"; ok=0; continue; fi
    rc=0
    run "p1-$c-trainer-compare-$leg" "$PY" "$TOOLS" trainer-compare --straight "$TO/straight" --resumed "$TO/$leg" \
      --verdict "$R1/verdict-$c.json" --step 2 --out "$R1/trainer-compare-$leg.json" || rc=$?
    if [ $rc = 0 ] && jpass "$R1/trainer-compare-$leg.json"; then record "p1-$c-trainer-compare-$leg" pass
    else record "p1-$c-trainer-compare-$leg" fail "see trainer-compare-$leg.json"; ok=0; fi
    cp "$TO/$leg/history.jsonl" "$R1/history-$leg.txt" 2> /dev/null || true
  done
  cp "$TO/straight/history.jsonl" "$R1/history-straight.txt" 2> /dev/null || true
  phase "p1-$c-model-check-trainer-b"
  if [ -f "$TO/b/model.pt" ]; then
    rc=0
    run "p1-$c-model-check-trainer-b" "$PY" "$TOOLS" model-check --model-pt "$TO/b/model.pt" --device "$D0" \
      --out "$R1/model-check-trainer-b.json" || rc=$?
    if [ $rc = 0 ] && jpass "$R1/model-check-trainer-b.json"; then
      record "p1-$c-model-check-trainer-b" pass "leg b's model.pt, written on the split layout, loads on one card"
    else record "p1-$c-model-check-trainer-b" fail "leg b's model.pt"; ok=0; fi
  else record "p1-$c-model-check-trainer-b" fail "leg b wrote no model.pt"; ok=0; fi
  phase "p1-$c-layouts"
  rc=0
  "$PY" "$TOOLS" layout-checks --records "$R1/records" --verdict "$R1/verdict-$c.json" --steps $((LONG_STEPS8 + 1)) \
    --resume-steps 2 --trainer "$TO" --split-devices "$DEVICES" --split-layer "$SPLIT8" --prefix "p1-$c" \
    --checks "$CHECKS" --out "$R1/layout-checks.json" || rc=$?
  case $rc in 0) ;; 4) ok=0;; *) record "p1-$c-layouts" fail "layout-checks exit $rc"; ok=0;; esac
  disk_mark "p1-$c-trainer"
  rm -rf "$P"
  if [ $ok = 1 ]; then record "p1-$c-complete" pass; else record "p1-$c-complete" fail "a part 1 check failed"; fi
  return 0
}

part2() {
  local c=$1 R2=$RES/p2/$1 rc=0 S2=$WORK/p2state/$1 EXPECT
  mkdir -p "$R2" "$S2"
  phase "p2-$c"
  : > "$R2/timed-start.txt"
  echo "=== RUN p2-$c-launch $(now)"
  set -m
  ( set +m; set -o pipefail
    "$PY" "$H" launch --feats "$SLICE" --wan-dir "$WAN" --configs "$c" --keep "$KEEP16" --keep-tag "$KEEP_TAG" \
      --ms "$MS16" --sweep-stop-above-line --optstep-every-ok --optstep-min-m 2 --long-steps "$LONG_STEPS16" \
      --long-budget-s "$BUDGET16" --ckpt-dir "$R2/ckpt" --report-extras --out "$R2" --state-dir "$S2" \
      --device "$D0" --seed 0 --split-devices "$DEVICES" --split-layer "$SPLIT16" $HARNESS_EXTRA 2>&1 \
    | tee "$RES/logs/p2-$c-launch.log" \
    | while IFS= read -r line; do
        printf '%s\n' "$line"
        case "$line" in *"[longrun] step 1/"*) [ -s "$R2/timed-start.txt" ] || date +%s > "$R2/timed-start.txt";; esac
      done ) &
  CHILD=$!
  set +m
  wait "$CHILD" || rc=$?
  CHILD=""
  echo "=== RUN p2-$c-launch exit $rc ($(( $(date +%s) - T0 ))s)"
  if [ $rc = 0 ]; then record "p2-$c-launch" pass; else record "p2-$c-launch" fail "exit $rc"; fi
  disk_mark "p2-$c"
  if [ -f "$R2/ckpt/ckpt-$c.pt" ] || [ -f "$R2/ckpt/model-$c.pt" ]; then
    record "p2-$c-ckpt-deleted" fail "the checkpoint files are still there"
  else record "p2-$c-ckpt-deleted" pass; fi
  rm -rf "$S2"
  [ -f "$R2/measure-$c.json" ] || { record "p2-$c-report" fail "no measure-$c.json"; return 0; }
  rc=0
  EXPECT=""
  for e in $EXPECT_PPC; do case "$e" in "$c="*) EXPECT="--expect-params-per-card ${e#*=}";; esac; done
  "$PY" "$TOOLS" p2-report --measure "$R2/measure-$c.json" --config "$c" --gpu-csv "$GPUCSV" \
    --timed-start "$R2/timed-start.txt" --sanity "$R2/sanity-$c.json" --out "$R2/p2-report-$c.json" $EXPECT || rc=$?
  [ $rc = 0 ] || { record "p2-$c-report" fail "p2-report exit $rc"; return 0; }
  "$PY" "$TOOLS" p2-checks --report "$R2/p2-report-$c.json" --config "$c" --checks "$CHECKS"
  return 0
}

has_fault() {
  local t
  for t in $DRY_FAULTS; do [ "$t" = "$1" ] && return 0; done
  return 1
}

guard_for() {
  local t
  for t in $DRY_FAULTS; do case "$t" in "guard:$1:$2="*) echo "${t#*=}"; return 0;; esac; done
  echo "$3"
}

why_rc() {
  if [ "$1" = 124 ]; then echo "passed its run guard of $2 s"; else echo "raised (exit $1)"; fi
}

run_g() {
  local name=$1 secs=$2 rc=0 ts el
  shift 2
  echo "=== RUN $name $(now) (run guard $secs s): $*"
  if [ "$DRY" = 1 ] && has_fault "raise:$name"; then
    echo "[dry-fault] DRY RUN ONLY: $name is not run and ends with exit 1, as a strict run that raises" | tee "$RES/logs/$name.log"
    return 1
  fi
  ts=$(date +%s)
  set -m
  ( set +m; set -o pipefail; "$@" 2>&1 | tee "$RES/logs/$name.log" ) &
  CHILD=$!
  set +m
  while kill -0 "$CHILD" 2> /dev/null; do
    if [ $(( $(date +%s) - ts )) -ge "$secs" ]; then
      echo "[guard] $name passed its run guard of $secs s: stopping process group $CHILD"
      kill -TERM -- "-$CHILD" 2> /dev/null
      sleep 5
      kill -KILL -- "-$CHILD" 2> /dev/null
      wait "$CHILD" 2> /dev/null
      CHILD=""
      echo "=== RUN $name exit guard ($(( $(date +%s) - ts )) s; t=$(( $(date +%s) - T0 ))s)"
      return 124
    fi
    sleep 1
  done
  wait "$CHILD" || rc=$?
  CHILD=""
  el=$(( $(date +%s) - ts ))
  echo "=== RUN $name exit $rc ($el s; t=$(( $(date +%s) - T0 ))s)"
  if [ $rc = 0 ] && [ "$el" -ge "$secs" ]; then return 124; fi
  return $rc
}

time_check() {
  local name=$1 need=$2 left
  left=$(( POD_DEADLINE_S - POD_START_ALLOWANCE_S - ($(date +%s) - POD_T0) ))
  if has_fault "notime:$name"; then
    [ "$DRY" = 1 ] || die 10 "DRY_FAULTS outside a dry run"
    echo "[dry-fault] DRY RUN ONLY: the remaining-time check $name sees 0 s left"
    left=0
  fi
  if [ "$left" -ge "$need" ]; then
    record "$name" pass "$left s left of the pod's $POD_DEADLINE_S s less $POD_START_ALLOWANCE_S s for the pod's start, $need needed"
    return 0
  fi
  record "$name" stop "$left s left of the pod's $POD_DEADLINE_S s less $POD_START_ALLOWANCE_S s for the pod's start, $need needed: decision item 8, no verdict"
  die 30 "remaining-time check $name: $left s left, $need needed; the re-check stops here (decision item 8)"
}

rc_stop() {
  local name=$1 code=$2 what=${3:-} log=$RES/logs/$1.log last=""
  if [ -f "$log" ]; then
    tail -n 40 "$log" > "$RES/stop-$name-log-tail.txt"
    last=$(tail -n 5 "$log" | tr '\n' ' ' | cut -c1-3000)
  fi
  record "$name-exit" stop "$name ended with exit $code$what: decision item 8, no verdict; last log lines: $last"
  die 30 "$name ended with exit $code$what; the re-check stops here (decision item 8)"
}

rc_no_output() {
  local name=$1 code=$2 what=$3
  if [ "$code" = 0 ] || [ "$code" = 3 ]; then
    rc_stop "$name" "$code" " but wrote no $what, which the next step needs; nothing was compared; a harness fault to find before any rerun"
  fi
  rc_stop "$name" "$code" " and wrote no $what, which the next step needs; nothing was compared"
}

rc_dry_fault() {
  if [ "$DRY" = 1 ] && has_fault "$1"; then
    shift
    "$@"
  fi
  return 0
}

save_rec() {
  local src=$P/rec/$1/$RECN/record.json
  if [ -f "$src" ]; then cp "$src" "$R/records/$2-record.json"; fi
  cp "$P/out/rows/$1.json" "$R/rows/$2.json" 2> /dev/null || true
}

rc_long() {
  local name=$1 mode=$2 guard=$3 steps=$4 pre="" det="" rc=0
  shift 4
  case $mode in
    strict) pre=$STRICT; det="--deterministic strict";;
    warn) pre=$STRICT; det="--deterministic warn-only --det-warnings $R/det-warnings-$c.txt";;
  esac
  [ "$guard" = 0 ] || guard=$(guard_for "$c" "$name" "$guard")
  phase "rc-$c-$name"
  if [ "$guard" = 0 ]; then
    run "rc-$c-$name" $pre "$PY" "$H" $LR --long-steps "$steps" --record-dir "$P/rec/$name" \
      --row-file "$P/out/rows/$name.json" --device "$D0" $det --attn-probe "$@" || rc=$?
  else
    run_g "rc-$c-$name" "$guard" $pre "$PY" "$H" $LR --long-steps "$steps" --record-dir "$P/rec/$name" \
      --row-file "$P/out/rows/$name.json" --device "$D0" $det --attn-probe "$@" || rc=$?
  fi
  disk_mark "rc-$c-$name"
  return $rc
}

rc_resume() {
  local st=$1 mode=$2 arm=$3 nm extra g rc
  rc_dry_fault "nockpt:$c:$st" rm -f "$P/ck/$st/ckpt-$c.pt"
  [ -f "$P/ck/$st/ckpt-$c.pt" ] || rc_no_output "rc-$c-$st" 0 "checkpoint ckpt-$c.pt"
  mkdir -p "$P/rs$st" || rc_stop "rc-$c-$st-resume-state" "$?" " (mkdir of the resume state folder)"
  ln "$P/ck/$st/ckpt-$c.pt" "$P/rs$st/state-$c.pt" || rc_stop "rc-$c-$st-resume-state" "$?" " (ln of the checkpoint as the resume state)"
  for nm in "R${st}split" "R${st}one"; do
    extra=""
    [ "$nm" = "R${st}split" ] && extra=$SPL
    g=0
    [ "$mode" = strict ] && g=$GUARD_TWO_S
    rc=0
    rc_long "$nm" "$mode" "$g" 1 --state-dir "$P/rs$st" $extra || rc=$?
    if [ $rc = 0 ]; then
      keep_record_json "$P/rec/$nm"
      save_rec "$nm" "$nm"
      record "rc-$c-$arm-run-$nm" pass
    else
      rm -rf "$P/rs$st" "$P/rec/$nm"
      if [ "$mode" = strict ]; then OUTA="$nm $(why_rc $rc "$(guard_for "$c" "$nm" "$g")")"; return 2; fi
      rc_stop "rc-$c-$nm" "$rc"
    fi
    rm -rf "$P/rec/$nm"
  done
  rm -rf "$P/rs$st"
  return 0
}

rc_model_check() {
  local name=$1 what=$2 out=$3 rc=0
  shift 3
  run "$name" "$PY" "$TOOLS" model-check --device "$D0" --out "$out" "$@" || rc=$?
  [ $rc = 0 ] || rc_stop "$name" "$rc"
  if jpass "$out"; then record "$name" pass "$what"; else record "$name" fail "$what"; fi
}

rc_tools_check() {
  local name=$1 out=$2 status_fail=$3 what=$4 rc=0
  shift 4
  run "$name" "$@" || rc=$?
  [ $rc = 0 ] || rc_stop "$name" "$rc"
  if jpass "$out"; then record "$name" pass "$what"; return 0; fi
  if [ -f "$out" ]; then record "$name" "$status_fail" "$what: see $(basename "$out")"; return 1; fi
  record "$name" fail "$what: the tool ended with exit 0 and wrote no $(basename "$out")"
  return 1
}

rc_primary() {
  local rc st
  rc=0; rc_resume A1 strict pri || rc=$?
  [ $rc = 0 ] || return $rc
  rm -rf "$P/ck/A1"
  rc=0
  rc_long S1 strict "$GUARD_CKPT_S" "$LONG_STEPS8" --state-dir "$P/state" $SPL --ckpt-dir "$P/ck/S1" --keep-ckpt || rc=$?
  [ $rc = 0 ] || { OUTA="S1 $(why_rc $rc "$(guard_for "$c" S1 "$GUARD_CKPT_S")")"; return 2; }
  record "rc-$c-pri-run-S1" pass
  save_rec S1 S1
  [ -f "$P/ck/S1/ckpt-$c.pt" ] || rc_no_output "rc-$c-S1" 0 "checkpoint ckpt-$c.pt"
  rc_model_check "rc-$c-pri-model-check-S1" "S1's model.pt loads on one card, bit-equal to its ckpt" \
    "$R/model-check-S1.json" --model-pt "$P/ck/S1/model-$c.pt" --ckpt "$P/ck/S1/ckpt-$c.pt"
  rc=0; rc_resume S1 strict pri || rc=$?
  [ $rc = 0 ] || return $rc
  rm -rf "$P/ck/S1"
  rc=0
  rc_long S2 strict "$GUARD_REC_S" "$LONG_STEPS8" --state-dir "$P/state" $SPL || rc=$?
  [ $rc = 0 ] || { OUTA="S2 $(why_rc $rc "$(guard_for "$c" S2 "$GUARD_REC_S")")"; return 2; }
  record "rc-$c-pri-run-S2" pass
  if [ "$DRY" = 1 ] && has_fault "p2:$c"; then "$PY" "$TOOLS" dry-fault --kind p2 --record "$P/rec/S2/$RECN"; fi
  if [ "$DRY" = 1 ] && has_fault "hard:$c"; then "$PY" "$TOOLS" dry-fault --kind hard --record "$P/rec/S1/$RECN"; fi
  for st in S1 S2; do save_rec "$st" "$st"; done
  phase "rc-$c-pri-compare"
  local RS="$P/rec/A1/$RECN $P/rec/A2/$RECN $P/rec/A3/$RECN $P/rec/S1/$RECN $P/rec/S2/$RECN"
  rc_tools_check "rc-$c-pri-P1" "$R/p1-$c.json" fail "P1: hashes, step-1 loss and parts bit-equal in A1 A2 A3 S1 S2" \
    "$PY" "$SRC/step_records.py" hard $RS --out "$R/p1-$c.json"
  rc_tools_check "rc-$c-pri-P2" "$R/p2-$c.json" info "P2: S1 and S2 bit-equal (reported; Sign-off 12 option (ii))" \
    "$PY" "$SRC/step_records.py" bitequal "$P/rec/S1/$RECN" "$P/rec/S2/$RECN" --floors-against "$P/rec/A1/$RECN" \
    --out "$R/p2-$c.json"
  rc_tools_check "rc-$c-pri-P3" "$R/p3-$c.json" fail "P3: S1 and S2 against A1 with Job 1's floors" \
    "$PY" "$SRC/step_records.py" p3 --reference "$P/rec/A1/$RECN" --split "$P/rec/S1/$RECN" "$P/rec/S2/$RECN" \
    --out "$R/p3-$c.json"
  rm -rf "$P/rec" "$P/state"
  disk_mark "rc-$c-pri-records-deleted"
  for st in A1 S1; do
    rc_tools_check "rc-$c-pri-harness-$st" "$R/resume-compare-$st.json" fail \
      "harness item: split against one card from $st's saved state, P3's floors" \
      "$PY" "$TOOLS" resume-compare --resumed "$R/records/R${st}split-record.json" \
      --reference "$R/records/R${st}one-record.json" --out "$R/resume-compare-$st.json"
  done
  return 0
}

rc_repeats_harness() {
  local name rc st extra ck
  rm -rf "$P/rec" "$P/ck"
  for name in A1 S1 A2 S2 A3 S3 A4 S4 A5 S5; do
    extra=""; ck=""
    case $name in S*) extra=$SPL;; esac
    case $name in A1|S1) ck="--ckpt-dir $P/ck/$name --keep-ckpt";; esac
    rc=0
    rc_long "$name" off 0 "$LONG_STEPS8" --state-dir "$P/state" $extra $ck || rc=$?
    [ $rc = 0 ] || rc_stop "rc-$c-$name" "$rc"
    case $name in S*) rc_dry_fault "rule:$c" "$PY" "$TOOLS" dry-fault --kind scale --record "$P/rec/$name/$RECN";; esac
    record "rc-$c-rep-run-$name" pass
    if [ "$DRY" = 1 ] && [ "$name" = S1 ] && has_fault "hard:$c"; then
      "$PY" "$TOOLS" dry-fault --kind hard --record "$P/rec/S1/$RECN"
    fi
    if [ "$name" = S1 ]; then
      [ -f "$P/ck/S1/ckpt-$c.pt" ] || rc_no_output "rc-$c-S1" 0 "checkpoint ckpt-$c.pt"
      rc_model_check "rc-$c-rep-model-check-S1" "S1's model.pt loads on one card, bit-equal to its ckpt" \
        "$R/model-check-S1.json" --model-pt "$P/ck/S1/model-$c.pt" --ckpt "$P/ck/S1/ckpt-$c.pt"
    fi
    case $name in
      A1|S1) rc=0; rc_resume "$name" off rep || rc=$?
             rm -rf "$P/ck/$name";;
    esac
  done
  for name in A1 A2 A3 A4 A5 S1 S2 S3 S4 S5; do save_rec "$name" "$name"; done
  phase "rc-$c-rep-pairs"
  local ONE="$P/rec/A1/$RECN $P/rec/A2/$RECN $P/rec/A3/$RECN $P/rec/A4/$RECN $P/rec/A5/$RECN"
  local SP="$P/rec/S1/$RECN $P/rec/S2/$RECN $P/rec/S3/$RECN $P/rec/S4/$RECN $P/rec/S5/$RECN"
  rc_tools_check "rc-$c-rep-hard" "$R/hard-$c.json" fail "hard items: hashes, step-1 loss and parts bit-equal in all ten runs" \
    "$PY" "$SRC/step_records.py" hard $ONE $SP --out "$R/hard-$c.json"
  rc=0
  run "rc-$c-rep-rule" "$PY" "$SRC/pairs_rule.py" harness --one-card $ONE --split $SP --out-pairs "$R/pairs-$c.json" \
    --out-verdict "$R/rule-$c.json" || rc=$?
  [ $rc = 0 ] || rc_stop "rc-$c-rep-rule" "$rc"
  if jpass "$R/rule-$c.json"; then record "rc-$c-rep-rule" pass "the repeats rule (rule-$c.json)"
  else record "rc-$c-rep-rule" fail "the repeats rule (exit $rc; rule-$c.json)"; fi
  rm -rf "$P/rec" "$P/state"
  disk_mark "rc-$c-rep-records-deleted"
  for st in A1 S1; do
    if [ -f "$R/pairs-$c.json" ]; then
      rc_tools_check "rc-$c-rep-harness-$st" "$R/resume-compare-$st.json" fail \
        "harness item: split against one card from $st's saved state, F the largest one-card pair difference" \
        "$PY" "$TOOLS" resume-compare --resumed "$R/records/R${st}split-record.json" \
        --reference "$R/records/R${st}one-record.json" --pairs "$R/pairs-$c.json" --out "$R/resume-compare-$st.json"
    else record "rc-$c-rep-harness-$st" fail "no pairs table, so no F"; fi
  done
  return 0
}

rc_train() {
  local name=$1 mode=$2 dir=$3 rc=0 det="" pre="" g
  shift 3
  phase "rc-$c-train-$name"
  if [ "$mode" = strict ]; then
    pre=$STRICT; det="--deterministic strict"
    g=$(guard_for "$c" "$name" "$GUARD_TRAIN_S")
    run_g "rc-$c-train-$name" "$g" $pre "$PY" $TRC $det --attn-probe --max-steps 3 --out "$dir" "$@" || rc=$?
  else
    run "rc-$c-train-$name" "$PY" $TRC --attn-probe --max-steps 3 --out "$dir" "$@" || rc=$?
  fi
  disk_mark "rc-$c-train-$name"
  return $rc
}

rc_resume_line() {
  local name=$1 dir=$2 to_split=$3 arm=$4 want
  want="resuming from $dir/ckpt.pt at step 2"
  [ -n "$to_split" ] && want="$want on the split layout $DEVICES at layer $SPLIT8"
  if grep -qF "$want" "$RES/logs/rc-$c-train-$name.log" \
     && { [ -n "$to_split" ] || ! grep -qF "on the split layout" "$RES/logs/rc-$c-train-$name.log"; }; then
    record "rc-$c-$arm-resume-line-${name%-2}" pass "printed: $want"
  else record "rc-$c-$arm-resume-line-${name%-2}" fail "wanted the line '$want'"; fi
}

rc_keep_trainer() {
  local d=$1 n=$2 f
  cp "$d/history.jsonl" "$R/trainer/$n-history.txt" 2> /dev/null || true
  for f in "$d"/attention-backend-step*.json; do
    if [ -f "$f" ]; then cp "$f" "$R/trainer/$n-$(basename "$f")"; fi
  done
  return 0
}

rc_trainer_repeats() {
  local TO=$P/trr n leg fspl sspl rc
  record "rc-$c-trainer-design" info "repeats: five straight runs and legs a and b twice each, Job 1's settings ($1)"
  rm -rf "$TO"
  mkdir -p "$TO"
  for n in T1 T2 T3 T4 T5; do
    rc=0; rc_train "$n" off "$TO/$n" --start-hash || rc=$?
    rc_keep_trainer "$TO/$n" "$n"
    [ $rc = 0 ] || rc_stop "rc-$c-train-$n" "$rc"
    record "rc-$c-trr-run-$n" pass
  done
  for leg in a1 a2 b1 b2; do
    case $leg in a*) fspl=$SPL; sspl="";; *) fspl=""; sspl=$SPL;; esac
    rc=0; rc_train "$leg-1" off "$TO/$leg" --start-hash --ckpt-every 2 --stop-after 2 $fspl || rc=$?
    rc_dry_fault "nockpt:$c:$leg" rm -f "$TO/$leg/ckpt.pt"
    [ -f "$TO/$leg/ckpt.pt" ] || rc_no_output "rc-$c-train-$leg-1" "$rc" "ckpt.pt"
    [ $rc = 3 ] || rc_stop "rc-$c-train-$leg-1" "$rc"
    record "rc-$c-trr-run-$leg-1" pass "exit 3 as --stop-after gives"
    rc=0; rc_train "$leg-2" off "$TO/$leg" --ckpt-every 2 $sspl || rc=$?
    rc_keep_trainer "$TO/$leg" "$leg"
    [ $rc = 0 ] || rc_stop "rc-$c-train-$leg-2" "$rc"
    record "rc-$c-trr-run-$leg-2" pass
    rc_resume_line "$leg-2" "$TO/$leg" "$sspl" trr
    rm -f "$TO/$leg/ckpt.pt"
  done
  for leg in b1 b2; do
    rc_model_check "rc-$c-trr-model-check-$leg" "leg $leg's model.pt, written on the split layout, loads on one card" \
      "$R/model-check-trainer-$leg.json" --model-pt "$TO/$leg/model.pt"
  done
  local ALL="$TO/T1 $TO/T2 $TO/T3 $TO/T4 $TO/T5 $TO/a1 $TO/a2 $TO/b1 $TO/b2"
  phase "rc-$c-trr-rule"
  rc_dry_fault "starthash:$c" "$PY" "$TOOLS" dry-fault --kind start --record "$TO/T3"
  rc_tools_check "rc-$c-trr-start-hash" "$R/trainer-start-$c.json" fail \
    "the --start file rebuilt from T1's config.json; each of the nine runs' start_params_sha256 (load.json) equals its hash" \
    "$PY" "$TOOLS" trainer-start --straight "$TO/T1" --runs $ALL --out-start "$P/start-$c.pt" --out "$R/trainer-start-$c.json"
  if [ -f "$P/start-$c.pt" ]; then
    rc=0
    run "rc-$c-trr-rule" "$PY" "$SRC/pairs_rule.py" trainer --straight $TO/T1 $TO/T2 $TO/T3 $TO/T4 $TO/T5 \
      --resumed $TO/a1 $TO/a2 $TO/b1 $TO/b2 --start "$P/start-$c.pt" --out-pairs "$R/trainer-pairs-$c.json" \
      --out-verdict "$R/trainer-rule-$c.json" || rc=$?
    [ $rc = 0 ] || rc_stop "rc-$c-trr-rule" "$rc"
    if jpass "$R/trainer-rule-$c.json"; then record "rc-$c-trr-rule" pass "the trainer rule"
    else record "rc-$c-trr-rule" fail "the trainer rule (exit $rc; trainer-rule-$c.json)"; fi
    if "$PY" -c 'import json, sys; sys.exit(1 if json.load(open(sys.argv[1]))["alias_hard_fail"] else 0)' \
         "$R/trainer-rule-$c.json"; then
      record "rc-$c-trr-alias" pass "every left-out model.pt key byte-equal to its kept tensor, by name, in all nine runs"
    else record "rc-$c-trr-alias" fail "alias_hard_fail (trainer-rule-$c.json)"; fi
  else record "rc-$c-trr-rule" fail "no start file"; fi
  TDIR=$TO
  TRUNS="T1 T2 T3 T4 T5 a1 a2 b1 b2"
  return 0
}

rc_fallback() {
  record "rc-$c-outcome-a" info "$1: only the trainer item falls to the repeats-arm trainer design"
  rm -rf "$P/trp"
  time_check "rc-$c-time-trainer-fallback" "$NEED_TFALLBACK_S"
  rc_trainer_repeats "$1"
}

rc_abandon_primary() {
  local f b
  mkdir -p "$R/abandoned-primary" || rc_stop "rc-$c-abandon" "$?" " (mkdir abandoned-primary)"
  for f in "$R"/*; do
    b=$(basename "$f")
    case $b in abandoned-primary|rows|trainer|"gate-$c.json"|"det-warnings-$c.txt") continue;; esac
    mv "$f" "$R/abandoned-primary/$b" || rc_stop "rc-$c-abandon" "$?" " (mv $b into abandoned-primary)"
  done
  mkdir -p "$R/records" || rc_stop "rc-$c-abandon" "$?" " (mkdir records)"
}

rc_trainer_primary() {
  local TO=$P/trp n leg fspl sspl rc
  record "rc-$c-trainer-design" info "primary: two strict straight runs, then legs a and b strict"
  mkdir -p "$TO"
  for n in T1 T2; do
    rc=0; rc_train "$n" strict "$TO/$n" || rc=$?
    rc_keep_trainer "$TO/$n" "$n"
    if [ $rc != 0 ]; then rc_fallback "strict trainer run $n $(why_rc $rc "$(guard_for "$c" "$n" "$GUARD_TRAIN_S")")"; return $?; fi
    record "rc-$c-trp-run-$n" pass
  done
  rc=0
  run "rc-$c-trp-straight-bitequal" "$PY" "$TOOLS" trainer-bitequal --runs "$TO/T1" "$TO/T2" \
    --out "$R/trainer-bitequal-$c.json" || rc=$?
  [ $rc = 0 ] || rc_stop "rc-$c-trp-straight-bitequal" "$rc"
  if ! jpass "$R/trainer-bitequal-$c.json"; then
    record "rc-$c-trp-straight-bitequal" info "T1 and T2 differ (trainer-bitequal-$c.json)"
    rc_fallback "the two strict straight runs differ"
    return $?
  fi
  record "rc-$c-trp-straight-bitequal" info "T1 and T2 bit-equal in every history scalar and every model.pt key"
  for leg in a b; do
    if [ $leg = a ]; then fspl=$SPL; sspl=""; else fspl=""; sspl=$SPL; fi
    rc=0; rc_train "$leg-1" strict "$TO/$leg" --ckpt-every 2 --stop-after 2 $fspl || rc=$?
    rc_dry_fault "nockpt:$c:$leg" rm -f "$TO/$leg/ckpt.pt"
    case $rc in
      0|3) [ -f "$TO/$leg/ckpt.pt" ] || rc_no_output "rc-$c-train-$leg-1" "$rc" "ckpt.pt";;
    esac
    if [ $rc != 3 ]; then rc_fallback "strict trainer run $leg-1 $(why_rc $rc "$(guard_for "$c" "$leg-1" "$GUARD_TRAIN_S")")"; return $?; fi
    record "rc-$c-trp-run-$leg-1" pass "exit 3 as --stop-after gives"
    rc=0; rc_train "$leg-2" strict "$TO/$leg" --ckpt-every 2 $sspl || rc=$?
    rc_keep_trainer "$TO/$leg" "$leg"
    if [ $rc != 0 ]; then rc_fallback "strict trainer run $leg-2 $(why_rc $rc "$(guard_for "$c" "$leg-2" "$GUARD_TRAIN_S")")"; return $?; fi
    record "rc-$c-trp-run-$leg-2" pass
    rc_resume_line "$leg-2" "$TO/$leg" "$sspl" trp
  done
  for leg in a b; do
    rc_tools_check "rc-$c-trp-compare-$leg" "$R/trainer-compare-$leg.json" fail \
      "leg $leg's step 3 and parameters after it against T1 by P3" \
      "$PY" "$TOOLS" trainer-compare --straight "$TO/T1" --resumed "$TO/$leg" --p3 --step 2 \
      --out "$R/trainer-compare-$leg.json"
  done
  rc_tools_check "rc-$c-trp-b-steps12" "$R/trainer-b-steps12-$c.json" fail \
    "leg b's steps 1 and 2 bit-equal to T1" \
    "$PY" "$TOOLS" trainer-bitequal --runs "$TO/T1" "$TO/b" --steps 0,1 --no-params --out "$R/trainer-b-steps12-$c.json"
  rc_model_check "rc-$c-trp-model-check-b" "leg b's model.pt, written on the split layout, loads on one card" \
    "$R/model-check-trainer-b.json" --model-pt "$TO/b/model.pt"
  TDIR=$TO
  TRUNS="T1 T2 a b"
  return 0
}

recheck() {
  local c=$1 P=$WORK/rc/$1 R=$RES/rc/$1 rc name g ck w_how gate_ok=1 gate_why="" OUTA="" TDIR="" TRUNS="" RUNS
  local COM="--config $c --feats $SLICE --wan-dir $WAN --keep $KEEP8 --out $P/out --seed 0 $HARNESS_EXTRA"
  local SPL="--split-devices $DEVICES --split-layer $SPLIT8"
  local LR="longrun --m $M8 $COM"
  local RECN="$c-longrun-m$M8"
  local TRC="$TR --feats $SLICE --t5 $SLICE/t5 --config $c --wan-dir $WAN --keep $KEEP8 --seed 0 --micro-batch $M8 --device $D0 $TRAIN_EXTRA"
  mkdir -p "$P" "$R/records" "$R/rows" "$R/trainer"
  phase "rc-$c-state"
  run "rc-$c-state" "$PY" "$H" sweep $COM --m 1 --from-wan --row-file "$P/out/rows/state.json" --state-dir "$P/state" \
    --device "$D0" || rc_stop "rc-$c-state" "$?"
  rc_dry_fault "nostate:$c" rm -f "$P/state/state-$c.pt"
  [ -f "$P/state/state-$c.pt" ] || rc_no_output "rc-$c-state" 0 "state file"
  cp "$P/out/rows/state.json" "$R/rows/state.json" 2> /dev/null || true
  record "rc-$c-state" pass "$(wc -c < "$P/state/state-$c.pt" | tr -d ' ') bytes"
  disk_mark "rc-$c-state"

  time_check "rc-$c-time-arm" "$NEED_ARM_S"
  rc=0
  rc_long W warn "$GUARD_TWO_S" 1 --state-dir "$P/state" || rc=$?
  save_rec W W
  if [ $rc = 0 ]; then w_how="exit 0"; else w_how="$(why_rc $rc "$(guard_for "$c" W "$GUARD_TWO_S")")"; fi
  record "rc-$c-warnonly" info "$w_how; warnings in det-warnings-$c.txt (descriptive only; the gate runs either way)"
  rm -rf "$P/rec/W"

  for name in A1 A2 A3; do
    g=$GUARD_REC_S; ck=""
    if [ $name = A1 ]; then g=$GUARD_CKPT_S; ck="--ckpt-dir $P/ck/A1 --keep-ckpt"; fi
    rc=0
    rc_long "$name" strict "$g" "$LONG_STEPS8" --state-dir "$P/state" $ck || rc=$?
    if [ $rc != 0 ]; then
      gate_ok=0; gate_why="$name $(why_rc $rc "$(guard_for "$c" "$name" "$g")")"
      break
    fi
    if [ $name = A2 ]; then rc_dry_fault "gate:$c" "$PY" "$TOOLS" dry-fault --kind p2 --record "$P/rec/A2/$RECN"; fi
  done
  if [ $gate_ok = 1 ]; then
    rc=0
    run "rc-$c-gate" "$PY" "$SRC/step_records.py" bitequal "$P/rec/A1/$RECN" "$P/rec/A2/$RECN" "$P/rec/A3/$RECN" \
      --out "$R/gate-$c.json" || rc=$?
    [ $rc = 0 ] || rc_stop "rc-$c-gate" "$rc"
    if ! jpass "$R/gate-$c.json"; then
      gate_ok=0; gate_why="the three strict record sets differ (gate-$c.json)"
    fi
  fi

  if [ $gate_ok = 1 ]; then
    for name in A1 A2 A3; do save_rec "$name" "$name"; done
    record "rc-$c-gate" info "passed: A1 A2 A3 strict, each inside its run guard, bit-equal in every recorded quantity"
    record "rc-$c-arm" info "primary: the gate passed"
    rc=0; rc_primary || rc=$?
    if [ $rc = 2 ]; then
      record "rc-$c-outcome-a" info "a strict run after the gate: $OUTA; the primary arm is abandoned"
      rc_abandon_primary
      rm -rf "$P/rec" "$P/ck" "$P"/rs*
      time_check "rc-$c-time-repeats" "$NEED_REPEATS_S"
      record "rc-$c-arm" info "repeats: Outcomes (a), $OUTA"
      rc_repeats_harness || return 1
      rc_trainer_repeats "the configuration runs the repeats arm" || return 1
      RUNS="A1 A2 A3 A4 A5 S1 S2 S3 S4 S5 RA1split RA1one RS1split RS1one"
    elif [ $rc = 0 ]; then
      rc=0; rc_trainer_primary || rc=$?
      [ $rc = 0 ] || return 1
      RUNS="W A1 A2 A3 S1 S2 RA1split RA1one RS1split RS1one"
    else
      return 1
    fi
  else
    record "rc-$c-gate" info "failed: $gate_why"
    for name in A1 A2 A3; do save_rec "$name" "G$name"; done
    rm -rf "$P/rec" "$P/ck"
    time_check "rc-$c-time-repeats" "$NEED_REPEATS_S"
    record "rc-$c-arm" info "repeats: the gate failed ($gate_why)"
    rc_repeats_harness || return 1
    rc_trainer_repeats "the configuration runs the repeats arm" || return 1
    RUNS="W"
    for name in GA1 GA2 GA3; do [ -f "$R/records/$name-record.json" ] && RUNS="$RUNS $name"; done
    RUNS="$RUNS A1 A2 A3 A4 A5 S1 S2 S3 S4 S5 RA1split RA1one RS1split RS1one"
  fi
  phase "rc-$c-layouts"
  rc=0
  "$PY" "$TOOLS" recheck-layouts --records "$R/records" --steps $((LONG_STEPS8 + 1)) --resume-steps 2 --runs "$RUNS" \
    --trainer "$TDIR" --trainer-runs "$TRUNS" --split-devices "$DEVICES" --split-layer "$SPLIT8" --prefix "rc-$c" \
    --checks "$CHECKS" --out "$R/layout-checks.json" || rc=$?
  case $rc in 0|4) ;; *) rc_stop "rc-$c-layouts" "$rc";; esac
  rm -rf "$P"
  record "rc-$c-complete" pass "every step of $c ran"
  return 0
}

if [ "$PART" = 1 ]; then
  STATE=part1
  for c in $CONFIGS; do
    part1 "$c" || { echo "part 1 $c stopped early"; rm -rf "$WORK/p1/$c"; record "p1-$c-complete" fail "stopped early"; }
  done
elif [ "$PART" = 2 ]; then
  STATE=part2
  for c in $CONFIGS; do
    part2 "$c"
  done
else
  STATE=recheck
  for c in $CONFIGS; do
    recheck "$c" || { echo "re-check $c stopped after a failed check"; record "rc-$c-complete" fail "stopped after a failed check"; }
    rm -rf "$WORK/rc/$c"
  done
fi
STATE=done
phase done
