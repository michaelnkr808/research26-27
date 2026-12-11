#!/bin/bash
# The in-pod driver of the two-card check: experiments/2026-12-02-full-depth-sizing/PLAN.md, amendment 2026-12-10,
# sections 3 and 5, and its 2026-12-11 clarification (two Jobs); the steps around it in RUN-two-card-check.md.
# PART (1 or 2, required) picks the Job: 1 runs preflight and part 1, 2 runs preflight and part 2.
#   preflight  two cards of one name, torch totals, the /src hashes (checked by the manifest before this script), the
#              Wan files and the slice staged on pod-local disk and checked against their sha256
#   part 1     dinov3 then none, 8 layers, split 0-3 | 4-7: one state, A1 A2 A3 on card 0, S1 S2 on the split pair,
#              the verdict, the harness resume runs, the model.pt check, the trainer resume across layouts
#   part 2     dinov3 then none, 16 layers, split 0-7 | 8-15: the launcher in split mode as fd16-run1 ran it
# Each part is its own Job with its own SUMMARY; Job 2 is asked for only after Job 1 passes and the lead has read it.
# Exit: 0 every check passed; 1 a check failed or a step did not finish; 10 the environment or an argument is wrong;
# 11 the results folder exists; 12 staging failed; 13 a staged file differs from its sha256; 14 too little disk;
# 15 the Python setup failed; 21 the two cards differ, or are not the card type rendered; 22 nvidia-smi or the torch
# card read did not answer in time; 143 stopped by a signal (the running step's process group is stopped first).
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
}

DRY_VARS="DEVICES KEEP8 SPLIT8 KEEP16 SPLIT16 MS16 M8 LONG_STEPS8 LONG_STEPS16 BUDGET16 HARNESS_EXTRA TRAIN_EXTRA
 WAN_PINS_FILE SKIP_PIP SKIP_CARDS NEED_WORK_GB CONFIGS NVSMI CARD_TIMEOUT_S TORCH_CARD_TIMEOUT_S EXPECT_PPC"
case "$PART" in 1|2) ;; *) die 10 "PART must be 1 or 2, got '$PART'";; esac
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
if [ "$PART" = 1 ]; then NEED_WORK_GB=${NEED_WORK_GB:-110}; else NEED_WORK_GB=${NEED_WORK_GB:-62}; fi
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
   && "$TORCH_CARD_TIMEOUT_S" =~ ^[0-9]+$ ]] || die 10 "a size or time setting is not a whole number"
[[ "$EXPECT_PPC" =~ ^[a-z0-9_-]+=[0-9]+,[0-9]+( [a-z0-9_-]+=[0-9]+,[0-9]+)*$ ]] \
  || die 10 "EXPECT_PPC must read 'config=card0,card1 ...', got '$EXPECT_PPC'"
for f in pretrained_sizing.py pretrained_train.py two_card_split.py step_records.py proxy_wam.py \
         action_expert_init.py diagnostics.py t5_cache.py setup_env.sh split_check_tools.py; do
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
mkdir -p "$RES/logs" "$RES/p$PART" "$WORK"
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
    echo "=== FILE ${f#$RES/} sha256 $(sha256sum < "$f" | cut -d' ' -f1) bytes $n"
    cat "$f"; echo
    echo "=== END ${f#$RES/}"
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
  case $rc in 10|11|12|13|14|15|21|22) [ "$DECLARED" = "$rc" ] || { echo "[exit] code $rc came from a tool, not this script; reporting 1"; rc=1; } ;; esac
  stop_children
  phase end
  echo "=== PHASE cleanup: state $STATE"
  rm -rf "$WORK/p1" "$WORK/p2state" "$WORK/wan" "$WORK/slice"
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
  file_blocks
  "$PY" "$SRC/split_check_tools.py" summary --part "$PART" --checks "$CHECKS" --res "$RES" --configs "$CONFIGS"
  if [ $rc = 0 ] && grep -qv ' pass ' "$CHECKS"; then rc=1; fi
  if [ $rc = 0 ] && [ "$STATE" != done ]; then rc=1; fi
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

if [ "$PART" = 1 ]; then
  STATE=part1
  for c in $CONFIGS; do
    part1 "$c" || { echo "part 1 $c stopped early"; rm -rf "$WORK/p1/$c"; record "p1-$c-complete" fail "stopped early"; }
  done
else
  STATE=part2
  for c in $CONFIGS; do
    part2 "$c"
  done
fi
STATE=done
phase done
