#!/bin/bash
# usage: bash trial.sh <id> <per_device_bs> <max_steps> [NAME=value ...]   (stop A's trial.sh; one trainer run)
# exit 0 FITS, 10 OOM, 3 stop A's change not installed, 1 any other failure; the RESULT line is the last line printed
# and is appended to $O/fits.txt
BLOCK=trial KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
set +eE; trap - ERR
ID=$1; BS=$2; STEPS=$3; shift 3
RUN=$O/runs/$ID; [ -e "$RUN" ] && { echo "exists: $RUN"; exit 1; }
cact $MF wnm_3d
need_dir $WNM
cd $WNM && source $B/launch_env.sh || { echo "RESULT $ID batch $BS: FAILED launch_env.sh" | tee -a $O/fits.txt; exit 1; }
mkdir -p $O/runs
nvidia-smi --query-gpu=$SMI_FIELDS --format=csv -l 1 > "$RUN.nvidia-smi.csv" &
SMI=$!; BGPIDS="$BGPIDS $SMI"
ext env "$@" PER_DEVICE_BS=$BS MAX_STEPS=$STEPS OUTPUT_DIR=$RUN bash scripts/train/wnm_3d_stage2.sh ${HYDRA_EXTRA[@]+"${HYDRA_EXTRA[@]}"} 2>&1 \
  | stdbuf -oL tr '\r' '\n' | while IFS= read -r line; do printf '%s %s\n' "$(date +%s)" "$line"; done > "$RUN.log"
RC=${PIPESTATUS[0]}; kill $SMI 2>/dev/null; echo "exit $RC" >> "$RUN.log"
if ! chk grep -q '\[stopa\] installed' "$RUN.log" || ! chk test -f "$RUN/stopa_trainable.json"; then R="NOT INSTALLED: stop A's change did not load (stop)"; E=3
elif [ "$RC" -ne 0 ] && grep -q -E 'CUDA out of memory|OutOfMemoryError' "$RUN.log"; then R=OOM; E=10
elif [ "$RC" -ne 0 ]; then R="FAILED exit $RC"; E=1
else R=FITS; E=0; fi
echo "RESULT $ID batch $BS: $R" | tee -a $O/fits.txt
step "trial $ID batch $BS steps $STEPS: $R"
exit $E
