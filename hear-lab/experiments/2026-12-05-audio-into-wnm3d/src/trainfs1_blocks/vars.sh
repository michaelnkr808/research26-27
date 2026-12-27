TGB=$X/src/targeted_blocks
B=$X/src/trainfs1_blocks
FS1PY=$B/instruction.py
FS1_CFG_NAME=${FS1_CFG_NAME:-config-train-fs1.yaml}
OVR=$TR/fs1_overrides.txt
TCFG_SHA=a8d8f765cb29329c674f877429bd8f3ffbcc7fc8099dc432a96c576faeffb0e5
FS1_TDATA_BUDGET_MIN=15
EXPORT_TRAIN=$TR/export-train
DATA_TRAIN=$WNM/data/$DATA_NAME-train
DTR=$O/data-train
TDRY=$O/dryrun-targeted.log
FWTS=$O/runs/train/model.safetensors
FMETA=$O/runs/train/experiment_cfg/metadata.json
FNORM=$O/runs/train/action_normalization.json
FCONF=$O/runs/train/experiment_cfg/conf.yaml
FM0=$O/m0/losses.jsonl
FM0SHA=$O/env/m0-losses.sha256
M0NOTE="train-fs1's own M0 samples, as scored by this run's M0 block (m0/losses.jsonl, its sha256 taken after M0_DONE in env/m0-losses.sha256 and checked before this reading), not re-scored"
beside_args() {
  BES=()
  if [ -f $O/M0_BESIDE_OK ]; then
    sha256sum -c --quiet $FM0SHA
    BES=(--m0-losses $FM0 --m0-beside "$(tval targeted.m0_beside_file --path)" --m0-note "$M0NOTE")
  fi
}
fs1py() {
  if [ "$DRY" = 1 ]; then
    dlog python $FS1PY "$@"
    ${TRAIN_DRY_PY:?TRAIN_DRY_PY must name the Mac python in dry mode} $FS1PY "$@"
  else
    $WPY $FS1PY "$@"
  fi
}
is_fs1_cfg() { [ "$(basename "$CFG")" = $FS1_CFG_NAME ] || { step "the blocks read $CFG, not $FS1_CFG_NAME (start the chain with trainfs1_blocks/main.sh)"; false; }; }
run_name_ok() {
  local rn; rn=$(val run_name)
  [ "$rn" = "$(cat $TR/run_name)" ] || { step "run_name $rn of $FS1_CFG_NAME is not this machine's run $(cat $TR/run_name)"; false; }
}
overrides_ok() { fs1py overrides --config $CFG | cmp - $OVR || { step "the overrides file $OVR does not hold the lines of $FS1_CFG_NAME and no other"; false; }; }
real() { if [ "$DRY" = 1 ]; then dlog python "$@"; "${TRAIN_DRY_PY:?}" "$@"; else python "$@"; fi; }
end_here() { step "$1"; echo "$1" > $O/ENDED; }
fits_or_end() {
  local name=$1 rc=0 line; shift
  real stopa_measure.py budget "$@" --stop-at $STOP_AT > $O/$name.txt 2>&1 || rc=$?
  line=$(tail -n 1 $O/$name.txt)
  case $rc in
    0) step "$line" ;;
    1) case "$line" in SKIP*) end_here "TIME: $line" ;; *) step "$line"; false ;; esac ;;
    *) step "$line"; false ;;
  esac
}
