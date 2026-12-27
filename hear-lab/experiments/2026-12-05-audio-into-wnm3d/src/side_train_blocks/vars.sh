B=$X/src/side_train_blocks
TCFG=$X/config-side-gate.yaml
is_side_cfg() { [ "$(basename "$CFG")" = config-train-side.yaml ] && [ "$(basename "$INPUTS")" = side-data-v1 ] || { step "the blocks read $CFG and $INPUTS, not config-train-side.yaml and side-data-v1"; false; }; }
sidepy() {
  if [ "$DRY" = 1 ]; then
    dlog python side_train.py "$@"
    ${TRAIN_DRY_PY:?TRAIN_DRY_PY must name the Mac python in dry mode} $X/src/side_train.py "$@"
  else
    $WPY $X/src/side_train.py "$@"
  fi
}
place_folder() {
  local from=$1 to=$2
  if [ -L "$to" ]; then
    [ "$(readlink "$to")" = "$from" ] || { step "$to is a link to something other than $from"; return 1; }
  elif [ -e "$to" ]; then
    step "$to is there and is not the link to $from"; return 1
  else
    mkdir -p "$(dirname "$to")"; ln -s "$from" "$to"
  fi
  [ ! -e "$to/meta/interiorgs_nav_stats.json" ] || { step "saved action statistics lie in $from; they do not say from how many episodes they were made"; return 1; }
}
