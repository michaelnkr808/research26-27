B=$X/src/side_train_blocks
TCFG=$X/config-side-gate.yaml
is_side_cfg() { [ "$(basename "$CFG")" = config-train-side.yaml ] && [ "$(basename "$INPUTS")" = side-data-v1 ] || { step "the blocks read $CFG and $INPUTS, not config-train-side.yaml and side-data-v1"; false; }; }
source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/pending.sh"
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
