TB=$B
B=$X/src/targeted_blocks
TCFG=$X/config-targeted.yaml
if [ "${TRAIN_DRY:-0}" = 1 ] && [ -n "${TARGETED_DRY_CFG:-}" ]; then TCFG=$TARGETED_DRY_CFG; fi
TOUT=$O/targeted
TACT=$O/actions
tval() { local CFG=$TCFG; val "$@"; }
count_lines() { wc -l < "$1" | tr -d ' '; }
count_files() { ls "$1" | wc -l | tr -d ' '; }
distinct_ids() { tr -s ' \t' '\n\n' < "$1" | sed '/^$/d' | sort -u | wc -l | tr -d ' '; }
store_lines() { sed 's|.*|  store/&.npz|' "$1" | grep -F -f - "$2" > "$3"; }
