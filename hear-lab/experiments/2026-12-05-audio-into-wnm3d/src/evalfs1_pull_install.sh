#!/bin/bash
set -euo pipefail
ID=$1; HOST=$2; PORT=$3; CREATED_UNIX=$4; MANIFEST_SRC=$5
: "${LAUNCHCTL_BIN:=launchctl}" "${WAIT_S:=90}"
SRC=$(cd "$(dirname "$0")" && pwd)
BASE="$HOME/Library/Application Support/hearlab-evalfs1-pull/$ID"
AGENTS="$HOME/Library/LaunchAgents"
LABEL=hearlab.evalfs1.pull
AWAKE=hearlab.evalfs1.awake
STATE="$BASE/results/eval-fs1-pull"
if [ -e "$BASE" ]; then echo "REFUSED: $BASE exists from an earlier install; remove it first"; exit 2; fi
mkdir -p "$STATE" "$AGENTS"
cp "$SRC/evalfs1_pull.sh" "$BASE/evalfs1_pull.sh"
cp "$MANIFEST_SRC" "$BASE/make_manifest.py"
{
  printf 'INSTANCE_ID=%q\n' "$ID"
  printf 'HOST=%q\n' "$HOST"
  printf 'PORT=%q\n' "$PORT"
  printf 'RUN=%q\n' eval-fs1
  printf 'REMOTE_BASE=%q\n' /workspace/evalfs1
  printf 'BASE=%q\n' "$BASE"
  printf 'CREATED_UNIX=%q\n' "$CREATED_UNIX"
  printf 'START_AFTER_S=%q\n' 0
  printf 'PY=%q\n' /opt/homebrew/bin/python3.11
  printf 'MANIFEST_PY=%q\n' "$BASE/make_manifest.py"
} > "$BASE/pull.env"
esc() { printf '%s' "$1" | sed -e 's/[&|\\]/\\&/g'; }
sed -e "s|@PULL_SH@|$(esc "$BASE/evalfs1_pull.sh")|" -e "s|@ENV_FILE@|$(esc "$BASE/pull.env")|" -e "s|@STATE@|$(esc "$STATE")|" \
  "$SRC/evalfs1_pull.plist.template" > "$AGENTS/$LABEL.plist"
sed -e "s|@STATE@|$(esc "$STATE")|" "$SRC/evalfs1_awake.plist.template" > "$AGENTS/$AWAKE.plist"
/usr/bin/plutil -lint "$AGENTS/$LABEL.plist" "$AGENTS/$AWAKE.plist"
touch "$STATE/FORCE_ONCE"
"$LAUNCHCTL_BIN" bootstrap "gui/$(id -u)" "$AGENTS/$LABEL.plist"
last="no log line within $WAIT_S s"
for _ in $(seq 1 "$WAIT_S"); do
  if [ -s "$STATE/pull.log" ]; then last=$(tail -n 1 "$STATE/pull.log"); break; fi
  sleep 1
done
echo "first launchd round: $last"
case "$last" in
  *"not done"*|*"markers:"*|*pulled*) ;;
  *) "$LAUNCHCTL_BIN" bootout "gui/$(id -u)/$LABEL" || true
     echo "FAILED: the launchd round did not reach the machine; job unloaded; fix before leaving it"; exit 3 ;;
esac
"$LAUNCHCTL_BIN" bootstrap "gui/$(id -u)" "$AGENTS/$AWAKE.plist"
echo "installed $LABEL for instance $ID; results land in $BASE/results/eval-fs1"
