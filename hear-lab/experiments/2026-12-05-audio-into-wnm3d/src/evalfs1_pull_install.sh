#!/bin/bash
set -euo pipefail
ID=$1; HOST=$2; PORT=$3; CREATED_UNIX=$4; E_DIR=$5; MANIFEST_SRC=$6
: "${LAUNCHCTL_BIN:=launchctl}" "${CAFFEINATE_BIN:=/usr/bin/caffeinate}" "${AWAKE_S:=180000}"
SRC=$(cd "$(dirname "$0")" && pwd)
APP="$HOME/Library/Application Support/hearlab-evalfs1-pull"
AGENTS="$HOME/Library/LaunchAgents"
LABEL=hearlab.evalfs1.pull
mkdir -p "$APP" "$AGENTS" "$E_DIR/results/eval-fs1-pull"
cp "$SRC/evalfs1_pull.sh" "$APP/evalfs1_pull.sh"
cp "$MANIFEST_SRC" "$APP/make_manifest.py"
cat > "$APP/pull.env" <<EOF
INSTANCE_ID=$ID
HOST=$HOST
PORT=$PORT
RUN=eval-fs1
REMOTE_BASE=/workspace/evalfs1
E_DIR=$E_DIR
CREATED_UNIX=$CREATED_UNIX
START_AFTER_S=72000
PY=/opt/homebrew/bin/python3.11
MANIFEST_PY=$APP/make_manifest.py
EOF
sed -e "s|@PULL_SH@|$APP/evalfs1_pull.sh|" -e "s|@ENV_FILE@|$APP/pull.env|" -e "s|@DEST_LOGDIR@|$E_DIR/results/eval-fs1-pull|" \
  "$SRC/evalfs1_pull.plist.template" > "$AGENTS/$LABEL.plist"
/usr/bin/plutil -lint "$AGENTS/$LABEL.plist"
FORCE_CHECK=1 /bin/bash "$APP/evalfs1_pull.sh" "$APP/pull.env"
tail -n 1 "$E_DIR/results/eval-fs1-pull/pull.log"
"$LAUNCHCTL_BIN" bootstrap "gui/$(id -u)" "$AGENTS/$LABEL.plist"
"$LAUNCHCTL_BIN" submit -l hearlab.evalfs1.awake -- "$CAFFEINATE_BIN" -s -t "$AWAKE_S"
echo "installed $LABEL for instance $ID"
