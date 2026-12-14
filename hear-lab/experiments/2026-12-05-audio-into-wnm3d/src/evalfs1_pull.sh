#!/bin/bash
set -u
ENV_FILE=$1
. "$ENV_FILE"
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
: "${SSH_BIN:=ssh}" "${RSYNC_BIN:=rsync}" "${NOW_CMD:=date +%s}" "${START_AFTER_S:=0}"
DEST=$BASE/results/$RUN
STATE=$BASE/results/$RUN-pull
LOG=$STATE/pull.log
mkdir -p "$STATE"
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
force=0
if [ -e "$STATE/FORCE_ONCE" ]; then rm -f "$STATE/FORCE_ONCE"; force=1; fi
now=$($NOW_CMD)
[ "$force" = 1 ] || [ "$now" -ge $(( CREATED_UNIX + START_AFTER_S )) ] || exit 0
[ -e "$STATE/PULLED" ] && exit 0
if ! mkdir "$STATE/lock" 2>/dev/null; then
  old=$(cat "$STATE/lock/pid" 2>/dev/null || echo "")
  if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then say "another pull is running (pid $old)"; exit 0; fi
  say "stale lock (pid ${old:-none}) taken over"
fi
echo $$ > "$STATE/lock/pid"
trap 'rm -rf "$STATE/lock"' EXIT
SSHO=(-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o StrictHostKeyChecking=accept-new -p "$PORT")
SSH=("$SSH_BIN" "${SSHO[@]}" "root@$HOST")
RSH="$SSH_BIN ${SSHO[*]}"
O=$REMOTE_BASE/out
if [ -e "$STATE/COPIED" ]; then
  if "${SSH[@]}" "rm -f $O/COPYING" 2>>"$LOG"; then
    { cat "$STATE/COPIED"; echo "copying_removed 0 at $(date -u +%FT%TZ)"; } > "$STATE/PULLED"
    say "COPYING removed on a later round; pulled"
  else
    say "COPYING still held: removal failed again; retry next round"
  fi
  exit 0
fi
found=$("${SSH[@]}" "ls $O 2>/dev/null; true" 2>>"$LOG")
rc=$?
if [ $rc -ne 0 ]; then say "unreachable or auth failed (ssh exit $rc)"; exit 0; fi
marker=$(printf '%s\n' "$found" | grep -x -E 'WORK_DONE|RUN_FAILED|SETUP_FAILED' | tr '\n' ' ')
if [ -z "$marker" ]; then say "not done"; exit 0; fi
say "markers: $marker; copying"
if ! "${SSH[@]}" "touch $O/COPYING" 2>>"$LOG"; then say "COPYING not set; retry next round"; exit 0; fi
mkdir -p "$DEST"
"$RSYNC_BIN" -a --timeout=120 -e "$RSH" "root@$HOST:$O/$RUN/" "$DEST/" >> "$LOG" 2>&1
r1=$?
"$RSYNC_BIN" -a --timeout=120 -e "$RSH" "root@$HOST:$REMOTE_BASE/setup.log" "root@$HOST:$REMOTE_BASE/run.log" "root@$HOST:$REMOTE_BASE/timer.log" "$STATE/" >> "$LOG" 2>&1
r2=$?
if [ $r1 -ne 0 ]; then
  "${SSH[@]}" "rm -f $O/COPYING" 2>>"$LOG"
  say "rsync of the out folder failed (exit $r1); COPYING removal exit $?; retry next round"
  exit 0
fi
check=$(cd "$BASE" && "$PY" "$MANIFEST_PY" "results/$RUN" --check 2>&1)
rc_check=$?
tok=$("${SSH[@]}" 'ls ~/.cache/huggingface/token /dev/shm/hft 2>&1' 2>>"$LOG")
{
  echo "copied_at $(date -u +%FT%TZ)"
  echo "markers $marker"
  echo "rsync_out $r1"
  echo "rsync_logs $r2"
  echo "manifest_check_exit $rc_check"
  echo "$check"
  echo "token_check"
  echo "$tok"
} > "$STATE/COPIED"
if "${SSH[@]}" "rm -f $O/COPYING" 2>>"$LOG"; then
  { cat "$STATE/COPIED"; echo "copying_removed 0 at $(date -u +%FT%TZ)"; } > "$STATE/PULLED"
  say "pulled; manifest check exit $rc_check"
else
  say "copied, but COPYING removal failed; retry next round"
fi
