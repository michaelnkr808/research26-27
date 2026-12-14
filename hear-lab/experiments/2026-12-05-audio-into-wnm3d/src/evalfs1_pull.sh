#!/bin/bash
set -u
ENV_FILE=$1
. "$ENV_FILE"
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
: "${SSH_BIN:=ssh}" "${RSYNC_BIN:=rsync}" "${NOW_CMD:=date +%s}"
DEST=$E_DIR/results/$RUN
DEST_LOGDIR=$E_DIR/results/$RUN-pull
LOG=$DEST_LOGDIR/pull.log
mkdir -p "$DEST_LOGDIR"
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
now=$($NOW_CMD)
[ "${FORCE_CHECK:-0}" = 1 ] || [ "$now" -ge $(( CREATED_UNIX + START_AFTER_S )) ] || exit 0
[ -e "$DEST_LOGDIR/PULLED" ] && exit 0
mkdir "$DEST_LOGDIR/lock" 2>/dev/null || { say "another pull is running"; exit 0; }
trap 'rmdir "$DEST_LOGDIR/lock"' EXIT
SSH=("$SSH_BIN" -o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new -p "$PORT" "root@$HOST")
O=$REMOTE_BASE/out
marker=$("${SSH[@]}" "for m in WORK_DONE RUN_FAILED SETUP_FAILED; do [ -f $O/\$m ] && echo \$m; done; true" 2>>"$LOG")
rc=$?
if [ $rc -ne 0 ]; then say "unreachable or auth failed (ssh exit $rc)"; exit 0; fi
if [ -z "$marker" ]; then say "not done"; exit 0; fi
marker=$(echo "$marker" | tr '\n' ' ')
say "markers: $marker; copying"
if ! "${SSH[@]}" "touch $O/COPYING" 2>>"$LOG"; then say "COPYING not set; retry next round"; exit 0; fi
mkdir -p "$DEST"
"$RSYNC_BIN" -a -e "$SSH_BIN -o BatchMode=yes -o ConnectTimeout=20 -p $PORT" "root@$HOST:$O/$RUN/" "$DEST/" >> "$LOG" 2>&1
r1=$?
"$RSYNC_BIN" -a -e "$SSH_BIN -o BatchMode=yes -o ConnectTimeout=20 -p $PORT" "root@$HOST:$REMOTE_BASE/setup.log" "root@$HOST:$REMOTE_BASE/run.log" "root@$HOST:$REMOTE_BASE/timer.log" "$DEST_LOGDIR/" >> "$LOG" 2>&1
r2=$?
if [ $r1 -ne 0 ]; then
  "${SSH[@]}" "rm -f $O/COPYING" 2>>"$LOG"
  say "rsync of the out folder failed (exit $r1); COPYING removed; retry next round"
  exit 0
fi
check=$(cd "$E_DIR" && "$PY" "$MANIFEST_PY" "results/$RUN" --check 2>&1)
rc_check=$?
tok=$("${SSH[@]}" 'ls ~/.cache/huggingface/token /dev/shm/hft 2>&1' 2>>"$LOG")
"${SSH[@]}" "rm -f $O/COPYING" 2>>"$LOG"
rc_rm=$?
{
  echo "pulled_at $(date -u +%FT%TZ)"
  echo "markers $marker"
  echo "rsync_out $r1"
  echo "rsync_logs $r2"
  echo "manifest_check_exit $rc_check"
  echo "$check"
  echo "token_check"
  echo "$tok"
  echo "copying_removed $rc_rm"
} > "$DEST_LOGDIR/PULLED"
say "pulled; manifest check exit $rc_check; COPYING removed exit $rc_rm"
