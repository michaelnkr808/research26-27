#!/bin/bash
set -u
ENV_FILE=$1
. "$ENV_FILE"
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
: "${SSH_BIN:=ssh}" "${RSYNC_BIN:=rsync}" "${NOW_CMD:=date +%s}" "${START_AFTER_S:=0}"
DEST=$BASE/results/$RUN
STATE=$BASE/results/$RUN-pull
LOG=$STATE/pull.log
TLOG=$STATE/transfer.log
mkdir -p "$STATE"
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
force=0
if [ -e "$STATE/FORCE_ONCE" ]; then rm -f "$STATE/FORCE_ONCE"; force=1; fi
now=$($NOW_CMD)
[ "$force" = 1 ] || [ "$now" -ge $(( CREATED_UNIX + START_AFTER_S )) ] || exit 0
boot=$(sysctl -n kern.boottime 2>/dev/null | sed -e 's/^{ sec = \([0-9]*\).*/\1/')
if ! mkdir "$STATE/lock" 2>/dev/null; then
  old=""; oldboot=""
  [ -f "$STATE/lock/pid" ] && { read -r old oldboot < "$STATE/lock/pid" || true; }
  if [ -n "$old" ] && [ "${oldboot:-}" = "$boot" ] && kill -0 "$old" 2>/dev/null; then say "another pull is running (pid $old)"; exit 0; fi
  say "stale lock (pid ${old:-none}) taken over"
fi
echo "$$ $boot" > "$STATE/lock/pid"
trap 'rm -rf "$STATE/lock"' EXIT
SSHO=(-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o StrictHostKeyChecking=accept-new -p "$PORT")
SSH=("$SSH_BIN" "${SSHO[@]}" "root@$HOST")
RSH="$SSH_BIN ${SSHO[*]}"
O=$REMOTE_BASE/out
if [ -e "$STATE/COPIED" ]; then
  if "${SSH[@]}" "rm -f $O/COPYING" 2>>"$TLOG"; then
    sed -n 's/^sig //p' "$STATE/COPIED" > "$STATE/SIG"
    { cat "$STATE/COPIED"; echo "copying_removed 0 at $(date -u +%FT%TZ)"; } > "$STATE/PULLED"
    rm -f "$STATE/COPIED"
    say "COPYING removed on a later round; pulled"
  else
    say "COPYING still held: removal failed again; retry next round"
  fi
  exit 0
fi
found=$("${SSH[@]}" "cd $O 2>/dev/null && for m in WORK_DONE RUN_FAILED SETUP_FAILED; do [ -f \$m ] && echo \$m \$(date -r \$m +%s); done; true" 2>>"$TLOG")
rc=$?
if [ $rc -ne 0 ]; then
  [ -e "$STATE/PULLED" ] || say "unreachable or auth failed (ssh exit $rc)"
  exit 0
fi
sig=$(printf '%s\n' "$found" | grep -x -E '(WORK_DONE|RUN_FAILED|SETUP_FAILED) [0-9]+' | tr '\n' ' ')
if [ -z "$sig" ]; then [ -e "$STATE/PULLED" ] || say "not done"; exit 0; fi
if [ -e "$STATE/PULLED" ] && [ "$sig" = "$(cat "$STATE/SIG" 2>/dev/null)" ]; then exit 0; fi
marker=$sig
say "markers: $marker; copying"
if ! "${SSH[@]}" "touch $O/COPYING" 2>>"$TLOG"; then say "COPYING not set; retry next round"; exit 0; fi
mkdir -p "$DEST"
"$RSYNC_BIN" -a --timeout=120 -e "$RSH" "root@$HOST:$O/$RUN/" "$DEST/" >> "$TLOG" 2>&1
r1=$?
"$RSYNC_BIN" -a --timeout=120 -e "$RSH" "root@$HOST:$REMOTE_BASE/setup.log" "root@$HOST:$REMOTE_BASE/run.log" "root@$HOST:$REMOTE_BASE/timer.log" "$STATE/" >> "$TLOG" 2>&1
r2=$?
if [ $r1 -ne 0 ]; then
  "${SSH[@]}" "rm -f $O/COPYING" 2>>"$TLOG"
  say "rsync of the out folder failed (exit $r1); COPYING removal exit $?; retry next round"
  exit 0
fi
check=$(cd "$BASE" && "$PY" "$MANIFEST_PY" "results/$RUN" --check 2>&1)
rc_check=$?
tok=$("${SSH[@]}" 'ls ~/.cache/huggingface/token /dev/shm/hft 2>&1' 2>>"$TLOG")
{
  echo "sig $sig"
  echo "copied_at $(date -u +%FT%TZ)"
  echo "markers $marker"
  echo "rsync_out $r1"
  echo "rsync_logs $r2"
  echo "manifest_check_exit $rc_check"
  echo "$check"
  echo "token_check"
  echo "$tok"
} > "$STATE/COPIED"
if "${SSH[@]}" "rm -f $O/COPYING" 2>>"$TLOG"; then
  printf '%s' "$sig" > "$STATE/SIG"
  { cat "$STATE/COPIED"; echo "copying_removed 0 at $(date -u +%FT%TZ)"; } > "$STATE/PULLED"
  rm -f "$STATE/COPIED"
  say "pulled; manifest check exit $rc_check"
else
  say "copied, but COPYING removal failed; retry next round"
fi
