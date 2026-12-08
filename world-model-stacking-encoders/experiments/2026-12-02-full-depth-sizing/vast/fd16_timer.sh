#!/bin/bash
# fd16_timer.sh: the on-machine stop of the 16-layer sizing check (RUN-vast-16.md section 6). Started on the machine
# right after the link test, before any data goes up; it runs on its own, apart from the measurement, so a lost Mac, a
# lost SSH session or a hung measurement cannot keep the GPU billing.
#
# usage: bash fd16_timer.sh --check-key        (the instance's own key answers a read; no key printed)
#        nohup bash fd16_timer.sh <elapsed0 s> <mac epoch> <billed $/h> <download $/TB> <upload $/TB> > timer.out 2>&1 &
#   elapsed0: seconds the instance had already existed at <mac epoch>, computed ONCE on the Mac just before this call as
#     the larger of (Mac now - Vast's start_date) and (Mac now - CREATED, the Mac's stamp after the create returned);
#   mac epoch: the Mac's `date +%s` at that moment.
# ONE CLOCK. The timer takes its own start stamp T0 from the machine's clock and from then on counts
#   elapsed = elapsed0 + (machine now - T0) + SAFETY_S (default 120 s);
#   only differences of the machine's clock are used, so an offset of the machine's clock does not move the stops.
#   It refuses to arm (exit 2) if |T0 - mac epoch| > CLOCK_BOUND_S (default 60 s): a machine clock that far from the
#   Mac's, or an arming call that slow, is not trusted.
#   Worst-case error: the stops fire up to SAFETY_S early; they fire late only if the real time from the Mac's reading
#   to T0 (the arming SSH call, timed on the Mac, RUN-vast-16.md section 6) is more than SAFETY_S, or if billing began
#   earlier than both Vast's start_date and CREATED (not expected; not checkable here), or by the machine clock's drift
#   over 3 h (NTP-disciplined clocks drift far less than a second; a clock step during the run is not detected).
# Soft stop, at SOFT_H (2.5) hours or SOFT_USD ($4), whichever comes first: writes $FD/SOFT_STOP (the reason) and ends
#   every process of the measurement (the tree under the pid in $FD/measure.pid). It also writes $FD/soft_at (the
#   machine-clock epoch of the soft stop by time) at arming, which fd16_measure.sh uses to bound the training step.
# Hard stop, at HARD_H (3) hours or HARD_USD ($5): calls Vast's API to STOP the instance with the instance's own key
#   (CONTAINER_ID and CONTAINER_API_KEY from /proc/1/environ, never printed), then CONFIRMS by reading the instance's
#   state with the same key; the call's exit code alone does not count. No confirmation: retry stop and read every
#   STOP_RETRY_S (60) seconds, logged, until confirmed; then $FD/HARD_STOP. What this does NOT enforce: a stopped
#   instance still bills its disk until the Mac destroys it (RUN-vast-16.md section 12, its deadline), and the read
#   permission of the instance key is checked by --check-key, its stop permission only when it is used.
# Dollars = elapsed hours x rate + bytes received x download $/TB + bytes sent x upload $/TB, the bytes counted on the
#   machine's interfaces (all but lo) from the timer's start (it starts before any download).
# Overrides, for the Mac tests only: FD, TICK, STOP_RETRY_S, NOW_CMD, NET_CMD, STOP_CMD, CONFIRM_CMD, KILL_WAIT_S.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/fd16_lib.sh"
FD=${FD:-/root/fd16}
env_of_1() { tr '\0' '\n' < /proc/1/environ | sed -n "s/^$1=//p"; }
vast() { "$FD/vastcli/bin/vastai" "$@" --api-key "$(env_of_1 CONTAINER_API_KEY)"; }
if [ "${1-}" = "--check-key" ]; then
  ID=$(env_of_1 CONTAINER_ID)
  [ -n "$ID" ] || { echo "MISSING: CONTAINER_ID"; exit 3; }
  [ "$(tr '\0' '\n' < /proc/1/environ | grep -c '^CONTAINER_API_KEY=')" = 1 ] || { echo "MISSING: CONTAINER_API_KEY"; exit 3; }
  vast show instance "$ID" --raw > "$FD/check-key.json" || { echo "the instance key does not answer"; exit 3; }
  "$FD/vastcli/bin/python" "$HERE/fd16_state.py" "$FD/check-key.json" --print || true
  echo "key works for instance $ID (read); its stop permission is not tested before the hard stop"; exit 0
fi
ELAPSED0=${1-}; MAC_NOW=${2-}; RATE=${3-}; DOWN=${4-}; UP=${5-}
isnum() { echo "$1" | grep -Eq '^[0-9]+([.][0-9]+)?$'; }
case "$ELAPSED0" in ''|*[!0-9]*) echo "REFUSED: elapsed0 '$ELAPSED0' is not a whole number of seconds"; exit 2 ;; esac
case "$MAC_NOW" in ''|*[!0-9]*) echo "REFUSED: mac epoch '$MAC_NOW' is not a whole number"; exit 2 ;; esac
for v in "$RATE" "$DOWN" "$UP"; do isnum "$v" || { echo "REFUSED: '$v' is not a non-negative number"; exit 2; }; done
awk -v r="$RATE" 'BEGIN {exit !(r > 0)}' || { echo "REFUSED: rate '$RATE' must be above 0"; exit 2; }
SOFT_H=${SOFT_H:-2.5}; SOFT_USD=${SOFT_USD:-4}; HARD_H=${HARD_H:-3}; HARD_USD=${HARD_USD:-5}
TICK=${TICK:-30}; STOP_RETRY_S=${STOP_RETRY_S:-60}; SAFETY_S=${SAFETY_S:-120}; CLOCK_BOUND_S=${CLOCK_BOUND_S:-60}
mkdir -p "$FD"; LOGF=$FD/timer.log

net_bytes() {   # "received sent" over every interface but lo
  awk 'NR > 2 {sub(/^ +/, ""); split($0, a, ":"); if (a[1] == "lo") next; split(a[2], f, " "); rx += f[1]; tx += f[9]}
       END {printf "%.0f %.0f\n", rx + 0, tx + 0}' /proc/net/dev
}
vast_stop() { vast stop instance "$(env_of_1 CONTAINER_ID)"; }
vast_confirm() {   # the instance's state read with its own key; exit 0 only if it reads as stopped
  vast show instance "$(env_of_1 CONTAINER_ID)" --raw > "$FD/stop-state.json" \
    && "$FD/vastcli/bin/python" "$HERE/fd16_state.py" "$FD/stop-state.json"
}
now() { if [ -n "${NOW_CMD:-}" ]; then eval "$NOW_CMD"; else date +%s; fi; }
net() { if [ -n "${NET_CMD:-}" ]; then eval "$NET_CMD"; else net_bytes; fi; }
stop_instance() { if [ -n "${STOP_CMD:-}" ]; then eval "$STOP_CMD"; else vast_stop; fi; }
confirm_stopped() { if [ -n "${CONFIRM_CMD:-}" ]; then eval "$CONFIRM_CMD"; else vast_confirm; fi; }

read RX0 TX0 <<EOF
$(net)
EOF
T0=$(now)
case "$T0" in ''|*[!0-9]*) say "REFUSED: clock gave '$T0'"; exit 2 ;; esac
SKEW=$((T0 - MAC_NOW)); ABS=${SKEW#-}
[ "$ABS" -le "$CLOCK_BOUND_S" ] || { say "REFUSED: machine clock $T0 and Mac clock $MAC_NOW differ by $SKEW s (bound $CLOCK_BOUND_S s); not armed"; exit 2; }
awk -v e="$ELAPSED0" -v s="$SAFETY_S" -v h="$HARD_H" 'BEGIN {exit !(e + s < h * 3600)}' \
  || { say "REFUSED: elapsed0 $ELAPSED0 s + safety $SAFETY_S s is already at the hard stop ($HARD_H h)"; exit 2; }
echo "$T0" > "$FD/timer.t0"
awk -v t="$T0" -v e="$ELAPSED0" -v s="$SAFETY_S" -v h="$SOFT_H" 'BEGIN {printf "%d\n", t + h * 3600 - e - s}' > "$FD/soft_at"
say "armed: machine T0 $T0, Mac $MAC_NOW (difference $SKEW s, bound $CLOCK_BOUND_S s), elapsed0 $ELAPSED0 s, safety $SAFETY_S s; soft at $SOFT_H h or \$$SOFT_USD (machine epoch $(cat "$FD/soft_at") by time), hard at $HARD_H h or \$$HARD_USD; rate \$$RATE/h, \$$DOWN/TB down, \$$UP/TB up; bytes at start $RX0 in, $TX0 out"
SOFT_DONE=0; N=0
while true; do
  NOW=$(now)
  read RX TX <<EOF
$(net)
EOF
  set -- $(awk -v n="$NOW" -v t0="$T0" -v e0="$ELAPSED0" -v sf="$SAFETY_S" -v r="$RATE" -v d="$DOWN" -v u="$UP" \
                -v rx="$RX" -v rx0="$RX0" -v tx="$TX" -v tx0="$TX0" -v sh="$SOFT_H" -v su="$SOFT_USD" -v hh="$HARD_H" \
                -v hu="$HARD_USD" 'BEGIN {
      h = (e0 + (n - t0) + sf) / 3600; usd = h * r + (rx - rx0) / 1e12 * d + (tx - tx0) / 1e12 * u
      why_s = (h >= sh) ? "time" : ((usd >= su) ? "dollars" : "-")
      why_h = (h >= hh) ? "time" : ((usd >= hu) ? "dollars" : "-")
      printf "%.4f %.4f %s %s\n", h, usd, why_s, why_h }')
  H=$1; USD=$2; WHY_SOFT=$3; WHY_HARD=$4
  echo "$(date -u +%FT%TZ) hours $H dollars $USD in $((RX - RX0)) out $((TX - TX0)) soft $WHY_SOFT hard $WHY_HARD (hours include the $SAFETY_S s safety)" > "$FD/timer.status"
  N=$((N + 1)); [ $((N % 20)) = 1 ] && say "tick: hours $H, dollars $USD"
  if [ "$WHY_SOFT" != "-" ] && [ "$SOFT_DONE" = 0 ]; then
    SOFT_DONE=1
    echo "soft stop by $WHY_SOFT at hours $H, dollars $USD" > "$FD/SOFT_STOP"
    say "SOFT STOP by $WHY_SOFT (hours $H, dollars $USD): ending the measurement"
    if [ -s "$FD/measure.pid" ]; then kill_tree "$(cat "$FD/measure.pid")" >> "$LOGF" 2>&1; fi
    say "measurement processes ended; the Mac copies off and destroys"
  fi
  if [ "$WHY_HARD" != "-" ]; then
    say "HARD STOP by $WHY_HARD (hours $H, dollars $USD): stopping the instance"
    if [ -s "$FD/measure.pid" ]; then kill_tree "$(cat "$FD/measure.pid")" >> "$LOGF" 2>&1; fi
    while true; do
      if stop_instance >> "$LOGF" 2>&1; then
        if confirm_stopped >> "$LOGF" 2>&1; then break; fi
        say "stop call returned 0 but the instance does not read as stopped; retrying in $STOP_RETRY_S s"
      else
        say "stop call failed; retrying in $STOP_RETRY_S s"
      fi
      sleep "$STOP_RETRY_S"
    done
    say "stop confirmed: the instance reads as stopped (its disk bills until the Mac destroys it)"; touch "$FD/HARD_STOP"
    exit 0
  fi
  sleep "$TICK"
done
