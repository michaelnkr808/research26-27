#!/bin/bash
# fd16_timer.sh: the on-machine stop of the 16-layer sizing check (RUN-vast-16.md section 5). Started on the machine
# right after the link test, before any upload; it runs on its own, apart from the measurement, so a lost Mac, a lost
# SSH session or a hung measurement cannot keep the machine billing.
#
# usage: bash fd16_timer.sh --check-key        (the instance's own key answers; no key printed)
#        nohup bash fd16_timer.sh <created epoch> <billed $/h> <download $/TB> <upload $/TB> > timer.out 2>&1 &
#   created epoch: the Mac's `date +%s` right after `vastai create instance` returned (RUN-vast-16.md section 4)
#   billed $/h: the offer's dph_total at the 300 GB disk asked for; $/TB: the host's download and upload prices
# Soft stop, at SOFT_H (2.5) hours after creation or SOFT_USD ($4) in all, whichever comes first: writes $FD/SOFT_STOP
#   (the reason) and ends every process of the measurement (the tree under the pid in $FD/measure.pid), so the Mac copies
#   what exists off and destroys the machine (RUN-vast-16.md section 11). Nothing restarts the measurement.
# Hard stop, at HARD_H (3) hours or HARD_USD ($5): stops the instance through Vast's API with the instance's own key
#   (CONTAINER_ID and CONTAINER_API_KEY, which Vast puts in the container's environment, read from /proc/1/environ and
#   never printed), retried every STOP_RETRY_S (60) seconds until the call succeeds, then writes $FD/HARD_STOP and exits.
#   A stopped instance bills its disk only; the Mac destroys it.
# Dollars = hours since creation x rate + bytes received x download $/TB + bytes sent x upload $/TB, the bytes counted on
# the machine's interfaces (all but lo) from the moment the timer starts (it starts before any download).
# The status line (hours, dollars, soft, hard) is rewritten in $FD/timer.status every TICK (30) seconds.
# Overrides, for the Mac dry run only: FD, TICK, STOP_RETRY_S, NOW_CMD, NET_CMD, STOP_CMD, KILL_WAIT_S.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/fd16_lib.sh"
env_of_1() { tr '\0' '\n' < /proc/1/environ | sed -n "s/^$1=//p"; }
# fd16_timer.sh --check-key: the instance's own id and key are in the container's environment and the key answers
# (RUN-vast-16.md section 6); prints no key
if [ "${1-}" = "--check-key" ]; then
  FD=${FD:-/root/fd16}
  ID=$(env_of_1 CONTAINER_ID)
  [ -n "$ID" ] || { echo "MISSING: CONTAINER_ID"; exit 3; }
  [ "$(tr '\0' '\n' < /proc/1/environ | grep -c '^CONTAINER_API_KEY=')" = 1 ] || { echo "MISSING: CONTAINER_API_KEY"; exit 3; }
  "$FD/vastcli/bin/vastai" show instance "$ID" --api-key "$(env_of_1 CONTAINER_API_KEY)" --raw > /dev/null \
    || { echo "the instance key does not answer"; exit 3; }
  echo "key works for instance $ID"; exit 0
fi
CREATED=${1-}; RATE=${2-}; DOWN=${3-}; UP=${4-}
isnum() { echo "$1" | grep -Eq '^[0-9]+([.][0-9]+)?$'; }
case "$CREATED" in ''|*[!0-9]*) echo "REFUSED: created epoch '$CREATED' is not a whole number"; exit 2 ;; esac
for v in "$RATE" "$DOWN" "$UP"; do isnum "$v" || { echo "REFUSED: '$v' is not a non-negative number"; exit 2; }; done
awk -v r="$RATE" 'BEGIN {exit !(r > 0)}' || { echo "REFUSED: rate '$RATE' must be above 0"; exit 2; }
SOFT_H=${SOFT_H:-2.5}; SOFT_USD=${SOFT_USD:-4}; HARD_H=${HARD_H:-3}; HARD_USD=${HARD_USD:-5}
TICK=${TICK:-30}; STOP_RETRY_S=${STOP_RETRY_S:-60}; FD=${FD:-/root/fd16}
mkdir -p "$FD"; LOGF=$FD/timer.log

net_bytes() {   # "received sent" over every interface but lo
  awk 'NR > 2 {sub(/^ +/, ""); split($0, a, ":"); if (a[1] == "lo") next; split(a[2], f, " "); rx += f[1]; tx += f[9]}
       END {printf "%.0f %.0f\n", rx + 0, tx + 0}' /proc/net/dev
}
vast_stop() {   # the instance's own id and key; output to the log, the key never echoed
  "$FD/vastcli/bin/vastai" stop instance "$(env_of_1 CONTAINER_ID)" --api-key "$(env_of_1 CONTAINER_API_KEY)"
}
now() { if [ -n "${NOW_CMD:-}" ]; then eval "$NOW_CMD"; else date +%s; fi; }
net() { if [ -n "${NET_CMD:-}" ]; then eval "$NET_CMD"; else net_bytes; fi; }
stop_instance() { if [ -n "${STOP_CMD:-}" ]; then eval "$STOP_CMD"; else vast_stop; fi; }

read RX0 TX0 <<EOF
$(net)
EOF
NOW=$(now)
case "$NOW" in ''|*[!0-9]*) say "REFUSED: clock gave '$NOW'"; exit 2 ;; esac
awk -v n="$NOW" -v c="$CREATED" -v h="$HARD_H" 'BEGIN {exit !(n < c + h * 3600)}' \
  || { say "REFUSED: the hard stop (created $CREATED + $HARD_H h) has already passed at $NOW"; exit 2; }
say "armed: created $CREATED, soft at $SOFT_H h or \$$SOFT_USD, hard at $HARD_H h or \$$HARD_USD; rate \$$RATE/h, \$$DOWN/TB down, \$$UP/TB up; bytes at start $RX0 in, $TX0 out"
SOFT_DONE=0; N=0
while true; do
  NOW=$(now)
  read RX TX <<EOF
$(net)
EOF
  set -- $(awk -v n="$NOW" -v c="$CREATED" -v r="$RATE" -v d="$DOWN" -v u="$UP" -v rx="$RX" -v rx0="$RX0" \
                -v tx="$TX" -v tx0="$TX0" -v sh="$SOFT_H" -v su="$SOFT_USD" -v hh="$HARD_H" -v hu="$HARD_USD" 'BEGIN {
      h = (n - c) / 3600; usd = h * r + (rx - rx0) / 1e12 * d + (tx - tx0) / 1e12 * u
      why_s = (h >= sh) ? "time" : ((usd >= su) ? "dollars" : "-")
      why_h = (h >= hh) ? "time" : ((usd >= hu) ? "dollars" : "-")
      printf "%.4f %.4f %s %s\n", h, usd, why_s, why_h }')
  H=$1; USD=$2; WHY_SOFT=$3; WHY_HARD=$4
  echo "$(date -u +%FT%TZ) hours $H dollars $USD in $((RX - RX0)) out $((TX - TX0)) soft $WHY_SOFT hard $WHY_HARD" > "$FD/timer.status"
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
    until stop_instance >> "$LOGF" 2>&1; do say "stop call failed, retrying in $STOP_RETRY_S s"; sleep "$STOP_RETRY_S"; done
    say "stop call succeeded"; touch "$FD/HARD_STOP"
    exit 0
  fi
  sleep "$TICK"
done
