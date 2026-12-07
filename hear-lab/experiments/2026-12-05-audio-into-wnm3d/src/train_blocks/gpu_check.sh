#!/bin/bash
# usage: bash gpu_check.sh <nvidia-smi csv> <min mean utilisation %> [rows]
# The mean of utilization.gpu over the last [rows] (default 60, one a second) rows of the CSV that trial.sh writes
# (nvidia-smi --format=csv: "..., 97 %, ..."); prints "GPU mean <m> % over <n> rows: PASS|LOW" and exits 0 or 1.
CSV=$1; MIN=$2; ROWS=${3:-60}
awk -F', ' '$2 ~ /^[0-9]+ %$/ {sub(/ %$/, "", $2); print $2}' "$CSV" | tail -n "$ROWS" | awk -v min="$MIN" '
  {s += $1; n++}
  END {m = (n ? s / n : 0); r = (n > 0 && m >= min) ? "PASS" : "LOW"; printf "GPU mean %.1f %% over %d rows: %s\n", m, n, r; exit (r == "PASS" ? 0 : 1)}'
