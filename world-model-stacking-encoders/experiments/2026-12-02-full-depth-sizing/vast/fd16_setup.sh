#!/bin/bash
# fd16_setup.sh: the machine's environment for the 16-layer sizing check (RUN-vast-16.md section 7). Run on the machine
# after the timer is armed and /root/fd16/{src,vast} and their sha256 lists are uploaded:
#   nohup bash /root/fd16/vast/fd16_setup.sh > /root/fd16/logs/setup.out 2>&1 < /dev/null &
# Steps, each logged to /root/fd16/logs/setup.log: the image's Python and torch (2.7.1, CUDA 12.8, GPU visible); the src
# and helper files against the sha256 lists made from git on the Mac; the Python packages by src/setup_env.sh (the
# Nautilus Jobs' pinned pip list and Fast-WAM 7faa711; pip only, no conda install, so no python or openssl pin is
# needed); the Wan files from Hugging Face checked against the pins (stage_wan.py). Ends with SETUP_DONE, or
# SETUP_FAILED and the failing line. Nothing here loops or waits.
# Overrides for a dry run only: FD, PY, WAN.
set -Eeuo pipefail
FD=${FD:-/root/fd16}; PY=${PY:-python}; WAN=${WAN:-/root/wan/Wan2.2-TI2V-5B}
mkdir -p "$FD/logs"; LOGF=$FD/logs/setup.log
. "$FD/vast/fd16_lib.sh"
trap 'rc=$?; say "SETUP FAILED (exit $rc) at line $LINENO: $BASH_COMMAND"; touch "$FD/SETUP_FAILED"' ERR
# the image's environment (PATH to /opt/conda), saved by the create line's --onstart-cmd; set +u: it may read unset names
[ -f /root/image-env.sh ] || { say "ABORT: /root/image-env.sh missing (the create's --onstart-cmd did not run)"; touch "$FD/SETUP_FAILED"; exit 10; }
set +u; . /root/image-env.sh; set -u
caps "${THREADS:-8}"
say "1 image: $(command -v $PY), $($PY -V 2>&1)"
$PY -c 'import sys, torch; v = torch.__version__.split("+")[0]; ok = v == "2.7.1" and torch.version.cuda == "12.8" and torch.cuda.is_available(); print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available()); sys.exit(0 if ok else 1)' 2>&1 | tee -a "$LOGF"
say "2 src and helper files against the lists from git"
( cd "$FD/src" && sha256sum -c "$FD/src.sha256" ) 2>&1 | tee -a "$LOGF"
( cd "$FD/vast" && sha256sum -c "$FD/vast.sha256" ) 2>&1 | tee -a "$LOGF"
say "3 pip (src/setup_env.sh, at most 30 min)"
timeout --kill-after=60 1800 bash "$FD/src/setup_env.sh" > "$FD/logs/pip-env.log" 2>&1 || { tail -30 "$FD/logs/pip-env.log"; false; }
tail -1 "$FD/logs/pip-env.log" | tee -a "$LOGF"
say "4 Wan files from Hugging Face, checked against the pins"
$PY "$FD/vast/stage_wan.py" --out "$WAN" 2>&1 | tee "$FD/logs/stage-wan.log"
say "5 disk"; df -h / "$FD" 2>&1 | tee -a "$LOGF"
touch "$FD/SETUP_DONE"; say "SETUP DONE"
