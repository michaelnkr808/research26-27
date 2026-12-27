#!/bin/bash
# Section 4a: the environments named in SETUP_ENVS (unset: both) side by side (each ends with its downloads, dl_wnm.sh and dl_gn0.sh), then the
# token dropped. NOT re-runnable: the Miniforge and Miniconda installs, the clones and conda create hit existing targets
# (RUN-train.md section 4 says what to do after a failure).
BLOCK=setup KIND=SETUP; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ENVS=${SETUP_ENVS:-env_wnm env_gn0}
marker_of() { echo "$(echo $1 | tr a-z A-Z)_DONE"; }
step "4 setup, side by side: $ENVS"
DEBIAN_FRONTEND=noninteractive timeout 1800 apt-get install -y -o DPkg::Lock::Timeout=1200 git git-lfs wget file binutils ca-certificates libgl1 libglib2.0-0
lscpu > $O/env/lscpu.txt; free -g > $O/env/free.txt; df -h $WS > $O/env/df.txt; nproc > $O/env/nproc.txt
nvidia-smi > $O/env/nvidia-smi.txt
cat /sys/fs/cgroup/pids.max > $O/env/pids-max.txt 2>/dev/null || echo unknown > $O/env/pids-max.txt
PIDS=""
for e in $ENVS; do
  rm -f $O/$(marker_of $e)
  start_bg bash $B/$e.sh > $O/blocks/$e.log 2>&1
  PIDS="$PIDS ${BGPIDS##* }"
done
rc=0
for p in $PIDS; do wait $p || rc=1; done
for e in $ENVS; do [ -f $O/$(marker_of $e) ] || rc=1; done
[ $rc -eq 0 ] || { step "a setup block failed: see blocks/env_*.log"; false; }
rm -f $HFT
for f in $HF_TOKEN_FILES $HFT; do [ ! -e $f ] || { echo "TOKEN FILE PRESENT: $f"; false; }; done
touch $O/SETUP_ENVS_DONE; step "4a environments done"
