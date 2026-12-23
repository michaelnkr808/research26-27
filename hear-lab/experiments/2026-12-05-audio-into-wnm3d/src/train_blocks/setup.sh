#!/bin/bash
# Section 4a: the two environments side by side (each ends with its downloads, dl_wnm.sh and dl_gn0.sh), then the
# token dropped. NOT re-runnable: the Miniforge and Miniconda installs, the clones and conda create hit existing targets
# (RUN-train.md section 4 says what to do after a failure).
BLOCK=setup KIND=SETUP; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
step "4 setup: env_wnm and env_gn0 side by side"
DEBIAN_FRONTEND=noninteractive timeout 1800 apt-get install -y -o DPkg::Lock::Timeout=1200 git git-lfs wget file binutils ca-certificates libgl1 libglib2.0-0
lscpu > $O/env/lscpu.txt; free -g > $O/env/free.txt; df -h $WS > $O/env/df.txt; nproc > $O/env/nproc.txt
nvidia-smi > $O/env/nvidia-smi.txt
cat /sys/fs/cgroup/pids.max > $O/env/pids-max.txt 2>/dev/null || echo unknown > $O/env/pids-max.txt
rm -f $O/ENV_WNM_DONE $O/ENV_GN0_DONE
start_bg bash $B/env_wnm.sh > $O/blocks/env_wnm.log 2>&1
P1=${BGPIDS##* }
start_bg bash $B/env_gn0.sh > $O/blocks/env_gn0.log 2>&1
P2=${BGPIDS##* }
rc=0; wait $P1 || rc=1; wait $P2 || rc=1
[ $rc -eq 0 ] && [ -f $O/ENV_WNM_DONE ] && [ -f $O/ENV_GN0_DONE ] || { step "a setup block failed: see blocks/env_*.log"; false; }
rm -f $HFT
for f in $HF_TOKEN_FILES $HFT; do [ ! -e $f ] || { echo "TOKEN FILE PRESENT: $f"; false; }; done
touch $O/SETUP_ENVS_DONE; step "4a environments done"
