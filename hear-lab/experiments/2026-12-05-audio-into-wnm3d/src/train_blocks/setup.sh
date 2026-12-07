#!/bin/bash
# Section 4: the two environments side by side, then the uploaded inputs checked, the token dropped, the tests.
BLOCK=setup KIND=SETUP; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
step "4 setup: env_wnm and env_gn0 side by side"
DEBIAN_FRONTEND=noninteractive timeout 1800 apt-get install -y -o DPkg::Lock::Timeout=1200 git git-lfs wget file binutils ca-certificates libgl1 libglib2.0-0
lscpu > $O/env/lscpu.txt; free -g > $O/env/free.txt; df -h $WS > $O/env/df.txt; nproc > $O/env/nproc.txt
nvidia-smi > $O/env/nvidia-smi.txt
cat /sys/fs/cgroup/pids.max > $O/env/pids-max.txt 2>/dev/null || echo unknown > $O/env/pids-max.txt
start_bg bash $B/env_wnm.sh > $O/blocks/env_wnm.log 2>&1
P1=${BGPIDS##* }
start_bg bash $B/env_gn0.sh > $O/blocks/env_gn0.log 2>&1
P2=${BGPIDS##* }
rc=0; wait $P1 || rc=1; wait $P2 || rc=1
[ $rc -eq 0 ] || { step "a setup block failed: see blocks/env_*.log"; false; }
rm -f $HFT
if ls $HF_TOKEN_FILES $HFT 2>/dev/null; then echo "TOKEN FILE PRESENT"; false; fi
step "4c the uploaded inputs (section 3b) against the committed manifests"
until [ -f $TR/UPLOAD_DONE ]; do sleep 30; done
SPLIT=$(dirname "$(val train.train_ids_file --path)")
( cd $INPUTS && sha256sum -c --quiet manifest.sha256 ) > $O/env/inputs-check.txt 2>&1
( cd $SPLIT && sha256sum -c --quiet manifest.sha256 ) > $O/env/split-check.txt 2>&1
need_dir $KEPT
( cd $KEPT && awk '$3 ~ /^export\/poses\// {print $1 "  " $3}' $X/results/stopd-v1/manifest.sha256 | sha256sum -c --quiet ) > $O/env/kept-poses-check.txt 2>&1
count_files() { ls "$1" | wc -l | tr -d ' '; }
[ "$(cap $N_IDS count_files $STORE)" = $N_IDS ]
step "4d tests on the machine (real torch)"
cact $MF wnm_3d
( cd $X/src && python -m unittest test_stopa test_train_model test_train_m0 test_train_run ) > $O/env/unit-tests.txt 2>&1
cdeact
touch $O/SETUP_DONE; step "setup done"
