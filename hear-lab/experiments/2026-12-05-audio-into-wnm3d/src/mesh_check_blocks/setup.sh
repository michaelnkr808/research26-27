#!/bin/bash
# usage: setup.sh [RUN TESTS]; the audio environment, the renderer at its pin, the ears; ends with SETUP_DONE or SETUP_FAILED
set -eEuo pipefail
W=/workspace/mesh; R=$W/out/${1:-mesh-check-v1}; X=$W/repo/hear-lab/experiments
E=$X/2026-12-05-audio-into-wnm3d; S2=$X/2026-11-26-step2-audio-check
mkdir -p $R/env; cd $W
trap 'echo "SETUP FAILED at line $LINENO"; touch $W/out/SETUP_FAILED' ERR
DEBIAN_FRONTEND=noninteractive apt-get install -y git wget file binutils ca-certificates
wget -q https://repo.anaconda.com/miniconda/Miniconda3-py313_25.11.1-1-Linux-x86_64.sh
echo "e0b10e050e8928e2eb9aad2c522ee3b5d31d30048b8a9997663a8a460d538cef  Miniconda3-py313_25.11.1-1-Linux-x86_64.sh" | sha256sum -c
bash Miniconda3-py313_25.11.1-1-Linux-x86_64.sh -b -p $W/miniconda3
set +u; source $W/miniconda3/etc/profile.d/conda.sh
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
conda create -n step2audio python=3.11 -y; conda activate step2audio; set -u
lscpu > $R/env/lscpu.txt; free -g > $R/env/free.txt; df -h /workspace > $R/env/df.txt; nproc > $R/env/nproc.txt
pip install -r $S2/src/requirements-step2.txt; pip check; pip freeze > $R/env/pip-freeze.txt
git clone -q https://github.com/facebookresearch/rlr-audio-propagation.git
git -C rlr-audio-propagation checkout -q 4fd446b4abb5c71fb7a232a083bbddd65f25fc6f
P=rlr-audio-propagation/RLRAudioPropagationPkg; mkdir -p hrtf
curl -fsSL -o hrtf/mit_kemar_normal_pinna.sofa https://sofacoustics.org/data/database/mit/mit_kemar_normal_pinna.sofa
cat > pins.sha256 <<EOF
31e948eef4908d8cbb403b5f445d9d0eab59fc81b05a658538f8795984f9bfb4  $P/libs/linux/x64/libRLRAudioPropagation.so
77cc3b16f45843b1138020837d4f78aeaf0abda2427f658291b632d84afbb1f4  $P/data/mp3d_material_config.json
e7035994f5fd754058424c061380ee92b1d5ed58fccef2887a4266916616acdf  hrtf/mit_kemar_normal_pinna.sofa
3522b2ebadc2893d09bcff02755bee6471029579897eec750745a711673fe9bd  inputs/telephone.wav
EOF
sha256sum -c pins.sha256 | tee $R/env/pins.txt
ldd $P/libs/linux/x64/libRLRAudioPropagation.so > $R/env/rlr-ldd.txt
if grep -q "not found" $R/env/rlr-ldd.txt; then echo "a library is missing"; false; fi
( cd $E/src && python -m unittest ${2:-test_mesh_check test_stopc_paths test_stopc_noise} ) > $R/env/unit-tests.txt 2>&1
touch $W/out/SETUP_DONE; echo "setup done $(date -u +%FT%TZ)"
