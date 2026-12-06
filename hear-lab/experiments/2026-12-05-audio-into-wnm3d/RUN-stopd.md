# Stop D: how to run it (the per-step check of T1, Step 3)

What this does, in one breath: on one rented GPU machine it first re-renders one Step 2 episode and stops unless the
host reproduces Step 2's audio bit for bit; exports the paths of the ids past stop C's 200 pose files (Step 2's
export_poses.py, as stop C) and stops unless the overlap with stop C's export is bit-identical; then it renders Step 2's
telephone along the first `episodes.first_n` ids of Step 2's order (686, the whole order, by planning's rule; indirect
sound on, plain mesh), plus the 12 batch episodes a second time with the listener 1 mm higher (the noise
test's second draw); cuts one 10.08 s two-ear window per frame the converter keeps (S3-4), fixes the gain from those
windows (S3-6), runs MiDashengLM-Spatial's T1 and the two hand-crafted references on two-ear, ears-exchanged and
one-channel input, bins them into 10 one-second tokens (S3-5), and reads them with SARL's probe, two-fold cross-fitted over
scenes: section 6's bars on the line-of-sight steps, the occluded-step reading (balanced accuracy, probe (b)) and the
two-draw agreement of the PLAN amendments "2026-12-05: stop D design" and "2026-12-05: stop D choices". Values: `config-stopd.yaml`; code: `CODE.md`, "Stop D"; tests: `src/test_stopd.py`.

**The rental.** The experiment lead's: the owner's yes on the quote, `vastai show user` (HEAR Lab), the offer, destroy.
It runs only after this code is merged. Nothing here rents anything. Stop: `config-stopd.yaml` `rental.stop_after_create_h`
(11.5 h after create at 686 ids; section 7).

Placeholders as `RUN-noise.md`: `<REPO>` the MAIN checkout on the Mac (never a worktree), `<COMMIT>` the merged commit,
`<SCRATCH>` the Mac session's scratchpad, `<ID>` `<host>` `<port>`, `<W>` render workers = the offer's effective cores
minus 1, `<STOP_AT>` = the instance's creation time + `rental.stop_after_create_h` as Unix seconds. On the Mac:
`E=hear-lab/experiments/2026-12-05-audio-into-wnm3d`, `S2=hear-lab/experiments/2026-11-26-step2-audio-check`,
`X=hear-lab/experiments/2026-12-03-encoder-check`, `G=hear-lab/experiments/2026-11-29-scene-generator`,
`S=hear-lab/experiments/2026-12-01-scored-run-10s`, `BU=hear-lab/experiments/2026-11-29-midasheng-spatial-bringup`,
`RA=hear-lab/experiments/2026-11-20-route-a-checks`. Code blocks are indented 4 spaces: drop the indent when copying
(the heredocs end at an `EOF` line that must start the line).

**Safety pattern (as RUN-stopc.md and RUN-noise.md, with their fixes):** the stop timer is the first thing started on
the machine, before any upload or token; setup and run go in the background under `nohup` with markers; any failure
writes the manifest of what exists, then a marker the timer watches (it stops the machine 20 minutes later; the hard
stop stays `<STOP_AT>`); the stop call is retried until it succeeds; no key or token is printed or saved (the instance's
own key is read from the container's environment; the Hugging Face token lives in `/dev/shm` only during setup and is
deleted, and setup checks it is gone); `init-run` runs on the machine too, so the run's `.gitignore` is in the
manifest; the manifest is written after the last `steps.log` line; the copy-off rsync never uses `--delete`;
`--check` before destroy. **The host check is the first render step** (PLAN amendment, item 3): a host that does not
reproduce Step 2 episode 0710_841546_440's `_two_ear.wav` (sha256 22670415...) is not used: the run stops with
`HOST_MISMATCH` and `RUN_FAILED`, and the lead destroys the instance. An export that does not reproduce stop C's pose
files where they overlap stops the run the same way (`EXPORT_MISMATCH`): same key set and every field equal, except
the export's own timings and video path (`render_s`, `reset_s`, `video`), which differ on every machine (stopd-v1).

## 0. On the Mac, before renting (free)

    cd <REPO>
    git worktree add --detach <SCRATCH>/stopd-code <COMMIT>      # read-only copy of the code (not in <REPO>)
    P=/opt/homebrew/bin/python3.11; C=<SCRATCH>/stopd-code/$E/src
    ( cd $C && PYTHONDONTWRITEBYTECODE=1 $P -m unittest test_stopd test_stopa test_stopc_lib test_stopc_paths test_stopc_noise 2>&1 | tail -3 )   # OK
    $P $C/stopd_audio.py init-run <REPO>/$E/results/stopd-v1
    I=<REPO>/$E/results/stopd-inputs && $P $C/stopd_audio.py init-run $I      # its allow list keeps every input local
    $P $C/stopd_audio.py inputs --poses-from <REPO>/$E/results/stopc-v1/export/poses --out-dir $I
    # "686 ids, 12 two-draw ids, 94 scenes, 200 pose files ...; export on the machine: 686"
    # the dry run of the reading on saved records (stop C's for the 192 of the first 200 ids it rendered, the noise
    # test's for the 12; the ids past 200 have no records yet and are skipped) and SYNTHETIC features, in the scratchpad
    # (never in results/):
    D=<SCRATCH>/stopd-dry; rm -rf $D
    $P $C/stopd_analyze.py dryrun-tables --steps-from <REPO>/$E/results/stopc-v1/paths/indirect_on \
      --steps-override <REPO>/$E/results/noise-v1/paths/a-w21 --draw2-steps <REPO>/$E/results/noise-v1/paths/b-x1-d2 --out $D
    # "first-wavefront two-draw agreement, all occluded 10 fps steps of the 12: 648 of 1169" (noise-v1's figure)
    $P $C/stopd_analyze.py report --run $D --allow-synthetic --summary-name dry_summary.json
    # "[cross-fitting] 78 scenes: 39 in fold 0, 39 in fold 1"; "[test steps] line of sight 921 in 47 scenes ... occluded
    # 3792 in 69 scenes" (the dry run of 2026-12-05); about 2 minutes
    git -C <REPO> status --short $E/results      # only stopd-v1/.gitignore and stopd-inputs/.gitignore may show

**What goes up** (all already on the Mac): the code by `git archive`; from `results/stopd-inputs/`: `ids.txt`,
`draw2_ids.txt`, `hostcheck_ids.txt`, `scenes.txt`, `export_n.txt` and `poses/poses/<the first 200 ids>.json` (stop
C's pose export, the files the noise test rendered from); Step 2's `results/inputs/telephone.wav`. The scenes'
InteriorGS files are downloaded on the machine with the lead's Hugging Face token (as stop C and the noise test): with an
export (`export_n.txt` above 0) the full five files of each of the 94 scenes (the export renders the paths from the
splats, about 3.8 GB, as stop C's 83 scenes), plus Step 2's train_seen parquet; without one, the small files only.
The model is downloaded on the machine (not gated).

**0c. The SSH key** (after the lead creates the instance): `vastai attach ssh <ID> "$(cat ~/.ssh/id_ed25519.pub)"`

## 1. Machine and quote

**At 686 ids (the config):** one Linux x86-64 on-demand instance with **one A100** (40 or 80 GB; every E1 timing we
hold is an A100's: 0.21 s per 10 s file in main-v1's timed batch, 5,827 files in 624 s in its main pass), **at least 32
effective CPU cores** (16 work, about 0.4 h longer: the renders and the references run one episode per worker),
at least 64 GB RAM, **200 GB disk** (the model snapshot 33.5 GB; three conda environments about 30 GB; the kept
responses up to about 34 GB before each is deleted, 5 GB per 100 episodes in stop C; the pre-rolled clips about 5 GB;
features about 3 GB; the 94 scenes' files about 4 GB and the export's videos, deleted after the export), host
reliability at least 0.98, the driver showing CUDA 12.8 or higher in `nvidia-smi` (torch 2.8.0's wheels, as the
bring-up; `recalled`). **At 100 ids** (if the lead keeps section 6's size: `episodes.first_n: 100`, no export): the same
GPU, at least 16 cores, at least 32 GB RAM, 100 GB disk, stop at 3.25 h. Image `nvidia/cuda:12.4.1-devel-ubuntu22.04`
(sshd worked on stop C's and noise-v1's hosts; plain `ubuntu:22.04` and this image never got sshd on one California
host, RUN-noise.md section 1: if a host never gets sshd, the lead destroys it and takes the next offer).

**Quote:** state the billed hourly rate including this run's disk (200 GB at 686 ids, 100 GB at 100 ids), from an offer
search made with that disk set, e.g. `vastai search offers 'gpu_name=A100_SXM4 num_gpus=1 cpu_cores_effective>=32
disk_space>=200 reliability>=0.98 cuda_vers>=12.8' --storage 200 -o dph` (`--storage` is the GiB the listed price
includes, default 5); then the expected hours and the total and the cost at the stop (section 7).

## 2. The stop timer first, then the upload

    ssh -p <port> root@<host> 'mkdir -p /workspace/stopd/repo /workspace/stopd/inputs/poses /workspace/stopd/out'

**2a. The stop timer, the first thing on the machine** (before any upload and before the token; as RUN-noise.md 2a):

    cd /workspace/stopd
    [ -n "${CONTAINER_ID:-}" ] || export $(tr '\0' '\n' < /proc/1/environ | grep -E '^CONTAINER_(ID|API_KEY)=' | xargs)
    [ -n "${CONTAINER_ID:-}" ] && [ -n "${CONTAINER_API_KEY:-}" ] && echo "instance id and key present" || echo "MISSING: stop and tell the lead"
    apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y python3-venv curl
    python3 -m venv /workspace/stopd/vastcli && /workspace/stopd/vastcli/bin/pip install -q vastai==1.11.0
    /workspace/stopd/vastcli/bin/vastai --version                                              # 1.11.0
    /workspace/stopd/vastcli/bin/vastai show instance $CONTAINER_ID --api-key $CONTAINER_API_KEY > /dev/null && echo "key works"
    cat > /workspace/stopd/timer.sh <<'EOF'
    #!/bin/bash
    # Stops this instance at STOP_AT, or GRACE seconds after the work ends (WORK_DONE, RUN_FAILED or SETUP_FAILED),
    # unless the Mac holds COPYING (never past STOP_AT). Runs apart from setup.sh and run.sh. Log: /workspace/stopd/timer.log.
    STOP_AT=$1; GRACE=$2; O=/workspace/stopd/out
    while :; do
      now=$(date +%s); reason=""
      [ "$now" -ge "$STOP_AT" ] && reason=stop_time
      for m in WORK_DONE RUN_FAILED SETUP_FAILED; do
        if [ -z "$reason" ] && [ -f $O/$m ] && [ ! -f $O/COPYING ] && [ "$now" -ge $(( $(stat -c %Y $O/$m) + GRACE )) ]; then reason=$m; fi
      done
      [ -n "$reason" ] && break
      sleep 30
    done
    echo "$(date -u +%FT%TZ) stopping: $reason" >> /workspace/stopd/timer.log
    until /workspace/stopd/vastcli/bin/vastai stop instance $CONTAINER_ID --api-key $CONTAINER_API_KEY >> /workspace/stopd/timer.log 2>&1; do
      echo "$(date -u +%FT%TZ) stop call failed, retrying in 60 s" >> /workspace/stopd/timer.log; sleep 60
    done
    EOF
    chmod +x /workspace/stopd/timer.sh
    nohup /workspace/stopd/timer.sh <STOP_AT> 1200 > /workspace/stopd/timer.out 2>&1 &
    sleep 2; pgrep -f timer.sh && date -u -d @<STOP_AT> && echo "timer running"

(`show instance`'s output goes to `/dev/null`: only that the key works is printed.) If any line of 2a fails (the id or
key missing, apt-get, pip, the `show instance` check, the timer not running), the lead destroys the instance at once
from the Mac (`echo y | vastai destroy instance <ID>`); nothing is uploaded to a machine without a working stop.

**2b. Upload (from the Mac), only after 2a printed "timer running"**

    cd <SCRATCH>/stopd-code && git archive --format=tar -o <SCRATCH>/stopd-code.tar <COMMIT> hear-lab/src $E $S2 $X $G $BU $S/clips.yaml $RA/src
    ssh -p <port> root@<host> 'tar -x -C /workspace/stopd/repo' < <SCRATCH>/stopd-code.tar
    I=<REPO>/$E/results/stopd-inputs
    rsync -av -e "ssh -p <port>" $I/ids.txt $I/draw2_ids.txt $I/hostcheck_ids.txt $I/scenes.txt $I/export_n.txt <REPO>/$S2/results/inputs/telephone.wav root@<host>:/workspace/stopd/inputs/
    rsync -av -e "ssh -p <port>" $I/poses/ root@<host>:/workspace/stopd/inputs/poses/
    ssh -p <port> root@<host> 'umask 077 && cat > /dev/shm/hft' < ~/.cache/huggingface/token     # InteriorGS is gated; tmpfs only

## 3. Setup (on the machine, in the background, with a done-marker)

Two environments: `step2audio` (Step 2's, for the renders and the clips) and `midasheng` (the bring-up's, for E1, the
references and the reading; scipy and pyyaml added through a constraints file that pins its torch stack, then `pip check`).

    cat > /workspace/stopd/setup.sh <<'EOF'
    #!/bin/bash
    set -eEuo pipefail
    W=/workspace/stopd; R=$W/out/stopd-v1; E=$W/repo/hear-lab/experiments/2026-12-05-audio-into-wnm3d
    S2=$W/repo/hear-lab/experiments/2026-11-26-step2-audio-check; BU=$W/repo/hear-lab/experiments/2026-11-29-midasheng-spatial-bringup
    mkdir -p $R/env && cd $W
    trap 'echo "SETUP FAILED at line $LINENO"; rm -f /dev/shm/hft; python3 $S2/src/make_manifest.py $R || true; touch $W/out/SETUP_FAILED' ERR
    DEBIAN_FRONTEND=noninteractive apt-get install -y git git-lfs wget file binutils ca-certificates libsndfile1 libgl1 libglib2.0-0
    EXPORT_N=$(cat $W/inputs/export_n.txt)
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-py313_25.11.1-1-Linux-x86_64.sh
    echo "e0b10e050e8928e2eb9aad2c522ee3b5d31d30048b8a9997663a8a460d538cef  Miniconda3-py313_25.11.1-1-Linux-x86_64.sh" | sha256sum -c
    bash Miniconda3-py313_25.11.1-1-Linux-x86_64.sh -b -p $W/miniconda3
    source $W/miniconda3/etc/profile.d/conda.sh
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
    lscpu > $R/env/lscpu.txt; free -g > $R/env/free.txt; df -h /workspace > $R/env/df.txt; nproc > $R/env/nproc.txt
    nvidia-smi > $R/env/nvidia-smi.txt
    cat /sys/fs/cgroup/pids.max > $R/env/pids-max.txt 2>/dev/null || echo unknown > $R/env/pids-max.txt
    # --- the audio environment, RLR, HRTF, scenes (as RUN-noise.md 3)
    conda create -n step2audio python=3.11 -y && conda activate step2audio
    pip install -r $S2/src/requirements-step2.txt huggingface_hub && pip check && pip freeze > $R/env/step2audio-pip-freeze.txt
    ( cd $E/src && python stopd_audio.py init-run $R )
    git clone -q https://github.com/facebookresearch/rlr-audio-propagation.git
    git -C rlr-audio-propagation checkout -q 4fd446b4abb5c71fb7a232a083bbddd65f25fc6f
    git -C rlr-audio-propagation rev-parse HEAD > $R/env/rlr-commit.txt
    L=rlr-audio-propagation/RLRAudioPropagationPkg/libs/linux/x64/libRLRAudioPropagation.so
    [[ "$(file $L)" == *"ELF 64-bit LSB shared object, x86-64"* ]]
    sha256sum $L > $R/env/rlr-library.sha256 && grep -q 31e948eef4908d8cbb403b5f445d9d0eab59fc81b05a658538f8795984f9bfb4 $R/env/rlr-library.sha256
    ldd $L > $R/env/rlr-ldd.txt && ! grep -q "not found" $R/env/rlr-ldd.txt
    sha256sum rlr-audio-propagation/RLRAudioPropagationPkg/data/mp3d_material_config.json > $R/env/material-config.sha256
    grep -q 77cc3b16f45843b1138020837d4f78aeaf0abda2427f658291b632d84afbb1f4 $R/env/material-config.sha256
    mkdir -p hrtf && curl -fsSL -o hrtf/mit_kemar_normal_pinna.sofa https://sofacoustics.org/data/database/mit/mit_kemar_normal_pinna.sofa
    sha256sum hrtf/mit_kemar_normal_pinna.sofa inputs/telephone.wav > $R/env/hrtf-telephone.sha256
    grep -q e7035994f5fd754058424c061380ee92b1d5ed58fccef2887a4266916616acdf $R/env/hrtf-telephone.sha256
    grep -q 3522b2ebadc2893d09bcff02755bee6471029579897eec750745a711673fe9bd $R/env/hrtf-telephone.sha256
    if [ "$EXPORT_N" -gt 0 ]; then
      # --- with an export: GN0 and bae (stop C's RUN-stopc.md 3, Step 2 RUN.md 3b), the train_seen parquet, the full
      # files of every scene (the export renders the paths from the splats); the renders read the same scene folder
      conda deactivate
      git clone -q https://github.com/TeleHuman/GN0.git && cd GN0 && git checkout -q c92778118542bf1dd7d437855d06e0d822e8361d
      git submodule update --init GN-Bench-Tools
      test "$(git rev-parse HEAD)" = c92778118542bf1dd7d437855d06e0d822e8361d
      test "$(git -C GN-Bench-Tools rev-parse HEAD)" = 0ce83677532591c582b0c8a2879ab431a1efff18
      printf 'torch==2.4.0+cu124\ntorchvision==0.19.0+cu124\ntorchaudio==2.4.0+cu124\nnumpy==2.2.6\ngsplat==1.5.3+pt24cu124\n' > $W/constraints-bae.txt
      conda create -n bae python=3.10 -y && conda activate bae
      export PIP_CONSTRAINT=$W/constraints-bae.txt
      pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124
      conda install -c "nvidia/label/cuda-12.4.0" -c nvidia -c conda-forge cuda-toolkit=12.4 -y
      pip install -e ./GN-Bench-Tools && pip install -r requirements.txt && pip install -e .
      pip install gsplat --index-url https://docs.gsplat.studio/whl/pt24cu124
      pip install pyyaml huggingface_hub
      unset PIP_CONSTRAINT
      pip check
      python -c "import torch, gsplat; assert torch.__version__ == '2.4.0+cu124', torch.__version__; print(torch.__version__, torch.cuda.get_device_name(0), gsplat.__version__)"
      pip freeze > $R/env/bae-pip-freeze.txt; conda list > $R/env/bae-conda-list.txt
      hf download TeleEmbodied/GN-Matrix InteriorGS/InteriorGS_train_seen.parquet --repo-type dataset \
        --revision 50a68253b5436f0595779cd3f91baf65228a0238 --local-dir data/datasets/GN_Matrix
      sha256sum data/datasets/GN_Matrix/InteriorGS/InteriorGS_train_seen.parquet > $R/env/parquet.sha256
      grep -q dadaedec2255e8734fb87f8198f2eea7325c9a8353d0c06b676abfceed10259c $R/env/parquet.sha256    # train_seen, as Step 2
      SCF="3dgs_compressed.ply labels.json structure.json occupancy.json occupancy.png"
      SCD=$W/GN0/data/scene_datasets/InteriorGS
      git -C $W/GN0/GN-Bench-Tools rev-parse HEAD > $R/env/gn-bench-tools-commit.txt; git -C $W/GN0 rev-parse HEAD > $R/env/gn0-commit.txt
      conda deactivate && cd $W && conda activate step2audio
    else
      SCF="labels.json structure.json occupancy.json occupancy.png"
      SCD=$W/scenes-dl
    fi
    INC=(); for s in $(cat $W/inputs/scenes.txt); do for f in $SCF; do INC+=("$s/$f"); done; done
    HF_TOKEN="$(cat /dev/shm/hft)" hf download spatialverse/InteriorGS --repo-type dataset --revision 334dfeea4e0241033b4e5de97c01bc7c9c080530 \
      --local-dir $SCD --include "${INC[@]}"
    rm -f /dev/shm/hft
    MISS=0; for s in $(cat $W/inputs/scenes.txt); do for f in $SCF; do [ -s $SCD/$s/$f ] || { echo "MISSING $s/$f"; MISS=1; }; done; done
    test $MISS = 0
    ln -sfn $SCD $W/scenes                       # the renders read $W/scenes either way
    ( cd $S2/src && python -m unittest test_step2lib ) > $R/env/unit-tests-step2.txt 2>&1
    ( cd $E/src && python -m unittest test_stopc_lib test_stopc_paths test_stopc_noise ) > $R/env/unit-tests-stopc.txt 2>&1
    conda deactivate
    # --- the encoder environment and the model (the bring-up's RUN.md 3b and 3c)
    git clone -q https://github.com/xiaomi-research/midashenglm-spatial.git
    git -C midashenglm-spatial checkout -q f314b3455e7fd94c60ad078655a39d69bcd05232
    git -C midashenglm-spatial rev-parse HEAD > $R/env/authors-repo-commit.txt
    conda create -n midasheng python=3.13.5 -y && conda activate midasheng
    pip install -r midashenglm-spatial/requirements.txt
    printf 'torch==2.8.0\ntorchaudio==2.8.0\n' > $W/constraints.txt
    pip install -c $W/constraints.txt pyyaml==6.0.3 scipy==1.16.3 && pip check
    python -c "import torch, torchaudio, transformers; print(torch.__version__, torchaudio.__version__, transformers.__version__, torch.cuda.get_device_name(0))" > $R/env/midasheng-versions.txt
    grep -q "^2.8.0" $R/env/midasheng-versions.txt
    pip freeze > $R/env/midasheng-pip-freeze.txt
    python $BU/src/fetch.py model --dest $W/model
    python $BU/src/check_pins.py --model-dir $W/model > $R/env/model-pins.txt 2>&1
    tail -1 $R/env/model-pins.txt | grep -q "pins OK"
    ( cd $E/src && PYTHONDONTWRITEBYTECODE=1 python -m unittest test_stopd ) > $R/env/unit-tests-stopd.txt 2>&1
    if grep -q "skipped" $R/env/unit-tests-stopd.txt; then echo "TEST_STOPD SKIPPED A TEST"; false; fi   # no skip expected (stop A's code is in the archive)
    conda deactivate
    ls ~/.cache/huggingface/token /dev/shm/hft 2>/dev/null && { echo "TOKEN FILE PRESENT"; exit 1; } || true
    touch $W/out/SETUP_DONE
    echo "setup done $(date -u +%FT%TZ)"
    EOF
    cd /workspace/stopd && nohup bash setup.sh > setup.log 2>&1 < /dev/null &

Watch from the Mac: `tail -3 /workspace/stopd/setup.log; ls /workspace/stopd/out`. A failure (`out/SETUP_FAILED`): copy
off as in section 5 and tell the lead. A `429` from Hugging Face also ends setup with `out/SETUP_FAILED` (the timer's
20-minute grace starts): `rm /workspace/stopd/out/SETUP_FAILED` at once, wait 5 minutes, **upload the token again first** (the ERR trap
deleted `/dev/shm/hft`: the last line of 2b), rerun only the download lines (they resume) and then
`rm -f /dev/shm/hft`, then the rest (as RUN-stopc.md 3). Any test failure stops setup, and so does a skipped test in
`test_stopd` (checked in setup).

## 4. The run (on the machine, in the background, with markers)

    cat > /workspace/stopd/run.sh <<'EOF'
    #!/bin/bash
    set -eEuo pipefail
    W=/workspace/stopd; R=$W/out/stopd-v1; COMMIT=$1; NW=$2
    E=$W/repo/hear-lab/experiments/2026-12-05-audio-into-wnm3d; S2=$W/repo/hear-lab/experiments/2026-11-26-step2-audio-check
    RLR=$W/rlr-audio-propagation; HRTF=$W/hrtf/mit_kemar_normal_pinna.sofa; SND=$W/inputs/telephone.wav
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 REPO_COMMIT=$COMMIT
    trap 'echo "RUN FAILED at line $LINENO"; rm -rf $R/export/videos; python3 $S2/src/make_manifest.py $R || true; touch $W/out/RUN_FAILED' ERR
    step() { echo "$(date -u +%FT%TZ) $*" | tee -a $R/steps.log; }
    source $W/miniconda3/etc/profile.d/conda.sh; cd $E/src
    EXPORT_N=$(cat $W/inputs/export_n.txt); POSES=$W/inputs/poses
    RA="--scenes-root $W/scenes --rlr-root $RLR --hrtf $HRTF --sound $SND --workers $NW"
    PA="--poses-dir $W/inputs/poses $RA"
    conda activate step2audio
    step "H host check: Step 2 episode 0710_841546_440 with the run's settings (PLAN amendment item 3)"
    set +e; python stopd_audio.py hostcheck --run $R $PA; rc=$?; set -e
    if [ $rc -eq 4 ]; then
      step "HOST MISMATCH: this host does not reproduce the reference render; not used (host_check.json)"
      touch $W/out/HOST_MISMATCH
      python3 $S2/src/make_manifest.py $R || true
      touch $W/out/RUN_FAILED
      exit 1
    fi
    [ $rc -eq 0 ]          # any other failure of the host check: the ERR trap (manifest, RUN_FAILED)
    if [ "$EXPORT_N" -gt 0 ]; then
      step "X pose export of the first $EXPORT_N ids (GPU, GN0, Step 2's export_poses.py as stop C), then the check against stop C's"
      conda deactivate; conda activate bae; cd $W/GN0
      python $S2/src/export_poses.py --step2-config $S2/config.yaml --order $S2/episode_order.txt --n $EXPORT_N --out $R/export
      rm -rf $R/export/videos                       # GN0's renders of the paths: not read by stop D; regenerable
      conda deactivate; conda activate step2audio; cd $E/src
      set +e; python stopd_audio.py poses-check --run $R --exported $R/export --uploaded $W/inputs/poses; rc=$?; set -e
      if [ $rc -eq 5 ]; then
        step "EXPORT MISMATCH: the export does not reproduce stop C's pose files (poses_check.json); not rendered"
        touch $W/out/EXPORT_MISMATCH
        python3 $S2/src/make_manifest.py $R || true
        touch $W/out/RUN_FAILED
        exit 1
      fi
      [ $rc -eq 0 ]
      POSES=$R/export
    fi
    step "1 render: the first first_n ids (indirect on, plain mesh)"
    python stopd_audio.py render --run $R --draw main --poses-dir $POSES $RA
    step "2 render: the 12 batch episodes, second draw (listener 1 mm higher)"
    python stopd_audio.py render --run $R --draw draw2 --poses-dir $POSES $RA
    step "3 pre-rolled clips, windows, clip check"
    python stopd_audio.py clips --run $R --draw main --sound $SND --workers $NW
    python stopd_audio.py clips --run $R --draw draw2 --sound $SND --workers $NW
    step "4 gain (S3-6, frozen)"
    python stopd_audio.py gain --run $R
    conda deactivate; conda activate midasheng
    step "5 references (CPU, one episode per worker)"
    python stopd_audio.py features --run $R --draw main --what ref --workers $NW
    python stopd_audio.py features --run $R --draw draw2 --what ref --workers $NW
    step "6 E1 T1 (GPU)"
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python stopd_audio.py features --run $R --draw main --what e1 --e1-model-dir $W/model --device cuda
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python stopd_audio.py features --run $R --draw draw2 --what e1 --e1-model-dir $W/model --device cuda
    KEEP=$(python -c "import yaml; print(int(bool(yaml.safe_load(open('$E/config-stopd.yaml'))['keep_for_step3']['two_ear_clips'])))")
    if [ "$KEEP" = 1 ]; then
      step "D pre-rolled two-ear clips kept for Step 3's build (keep_for_step3.two_ear_clips; in the manifest and the copy-off)"
    else
      step "D pre-rolled clips deleted (keep_for_step3.two_ear_clips false; features and records kept)"
      rm -rf $R/windows/main/clips $R/windows/draw2/clips
    fi
    step "7 the reading"
    ulimit -n 65536     # the reading opens every episode's e1 and ref .npz at once (stopd-v1: Errno 24 at the default 1024)
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python stopd_analyze.py report --run $R | tee $R/report-console.log
    step "M environment"
    cp $E/config-stopd.yaml $R/env/config-stopd.yaml.txt
    step "done (the manifest is written next, after this last steps.log line)"
    python3 $S2/src/make_manifest.py $R
    touch $W/out/WORK_DONE
    EOF
    cd /workspace/stopd && nohup bash run.sh <COMMIT> <W> > run.log 2>&1 < /dev/null &

A few minutes into step 6: `nvidia-smi` must show the GPU busy (the rental rule); before leaving it unattended:
`ssh ... 'pgrep -f timer.sh && tail -2 /workspace/stopd/out/stopd-v1/steps.log; uptime'`. A render failure other than
Step 2's ear-clipping error (`render_failures_*.json` "other"), an export that differs from stop C's
(`EXPORT_MISMATCH`), a clip that differs from Step 2's saved clip
(`windows/*/clip_check.json`) or any failed episode stops the run (`RUN_FAILED`): copy off and tell the lead.

## 5. Copy off, check (from the Mac); the lead destroys

    ssh -p <port> root@<host> 'touch /workspace/stopd/out/COPYING'
    rsync -av -e "ssh -p <port>" root@<host>:/workspace/stopd/out/stopd-v1/ <REPO>/$E/results/stopd-v1/        # never --delete
    mkdir -p <REPO>/$E/results/stopd-v1-logs
    rsync -av -e "ssh -p <port>" root@<host>:/workspace/stopd/setup.log root@<host>:/workspace/stopd/run.log root@<host>:/workspace/stopd/timer.log <REPO>/$E/results/stopd-v1-logs/ || true
    cd <REPO>/$E && /opt/homebrew/bin/python3.11 ../2026-11-26-step2-audio-check/src/make_manifest.py results/stopd-v1 --check   # "manifest OK"
    ssh -p <port> root@<host> 'ls ~/.cache/huggingface/token /dev/shm/hft 2>&1'      # both absent
    ssh -p <port> root@<host> 'rm -f /workspace/stopd/out/COPYING'     # the timer may stop the machine now; the lead destroys

(`timer.log` exists only once the timer has stopped something; the `|| true` keeps a missing one from stopping the
copy.) Then on the Mac (free; descriptive): the two draws against the noise test's files, and the reading again on the
copied run:

    cd <REPO>/$E && P=/opt/homebrew/bin/python3.11; C=<SCRATCH>/stopd-code/$E/src
    $P $C/stopd_analyze.py twodraw-check --run results/stopd-v1 --noise-v1 results/noise-v1 --out results/stopd-v1-logs/twodraw-check.json
    $P $C/stopd_analyze.py report --run results/stopd-v1 --summary-name summary-mac.json

The two-draw check prints how many of the 12 two-ear clips of each draw are bit-identical to noise-v1's (`a-w21` and
`b-x1-d2`); with a host that passed the host check, all 12 of each are expected (`speculative` until run). The Mac's
reading may differ from the machine's in the last digits (another torch build trains the probes); the machine's
`summary.json` is the one read.

## 6. What gets committed

The run's allow list (`init-run`'s `.gitignore`): `manifest.sha256`, `env/*.txt`, `env/*.sha256`, `host_check.json`,
`poses_check.json`, `export/export_meta.json`, `gain.json`, `split.json` (the folds), `summary.json`, `render_failures_*.json`, per render `paths/*/{run_config.json,
episode_records.jsonl, timing.json, preflight.json}` and `hostcheck/{run_config.json, episode_records.jsonl, timing.json}`,
`windows/*/{clip_check.json, clips_meta.json}`, `features/*/*/features_meta.json`. Per-step records, windows tables,
audio, features, predictions and poses stay local (InteriorGS-derived). Scan as `RUN-stopc.md` section 6.

## 6b. Write-up: what this run keeps for Step 3's build, and what a rebuild still needs

Kept when the host check passed (it is the first render step; a failing host stops the run before anything is kept),
local in `results/stopd-v1/` (gitignored; their sha256 in the committed `manifest.sha256`): the per-step records of
every rendered episode of the 686 ids (`paths/main/episodes/<id>/{steps.jsonl, episode.json}`, about 40 MB), the windows
table (`windows/main/windows.jsonl`: one row per kept frame with its window end, level before the gain and step
fields), and every window's binned features after the frozen gain (`features/main/{e1,ref}/<id>.npz`: T1 and the two
references, two-ear, ears exchanged and one-channel, 10 bins each, about 3.0 GB). The pre-rolled two-ear clips
(`windows/main/clips/<id>.npy` and `windows/draw2/clips/`, float32 at 44.1 kHz, about 5.1 GB at 686 ids, 7.7 MB per
episode) are kept too (`keep_for_step3.two_ear_clips: true`, planning 2026-12-05): copied off into the main checkout's
gitignored `results/stopd-v1/` (about 8.4 GB in all), every file listed in `manifest.sha256` with its size and sha256
(`make_manifest.py`'s line format), checked with `--check` before destroy. The responses (`brirs.npy`) are
deleted on the machine either way (about 34 GB).

What a Step 3 build would still need, if the settings stay (indirect on, plain mesh, Step 2's telephone, offsets and
crossfade): (1) the S3-6 gain fixed here (`gain.json`), used as it is, not refit on the pool; (2) the 1.5 m goal-to-box filter
(S3-10 (ii)) that keeps 510 of the 686 ids (PLAN, the amendment's "Item 3, goal point against the target's box"),
applied to these ids; the 2 to 4 % of ids that fail
with Step 2's ear-clipping error are absent (`render_failures_main.json`), and the pool has to say what it does with them;
(3) the join of each window to the training sample at the same time t (the converter's kept frames, `frame` and `k` in
the windows table, against the WNM-3D data's frame indices; not checked by stop D); (4) if training wants
audio rather than T1 tokens (another tap, another window, or E1 inside the training loop), the kept two-ear clips are
enough while the settings stay (windows are cut from them by `frame` and `window_end_sample`). A change of settings (S3-9's mesh rule,
another sound, more rays) means a new render and new features; the host check comes first either way.

## 7. Time (from measured numbers; the sums are `speculative`)

Measured: stop C's render of the first 100 ids on its Intel host (`results/stopc-v1/paths/indirect_on/timing.json`): 98
episodes, 1,747 s of episode time in all (17.8 s each), the slowest 139 s (192 episodes in 185 s wall with 21
workers); the noise test's EPYC host took about half stop C's time per episode. Clip synthesis in those renders: 466 s
over the 98 episodes; the pre-roll taken as doubling it. Pose export about 1.06 s per episode (Step 2 LOG; stop C's 200
in about 3.5 minutes). E1 on an A100 (main-v1, `../2026-12-03-encoder-check/LOG.md` 2026-12-05): 0.21 s per 10 s file
in the timed batch, 0.107 s per file over the main pass (5,827 files in 624 s); the reference 0.42 s per file on the CPU.
Kept windows: 3,885 over the first 100 ids and 7,283 over the first 200 (stop C's records, 98 and 192 episodes); past
200 ids extrapolated at stop C's per-episode rate (`speculative`): about 24,300 at 686, so about 73,300 encoder inputs
(three per window, plus 484 for the second draw). The reading: about 2 minutes on the Mac for 7,283 windows (the dry
run, 72 probes of 4,800 updates, cross-fitted, and the bootstraps). Setup: the audio and encoder environments about
0.9 h (stop C 18 minutes; a GPU machine with the MiDashengLM-Spatial download about 36 minutes); with the export, GN0's
bae environment and the 94 scenes' full files (about 3.8 GB) about 0.3 to 0.5 h more (stop C's RUN, section 7).

**At 686 ids, one A100 and 32 cores:** boot, timer and upload 0.1 h; setup 1.2 to 1.4 h; host check 0.05 h; export and
its check 0.2 h; renders 0.1 to 0.2 h; clips 0.05 to 0.1 h; references 0.3 to 0.6 h; E1 2.2 to 4.3 h (73,300 inputs at
0.107 to 0.21 s); the reading 0.1 to 0.15 h; copy-off (about 8.4 GB: the pre-rolled two-ear clips about 5.1 GB, features about 3.0 GB, records and the kept
Step 2 clips about 0.3 GB) and the check 0.5 to 1.2 h at 2 to 5 MB/s, the Mac's download speed not measured. **About 4.8 to 8.3 h from
create; stop at 11.5 h** (1.4 times the upper estimate; the larger copy-off still fits). At A100 prices of about 0.9 to 1.35 USD/h (PLAN section 8 and
main-v1; 200 GB of disk adds little per hour, the quote states it), about 4.3 to 11.2 USD expected and at most about 16 USD
at the stop. With 16 cores instead of 32: about 0.4 h more.

**At 100 ids** (section 6's size, no export): about 1.8 to 2.2 h from create (E1 about 0.35 to 0.7 h for 12,100 inputs),
stop at 3.25 h, about 1.6 to 3.0 USD expected and at most about 4.4 USD at the stop, on 16 cores and 100 GB of disk.

The timer stops the machine 20 minutes after the work ends, so the stop is a ceiling, not the expected bill; quoted from
offers at rental time.


## Known from stopd-v1 (2026-12-06; LOG 2026-12-06 stopd-v1; PLAN amendment "2026-12-06: stop D run departures")

Fixed in the text above after the run: step 7 raises the open-file limit (`ulimit -n 65536`) before the reading. At the
default 1024 the reading stopped with OSError Errno 24 in `load_draw`, before it wrote anything, because it holds every
episode's e1 and ref `.npz` open at once (1,296 files at 648 episodes). The poses check compares field by field (branch
hear-lab-stopd-posescheck, aa9ff80). Not fixed here: the failure rule is still `episodes.allowed_failure_text` alone, so a rerun of
the same 686 ids stops again on 0273_840788_1768 (a scene-geometry ValueError in `geometry.assign_holes_to_walls`).
stopd-v1 got past it with a narrow, run-only check (`deviation/check_failures.py`, local). Setup can come up one scene file short (stopd-v1: one `.ply` of the 470,
re-fetched by hand). The Mac's `report --summary-name summary-mac.json` writes three files into `results/stopd-v1/`
that are not in the manifest; move them to `results/stopd-v1-logs/` before `--check`. On the Mac, also raise the limit
first (`ulimit -n 8192`).
