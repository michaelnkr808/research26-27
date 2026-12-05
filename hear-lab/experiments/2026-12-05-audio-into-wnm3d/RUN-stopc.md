# Stop C: how to run it (render diagnostic, Step 3)

What this does, in one breath: on one small rented GPU machine, it renders Step 2's telephone along the reference
paths of the first episodes of Step 2's order three ways (indirect sound on as Step 2, indirect sound off, and on with
S3-9's mesh rule), keeps the first 150 episodes that have an occluded step, and reads the stop rule of the PLAN
amendment of 2026-12-05 (share of occluded steps with a correct side cue, 95 % bootstrap over episodes, against 0.50);
beside it, 100 still R1 scenes of the encoder check rendered with indirect sound on and off and measured with
`cue_table.py`; and, last, the planning lead's addition: the enclosed-source and line-of-sight-at-start counts for stop
B's 510 pool and 300 development episodes. Design: `PLAN.md` section 6 "Stop C" and the amendments; values:
`config-stopc.yaml`; code: `CODE.md`, "Stop C". S3-9 stays undecided: the mesh-rule render is one of the compared renders.

**The rental.** The owner's yes, relayed by the experiment lead: an RTX 3090 class host, about 0.8 h, stop at 1.5 h.
Renting, the offer, `vastai show user` (must be the HEAR Lab account) and destroying are the experiment lead's. It runs
only after this code is merged. Nothing here rents anything.

Placeholders: `<REPO>` the research26-27 MAIN checkout on the Mac (never a worktree: `git worktree remove` deletes ignored
files); `<COMMIT>` the merged commit that is run (record it in `LOG.md`); `<ID>` the instance id; `<host>` `<port>` its SSH
address; `<W>` the render workers = the offer's effective cores minus 1 (Step 2 ran 12 on 16); `<STOP_AT>` the stop time
as Unix seconds = the instance's creation time + 1.5 h (`config-stopc.yaml` `rental.stop_after_create_h`). On the Mac:
`E=hear-lab/experiments/2026-12-05-audio-into-wnm3d`, `S2=hear-lab/experiments/2026-11-26-step2-audio-check`,
`X=hear-lab/experiments/2026-12-03-encoder-check`, `G=hear-lab/experiments/2026-11-29-scene-generator`,
`S=hear-lab/experiments/2026-12-01-scored-run-10s`, `RA=hear-lab/experiments/2026-11-20-route-a-checks`. Code blocks are
indented 4 spaces as Markdown: drop that indent when copying them (the heredocs in 2a, 3 and 4 end at an `EOF` line that
must start the line).

**Lessons carried from main-v1 and earlier rentals** (PLAN section 6, "Rental rules"): the code goes up by `git archive`;
the bae stack is pinned with a constraints file and `pip check` (no torch stack is installed in any other environment); every
render worker runs with one BLAS/OMP thread (the scripts refuse otherwise; main-v1 hit the container's pid limit); the
first thing started on the machine is the stop timer, and the run's last step lets it stop the machine; setup and run go
in the background with `nohup` and done-markers (listen-v1's host dropped SSH sessions); the Mac's link and the timer are
checked before any unattended wait; copy-off is checked against a manifest with `--check`; then destroy, at once.

## 0. On the Mac, before renting (free)

**0a. Results folder in the main checkout and its allow list** (the run folder carries its own `.gitignore`, so it is safe
whatever branch the main checkout has):

    cd <REPO> && git cat-file -t <COMMIT>                                  # commit
    git worktree add --detach /tmp/stopc-code <COMMIT>                     # a read-only copy of the code at <COMMIT>
    /opt/homebrew/bin/python3.11 /tmp/stopc-code/$E/src/stopc_paths.py init-run <REPO>/$E/results/stopc-v1
    git -C <REPO> check-ignore -q $E/results/stopc-v1/paths/indirect_on/clips/x.wav && echo "audio ignored OK"
    git -C <REPO> check-ignore -q $E/results/stopc-v1/summary.json || echo "summary committable OK"

(`/tmp/stopc-code` holds tracked files only, so removing it later loses nothing: `git worktree remove /tmp/stopc-code`.)

**0b. Unit tests and the dry pass** (no RLR). From `/tmp/stopc-code/$E/src`, with `P=/opt/homebrew/bin/python3.11`:

    $P -m unittest test_stopc_lib test_stopc_paths test_stopc_start test_stopc_analyze 2>&1 | tail -3     # OK
    I=<REPO>/$E/results/stopc-inputs && $P stopc_paths.py init-run $I     # its .gitignore keeps these lists local
    $P stopc_paths.py ids --first 200 --out $I/ids_cap.txt                        # 200 ids
    $P stopc_paths.py ids --first 200 --scenes --out $I/scenes_cap.txt            # 83 scenes (dry pass 2026-12-05)
    $P stopc_r1.py pick --out $I/r1_uids.txt                                      # 100 uids, R1-10-test_a-0000 to -0099
    $P stopc_start.py lists --check3-dir <REPO>/$RA/results/2026-11-20-check3-rerun/check3_full \
      --dev-ids <REPO>/$E/results/stopb-v1/dev_set_ids.txt --out $I/start_lists.jsonl --scenes-out $I/start_scenes
    # pool n 510 (282 visible), 79 scenes; dev n 300, 241 scenes: stop B's counts, or the command refuses

`stopc-inputs/` holds episode and scene lists from InteriorGS-derived tables: local only (its own `.gitignore` from
`init-run` lists none of them; check with `git -C <REPO> status --short $E/results`: only `stopc-inputs/.gitignore` and
`stopc-v1/.gitignore` may show).

What the dry pass showed on 2026-12-05 (`verified`, run in this worker's scratchpad on Step 2's local batch1-v1 records
read as the indirect_on render): `stopc_paths.py select --cap 12` keeps 11 of the 12 batch episodes; `stopc_analyze.py`
on them gives 360 correct of 1,007 occluded steps (Step 2's reference, amendment "Unit"), 164 of 620 with the source
enclosed, 223 of 229 counted line-of-sight steps, and the batch re-render check 12 of 12 equal (the same files on both sides, so equal by construction: a plumbing test, not a
reproducibility check; on the machine it compares a new render with Step 2's committed tallies). The R1
reading code on main-v1's local `r1_cues.csv` reproduces the encoder check README item 7 (1,690 lateral files, 1,510 with
the azimuth's sign, median |ILD| 2.30 dB, 1,074 high-band time differences at 0); on the 100 picked files: 87 lateral,
median |ILD| 1.81 dB.

**0c. The SSH key** (the team account has none on file; after the lead creates the instance):

    vastai attach ssh <ID> "$(cat ~/.ssh/id_ed25519.pub)"

## 1. Machine

One Linux x86-64 on-demand instance, one RTX 3090 class GPU (Step 2's card; GN0's renderer on CUDA 12.4), image
`nvidia/cuda:12.4.1-devel-ubuntu22.04` (Step 2's), at least 16 effective CPU cores, at least 32 GB RAM, 60 GB disk,
host reliability at least 0.98 (Step 2's machine: 0.2033 USD/h with disk). Disk use (`speculative` sums): two conda
environments, 83 full InteriorGS scenes (about 3.4 GB at route A check 3's 38 GB for 939 scenes), small files of 246 more
scenes, outputs about 2 GB before the videos and impulse responses are deleted.

## 2. The stop timer first, then the upload

    ssh -p <port> root@<host> 'mkdir -p /workspace/stopc/repo /workspace/stopc/inputs/clips /workspace/stopc/inputs/scenes /workspace/stopc/inputs/place-v1 /workspace/stopc/out'

**2a. The stop timer, the first thing on the machine** (before any upload and before the token) (Vast.ai docs, docker-environment guide, read 2026-12-05: "You can also stop
or destroy the instance from within: `vastai stop instance $CONTAINER_ID`", with the per-instance key in
`CONTAINER_API_KEY` and `--api-key` "if the API key isn't automatically configured"; the CLI is not always installed; a
stopped instance still bills its disk, manage-instances guide). No key of ours goes onto the machine. On the machine:

    cd /workspace/stopc
    [ -n "${CONTAINER_ID:-}" ] || export $(tr '\0' '\n' < /proc/1/environ | grep -E '^CONTAINER_(ID|API_KEY)=' | xargs)   # to verify: SSH shells may not carry them
    [ -n "${CONTAINER_ID:-}" ] && [ -n "${CONTAINER_API_KEY:-}" ] && echo "instance id and key present" || echo "MISSING: stop and tell the lead"
    apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y python3-venv curl
    python3 -m venv /workspace/stopc/vastcli && /workspace/stopc/vastcli/bin/pip install -q vastai==1.11.0
    /workspace/stopc/vastcli/bin/vastai --version                                              # 1.11.0 (the Mac's version)
    /workspace/stopc/vastcli/bin/vastai show instance $CONTAINER_ID --api-key $CONTAINER_API_KEY    # read-only: the key and id work (a stop itself can only be tested by stopping)
    cat > /workspace/stopc/timer.sh <<'EOF'
    #!/bin/bash
    # Stops this instance at STOP_AT, or GRACE seconds after the work ends (WORK_DONE, RUN_FAILED or SETUP_FAILED),
    # unless the Mac holds COPYING (never past STOP_AT). It runs apart from setup.sh and run.sh, so their failures cannot
    # end it. Log: /workspace/stopc/timer.log.
    STOP_AT=$1; GRACE=$2; O=/workspace/stopc/out
    while :; do
      now=$(date +%s); reason=""
      [ "$now" -ge "$STOP_AT" ] && reason=stop_time
      for m in WORK_DONE RUN_FAILED SETUP_FAILED; do
        if [ -z "$reason" ] && [ -f $O/$m ] && [ ! -f $O/COPYING ] && [ "$now" -ge $(( $(stat -c %Y $O/$m) + GRACE )) ]; then reason=$m; fi
      done
      [ -n "$reason" ] && break
      sleep 30
    done
    echo "$(date -u +%FT%TZ) stopping: $reason" >> /workspace/stopc/timer.log
    until /workspace/stopc/vastcli/bin/vastai stop instance $CONTAINER_ID --api-key $CONTAINER_API_KEY >> /workspace/stopc/timer.log 2>&1; do
      echo "$(date -u +%FT%TZ) stop call failed, retrying in 60 s" >> /workspace/stopc/timer.log; sleep 60
    done
    EOF
    chmod +x /workspace/stopc/timer.sh
    nohup /workspace/stopc/timer.sh <STOP_AT> 1200 > /workspace/stopc/timer.out 2>&1 &
    sleep 2; pgrep -f timer.sh && date -u -d @<STOP_AT> && echo "timer running"

If any line of 2a fails (the id or key missing, apt-get, pip, the `show instance` check, the timer not running), the
lead destroys the instance at once from the Mac (`echo y | vastai destroy instance <ID>`) and tells the experiment
agent; nothing is uploaded to a machine without a working stop.

The grace of 1,200 s is `config-stopc.yaml` `rental.end_grace_min` (20 minutes; PLAN amendment "2026-12-05: stop C
build choices", (c)): after the work ends, or setup or the run fails, the machine waits 20 minutes before it stops itself,
so the Mac can copy off first (restarting a stopped instance needs its GPU free, Vast docs "Stopped instances have no
GPU reservation"). The hard stop is unchanged: STOP_AT is 1.5 h after create (`rental.stop_after_create_h`), grace or
not, COPYING or not.

**2b. Upload (from the Mac), only after 2a printed "timer running"**

    cd <REPO> && git archive --format=tar <COMMIT> hear-lab/src $E $S2 $X $G $S/clips.yaml $RA/src \
      | ssh -p <port> root@<host> 'tar -x -C /workspace/stopc/repo'
    I=$E/results/stopc-inputs
    rsync -av -e "ssh -p <port>" $S2/results/inputs/telephone.wav $I/ids_cap.txt $I/scenes_cap.txt $I/start_lists.jsonl \
      $I/start_scenes-InteriorGS_train_seen.txt $I/start_scenes-InteriorGS_test_unseen.txt \
      $X/results/main-v1/cues/r1_cues.csv root@<host>:/workspace/stopc/inputs/
    rsync -av -e "ssh -p <port>" $S/results/inputs/clips/ root@<host>:/workspace/stopc/inputs/clips/
    rsync -av -e "ssh -p <port>" $S/results/inputs/scenes/ root@<host>:/workspace/stopc/inputs/scenes/
    rsync -av -e "ssh -p <port>" $X/results/place-v1/scenes.jsonl $X/results/place-v1/placements.jsonl root@<host>:/workspace/stopc/inputs/place-v1/
    ssh -p <port> root@<host> 'umask 077 && cat > /dev/shm/hft' < ~/.cache/huggingface/token     # InteriorGS is gated; tmpfs only

Upload about 60 MB (clips 27 MB, scenes 24 MB, place-v1 6 MB, the rest small): about 2 minutes at the Mac's 0.5 MB/s
(the encoder check's RUN.md 2c).

## 3. Setup (on the machine, in the background, with a done-marker)

    cat > /workspace/stopc/setup.sh <<'EOF'
    #!/bin/bash
    set -euo pipefail
    W=/workspace/stopc; R=$W/out/stopc-v1; E=$W/repo/hear-lab/experiments/2026-12-05-audio-into-wnm3d
    S2=$W/repo/hear-lab/experiments/2026-11-26-step2-audio-check
    # on any failure: drop the token, write the manifest of what exists (so step 5's copy-off and --check work), then
    # the marker the timer watches (it stops the machine end_grace_min later; the hard stop stays STOP_AT)
    trap 'echo "SETUP FAILED at line $LINENO"; rm -f /dev/shm/hft; python3 $S2/src/make_manifest.py $R || true; touch $W/out/SETUP_FAILED' ERR
    mkdir -p $R/env && cd $W
    # system, pinned Miniconda (the scored run's 3a)
    DEBIAN_FRONTEND=noninteractive apt-get install -y git git-lfs wget file binutils libgl1 libglib2.0-0
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-py313_25.11.1-1-Linux-x86_64.sh
    echo "e0b10e050e8928e2eb9aad2c522ee3b5d31d30048b8a9997663a8a460d538cef  Miniconda3-py313_25.11.1-1-Linux-x86_64.sh" | sha256sum -c
    bash Miniconda3-py313_25.11.1-1-Linux-x86_64.sh -b -p $W/miniconda3
    source $W/miniconda3/etc/profile.d/conda.sh
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main   # syntax checked 2026-12-05 against Anaconda's
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r      # docs (getting-started/tos-plugin), the two default channels
    nvidia-smi > $R/env/nvidia-smi.txt; free -g > $R/env/free.txt; df -h /workspace > $R/env/df.txt; nproc > $R/env/nproc.txt
    cat /sys/fs/cgroup/pids.max > $R/env/pids-max.txt 2>/dev/null || cat /sys/fs/cgroup/pids/pids.max > $R/env/pids-max.txt 2>/dev/null || echo unknown > $R/env/pids-max.txt   # main-v1's pid limit lesson
    # GN0 and bae (Step 2 RUN.md 3b), the torch stack pinned to Step 2's committed bae-pip-freeze.txt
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
    conda deactivate && cd $W
    # audio environment, RLR, HRTF (Step 2 RUN.md 3c)
    conda create -n step2audio python=3.11 -y && conda activate step2audio
    pip install -r $S2/src/requirements-step2.txt && pip check && pip freeze > $R/env/step2audio-pip-freeze.txt
    ( cd $E/src && python stopc_paths.py init-run $R )   # the run's .gitignore here too, so the manifest lists it (stopc-v1 fix)
    git clone -q https://github.com/facebookresearch/rlr-audio-propagation.git
    git -C rlr-audio-propagation checkout -q 4fd446b4abb5c71fb7a232a083bbddd65f25fc6f
    git -C rlr-audio-propagation rev-parse HEAD > $R/env/rlr-commit.txt
    L=rlr-audio-propagation/RLRAudioPropagationPkg/libs/linux/x64/libRLRAudioPropagation.so
    # checks as explicit comparisons on files, never a pipe into grep -q under pipefail (bring-up v1's SIGPIPE lesson)
    [[ "$(file $L)" == *"ELF 64-bit LSB shared object, x86-64"* ]]
    sha256sum $L > $R/env/rlr-library.sha256 && grep -q 31e948eef4908d8cbb403b5f445d9d0eab59fc81b05a658538f8795984f9bfb4 $R/env/rlr-library.sha256
    ldd $L > $R/env/rlr-ldd.txt && ! grep -q "not found" $R/env/rlr-ldd.txt
    sha256sum rlr-audio-propagation/RLRAudioPropagationPkg/data/mp3d_material_config.json > $R/env/material-config.sha256
    grep -q 77cc3b16f45843b1138020837d4f78aeaf0abda2427f658291b632d84afbb1f4 $R/env/material-config.sha256
    mkdir -p hrtf && curl -fsSL -o hrtf/mit_kemar_normal_pinna.sofa https://sofacoustics.org/data/database/mit/mit_kemar_normal_pinna.sofa
    sha256sum hrtf/mit_kemar_normal_pinna.sofa inputs/telephone.wav > $R/env/hrtf-telephone.sha256
    grep -q e7035994f5fd754058424c061380ee92b1d5ed58fccef2887a4266916616acdf $R/env/hrtf-telephone.sha256
    grep -q 3522b2ebadc2893d09bcff02755bee6471029579897eec750745a711673fe9bd $R/env/hrtf-telephone.sha256
    sha256sum inputs/clips/* > $R/env/clips.sha256
    conda deactivate
    # data (Step 2 RUN.md 3d): two parquets; full files of the 83 path scenes; small files of the start-check scenes
    conda activate bae && cd $W/GN0
    for f in InteriorGS/InteriorGS_train_seen.parquet InteriorGS/InteriorGS_test_unseen.parquet; do
      hf download TeleEmbodied/GN-Matrix $f --repo-type dataset --revision 50a68253b5436f0595779cd3f91baf65228a0238 --local-dir data/datasets/GN_Matrix
    done
    sha256sum data/datasets/GN_Matrix/InteriorGS/*.parquet > $R/env/parquet.sha256
    grep -q dadaedec2255e8734fb87f8198f2eea7325c9a8353d0c06b676abfceed10259c $R/env/parquet.sha256    # train_seen, as Step 2
    # test_unseen: no sha256 of ours exists (never downloaded before); its sha256 is recorded in parquet.sha256 here, and
    # the download is pinned by the dataset revision above
    INC=(); for s in $(cat $W/inputs/scenes_cap.txt); do for f in 3dgs_compressed.ply labels.json structure.json occupancy.json occupancy.png; do INC+=("$s/$f"); done; done
    HF_TOKEN="$(cat /dev/shm/hft)" hf download spatialverse/InteriorGS --repo-type dataset --revision 334dfeea4e0241033b4e5de97c01bc7c9c080530 \
      --local-dir data/scene_datasets/InteriorGS --include "${INC[@]}"
    INC=(); for s in $(cat $W/inputs/start_scenes-InteriorGS_train_seen.txt $W/inputs/start_scenes-InteriorGS_test_unseen.txt | sort -u); do
      for f in labels.json structure.json occupancy.json occupancy.png; do INC+=("$s/$f"); done; done
    HF_TOKEN="$(cat /dev/shm/hft)" hf download spatialverse/InteriorGS --repo-type dataset --revision 334dfeea4e0241033b4e5de97c01bc7c9c080530 \
      --local-dir data/scene_datasets/InteriorGS --include "${INC[@]}"
    rm -f /dev/shm/hft
    MISS=0; for s in $(cat $W/inputs/scenes_cap.txt); do for f in 3dgs_compressed.ply labels.json structure.json occupancy.json occupancy.png; do
      [ -s data/scene_datasets/InteriorGS/$s/$f ] || { echo "MISSING $s/$f"; MISS=1; }; done; done
    for s in $(cat $W/inputs/start_scenes-*.txt); do for f in labels.json structure.json occupancy.json occupancy.png; do
      [ -s data/scene_datasets/InteriorGS/$s/$f ] || { echo "MISSING $s/$f"; MISS=1; }; done; done
    test $MISS = 0
    git -C GN-Bench-Tools rev-parse HEAD > $R/env/gn-bench-tools-commit.txt; git rev-parse HEAD > $R/env/gn0-commit.txt
    conda deactivate
    # unit tests (all must pass)
    conda activate step2audio
    ( cd $S2/src && python -m unittest test_step2lib test_render_smoke ) > $R/env/unit-tests-step2.txt 2>&1
    ( cd $W/repo/hear-lab/experiments/2026-12-03-encoder-check/src && python -m unittest test_still_scenes test_cue_table ) > $R/env/unit-tests-encoder-check.txt 2>&1
    ( cd $E/src && python -m unittest test_stopc_lib test_stopc_paths test_stopc_start test_stopc_analyze ) > $R/env/unit-tests-stopc.txt 2>&1
    ls ~/.cache/huggingface/token /dev/shm/hft 2>/dev/null && { echo "TOKEN FILE PRESENT"; exit 1; } || true
    touch $W/out/SETUP_DONE
    echo "setup done $(date -u +%FT%TZ)"
    EOF
    cd /workspace/stopc && nohup bash setup.sh > setup.log 2>&1 &

`test_cue_table` imports nothing beyond numpy and scipy (it ran on the Mac); if it needs a package the render environment
lacks, it stops the setup: tell the lead (do not install around it). Watch: `tail -3 /workspace/stopc/setup.log` and
`ls /workspace/stopc/out/SETUP_*` from the Mac every few minutes. A `429` from Hugging Face also ends setup with
`out/SETUP_FAILED`, which starts the timer's 20-minute grace: `rm /workspace/stopc/out/SETUP_FAILED` at once, wait 5
minutes and rerun only the download lines (they resume), then the rest (the hard stop still holds). Any other failure:
copy off as in step 5 (the trap has already written the manifest of what exists) and tell the lead; the timer stops the
machine 20 minutes after the failure unless the Mac holds COPYING, and at STOP_AT in any case.

## 4. The run (on the machine, in the background, with markers)

    cat > /workspace/stopc/run.sh <<'EOF'
    #!/bin/bash
    set -euo pipefail
    W=/workspace/stopc; R=$W/out/stopc-v1; WK=$1; STOP_AT=$2; COMMIT=$3
    E=$W/repo/hear-lab/experiments/2026-12-05-audio-into-wnm3d; S2=$W/repo/hear-lab/experiments/2026-11-26-step2-audio-check
    X=$W/repo/hear-lab/experiments/2026-12-03-encoder-check
    G0=$W/GN0; SC=$G0/data/scene_datasets/InteriorGS; RLR=$W/rlr-audio-propagation; HRTF=$W/hrtf/mit_kemar_normal_pinna.sofa
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 REPO_COMMIT=$COMMIT
    # on any failure: the manifest of what exists first (so step 5's copy-off and --check work), then the marker the
    # timer watches (it stops the machine end_grace_min later; the hard stop stays STOP_AT)
    trap 'echo "RUN FAILED at line $LINENO"; rm -rf $R/export/videos; python3 $S2/src/make_manifest.py $R || true; touch $W/out/RUN_FAILED' ERR
    step() { echo "$(date -u +%FT%TZ) $*" | tee -a $R/steps.log; }
    source $W/miniconda3/etc/profile.d/conda.sh
    step "1 pose export, first 200 ids (GPU)"
    conda activate bae && cd $G0
    python $S2/src/export_poses.py --step2-config $S2/config.yaml --order $S2/episode_order.txt --n 200 --out $R/export    # no --alignment-n: PLAN amendment "stop C build choices" (d)
    conda deactivate && conda activate step2audio && cd $E/src
    python stopc_paths.py ids --first 200 --out $R/ids_cap.txt
    cmp $R/ids_cap.txt $W/inputs/ids_cap.txt
    A="--poses-dir $R/export --scenes-root $SC --rlr-root $RLR --hrtf $HRTF --sound $W/inputs/telephone.wav --workers $WK"
    step "2 indirect_on render of the first 200 ids"
    python stopc_paths.py render --variant indirect_on --ids-file $R/ids_cap.txt $A --out $R/paths/indirect_on
    step "3 selection"
    python stopc_paths.py select --render-dir $R/paths/indirect_on --out $R/selection.json --ids-out $R/selected_ids.txt
    step "4 indirect_off and mesh_rule renders of the selected episodes"
    python stopc_paths.py render --variant indirect_off --ids-file $R/selected_ids.txt $A --out $R/paths/indirect_off
    python stopc_paths.py render --variant mesh_rule --ids-file $R/selected_ids.txt $A --out $R/paths/mesh_rule
    step "5 R1 still scenes, indirect on and off, and the cue tables"
    for v in indirect_on indirect_off; do
      python stopc_r1.py render --variant $v --run $R/r1/$v --place-dir $W/inputs/place-v1 --scenes-root $W/inputs/scenes \
        --clips-root $W/inputs/clips --rlr-root $RLR --hrtf $HRTF --workers $WK
      ( cd $X/src && python cue_table.py --run $R/r1/$v --limit 100 )
    done
    step "6 the reading"
    python stopc_analyze.py --run $R --main-v1-cues $W/inputs/r1_cues.csv | tee $R/analyze-console.log
    step "7 start check (planning lead's addition), if time allows"
    if [ $(( STOP_AT - $(date +%s) )) -ge $(( 25 * 60 )) ]; then
      python $W/repo/hear-lab/experiments/2026-12-05-audio-into-wnm3d/src/stopc_start.py compute --lists $W/inputs/start_lists.jsonl \
        --train-parquet $G0/data/datasets/GN_Matrix/InteriorGS/InteriorGS_train_seen.parquet \
        --test-parquet $G0/data/datasets/GN_Matrix/InteriorGS/InteriorGS_test_unseen.parquet \
        --sim-src $G0/GN-Bench-Tools/GN_Bench/sims/GN_Bench_simulator/GN_Bench_simulator.py \
        --scenes-root $SC --rlr-root $RLR --hrtf $HRTF --out $R/start --workers $WK \
        --poses-dir $R/export --render-dir $R/paths/indirect_on \
        || step "7 FAILED, exit $? (optional; listed in start/start_counts.json if it got that far; the run goes on)"
    else
      step "7 SKIPPED: less than 25 minutes before the stop (config start_check.skip_if_minutes_to_stop_below)"
    fi
    step "8 environment, deletions, manifest"
    rm -rf $R/export/videos                          # GN0's renders of the paths: not read by stop C; regenerable
    cp $E/config-stopc.yaml $R/env/config-stopc.yaml.txt
    git -C $W/rlr-audio-propagation rev-parse HEAD > $R/env/rlr-commit.txt
    step "done (the manifest is written next, after this last steps.log line)"
    python $S2/src/make_manifest.py $R
    touch $W/out/WORK_DONE
    EOF
    cd /workspace/stopc && nohup bash run.sh <W> <STOP_AT> <COMMIT> > run.log 2>&1 &

Before leaving it unattended (PLAN, "A check before any long unattended wait"): from the Mac, `ssh -p <port> root@<host>
'pgrep -f timer.sh && tail -2 /workspace/stopc/out/stopc-v1/steps.log'` answers, and a few minutes into step 2
`ssh ... uptime` shows a load near <W> (the CPUs are busy; in step 1 `nvidia-smi` shows the GPU busy). Exit codes as
Step 2: a render that exits 2 refused (a hash, a thread cap, the indirect flag), 3 its preflight failed, 1 an episode
failed (listed in its `timing.json`). After any failure (`RUN_FAILED`; the trap has
written the manifest of what exists first): copy off as in step 5 and tell the lead. A failure of step 7 (the optional
start check) does not end the run: it is logged in `steps.log` and step 8 still writes the manifest. A
selection that stopped on a failed episode is rerun with `--skip-failed` only after the lead says so.

## 5. Copy off, check, destroy (from the Mac)

    ssh -p <port> root@<host> 'touch /workspace/stopc/out/COPYING'          # holds the grace stop while copying
    mkdir -p <REPO>/$E/results/stopc-v1
    rsync -av -e "ssh -p <port>" root@<host>:/workspace/stopc/out/stopc-v1/ <REPO>/$E/results/stopc-v1/
    rsync -av -e "ssh -p <port>" root@<host>:/workspace/stopc/setup.log root@<host>:/workspace/stopc/run.log root@<host>:/workspace/stopc/timer.log <REPO>/$E/results/stopc-v1-logs/
    cd <REPO>/$E && /opt/homebrew/bin/python3.11 ../2026-11-26-step2-audio-check/src/make_manifest.py results/stopc-v1 --check    # "manifest OK"
    ssh -p <port> root@<host> 'ls ~/.cache/huggingface/token /dev/shm/hft 2>&1'      # both absent
    vastai show user                                                                 # credit before
    echo y | vastai destroy instance <ID>
    vastai show instances                                                            # the instance is gone
    vastai show user                                                                 # credit after

Never add `--delete` to the copy-off rsync: the Mac's `.gitignore` from `init-run` must stay (stopc-v1 lost it that
way and `init-run` restored it). The logs folder `stopc-v1-logs/` is outside the run's allow list and the experiment's `results/.gitignore` ignores it
(local only). If the machine already stopped itself (`timer.log` or `vastai show instances` says stopped), start it
again with `vastai start instance <ID>` for the copy-off, then destroy; if it cannot start (its GPU taken), tell the lead.
Then the ledger row in `../../compute/vastai-rentals.csv` from `vastai`'s own numbers and the `LOG.md` entry (GPU, price,
hours, total, the estimate beside it): the experiment lead's.

## 6. What gets committed

Only the run's allow list (`results/stopc-v1/.gitignore`, written by `init-run`): `.gitignore`, `manifest.sha256`,
`env/*.txt`, `env/*.sha256`, `selection.json`, `summary.json`, `export/export_meta.json`, `paths/*/{run_config.json,
episode_records.jsonl, timing.json, preflight.json}`, `r1/*/{render.jsonl, render_runs.jsonl, preflight.json,
run_config.json}`, `start/start_counts.json`. Scan first (Step 2 RUN.md step 7):

    /usr/bin/grep -rnE "hf_[A-Za-z0-9]{20,}|/Users/|/home/[a-z]|@[A-Za-z0-9.-]+\.[a-z]{2,}|BEGIN [A-Z ]*PRIVATE KEY" $(git ls-files --others --exclude-standard results/stopc-v1) || echo "scan clean"

Everything else (poses, per-step records, clips, R1 audio, cue tables, the per-episode table, start records) is
InteriorGS-derived or per file and stays local; to regenerate: steps 2 to 4 at the same `<COMMIT>` into `stopc-v2`.

## 7. Time, from measured numbers (sources in brackets; the sums are `speculative`)

- Create to SSH, key attach, upload: about 5 minutes (upload about 2 minutes at 0.5 MB/s, the encoder check's RUN.md 2c;
  instance start not measured).
- Timer setup: about 2 minutes (one apt install and one pip install; not timed before).
- Setup (environments, RLR, HRTF): about 10 minutes (Step 2's setup, Step 2 LOG 2026-11-29, "setup dominates a rental
  (about 10 min here)"); the encoder check's still-scene code needs no extra environment (same pins,
  `requirements-scenegen.txt` against `requirements-step2.txt`).
- Downloads: two parquets (test_unseen's size is not in our records); 83 full scenes, about 3.4 GB (38 GB for 939 scenes,
  route A LOG 2026-11-21) in about 4 minutes if the rate is route A's (939 scenes in about 40 minutes, rate limits
  included); about 984 small files of 246 more scenes (5 pool scenes outside the 83, 241 development scenes): about
  1 minute at the scored run's rate (196 files in 11 s, its LOG 2026-12-02), up to about 10 minutes if Hugging Face rate
  limits as in route A. About 5 to 15 minutes.
- Unit tests: about 1 minute.
- Step 1, pose export of 200 episodes: about 3.5 minutes (about 1.06 s per episode, Step 2 LOG).
- Steps 2 and 4, the three path renders: 200 + 150 + 150 episodes at about 10.1 s per episode on one worker (Step 2 LOG),
  over 15 workers: about 6 minutes (indirect off is likely faster, not measured).
- Step 5, R1: 200 renders at about 2.6 s per scene per worker (listen-v1: 24 scenes in 7.9 s on 8 workers, the encoder
  check's RUN.md 2b) over 15 workers: under 1 minute; `cue_table.py`: about 13 s per 100 files (8 files in about 1 s on
  the Mac, RUN.md 2h).
- Step 6: seconds (the bootstrap, 10,000 resamples of 150 episodes, ran in well under a second in the unit tests).
- Step 7, the addition: about 810 episodes at about 0.6 s each (scene load 0.51 s and one simulate 0.063 s, Step 2 LOG),
  a second ray test for enclosed episodes, over 15 workers: about 1 minute; its downloads are counted above (about 1 to
  10 minutes).
- Step 8 and copy-off: the copy is about 1 GB (R1 audio about 0.7 GB, 200 files of 3.5 MB; clips of 12 episodes; records);
  minutes, the Mac's download speed not measured.
- **Total: about 45 to 60 minutes, about 0.8 to 1.0 h, inside the 1.5 h stop.** The addition adds about 2 to 11 minutes
  (its downloads and its minute of compute), so the quote's "about 0.8 h" becomes about 0.9 h at most likely; it fits
  inside the stop, and the run skips it on its own if less than 25 minutes are left (step 7).
- Cost at Step 2's rate (0.2033 USD/h): about 0.2 USD; at most 0.30 USD to the 1.5 h stop, plus the disk while stopped
  and network; quoted from the offer at rental time.

## What the rental downloads (sizes from our records where we have them)

Miniconda py313_25.11.1-1 (pinned sha256; size not recorded); GN0 at `c927781` with GN-Bench-Tools; the torch 2.4.0 cu124
stack, CUDA toolkit 12.4 (conda), gsplat 1.5.3 and GN0's requirements (the bae environment; size not recorded, Step 2's
whole setup took about 10 minutes); `requirements-step2.txt` packages; RLR at `4fd446b`; the MIT KEMAR HRTF (1,171,764
bytes); vastai 1.11.0 (pip); GN-Matrix's train_seen and test_unseen parquets at `50a6825` (sizes not recorded); InteriorGS
at `334dfee`: 83 full scenes (about 3.4 GB, arithmetic from route A's 38 GB for 939) and the four small files of 246 more
scenes. Two of these need the lead's Hugging Face login (InteriorGS is gated), sent to tmpfs and removed after the download.
