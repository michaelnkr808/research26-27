# Stop D: how to run it (the per-step check of T1, Step 3)

What this does, in one breath: on one rented GPU machine it first re-renders one Step 2 episode and stops unless the
host reproduces Step 2's audio bit for bit; then it renders Step 2's telephone along the first 100 ids of Step 2's order
(indirect sound on, plain mesh), plus the 12 batch episodes a second time with the listener 1 mm higher (the noise
test's second draw); cuts one 10.08 s two-ear window per frame the converter keeps (S3-4), fixes the gain from those
windows (S3-6), runs MiDashengLM-Spatial's T1 and the two hand-crafted references on two-ear, ears-exchanged and
one-channel input, bins them into 10 one-second tokens (S3-5), and reads them with SARL's probe on room-disjoint halves:
section 6's bars on the line-of-sight steps, the occluded-step reading and the two-draw agreement of the PLAN amendment
"2026-12-05: stop D design". Values: `config-stopd.yaml`; code: `CODE.md`, "Stop D"; tests: `src/test_stopd.py`.

**The rental.** The experiment lead's: the owner's yes on the quote, `vastai show user` (HEAR Lab), the offer, destroy.
It runs only after this code is merged. Nothing here rents anything. Stop: `config-stopd.yaml` `rental.stop_after_create_h`
(3.25 h after create; section 7).

Placeholders as `RUN-noise.md`: `<REPO>` the MAIN checkout on the Mac (never a worktree), `<COMMIT>` the merged commit,
`<SCRATCH>` the Mac session's scratchpad, `<ID>` `<host>` `<port>`, `<W>` render workers = the offer's effective cores
minus 1, `<STOP_AT>` = the instance's creation time + 3.25 h as Unix seconds. On the Mac:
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
`HOST_MISMATCH` and `RUN_FAILED`, and the lead destroys the instance.

## 0. On the Mac, before renting (free)

    cd <REPO>
    git worktree add --detach <SCRATCH>/stopd-code <COMMIT>      # read-only copy of the code (not in <REPO>)
    P=/opt/homebrew/bin/python3.11; C=<SCRATCH>/stopd-code/$E/src
    ( cd $C && PYTHONDONTWRITEBYTECODE=1 $P -m unittest test_stopd test_stopc_lib test_stopc_paths test_stopc_noise 2>&1 | tail -3 )   # OK
    $P $C/stopd_audio.py init-run <REPO>/$E/results/stopd-v1
    I=<REPO>/$E/results/stopd-inputs && $P $C/stopd_audio.py init-run $I      # its allow list keeps every input local
    $P $C/stopd_audio.py inputs --poses-from <REPO>/$E/results/stopc-v1/export/poses --out-dir $I
    # "100 ids, 12 two-draw ids, 65 scenes, 100 pose files"
    # the dry run of the reading on saved records (stop C's for the 100 ids, the noise test's for the 12) and SYNTHETIC
    # features, in the scratchpad (never in results/):
    D=<SCRATCH>/stopd-dry; rm -rf $D
    $P $C/stopd_analyze.py dryrun-tables --steps-from <REPO>/$E/results/stopc-v1/paths/indirect_on \
      --steps-override <REPO>/$E/results/noise-v1/paths/a-w21 --draw2-steps <REPO>/$E/results/noise-v1/paths/b-x1-d2 --out $D
    # "first-wavefront two-draw agreement, all occluded 10 fps steps of the 12: 648 of 1169" (noise-v1's figure)
    $P $C/stopd_analyze.py report --run $D --allow-synthetic --summary-name dry_summary.json
    # "[split] 63 scenes: 31 train, 32 test (11 forced by the two-draw episodes)"; "[test steps] line of sight 225 in 15
    # scenes ... occluded 1104 in 28 scenes" (the dry run of 2026-12-05); about 1 minute
    git -C <REPO> status --short $E/results      # only stopd-v1/.gitignore and stopd-inputs/.gitignore may show

**What goes up** (all already on the Mac): the code by `git archive`; from `results/stopd-inputs/`: `ids.txt`,
`draw2_ids.txt`, `hostcheck_ids.txt`, `scenes.txt` and `poses/poses/<the 100 ids>.json` (stop C's pose export, the
files the noise test rendered from); Step 2's `results/inputs/telephone.wav`. The 63 rendered scenes' InteriorGS
structure and label files are downloaded on the machine with the lead's Hugging Face token (as stop C and the noise
test). The model is downloaded on the machine (not gated).

**0c. The SSH key** (after the lead creates the instance): `vastai attach ssh <ID> "$(cat ~/.ssh/id_ed25519.pub)"`

## 1. Machine

One Linux x86-64 on-demand instance: **one A100** (40 or 80 GB; every E1 timing we hold is an A100's: 0.21 s per
10 s file in main-v1's timed batch, 5,827 files in 624 s in its main pass; the encoder-only load is about 3 GB in
float32, `speculative`, so a 24 GB card would likely do, untested and its time unknown), **at least 16 effective CPU
cores** (the renders run one episode per core, the references one episode per worker), at least 32 GB RAM, **100 GB
disk** (the model snapshot 33.5 GB, two conda environments about 15 GB, the kept responses up to about 5 GB before
they are deleted, the pre-rolled clips about 1 GB, features about 0.5 GB), host reliability at least 0.98, the driver
showing CUDA 12.8 or higher in `nvidia-smi` (torch 2.8.0's wheels, as the bring-up; `recalled`). Image
`nvidia/cuda:12.4.1-devel-ubuntu22.04` (sshd worked on stop C's and noise-v1's hosts; plain `ubuntu:22.04` and this image
never got sshd on one California host, RUN-noise.md section 1: if a host never gets sshd, the lead destroys it and takes
the next offer).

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
    rsync -av -e "ssh -p <port>" $I/ids.txt $I/draw2_ids.txt $I/hostcheck_ids.txt $I/scenes.txt <REPO>/$S2/results/inputs/telephone.wav root@<host>:/workspace/stopd/inputs/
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
    DEBIAN_FRONTEND=noninteractive apt-get install -y git wget file binutils ca-certificates libsndfile1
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
    INC=(); for s in $(cat $W/inputs/scenes.txt); do for f in labels.json structure.json occupancy.json occupancy.png; do INC+=("$s/$f"); done; done
    HF_TOKEN="$(cat /dev/shm/hft)" hf download spatialverse/InteriorGS "${INC[@]}" --repo-type dataset --revision 334dfeea4e0241033b4e5de97c01bc7c9c080530 \
      --local-dir $W/scenes
    rm -f /dev/shm/hft
    for s in $(cat $W/inputs/scenes.txt); do for f in labels.json structure.json; do test -s $W/scenes/$s/$f; done; done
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
    conda deactivate
    ls ~/.cache/huggingface/token /dev/shm/hft 2>/dev/null && { echo "TOKEN FILE PRESENT"; exit 1; } || true
    touch $W/out/SETUP_DONE
    echo "setup done $(date -u +%FT%TZ)"
    EOF
    cd /workspace/stopd && nohup bash setup.sh > setup.log 2>&1 < /dev/null &

Watch from the Mac: `tail -3 /workspace/stopd/setup.log; ls /workspace/stopd/out`. A failure (`out/SETUP_FAILED`): copy
off as in section 5 and tell the lead. (`test_stopd` skips one test, the cross-check with stop A's `stopa_audio.py`, when
that file is not in the archive; any other skip or failure stops setup.)

## 4. The run (on the machine, in the background, with markers)

    cat > /workspace/stopd/run.sh <<'EOF'
    #!/bin/bash
    set -eEuo pipefail
    W=/workspace/stopd; R=$W/out/stopd-v1; COMMIT=$1; NW=$2
    E=$W/repo/hear-lab/experiments/2026-12-05-audio-into-wnm3d; S2=$W/repo/hear-lab/experiments/2026-11-26-step2-audio-check
    RLR=$W/rlr-audio-propagation; HRTF=$W/hrtf/mit_kemar_normal_pinna.sofa; SND=$W/inputs/telephone.wav
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 REPO_COMMIT=$COMMIT
    trap 'echo "RUN FAILED at line $LINENO"; python3 $S2/src/make_manifest.py $R || true; touch $W/out/RUN_FAILED' ERR
    step() { echo "$(date -u +%FT%TZ) $*" | tee -a $R/steps.log; }
    source $W/miniconda3/etc/profile.d/conda.sh; cd $E/src
    PA="--poses-dir $W/inputs/poses --scenes-root $W/scenes --rlr-root $RLR --hrtf $HRTF --sound $SND --workers $NW"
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
    step "1 render: the first 100 ids (indirect on, plain mesh)"
    python stopd_audio.py render --run $R --draw main $PA
    step "2 render: the 12 batch episodes, second draw (listener 1 mm higher)"
    python stopd_audio.py render --run $R --draw draw2 $PA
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
    step "7 the reading"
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
Step 2's ear-clipping error (`render_failures_*.json` "other"), a clip that differs from Step 2's saved clip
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
`gain.json`, `split.json`, `summary.json`, `render_failures_*.json`, per render `paths/*/{run_config.json,
episode_records.jsonl, timing.json, preflight.json}` and `hostcheck/{run_config.json, episode_records.jsonl, timing.json}`,
`windows/*/{clip_check.json, clips_meta.json}`, `features/*/*/features_meta.json`. Per-step records, windows tables,
audio, features, predictions and poses stay local (InteriorGS-derived). Scan as `RUN-stopc.md` section 6.

## 7. Time (from measured numbers; the sums are `speculative`)

Measured: stop C's render of these 100 ids on its Intel host (`results/stopc-v1/paths/indirect_on/timing.json`): 98
episodes, 1,747 s of episode time in all, the slowest 139 s (192 episodes in 185 s wall with 21 workers); the noise
test's EPYC host took about half stop C's time per episode (its 12 episodes in 25 s wall). Clip synthesis in those
renders: 466 s over the 98 episodes; the pre-roll adds 101 steps of one response per episode, taken as twice that.
E1 on an A100 (main-v1, `../2026-12-03-encoder-check/LOG.md` 2026-12-05): 0.21 s per 10 s file in the timed batch,
0.107 s per file over the main pass (5,827 files in 624 s); the reference 0.42 s per file on the CPU in the timed batch
(1,442 s for 5,827 files in the main pass). Window count: 3,885 kept frames over the 98 episodes (stop C's records),
times three inputs, plus 484 for the second draw (two-ear only): about 12,100 encoder inputs. The reading: about 1
minute on the Mac (the dry run, 36 probes of 4,800 updates and the bootstraps). Setup: stop C's audio setup 18 minutes;
a GPU machine with the MiDashengLM-Spatial download about 36 minutes (`../2026-12-03-encoder-check/PLAN.md` section 8).

Sums: boot, timer and upload about 0.1 h; setup about 0.9 h (the two in sequence); host check and renders about 0.1 h
(the 100 episodes over 16 or more workers take about their slowest episode, 2 to 4 minutes); clips about 0.05 h;
references about 0.1 h over 16 workers; E1 about 0.35 to 0.7 h (12,100 inputs at 0.107 to 0.21 s); the reading 0.05 h;
copy-off about 1.5 GB and the check about 0.15 h. **About 1.8 to 2.2 h from create.** **Stop at 3.25 h after create**
(1.5 times the upper estimate); the timer stops the machine 20 minutes after the work ends, so the stop is a ceiling,
not the expected bill. At A100 prices of about 0.9 to 1.35 USD/h (PLAN section 8 and main-v1), about 1.6 to 3.0 USD
expected and at most about 4.4 USD at the stop, quoted from offers at rental time.
