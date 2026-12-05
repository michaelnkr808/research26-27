# Stop C follow-up: the render noise test, how to run it

What this does, in one breath: on one small CPU-only rented machine, it renders stop C's first 2 batch episodes along
their paths and the first 10 picked R1 files again, (arm A) with 1, 12, 21 and 30 worker processes and in reversed
order, then (arm B) with RLR's indirect rays at 1, 4 and 16 times SoundSpaces 2.0's 500, each as two draws, and prints
how far two draws of the same thing differ. Design, measures and readings: `PLAN.md`, note "2026-12-05: stop C
follow-up, render noise test" (PROPOSED; this runs only on the owner's yes). Code: `src/stopc_noise.py` (renders),
`src/stopc_noise_analyze.py` (the reading), tests `src/test_stopc_noise.py` (their docstrings say what each part does).

**The rental.** The experiment lead's: the owner's yes on the quote, `vastai show user` (HEAR Lab), the offer, destroy.
Nothing here rents anything. Stop: 1 h after create (PLAN note: about 0.4 h of work).

Placeholders as `RUN-stopc.md`: `<REPO>` the MAIN checkout on the Mac (never a worktree), `<COMMIT>` the merged
commit, `<ID>` `<host>` `<port>`, `<STOP_AT>` = the instance's creation time + 1 h as Unix seconds. On the Mac:
`E=hear-lab/experiments/2026-12-05-audio-into-wnm3d`, `S2=hear-lab/experiments/2026-11-26-step2-audio-check`,
`X=hear-lab/experiments/2026-12-03-encoder-check`, `G=hear-lab/experiments/2026-11-29-scene-generator`,
`S=hear-lab/experiments/2026-12-01-scored-run-10s`, `RA=hear-lab/experiments/2026-11-20-route-a-checks`. Code blocks are
indented 4 spaces: drop the indent when copying (the heredocs end at an `EOF` line that must start the line).

**Safety pattern (as RUN-stopc.md, with its two stopc-v1 fixes):** the stop timer is the first thing started on the
machine, before any upload or token; setup and run go in the background under `nohup` with markers; any failure writes
the manifest of what exists, then a marker the timer watches (it stops the machine 20 minutes later; the hard stop stays
`<STOP_AT>`); `init-run` runs on the machine too, so the run's `.gitignore` is in the manifest; the manifest is written
after the last `steps.log` line; the copy-off rsync never uses `--delete`; `--check` before destroy.

## 0. On the Mac, before renting (free)

    cd <REPO>
    git worktree add --detach <SCRATCH>/noise-code <COMMIT>      # read-only copy of the code (not in <REPO>)
    P=/opt/homebrew/bin/python3.11; C=<SCRATCH>/noise-code/$E/src
    ( cd $C && $P -m unittest test_stopc_noise test_stopc_lib test_stopc_paths test_stopc_start test_stopc_analyze 2>&1 | tail -3 )   # OK
    $P $C/stopc_paths.py init-run <REPO>/$E/results/noise-v1
    I=<REPO>/$E/results/noise-inputs && $P $C/stopc_paths.py init-run $I
    head -2 <REPO>/$E/results/stopc-inputs/ids_cap.txt > $I/ids2.txt          # 0754_840890_138, 0180_840102_232
    mkdir -p $I/poses && cp <REPO>/$E/results/stopc-v1/export/poses/0754_840890_138.json <REPO>/$E/results/stopc-v1/export/poses/0180_840102_232.json $I/poses/
    sed 's/_[^_]*$//' $I/ids2.txt > $I/scenes2.txt                              # 0754_840890, 0180_840102
    # the dry run: stop C's own files against themselves must agree fully
    $P $C/stopc_noise_analyze.py pair --paths <REPO>/$E/results/stopc-v1/paths/indirect_on <REPO>/$E/results/stopc-v1/paths/indirect_on \
      --r1 <REPO>/$E/results/stopc-v1/r1/indirect_on <REPO>/$E/results/stopc-v1/r1/indirect_on
    # expected: "identical True", occluded side agrees 15992 of 15992; R1 audio bit-identical 100 of 100

**What goes up** (all already on the Mac; nothing new is selected): the code by `git archive` (as stop C); from
`results/noise-inputs/`: `ids2.txt`, `scenes2.txt`, `poses/<the 2 ids>.json` (stop C's pose export of the 2 episodes,
copied from `results/stopc-v1/export/poses/`); Step 2's `results/inputs/telephone.wav`; the encoder check's
`results/place-v1/{scenes.jsonl, placements.jsonl}`; the scored run's `results/inputs/clips/` and
`results/inputs/scenes/` (as stop C, about 57 MB). From `stopc-v1-logs/`: nothing is needed (the repeat check's
files stay on the Mac for the comparison after copy-off). The 2 path scenes' InteriorGS files are downloaded on the
machine with the lead's Hugging Face token (as stop C).

**0c. The SSH key** (after the lead creates the instance): `vastai attach ssh <ID> "$(cat ~/.ssh/id_ed25519.pub)"`

## 1. Machine

One Linux x86-64 CPU-only instance; the lead's pick: AMD EPYC 7502, 16 cores, 31 GB RAM; at least 20 GB disk. **No GPU
and no CUDA image are needed:** the poses already exist (no GN0 render), and RLR's library needs only glibc
(`results/stopc-v1/env/rlr-ldd.txt`: libpthread, libm, libgcc_s, libc), so the plain `ubuntu:22.04` image works; Python
comes from the pinned Miniconda as in stop C. AVX-512 is not needed for arm A (a same-host test); this CPU differs from
stop C's (Intel Xeon E5-2699 v4), so its 1x renders can also be compared with stop C's files after copy-off.

## 2. The stop timer first, then the upload

    ssh -p <port> root@<host> 'mkdir -p /workspace/noise/repo /workspace/noise/inputs/clips /workspace/noise/inputs/scenes /workspace/noise/inputs/place-v1 /workspace/noise/inputs/poses/poses /workspace/noise/out'

**2a. The stop timer, the first thing on the machine** (before any upload and before the token; as RUN-stopc.md 2a) (Vast.ai docs, docker-environment guide, read 2026-12-05: "You can also stop
or destroy the instance from within: `vastai stop instance $CONTAINER_ID`", with the per-instance key in
`CONTAINER_API_KEY` and `--api-key` "if the API key isn't automatically configured"; the CLI is not always installed; a
stopped instance still bills its disk, manage-instances guide). No key of ours goes onto the machine. On the machine:

    cd /workspace/noise
    [ -n "${CONTAINER_ID:-}" ] || export $(tr '\0' '\n' < /proc/1/environ | grep -E '^CONTAINER_(ID|API_KEY)=' | xargs)   # to verify: SSH shells may not carry them
    [ -n "${CONTAINER_ID:-}" ] && [ -n "${CONTAINER_API_KEY:-}" ] && echo "instance id and key present" || echo "MISSING: stop and tell the lead"
    apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y python3-venv curl
    python3 -m venv /workspace/noise/vastcli && /workspace/noise/vastcli/bin/pip install -q vastai==1.11.0
    /workspace/noise/vastcli/bin/vastai --version                                              # 1.11.0 (the Mac's version)
    /workspace/noise/vastcli/bin/vastai show instance $CONTAINER_ID --api-key $CONTAINER_API_KEY    # read-only: the key and id work (a stop itself can only be tested by stopping)
    cat > /workspace/noise/timer.sh <<'EOF'
    #!/bin/bash
    # Stops this instance at STOP_AT, or GRACE seconds after the work ends (WORK_DONE, RUN_FAILED or SETUP_FAILED),
    # unless the Mac holds COPYING (never past STOP_AT). It runs apart from setup.sh and run.sh, so their failures cannot
    # end it. Log: /workspace/noise/timer.log.
    STOP_AT=$1; GRACE=$2; O=/workspace/noise/out
    while :; do
      now=$(date +%s); reason=""
      [ "$now" -ge "$STOP_AT" ] && reason=stop_time
      for m in WORK_DONE RUN_FAILED SETUP_FAILED; do
        if [ -z "$reason" ] && [ -f $O/$m ] && [ ! -f $O/COPYING ] && [ "$now" -ge $(( $(stat -c %Y $O/$m) + GRACE )) ]; then reason=$m; fi
      done
      [ -n "$reason" ] && break
      sleep 30
    done
    echo "$(date -u +%FT%TZ) stopping: $reason" >> /workspace/noise/timer.log
    until /workspace/noise/vastcli/bin/vastai stop instance $CONTAINER_ID --api-key $CONTAINER_API_KEY >> /workspace/noise/timer.log 2>&1; do
      echo "$(date -u +%FT%TZ) stop call failed, retrying in 60 s" >> /workspace/noise/timer.log; sleep 60
    done
    EOF
    chmod +x /workspace/noise/timer.sh
    nohup /workspace/noise/timer.sh <STOP_AT> 1200 > /workspace/noise/timer.out 2>&1 &
    sleep 2; pgrep -f timer.sh && date -u -d @<STOP_AT> && echo "timer running"

If any line of 2a fails (the id or key missing, apt-get, pip, the `show instance` check, the timer not running), the
lead destroys the instance at once from the Mac (`echo y | vastai destroy instance <ID>`) and tells the experiment
agent; nothing is uploaded to a machine without a working stop.

With `ubuntu:22.04` the apt line also installs `python3` (pulled in by `python3-venv`). Pass a grace of 1200 (20 minutes)
and `<STOP_AT>` = create + 1 h. If any line of 2a fails, the lead destroys the instance at once; nothing is uploaded to
a machine without a working stop.

**2b. Upload (from the Mac), only after 2a printed "timer running"**

    cd <SCRATCH>/noise-code && git archive --format=tar -o <SCRATCH>/noise-code.tar <COMMIT> hear-lab/src $E $S2 $X $G $S/clips.yaml $RA/src
    ssh -p <port> root@<host> 'tar -x -C /workspace/noise/repo' < <SCRATCH>/noise-code.tar
    I=<REPO>/$E/results/noise-inputs; R=<REPO>
    rsync -av -e "ssh -p <port>" $I/ids2.txt $I/scenes2.txt $R/$S2/results/inputs/telephone.wav root@<host>:/workspace/noise/inputs/
    rsync -av -e "ssh -p <port>" $I/poses/ root@<host>:/workspace/noise/inputs/poses/poses/
    rsync -av -e "ssh -p <port>" $R/$S/results/inputs/clips/ root@<host>:/workspace/noise/inputs/clips/
    rsync -av -e "ssh -p <port>" $R/$S/results/inputs/scenes/ root@<host>:/workspace/noise/inputs/scenes/
    rsync -av -e "ssh -p <port>" $R/$X/results/place-v1/scenes.jsonl $R/$X/results/place-v1/placements.jsonl root@<host>:/workspace/noise/inputs/place-v1/
    ssh -p <port> root@<host> 'umask 077 && cat > /dev/shm/hft' < ~/.cache/huggingface/token     # InteriorGS is gated; tmpfs only

## 3. Setup (on the machine, in the background, with a done-marker)

    cat > /workspace/noise/setup.sh <<'EOF'
    #!/bin/bash
    set -euo pipefail
    W=/workspace/noise; R=$W/out/noise-v1; E=$W/repo/hear-lab/experiments/2026-12-05-audio-into-wnm3d
    S2=$W/repo/hear-lab/experiments/2026-11-26-step2-audio-check
    mkdir -p $R/env && cd $W
    trap 'echo "SETUP FAILED at line $LINENO"; rm -f /dev/shm/hft; python3 $S2/src/make_manifest.py $R || true; touch $W/out/SETUP_FAILED' ERR
    DEBIAN_FRONTEND=noninteractive apt-get install -y git wget file binutils ca-certificates
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-py313_25.11.1-1-Linux-x86_64.sh
    echo "e0b10e050e8928e2eb9aad2c522ee3b5d31d30048b8a9997663a8a460d538cef  Miniconda3-py313_25.11.1-1-Linux-x86_64.sh" | sha256sum -c
    bash Miniconda3-py313_25.11.1-1-Linux-x86_64.sh -b -p $W/miniconda3
    source $W/miniconda3/etc/profile.d/conda.sh
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
    lscpu > $R/env/lscpu.txt; free -g > $R/env/free.txt; df -h /workspace > $R/env/df.txt; nproc > $R/env/nproc.txt
    cat /sys/fs/cgroup/pids.max > $R/env/pids-max.txt 2>/dev/null || echo unknown > $R/env/pids-max.txt
    conda create -n step2audio python=3.11 -y && conda activate step2audio
    pip install -r $S2/src/requirements-step2.txt huggingface_hub && pip check && pip freeze > $R/env/step2audio-pip-freeze.txt
    ( cd $E/src && python stopc_paths.py init-run $R )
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
    INC=(); for s in $(cat $W/inputs/scenes2.txt); do for f in labels.json structure.json occupancy.json occupancy.png; do INC+=("$s/$f"); done; done
    HF_TOKEN="$(cat /dev/shm/hft)" hf download spatialverse/InteriorGS --repo-type dataset --revision 334dfeea4e0241033b4e5de97c01bc7c9c080530 \
      --local-dir $W/scenes --include "${INC[@]}"
    rm -f /dev/shm/hft
    for s in $(cat $W/inputs/scenes2.txt); do for f in labels.json structure.json; do test -s $W/scenes/$s/$f; done; done
    ( cd $S2/src && python -m unittest test_step2lib ) > $R/env/unit-tests-step2.txt 2>&1
    ( cd $E/src && python -m unittest test_stopc_noise test_stopc_lib test_stopc_paths test_stopc_analyze ) > $R/env/unit-tests-stopc.txt 2>&1
    ls ~/.cache/huggingface/token /dev/shm/hft 2>/dev/null && { echo "TOKEN FILE PRESENT"; exit 1; } || true
    touch $W/out/SETUP_DONE
    echo "setup done $(date -u +%FT%TZ)"
    EOF
    cd /workspace/noise && nohup bash setup.sh > setup.log 2>&1 < /dev/null &

Watch from the Mac: `tail -3 /workspace/noise/setup.log; ls /workspace/noise/out`. A failure (`out/SETUP_FAILED`): copy
off as in step 5 and tell the lead.

## 4. The run (on the machine, in the background, with markers)

    cat > /workspace/noise/run.sh <<'EOF'
    #!/bin/bash
    set -euo pipefail
    W=/workspace/noise; R=$W/out/noise-v1; COMMIT=$1
    E=$W/repo/hear-lab/experiments/2026-12-05-audio-into-wnm3d; S2=$W/repo/hear-lab/experiments/2026-11-26-step2-audio-check
    X=$W/repo/hear-lab/experiments/2026-12-03-encoder-check
    RLR=$W/rlr-audio-propagation; HRTF=$W/hrtf/mit_kemar_normal_pinna.sofa
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 REPO_COMMIT=$COMMIT
    trap 'echo "RUN FAILED at line $LINENO"; python3 $S2/src/make_manifest.py $R || true; touch $W/out/RUN_FAILED' ERR
    step() { echo "$(date -u +%FT%TZ) $*" | tee -a $R/steps.log; }
    source $W/miniconda3/etc/profile.d/conda.sh; conda activate step2audio; cd $E/src
    PA="--ids-file $W/inputs/ids2.txt --poses-dir $W/inputs/poses --scenes-root $W/scenes --rlr-root $RLR --hrtf $HRTF --sound $W/inputs/telephone.wav"
    RA="--n 10 --place-dir $W/inputs/place-v1 --scenes-root $W/inputs/scenes --clips-root $W/inputs/clips --rlr-root $RLR --hrtf $HRTF"
    cond() {   # name workers reverse(0/1) ray_mult lift_mm
      local f=""; [ "$3" = 1 ] && f="--reverse"
      python stopc_noise.py paths $PA --workers $2 $f --ray-mult $4 --lift-mm $5 --out $R/paths/$1
      python stopc_noise.py r1 $RA --workers $2 $f --ray-mult $4 --lift-mm $5 --run $R/r1/$1
      ( cd $X/src && python cue_table.py --run $R/r1/$1 --limit 10 )
    }
    step "A arm A: worker count and order, 1x rays"
    cond a-w21 21 0 1 0
    cond a-w1 1 0 1 0
    cond a-w12 12 0 1 0
    cond a-w30 30 0 1 0
    cond a-w21rev 21 1 1 0
    python stopc_noise_analyze.py arm-a --run $R --draw2-out $R/draw2.env | tee $R/arm-a-console.log
    source $R/draw2.env
    step "B arm B: rays 1x, 4x, 16x, two draws each (second draw: $(tr '\n' ' ' < $R/draw2.env))"
    for k in 1 4 16; do
      if [ $k != 1 ]; then
        python stopc_noise.py paths $PA --workers 21 --ray-mult $k --lift-mm 0 --out $R/paths/b-x$k-d1
        python stopc_noise.py r1 $RA --workers 21 --ray-mult $k --lift-mm 0 --run $R/r1/b-x$k-d1
        ( cd $X/src && python cue_table.py --run $R/r1/b-x$k-d1 --limit 10 )
      fi
      f=""; [ "$D2_PATHS_REVERSE" = 1 ] && f="--reverse"
      python stopc_noise.py paths $PA --workers $D2_PATHS_WORKERS $f --ray-mult $k --lift-mm $D2_PATHS_LIFT --out $R/paths/b-x$k-d2
      f=""; [ "$D2_R1_REVERSE" = 1 ] && f="--reverse"
      python stopc_noise.py r1 $RA --workers $D2_R1_WORKERS $f --ray-mult $k --lift-mm $D2_R1_LIFT --run $R/r1/b-x$k-d2
      ( cd $X/src && python cue_table.py --run $R/r1/b-x$k-d2 --limit 10 )
    done
    step "R the reading"
    python stopc_noise_analyze.py report --run $R | tee $R/report-console.log
    step "M environment, manifest"
    cp $E/config-stopc.yaml $R/env/config-stopc.yaml.txt
    step "done (the manifest is written next, after this last steps.log line)"
    python $S2/src/make_manifest.py $R
    touch $W/out/WORK_DONE
    EOF
    cd /workspace/noise && nohup bash run.sh <COMMIT> > run.log 2>&1 < /dev/null &

Arm B's 1x second draw: when arm A finds two conditions that differ, the second draw at every ray count uses the first
differing condition's workers and order (`draw2.env`, written by `stopc_noise_analyze.py arm-a`); when every arm A
condition is identical, it is the 1 mm listener lift at 21 workers (PLAN note). At 1x the second draw is rendered again
even when it repeats an arm A condition (a few seconds), so every ray count has the same pair of folders. Before leaving
it unattended: `ssh ... 'pgrep -f timer.sh && tail -2 /workspace/noise/out/noise-v1/steps.log; uptime'`.

## 5. Copy off, check (from the Mac); the lead destroys

    ssh -p <port> root@<host> 'touch /workspace/noise/out/COPYING'
    rsync -av -e "ssh -p <port>" root@<host>:/workspace/noise/out/noise-v1/ <REPO>/$E/results/noise-v1/        # never --delete
    mkdir -p <REPO>/$E/results/noise-v1-logs
    rsync -av -e "ssh -p <port>" root@<host>:/workspace/noise/setup.log root@<host>:/workspace/noise/run.log <REPO>/$E/results/noise-v1-logs/
    cd <REPO>/$E && /opt/homebrew/bin/python3.11 ../2026-11-26-step2-audio-check/src/make_manifest.py results/noise-v1 --check   # "manifest OK"
    ssh -p <port> root@<host> 'ls ~/.cache/huggingface/token /dev/shm/hft 2>&1'      # both absent

Then the cross-host comparison on the Mac (free): this host's 1x files against stop C's,
`stopc_noise_analyze.py pair --paths results/noise-v1/paths/a-w21 results/stopc-v1/paths/indirect_on --r1 results/noise-v1/r1/a-w21 results/stopc-v1/r1/indirect_on`
(the 2 episodes and 10 files in common).

## 6. What gets committed

The run's allow list (`init-run`'s `.gitignore`): `manifest.sha256`, `env/*.txt`, `env/*.sha256`, `summary.json`, and per
condition `paths/*/{run_config.json, episode_records.jsonl, timing.json, preflight.json}` and
`r1/*/{render.jsonl, render_runs.jsonl, preflight.json, run_config.json}`. Per-step records, audio, cue tables and the
pose files stay local (InteriorGS-derived). Scan as `RUN-stopc.md` section 6.

## 7. Time (from measured numbers; the sums are `speculative`)

Per episode per render: 10.1 s (Step 2's host) to 20.2 s (stop C's host); R1 about 1.1 s per file; taken to scale with
the ray count. Arm A: 5 x (2 x 10.1 + 10 x 1.1) s = about 2.6 CPU-minutes (5.2 at stop C's speed). Arm B: 2 draws x
(1 + 4 + 16) x 31 s = about 22 CPU-minutes (44); the longest job (one episode at 16x) about 2.7 to 5.4 minutes. Setup
about 10 minutes, copy-off a few. About 0.4 h with the 16x arm, 0.35 h without; stop at 1 h.
