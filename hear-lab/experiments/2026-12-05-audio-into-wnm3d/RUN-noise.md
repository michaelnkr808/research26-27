# Stop C follow-up: the render noise test, how to run it

What this does, in one breath: on one small CPU-only rented machine, it renders Step 2's 12 batch episodes along
their paths (the set the cross-host figure was counted on; `config-noise.yaml`) and the first 10 picked R1 files again, (arm A) with 1, 12, 21 and 30 worker processes and in reversed
order, then (arm B) with RLR's indirect rays at 1, 4 and 16 times SoundSpaces 2.0's 500, each as two draws, and prints
how far two draws of the same thing differ. Design, measures and readings: `PLAN.md`, note "2026-12-05: stop C
follow-up, render noise test" (PROPOSED; this runs only on the owner's yes). Code: `src/stopc_noise.py` (renders),
`src/stopc_noise_analyze.py` (the reading), tests `src/test_stopc_noise.py` (their docstrings say what each part does).

**The rental.** The experiment lead's: the owner's yes on the quote, `vastai show user` (HEAR Lab), the offer, destroy.
Nothing here rents anything. Stop: 3.0 h after create (section 7: about 0.9 to 1.2 h of work as expected, up to
about 2.2 h if arm A picks the one-worker condition as the second draw).

Placeholders as `RUN-stopc.md`: `<REPO>` the MAIN checkout on the Mac (never a worktree), `<COMMIT>` the merged
commit, `<ID>` `<host>` `<port>`, `<STOP_AT>` = the instance's creation time + 3.0 h as Unix seconds. On the Mac:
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
    # the path episodes from config-noise.yaml: checked to be the first 12 of Step 2's order; writes ids.txt (12),
    # scenes.txt (11 scenes) and copies their stop C pose files into $I/poses/
    $P $C/stopc_noise.py inputs --ids-cap <REPO>/$E/results/stopc-inputs/ids_cap.txt --poses-from <REPO>/$E/results/stopc-v1/export/poses --out-dir $I
    # the dry run: stop C's own files against themselves must agree fully
    $P $C/stopc_noise_analyze.py pair --paths <REPO>/$E/results/stopc-v1/paths/indirect_on <REPO>/$E/results/stopc-v1/paths/indirect_on \
      --r1 <REPO>/$E/results/stopc-v1/r1/indirect_on <REPO>/$E/results/stopc-v1/r1/indirect_on
    # expected: "identical True", occluded side agrees 15992 of 15992; R1 audio bit-identical 100 of 100
    # and the cross-host figure the test reads against, on the same 12 episodes: occluded side agrees 568 of 1169
    $P $C/stopc_noise_analyze.py pair --paths <REPO>/$E/results/stopc-v1/paths/indirect_on <REPO>/$S2/results/batch1-v1/render

**What goes up** (all already on the Mac; nothing new is selected): the code by `git archive` (as stop C); from
`results/noise-inputs/`: `ids.txt`, `scenes.txt`, `poses/<the 12 ids>.json` (stop C's pose export of the 12
episodes, copied from `results/stopc-v1/export/poses/`); Step 2's `results/inputs/telephone.wav`; the encoder check's
`results/place-v1/{scenes.jsonl, placements.jsonl}`; the scored run's `results/inputs/clips/` and
`results/inputs/scenes/` (as stop C, about 57 MB). From `stopc-v1-logs/`: nothing is needed (the repeat check's
files stay on the Mac for the comparison after copy-off). The 11 path scenes' InteriorGS files are downloaded on the
machine with the lead's Hugging Face token (as stop C).

**0c. The SSH key** (after the lead creates the instance): `vastai attach ssh <ID> "$(cat ~/.ssh/id_ed25519.pub)"`

## 1. Machine

One Linux x86-64 CPU-only instance; the lead's pick: AMD EPYC 7502, 16 cores, 31 GB RAM; at least 20 GB disk. **No GPU
and no CUDA image are needed:** the poses already exist (no GN0 render), and RLR's library needs only glibc
(`results/stopc-v1/env/rlr-ldd.txt`: libpthread, libm, libgcc_s, libc), so in principle the plain `ubuntu:22.04` image works; but **noise-v1 note (2026-12-05):** two tries on another host, with plain `ubuntu:22.04` and then `nvidia/cuda:12.4.1-devel-ubuntu22.04`, never got sshd ("ssh: command not found" in Vast's launch) and were destroyed; noise-v1 ran on `nvidia/cuda:12.4.1-devel-ubuntu22.04` on a host where sshd worked, so try that image first; Python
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
and `<STOP_AT>` = create + 3.0 h. If any line of 2a fails, the lead destroys the instance at once; nothing is uploaded to
a machine without a working stop.

**2b. Upload (from the Mac), only after 2a printed "timer running"**

    cd <SCRATCH>/noise-code && git archive --format=tar -o <SCRATCH>/noise-code.tar <COMMIT> hear-lab/src $E $S2 $X $G $S/clips.yaml $RA/src
    ssh -p <port> root@<host> 'tar -x -C /workspace/noise/repo' < <SCRATCH>/noise-code.tar
    I=<REPO>/$E/results/noise-inputs; R=<REPO>
    rsync -av -e "ssh -p <port>" $I/ids.txt $I/scenes.txt $R/$S2/results/inputs/telephone.wav root@<host>:/workspace/noise/inputs/
    rsync -av -e "ssh -p <port>" $I/poses/ root@<host>:/workspace/noise/inputs/poses/poses/
    rsync -av -e "ssh -p <port>" $R/$S/results/inputs/clips/ root@<host>:/workspace/noise/inputs/clips/
    rsync -av -e "ssh -p <port>" $R/$S/results/inputs/scenes/ root@<host>:/workspace/noise/inputs/scenes/
    rsync -av -e "ssh -p <port>" $R/$X/results/place-v1/scenes.jsonl $R/$X/results/place-v1/placements.jsonl root@<host>:/workspace/noise/inputs/place-v1/
    ssh -p <port> root@<host> 'umask 077 && cat > /dev/shm/hft' < ~/.cache/huggingface/token     # InteriorGS is gated; tmpfs only

## 3. Setup (on the machine, in the background, with a done-marker)

    cat > /workspace/noise/setup.sh <<'EOF'
    #!/bin/bash
    set -eEuo pipefail    # -E: the ERR trap also fires inside functions and subshells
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
    INC=(); for s in $(cat $W/inputs/scenes.txt); do for f in labels.json structure.json occupancy.json occupancy.png; do INC+=("$s/$f"); done; done
    HF_TOKEN="$(cat /dev/shm/hft)" hf download spatialverse/InteriorGS "${INC[@]}" --repo-type dataset --revision 334dfeea4e0241033b4e5de97c01bc7c9c080530 \
      --local-dir $W/scenes    # file names, not --include: huggingface_hub 2.6.0 took only the first --include value (noise-v1)
    rm -f /dev/shm/hft
    for s in $(cat $W/inputs/scenes.txt); do for f in labels.json structure.json; do test -s $W/scenes/$s/$f; done; done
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
    set -eEuo pipefail    # -E: the ERR trap also fires inside cond() and the ( ... ) subshells
    W=/workspace/noise; R=$W/out/noise-v1; COMMIT=$1
    E=$W/repo/hear-lab/experiments/2026-12-05-audio-into-wnm3d; S2=$W/repo/hear-lab/experiments/2026-11-26-step2-audio-check
    X=$W/repo/hear-lab/experiments/2026-12-03-encoder-check
    RLR=$W/rlr-audio-propagation; HRTF=$W/hrtf/mit_kemar_normal_pinna.sofa
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 REPO_COMMIT=$COMMIT
    trap 'echo "RUN FAILED at line $LINENO"; python3 $S2/src/make_manifest.py $R || true; touch $W/out/RUN_FAILED' ERR
    step() { echo "$(date -u +%FT%TZ) $*" | tee -a $R/steps.log; }
    mkdir -p $R/paths $R/r1
    source $W/miniconda3/etc/profile.d/conda.sh; conda activate step2audio; cd $E/src
    PA="--poses-dir $W/inputs/poses --scenes-root $W/scenes --rlr-root $RLR --hrtf $HRTF --sound $W/inputs/telephone.wav"
    RA="--place-dir $W/inputs/place-v1 --scenes-root $W/inputs/scenes --clips-root $W/inputs/clips --rlr-root $RLR --hrtf $HRTF"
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
    cp $E/config-stopc.yaml $R/env/config-stopc.yaml.txt; cp $E/config-noise.yaml $R/env/config-noise.yaml.txt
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
    ssh -p <port> root@<host> 'rm -f /workspace/noise/out/COPYING'     # the timer may stop the machine now; the lead destroys

Then the stated cross-host measure on the Mac (free; PLAN note): this host's 1x render (`a-w21`) against stop C's on
the same 12 episodes and 10 R1 files, beside Step 2's host against stop C's (568 of 1,169, 0.486), and against Step
2's host on the same 12 episodes:

    cd <REPO>/$E && /opt/homebrew/bin/python3.11 <SCRATCH>/noise-code/$E/src/stopc_noise_analyze.py crosshost --run results/noise-v1 \
      --stopc results/stopc-v1 --step2 ../2026-11-26-step2-audio-check/results/batch1-v1/render --out results/noise-v1-logs/crosshost.json

It writes counts only, outside the run folder (the run's manifest stays as copied); its lines go into the LOG entry.

## 6. What gets committed

The run's allow list (`init-run`'s `.gitignore`): `manifest.sha256`, `env/*.txt`, `env/*.sha256`, `summary.json`, and per
condition `paths/*/{run_config.json, episode_records.jsonl, timing.json, preflight.json}` and
`r1/*/{render.jsonl, render_runs.jsonl, preflight.json, run_config.json}`. Per-step records, audio, cue tables and the
pose files stay local (InteriorGS-derived). Scan as `RUN-stopc.md` section 6.

## 7. Time (from measured numbers; the sums are `speculative`)

Measured (stop C, `results/stopc-v1/paths/indirect_on/timing.json` and `steps.log`): the 12 episodes took 6.3 to 40.5 s
each on stop C's host (195.6 s in all; the longest is 0682_841506_233), about half that on Step 2's host (10.1 s per
episode against 20.2 s); R1 about 1.1 s per file (100 files in 5.4 s at 21 workers); a cue table about 21 s; stop C's
setup 18 minutes (09:49 to 10:07, heavier than this one). Taken to scale with the ray count. **Parallelism:** the 12
episodes are rendered at once (one process each; 21 workers on 16 cores still means 12 processes), so a paths render
takes about its slowest episode, not the sum; with 1 worker it takes the sum. R1's 10 files likewise. About 10 s of
start-up per command.

At stop C's speed (the slower host): arm A about 10 minutes (four parallel conditions about 1.3 minutes each, the
one-worker condition about 4 minutes); arm B about 32 minutes (16x: 2 draws of about 11 minutes each; 4x: 2 of about 3.4
minutes; 1x: one more draw). At Step 2's speed about 6 and 18 minutes. With boot, timer and upload (about 6 minutes),
setup (18), the reading (1) and copy-off and check (5): **about 0.9 to 1.2 h from create.** If arm A finds the
one-worker condition differs, the second draw runs serially at every ray count (`draw2.env`), and the 16x draw alone
takes 16 x 195.6 s, about 52 minutes: **about 1.4 to 2.2 h** then. **Stop at 3.0 h after create**, which covers that
case with about 0.8 h to spare at stop C's speed (a review found 2.5 h too thin if the cores are slower than stop C's); the timer stops the machine 20 minutes after the work ends, so the
stop is a ceiling, not the expected bill.
