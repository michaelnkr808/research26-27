# mesh-check-v1: the repaired acoustic mesh on a small sample

Eight renders of the same 200 reference paths on one rented CPU machine: the old mesh and the repaired one, at 500 and 5,000 rays, two draws each. Why, the bars and what each outcome leads to: `PLAN.md`, amendment "2026-12-25: the acoustic mesh repaired, and a check render". Values: `config-mesh-check.yaml`. Code: `src/mesh_check.py`, `src/mesh_check_blocks/`.

**Needs the owner's own yes in the experiment window on the quote.** One yes covers this one rental.

On the Mac: `X=hear-lab/experiments`, `E=$X/2026-12-05-audio-into-wnm3d`, `S2=$X/2026-11-26-step2-audio-check`, `<MAIN>` the main checkout, `<COMMIT>` the merged commit, `<CODE>` a detached worktree at it, `<PY>` /opt/homebrew/bin/python3.11, `<ID>` `<host>` `<port>` the instance, `<STOP_AT>` its creation time + 3.0 h in Unix seconds, `<N>` its effective cores minus 1. Indented lines are commands.

## 0. On the Mac, free

    cd <CODE>/$E/src && <PY> -m unittest test_mesh_check test_stopc_paths test_stopc_noise
    <PY> mesh_check.py inputs --results <MAIN>/$E/results --scenes <MAIN>/$E/results/evalfs1-scenecheck/train-scenes <MAIN>/$E/results/evalfs1-scenecheck/scenes --out-dir <MAIN>/$E/results/mesh-check-inputs
    cp <MAIN>/$S2/results/inputs/telephone.wav <MAIN>/$E/results/mesh-check-inputs/

It prints 200 episodes, 70 scenes, 7,565 windows. The folder holds scene files and ids and stays local. No token goes to the machine: nothing gated is downloaded there.

## 1. Machine

CPU only, x86-64, at least 32 effective cores, 64 GB RAM, 60 GB disk, reliability at least 0.98, image `nvidia/cuda:12.4.1-devel-ubuntu22.04` (sshd worked under it before; under plain `ubuntu:22.04` it once did not). An AMD EPYC is preferred: stop D's sound was made on one. `vastai show user` must say HEAR Lab.

    vastai create instance <OFFER> --image nvidia/cuda:12.4.1-devel-ubuntu22.04 --disk 60 --ssh --direct
    vastai attach ssh <ID> "$(cat ~/.ssh/id_ed25519.pub)"

## 2. The stop timer first, then the upload

    ssh -p <port> root@<host> 'mkdir -p /workspace/mesh/out /workspace/mesh/repo /workspace/mesh/inputs'
    scp -P <port> <CODE>/$E/src/mesh_check_blocks/timer.sh root@<host>:/workspace/mesh/

On the machine:

    cd /workspace/mesh
    [ -n "${CONTAINER_ID:-}" ] || export $(tr '\0' '\n' < /proc/1/environ | grep -E '^CONTAINER_(ID|API_KEY)=' | xargs)
    apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y python3-venv curl rsync
    python3 -m venv vastcli && vastcli/bin/pip install -q vastai==1.11.0
    vastcli/bin/vastai show instance $CONTAINER_ID --api-key $CONTAINER_API_KEY > /dev/null && echo "key works"
    nohup bash timer.sh <STOP_AT> 1200 > timer.out 2>&1 &
    sleep 2; pgrep -f timer.sh && echo "timer running"

If a line fails, destroy the instance; nothing is uploaded to a machine without a working stop. Then from the Mac:

    git -C <CODE> archive <COMMIT> hear-lab/src $E $S2 $X/2026-12-03-encoder-check $X/2026-11-29-scene-generator $X/2026-12-01-scored-run-10s/clips.yaml $X/2026-11-20-route-a-checks/src | ssh -p <port> root@<host> 'tar -x -C /workspace/mesh/repo'
    rsync -a -e "ssh -p <port>" <MAIN>/$E/results/mesh-check-inputs/ root@<host>:/workspace/mesh/inputs/

## 3. Setup and run, on the machine

    cd /workspace/mesh && B=repo/hear-lab/experiments/2026-12-05-audio-into-wnm3d/src/mesh_check_blocks
    nohup bash $B/setup.sh > setup.log 2>&1 < /dev/null &
    # when out/SETUP_DONE is there:
    nohup bash $B/run.sh <COMMIT> <N> > run.log 2>&1 < /dev/null &

A few minutes in, `uptime` must show the cores busy. The first condition repeats stop D's settings; its seconds per step times 11 is what a 5,000-ray condition takes. If the sum does not fit before the stop, say so to hear-planning before it does.

## 4. Copy off, check, destroy

    ssh -p <port> root@<host> 'touch /workspace/mesh/out/COPYING'
    rsync -a -e "ssh -p <port>" root@<host>:/workspace/mesh/out/mesh-check-v1/ <MAIN>/$E/results/mesh-check-v1/
    rsync -a -e "ssh -p <port>" root@<host>:/workspace/mesh/setup.log root@<host>:/workspace/mesh/run.log root@<host>:/workspace/mesh/timer.log <MAIN>/$E/results/mesh-check-v1-logs/
    <PY> <CODE>/$S2/src/make_manifest.py <MAIN>/$E/results/mesh-check-v1 --check && echo y | vastai destroy instance <ID>

The destroy runs only after "manifest OK". `timer.log` may not exist yet; that is no error. Then `vastai show instances` must be empty, and the rental gets its row in `../../compute/vastai-rentals.csv`.

## 5. What is committed

`read.json` (no ids, holds the times) and `env/`, both named in `results/.gitignore`. `manifest.sha256` and `timing.json` hold episode ids and stay local, as do the windows, steps, clips and pose files.

## 6. Time (`speculative`, from measured seconds)

22,485 steps per condition. A step took 0.06 s at 500 rays and 0.85 s at 8,000 on an EPYC 7502 (noise-v1), so about 0.55 s at 5,000. Eight conditions: about 16 core-hours, 0.5 to 0.7 h on 32 cores. With boot, setup, the copy of about 4 GB and the check: **about 1.2 h, the stop at 3.0 h.**
