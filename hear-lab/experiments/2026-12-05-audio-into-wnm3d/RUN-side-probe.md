# side-probe-v1: the sound of the new starts, and a video check of our own walks

One small rental that does two things: renders the two-ear sound of the 628 walks of PLAN amendment "2026-12-26: the source beside or behind" (item 6), and sends six of the walks through GN0's video collector and WNM-3D's converter (item 5). Values: `config-side-probe.yaml`. Code: `src/side_walks.py`, `src/export_walks.py`, `src/side_probe_blocks/`; the timer and the audio set-up are mesh-check-v1's.

**Approved by the owner on 2026-12-26** ("sure", experiment window; at most 1 USD; the words are in the PLAN amendment "the walks on the simulator's floor maps"). One yes covers this one rental. Walks: (i), our own, drawn again on the simulator's floor maps.

On the Mac: `X=hear-lab/experiments`, `E=$X/2026-12-05-audio-into-wnm3d`, `S2=$X/2026-11-26-step2-audio-check`, `<MAIN>` the main checkout, `<COMMIT>` the merged commit, `<CODE>` a detached worktree at it, `<PY>` /opt/homebrew/bin/python3.11, `<ID>` `<host>` `<port>` the instance, `<STOP_AT>` its creation time + 3.5 h in Unix seconds, `<N>` its effective cores minus 1. Indented lines are commands.

## 0. On the Mac, free

    cd <CODE>/$E/src && <PY> -m unittest test_side_floor test_side_starts test_mesh_check test_train_blocks
    A="--results <MAIN>/$E/results --check3 <check3_full>"; F=<MAIN>/$E/results/side-scenes-v1; ST=<MAIN>/$E/results/side-starts-v2.jsonl; IN=<MAIN>/$E/results/side-probe-inputs
    <PY> side_floor.py check $A --floor $F --out <local>/floor-check.json
    <PY> side_floor.py scan $A --floor $F --out <local>/test-scan.jsonl
    <PY> side_floor.py mark $A --floor $F --starts <MAIN>/$E/results/side-starts-v1.jsonl <local>/test-scan.jsonl --out $ST
    <PY> side_floor.py count $A --floor $F --starts $ST --out <local>/floor.json
    <PY> side_walks.py inputs $A --floor $F --starts $ST --out-dir $IN
    <PY> side_walks.py perfect $A --floor $F --inputs $IN --out <local>/perfect-video.json
    <PY> side_gate.py --results <MAIN>/$E/results --starts $IN/starts.jsonl --set development --most 4 --scenes 93 70 55 --out <local>/gate-development.json

`side-scenes-v1` holds the downloaded room files. The committed copies are in `results/side-starts-v2/` (`inputs` writes `counts.json`, committed as `walks.json`). **`perfect` must say 0 fail in both groups; otherwise nothing is rented.** The files with scenes and ids stay local.

## 1. Machine

x86-64, one NVIDIA GPU with at least 12 GB (30 or 40 series, or an RTX A card; CUDA 12.4 or newer in the driver; not the 50 series, which this torch does not know), at least 16 effective cores, 48 GB RAM, 130 GB disk, reliability at least 0.98, image `nvidia/cuda:12.4.1-devel-ubuntu22.04`. `vastai show user` must say HEAR Lab.

    vastai create instance <OFFER> --image nvidia/cuda:12.4.1-devel-ubuntu22.04 --disk 130 --ssh --direct
    vastai attach ssh <ID> "$(cat ~/.ssh/id_ed25519.pub)"

## 2. The stop timer first, then the upload

    ssh -p <port> root@<host> 'mkdir -p /workspace/mesh/out /workspace/mesh/repo /workspace/mesh/inputs'
    scp -P <port> <CODE>/$E/src/mesh_check_blocks/timer.sh root@<host>:/workspace/mesh/

On the machine, as `RUN-mesh-check.md` section 2:

    cd /workspace/mesh
    [ -n "${CONTAINER_ID:-}" ] || export $(tr '\0' '\n' < /proc/1/environ | grep -E '^CONTAINER_(ID|API_KEY)=' | xargs)
    apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y python3-venv curl rsync
    python3 -m venv vastcli && vastcli/bin/pip install -q vastai==1.11.0
    vastcli/bin/vastai show instance $CONTAINER_ID --api-key $CONTAINER_API_KEY > /dev/null && echo "key works"
    nohup bash timer.sh <STOP_AT> 1200 > timer.out 2>&1 &
    sleep 2; pgrep -f timer.sh && echo "timer running"

If a line fails, destroy the instance. Then from the Mac:

    git -C <CODE> archive <COMMIT> hear-lab/src $E $S2 $X/2026-12-03-encoder-check $X/2026-11-29-scene-generator $X/2026-12-01-scored-run-10s/clips.yaml $X/2026-11-20-route-a-checks/src | ssh -p <port> root@<host> 'tar -x -C /workspace/mesh/repo'
    rsync -a -e "ssh -p <port>" <MAIN>/$E/results/side-probe-inputs/ root@<host>:/workspace/mesh/inputs/
    ssh -p <port> root@<host> 'umask 077; cat > /dev/shm/hft' < ~/.cache/huggingface/token

The Hugging Face token lies in memory only, for the six scenes' files (gated), and is deleted once GN0's downloads end, whether they succeed or not. WNM-3D's converter needs pandas, which GN0's environment lacks; `video.sh` adds pandas 2.3.3 after the videos are rendered.

## 3. Set-up and run, on the machine

    cd /workspace/mesh && B=repo/hear-lab/experiments/2026-12-05-audio-into-wnm3d/src
    nohup bash $B/mesh_check_blocks/setup.sh side-probe-v1 "test_side_starts test_stopc_paths test_stopc_noise" > setup.log 2>&1 < /dev/null &
    # when out/SETUP_DONE is there:
    nohup bash $B/side_probe_blocks/run.sh <COMMIT> <N> <STOP_AT> > run.log 2>&1 < /dev/null &

A few minutes in, `uptime` must show the cores busy. The order: GN0's environment builds in the background while the sound is rendered; then the host check (`out/SOUND_DONE`); then the video check, whose failure does not touch the sound.

- **`RUN_FAILED` without `SOUND_DONE`:** the sound, its host check (`host.json` says "passes": false) or the start of the script failed; the sound is not read. With `SOUND_DONE` beside it, only the last step (manifest or a copy) failed and the sound is good. Either way copy off, destroy, back to hear-planning. Every ending of `run.sh` leaves `WORK_DONE` or `RUN_FAILED` and deletes the token; the timer stops the machine 20 minutes after either.
- **The video check fails or does not run** (`steps.log` says which): the sound stays valid. Copy off, destroy, back to hear-planning. No second try on this rental, no switch to (ii).

## 4. Copy off, check, destroy

    ssh -p <port> root@<host> 'touch /workspace/mesh/out/COPYING; ls /dev/shm/hft 2>/dev/null && echo TOKEN STILL THERE'
    rsync -a -e "ssh -p <port>" root@<host>:/workspace/mesh/out/side-probe-v1/ <MAIN>/$E/results/side-probe-v1/
    rsync -a -e "ssh -p <port>" root@<host>:/workspace/mesh/setup.log root@<host>:/workspace/mesh/run.log <MAIN>/$E/results/side-probe-v1-logs/
    <PY> <CODE>/$S2/src/make_manifest.py <MAIN>/$E/results/side-probe-v1 --check && echo y | vastai destroy instance <ID>

The destroy runs only after "manifest OK". The videos stay behind (made from InteriorGS). Then `vastai show instances` must be empty, and the rental gets its row in `../../compute/vastai-rentals.csv`.

## 5. The reading, on the Mac

    <PY> side_probe.py features --run <MAIN>/$E/results/side-probe-v1 --inputs <MAIN>/$E/results/side-probe-inputs --out <MAIN>/$E/results/side-probe-features --workers 8
    <PY> side_probe.py read --run <MAIN>/$E/results/side-probe-v1 --inputs <MAIN>/$E/results/side-probe-inputs --out <MAIN>/$E/results/side-probe-features
    <PY> side_probe.py features --run <MAIN>/$E/results/side-probe-v1 --inputs <MAIN>/$E/results/side-probe-inputs --out <MAIN>/$E/results/side-probe-features-clean --workers 8 --clean
    <PY> side_probe.py read --run <MAIN>/$E/results/side-probe-v1 --inputs <MAIN>/$E/results/side-probe-inputs --out <MAIN>/$E/results/side-probe-features-clean
    <PY> side_gate.py --results <MAIN>/$E/results --starts <MAIN>/$E/results/side-probe-inputs/starts.jsonl --set development --most 4 --scenes 93 70 55 --windows <MAIN>/$E/results/side-probe-v1/windows/repaired-r500-d1/windows.jsonl --steps-out <local>/gate-steps.jsonl --out <local>/gate-audible.json

The first two are the reading: with the hiss, by the merged rule. The next two are the same without the hiss, reported beside, no bar. The last counts the gate's audible steps (limits 205 and 55).

Committed: `read.json`, `host.json`, `video_check.json` (no ids), `env/`, `manifest.sha256`.

## 6. Time and cost (`speculative`, from measured seconds)

The sound: 63,398 steps of the walks and 6,348 of the 60 old episodes. A step with its part of the loading took 0.118 core-seconds in mesh-check-v1, so about 2.3 core-hours: 10 to 20 minutes on 16 cores, as much again for the clips. GN0's environment took 37 minutes on train-fs1's machine and runs beside it. Boot, upload and audio set-up 0.4 h, the video check 0.2 h, the copy of about 5 GB 0.3 h. **About 1.8 h, the stop at 3.5 h.** Disk: the impulse responses need about 40 GB until the clips are made.
