# side-probe-v1: the sound of the new starts, and a video check of our own walks

One small rental that does two things: renders the two-ear sound of the 693 walks of PLAN amendment "2026-12-26: the source beside or behind" (item 6), and sends six of the walks through GN0's video collector and WNM-3D's converter (item 5). Values: `config-side-probe.yaml`. Code: `src/side_walks.py`, `src/export_walks.py`, `src/side_probe_blocks/`; the timer and the audio set-up are mesh-check-v1's.

**Needs the owner's own yes in the experiment window on the quote.** One yes covers this one rental. **Not before:** the owner has answered about the floor maps (if yes: the walks are checked on them and drawn again first) and has chosen between (i) and (ii). The video check runs under both: the walks of the gate before the driving test turn on our own arcs either way.

On the Mac: `X=hear-lab/experiments`, `E=$X/2026-12-05-audio-into-wnm3d`, `S2=$X/2026-11-26-step2-audio-check`, `<MAIN>` the main checkout, `<COMMIT>` the merged commit, `<CODE>` a detached worktree at it, `<PY>` /opt/homebrew/bin/python3.11, `<ID>` `<host>` `<port>` the instance, `<STOP_AT>` its creation time + 3.5 h in Unix seconds, `<N>` its effective cores minus 1. Indented lines are commands.

## 0. On the Mac, free

    cd <CODE>/$E/src && <PY> -m unittest test_side_starts test_mesh_check test_train_blocks
    <PY> side_walks.py inputs --results <MAIN>/$E/results --check3 <check3_full> --starts <MAIN>/$E/results/side-starts-v1.jsonl --out-dir <MAIN>/$E/results/side-probe-inputs

    <PY> side_walks.py perfect --results <MAIN>/$E/results --check3 <check3_full> --inputs <MAIN>/$E/results/side-probe-inputs --out <local>/perfect-video.json

The first prints the counts of `results/side-starts-v1/walks.json`. The folder holds scene files and ids and stays local. **The second must say 0 fail in both groups; otherwise the quote is not asked for.** After a new draw (floor maps) both files are committed anew, and so is the gate's: `side_walks.py inputs ... --beside` into a second folder, then `side_gate.py --results ... --starts <first>/starts.jsonl --beside <second>/starts.jsonl --set development --most 4 --scenes 93 70 55 --out gate-development.json` (without the last options but `--out gate.json` for the replaced held-out set). The amendment "the gate on the development walks" then gets a dated note with the new counts.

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

Committed: `read.json`, `host.json`, `video_check.json` (no ids), `env/`, `manifest.sha256`.

## 6. Time and cost (`speculative`, from measured seconds)

The sound: 71,822 steps of the walks and 6,348 of the 60 old episodes. A step with its part of the loading took 0.118 core-seconds in mesh-check-v1, so about 2.6 core-hours: 10 to 20 minutes on 16 cores, as much again for the clips. GN0's environment took 37 minutes on train-fs1's machine and runs beside it. Boot, upload and audio set-up 0.4 h, the video check 0.2 h, the copy of about 5 GB 0.3 h. **About 1.8 h, the stop at 3.5 h.** Disk: the impulse responses need about 40 GB until the clips are made.
