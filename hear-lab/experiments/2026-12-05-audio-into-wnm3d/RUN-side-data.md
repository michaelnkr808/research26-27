# side-data-v1: all sound, features and videos for the training with the source beside or behind

One small rental that makes everything the training reads, so that the large machine only trains. It renders the two-ear sound of train-fs1's 462 routes on the repaired mesh, makes the videos of these routes and of our 628 walks, and turns the sound of all 1,090 (with the hiss) into MiDasheng's tokens and the level-and-phase features. The walks' sound is side-probe-v1's, uploaded, not made again: the probe's GO was read on it. Plan: PLAN amendment "2026-12-26: the source beside or behind", items 4 and 5. Values: `config-side-data.yaml`. Code: `src/side_data.py`, `src/side_data_blocks/`; the timer and the audio set-up are mesh-check-v1's, GN0's set-up train-fs1's, the encoder's set-up the driving test's.

**Not approved.** The owner says yes to this rental in the experiment window before anything is rented.

On the Mac: `X=hear-lab/experiments`, `E=$X/2026-12-05-audio-into-wnm3d`, `S2=$X/2026-11-26-step2-audio-check`, `<MAIN>` the main checkout, `<COMMIT>` the merged commit, `<CODE>` a detached worktree at it, `<PY>` /opt/homebrew/bin/python3.11, `<ID>` `<host>` `<port>` the instance, `<STOP_AT>` its creation time + 10 h in Unix seconds (earlier on a dearer machine, section 6), `<N>` its effective cores minus 1. Indented lines are commands.

## 0. On the Mac, free

    cd <CODE>/$E/src && <PY> -m unittest test_side_data test_side_starts test_train_data test_train_blocks test_dagger
    <PY> side_data.py inputs --results <MAIN>/$E/results --check3 <check3_full> --out-dir <MAIN>/$E/results/side-data-inputs
    cd <MAIN>/$E/results/side-probe-v1/windows/repaired-r500-d1/clips && shasum -a 256 -c --quiet <MAIN>/$E/results/side-data-inputs/walks/clips.sha256

`inputs` must say 377, 85, 371, 77 and 180 ids, 476 to render and 203 scenes. Its folder holds ids and scenes and stays local.

## 1. Machine

x86-64, one NVIDIA GPU with at least 12 GB (30 or 40 series, or an RTX A card; CUDA 12.4 or newer in the driver; not the 50 series), at least 16 effective cores, 48 GB RAM, 200 GB disk, reliability at least 0.98, image `nvidia/cuda:12.4.1-devel-ubuntu22.04`. `vastai show user` must say HEAR Lab.

    vastai create instance <OFFER> --image nvidia/cuda:12.4.1-devel-ubuntu22.04 --disk 200 --ssh --direct
    vastai attach ssh <ID> "$(cat ~/.ssh/id_ed25519.pub)"

## 2. The stop timer first, then the upload

    ssh -p <port> root@<host> 'mkdir -p /workspace/mesh/out /workspace/mesh/repo /workspace/mesh/inputs /workspace/mesh/walk-sound/windows/repaired-r500-d1/clips'
    scp -P <port> <CODE>/$E/src/mesh_check_blocks/timer.sh root@<host>:/workspace/mesh/

On the machine:

    cd /workspace/mesh
    [ -n "${CONTAINER_ID:-}" ] || export $(tr '\0' '\n' < /proc/1/environ | grep -E '^CONTAINER_(ID|API_KEY)=' | xargs)
    apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y python3-venv curl rsync
    python3 -m venv vastcli && vastcli/bin/pip install -q vastai==1.11.0
    vastcli/bin/vastai show instance $CONTAINER_ID --api-key $CONTAINER_API_KEY > /dev/null && echo "key works"
    nohup bash timer.sh <STOP_AT> 1200 > timer.out 2>&1 &
    sleep 2; pgrep -f timer.sh && echo "timer running"

If a line fails, destroy the instance. Then from the Mac:

    git -C <CODE> archive <COMMIT> hear-lab/src $E $S2 $X/2026-12-03-encoder-check $X/2026-11-29-scene-generator $X/2026-11-29-midasheng-spatial-bringup $X/2026-12-01-scored-run-10s/clips.yaml $X/2026-11-20-route-a-checks/src | ssh -p <port> root@<host> 'tar -x -C /workspace/mesh/repo'
    rsync -a -e "ssh -p <port>" <MAIN>/$E/results/side-data-inputs/ root@<host>:/workspace/mesh/inputs/

The walks' sound goes up in a second window while the machine sets itself up:

    rsync -a --partial --files-from=<MAIN>/$E/results/side-data-inputs/walks/clips.txt -e "ssh -p <port>" <MAIN>/$E/results/side-probe-v1/windows/repaired-r500-d1/clips/ root@<host>:/workspace/mesh/walk-sound/windows/repaired-r500-d1/clips/
    ssh -p <port> root@<host> 'cd /workspace/mesh/walk-sound/windows/repaired-r500-d1 && cp /workspace/mesh/inputs/walks/windows.jsonl . && cd clips && sha256sum -c --quiet /workspace/mesh/inputs/walks/clips.sha256 && touch /workspace/mesh/walk-sound/UPLOADED'

Without `UPLOADED` the features wait, until the stop.

## 3. Set-up and run, on the machine

    cd /workspace/mesh && B=repo/hear-lab/experiments/2026-12-05-audio-into-wnm3d/src
    nohup bash $B/mesh_check_blocks/setup.sh side-data-v1 "test_side_starts test_stopc_paths test_stopc_noise" > setup.log 2>&1 < /dev/null &

When `out/SETUP_DONE` is there, the token goes up from the Mac. It lies in memory only, for the room files (gated), and is deleted once they are there, or when the run ends in any way:

    ssh -p <port> root@<host> 'umask 077; cat > /dev/shm/hft' < ~/.cache/huggingface/token

Then on the machine:

    nohup bash $B/side_data_blocks/run.sh <COMMIT> <N> <STOP_AT> > run.log 2>&1 < /dev/null &

A few minutes in, `uptime` must show the cores busy; when `tr/out/side-data-v1/features.log` says "the encoder's tokens", `nvidia-smi` the GPU. The order: the videos and the encoder's set-up run beside the routes' sound; the sound's host check; then the features, once the videos have ended.

What is checked on the machine, each stopping the part it belongs to:
- the sound of the 60 known episodes against mesh-check-v1's (`host.json`);
- the routes' camera poses against stop D's kept ones (`poses_check.json`): every value equal, but for the angle between heading and travel, a diagnostic computed from the poses, which may differ by 0.00001 degrees between CPUs;
- all 628 walks: every pose has its frame, positions and headings follow the walk, the converted labels its places, and a route sent through our override gives the released collector's own video (`video_check.json`);
- every id converted once (`keys_check_*.json`);
- MiDasheng's tokens for two of stop D's clips, without the hiss, against the tokens stop D kept (`encoder_check.json`). The limit, 1 % of a window's token length, is ours. In stop D's kept tokens two neighbouring windows differ by 10 to 13 % at the median and the ears exchanged by 20 to 25 % (`verified`, LOG entry of this build);
- the time: the same run gives the seconds per window on this card; if all windows with a tenth added do not fit before the copy, the encoder does not begin (`encoder_time.json`);
- every id in the store, with as many windows as its video has frames (`data_check.json`).

How it can end:
- **`WORK_DONE`:** everything passed.
- **`RUN_FAILED` without `SOUND_DONE`:** the sound or its host check failed; everything was stopped.
- **`RUN_FAILED` with `VIDEO_FAILED` or `FEATURES_FAILED`:** that part failed (`env/blocks/video.log`, `encoder.log`, `features.log`); the other was still finished and is good.

After any failure: copy off, destroy, back to hear-planning. No second try on this rental. `SETUP_FAILED` comes before the token is on the machine; every ending of `run.sh` deletes it. The timer stops the machine 20 minutes after any of the three, or at `<STOP_AT>`. A download the Hub refuses is tried again up to 12 times, 5.5 minutes apart.

## 4. Copy off, check, destroy

    ssh -p <port> root@<host> 'touch /workspace/mesh/out/COPYING; ls /dev/shm/hft 2>/dev/null && echo TOKEN STILL THERE'
    mkdir -p <MAIN>/$E/results/side-data-v1/videos <MAIN>/$E/results/side-data-v1-logs

**The ten walks for the owner to look at** (both sides, beside and behind, all seven angles), first and on their own:

    rsync -a --files-from=<MAIN>/$E/results/side-data-inputs/look.txt -e "ssh -p <port>" root@<host>:/workspace/mesh/out/side-data-v1/videos/ <MAIN>/$E/results/side-data-v1/videos/
    cd <CODE>/$E/src && <PY> side_data.py look --inputs <MAIN>/$E/results/side-data-inputs --run <MAIN>/$E/results/side-data-v1 --clips <MAIN>/$E/results/side-probe-v1/windows/repaired-r500-d1/clips --out <MAIN>/$E/results/side-look-v1

It must end with "LOOK OK: 10 walks play": every walk is there, decodes to its last frame and has its two-ear sound, with the hiss, as long as the picture. Then everything else, about 7 GB (the store, the converted data, the raw videos, the routes' sound, the checks):

    rsync -a -e "ssh -p <port>" root@<host>:/workspace/mesh/out/side-data-v1/ <MAIN>/$E/results/side-data-v1/
    rsync -a -e "ssh -p <port>" root@<host>:/workspace/mesh/setup.log root@<host>:/workspace/mesh/run.log <MAIN>/$E/results/side-data-v1-logs/
    <PY> <CODE>/$S2/src/make_manifest.py <MAIN>/$E/results/side-data-v1 --check && <PY> -c "import json; assert json.load(open('<MAIN>/$E/results/side-look-v1/look.json'))['passes']" && echo y | vastai destroy instance <ID>

The destroy runs only after "manifest OK" and the ten walks' check. After a failed video part there are no ten walks: then ask hear-planning before the destroy. Then `vastai show instances` must be empty, and the rental gets its row in `../../compute/vastai-rentals.csv`.

After the destroy, on the Mac and free, the converted labels of all 1,090, places and headings, against what WNM-3D's converter must write for each path (its functions rebuilt in `src/teacher_turns.py`; limits 1 mm and 0.1 degrees, the video check's):

    cd <CODE>/$E/src && <PY> side_data.py labels --inputs <MAIN>/$E/results/side-data-inputs --run <MAIN>/$E/results/side-data-v1 --out <MAIN>/$E/results/side-look-v1/labels_check.json

It must say `"passes": true` before the training is quoted; else back to hear-planning.

**Never in the repo:** the videos, the ten walks, the store, the converted data and every list with ids or scenes. InteriorGS's terms forbid passing its rooms on. Committed: from `side-look-v1/`, `labels_check.json` and `poses_check_angle.json` (the first run's routes with `stopa_measure.py poses-check` of #286, on the Mac); from `side-data-v1/`, `host.json`, `video_check.json`, `encoder_check.json`, `encoder_time.json`, `data_check.json`, `env/*.txt`, after a look for ids, keys and home paths. The manifest names every id and stays local.

## 5. What the training reads from it

`store/<id>.npz` (1,090: tokens, tokens_swapped, feats, feats_swapped, one row per kept frame) and `lerobot/{train,heldout,development}` (748, 162 and 180 episodes), with the lists in `lists/`. To the large machine go the store and the converted data, about 3.3 GB.

## 6. Time and cost

| Part | Hours | From |
|---|---|---|
| boot, upload of code, audio set-up | 0.2 | side-probe-v1 (`verified`) |
| the walks' sound from the Mac, 4.2 GB, beside the next lines | 0.7 to 2.3 | 1.75 MB/s (LOG) and 0.5 MB/s (scored-run-10s LOG) on earlier machines (`verified`) |
| routes' sound, beside the next line | 0.5 on 32 cores, 1 on 16 | side-probe-v1: 688 episodes in 40 min on 32 cores (`verified`), scaled |
| GN0's set-up with 203 rooms, videos of 1,090, converter | 2 to 2.5 | set-up 37 to 40 min, 462 routes (49,676 frames) in 31 min on train-fs1's machine (`verified`); 113,074 frames and 203 rooms scaled (`speculative`) |
| level and phase | 0.1 to 0.2 | 9 min with 8 processes on the Mac, all 38,060 windows (`verified`) |
| MiDasheng's tokens, 76,120 inputs | 1.2 to 3.7 | 0.058 s each on stop D's A100 (`verified`); **no timing on a small card**, up to three times slower assumed (`speculative`) |
| copy off, about 7 GB | 0.3 | side-probe-v1: 4.7 GB in 9 min (`verified`) |

**About 4 to 7 h, the stop at 10 h.** Downloads about 55 GB (the encoder's 33.5 GB, the rooms about 8 GB, two environments). **At most 0.32 USD an hour with 200 GB of disk, and at most 3.50 USD in all, traffic included.** If 10 h at the machine's price plus its traffic come to more, the stop is earlier: `<STOP_AT>` = creation + (3.50 - traffic) / price hours. Quoted 2026-12-26: an RTX 4080 with 32 cores at 0.279 USD an hour and about 0.27 USD of traffic, so about 1.40 to 2.20 USD. Search again just before renting.
