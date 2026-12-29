# train-side: the training on the walks beside the routes, and its gate

One rental of a large machine that only trains and then reads the gate on the development walks. The driving test is a rental of its own (`RUN-side-loop.md`). Sound, features and converted videos all come from the Mac (side-data-v1), so nothing is rendered or encoded here. Plan: PLAN amendments "2026-12-26: the source beside or behind" and "2026-12-26: the gate on the development walks". Values: `config-train-side.yaml` and `config-side-gate.yaml`. Code: `src/side_train_blocks/` on top of the earlier trainings' blocks (CODE.md, "Training on the walks beside the routes").

**Approved by the owner on 2026-12-28** (their words: PLAN, the amendment of that day): one A100 SXM4 80 GB in Poland at about 1.27 USD an hour, the stop at 23 h, at most 31 USD. One rental, one try: nothing starts the training a second time, and a second try is a new decision of the owner's. **Used on 2026-12-28/29:** trained, gate passed, destroyed (LOG 2026-12-29).

On the Mac: `X=hear-lab/experiments`, `E=$X/2026-12-05-audio-into-wnm3d`, `S2=$X/2026-11-26-step2-audio-check`, `<MAIN>` the main checkout, `<COMMIT>` the merged commit, `<CODE>` a detached worktree at it, `<PY>` /opt/homebrew/bin/python3.11, `<ID>` `<host>` `<port>` the instance. On the machine: `O=/workspace/tr/out/train-side`, `R=/workspace/tr/repo/$E`. Set `X`, `E`, `S2`, `O` and `R` in the Mac's shell first. Indented lines are commands.

## 0. What must be there first (Mac, free)

1. side-data-v1 is copied off and checked (RUN-side-data.md section 4, its `labels_check.json` says `passes`), and the owner has looked at the ten walks and said yes to them.
2. The gate's audible steps are counted against the limits, 205 steps and 55 rooms, and the count stands in the PLAN before the training: 461 steps in 131 rooms (`verified`, side-probe-v1, LOG 2026-12-26).
3. The id lists, which are not in the repo, are made again and must be the committed ones:

       cd <CODE>/$E/src && <PY> side_train.py split --lists <MAIN>/$E/results/side-data-v1/lists --out <MAIN>/$E/results/train-split-side-v1-local
       cp <MAIN>/$E/results/train-split-side-v1-local/*.txt <CODE>/$E/results/train-split-side-v1/
       cd <CODE>/$E/results/train-split-side-v1 && shasum -a 256 -c manifest.sha256

4. The feature statistics of the new store:

       cd <CODE>/$E/src && <PY> side_train.py stats --config ../config-train-side.yaml --data <MAIN>/$E/results/side-data-v1

   It writes `src/train_feature_stats_side.json` and prints its sha256, which goes to `splits.side.stats_sha256`.
5. The owner's stop goes to `machine.stop_hours`. Both values and the statistics file are committed and merged; that commit is `<COMMIT>`. While a value is pending, `timer.sh` and the chain refuse to start.
6. In a fresh `<CODE>` at `<COMMIT>`, with the lists of point 3 copied in again:

       cd <CODE>/$E/src && <PY> -m unittest test_side_train test_side_data test_train_blocks test_targeted test_train_fs1 test_dagger test_side_loop test_stope
       <PY> stopa_measure.py keys-check --data-root <MAIN>/$E/results/side-data-v1/lerobot/train --ids <CODE>/$E/results/train-split-side-v1/train_ids.txt --out <MAIN>/$E/results/train-split-side-v1-local/keys_check.json
       ls <MAIN>/$E/results/side-data-v1/lerobot/train/meta/interiorgs_nav_stats.json

   `keys-check` must say 748 converted, none missing. The last line must find no such file.

## 1. Machine

As train-fs1's: one A100 SXM4 80 GB, at least 32 cores, at least 64 GB RAM, CUDA 12.9 or newer in the driver, reliability at least 0.99, 200 GB disk, in Poland and at most 1.28 USD an hour with the disk, so that 23 h and the traffic stay under 31 USD (the price is searched again right before the create), image `nvidia/cuda:12.9.1-devel-ubuntu22.04`. `vastai show user` must say HEAR Lab. The first three lines must print a number of hours and 2700 before anything bills:

    HOURS=$(<PY> <CODE>/$E/src/stopa_measure.py value --config <CODE>/$E/config-train-side.yaml --key machine.stop_hours)
    GRACE_S=$(( $(<PY> <CODE>/$E/src/stopa_measure.py value --config <CODE>/$E/config-train-side.yaml --key machine.grace_after_done_min) * 60 ))
    echo $HOURS $GRACE_S
    vastai create instance <OFFER> --image nvidia/cuda:12.9.1-devel-ubuntu22.04 --disk 200 --ssh --direct
    CREATED=$(date +%s)
    vastai attach ssh <ID> "$(cat ~/.ssh/id_ed25519.pub)"

## 2. The stop timer first

    ssh -p <port> root@<host> mkdir -p /workspace/tr/repo
    git -C <CODE> archive <COMMIT> $E/src/train_blocks | ssh -p <port> root@<host> 'tar -x -C /workspace/tr/repo'
    ssh -p <port> root@<host> bash $R/src/train_blocks/timer.sh train-side $CREATED $HOURS $GRACE_S

It must say "timer armed". If it fails, destroy the instance at once. Nothing else goes up before it.

## 3. Upload and start

The code, the lists, the gate's steps, the token (in memory only; the set-up deletes it after its downloads), then the chain:

    git -C <CODE> archive <COMMIT> hear-lab/src $E $S2 $X/2026-11-21-rung1-wnm3d-baseline $X/2026-12-03-encoder-check $X/2026-11-29-midasheng-spatial-bringup $X/2026-11-29-scene-generator $X/2026-12-01-scored-run-10s $X/2026-11-20-route-a-checks | ssh -p <port> root@<host> 'tar -x -C /workspace/tr/repo'
    ssh -p <port> root@<host> "echo <COMMIT> > /workspace/tr/commit; mkdir -p $R/results/side-data-v1 $R/results/side-gate-v1"
    rsync -av --include '*.txt' --exclude '*' -e "ssh -p <port>" <CODE>/$E/results/train-split-side-v1/ root@<host>:$R/results/train-split-side-v1/
    rsync -av -e "ssh -p <port>" <MAIN>/$E/results/side-gate-v1/steps.jsonl root@<host>:$R/results/side-gate-v1/
    ssh -p <port> root@<host> 'umask 077 && cat > /dev/shm/hft' < ~/.cache/huggingface/token
    ssh -p <port> root@<host> "nohup bash $R/src/side_train_blocks/main.sh >> $O/blocks/main.log 2>&1 < /dev/null &"

While it sets itself up, the store, the converted data and the lists, about 3.3 GB (RUN-side-data.md section 5), in one command, so that the marker the chain waits for cannot be forgotten:

    rsync -a --partial -e "ssh -p <port>" <MAIN>/$E/results/side-data-v1/store <MAIN>/$E/results/side-data-v1/lerobot <MAIN>/$E/results/side-data-v1/lists <MAIN>/$E/results/side-data-v1/manifest.sha256 root@<host>:$R/results/side-data-v1/ && ssh -p <port> root@<host> touch /workspace/tr/UPLOAD_DONE

The chain waits for that marker for 150 min (`machine.upload_wait_min`; the slow case in section 6 is 110), counted from the end of the set-up; then it ends with `SETUP_FAILED` and the timer stops the machine after the grace. If the rsync breaks off, run the same line again: it goes on with what is missing. If the wait has already ended, put `COPYING` there, finish the upload, then remove `SETUP_FAILED` and `COPYING` and start `main.sh setup_check` with the start line above. The guard still decides whether the training fits.

One chain at a time: a second start of `main.sh` while one runs is refused and changes nothing. An ordinary kill of `main.sh` ends its block too, writes `RUN_FAILED` and the manifest and removes the lock. If `/workspace/tr/chain.lock` is left (a hard kill, or the machine stopped), end what is left and remove the lock with `ssh -p <port> root@<host> bash $R/src/train_blocks/chain_stop.sh`, never by hand; `nvidia-smi` must then show no process.

**Checked where:** on this machine, every uploaded file by its hash, and every episode's length against its sound. Not again here: poses and labels. The data machine compared the rendered places and headings of all walks with the walk, and the routes' poses with stop D's (`video_check.json`, `poses_check.json`); the Mac compared the converted labels of all 1,090, places and headings, with the converter's rule (`labels_check.json`, section 0). The hashes tie what is here to what was checked there. On the routes the released converter's places are not exactly the video's: 0.04 m apart at the largest in the median route, 0.47 m in the worst (`verified` on the inputs, Mac, 2026-12-26). That is the release's own recipe and was so in train-fs1; on the walks they agree within 0.01 mm.

**Still downloaded on the machine:** Miniforge, the CUDA toolkit and WNM-3D's Python packages, WNM-3D's code, and its checkpoints, about 52 GB (stage 3 release, two Wan files, the T5 tokenizer, VGGT-Omega; sizes in RUN-train.md, from stop A). **Left out:** GN0 and its environment, the rooms, the released routes' table, the sound engine and MiDasheng.

## 4. What happens, and where it can end

| Block | What it does | A miss | What it costs by then |
|---|---|---|---|
| start | no value pending in the two configs | `RUN_FAILED`, nothing begun, the token deleted | a few minutes and the grace |
| `setup` | the one environment and the checkpoints; the token deleted | `SETUP_FAILED` | under 1 h |
| `setup_check` | waits for the upload; every uploaded file and the lists by hash; the unit tests with the machine's torch | `SETUP_FAILED`; also if the upload has not arrived after 150 min | about 1 h; without the upload about 4 h with the grace |
| `inputs` | the run's name; the gate's list by hash; every training walk and route converted once, none more, each as long as its sound; the same for the held-out (without the sound) and development folders; a held-out episode with its own instruction, which `instr_post` needs; no saved action statistics in the training folder; the overrides, read back from the composed configuration | `RUN_FAILED` | about 1 h |
| `recheck` | zero-init, batch 12 fits, the timed steps, the overfit on 8 episodes | `RECHECK_FAILED` | about 3 h |
| `instr_pre` | the instruction and the statistics' limit in every configuration so far | `RUN_FAILED` | about 3 h |
| `guard` | 2,200 steps at this machine's timed median + 20 min overrun + the gate's 50 min + 30 min reserve fit before the stop | no training: `ENDED`, then `finish` and `WORK_DONE` | about 3 h |
| `train` | the training, once | `RUN_FAILED` | up to the whole training |
| `instr_post` | the instruction as saved with the weights | `RUN_FAILED` | the whole training |
| `trained` | half walks and half routes in every batch, afresh in every pass; the action statistics from all 748 | `RUN_FAILED` | the whole training |
| `aside` | the weights and their files listed by hash and made read-only | `RUN_FAILED` | the whole training |
| `gate` | the losses on the development walks and their reading | goes on: `gate.json` says PASS, MISS, UNREADABLE or NOT READ | nothing more is spent |
| `finish` | the manifest, `WORK_DONE` | `RUN_FAILED` | |

The hours are sums from section 6 (`speculative`); the money is in "The price" there. The gate's 50 min and the reserve come from `config-side-gate.yaml`.

- **Before the training** every miss ends the run, so the training is not paid for.
- **The gate:** only reading 5 lets the driving test be asked for by default. After a miss, or if it is unreadable or was not read, no driving test is asked for by default; the owner gets the result the same day and may still ask for it. The weights are kept in every case.
- **The guard counts with the timed median and 20 min on top.** train-fs1's training took 905 min where its timed median said 893 (24.34 s a step; its `steps.log`, `verified`). If it runs over by more, the gate's own guard may find too little time left: "GATE NOT READ".
- **A failure in `train`, `instr_post`, `trained` or `aside`:** copy off with the weights if there are any, then to hear-planning before the destroy.
- The timer stops the machine 45 min after `WORK_DONE` or a failure, unless `COPYING` is there, and at the stop in any case.

## 5. While it runs, copy off, check, destroy

One look a few minutes into the set-up, the re-checks and the training: `nvidia-smi`, `$O/steps.log`, `$O/blocks/<block>.log`. The training block checks the GPU's use itself. A download the Hub refuses is tried again up to 12 times, 5.5 min apart.

From `ASIDE_DONE` on, also while the gate still runs, **the weights first**, about 1.25 GB (RUN-train.md):

    ssh -p <port> root@<host> "touch $O/COPYING; ls /dev/shm/hft 2>/dev/null && echo TOKEN STILL THERE"
    mkdir -p <MAIN>/$E/results/train-side/runs/train <MAIN>/$E/results/train-side/env
    rsync -av --partial -e "ssh -p <port>" root@<host>:$O/runs/train/model.safetensors <MAIN>/$E/results/train-side/runs/train/
    rsync -av -e "ssh -p <port>" root@<host>:$O/env/weights.sha256 <MAIN>/$E/results/train-side/env/
    cd <MAIN>/$E/results/train-side && grep ' runs/train/model.safetensors$' env/weights.sha256 | shasum -a 256 -c

It must say "OK". After `WORK_DONE` or a failure's marker, the chain writes the manifest as its last act and then removes its lock; `ssh -p <port> root@<host> ls -d /workspace/tr/chain.lock` must find nothing. If the lock is there, look again after a minute; only if it stays and no `main.sh` runs any more, `chain_stop.sh` (section 3). Then `touch $O/COPYING` as above if it is not there yet, and the rest, small next to the weights (train-fs1's whole copy was 1.27 GB with its weights, LOG 2026-12-14):

    rsync -av --include 'runs/train/model.safetensors' --exclude '*.safetensors' --exclude 'global_step*' -e "ssh -p <port>" root@<host>:$O/ <MAIN>/$E/results/train-side/
    cd <CODE>/$E/src && <PY> side_train.py copied --run <MAIN>/$E/results/train-side && echo y | vastai destroy instance <ID>
    vastai show instances

Then the reading beside the gate, without a bar and with no decision on it (PLAN 2026-12-28), if the gate was read:

    cd <CODE>/$E/src && <PY> side_gate_beside.py read --losses <MAIN>/$E/results/train-side/targeted/losses.jsonl --listed <MAIN>/$E/results/side-gate-v1/steps_not_past.jsonl --config ../config-side-gate.yaml --out <MAIN>/$E/results/train-side/targeted/beside.json

The destroy runs only after "COPIED OFF with the trained weights": every file of the manifest is there and unchanged but the intermediate weights, and the weights and their files are the ones the training wrote. After an end without weights set aside, `copied` refuses; add `--no-weights`, once `ENDED` or the failure's marker has been read. The rest of the check stays the same, after a failed block too. If it names a `..._FAILED` file as not listed, that marker came with an earlier copy and is no longer on the machine: remove it on the Mac and check again. `vastai show instances` must be empty, and the rental gets its row in `../../compute/vastai-rentals.csv`.

**Never in the repo:** the lists, the store, the converted data, the weights and the losses, which name episodes. To commit after a look for ids, keys and home paths: `gate.json`, `trained.json`, `fits.json`, `composed.json`, `guard.txt`.

## 6. Time and cost

| Part | Minutes | From |
|---|---|---|
| boot, set-up, its checks | 49 | train-fs1 with two environments (LOG 2026-12-14); one here (`speculative`) |
| the upload, 3.3 GB, beside it | 31 to 110 | 1.75 and 0.5 MB/s on earlier machines (RUN-side-data.md section 6), scaled (`speculative`) |
| `inputs` | 5 | not timed, a guess (`speculative`) |
| `recheck` | 108 | train-fs1 (LOG 2026-12-14) |
| `instr_pre`, `guard` | 2 | train-fs1's checks took seconds; rounded up (`speculative`) |
| `train`, 2,200 steps | 905 | train-fs1, 24.3 s a step; train-v1's timed 21.83 s would give 800 (`speculative` here) |
| `instr_post`, `trained`, `aside` | 2 | as `instr_pre` (`speculative`) |
| `gate` | 50 | the PLAN's budget, from train-v1's 2.5 s a scored step (`speculative`) |
| `finish`, copy-off | 10 | side-probe-v1: 4.7 GB in 9 min (LOG 2026-12-26); rounded up |
| **Together** | **1,131, about 19 h**, or up to about 1,190 with the slow upload | `speculative` |

**The stop is 23 h after the create** (the owner, 2026-12-28). With these times the guard is reached about 2.7 h after the create, or 3.8 h with the slow upload, and needs 993 min (893 at the timed median + 20 + 50 + 30) from there: a stop under about 19.3 h, or 20.3 h, ends the run without a training. A slower machine needs more: each second a step adds 37 min.

**The price** (the owner's yes, 2026-12-28): one A100 SXM4 80 GB in Poland at about 1.27 USD an hour with 200 GB of disk, 13.65 USD per TB of traffic, about 17 to 20 h, 23 to 27 USD expected (`speculative`), **at most 31 USD**: 23 h take 29.2, which leaves 1.8 for traffic, of which 1.05 to 1.40 is expected (`speculative`, from the 77 to 101 GB of earlier runs). The timer stops the machine; its disk bills about 0.10 USD an hour (0.0963 on this provider's machine for eval-fs1-r3, `../../compute/vastai-rentals.csv`) until the destroy, so the copy-off follows at once. For comparison, train-fs1's machine cost 1.042 USD an hour with 200 GB of disk (LOG 2026-12-14). The quote names the gate as its own item, tells the owner that it is read in the development rooms, and adds the traffic: about 52 GB of checkpoints and the environments, whose size was not measured. The disk: train-fs1's 200 GB held one environment and the 462 rooms' videos more than is needed here.
