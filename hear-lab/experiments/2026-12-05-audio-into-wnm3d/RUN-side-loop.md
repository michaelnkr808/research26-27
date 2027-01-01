# side-test-v1: the capped driving test from our own starts, the test pass

The closed loop of PLAN amendment "2026-12-26: the source beside or behind" (items 7 to 9), read by the bar of "2026-12-25: heading after 2 m": every start is driven with ears intact, ears exchanged and audio off, until the robot has walked 2 m or answered 8 queries. Code: `src/side_loop.py`, `src/walk_cap.py`, `src/side_loop_blocks/passes.sh`; values: `config-eval-side.yaml`; the services, the client and the server are eval-fs1's.

**This sheet is the test pass's, the confirming reading, touched once** (PLAN "2026-12-30: the starts of the test pass are drawn"). **It has run (side-test-v1, LOG 2027-01-01) and the machine is destroyed; the yes below is used up and the test starts are not driven again.** Approved by the owner on 2026-12-31 for one rental (their words: PLAN "2026-12-31: the test pass is approved"): one A100 at no more than 1.30 USD/h with the 250 GB disk, at most 16 USD with traffic. The stop is 10.5 h after the create, under the 11 h they allowed, because the machine on offer has dearer traffic. A second rental needs its own quote and yes. `timer.sh` and the chain refuse to start while a value in `config-eval-side.yaml` is `pending`. Nothing in the code holds the cap in dollars: read the offer's download price before the create, copy off and destroy before the stop, and after a stop start nothing again if it would pass the cap. Going past it is the owner's word alone: ask them at once and tell hear-planning, because a stopped disk with the files on it still bills. Until all three passes have ended nobody looks at headings, stops or distances of any of them; hear-planning recounts the reading before the owner hears it.

The development drive ran with this sheet, these blocks and this config as they were at 59a24306 (#293): side-loop-v1, 10.299 USD, reading "passes" (LOG 2026-12-30). What has changed since: the starts and their number, the sound of the starts on the machine (block `starts`), the look at the inputs after each pass, the wait for the end, the time guard.

On the Mac: `X=hear-lab/experiments`, `E=$X/2026-12-05-audio-into-wnm3d`, `S2=$X/2026-11-26-step2-audio-check`, `<MAIN>` the main checkout, `<COMMIT>` the merged commit, `<CODE>` a detached worktree at it, `<PY>` /opt/homebrew/bin/python3.11, `<ID>` `<host>` `<port>` the instance. On the machine: `O=/workspace/tr/out/side-test-v1`, `R=/workspace/tr/repo/$E`. Set `X`, `E`, `S2`, `O` and `R` in the Mac's shell first. Indented lines are commands.

## 1. On the Mac, free

    cd <CODE>/$E/src && <PY> -m unittest test_side_loop test_side_loop_machine test_heading_2m test_closedloop_decode test_dagger_read test_stope test_eval_fs1 test_train_blocks test_side_starts test_side_floor
    <PY> side_loop_dryrun.py run --results <MAIN>/$E/results --check3 <check3_full> --inputs <MAIN>/$E/results/side-probe-inputs --n 24 --work <new local folder> --out <transcript>
    <PY> side_walks.py inputs --results <MAIN>/$E/results --check3 <check3_full> --starts <marked.jsonl of side_floor.py mark> --floor <MAIN>/$E/results/side-scenes-v1 --test --out-dir <MAIN>/$E/results/side-test-starts-v1
    <PY> side_loop_machine.py pack --config ../config-eval-side.yaml --starts <MAIN>/$E/results/side-test-starts-v1 --plumbing-ids <MAIN>/$E/results/eval-fs1-devset/dev_set_279.txt --out <MAIN>/$E/results/side-test-inputs-v1
    <PY> side_loop_machine_dryrun.py --main <MAIN> --out <transcript>

The third and fourth are done (2026-12-30; counts and hashes in the PLAN) and refuse to overwrite. The folder holds ids and stays local; the config names its manifest by hash. The first must end with OK, the two dry runs with DRY RUN PASSED. The last one walks the whole chain and every way it can end (`results/side-loop-dryrun/machine-dryrun-mac.txt`).

The owner's date stands in `plan_confirmed`, and the machine, disk, price and stop in `rental`; the merge that put them there is `<COMMIT>`.

## 2. The machine, the timer, the upload

One A100 SXM4 80 GB, at least 32 cores, reliability at least 0.99, CUDA 12.9 or newer, 250 GB disk, image `nvidia/cuda:12.9.1-devel-ubuntu22.04`. `vastai show user` must say HEAR Lab; the price is searched again right before the create. If the machine named in the config is gone, another one is taken only if 10.5 x its hourly price with the disk + 104.7 GB x its download price + 5.4 GB x its upload price is at most 16 USD; else another offer, or a shorter stop by a new commit, never under 9.4 h. The first three lines must print a number of hours and 2700 before anything bills:

    HOURS=$(<PY> <CODE>/$E/src/stopa_measure.py value --config <CODE>/$E/config-eval-side.yaml --key rental.stop_after_create_h)
    GRACE_S=$(( $(<PY> <CODE>/$E/src/stopa_measure.py value --config <CODE>/$E/config-eval-side.yaml --key rental.end_grace_min) * 60 ))
    echo $HOURS $GRACE_S
    vastai create instance <OFFER> --image nvidia/cuda:12.9.1-devel-ubuntu22.04 --disk 250 --ssh --direct
    CREATED=$(date +%s)
    vastai attach ssh <ID> "$(cat ~/.ssh/id_ed25519.pub)"

The stop timer goes first and must say "timer armed"; if it fails, destroy the instance at once:

    ssh -p <port> root@<host> mkdir -p /workspace/tr/repo
    git -C <CODE> archive <COMMIT> $E/src/train_blocks | ssh -p <port> root@<host> 'tar -x -C /workspace/tr/repo'
    ssh -p <port> root@<host> bash $R/src/train_blocks/timer.sh side-test-v1 $CREATED $HOURS $GRACE_S

Then the code, the packed folder (the set-up needs it for the rooms, `starts` for the sound), the small files of the host check, the telephone's recording (`loopenv` checks it), the token twice (in memory only; the two downloads delete one each) and the chain:

    git -C <CODE> archive <COMMIT> hear-lab/src $E $S2 $X/2026-11-21-rung1-wnm3d-baseline $X/2026-12-03-encoder-check $X/2026-11-29-midasheng-spatial-bringup $X/2026-11-29-scene-generator $X/2026-12-01-scored-run-10s $X/2026-11-20-route-a-checks | ssh -p <port> root@<host> 'tar -x -C /workspace/tr/repo'
    ssh -p <port> root@<host> "echo <COMMIT> > /workspace/tr/commit; mkdir -p /workspace/tr/inputs $R/results/train-side/runs/train/experiment_cfg"
    rsync -av -e "ssh -p <port>" <MAIN>/$E/results/side-test-inputs-v1 <MAIN>/$E/results/evalfs1-inputs root@<host>:$R/results/
    rsync -av -e "ssh -p <port>" <MAIN>/$S2/results/inputs/telephone.wav root@<host>:/workspace/tr/inputs/
    for t in hft hft2; do ssh -p <port> root@<host> "umask 077 && cat > /dev/shm/$t" < ~/.cache/huggingface/token; done
    ssh -p <port> root@<host> "nohup bash $R/src/side_loop_blocks/main.sh >> $O/blocks/main.log 2>&1 < /dev/null &"

While it sets itself up, the rest, about 1.3 GB, in one command:

    rsync -a --partial -e "ssh -p <port>" <MAIN>/$E/results/train-side/runs/train/model.safetensors <MAIN>/$E/results/train-side/runs/train/config.json root@<host>:$R/results/train-side/runs/train/ && rsync -a -e "ssh -p <port>" <MAIN>/$E/results/train-side/runs/train/experiment_cfg/metadata.json <MAIN>/$E/results/train-side/runs/train/experiment_cfg/conf.yaml root@<host>:$R/results/train-side/runs/train/experiment_cfg/ && ssh -p <port> root@<host> touch /workspace/tr/UPLOAD_DONE

The training's record and the features' statistics are in the repo and come with the code. The chain waits for `UPLOAD_DONE` for 90 min after the set-up (`rental.upload_wait_min`). Start this upload at once: with the stop at 10.5 h the time guard has about an hour to spare in all, so an upload that used all of the 90 minutes would cost the drive.

## 3. What happens, and where it can end

| Block | What it does | A miss |
|---|---|---|
| start | no value pending in the config | `RUN_FAILED`, nothing begun |
| `setup`, `loopenv` | the two environments, the checkpoints, the rooms of the 272 ids, the renderer and the encoder; the tokens deleted | `SETUP_FAILED` |
| `starts` | the packed folder by hash; the host renders the reference sound (else `HOST_MISMATCH`); all rooms build; the sound of the 262 walks (`rental.render_workers` processes); the audible starts, their list frozen by hash in `$O/starts/frozen.json` | `SETUP_FAILED`; more than 10 inaudible: `ENDED`, no model ran |
| `check` | waits for the upload; weights, config and the training's record agree, trained turn limits printed; the instruction; the release folder builds as in the training (else `CHECKPOINT_DIFFERS`); unit tests | `SETUP_FAILED` |
| `recheck` | the released model with and without our untrained audio parts on the 10 plumbing ids: every episode must be the same | `RECHECK_FAILED` |
| `plumbing` | the trained model on the same 10 ids; rules 1 to 3. Rule 4, early stops, is only written down | `ENDED`, no driving |
| `drive` | the time guard, the frozen list unchanged, then `passes.sh` | `ENDED`, nothing is read |
| `finish` | `OUTCOME` in `steps.log`, the manifest, `WORK_DONE` | `RUN_FAILED` |

**Starting again.** After `ENDED` a second start is refused. Only a late upload is started again without asking: put `COPYING` in `$O`, finish the upload, touch `UPLOAD_DONE`, remove `SETUP_FAILED` and `COPYING`, and start `main.sh check` with the start line above. With the stop at 10.5 h, `check` must be running again by 1.8 h after the create, or the time guard refuses the drive after the recheck and the plumbing pass are paid. After `ENDED` by `starts`, copy off `$O/starts-sound` and `$O/starts` with the rest, destroy, and go to hear-planning. Every other failure, a download the Hub still refuses after its 12 tries included, goes to hear-planning before anything is started again.

The timer stops the machine 45 min after `WORK_DONE` or a failure, unless `COPYING` is there, and at the stop in any case.

`passes.sh` drives the first 4 starts, checks them, then all starts intact, exchanged and off, each checked when it ends (exchanged and off also against the inputs of the intact pass, so that ears that were not exchanged end the run before the third pass), and reads the three together. Starts left out as inaudible keep their place in the drawn list, so the others hear the sound they would have heard. The client stops at a start that fails: that start is tried once more, and if it fails again it is set aside (`$O/drive/<condition>.aside`), the rest is driven on, and it is left out of all three conditions. Each try is one more load of the server.

| Exit | Meaning | What then |
|---|---|---|
| 0 | read | `$O/read.json`: the difference, the claim allowed by item 7, and beside it, without a bar, the parts, the angles, the first block, how the walks ended |
| 5 | the first 4 starts did not all end as written, more than 3 starts failed twice or more than 10 further tries were needed in a condition, or the client did not begin twice in a row | copy off, destroy, back to hear-planning |
| 6 | a check said no (`$O/drive/steps.log` names it), nothing is read | the same |
| 7 | after a full pass the others no longer fit before the stop | the same; the passes driven are kept but not read |

**What a check refuses:** a place or heading at the start other than the drawn one (0.05 m, 0.1 degrees); a first sound window that differs between the conditions before the ears are exchanged or the audio is switched off; a source on the other side; a mesh that is not the repaired one; a noise seed that is not 1140 or not logged; exchanged ears that gave the model the same as intact ones; audio that was on with "off" or off with the others; audio changed on its way to the server; frames or queries missing; an end that is not the cap's or one of the model's own.

**What the reading leads to** (PLAN 2026-12-25 item 6, 2026-12-29 point 3): it is the result, whatever it says; the test starts are not driven again. "Bar reached, heading not shown" and a miss with "few walks reach 2 m" go to the owner first. A run without a reading goes back to hear-planning.

## 4. While it runs, copy off, destroy

One look a few minutes into the set-up, the first pass and the drive: `nvidia-smi` (the GPU must be busy), `$O/steps.log`, `$O/blocks/<block>.log`; not `$O/drive/<condition>.json`, which counts how the walks ended, before the third pass is over. **The wait for the end** is started right after the chain and runs until the end, on the Mac:

    while :; do ssh -o ServerAliveInterval=30 -p <port> root@<host> bash $R/src/train_blocks/wait_end.sh /workspace/tr 540; RC=$?; [ $RC = 3 ] || break; done; echo "ended with $RC"

`wait_end.sh` looks for each of the four end markers by itself, prints the one it finds once the chain has written its manifest and removed its lock, and exits 0; it exits 3 after 540 s without one. Any other exit is a lost connection or a stopped machine: look at once, and start the wait again if the machine runs. A 0 means copy off now:

    ssh -p <port> root@<host> "touch $O/COPYING; ls /dev/shm/hft /dev/shm/hft2 2>/dev/null && echo TOKEN STILL THERE; ls -d /workspace/tr/chain.lock"
    rsync -av --exclude COPYING --exclude starts-sound -e "ssh -p <port>" root@<host>:$O/ <MAIN>/$E/results/side-test-v1/
    rsync -av --exclude COPYING -e "ssh -p <port>" root@<host>:$O/ <MAIN>/$E/results/side-test-v1/
    <PY> <CODE>/$S2/src/make_manifest.py <MAIN>/$E/results/side-test-v1 --check

The first copy brings the walks and the reading, so hear-planning's recount can begin, writing outside this folder until the manifest check has passed; the second adds the clips of the starts' sound (about 2 GB). The manifest covers both.

If the timer has already stopped the machine, the same folder comes off the stopped disk, without a restart: `vastai copy C.<ID>:$O/ local:<MAIN>/$E/results/side-test-v1/ -i ~/.ssh/id_ed25519`. Never with `--explain`, which prints the account's key.

`ls` must not find the lock and no token may be listed. The check must say "manifest OK", or name nothing but the timer's own log. Then, and not before:

    echo y | vastai destroy instance <ID>
    vastai show instances

## 5. Time (`speculative` where no run is named)

| Part | Hours | From |
|---|---|---|
| create to the environments done | 0.6 | side-loop-v1, 28 min, and 68 rooms more to download |
| the host check, the rooms, the sound of the starts | 0.2 | side-data-v1: 476 episodes in 9 min on 27 workers |
| the checks | 0.05 | side-loop-v1 |
| the recheck, R and Z0 | 0.6 | side-loop-v1, 36 min |
| the plumbing pass | 0.3 | side-loop-v1, 17 min |
| the drive, 4 starts, then 3 x 262 | 6.6 | side-loop-v1: 6 min, then 95, 88 and 86 min for 180 starts |
| copy-off | 0.25 | about 2 GB more than side-loop-v1: the clips of the starts' sound (computed) |
| **together** | **about 8.6** | |

**The stop must be later than that.** The drive is not begun unless 430 + 30 min are left (`schedule`), so with 1.75 h before it the stop must be at least 9.4 h after the create. It is 10.5 h.

## 6. Not covered on the Mac

The real simulator, encoder, server and model; the installs and downloads; a blocked robot and GN0's backing up (only in the tests); the sound of the test starts. In the dry runs they are made up or saved episodes of another model, so they show that the pieces fit and that the reader finds what was put in, and nothing about our model.
