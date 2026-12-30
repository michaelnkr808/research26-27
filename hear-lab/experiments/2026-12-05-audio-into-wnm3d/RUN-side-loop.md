# side-loop-v1: the capped driving test from our own starts

The closed loop of PLAN amendment "2026-12-26: the source beside or behind" (items 7 to 9), read by the bar of "2026-12-25: heading after 2 m": every start is driven with ears intact, ears exchanged and audio off, until the robot has walked 2 m or answered 8 queries. Code: `src/side_loop.py`, `src/walk_cap.py`, `src/side_loop_blocks/passes.sh`; values: `config-eval-side.yaml`; the services, the client and the server are eval-fs1's.

**Done, the one rental is used up** (2026-12-30: 10.294 USD, reading "passes"; LOG 2026-12-30 side-loop-v1). **It was approved by the owner on 2026-12-29 for one rental** (their words: PLAN "2026-12-29: the development drive is approved"): one A100 in Poland at about 1.29 USD/h, or a matching one at no more than 1.30 if that one is gone, both with the 250 GB disk, the stop 10 h after the create, at most 14.50 USD. Ten hours at 1.294 and about 1.40 of traffic make about 14.35, and nothing in the code holds the 14.50: read the offer's download price before the create, copy off and destroy before the stop, and after a stop start nothing again if it would pass 14.50. Going past it is the owner's word alone: ask them at once and tell hear-planning, because the stopped disk with the files on it bills about 0.12 USD/h too. A second rental, and the test pass, need their own quote and yes. `timer.sh` and the chain refuse to start while a value in `config-eval-side.yaml` is `pending`. Rules: PLAN amendments of 2026-12-25, 2026-12-26 and "2026-12-29: before the development drive". This drive is a check, not the confirming reading; that is the test pass.

On the Mac: `X=hear-lab/experiments`, `E=$X/2026-12-05-audio-into-wnm3d`, `S2=$X/2026-11-26-step2-audio-check`, `<MAIN>` the main checkout, `<COMMIT>` the merged commit, `<CODE>` a detached worktree at it, `<PY>` /opt/homebrew/bin/python3.11, `<ID>` `<host>` `<port>` the instance. On the machine: `O=/workspace/tr/out/side-loop-v1`, `R=/workspace/tr/repo/$E`. Set `X`, `E`, `S2`, `O` and `R` in the Mac's shell first. Indented lines are commands.

## 1. On the Mac, free

    cd <CODE>/$E/src && <PY> -m unittest test_side_loop test_side_loop_machine test_heading_2m test_closedloop_decode test_dagger_read test_stope test_eval_fs1 test_train_blocks
    <PY> side_loop_dryrun.py run --results <MAIN>/$E/results --check3 <check3_full> --inputs <MAIN>/$E/results/side-probe-inputs --n 24 --work <new local folder> --out <transcript>
    <PY> side_loop.py starts --inputs <MAIN>/$E/results/side-probe-inputs --windows <MAIN>/$E/results/side-probe-v1/<windows.jsonl> --gn-matrix <InteriorGS parquet of the set> --set development --out-dir <MAIN>/$E/results/side-loop-v1-starts-development
    <PY> side_loop_machine.py pack --config ../config-eval-side.yaml --starts <MAIN>/$E/results/side-loop-v1-starts-development --plumbing-ids <MAIN>/$E/results/eval-fs1-devset/dev_set_279.txt --out <MAIN>/$E/results/side-loop-inputs-v1
    <PY> side_loop_machine_dryrun.py --main <MAIN> --out <transcript>

The third and fourth are done (2026-12-29; counts in the PLAN) and refuse to overwrite. The folder holds ids and stays local. The first must end with OK, the two dry runs with DRY RUN PASSED. The last one walks the whole chain and every way it can end (`results/side-loop-dryrun/machine-dryrun-mac.txt`).

The owner's date stands in `plan_confirmed`, and the machine, disk, price and stop in `rental`; the merge that put them there is `<COMMIT>`.

## 2. The machine, the timer, the upload

One A100 SXM4 80 GB, at least 32 cores, reliability at least 0.99, CUDA 12.9 or newer, 250 GB disk, image `nvidia/cuda:12.9.1-devel-ubuntu22.04`. `vastai show user` must say HEAR Lab; the price is searched again right before the create. The first three lines must print a number of hours and 2700 before anything bills:

    HOURS=$(<PY> <CODE>/$E/src/stopa_measure.py value --config <CODE>/$E/config-eval-side.yaml --key rental.stop_after_create_h)
    GRACE_S=$(( $(<PY> <CODE>/$E/src/stopa_measure.py value --config <CODE>/$E/config-eval-side.yaml --key rental.end_grace_min) * 60 ))
    echo $HOURS $GRACE_S
    vastai create instance <OFFER> --image nvidia/cuda:12.9.1-devel-ubuntu22.04 --disk 250 --ssh --direct
    CREATED=$(date +%s)
    vastai attach ssh <ID> "$(cat ~/.ssh/id_ed25519.pub)"

The stop timer goes first and must say "timer armed"; if it fails, destroy the instance at once:

    ssh -p <port> root@<host> mkdir -p /workspace/tr/repo
    git -C <CODE> archive <COMMIT> $E/src/train_blocks | ssh -p <port> root@<host> 'tar -x -C /workspace/tr/repo'
    ssh -p <port> root@<host> bash $R/src/train_blocks/timer.sh side-loop-v1 $CREATED $HOURS $GRACE_S

Then the code, the lists (the set-up needs them for the rooms), the telephone's recording (`loopenv` checks it), the token twice (in memory only; the two downloads delete one each) and the chain:

    git -C <CODE> archive <COMMIT> hear-lab/src $E $S2 $X/2026-11-21-rung1-wnm3d-baseline $X/2026-12-03-encoder-check $X/2026-11-29-midasheng-spatial-bringup $X/2026-11-29-scene-generator $X/2026-12-01-scored-run-10s $X/2026-11-20-route-a-checks | ssh -p <port> root@<host> 'tar -x -C /workspace/tr/repo'
    ssh -p <port> root@<host> "echo <COMMIT> > /workspace/tr/commit; mkdir -p /workspace/tr/inputs $R/results/train-side/runs/train/experiment_cfg"
    rsync -av -e "ssh -p <port>" <MAIN>/$E/results/side-loop-inputs-v1 root@<host>:$R/results/
    rsync -av -e "ssh -p <port>" <MAIN>/$S2/results/inputs/telephone.wav root@<host>:/workspace/tr/inputs/
    for t in hft hft2; do ssh -p <port> root@<host> "umask 077 && cat > /dev/shm/$t" < ~/.cache/huggingface/token; done
    ssh -p <port> root@<host> "nohup bash $R/src/side_loop_blocks/main.sh >> $O/blocks/main.log 2>&1 < /dev/null &"

While it sets itself up, the rest, about 1.3 GB, in one command:

    rsync -a -e "ssh -p <port>" <MAIN>/$E/results/evalfs1-inputs root@<host>:$R/results/ && rsync -a --partial -e "ssh -p <port>" <MAIN>/$E/results/train-side/runs/train/model.safetensors <MAIN>/$E/results/train-side/runs/train/config.json root@<host>:$R/results/train-side/runs/train/ && rsync -a -e "ssh -p <port>" <MAIN>/$E/results/train-side/runs/train/experiment_cfg/metadata.json <MAIN>/$E/results/train-side/runs/train/experiment_cfg/conf.yaml root@<host>:$R/results/train-side/runs/train/experiment_cfg/ && ssh -p <port> root@<host> touch /workspace/tr/UPLOAD_DONE

The training's record and the features' statistics are in the repo and come with the code. The chain waits for `UPLOAD_DONE` for 90 min after the set-up (`rental.upload_wait_min`).

## 3. What happens, and where it can end

| Block | What it does | A miss |
|---|---|---|
| start | no value pending in the config | `RUN_FAILED`, nothing begun |
| `setup`, `loopenv` | the two environments, the checkpoints, the rooms of the 190 ids, the renderer and the encoder; the tokens deleted | `SETUP_FAILED` |
| `check` | waits for the upload; lists by hash; weights, config and the training's record agree, trained turn limits printed; the instruction; the release folder builds as in the training (else `CHECKPOINT_DIFFERS`); unit tests; the host renders the reference sound (else `HOST_MISMATCH`); all rooms build | `SETUP_FAILED` |
| `recheck` | the released model with and without our untrained audio parts on the 10 plumbing ids: every episode must be the same | `RECHECK_FAILED` |
| `plumbing` | the trained model on the same 10 ids; rules 1 to 3. Rule 4, early stops, is only written down | `ENDED`, no driving |
| `drive` | the time guard, then `passes.sh` | `ENDED`, nothing is read |
| `finish` | `OUTCOME` in `steps.log`, the manifest, `WORK_DONE` | `RUN_FAILED` |

**Starting again.** After `ENDED` a second start is refused. Only a late upload is started again without asking: put `COPYING` in `$O`, finish the upload, touch `UPLOAD_DONE`, remove `SETUP_FAILED` and `COPYING`, and start `main.sh check` with the start line above. If `check` had already come to the host check, first remove `$O/hostcheck`, `$O/hostcheck_ids.txt`, `$O/host_check.json` and `$O/env/scenes_checked.json`. With a stop of 10 h, `check` must be running again by 2.9 h after the create, or the time guard refuses the drive after the recheck and the plumbing pass are paid. Every other failure, a download the Hub still refuses after its 12 tries included, goes to hear-planning before anything is started again.

The timer stops the machine 45 min after `WORK_DONE` or a failure, unless `COPYING` is there, and at the stop in any case.

`passes.sh` drives the first 4 starts, checks them, then all starts intact, exchanged and off, each checked when it ends, and reads the three together. The client stops at a start that fails: that start is tried once more, and if it fails again it is set aside (`$O/drive/<condition>.aside`), the rest is driven on, and it is left out of all three conditions. Each try is one more load of the server.

| Exit | Meaning | What then |
|---|---|---|
| 0 | read | `$O/read.json`: the difference, the claim allowed by item 7, and beside it, without a bar, the parts, the angles, the first block, how the walks ended |
| 5 | the first 4 starts did not all end as written, more than 3 starts failed twice or more than 10 further tries were needed in a condition, or the client did not begin twice in a row | copy off, destroy, back to hear-planning |
| 6 | a check said no (`$O/drive/steps.log` names it), nothing is read | the same |
| 7 | after a full pass the others no longer fit before the stop | the same; the passes driven are kept but not read |

**What a check refuses:** a place or heading at the start other than the drawn one (0.05 m, 0.1 degrees); a first sound window that differs between the conditions before the ears are exchanged or the audio is switched off; a source on the other side; a mesh that is not the repaired one; a noise seed that is not 1140 or not logged; exchanged ears that gave the model the same as intact ones; audio that was on with "off" or off with the others; audio changed on its way to the server; frames or queries missing; an end that is not the cap's or one of the model's own.

**What the reading leads to** (PLAN 2026-12-25 item 6, 2026-12-29 point 3): a pass lets the test pass be asked for. A miss is the result and no test pass follows. "Bar reached, heading not shown" and a miss with "few walks reach 2 m" go to the owner first. A run without a reading goes back to hear-planning.

## 4. While it runs, copy off, destroy

One look a few minutes into the set-up, the first pass and the drive: `nvidia-smi` (the GPU must be busy), `$O/steps.log`, `$O/blocks/<block>.log`. A wait for the end asks for each marker by itself (`[ -e $O/WORK_DONE ] || [ -e $O/RUN_FAILED ] || ...`): one `ls` over all of them fails while any is missing. At `WORK_DONE` or a failure's marker:

    ssh -p <port> root@<host> "touch $O/COPYING; ls /dev/shm/hft /dev/shm/hft2 2>/dev/null && echo TOKEN STILL THERE; ls -d /workspace/tr/chain.lock"
    rsync -av --exclude COPYING -e "ssh -p <port>" root@<host>:$O/ <MAIN>/$E/results/side-loop-v1/
    <PY> <CODE>/$S2/src/make_manifest.py <MAIN>/$E/results/side-loop-v1 --check

If the timer has already stopped the machine, the same folder comes off the stopped disk, without a restart: `vastai copy C.<ID>:$O/ local:<MAIN>/$E/results/side-loop-v1/ -i ~/.ssh/id_ed25519`. Never with `--explain`, which prints the account's key.

The lock must be gone before the copy (the chain writes the manifest as its last act and then removes it) and no token listed. The check must say "manifest OK", or name nothing but the timer's own log. Then, and not before:

    echo y | vastai destroy instance <ID>
    vastai show instances

## 5. Time (`speculative` where no run is named)

| Part | Hours | From |
|---|---|---|
| create to the environments done | 0.7 | train-dagger, 40 min |
| the checks | 0.1 | train-dagger |
| the recheck, R and Z0 | 0.6 | eval-fs1-r3, 34 min |
| the plumbing pass | 0.2 | eval-fs1-r3, 12 min |
| the drive, 3 x 180 starts | 4.0 to 5.7 | `side_sizing.py`: 9.2 s a query, 3.7 s an episode |
| copy-off | 0.2 | |
| **together** | **about 6 to 7.5** | |

**The stop must be later than that.** The drive is not begun unless 342 + 30 min are left (`schedule`), so with 1.6 h before it the stop must be at least 7.8 h after the create, and 9.3 h if the upload takes its whole 90 min. Plan 10 h.

## 6. Not covered on the Mac

The real simulator, encoder, server and model; the installs and downloads; a blocked robot and GN0's backing up (only in the tests); the place of a start on the simulator's own map (the dry run fits the map to it; the review of #277 checked all 221 development starts against the maps logged in eval-fs1-r2). In the dry runs they are made up or saved episodes of another model, so they show that the pieces fit and that the reader finds what was put in, and nothing about our model.
