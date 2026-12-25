# train-dagger: train-fs1's data plus corrections from its own driving (PLAN amendments 2026-12-24 and 2026-12-25)

**This sheet is for the second run, `train-dagger-r2`. No rental is approved:** it needs a new quote and the owner's own yes in the experiment window.
The first run (`train-dagger`, 2026-12-24, run commit 49b4ec87) ended at check A0 (LOG 2026-12-24 train-dagger). PLAN amendment 2026-12-25 changed that rule after its result was seen; A0 is not run again, and A1 is compared with the saved pass.

One rental does everything: the collection, the training, the decision-step gate, checks A1 and B.
The rules and bars are in the PLAN (amendment 2026-12-24, items 5 to 7, and amendment 2026-12-25) and in `config-dagger-checks.yaml`; this sheet only says how they are run. Training values: `config-train-dagger.yaml` (train-fs1's plus the `windows` block). Blocks: `src/dagger_blocks/`, on top of train-fs1's.

Below, `$X` = `hear-lab/experiments/2026-12-05-audio-into-wnm3d`, `$S1` = `hear-lab/experiments/2026-11-21-rung1-wnm3d-baseline`, `$S2` = `hear-lab/experiments/2026-11-26-step2-audio-check`, `<MAIN>` the main checkout, `<COMMIT>` the run commit, `$DB` = `/workspace/tr/repo/$X/src/dagger_blocks`, `$O` = `/workspace/tr/out/train-dagger-r2`.

## What happens, and where it can end

| Block | What it does | A miss |
|---|---|---|
| `setup`, `setup_check` | train-v1's, unchanged | `SETUP_FAILED` |
| `loopenv` | the closed loop's renderer and encoder environments, as sampler-diag-v1 had them; the second token deleted | `SETUP_FAILED` |
| `dcheck` | configs, lists, A0's saved reading (by sha256), upstream pins, tests, host check, every route's scene builds | `SETUP_FAILED` (`HOST_MISMATCH` beside it: another host) |
| `data`, `recheck`, `instr_pre` | train-fs1's, unchanged, on the old data alone | `RUN_FAILED` or `RECHECK_FAILED` |
| `collect_guard` | everything up to A1 must fit before the stop | the run ends |
| `collect` | train-fs1 drives the 377 training routes, at most 600 min, reading its own driving after 20 min; then `dagger_read.py drive` and `dagger_windows.py check` | `MISS`: the run ends, no training. `BROKEN` (at 20 min or at the end): `RUN_FAILED` |
| `train_guard` | the same sum without the collection | the run ends |
| `train`, `instr_post`, `trained` | train-fs1's training block with the windows as second source and fresh draws in every pass; the draw, the statistics and the instruction as saved | `RUN_FAILED` |
| `aside`, `tdata`, `gate` | the 85 held-out routes; the decision-step losses, intact and exchanged; the gate | read on; no closed-loop run is asked for |
| `a1` | the 30 longest held-out routes with the new weights, intact, S2, against A0's saved 13: at most 6 premature | read on; no closed-loop run is asked for |
| `openloop` | check B, before and after | reported only; skipped if its time is gone, "not read" if its measurement fails |
| `finish` | `outcome.json` and the last line: may a closed-loop run be asked for | |

"The run ends" is not a failure: `$O/ENDED` holds the sentence, `finish` writes the manifest and `WORK_DONE`, and the timer stops the machine after the grace. A run that has ended is not started again. After the training no miss stops the machine, because the readings that are left are cheap next to it.
`BROKEN` means a file, episode, number or weight file is missing or is not the one named; nothing is concluded from it, and the block fails.
A1 is also `BROKEN` if more than 1 % of the executed steps are above 0.25 m or turn more than 1.5 degrees beyond the trained limits (the limits are the plumbing gate's, PLAN amendment 2026-12-23; the 1 % is PLAN's note of 2026-12-24 on the decode check): the actions were then probably decoded with other statistics.
At or under 1 % the pass is read, and `a1.json` gives the count, the episodes and each size: look at them before going on.
The collection has the same 1 % on the step size alone (0.25 m), over the steps the model drove itself; the teacher's are left out (PLAN amendment 2026-12-25, item 7). `drive.json` and `blocks/collect.log` give the counts.

## 0. On the Mac, before renting (free)

`machine.stop_hours` in `config-train-dagger.yaml` is 39, the owner's stop for the first run (yes of 2026-12-24); the new quote states it again for this one. `timer.sh` and the blocks refuse any config where it is pending, and `test_dagger_run.py` pins the value. The stop time is not a rental approval: that needs the owner's own yes on the quote (section "Time").

    cd <worktree>/$X/src
    PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.11 -m unittest test_dagger test_dagger_read test_dagger_run test_stope test_train_fs1 test_train_blocks test_targeted
    /opt/homebrew/bin/python3.11 dagger_dryrun.py --main <MAIN> --out ../results/dagger-dryrun/dryrun-mac.txt
    vastai show user                                               # HEAR Lab; anything else or a 2FA prompt: stop

The dry run walks the whole chain on a scratch folder once per way it can go (every miss in the table, broken readings, another file in the place of A0's saved reading, no time left, a pending stop, a token left on the disk). Its episodes, windows and losses are made up. What it cannot reach is its last lines.

## 1. Machine

As RUN-train-fs1.md section 1 (one A100 80 GB, at least 32 cores, at least 64 GB RAM, CUDA 12.9 or higher, reliability at least 0.99, image `nvidia/cuda:12.9.1-devel-ubuntu22.04`), but **250 GB disk**, as sampler-diag-v1. Run name `train-dagger-r2`. The two values are read before anything bills; both must print a number (39 and 2700):

    cd <worktree>
    HOURS=$(/opt/homebrew/bin/python3.11 $X/src/stopa_measure.py value --config $X/config-train-dagger.yaml --key machine.stop_hours)
    GRACE_S=$(( $(/opt/homebrew/bin/python3.11 $X/src/stopa_measure.py value --config $X/config-train-dagger.yaml --key machine.grace_after_done_min) * 60 ))
    echo $HOURS $GRACE_S

    vastai create instance <offer> --image nvidia/cuda:12.9.1-devel-ubuntu22.04 --disk 250 --ssh --direct
    CREATED=$(date +%s)
    mkdir -p <MAIN>/$X/results/train-dagger-r2 && vastai show instance <id> --raw > <MAIN>/$X/results/train-dagger-r2/instance.json   # never uploaded, never committed
    vastai attach ssh <id> "$(cat ~/.ssh/id_ed25519.pub)"

## 2. The stop timer first (before any other upload and before the token)

    cd <worktree>
    ssh -p <port> root@<host> mkdir -p /workspace/tr/repo
    git archive --format=tar <COMMIT> $X/src/train_blocks | ssh -p <port> root@<host> 'tar -x -C /workspace/tr/repo'
    ssh -p <port> root@<host> bash /workspace/tr/repo/$X/src/train_blocks/timer.sh train-dagger-r2 $CREATED $HOURS $GRACE_S

**If timer.sh fails, destroy the instance at once.** Only after "timer armed" is anything else uploaded.

## 3. Upload

**3a, before setup:** the code, the small inputs, the token twice (setup deletes the first after its downloads, `loopenv` the second), then the chain.

    git archive --format=tar <COMMIT> hear-lab/src $X $S1 $S2 hear-lab/experiments/2026-12-03-encoder-check hear-lab/experiments/2026-11-29-midasheng-spatial-bringup \
      hear-lab/experiments/2026-11-29-scene-generator hear-lab/experiments/2026-12-01-scored-run-10s hear-lab/experiments/2026-11-20-route-a-checks | ssh -p <port> root@<host> 'tar -x -C /workspace/tr/repo'
    cd <MAIN>/$X/results; R=/workspace/tr/repo/$X/results
    ssh -p <port> root@<host> "echo <COMMIT> > /workspace/tr/commit; mkdir -p /workspace/tr/inputs/stopd/export $R/train-fs1/runs/train/experiment_cfg"
    rsync -av --exclude store --exclude manifest.sha256 --exclude counts.json -e "ssh -p <port>" train-inputs-v2/ root@<host>:$R/train-inputs-v2/
    for d in train-split-v2-h20 targeted-sets-v1; do rsync -av --exclude manifest.sha256 --exclude counts.json -e "ssh -p <port>" $d/ root@<host>:$R/$d/; done
    for d in dagger-inputs-v1 evalfs1-inputs; do rsync -av -e "ssh -p <port>" $d/ root@<host>:$R/$d/; done
    rsync -av -e "ssh -p <port>" stopd-v1/export/poses/ root@<host>:/workspace/tr/inputs/stopd/export/poses/
    rsync -av -e "ssh -p <port>" <MAIN>/$S2/results/inputs/telephone.wav root@<host>:/workspace/tr/inputs/
    ssh -p <port> root@<host> 'umask 077 && cat > /dev/shm/hft && cp /dev/shm/hft /dev/shm/hft2' < ~/.cache/huggingface/token
    ssh -p <port> root@<host> "nohup bash $DB/main.sh > $O/blocks/main.log 2>&1 < /dev/null &"

**3b, while setup runs,** in one awaited command: train-fs1's weights and its three files, the audio store, then the marker `setup_check` waits for.

    T=train-fs1/runs/train
    rsync -av --partial -e "ssh -p <port>" $T/model.safetensors $T/config.json $T/action_normalization.json root@<host>:$R/$T/ \
      && rsync -av -e "ssh -p <port>" $T/experiment_cfg/metadata.json $T/experiment_cfg/conf.yaml root@<host>:$R/$T/experiment_cfg/ \
      && rsync -av --partial -e "ssh -p <port>" train-inputs-v2/store/ root@<host>:$R/train-inputs-v2/store/ && ssh -p <port> root@<host> touch /workspace/tr/UPLOAD_DONE

## 4. While it runs

One look a few minutes into each new kind of block (the collection, the training): `nvidia-smi`, `$O/steps.log`, `$O/blocks/<block>.log`.
The collection reads itself 20 min after its client starts and needs nobody awake: steps of the wrong size, no step or no window end the run there (`RUN_FAILED`, client exit 6, the reason in `$O/windows/collection_end.json`), and the timer stops the machine after the grace.

**As soon as `$O/COLLECT_DONE` exists, copy the collection off while the training runs.** The windows are what a second or third seed would need, and they cost ten hours to make:

    rsync -av --include '/windows/***' --include '/collection/***' --include '/collection.json' --include '/drive.json' --exclude '*' -e "ssh -p <port>" root@<host>:$O/ <MAIN>/$X/results/train-dagger-r2/

The training block checks the GPU's use itself.

A download's 429 in `setup` is handled as RUN-train.md section 4 says; if it was the second token's download (`loopenv`), put `/dev/shm/hft2` back, remove `SETUP_FAILED` and start again with `main.sh loopenv` after removing `/workspace/tr/loop` and any environment it had made.
Any failure deletes the second token too, so a start from `setup`, `setup_check` or `loopenv` needs it put back first (section 3a's token line). `dcheck` started again: first remove `$O/hostcheck` and `$O/hostcheck_ids.txt` (the host check runs once per folder).
Any other failure: read the marker and the block's log. A block can be started again by name (`main.sh <block>`) after its marker and its half-written output are removed, inside the grace (45 min) with `touch $O/COPYING`. If the gate's measurement fails, `main.sh a1` can still read A1, which needs only the new weights.
The training refuses to start unless the collection's check passed. The training cannot be resumed; a second start is the owner's decision.

## 5. Results, copy-off, destroy

    ssh -p <port> root@<host> touch $O/COPYING
    rsync -av --include 'runs/train/model.safetensors' --exclude '*.safetensors' --exclude 'global_step*' -e "ssh -p <port>" root@<host>:$O/ <MAIN>/$X/results/train-dagger-r2/
    cd <MAIN>/$X && shasum -a 256 results/train-dagger-r2/runs/train/model.safetensors && cat results/train-dagger-r2/env/new_weights_sha256
    /opt/homebrew/bin/python3.11 ../2026-11-26-step2-audio-check/src/make_manifest.py results/train-dagger-r2 --check | /usr/bin/grep -v '^missing '
    ssh -p <port> root@<host> 'ls ~/.cache/huggingface/token /dev/shm/hft /dev/shm/hft2; rm -f $O/COPYING'   # all absent

The windows (`$O/windows`, rendered pictures and features) come along (section 4's copy is brought up to date) and stay local. **Kept for further seeds, never deleted without the owner:** `windows/`, `collection/`, `collection.json`, `drive.json`, `env/`, `runs/train/` (weights, statistics, `stopa_sampling.json`). Everything else a further seed reads is already on the Mac (section 3). The blocks have no way yet to start from kept windows; that is its own small PR. Then `vastai destroy instance <id>`, `vastai show instances`, the ledger row and the LOG entry. `results/.gitignore` keeps the whole folder out of git.
To commit after a scan for ids, each with its own `.gitignore` line: `steps.log`, `outcome.json`, `drive.json`, `a1.json`, `collection.json`, `gate.json`, `b.json`, `trained.json`, `fits.json`, `manifest.sha256`.

## Choices made here (confirmed by the lead 2026-12-24; number 3 and the stop by the owner the same day)

1. **A0 came before the data and the re-checks** in the first run, so its miss cost setup and one pass. It is not run again (PLAN amendment 2026-12-25).
2. **No comparison of the released model's two passes (R against Z0) on this machine.** The host check (the reference render's sha256), the metadata pinned by sha256 and the decode limits read on the collection and on A1 stand in for it (hear-planning's condition, 2026-12-24).
3. **Each pass of the training draws afresh** (`DATALOADER_PERSISTENT_WORKERS=false`). train-fs1's second pass very probably repeated its first. This is a second difference from train-fs1 (CODE.md).
4. **The re-checks run on the old data alone**, as train-fs1's did; the windows enter only at the training itself.
5. **After the training nothing stops the machine** but a broken reading: the gate, A1 and B are all read and reported.
6. **The closed-loop run may be asked for** if the collection, the gate and A1 pass. B is reported beside them and decides nothing.
7. **A collection whose client crashed is used if its windows pass the check**; the report says how the pass ended.

## Time (sums and scalings are `speculative`)

| Part | Minutes | Source |
|---|---|---|
| Create to `setup_check` done | 49 | train-fs1 |
| `loopenv`, `dcheck` | 40 | sampler-diag-v1's extra setup, about 0.5 h; the scene check scaled |
| Data, 462 routes | 32 | train-fs1 (train-v1: 65) |
| Re-checks | 108 | train-fs1 |
| Collection | 620 | its cap, 600, and the load; the check |
| Training, 2,200 steps | 905 | train-fs1 (24.3 s a step; train-v1: 807) |
| Checks after it, 85 routes | 18 | train-fs1 |
| Gate, two conditions | 77 | two fifths of train-fs1's 168, plus the load |
| A1 | 55 | 30 episodes at about 90 s, two loads (A0's pass took 46) |
| Check B, twice 510 blocks | 150 | 8.5 s a block (sampler-diag-v1, S2) |
| Finish, copy-off | 10 | |
| **Together** | **2,064, about 34.4 h** | |

The first run needed 41 min for the first two rows (table: 89).

**The stop: 39 h** (the owner's for the first run, stated again in the new quote). The collection guard is reached about 3.8 h after create and needs 1,773 min there with train-fs1's step time (its budgets, the training and the 45 min reserve), so any stop under about 33.4 h would end the run before the collection. Check B needs the stop at about 35.4 h or later.
39 h leaves about 3.6 h beyond that for a slower host.
The first end by a reading is the collection's early read, about 3.4 to 4.2 h after create.

**Quote for this run: not read yet** (after this sheet is merged; the owner's yes comes after it).

**The first run's quote, used up, read 2026-12-24T21:34Z:** offer 67119903, one A100 SXM4 80 GB, 32 cores, 126 GB RAM, 250 GB disk, Poland, machine 152337 (the one that ran eval-fs1-r2), reliability 0.9964, CUDA 13.2, 1.294 USD/h with the disk, download 13.65 USD/TB.
Expected about 35 h: 45.7 USD, plus about 2 USD for downloads (0.14 TB assumed; sampler-diag-v1 was billed for 0.128), so **about 48 USD; at the 39 h stop at most about 53 USD**. Credit 81.37 USD: about 33 left in the expected case, which is the closed-loop run's rough price, and about 28 at the stop, which is not enough for it.
Cheaper by the hour but not taken: Czechia (1.217, reliability 0.9921, dearer downloads, about 1.5 USD less in all, a host we have not used) and an A100 PCIe in Hungary (1.226, no fixed address, a slower card type). If the offer is gone, the owner's standing rule applies: the next A100 80 GB with at least 32 cores and reliability at least 0.99, at or under this price.

## Disk (250 GB)

As RUN-train.md and RUN-train-fs1.md "Disk", plus the closed loop's environments and model (sampler-diag-v1 fitted both in 250 GB) and the windows (66 small frames and 40 KB of audio each). A sum of parts, not measured (`speculative`).

## Download (for the quote)

About 77 GB as train-v1, plus the encoder model and the two extra environments. Upload from the Mac about 2.6 GB (weights 1.25, store 1.28).
