# sampler-diag: which sampler, or the policy, stops train-fs1 early (PLAN amendments 2026-12-23)

Built, dry-run on the Mac, rented on the owner's yes on 2026-12-23, finished and destroyed 2026-12-24 (LOG). A first machine (instance 67472856) had an unusable network and was destroyed before setup; the run was instance 67572194, at 58ed0140 up to S0 and at 806176ef for S1 and S2. One rental: two or three closed-loop passes on the gate's 10 ids (part B) and train-fs1's open-loop blocks under three samplers (part A). The rules are in the PLAN;
their bars are in `config-sampler-diag.yaml`. Everything runs from committed scripts: `src/diag_blocks/machine_setup.sh` and `machine_run.sh`.

| Sampler | Steps | Cache | Text guidance |
|---|---|---|---|
| S0 | 4 | off | off |
| S1 | 16 (8 run) | on | off |
| S2 | 16 (8 run) | on | on, scale 5 (the server's) |

Below, `$E` = `hear-lab/experiments/2026-12-05-audio-into-wnm3d`, `$S1` = `hear-lab/experiments/2026-11-21-rung1-wnm3d-baseline`, `$S2` = `hear-lab/experiments/2026-11-26-step2-audio-check`, `<REPO>` the main checkout, `<COMMIT>` the run commit. Code blocks are indented 4 spaces.

## 0. On the Mac, before renting (free)

`<COMMIT>` sets `rental.machine`, `rental.quote_usd` and `rental.stop_after_create_h` in `config-sampler-diag.yaml` after the owner's yes; until then `machine_setup.sh` refuses to start. `config-eval-fs1.yaml` is not edited
(its `rental` block is eval-fs1-r3's and is not used here).

    cd <worktree>/$E/src
    PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.11 -m unittest test_sampler_diag test_closedloop_decode test_stope test_eval_fs1 test_train_closedloop test_targeted test_train_blocks test_train_fs1
    /opt/homebrew/bin/python3.11 sampler_dryrun.py --main <REPO> --out ../results/sampler-diag-dryrun/dryrun-mac.txt
    vastai show user                                               # HEAR Lab; anything else or a 2FA prompt: stop

The dry run (about 4 min) builds a scratch machine from the commit's files and the uploads of section 3 only, and runs the changed end of the setup and the whole run there, once per outcome of part A. It also checks that the setup refuses
pending values and a token file left on the disk. What it cannot reach is listed at the end of its transcript.

## 1. Machine

As RUN-eval-fs1.md section 1 (one A100 80 GB, at least 32 effective cores, at least 64 GB RAM, CUDA 12.9 or higher, reliability at least 0.98, image `nvidia/cuda:12.9.1-devel-ubuntu22.04`), but **250 GB disk**: the
evaluation's files, plus about 24 GB of model files the trainer's configuration names (text encoder, VAE, image encoder, VGGT) and the train_seen scenes. The disk need is a sum of file sizes (`speculative`), not measured.

    vastai create instance <offer> --image nvidia/cuda:12.9.1-devel-ubuntu22.04 --disk 250 --ssh --direct
    mkdir -p <REPO>/$E/results/sampler-diag-v1 && vastai show instance <ID> --raw > <REPO>/$E/results/sampler-diag-v1/instance.json   # never committed
    vastai attach ssh <ID> "$(cat ~/.ssh/id_ed25519.pub)"

## 2. The stop timer first

RUN-eval-fs1.md section 2, unchanged (`/workspace/evalfs1/timer.sh <STOP_AT> 1200`; `STOP_AT` = creation + `rental.stop_after_create_h`). If any line fails, destroy the instance; nothing is uploaded to a machine without a working stop.

## 3. Upload (from the Mac), only after "timer running"

**3a, before setup:** the code, the evaluation's inputs, the token twice (Step 1's setup deletes the first after its downloads; part A's downloads use the second, and the setup deletes it), then both scripts. The run waits for `SETUP_DONE`.

    cd <worktree> && git archive --format=tar <COMMIT> hear-lab/src $E $S1 $S2 hear-lab/experiments/2026-12-03-encoder-check \
      hear-lab/experiments/2026-11-29-midasheng-spatial-bringup hear-lab/experiments/2026-11-29-scene-generator \
      hear-lab/experiments/2026-12-01-scored-run-10s hear-lab/experiments/2026-11-20-route-a-checks | ssh -p <port> root@<host> 'tar -x -C /workspace/evalfs1/repo'
    rsync -a -e "ssh -p <port>" <REPO>/$E/results/evalfs1-inputs/ <REPO>/$S2/results/inputs/telephone.wav root@<host>:/workspace/evalfs1/inputs/
    ssh -p <port> root@<host> "mkdir -p /workspace/evalfs1/repo/$S1/results /workspace/tr/inputs/stopd/export"
    rsync -a -e "ssh -p <port>" <REPO>/$S1/results/episode_order.txt root@<host>:/workspace/evalfs1/repo/$S1/results/
    ssh -p <port> root@<host> 'umask 077 && cat > /dev/shm/hft && cp /dev/shm/hft /dev/shm/hft2' < ~/.cache/huggingface/token
    ssh -p <port> root@<host> "cd /workspace/evalfs1 && B=repo/$E/src/diag_blocks; (nohup bash \$B/machine_setup.sh <STOP_AT> > setup.log 2>&1 < /dev/null &); \
      (nohup bash -c 'until [ -f out/SETUP_DONE ]; do sleep 5; done; exec bash repo/$E/src/diag_blocks/machine_run.sh <COMMIT>' > run.log 2>&1 < /dev/null &)"

**3b, while setup runs,** in one awaited command: train-fs1's files, its saved blocks, the step list, the training inputs with the audio store (1.28 GB), stop D's kept poses, then the two markers the machine waits for.

    R=root@<host>:/workspace/evalfs1/repo/$E/results; L=<REPO>/$E/results
    ssh -p <port> root@<host> "cd /workspace/evalfs1/repo/$E/results && mkdir -p train-fs1/runs/train/experiment_cfg train-fs1/actions train-inputs-v2 train-split-v2-h20 targeted-sets-v1"
    rsync -a -e "ssh -p <port>" $L/train-fs1/runs/train/experiment_cfg/metadata.json $L/train-fs1/runs/train/experiment_cfg/conf.yaml $R/train-fs1/runs/train/experiment_cfg/
    rsync -a -e "ssh -p <port>" $L/train-fs1/actions/actions.jsonl $R/train-fs1/actions/
    for d in train-split-v2-h20 targeted-sets-v1; do rsync -a -e "ssh -p <port>" $L/$d/ $R/$d/; done
    rsync -a -e "ssh -p <port>" $L/stopd-v1/export/poses/ root@<host>:/workspace/tr/inputs/stopd/export/poses/
    rsync -a --partial -e "ssh -p <port>" $L/train-fs1/runs/train/config.json $L/train-fs1/runs/train/action_normalization.json $L/train-fs1/runs/train/model.safetensors $R/train-fs1/runs/train/
    ssh -p <port> root@<host> touch /workspace/evalfs1/inputs/WEIGHTS_DONE
    rsync -a --partial -e "ssh -p <port>" $L/train-inputs-v2/ $R/train-inputs-v2/ && ssh -p <port> root@<host> touch /workspace/evalfs1/inputs/UPLOAD_DONE

## 4. Setup (`machine_setup.sh <STOP_AT>`)

RUN-eval-fs1.md section 4's setup, then part A's (`diag_blocks/psetup.sh`): links that give the training blocks their paths (`/workspace/tr`, `/workspace/gn0`), the commits and pins of both environments, `train_blocks/dl_wnm.sh` and
`dl_gn0.sh` unchanged, the config hashes and the two instruction overrides, the reader's tests in the `wnm_3d` environment. No token may be left; then `SETUP_DONE`. A failure writes `SETUP_FAILED`. A Hugging Face 429
before the line `TR=/workspace/tr` is handled as RUN-eval-fs1.md section 4 says, but with both token files put back (section 3a's token line): the failure deletes both.

**A 429 (or another download failure) in part A's setup** shows in `out/eval-fs1/parta/blocks/psetup.log`. The whole setup must not be rerun; within the 20 minutes of grace, one command at a time:

    ssh -p <port> root@<host> touch /workspace/evalfs1/out/COPYING                    # holds the timer, never past the hard stop
    ssh -p <port> root@<host> 'umask 077 && cat > /dev/shm/hft' < ~/.cache/huggingface/token
    ssh -p <port> root@<host> 'cd /workspace/evalfs1 && rm -f out/SETUP_FAILED out/eval-fs1/parta/SETUP_FAILED && \
      TRAIN_CFG_NAME=config-train-fs1.yaml bash repo/'$E'/src/diag_blocks/psetup.sh > out/eval-fs1/parta/blocks/psetup-2.log 2>&1; rm -f /dev/shm/hft /dev/shm/hft2; ls out/eval-fs1/parta/PSETUP_DONE'
    ssh -p <port> root@<host> 'ls /dev/shm/hft /dev/shm/hft2 ~/.cache/huggingface/token'   # all absent
    ssh -p <port> root@<host> 'rm -f /workspace/evalfs1/out/COPYING; touch /workspace/evalfs1/out/SETUP_DONE'   # only after PSETUP_DONE; machine_run.sh is waiting for it

A second failure: `touch out/SETUP_FAILED`, remove `COPYING`, copy off and destroy.

## 5. The run (`machine_run.sh <COMMIT>`)

1. Host check, scene check, pick, recheck (R and Z0), the weights' sha256, the checkpoint comparison: as RUN-eval-fs1.md section 5. A failure there writes `RUN_FAILED` and stops everything.
2. **B1** (S2) and **B2** (S1): `stope_run.sh --variant T --condition intact --sampler-config ... --sampler ...` on the recheck's 10 ids, each followed by `closedloop_plumbing.py` and the check that every forward ran that sampler. Recorded, never stops part A.
3. **Part A:** `targeted_blocks/data.sh` unchanged (the 85 held-out episodes), `pconf.sh` (the input hashes; the released launcher's dry run with train-fs1's sentence), then `pactions.sh S0` and `sampler_read.py a0`. If S0 reproduced: S1, S2.
   Then `sampler_read.py parta`; its last line is `SAMPLER S0`, `S1`, `S2` or `none: <why>`. Each arm is skipped if its budget and the reserve no longer fit before the stop.
4. **B3** (S0), only after `SAMPLER S0` and if it still fits. Then `sampler_read.py partb` (counts, no bar), the manifest, `WORK_DONE`.

**A few minutes into S0 and S1:** `nvidia-smi` busy, and `parta/actions/S0.log` and `S1.log` show the right "full inference" line. An S1 or S2 whose first inputs are not S0's stops within its first samples.

**An S1 or S2 that stopped on a fault of ours** (not on a rule) can run again on the kept S0, on the owner's rental, after the fix is committed and copied onto the machine: hold `out/COPYING`, wait for `machine_run.sh` to end, then
`machine_run.sh <COMMIT> arms`; it moves the stopped arms to `parta/failed-<time>/`, clears the end markers and goes on from S1. Remove `COPYING` once it runs.

**`SAMPLER S2` is not the end of the reading.** If S2 does not break but B1 and B2 look different (`partb.json`), that is an open question for the owner with the counts, and no quote for the 279 ids is made before the answer (PLAN, item 4). The
sampler named last also needs its own part B pass to have passed the gate.

## 6. Results, copy-off, destroy

Everything is under `/workspace/evalfs1/out/eval-fs1` (`recheck`, `B1`, `B2`, `B3`, `parta`, `partb.json`), copied to `<REPO>/$E/results/sampler-diag-v1` with RUN-eval-fs1.md section 7's commands (manifest and token check), and by its section 8's
Mac job when no agent is awake. The one who launched it checks the copy, then destroys the instance. Committed afterwards, by name: `parta/parta.json`, `parta/a0.json`, `partb.json`, each pass's `plumbing.json` (no ids); rows with ids stay local.

## 7. Time (`speculative` sums, made before the quote)

| Part | Hours | From |
|---|---|---|
| Evaluation setup | 1.1 | eval-fs1-r3 |
| Part A's setup | 0.4 | download sizes |
| Host check to recheck | 0.6 | eval-fs1-r3 |
| B1, B2 (and B3) | 0.4 (0.6) | eval-fs1-r3's pass, 12 min |
| Data and configuration | 0.2 | train-fs1's budget |
| S0 | 1.5 | train-fs1, 1,088 blocks in 87 min with loading |
| S1, S2 | 1.8, 2.5 | S0 plus the server's time per model pass |
| Copy-off | 0.3 | |

About 9 h in all; the budgets with the reserve add up to about 10.8 h, so the stop is 13 h after creation (`rental.stop_after_create_h`). Downloads: the evaluation's about 101 GB plus about 27 GB.
