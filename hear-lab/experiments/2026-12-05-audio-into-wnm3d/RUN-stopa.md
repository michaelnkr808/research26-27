# Stop A on the rented machine: how to run it

What this does (PLAN.md section 6, "Stop A"; quote in section 8): on one rented A100 80 GB, WNM-3D's released stage 3
model with stop A's change (`src/stopa_patch.py`: LoRA rank 128 on the attention projections and a zero-initialised
audio cross-attention in TalkVerse's 11 of the 30 blocks, everything else frozen; the owner's decisions of 2026-12-05,
PLAN amendment "owner decisions on S3-3 and S3-2") is measured in this order, **the decisive items first**:
(1) checked against the released model at step 0 (after a repeat of the released forward that shows how reproducible
it is); (2) fit-tested at the training batch, trying 12, then 8, 4, 2, 1 until one fits, with peak allocated and
reserved memory; (3) timed for 50 steps after 10 warm-up at that batch; (4) its saved trainable weights sized; (5)
overfit on 8 episodes for at most 30 minutes (the plan's go or no-go for training). Then, **only while the time
guard allows** (section 7): (6) the released model's step-0 loss on the 46 seen episodes, the batch-1 timing, and the
fit tests at the remaining batch sizes. The development half of item 6 is **not measured**: stop B made no converted
development set (its counts were Mac-only). The audio is real: Step 2's pipeline along route A check 2's 46 converted
reference paths, encoded by E1's T1. Values: `config-stopa.yaml`. Code and file formats: `CODE.md`, "Stop A". Nothing
here changes a WNM-3D, GN0 or earlier experiment file.

**Only with the owner's yes for this rental** (in the experiment window; the quote states machine, price, hours, total).

**Any failure: go to section 8.** Every block script runs under a trap that writes the manifest of whatever exists and
then a marker (`SETUP_FAILED` or `RUN_FAILED`); the on-machine timer stops the instance `machine.grace_after_done_min`
(45 minutes) after that marker, or after `WORK_DONE`, and at the hard stop 5 h after create in any case.

Placeholders: `<REPO>` this repo on the Mac (main checkout), `<COMMIT>` the commit the code is sent from, `<RUN>` the
run name (e.g. `stopa-v1`), `<id>` the instance, `<host>` and `<port>` from `vastai ssh-url <id>`, `<STOP_AT>` the hard
stop (section 1). On the machine every block script starts with `source /workspace/sa/blocks/common.sh` (section 2c),
which sets `SA=/workspace/sa`, `X=$SA/repo/hear-lab/experiments/2026-12-05-audio-into-wnm3d`, `O=$SA/out/<RUN>`,
`STOP_AT`, strict mode and the failure trap. Earlier RUN files are followed **with their own machine paths**
(`/workspace/WNM-3D` and `/workspace/miniforge3` for route A check 2, `/workspace/step2` for Step 2, `/workspace/ec` for
the encoder check), so their commands and `fetch_vggt.sh` work unchanged; the three use separate conda installs, which
is what lets their setups run side by side (section 4).

Long work runs on the machine under `nohup` (main-v1: the host dropped SSH sessions) and is read back from its log and
`$O/steps.log`: look once when a step should be done, not in a loop (`_standards/05`).

## Time (each part from a measured run; the sums are `speculative`)

Decisive path, in order (section 7 runs it as one script):

- Create to SSH, the timer armed, the upload: about 15 min (the upload is 100 MB of renders at the Mac's 0.5 MB/s,
  about 3.5 min, the encoder check's RUN.md 2c; the rest minutes).
- Setup, three blocks side by side (section 4): the longest is the MiDashengLM-Spatial environment and model, about
  36 min (encoder check PLAN section 8); beside it the WNM-3D environment, checkpoint and VGGT-Omega, about 22 min
  (route A check 2, LOG 2026-11-21: created 01:21:17Z, checksums done 01:43:09Z), then the conversion (minutes; check
  2's stop rule was 30 min), and GN0, Step 2's audio environment, RLR and the scenes, about 10 min (Step 2 LOG
  2026-11-29). About 45 min if the downloads (about 90 GB in all, on one link) do not slow each other much
  (`speculative`: no measured download rate on this host).
- Audio: pose export about 1 min (Step 2: about 1 s per episode), render a few minutes (Step 2: 10.1 s per episode on
  one worker, 46 episodes on 16 workers), T1 features about 12 min (1,730 windows, intact and ears exchanged, at E1's
  0.21 s per 10 s file on an A100, main-v1), plus model loads: about 20 min.
- Dry run and zero-init (two released forwards, the action block twice, five installed forwards): about 11 min
  (route A check 2: launch to training start 274 s).
- Fit at the training batch: about 8 min if batch 12 fits (launch 274 s, first step 115.5 s with offload on check 2);
  each out-of-memory step down about 3 min (check 2's trials): budget 15 min.
- Timed run at that batch, 60 steps: at most 35 min of steps (the TimeCap, `schedule.timed_cap_min`; 60 steps at check
  2's 34.57 s per step would be 34.6 min, and a LoRA step without CPU offload should be faster, `speculative`) plus
  launch and the 2.5 GB save: about 42 min. (With the audio cross-attention in 11 blocks instead of 30 the step does
  a little less work: 19 fewer attentions over 10 audio tokens and a smaller optimizer state; not measurable before the
  run and not counted, so the sums below are unchanged.)
- Overfit: launch, the 30-minute cap, the save, then the loss read-out (one model build, 8 episodes x 8 samples x 3
  conditions): about 45 min.
- Manifest, copy-off, destroy: about 15 min.

**Decisive path: about 3.5 h.** Then the optional steps, each run only if its budget plus a 30-minute reserve still
fits before the stop (`schedule` in the config, `stopa_measure.py budget`): the released losses (item 6, 12 min), batch-1
timing (20 min), the fit tests at the smaller batches (10 min each, up to 4). **Everything: about 4.7 h.** The plan's
quote (section 8) said about 3.8 h for the whole list; recomputed from the same measurements with the audio steps' model
loads, the timed cap and the copy-off counted, the whole list is about 4.7 h and only the decisive part fits inside
3.8 h. The hard stop stays at **5 h after create** (PLAN section 8; at most 5 x 0.936 = 4.68 USD of GPU time), enforced
on the machine; whatever the guard skips is reported as not measured.

## 0. On the Mac, before renting

    cd <REPO> && git cat-file -t <COMMIT>                       # "commit"; record it in LOG.md
    X=hear-lab/experiments/2026-12-05-audio-into-wnm3d
    mkdir -p $X/results/<RUN>                                     # main checkout, never a worktree (git worktree remove wipes ignored files)
    (cd $X/src && /opt/homebrew/bin/python3.11 -m unittest test_stopa 2>&1 | tail -1 && rm -rf __pycache__)   # OK
    find hear-lab/experiments/2026-11-20-route-a-checks/results/check2-render/render_train_seen_48 -name '*.mp4' | wc -l   # 48
    (cd hear-lab/experiments/2026-11-20-route-a-checks/results/check2-render/render_train_seen_48 && find . -name '*.mp4' | sort | xargs md5 -r) > /tmp/stopa_renders.md5
    shasum -a 256 hear-lab/experiments/2026-11-26-step2-audio-check/results/inputs/telephone.wav   # = Step 2 config sound.wav_sha256
    vastai show user                                              # the HEAR Lab team account; anything else, or a 2FA prompt: stop

Hugging Face (gated: InteriorGS for the scenes, VGGT-Omega for the checkpoint). The Mac's saved token is the one Step 2
used for InteriorGS. Whether it can read VGGT-Omega is checked without printing it (302 yes, 403 no):

    curl -s -o /dev/null -w '%{http_code}\n' -I -H "Authorization: Bearer $(cat ~/.cache/huggingface/token)" \
      https://huggingface.co/facebook/VGGT-Omega/resolve/1041e80fc0e911235d3426b0a3d9a81075111a53/vggt_omega_1b_512.pt

If 403: VGGT-Omega comes from the lead's token typed by the user in route A check 2's `fetch_vggt.sh` (section 4, block `env_wnm`),
which needs the owner at a terminal: say so before renting.

## 1. Machine

One on-demand Linux x86-64 instance, **one A100 SXM4 80 GB** (the quoted offer, or by the owner's fallback rule the next
A100 80 GB with at least 32 cores and reliability at least 0.99 at or under the quoted price), **a driver for CUDA 12.9
or newer** (WNM-3D's cu129 wheels; route A check 2: about 575 or newer), at least 64 GB RAM, **300 GB disk**, image
`nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04` (main-v1's). Disk, from our records: WNM-3D checkpoints about 51 GB
and VGGT-Omega 4,576,706,117 bytes (route A check 2 RUN step 4), the E1 model 33.5 GB (bring-up config, 7 shards),
three conda environments, one or two InteriorGS scenes, the conversion, Step 2's impulse responses, and each run's
saved trainable weights.

**Known size of the trainable part (bears on O4):** 616,083,456 trainable parameters, from the config by
`stopa_patch.expected_trainable` (LoRA 188,743,680; audio projector 11,833,344; audio cross-attention in the 11 listed
blocks, 11 x 37,773,312 = 415,506,432), so **about 2.5 GB per save in float32** (2,464,333,824 bytes; 1.2 GB if saved in
bfloat16). With the audio cross-attention in all 30 blocks (the plan's first wording) it was 1,333,776,384 and 5.3 GB. Every run that ends with a save (the timed runs, the overfit run) writes one such file; each
run's `stopa_trainable.json` records the count on the real model, which must equal this (`stopa_measure.py fits`
refuses a run where it does not).

**This bears on the 48 GB question (PLAN section 8).** Section 8 reasoned that the trainable part and its Adam state
are "small next to" the model. They are not negligible: 616 M trainable parameters with float32 master weights,
gradients and two Adam moments are roughly 16 bytes each, about 9.9 GB (it was about 21 GB with all 30 blocks), on top
of the bf16 backbone (11.2 GB) and the activations (`speculative` arithmetic; ZeRO-2 on one GPU shards nothing). So
whether a 48 GB card is enough is read from item 2's peak memory; the 11-block choice makes it more likely than the
30-block one did, but it is not known before the run.

    vastai create instance <offer> --image nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04 --disk 300 --ssh --direct
    mkdir -p <REPO>/$X/results/<RUN> && vastai show instance <id> --raw > <REPO>/$X/results/<RUN>/instance.json   # never uploaded, never committed
    vastai attach ssh <id> "$(cat ~/.ssh/id_ed25519.pub)"                                                     # the team account has no key on file
    vastai ssh-url <id>
    python3 -c "import json; print(int(json.load(open('<REPO>/$X/results/<RUN>/instance.json'))['start_date']) + 5*3600)"   # <STOP_AT>

## 2. The stop timer first (on the machine, before any upload and before the token)

Main-v1 ran over its stop because the stop lived on the Mac. Here the machine stops itself with the per-instance key
Vast.ai puts in the container (`CONTAINER_API_KEY`, `CONTAINER_ID`; docs.vast.ai "docker-environment": "Per-instance
API key for CLI commands from inside the container", with `vastai stop instance $CONTAINER_ID` as its example). A
stopped instance bills storage only and keeps its disk. The key goes from the container's start-up environment into a
mode-600 file that the CLI reads by itself; it never appears on a command line or in a log.

**2a. Ids, key and CLI.** Every command that installs something has a time limit, so a hang cannot hold the machine
before the timer runs; the Mac watches this section live.

    mkdir -p /workspace/sa/out/<RUN>/blocks /workspace/sa/out/<RUN>/env /workspace/sa/blocks && cd /workspace/sa
    echo /workspace/sa/out/<RUN> > /workspace/sa/run_dir; echo <STOP_AT> > /workspace/sa/stop_at
    tr '\0' '\n' < /proc/1/environ | grep -c '^CONTAINER_API_KEY='          # 1 (a count, not the key)
    tr '\0' '\n' < /proc/1/environ | sed -n 's/^CONTAINER_ID=//p' > /workspace/sa/container_id
    ( umask 077; mkdir -p ~/.config/vastai; tr '\0' '\n' < /proc/1/environ | sed -n 's/^CONTAINER_API_KEY=//p' > ~/.config/vastai/vast_api_key )
    timeout 600 apt-get update && DEBIAN_FRONTEND=noninteractive timeout 900 apt-get install -y python3-venv
    python3 -m venv /workspace/sa/vastcli && timeout 600 /workspace/sa/vastcli/bin/pip install -q vastai==1.11.0    # the Mac's version
    /workspace/sa/vastcli/bin/vastai show instance "$(cat /workspace/sa/container_id)" --raw | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['id'], d['actual_status'])"

The last line must print this instance's id and `running`. If it fails, copy the key file to the older path
(`~/.vast_api_key`, mode 600) and try once more. Whether this key may *stop* the instance cannot be tried without
stopping it (`speculative` until the first stop; the docs say yes).

**2b. The timer.**

    cat > /workspace/sa/endstep.sh <<'EOF'
    #!/bin/bash
    # usage: endstep.sh <stop epoch> <grace s>: stops this instance at the stop epoch, or <grace s> after the work ends
    # (WORK_DONE) or a block fails (SETUP_FAILED, RUN_FAILED), unless the Mac holds COPYING (never past the stop epoch).
    # It runs apart from the block scripts, so their failures cannot end it. Each stop call is retried until it succeeds.
    STOP=$1; GRACE=$2; O=$(cat /workspace/sa/run_dir); CID=$(cat /workspace/sa/container_id)
    echo "armed $(date -u +%FT%TZ) stop at $(date -u -d @$STOP +%FT%TZ) instance $CID grace $GRACE s"
    while :; do
      now=$(date +%s); why=""
      [ "$now" -ge "$STOP" ] && why=stop_time
      for m in WORK_DONE RUN_FAILED SETUP_FAILED; do
        if [ -z "$why" ] && [ -f $O/$m ] && [ ! -f $O/COPYING ] && [ "$now" -ge $(( $(stat -c %Y $O/$m) + GRACE )) ]; then why=$m; fi
      done
      [ -n "$why" ] && break
      sleep 30
    done
    echo "stopping ($why) $(date -u +%FT%TZ)"
    until /workspace/sa/vastcli/bin/vastai stop instance "$CID"; do
      echo "stop call failed (exit $?) $(date -u +%FT%TZ); retrying in 60 s"; sleep 60
    done
    echo "stop call accepted $(date -u +%FT%TZ)"
    EOF
    nohup bash /workspace/sa/endstep.sh <STOP_AT> 2700 > /workspace/sa/out/<RUN>/endstep.log 2>&1 &
    sleep 2; cat /workspace/sa/out/<RUN>/endstep.log; pgrep -f endstep.sh     # "armed ..." and a pid

2,700 s is `machine.grace_after_done_min` (45 minutes, ours) for the copy-off; after a stop, copying off needs
`vastai start instance <id>` first (its GPU may be taken by then). The Mac holds the grace with
`ssh ... touch /workspace/sa/out/<RUN>/COPYING` while it copies and removes it after; the hard stop holds regardless.

**If any line of 2a or 2b fails or hits its time limit** (no key, apt-get, pip, the `show instance` check, the timer not
running), the lead destroys the instance at once from the Mac (`echo y | vastai destroy instance <id>`) and tells the
experiment agent: nothing is uploaded to a machine without a working stop. (A plain `sleep`-then-`kill 1` fallback was
considered and left out: the container's PID 1 ignores signals it has no handler for, a kernel rule for a namespace's
init, `recalled`, so it would not reliably end anything; the Mac is at the terminal for this section anyway.)

**2c. The block header** every later script sources (stop C's pattern, after the PR #163 review):

    cat > /workspace/sa/blocks/common.sh <<'EOF'
    # sourced first by every block script, after setting BLOCK (its name) and KIND (SETUP or RUN)
    SA=/workspace/sa; O=$(cat $SA/run_dir); STOP_AT=$(cat $SA/stop_at)
    X=$SA/repo/hear-lab/experiments/2026-12-05-audio-into-wnm3d; S2=$SA/repo/hear-lab/experiments/2026-11-26-step2-audio-check
    set -Eeuo pipefail
    # on any failure: drop the token (setup only: an env block that fails leaves it for the blocks still downloading;
    # setup's own trap removes it once they end), write the manifest of what exists (so section 8's copy-off and --check work),
    # then the marker the timer watches (it stops the machine 45 minutes later; the hard stop stays STOP_AT)
    trap 'rc=$?; echo "$(date -u +%FT%TZ) $BLOCK FAILED (exit $rc) at line $LINENO: $BASH_COMMAND" | tee -a $O/steps.log; if [ "$BLOCK" = setup ]; then rm -f /dev/shm/hft; fi; python3 $S2/src/make_manifest.py $O || true; touch $O/${KIND}_FAILED' ERR
    step() { echo "$(date -u +%FT%TZ) $BLOCK $*" | tee -a $O/steps.log; }
    EOF

A block is a file under `$SA/blocks/` that starts with `BLOCK=<name> KIND=<SETUP|RUN>; source /workspace/sa/blocks/common.sh`
and is started with `nohup bash $SA/blocks/<name>.sh > $O/blocks/<name>.log 2>&1 &`. A command whose failure is allowed
is written `cmd || step "cmd failed, exit $?"` (a command in an `||` list does not fire the trap).

## 3. Upload (from the Mac), only after 2b printed "armed"

    ssh -p <port> root@<host> mkdir -p /workspace/sa/repo /workspace/sa/renders /workspace/sa/inputs /workspace/step2/inputs /workspace/step2/reference_videos /workspace/ec
    cd <REPO> && git archive --format=tar <COMMIT> hear-lab/src $X hear-lab/experiments/2026-11-26-step2-audio-check \
      hear-lab/experiments/2026-12-03-encoder-check hear-lab/experiments/2026-11-29-midasheng-spatial-bringup \
      hear-lab/experiments/2026-11-29-scene-generator hear-lab/experiments/2026-12-01-scored-run-10s \
      hear-lab/experiments/2026-11-20-route-a-checks | ssh -p <port> root@<host> 'tar -x -C /workspace/sa/repo'
    ssh -p <port> root@<host> 'ln -sfn /workspace/sa/repo /workspace/step2/repo; ln -sfn /workspace/sa/repo /workspace/ec/repo'
    rsync -av -e "ssh -p <port>" hear-lab/experiments/2026-11-20-route-a-checks/results/check2-render/render_train_seen_48/ root@<host>:/workspace/sa/renders/
    rsync -av -e "ssh -p <port>" /tmp/stopa_renders.md5 root@<host>:/workspace/sa/inputs/
    rsync -av -e "ssh -p <port>" hear-lab/experiments/2026-11-26-step2-audio-check/results/inputs/telephone.wav root@<host>:/workspace/step2/inputs/
    ssh -p <port> root@<host> 'cp -rs /workspace/sa/renders/. /workspace/step2/reference_videos/'
    ssh -p <port> root@<host> 'umask 077 && cat > /dev/shm/hft' < ~/.cache/huggingface/token    # tmpfs only; deleted after the downloads

The code goes by `git archive` of one commit (not rsync of a working tree), so the machine runs exactly `<COMMIT>`. On
the machine: `cd /workspace/sa/renders && find . -name '*.mp4' | sort | xargs md5sum | diff <(awk '{print $1, $2}' ../inputs/stopa_renders.md5) - && echo RENDERS-MATCH`.

## 4. Setup: three blocks side by side, then the audio (one `setup` block)

The three earlier setups use separate conda installs and paths (route A check 2: `/workspace/miniforge3`,
`/workspace/WNM-3D`; Step 2: `/workspace/step2/miniconda3`; encoder check: its Miniconda under `/workspace/ec`), so
they run at the same time. What they share: `apt-get` (each block's `apt-get install` line gets
`-o DPkg::Lock::Timeout=1200` so it waits for the lock instead of failing), the network (about 90 GB of downloads; a
Hugging Face `429` ends setup with `SETUP_FAILED`: `rm $O/SETUP_FAILED` at once, wait 5 minutes, rerun the failed
block's download lines, which resume, and the rest), and the token in `/dev/shm/hft` (deleted when all three end, or by
the trap on any failure).

**Pins.** Main-v1's lesson: a later `pip install` (timm there) pulled a new torch over the pinned one. In every
environment the pinned stack goes into a constraints file right after it is installed, **every later pip call in that
environment runs with `PIP_CONSTRAINT` set to it**, and each block ends by printing the pinned versions into
`$O/env/` and running `pip check`.

**4a+4b+5, block `env_wnm`** (WNM-3D environment, downloads, conversion; route A check 2's steps 2, 4 and 5 as written
there, its paths, with these changes from its LOG):

- after its torch line:

      cat > /workspace/sa/wnm-constraints.txt <<'EOF'
      torch==2.8.0
      torchvision==0.23.0
      torchaudio==2.8.0
      deepspeed==0.20.0
      flash_attn==2.8.3.post2
      peft==0.5.0
      transformers==4.51.3
      huggingface_hub==0.36.2
      pyarrow==23.0.1
      EOF
      export PIP_CONSTRAINT=/workspace/sa/wnm-constraints.txt

  (the PLAN's pinned Step 1 stack, section 8, from `../2026-11-21-rung1-wnm3d-baseline/env/main-wnm_3d-pip-freeze.txt`;
  transformers 4.51.3 is the version the hub pin below protects; huggingface_hub 0.36.2 because 2.4.0 broke
  transformers 4.51.3; pyarrow 23.0.1 because 26.0.1 needs numpy 2 and the converter did not start: route A check 2 LOG
  2026-11-21). If pip refuses one of these as the release's own requirement conflicts, the block fails: tell the lead,
  do not loosen a pin on the machine.
- instead of `pip install --upgrade huggingface_hub hf_xet`: `pip install huggingface_hub hf_xet` (the constraint fixes
  the hub version); then `pip install pyarrow` (likewise).
- at the end of the environment part: `pip check`, `pip freeze`, `conda list`, `nvcc --version` and WNM-3D HEAD
  (`7fe2d5f93a8dc4e2a5a2ec6fe174746928ecdcbb`) into `$O/env/`, then
  `python -c "import torch, torchvision, torchaudio, deepspeed, flash_attn, peft, transformers, huggingface_hub, pyarrow; [print(m.__name__, m.__version__) for m in (torch, torchvision, torchaudio, deepspeed, flash_attn, peft, transformers, huggingface_hub, pyarrow)]" | tee $O/env/wnm-pins.txt`
  and its sitecustomize check (a printed path means the image has its own: the block fails).
- downloads: route A check 2's five `hf download` lines and its `sha256sum -c` list (about 51 GB). VGGT-Omega: if
  section 0 gave 302, `HF_TOKEN="$(cat /dev/shm/hft)" hf download facebook/VGGT-Omega vggt_omega_1b_512.pt --revision
  1041e80fc0e911235d3426b0a3d9a81075111a53 --local-dir /workspace/WNM-3D/checkpoints`; if 403, the user runs
  `fetch_vggt.sh` in their own terminal as route A check 2's step 4 says, and this block waits for the file
  (`until [ -s /workspace/WNM-3D/checkpoints/vggt_omega_1b_512.pt ]; do sleep 30; done`). Size 4,576,706,117 bytes;
  sha256 recorded.
- conversion: route A check 2's step 5 command, `--render-root /workspace/sa/renders`, output
  `data/interiorgs_lerobot_stopa`. As in check 2, two renders are too short: `matched=46`, 46 episodes (the block checks
  the count). Then the episode list must be stop A's:

      cd $X/src && python stopa_audio.py order --meta /workspace/WNM-3D/data/interiorgs_lerobot_stopa/meta --out $O/order_check.txt
      sha256sum $O/order_check.txt | grep -q '^9828f7e984997d6a1e5cdd6da988e48c6f825cc326b9c38712c42d26bb33fca9 '   # config audio.order_sha256 (the command prints the hash; it does not write it into the file)

**4c, block `env_step2`** (GN0, Step 2's audio environment, RLR, HRTF and the scenes; Step 2 RUN steps 3a to 3e, its
paths), with two changes: the constraints file for `bae` (`torch==2.4.0`, `torchvision==0.19.0`, `torchaudio==2.4.0`)
as in 4a, versions printed into `$O/env/bae-pins.txt`; and in 3d the scene list is ours, with no alignment ids (ours
cover all 46):

    cut -d_ -f1,2 $X/src/stopa_episode_order.txt | sort -u > /workspace/step2/scenes.txt; wc -l < /workspace/step2/scenes.txt

The 3d download loop reads the token from `/dev/shm/hft`, with the file names right after the repo name (`bae`'s `hf`,
huggingface_hub 0.36.2, rejects them after the options; Step 2's several `--include` values are not used, since noise-v1
found huggingface_hub 2.6.0 takes only the first):

    for s in $(cat /workspace/step2/scenes.txt); do
      HF_TOKEN="$(cat /dev/shm/hft)" hf download spatialverse/InteriorGS "$s/3dgs_compressed.ply" "$s/labels.json" "$s/structure.json" \
        "$s/occupancy.json" "$s/occupancy.png" --repo-type dataset --revision 334dfeea4e0241033b4e5de97c01bc7c9c080530 \
        --local-dir data/scene_datasets/InteriorGS
    done

Before 3e's route A test, `mkdir -p /workspace/step2/routea-test-out` (the test writes there and does not create it).

**4d, block `env_ec`** (the `midasheng` environment and E1; encoder check RUN 2d, its first two bullets and its paths:
the scored run's step 3a, the bring-up's steps 3b and 3c, `check_pins.py` ends in "pins OK"), with the constraints
file (`torch==2.8.0`, `torchaudio==2.8.0`, `torchvision==0.23.0`, `scipy==1.16.3`) right after the bring-up installs
torch, then `pip install scipy` under it; versions into `$O/env/midasheng-pins.txt`. Spatial-AST, timm and librosa are
not needed here. Tests (E1's must pass, none skipped; E2's skip without its code):

    conda activate midasheng && cd $SA/repo/hear-lab/experiments/2026-12-03-encoder-check/src
    ENCODER_CHECK_E1_CODE=/workspace/ec/model python -m pytest -q -s test_features.py 2>&1 | tail -3 | tee $O/env/unit-tests-features.txt

**The `setup` block** (started once the three block files are written):

    cat > $SA/blocks/setup.sh <<'EOF'
    BLOCK=setup KIND=SETUP; source /workspace/sa/blocks/common.sh
    step "env_wnm, env_step2, env_ec side by side"
    pids=()
    for b in env_wnm env_step2 env_ec; do bash $SA/blocks/$b.sh > $O/blocks/$b.log 2>&1 & pids+=($!); done
    rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
    [ $rc -eq 0 ] || { step "a setup block failed: see blocks/env_*.log"; false; }
    rm -f /dev/shm/hft; ls ~/.cache/huggingface/token /dev/shm/hft 2>/dev/null && { echo "TOKEN FILE PRESENT"; false; } || true
    step "4e stop A's tests on the machine (real torch)"
    set +u; source /workspace/miniforge3/etc/profile.d/conda.sh && conda activate wnm_3d; set -u
    ( cd $X/src && python -m unittest test_stopa ) > $O/env/unit-tests-stopa.txt 2>&1
    step "6 audio"
    bash $SA/blocks/audio.sh > $O/blocks/audio.log 2>&1
    touch $O/SETUP_DONE; step "setup done"
    nohup bash $SA/blocks/measure.sh > $O/blocks/measure.log 2>&1 &     # section 7 follows at once
    EOF
    nohup bash $SA/blocks/setup.sh > $O/blocks/setup.log 2>&1 &

Each of `env_*.sh` and `audio.sh` starts with its own `BLOCK=... KIND=SETUP; source ...` line, so a failure inside one
writes the manifest and `SETUP_FAILED` itself. Check from the Mac about 45 minutes in: `tail -5 $O/steps.log` and
`ls $O/*_FAILED $O/SETUP_DONE`.

## 6. Audio (block `audio`, started by `setup`)

    cat > $SA/blocks/audio.sh <<'EOF'
    BLOCK=audio KIND=SETUP; source /workspace/sa/blocks/common.sh
    E2=$SA/repo/hear-lab/experiments/2026-11-26-step2-audio-check
    set +u; source /workspace/step2/miniconda3/etc/profile.d/conda.sh; set -u
    step "6a poses (bae, GPU; Step 2 RUN step 4 with our order)"
    set +u; conda activate bae; set -u; cd /workspace/step2/GN0
    python $E2/src/export_poses.py --step2-config $E2/config.yaml --order $X/src/stopa_episode_order.txt --n 46 \
      --alignment-n 46 --reference-videos /workspace/step2/reference_videos --out $O/export > $O/export.log 2>&1
    python3 -c "import json,sys; a=json.load(open('$O/export/alignment.json')); bad=[k for k,v in a.items() if not v.get('frame_counts_equal')]; print('alignment: %d episodes, frame counts not equal: %s' % (len(a), bad)); sys.exit(1 if bad or len(a) != 46 else 0)"
    step "6b render (step2audio, CPU, 16 workers of one thread each)"
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1   # main-v1's pid-limit crash: 1 per worker
    set +u; conda deactivate; conda activate step2audio; set -u; cd $X/src
    python stopa_audio.py render --order stopa_episode_order.txt --poses-dir $O/export \
      --scenes-root /workspace/step2/GN0/data/scene_datasets/InteriorGS --rlr-root /workspace/step2/rlr-audio-propagation \
      --hrtf /workspace/step2/hrtf/mit_kemar_normal_pinna.sofa --sound /workspace/step2/inputs/telephone.wav --out $O/render
    unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS
    step "6c T1 features (midasheng, GPU)"
    set +u; conda deactivate; source /workspace/ec/miniconda3/etc/profile.d/conda.sh; conda activate midasheng; set -u
    python stopa_audio.py features --render-dir $O/render --sound /workspace/step2/inputs/telephone.wav \
      --meta /workspace/WNM-3D/data/interiorgs_lerobot_stopa/meta --e1-model-dir /workspace/ec/model --out $O/audio_tokens
    [ "$(ls $O/audio_tokens/*.npz | wc -l)" -eq 46 ] || { step "not 46 token files"; false; }
    step "audio done"
    EOF

`export_poses.py` exits non-zero unless every episode passes its alignment gate (`alignment.json`: one record per
episode, frame counts equal and pixel differences under Step 2's thresholds), and the check line requires all 46 with
`frame_counts_equal` true: the poses belong to the very videos the converter used. 6b must print preflight PASS and `[done] 46 rendered, 0 failed` (it exits non-zero
otherwise). The encoder check's Miniconda is the one the scored run's 3a installs, with `/workspace/ec` for `/workspace/scored`.
`features_meta.json` holds the provisional gain (`gain.gain_db`, provisional until stop D), every window's level and
the per-episode checks (kept frames = converted length is enforced). Look at `nvidia-smi` once a few minutes into 6c:
the GPU busy.

## 7. Training-side runs (block `measure`, started by `setup`; `wnm_3d`, GPU)

Written before `setup` starts (section 4), with the other block files.

    cat > $SA/launch_env.sh <<EOF
    export NUM_GPUS=1 SAVE_STRATEGY=no SEED=0 AUTO_DOWNLOAD_WEIGHTS=false DEEPSPEED_CFG=zero2 LEARNING_RATE=1e-4
    export INTERIORGS_DATA_ROOT=data/interiorgs_lerobot_stopa PRETRAINED_MODEL_PATH=checkpoints/wnm_3d_stage3_release
    export VGGT_OMEGA_CKPT=checkpoints/vggt_omega_1b_512.pt PYTHONUNBUFFERED=1
    export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 RAYON_NUM_THREADS=8 OPENCV_FOR_THREADS_NUM=8
    export STOPA_CONFIG=$X/config-stopa.yaml STOPA_AUDIO_DIR=$O/audio_tokens PYTHONPATH=$X/src/stopa_hook
    EOF

(written in a shell where `X` and `O` are set: `source /workspace/sa/blocks/common.sh` there is not needed, set them by
hand as in section 2c.) The thread caps are raised from the launcher's 1 to `train.threads` (8, ours; 4 loader workers
of 8 threads stay far below the 7,680-process limit main-v1 hit); the released DeepSpeed config `zero2` (check 2's
offload was for the full fine-tune's optimizer state); S3-18's learning rate and seed. `PYTHONPATH` holds stop A's
start-up hook only; the launcher puts WNM-3D in front of it. In a training process (`LOCAL_RANK` set) the hook ends the
process with exit 3 if `STOPA_CONFIG` is empty, so a run cannot quietly train the released model.

**The trial script** (route A check 2's, with stop A's checks; one trainer run):

    cat > $SA/trial.sh <<'EOF'
    # usage: bash $SA/trial.sh <id> <per_device_bs> <max_steps> [NAME=value ...]   (needs SA, O, X exported)
    # exit 0 FITS, 10 OOM, 3 stop A's change not installed (the release would have been measured), 1 any other failure;
    # the RESULT line is the last line printed and is appended to $O/fits.txt
    set -uo pipefail
    ID=$1; BS=$2; STEPS=$3; shift 3
    RUN=$O/runs/$ID; [ -e "$RUN" ] && { echo "exists: $RUN"; exit 1; }
    set +u; source /workspace/miniforge3/etc/profile.d/conda.sh && conda activate wnm_3d; set -u
    cd /workspace/WNM-3D && source $SA/launch_env.sh
    mkdir -p $O/runs
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw --format=csv -l 1 > "$RUN.nvidia-smi.csv" &
    SMI=$!
    env "$@" PER_DEVICE_BS=$BS MAX_STEPS=$STEPS OUTPUT_DIR=$RUN bash scripts/train/wnm_3d_stage2.sh 2>&1 \
      | stdbuf -oL tr '\r' '\n' | while IFS= read -r line; do printf '%s %s\n' "$(date +%s.%N)" "$line"; done > "$RUN.log"
    RC=${PIPESTATUS[0]}; kill $SMI; echo "exit $RC" >> "$RUN.log"
    if ! grep -q '\[stopa\] installed' "$RUN.log" || [ ! -f "$RUN/stopa_trainable.json" ]; then R="NOT INSTALLED: stop A's change did not load (stop)"; E=3
    elif [ "$RC" -ne 0 ] && grep -q -E 'CUDA out of memory|OutOfMemoryError' "$RUN.log"; then R=OOM; E=10
    elif [ "$RC" -ne 0 ]; then R="FAILED exit $RC"; E=1
    else R=FITS; E=0; fi
    echo "RESULT $ID batch $BS: $R" | tee -a $O/fits.txt
    exit $E
    EOF

**The measure block.** The decisive steps (zero-init, the fit at the training batch, the timed run there, the adapter
size, the overfit check) run first and any failure among them ends the run (`RUN_FAILED`). The optional steps after
them each run only if `stopa_measure.py budget` says their budget plus the 30-minute reserve still fit before
`STOP_AT`, and a failure of one is logged and does not end the run.

    cat > $SA/blocks/measure.sh <<'EOF'
    BLOCK=measure KIND=RUN; source /workspace/sa/blocks/common.sh
    set +u; source /workspace/miniforge3/etc/profile.d/conda.sh && conda activate wnm_3d; set -u
    export SA O X OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
    M="python $X/src/stopa_measure.py"; W="--wnm3d-root /workspace/WNM-3D --dry-run-log $O/dryrun.log --audio-dir $O/audio_tokens"
    TCAP=$(python -c "import sys; sys.path.insert(0, '$X/src'); import stopa_common as C; print(C.load_config()['schedule']['timed_cap_min'])")
    guard() { $M budget --step $1 --stop-at $STOP_AT | tee -a $O/steps.log; }          # exit 1: skip

    step "7a dry run"
    ( cd /workspace/WNM-3D && source $SA/launch_env.sh && DRY_RUN=true PER_DEVICE_BS=1 MAX_STEPS=60 OUTPUT_DIR=$O/runs/dryrun \
        bash scripts/train/wnm_3d_stage2.sh ) > $O/dryrun.log 2>&1
    grep -o 'train_architecture=[^ ]*\|learning_rate=[^ ]*\|seed=[^ ]*\|deepspeed=[^ ]*\|bf16=[^ ]*\|pretrained_model_path=[^ ]*\|interiorgs_data_root=[^ ]*' $O/dryrun.log | tee -a $O/steps.log
    grep -q 'train_architecture=full' $O/dryrun.log      # the release injects no LoRA of its own; ours goes in after the load
    cd $X/src

    step "7b zero-init (item 1)"
    zrc=0; $M zeroinit $W --out $O/zeroinit || zrc=$?
    case $zrc in
      0) step "zero-init passed" ;;
      4) step "zero-init: loss and live checks passed, action block NOT COMPARED (the lead decides; the run goes on)" ;;
      *) step "zero-init FAILED, exit $zrc: stop and tell the lead"; false ;;
    esac

    step "7c fit at the training batch (item 2): the largest of 12, 8, 4, 2, 1 that fits"
    B=""
    for b in 12 8 4 2 1; do
      r=0; bash $SA/trial.sh fit$b $b 3 || r=$?
      find $O/runs/fit$b -name '*.safetensors' -delete 2>/dev/null || true
      if [ $r -eq 0 ]; then B=$b; break; elif [ $r -ne 10 ]; then step "fit$b exit $r: stop"; false; fi
    done
    [ -n "$B" ] || { step "no batch fits"; false; }
    echo $B > $O/training_batch.txt; step "training batch $B"

    step "7d timed run at batch $B (items 3 and 4)"
    bash $SA/trial.sh timed$B $B 60 STOPA_TIME_CAP_MIN=$TCAP
    FITS="fit12:12:0 fit8:8:0 fit4:4:0 fit2:2:0 fit1:1:0 timed$B:$B:10"
    $M fits --runs-dir $O/runs --out $O/fits.json --skip-missing $FITS
    $M adapter --run-dir $O/runs/timed$B --out $O/adapter.json

    step "7e overfit (item 5)"
    N=$(python -c "import json; r=[x for x in json.load(open('$O/fits.json'))['runs'] if x['run']=='timed$B'][0]; print(int(1800 // r['timed_median_s']))")
    bash $SA/trial.sh overfit $B $N STOPA_ONLY_EPISODES=$X/src/stopa_overfit_episodes.txt STOPA_TIME_CAP_MIN=30
    $M losses $W --trained $O/runs/overfit --episodes $X/src/stopa_overfit_episodes.txt --per-episode 8 --overfit-outcome --out $O/overfit_losses
    touch $O/DECISIVE_DONE; step "decisive steps done"

    step "optional steps, in order, each behind the time guard"
    if guard released_losses; then
      $M losses --released $W --per-episode 4 --out $O/released_seen || step "released losses failed, exit $? (optional)"
    fi
    if [ "$B" != 1 ] && guard timed1; then
      bash $SA/trial.sh timed1 1 60 || step "timed1 exit $? (optional)"; FITS="$FITS timed1:1:10"
    fi
    for b in 8 4 2 1; do
      [ "$b" -lt "$B" ] || continue
      if guard extra_fit; then
        bash $SA/trial.sh fit$b $b 3 || step "fit$b exit $? (optional)"
        find $O/runs/fit$b -name '*.safetensors' -delete 2>/dev/null || true
      fi
    done
    $M fits --runs-dir $O/runs --out $O/fits.json --skip-missing $FITS

    step "8 (machine part) environment, listings, manifest"
    cp $X/config-stopa.yaml $O/env/config-stopa.yaml.txt; sha256sum $X/config-stopa.yaml > $O/env/config-stopa.sha256
    ls -la $O/runs > $O/runs_listing.txt
    find $O/runs \( -name '*.safetensors' -o -name 'global_step*' \) | sort > $O/weights_left_on_machine.txt
    python3 $S2/src/make_manifest.py $O
    touch $O/WORK_DONE; step "work done (the timer stops the machine 45 minutes from now unless the Mac holds COPYING)"
    EOF

What the steps mean:

- **7a.** `train_architecture=full` is required (the release injects no LoRA; ours goes in after the weights are loaded);
  the other printed overrides (`learning_rate=1e-4`, `seed=0`, `zero2.json`, bf16 true, the stage 3 path, our data
  root) are read in `steps.log` by the lead and are also in `zeroinit.json` (`overrides`).
- **7b, item 1.** The released forward runs twice on the same batch and seed first; `zeroinit.json` records
  `released_repeat_equal` (and the same for the action block). If the repeat is bit-identical, the installed model must
  be bit-identical to it; if not, the rule fixed now (`measure.zeroinit_noise_factor`, 2, ours) is that every compared
  value may differ from the release by at most twice the repeat's own largest difference, and the two live checks (a
  small random audio output projection, a small random LoRA B) must move the loss by more than that. Exit 0: pass.
  Exit 2: a difference or a dead path: the run ends and the lead decides. Exit 4: passed, but the release's inference
  call did not accept a training batch, so the action block was not compared (recorded; the lead decides; the run goes on).
- **7c, item 2.** The first trial's log shows the "[stopa]" lines ("hook armed", "data hook installed", "BaseExperiment
  wrapped", "installed: {...}", "step logger attached; save_lora_only=True"); `trial.sh` ends a run with exit 3 if
  "installed" or `stopa_trainable.json` is missing, which ends the run, and `stopa_measure.py fits` refuses (exit 2) any
  run whose `stopa_trainable.json` is missing or whose trainable count is not the config's 616,083,456.
- **7d, items 3 and 4.** `fits.json`: per run the result, peak allocated and peak reserved GPU memory (route A check 2's
  step logger), and for the timed runs the median, mean, min and max seconds per step, samples per second and the GPU
  utilisation over the timed window. If the 35-minute cap stopped the timed run early, `stopa_time_cap.json` in its
  folder says at which step, and the timing is over the steps that ran. `adapter.json`: bytes on disk and parameter
  groups of the saved trainable weights. The weights stay on the machine (open decision O4) unless the lead says otherwise.
- **7e, item 5** (`_standards/07` sanity check 1): the 8 episodes of `src/stopa_overfit_episodes.txt`, batch B, as many
  steps as 30 minutes hold at the measured median (so the learning-rate warm-up and decay fit inside), with the time cap
  as a guard. `$O/runs/overfit/stopa_sampling.json` must show 8 sampled trajectories (the lead reads it). The 8 episodes
  are in one scene (0863_841785) because all 46 of route A check 2's converted episodes are: a pick across scenes is not
  possible from these renders.

**The plan's outcome** (PLAN stop A item 5, written before the run): the action loss with intact audio below that with
ears exchanged on those episodes; if not, training is not asked for. `losses_summary.json` field
`plan_overfit_outcome` gives the mean over the 8 episodes of (intact minus exchanged) action loss, its sign, how many
episodes have intact lower, and the outcome: a negative mean is "intact below exchanged", zero or positive is "training
is not asked for". The plan gives no numeric margin and none is added here; the reading is the plan's. Per-episode
means, audio off, and the total loss are reported beside it.

**Starting it all.** After section 3's upload, write `common.sh` (done in 2c), `launch_env.sh`, `trial.sh`, the five
block files (`env_wnm`, `env_step2`, `env_ec`, `audio`, `measure`) and `setup.sh`, then start `setup` (section 4).
From then on the machine runs to `WORK_DONE` or a `*_FAILED` marker without the Mac. Look from the Mac at about 45
minutes (setup), 1.2 h (zero-init), 2 h (training batch and timing) and 2.8 h (overfit) after create: one
`tail -5 $O/steps.log; ls $O/*_FAILED $O/*DONE` each time.

## 8. Copy-off, check, destroy, ledger

The machine part (configuration copy and hash, listings, manifest, `WORK_DONE`) is the end of `measure.sh`; after a
failure the trap has already written the manifest of what exists. On the Mac (into the main checkout; impulse
responses, clips and weights stay behind), holding the grace while copying:

    ssh -p <port> root@<host> touch /workspace/sa/out/<RUN>/COPYING
    rsync -av --exclude '*.safetensors' --exclude 'global_step*' --exclude brirs.npy --exclude 'clips/' --exclude '*.mp4' \
      -e "ssh -p <port>" root@<host>:/workspace/sa/out/<RUN>/ <REPO>/$X/results/<RUN>/
    rsync -av -e "ssh -p <port>" root@<host>:/workspace/sa/out/<RUN>/endstep.log <REPO>/$X/results/<RUN>/
    cd <REPO>/$X && /opt/homebrew/bin/python3.11 ../2026-11-26-step2-audio-check/src/make_manifest.py results/<RUN> --check | /usr/bin/grep -v '^missing '; echo "exit ${PIPESTATUS[0]}"
    ssh -p <port> root@<host> 'ls ~/.cache/huggingface/token /dev/shm/hft; rm -f /workspace/sa/out/<RUN>/COPYING'   # both absent

No "differs" or "not listed" line; the "missing" lines are exactly the excluded files. If the machine already stopped
itself (`endstep.log` or `vastai show instances` says stopped), `vastai start instance <id>` for the copy-off first; if it
cannot start (its GPU taken), tell the lead. Then:

    vastai show user                                   # credit before
    echo y | vastai destroy instance <id>
    vastai show instances                              # the instance is gone
    vastai show user                                   # credit after

Then the ledger row in `../../compute/vastai-rentals.csv` from `vastai`'s own numbers (instance, GPU, price, hours,
total; the credit before and after) and the `LOG.md` entry (machine, price, hours, cost, the estimate of "Time" beside
it, every result, and which optional steps the guard skipped): the experiment lead's. `instance.json` stays on the Mac
and is never committed. What is committed is the lead's call after a scan (`fits.json`, `zeroinit.json`,
`adapter.json`, the loss summaries, `steps.log`; never scene-derived audio, poses or tokens).

## Known from stopa-v1 (2026-12-05; LOG 2026-12-06 stopa-v1)

Fixed in the text above after the run: the 4a order check now compares the file's sha256 (`stopa_audio.py order` prints the hash and does not write it into the file); `common.sh`'s trap drops the token only in the `setup` block (a failing env block's trap had deleted it while another block was still downloading); 4c gives the InteriorGS loop with the file names right after the repo name, and the `mkdir` for the route A test's output folder; 7e passes the overfit episode list by absolute path (the losses command changes into the WNM-3D folder before it reads the list). Not fixed (another experiment's code, and not used by stop A): the encoder check's `test_store_merge_dedupe` failed 4 of 5 times on stopa-v1's overlay filesystem, which stamps files to about 1 ms, so the test's two quick writes tie. `--check` in section 8 also prints "differs" for the files written after the manifest (`steps.log` and the last block's log) and "not listed" for `WORK_DONE` and the Mac's `instance.json`; these are expected. The quote's cap counted the hourly rate only: stopa-v1's 92.9 GB of downloads at 0.039 USD/GB (3.63 USD) put the bill over it, so a quote reads the offer's download price too.
