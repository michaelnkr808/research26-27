# Stop A on the rented machine: how to run it

What this does (PLAN.md section 6, "Stop A"; quote in section 8): on one rented A100 80 GB, WNM-3D's released stage 3
model with stop A's change (`src/stopa_patch.py`: LoRA rank 128 on the attention projections and a zero-initialised
audio cross-attention in every block, everything else frozen) is (1) checked against the released model at step 0,
(2) fit-tested at batch 1, 2, 4, 8 and 12, (3) timed for 50 steps after 10 warm-up at the largest batch that fits and
at batch 1, (4) its saved trainable weights sized, (5) overfit on 8 episodes for at most 30 minutes, and (6) the
released model's step-0 loss is read on the 46 seen episodes (and on development episodes if stop B made them). The
audio is real: Step 2's pipeline along route A check 2's 46 converted reference paths, encoded by E1's T1. Values:
`config-stopa.yaml`. Code and file formats: `CODE.md`, "Stop A". Nothing here changes a WNM-3D, GN0 or earlier
experiment file.

**Only with the owner's yes for this rental** (in the experiment window; the quote states machine, price, hours, total).

Placeholders: `<REPO>` this repo on the Mac (main checkout), `<COMMIT>` the commit the code is sent from, `<RUN>` the
run name (e.g. `stopa-v1`), `<id>` the instance, `<host>` and `<port>` from `vastai ssh-url <id>`. Shell variables on
the machine: `SA=/workspace/sa`, `X=$SA/repo/hear-lab/experiments/2026-12-05-audio-into-wnm3d`, `O=$SA/out/<RUN>`
(set them in every new shell and block script). Earlier RUN files are followed **with their own machine paths**
(`/workspace/WNM-3D` and `/workspace/miniforge3` for route A check 2, `/workspace/step2` for Step 2, `/workspace/ec` for
the encoder check), so their commands and `fetch_vggt.sh` work unchanged.

Every long block runs on the machine as a script under `nohup` that ends by writing `<name>.done` holding its exit
code (main-v1: the host dropped SSH sessions), and is read back from its log:

    run_block() { local n=$1 s=$2; nohup bash -c "bash $s; echo \$? > $O/blocks/$n.done" > $O/blocks/$n.log 2>&1 & }

(`$s` is a block script under `$SA/blocks/`, written with a heredoc first). Look at a block's log once when it should
be done, not in a loop (`_standards/05`).

## Time (each part from a measured run; the sum is `speculative`)

- create to SSH and the end-step timer armed: minutes.
- WNM-3D environment, checkpoint and VGGT-Omega, checked: about 22 min (route A check 2, LOG 2026-11-21: created 01:21:17Z, checksums done 01:43:09Z).
- GN0, the Step 2 audio environment, RLR and the scenes: about 10 min (Step 2 LOG 2026-11-29).
- MiDashengLM-Spatial environment and model (33.5 GB): about 36 min (encoder check PLAN section 8).
- Conversion of the 48 renders: minutes (route A check 2; its stop rule was 30 min).
- Pose export, 46 episodes: about 1 min (Step 2: about 1 s per episode).
- Audio render, 46 episodes on 16 workers: a few minutes (Step 2: 10.1 s per episode on one worker).
- T1 features, 1,730 windows, intact and ears exchanged: about 12 min (main-v1: E1 0.21 s per 10 s file on an A100).
- Zero-init check and the released losses: about 15 min (route A check 2: launch to training start 274 s).
- Fit tests, 5 batches of 3 steps: about 35 min (route A check 2: launch 274 s, first step 115.5 s with offload, OOM trials about 3 min).
- Timed runs, 2 x 60 steps: unknown, the step time is the measurement (PLAN allows 1.5 h).
- Overfit (30-minute cap) and its losses: about 45 min.
- Summaries, copy-off, destroy: about 15 min.

About 4 h in all; **the on-machine end step stops the instance 5 h after create** (PLAN section 8), whatever the Mac
is doing.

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

If 403: VGGT-Omega comes from the lead's token typed by the user in route A check 2's `fetch_vggt.sh` (section 4b),
which needs the owner at a terminal: say so before renting.

## 1. Machine

One on-demand Linux x86-64 instance, **one A100 SXM4 80 GB** (the quoted offer, or by the owner's fallback rule the next
A100 80 GB with at least 32 cores and reliability at least 0.99 at or under the quoted price), **a driver for CUDA 12.9
or newer** (WNM-3D's cu129 wheels; route A check 2: about 575 or newer), at least 64 GB RAM, **300 GB disk**, image
`nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04` (main-v1's). Disk, from our records: WNM-3D checkpoints about 51 GB
and VGGT-Omega 4,576,706,117 bytes (route A check 2 RUN step 4), the E1 model 33.5 GB (bring-up config, 7 shards),
three conda environments, one or two InteriorGS scenes, the conversion, Step 2's impulse responses, and each run's
saved trainable weights.

**Known size of the trainable part (bears on O4):** 1,333,776,384 trainable parameters, from the config by
`stopa_patch.expected_trainable` (LoRA 188,743,680; audio projector 11,833,344; audio cross-attention in all 30 blocks
1,133,199,360), so **about 1.1 B in the audio cross-attention alone and about 5.3 GB per save in float32** (2.7 GB if
saved in bfloat16). Every run that ends with a save (the timed runs, the overfit run) writes one such file; each
run's `stopa_trainable.json` records the count on the real model, which must equal this.

    vastai create instance <offer> --image nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04 --disk 300 --ssh --direct
    mkdir -p <REPO>/$X/results/<RUN> && vastai show instance <id> --raw > <REPO>/$X/results/<RUN>/instance.json   # never uploaded, never committed
    vastai attach ssh <id> "$(cat ~/.ssh/id_ed25519.pub)"                                                     # the team account has no key on file
    vastai ssh-url <id>
    python3 -c "import json; print(int(json.load(open('<REPO>/$X/results/<RUN>/instance.json'))['start_date']) + 5*3600)"   # <STOP_EPOCH>

## 2. The on-machine end step (first thing on the machine)

Main-v1 ran over its stop because the stop lived on the Mac. Here the machine stops itself with the per-instance key
Vast.ai puts in the container (`CONTAINER_API_KEY`, `CONTAINER_ID`; docs.vast.ai "docker-environment": "Per-instance
API key for CLI commands from inside the container", with `vastai stop instance $CONTAINER_ID` as its example). A
stopped instance bills storage only and keeps its disk. The key goes from the container's start-up environment into a
mode-600 file; it never appears on a command line or in a log.

    mkdir -p /workspace/sa/out/<RUN>/blocks /workspace/sa/out/<RUN>/env /workspace/sa/blocks && cd /workspace/sa
    E=/workspace/sa/out/<RUN>/env; date -u +%FT%TZ > $E/login_utc.txt; nvidia-smi > $E/nvidia-smi.txt; nproc > $E/nproc.txt
    free -g > $E/free.txt; df -h > $E/df.txt; date +%Z > $E/timezone.txt    # UTC (stopa_measure reads nvidia-smi times as UTC)
    apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y python3-venv git wget curl rsync file binutils libgl1 libglib2.0-0
    python3 -m venv /workspace/sa/vastcli && /workspace/sa/vastcli/bin/pip install vastai==1.11.0    # the Mac's version
    tr '\0' '\n' < /proc/1/environ | grep -c '^CONTAINER_API_KEY='          # 1 (a count, not the key)
    tr '\0' '\n' < /proc/1/environ | sed -n 's/^CONTAINER_ID=//p' > /workspace/sa/container_id
    ( umask 077; mkdir -p ~/.config/vastai; tr '\0' '\n' < /proc/1/environ | sed -n 's/^CONTAINER_API_KEY=//p' > ~/.config/vastai/vast_api_key )
    /workspace/sa/vastcli/bin/vastai show instance "$(cat /workspace/sa/container_id)" --raw | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['id'], d['actual_status'])"

The last line must print this instance's id and `running`. If it fails, copy the file to the older key path
(`~/.vast_api_key`, mode 600) and try again; if that fails too, **stop and tell the lead**: without it the stop would
again live on the Mac. Whether this key may *stop* the instance cannot be tried without stopping it (`speculative`
until the first end step runs; the docs say yes). Then the timer:

    cat > /workspace/sa/endstep.sh <<'EOF'
    # usage: endstep.sh <stop epoch>: stops this instance at that time, or 45 minutes after /workspace/sa/out/*/ALL.done
    STOP=$1; GRACE_S=$((45*60)); CID=$(cat /workspace/sa/container_id)
    echo "armed $(date -u +%FT%TZ) stop at $(date -u -d @$STOP +%FT%TZ) instance $CID"
    while :; do
      now=$(date +%s); d=$(ls /workspace/sa/out/*/ALL.done 2>/dev/null | head -1)
      if [ -n "$d" ] && [ $((now - $(stat -c %Y "$d"))) -ge $GRACE_S ]; then why="all done + grace"; break; fi
      [ "$now" -ge "$STOP" ] && { why="stop time"; break; }
      sleep 30
    done
    echo "stopping ($why) $(date -u +%FT%TZ)"
    /workspace/sa/vastcli/bin/vastai stop instance "$CID"
    EOF
    nohup bash /workspace/sa/endstep.sh <STOP_EPOCH> > /workspace/sa/out/<RUN>/endstep.log 2>&1 &
    sleep 2; cat /workspace/sa/out/<RUN>/endstep.log; pgrep -f endstep.sh     # "armed ..." and a pid

The 45 minutes after the last block (`machine.grace_after_done_min`, ours) are for the copy-off; after a stop, copying
off needs `vastai start instance <id>` first.

## 3. Upload (from the Mac)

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

## 4. Setup (blocks under nohup; torch pinned in every environment)

Main-v1's lesson: a later `pip install` (timm there) pulled a new torch over the pinned one. In every environment the
torch trio goes into a constraints file right after it is installed, **every later pip call in that environment runs
with `PIP_CONSTRAINT` set to it**, and each block ends by printing the three versions.

**4a. WNM-3D environment** (route A check 2 RUN step 2, its paths; block `env_wnm`), as written there with three
changes from its LOG: after the torch line, `printf 'torch==2.8.0\ntorchvision==0.23.0\ntorchaudio==2.8.0\n' >
/workspace/sa/wnm-constraints.txt; export PIP_CONSTRAINT=/workspace/sa/wnm-constraints.txt`; instead of `pip install
--upgrade huggingface_hub hf_xet`, `pip install huggingface_hub==0.36.2 hf_xet` (2.4.0 broke transformers 4.51.3);
then `pip install pyarrow==23.0.1` (26.0.1 needs numpy 2; the converter did not start). Then `pip check`, the
environment record of that step into `$O/env/` (`pip freeze`, `conda list`, `nvcc --version`, WNM-3D HEAD
`7fe2d5f93a8dc4e2a5a2ec6fe174746928ecdcbb`) and its sitecustomize check (a printed path means the image has its own:
stop and tell the lead).

**4b. Downloads** (route A check 2 RUN step 4, unchanged; about 51 GB plus VGGT-Omega): its five `hf download` lines
and its `sha256sum -c` list. VGGT-Omega: if section 0 gave 302, `HF_TOKEN="$(cat /dev/shm/hft)" hf download
facebook/VGGT-Omega vggt_omega_1b_512.pt --revision 1041e80fc0e911235d3426b0a3d9a81075111a53 --local-dir
/workspace/WNM-3D/checkpoints`; if 403, the user runs `fetch_vggt.sh` in their own terminal as that step says. Size
4,576,706,117 bytes; sha256 recorded.

**4c. GN0, Step 2's audio environment, RLR, HRTF and the scenes** (Step 2 RUN steps 3a to 3e, its paths; block
`env_step2`), with two changes: the constraints file for `bae` (`torch==2.4.0`, `torchvision==0.19.0`,
`torchaudio==2.4.0`) as in 4a; and in 3d the scene list is ours, with no alignment ids (ours cover all 46):

    cut -d_ -f1,2 $X/src/stopa_episode_order.txt | sort -u > /workspace/step2/scenes.txt; wc -l < /workspace/step2/scenes.txt

The 3d download loop reads the token from `/dev/shm/hft` as written. After 4b and 4c: `rm -f /dev/shm/hft` and the
token-file check at the end of Step 2's 3d (`no token file`).

**4d. The `midasheng` environment and E1** (encoder check RUN 2d, its first two bullets and its paths: the scored run's
step 3a, the bring-up's steps 3b and 3c, `check_pins.py` ends in "pins OK"), with the constraints file
(`torch==2.8.0`, `torchaudio==2.8.0`, `torchvision==0.23.0`) right after the bring-up installs torch, then
`pip install scipy==1.16.3` under it. Spatial-AST, timm and librosa are not needed here. Tests:

    conda activate midasheng && cd /workspace/sa/repo/hear-lab/experiments/2026-12-03-encoder-check/src
    ENCODER_CHECK_E1_CODE=/workspace/ec/model python -m pytest -q -s test_features.py 2>&1 | tail -3 | tee $O/env/unit-tests-features.txt

E2's tests skip without its code; E1's must pass, none of them skipped.

**4e. Stop A's own tests on the machine** (wnm_3d environment, real torch; all must pass):

    source /workspace/miniforge3/etc/profile.d/conda.sh && conda activate wnm_3d
    cd $X/src && python -m unittest test_stopa 2>&1 | tail -3 | tee $O/env/unit-tests-stopa.txt

## 5. Conversion (route A check 2 RUN step 5, its command and checks; output `data/interiorgs_lerobot_stopa`)

`--render-root /workspace/sa/renders` and the train_seen parquet from 4b. Its checks say 48; as in check 2, two
renders are too short, so `matched=46` and 46 episodes. Then the episode list must be stop A's:

    cd $X/src && python stopa_audio.py order --meta /workspace/WNM-3D/data/interiorgs_lerobot_stopa/meta --out $O/order_check.txt
    # "46 ids, sha256 9828f7e9...", equal to config-stopa.yaml audio.order_sha256; if not, stop

## 6. Audio

**6a. Poses** (`bae`, GPU; Step 2 RUN step 4 with our order):

    conda activate bae && cd /workspace/step2/GN0
    E2=/workspace/sa/repo/hear-lab/experiments/2026-11-26-step2-audio-check
    python $E2/src/export_poses.py --step2-config $E2/config.yaml --order $X/src/stopa_episode_order.txt --n 46 \
      --alignment-n 46 --reference-videos /workspace/step2/reference_videos --out $O/export 2>&1 | tee $O/export.log

Exit 0, and every episode in `$O/export/alignment.json` with `frame_counts_equal` true (the poses belong to the very
videos the converter used). Anything else: stop and tell the lead.

**6b. Render** (`step2audio`, CPU; block `render`):

    cd $X/src && python stopa_audio.py render --order stopa_episode_order.txt --poses-dir $O/export \
      --scenes-root /workspace/step2/GN0/data/scene_datasets/InteriorGS --rlr-root /workspace/step2/rlr-audio-propagation \
      --hrtf <Step 2 3c's KEMAR .sofa path> --sound /workspace/step2/inputs/telephone.wav --out $O/render

Preflight PASS and `[done] 46 rendered, 0 failed`, else stop.

**6c. T1 features** (`midasheng`, GPU; block `features`):

    cd $X/src && python stopa_audio.py features --render-dir $O/render --sound /workspace/step2/inputs/telephone.wav \
      --meta /workspace/WNM-3D/data/interiorgs_lerobot_stopa/meta --e1-model-dir /workspace/ec/model --out $O/audio_tokens

46 `.npz` files; `features_meta.json` holds the provisional gain (`gain.gain_db`), every window's level and the per-episode
checks (kept frames = converted length is enforced). Look at `nvidia-smi` once a few minutes in: the GPU busy.

## 7. Training-side runs (`wnm_3d`, GPU)

    cat > $SA/launch_env.sh <<EOF
    export NUM_GPUS=1 SAVE_STRATEGY=no SEED=0 AUTO_DOWNLOAD_WEIGHTS=false DEEPSPEED_CFG=zero2 LEARNING_RATE=1e-4
    export INTERIORGS_DATA_ROOT=data/interiorgs_lerobot_stopa PRETRAINED_MODEL_PATH=checkpoints/wnm_3d_stage3_release
    export VGGT_OMEGA_CKPT=checkpoints/vggt_omega_1b_512.pt PYTHONUNBUFFERED=1
    export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 RAYON_NUM_THREADS=8 OPENCV_FOR_THREADS_NUM=8
    export STOPA_CONFIG=$X/config-stopa.yaml STOPA_AUDIO_DIR=$O/audio_tokens PYTHONPATH=$X/src/stopa_hook
    EOF

The thread caps are raised from the launcher's 1 to `train.threads` (8, ours; 4 loader workers of 8 threads stay far
below the 7,680-process limit main-v1 hit); the released DeepSpeed config `zero2` (check 2's offload was for the full
fine-tune's optimizer state); S3-18's learning rate and seed. `PYTHONPATH` holds stop A's start-up hook only; the
launcher puts WNM-3D in front of it.

**7a. Dry run** (the overrides every later step uses):

    cd /workspace/WNM-3D && source $SA/launch_env.sh
    DRY_RUN=true PER_DEVICE_BS=1 MAX_STEPS=60 OUTPUT_DIR=$O/runs/dryrun bash scripts/train/wnm_3d_stage2.sh | tee $O/dryrun.log
    grep -o 'train_architecture=[^ ]*\|learning_rate=[^ ]*\|seed=[^ ]*\|deepspeed=[^ ]*\|bf16=[^ ]*\|pretrained_model_path=[^ ]*\|interiorgs_data_root=[^ ]*' $O/dryrun.log

`train_architecture=full` (the release injects no LoRA; ours goes in after the weights are loaded), `learning_rate=1e-4`,
`seed=0`, `zero2.json`, bf16 true, the stage 3 path, our data root.

**7b. Zero-init check and the released model's losses** (items 1 and 6):

    cd $X/src
    python stopa_measure.py zeroinit --wnm3d-root /workspace/WNM-3D --dry-run-log $O/dryrun.log --audio-dir $O/audio_tokens --out $O/zeroinit; echo "exit $?"
    python stopa_measure.py losses --released --wnm3d-root /workspace/WNM-3D --dry-run-log $O/dryrun.log --audio-dir $O/audio_tokens --per-episode 4 --out $O/released_seen

Exit 0: the loss parts and the first action block are bit-identical, and a small random audio output projection and a
small random LoRA B each change the loss (both paths are connected). Exit 2: a difference: stop and tell the lead.
Exit 4: the release's inference call did not accept a training batch, so the action block was not compared (the loss
comparison is in `zeroinit.json`); the lead decides, and 7c does not depend on it. Item 6's development half runs only
if stop B produced a converted development set: the same `losses --released` with `--data-root <that set>`, without
`--audio-dir`, `--out $O/released_dev`; otherwise it is reported as not measured.

**7c. Fit tests** (item 2). Route A check 2's `trial.sh` with stop A's checks:

    cat > $SA/trial.sh <<'EOF'
    # usage: bash $SA/trial.sh <id> <per_device_bs> <max_steps> [NAME=value ...]   (needs SA, O, X exported)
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
    grep -q '\[stopa\] installed' "$RUN.log" || echo "RESULT $ID: STOPA NOT INSTALLED (stop)"
    if [ "$RC" -ne 0 ] && grep -q -E 'CUDA out of memory|OutOfMemoryError' "$RUN.log"; then echo "RESULT $ID: OOM"
    elif [ "$RC" -ne 0 ]; then echo "RESULT $ID: FAILED exit $RC"
    else echo "RESULT $ID: FITS"; fi
    EOF
    export SA O X
    for B in 1 2 4 8 12; do bash $SA/trial.sh fit$B $B 3 | tee -a $O/fits.txt; tail -1 $O/fits.txt | grep -q "FITS" || break; done

(as a block). In the first minute of the first trial, `grep '\[stopa\]' $O/runs/fit1.log` shows "hook armed", "data
hook installed", "BaseExperiment wrapped", "installed: {...}" and "step logger attached; save_lora_only=True", and
`$O/runs/fit1/stopa_trainable.json` exists; if not, stop the trial (`pkill -f experiment.py`): it would be training the
released model. After each fit trial delete its saved weights (`find $O/runs/<id> -name '*.safetensors' -delete`).

**7d. Timed runs** (items 3 and 4); B = the largest batch that fit:

    bash $SA/trial.sh timed$B $B 60; bash $SA/trial.sh timed1 1 60
    cd $X/src
    python stopa_measure.py fits --runs-dir $O/runs --out $O/fits.json fit1:1:0 fit2:2:0 fit4:4:0 fit8:8:0 fit12:12:0 timed$B:$B:10 timed1:1:10
    python stopa_measure.py adapter --run-dir $O/runs/timed$B --out $O/adapter.json

(list only the fit runs that exist.) `fits.json`: per run the result, peak allocated and peak reserved GPU memory (route
A check 2's step logger), and for the timed runs the median, mean, min and max seconds per step, samples per second and
the GPU utilisation over the timed window. `adapter.json`: bytes on disk and parameter groups of the saved trainable
weights (item 4). The weights stay on the machine (open decision O4) unless the lead says otherwise.

**7e. Overfit** (item 5; `_standards/07` sanity check 1): the 8 episodes of `src/stopa_overfit_episodes.txt`, batch B,
as many steps as 30 minutes hold at the measured median (so the learning-rate warm-up and decay fit inside), with the
time cap as a guard:

    N=$(python -c "import json; r=[x for x in json.load(open('$O/fits.json'))['runs'] if x['run']=='timed$B'][0]; print(int(1800 // r['timed_median_s']))")
    bash $SA/trial.sh overfit $B $N STOPA_ONLY_EPISODES=$X/src/stopa_overfit_episodes.txt STOPA_TIME_CAP_MIN=30
    python stopa_measure.py losses --wnm3d-root /workspace/WNM-3D --dry-run-log $O/dryrun.log --audio-dir $O/audio_tokens \
      --trained $O/runs/overfit --episodes stopa_overfit_episodes.txt --per-episode 8 --overfit-outcome --out $O/overfit_losses

`$O/runs/overfit/stopa_sampling.json` must show 8 sampled trajectories. The 8 episodes are in one scene
(0863_841785) because all 46 of route A check 2's converted episodes are: a pick across scenes is not possible from
these renders.

**The plan's outcome** (PLAN stop A item 5, written before the run): the action loss with intact audio below that with
ears exchanged on those episodes; if not, training is not asked for. `losses_summary.json` field
`plan_overfit_outcome` gives the mean over the 8 episodes of (intact minus exchanged) action loss, its sign, how many
episodes have intact lower, and the outcome: a negative mean is "intact below exchanged", zero or positive is "training
is not asked for". The plan gives no numeric margin and none is added here; the reading is the plan's. Per-episode
means, audio off, and the total loss are reported beside it.

## 8. Manifest, copy-off, check, destroy

    touch $O/ALL.done                     # starts the end step's 45-minute grace
    cp $X/config-stopa.yaml $O/env/config-stopa.yaml.txt; ls -la $O/runs > $O/runs_listing.txt
    find $O/runs \( -name '*.safetensors' -o -name 'global_step*' \) | sort > $O/weights_left_on_machine.txt
    python /workspace/sa/repo/hear-lab/experiments/2026-11-26-step2-audio-check/src/make_manifest.py $O

On the Mac (into the main checkout; impulse responses, clips and weights stay behind):

    rsync -av --exclude '*.safetensors' --exclude 'global_step*' --exclude brirs.npy --exclude 'clips/' --exclude '*.mp4' \
      -e "ssh -p <port>" root@<host>:/workspace/sa/out/<RUN>/ <REPO>/$X/results/<RUN>/
    cd <REPO>/$X && /opt/homebrew/bin/python3.11 ../2026-11-26-step2-audio-check/src/make_manifest.py results/<RUN> --check | /usr/bin/grep -v '^missing '; echo "exit ${PIPESTATUS[0]}"

No "differs" or "not listed" line; the "missing" lines are exactly the excluded files. Then on the machine the token
check (`ls ~/.cache/huggingface/token /dev/shm/hft`: both absent); on the Mac read the credit (`vastai show user`),
`vastai destroy instance <id>`, read the credit again. The LOG entry (machine, price, hours, cost, every result) is the
lead's. `instance.json` stays on the Mac and is never committed. What is committed is the lead's call after a scan
(`fits.json`, `zeroinit.json`, `adapter.json`, the loss summaries; never scene-derived audio, poses or tokens).
