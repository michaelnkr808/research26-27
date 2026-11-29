# Step 2: how to run it

What this does, in one breath: on one rented Linux machine with a GPU, it renders the reference-path video of each chosen train_seen episode with GN0's own renderer and records the camera pose of every frame; then, on the CPU, it puts a looping telephone ring at the target object, renders what a KEMAR head at each frame's pose hears (RLR, SoundSpaces 2.0 settings), checks whether the left/right timing cue points to the right side, and writes clips, pictures and a summary. Design and pass bar: `PLAN.md`. Every parameter: `config.yaml`.

Renting, the hourly price and destroying the instance are the experiment lead's (`../../STANDARDS.md`, "Where experiments run"); each rental needs the lead's own OK. Nothing here rents anything.

Placeholders: `<REPO>` the research26-27 main checkout on the Mac (not a worktree: `git worktree remove` deletes gitignored files; it may have any branch checked out, because the code is sent with `git archive <COMMIT>` and the results folder gets this experiment's `results/.gitignore` from `<COMMIT>` first, step 0), `<COMMIT>` the commit of this folder that is run, `<host>` and `<port>` the instance's SSH address, `<RUN>` the run folder name (`batch1-v1` for the first batch, `full-v1` for the full set; a rerun gets the next `-v<N>`), `<N>` the number of episodes (12 for batch 1, `config.yaml` `episodes.full_set_n` for the full set), `<W>` the worker count (the machine's CPU cores, at most `<N>`).

## 0. On the Mac, before renting

**0-pre. The results folder in the main checkout** (added 2026-11-29: the main checkout may be on another session's branch, where this folder and its `.gitignore` do not exist; without the allow list, rendered audio would show as untracked files there):

    D=<REPO>/hear-lab/experiments/2026-11-26-step2-audio-check/results
    mkdir -p $D
    [ -f $D/.gitignore ] || git -C <REPO> show <COMMIT>:hear-lab/experiments/2026-11-26-step2-audio-check/results/.gitignore > $D/.gitignore
    git -C <REPO> check-ignore -q $D/inputs/telephone.wav && git -C <REPO> check-ignore -q $D/<RUN>/render/clips/x.wav && echo "ignored OK"   # must print "ignored OK"

**0a. The telephone ring** (third-party file, not in git). Done by the lead on 2026-11-26; the hashes are in `config.yaml` (`sound.archive_sha256`, `sound.wav_sha256`). The file name is the AudioGoal default, `telephone.wav` under `sounds/1s_all/` (SoundSpaces README tree, lines 51 to 53, at `287184f`). The archive is 671 MB, not the 13 MB the README says, and it is a plain GNU tar despite the `.xz` name, so it is listed and extracted with `tar -tf` / `tar -xf` (no `-J`). To repeat or check it:

    mkdir -p <REPO>/hear-lab/experiments/2026-11-26-step2-audio-check/results/inputs/ss-sounds
    cd <REPO>/hear-lab/experiments/2026-11-26-step2-audio-check/results/inputs/ss-sounds
    curl -fL -o sounds.tar.xz http://dl.fbaipublicfiles.com/SoundSpaces/sounds.tar.xz
    ls -l sounds.tar.xz && file sounds.tar.xz             # about 671 MB, "POSIX tar archive (GNU)"
    shasum -a 256 sounds.tar.xz                           # 84152771a1a961b8461c397ef8b825c2727bba1b627aa2a61e26a734d352d8f8
    tar -tf sounds.tar.xz | grep -i telephone             # sounds/1s_all/telephone.wav
    tar -xf sounds.tar.xz sounds/1s_all/telephone.wav
    file sounds/1s_all/telephone.wav                      # RIFF WAVE, 1 channel, 44100 Hz, 32-bit float, 1.000 s
    shasum -a 256 sounds/1s_all/telephone.wav             # 3522b2ebadc2893d09bcff02755bee6471029579897eec750745a711673fe9bd
    cp sounds/1s_all/telephone.wav ../telephone.wav

The URL is `http` as the SoundSpaces README gives it (not `https`); the sha256 check is what makes the download trustworthy, and `render_audio.py` checks the wav's sha256 again on the machine. Before the run, the lead's confirmation of the PROPOSED values is committed too (`direction_check.proposals_confirmed_by_lead`, PLAN.md): `render_audio.py` refuses to start while any value is `pending`. `results/` is gitignored except its allow list, so the archive and the wav stay out of git. Licence: `../../data/README.md`, "SoundSpaces sounds".

**0b. Unit tests** (Mac interpreter with numpy, `/opt/homebrew/bin/python3.11`):

    cd <REPO>/hear-lab/experiments/2026-11-26-step2-audio-check/src
    /opt/homebrew/bin/python3.11 -m unittest -v test_step2lib test_render_smoke
    cd .. && /opt/homebrew/bin/python3.11 src/pick_episodes.py --check     # the committed order, recomputed from the check 3 files

**0c. The reference videos** for the alignment check are route A check 2's renders, `../2026-11-20-route-a-checks/results/check2-render/render_train_seen_48/` (local only; `<scene>/<trajectory_id>.mp4`). Check they are there: `find ../2026-11-20-route-a-checks/results/check2-render/render_train_seen_48 -name "*.mp4" | wc -l` (48; counted on the Mac 2026-11-26).

## 1. Machine

One Linux x64 instance with one NVIDIA GPU whose driver supports CUDA 12.4 (route A check 3 ran GN0's renderer on an RTX 3090), Ubuntu 22.04 (glibc 2.35; the RLR library ran there in route A), image `nvidia/cuda:12.4.1-devel-ubuntu22.04` or one with conda, at least 16 CPU cores for the audio workers, at least 32 GB of RAM (each worker holds one episode's impulse responses, about 0.4 MB per step, up to a few hundred MB for the longest paths), and about 60 GB of disk (the scenes of the batch, two conda environments, the impulse responses). On-demand. The GPU is used only by the pose export; the audio is CPU work.

## 2. Upload the code, the inputs and the token (from the Mac)

    ssh -p <port> root@<host> mkdir -p /workspace/step2/repo/hear-lab/experiments /workspace/step2/inputs /workspace/step2/reference_videos
    cd <REPO> && git cat-file -t <COMMIT>                # "commit"; record <COMMIT> in LOG.md
    git archive --format=tar <COMMIT> hear-lab/src hear-lab/experiments/2026-11-26-step2-audio-check \
      hear-lab/experiments/2026-11-20-route-a-checks | ssh -p <port> root@<host> 'tar -x -C /workspace/step2/repo'   # route A for step 3e only
    ssh -p <port> root@<host> 'ls /workspace/step2/repo/hear-lab/src/rlr_binding.py /workspace/step2/repo/hear-lab/experiments/2026-11-26-step2-audio-check/src/render_audio.py'
    rsync -av -e "ssh -p <port>" hear-lab/experiments/2026-11-26-step2-audio-check/results/inputs/telephone.wav root@<host>:/workspace/step2/inputs/
    rsync -av -e "ssh -p <port>" hear-lab/experiments/2026-11-20-route-a-checks/results/check2-render/render_train_seen_48/ root@<host>:/workspace/step2/reference_videos/

The Hugging Face token (InteriorGS is gated) goes to tmpfs only, from the Mac's saved token file, without entering a command line or a transcript (as rung 1):

    ssh -p <port> root@<host> 'umask 077 && cat > /dev/shm/hft' < ~/.cache/huggingface/token

## 3. Setup on the machine

Shell in `/workspace/step2`. `EXP=/workspace/step2/repo/hear-lab/experiments/2026-11-26-step2-audio-check`.

**3a. System packages and conda**

    export EXP=/workspace/step2/repo/hear-lab/experiments/2026-11-26-step2-audio-check
    apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y git wget curl file binutils libgl1 libglib2.0-0
    cd /workspace/step2
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
    bash Miniconda3-latest-Linux-x86_64.sh -b -p /workspace/step2/miniconda3
    source /workspace/step2/miniconda3/etc/profile.d/conda.sh
    nvidia-smi
    mkdir -p /workspace/step2/out/<RUN>/env

**3b. GN0 and its `bae` environment** (GN0 `docs/INSTALLATION.md` at `c927781`, as route A check 3 and rung 1)

    cd /workspace/step2
    git clone https://github.com/TeleHuman/GN0.git && cd GN0
    git checkout c92778118542bf1dd7d437855d06e0d822e8361d
    git submodule update --init GN-Bench-Tools
    git rev-parse HEAD                       # c92778118542bf1dd7d437855d06e0d822e8361d
    git -C GN-Bench-Tools rev-parse HEAD     # 0ce83677532591c582b0c8a2879ab431a1efff18; if not, stop and tell the lead
    conda create -n bae python=3.10 -y && conda activate bae
    pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124
    conda install -c "nvidia/label/cuda-12.4.0" -c nvidia -c conda-forge cuda-toolkit=12.4 -y
    pip install -e ./GN-Bench-Tools
    pip install -r requirements.txt
    pip install -e .
    pip install gsplat --index-url https://docs.gsplat.studio/whl/pt24cu124
    pip install pyyaml huggingface_hub
    python -c "import torch, gsplat, GN_Bench.sims.GN_Bench_simulator.GN_Bench_simulator as g, gn0.collection; print(torch.__version__, torch.cuda.get_device_name(0), gsplat.__version__)"
    pip freeze > /workspace/step2/out/<RUN>/env/bae-pip-freeze.txt
    conda list > /workspace/step2/out/<RUN>/env/bae-conda-list.txt
    conda deactivate

**3c. The audio environment, the RLR library and the HRTF**

    cd /workspace/step2
    conda create -n step2audio python=3.11 -y && conda activate step2audio
    pip install -r $EXP/src/requirements-step2.txt
    pip freeze > /workspace/step2/out/<RUN>/env/step2audio-pip-freeze.txt
    git clone https://github.com/facebookresearch/rlr-audio-propagation.git
    git -C rlr-audio-propagation checkout 4fd446b5abb5c71fb7a232a083bbddd65f25fc6f
    L=rlr-audio-propagation/RLRAudioPropagationPkg/libs/linux/x64/libRLRAudioPropagation.so
    file $L                                  # "ELF 64-bit LSB shared object, x86-64" (ASCII text = a Git LFS pointer: stop)
    sha256sum $L                             # 31e948eef4908d8cbb403b5f445d9d0eab59fc81b05a658538f8795984f9bfb4
    ldd $L | grep "not found" && echo "MISSING LIBRARIES: stop" || echo "ldd OK"
    mkdir -p hrtf && curl -fL -o hrtf/mit_kemar_normal_pinna.sofa https://sofacoustics.org/data/database/mit/mit_kemar_normal_pinna.sofa
    ls -l hrtf/mit_kemar_normal_pinna.sofa   # 1171764 bytes
    file hrtf/mit_kemar_normal_pinna.sofa    # "Hierarchical Data Format (version 5)"
    sha256sum hrtf/mit_kemar_normal_pinna.sofa   # e7035994f5fd754058424c061380ee92b1d5ed58fccef2887a4266916616acdf
    sha256sum inputs/telephone.wav           # must equal config.yaml sound.wav_sha256
    conda deactivate

Any hash or `file` result that differs: stop and tell the lead. (`render_audio.py` checks the library, HRTF and sound hashes again and refuses to run on a mismatch.)

**3d. Data** (GN-Matrix parquet; the InteriorGS scenes of the run's episodes and of the 2 alignment episodes)

    source /workspace/step2/miniconda3/etc/profile.d/conda.sh && conda activate bae
    cd /workspace/step2/GN0
    hf download TeleEmbodied/GN-Matrix InteriorGS/InteriorGS_train_seen.parquet --repo-type dataset \
      --revision 50a68253b5436f0595779cd3f91baf65228a0238 --local-dir data/datasets/GN_Matrix
    sha256sum data/datasets/GN_Matrix/InteriorGS/InteriorGS_train_seen.parquet | tee /workspace/step2/out/<RUN>/env/parquet.sha256
    python $EXP/src/export_poses.py --step2-config $EXP/config.yaml --order $EXP/episode_order.txt --list-alignment 2 \
      | tee /workspace/step2/alignment_ids.txt
    python $EXP/src/pick_episodes.py --print-scenes <N> > /workspace/step2/scenes.txt
    sed 's/_[^_]*$//' /workspace/step2/alignment_ids.txt >> /workspace/step2/scenes.txt
    sort -u -o /workspace/step2/scenes.txt /workspace/step2/scenes.txt && wc -l /workspace/step2/scenes.txt
    HF_TOKEN="$(cat /dev/shm/hft)" bash -c 'for s in $(cat /workspace/step2/scenes.txt); do
      hf download spatialverse/InteriorGS --repo-type dataset --revision 334dfeea4e0241033b4e5de97c01bc7c9c080530 \
        --local-dir data/scene_datasets/InteriorGS \
        --include "$s/3dgs_compressed.ply" "$s/labels.json" "$s/structure.json" "$s/occupancy.json" "$s/occupancy.png" || exit 1
    done'
    rm -f /dev/shm/hft
    for s in $(cat /workspace/step2/scenes.txt); do for f in 3dgs_compressed.ply labels.json structure.json occupancy.json occupancy.png; do
      [ -s data/scene_datasets/InteriorGS/$s/$f ] || echo "MISSING $s/$f"; done; done      # must print nothing
    ls ~/.cache/huggingface/token /dev/shm/hft 2>&1 | grep -v "No such file" && echo "TOKEN FILE PRESENT: delete it" || echo "no token file"

The alignment ids are printed by GN0's own episode order (`select_render_episodes(split, 0, 2)`); each must have a reference video `/workspace/step2/reference_videos/<scene>/<trajectory_id>.mp4` (route A check 2 rendered indices 0 to 47 of the same order). If the 429 rate limit of Hugging Face stops the loop, wait 5 minutes and run it again (it resumes).

**3e. Unit tests on the machine** (both required; a failure stops the run and goes to the lead)

    conda activate step2audio
    cd $EXP/src && python -m unittest -v test_step2lib test_render_smoke 2>&1 | tail -3

Route A's check 1 local test on one downloaded scene, which exercises the shared code moved to `hear-lab/src/` on 2026-11-26 against real InteriorGS files (it cannot run on the Mac, which no longer holds the check 1 scenes). It only filters the parquet by the scene, so the train_seen parquet and a train_seen scene serve. It runs in `step2audio`, which has pandas, pyarrow, pillow and pyyaml at route A's versions (`requirements-step2.txt`):

    cd /workspace/step2/repo/hear-lab/experiments/2026-11-20-route-a-checks/src/check1
    S=$(head -1 /workspace/step2/scenes.txt)
    CHECK1_SCENE_DIR=/workspace/step2/GN0/data/scene_datasets/InteriorGS/$S \
    CHECK1_PARQUET=/workspace/step2/GN0/data/datasets/GN_Matrix/InteriorGS/InteriorGS_train_seen.parquet \
    CHECK1_RLR_ROOT=/workspace/step2/rlr-audio-propagation CHECK1_OUT=/workspace/step2/routea-test-out \
    python -m unittest -v test_local 2>&1 | tee /workspace/step2/out/<RUN>/env/routea-test-local.txt | tail -5   # must end in OK
    conda deactivate

**3f. SoundSpaces settings, read from the source** (for the lead to read in the log; nothing is run from it)

    cd /workspace/step2
    git clone https://github.com/facebookresearch/sound-spaces.git
    git -C sound-spaces checkout 287184fd7067a0385558492716355c54875500ee
    ( cd sound-spaces && git rev-parse HEAD
      echo "== continuous_simulator.py 115-126: audio sensor (materials, threadCount, indirectRayCount, temporalCoherence, transmission)"
      sed -n '115,126p' soundspaces/continuous_simulator.py
      echo "== continuous_simulator.py 47-53: crossfade()"
      sed -n '47,53p' soundspaces/continuous_simulator.py
      echo "== continuous_simulator.py 341-344: source height offset, random start index"
      sed -n '341,344p' soundspaces/continuous_simulator.py
      echo "== ss_baselines/av_nav/config/default.py 116, 121, 127 and 219-222: STEP_TIME, SOURCE_SOUND_DIR, CROSSFADE"
      sed -n '116p;121p;127p;219,222p' ss_baselines/av_nav/config/default.py
      echo "== soundspaces/README.md 14 and 51-53: sounds download and folder"
      sed -n '14p;51,53p' soundspaces/README.md
    ) 2>&1 | tee /workspace/step2/out/<RUN>/env/soundspaces-settings-287184f.txt

What to see (read through the GitHub API on 2026-11-26, not on the machine): `enableMaterials = False`, `threadCount = 1`, `indirectRayCount = 500`, `temporalCoherence = True`, `transmission = True`; `crossfade_samples = int(0.05 * sr)`; `STEP_TIME = 0.25` and `CROSSFADE = True` in the continuous branch. If any line differs from that, stop and tell the lead.

## 4. Pose export and videos (GPU, `bae` environment)

    conda activate bae && cd /workspace/step2/GN0
    python $EXP/src/export_poses.py --step2-config $EXP/config.yaml --order $EXP/episode_order.txt --n <N> \
      --alignment-n 2 --reference-videos /workspace/step2/reference_videos \
      --out /workspace/step2/out/<RUN>/export 2>&1 | tee /workspace/step2/out/<RUN>/export.log
    echo "exit ${PIPESTATUS[0]}"
    cat /workspace/step2/out/<RUN>/export/alignment.json
    python -c "import json; m = json.load(open('/workspace/step2/out/<RUN>/export/export_meta.json')); [print(k, v['n_frames'], v['error'], v['heading_gate']['n_gated'], round(v['heading_gate']['max_angle_deg'], 1), v['renderer_check'].get('max_abs_diff_forward')) for k, v in m['episodes'].items()]"
    conda deactivate

It stops if the renderer settings differ from `config.yaml` `poses.renderer_expected`, or if an id is not in the dataset. Exit 1 means an episode failed: the renderer did not see one camera call per frame, the pose computed from the collector's rotations differs from what the renderer received, the heading gate failed (a moving frame's camera forward more than 45 degrees from the direction of travel), an ear height is not 1.3 m, a frame count differs from the pose count, or the alignment check failed. Stop and tell the lead.

**The lead reads the alignment numbers before step 5 is run**, whatever the gate says: for each of the 2 alignment episodes, the frame counts (new render, route A's video, poses) and the median and largest per-frame mean absolute pixel difference against route A check 2's video, against the PROPOSED limits in `config.yaml` `poses.alignment`. Step 5 starts only after the lead says so. Watch `nvidia-smi` once a minute in: the export renders at roughly the speed route A check 2 did (48 episodes in about 5 minutes).

## 5. Audio, direction check, pictures, summary (CPU, `step2audio` environment)

    conda activate step2audio && cd $EXP
    export R=/workspace/step2/out/<RUN>
    REPO_COMMIT=<COMMIT> python src/render_audio.py --n <N> --poses-dir $R/export --scenes-root /workspace/step2/GN0/data/scene_datasets/InteriorGS \
      --rlr-root /workspace/step2/rlr-audio-propagation --hrtf /workspace/step2/hrtf/mit_kemar_normal_pinna.sofa \
      --sound /workspace/step2/inputs/telephone.wav --out $R/render --workers <W> 2>&1 | tee $R/render-console.log
    echo "exit ${PIPESTATUS[0]}"

Exit 2: refused (a pending config value, an order or file hash mismatch); exit 3: the preflight failed (the free-field side sign was wrong at some heading; no episode was rendered); exit 1: some episode failed (listed in `timing.json`). In each case stop and tell the lead. The first lines printed are the 8 preflight cases, each with its ITD (about +0.7 ms for a left source, -0.7 ms for a right one, if the library behaves as in route A).

    python src/draw_topdown.py --run-dir $R/render --poses-dir $R/export --scenes-root /workspace/step2/GN0/data/scene_datasets/InteriorGS
    python src/summarize.py --run-dir $R/render --usd-per-hour <dph_total of the instance>
    conda deactivate

`summarize.py` prints the verdict line; the numbers are in `$R/render/summary.json`.

## 6. Manifest, copy-off, check, destroy

On the machine:

    cd /workspace/step2/out/<RUN> && cp ../../alignment_ids.txt ../../scenes.txt env/
    conda activate step2audio && python $EXP/src/make_manifest.py /workspace/step2/out/<RUN>

On the Mac:

    mkdir -p <REPO>/hear-lab/experiments/2026-11-26-step2-audio-check/results/<RUN>
    rsync -av -e "ssh -p <port>" root@<host>:/workspace/step2/out/<RUN>/ <REPO>/hear-lab/experiments/2026-11-26-step2-audio-check/results/<RUN>/
    cd <REPO>/hear-lab/experiments/2026-11-26-step2-audio-check
    /opt/homebrew/bin/python3.11 src/make_manifest.py results/<RUN> --check          # must print "manifest OK"

Then, on the machine once more, `ls ~/.cache/huggingface/token /dev/shm/hft` (both absent), read the account credit, destroy the instance, read the credit again, and write GPU, hourly price, hours, total cost and the estimate beside it into `LOG.md` and the rentals ledger.

## 7. What gets committed

`git status` in the experiment folder shows only the allow-listed files of `results/.gitignore`: `<RUN>/manifest.sha256`, `<RUN>/render/{run_config.json, episode_records.jsonl, timing.json, preflight.json, summary.json, episode_tallies.csv}`, `<RUN>/export/{export_meta.json, alignment.json}`, `<RUN>/env/*`. Before committing, scan them (a hit stays out of git and stays listed in the manifest):

    /usr/bin/grep -rnE "hf_[A-Za-z0-9]{20,}|/Users/|/home/[a-z]|@[A-Za-z0-9.-]+\.[a-z]{2,}|BEGIN [A-Z ]*PRIVATE KEY" $(git ls-files --others --exclude-standard results/<RUN>) || echo "scan clean"

Everything else (poses, videos, per-step records, impulse responses, clips, top-down pictures, logs, `episode.json`) is InteriorGS-derived or holds scene coordinates and stays local. To regenerate them: steps 2 to 5 with the same `<COMMIT>` and a new `<RUN>` name.
