# MiDashengLM-Spatial bring-up: how to run it

What this does, in one breath: on one rented Linux machine with an 80 GB GPU, it downloads the released model at a pinned commit, checks every file against pinned hashes, runs the authors' own worked examples (Part 1A) and, if confirmed, their STAR-Bench spatial rerun (Part 1B); renders 48 short clips of a telephone ring left and right of a listener who stays in place (RLR, MIT KEMAR, InteriorGS train_seen rooms); asks the model "left or right?" on them with a one-channel control and a left/right-swapped control (Part 2); and times one inference at 10, 30, 60 and 120 s (Part 3). Design and pass rules: `PLAN.md`. Every parameter: `config.yaml`.

Renting, the hourly price and destroying the instance are the experiment lead's (`../../STANDARDS.md`, "Where experiments run"); each rental needs the lead's own OK. **Nothing here rents anything; the worker that wrote this did not touch Vast.ai or any paid service.**

Placeholders: `<REPO>` the research26-27 main checkout on the Mac (not a worktree: `git worktree remove` deletes gitignored files), `<COMMIT>` the commit of this folder that is run, `<host>` and `<port>` the instance's SSH address, `<RUN>` the run folder name (`bringup-v1`; a rerun gets the next `-v<N>`). `EXP=/workspace/bringup/repo/hear-lab/experiments/2026-11-29-midasheng-spatial-bringup`, `EXP2=/workspace/bringup/repo/hear-lab/experiments/2026-11-26-step2-audio-check`, `R=/workspace/bringup/out/<RUN>`.

## 0. On the Mac, before renting

**0a. The lead confirms the PROPOSED values** (`PLAN.md`, table P1 to P8) or changes them, by a commit that sets `config.yaml` `proposals_confirmed_by_lead` to the date. Both scripts refuse while it is `pending`. Part 1B (P2) can be switched off with `part1b.enabled: false` (saves the 2.7 GB download and about 1900 generations; Part 1 is then 1A alone).

**0b. The results folder in the main checkout** (as Step 2 step 0-pre; the main checkout may be on another branch where this folder and its allow list do not exist):

    D=<REPO>/hear-lab/experiments/2026-11-29-midasheng-spatial-bringup/results
    mkdir -p $D
    [ -f $D/.gitignore ] || git -C <REPO> show <COMMIT>:hear-lab/experiments/2026-11-29-midasheng-spatial-bringup/results/.gitignore > $D/.gitignore
    git -C <REPO> check-ignore -q $D/<RUN>/known_answer/clips/x.wav && git -C <REPO> check-ignore -q $D/<RUN>/known_answer/local/clips_geometry.jsonl && echo "ignored OK"   # must print "ignored OK"

**0c. Unit tests** (Mac interpreter with numpy, scipy, pyyaml, pillow):

    cd <REPO>/hear-lab/experiments/2026-11-29-midasheng-spatial-bringup/src
    /opt/homebrew/bin/python3.11 -m unittest -v test_midasheng_lib test_pipeline_smoke   # must end in OK (1 skipped: needs the release's eval.py)

**0d. Inputs already on the Mac:** the telephone ring, `../2026-11-26-step2-audio-check/results/inputs/telephone.wav` (sha256 in `config.yaml` `sound.wav_sha256`; the machine checks it). Nothing else is needed from the Mac except the Hugging Face token for InteriorGS (step 2).

## 1. Machine (what to rent and why)

One Linux x64 on-demand instance, one **NVIDIA A100 80 GB or H100 80 GB** (any 80 GB card), image `nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04` (tag exists on Docker Hub, read 2026-11-29; Ubuntu 22.04 = glibc 2.35, where the RLR library ran in Step 2), a driver that shows CUDA 12.8 or higher in `nvidia-smi` (`recalled`: torch 2.8.0's default Linux wheel is built for CUDA 12.8), at least 8 CPU cores, at least 64 GB RAM, about 150 GB disk.
- Why 80 GB: the release evaluates in float32 (`PLAN.md` P8); the weights alone are 33.5 GB (API: 8,379,291,031 parameters, F32), and the 120 s timing input (about 300 audio tokens per 60 s in the processor's formula, 600 at 120 s; the audio encoder is a 32-layer transformer) needs headroom. A 48 GB card might fit; that was not checked and is not worth a failed rental. A 24 GB card (Step 2's RTX 3090) cannot hold the float32 model.
- Why 64 GB RAM: the release's loader (`eval/utils.py` `load_model`) builds the model on the CPU in float32 and then moves it to the GPU (`from_pretrained(...).to(device)`), so about 34 GB of host memory is in use at load (`speculative` for the peak; read from the code, not measured).
- Why 150 GB disk: 33.5 GB model, 2.7 GB benchmark tarball plus its extracted spatial audio, two conda environments (torch 2.8.0 with its CUDA libraries is several GB), the RLR library and the scenes' two small files per scene.
- CPU use is light: the RLR render is 48 clips on one core each (about a minute, `speculative`, Step 2's simulate was 0.063 s per step on one core).
- Price: not looked up (the worker does not touch Vast.ai). The lead prices the offer; Step 2's RTX 3090 was 0.2033 USD/h for reference only.

**Expected time (a guess, not a measurement; nothing here has been run on the model):** setup 30 to 45 min (downloads of 36 GB and two environments; Step 2's setup was about 10 min with much smaller downloads), model load 2 to 4 min per load (two loads: float32, then bfloat16), Part 1A 2 to 5 min, rendering 2 min, Part 2 (432 generations, about 1 s each) about 10 min, Part 3 about 10 min, Part 1B (1506 + about 400 generations) 30 to 60 min depending on the clip lengths, which were not seen. Total about 2 to 3 h, plus the lead's idle time between steps. The run replaces this guess; the actual numbers go into `LOG.md`.

## 2. Upload the code, the inputs and the token (from the Mac)

    ssh -p <port> root@<host> mkdir -p /workspace/bringup/repo /workspace/bringup/inputs /workspace/bringup/out
    cd <REPO> && git cat-file -t <COMMIT>                # "commit"; record <COMMIT> in LOG.md
    git archive --format=tar <COMMIT> hear-lab/src hear-lab/experiments/2026-11-26-step2-audio-check \
      hear-lab/experiments/2026-11-29-midasheng-spatial-bringup | ssh -p <port> root@<host> 'tar -x -C /workspace/bringup/repo'
    ssh -p <port> root@<host> 'ls /workspace/bringup/repo/hear-lab/src/rlr_binding.py /workspace/bringup/repo/hear-lab/experiments/2026-11-29-midasheng-spatial-bringup/src/run_model.py'
    rsync -av -e "ssh -p <port>" hear-lab/experiments/2026-11-26-step2-audio-check/results/inputs/telephone.wav root@<host>:/workspace/bringup/inputs/

The Hugging Face token (InteriorGS is gated; the model and STAR-Bench are not) goes to tmpfs only, from the Mac's saved token file, without entering a command line or a transcript (as Step 2):

    ssh -p <port> root@<host> 'umask 077 && cat > /dev/shm/hft' < ~/.cache/huggingface/token

## 3. Setup on the machine

Shell in `/workspace/bringup`. Any hash, `file` or version result that differs from what is written here: stop and tell the lead.

**3a. System packages, conda, GPU.** The Miniconda installer is pinned by version and sha256 (`config.yaml` `environment.miniconda_installer`; the value was read from the repo.anaconda.com/miniconda/ listing on 2026-11-29, and **the lead checks it against that page before the run**). The `midasheng` Python is pinned to 3.13.5 (listed on api.anaconda.org for the anaconda channel; its linux-64 build was not checked: if conda cannot find it, stop and tell the lead). `step2audio` stays at `python=3.11` as in Step 2. Not pinned, and recorded afterwards by `pip freeze` and the saved package lists: the apt packages, numpy, soundfile, tqdm, pandas and pyarrow (the release does not pin them).

    export EXP=/workspace/bringup/repo/hear-lab/experiments/2026-11-29-midasheng-spatial-bringup
    export EXP2=/workspace/bringup/repo/hear-lab/experiments/2026-11-26-step2-audio-check
    export R=/workspace/bringup/out/<RUN>
    apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y git wget curl file binutils libgl1 libglib2.0-0 libsndfile1
    cd /workspace/bringup
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-py313_25.11.1-1-Linux-x86_64.sh
    sha256sum Miniconda3-py313_25.11.1-1-Linux-x86_64.sh     # e0b10e050e8928e2eb9aad2c522ee3b5d31d30048b8a9997663a8a460d538cef; stop if different
    bash Miniconda3-py313_25.11.1-1-Linux-x86_64.sh -b -p /workspace/bringup/miniconda3
    source /workspace/bringup/miniconda3/etc/profile.d/conda.sh
    nvidia-smi                                  # one 80 GB GPU; header shows "CUDA Version: 12.8" or higher
    mkdir -p $R/env && nvidia-smi > $R/env/nvidia-smi.txt && free -g > $R/env/free.txt && df -h /workspace > $R/env/df.txt && nproc > $R/env/nproc.txt

**3b. The authors' repo and the `midasheng` environment** (the release's own: Python 3.13, `requirements.txt` at the pinned commit: torch 2.8.0, torchaudio 2.8.0, transformers 4.57.6, einops 0.8.1, accelerate 1.12.0)

    cd /workspace/bringup
    git clone https://github.com/xiaomi-research/midashenglm-spatial.git
    git -C midashenglm-spatial checkout f314b3455e7fd94c60ad078655a39d69bcd05232
    git -C midashenglm-spatial rev-parse HEAD     # f314b3455e7fd94c60ad078655a39d69bcd05232
    sha256sum midashenglm-spatial/example/demo/demo_manifest.jsonl   # 1d2ffcf71628ef441d0490de93320942fb6a090aba01107d3c08de6b598b1a10
    conda create -n midasheng python=3.13.5 -y && conda activate midasheng
    pip install -r midashenglm-spatial/requirements.txt
    pip install pyyaml==6.0.3
    python -c "import torch, transformers, torchaudio; print(torch.__version__, torchaudio.__version__, transformers.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"   # 2.8.0 2.8.0 4.57.6 and the GPU
    pip freeze > $R/env/midasheng-pip-freeze.txt
    git -C midashenglm-spatial rev-parse HEAD > $R/env/authors-repo-commit.txt
    conda deactivate

**3c. The model, at the pinned revision, and its hashes** (33.5 GB; not gated, no token)

    conda activate midasheng
    python $EXP/src/fetch.py model --dest /workspace/bringup/model       # snapshot_download at revision bc0ee48469f2e46925abfc8d4e1abb0534fabda4
    python $EXP/src/check_pins.py --model-dir /workspace/bringup/model | tee $R/env/model-pins.txt      # must end in "pins OK"
    du -sh /workspace/bringup/model

`check_pins.py` verifies the 7 weight shards (the Hugging Face LFS sha256 of each) and the 9 code and config files that `trust_remote_code` runs (hashes computed on the Mac from the files at the pinned revision).

**3d. STAR-Bench spatial subset** (only if `part1b.enabled`; 2.7 GB tarball, not gated, cc-by-nc-4.0). `fetch.py` refuses while `proposals_confirmed_by_lead` is not a date; the release's script in step 6 has no such gate, so the lead commits the date (step 0a) before renting.

    python $EXP/src/fetch.py starbench --dest /workspace/bringup/STAR-Bench | tee $R/env/starbench-fetch.txt
    python $EXP/src/check_pins.py --star-bench-dir /workspace/bringup/STAR-Bench | tee $R/env/starbench-pins.txt   # must end in "pins OK"
    conda deactivate

`fetch.py starbench` downloads the meta file and the tarball at the pinned revision, prints the first tarball paths, extracts only the spatial audio, and checks that every audio path in the meta file exists. Expected: "502 items expected; 0 audio files missing". If the tarball's paths do not match the meta file's `starbench_audios/...`, it exits 1: stop and tell the lead.

**3e. The audio environment, the RLR library and the HRTF** (as Step 2 step 3c; the same pins)

    cd /workspace/bringup
    conda create -n step2audio python=3.11 -y && conda activate step2audio
    pip install -r $EXP2/src/requirements-step2.txt
    pip freeze > $R/env/step2audio-pip-freeze.txt
    git clone https://github.com/facebookresearch/rlr-audio-propagation.git
    git -C rlr-audio-propagation checkout 4fd446b4abb5c71fb7a232a083bbddd65f25fc6f
    git -C rlr-audio-propagation rev-parse HEAD                  # 4fd446b4abb5c71fb7a232a083bbddd65f25fc6f
    L=rlr-audio-propagation/RLRAudioPropagationPkg/libs/linux/x64/libRLRAudioPropagation.so
    file $L                                  # "ELF 64-bit LSB shared object, x86-64" (ASCII text = a Git LFS pointer: stop)
    sha256sum $L                             # 31e948eef4908d8cbb403b5f445d9d0eab59fc81b05a658538f8795984f9bfb4
    ldd $L | grep "not found" && echo "MISSING LIBRARIES: stop" || echo "ldd OK"
    mkdir -p hrtf && curl -fL -o hrtf/mit_kemar_normal_pinna.sofa https://sofacoustics.org/data/database/mit/mit_kemar_normal_pinna.sofa
    ls -l hrtf/mit_kemar_normal_pinna.sofa   # 1171764 bytes
    sha256sum hrtf/mit_kemar_normal_pinna.sofa   # e7035994f5fd754058424c061380ee92b1d5ed58fccef2887a4266916616acdf
    sha256sum inputs/telephone.wav           # 3522b2ebadc2893d09bcff02755bee6471029579897eec750745a711673fe9bd
    conda deactivate

**3f. The four scenes' floor plans and boxes** (InteriorGS train_seen, revision `334dfeea4e0241033b4e5de97c01bc7c9c080530`; only `structure.json` and `labels.json` of each scene are needed: the audio does not use the splats)

    conda activate midasheng
    python $EXP/src/fetch.py interiorgs --dest /workspace/bringup/InteriorGS      # prints the first 24 distinct scenes of the frozen order (scene walk, PLAN amendment 2026-11-29) and "48 of 48 scene files present"
    rm -f /dev/shm/hft
    ls /workspace/bringup/InteriorGS/*/structure.json /workspace/bringup/InteriorGS/*/labels.json | wc -l     # 48
    ls ~/.cache/huggingface/token /dev/shm/hft 2>&1 | grep -v "No such file" && echo "TOKEN FILE PRESENT: delete it" || echo "no token file"
    conda deactivate

If the 429 rate limit of Hugging Face stops it, wait 5 minutes and run it again (it resumes).

**3g. Unit tests on the machine** (required; a failure stops the run and goes to the lead)

    conda activate step2audio
    cd $EXP/src && python -m unittest -v test_midasheng_lib test_pipeline_smoke 2>&1 | tail -3      # must end in OK (skipped=1)
    cd $EXP2/src && python -m unittest -v test_step2lib test_render_smoke 2>&1 | tail -3             # must end in OK
    conda deactivate

## 4. Render the 48 clips (CPU, `step2audio` environment)

    conda activate step2audio && cd $EXP
    REPO_COMMIT=<COMMIT> python src/render_known_answer.py --scenes-root /workspace/bringup/InteriorGS \
      --rlr-root /workspace/bringup/rlr-audio-propagation --hrtf /workspace/bringup/hrtf/mit_kemar_normal_pinna.sofa \
      --sound /workspace/bringup/inputs/telephone.wav --out $R/known_answer 2>&1 | tee $R/render-console.log
    echo "exit ${PIPESTATUS[0]}"
    conda deactivate

The first 8 lines are Step 2's free-field preflight (ITD about +0.7 ms for a left source and -0.7 ms for a right one, 8 of 8 PASS). Exit 2: refused (a pending config value, a hash or struct-size mismatch); exit 3: the preflight failed (nothing rendered); exit 4: fewer than 4 of the first 24 scenes could give their positions (scene walk, PLAN amendment 2026-11-29; a scene that cannot is skipped and logged as "[skip]"; tell the lead); exit 1: a clip failed (for example an all-zero impulse response). In each case stop and tell the lead. Expected on success: 48 lines `[scene]` summaries (4 scenes), "48 clips", `$R/known_answer/clips.csv` with 48 rows and the interaural cue sign for each (not barred).

## 5. Model: Part 1A, Part 2, Part 3 (GPU, `midasheng` environment)

    conda activate midasheng && cd $EXP
    REPO_COMMIT=<COMMIT> python src/run_model.py --model-dir /workspace/bringup/model --repo-dir /workspace/bringup/midashenglm-spatial \
      --clips-dir $R/known_answer --out $R --stages demo,ka,cost 2>&1 | tee $R/model-console.log
    echo "exit ${PIPESTATUS[0]}"
    conda deactivate

Watch `nvidia-smi` in a second shell once, 5 to 10 minutes in (memory about 34 GB after the load, utilisation above zero while generating); an idle GPU 15 minutes into a new job type is a stop (`LOG.md` of earlier rentals: pilot idled 2 h). Exit 5: Part 1A is not PASS, so Parts 2 and 3 were not run: stop and tell the lead (the model or the setup does not behave as released). Exit 2: refused (a pending value, a version, a hash, no GPU). The three stages write `$R/demo/`, `$R/known_answer/ka_*`, `$R/cost/`. Part 3 loads the model a second time in bfloat16; a failure there is recorded in `cost.json` as a result and does not stop the run.

## 6. Part 1B: STAR-Bench with the authors' own script (only if `part1b.enabled`)

The authors' script has no gate of ours: run it only after the lead's date is committed (step 0a) and step 5 has passed Part 1A.

    conda activate midasheng && cd /workspace/bringup/midashenglm-spatial
    MODE=both CUDA_VISIBLE_DEVICES=0 MODEL_PATH=/workspace/bringup/model BENCH_ROOT=/workspace/bringup/STAR-Bench OUT_DIR=$R/starbench \
      bash scripts/run_starbench.sh 2>&1 | tee $R/starbench-console.log
    echo "exit ${PIPESTATUS[0]}"
    conda deactivate

This is `scripts/run_starbench.sh` at the pinned commit, unchanged, with its environment variables set (`MODEL_PATH` the pinned local snapshot instead of the hub id, so the revision cannot move). It prints "sr Total" (the AA) at the end of the standard mode; `$R/starbench/standard/sr/performance.json` has AA and ACR; `$R/starbench/lrswap/lrswap_runs.jsonl.report.json` has the channel-swap result. Expected: 1506 standard runs over 502 samples. Check GPU use a few minutes in, as step 5.

## 7. Verdicts

    conda activate step2audio && python $EXP/src/summarize_bringup.py --run-dir $R | tee $R/summary-console.txt; conda deactivate

Prints the verdict lines of the four parts and writes `$R/summary.json` and `$R/starbench/starbench_summary.json`. The pass rules are in `PLAN.md`; the verdicts are computed, not judged.

## 8. Manifest, copy-off, check, destroy

On the machine:

    cp $EXP/config.yaml $R/env/config.yaml.txt
    conda activate step2audio && python $EXP2/src/make_manifest.py $R && conda deactivate

On the Mac:

    mkdir -p <REPO>/hear-lab/experiments/2026-11-29-midasheng-spatial-bringup/results/<RUN>
    rsync -av -e "ssh -p <port>" root@<host>:/workspace/bringup/out/<RUN>/ <REPO>/hear-lab/experiments/2026-11-29-midasheng-spatial-bringup/results/<RUN>/
    /opt/homebrew/bin/python3.11 <REPO>/hear-lab/experiments/2026-11-26-step2-audio-check/src/make_manifest.py <REPO>/hear-lab/experiments/2026-11-29-midasheng-spatial-bringup/results/<RUN> --check     # must print "manifest OK"

Then, on the machine once more, `ls ~/.cache/huggingface/token /dev/shm/hft` (both absent), read the account credit, **destroy the instance**, read the credit again, and write GPU, hourly price, hours, total cost and the estimate beside it into `LOG.md` and the rentals ledger (`../../compute/vastai-rentals.csv`). The model snapshot and the benchmark are not copied back (the pins let them be fetched again).

## 9. What gets committed

`git status` in the experiment folder shows only the allow-listed files of `results/.gitignore`: `<RUN>/manifest.sha256`, `run_config.json`, `summary.json`, `demo/{demo_results.jsonl,demo_summary.json}`, the STAR-Bench score files, `known_answer/{ka_runs.csv,ka_summary.json,clips.csv,preflight.json,render_config.json}`, `cost/cost.json`, `env/*.txt`. Before committing, scan them (a hit stays out of git and stays listed in the manifest):

    /usr/bin/grep -rnE "hf_[A-Za-z0-9]{20,}|/Users/|/home/[a-z]|@[A-Za-z0-9.-]+\.[a-z]{2,}|BEGIN [A-Z ]*PRIVATE KEY" $(git ls-files --others --exclude-standard results/<RUN>) || echo "scan clean"

Everything else (clips, listener and source positions, per-run answer files with the options text, STAR-Bench per-item outputs, logs) is local only: rendered audio and scene-derived values may not be committed (`../../data/README.md`), and the benchmark's questions are cc-by-nc-4.0. To regenerate the local files: steps 2 to 7 with the same `<COMMIT>` and a new `<RUN>`.
