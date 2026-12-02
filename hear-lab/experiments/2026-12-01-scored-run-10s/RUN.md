# First scored run: how to run it

What this does, in one breath: on one rented Linux machine with an 80 GB GPU, it checks the 60 clips with the scene generator's own loader, places the three scenarios' pairs scene by scene (a place-only pass first), renders them, checks their peak levels, and only then asks MiDashengLM-Spatial every question of `PLAN.md` section 4 on every rendered scene, two-ear and one-channel, and scores the answers. Design and rules: `PLAN.md`. Parameters: `config.yaml`. Clips: `clips.yaml`.

Renting, the hourly price and destroying the instance are the experiment specialist's (`../../STANDARDS.md`, "Where experiments run"); each rental needs the user's own yes in the experiment window after a quote. **Nothing here rents anything; the worker that wrote this did not touch Vast.ai or any paid service.** Every script refuses until a commit sets `config.yaml` `proposals_confirmed_by_lead` to the date of the lead's OK on S1 to S6.

The setup mirrors the generator's `../2026-11-29-scene-generator/RUN.md` and the bring-up's `../2026-11-29-midasheng-spatial-bringup/RUN.md` (read both: their lessons apply, listed in step 12). Where they differ, this file follows the bring-up (one Miniconda, two conda environments), because that machine ran both RLR and the model (bringup-v2).

Placeholders: `<REPO>` the main checkout on the Mac (not a worktree: `git worktree remove` deletes gitignored files), `<COMMIT>` the commit of this branch that is run, `<host>` and `<port>` the instance's SSH address, `<RUN>` the run folder (`scored-v1`; a rerun gets the next `-v<N>`), `<W>` the render workers (the machine's cores minus two). On the Mac `X=hear-lab/experiments/2026-12-01-scored-run-10s`, `G=hear-lab/experiments/2026-11-29-scene-generator`, `B=hear-lab/experiments/2026-11-29-midasheng-spatial-bringup`. On the machine `EXP=/workspace/scored/repo/$X`, `GEN=/workspace/scored/repo/$G`, `R=/workspace/scored/out/<RUN>`.

## 0. On the Mac, before renting

**0a. Results folder in the main checkout** (it may be on another branch, where this folder's `.gitignore` does not exist):

    D=<REPO>/$X/results
    mkdir -p $D/inputs/clips
    [ -f $D/.gitignore ] || git -C <REPO> show <COMMIT>:$X/results/.gitignore > $D/.gitignore
    git -C <REPO> check-ignore -q $D/<RUN>/gen/clips/x.wav && git -C <REPO> check-ignore -q $D/<RUN>/gen/local/p/placement.json && git -C <REPO> check-ignore -q $D/inputs/clips/x.wav && echo "ignored OK"

**0b. The 60 clips** (`clips.yaml`, from `hear-lab/literature/survey/2026-12-01-scored-run-clip-list.md`, PR #118). The generator reads WAV only (scipy), so the 40 LibriSpeech FLAC files are converted exactly as the generator's RUN.md step 0b did for the listening batch (lossless, bit-exact 16-bit PCM at their own 16 kHz). ESC-50 files are used as published.

    cd <scratchpad> && curl -fLO https://www.openslr.org/resources/12/dev-clean.tar.gz
    md5 dev-clean.tar.gz                                 # 42e2234ba48799c1f50f24a7926300a1
    /opt/homebrew/bin/python3.11 -c "import yaml; [print(c['flac']) for c in yaml.safe_load(open('<REPO>/$X/clips.yaml'))['clips'] if c['class']=='speech']" > speech.txt
    for f in $(cat speech.txt); do s=${f%%-*}; r=${f#*-}; c=${r%%-*}; tar -xzf dev-clean.tar.gz LibriSpeech/dev-clean/$s/$c/$f; done
    for f in $(cat speech.txt); do s=${f%%-*}; r=${f#*-}; c=${r%%-*}; shasum -a 256 LibriSpeech/dev-clean/$s/$c/$f; done   # each equals clips.yaml flac_sha256
    for f in $(cat speech.txt); do s=${f%%-*}; r=${f#*-}; c=${r%%-*}; n=${f%.flac}; ffmpeg -nostdin -i LibriSpeech/dev-clean/$s/$c/$f -map_metadata -1 -fflags +bitexact -flags:a +bitexact -c:a pcm_s16le $D/inputs/clips/ls_${n//-/_}.wav; done
    /opt/homebrew/bin/python3.11 -c "import yaml; [print(c['path']) for c in yaml.safe_load(open('<REPO>/$X/clips.yaml'))['clips'] if c['class']!='speech']" > esc.txt
    for f in $(cat esc.txt); do curl -fsSL -o $D/inputs/clips/$f https://raw.githubusercontent.com/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/audio/$f; git hash-object $D/inputs/clips/$f; done   # blob SHA-1 as in clips.yaml
    shasum -a 256 $D/inputs/clips/*.wav                 # ESC-50: each equals clips.yaml sha256

The 40 converted WAV hashes go into `clips.yaml` (`sha256`, now `FILL_AFTER_CONVERSION`) by a commit on this branch, with the decoded-audio md5 of FLAC and WAV compared for a few files as in the listening batch (`ffmpeg -i <file> -f md5 -`). `prepare_run.py` refuses while any `FILL_` value is left. The lead's own Mac measurement of lengths and quiet stretches is in `clips.yaml` (`lead_mac_*`) for reference only; the machine measures again with the generator's loader (step 5) and that measurement decides.

**0c. Unit tests, dry pass, scene order** (Mac interpreter with numpy, scipy, pyyaml):

    cd <REPO>/$G/src && /opt/homebrew/bin/python3.11 -m unittest test_scenelib test_generate_smoke 2>&1 | tail -3   # OK (48 tests)
    cd <REPO>/$X/src && /opt/homebrew/bin/python3.11 -m unittest test_questions test_score test_run_scored 2>&1 | tail -3   # OK
    /opt/homebrew/bin/python3.11 dry_pass.py | tail -2                          # "all cases as expected"
    cd <REPO>/$G && /opt/homebrew/bin/python3.11 src/pick_scenes.py --check     # "order OK"
    /opt/homebrew/bin/python3.11 src/pick_scenes.py --print-scenes 98 > <REPO>/$X/results/scenes-all98.txt

All 98 scenes of the frozen order are downloaded: each scenario walks the order on its own, and 60 pairs per scenario may need most of it.

**0d. Clip check on the Mac, before renting** (the generator's own loader, as on the machine in step 5; it needs the date in `proposals_confirmed_by_lead` and every clip hash filled):

    cd <REPO>/$X && mkdir -p results/mac-check
    /opt/homebrew/bin/python3.11 src/prepare_run.py gen-config --out results/mac-check/gen_config.yaml
    /opt/homebrew/bin/python3.11 src/prepare_run.py clip-check --gen-config results/mac-check/gen_config.yaml --clips-root results/inputs/clips --out results/mac-check/clip_check.json
    echo "exit $?"

Exit 3 (fewer than 3 non-speech classes keep a clip) or exit 2: do not rent; tell the lead. Otherwise note the failing clips and the classes kept in `LOG.md`. The machine repeats the check in step 5 with its own numpy and scipy and that result is the one the run uses (a clip near 1.0 s can differ); if the two disagree, say so in `LOG.md`. `results/mac-check/` stays local (not on the allow list).

## 1. Machine

One Linux x64 on-demand instance, **one A100 or H100 80 GB**, image `nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04` (the bring-up's; Ubuntu 22.04, where RLR ran), driver showing CUDA 12.8 or higher, **at least 16 CPU cores** (the render runs one pair per core), at least 64 GB RAM (the model loads on the CPU in float32 first, about 34 GB; the bring-up had 128), about 150 GB disk. Why the 80 GB card: the release evaluates in float32 and the weights are 33.5 GB (bring-up `RUN.md` step 1). Price: the bring-up's A100 SXM4 80 GB rentals were 1.13 and 1.375 USD/h with disk (`../2026-11-29-midasheng-spatial-bringup/LOG.md`); the specialist prices the offer.

**Time on the machine (estimates from the measured figures below, not measurements of this run):**
- Setup, about 35 to 50 min: the bring-up's model setup took 8 min on bringup-v2 (`LOG.md` 2026-11-30); the generator's setup and 20-scene download about 25 min including its dry run (generator `LOG.md` 2026-11-30); here 98 scenes (196 small JSON files) instead of 20.
- Place-only pass, about 10 to 30 min: listen-v1 placed 6 pairs in 25 s with one skipped scene, one pair taking 10 s (2745 tries); here 180 pairs and every scenario walks from the start, so more scenes are tried and skipped. Placement is sequential.
- Render, about 15 to 40 min: the render places every pair again (same seeds, same time as the place-only pass), then renders with `<W>` workers; listen-v1 took 20 to 27 s per (a) pair, 33 to 44 s per (b) pair and about 3 s per (c) pair on one core each (28-core host), so 60 pairs each is about 4,100 core-seconds, about 5 min on 14 workers.
- Model, about 40 to 90 min: about 8,600 runs (PLAN section 7); 0.25 s per 10 s clip from an array (bring-up Part 3, A100 float32), which is how this runner passes a scene's audio after one load; 0.55 s through the file path (bring-up Part 1A) as the upper end; plus 2 to 4 min model load.
- Scoring a few minutes (10,000 resamples per interval, one leave-one-out interval per clip and class).
Total about 2 to 3.5 h. At 1.1 to 1.4 USD/h that is about 2.5 to 5 USD (estimate). The quote states a stop time; the instance is destroyed at the end, never held for a look.

## 2. Upload the code, the clips and the token (from the Mac)

First, before any ssh or scp: the team account has no saved SSH key, so attach the Mac's public key to the instance (`vastai attach ssh <instance> <Mac public key>`; bringup-v2 lost 3 min to this).

    ssh -p <port> root@<host> mkdir -p /workspace/scored/repo /workspace/scored/inputs/clips /workspace/scored/out/<RUN>/env
    cd <REPO> && git cat-file -t <COMMIT>                          # "commit"; record <COMMIT> in LOG.md
    git archive --format=tar <COMMIT> hear-lab/src $X $G $B hear-lab/experiments/2026-11-26-step2-audio-check/src \
      | ssh -p <port> root@<host> 'tar -x -C /workspace/scored/repo'
    rsync -av -e "ssh -p <port>" $X/results/inputs/clips/ root@<host>:/workspace/scored/inputs/clips/
    scp -P <port> $X/results/scenes-all98.txt root@<host>:/workspace/scored/out/<RUN>/env/scenes-all98.txt
    ssh -p <port> root@<host> 'umask 077 && cat > /dev/shm/hft' < ~/.cache/huggingface/token     # InteriorGS is gated; tmpfs only

## 3. Setup on the machine

Any hash, `file` or version that differs from what is written: stop and tell the lead; copy the run folder off as in step 11 (manifest, rsync, check), destroy the instance, and rent again only after the lead's decision (a fresh quote and the user's own yes in the experiment window); no machine is held while waiting. Write checks as explicit comparisons, not `| head` under `set -o pipefail` (bringup-v1's setup stopped on a SIGPIPE).

**3a. System, conda, GPU** (bring-up step 3a, unchanged: Miniconda py313_25.11.1-1, sha256 `e0b10e050e8928e2eb9aad2c522ee3b5d31d30048b8a9997663a8a460d538cef`, checked by the lead against the listing before the run; `conda tos accept` for the two default channels as on bringup-v2).

    export EXP=/workspace/scored/repo/hear-lab/experiments/2026-12-01-scored-run-10s
    export GEN=/workspace/scored/repo/hear-lab/experiments/2026-11-29-scene-generator
    export BU=/workspace/scored/repo/hear-lab/experiments/2026-11-29-midasheng-spatial-bringup
    export R=/workspace/scored/out/<RUN>
    apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y git git-lfs wget curl file binutils libgl1 libglib2.0-0 libsndfile1
    cd /workspace/scored && wget -q https://repo.anaconda.com/miniconda/Miniconda3-py313_25.11.1-1-Linux-x86_64.sh
    sha256sum Miniconda3-py313_25.11.1-1-Linux-x86_64.sh
    bash Miniconda3-py313_25.11.1-1-Linux-x86_64.sh -b -p /workspace/scored/miniconda3
    source /workspace/scored/miniconda3/etc/profile.d/conda.sh
    nvidia-smi > $R/env/nvidia-smi.txt && free -g > $R/env/free.txt && df -h /workspace > $R/env/df.txt && nproc > $R/env/nproc.txt

**3b. The model environment, the authors' repo, the model** (bring-up steps 3b and 3c, unchanged: authors' repo at `f314b3455e7fd94c60ad078655a39d69bcd05232`, demo manifest hash, `conda create -n midasheng python=3.13.5`, `pip install -r midashenglm-spatial/requirements.txt`, `pip install pyyaml==6.0.3`, `fetch.py model`, `check_pins.py` must end in "pins OK"). Paths under `/workspace/scored` instead of `/workspace/bringup`; `pip freeze > $R/env/midasheng-pip-freeze.txt`; `git -C midashenglm-spatial rev-parse HEAD > $R/env/authors-repo-commit.txt`.

**3c. The render environment, RLR, HRTF, clips** (the generator's step 3b to 3c with the bring-up's conda form):

    conda create -n scenegen python=3.11 -y && conda activate scenegen
    pip install -r $GEN/src/requirements-scenegen.txt && pip freeze > $R/env/scenegen-pip-freeze.txt
    cd /workspace/scored && git clone https://github.com/facebookresearch/rlr-audio-propagation.git
    git -C rlr-audio-propagation checkout 4fd446b4abb5c71fb7a232a083bbddd65f25fc6f && git -C rlr-audio-propagation rev-parse HEAD | tee $R/env/rlr-commit.txt
    L=rlr-audio-propagation/RLRAudioPropagationPkg/libs/linux/x64/libRLRAudioPropagation.so
    file $L                                  # "ELF 64-bit LSB shared object, x86-64" (ASCII text = an LFS pointer: git lfs pull, or stop)
    sha256sum $L | tee $R/env/rlr-library.sha256   # 31e948eef4908d8cbb403b5f445d9d0eab59fc81b05a658538f8795984f9bfb4
    ldd $L | grep "not found" && echo "MISSING LIBRARIES: stop" || echo "ldd OK"
    mkdir -p hrtf && curl -fL -o hrtf/mit_kemar_normal_pinna.sofa https://sofacoustics.org/data/database/mit/mit_kemar_normal_pinna.sofa
    sha256sum hrtf/mit_kemar_normal_pinna.sofa   # e7035994f5fd754058424c061380ee92b1d5ed58fccef2887a4266916616acdf (1171764 bytes)
    sha256sum inputs/clips/* | tee $R/env/clips.sha256     # 60 files, each equal to clips.yaml

**3d. Unit tests and the dry pass on the machine** (scenegen environment; required)

    cd $GEN/src && python -m unittest test_scenelib test_generate_smoke 2>&1 | tee $R/env/generator-unit-tests.txt | tail -3   # OK
    cd $EXP/src && python -m unittest test_questions test_score test_run_scored 2>&1 | tee $R/env/run-unit-tests.txt | tail -3   # OK
    python dry_pass.py | tee $R/env/dry-pass.txt | tail -1        # "all cases as expected"

## 4. Scene files (98 scenes, structure.json and labels.json only)

    cd /workspace/scored && mkdir -p scenes
    HF_TOKEN="$(cat /dev/shm/hft)" bash -c 'for s in $(cat '$R'/env/scenes-all98.txt); do
      hf download spatialverse/InteriorGS --repo-type dataset --revision 334dfeea4e0241033b4e5de97c01bc7c9c080530 \
        --local-dir /workspace/scored/scenes --include "$s/structure.json" "$s/labels.json" || exit 1
    done'
    rm -f /dev/shm/hft
    for s in $(cat $R/env/scenes-all98.txt); do for f in structure.json labels.json; do [ -s scenes/$s/$f ] || echo "MISSING $s/$f"; done; done   # prints nothing
    ls ~/.cache/huggingface/token /dev/shm/hft 2>&1 | grep -v "No such file" && echo "TOKEN FILE PRESENT: delete it" || echo "no token file"

The `hf` command is in the scenegen environment. A 429 rate limit: wait 5 minutes and run the loop again (it resumes).

## 5. Generator config and clip check (no scene drawn yet)

    conda activate scenegen && cd $EXP
    python src/prepare_run.py gen-config --out $R/prep/gen_config.yaml
    python src/prepare_run.py clip-check --gen-config $R/prep/gen_config.yaml --clips-root /workspace/scored/inputs/clips --out $R/prep/clip_check.json
    echo "exit $?"

Exit 2: refused (proposals not confirmed, a `FILL_` hash, a hash mismatch, two clips of one speaker). **Exit 3: fewer than 3 non-speech classes keep a clip after the 1.0 s quiet-stretch rule: stop, the lead decides** (PLAN section 2): copy the run folder off as in step 11 (manifest, rsync, check), destroy the instance, and rent again only after the lead's decision (a fresh quote and the user's own yes in the experiment window); no machine is held while waiting. Step 0d should have caught this on the Mac before renting. Otherwise it prints the clips that fail the rule (the lead's Mac measure expected five speakers: 174, 1462, 2035, 2086, 6319; a clip near 1.0 s, such as 8297 at 0.99, can flip after the 44.1 kHz resample: the machine's measure decides and `differs_from_lead_mac_measure` lists any flip) and the classes kept.

## 6. Place-only pass (no audio, no model)

    REPO_COMMIT=<COMMIT> python $GEN/src/generate_scenes.py --config $R/prep/gen_config.yaml --scenes-root /workspace/scored/scenes \
      --rlr-root /workspace/scored/rlr-audio-propagation --clips-root /workspace/scored/inputs/clips \
      --out $R/place-only --place-only 2>&1 | tee $R/place-only-console.log
    python -c "import json; w=json.load(open('$R/place-only/timing.json'))['scene_walk']; print({k: (v['pairs_good'], len(v['index_skips']), v['order_exhausted']) for k, v in w['scenarios'].items()}, 'too few:', w['not_rendered_too_few'])"

Per scenario: pairs placed, pair indices skipped for their clip draw or audibility, whether the order ran out. **No stop here** (PLAN section 1): a scenario under 40 pairs is not rendered or run (TOO_FEW) and the others go on.

## 7. Render

    REPO_COMMIT=<COMMIT> python $GEN/src/generate_scenes.py --config $R/prep/gen_config.yaml --scenes-root /workspace/scored/scenes \
      --rlr-root /workspace/scored/rlr-audio-propagation --hrtf /workspace/scored/hrtf/mit_kemar_normal_pinna.sofa \
      --clips-root /workspace/scored/inputs/clips --out $R/gen --workers <W> 2>&1 | tee $R/gen-console.log
    echo "exit ${PIPESTATUS[0]}"

The first 8 lines are the preflight (about +0.7 ms left, -0.7 ms right). Exit 3: preflight failed, nothing rendered. Exit 2: refused. Exit 1: a pair raised an error (`timing.json` `errors`). In each case stop and tell the lead: copy the run folder off as in step 11 (manifest, rsync, check), destroy the instance, and rent again only after the lead's decision (a fresh quote and the user's own yes in the experiment window); no machine is held while waiting. A pair the generator marks failed (all-zero response, or the engine sees an obstruction the numpy test did not) is not an exit 1 here: it keeps its index and clips and is placed again in the next scene (`pairs.jsonl` `attempt`). Check the CPUs are busy a few minutes in (`top`): an idle machine is a stop; copy the run folder off as in step 11 (manifest, rsync, check), destroy the instance, and rent again only after the lead's decision (a fresh quote and the user's own yes in the experiment window); no machine is held while waiting.

## 8. Peak check (PLAN S3; before any model run)

    python $EXP/src/peak_check.py --gen-dir $R/gen --out $R/model 2>&1 | tee $R/peak-console.log
    echo "exit ${PIPESTATUS[0]}"
    conda deactivate

**Exit 4: the largest peak over every scored clip (two-ear and one-channel) is more than 6 dB above the bring-up's largest two-ear peak (3.4894): stop, no model run; the lead decides on one shared gain.** Then copy the run folder off as in step 11 (manifest, rsync, check), destroy the instance, and rent again only after the lead's decision (a fresh quote and the user's own yes in the experiment window); no machine is held while waiting. Exit 5: a question's truth cannot be computed from the ground truth (the peak check builds every question first): stop the same way. `config.yaml` `peak_check.shared_gain_db` (null unless a dated PLAN amendment sets it after the lead's decision) is applied to every file's peak here and to every file the model gets in step 9; `peaks.json` records it and the peaks before it, and `run_scored.py` refuses a `peaks.json` made with another gain. `model/peaks.json` records every file's peak and the sha256 of `gen/scenes.jsonl`; the model stage refuses without a passing `peaks.json` for this exact `gen` output.

## 9. Model

Before it, read the release's loader (`midashenglm-spatial/eval/utils.py` `load_audio`) at the pinned commit and write in `LOG.md` what it does with samples beyond 1.0 (the experiment specialist read it on 2026-12-01: no clipping, scaling or normalising). The runner also checks it: it writes a test file with peak 2.0 and reads it back through the release's loader; if that comes back at 1.0 or below it stops with exit 6 (the lead decides on a gain).

    conda activate midasheng && cd $EXP
    REPO_COMMIT=<COMMIT> python src/run_scored.py --gen-dir $R/gen --model-dir /workspace/scored/model \
      --repo-dir /workspace/scored/midashenglm-spatial --out $R/model 2>&1 | tee $R/model-console.log
    echo "exit ${PIPESTATUS[0]}"
    conda deactivate

Watch `nvidia-smi` once, 5 to 10 minutes in: about 34 GB in use and utilisation above zero (an idle GPU 15 minutes into a new job type is a stop; copy the run folder off as in step 11 (manifest, rsync, check), destroy the instance, and rent again only after the lead's decision (a fresh quote and the user's own yes in the experiment window); no machine is held while waiting). Exit 2: refused (proposals, pins, versions, no peaks.json, no CUDA). Exit 6: the loader clips: stop, no model run; the lead decides on a shared gain, and meanwhile copy the run folder off as in step 11 (manifest, rsync, check), destroy the instance, and rent again only after the lead's decision (a fresh quote and the user's own yes in the experiment window); no machine is held while waiting. Exit 1: fewer runs recorded than expected (a crash: rerun the same command with `--resume`, which skips recorded runs). The first line prints the scenes, questions asked, runs, and how many questions each exclusion dropped.

## 10. Scores

    conda activate scenegen && cd $EXP
    python src/score.py --run-dir $R/model | tee $R/score-console.txt

Writes `model/score_summary.json`: verdict per scenario (INVALID, TOO_FEW, NOT_READABLE, GAP, GAP_NOT_ROBUST, NO_GAP_SEEN, REVERSED, in that order of precedence), gates, headlines with leave-one-clip-out and leave-one-class-out intervals, the (b) excess over the (a) floor, and the secondaries. If it prints parser disagreements above 0 the run is INVALID; the only way back (PLAN section 6) is:

    python src/score.py --run-dir $R/model --parser release | tee $R/score-release-parser-console.txt

which scores every run with the release's parser alone (`score_summary_release_parser.json`); report both and the number of disagreements.

## 11. Manifest, copy-off, check, destroy

On the machine:

    cp $EXP/config.yaml $R/env/config.yaml.txt
    conda activate scenegen && python /workspace/scored/repo/hear-lab/experiments/2026-11-26-step2-audio-check/src/make_manifest.py $R && conda deactivate

On the Mac:

    test -f <REPO>/$X/results/.gitignore && echo "gitignore OK"
    mkdir -p <REPO>/$X/results/<RUN>
    rsync -av -e "ssh -p <port>" root@<host>:/workspace/scored/out/<RUN>/ <REPO>/$X/results/<RUN>/
    cd <REPO>/$X && /opt/homebrew/bin/python3.11 ../2026-11-26-step2-audio-check/src/make_manifest.py results/<RUN> --check   # "manifest OK"

Then on the machine `ls ~/.cache/huggingface/token /dev/shm/hft` (both absent), read the credit, destroy the instance, read the credit again; write GPU, hourly price, hours, total and the estimate beside it into `LOG.md` and `hear-lab/compute/vastai-rentals.csv`. Commit only the allow-listed files of `results/.gitignore`, after the scan:

    /usr/bin/grep -rnE "hf_[A-Za-z0-9]{20,}|/Users/|/home/[a-z]|@[A-Za-z0-9.-]+\.[a-z]{2,}|BEGIN [A-Z ]*PRIVATE KEY|_gs\"" $(git ls-files --others --exclude-standard results/<RUN>) || echo "scan clean"

## 12. Lessons carried over

- Never hold the machine for a look; destroy it at the end (listen-v1 idled 10 h past its quote).
- Attach the SSH key first; `conda tos accept`; no `| head` under pipefail.
- Use `python -X faulthandler -u` if a render crashes without output (bringup-v1's buffered crash).
- Results go straight into the main checkout's `results/<RUN>/`, never only a worktree.
- The shell's `grep` skips ignored files: use `/usr/bin/grep` for the scan.

## 13. Model stage on scored-v1's rendered audio (PLAN amendment 2026-12-02)

Shared gain -1 dB (`config.yaml` `peak_check.shared_gain_db`), the known-answer check at the scored level, then the model and the scores. Nothing is rendered again and no scene file is downloaded, so steps 4, 5, 6 and 7 are skipped, and of step 3c only the scenegen environment is built and no Hugging Face token is uploaded (the model is not gated). New run name `<RUN2>` (for example `scored-v1-gain`); `$V1` is scored-v1's run folder on the machine.

**Machine:** as step 1 but the render is not run: one A100 or H100 80 GB, at least 64 GB RAM, about 80 GB disk (model 33.5 GB, audio 1.8 GB). Time (estimate): setup about 15 min (bring-up model setup 8 min), upload of 1.8 GB a few minutes, known-answer check 432 runs at about 0.25 s plus a model load (about 5 min), model stage 8,616 runs (about 40 to 90 min as step 1), scores a few minutes: about 1.2 to 2 h.

**Upload (from the Mac):** the code as in step 2 (without the clips and without the token), then only what the model stage reads from scored-v1 and the 48 known-answer clips of bringup-v2:

    ssh -p <port> root@<host> mkdir -p /workspace/scored/out/scored-v1/gen /workspace/scored/out/<RUN2>/env /workspace/scored/bringup-v2/known_answer
    rsync -av -e "ssh -p <port>" $X/results/scored-v1/manifest.sha256 root@<host>:/workspace/scored/out/scored-v1/
    rsync -av -e "ssh -p <port>" $X/results/scored-v1/gen/scenes.jsonl $X/results/scored-v1/gen/clips $X/results/scored-v1/gen/ground_truth root@<host>:/workspace/scored/out/scored-v1/gen/
    rsync -av -e "ssh -p <port>" $B/results/bringup-v2/manifest.sha256 root@<host>:/workspace/scored/bringup-v2/
    rsync -av -e "ssh -p <port>" $B/results/bringup-v2/known_answer/clips.csv $B/results/bringup-v2/known_answer/clips root@<host>:/workspace/scored/bringup-v2/known_answer/

**Setup on the machine:** steps 3a and 3b, with `export R=/workspace/scored/out/<RUN2> V1=/workspace/scored/out/scored-v1`; of step 3c only its first two lines (the scenegen environment, for the peak check, the tests and the scores; no RLR, HRTF or clips); of step 3d only the run tests and the dry pass (`test_questions test_score test_run_scored` OK, "all cases as expected"). Then check the audio against scored-v1's manifest (1,081 files: 720 WAVs, 360 ground-truth records, scenes.jsonl):

    cd $V1 && awk '$3 ~ /^gen\/(clips|ground_truth)\// || $3 == "gen/scenes.jsonl" {print $1 "  " $3}' manifest.sha256 > $R/env/v1-inputs.sha256
    wc -l < $R/env/v1-inputs.sha256                                  # 1081
    sha256sum -c --quiet $R/env/v1-inputs.sha256 && echo "scored-v1 audio OK"
    find gen -type f | wc -l                                         # 1081, nothing extra
    cd /workspace/scored/bringup-v2 && awk '$3 ~ /^known_answer\/clips\// || $3 == "known_answer/clips.csv" {print $1 "  " $3}' manifest.sha256 > $R/env/ka-inputs.sha256
    wc -l < $R/env/ka-inputs.sha256                                  # 97 (96 WAVs and clips.csv)
    sha256sum -c --quiet $R/env/ka-inputs.sha256 && echo "bringup-v2 known-answer clips OK"
    find known_answer -type f | wc -l                                # 97

Any difference: stop as in step 3.

**Peak check with the gain** (exit 4 or 5: stop as in step 8):

    conda activate scenegen && cd $EXP
    python src/peak_check.py --gen-dir $V1/gen --out $R/model 2>&1 | tee $R/peak-console.log   # "shared gain -1.00 dB", largest two-ear 6.8307, PASS
    echo "exit ${PIPESTATUS[0]}"
    conda deactivate

**Known-answer check at the scored level** (PLAN amendment 2026-12-02, part 2; the release's environment):

    conda activate midasheng && cd $EXP
    REPO_COMMIT=<COMMIT> python src/known_answer_check.py --gen-dir $V1/gen --out $R/model --clips-dir /workspace/scored/bringup-v2/known_answer \
      --model-dir /workspace/scored/model --repo-dir /workspace/scored/midashenglm-spatial 2>&1 | tee $R/ka-check-console.log
    echo "exit ${PIPESTATUS[0]}"

The first line gives the gain (48 clips, largest two-ear 3.4894 to 6.8307: about +5.834 dB, x1.9576). Exit 0: PASS, go on. **Exit 7: any other verdict: the scored model stage is not run at this gain; copy off as in step 11, destroy, tell the lead.** Exit 2: refused (peak check, clips not bringup-v2's, an unreadable clip, results already there). Exit 3: the bring-up stage failed (its pins, versions, CUDA checks, or a crash such as the model load): stop the same way; its folder `$R/model/known_answer_check/` is never overwritten, so any later try starts from a fresh `$R`. Results: `$R/model/ka_check.json` (verdict, shares, gain) and `$R/model/known_answer_check/known_answer/` (the bring-up's ka files).

**Model and scores:** step 9 with `--gen-dir $V1/gen --out $R/model` (it refuses without a passing `ka_check.json` for this gain); step 10 with `--run-dir $R/model`; `score_summary.json` `level_readout` holds the readout by level. Then step 11 for `<RUN2>` (copy `$R` only; scored-v1 is already on the Mac).
