# Scene generator: how to run it

What this does, in one breath: on one rented Linux machine (CPU work; no GPU is used), it downloads the floor plans and object boxes of a few InteriorGS train_seen scenes, places a listener and the scenario's sources in each (free space, line of sight), renders one two-ear impulse response per source position with RLR and the KEMAR head at Step 2's settings, mixes the clips through them, and writes the two-ear and one-channel clips, the ground truth and the timing. Design: `PLAN.md`. Parameters: `config.yaml`. Clips: `clips.yaml`.

Renting, the hourly price and destroying the instance are the experiment lead's (`../../STANDARDS.md`, "Where experiments run"); each rental needs the lead's own OK. Nothing here rents anything. Before the run, a commit must set `config.yaml` `proposals_confirmed_by_lead` to the date of the lead's OK on the PROPOSED values (`PLAN.md`); the generator refuses to start until then.

Placeholders: `<REPO>` the research26-27 main checkout on the Mac (not a worktree: `git worktree remove` deletes gitignored files), `<COMMIT>` the commit of this folder that is run, `<host>` and `<port>` the instance's SSH address, `<RUN>` the run folder name (`listen-v1` first; a rerun gets the next `-v<N>`), `<W>` the worker count (the machine's cores, at most the number of pairs). On the Mac, `X=hear-lab/experiments/2026-11-29-scene-generator`.

## 0. On the Mac, before renting

**0a. The results folder in the main checkout** (the main checkout may be on another branch, where this folder's `.gitignore` does not exist):

    D=<REPO>/$X/results
    mkdir -p $D/inputs/clips
    [ -f $D/.gitignore ] || git -C <REPO> show <COMMIT>:$X/results/.gitignore > $D/.gitignore
    git -C <REPO> check-ignore -q $D/inputs/clips/telephone.wav && git -C <REPO> check-ignore -q $D/<RUN>/gen/clips/x.wav && git -C <REPO> check-ignore -q $D/<RUN>/gen/local/p/placement.json && echo "ignored OK"   # must print "ignored OK"

**0b. The clips.** Every clip in `clips.yaml` goes into `$D/inputs/clips/` under the `path` the list gives. The telephone ring (Step 2's copy, read-only there):

    cp <REPO>/hear-lab/experiments/2026-11-26-step2-audio-check/results/inputs/telephone.wav $D/inputs/clips/telephone.wav
    shasum -a 256 $D/inputs/clips/telephone.wav     # 3522b2ebadc2893d09bcff02755bee6471029579897eec750745a711673fe9bd

New clips (from the literature session's list, chosen and downloaded by the lead) are added to `clips.yaml` by a commit, with class, sha256, licence, source and `use`; the generator refuses a clip whose file or hash does not match.

The five clips of 2026-11-30 (PLAN amendment of that date), each into its own new download folder <DL>:

    curl -fsSL -O https://www.openslr.org/resources/12/dev-clean.tar.gz && md5 -q dev-clean.tar.gz     # 42e2234ba48799c1f50f24a7926300a1
    tar -xzf dev-clean.tar.gz LibriSpeech/SPEAKERS.TXT LibriSpeech/dev-clean/1272/135031/1272-135031-0024.flac \
      LibriSpeech/dev-clean/2277/149896/2277-149896-0032.flac LibriSpeech/dev-clean/251/136532/251-136532-0017.flac
    ffmpeg -nostdin -i <utt>.flac -map_metadata -1 -fflags +bitexact -flags:a +bitexact -c:a pcm_s16le $D/inputs/clips/ls_<speaker>_<chapter>_<n>.wav   # per file
    for f in 4-181999-A-36.wav 4-169508-A-37.wav; do curl -fsSL -o $D/inputs/clips/$f https://raw.githubusercontent.com/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/audio/$f; git hash-object $D/inputs/clips/$f; done   # blob SHA-1 in clips.yaml
    shasum -a 256 $D/inputs/clips/*.wav     # each equals clips.yaml

**0c. Unit tests and the scene order** (Mac interpreter with numpy and scipy):

    cd <REPO>/$X/src && /opt/homebrew/bin/python3.11 -m unittest -v test_scenelib test_generate_smoke 2>&1 | tail -3      # must end in OK
    cd .. && /opt/homebrew/bin/python3.11 src/pick_scenes.py --check        # "order OK" (needs route A's local scenes.jsonl)
    /opt/homebrew/bin/python3.11 src/pick_scenes.py --print-scenes 20 > $D/scenes-first20.txt

The run uses scenes in order and skips a scene where no pose is found, so 20 scenes are downloaded for 6 pairs. If the generator stops with "scene order exhausted" or a missing `structure.json`, download the next ones (step 4) and rerun into a new `<RUN>`.

## 1. Machine

One Linux x64 instance, Ubuntu 22.04 (glibc 2.35; the RLR library ran there in Step 2), image `nvidia/cuda:12.4.1-devel-ubuntu22.04` (Step 2's; any Ubuntu 22.04 image will do, since no GPU code runs), at least 8 CPU cores (one pair per worker, `threadCount` 1 each), at least 16 GB of RAM (a pair of (b) holds 200 responses of up to about 0.4 MB each, Step 2's size), about 30 GB of disk (Miniconda, the RLR clone with its Git LFS files, 20 scenes' JSON files, the outputs). On-demand. The GPU is not used: take the cheapest offer that meets the CPU, RAM, disk and reliability needs.

## 2. Upload the code, the clips and the token (from the Mac)

    ssh -p <port> root@<host> mkdir -p /workspace/scenegen/repo /workspace/scenegen/inputs/clips /workspace/scenegen/out/<RUN>/env
    cd <REPO> && git cat-file -t <COMMIT>                # "commit"; record <COMMIT> in LOG.md
    git archive --format=tar <COMMIT> hear-lab/src $X hear-lab/experiments/2026-11-26-step2-audio-check/src \
      | ssh -p <port> root@<host> 'tar -x -C /workspace/scenegen/repo'
    rsync -av -e "ssh -p <port>" $X/results/inputs/clips/ root@<host>:/workspace/scenegen/inputs/clips/
    scp -P <port> $X/results/scenes-first20.txt root@<host>:/workspace/scenegen/out/<RUN>/env/scenes-first20.txt
    ssh -p <port> root@<host> 'umask 077 && cat > /dev/shm/hft' < ~/.cache/huggingface/token     # InteriorGS is gated; tmpfs only

## 3. Setup on the machine

**3a. System packages**

    export X=/workspace/scenegen/repo/hear-lab/experiments/2026-11-29-scene-generator
    export R=/workspace/scenegen/out/<RUN>
    apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y git git-lfs curl file binutils
    ( nproc; free -g; df -h /workspace ) | tee $R/env/machine.txt

**3b. Python** (Miniconda installer pinned by name and sha256; the hash below was read from the listing at https://repo.anaconda.com/miniconda/ on 2026-11-29 through a web-fetch summary, so the lead compares it with the listing page once before the run)

    cd /workspace/scenegen
    curl -fLO https://repo.anaconda.com/miniconda/Miniconda3-py311_26.9.4-1-Linux-x86_64.sh
    sha256sum Miniconda3-py311_26.9.4-1-Linux-x86_64.sh   # 6dcf907532813e1007605cbcbd3012becb348de2657f9faaf03494b864faa240; if not, stop
    bash Miniconda3-py311_26.9.4-1-Linux-x86_64.sh -b -p /workspace/scenegen/miniconda3
    /workspace/scenegen/miniconda3/bin/python -m venv /workspace/scenegen/venv
    source /workspace/scenegen/venv/bin/activate
    python --version | tee $R/env/python.txt              # Python 3.11.x
    pip install -r $X/src/requirements-scenegen.txt
    pip freeze > $R/env/pip-freeze.txt

**3c. RLR library, HRTF, clips**

    cd /workspace/scenegen
    git clone https://github.com/facebookresearch/rlr-audio-propagation.git
    git -C rlr-audio-propagation checkout 4fd446b4abb5c71fb7a232a083bbddd65f25fc6f
    git -C rlr-audio-propagation rev-parse HEAD | tee $R/env/rlr-commit.txt    # 4fd446b4abb5c71fb7a232a083bbddd65f25fc6f
    L=rlr-audio-propagation/RLRAudioPropagationPkg/libs/linux/x64/libRLRAudioPropagation.so
    file $L                                  # "ELF 64-bit LSB shared object, x86-64" (ASCII text = a Git LFS pointer: run git lfs pull, or stop)
    sha256sum $L | tee $R/env/rlr-library.sha256   # 31e948eef4908d8cbb403b5f445d9d0eab59fc81b05a658538f8795984f9bfb4
    ldd $L | grep "not found" && echo "MISSING LIBRARIES: stop" || echo "ldd OK"
    ls rlr-audio-propagation/RLRAudioPropagationPkg/data/mp3d_material_config.json   # read by the mesh builder
    mkdir -p hrtf && curl -fL -o hrtf/mit_kemar_normal_pinna.sofa https://sofacoustics.org/data/database/mit/mit_kemar_normal_pinna.sofa
    ls -l hrtf/mit_kemar_normal_pinna.sofa       # 1171764 bytes
    sha256sum hrtf/mit_kemar_normal_pinna.sofa   # e7035994f5fd754058424c061380ee92b1d5ed58fccef2887a4266916616acdf
    sha256sum inputs/clips/* | tee $R/env/clips.sha256     # each must equal its clips.yaml sha256

Any hash or `file` result that differs: stop and tell the lead. (The generator checks the library, HRTF and clip hashes again and refuses on a mismatch.)

**3d. Unit tests on the machine**

    cd $X/src && python -m unittest -v test_scenelib test_generate_smoke 2>&1 | tee $R/env/unit-tests.txt | tail -3   # must end in OK

## 4. Scene files (InteriorGS, gated; structure.json and labels.json only)

    cd /workspace/scenegen && mkdir -p scenes
    HF_TOKEN="$(cat /dev/shm/hft)" bash -c 'for s in $(cat '$R'/env/scenes-first20.txt); do
      hf download spatialverse/InteriorGS --repo-type dataset --revision 334dfeea4e0241033b4e5de97c01bc7c9c080530 \
        --local-dir /workspace/scenegen/scenes --include "$s/structure.json" "$s/labels.json" || exit 1
    done'
    rm -f /dev/shm/hft
    for s in $(cat $R/env/scenes-first20.txt); do for f in structure.json labels.json; do
      [ -s scenes/$s/$f ] || echo "MISSING $s/$f"; done; done      # must print nothing
    ls ~/.cache/huggingface/token /dev/shm/hft 2>&1 | grep -v "No such file" && echo "TOKEN FILE PRESENT: delete it" || echo "no token file"

If the 429 rate limit stops the loop, wait 5 minutes and run it again (it resumes).

## 5. Placement dry run, then the render

The dry run places every pair and chooses clips without the engine (numpy only), so the lead can see the scenes, tries and not-renderable variants before audio is made. It writes into its own folder.

    cd $X
    REPO_COMMIT=<COMMIT> python src/generate_scenes.py --scenes-root /workspace/scenegen/scenes \
      --rlr-root /workspace/scenegen/rlr-audio-propagation --clips-root /workspace/scenegen/inputs/clips \
      --out $R/place-only --place-only 2>&1 | tee $R/place-only-console.log
    echo "exit ${PIPESTATUS[0]}"

Copy the dry run to the main checkout (on the Mac; the results folder's `.gitignore` must be in place first, step 0a, as Step 2's RUN.md step 0-pre) and check that nothing in it shows as committable:

    test -f <REPO>/$X/results/.gitignore && echo "gitignore OK"      # must print "gitignore OK"; otherwise do step 0a first
    mkdir -p <REPO>/$X/results/<RUN>
    rsync -av -e "ssh -p <port>" root@<host>:/workspace/scenegen/out/<RUN>/place-only root@<host>:/workspace/scenegen/out/<RUN>/place-only-console.log <REPO>/$X/results/<RUN>/
    git -C <REPO> status --short $X/results/<RUN>/place-only         # must print nothing (all local only)

**Stop here for the lead's look.** Do not hold the machine while waiting (planning's direction, 2026-11-30, after listen-v1 sat idle about 10 h): copy the dry run off, destroy the instance, and rent again for the render (a fresh quote and the user's own yes in the experiment window first, since one OK covers one rental; steps 2 to 4 again; placements are seeded, so the same scenes come back), unless the lead said at the quote to keep it. Keep the stop time given in the quote. The lead reads `place-only/pairs.jsonl` (scenes, skipped scenes, tries, rejection reasons, clips per variant), `place-only/scenes.jsonl` (what will and will not be rendered, and why) and the pictures `place-only/topdown/*.png`. The render starts only after the lead says so.

Then the render (preflight first; it stops before any scene if a side is wrong):

    REPO_COMMIT=<COMMIT> python src/generate_scenes.py --scenes-root /workspace/scenegen/scenes \
      --rlr-root /workspace/scenegen/rlr-audio-propagation --hrtf /workspace/scenegen/hrtf/mit_kemar_normal_pinna.sofa \
      --clips-root /workspace/scenegen/inputs/clips --out $R/gen --workers <W> 2>&1 | tee $R/gen-console.log
    echo "exit ${PIPESTATUS[0]}"

Exit 2: refused (pending config values, unconfirmed proposals, an order, clip, library or HRTF hash mismatch, or a `listening_only` clip in a scored run); exit 3: the preflight failed (no scene rendered); exit 1: a pair failed (all-zero response, or the engine saw an obstruction the numpy test did not; listed in `scenes.jsonl` with the reason) or raised an error (`timing.json` `errors`). In each case stop and tell the lead. The first 8 lines are the preflight cases (about +0.7 ms for the left source, -0.7 ms after the move to the right, if the library behaves as in Step 2). `timing.json` and `pairs.jsonl` hold the timing per pair. The place-only folder stays local (its files are not on the allow list).

## 6. Manifest, copy-off, check, destroy

On the machine:

    python /workspace/scenegen/repo/hear-lab/experiments/2026-11-26-step2-audio-check/src/make_manifest.py $R

On the Mac:

    mkdir -p <REPO>/$X/results/<RUN>
    rsync -av -e "ssh -p <port>" root@<host>:/workspace/scenegen/out/<RUN>/ <REPO>/$X/results/<RUN>/
    cd <REPO>/$X && /opt/homebrew/bin/python3.11 ../2026-11-26-step2-audio-check/src/make_manifest.py results/<RUN> --check   # "manifest OK"

Then on the machine once more `ls ~/.cache/huggingface/token /dev/shm/hft` (both absent), read the account credit, destroy the instance, read the credit again, and write the GPU, hourly price, hours, total cost and the estimate beside it into `LOG.md` and the rentals ledger.

## 7. What gets committed

`git status` in this folder shows only the allow-listed files of `results/.gitignore`: `<RUN>/manifest.sha256`, `<RUN>/gen/{run_config.json, preflight.json, pairs.jsonl, scenes.jsonl, timing.json}`, `<RUN>/gen/ground_truth/*.json`, `<RUN>/gen/tracks/*.json`, `<RUN>/env/*.txt` and `*.sha256`. Scan them first (a hit stays out of git and stays listed in the manifest):

    /usr/bin/grep -rnE "hf_[A-Za-z0-9]{20,}|/Users/|/home/[a-z]|@[A-Za-z0-9.-]+\.[a-z]{2,}|BEGIN [A-Z ]*PRIVATE KEY|_gs\"" $(git ls-files --others --exclude-standard results/<RUN>) || echo "scan clean"

Everything else (clips, placements, impulse responses, pictures, logs) is InteriorGS-derived and stays local. The lead listens to `results/<RUN>/gen/clips/*.wav` and looks at `gen/topdown/*.png`. To regenerate them: steps 2 to 5 with the same `<COMMIT>`, the same clips and a new `<RUN>` name (placements are seeded, so the same scenes and poses come back; the engine's ray tracing may differ in detail).
