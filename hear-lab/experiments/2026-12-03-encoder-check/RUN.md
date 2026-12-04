# Encoder check: how to run it

What this does, in one breath: on the Mac, it splits the rooms and clips and places every still scene (free, no
audio); on a small CPU-only rental, it renders 24 of those scenes for the owner to listen to blind; on a later GPU
rental (its own quote and yes), it renders every scene, runs the two encoders and the hand-crafted reference on them,
trains the read-outs and scores them by `PLAN.md` section 6. Design and rules: `PLAN.md`. Parameters: `config.yaml`.
File formats: `CODE.md`.

Renting is the experiment specialist's (`../../STANDARDS.md`, "Where experiments run"). **Each rental needs the
owner's own yes typed in the experiment window after a quote; nothing here rents anything.** Every script refuses
unless `config.yaml` `proposals_confirmed_by_lead` holds a date.

Placeholders: `<REPO>` the main checkout on the Mac (never a worktree: `git worktree remove` deletes ignored files),
`<COMMIT>` the commit that is run (record it in `LOG.md`), `<host>` `<port>` the instance's SSH address. On the Mac
`X=hear-lab/experiments/2026-12-03-encoder-check`, `G=hear-lab/experiments/2026-11-29-scene-generator`,
`S=hear-lab/experiments/2026-12-01-scored-run-10s`. Python on the Mac: `/opt/homebrew/bin/python3.11`.

## 0. On the Mac: split and placement (free; PLAN section 7, item 3)

**0a. Results folder in the main checkout** (it may be on another branch, where this folder does not exist):

    D=<REPO>/$X/results
    mkdir -p $D
    [ -f $D/.gitignore ] || git -C <REPO> show <COMMIT>:$X/results/.gitignore > $D/.gitignore
    git -C <REPO> check-ignore -q $D/place-v1/placements.jsonl && git -C <REPO> check-ignore -q $D/place-v1/audio/x.wav && echo "ignored OK"

**0b. Inputs already on the Mac** (local only): the 98 scenes' `structure.json` and `labels.json` in
`<REPO>/$S/results/inputs/scenes/` and the 60 clips in `<REPO>/$S/results/inputs/clips/` (the scored run's step 0b);
the RLR material config the mesh builder reads (`RLRAudioPropagationPkg/data/mp3d_material_config.json` of the RLR
clone at the pinned commit; record its sha256 in `LOG.md`).

**0c. Split, then place every scene** (code at `<COMMIT>`, run from a checkout of it; outputs into the main checkout):

    cd <checkout of COMMIT>/$X/src
    P=/opt/homebrew/bin/python3.11; IN=<REPO>/$S/results/inputs; OUT=$D/place-v1; MC=<material config>
    $P still_scenes.py split --scenes-root $IN/scenes --clips-root $IN/clips --material-config $MC --out $OUT 2>&1 | tee $OUT-split.log
    $P still_scenes.py place --split $OUT/split.json --scenes-root $IN/scenes --clips-root $IN/clips --material-config $MC --out $OUT 2>&1 | tee $OUT-place.log
    $P still_scenes.py listening select --run $OUT
    git -C <REPO> status --short --ignored $X/results/place-v1    # placements.jsonl and split_report.json must show as ignored (!!)

Read `place_summary.json`: counts per level, length and set (5,700 scenes in all), poses per room, rooms that gave no
pose, seconds per scene. These numbers go to the owner with the listening quote. The rentals render from this
placement file; it is never made again on the machine.

## 1. Listening rental (CPU only; PLAN section 7, item 4)

**Machine:** one Linux x86-64 instance, Ubuntu 22.04, at least 8 cores, 16 GB RAM, 30 GB disk, on demand; no GPU is
used (the cheapest offer that meets these and a host reliability of at least 0.98). Before renting: `vastai show user`
shows the HEAR Lab account.

**1a. Upload** (from the Mac):

    ssh -p <port> root@<host> mkdir -p /workspace/ec/repo /workspace/ec/inputs/clips /workspace/ec/inputs/scenes /workspace/ec/out/listen-v1/env
    cd <REPO> && git archive --format=tar <COMMIT> hear-lab/src $X $G hear-lab/experiments/2026-11-26-step2-audio-check/src $S/clips.yaml \
      | ssh -p <port> root@<host> 'tar -x -C /workspace/ec/repo'
    rsync -av -e "ssh -p <port>" $S/results/inputs/clips/ root@<host>:/workspace/ec/inputs/clips/
    rsync -av -e "ssh -p <port>" $S/results/inputs/scenes/ root@<host>:/workspace/ec/inputs/scenes/
    rsync -av -e "ssh -p <port>" $X/results/place-v1/ root@<host>:/workspace/ec/out/listen-v1/

**1b. Setup:** the scene generator's `RUN.md` steps 3a to 3c with `/workspace/ec` in place of `/workspace/scenegen`
(system packages, pinned Miniconda and its sha256, `requirements-scenegen.txt`, RLR at the pinned commit with the
library's `file` and sha256 checks, the KEMAR HRTF with its sha256, the clips' sha256 against `clips.yaml`). Then on
the machine: `cd $X/src && python -m unittest test_still_scenes 2>&1 | tail -3` (must end in OK), and
`sha256sum` of the material config, which must equal the one recorded for 0b.

**1c. Render the listening subset and make the copies:**

    cd /workspace/ec/repo/$X/src; R=/workspace/ec/out/listen-v1
    python still_scenes.py render --run $R --listening $R/listening.json --scenes-root /workspace/ec/inputs/scenes \
      --clips-root /workspace/ec/inputs/clips --rlr-root /workspace/ec/rlr-audio-propagation \
      --hrtf /workspace/ec/hrtf/mit_kemar_normal_pinna.sofa --workers <cores - 2> 2>&1 | tee $R/render-console.log
    python still_scenes.py listening copies --run $R --out $R/listening

**1d. Copy off, check, destroy:** rsync `$R` into `<REPO>/$X/results/listen-v1/`, write `manifest.sha256` on the
machine first and check it on the Mac, then `vastai destroy instance`. Ledger row in `../../compute/vastai-rentals.csv`
from `vastai`'s own numbers.

**1e. The owner listens** to `listening/copies/` (L01 to L24) and fills `answer_sheet.csv` (how many sources, the side
of each). `key.json` is opened only after the sheet is handed back.

## 2. Main rental (GPU; PLAN section 7, item 5)

**Waits on:** the owner's blind listening result (section 1e) logged in `LOG.md`, then the quote and the owner's own yes in
the experiment window. If the listening finds a problem in the R1 to R3 renders (a source not heard, a side wrong), this
section changes before any quote. Everything below is written from the merged code and does not depend on the listening
otherwise. The settings are `config.yaml` at `<COMMIT>` (pooled probes 300 epochs, per-frame 20: PLAN amendment 2026-12-04).

Placeholders as above; `<SCORED>` = `65a9f181dc8a682c04b23d5d3839aa231f2e3404`, the commit scored-v1 ran at (its `LOG.md`
2026-12-02), for R4's render. Code blocks are indented 4 spaces as Markdown; drop that indent when copying them (the heredoc in 2j needs it). **Set these in every shell, on the Mac and on the machine** (relative paths are below the
repo root: `<REPO>` on the Mac, `/workspace/ec/repo` on the machine; `R` is the run folder on the machine, used by the
Mac's ssh and rsync lines too):

    X=hear-lab/experiments/2026-12-03-encoder-check; G=hear-lab/experiments/2026-11-29-scene-generator
    S=hear-lab/experiments/2026-12-01-scored-run-10s; BU=hear-lab/experiments/2026-11-29-midasheng-spatial-bringup
    R=/workspace/ec/out/<RUN>

 Any hash, `file`, version or count below that differs: stop, copy off as in 2j, destroy,
tell the lead; no machine is held while waiting (a new rental needs a fresh quote and the owner's yes).

**2a. On the Mac, before renting**

    D=<REPO>/$X/results; test -f $D/.gitignore && echo "gitignore OK"
    ls $D/place-v1/placements.jsonl $D/place-v1/scenes.jsonl                      # the placement the machine renders from
    ls <REPO>/$BU/results/bringup-v2/known_answer/clips/*_two_ear.wav | wc -l        # 48 (known-answer gate clips; only two_ear is read)
    git -C <REPO> ls-tree -r --name-only <COMMIT> $S/results/scored-v1/gen/ground_truth | wc -l   # 360 (R4's labels)
    git -C <REPO> cat-file -t <SCORED>                                             # commit

**2b. Machine.** One Linux x86-64 on-demand instance, one **A100 80 GB** (SXM4 or PCIe; an H100 80 GB also does), image
`nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04` (scored-v1's), driver showing CUDA 12.8 or higher, **at least 16 CPU
cores** (the still render runs one scene per core), at least 64 GB RAM, 150 GB disk, host reliability at least 0.98. Why
the A100: every encoder timing in PLAN section 8 is an A100 timing and scored-v1 ran this image on one. Our loader reads
only the encoder keys (about 3 GB in float32, `speculative`), so a 24 GB card would likely do, but it is untested and
its time is unknown. Disk: the model snapshot 33.5 GB, rendered audio about 28 GB (4,800 ten-second and 900
thirty-second files of float32 at 44.1 kHz, plus R4's 360), two conda environments, per-frame features a few GB.
`vastai show user` shows HEAR Lab before renting.

**Time (PLAN section 8 as amended; `speculative` until 2g):** setup about 0.6 h; render about 0.3 h for R1 to R3 (listen-v1:
24 scenes in 7.9 s on 8 workers) plus about 0.25 h for R4 (scored-v1: placement 677 s and render 91 s for 360 scenes);
encoders about 2.2 h (an upper bound from E1's whole generate call); probes about 1.5 h (per-frame, a Mac CPU timing) and
minutes for the pooled ones; the cue table minutes of spare CPU beside the encoders (no added hours); copy-off small. **About 4.8 h**; the quote gives the stop time.

**2c. Upload** (from the Mac; attach the SSH key first: the team account has none on file)

    vastai attach ssh <instance> "$(cat ~/.ssh/id_ed25519.pub)"
    ssh -p <port> root@<host> mkdir -p /workspace/ec/repo /workspace/ec/repo-scored /workspace/ec/inputs/clips /workspace/ec/inputs/scenes /workspace/ec/inputs/ka_clips $R/env
    cd <REPO> && git archive --format=tar <COMMIT> hear-lab/src $X $G $S $BU hear-lab/experiments/2026-11-26-step2-audio-check/src \
      | ssh -p <port> root@<host> 'tar -x -C /workspace/ec/repo'
    git archive --format=tar <SCORED> hear-lab/src $G $S hear-lab/experiments/2026-11-26-step2-audio-check/src \
      | ssh -p <port> root@<host> 'tar -x -C /workspace/ec/repo-scored'
    rsync -av -e "ssh -p <port>" $S/results/inputs/clips/ root@<host>:/workspace/ec/inputs/clips/
    rsync -av -e "ssh -p <port>" $S/results/inputs/scenes/ root@<host>:/workspace/ec/inputs/scenes/
    rsync -av -e "ssh -p <port>" $X/results/place-v1/ root@<host>:$R/
    rsync -av -e "ssh -p <port>" $BU/results/bringup-v2/known_answer/clips/*_two_ear.wav root@<host>:/workspace/ec/inputs/ka_clips/

No Hugging Face token goes up: the scene files come from the Mac, and the model and the Spatial-AST checkpoint are not
gated. Upload about 220 MB (clips and scenes about 50 MB, place-v1 6 MB, the 48 two-ear clips about 160 MB): about 7 min at
the Mac's 0.5 MB/s.

**2d. Setup.** If the host drops SSH connections (listen-v1's did), run each block as a script in the background on the
machine (`nohup bash block.sh > block.log 2>&1 &`) and read the log back.

- System, Miniconda (py313_25.11.1-1, sha256 `e0b10e050e8928e2eb9aad2c522ee3b5d31d30048b8a9997663a8a460d538cef`), `conda tos
  accept`, `nvidia-smi`, `free`, `df`, `nproc` into `$R/env/`: the scored run's `RUN.md` step 3a with `/workspace/ec`,
  **without its four `export` lines** (`EXP`, `GEN`, `BU`, `R`): this section's block above holds; `EXP` and `GEN` are
  set only in 2f.
- The `midasheng` environment, the authors' repo at `f314b3455e7fd94c60ad078655a39d69bcd05232` and the model at
  `bc0ee48469f2e46925abfc8d4e1abb0534fabda4` (`fetch.py model --dest /workspace/ec/model`, `check_pins.py` must end in
  "pins OK"): the bring-up's `RUN.md` steps 3b and 3c with `/workspace/ec`, run from `/workspace/ec/repo/$BU/src`.
- In `midasheng`, for E2, the reference and the tests (ours; the Mac's versions):
  `pip install timm==0.6.7 scipy==1.16.3 pytest==7.1.2 librosa==0.10.2.post1 && pip freeze > $R/env/midasheng-pip-freeze.txt`.
  librosa: Spatial-AST's `utils/stft.py` imports it (window and mel filters at model build) and its `environment.yml`
  does not list it; the version is ours (`recalled` as a current release: if pip cannot find it, stop and tell the lead).
  Spatial-AST's `environment.yml` pins Python 3.10, torch 2.0.1 and timm 0.3.2 (with its `timm_patch`); we run its
  code in the `midasheng` environment (torch 2.8.0) because the checkpoint's `weights_only` scan
  (`torch.serialization.get_unsafe_globals_in_checkpoint`) needs a newer torch, and its code imports from timm only
  `to_2tuple`, `DropPath` and `trunc_normal_` (`spatial_ast.py`, `utils/vision_transformer.py`, `utils/patch_embed.py`
  at the pinned commit), which do not change the forward pass at inference. Recorded in `LOG.md` as ours.
- Spatial-AST code and checkpoint:

      cd /workspace/ec && git clone https://github.com/zszheng147/Spatial-AST.git spatial-ast
      git -C spatial-ast checkout a5638035e9a4dd3da3d4a23873af719062710586 && git -C spatial-ast rev-parse HEAD | tee $R/env/e2-commit.txt
      hf download zhisheng01/SpatialAudio --repo-type dataset --revision c531a88b8334182d463ab013db420c02eb907036 \
        --include SpatialAST/finetuned.pth --local-dir /workspace/ec/e2ckpt
      ls -l /workspace/ec/e2ckpt/SpatialAST/finetuned.pth       # 1037808949 bytes
      sha256sum /workspace/ec/e2ckpt/SpatialAST/finetuned.pth | tee $R/env/e2-checkpoint.sha256   # b19bd06bb8961e2e6b9a716f198a0ec13d24ef23d8350ebb148772f2ba59645b

  (`hf` is installed with the model environment's `huggingface_hub`; the loader checks size and hash again and refuses
  a global outside its allow list by name: if it refuses `argparse.Namespace` or names another, stop and tell the lead.)
- The `scenegen` environment, RLR, HRTF, clips: the scored run's `RUN.md` step 3c with `/workspace/ec`; the material
  config's sha256 must be `77cc3b16f45843b1138020837d4f78aeaf0abda2427f658291b632d84afbb1f4` (as on the Mac and listen-v1).
- Unit tests on the machine (all must pass; **no test may be skipped here**: the 2 Mac skips are the torchaudio ones):

      conda activate scenegen && cd /workspace/ec/repo/$X/src && python -m unittest test_still_scenes 2>&1 | tail -3 | tee $R/env/unit-tests-scenes.txt   # OK
      conda activate midasheng && ENCODER_CHECK_E1_CODE=/workspace/ec/model ENCODER_CHECK_E2_CODE=/workspace/ec/spatial-ast \
        python -m pytest -q -s test_features.py test_make_file_lists.py test_readout.py test_cue_table.py > $R/env/unit-tests-features.txt 2>&1; echo "exit $?"
      tail -1 $R/env/unit-tests-features.txt                                          # "N passed", no "skipped"
      /usr/bin/grep "test-only stand-ins in use" $R/env/unit-tests-features.txt       # "test-only stand-ins in use: none; ..."

  A skip, or any stand-in named (einops, torchaudio, librosa), means a package is missing: stop.

**2e. Render R1 to R3** (`scenegen`; from the placement file; nothing is placed again)

    cd /workspace/ec/repo/$X/src && REPO_COMMIT=<COMMIT> python still_scenes.py render --run $R --scenes-root /workspace/ec/inputs/scenes \
      --clips-root /workspace/ec/inputs/clips --rlr-root /workspace/ec/rlr-audio-propagation \
      --hrtf /workspace/ec/hrtf/mit_kemar_normal_pinna.sofa --workers <cores - 2> 2>&1 | tee $R/render-console.log
    python -c "import json,collections; r=[json.loads(l) for l in open('$R/render.jsonl')]; print(len(r), collections.Counter(x['status'] for x in r), sum(len(x['problems']) for x in r))"
    # 5700 Counter({'rendered': 5700}) 0

The preflight must pass (left +0.73 ms, right after the move the mirror). Check the CPUs are busy a few minutes in.
A scene that fails or a non-zero exit: stop as above.

**2f. Render R4** (the scored run's moving scenes, from its own code at `<SCORED>`, its config and seeds): the scored
run's `RUN.md` steps 5 and 7 with `EXP=/workspace/ec/repo-scored/$S`, `GEN=/workspace/ec/repo-scored/$G`, scenes and
clips from `/workspace/ec/inputs`, `--out $R/r4/gen` (step 5's `prep` in `$R/r4/prep`), `REPO_COMMIT=<SCORED>`. Its
peak check (step 8) is not run: the encoder check scales every file by the level rule. Then R4's labels must be
scored-v1's:

    diff -r $R/r4/gen/ground_truth /workspace/ec/repo/$S/results/scored-v1/gen/ground_truth && echo "R4 ground truth equal"

If they differ, stop (R4 would be read against labels that do not match its audio).

**2g. File lists and the timed batch** (`midasheng`)

    cd /workspace/ec/repo/$X/src
    python make_file_lists.py --run $R --ka-clips-dir /workspace/ec/inputs/ka_clips --check-files | tee $R/file-lists-console.log   # counts per file kind; refuses on a missing wav
    A="--run $R --file-list $R/file_list.jsonl --device cuda"
    python run_features.py $A --encoder e1 --e1-model-dir /workspace/ec/model --timing-batch
    python run_features.py $A --encoder e2 --e2-repo-dir /workspace/ec/spatial-ast --e2-checkpoint /workspace/ec/e2ckpt/SpatialAST/finetuned.pth --timing-batch
    python run_features.py $A --encoder ref --device cpu --timing-batch

`features/<encoder>/timing.json` "timing_batch" gives seconds per file for the first 100 files. Project each encoder over
the whole list (the list's file and input counts from the console log). Watch `nvidia-smi` once during E1: utilisation
above zero. **If the projected total of the rental would exceed the quoted hours by more than 1.5 times, stop** (PLAN
section 7, item 5): copy off as in 2j, destroy, and tell the lead with the projection.

**2h. Main extraction** (the same commands without `--timing-batch`; finished files are skipped, the timing batch's
frames are added). `ref` runs on the CPU and may run beside E1 or E2 in a second shell. A crash: run the same command
again (it resumes from `progress.jsonl`).

**Cue table** (PLAN amendment 2026-12-04; descriptive, no bar): once 2e has rendered R1, in another shell during 2h, one
process at the lowest CPU priority so it cannot slow or block the encoders (ref runs on the CPU too):

    conda activate midasheng && cd /workspace/ec/repo/$X/src
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 python cue_table.py --run $R 2>&1 | tee $R/cues-console.log
    # "[cues] 1900 rows -> .../cues/r1_cues.csv"; 8 files took about 1 s on the Mac (listen-v1's R1 renders)

It reads `audio/` and `ground_truth/` only and writes `cues/r1_cues.csv` once at the end (scipy comes from the 2d `pip install` in
`midasheng`; `scenegen` has it too). If it fails, the encoders go on; run it again after them. Before 2j: `ls $R/cues/r1_cues.csv`
(no table, no copy-off yet). It is small and comes off with the 2j rsync (no audio is copied off).

**2i. Read-out** (`midasheng`, GPU)

    python run_readout.py --run $R --device cuda 2>&1 | tee $R/readout-console.log

It reads `$R/scenes.jsonl`, `$R/features`, the known-answer list (config) and R4's ground truth (config), and writes
`$R/readout/predictions.jsonl` and `summary.json` (it refuses to overwrite them). The label per tap and the reading follow
PLAN section 6.

**2j. Manifest, copy-off, check, destroy**

On the machine (`scenegen`): the frames to copy off (ours: `features.frames_copied_per_level` 20, the first 20 uids in uid
order of each scene level's read-out test set at 10 s, R1 from test_a and R2, R3 from test_b, and every R4 file), packed
into one tar so no remote glob is needed; then the manifest:

    cat > /workspace/ec/frames_pick.py <<'EOF'
    import json, sys
    rows = [json.loads(l) for l in open(sys.argv[1] + "/scenes.jsonl")]
    pick = []
    for lv, st in (("R1", "test_a"), ("R2", "test_b"), ("R3", "test_b")):
        pick += sorted(r["uid"] for r in rows if r["level"] == lv and r["set"] == st and float(r["length_s"]) == 10.0)[:20]
    print("\n".join(pick))
    EOF
    python /workspace/ec/frames_pick.py $R > $R/frames_copy.txt; wc -l < $R/frames_copy.txt          # 60
    cd $R && ls -d features/*/*/two_ear/0/frames > /tmp/fdirs.txt
    ( for d in $(cat /tmp/fdirs.txt); do for u in $(cat frames_copy.txt); do echo $d/$u.npy; done; ls $d | grep -E '^(a_gap|b_cross)-' | sed "s|^|$d/|"; done ) > frames_files.txt
    tar -cf frames_copy.tar -T frames_files.txt && tar -tf frames_copy.tar | wc -l                    # = wc -l < frames_files.txt
    cp /workspace/ec/repo/$X/config.yaml $R/env/config.yaml.txt
    python /workspace/ec/repo/hear-lab/experiments/2026-11-26-step2-audio-check/src/make_manifest.py $R

(R4's frame files keep the scored run's scene uids, `a_gap-...` and `b_cross-...`; check the names against `ls` of one
frames folder before the tar.) On the Mac (into the main checkout): everything except audio and per-frame arrays, then the
tar, unpacked:

    rsync -av --exclude audio/ --exclude 'frames/' --exclude r4/gen/clips/ -e "ssh -p <port>" root@<host>:$R/ $D/<RUN>/
    cd $D/<RUN> && tar -xf frames_copy.tar && rm frames_copy.tar
    cd <REPO>/$X && /opt/homebrew/bin/python3.11 ../2026-11-26-step2-audio-check/src/make_manifest.py results/<RUN> --check | /usr/bin/grep -v '^missing ' ; echo "exit ${PIPESTATUS[0]}"

The manifest lists every file on the machine, so `--check` exits 1 with a "missing" line for each file left there
(audio, R4 clips, the other frames, the tar itself). Pass rule: after the filter, no "differs" or "not listed" line, and
the number of "missing" lines equals the files left behind (`wc -l` of the machine's `find $R -type f` minus the local
count, plus one for the tar). Then: credit, destroy, credit again; `LOG.md` and the ledger row with
`vastai`'s own numbers. Commit only the allow-listed files after the scan of section 0's `RUN.md` step 7 pattern.
