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

Written in full before its quote, from the listening result (`make_file_lists.py` builds the extraction lists;
`run_features.py` then runs with no `--inputs`): render every scene from `place-v1` (and R4 as the
scored run's `RUN.md` steps 5 to 7 at its commit and seed), `run_features.py` for E1, E2 and the reference with a
timed batch of 100 files first (stop if the quote would be exceeded by more than 1.5 times), `test_features.py` on
the machine with the real packages before any extraction, then `run_readout.py`, copy-off and destroy.
