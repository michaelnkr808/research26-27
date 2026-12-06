# Stop E: how to run it (a small closed-loop GN-Bench run with audio, Step 3)

What this does, in one breath: on one rented A100 80 GB it sets up Step 1's WNM-3D server and GN0 client exactly as
Step 1 ran them, plus Step 2's audio environment and the encoder check's E1; re-renders one Step 2 episode and stops
unless the host reproduces Step 2's audio bit for bit; picks the first 10 of stop B's development ids whose scene builds
Step 2's mesh; then runs those 10 test_unseen episodes three times, each with its own server load: **R** the released
model (Step 1's settings, no hook), **Z0** stop A's audio modules alone (zero-init output, no LoRA), **Z** stop A's whole
change at step 0 (LoRA with B = 0 plus the audio modules). In Z0 and Z, RLR renders the telephone at the agent's pose
inside the loop (three 0.1 s sub-steps per executed action), E1 encodes the 10.08 s window once per query, and the
tokens travel with the request into stop A's audio branch; both ends hash them per query. **R2**, a second load of the
released model, runs only when Z0's outcomes differ from R's. Checked: the episodes finish; the audio reaches the
server on every query (hashes equal, consumed); the time per episode with audio; and, under the PROPOSED rule of the
PLAN amendment "2026-12-06: stop E build and outcome check", whether Z0 equals R. Values: `config-stope.yaml`; code:
`CODE.md`, "Stop E"; tests: `src/test_stope.py`.

**The rental.** The experiment lead's: the owner's yes on the quote, `vastai show user` (HEAR Lab), the offer, destroy.
It runs only after this code is merged and the amendment is confirmed (`plan_confirmed` a date; `audio.gain_db` set from
stop D's `gain.json`; `rental.quote_usd` and `rental.stop_after_create_h` set): every machine command refuses while one
is `pending`. Nothing here rents anything.

Placeholders as `RUN-stopd.md`: `<REPO>` the MAIN checkout on the Mac (never a worktree), `<COMMIT>` the merged commit,
`<SCRATCH>` the Mac session's scratchpad, `<ID>` `<host>` `<port>`, `<STOP_AT>` = creation time +
`rental.stop_after_create_h` as Unix seconds. On the Mac: `E=hear-lab/experiments/2026-12-05-audio-into-wnm3d`,
`S1=hear-lab/experiments/2026-11-21-rung1-wnm3d-baseline`, `S2=hear-lab/experiments/2026-11-26-step2-audio-check`,
`X=hear-lab/experiments/2026-12-03-encoder-check`, `BU=hear-lab/experiments/2026-11-29-midasheng-spatial-bringup`.
Code blocks are indented 4 spaces: drop the indent when copying (heredocs end at an `EOF` line that must start the line).

**Safety pattern (as RUN-stopd.md, unchanged):** the stop timer is the first thing started on the machine, before any
upload or token; setup and run go in the background under `nohup` with markers; any failure writes the manifest of what
exists, then a marker the timer watches (it stops the machine 20 minutes later; the hard stop stays `<STOP_AT>`); the
stop call is retried until it succeeds; no key or token is printed or saved (the instance's own key is read from the
container's environment; the Hugging Face token lives in `/dev/shm/hft` only during setup and is deleted, and setup
checks it is gone; the services' local key lives in `/dev/shm` for one pass); `init-run` runs on the machine too, so
the run's `.gitignore` is in the manifest; the manifest is written after the last `steps.log` line; the copy-off rsync
never uses `--delete`; `--check` before destroy. **The host check is the first run step**: a host that does not
reproduce Step 2 episode 0710_841546_440's `_two_ear.wav` (sha256 22670415f9cde669c82e16250f1ace664776319ad50bd25ae9b65b98729daa49) is not
used: the run stops with `HOST_MISMATCH` and `RUN_FAILED`, and the lead destroys the instance.

## 0. On the Mac, before renting (free)

    cd <REPO>
    git worktree add --detach <SCRATCH>/stope-code <COMMIT>      # read-only copy of the code (not in <REPO>)
    P=/opt/homebrew/bin/python3.11; C=<SCRATCH>/stope-code/$E/src
    ( cd $C && PYTHONDONTWRITEBYTECODE=1 $P -m unittest test_stope test_stopa test_stopd 2>&1 | tail -3 )   # OK
    $P $C/stope_analyze.py estimate                   # the "Time" section's low and high, from config timing
    $P $C/stope_analyze.py init-run <REPO>/$E/results/stope-v1
    I=<REPO>/$E/results/stope-inputs && mkdir -p $I/poses/poses
    head -n 20 <REPO>/$E/results/stopb-v1/dev_set_ids.txt > $I/candidates.txt      # config episodes.candidates_first_n
    shasum -a 256 <REPO>/$E/results/stopb-v1/dev_set_ids.txt     # 1611d36c...57fb (episodes.candidates_sha256)
    cp <REPO>/$E/results/stopb-v1/dev_set_ids.txt $I/
    cp <REPO>/$E/results/stopd-inputs/poses/poses/0710_841546_440.json $I/poses/poses/   # the host check's pose file
    cp <REPO>/$E/results/stopd-v1/gain.json $I/                  # S3-6's gain; sha256 62d11597...e4e4 (audio.gain_file_sha256)
    shasum -a 256 <REPO>/$S1/results/episode_order.txt           # 25366209...2728 (Step 1's setup.sh verify reads it)

**What goes up:** the code by `git archive` (`hear-lab/src`, `$E`, `$S1`, `$S2`, `$X`, `$BU`); `results/stope-inputs/`
(the 20 candidates, the dev-set file, the host check's pose file, `gain.json`); Step 2's `results/inputs/telephone.wav`;
Step 1's `results/episode_order.txt`. Downloaded on the machine: Step 1's checkpoint, tokenizer, GN-Matrix parquet
and the 839 test_unseen scene folders (Step 1's `setup.sh`, unchanged), the host-check scene's four small files, RLR,
the HRTF, the E1 snapshot (the bring-up's `fetch.py`), the four conda environments.

**0c. The SSH key** (after the lead creates the instance): `vastai attach ssh <ID> "$(cat ~/.ssh/id_ed25519.pub)"`

## 1. Machine and quote

One Linux x86-64 on-demand instance with **one A100 80 GB** (SXM or PCIe). 40 GB does not fit: Step 1's server alone
held 36,851 MiB on the H100 (`$S1/results/main/runs/main/launch_20261122T221747Z/nvidia-smi.csv`, the run's maximum),
and Z adds the 240 LoRA modules of rank 128, the projector and the 11 audio cross-attentions (616 million parameters,
`stopa_patch.expected_trainable` on `config-stopa.yaml`: about 1.2 GB in bf16) and E1 in the encoder service on the same GPU. **At least 32 effective CPU cores** (the simulator's renderer, the render service
and E1's resampling run beside each other), at least 64 GB RAM, **200 GB disk** (Step 1's machine had 200 GB: the
checkpoint 26 GB, the 839 scene folders 34 GB, the wnm_3d and bae environments; plus the E1 snapshot 33.5 GB, the
step2audio and midasheng environments about 10 GB), host reliability at least 0.98, the driver showing **CUDA 12.9 or
higher** in `nvidia-smi` (Step 1's wnm_3d environment is torch 2.8.0 + cu129), image
`nvidia/cuda:12.9.1-devel-ubuntu22.04` (Step 1's two rentals).

**The host check depends on the CPU** (risk for the quote): stop D's host check passed on an AMD EPYC 7713
(`results/stopd-v1/env/lscpu.txt`), while stop C's Intel host did not reproduce the reference render
(`config-stopd.yaml` line 35). The check needs the step2audio environment and RLR, so it runs after setup: a host that fails it costs the boot,
the upload and the whole setup (about 1 h) before it is found.
Recommended: an offer whose `cpu_name` is an AMD EPYC, best the 7713; otherwise the quote names this risk (the setup
hours lost if the host fails).

**Downloads: about 120 to 135 GB** (`speculative`): stop A's whole rental was billed for 92.9 GB of downloads (its setup:
the wnm_3d environment, the checkpoint, step2audio, midasheng and the E1 snapshot) (`LOG.md` 2026-12-06, "Over the cap"), plus Step 1's 839
test_unseen scene folders (34 GB, `$S1/results/main/env/interiorgs_size.txt`) and the bae environment, less stop A's
route A training data. Whether GN-Bench needs all 839 folders for 10 episodes is not known (Step 1's `setup.sh` requires
them, and is kept unchanged). **Quote:** the billed hourly rate with 200 GB of disk from an offer search with
`--storage 200`, e.g. `vastai search offers 'gpu_name=A100_SXM4 gpu_ram>=80 num_gpus=1 cpu_cores_effective>=32
disk_space>=200 reliability>=0.98 cuda_vers>=12.9' --storage 200 -o dph`, then **plus the offer's download price times
about 0.135 TB** (`inet_down_cost`; stop A's bill went over its cap by leaving this out), the hours of section 7 and the
total; the cost at the stop.

## 2. The stop timer first, then the upload

    ssh -p <port> root@<host> 'mkdir -p /workspace/stope/repo /workspace/stope/inputs /workspace/stope/out'

**2a. The stop timer, the first thing on the machine**: `RUN-stopd.md` section 2a with `stopd` replaced by `stope`
everywhere (the same 18 lines: the instance id and key from `/proc/1/environ`, `vastai==1.11.0` in its own venv, the
`show instance` check to `/dev/null`, `timer.sh` watching `WORK_DONE`, `RUN_FAILED` and `SETUP_FAILED` with the 1200 s
grace unless `COPYING`, never past `STOP_AT`, the stop call retried), then

    nohup /workspace/stope/timer.sh <STOP_AT> 1200 > /workspace/stope/timer.out 2>&1 &
    sleep 2; pgrep -f timer.sh && date -u -d @<STOP_AT> && echo "timer running"

If any line of 2a fails, the lead destroys the instance at once from the Mac; nothing is uploaded to a machine without a
working stop.

**2b. Upload (from the Mac), only after 2a printed "timer running"**

    cd <SCRATCH>/stope-code && git archive --format=tar -o <SCRATCH>/stope-code.tar <COMMIT> hear-lab/src $E $S1 $S2 $X $BU
    ssh -p <port> root@<host> 'tar -x -C /workspace/stope/repo' < <SCRATCH>/stope-code.tar
    rsync -av -e "ssh -p <port>" <REPO>/$E/results/stope-inputs/ <REPO>/$S2/results/inputs/telephone.wav root@<host>:/workspace/stope/inputs/
    ssh -p <port> root@<host> 'mkdir -p /workspace/stope/repo/'$S1'/results'
    rsync -av -e "ssh -p <port>" <REPO>/$S1/results/episode_order.txt root@<host>:/workspace/stope/repo/$S1/results/
    ssh -p <port> root@<host> 'umask 077 && cat > /dev/shm/hft' < ~/.cache/huggingface/token     # InteriorGS is gated; tmpfs only

## 3. Setup (on the machine, in the background, with a done-marker)

Step 1's `setup.sh` is run unchanged (its stages, pins, sha256 checks, the 429 retries and the token removal); the
host-check scene comes first, while the token is there; then the audio and encoder environments as stop D's.

    cat > /workspace/stope/setup.sh <<'EOF'
    #!/bin/bash
    set -eEuo pipefail
    W=/workspace/stope; R=$W/out/stope-v1; RE=$W/repo/hear-lab/experiments
    E=$RE/2026-12-05-audio-into-wnm3d; S1=$RE/2026-11-21-rung1-wnm3d-baseline; S2=$RE/2026-11-26-step2-audio-check
    BU=$RE/2026-11-29-midasheng-spatial-bringup
    mkdir -p $R/env && cd $W
    trap 'echo "SETUP FAILED at line $LINENO"; rm -f /dev/shm/hft; python3 $S2/src/make_manifest.py $R || true; touch $W/out/SETUP_FAILED' ERR
    # --- Step 1's machine record, apt, Miniforge, wnm_3d, bae (unchanged)
    bash $S1/src/setup.sh record apt conda env-wnm env-bae
    source /workspace/miniforge3/etc/profile.d/conda.sh
    cact() { set +u; conda activate "$1"; set -u; }; cdeact() { set +u; conda deactivate; set -u; }   # set -u breaks wnm_3d's activate.d (stope-v1)
    cact bae && python $E/src/stope_analyze.py init-run $R && cdeact
    # --- the host-check scene's small files (Step 2's train_seen scene), while the token is there
    cact wnm_3d
    HF_TOKEN="$(cat /dev/shm/hft)" hf download spatialverse/InteriorGS --repo-type dataset --revision 334dfeea4e0241033b4e5de97c01bc7c9c080530 \
      --local-dir $W/scenes-hc --include 0710_841546/labels.json 0710_841546/structure.json 0710_841546/occupancy.json 0710_841546/occupancy.png
    cdeact
    # --- Step 1's downloads (checkpoint, tokenizer, parquet, the 839 scene folders; it deletes /dev/shm/hft), verify, token check
    bash $S1/src/setup.sh downloads verify token-check
    cp -r /workspace/rung1/env $R/env/step1-setup
    # --- the audio environment, RLR, HRTF (RUN-stopd.md 3, unchanged)
    conda create -n step2audio python=3.11 -y && cact step2audio
    pip install -r $S2/src/requirements-step2.txt && pip check && pip freeze > $R/env/step2audio-pip-freeze.txt
    git clone -q https://github.com/facebookresearch/rlr-audio-propagation.git
    git -C rlr-audio-propagation checkout -q 4fd446b4abb5c71fb7a232a083bbddd65f25fc6f
    L=rlr-audio-propagation/RLRAudioPropagationPkg/libs/linux/x64/libRLRAudioPropagation.so
    sha256sum $L > $R/env/rlr-library.sha256 && grep -q 31e948eef4908d8cbb403b5f445d9d0eab59fc81b05a658538f8795984f9bfb4 $R/env/rlr-library.sha256
    ldd $L > $R/env/rlr-ldd.txt && ! grep -q "not found" $R/env/rlr-ldd.txt
    sha256sum rlr-audio-propagation/RLRAudioPropagationPkg/data/mp3d_material_config.json > $R/env/material-config.sha256
    grep -q 77cc3b16f45843b1138020837d4f78aeaf0abda2427f658291b632d84afbb1f4 $R/env/material-config.sha256
    mkdir -p hrtf && curl -fsSL -o hrtf/mit_kemar_normal_pinna.sofa https://sofacoustics.org/data/database/mit/mit_kemar_normal_pinna.sofa
    sha256sum hrtf/mit_kemar_normal_pinna.sofa inputs/telephone.wav > $R/env/hrtf-telephone.sha256
    grep -q e7035994f5fd754058424c061380ee92b1d5ed58fccef2887a4266916616acdf $R/env/hrtf-telephone.sha256
    grep -q 3522b2ebadc2893d09bcff02755bee6471029579897eec750745a711673fe9bd $R/env/hrtf-telephone.sha256
    ( cd $S2/src && python -m unittest test_step2lib ) > $R/env/unit-tests-step2.txt 2>&1
    cdeact
    # --- the encoder environment and the E1 snapshot (RUN-stopd.md 3, unchanged)
    git clone -q https://github.com/xiaomi-research/midashenglm-spatial.git
    git -C midashenglm-spatial checkout -q f314b3455e7fd94c60ad078655a39d69bcd05232
    conda create -n midasheng python=3.13.5 -y && cact midasheng
    pip install -r midashenglm-spatial/requirements.txt
    printf 'torch==2.8.0\ntorchaudio==2.8.0\n' > $W/constraints.txt
    pip install -c $W/constraints.txt pyyaml==6.0.3 scipy==1.16.3 && pip check
    pip freeze > $R/env/midasheng-pip-freeze.txt
    python $BU/src/fetch.py model --dest $W/model
    python $BU/src/check_pins.py --model-dir $W/model > $R/env/model-pins.txt 2>&1
    tail -1 $R/env/model-pins.txt | grep -q "pins OK"
    cdeact
    # --- stop E's Mac tests once more, in GN0's bae environment (msgpack, torch, scipy, PyYAML are there)
    cact bae
    ( cd $E/src && PYTHONDONTWRITEBYTECODE=1 python -m unittest test_stope ) > $R/env/unit-tests-stope.txt 2>&1
    cdeact
    # --- the upstream files the hooks wrap, at the pins (config-stope.yaml upstream.files_sha256)
    ( cd /workspace && sha256sum WNM-3D/scripts/inference/wnm_3d_server.py WNM-3D/scripts/inference/wnm_3d_server.sh \
        WNM-3D/gammanav/vln/model/wnm_3d/inference_policy.py WNM-3D/gammanav/vln/model/wnm_3d/model.py \
        WNM-3D/gammanav/vln/model/wnm_3d/action_head/wan_flow_matching_action_tf.py GN0/gn0/agents/remote.py \
        GN0/gn0/evaluation/remote.py GN0/gn0/remote/client.py GN0/scripts/evaluation/eval_remote.sh ) > $R/env/upstream.sha256
    python3 - $E/config-stope.yaml $R/env/upstream.sha256 <<'PY'
    import sys, re
    want = dict(re.findall(r"^\s{4}(\S+\.(?:py|sh)): ([0-9a-f]{64})", open(sys.argv[1]).read(), re.M))
    got = {p: h for h, p in (l.split() for l in open(sys.argv[2]) if l.strip())}
    bad = {p: (got.get(p), h) for p, h in want.items() if got.get(p) != h}
    assert len(want) == 9 and not bad, bad
    print("upstream files at the pins")
    PY
    ls ~/.cache/huggingface/token /dev/shm/hft 2>/dev/null && { echo "TOKEN FILE PRESENT"; exit 1; } || true
    touch $W/out/SETUP_DONE
    echo "setup done $(date -u +%FT%TZ)"
    EOF
    cd /workspace/stope && nohup bash setup.sh > setup.log 2>&1 < /dev/null &

Watch from the Mac: `tail -3 /workspace/stope/setup.log; ls /workspace/stope/out`. A failure (`out/SETUP_FAILED`): copy
off as in section 5 and tell the lead. A Hub `429` inside Step 1's download stage is retried there (12 attempts, 330 s
apart); one outside it ends setup with `SETUP_FAILED`: `rm` the marker at once, upload the token again (the trap deleted
it), rerun only the remaining lines. Any test failure stops setup.

## 4. The run (on the machine, in the background, with markers)

    cat > /workspace/stope/run.sh <<'EOF'
    #!/bin/bash
    set -eEuo pipefail
    W=/workspace/stope; R=$W/out/stope-v1; COMMIT=$1
    RE=$W/repo/hear-lab/experiments; E=$RE/2026-12-05-audio-into-wnm3d; S1=$RE/2026-11-21-rung1-wnm3d-baseline
    S2=$RE/2026-11-26-step2-audio-check
    RLR=$W/rlr-audio-propagation; HRTF=$W/hrtf/mit_kemar_normal_pinna.sofa; SND=$W/inputs/telephone.wav
    SCN=/workspace/GN0/data/scene_datasets/InteriorGS
    export REPO_COMMIT=$COMMIT
    trap 'echo "RUN FAILED at line $LINENO"; python3 $S2/src/make_manifest.py $R || true; touch $W/out/RUN_FAILED' ERR
    step() { echo "$(date -u +%FT%TZ) $*" | tee -a $R/steps.log; }
    source /workspace/miniforge3/etc/profile.d/conda.sh; cd $E/src
    cact() { set +u; conda activate "$1"; set -u; }; cdeact() { set +u; conda deactivate; set -u; }   # set -u breaks wnm_3d's activate.d (stope-v1)
    cact step2audio
    step "H host check: Step 2 episode 0710_841546_440 with the run's settings (stop D's command)"
    set +e; OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python stopd_audio.py hostcheck --run $R --poses-dir $W/inputs/poses --scenes-root $W/scenes-hc \
      --rlr-root $RLR --hrtf $HRTF --sound $SND --workers 1; rc=$?; set -e
    if [ $rc -eq 4 ]; then
      step "HOST MISMATCH: this host does not reproduce the reference render; not used (host_check.json)"
      touch $W/out/HOST_MISMATCH; python3 $S2/src/make_manifest.py $R || true; touch $W/out/RUN_FAILED; exit 1
    fi
    [ $rc -eq 0 ]
    step "S the first 10 candidates whose scene builds Step 2's mesh"
    python stope_audio_service.py check-scenes --ids $W/inputs/candidates.txt --scenes-root $SCN --rlr-root $RLR --out $R/scenes_checked.json
    cdeact; cact bae
    python stope_analyze.py pick --checked $R/scenes_checked.json --out $R/ids.txt
    python stope_analyze.py check-config --ids $R/ids.txt --candidates $W/inputs/dev_set_ids.txt
    cdeact
    AUD="--scenes-root $SCN --rlr-root $RLR --hrtf $HRTF --sound $SND --e1-model-dir $W/model --gain-file $W/inputs/gain.json"
    for V in R Z0 Z; do
      step "P pass $V (one server load)"
      if [ $V = R ]; then bash stope_run.sh --variant $V --run-root $R --ids $R/ids.txt --repo-commit $COMMIT
      else bash stope_run.sh --variant $V --run-root $R --ids $R/ids.txt --repo-commit $COMMIT $AUD; fi
    done
    cact bae
    python stope_analyze.py report --run $R | tee $R/report-1.log
    if grep -q "^\[proposed rule\] R2 needed" $R/report-1.log; then
      cdeact
      step "P pass R2 (Z0 differs from R: a second load of the released model)"
      bash stope_run.sh --variant R2 --run-root $R --ids $R/ids.txt --repo-commit $COMMIT
      cact bae
      python stope_analyze.py report --run $R | tee $R/report-2.log
    fi
    cdeact
    step "M environment"
    cp $E/config-stope.yaml $R/env/config-stope.yaml.txt
    step "done (the manifest is written next, after this last steps.log line)"
    python3 $S2/src/make_manifest.py $R
    touch $W/out/WORK_DONE
    EOF
    cd /workspace/stope && nohup bash run.sh <COMMIT> > run.log 2>&1 < /dev/null &

**Check the GPU a few minutes into pass Z0** (the rental rule): `nvidia-smi` must show the server's process busy and
`stope_client_queries.jsonl` growing; before leaving it unattended:
`ssh ... 'pgrep -f timer.sh && tail -2 /workspace/stope/out/stope-v1/steps.log; uptime'`. Read the first Z0 episode's
rows at once: `tail -1 runs/Z0/stope_client_queries.jsonl` and `tail -1 runs/Z0/stope_server_queries.jsonl` must hold the
same `tokens_sha256` / `sha_sent` and `"consumed": true`. A failure anywhere (a pose cross-check above 1 mm, a forward
without audio, a hash that differs, a service that exits) ends the client and the pass with a non-zero exit, and the
run with `RUN_FAILED`: copy off and tell the lead; do not rerun a pass on the same run root (the launcher refuses).

## 5. Copy off, check (from the Mac); the lead destroys

    ssh -p <port> root@<host> 'touch /workspace/stope/out/COPYING'
    rsync -av -e "ssh -p <port>" root@<host>:/workspace/stope/out/stope-v1/ <REPO>/$E/results/stope-v1/        # never --delete
    mkdir -p <REPO>/$E/results/stope-v1-logs
    rsync -av -e "ssh -p <port>" root@<host>:/workspace/stope/setup.log root@<host>:/workspace/stope/run.log root@<host>:/workspace/stope/timer.log <REPO>/$E/results/stope-v1-logs/ || true
    cd <REPO>/$E && /opt/homebrew/bin/python3.11 ../2026-11-26-step2-audio-check/src/make_manifest.py results/stope-v1 --check   # "manifest OK"
    ssh -p <port> root@<host> 'ls ~/.cache/huggingface/token /dev/shm/hft 2>&1'      # both absent
    ssh -p <port> root@<host> 'rm -f /workspace/stope/out/COPYING'     # the timer may stop the machine now; the lead destroys

Then on the Mac (free): the reading again, with R against Step 1's outcomes on the same ids (another host and GPU type):

    cd <REPO>/$E && /opt/homebrew/bin/python3.11 <SCRATCH>/stope-code/$E/src/stope_analyze.py report --run results/stope-v1 \
      --step1-outcomes <REPO>/$S1/results/main/runs/main/rung1_episodes.jsonl \
      --summary-out results/stope-v1-logs/summary-with-step1.json | tee results/stope-v1-logs/report-mac-step1.txt
    # --summary-out keeps the machine's summary.json (listed in the manifest) as it is; check again: "manifest OK"

**For the write-up** (the lead's `LOG.md` entry; PLAN amendment 2026-12-06, item 3, rules 2 and 3):
- For every comparison `report` writes (Z0_vs_R, Z_vs_R, R2_vs_R when R2 ran, and R_vs_step1 when
  `--step1-outcomes` is given): a header with the episodes compared, the missing episodes (`n_missing`), the
  episodes with a field absent in both runs (`n_missing_field`) and the differing counts; a count per field; and one
  line per episode, which of the six fields (success, SPL, oracle success, distance to goal, path length, stop reason)
  differ, with both values labelled by run (`[Z_vs_R] <id>: differs in success (success R=1.0 Z=0.0)`), or `same in all
  6 fields`. The sides: in `<X>_vs_R` the first run is R and the second X; in `R_vs_step1` the first is Step1 and
  the second R. `missing in R` means run R has no complete outcome for that episode (likewise for the other label).
  A field that is None or absent in both runs is printed as `missing_field <field> (absent in both ...)` and counted,
  never as "same"; it does not change the rule's counts. `summary.json` holds the same under
  `comparisons.<name>.labels`, `.episodes[].fields_differ`, `.fields_missing`, `.values` (keyed by label),
  `.n_per_field` and `.n_missing_field`.
- The size of the first query's action difference between Z and R is **not reported**, and no code was added for it:
  the server's one row per forward is built in `src/stope_server.py` lines 141 to 144 (session, query and frame
  index, sha256 sent and received, present, consumed, head time, variant, time) and written at line 145, while the
  returned actions (`out`, line 138) are only passed back (line 148), never logged. The client rows hold no actions
  either (`src/stope_client.py` lines 161 to 166 build them, line 175 writes them).
- Rule 3's count, read as: the first estimate of how often a numerically negligible change (the bf16 LoRA path at
  step 0, stop A's zero-init amendment) flips a closed-loop outcome. S3-13's paired comparisons for M1 and M2 rely on
  outcomes repeating, so this count feeds how M1 and M2 are read.
- If rule 2 fails with R2 equal to R, option (e) of the amendment (R and R2 with the render and encoder services
  running idle beside them) gets quoted before any conclusion about the audio path: until then the difference may come
  from the services sharing the GPU rather than from the audio path.

## 6. What gets committed

The run's allow list (`init-run`'s `.gitignore`): `manifest.sha256`, `summary.json`, `picked.json`, `host_check.json`,
`env/*.txt`, `env/*.sha256`, per pass `runs/*/run_meta.jsonl`, `runs/*/rung1_episodes.jsonl`,
`runs/*/stope_server_install.json` and `runs/*/launch_*/{gpu.csv, configs.sha256, src.sha256, hook_status.json}`.
Poses, windows, logs with scene content and GN0's per-episode files stay local (InteriorGS-derived). Scan as
`RUN-stopc.md` section 6.

## 7. Time (from measured numbers; the sums are `speculative`)

Measured, with the files: Step 1's main run on the 10 ids (H100 SXM, host 155837): 429.7 s of episode time in all,
106 queries, at most 821 frames (`$S1/results/main/runs/main/rung1_episodes.jsonl` and the launch's `client.log`); the
server's request time 3.42 s on average over the run's 13,368 requests (`server.log`), so about 67 s of the 429.7 s is
the client and simulator. Stop D's renders: 0.068 s per RLR simulate and 0.0157 s of synthesis per 0.1 s step, 0.52 s of
scene set-up per episode (`results/stopd-v1/paths/main/`); E1 0.058 s per window input on an A100 40 GB
(stop D's wall time over its 25,228 windows times 3 inputs, I/O included, `features/main/e1/features_meta.json`) and
0.21 s per file in the encoder check's timed batch of 100 files (`../2026-12-03-encoder-check/LOG.md` line 81). Server ready: 150 to 170 s (Step 1). Setup: stop
A's (wnm_3d, checkpoint, step2audio, midasheng, E1) took about 0.5 h; Step 1's checkpoint and scene downloads about
0.5 h.

Not measured, named: **the A100's forward time against the H100's** (taken as 1.5 to 3 times, an untested guess; the
evaluation quote in PLAN section 8 is H100-based and does not transfer); the forward time with LoRA unmerged and the
audio cross-attentions (Z), not timed in inference; episode lengths under Z0 and Z (equal to R's if the outcomes are);
E1's load time; the simulator's start-up in each pass's first episode (Step 1's first episode of a launch took
91.4 s against about 40 s typical; the 10 dev ids ran mid-launch there, so the estimate leaves out a minute or so per
pass, inside the stop's margin).

Per pass of the 10 episodes (`stope_analyze.py estimate`): R about 10 to 19 minutes; Z0 and Z each about 4 minutes more
(about 2,400 RLR simulates, the pre-rolls, 106 E1 calls). **From create: about 2.0 to 3.7 h** (boot, timer and upload
0.15 to 0.25 h; setup 0.8 to 1.2 h; host check and the scene check 0.05 to 0.1 h; three or four server loads 0.15 to
0.4 h; the passes 0.65 to 1.4 h, R2 in the high end; copy-off and the check 0.2 to 0.3 h). Proposed stop: **5.5 h after
create** (1.5 times the high end). The cost is the quote's hourly rate times these hours plus the download charge of
section 1; the lead quotes it from the offer at rental time.


## Known from stope-v1 (2026-12-06; LOG 2026-12-06 stope-v1; PLAN amendment "2026-12-06: stop E run departures")

Fixed in the text and code above after the run, one line each per departure:
- 1: `test_stope.py`'s two refusal tests asserted that the committed config was unconfirmed; they now use a temporary
  copy with `plan_confirmed: pending` (`pending_config()`), so setup's `unittest test_stope` passes on the confirmed config.
- 2: under `set -u`, `conda activate wnm_3d` stops in wnm_3d's `activate.d/~cuda-nvcc_activate.sh` (unset
  `NVCC_PREPEND_FLAGS`), and an unbound-variable exit skips the ERR trap (no marker). Sections 3 and 4 activate and
  deactivate through `cact` / `cdeact` (`set +u` around the call), as Step 1's `setup.sh` and `stope_run.sh` do.
- 3: `config-stope.yaml` `upstream.files_sha256` now holds the pinned files' hashes as checked out on the machine; six
  values had been taken from copies that had lost their final newline.
- 4: the host check runs with `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` at 1 (the render refuses
  otherwise, `stopc_paths.py` lines 48 and 242 to 244); on that command only, so the servers keep Step 1's environment.
- 5: `stope_run.sh` line 55 puts `--config` before `check-config` (a top-level option of `stope_analyze.py`); a test
  runs the line's own arguments.
- 6, 6b: `stope_run.sh`'s cleanup signals each started process's whole tree (collected before any signal; TERM, then
  KILL after 30 s); a TERM to the server's bash wrapper alone left torchrun and the server worker running, holding port
  8000 and the GPU, after R and after Z0.
- The Mac reading again (section 5) writes `--summary-out results/stope-v1-logs/summary-with-step1.json`; without it,
  it rewrote the run's `summary.json` and the manifest check failed.
