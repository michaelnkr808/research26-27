# eval-fs1: the closed-loop evaluation of train-fs1 (PLAN amendment 2026-12-12, F1, F3 to F5; amendments 2026-12-07 and 2026-12-08)

The closed-loop evaluation that PLAN amendment "2026-12-12" (F5) lets be asked for after targeted reading 5: train-fs1's
final weights (`results/train-fs1/runs/train/model.safetensors`, sha256 61378d677b2721abe67b9141a31cad33e9f43169f8776882cf2006d7405119da,
1,252,389,288 bytes; gitignored, main checkout only) run in GN-Bench on the 300 development episodes (S3-12) in three
conditions (S3-13, F3): **intact**, **ears exchanged** (`swapped`) and **audio off** (`off`), with the fixed sentence
`Go to the sound.` given to the model in every request (F1). **Not approved: nothing here is rented or run.** The rental
needs the owner's own words in the experiment window on the quote (section 9). This sheet only says how the
PLAN's rules are run; it changes none of them. M1 and M2 are read afterwards by the PLAN's rules (2026-12-07 Part B,
2026-12-08 grid, F4); that reading is not part of this build.

What runs, in order, on one machine: stop E's setup (`RUN-stope.md` section 3, unchanged but for names); the host check;
the scene check of the 300 development ids; **R-E (a)** (amendment 2026-12-07, confirmed): R and Z0 on the first 10
picked ids, read by stop E's rules 1 and 2, the run stopping unless both pass; then **T** (train-fs1) once per condition
on the 300 ids, each pass one server load with **check (v)** (F1) before its first episode; then one resume per
condition for ids without an outcome (rule (b), 2026-12-07); the reports.

**The instruction (F1).** The release's server builds its transform from the stage 3 release folder's `conf.yaml`, so
without a change train-fs1 would get GN-Bench's goal-naming instruction. Our server hook (`stope_server_hook` loads
`stope_server.install`) now also wraps the release's `WNM3DInferencePolicy.__init__`: after the policy is built, and
before the server answers any request, it sets `always_use_default_instruction` and `default_instruction` on the one
`WNM3DTransform` of the policy's `eval_transform`, from the `instruction` section of `config-eval-fs1.yaml` (the same two
values as `config-train-fs1.yaml`'s, checked), and writes `stope_server_instruction.json` (before and after). It also
wraps `WNM3DTransform._prepare_language`: every request's incoming instruction and the text passed on are logged
(`stope_server_instructions.jsonl`), and a request whose text passed on is not the sentence is refused (the request
fails, the client stops). The release's own server sets fields on these transforms the same way after the policy is
built (`scripts/inference/wnm_3d_common.py` `set_causal_eval_state_horizon` at 7fe2d5f). No WNM-3D file is edited. The
override applies to the variants in `instruction.variants` (T only), so R-E's Z0 still meets R's text and stop E's rule
2 keeps its meaning.

**Check (v)** (F1): `stope_probe.py`, called by `stope_run.sh` after the server is ready and before the client starts,
sends the running server one request through GN0's own `RemoteNavClient`: a black frame at the checkpoint's raw
resolution (from the server's metadata), the audio keys with zeros and `present` 0, session `stope-instruction-probe`,
and the instruction `instruction.probe_instruction` (`Go to the sofa.`, which names an object). It passes only if the
server answered with actions and its log holds exactly one row, from that session, with that instruction coming in and
`Go to the sound.` passed on (`instruction_probe.json`). Otherwise `stope_run.sh` dies before the client: no episode is
run. The probe's server row goes to `stope_server_probe.jsonl`, so stop E's per-query join is unchanged. Variants without
the override print "not applicable" and send nothing.

Code (this branch): `config-eval-fs1.yaml`; `src/stope_instruction.py` (settings, the two wraps, the probe verdict, the
config diff); `src/stope_probe.py` (check (v)); `src/stope_server.py` (the Runtime takes the instruction settings and
arms the two wraps); `src/stope_run.sh` (`--condition`, `--subset-of`, the probe before the client);
`src/stope_analyze.py` (`check-config` accepts `episodes.recheck_n` and `--subset-of`); `src/test_eval_fs1.py`;
`src/evalfs1_dryrun.py`. Stop E's and the training build's paths are unchanged: `config-stope.yaml` and
`config-eval.yaml` have no `instruction` section, so their servers arm nothing new and their probes send nothing.

Placeholders as `RUN-stope.md`: `<REPO>` the main checkout on the Mac, `<COMMIT>` the merged commit, `<SCRATCH>` the Mac
session's scratchpad, `<ID>` `<host>` `<port>`, `<STOP_AT>` = creation time + `rental.stop_after_create_h` as Unix
seconds. On the Mac: `E=hear-lab/experiments/2026-12-05-audio-into-wnm3d`, `S1=hear-lab/experiments/2026-11-21-rung1-wnm3d-baseline`,
`S2=hear-lab/experiments/2026-11-26-step2-audio-check`, `X=hear-lab/experiments/2026-12-03-encoder-check`,
`BU=hear-lab/experiments/2026-11-29-midasheng-spatial-bringup`. Run name `eval-fs1` (`rental.run_name`). Code blocks are
indented 4 spaces: drop the indent when copying (heredocs end at an `EOF` line that must start the line).

**Safety pattern (as RUN-stope.md and RUN-stopd.md, unchanged):** the stop timer is the first thing started on the
machine, before any upload or token; setup and run go in the background under `nohup` with markers; any failure writes
the manifest of what exists, then a marker the timer watches (it stops the machine `rental.end_grace_min` = 20 minutes
later; the hard stop stays `<STOP_AT>`); the stop call is retried until it succeeds; no key or token is printed or saved
(the instance's own key is read from the container's environment; the Hugging Face token lives in `/dev/shm/hft` only
during setup and is deleted, and setup checks it is gone; the services' local key lives in `/dev/shm` for one pass); the
manifest is written after the last `steps.log` line; the copy-off rsync never uses `--delete`; `--check` before destroy.
Markers: `SETUP_FAILED`, `RUN_FAILED` (with `HOST_MISMATCH`, `RECHECK_FAILED` or `CHECK_V_REFUSED` beside it when that is
the cause), `WORK_DONE`.

## 0. On the Mac, before renting (free)

**The one commit (`<COMMIT>`) sets exactly these values in `config-eval-fs1.yaml`:** `plan_confirmed` (the date of the
owner's yes) and `rental.machine`, `rental.disk_gb`, `rental.quote_usd`, `rental.stop_after_create_h` from the quote
(section 9). Until then every machine command refuses the config (`stope_analyze.load_config`: "values still pending").
`stope_instruction.py config-diff` allows exactly these on top of the build's own differences from `config-eval.yaml`.

    cd <REPO>
    git worktree add --detach <SCRATCH>/evalfs1-code <COMMIT>
    P=/opt/homebrew/bin/python3.11; C=<SCRATCH>/evalfs1-code/$E/src
    ( cd $C && PYTHONDONTWRITEBYTECODE=1 $P -m unittest test_stope test_train_closedloop test_eval_fs1 2>&1 | tail -3 )   # OK
    ( cd $C && $P stope_instruction.py config-diff --config ../config-eval-fs1.yaml --base ../config-eval.yaml )   # PASSED
    ( cd $C && $P stope_instruction.py training-instruction --config ../config-eval-fs1.yaml --train-config ../config-train-fs1.yaml )   # PASSED
    shasum -a 256 <REPO>/$E/results/train-fs1/runs/train/model.safetensors    # 61378d677b2721abe67b9141a31cad33e9f43169f8776882cf2006d7405119da
    shasum -a 256 <REPO>/$E/results/stopb-v1/dev_set_ids.txt                 # 1611d36c...57fb (episodes.candidates_sha256), 300 lines
    I=<REPO>/$E/results/evalfs1-inputs && mkdir -p $I/poses/poses
    cp <REPO>/$E/results/stopb-v1/dev_set_ids.txt $I/candidates.txt          # all 300 (episodes.candidates_first_n 300)
    cp <REPO>/$E/results/stopb-v1/dev_set_ids.txt $I/
    cp <REPO>/$E/results/stopd-inputs/poses/poses/0710_841546_440.json $I/poses/poses/   # the host check's pose file
    cp <REPO>/$E/results/stopd-v1/gain.json $I/                              # sha256 62d11597...e4e4 (audio.gain_file_sha256)
    shasum -a 256 <REPO>/$S1/results/episode_order.txt                      # 25366209...2728 (Step 1's setup.sh verify reads it)
    vastai show user                                                         # the HEAR Lab team account

**Dry run on the Mac** (`src/evalfs1_dryrun.py`; its transcript is committed on this branch as
`results/eval-fs1-dryrun/dryrun-mac.txt`; the script refuses to write if an episode id would appear in it):

    cd <REPO>/$E/src   # or the branch's worktree
    /opt/homebrew/bin/python3.11 evalfs1_dryrun.py --main <REPO> --out ../results/eval-fs1-dryrun/dryrun-mac.txt

It runs, with the Mac's paths: the weights' and the development set's sha256 against the config; `config-diff` and
`training-instruction`; `check-config` on the committed config (refuses: `plan_confirmed` is not a date), then on a temporary copy with the
pending values filled by dry-run placeholders (never committed): 300 ids with `--candidates` (ok), the first 10 (ok,
R-E), 2 ids with `--subset-of` (ok, a resume), 299 ids (refused); `pick` on a made-up scene check that marks every scene
as building (the machine's `check-scenes` decides; only the command and the count 300 are checked); `init-run` for the
four run roots; every `stope_run.sh` line of section 5 (R, Z0, T in each condition, a resume): each passes the argument
checks and stops at "run mode needs the rented Linux machine"; a bad condition and `--condition` with R are refused;
`bash -n`; `stope_probe.py` for Z0 (sends nothing) and `--help`; that the section 3 archive paths exist; the hook and
check (v) with a stub transform and a stub server (`test_eval_fs1.StubHook`, `test_eval_fs1.Probe`, verbose); the three
test modules. Not reachable on the Mac: the real server and policy, GN0, RLR, E1, the GPU.

What the stub tests cover (`src/test_eval_fs1.py`; the stub `WNM3DTransform` is a pydantic model with the release's
fields and `_prepare_language`'s switch, its language-key lookup and its array handling; the policy stub builds an
`eval_transform` with one other transform and one `WNM3DTransform`, then `eval()`): the fields are set from the config
(also with another sentence); in train and eval mode the text passed on is the sentence for an instruction naming an
object; a transform whose switch is off afterwards is refused; zero or two transforms are refused; a frozen transform is
refused; the policy wrap refuses when the transform module was not wrapped; the import-hook path through
`stope_server.install` with a stub package; Z0 arms nothing new; check (v) against a stub server that runs the request
through msgpack, `Runtime.on_request`, the transform and `Runtime.forward` with test_stopa's made-up model and the
features: it passes with the fields set, refuses (exit 5) without them, sends nothing for Z0, and the probe's server row
is kept out of `stope_server_queries.jsonl`.

## 1. Machine

As `RUN-stope.md` section 1 (one A100 80 GB, at least 32 effective cores, at least 64 GB RAM, 200 GB disk, reliability
at least 0.98 there; CUDA 12.9 or higher; image `nvidia/cuda:12.9.1-devel-ubuntu22.04`), with the host check's CPU risk
named there (stop D's reference passed on an AMD EPYC 7713 and stope-v1's on an AMD EPYC 7532; stop C's Intel host did
not reproduce it). T is stope-v1's Z with the trained values loaded and the feature projector (10,063,872 parameters
more, LOG 2026-12-07). The offer, price and hours are section 9 and section 10.

    vastai show user                                               # HEAR Lab; anything else or a 2FA prompt: stop
    vastai create instance <offer> --image nvidia/cuda:12.9.1-devel-ubuntu22.04 --disk 200 --ssh --direct
    CREATED=$(date +%s)
    mkdir -p <REPO>/$E/results/eval-fs1 && vastai show instance <ID> --raw > <REPO>/$E/results/eval-fs1/instance.json   # never uploaded, never committed
    vastai attach ssh <ID> "$(cat ~/.ssh/id_ed25519.pub)"
    vastai ssh-url <ID>

## 2. The stop timer first, then the upload

    ssh -p <port> root@<host> 'mkdir -p /workspace/evalfs1/repo /workspace/evalfs1/inputs /workspace/evalfs1/out'

**2a. The stop timer, the first thing on the machine:** `RUN-stopd.md` section 2a with `stopd` replaced by `evalfs1`
everywhere (the same lines: the instance id and key from `/proc/1/environ`, `vastai==1.11.0` in its own venv, the
`show instance` check to `/dev/null`, `timer.sh` watching `WORK_DONE`, `RUN_FAILED` and `SETUP_FAILED` with the grace
unless `COPYING`, never past `STOP_AT`, the stop call retried), then

    nohup /workspace/evalfs1/timer.sh <STOP_AT> 1200 > /workspace/evalfs1/timer.out 2>&1 &
    sleep 2; pgrep -f timer.sh && date -u -d @<STOP_AT> && echo "timer running"

1200 s is `rental.end_grace_min` (20). **If any line of 2a fails, the lead destroys the instance at once** from the Mac
(`echo y | vastai destroy instance <ID>`); nothing is uploaded to a machine without a working stop.

## 3. Upload (from the Mac), only after 2a printed "timer running"

**3a, before setup:** the code of one commit, the inputs, the token; then setup (section 4).

    cd <SCRATCH>/evalfs1-code && git archive --format=tar -o <SCRATCH>/evalfs1-code.tar <COMMIT> hear-lab/src $E $S1 $S2 $X $BU
    ssh -p <port> root@<host> 'tar -x -C /workspace/evalfs1/repo' < <SCRATCH>/evalfs1-code.tar
    rsync -av -e "ssh -p <port>" <REPO>/$E/results/evalfs1-inputs/ <REPO>/$S2/results/inputs/telephone.wav root@<host>:/workspace/evalfs1/inputs/
    ssh -p <port> root@<host> 'mkdir -p /workspace/evalfs1/repo/'$S1'/results'
    rsync -av -e "ssh -p <port>" <REPO>/$S1/results/episode_order.txt root@<host>:/workspace/evalfs1/repo/$S1/results/
    ssh -p <port> root@<host> 'umask 077 && cat > /dev/shm/hft' < ~/.cache/huggingface/token     # InteriorGS is gated; tmpfs only

**3b, the weights, while setup runs:** to the path `server.trained_weights.file` names (relative to the experiment
folder), then the marker the run waits for. Run both in one awaited command on the Mac, so `WEIGHTS_DONE` cannot be left
unwritten (targeted-v1's departure 2, LOG 2026-12-11):

    ssh -p <port> root@<host> 'mkdir -p /workspace/evalfs1/repo/'$E'/results/train-fs1/runs/train'
    rsync -av -e "ssh -p <port>" <REPO>/$E/results/train-fs1/runs/train/model.safetensors root@<host>:/workspace/evalfs1/repo/$E/results/train-fs1/runs/train/ && ssh -p <port> root@<host> touch /workspace/evalfs1/inputs/WEIGHTS_DONE

The run checks the file's sha256 against the config before the first T pass, and the server checks it again before it
loads it (`stope_server.load_trained`). No other weights go up: R and Z0 load the release's stage 3 checkpoint, which
Step 1's setup downloads.

## 4. Setup (on the machine, in the background, with a done-marker)

`RUN-stope.md` section 3's `setup.sh`, unchanged except: `W=/workspace/evalfs1; R=$W/out/eval-fs1`; `init-run` with
`--config $E/config-eval-fs1.yaml`; the upstream check's python reads `$E/config-eval-fs1.yaml` (its
`upstream.files_sha256` is config-eval.yaml's, equal to config-stope.yaml's); and these lines after the unit tests in the
bae environment (both commands read only yaml):

    ( cd $E/src && python stope_instruction.py config-diff --config $E/config-eval-fs1.yaml --base $E/config-eval.yaml ) > $R/env/config-diff.txt 2>&1
    ( cd $E/src && python stope_instruction.py training-instruction --config $E/config-eval-fs1.yaml --train-config $E/config-train-fs1.yaml ) > $R/env/training-instruction.txt 2>&1
    grep -q PASSED $R/env/config-diff.txt && grep -q PASSED $R/env/training-instruction.txt

Started as there: `cd /workspace/evalfs1 && nohup bash setup.sh > setup.log 2>&1 < /dev/null &`. A failure
(`out/SETUP_FAILED`): copy off as in section 7 and tell the lead. A Hub `429` outside Step 1's download stage: as
RUN-stope.md section 3.

## 5. The run (on the machine, in the background, with markers)

    cat > /workspace/evalfs1/run.sh <<'EOF'
    #!/bin/bash
    set -eEuo pipefail
    W=/workspace/evalfs1; R=$W/out/eval-fs1; COMMIT=$1
    RE=$W/repo/hear-lab/experiments; E=$RE/2026-12-05-audio-into-wnm3d; S2=$RE/2026-11-26-step2-audio-check
    CFG=$E/config-eval-fs1.yaml
    RLR=$W/rlr-audio-propagation; HRTF=$W/hrtf/mit_kemar_normal_pinna.sofa; SND=$W/inputs/telephone.wav
    SCN=/workspace/GN0/data/scene_datasets/InteriorGS
    export REPO_COMMIT=$COMMIT
    trap 'echo "RUN FAILED at line $LINENO"; python3 $S2/src/make_manifest.py $R || true; touch $W/out/RUN_FAILED' ERR
    step() { echo "$(date -u +%FT%TZ) $*" | tee -a $R/steps.log; }
    fail() { step "$2"; touch $W/out/$1; python3 $S2/src/make_manifest.py $R || true; touch $W/out/RUN_FAILED; exit 1; }
    source /workspace/miniforge3/etc/profile.d/conda.sh; cd $E/src
    cact() { set +u; conda activate "$1"; set -u; }; cdeact() { set +u; conda deactivate; set -u; }
    yv() { /workspace/miniforge3/envs/bae/bin/python -c 'import sys,yaml; d=yaml.safe_load(open(sys.argv[1]))
    for k in sys.argv[2:]: d=d[k]
    print(d)' $CFG "$@"; }
    cact step2audio
    step "H host check: Step 2 episode 0710_841546_440 with the run's settings (stop D's command)"
    set +e; OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python stopd_audio.py hostcheck --run $R --poses-dir $W/inputs/poses --scenes-root $W/scenes-hc \
      --rlr-root $RLR --hrtf $HRTF --sound $SND --workers 1; rc=$?; set -e
    [ $rc -eq 4 ] && fail HOST_MISMATCH "HOST MISMATCH: this host does not reproduce the reference render; not used (host_check.json)"
    [ $rc -eq 0 ]
    step "S the scene check of the 300 development ids; the run needs all 300 to build Step 2's mesh"
    python stope_audio_service.py --config $CFG check-scenes --ids $W/inputs/candidates.txt --scenes-root $SCN --rlr-root $RLR --out $R/scenes_checked.json
    cdeact; cact bae
    python stope_analyze.py --config $CFG pick --checked $R/scenes_checked.json --out $R/ids.txt
    python stope_analyze.py --config $CFG check-config --ids $R/ids.txt --candidates $W/inputs/dev_set_ids.txt
    NR=$(yv episodes recheck_n)
    for D in recheck intact swapped off; do python stope_analyze.py --config $CFG init-run $R/$D; done
    head -n $NR $R/ids.txt > $R/recheck/ids.txt
    for D in intact swapped off; do cp $R/ids.txt $R/$D/ids.txt; done
    cdeact
    AUD="--scenes-root $SCN --rlr-root $RLR --hrtf $HRTF --sound $SND --e1-model-dir $W/model --gain-file $W/inputs/gain.json"
    step "RECHECK. RULE (R-E (a), amendment 2026-12-07; stop E's rules 1 and 2, amendment 2026-12-06): R and Z0 on the first $NR picked ids, Z0 with both audio streams; the run goes on only if Z0 finished all with 0 audio problems and Z0 equals R on every episode and field ('pass'); R2 runs only to tell 'void' from 'fail'; else RECHECK_FAILED and no T pass"
    bash stope_run.sh --variant R --run-root $R/recheck --ids $R/recheck/ids.txt --repo-commit $COMMIT --config $CFG
    bash stope_run.sh --variant Z0 --run-root $R/recheck --ids $R/recheck/ids.txt --repo-commit $COMMIT --config $CFG $AUD
    cact bae
    python stope_analyze.py --config $CFG report --run $R/recheck | tee $R/recheck/report-1.log
    REP=$R/recheck/report-1.log
    if grep -q "^\[proposed rule\] R2 needed" $REP; then
      cdeact
      bash stope_run.sh --variant R2 --run-root $R/recheck --ids $R/recheck/ids.txt --repo-commit $COMMIT --config $CFG
      cact bae
      python stope_analyze.py --config $CFG report --run $R/recheck | tee $R/recheck/report-2.log
      REP=$R/recheck/report-2.log
    fi
    cdeact
    grep -q "^\[Z0\] finished $NR of $NR; queries [0-9]*, audio problems 0$" $REP || fail RECHECK_FAILED "RECHECK FAILED: Z0's plumbing (see $REP)"
    grep -q "^\[proposed rule\] pass:" $REP || fail RECHECK_FAILED "RECHECK FAILED: $(grep '^\[proposed rule\]' $REP)"
    step "RECHECK PASSED"
    WS=$(yv server trained_weights sha256); WF=$E/$(yv server trained_weights file)
    t0=$(date +%s); until [ -f $W/inputs/WEIGHTS_DONE ]; do [ $(( $(date +%s) - t0 )) -lt 3600 ] || fail RUN_FAILED "the weights did not arrive within 60 min"; sleep 30; done
    echo "$WS  $WF" | sha256sum -c --quiet
    step "weights $WF sha256 $WS"
    for C in intact swapped off; do
      step "P pass T $C (one server load). RULE (F1, check (v)): before its first episode the running server, sent a request whose instruction names an object, logs the text it passes on as the config's sentence; else CHECK_V_REFUSED, RUN_FAILED, no episode"
      set +e; bash stope_run.sh --variant T --condition $C --run-root $R/$C --ids $R/$C/ids.txt --repo-commit $COMMIT --config $CFG $AUD; rc=$?; set -e
      [ -f $R/$C/runs/T/instruction_probe.json ] || fail RUN_FAILED "pass T $C: stope_run.sh exited $rc before check (v) wrote instruction_probe.json; no episode was run"
      python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["passed"] else 1)' $R/$C/runs/T/instruction_probe.json \
        || fail CHECK_V_REFUSED "CHECK (v) REFUSED in $C: no episode was run (instruction_probe.json)"
      step "pass T $C ended with exit $rc"
      cact bae; python stope_analyze.py --config $CFG report --run $R/$C | tee $R/$C/report.log; cdeact
    done
    for C in intact swapped off; do
      python3 -c 'import json,sys; m=json.load(open(sys.argv[1]))["variants"]["T"]["finished"]["missing"]; open(sys.argv[2],"w").write("".join(i+"\n" for i in m)); print(len(m))' \
        $R/$C/summary.json $R/$C.missing.txt > $R/$C.missing.n
      if [ "$(cat $R/$C.missing.n)" -gt 0 ]; then
        cact bae; python stope_analyze.py --config $CFG init-run $R/$C-resume1; cdeact
        cp $R/$C.missing.txt $R/$C-resume1/ids.txt
        step "RESUME (rule (b), amendment 2026-12-07): T $C once more on its $(cat $R/$C.missing.n) ids without an outcome; an id still without one is left out of all conditions at the reading, counted and listed"
        set +e; bash stope_run.sh --variant T --condition $C --run-root $R/$C-resume1 --ids $R/$C-resume1/ids.txt --subset-of $R/ids.txt --repo-commit $COMMIT --config $CFG $AUD; rc=$?; set -e
        step "resume T $C ended with exit $rc"
        cact bae; python stope_analyze.py --config $CFG report --run $R/$C-resume1 | tee $R/$C-resume1/report.log; cdeact
      fi
    done
    step "M environment"
    cp $CFG $R/env/config-eval-fs1.yaml.txt
    step "done (the manifest is written next, after this last steps.log line)"
    python3 $S2/src/make_manifest.py $R
    touch $W/out/WORK_DONE
    EOF
    cd /workspace/evalfs1 && nohup bash run.sh <COMMIT> > run.log 2>&1 < /dev/null &

**Check the GPU a few minutes into the first T pass** (the rental rule): `nvidia-smi` must show the server busy and
`stope_client_queries.jsonl` growing. Read `intact/runs/T/instruction_probe.json` (`passed` true, the probe row's
`passed_on` the sentence), `intact/runs/T/stope_server_instruction.json` (after: the switch true and the sentence) and
the last row of `intact/runs/T/stope_server_instructions.jsonl` (`passed_on_is_sentence` true), and as RUN-stope.md
section 4 the first episode's client and server rows (same hashes, `consumed` true). Before leaving it unattended:
`ssh ... 'pgrep -f timer.sh && tail -2 /workspace/evalfs1/out/eval-fs1/steps.log; uptime'`.

A T pass whose client stops early (a crash) does not stop the run: the next condition starts, and the resume block
reruns that condition's ids without an outcome once (rule (b)). A check (v) refusal, a host mismatch, a failed recheck
or any other failing line stops the run with `RUN_FAILED`. The hard stop can cut the last pass; its finished episodes
stay in its folder.

## 6. What a pass leaves

Per run root (`recheck`, `intact`, `swapped`, `off`, and any `<condition>-resume1`): `ids.txt`, `summary.json` and the
report log, and per variant stop E's files (`gn0/`, `rung1_episodes.jsonl`, `run_meta.jsonl`, the `stope_*` jsonl
files, `launch_*/`). For T also `instruction_probe.json`, `stope_server_instruction.json`,
`stope_server_instructions.jsonl` (the incoming GN-Bench instructions: InteriorGS-derived, local only) and
`stope_server_probe.jsonl`. The condition of every query is in `stope_client_queries.jsonl` (`condition`).

## 7. Copy off, check (from the Mac, with an agent awake); the lead destroys

As RUN-stope.md section 5 with this run's names:

    ssh -p <port> root@<host> 'touch /workspace/evalfs1/out/COPYING'
    rsync -av -e "ssh -p <port>" root@<host>:/workspace/evalfs1/out/eval-fs1/ <REPO>/$E/results/eval-fs1/        # never --delete
    mkdir -p <REPO>/$E/results/eval-fs1-logs
    rsync -av -e "ssh -p <port>" root@<host>:/workspace/evalfs1/setup.log root@<host>:/workspace/evalfs1/run.log root@<host>:/workspace/evalfs1/timer.log <REPO>/$E/results/eval-fs1-logs/ || true
    cd <REPO>/$E && /opt/homebrew/bin/python3.11 ../2026-11-26-step2-audio-check/src/make_manifest.py results/eval-fs1 --check   # "manifest OK"
    ssh -p <port> root@<host> 'ls ~/.cache/huggingface/token /dev/shm/hft 2>&1'      # both absent
    ssh -p <port> root@<host> 'rm -f /workspace/evalfs1/out/COPYING'

If the machine stopped itself, `vastai start instance <ID>` first. Then the lead: `vastai show user`,
`echo y | vastai destroy instance <ID>`, `vastai show instances`, the ledger row and the LOG entry. The weights are not
copied back (the Mac holds them). To commit after a scan for ids: `results/.gitignore` needs `eval-fs1` lines first (the
run roots sit one folder deeper than its patterns): the manifest, each root's `summary.json` only after a scan (it holds
episode ids, as stope-v1's does), `instruction_probe.json` and `stope_server_instruction.json` (the probe sentence and the
two fields, no ids); never `stope_server_instructions.jsonl`, `ids.txt`, poses, windows or GN0's per-episode files.

## 8. Copy-off without an agent awake (the owner chose (a), 2026-12-14; the stop design unchanged)

Why: the run takes more than a day (section 10), so it will end while nobody is awake. Twice the copy-off waited for a
person: train-v1 (the machine stopped itself, restarted for the copy-off, LOG 2026-12-08) and train-fs1 (stopped itself
20:52Z; the restart was refused because another renter held the GPU; the queued start went through hours later, LOG
2026-12-14). The stop design already keeps the cost low in that case (the machine stops itself after the grace and bills
disk only, about 0.06 USD/h at 200 GB); the risk is that results sit on a machine that cannot be started.

Options (all ours; none tested here):

- **(a) A Mac job that pulls by itself.** A launchd job on the owner's Mac, loaded once by the owner, every 5 min from
  create + 20 h (below section 10's all-successes case, about 21.9 h), so at least three tries fall inside the 20 min grace: over ssh it looks for `WORK_DONE` or a failure marker; if one is there
  it runs section 7's commands unchanged (`COPYING` first, the two rsyncs, `--check`, the token check, `COPYING` removed)
  and writes `PULLED` with the check's output (section 8 "Decided" below says where); it never destroys (that stays with the lead after reading
  the check). Holding `COPYING` keeps the timer from stopping the machine mid-copy, never past the hard stop, as now.
  Nothing new on the machine, no credentials anywhere new. Cost: none. Fails when the Mac is asleep or offline (it was
  offline once, 2026-12-05); `pmset` can keep it awake on power. If it fails, the case is today's: the disk survives.
- **(b) Vast Cloud Sync to a storage account.** The owner connects a storage account (Google Drive, S3 or Backblaze) on
  the Vast account page once; `vastai cloud copy` then copies the out folder to it, and Vast's documents say this works
  **while the instance is stopped**, so no restart and no free GPU are needed. The credentials sit with Vast, not on the
  machine. It covers the case train-fs1 hit. Costs: the account's storage and the host's upload price (tens of MB here).
  Vast's documents advise it only on "Secure" datacenters, which the offers below may not be. A new account link is the
  owner's decision.
- **(c) A longer grace** (the machine idles until the hard stop): changes the stop design and bills the GPU, about 1.1 to
  1.3 USD per idle hour. Not recommended.
- **(d) A scheduled agent wake-up at the expected end.** Still needs the Mac and a live session; it is (a) with an agent in
  it, at a token cost.

**Recommendation: (a)**, written and dry-run on the Mac by its own small PR before the rental; and (b) only if the owner
wants the stopped-and-GPU-taken case covered too.

**Decided (the owner, experiment window, 2026-12-14: "yes to all" on building the Mac job first):** option (a), built
as `src/evalfs1_pull.sh`, `src/evalfs1_pull.plist.template`, `src/evalfs1_awake.plist.template`,
`src/evalfs1_pull_install.sh` and `src/evalfs1_pull_uninstall.sh` (tests: `src/test_evalfs1_pull.py`). (b) is not built.

Where it writes: `~/Library/Application Support/hearlab-evalfs1-pull/<ID>/` (`BASE`), not the main checkout: macOS
privacy protection can refuse a launchd job writes under `~/Desktop`, where the main checkout is. Results go to
`BASE/results/eval-fs1/`, its state and the machine's three logs to `BASE/results/eval-fs1-pull/`.

What it does, every 300 s under launchd (label `hearlab.evalfs1.pull`), from create on (so a setup or recheck failure
in the first hours is caught too): one ssh call that lists `/workspace/evalfs1/out`; only the exact names `WORK_DONE`,
`RUN_FAILED` and `SETUP_FAILED` count. Nothing found, or no answer, is logged to `pull.log` and the round ends. A
marker found: `touch COPYING`, the out folder rsync'd (never `--delete`) and the three logs, the manifest check
(`make_manifest.py results/eval-fs1 --check` in `BASE`), the token check, written to `COPIED`; then `COPYING`
removed and `PULLED` written, with the markers and their times (`SIG`). After `PULLED` each round still makes the one
ssh call: a different set of markers or times (the lead cleared `SETUP_FAILED` after a Hub 429 and reran setup, as
RUN-stope.md section 3 allows, and the run later wrote `WORK_DONE`) is pulled again into the same folder (never
`--delete`); the same set ends the round; an unreachable machine after `PULLED` (stopped or destroyed) is not logged.
If the removal fails, `PULLED` is not written and every later round only retries the
removal, so `COPYING` is never left held while the job believes it is done. A failed rsync removes `COPYING` at once
(the machine then stops by its timer as without the job) and the next round tries again. Every ssh and rsync call has
`ServerAliveInterval` 15 s x 4 and rsync `--timeout=120`, so a stalled link ends the round in about a minute or two
instead of holding `COPYING`. A lock folder with the round's pid and the Mac's boot time keeps two rounds apart; a lock
whose pid is gone or that dates from an earlier boot (the Mac restarted mid-round) is taken over. It never stops or destroys an instance and holds no Vast key.

**Install, from the Mac, right after 2a printed "timer running"** (the instance's ssh host and port, its id, and the
creation time as Unix seconds):

    bash <REPO-at-COMMIT>/$E/src/evalfs1_pull_install.sh <ID> <host> <port> <CREATED_UNIX> <REPO-at-COMMIT>/$S2/src/make_manifest.py

It refuses if `BASE` exists from an earlier install; copies the script and `make_manifest.py` into `BASE`; writes
`pull.env` with every value shell-quoted (`BASE` holds a space); renders both plists into `~/Library/LaunchAgents`;
loads the job with a one-time `FORCE_ONCE` so **its first round runs under launchd at once**; it waits up to 90 s for
that round's log line, which must read "not done"
(that proves launchd, the ssh agent and the host together; any other line unloads the job and exits 3: fix before
leaving it); then loads `hearlab.evalfs1.awake` (`caffeinate -s -t 180000`, 50 h, `KeepAlive` false) so the Mac
does not sleep on power. The ssh key is the Mac's passphrase-protected key held by the login session's ssh agent; a
launchd job in the user's session sees that agent (checked 2026-12-14: `ssh-add -l` from a launchd job listed the key).
**If the Mac restarts during the run**, the agent loses the key: run `ssh-add ~/.ssh/id_ed25519` (the owner types the
passphrase), or the log shows "auth failed"; no round runs until someone logs in and does that. A restart in the
seconds while `COPYING` is held leaves it held: the machine then bills the GPU until the hard stop or the next round
that can reach it (which removes it). The Mac must stay on power and online.

**After `PULLED`:** the lead reads it (manifest check and token check as section 7 expects), copies
`BASE/results/eval-fs1/` and the logs into the main checkout (`rsync -a`, never `--delete`, into
`<REPO>/$E/results/eval-fs1/` and `<REPO>/$E/results/eval-fs1-logs/`), runs section 7's `--check` there, then destroys
the instance as section 7 says and removes the job with `bash <REPO-at-COMMIT>/$E/src/evalfs1_pull_uninstall.sh`.
Without `PULLED` (Mac asleep, offline or the key gone), section 7 by hand stands, as before.

## 9. Quote (for the owner's yes in the experiment window; nothing rented)

Search 2026-12-14 01:52Z, account HEAR Lab, credit 148.55 USD, no instance exists; prices move. One A100 SXM4 80 GB, at
least 32 cores, reliability at least 0.99, 200 GB disk (price with the disk, `dph_total` at `--storage 200`):

| Offer | Where | Machine | Reliability | USD/h with disk | Download USD/TB |
|---|---|---|---|---|---|
| 53645776 | Poland | 152337 | 0.998 | 1.3230 | 13.65 |
| 32125912 | Czechia | 39959 | 0.9932 | 1.1333 | 26.67 |

Hours (section 10, `speculative`): about 31.7 h from create if every condition runs as Z, about 35.8 to 37.7 h if
audio off fails 9 times in 10, about 48.4 h if every episode fails. **Stop at 50 h** (`rental.stop_after_create_h: 50`),
sized to the last case (section 10); `end_grace_min` stays 20. Downloads about 100 GB (stope-v1's 99.9 GB with the same
setup).

- **Poland 53645776:** **about 49 to 51 USD** in the middle case (35.8 to 37.7 h x 1.323 plus about 1.4 USD of downloads),
  about 43.3 USD as Z, about 65.4 USD if every episode fails; **at most 50 x 1.323 = 66.2 plus 1.4, about 67.5 USD**, by the
  on-machine stop.
- **Czechia 32125912:** about 43 to 45 USD in the middle case (x 1.1333 plus about 2.7 USD); at most 50 x 1.1333 = 56.7
  plus 2.7, about 59.3 USD.

**Recommendation: Poland 53645776**, about 6 USD more in the middle case: the higher reliability matters on a run of
more than a day, and the Poland hosts of this provider ran stope-v1, train-v1 and targeted-v1 with this setup (a
different machine, 152337; its speed is not measured, and the host check and R-E (a) refuse a host that does not repeat
the released model). If the offer is gone at rental time, the owner's fallback rule applies (an A100 80 GB, at least 32
cores, reliability at least 0.99, at or under the quoted price). The `rental.*` values of `config-eval-fs1.yaml` stay
pending until the owner's yes; the commit then sets them (machine, `disk_gb` 200, `quote_usd`, `stop_after_create_h` 50).

## 10. Time (each figure names its measured run; every sum and scaling is `speculative`)

| Part | Figure | Source |
|---|---|---|
| Create to setup done | 66.9 min | stope-v1: created 20:26:05Z, run attempt 1 at 21:32:56Z (LOG 2026-12-06), with its departures 2 and 3 inside |
| Weights upload, 1,252,389,288 bytes | about 12 min, during setup | targeted-v1 departure 3: train-v1's weights took 12.0 min at about 1.75 MB/s (LOG 2026-12-11) |
| Host check | 6 s | stope-v1 `steps.log` 21:41:20Z to 21:41:26Z |
| Scene check and pick, 300 ids | about 1.5 min | stope-v1 took 6 s for 20 candidates (21:41:26Z to 21:41:32Z), scaled by 15 |
| Recheck R, 10 ids | 15.6 min (server ready after 191 s; 73.9 s per episode) | stope-v1 pass R, 21:41:32Z to 21:57:09Z; rule 5 (LOG 2026-12-06) |
| Recheck Z0, 10 ids | 18.4 min (audio services 25 s, server 190 s; 88.2 s per episode) | stope-v1 pass Z0, 22:03:22Z to 22:21:47Z |
| R2, only if Z0 differs | 15.6 min | as R |
| T, one condition, 300 ids | about 599.9 min, 10.0 h: 300 x 119.2 s, plus 201 s server, 25 s audio services, one probe request at 6.80 s | stope-v1 pass Z (stop A's whole change at step 0, the model and branch T loads, without the feature stream): 119.2 s mean per episode over 10, server ready after 201 s, request mean 6.80 s (LOG 2026-12-06) |
| Feature stream, not timed in the loop | 0 to 33.1 min more per condition: 12.5 queries per episode x 0.07 to 0.53 s x 300 | queries: Z's 125 on 10 episodes; per query 0.07 s derived from stop D (PLAN 2026-12-07 A4) or 0.53 s on the Mac (LOG 2026-12-07) |
| Resume passes | 0 if no episode crashes | none measured |
| Copy-off and check | a few minutes | stope-v1: 42.7 MB copied, WORK_DONE 23:04:43Z, destroyed by the lead at 23:06 (LOG 2026-12-06) |

**From create: about 31.7 h** (66.9 + 0.1 + 1.5 + 15.6 + 18.4 + 3 x 599.9 = 1,902.1 min), **about 33.4 h** with the
feature stream at the Mac's per-query time, about 33.6 h if R2 runs too. What the table cannot carry: T's episodes may run
longer or shorter than Z's (T was trained, Z was not), and stope-v1's 10 ids are the first 10 of the 300 candidates. PLAN 2026-12-12 F6 gave 29.8 h for the three conditions from the same 119.2 s.

**Failed episodes take longer** (review of PR #215). In stope-v1's pass Z the 6 successes averaged 79.9 s and the 4
failures 178.2 s (`results/stope-v1/runs/Z/rung1_episodes.jsonl`, first-in-launch included); in Step 1 (999 episodes,
first-in-launch dropped) 38.6 s and 80.7 s (`2026-11-21-rung1-wnm3d-baseline/results/main/runs/main/rung1_episodes.jsonl`).
train-fs1 with the fixed sentence may succeed less than Z, and with audio off far less (F4). Cases from Z's two means
(`speculative`; overheads 102.5 min before T plus 3 x 3.9 min of server loads and probes = 1.90 h):
- **all successes:** 900 x 79.9 s = 20.0 h, **about 21.9 h** from create;
- **as Z** (6 in 10 succeed in every condition): **about 31.7 h**, as above;
- **intact and ears exchanged as Z, audio off 1 in 10:** 2 x 9.93 h + 300 x 168.4 s = 33.9 h, **about 35.8 h**, 37.5 h with
  the feature stream at the Mac's time, 37.7 h if R2 runs;
- **every episode fails:** 900 x 178.2 s = 44.6 h, **about 48.4 h** with the feature stream and R2.

**The stop is sized to the last case: 50 h** (section 9). The stop is a cost cap, not a planned end: the machine stops
itself 20 min after `WORK_DONE`, so the hours above the run's own length are not billed. A stop that cut the last pass
(audio off) would leave ids without an outcome, which rule (b) drops from every condition, so M1 and M2 would be read on
fewer than the 300 their power was sized for, or a second rental would be needed.

## Disk and downloads

Disk 200 GB, as stope-v1 (Step 1's checkpoint and the 839 test_unseen scene folders, the wnm_3d, bae, step2audio and
midasheng environments, the E1 snapshot), plus the weights (1.25 GB). Run outputs: stope-v1's Z folder holds 864 KB for 10
episodes (du on the Mac), so about 26 MB per 300-episode condition (scaled). Downloads: as stope-v1's 99.9 GB (the same setup). Upload
from the Mac: the code, the inputs (under 1 MB) and the weights.

## Choices made here (the lead's to confirm before the quote)

1. **R-E (a) runs first, on the first 10 picked ids** (the PLAN's confirmed "R-E (c) then (a)"; not in the brief). Its
   rule: stop E's rules 1 and 2 as written; anything but "pass" (also "void", where R2 shows the host does not repeat
   the released model) stops the run before any T pass. About 34 min.
2. **The override applies to T only** (`instruction.variants: [T]`), so R-E's Z0 against R compares the same text.
3. **The probe:** the sentence `Go to the sofa.` (ours; any sentence naming an object would do), a black frame, zero
   audio with `present` 0. It is one extra forward per T pass before its first episode, the same in every condition.
   It cannot shift later random draws or leave state behind: the action head builds a fresh generator seeded with 1140
   on every sampling call, and the server resets the causal state and the cached language when the session changes and
   when a connection closes (review of PR #215, https://github.com/michaelnkr808/research26-27/pull/215#issuecomment-7685113883,
   checked against WNM-3D at 7fe2d5f).
4. **`config-eval-fs1.yaml` also differs from `config-eval.yaml` in the episodes block** (`n` 300,
   `candidates_first_n` 300, `recheck_n` 10), which the evaluation needs and which `config-eval.yaml` said would change.
   The stop A config stays `config-train.yaml` (now final, sha256 9173522d...7a02): `config-train-fs1.yaml` on main still
   has `machine.stop_hours: pending`, which the server would refuse, and the two differ only in the run name, the
   sentence and the stop hours; the sentence comes from the evaluation config, checked equal to `config-train-fs1.yaml`'s.
   The new config has no comments.
5. **A scene that does not build stops the run** (`pick` needs 300 of 300; stope-v1 found 20 of 20 building). Fewer
   than 300 would change S3-12's set, so that is the lead's call.
6. **A crashed T pass does not stop the others**; one resume per condition at the end (rule (b)); check (v), the
   recheck and the host check stop everything.
7. **Three run roots for T** (`intact`, `swapped`, `off`), because `stope_run.sh` refuses a variant folder that exists;
   `--condition` gives each pass its condition (default: the config's `variants.condition`).
