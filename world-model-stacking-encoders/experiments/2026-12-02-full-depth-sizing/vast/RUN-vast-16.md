# RUN-vast-16: the 16-layer sizing check on one rented Vast.ai A100 80 GB, the user's own account

Written 2026-12-08 by a worker of vis-experiment for the PLAN amendment of 2026-12-08 ("design of a 16-layer sizing
check"). Labels: verified (read or run, named), relayed (the experiment session's price quote, not in git),
speculative (arithmetic or a guess).

In plain words: a small Nautilus Job first builds the 16-episode data slice onto the runs volume and checks it; nothing
bills while it waits in the queue. Only then, on the user's go with the day's price, one A100 80 GB is rented on Vast.
The first minutes test its network; then a stop timer starts ON the machine (it ends the measurement at 2.5 h or $4 and
stops the machine at 3 h or $5, whatever the Mac does). The code goes up from git, the Wan files come from Hugging Face,
DINOv3 from the Mac, and the slice from Nautilus by a short Job that scp's it and exits. One script then runs the
training measurement (sweep, step time at every micro-batch that ran, 50 long steps, checkpoint) and the inference
measurement, in that order. The results come back to the Mac with checksums, and the machine is destroyed, not stopped.

## Gates (who says yes to what)
- **The slice Job (section 2)** is a new Nautilus Job: its own go, typed by the user in the experiment window. No GPU.
- **The rental (sections 3 to 12)**: the user's go typed in the experiment window, after the session states the
  provider (Vast.ai, the user's own account), the card (A100 80 GB), the offer, the day's billed rate at 300 GB disk,
  the worst case from `fd16_quote.py` and the caps (soft 2.5 h or $4, hard 3 h or $5). The go line names the push
  workload and its one-off Secret (section 8) as part of it, as RUN-vast.md's go line covered its copy-up Job
  (the lead has put to the user, 2026-12-08, whether one typed go naming both is enough or each needs its own typed
  line; until the answer, both are asked for in the same message before the rental is created, and the push Job is
  not created without a go that names it). The statement to the user also says, in one plain line: the machine can
  stop itself with the instance's own key that Vast places in the container of the user's own rental, and the Mac
  then destroys it (the lead's condition, 2026-12-08). The 96 GiB host-memory floor narrows the offers the 2026-12-08
  quote listed, so the day's price statement says which offers still qualify. A relayed OK from another agent does
  not count.
- **Order of configurations: dinov3 first, then none** (the lead, 2026-12-08): if training is cut by its time limit,
  the configuration measured is the binding one (dinov3 peaks 0.6 GB higher at 8 and at 30 layers, and decision item
  3's option (a) is set by it). The inference step uses the same order. A cut run ends MEASURE_FAILED with train exit
  124 while inference completes; decision item 7 then applies.
- No retries without asking: a step that fails is reported with what a rerun adds to the time and the total.

## Names used below
- `V` = `HOME=~/.vastai-vislab vastai`: the user's own Vast key (RUN-vast.md, "Paths"). Never the CLI's default home
  (the HEAR Lab key) and never any other key. The account has two-factor login: the user runs
  `V tfa login --method-type totp -c <code>` once if `V show user` answers 401 (the quote of 2026-12-08 got 401).
- `SSHK` = `~/.ssh/vis-fd16-vast` (a keypair made for this check only). `HOST`, `PORT` from `V ssh-url <id>`.
- `S` = `S() { ssh -i ~/.ssh/vis-fd16-vast -p PORT -o UserKnownHostsFile=~/.ssh/vis-fd16-vast.known_hosts -o StrictHostKeyChecking=yes root@HOST "$@"; }`
- `C` = `<COMMIT>`: the merged commit that holds this run sheet and the code (placeholder until the PR is merged).
  Every file that goes to the machine comes from `git show $C:...`, and its sha256 is computed from that output, not
  typed from memory.
- `X` = `world-model-stacking-encoders`; `E` = `$X/experiments/2026-12-02-full-depth-sizing`;
  `SCR` = a scratchpad folder on the Mac; `RUN_ID` = `fd16-run1` (a rerun takes `fd16-run2`); `P` = `/opt/homebrew/bin/python3.11`.
- Results land in the MAIN checkout's `$E/results/$RUN_ID/` (as fd-run1's), never in a git worktree
  (`git worktree remove` deletes untracked files).
- On the machine: `/root/fd16/{src,vast,logs,out,state,ckpt}`, Wan in `/root/wan/Wan2.2-TI2V-5B`, the slice in
  `/root/data/sizing-slice`, DINOv3 in `/root/hf` (HF_HOME, offline).

## 0. Before anything (Mac, no cost)
```
git fetch origin && git log -1 --format=%H origin/main          # C = this hash once the PR is merged
( cd $X/src && $T test_full_depth_infer.py && $T test_pretrained_sizing.py && $T test_make_sizing_slice.py )   # all pass
( cd $E/vast && $T test_fd16_vast.py )                           # "all ok"
( cd $X/src && $T $E/vast/fd16_dryrun_mac.py $SCR/fd16-dry )     # "DRY RUN OK" (section 13 row 12)
```
`T` = a Python with Fast-WAM 7faa711 importable (2026-12-08: the session's scratchpad `venv-train`, torch 2.7.1,
numpy 2.2.6; `/opt/homebrew/bin/python3.11` lacks Fast-WAM and einops).
The dry-run table (section 13) must show every Mac-runnable line as run, on the merged commit.

## 1. Price and host rule (read-only; the day of the go)
```
V --version                                     # the machine's vastai pin (section 6) is the Mac's version
V show user --raw | $P -c 'import json,sys; u=json.load(sys.stdin); print(u["username"], u["credit"])'   # must NOT be HEAR Lab; credit in the LOG
V search offers 'gpu_name in [A100_PCIE,A100_SXM4] gpu_ram>=79 num_gpus=1 reliability>=0.99 cpu_cores_effective>=8 cpu_ram>=96 disk_space>=300 rentable=true verified=true' --storage 300 -o dph_total --raw > $SCR/offers.json
$P -c 'import json,sys; [print(o.get("id"), o.get("gpu_name"), o.get("gpu_ram"), o.get("geolocation"), o.get("dph_total"), o.get("inet_down_cost"), o.get("inet_up_cost"), o.get("reliability2", o.get("reliability")), o.get("cpu_cores_effective"), o.get("cpu_ram"), o.get("inet_down"), o.get("storage_cost")) for o in json.load(open(sys.argv[1]))]' $SCR/offers.json
```
The query's field names and units (gpu_ram in GB, the bandwidth prices per GB or per TB) are recalled, not checked
here: read `V search offers --help` on the day and fix the query before quoting. The quote of 2026-12-08 (relayed)
found six A100 80 GB offers (81,920 MiB) at $1.117 to $1.781/h with 300 GB in the rate.
**Host memory floor: 96 GiB** (in the query, in the printout's cpu_ram, and again on the machine in fd16_preflight.py,
which refuses less than 96 GiB of min(MemTotal, the container's cgroup limit)). Source, verified 2026-12-08: no run of
this harness measured host memory (no RSS figure in this folder's LOG, the 8-layer LOG, or either results folder). What
is known is what the runs completed in, neither killed: the 8-layer check in 48 GiB (pretrained-start-sizing
modal_app.py, memory=49152) and fd-run1, 30 layers, in 96 GiB (../modal_app.py GPU_MEMORY_MIB = 98304, "so the ~72 GB
saved state stays in page cache"). This run also torch.saves the checkpoint (model plus both AdamW moments), which
neither did, so the floor is fd-run1's 96 GiB, the largest known to have worked; that it is enough at 16 layers is
speculative. The query's cpu_ram unit is recalled as GB (the raw field as MB: 96 GiB = 98,304 MB): checklist item 3.
**Host rule (PLAN):** the cheapest offer whose worst case is at most $5 and whose host memory is at least 96 GiB:
```
$P $E/vast/fd16_quote.py --dph <dph_total at 300 GB> --down-per-tb <host $/TB down> --up-per-tb <host $/TB up>
```
It prints the worst case at 3 h (compute + 45 GB in + 1 GB out), the cost at the soft stop, and ALLOWED or NOT
ALLOWED. A searched dph is at the default disk unless `--storage 300` is given: the quote is the billed rate at 300 GB
plus the downloads at the host's per-TB price (a run sheet lesson from the lead's brief).
Prefer, among ALLOWED offers: direct ports, a high inet_down. Record id, GPU, host, region, driver, CPU, RAM,
dph_total, both bandwidth prices and storage_cost. **Disk after a stop:** a stopped instance still bills its 300 GB
disk until it is destroyed. The quote of 2026-12-08 gives only rates with the 300 GB already in them, no separate
storage rate (verified: read), so the stopped rate is computed on the day from the chosen offer:
`storage_cost x 300 / 730` $/h (storage_cost in $/GB per month: field name and unit recalled, checklist item 3).
State to the user: provider, card, offer, rate, worst case, caps, the stopped-disk $/h, and what the on-machine stop
does not enforce (section 12, "What the on-machine stop enforces"); wait for the go.

## 1b. Day-of checklist: CLI behaviour this sheet relies on but recalled, not checked here (read before the go)
Each line: read the help or one read-only answer on the day, and fix the sheet first if it differs.
1. `V stop instance <id>` and `V show instance <id> --raw` accept `--api-key`, and the instance's own
   CONTAINER_API_KEY can read its instance (`fd16_timer.sh --check-key` on the machine proves the read; the stop
   permission is first used at the hard stop). `V --help`, `V stop instance --help`.
2. `show instance --raw` fields: `actual_status` ("running"; "exited" or "stopped" once stopped), `cur_state`,
   `intended_status`, `start_date` (epoch seconds), `dph_total`. fd16_state.py confirms a stop only from
   actual_status exited/stopped or cur_state stopped; read them in the --check-key printout (section 6).
3. `search offers`: `cpu_ram` in GB in queries (MB in the raw JSON), `storage_cost` in $/GB per month,
   `--storage 300` puts the disk in dph_total. `V search offers --help`.
4. `V stop instance` exit code: as recalled, a refusal from the API can still exit 0; this is why the timer reads the
   state back and does not trust the exit code.
5. `kubectl wait --for=jsonpath={.status.ready}=1 job/<name>` works on this cluster's kubectl (fd16_jobwait.sh's
   pending check): `kubectl wait --help` lists `--for=jsonpath`. Without it, use `--for=condition=...` only and treat
   a Job still not Complete or Failed at the pending limit as stuck after one `kubectl get pods` look.
6. `V tfa login`, `V attach ssh`, `V ssh-url`, `--onstart-cmd`, `--direct`: `V create instance --help`.

## 2. The data slice on Nautilus (its own go; before any rental; no rental exists while it queues)
From the main checkout at C:
```
kubectl get pods,jobs,configmaps -n aria-world                                       # read-only
git show $C:$X/src/make_sizing_slice.py > $SCR/cm/make_sizing_slice.py     # the merged commit's file, not the working copy (mkdir -p $SCR/cm first)
git show $C:$X/src/make_sizing_slice.py | shasum -a 256; shasum -a 256 $SCR/cm/make_sizing_slice.py   # equal; in the LOG
kubectl create configmap stacking-encoders-fd16-slice-src -n aria-world --from-file=make_sizing_slice.py=$SCR/cm/make_sizing_slice.py
kubectl apply --dry-run=server -f $E/job-fd16-slice.yaml && kubectl apply -f $E/job-fd16-slice.yaml
kubectl get pods -n aria-world -l kind=fd16-slice -o wide                            # read-only; one look when it starts
bash $E/vast/fd16_jobwait.sh stacking-encoders-fd16-slice 21600 10800; echo "wait exit $?"   # the one blocking wait: 6 h, pending limit 3 h
kubectl logs job/stacking-encoders-fd16-slice -n aria-world > $E/results/fd16-slice.log
```
The wait returns on Complete (exit 0), Failed (1: the script's own error or the Job's 3600 s deadline; a bare
`kubectl wait --for=condition=complete` would sit the full 6 h), the pod not ready within 3 h (2) or 6 h with neither
(3). Every exit but 0 is the failure path below. No rental exists yet, so this costs only time.
Pass: `=== FD16 SLICE ON VOLUME VERIFIED`, `local MANIFEST: all N OK` with N = 69 as on 2026-12-03 (another N: stop
and ask), `models/Wan2.2_VAE.safetensors: OK`, and the two `FULL POOL` lines (the full data's episodes and frames per
suite, for measurement 6). Ledger row in `$X/compute/nautilus-job-times.csv` (created, started, ended read from
`kubectl get job,pod -o yaml`, never estimated). Then at once: `kubectl delete job stacking-encoders-fd16-slice -n aria-world`
and `kubectl delete configmap stacking-encoders-fd16-slice-src -n aria-world`. If it fails: save the log, delete the Job
and ConfigMap (exit 2 or 3: after one `kubectl describe pod -l job-name=stacking-encoders-fd16-slice -n aria-world`
saved to the results folder, for the reason), and if `/mnt/runs/sizing/fd16-slice.incoming` was left, say so (it
stays until the user decides). Then stop and ask; nothing is rented.
The slice stays on the runs volume for the rental; deleting it afterwards is the user's call, named in the report.
If the kubectl login has expired (kubectl hangs), the user logs in again first; nothing else changes.

## 3. One-purpose key (Mac)
```
ssh-keygen -t ed25519 -N '' -C fd16-sizing-vast -f ~/.ssh/vis-fd16-vast
```

## 4. Rent (on the go), attach the key, wait for running
```
V create instance <offer> --image pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime --disk 300 --ssh --direct --label fd16-sizing --onstart-cmd 'export -p > /root/image-env.sh'
date +%s                                     # = CREATED (Mac clock), read right after the create returns; in the LOG
V attach ssh <id> "$(cat ~/.ssh/vis-fd16-vast.pub)"
V show instance <id> --raw                  # actual_status running; dph_total as quoted
V ssh-url <id>                              # ssh://root@HOST:PORT; HOST equals public_ipaddr (direct)
ssh -i ~/.ssh/vis-fd16-vast -p PORT -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=~/.ssh/vis-fd16-vast.known_hosts root@HOST true
```
(`--onstart-cmd` saves the image's environment, so PATH to /opt/conda is there in SSH sessions; RUN-vast.md step 4.)
Credit read just before and after the create, in the LOG. From here on the instance bills: every failure below ends
in section 12's destroy unless it says otherwise.

## 5. Link test FIRST (the first minutes; RUN-vast.md step 4b)
```
S 'curl -sL -o /dev/null -w "%{speed_download} B/s\n" --max-time 30 https://download.pytorch.org/whl/cu128/torch-2.7.1%2Bcu128-cp311-cp311-manylinux_2_28_x86_64.whl'
S 'curl -sL -o /dev/null -w "%{speed_download} B/s\n" --max-time 30 https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/resolve/921dbaf3f1674a56f47e83fb80a34bac8a8f203e/diffusion_pytorch_model-00003-of-00003.safetensors'
```
Either under about 20 MB/s (20000000 B/s, RUN-vast.md 4b's line): destroy at once (section 12) and tell the lead.
At 20 MB/s the 20 GB of Wan files take about 17 minutes (arithmetic).

## 6. The stop timer, before any data goes up (the on-machine stop)
Files from git at C, hashes from git (Mac):
```
mkdir -p $SCR/fd16/src $SCR/fd16/vast
for f in pretrained_sizing.py proxy_wam.py diagnostics.py t5_cache.py rollout.py lp_eval.py extract_features.py extract_fastwam.py fastwam_data.py full_depth_infer.py setup_env.sh; do git show $C:$X/src/$f > $SCR/fd16/src/$f; done
for f in fd16_lib.sh fd16_timer.sh fd16_state.py fd16_setup.sh fd16_measure.sh fd16_preflight.py stage_wan.py; do git show $C:$E/vast/$f > $SCR/fd16/vast/$f; done
( cd $SCR/fd16/src && shasum -a 256 * > ../src.sha256 ); ( cd $SCR/fd16/vast && shasum -a 256 * > ../vast.sha256 )
tar -C $SCR/fd16 -cf - src vast src.sha256 vast.sha256 | S 'mkdir -p /root/fd16/logs && tar -C /root/fd16 -xf - && cd /root/fd16 && (cd src && sha256sum -c ../src.sha256) && (cd vast && sha256sum -c ../vast.sha256)'
```
(The src list is modal_app.py's SRC_FILES plus setup_env.sh: what fd-run1's container held.) Then the timer:
```
S '/opt/conda/bin/python -m venv /root/fd16/vastcli && /root/fd16/vastcli/bin/pip install -q vastai==<the Mac version from section 1>'
S 'bash /root/fd16/vast/fd16_timer.sh --check-key'   # "key works for instance <id>"; prints actual_status etc. (checklist 2); no key printed
SD=$(V show instance <id> --raw | $P -c 'import json,sys; print(int(float(json.load(sys.stdin)["start_date"])))')
NOW=$(date +%s); B=$(( SD < CREATED ? SD : CREATED )); E0=$(( NOW - B ))      # elapsed0: from the EARLIER of the two starts
S "nohup bash /root/fd16/vast/fd16_timer.sh $E0 $NOW <dph_total> <down $/TB> <up $/TB> > /root/fd16/logs/timer.out 2>&1 < /dev/null &"; echo "arming took $(( $(date +%s) - NOW )) s"
S 'sleep 3; grep -E "armed|REFUSED" /root/fd16/timer.log /root/fd16/logs/timer.out; cat /root/fd16/timer.status /root/fd16/soft_at'
```
**One clock.** The timer takes its own start stamp T0 from the machine's clock and counts elapsed = E0 + (machine now
- T0) + 120 s of safety; it never compares the machine's clock with the Mac's again. E0 is measured once on the Mac,
from the earlier of Vast's own start_date and CREATED (a start_date that is later than CREATED, or missing, cannot
make the stop late). It refuses to arm (exit 2, "differ by") if T0 and the Mac's NOW differ by more than 60 s: a
machine clock that far off, or an arming call that slow, is not trusted; then destroy (section 12) and ask.
**Worst-case error** (speculative, by the arithmetic of the script): the stops fire up to 120 s early; they fire late
only by the arming call's time beyond 120 s ("arming took N s"; over 100 s: kill the timer, `S 'pkill -f fd16_timer.sh'`,
and arm again with fresh SD, NOW, E0), by billing that began before both start_date and CREATED (not expected; not
checkable), or by the machine clock's drift over 3 h (under a second on an NTP-disciplined clock; a clock step during
the run is not detected). After the hard stop's trigger the stop is retried every 60 s until confirmed.
Pass: the `armed` line with the values as stated to the user (difference within 60 s), a status line, and soft_at. The hard stop calls Vast's API
with the instance's own key (CONTAINER_ID and CONTAINER_API_KEY, which Vast puts in the container; the pattern of
hear-lab's RUN-stopd.md 2a; implementation reading for the lead: it is a key Vast issues for this instance of the
user's own account, not another account's key). Key missing, pip failing, or no `armed` line: destroy at once
(section 12), nothing more goes up. If the --check-key printout shows no actual_status (null), the timer's read-back
can never confirm a stop: say so in the LOG; the timer still calls stop every 60 s from the hard stop on, and step 12b
is then the only confirmation. Dollars in the timer = elapsed hours (above) x rate + bytes in and out of the machine x
the per-TB prices, counted from the timer's start (before any download).

## 7. Environment and Wan files (on the machine, by script)
```
S 'nohup bash /root/fd16/vast/fd16_setup.sh > /root/fd16/logs/setup.out 2>&1 < /dev/null &'
```
It checks the image (Python, torch 2.7.1, CUDA 12.8, GPU visible), the src and helper files against the lists from
git, installs the pinned packages with src/setup_env.sh (pip only: no conda install, so the "pin python and openssl in
conda installs" lesson has nothing to pin; `set +u` around sourcing the image's environment), downloads the 5 Wan files
from Hugging Face at revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e and checks each size and sha256 against WAN_PINS
(`stage_wan.py`, equal to modal_app.py's: test_fd16_vast.py check 1), and ends with SETUP_DONE or SETUP_FAILED. Threads
are capped (OMP, MKL, OpenBLAS and the rest) at 8, as fd-run1's 8 cores. Look once, when it should be done:
`S 'tail -5 /root/fd16/logs/setup.log; ls /root/fd16/SETUP_*; tail -8 /root/fd16/logs/stage-wan.log'`.
Copy the Wan MB/s lines into the LOG.

## 7b. DINOv3 from the Mac (meanwhile)
```
R=ea8dc2863c51be0a264bab82070e3e8836b02d51; D=/root/hf/hub/models--facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/$R
shasum -a 256 ~/stacking-data/dinov3-snapshot/$R/model.safetensors        # dcb2e451...8179 (DINOV3_WEIGHTS_PIN)
tar -C ~/stacking-data/dinov3-snapshot/$R -cf - . | S "mkdir -p $D && tar -C $D -xf - && ls -la $D && sha256sum $D/model.safetensors"
```
The machine's sha256 must equal the pin; fd16_preflight.py checks it again and loads DINOv3 offline.

## 8. Push the slice from Nautilus (covered by the rental's go)
**Recommended form: (a) the Job, `job-fd16-push.yaml`.** Why: _standards/08 asks for a Job for anything that runs a
command and exits; a Job is the record of what ran; it ends by itself (`backoffLimit: 0`, a deadline); and nothing in it
waits, so the "no sleep in a Job" rule is kept without needing a bare pod. (b) The bare Pod (`pod-fd16-push.yaml`, the
same command, a test checks it) is the allowed fallback, for example if Job admission fails on the day; it must be
deleted by hand. Both take the address at creation (rendered by sed), so nothing waits for it.
```
kubectl create secret generic stacking-encoders-fd16-vast-ssh -n aria-world --from-file=id_ed25519=$HOME/.ssh/vis-fd16-vast --from-file=known_hosts=$HOME/.ssh/vis-fd16-vast.known_hosts
sed -e 's/name: VAST_HOST, value: "FILL_AT_SUBMIT"/name: VAST_HOST, value: "HOST"/' -e 's/name: VAST_PORT, value: "FILL_AT_SUBMIT"/name: VAST_PORT, value: "PORT"/' $E/job-fd16-push.yaml > $SCR/job-fd16-push.rendered.yaml
grep -c 'value: "FILL_AT_SUBMIT"' $SCR/job-fd16-push.rendered.yaml              # 0
kubectl apply --dry-run=server -f $SCR/job-fd16-push.rendered.yaml && kubectl apply -f $SCR/job-fd16-push.rendered.yaml
bash $E/vast/fd16_jobwait.sh stacking-encoders-fd16-push 1800 600; echo "wait exit $?"   # 30 min, pending limit 10 min
kubectl delete secret stacking-encoders-fd16-vast-ssh -n aria-world                 # at once, whatever the exit
kubectl logs job/stacking-encoders-fd16-push -n aria-world > $E/results/fd16-push.log
/usr/bin/grep -c "PRIVATE KEY" $E/results/fd16-push.log                          # 0
kubectl delete job stacking-encoders-fd16-push -n aria-world
```
Pass: wait exit 0 and `=== FD16 PUSH PASSED`. Ledger row. The wait returns within seconds on Failed (exit 10 or 13 in
the pod, scp or the remote check failing, the deadline), so the Secret holding the private key leaves the namespace
at once instead of after 30 minutes. **Any exit but 0** (1 failed, 2 no ready pod in 10 min, 3 not done in 30 min):
(1) delete the Secret (the line right after the wait, already run); (2) save the log and, for 2 or 3, one
`kubectl describe pod -l job-name=stacking-encoders-fd16-push -n aria-world`; (3) delete the Job (bare Pod form:
the Pod); (4) the soft-stop path: copy off what exists (section 11), destroy (section 12), and ask. The machine bills
while the pod waits for a node (CPU pods usually schedule quickly; not measured here, speculative): the 10-minute
pending limit bounds that.

## 9-10. Measure (on the machine, by script, after SETUP_DONE, DINOv3 and the push)
```
S "printf 'RUN_ID=%s\nCOMMIT=%s\n' fd16-run1 $C > /root/fd16/env.sh"
S 'nohup bash /root/fd16/vast/fd16_measure.sh > /root/fd16/logs/measure.out 2>&1 < /dev/null &'
```
In order: nvidia-smi; every slice MANIFEST line; the Wan files against the pins; `fd16_preflight.py` (VAE and DINOv3
pins, DINOv3 offline at its revision, the slice per config, the instruction, at least 120 GiB free, at least 96 GiB
of host memory); then
- training, `pretrained_sizing.py launch --configs dinov3,none --keep 0-15 --keep-tag "first 16 (mentor 2026-12-07)" --ms 1,2,4,8,16 --sweep-stop-above-line --optstep-every-ok --optstep-min-m 2 --long-steps 50 --long-budget-s 600 --ckpt-dir /root/fd16/ckpt --report-extras --seed 0`
  (measurements 1, 2, 3, 5 and 6: 1, 2, 4 and 8 always run (unless one ends in oom or error), and m = 16 runs only
  if m = 8 is under the 0.9 line: a micro-batch below 8 over the line never stops the sweep (test check 10c); the
  global batch of 128 is timed at every ok m of 8, 4 and 2; up to 50 timed steps at the largest m that fits, the peak
  read after each; the checkpoint state and model.pt written as pretrained_train.py writes them, timed, then deleted);
- **time rule for training:** the long run stops after the timed step that would carry it past 600 s per config
  (warm-up step included), reports the steps it ran (`long_run.long_steps_run`, `stopped_by_budget`), and still
  writes the checkpoint; at least 1 timed step runs. And the whole training step runs under `timeout`, ending 900 s
  (INFER_RESERVE_S) before the soft stop by time (`/root/fd16/soft_at`, from the timer); on that TERM the launcher keeps
  what it measured (exit code 124 in exit-codes.txt), and the inference step still runs. So at m = 1 or 2 (128 or 64
  micro-steps per step; fd-run1's step was 16.8 s at m = 2 on an H200) the long run gives fewer than 50 steps instead of
  pushing inference past the soft stop. A cut long run counts fewer steps but the same per-step peaks; on the Mac
  (row 12, run B) a cut at about 75 s kept the finished config's results and lost the unfinished one's;
- inference, `full_depth_infer.py launch --layers 16 --keep-tag "first 16 (mentor 2026-12-07)" --batches 1,4,8,16 --configs dinov3,none --weights fp32,bf16 --paths eager,cuda_graph`
  (measurement 4);
- RESULTS.sha256, then MEASURE_DONE or MEASURE_FAILED (exit-codes.txt). A failed training step does not stop the
  inference step.

One blocking watcher on the Mac, a look every 20 minutes at most, ending on MEASURE_DONE, MEASURE_FAILED, SOFT_STOP,
HARD_STOP or no answer twice:
`S 'ls /root/fd16/MEASURE_* /root/fd16/SOFT_STOP /root/fd16/HARD_STOP 2>/dev/null; cat /root/fd16/timer.status; tail -3 /root/fd16/logs/measure.log'`.
One look about 15 minutes in: `S nvidia-smi` (utilisation) and the first sweep rows (a GPU near 0% for long is a stop
and look, the lesson of the 2026-11-01 pilot).

## 11. Copy off, with checksums (also after a soft stop)
```
mkdir -p $E/results/$RUN_ID/machine                              # main checkout
S "cd /root/fd16/out && tar -cf - $RUN_ID" | tar -C $E/results -xf -
( cd $E/results/$RUN_ID && shasum -a 256 -c RESULTS.sha256 )   # every line OK; after a soft stop it may be missing: next lines
S "cd /root/fd16/out/$RUN_ID && find . -type f | LC_ALL=C sort | xargs sha256sum" > $SCR/machine-list.sha256
( cd $E/results/$RUN_ID && shasum -a 256 -c $SCR/machine-list.sha256 )      # every file on the machine, OK on the Mac
S "cd /root/fd16 && tar -cf - logs timer.log timer.status env.sh \$(ls SETUP_* MEASURE_* SOFT_STOP HARD_STOP 2>/dev/null)" | tar -C $E/results/$RUN_ID/machine -xf -
```

## 12. Destroy (not stop: a stopped instance still bills its disk)
```
V destroy instance <id>; V show instances                       # gone
V show user --raw | $P -c 'import json,sys; print(json.load(sys.stdin)["credit"])'
rm ~/.ssh/vis-fd16-vast ~/.ssh/vis-fd16-vast.pub ~/.ssh/vis-fd16-vast.known_hosts
kubectl get jobs,pods,secrets,configmaps -n aria-world | /usr/bin/grep fd16          # nothing of this check left
```
LOG: offer, host, region, driver, CREATED and destroy times, hours, credit before and after, the itemized dollars
(compute, download, upload) against the worst case. If `V destroy` fails, retry once a minute until
`V show instances` no longer lists it.

## 12b. Mac-side confirmation and destroy (explicit step, deadline CREATED + 3 h 15 min)
Whatever happened before, by CREATED + 3 h 15 min (Mac clock; in the LOG with the go) the session runs:
```
V show instance <id> --raw | $P $E/vast/fd16_state.py /dev/stdin --print      # STOPPED / not stopped, or the instance is gone
V destroy instance <id>; V show instances                                    # retry once a minute until it is not listed
```
The hard stop's own confirmation (the timer reading the state back with the instance key) is the first line of
defence; this step is the second and the one that ends the billing: a stopped instance still bills its disk. If the
timer's log has "does not read as stopped" lines, or HARD_STOP is missing after 3 h, this step is due at once.

### What the on-machine stop enforces, and what it does not
- Enforces, with no Mac: the measurement ends at the soft stop (2.5 h or $4); the GPU billing stops at the hard stop
  (3 h or $5), confirmed by reading the state back, retried every minute until it reads as stopped.
- Does not enforce: (a) the disk: a stopped instance bills its 300 GB until destroyed, at the stopped-disk $/h from
  section 1 (storage_cost x 300 / 730), so "$5 in all, storage included" holds only if 12b runs; (b) a stop permission
  the instance key turns out not to have (only its read is checked before; then the timer keeps retrying and 12b
  stops it); (c) a timer that dies (its status line stops changing; the watcher in section 9-10 reads it every look);
  (d) billing before start_date and CREATED, or a machine clock stepped during the run (section 6).

### Soft stop and failure paths (the instance bills every minute it exists)
- **Soft stop (2.5 h or $4):** the timer writes SOFT_STOP and ends the measurement. The session copies off what exists
  (section 11), destroys (section 12), and only then asks the user (rerun, extend, or stop). Nothing restarts on the
  machine. The hard stop (3 h or $5) stops the machine through the API even if the Mac is gone, and is confirmed by
  reading the state back; the Mac then destroys it by step 12b's deadline.
- Link test, timer, setup, DINOv3 or push fails: (push: delete the Secret first) copy off what exists, destroy, then
  report what failed and what a rerun adds.
- MEASURE_FAILED: copy off, destroy, report (exit-codes.txt and the step logs say which part).

### What the report reads, and where (the PLAN's hand-off)
- The long run, per configuration: the steps run and the peak after the last, beside the sweep peak at that
  micro-batch. If fewer than 25 steps ran for a configuration, the report says the creep check is weak for it (the
  lead's choice of 25, 2026-12-08, no source).
- Peaks and fit per micro-batch: `measure-<config>.json` `fit` (`peak_reserved_by_m`, `largest_m_that_fits`,
  `does_not_fit`); rows in `rows` and `optimizer_steps`; the sweep's stop in `sweep_stopped`.
- Seconds per optimizer step of 128 samples at 8, 4 and 2: `optimizer_steps[*].sec_per_opt_step.mean` (and `.timed`).
- The 0.9 line from torch's total, nvidia-smi's beside it, the parameter count, the slice's frames: `extras.line`,
  `extras.params`, `extras.slice`; the full data's frames: the `FULL POOL` lines of fd16-slice.log.
- Long run: `long_run` (`m`, `sec_per_opt_step`, `peak_reserved_after_each_step`, `peak_reserved_bytes`,
  `reserved_after_last_step_bytes`) and `extras.long_run_peak_above_torch_line`.
- Checkpoint: `long_run.checkpoint` (`ckpt_bytes`, `ckpt_write_s`, `model_bytes`, `model_write_s`, the keys and both AdamW
  moments). For the formula's n: pretrained_train.py writes ckpt.pt every --ckpt-every steps
  (`pretrained_train.n_writes(0, 21696, every)`), and the train Jobs choose --ckpt-every as the "nearest 100 steps to
  45 min of step time" (job-train.template.yaml of the mask experiment, verified), so n follows from the measured step time.
- Sanity: `sanity-<config>.json` (finite loss, loss parts, predict-zero) and `load-<config>.json`.
- Inference: `infer/summary.json` and `infer/rows.jsonl` (per config, weights, path, batch 1, 4, 8, 16).

## 13. Dry run on the Mac (2026-12-08, before renting)
First table: 2026-12-08 at 65e0267 with `/opt/homebrew/bin/python3.11`. Updated after the PR #194 review (same day),
on the review fixes' working tree over 999f88f, with the session's `venv-train` Python (torch 2.7.1, numpy 2.2.6,
Fast-WAM 7faa711). "Could not run here" says what would check it.

| # | Command or step | Result |
|---|---|---|
| 1 | `bash -n` on fd16_lib.sh, fd16_timer.sh, fd16_setup.sh, fd16_measure.sh, fd16_jobwait.sh | ran: all pass (test_fd16_vast.py check 5) |
| 2 | `vast/test_fd16_vast.py` (quote, pins, stage_wan, timer, fd16_state and host memory, job wait, measure flow with PY=echo, YAMLs) | ran: "all ok" |
| 3 | YAML parse; no sleep, tolerations or priorityClassName; limits within 20%; embedded scripts pass `bash -n` (check 5) | ran: pass for job-fd16-slice.yaml, job-fd16-push.yaml, pod-fd16-push.yaml |
| 4 | Render of job-fd16-push.yaml with the section 8 sed (documentation address 203.0.113.7, port 40022), then parse | ran (65e0267): VAST_HOST and VAST_PORT filled; only the header comment still names FILL_AT_SUBMIT |
| 5 | `fd16_quote.py` on the relayed offers: $1.337/h at $2.67 / $4 per TB; $1.781/h; $1.386/h at $40 / $40 per TB | ran (65e0267): $4.14 ALLOWED; $5.47 NOT ALLOWED; $6.00 NOT ALLOWED (arithmetic on relayed prices) |
| 6 | `stage_wan.py --help`, `fd16_preflight.py --help` | ran (65e0267): argument parsing works |
| 7 | `fd16_timer.sh --check-key` | ran (65e0267): "MISSING: CONTAINER_ID", exit 3 (no /proc on the Mac); section 6 checks it on the machine |
| 8 | Timer on a fake clock (check 3): one clock (elapsed0 600 s + 120 s safety: soft at machine clock 9280, hard at 11080, not one second earlier); refuses a machine clock 61 s from the Mac's either way, arms at 60 s; hard stop retried after a failing call and after a 0 exit not read back as stopped; no HARD_STOP while unconfirmed; soft and hard by dollars; tree kill | ran: pass |
| 9 | fd16_measure.sh with PY=echo (check 4): every option of both command lines (now with `--long-budget-s 600`); the refusals, plus a cuda run refusing dry-run switches and a missing soft_at | ran: pass; a sha256sum wrapper over shasum, on the Mac only |
| 10 | `src/test_full_depth_infer.py`, `src/test_pretrained_sizing.py` (11, options off = the file at 5468297; 12, options on with the long-run budget cut; 10c, m = 4 just over the line does not stop the sweep, 8 runs and is reported, 16 gated), `src/test_make_sizing_slice.py` | ran: all pass (venv-train) |
| 11 | `pretrained_sizing.py` / `full_depth_infer.py` option parsing | ran: through rows 10 and 12 |
| 12 | `fd16_dryrun_mac.py`: fd16_measure.sh end to end with real Python on CPU, tiny model (TRAIN_EXTRA / INFER_EXTRA), synthetic slice, test-only Wan pins (FD16_DRY_RUN=1, TEST_PINS), SKIP_PREFLIGHT=1; shims for sha256sum and GNU timeout | ran: "DRY RUN OK". A: exit 0, MEASURE_DONE, train 0 and infer 0; per config sweep m 1, 2, global-batch step at 2, long run 3 steps (budget 600 s), checkpoint 5,687,588 B (none) and 5,716,554 B (dinov3), extras line, params, slice; inference 32 rows at layers 16, blocks 0-15, 8 ok (fp32 eager; CUDA-graph and bf16 rows are recorded errors on a CPU, as designed); RESULTS.sha256 21 files; 44 s. B: soft_at set so training had about 75 s with the long run unbounded: train exit 124, inference exit 0, MEASURE_FAILED, measure-none.json kept (dinov3 not reached); 107 s. Rerun by the session 2026-12-08T07:21Z after the order became dinov3 first: "DRY RUN OK", A exit 0 in 47 s with the same checkpoint sizes, B train exit 124 and inference exit 0 in 103 s with measure-dinov3.json kept (none not reached). Refusals: DEVICE=cuda with any one of TEST_PINS, SKIP_PREFLIGHT, TRAIN_EXTRA, INFER_EXTRA: exit 10; cpu without FD16_DRY_RUN=1: exit 10; stage_wan.py --test-pins without FD16_DRY_RUN=1: exit 2 |
| 13 | fd16_setup.sh, fd16_preflight.py on real files, the Wan download, the link test, every `vastai` and `kubectl` line | could not run here: they need the machine, the network or Nautilus, which this dry run may not touch; each has its pass line above, and section 1b lists the recalled CLI behaviour to read on the day |
| 14 | the section 6 loops (git show, shasum lists, tar) with C = 65e0267, unpacked into a scratch folder and checked with `shasum -a 256 -c` | ran (65e0267): 11 src and 6 helper files, every line OK. The helper list now has 7 (fd16_state.py added): rerun at the merged commit |
| 15 | fd16_jobwait.sh against a stand-in kubectl (check 8): Complete 0, Failed 1 within seconds, no ready pod by the pending limit 2, run limit 3, bad arguments 4 | ran: pass. The real kubectl's jsonpath wait: checklist item 5 |
