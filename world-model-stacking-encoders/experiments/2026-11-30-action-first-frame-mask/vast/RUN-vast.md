# RUN-vast: afm-none-s0 on one rented Vast.ai L40S (or L40), the user's own account

Written 2026-12-01 by vis-experiment (PLAN Amendment 2026-12-01). **Every rental and every cluster Job here needs the
user's go typed in the vis-experiment window, with the exact price stated first.** One go line covers: (a) the rental of
the named offer at its $/h, (b) the copy-up Job and its short-lived SSH-key Secret, (c) the copy-back Job once training ends (no second go needed).

In plain words: rent one card on Vast.ai on the user's own account; give that machine the same folders the Nautilus pod
has; a CPU pod on Nautilus streams the no-encoder data (about 43 GB) to it over SSH and both sides check every file's
sha256; the machine then runs the Nautilus train Job's own bash script, unchanged; at the end a second CPU pod pulls
model.pt and the run files back to the runs volume, checked, and the rental is destroyed at once.

Paths: run from this experiment folder in a checkout of main. The user's own Vast key lives in a separate CLI home,
~/.vastai-vislab/.config/vastai/vast_api_key (made 2026-12-01; the CLI's default ~/.config/vastai holds the HEAR Lab key,
which is never used or overwritten here). Every vastai command below is run as HOME=~/.vastai-vislab vastai ...; written
V below. The account has two-factor login on: the user runs V tfa login --method-type totp -c <code> once (the session
is stored in that separate home). SSHK = ~/.ssh/vis-afm-vast (one-purpose keypair for this run).

## 0. Price (read again at rent time; state it before the go)
The offer's dph_total from `vastai search offers ... --storage 200` already includes 200 GB of disk. Hours: 21,696 x 4.018 s
(stage 1, Nautilus L40S) = 24.2 h compute + 30 checkpoint writes (local disk) + about 1 h of setup, copy-in, pip and
copy-out = about 26 h. Plus the host's bandwidth prices (inet_down_cost, inet_up_cost) on 43 GB in and about 8 GB out.
Example read 2026-12-01 18:31Z: offer 58400682, L40S, Ontario CA, $0.501/h incl. storage, so about $13 + under $0.2
bandwidth. Stop and ask if the first-minutes projection puts the total above $20 (the deposit is about $25; Vast stops an
instance when the credit runs out).

## 1. Account check (read-only)
    V show user --raw | python3.11 -c 'import json,sys; u=json.load(sys.stdin); print(u["username"], u["credit"])'
    # must NOT be "HEAR Lab"; write username and credit in the LOG (the full record holds the email: never printed)
## 2. One-purpose SSH key (Mac)
    ssh-keygen -t ed25519 -N '' -C afm-none-s0-vast -f ~/.ssh/vis-afm-vast
## 3. Offer (read-only), then the user's go on one offer id and its price
    V search offers 'gpu_name in [L40S,L40] num_gpus=1 reliability>0.98 driver_version>=570.0.0 cpu_ram>=48 disk_space>=200 rentable=true verified=true' --storage 200 -o dph_total --raw
Prefer L40S, then reliability, static IP and direct ports, a high inet_down, low bandwidth prices. On demand only (no
--bid_price). Record id, GPU, host and machine id, region, driver, CPU, RAM, dph_total, bandwidth prices.
## 4. Rent, attach the key, wait for running
    V create instance <offer> --image pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime --disk 200 --ssh --direct --label afm-none-s0 \
      --onstart-cmd 'export -p > /root/image-env.sh'
(Vast's SSH sessions do not carry the image's environment, so PATH to /opt/conda would be missing; the onstart line saves
it, quoted, and run_with_retries.sh sources /root/image-env.sh before the Job's env.)
    V attach ssh <id> "$(cat ~/.ssh/vis-afm-vast.pub)"
    V show instance <id> --raw          # actual_status running; read cur_state, dph_total
    V ssh-url <id>                       # ssh://root@HOST:PORT; HOST must equal public_ipaddr from show instance (direct)
First connection from the Mac records the host key (used by the copy Jobs, with StrictHostKeyChecking=yes):
    ssh -i ~/.ssh/vis-afm-vast -p PORT -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=~/.ssh/vis-afm-vast.known_hosts root@HOST true
Credit read just before and after the create, in the LOG. Race rule: if stacking-encoders-afm-train-none-s0 starts on
Nautilus before the first optimizer step here, destroy the instance and stop.
## 4b. Link test (added 2026-12-01 after host 269862 in Japan delivered 1.7 MB/s; before any copy Job exists)
Within minutes of the instance running (S is the ssh function defined in step 5; define it first):
    S 'curl -sL -o /dev/null -w "%{speed_download} B/s\n" --max-time 30 https://download.pytorch.org/whl/cu128/torch-2.7.1%2Bcu128-cp311-cp311-manylinux_2_28_x86_64.whl'
Under about 20 MB/s (20000000 B/s): destroy the instance at once (step 10's destroy lines) and tell the lead; no copy Job.
The copy-up Job's first minutes are the Nautilus-side check: read the instance's received bytes twice, 60 s apart, once
the streams start (S 'du -sb /mnt/proxy/feats /mnt/proxy/models', 60 s apart; the change in bytes / 60 is the rate);
under about 20 MB/s combined, stop the Job, destroy the instance, tell the lead.

## 5. Prepare the instance (from the Mac, in bash or zsh; S is a function so it works in both)
    S() { ssh -i ~/.ssh/vis-afm-vast -p PORT -o UserKnownHostsFile=~/.ssh/vis-afm-vast.known_hosts -o StrictHostKeyChecking=yes root@HOST "$@"; }
    S 'mkdir -p /mnt/proxy/logs /mnt/runs/runs /src /work /root/afm; nvidia-smi; nproc; free -g; df -h / /dev/shm; head -2 /etc/os-release'
    S '. /root/image-env.sh; which python pip; python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"'
Pass: python under /opt/conda, torch 2.7.1 with CUDA 12.8 and the GPU visible, df shows about 200 GB free on /.
    for f in pretrained_train.py pretrained_sizing.py action_expert_init.py proxy_wam.py diagnostics.py t5_cache.py setup_env.sh; do
      git show 92edabcb56b63180b1a9292a742f556dac254219:world-model-stacking-encoders/src/$f | S "cat > /src/$f"; done
    python3.11 vast/job_to_script.py jobs/rendered/job-train-none-s0.yaml --out <scratch>/afm-vast
    # its args[0] sha256 must equal the script of the Job on the cluster:
    kubectl get job stacking-encoders-afm-train-none-s0 -n aria-world -o jsonpath='{.spec.template.spec.containers[0].args[0]}' | shasum -a 256
    for f in job-script.sh job-env.sh; do S "cat > /root/afm/$f" < <scratch>/afm-vast/$f; done
    S "cat > /root/afm/run_with_retries.sh" < vast/run_with_retries.sh
    S 'sha256sum /root/afm/job-script.sh /root/afm/job-env.sh /root/afm/run_with_retries.sh'   # equal to the Mac's
The Job script checks the 7 /src files against its pins itself (exit 19 on a mismatch). /dev/shm: the Job mounted 2Gi;
the trainer reads with threads, not processes; record the instance's size.
## 6. Copy-up (cluster), on the go
    kubectl create secret generic stacking-encoders-afm-vast-ssh -n aria-world --from-file=id_ed25519=$HOME/.ssh/vis-afm-vast --from-file=known_hosts=$HOME/.ssh/vis-afm-vast.known_hosts
    fill VAST_HOST / VAST_PORT in a rendered copy of jobs/job-vast-copy-up.yaml (jobs/rendered/), --dry-run=server, apply
Which copy Job: jobs/job-vast-copy-up.yaml on an empty instance (it refuses a non-empty one). jobs/job-vast-copy-up2.yaml
(8 streams; sends only files missing or of a different size) when the instance already holds part of the data, or for
any fresh copy where one stream is too slow. Before copy-up2 lists sizes: delete the earlier copy Job, and check that no
tar still writes on the instance (S 'pgrep -a tar' prints nothing). If copy-up2's instance check fails, it prints the
failing names: delete those files on the instance (S 'cd /mnt/proxy && rm -f <names>'), then rerun. Commit the rendered
copy that is applied (2026-12-01: job-vast-copy-up2.yaml for Japan, job-vast-copy-up-uk.yaml for the UK run).
Ledger row. One blocking watcher on the Job. Pass: the log line "=== BYTE CHECK PASSED: <N> files, every sha256 equal".
Save the log to results/vast/copy-up.log in the main checkout, scan with /usr/bin/grep for "PRIVATE KEY" (must be none).
Then at once, whatever the outcome: kubectl delete secret stacking-encoders-afm-vast-ssh -n aria-world; then, after the
log is saved, kubectl delete job stacking-encoders-afm-vast-copy-up -n aria-world.
## 7. Launch (the Job's script, unchanged, under the Job's retry rule)
Race check, then hold the Nautilus Job so it cannot start a second run into the same out folder (suspending a Job removes
its Pending pod; it is ours):
    kubectl get pods -n aria-world -l experiment=stacking-afm,config=none     # Pending: go on. Running: the race is lost; destroy the instance.
    kubectl patch job stacking-encoders-afm-train-none-s0 -n aria-world -p '{"spec":{"suspend":true}}'
    S 'cd / && nohup bash /root/afm/run_with_retries.sh > /root/afm/stdout.log 2>&1 < /dev/null &'
run_with_retries.sh: up to 4 attempts as backoffLimit 3; exit 0 or a FailJob code (2 10 13 14 15 18 19 20) ends it.
## 8. First-minutes check (as the Nautilus runs; read /root/afm/attempt-<n>.log and /mnt/proxy/logs/afm-none-s0-*.log)
CARD and ckpt interval, MODE fresh, 7 /src and 4 Wan OK, FLAGS beside stage 1's baseline line plus --action-mask
first_frame, peak_reserved_bytes under 0.9 x 48 GB, [projection] s/step and hours, data wait, [gpu] mean over 15 min,
host RSS and CPU (ps / free), first checkpoint write (step 700 on L40S, 500 on L40) and the projection with writes.
Price = (projected hours + 1) x dph_total + bandwidth; above $20: stop and ask. Then delete the suspended Nautilus Job
stacking-encoders-afm-train-none-s0 (ours) and tell the lead which path won. If the check fails, the Job stays suspended
until the lead decides (unsuspend: the same patch with false).
## 9. While it runs
One blocking watcher (the Mac): every 20 min, /root/afm/attempts.log and the last step line; it ends on a new
"=== attempt" line, "exit", or no answer from the instance twice. A retry resumes from ckpt.pt (MODE resume); tell the
lead of each retry.

## Failure paths (an instance bills every hour it exists)
- Copy-up Job fails, or the race is lost, before training starts: delete the Secret at once; tell the lead; unless it is
  fixed and the copy restarted within 30 minutes, destroy the instance (step 10's destroy lines) and delete the Job.
- Any abort: the Secret is deleted at once; ~/.ssh/vis-afm-vast* are deleted once the instance is destroyed.
- Training stops with a non-retryable exit (2, 10, 13, 14, 15, 18, 19, 20) or the first-minutes check fails: stop for the
  lead; the instance stays only while the lead decides, then is destroyed (no model to save).
- Copy-back Job fails: the instance holds the only copy of model.pt, so do NOT destroy it; read the failure, fix, rerun
  the Job (move a leftover afm-none-s0.incoming aside first); as a fallback, pull the files to the Mac with rsync over S
  and check them against the instance's sha256. Destroy only after the files are on Nautilus and checked.
## 10. End: copy back, destroy
After "=== MODEL <sha256>" and "=== exit 0" (covered by the go line at the top; no second go), check free space on the runs volume (model.pt + ckpt.pt about
27 GB; read with kubectl exec df in a running afm pod), Secret again (step 6), render job-vast-copy-back.yaml with
VAST_HOST, VAST_PORT, EXPECT_MODEL_SHA, apply. It brings ckpt.pt back too (deleting it needs the user's OK). Pass:
"=== COPY-BACK PASSED". Delete the Secret at once whatever the outcome; save the log, scan it, delete the Job. Copy the instance's logs to the Mac (results/vast/instance-logs in the main checkout, rsync over S).
Then destroy (not stop: storage bills while stopped):
    V destroy instance <id>; V show instances   # gone
Credit read again; LOG: host, driver, region, hours, actual dollars against the estimate. Delete ~/.ssh/vis-afm-vast*.
