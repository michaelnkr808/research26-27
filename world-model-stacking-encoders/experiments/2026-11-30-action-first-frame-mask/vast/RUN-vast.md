# RUN-vast: afm-none-s0 on one rented Vast.ai L40S (or L40), the user's own account

Written 2026-12-01 by vis-experiment (PLAN Amendment 2026-12-01). **Every rental and every cluster Job here needs the
user's go typed in the vis-experiment window, with the exact price stated first.** One go line covers: (a) the rental of
the named offer at its $/h, (b) the copy-up Job and its short-lived SSH-key Secret, (c) later, the copy-back Job.

In plain words: rent one card on Vast.ai on the user's own account; give that machine the same folders the Nautilus pod
has; a CPU pod on Nautilus streams the no-encoder data (about 43 GB) to it over SSH and both sides check every file's
sha256; the machine then runs the Nautilus train Job's own bash script, unchanged; at the end a second CPU pod pulls
model.pt and the run files back to the runs volume, checked, and the rental is destroyed at once.

Paths: run from this experiment folder in a checkout of main. KEY = ~/.config/vastai/vast_api_key.vis-lab (the user's
own key; the CLI's default file holds the HEAR Lab key, which is never used or overwritten here). Every vastai command
passes --api-key "$(cat KEY)". SSHK = ~/.ssh/vis-afm-vast (one-purpose keypair for this run).

## 0. Price (read again at rent time; state it before the go)
The offer's dph_total from `vastai search offers ... --storage 200` already includes 200 GB of disk. Hours: 21,696 x 4.018 s
(stage 1, Nautilus L40S) = 24.2 h compute + 30 checkpoint writes (local disk) + about 1 h of setup, copy-in, pip and
copy-out = about 26 h. Plus the host's bandwidth prices (inet_down_cost, inet_up_cost) on 43 GB in and about 8 GB out.
Example read 2026-12-01 18:31Z: offer 58400682, L40S, Ontario CA, $0.501/h incl. storage, so about $13 + under $0.2
bandwidth. Stop and ask if the first-minutes projection puts the total above $20 (the deposit is about $25; Vast stops an
instance when the credit runs out).

## 1. Account check (read-only)
    vastai show user --api-key "$(cat KEY)" --raw     # username and credit: must NOT be "HEAR Lab"; write both in the LOG
## 2. One-purpose SSH key (Mac)
    ssh-keygen -t ed25519 -N '' -C afm-none-s0-vast -f ~/.ssh/vis-afm-vast
## 3. Offer (read-only), then the user's go on one offer id and its price
    vastai search offers 'gpu_name in [L40S,L40] num_gpus=1 reliability>0.98 driver_version>=570.0.0 cpu_ram>=48 disk_space>=200 rentable=true verified=true' --storage 200 -o dph_total --raw
Prefer L40S, then reliability, static IP and direct ports, a high inet_down, low bandwidth prices. On demand only (no
--bid_price). Record id, GPU, host and machine id, region, driver, CPU, RAM, dph_total, bandwidth prices.
## 4. Rent, attach the key, wait for running
    vastai create instance <offer> --api-key "$(cat KEY)" --image pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime --disk 200 --ssh --direct --label afm-none-s0
    vastai attach ssh <id> "$(cat ~/.ssh/vis-afm-vast.pub)" --api-key "$(cat KEY)"
    vastai show instance <id> --api-key "$(cat KEY)" --raw          # actual_status running; read cur_state, dph_total
    vastai ssh-url <id> --api-key "$(cat KEY)"                       # ssh://root@HOST:PORT (direct)
Credit read just before and after the create, in the LOG. Race rule: if stacking-encoders-afm-train-none-s0 starts on
Nautilus before the first optimizer step here, destroy the instance and stop.
## 5. Prepare the instance (from the Mac; S = ssh -i ~/.ssh/vis-afm-vast -p PORT root@HOST)
    $S 'mkdir -p /mnt/proxy/logs /mnt/runs/runs /src /work /root/afm; nvidia-smi; nproc; free -g; df -h / /dev/shm; cat /etc/os-release | head -2'
    for f in pretrained_train.py pretrained_sizing.py action_expert_init.py proxy_wam.py diagnostics.py t5_cache.py setup_env.sh; do
      git show 92edabcb56b63180b1a9292a742f556dac254219:world-model-stacking-encoders/src/$f | $S "cat > /src/$f"; done
    python3.11 vast/job_to_script.py jobs/rendered/job-train-none-s0.yaml --out <scratch>/afm-vast
    scp -i ~/.ssh/vis-afm-vast -P PORT <scratch>/afm-vast/job-script.sh <scratch>/afm-vast/job-env.sh root@HOST:/root/afm/
    $S 'sha256sum /root/afm/job-script.sh /root/afm/job-env.sh'     # equal to the extractor's printout
The Job script checks the 7 /src files against its pins itself (exit 19 on a mismatch). /dev/shm: the Job mounted 2Gi;
the trainer reads with threads, not processes; record the instance's size.
## 6. Copy-up (cluster), on the go
    kubectl create secret generic stacking-encoders-afm-vast-ssh -n aria-world --from-file=id_ed25519=$HOME/.ssh/vis-afm-vast
    fill VAST_HOST / VAST_PORT in a rendered copy of jobs/job-vast-copy-up.yaml (jobs/rendered/), --dry-run=server, apply
Ledger row. One blocking watcher on the Job. Pass: the log line "=== BYTE CHECK PASSED: <N> files, every sha256 equal".
Save the log to results/vast/copy-up.log in the main checkout, scan with /usr/bin/grep for "PRIVATE KEY" (must be none).
Then at once: kubectl delete secret stacking-encoders-afm-vast-ssh -n aria-world; kubectl delete job ... (after the log is saved).
## 7. Launch (the Job's script, unchanged)
    $S 'cd / && nohup bash -c "set -a; . /root/afm/job-env.sh; set +a; exec bash /root/afm/job-script.sh" > /root/afm/stdout.log 2>&1 < /dev/null &'
## 8. First-minutes check (as the Nautilus runs; read /root/afm/stdout.log and /mnt/proxy/logs/afm-none-s0-*.log)
CARD and ckpt interval, MODE fresh, 7 /src and 4 Wan OK, FLAGS beside stage 1's baseline line plus --action-mask
first_frame, peak_reserved_bytes under 0.9 x 48 GB, [projection] s/step and hours, data wait, [gpu] mean over 15 min,
host RSS and CPU (ps / free), first checkpoint write (step 700 on L40S, 500 on L40) and the projection with writes.
Price = (projected hours + 1) x dph_total + bandwidth; above $20: stop and ask. Then delete the Nautilus Job
stacking-encoders-afm-train-none-s0 (ours) and tell the lead which path won.
## 9. While it runs
One blocking watcher (the Mac): every 20 min, the trainer process alive and the last step line; it ends on "=== exit"
or a dead process. If the process died without "=== exit 0": tell the lead; a rerun of step 7 resumes from ckpt.pt
(MODE resume, the Job's retried-pod path).
## 10. End: copy back, destroy
After "=== MODEL <sha256>" and "=== exit 0": on the user's go, Secret again (step 6), render job-vast-copy-back.yaml with
VAST_HOST, VAST_PORT, EXPECT_MODEL_SHA, apply. Pass: "=== COPY-BACK PASSED". Save its log, scan it, delete the Secret
and the Job. Copy the instance's logs to the Mac (results/vast/instance-logs in the main checkout, rsync over S).
Then destroy (not stop: storage bills while stopped):
    vastai destroy instance <id> --api-key "$(cat KEY)"; vastai show instances --api-key "$(cat KEY)"   # gone
Credit read again; LOG: host, driver, region, hours, actual dollars against the estimate. Delete ~/.ssh/vis-afm-vast*.
