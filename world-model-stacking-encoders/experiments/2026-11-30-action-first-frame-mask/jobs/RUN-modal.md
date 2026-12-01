# RUN-modal: afm-none-s0 on one Modal L40S

Written 2026-12-01 by vis-experiment (PLAN Amendment 2026-12-01 "none on Modal"). Code: ../modal_app.py; copy Jobs:
job-modal-copy-up.yaml, job-modal-copy-back.yaml. Run from this experiment folder unless stated. **Nothing here runs
without the user's go typed in the vis-experiment window**: one line covering (a) the copy-up Job and its short-lived
token Secret, (b) the Modal spend for this run (price stated first), (c) later, the copy-back Job.

In plain words: a CPU pod copies the no-encoder run's data (about 43 GB) from the cluster into a Modal Volume and hashes
every file; a Modal CPU function hashes the volume's copy and compares; the training runs on one Modal L40S in two
pieces (Modal stops any function at 24 h), the second resuming from the first's checkpoint; a second CPU pod copies the
finished model back to the cluster, where the clean-eval Jobs run unchanged.

## 0. Price (read again before stating it)
`modal billing rates` (2026-12-01 18:03Z): L40S $1.95/h, CPU $0.0473/core-h, memory $0.008/GiB-h, volumes $0.09/GiB-month,
egress $0.04/GiB. Run: 21,696 x 4.018 s (stage 1, Nautilus L40S) = 24.2 h compute + 30 checkpoint writes + two start-ups
= about 25.3 h at $1.95 + 2 cores x $0.0473 + 32 GiB x $0.008 = $2.30/h, so about $58; volume storage (about 80 GiB for a
week, $1.7) and egress (model.pt about 7 GB, $0.3) under $2; CPU functions cents. About $61 in all. Stop and ask if the
first-minutes projection puts the total above $65.

## 1. Token (the user's choice in the go line; the lead recommends a separate token)
Separate token, made by the user on the Mac (a browser page opens; approve it):
    ! modal token new --profile afm-copy --no-activate --expires-in 3d
Revoke afterwards: modal.com, Settings, API Tokens (workspace minarami), delete the token whose id `modal token info --profile afm-copy` shows.
The 3-day expiry ends it anyway after the copy-back. The Mac's own token stays as it is.

## 2. Volume (Modal; free until data lands)
    modal volume create stacking-afm
Record the version `modal volume list --json` shows (the sizing volume was v1; a 20 GB checkpoint written to a volume is new).

## 3. Secret + copy-up Job (cluster)
Secret from the chosen profile in ~/.modal.toml, through files in the scratchpad (deleted at once), never printed:
    kubectl create secret generic stacking-encoders-afm-modal-token -n aria-world --from-file=token-id=<f1> --from-file=token-secret=<f2>
    kubectl apply --dry-run=server -f jobs/job-modal-copy-up.yaml && kubectl apply -f jobs/job-modal-copy-up.yaml
Ledger row at start. Race rule: if stacking-encoders-afm-train-none-s0 starts on Nautilus before the Modal GPU run
starts, stop the Modal path and spend nothing more.

## 4. Watch, save the log, scan it
One blocking watcher on the Job. Save `kubectl logs` to results/modal/copy-up.log in the main checkout; scan
for the token with /usr/bin/grep (the token id is printed by `modal token info`; the secret must not appear).

## 5. Delete the Secret right after the Job ends, then the Job
    kubectl delete secret stacking-encoders-afm-modal-token -n aria-world
    kubectl delete job stacking-encoders-afm-modal-copy-up -n aria-world

## 6. Byte check (Modal CPU)
    modal run modal_app.py::verify
Pass: "ok": true (same file set, every sha256 equal), 4 Wan "OK".

## 7. Preflight (Modal CPU)
    modal run modal_app.py::check
Pass: 7 /src OK, data index 1,712 episodes (stage 1), pip freeze equal to the Nautilus Job's pip-env log
(/mnt/proxy/logs/pip-env-afm-dinov3-s0-*.log; read with kubectl exec cat in a running afm pod), /work free >= 40 GiB.

## 8. Deploy from the merged commit, check the race, launch
    git pull; modal deploy modal_app.py          # from the merged commit, clean tree (the image env carries APP_COMMIT)
    kubectl get pods -n aria-world -l experiment=stacking-afm      # none still Pending?
    modal run modal_app.py::launch
`launch` spawns segment 1 on the deployed app and returns; the run goes on without the Mac. It refuses a dirty tree and a
run folder that already holds files. `train_segment` has max_containers=1, so two trainers never share the folder. The
spend guard stops the trainer (no chaining) when a [projection] line puts the total over $65 (look for [spend] lines).

## 9. First-minutes check (as the Nautilus runs)
Read `modal app logs stacking-encoders-afm` or `modal volume get stacking-afm /logs/<file> -`: CARD L40S and driver, MODE fresh,
7 /src and 4 Wan OK, FLAGS beside stage 1's baseline line plus --action-mask first_frame, peak_reserved_bytes under
0.9 x 48 GB, [projection] s/step and hours, data wait per step, [gpu] mean, [host] RSS and CPU, the first checkpoint write
(step 700) and its [projection] with writes; `modal volume ls stacking-afm /runs/afm-none-s0` shows ckpt.pt at full size
(about 20 GB) after the step-700 commit; price projection = hours x $2.30 + $2 against $65. Then delete the Nautilus
Job stacking-encoders-afm-train-none-s0 (ours) and tell the lead which path won.

## 10. Segment 2 and the end
Segment 1 ends with `--stop-after 18200: stopping` (exit 3) after `[ckpt] step 18200 written`, commits, spawns segment 2;
segment 2 logs `resuming from /vol/runs/afm-none-s0/ckpt.pt at step 18200` and ends with `=== MODEL <sha256>`.
If segment 2 was not spawned (any exit but 3 or 124, or the spawn failed): report to the lead, then, if the lead
agrees, `modal run modal_app.py::resume` (needs ckpt.pt and no model.pt). Segment 2 also writes
logs/run-manifest-afm-none-s0.sha256 (every run file but ckpt.pt), committed before the === MODEL line.
Copy the volume's logs into the main checkout before anything is stopped:
    modal volume get stacking-afm /logs results/modal/volume-logs      # segment logs, GPU CSVs, verify.json, manifests
Then, on the user's go: Secret again (step 3), copy-back Job with EXPECT_MODEL_SHA filled, its log saved and scanned,
Secret and Job deleted. Then `modal app stop stacking-encoders-afm` and `modal app list` (stopped), `modal billing report` for the
actual dollars. The volume (ckpt.pt, data) stays until the user says; deleting it needs their OK.
