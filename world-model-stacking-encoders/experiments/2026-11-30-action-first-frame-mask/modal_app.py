"""Modal app: afm-none-s0 (config none, seed 0, --action-mask first_frame) trained on one Modal L40S.

Why on Modal: the Nautilus Job stacking-encoders-afm-train-none-s0 waited about 20 h for a card (LOG 2026-12-01). The user
chose (2026-12-01, through the lead) to train this one run on Modal L40S, the same run as that Job in everything but the
platform (PLAN Amendments). Steps and commands: jobs/RUN-modal.md. Derived from
../2026-11-12-pretrained-start-sizing/modal_app.py (volume commits, local entrypoints), which ran on Modal L40S on 2026-11-15.

What is the same as the Nautilus Job (jobs/rendered/job-train-none-s0.yaml), and how it is checked:
  image      pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime, then src/setup_env.sh (the Job's pip pins and Fast-WAM 7faa711),
             run once at image build instead of at pod start; the preflight returns pip freeze to diff against the Job's.
  code       the 7 /src files at SRC_GIT_COMMIT (92edabc), checked in the container against the Job's sha256 pins (SRC_SHA).
  Wan        shards 1 and 3, index and config copied from Nautilus into the volume, staged to local disk and checked
             against the Job's sha256 pins (WAN_SHA), as the Job stages them into /work.
  flags      COMMON below is the Job's COMMON with Modal paths; --ckpt-every 700 (the Job's L40S value); seed 0,
             micro-batch 8, --first-batch-report, --action-mask first_frame. OMP_NUM_THREADS 3, MALLOC_ARENA_MAX 2.
  resources  the Job's CPU 2 / 2.4 and memory 32 GiB / 38 GiB, as Modal (request, limit).
What differs: the platform; data read from a Modal Volume instead of CephFS; paths (not in run_identity); and one planned
stop and resume, because Modal caps a function at 24 h (86,400 s) and the run is about 24.2 h of compute:
  segment 1  --stop-after 18200 (26 x 700): the trainer writes ckpt.pt at step 18,200 (s + 1 = 18,200 is a multiple of
             --ckpt-every and below the plan end, pretrained_train.py line 393) and then stops (line 399), exit 3, no
             model.pt. The function then commits the volume and spawns segment 2.
  segment 2  the same flags without --stop-after; the trainer finds ckpt.pt and resumes (its own path, lines 588-616: ckpt.pt found, identity checked, state loaded).
             stop_after is not in run_identity (lines 495-502). config.json keeps segment 1's args (stop_after 18200);
             config-resume-step18200.json and model.pt carry segment 2's.
Segment 2 is spawned only after a segment-1 exit 3 (the planned stop) or 124 (inner time limit). No retries are set:
any other end (out of memory, watchdog exit 17, a lost container, the spend guard) stops the chain, and segment 2 is
started by hand with the resume entrypoint (RUN-modal.md step 10), which resumes from the last ckpt.pt like the Job's
retried pod. A segment-1 call that runs again after segment 2 was spawned stops at once (SEG2_MARK).

Volume stacking-afm (created by hand, RUN-modal.md; never created here), mounted at /vol:
  feats/{meta,vae,vae_b,t5}/...          copied from /mnt/proxy/feats by the Nautilus copy Job (jobs/job-modal-copy-up.yaml)
  wan/Wan2.2-TI2V-5B/{4 files}           copied from /mnt/proxy/models/Wan-AI/Wan2.2-TI2V-5B by the same Job
  logs/manifest-src.sha256               the copy Job's sha256 of every file it uploaded (paths relative to /vol)
  logs/<tag>-seg<n>-<date>.log, .gpu.csv each segment's full log and GPU samples
  runs/afm-none-s0/                      the trainer's --out (ckpt.pt, config.json, history.jsonl, model.pt, ...)
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
LOCAL_SRC = HERE.parents[1] / "src" if modal.is_local() else Path("/root/src")


def _git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=HERE).stdout.strip()


# The commit of this app as deployed: read on the Mac at deploy/run time and baked into the image env, so the logs name
# the code that runs (a dirty tree is marked; launch refuses one).
APP_COMMIT = (_git("rev-parse", "HEAD") + ("-dirty" if _git("status", "--porcelain", "--", str(HERE / "modal_app.py"),
              str(LOCAL_SRC)) else "")) if modal.is_local() else os.environ.get("APP_COMMIT", "unknown")

APP_NAME = "stacking-encoders-afm"
VOLUME_NAME = "stacking-afm"
MOUNT = "/vol"
FEATS = f"{MOUNT}/feats"
WAN_VOL = f"{MOUNT}/wan/Wan2.2-TI2V-5B"
RUN_ROOT = f"{MOUNT}/runs"
LOGS = f"{MOUNT}/logs"
MANIFEST_SRC = f"{LOGS}/manifest-src.sha256"
WORK = "/work"
WAN = f"{WORK}/wan/Wan2.2-TI2V-5B"                  # local disk, as the Job's /work/wan
SRC = "/root/src"
IMAGE = "pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime"

# The Job's rendered values (jobs/rendered/job-train-none-s0.yaml env)
SRC_GIT_COMMIT = "92edabcb56b63180b1a9292a742f556dac254219"
CONFIG, CFGK, SEED, MICRO_BATCH = "none", "none", 0, 8
TAG = f"afm-{CFGK}-s{SEED}"
OUT = f"{RUN_ROOT}/{TAG}"
CKPT_L40S = 700
SUITES = "libero_spatial,libero_object,libero_goal,libero_10"
STOP_AFTER_1 = 18200                               # 26 x 700; module docstring
FUNC_TIMEOUT_S = 86400                             # Modal's maximum
TRAIN_TIMEOUT_S = 82800                            # 23 h: leaves 1 h for start-up, staging, model sha256 and commits
GPU = "L40S"
# Spend guard (PLAN Amendment: stop and ask above $65). Rates read 2026-12-01 (modal billing rates): L40S $1.95/h, 2 cores x
# $0.0473, 32 GiB x $0.008, so $2.30 per hour of this function; $2 for volume storage, egress and CPU functions; 1 h of
# start-ups and model sha256. A [projection] line whose full-run hours put the total over $65 stops the trainer.
RATE_PER_H, FIXED_USD, OVERHEAD_H, CAP_USD = 2.30, 2.0, 1.0, 65.0
WORK_MIN_GIB = 40                                  # Wan staging (10 GB) and the container's own writes
SEG2_MARK = "segment2-spawned"                     # written in OUT before segment 2 is spawned; a rerun segment 1 stops
RUN_MANIFEST = f"{LOGS}/run-manifest-{TAG}.sha256"  # sha256 of every file in OUT but ckpt.pt, for the copy-back

SRC_SHA = {   # the Job's /src pins
    "pretrained_train.py": "75cd623434b2a287bdb8bd395be34d906930f37626567bb5dcbd6ed3d9f9c16c",
    "pretrained_sizing.py": "c14ccec63e66075c561573c315ed11a0abf3ce5e0fabd3751dbb599f64a52bb7",
    "action_expert_init.py": "32e325315b766d601ac0fe60cb79e1c3cbf60caee96cd460682bf63c2431c3cf",
    "proxy_wam.py": "9c21f31d53e314c7ad02ccde49b0df0f705f804fb530557ce440e3df3ade3b5b",
    "diagnostics.py": "7af1f7aa2d595d9e0b7f1fb462f7901c6fa9594d2da7895b0168f0ef3ea2d70d",
    "t5_cache.py": "61181a74af8825eff0e0b8cb3a220f8483d9f1982642cd90b753cb9e5a87d708",
    "setup_env.sh": "880c47cbe741b7fbcd98f44f85e7a1d14747d6c837e0493f4642e5ebbc18ace8",
}
WAN_SHA = {   # the Job's Wan pins
    "diffusion_pytorch_model-00001-of-00003.safetensors": "720b06c4ade5e87c1246bba8ac95b664c638749cd9b102cf84d823bb44c026a1",
    "diffusion_pytorch_model-00003-of-00003.safetensors": "6306f7894c345de9093ad588771c2abfaeb668a81f7a6d9a918bd26ba3568e49",
    "diffusion_pytorch_model.safetensors.index.json": "bfa2337f1163e195d24151a72298daf34a620543898109be47e414c8daa5b3fe",
    "config.json": "d1fea36899d00c2501b836c13ad65af56e2f9529ba622e50886d3f5c3e6c02bc",
}

image = (
    modal.Image.from_registry(IMAGE)
    .add_local_file(LOCAL_SRC / "setup_env.sh", "/root/setup_env.sh", copy=True)
    .run_commands("bash -c 'set -o pipefail; bash /root/setup_env.sh 2>&1 | tee /root/pip-env.log'")
    .env({"PYTHONUNBUFFERED": "1", "PYTHONPATH": SRC, "OMP_NUM_THREADS": "3", "MALLOC_ARENA_MAX": "2",
          "HF_HOME": f"{WORK}/hf", "SRC_GIT_COMMIT": SRC_GIT_COMMIT, "APP_COMMIT": APP_COMMIT})
)
for _f in SRC_SHA:
    image = image.add_local_file(LOCAL_SRC / _f, f"{SRC}/{_f}")

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME)


def _sha256(path, chunk=64 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _check(files, folder, what):
    """sha256 of each file in folder against its pin; returns lines like sha256sum -c."""
    bad, lines = [], []
    for name, want in files.items():
        got = _sha256(Path(folder) / name) if (Path(folder) / name).exists() else "missing"
        lines.append(f"{name}: {'OK' if got == want else 'FAILED ' + got}")
        if got != want:
            bad.append(name)
    if bad:
        raise RuntimeError(f"{what}: sha256 differs from the Job's pins for {bad}")
    return lines


def _read_manifest(path):
    out = {}
    for ln in Path(path).read_text().splitlines():
        if ln.strip():
            sha, rel = ln.split(None, 1)
            out[rel.strip().removeprefix("./")] = sha
    return out


@app.function(image=image, volumes={MOUNT: vol}, cpu=4, memory=4096, timeout=3600)
def verify_data():
    """CPU only. Byte check of the copy: every file under feats/ and wan/ on the volume hashed and compared with the copy
    Job's manifest (same file set, same sha256), and the 4 Wan files against the Job's pins."""
    from concurrent.futures import ThreadPoolExecutor
    want = _read_manifest(MANIFEST_SRC)
    have = sorted(str(p.relative_to(MOUNT)) for top in ("feats", "wan") for p in (Path(MOUNT) / top).rglob("*")
                  if p.is_file())
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        got = dict(zip(have, ex.map(lambda r: _sha256(Path(MOUNT) / r), have)))
    missing = sorted(set(want) - set(got))
    extra = sorted(set(got) - set(want))
    differ = sorted(r for r in set(want) & set(got) if want[r] != got[r])
    (Path(LOGS) / "manifest-modal.sha256").write_text("".join(f"{got[r]}  {r}\n" for r in have))
    rep = {"files_manifest": len(want), "files_volume": len(got), "missing": missing[:50], "n_missing": len(missing),
           "extra": extra[:50], "n_extra": len(extra), "differ": differ[:50], "n_differ": len(differ),
           "bytes_volume": sum((Path(MOUNT) / r).stat().st_size for r in have), "hash_s": round(time.time() - t0, 1),
           "wan_pins": _check(WAN_SHA, WAN_VOL, "Wan files on the volume")}
    rep["ok"] = not (missing or extra or differ)
    (Path(LOGS) / "verify.json").write_text(json.dumps(rep, indent=1))
    vol.commit()
    print(json.dumps(rep, indent=1))
    return rep


@app.function(image=image, volumes={MOUNT: vol}, cpu=2, memory=16384, timeout=1800)
def preflight():
    """CPU only, on the run image: /src pins, Fast-WAM import, the data index for config none, local disk, pip freeze."""
    sys.path.insert(0, SRC)
    rep = {"src": _check(SRC_SHA, SRC, "/src")}
    import proxy_wam as P
    import pretrained_sizing as S
    rep["fastwam_commit"] = S.FASTWAM_COMMIT
    data = P.Data(FEATS, SUITES.split(","), P.config_sources(CONFIG), f"{FEATS}/t5")
    rep["data"] = {"episodes": len(data.episodes), "frames": int(sum(n for _, _, n, _ in data.episodes)),
                   "tasks": len(data.tasks), "in_dim": data.in_dim, "sources": data.sources}
    Path(WORK).mkdir(parents=True, exist_ok=True)
    rep["work_free_gib"] = round(shutil.disk_usage(WORK).free / 2**30, 1)
    rep["pip_freeze"] = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    rep["pip_env_log_tail"] = Path("/root/pip-env.log").read_text()[-3000:]
    print(json.dumps({k: v for k, v in rep.items() if k != "pip_freeze"}, indent=1))
    return rep


def _committer(stop, every=120):
    while not stop.wait(every):
        try:
            vol.commit()
        except Exception as e:      # noqa: BLE001 - a failed periodic commit must not kill the run
            print(f"[modal] periodic volume commit failed: {e!r}", flush=True)


def _host_sampler(stop, pid_box, say, every=60):
    """Host memory and CPU of the trainer process every minute (/proc; the Job read the cgroup)."""
    last = None
    while not stop.wait(every):
        pid = pid_box.get("pid")
        try:
            st = Path(f"/proc/{pid}/status").read_text()
            rss = next(int(ln.split()[1]) for ln in st.splitlines() if ln.startswith("VmRSS:")) / 2**20
            f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            cpu_s = (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
            now = time.time()
            cores = (cpu_s - last[1]) / (now - last[0]) if last else float("nan")
            last = (now, cpu_s)
            say(f"[host] trainer RSS {rss:.2f} GiB, CPU {cores:.2f} cores over the last {every} s")
        except Exception as e:      # noqa: BLE001
            say(f"[host] sample failed: {e!r}")


# max_containers=1: never two trainers on one run folder (a second call waits; launch and resume also refuse when the
# folder's state says the call is not needed). Memory: the Job's 32 GiB request; the limit is 48 GiB, not the Job's 38 GiB,
# because segment 2 loads the 20 GB checkpoint into RAM, untried at full size (review of PR #115); billing follows the
# request or the use, so the higher limit costs nothing unless used.
@app.function(image=image, gpu=GPU, volumes={MOUNT: vol}, cpu=(2.0, 2.4), memory=(32768, 49152),
              timeout=FUNC_TIMEOUT_S, max_containers=1)
def train_segment(segment: int):
    """One L40S. The Job's script steps in Python: pins, card, mode, Wan staging, GPU sampler, the trainer, model sha256."""
    D = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    Path(LOGS).mkdir(parents=True, exist_ok=True)
    logf = open(f"{LOGS}/{TAG}-seg{segment}-{D}.log", "a", buffering=1)
    gpucsv = f"{LOGS}/{TAG}-seg{segment}-gpu-{D}.csv"

    def say(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")

    say(f"=== ACTION FIRST-FRAME MASK TRAINING on Modal (--action-mask first_frame): config {CONFIG} seed {SEED}, "
        f"21,696 steps, segment {segment}, out {OUT}; app commit {APP_COMMIT}")
    say(time.strftime("%a %b %d %H:%M:%S UTC %Y", time.gmtime()))
    say(f"SRC_GIT_COMMIT={SRC_GIT_COMMIT} CONFIG={CONFIG} CFGK={CFGK} SEED={SEED} MICRO_BATCH={MICRO_BATCH} "
        f"TRAIN_TIMEOUT_S={TRAIN_TIMEOUT_S} CKPT_L40S={CKPT_L40S} STOP_AFTER={STOP_AFTER_1 if segment == 1 else None} "
        f"MODAL_TASK_ID={os.environ.get('MODAL_TASK_ID')} MODAL_REGION={os.environ.get('MODAL_REGION')}")
    for ln in _check(SRC_SHA, SRC, "/src"):
        say(ln)
    card = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                          capture_output=True, text=True, check=True).stdout.strip()
    if "L40S" not in card:
        say(f"ABORT: card '{card}' is not an L40S")
        raise RuntimeError("not an L40S")
    say(f"CARD {card} -> --ckpt-every {CKPT_L40S}")
    out = Path(OUT)
    if segment == 1 and (out / SEG2_MARK).exists():
        say(f"STOP: {out / SEG2_MARK} exists, segment 2 was already spawned; this segment-1 call does nothing")
        logf.close()
        vol.commit()
        return {"segment": segment, "mode": "already-chained"}
    if segment == 2 and not (out / "ckpt.pt").exists():
        say("ABORT: segment 2 found no ckpt.pt; nothing moved or written")
        logf.close()
        vol.commit()
        raise RuntimeError("segment 2 without a checkpoint")
    mode = "fresh"
    if (out / "model.pt").exists() and (out / "train.json").exists():
        mode = "complete"
    elif (out / "ckpt.pt").exists():
        mode = "resume"
    elif out.is_dir() and any(out.iterdir()):
        stale = Path(f"{OUT}.stale-{D}")
        say(f"STALE: {OUT} has files but no ckpt.pt; moving it to {stale} (nothing deleted): "
            f"{sorted(p.name for p in out.iterdir())}")
        out.rename(stale)
    say(f"MODE: {mode}")
    if mode != "fresh":
        for p in sorted(out.iterdir()):
            say(f"  {p.name} {p.stat().st_size} bytes, mtime {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(p.stat().st_mtime))}")
    if mode == "complete":
        say(f"=== MODEL {_sha256(out / 'model.pt')}  {out / 'model.pt'}")
        logf.close()
        vol.commit()
        return {"segment": segment, "mode": mode}
    if segment == 1 and mode == "resume":
        say("NOTE: segment 1 found ckpt.pt (a restarted container); it resumes, with --stop-after as before")
    say(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    out.mkdir(parents=True, exist_ok=True)
    Path(WAN).mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(WORK).free / 2**30
    say(f"local disk free on {WORK}: {free:.0f} GiB (need {WORK_MIN_GIB}); nproc {os.cpu_count()}")
    if free < WORK_MIN_GIB:
        say("ABORT: not enough local disk")
        logf.close()
        vol.commit()
        raise RuntimeError("not enough local disk")

    say(f"=== PHASE stage-wan {time.strftime('%H:%M:%S', time.gmtime())}")
    t0 = time.time()
    for f in WAN_SHA:
        shutil.copyfile(f"{WAN_VOL}/{f}", f"{WAN}/{f}")
    for ln in _check(WAN_SHA, WAN, "staged Wan files"):
        say(ln)
    say(f"staging + sha256 took {time.time() - t0:.0f} s")

    common = ["--feats", FEATS, "--suites", SUITES, "--t5", f"{FEATS}/t5", "--config", CONFIG, "--seed", str(SEED),
              "--wan-dir", WAN, "--micro-batch", str(MICRO_BATCH), "--first-batch-report", "--action-mask", "first_frame"]
    extra = ["--stop-after", str(STOP_AFTER_1)] if segment == 1 else []
    cmd = ["timeout", "--kill-after=60", str(TRAIN_TIMEOUT_S), sys.executable, f"{SRC}/pretrained_train.py", *common,
           "--ckpt-every", str(CKPT_L40S), "--out", OUT, *extra]
    say(f"=== PHASE train {time.strftime('%H:%M:%S', time.gmtime())}")
    say("FLAGS: python /src/pretrained_train.py " + " ".join(common) + f" --ckpt-every {CKPT_L40S} --out {OUT}"
        + (" " + " ".join(extra) if extra else "") + f"   (mode {mode}; look for 'resuming from' in the log)")

    stop = threading.Event()
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used", "--format=csv,noheader",
                            "-l", "30"], stdout=subprocess.PIPE, text=True)
    samples = []

    def gpu_reader():
        with open(gpucsv, "a", buffering=1) as g:
            for ln in smi.stdout:
                g.write(ln)
                say("[gpu] " + ln.rstrip())
                try:
                    samples.append(float(ln.split(",")[1].strip().rstrip(" %")))
                except (IndexError, ValueError):
                    pass

    pid_box = {}
    threads = [threading.Thread(target=gpu_reader, daemon=True),
               threading.Thread(target=_committer, args=(stop,), daemon=True),
               threading.Thread(target=_host_sampler, args=(stop, pid_box, say), daemon=True)]
    for th in threads:
        th.start()
    t1 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=SRC)
    pid_box["pid"] = proc.pid           # the timeout process; its child is the trainer
    try:
        kids = Path(f"/proc/{proc.pid}/task/{proc.pid}/children")
        for _ in range(30):
            if kids.exists() and kids.read_text().split():
                pid_box["pid"] = int(kids.read_text().split()[0])
                break
            time.sleep(1)
    except Exception as e:              # noqa: BLE001
        say(f"[host] trainer pid not found ({e!r}); sampling the timeout process")
    over = None
    for line in proc.stdout:
        say(line.rstrip("\n"))
        m = re.search(r"\[projection\] with checkpoint writes:.*?= ([0-9.]+) h; remaining", line) or \
            re.search(r"\[projection\].*?full run of \d+ steps = ([0-9.]+) h", line)
        if m and over is None:
            usd = (float(m.group(1)) + OVERHEAD_H) * RATE_PER_H + FIXED_USD
            say(f"[spend] projection {float(m.group(1)):.2f} h -> about ${usd:.0f} in all (cap ${CAP_USD:.0f})")
            if usd > CAP_USD:
                over = usd
                say(f"ABORT: projected ${usd:.0f} is over the ${CAP_USD:.0f} stop-and-ask line; stopping the trainer")
                proc.terminate()
    rc = proc.wait()
    stop.set()
    smi.terminate()
    say(f"[modal] trainer exit code {rc} after {time.time() - t1:.0f} s")
    if samples:
        say(f"[gpu-summary] train: {len(samples)} samples, mean {sum(samples) / len(samples):.1f}%")

    result = {"segment": segment, "mode": mode, "rc": rc}
    for name in ("config.json", "load.json", "first-batch.json") + tuple(
            p.name for p in sorted(out.glob("config-resume-step*.json"))):
        if (out / name).exists():
            say(f"=== FILE {name} sha256 {_sha256(out / name)} bytes {(out / name).stat().st_size}")
    if rc == 0:
        result["model_sha256"] = _sha256(out / "model.pt")
        files = sorted(p.name for p in out.iterdir() if p.is_file() and p.name != "ckpt.pt"
                       and not p.name.endswith(".tmp") and p.name != SEG2_MARK)
        Path(RUN_MANIFEST).write_text("".join(f"{_sha256(out / f)}  {f}\n" for f in files))
        say(f"[modal] wrote {RUN_MANIFEST} ({len(files)} files)")
    logf.flush()
    vol.commit()
    if rc == 0:   # printed only after the commit, so model.pt is visible outside this container when the marker shows
        say(f"=== MODEL {result['model_sha256']}  {out / 'model.pt'}")
        say("=== done")
    if over is not None:
        say(f"[modal] stopped by the spend guard (projected ${over:.0f}); not chained; stop for the lead")
    elif segment == 1 and rc in (3, 124):
        why = "--stop-after 18200, as planned" if rc == 3 else "the inner time limit (124)"
        say(f"[modal] segment 1 ended by {why}; volume committed; spawning segment 2 (resume from ckpt.pt)")
        (out / SEG2_MARK).write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        vol.commit()
        call = train_segment.spawn(2)
        say(f"[modal] segment 2 call id {call.object_id}")
        result["segment2_call"] = call.object_id
    elif rc != 0:
        say(f"[modal] exit {rc}: not chained; stop for the lead (RUN-modal.md step 10: resume by hand)")
    logf.close()
    vol.commit()
    return result


def _run_files():
    try:
        return {e.path.rsplit("/", 1)[-1] for e in vol.listdir(f"runs/{TAG}")}
    except Exception:       # noqa: BLE001 - not found: nothing there yet
        return set()


@app.local_entrypoint()
def verify():
    print(json.dumps(verify_data.remote(), indent=1))


@app.local_entrypoint()
def check():
    """Runs the preflight; saves pip freeze into results/modal/ (gitignored) for the diff against the Job's."""
    rep = preflight.remote()
    dst = HERE / "results" / "modal"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "preflight-pip-freeze.txt").write_text(rep["pip_freeze"])
    (dst / "preflight.json").write_text(json.dumps({k: v for k, v in rep.items() if k != "pip_freeze"}, indent=1))
    print(f"saved {dst}/preflight.json and preflight-pip-freeze.txt")


@app.local_entrypoint()
def launch():
    """Spawns segment 1 on the DEPLOYED app (modal deploy first), so it runs on without this machine. Refuses
    uncommitted changes in the code the container runs, so the logs name a real commit."""
    if APP_COMMIT.endswith("-dirty"):
        raise SystemExit("commit first: the app or src has uncommitted changes")
    have = _run_files()
    if have:
        raise SystemExit(f"runs/{TAG} on the volume already holds {sorted(have)}; launch is for a fresh run only "
                         f"(a second trainer would share the folder). For segment 2 by hand: modal run modal_app.py::resume")
    f = modal.Function.from_name(APP_NAME, "train_segment")
    call = f.spawn(1)
    print(f"segment 1 spawned on the deployed app {APP_NAME}: call id {call.object_id}; this checkout {APP_COMMIT} "
          f"(must be the deployed commit, RUN-modal.md step 8)")


@app.local_entrypoint()
def resume():
    """Segment 2 by hand (RUN-modal.md step 10), only when the chain did not spawn it: needs ckpt.pt and no model.pt."""
    have = _run_files()
    if "ckpt.pt" not in have or "model.pt" in have:
        raise SystemExit(f"resume needs ckpt.pt and no model.pt in runs/{TAG}; found {sorted(have)}")
    call = modal.Function.from_name(APP_NAME, "train_segment").spawn(2)
    print(f"segment 2 spawned by hand: call id {call.object_id}")
