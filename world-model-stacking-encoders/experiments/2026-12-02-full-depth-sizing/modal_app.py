"""Modal app for the full-depth sizing check (PLAN.md, route A and the inference item, one H200). Steps: RUN.md.

Nothing here runs on import. Each step is a separate `modal run` the experiment session starts after the user's go:
  stage     CPU only: download from Hugging Face `Wan-AI/Wan2.2-TI2V-5B` (Apache-2.0, public, no token) at the pinned
            revision the index, config.json and all three DiT shards, log each file's MB/s, check every size and sha256
            against the pins below, write manifest.json on the volume.
  preflight CPU only, on the run image: imports Fast-WAM and rollout.py, opens the data slice for each config, checks the
            Wan files against the manifest, checks the slice's VAE file against its pin and opens it, loads DINOv3
            OFFLINE from the volume's Hugging Face cache (HF_HOME on the volume, HF_HUB_OFFLINE=1, pinned revision; no
            Hugging Face token goes to Modal), picks the instruction, reports the free local disk.
  run       one H200, 8 CPU cores, 96 GiB memory (the ~72 GB saved state stays in page cache), Modal's default disk
            (it checks >= 160 GiB free at its start), function timeout 2,520 s (42 minutes, the most one container can bill after it starts):
            re-checks the Wan files against the manifest and the VAE file against its pin, then FIRST the
            pretrained_sizing.py launcher (unchanged; route A, keep 0-29, configs none,dinov3, micro-batches
            1,2,4,8,16, seed 0) under the timeout minus 120 s margin, 420 s reserved for inference and its 60 s
            kill-after, THEN full_depth_infer.py (inference cost) under whatever is left minus the margin (at least
            420 s); results and run.log are written to the volume as each process ends and committed every 2 minutes.
  fetch     downloads results/full-depth/<run-id>/ from the volume into this folder's results/<run-id>/, never
            overwriting a file.

Volume `stacking-sizing` layout (mounted at /vol; created 2026-11-14, holds only results/ of the 8-layer check before this):
  data/sizing-slice/{meta,vae,dinov3,t5,models/Wan2.2_VAE.safetensors,slice.json,MANIFEST.sha256}   modal volume put
  hf/hub/models--facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/<DINOV3_REVISION>/{config.json,
      preprocessor_config.json,model.safetensors}                                                     modal volume put
  wan/Wan2.2-TI2V-5B/{config.json, diffusion_pytorch_model.safetensors.index.json, 3 shards, manifest.json}   stage
  results/full-depth/<run-id>/{infer/{rows.jsonl,summary.json}, measure-*.json, load-*.json, sanity-*.json, rows/,
      run.log}   (under full-depth/, so no run id can collide with the 8-layer check's results/run1 on this volume)
"""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal
from modal.volume import FileEntryType

CONTAINER_SRC = Path("/root/src")          # where the image puts the src files (add_local_file below)


def _paths(here, local):
    """(src folder, requirements.txt) for this module's folder. On the user's machine they sit two levels up in the
    repo; inside the container Modal mounts this file at /root/modal_app.py (no repo above it), so the src folder is
    the image's /root/src and requirements.txt is not needed (the image is never rebuilt there)."""
    if not local:
        return CONTAINER_SRC, None
    root = Path(here).parents[1]
    return root / "src", root / "experiments" / "2026-10-27-proxy-calibration" / "requirements.txt"


HERE = Path(__file__).resolve().parent
SRC, REQS = _paths(HERE, modal.is_local())

VOLUME_NAME = "stacking-sizing"
MOUNT = "/vol"
SLICE_DIR = f"{MOUNT}/data/sizing-slice"
VAE_PATH = f"{SLICE_DIR}/models/Wan2.2_VAE.safetensors"
HF_HOME = f"{MOUNT}/hf"
WAN_REPO = "Wan-AI/Wan2.2-TI2V-5B"
WAN_REVISION = "921dbaf3f1674a56f47e83fb80a34bac8a8f203e"     # PLAN "Weights"; 2026-11-12 results/wan22-dit-download.log
WAN_DIR = f"{MOUNT}/wan/Wan2.2-TI2V-5B"
DINOV3_ID = "facebook/dinov3-vitl16-pretrain-lvd1689m"
DINOV3_REVISION = "ea8dc2863c51be0a264bab82070e3e8836b02d51"   # src/extract_features.py REVISIONS["dinov3"]
DINOV3_DIR = f"{HF_HOME}/hub/models--facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/{DINOV3_REVISION}"
# (bytes, sha256) of the snapshot's model.safetensors: the sha256 is its Hugging Face blob name in the Mac's cache
# (~/.cache/huggingface/hub/models--facebook--dinov3-vitl16-pretrain-lvd1689m/blobs/, read 2026-12-02), size by stat
DINOV3_WEIGHTS_PIN = (1_212_559_808, "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179")
RESULTS = "results/full-depth"            # on the volume (this check's own folder; the 8-layer check used results/)
LOCAL_RESULTS = "results"                 # under this folder locally
STATE_DIR = "/tmp/sizing-state"           # container-local disk for the saved model + AdamW state
KEEP = "0-29"                             # all 30 blocks (PLAN Question)
KEEP_TAG = "all 30 (PI suggestion 2026-12-02)"
CONFIGS = "none,dinov3"
MS = "1,2,4,8,16"                         # PLAN "Measurements": micro-batch sweep 1, 2, 4, 8, 16
GPU = "H200"
GPU_CPU = 8                               # as the 8-layer check (cpu=8), so step times compare
GPU_MEMORY_MIB = 98304                    # 96 GiB, so the ~72 GB saved state stays in page cache between processes
EPHEMERAL_DISK_MIB = None                 # Modal default disk: the server refused 204800 MiB on 2026-12-03 ("must be between
                                          # 524288 and 3145728 MiB"); the 8-layer containers had 512 GiB free by default
OUTER_TIMEOUT_S = 2520                    # Modal function timeout on the GPU function: one container is <= 42 minutes
MARGIN_S = 120                            # kept back at the end: the inference timeout's kill-after and the final commit
INFER_RESERVE_S = 420                     # reserved for the inference step, which runs after training
TRAIN_KILL_AFTER_S = 60                   # training's timeout --kill-after, also kept out of its limit
INFER_KILL_AFTER_S = 30
STAGE_TIMEOUT_S = 900                     # CPU staging (RUN.md: the three containers together stay inside 80 minutes)
CHECK_TIMEOUT_S = 600                     # CPU preflight
STATE_DISK_MIN_GIB = 160                  # ~6B params x 12 bytes (fp32 weights + 2 AdamW moments) ~ 72 GB, x 2 margin

# Fast-WAM 7faa711 (MIT), the same pinned tarball and sha256 as the proxy Jobs' pip freeze
# (experiments/2026-10-27-proxy-calibration/results/logs/*.log) and src/setup_env.sh
FASTWAM_URL = ("https://github.com/yuantianyuan01/FastWAM/archive/7faa71108368fbb3b6885649f112af607427a2d4.tar.gz"
               "#sha256=43102a7c1d207f0a4a691991b6562d8b2dcfbc09b6b22b5a52ecc7c6b6f81520")
INDEX = "diffusion_pytorch_model.safetensors.index.json"
# (bytes, sha256) of every Wan file. Shards 1 and 3, index and config: the pins of
# experiments/2026-11-30-action-first-frame-mask/jobs/job-vast-copy-up.yaml (the train Job's pins). Shard 2: the
# 2026-11-12 download log (experiments/2026-11-12-pretrained-start-sizing/results/wan22-dit-download.log, "matches
# published"). Sizes from the same log.
WAN_PINS = {
    "diffusion_pytorch_model-00001-of-00003.safetensors":
        (9_825_014_472, "720b06c4ade5e87c1246bba8ac95b664c638749cd9b102cf84d823bb44c026a1"),
    "diffusion_pytorch_model-00002-of-00003.safetensors":
        (9_995_661_736, "09ec5ef720d8396f6cfa51fbdcbdb2327e37722afd6e89fd38f1e7e5e782c283"),
    "diffusion_pytorch_model-00003-of-00003.safetensors":
        (178_558_176, "6306f7894c345de9093ad588771c2abfaeb668a81f7a6d9a918bd26ba3568e49"),
    INDEX: (72_865, "bfa2337f1163e195d24151a72298daf34a620543898109be47e414c8daa5b3fe"),
    "config.json": (251, "d1fea36899d00c2501b836c13ad65af56e2f9529ba622e50886d3f5c3e6c02bc"),
}
# Wan 2.2 VAE, the proxy round's pin (experiments/2026-10-27-proxy-calibration/jobs/job-download.yaml; size from
# results/logs/stacking-encoders-proxy-download.log)
VAE_PIN = (1_409_401_152, "0e913a2ca571c75fcb63385a8edadcca73454af5842596cb1ad11e4142590996")
SRC_FILES = ("pretrained_sizing.py", "proxy_wam.py", "diagnostics.py", "t5_cache.py", "rollout.py", "lp_eval.py",
             "extract_features.py", "extract_fastwam.py", "fastwam_data.py", "full_depth_infer.py")


def _pins():
    """Pins from the proxy's requirements.txt (one source of truth; transformers 4.57.6 as src/setup_env.sh, which the
    eval Jobs' environment is built from), split into the torch wheels (CUDA 12.8 build, as Fast-WAM pins) and the rest.
    Read only on the user's machine; the container never rebuilds the image."""
    if not modal.is_local():
        return [], []
    lines = [ln.strip() for ln in REQS.read_text().splitlines()]
    pins = [ln for ln in lines if ln and not ln.startswith("#")]
    torch_pins = [p for p in pins if p.split("==")[0] in ("torch", "torchvision")]
    return torch_pins, [p for p in pins if p not in torch_pins]


TORCH_PINS, OTHER_PINS = _pins()

run_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(*TORCH_PINS, index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(*OTHER_PINS)
    .pip_install(FASTWAM_URL, extra_options="--no-deps")
    # DINOv3 only from the volume's cache, never from the network (no token on Modal)
    .env({"PYTHONUNBUFFERED": "1", "HF_HOME": HF_HOME, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
)
for _f in SRC_FILES:
    run_image = run_image.add_local_file(SRC / _f, f"{CONTAINER_SRC}/{_f}")

hf_image = modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub==0.36.2")  # requirements.txt pin

app = modal.App("stacking-encoders-full-depth-sizing")
vol = modal.Volume.from_name(VOLUME_NAME)      # exists since 2026-11-14 (RUN.md step 2); never created implicitly


def _sha256(path, chunk=64 << 20):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


@app.function(image=hf_image, volumes={MOUNT: vol}, cpu=2, memory=4096, timeout=STAGE_TIMEOUT_S)
def stage_weights():
    """CPU only. Download the Wan files at WAN_REVISION into the volume, log MB/s, check size and sha256 against
    WAN_PINS, write manifest.json. Raises on any mismatch (and writes no manifest)."""
    from huggingface_hub import hf_hub_download
    dst = Path(WAN_DIR)
    dst.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    files, bad = {}, []
    for f, (size, sha) in WAN_PINS.items():
        t = time.time()
        hf_hub_download(WAN_REPO, f, revision=WAN_REVISION, local_dir=dst)
        dt = time.time() - t
        got = (dst / f).stat().st_size
        print(f"downloaded {f}: {got} bytes in {dt:.1f} s = {got / 1e6 / max(dt, 1e-9):.1f} MB/s", flush=True)
        t = time.time()
        h = _sha256(dst / f)
        ok = got == size and h == sha
        print(f"{'ok' if ok else 'MISMATCH'} {f} {got} {h} (pin {size} {sha}; hashed in {time.time() - t:.1f} s)",
              flush=True)
        files[f] = {"bytes": got, "sha256": h, "download_s": dt, "download_mb_per_s": got / 1e6 / max(dt, 1e-9),
                    "matches_pin": ok}
        if not ok:
            bad.append(f)
    total = sum(v["bytes"] for v in files.values())
    dl = sum(v["download_s"] for v in files.values())
    print(f"all files: {total} bytes, download {dl:.0f} s = {total / 1e6 / max(dl, 1e-9):.1f} MB/s, "
          f"stage total {time.time() - t_all:.0f} s", flush=True)
    if bad:
        vol.commit()
        raise RuntimeError(f"size or sha256 differs from the pins: {bad} (no manifest written)")
    manifest = {"repo": WAN_REPO, "revision": WAN_REVISION, "license": "apache-2.0", "files": files,
                "pins": "every file's size and sha256 equal WAN_PINS in modal_app.py", "staged_unix": time.time(),
                "download_s": dl, "download_mb_per_s": total / 1e6 / max(dl, 1e-9)}
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=1))
    vol.commit()
    return manifest


def _check_manifest():
    wan = Path(WAN_DIR)
    manifest = json.loads((wan / "manifest.json").read_text())
    if manifest["revision"] != WAN_REVISION:
        raise RuntimeError(f"manifest revision {manifest['revision']} is not {WAN_REVISION}")
    out = {}
    for f, (size, sha) in WAN_PINS.items():
        p = wan / f
        e = manifest["files"].get(f, {})
        out[f] = p.exists() and p.stat().st_size == size and e.get("sha256") == sha
    if not all(out.values()):
        raise RuntimeError(f"Wan files missing or not as pinned: {[f for f, ok in out.items() if not ok]}")
    return manifest


def _check_vae():
    """The slice's VAE file has the pinned size and sha256 (raises otherwise). Returns the seconds the hash took."""
    vae, t = Path(VAE_PATH), time.time()
    if not (vae.exists() and vae.stat().st_size == VAE_PIN[0] and _sha256(vae) == VAE_PIN[1]):
        raise RuntimeError(f"{VAE_PATH} missing or not the pinned file {VAE_PIN}")
    return time.time() - t


@app.function(image=run_image, volumes={MOUNT: vol}, cpu=4, memory=32768, timeout=CHECK_TIMEOUT_S)
def preflight(configs: str = CONFIGS):
    """CPU only, on the run image. Fails on anything the GPU run would need and does not have."""
    import shutil
    sys.path.insert(0, str(CONTAINER_SRC))
    import torch
    import full_depth_infer as FDI
    import pretrained_sizing as S
    import rollout  # noqa: F401 - the import chain the inference step needs (lp_eval, proxy_wam, PIL)
    from extract_fastwam import load_vae
    from extract_features import REVISIONS, load_dinov3
    report = {"fastwam_commit": S.FASTWAM_COMMIT, "torch": torch.__version__, "hf_home": os.environ.get("HF_HOME"),
              "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE")}
    import transformers
    report["transformers"] = transformers.__version__
    manifest = _check_manifest()
    report["wan"] = {"revision": manifest["revision"], "files": sorted(manifest["files"]), "pins": "all match"}
    for c in configs.split(","):
        data, suites = S.load_data(SLICE_DIR, c)
        report[c] = {"suites": suites, "episodes": len(data.episodes),
                     "frames": int(sum(n for _, _, n, _ in data.episodes)), "dims": data.dims, "tasks": len(data.tasks)}
    report["vae_file"] = {"path": VAE_PATH, "hash_s": _check_vae(), "matches_pin": True}
    v = load_vae(VAE_PATH, "cpu", torch.bfloat16)
    report["vae_file"]["opened"] = f"z_dim {v.model.z_dim}, upsampling {v.upsampling_factor}"
    del v
    if REVISIONS["dinov3"] != DINOV3_REVISION:
        raise RuntimeError(f"extract_features pins DINOv3 {REVISIONS['dinov3']}, this app {DINOV3_REVISION}")
    w = Path(DINOV3_DIR) / "model.safetensors"
    t = time.time()
    if not (w.exists() and w.stat().st_size == DINOV3_WEIGHTS_PIN[0] and _sha256(w) == DINOV3_WEIGHTS_PIN[1]):
        raise RuntimeError(f"{w} missing or not the pinned file {DINOV3_WEIGHTS_PIN}")
    report["dinov3_weights_file"] = {"path": str(w), "matches_pin": True, "hash_s": time.time() - t}
    enc = load_dinov3("cpu", torch.float32)
    import numpy as np
    _, tok = enc.encode(np.zeros((1, 224, 224, 3), np.uint8))
    report["dinov3"] = {"loaded_commit": enc.loaded_commit, "grid_shape": list(tok.shape), "offline": True}
    if enc.loaded_commit != DINOV3_REVISION or tuple(tok.shape) != (1, 14, 14, FDI.SOURCE_DIMS["dinov3"]):
        raise RuntimeError(f"DINOv3 loaded {enc.loaded_commit} with grid {tuple(tok.shape)}")
    del enc
    report["instruction"] = FDI.pick_instruction(SLICE_DIR, f"{SLICE_DIR}/t5")
    Path(STATE_DIR).mkdir(parents=True, exist_ok=True)
    report["local_disk_free_gib"] = shutil.disk_usage(STATE_DIR).free / 2**30
    report["local_disk_note"] = (f"this CPU container's disk; the GPU function uses Modal's default disk and "
                                 f"checks >= {STATE_DISK_MIN_GIB} GiB at its start")
    print(json.dumps(report, indent=1))
    return report


def _committer(stop, every=120):
    while not stop.wait(every):
        try:
            vol.commit()
        except Exception as e:          # noqa: BLE001 - a failed periodic commit must not kill the run
            print(f"[modal] periodic volume commit failed: {e!r}", flush=True)


def _stream(cmd, log, env):
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(CONTAINER_SRC),
                            env=env)
    for line in proc.stdout:
        print(line, end="", flush=True)
        log.write(line)
    return proc.wait()


@app.function(image=run_image, gpu=GPU, volumes={MOUNT: vol}, cpu=GPU_CPU, memory=GPU_MEMORY_MIB,
              ephemeral_disk=EPHEMERAL_DISK_MIB, timeout=OUTER_TIMEOUT_S)
def run_sizing(run_id: str, repo_commit: str, configs: str = CONFIGS):
    """One H200: the route A training measurement, then the inference measurement, results/full-depth/<run_id>/ on
    the volume. Training gets the function timeout minus the margin and the inference reserve; inference the rest."""
    import shutil
    t_start = time.time()
    out = Path(MOUNT) / RESULTS / run_id
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already holds results; use a new run id (never overwrite results)")
    out.mkdir(parents=True, exist_ok=True)
    Path(STATE_DIR).mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(STATE_DIR).free / 2**30
    log = open(out / "run.log", "w", buffering=1)

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")

    say(f"[modal] run {run_id} repo {repo_commit} configs {configs} keep {KEEP} start "
        f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    say(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    say(f"[modal] local disk free for the saved state: {free:.0f} GiB")
    if free < STATE_DISK_MIN_GIB:
        say(f"[modal] stopping: needs >= {STATE_DISK_MIN_GIB} GiB")
        log.close()
        vol.commit()
        raise RuntimeError("not enough local disk for the saved state")
    try:
        manifest = _check_manifest()
        say(f"[modal] Wan files match the manifest and pins (revision {manifest['revision']})")
        say(f"[modal] VAE file matches its pin (hashed in {_check_vae():.0f}s)")
    except Exception as e:
        say(f"[modal] stopping before any measurement: {e}")
        log.close()
        vol.commit()
        raise
    env = {**os.environ, "SRC_GIT_COMMIT": repo_commit}
    stop = threading.Event()
    th = threading.Thread(target=_committer, args=(stop,), daemon=True)
    th.start()

    # training first (the main measurement, and the one that needs the most time), under the function timeout minus
    # the margin, the time reserved for inference and the training timeout's own kill-after
    used = time.time() - t_start
    train_s = int(OUTER_TIMEOUT_S - used - MARGIN_S - INFER_RESERVE_S - TRAIN_KILL_AFTER_S)
    say(f"[modal] training launcher limit {train_s}s (function timeout {OUTER_TIMEOUT_S}s minus {used:.0f}s used, "
        f"{MARGIN_S}s margin, {INFER_RESERVE_S}s reserved for inference, {TRAIN_KILL_AFTER_S}s kill-after)")
    cmd = ["timeout", "--signal=TERM", f"--kill-after={TRAIN_KILL_AFTER_S}", str(train_s), sys.executable,
           str(CONTAINER_SRC / "pretrained_sizing.py"), "launch", "--feats", SLICE_DIR, "--wan-dir", WAN_DIR,
           "--configs", configs, "--keep", KEEP, "--keep-tag", KEEP_TAG, "--ms", MS, "--out", str(out),
           "--state-dir", STATE_DIR, "--device", "cuda", "--seed", "0"]
    say("[modal] " + " ".join(cmd))
    t0 = time.time()
    rc = _stream(cmd, log, env)
    say(f"[modal] training launcher exit code {rc}{' (its time limit)' if rc == 124 else ''} after "
        f"{time.time() - t0:.0f}s")
    vol.commit()

    # then inference, with whatever is left (at least INFER_RESERVE_S, since training ended by its limit + kill-after)
    used = time.time() - t_start
    infer_s = int(OUTER_TIMEOUT_S - used - MARGIN_S)
    say(f"[modal] inference step limit {infer_s}s (function timeout {OUTER_TIMEOUT_S}s minus {used:.0f}s used, "
        f"{MARGIN_S}s margin)")
    cmd = ["timeout", "--signal=TERM", f"--kill-after={INFER_KILL_AFTER_S}", str(infer_s), sys.executable,
           str(CONTAINER_SRC / "full_depth_infer.py"), "launch", "--slice", SLICE_DIR, "--vae-path", VAE_PATH,
           "--configs", configs, "--out", str(out / "infer"), "--device", "cuda", "--seed", "0"]
    say("[modal] " + " ".join(cmd))
    t0 = time.time()
    rc_infer = _stream(cmd, log, env)
    stop.set()
    say(f"[modal] inference step exit code {rc_infer}{' (its time limit)' if rc_infer == 124 else ''} after "
        f"{time.time() - t0:.0f}s")
    log.close()
    vol.commit()
    return {"infer": rc_infer, "train": rc}


def _git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=HERE).stdout.strip()


@app.local_entrypoint()
def stage():
    print(json.dumps(stage_weights.remote(), indent=1))


@app.local_entrypoint()
def check(configs: str = CONFIGS):
    preflight.remote(configs)


def _has_results(run_id):
    try:
        return any(True for _ in vol.iterdir(f"{RESULTS}/{run_id}"))
    except Exception:       # noqa: BLE001 - a missing folder is "no results"
        return False


@app.local_entrypoint()
def run(run_id: str, configs: str = CONFIGS):
    """Refuses uncommitted changes in the code the container runs (so results name a real commit) and a run id that
    already has results on the volume (the GPU function refuses it too)."""
    dirty = _git("status", "--porcelain", "--", str(SRC), str(HERE / "modal_app.py"))
    if dirty:
        raise SystemExit(f"commit these first, the results must name the code's commit:\n{dirty}")
    if _has_results(run_id):
        raise SystemExit(f"{RESULTS}/{run_id} already exists on the volume; use a new run id (never overwrite)")
    commit = _git("rev-parse", "HEAD")
    rc = run_sizing.remote(run_id, commit, configs)
    print(f"run_sizing returned {rc}")
    _fetch(run_id)


@app.local_entrypoint()
def fetch(run_id: str):
    """Download results/full-depth/<run_id>/ from the volume into this folder's results/<run_id>/; files that already
    exist locally are kept. Run from the main checkout, never a worktree (git worktree remove deletes ignored files)."""
    _fetch(run_id)


def _fetch(run_id):
    base = f"{RESULTS}/{run_id}"
    n = 0
    for e in vol.iterdir(base, recursive=True):
        if e.type != FileEntryType.FILE:
            continue
        dst = HERE / LOCAL_RESULTS / run_id / Path(e.path).relative_to(base)
        if dst.exists():
            print(f"kept existing {dst} (not overwritten)")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "wb") as f:
            for chunk in vol.read_file(e.path):
                f.write(chunk)
        n += 1
    print(f"fetched {n} files into {HERE / LOCAL_RESULTS / run_id}")
