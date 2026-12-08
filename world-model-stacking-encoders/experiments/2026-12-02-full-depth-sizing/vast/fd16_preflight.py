"""Preflight on the rented machine before the measurement (RUN-vast-16.md section 9; the Vast form of ../modal_app.py's
preflight, without Modal). Fails (exit 1, the reason printed) on anything the measurement needs and does not have:
  - the slice's VAE file (models/Wan2.2_VAE.safetensors) against its pin (the proxy round's, = modal_app.VAE_PIN);
  - the DINOv3 weights file in HF_HOME against its pin (= modal_app.DINOV3_WEIGHTS_PIN), then DINOv3 loaded OFFLINE
    (HF_HUB_OFFLINE=1) at the pinned revision, grid (1, 14, 14, 1024);
  - for each config: the slice opens (proxy_wam.Data through pretrained_sizing.load_data), its suites, episodes, frames,
    dims and tasks; the Wan 2.2 VAE opens; the instruction the inference step will use;
  - host memory: the smaller of /proc/meminfo MemTotal and the container's cgroup limit (v2 memory.max, else v1
    memory.limit_in_bytes) at least --min-ram-gib (96). Source: no run of this harness measured host memory (no RSS
    figure in this folder's LOG, the 8-layer LOG, or either results folder; checked 2026-12-08). What is known is
    what the runs completed in: the 8-layer check in a 48 GiB Modal container (2026-11-12-pretrained-start-sizing/
    modal_app.py, memory=49152) and fd-run1, 30 layers, in 96 GiB (../modal_app.py GPU_MEMORY_MIB = 98304, "so the
    ~72 GB saved state stays in page cache"), neither killed. 16 layers sits between them, but this run also writes
    the checkpoint (model plus both AdamW moments) with torch.save, which neither run did; so the floor is fd-run1's
    96 GiB, the largest size known to have worked (that 96 GiB is enough here is speculative). This check runs only
    after the rental; the offer search (RUN-vast-16.md section 2) applies the same floor before it;
  - free disk under --fd (the saved state, the checkpoint and model.pt of the check, speculative about 91 GB in all at
    16 layers from the PLAN's predictions): at least --min-free-gib (120).
Writes the report as JSON to --out. The pins are copied from ../modal_app.py; test_fd16_vast.py checks they are equal.

usage: python fd16_preflight.py --src /root/fd16/src --slice /root/data/sizing-slice --fd /root/fd16 --out <file>
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

DINOV3_REVISION = "ea8dc2863c51be0a264bab82070e3e8836b02d51"
DINOV3_SNAPSHOT = "hub/models--facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/" + DINOV3_REVISION
DINOV3_WEIGHTS_PIN = (1_212_559_808, "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179")
VAE_PIN = (1_409_401_152, "0e913a2ca571c75fcb63385a8edadcca73454af5842596cb1ad11e4142590996")


def sha256(path, chunk=64 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def pinned(path, pin):
    p = Path(path)
    t = time.time()
    ok = p.exists() and p.stat().st_size == pin[0] and sha256(p) == pin[1]
    if not ok:
        raise RuntimeError(f"{p} missing or not the pinned file {pin}")
    return {"path": str(p), "matches_pin": True, "hash_s": time.time() - t}


MIN_RAM_GIB = 96.0      # fd-run1's container memory (../modal_app.py GPU_MEMORY_MIB = 98304); see the docstring


def host_ram_gib(meminfo="/proc/meminfo", cgroups=("/sys/fs/cgroup/memory.max",
                                                   "/sys/fs/cgroup/memory/memory.limit_in_bytes")):
    """GiB of memory this container can use: min(MemTotal, the first numeric cgroup limit found). None if MemTotal
    cannot be read (then the preflight refuses)."""
    try:
        kib = next(int(l.split()[1]) for l in Path(meminfo).read_text().splitlines() if l.startswith("MemTotal:"))
    except (OSError, StopIteration, ValueError, IndexError):
        return None, {}
    seen = {"memtotal_gib": kib / 2**20}
    lim = kib * 1024
    for c in cgroups:
        try:
            v = Path(c).read_text().strip()
        except OSError:
            continue
        seen[c] = v
        if v.isdigit():
            lim = min(lim, int(v))
            break
    return lim / 2**30, seen


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="the repo's src files (pretrained_sizing.py, rollout.py, ...)")
    ap.add_argument("--slice", required=True, help="the data slice (meta, vae, dinov3, t5, models/, MANIFEST.sha256)")
    ap.add_argument("--fd", required=True, help="the check's own folder on the machine's disk")
    ap.add_argument("--out", required=True, help="JSON report")
    ap.add_argument("--configs", default="none,dinov3")
    ap.add_argument("--min-free-gib", type=float, default=120.0)
    ap.add_argument("--min-ram-gib", type=float, default=MIN_RAM_GIB)
    a = ap.parse_args(argv)
    ram, seen = host_ram_gib()
    if ram is None or ram < a.min_ram_gib:
        raise RuntimeError(f"host memory {ram} GiB ({seen}) under the {a.min_ram_gib:.0f} GiB floor")
    sys.path.insert(0, str(Path(a.src).resolve()))
    import numpy as np
    import torch
    import full_depth_infer as FDI
    import pretrained_sizing as S
    import rollout  # noqa: F401 - the import chain the inference step needs (lp_eval, proxy_wam, PIL)
    import transformers
    from extract_fastwam import load_vae
    from extract_features import REVISIONS, load_dinov3
    hf_home = os.environ.get("HF_HOME")
    rep = {"torch": str(torch.__version__), "cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
           "transformers": transformers.__version__, "fastwam_commit": S.FASTWAM_COMMIT, "hf_home": hf_home,
           "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"), "src_git_commit": os.environ.get("SRC_GIT_COMMIT"),
           "host_ram_gib": ram, "host_ram_read": seen, "min_ram_gib": a.min_ram_gib}
    if rep["hf_hub_offline"] != "1" or not hf_home:
        raise RuntimeError("HF_HOME must be set and HF_HUB_OFFLINE=1 (DINOv3 only from the copied snapshot)")
    for c in a.configs.split(","):
        data, suites = S.load_data(a.slice, c)
        rep[c] = {"suites": suites, "episodes": len(data.episodes),
                  "frames": int(sum(n for _, _, n, _ in data.episodes)), "dims": data.dims, "tasks": len(data.tasks)}
    vae = Path(a.slice) / "models" / "Wan2.2_VAE.safetensors"
    rep["vae_file"] = pinned(vae, VAE_PIN)
    v = load_vae(str(vae), "cpu", torch.bfloat16)
    rep["vae_file"]["opened"] = f"z_dim {v.model.z_dim}, upsampling {v.upsampling_factor}"
    del v
    if REVISIONS["dinov3"] != DINOV3_REVISION:
        raise RuntimeError(f"extract_features pins DINOv3 {REVISIONS['dinov3']}, this check {DINOV3_REVISION}")
    rep["dinov3_weights_file"] = pinned(Path(hf_home) / DINOV3_SNAPSHOT / "model.safetensors", DINOV3_WEIGHTS_PIN)
    enc = load_dinov3("cpu", torch.float32)
    _, tok = enc.encode(np.zeros((1, 224, 224, 3), np.uint8))
    rep["dinov3"] = {"loaded_commit": enc.loaded_commit, "grid_shape": list(tok.shape), "offline": True}
    if enc.loaded_commit != DINOV3_REVISION or tuple(tok.shape) != (1, 14, 14, FDI.SOURCE_DIMS["dinov3"]):
        raise RuntimeError(f"DINOv3 loaded {enc.loaded_commit} with grid {tuple(tok.shape)}")
    del enc
    rep["instruction"] = FDI.pick_instruction(a.slice, str(Path(a.slice) / "t5"))
    free = shutil.disk_usage(a.fd).free / 2**30
    rep["disk_free_gib"] = free
    if free < a.min_free_gib:
        raise RuntimeError(f"{free:.0f} GiB free under {a.fd}, needs {a.min_free_gib:.0f}")
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    print("PREFLIGHT PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
