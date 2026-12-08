"""Download the Wan 2.2 TI2V-5B DiT files from Hugging Face onto the rented machine at the pinned revision and check each
file's size and sha256 against the pins (RUN-vast-16.md section 7). The pins are ../modal_app.py's WAN_PINS (fd-run1's
staging), copied here so this script needs only huggingface_hub; test_fd16_vast.py checks that both are equal.

usage:  python stage_wan.py --out /root/wan/Wan2.2-TI2V-5B                 download every file, then check
        python stage_wan.py --out /root/wan/Wan2.2-TI2V-5B --check-only    check the files already there
        FD16_DRY_RUN=1 python stage_wan.py --out DIR --check-only --test-pins FILE   (Mac dry run ONLY)
Each file's MB/s and hash time are printed. Exit 0 only if every file matches, and then <out>/manifest.json is written;
any mismatch or missing file: exit 13 and no manifest. Wan-AI/Wan2.2-TI2V-5B is public (Apache-2.0): no token.
--test-pins (the Mac dry run of fd16_measure.sh, with a tiny fake checkpoint) is refused (exit 2) unless ALL hold: the
environment has FD16_DRY_RUN=1, --check-only is given, and the file is JSON {"test_only": true, "pins": {name: [bytes,
sha256]}}. Without --test-pins only WAN_PINS is ever used.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

WAN_REPO = "Wan-AI/Wan2.2-TI2V-5B"
WAN_REVISION = "921dbaf3f1674a56f47e83fb80a34bac8a8f203e"
INDEX = "diffusion_pytorch_model.safetensors.index.json"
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


def sha256(path, chunk=64 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def check(out, pins=None, log=print):
    """{file: {bytes, sha256, matches_pin}} for every pinned file in out (a missing file: bytes None, no match)."""
    res = {}
    for f, (size, sha) in (pins or WAN_PINS).items():
        p = Path(out) / f
        if not p.exists():
            res[f] = {"bytes": None, "sha256": None, "matches_pin": False}
            log(f"MISSING {f}")
            continue
        t = time.time()
        got, h = p.stat().st_size, sha256(p)
        ok = got == size and h == sha
        res[f] = {"bytes": got, "sha256": h, "matches_pin": ok, "hash_s": time.time() - t}
        log(f"{'ok' if ok else 'MISMATCH'} {f} {got} {h} (pin {size} {sha}; hashed in {res[f]['hash_s']:.1f} s)")
    return res


def download(out, pins=None, log=print):
    from huggingface_hub import hf_hub_download
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for f in (pins or WAN_PINS):
        t = time.time()
        hf_hub_download(WAN_REPO, f, revision=WAN_REVISION, local_dir=out)
        dt = time.time() - t
        got = (out / f).stat().st_size
        stats[f] = {"download_s": dt, "download_mb_per_s": got / 1e6 / max(dt, 1e-9)}
        log(f"downloaded {f}: {got} bytes in {dt:.1f} s = {stats[f]['download_mb_per_s']:.1f} MB/s")
    return stats


def main(argv=None, pins=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True, help="folder for the Wan files")
    p.add_argument("--check-only", action="store_true", help="only check the files already in --out")
    p.add_argument("--test-pins", default=None, help="Mac dry run only (see the module docstring)")
    a = p.parse_args(argv)
    if a.test_pins:
        if os.environ.get("FD16_DRY_RUN") != "1" or not a.check_only:
            print("REFUSED: --test-pins needs FD16_DRY_RUN=1 and --check-only (a dry run only)")
            return 2
        tp = json.loads(Path(a.test_pins).read_text())
        if tp.get("test_only") is not True or not isinstance(tp.get("pins"), dict):
            print('REFUSED: --test-pins file must be {"test_only": true, "pins": {...}}')
            return 2
        pins = {k: tuple(v) for k, v in tp["pins"].items()}
        print(f"DRY RUN: checking against the test-only pins of {a.test_pins}, not WAN_PINS")
    t0 = time.time()
    dl = {} if a.check_only else download(a.out, pins)
    res = check(a.out, pins)
    bad = [f for f, r in res.items() if not r["matches_pin"]]
    if bad:
        print(f"ABORT: size or sha256 differs from the pins or the file is missing: {bad} (no manifest written)")
        return 13
    for f, s in dl.items():
        res[f].update(s)
    total = sum(r["bytes"] for r in res.values())
    dls = sum(s["download_s"] for s in dl.values())
    man = {"repo": WAN_REPO, "revision": WAN_REVISION, "license": "apache-2.0", "files": res,
           "pins": "every file's size and sha256 equal WAN_PINS (stage_wan.py = modal_app.py)", "checked_unix": time.time()}
    if dl:
        man.update(download_s=dls, download_mb_per_s=total / 1e6 / max(dls, 1e-9))
    if not a.check_only:
        (Path(a.out) / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"all {len(res)} files match the pins: {total} bytes"
          + (f", download {dls:.0f} s = {total / 1e6 / max(dls, 1e-9):.1f} MB/s" if dl else "")
          + f", {time.time() - t0:.0f} s in all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
