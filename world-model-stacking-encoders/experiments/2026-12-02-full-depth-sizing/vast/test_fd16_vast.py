"""Mac checks for the 16-layer sizing check's Vast helpers and Nautilus YAMLs (RUN-vast-16.md, section 13, the dry-run
table). Standard library and PyYAML only (no torch, no Fast-WAM). Run: /opt/homebrew/bin/python3.11 test_fd16_vast.py

1. The pins in stage_wan.py and fd16_preflight.py equal ../modal_app.py's (WAN_PINS, WAN_REVISION, VAE_PIN,
   DINOV3_WEIGHTS_PIN, DINOV3_REVISION), read from modal_app.py's source without importing modal.
2. stage_wan.py --check-only: a folder whose files match the pins passes and writes no manifest; a changed byte, a
   missing file and the real pins on an empty folder each end in exit 13.
3. fd16_timer.sh against a fake clock: bad arguments refused (exit 2); a hard stop already past refused; soft stop by
   time ends the measurement's process tree and writes SOFT_STOP; soft stop by dollars (time under 2.5 h, received bytes
   pushing the total to $4); hard stop by time calls the stop command, retries it after a failure, writes HARD_STOP and
   exits; hard stop by dollars.
4. fd16_measure.sh's control flow with PY=echo (each python step prints its own command line): the training and
   inference command lines carry every option the run sheet names; exit codes, RESULTS.sha256 and MEASURE_DONE are
   written; an existing results folder is refused (exit 10); a slice that differs from its MANIFEST stops before any
   step (exit 13). A sha256sum wrapper over shasum stands in for GNU sha256sum on the Mac only.
5. Every shell script passes bash -n; each YAML parses, is the kind its name says, has no sleep, no tolerations, no
   priorityClassName, limits within 20% of requests, and its embedded script passes bash -n; the push YAMLs carry the
   FILL_AT_SUBMIT placeholders and the one-off Secret's name.
"""

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import stage_wan  # noqa: E402

SH = ["fd16_lib.sh", "fd16_timer.sh", "fd16_setup.sh", "fd16_measure.sh"]
YAMLS = {"job-fd16-slice.yaml": "Job", "job-fd16-push.yaml": "Job", "pod-fd16-push.yaml": "Pod"}


def module_constants(path, names):
    """Top-level assignments of path (no import): every simple constant assignment is executed in order in an empty
    namespace, so later ones can use earlier ones (WAN_PINS uses INDEX)."""
    tree = ast.parse(Path(path).read_text())
    ns = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) for t in node.targets):
            try:
                exec(compile(ast.Module([node], []), str(path), "exec"), ns)
            except Exception:       # noqa: BLE001 - assignments that need modal or Path are skipped
                pass
    return {n: ns[n] for n in names}


def check_pins():
    m = module_constants(EXP / "modal_app.py", ["WAN_PINS", "WAN_REVISION", "VAE_PIN", "DINOV3_WEIGHTS_PIN",
                                                "DINOV3_REVISION", "WAN_REPO"])
    p = module_constants(HERE / "fd16_preflight.py", ["VAE_PIN", "DINOV3_WEIGHTS_PIN", "DINOV3_REVISION"])
    assert stage_wan.WAN_PINS == m["WAN_PINS"] and stage_wan.WAN_REVISION == m["WAN_REVISION"]
    assert stage_wan.WAN_REPO == m["WAN_REPO"] and stage_wan.WAN_REVISION == "921dbaf3f1674a56f47e83fb80a34bac8a8f203e"
    assert p["VAE_PIN"] == m["VAE_PIN"] and p["DINOV3_WEIGHTS_PIN"] == m["DINOV3_WEIGHTS_PIN"]
    assert p["DINOV3_REVISION"] == m["DINOV3_REVISION"]
    print(f"1 ok: pins equal modal_app.py's ({len(m['WAN_PINS'])} Wan files, VAE, DINOv3)")


def check_stage_wan(root):
    d = Path(root) / "wan"
    d.mkdir()
    pins = {}
    for i, name in enumerate(["a.safetensors", "config.json"]):
        b = bytes([i]) * (1000 + i)
        (d / name).write_bytes(b)
        pins[name] = (len(b), hashlib.sha256(b).hexdigest())
    assert stage_wan.main(["--out", str(d), "--check-only"], pins=pins) == 0
    assert not (d / "manifest.json").exists(), "check-only writes no manifest"
    (d / "a.safetensors").write_bytes(b"\x01" + bytes(1000)[1:])
    assert stage_wan.main(["--out", str(d), "--check-only"], pins=pins) == 13
    (d / "a.safetensors").unlink()
    assert stage_wan.main(["--out", str(d), "--check-only"], pins=pins) == 13
    r = subprocess.run([sys.executable, str(HERE / "stage_wan.py"), "--out", str(Path(root) / "empty"), "--check-only"],
                       capture_output=True, text=True)
    assert r.returncode == 13 and "MISSING" in r.stdout and "no manifest" in r.stdout, r.stdout + r.stderr
    print("2 ok: stage_wan --check-only passes matching files, stops (exit 13) on a changed byte or a missing file")


def wait_for(pred, timeout=15.0):
    t = time.time()
    while time.time() - t < timeout:
        if pred():
            return True
        time.sleep(0.1)
    return False


def start_timer(fd, args, stop_cmd=None):
    env = {**os.environ, "FD": str(fd), "TICK": "0.1", "STOP_RETRY_S": "0.1", "KILL_WAIT_S": "3",
           "NOW_CMD": f"cat {fd}/clock", "NET_CMD": f"cat {fd}/net",
           "STOP_CMD": stop_cmd or f"touch {fd}/stopped"}
    return subprocess.Popen(["bash", str(HERE / "fd16_timer.sh"), *args], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)


def check_timer(root):
    def fresh(name, clock=1000, net="0 0"):
        fd = Path(root) / name
        fd.mkdir()
        (fd / "clock").write_text(f"{clock}\n")
        (fd / "net").write_text(net + "\n")
        return fd

    fd = fresh("bad")
    for args in (["x", "1.3", "2.67", "4"], ["1000", "-1", "2.67", "4"], ["1000", "0", "2.67", "4"],
                 ["1000", "1.3", "a", "4"], ["1000", "1.3", "2.67"]):
        p = start_timer(fd, args)
        out = p.communicate(timeout=10)[0]
        assert p.returncode == 2 and "REFUSED" in out, (args, out)
    fd = fresh("past", clock=1000 + 3 * 3600)
    p = start_timer(fd, ["1000", "1.3", "2.67", "4"])
    assert p.wait(timeout=10) == 2

    # soft by time: the measurement tree (a shell with two children) is ended; then hard by time, the stop command
    # failing once and succeeding on the retry
    fd = fresh("time")
    tree = subprocess.Popen(["bash", "-c", "sleep 300 & sleep 300 & wait"])
    (fd / "measure.pid").write_text(f"{tree.pid}\n")
    p = start_timer(fd, ["1000", "1.3", "2.67", "4"],
                    stop_cmd=f"test -e {fd}/failed_once && touch {fd}/stopped || {{ touch {fd}/failed_once; false; }}")
    assert wait_for(lambda: (fd / "timer.status").exists())
    assert "soft -" in (fd / "timer.status").read_text() and not (fd / "SOFT_STOP").exists()
    (fd / "clock").write_text(f"{1000 + int(2.5 * 3600) - 1}\n")
    time.sleep(0.5)
    assert not (fd / "SOFT_STOP").exists(), "no soft stop one second early"
    (fd / "clock").write_text(f"{1000 + int(2.5 * 3600)}\n")
    assert wait_for(lambda: (fd / "SOFT_STOP").exists())
    assert "by time" in (fd / "SOFT_STOP").read_text()
    assert tree.wait(timeout=10) is not None, "the measurement tree was ended"
    assert p.poll() is None and not (fd / "stopped").exists(), "a soft stop does not stop the instance"
    (fd / "clock").write_text(f"{1000 + 3 * 3600}\n")
    assert p.wait(timeout=15) == 0
    assert (fd / "HARD_STOP").exists() and (fd / "stopped").exists() and (fd / "failed_once").exists()
    log = (fd / "timer.log").read_text()
    assert "armed" in log and "SOFT STOP by time" in log and "HARD STOP by time" in log and "retrying" in log, log

    # soft by dollars: 2 h at $1.3/h = $2.60, plus 0.6 TB received at $2.67/TB = $1.60, total $4.20 >= $4
    fd = fresh("usd")
    p = start_timer(fd, ["1000", "1.3", "2.67", "4"])
    (fd / "clock").write_text(f"{1000 + 2 * 3600}\n")
    time.sleep(0.4)
    assert not (fd / "SOFT_STOP").exists(), "$2.60 is under the soft stop"
    (fd / "net").write_text("600000000000 0\n")
    assert wait_for(lambda: (fd / "SOFT_STOP").exists())
    assert "by dollars" in (fd / "SOFT_STOP").read_text()
    # hard by dollars: add 0.4 TB sent at $4/TB = $1.60, total $5.80 >= $5, at 2 h
    (fd / "net").write_text("600000000000 400000000000\n")
    assert p.wait(timeout=15) == 0 and (fd / "HARD_STOP").exists()
    assert "HARD STOP by dollars" in (fd / "timer.log").read_text()
    print("3 ok: timer refuses bad arguments and a passed stop; soft stop by time (tree ended) and by dollars; hard stop "
          "by time (retried stop call) and by dollars")


def measure_env(root, fd, slice_dir):
    bin_ = Path(root) / "bin"
    bin_.mkdir(exist_ok=True)
    w = bin_ / "sha256sum"
    w.write_text('#!/bin/bash\nexec shasum -a 256 "$@"\n')
    w.chmod(0o755)
    return {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "FD": str(fd), "PY": "echo", "SRC": str(root),
            "SLICE": str(slice_dir), "WAN": str(Path(root) / "wan-m"), "SKIP_PREFLIGHT": "1", "DEVICE": "cpu"}


def check_measure(root):
    fd = Path(root) / "fd"
    shutil.copytree(HERE, fd / "vast", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (fd / "env.sh").write_text("RUN_ID=fd16-dry1\nCOMMIT=0123456789abcdef0123456789abcdef01234567\n")
    sl = Path(root) / "slice"
    (sl / "meta").mkdir(parents=True)
    (sl / "meta" / "x.npz").write_bytes(b"abc")
    h = hashlib.sha256(b"abc").hexdigest()
    (sl / "MANIFEST.sha256").write_text(f"{h}  meta/x.npz\n")
    env = measure_env(root, fd, sl)
    r = subprocess.run(["bash", str(fd / "vast" / "fd16_measure.sh")], env=env, capture_output=True, text=True,
                       timeout=60)
    out = fd / "out" / "fd16-dry1"
    assert r.returncode == 0 and (fd / "MEASURE_DONE").exists(), r.stdout + r.stderr
    assert (out / "exit-codes.txt").read_text().split("\n")[:2] == ["train 0", "infer 0"]
    train = (out / "train.log").read_text()
    for opt in ["pretrained_sizing.py launch", f"--feats {sl}", "--configs none,dinov3", "--keep 0-15",
                "--keep-tag first 16 (mentor 2026-12-07)", "--ms 1,2,4,8,16", "--sweep-stop-above-line",
                "--optstep-every-ok", "--optstep-min-m 2", "--long-steps 50", f"--ckpt-dir {fd}/ckpt",
                "--report-extras", f"--out {out}", f"--state-dir {fd}/state", "--device cpu", "--seed 0"]:
        assert opt in train, (opt, train)
    infer = (out / "infer.log").read_text()
    for opt in ["full_depth_infer.py launch", f"--slice {sl}", f"--vae-path {sl}/models/Wan2.2_VAE.safetensors",
                "--layers 16", "--keep-tag first 16 (mentor 2026-12-07)", "--batches 1,4,8,16",
                "--configs none,dinov3", "--weights fp32,bf16", "--paths eager,cuda_graph", f"--out {out}/infer"]:
        assert opt in infer, (opt, infer)
    files = (out / "RESULTS.sha256").read_text().splitlines()
    assert any(l.endswith("./train.log") for l in files) and not any("RESULTS.sha256" in l for l in files)
    assert (fd / "measure.pid").read_text().strip().isdigit()
    r = subprocess.run(["bash", str(fd / "vast" / "fd16_measure.sh")], env=env, capture_output=True, text=True)
    assert r.returncode == 10 and "never overwritten" in r.stdout, r.stdout + r.stderr
    (fd / "env.sh").write_text("RUN_ID=fd16-dry2\nCOMMIT=0123456789abcdef0123456789abcdef01234567\n")
    (sl / "meta" / "x.npz").write_bytes(b"abd")
    r = subprocess.run(["bash", str(fd / "vast" / "fd16_measure.sh")], env=env, capture_output=True, text=True)
    assert r.returncode == 13 and "differs from its MANIFEST" in r.stdout and not (fd / "out" / "fd16-dry2" / "train.log").exists()
    (fd / "env.sh").write_text("RUN_ID=fd16-dry3\nCOMMIT=notahash\n")
    r = subprocess.run(["bash", str(fd / "vast" / "fd16_measure.sh")], env=env, capture_output=True, text=True)
    assert r.returncode == 10 and "not a git hash" in r.stdout
    print("4 ok: measure script (PY=echo): every option on both command lines, exit codes, RESULTS.sha256, "
          "MEASURE_DONE; existing results refused; a slice that differs from MANIFEST stops before any step")


def mem_bytes(s):
    units = {"Ki": 2**10, "Mi": 2**20, "Gi": 2**30, "": 1}
    m = re.fullmatch(r"([0-9.]+)(Ki|Mi|Gi|)", str(s))
    return float(m.group(1)) * units[m.group(2)]


def cpu(s):
    s = str(s)
    return float(s[:-1]) / 1000 if s.endswith("m") else float(s)


def check_shell_and_yaml():
    for f in SH:
        r = subprocess.run(["bash", "-n", str(HERE / f)], capture_output=True, text=True)
        assert r.returncode == 0, (f, r.stderr)
    for name, kind in YAMLS.items():
        d = yaml.safe_load((EXP / name).read_text())
        assert d["kind"] == kind and d["metadata"]["namespace"] == "aria-world", name
        spec = d["spec"]["template"]["spec"] if kind == "Job" else d["spec"]
        assert "tolerations" not in spec and "priorityClassName" not in spec, name
        assert spec["restartPolicy"] == "Never" and d["spec"].get("activeDeadlineSeconds"), name
        if kind == "Job":
            assert d["spec"]["backoffLimit"] == 0 and d["spec"].get("ttlSecondsAfterFinished"), name
        (c,) = spec["containers"]
        script = c["args"][0]
        assert not re.search(r"\bsleep\b", script), f"{name}: sleep in the command"
        r = subprocess.run(["bash", "-n"], input=script, capture_output=True, text=True)
        assert r.returncode == 0, (name, r.stderr)
        req, lim = c["resources"]["requests"], c["resources"]["limits"]
        assert "nvidia.com/gpu" not in req and "nvidia.com/gpu" not in lim, name
        assert cpu(req["cpu"]) <= cpu(lim["cpu"]) <= 1.2 * cpu(req["cpu"]) + 1e-9, name
        for k in ("memory", "ephemeral-storage"):
            assert mem_bytes(req[k]) <= mem_bytes(lim[k]) <= 1.2 * mem_bytes(req[k]) + 1, (name, k)
        assert cpu(req["cpu"]) <= 1 and mem_bytes(req["memory"]) <= 2e9, f"{name}: above NRP's exempt size"
        env = {e["name"]: e.get("value") for e in c["env"]}
        vols = {v["name"]: v for v in spec["volumes"]}
        if "push" in name:
            assert env["VAST_HOST"] == env["VAST_PORT"] == "FILL_AT_SUBMIT", name
            assert vols["ssh"]["secret"]["secretName"] == "stacking-encoders-fd16-vast-ssh"
            assert vols["runs"]["persistentVolumeClaim"]["readOnly"] is True
            assert "StrictHostKeyChecking=yes" in script and "sha256sum -c" in script
        else:
            assert vols["proxy"]["persistentVolumeClaim"]["readOnly"] is True and env["VAE_SHA256"].startswith("0e913a2c")
            assert "--n 16 --seed 0" in script and "sha256sum -c --quiet MANIFEST.sha256" in script
    a = yaml.safe_load((EXP / "job-fd16-push.yaml").read_text())["spec"]["template"]["spec"]["containers"][0]["args"][0]
    b = yaml.safe_load((EXP / "pod-fd16-push.yaml").read_text())["spec"]["containers"][0]["args"][0]
    assert a == b, "both push forms run the same command"
    print(f"5 ok: bash -n on {len(SH)} scripts; {len(YAMLS)} YAMLs parse, no sleep / tolerations / priorityClassName, "
          f"limits within 20%, embedded scripts pass bash -n, both push forms run the same command")


def check_quote():
    import fd16_quote as Q
    total, parts = Q.worst_case(1.0, 10.0, 0.0, hours=3, gb_in=100, gb_out=0)
    assert abs(total - 4.0) < 1e-12 and abs(parts["in"] - 1.0) < 1e-12
    assert Q.main(["--dph", "1.0", "--down-per-tb", "10", "--up-per-tb", "0", "--gb-in", "100"]) == 0   # 3 + 1 + 0
    assert Q.main(["--dph", "1.7", "--down-per-tb", "0", "--up-per-tb", "0"]) == 1                     # 5.10 > 5
    print("6 ok: host rule arithmetic (worst case = hours x rate + GB in x $/TB / 1000 + GB out x $/TB / 1000)")


def main():
    with tempfile.TemporaryDirectory() as root:
        check_quote()
        check_pins()
        check_stage_wan(root)
        check_timer(root)
        check_measure(root)
        check_shell_and_yaml()
    print("all ok")


def test_all():
    main()


if __name__ == "__main__":
    main()
