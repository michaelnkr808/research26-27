"""Optional check: the Job's script as PID 1 of a Linux container (bash 5.1, image ubuntu:22.04), stopped with
docker stop. Runs only if `docker image inspect ubuntu:22.04` succeeds (nothing is ever pulled); otherwise it prints
SKIPPED and passes. The container has no network.
Stubbed: nvidia-smi (a name, a sampler that sleeps), python (the torch total-memory read, a trainer that prints and sleeps
or creates ckpt.pt.tmp and sleeps, a FIT watcher that waits for the trainer pid), /src/setup_env.sh (a sleep), the Wan
files (five tiny files whose sha256 are written into the script), the /src files (stubs, with their CODE_SHA256 in the
env), the free-space guard (NEED set to 0). The rest of jobs/train_pod.sh is run as it is, started by the rendered args with
the Job's env.
The pod log read is the per-pod log file on the proxy volume, not docker logs (after a SIGKILL docker logs can lack the
last lines).
Moments: (1) during wait on the trainer: exit 143 well before the grace period; (2) mid checkpoint write (ckpt.pt.tmp
exists, the old ckpt.pt unchanged): exit 143; (3) during a foreground command, before the TERM trap can act (nvidia-smi
query, before the traps are installed): exit 137 at the end of the grace period.
Run from the experiment folder: /opt/homebrew/bin/python3.11 jobs/test_term_pid1.py
"""
import hashlib
import re
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import render as R  # noqa: E402

IMAGE = "ubuntu:22.04"
WAN_FILES = ["diffusion_pytorch_model-00001-of-00003.safetensors", "diffusion_pytorch_model-00002-of-00003.safetensors",
             "diffusion_pytorch_model-00003-of-00003.safetensors", "diffusion_pytorch_model.safetensors.index.json",
             "config.json"]

NVIDIA_SMI = """#!/bin/bash
if [[ "$*" == *"-l 30"* ]]; then exec sleep 100000; fi
if [[ "$*" == *"query-gpu=name"* ]]; then
  echo "SMI-NAME-QUERY" >&2
  [ -n "${SMI_SLEEP:-}" ] && exec sleep ${SMI_SLEEP}
  echo "NVIDIA A100-SXM4-80GB"; exit 0
fi
echo "stub nvidia-smi"
"""

PYTHON = """#!/bin/bash
if [ "$1" = -c ]; then echo 85899345920; exit 0; fi
case "$1" in
 /src/fit_watch.py) shift; pid=; while [ $# -gt 0 ]; do [ "$1" = --pid ] && pid=$2; shift; done
   while kill -0 $pid 2>/dev/null; do sleep 1; done; exit 0;;
 /src/pretrained_train.py) out=; while [ $# -gt 0 ]; do [ "$1" = --out ] && out=$2; shift; done
   mkdir -p $out; echo '{}' > $out/config.json
   echo '[train       1s] {"step": 1, "loss": 1.0}'
   if [ -n "${MIDWRITE:-}" ]; then echo old > $out/ckpt.pt; echo partial > $out/ckpt.pt.tmp; fi
   echo "TRAINER-RUNNING"
   exec sleep 1000;;
esac
echo "python stub: $*"; exit 0
"""


def docker(*args, timeout=120):
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)


def available():
    try:
        return docker("image", "inspect", IMAGE, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare(base):
    base = Path(base)
    for sub in ("bin", "src", "work", "proxy/logs", "proxy/models/Wan-AI/Wan2.2-TI2V-5B", "runs"):
        (base / sub).mkdir(parents=True)
    (base / "bin" / "nvidia-smi").write_text(NVIDIA_SMI)
    (base / "bin" / "python").write_text(PYTHON)
    for f in ("nvidia-smi", "python"):
        (base / "bin" / f).chmod(0o755)
    text = R.render_text("dinov3", "J")
    doc = yaml.safe_load(text)
    c = doc["spec"]["template"]["spec"]["containers"][0]
    script = R.script_text()
    env = {e["name"]: e.get("value", "") for e in c["env"]}
    env["JOB_NAME"] = doc["metadata"]["name"]
    env["SRC_GIT_COMMIT"] = "a" * 40
    for k in R.KEYS:
        (base / "src" / k).write_text("sleep 0\n" if k == "setup_env.sh" else f"# stub {k}\n")
    wan = base / "proxy/models/Wan-AI/Wan2.2-TI2V-5B"
    for f in WAN_FILES:
        (wan / f).write_text(f"stub {f}\n")
        script = re.sub(rf"(?m)^( *)[0-9a-f]{{64}}  {re.escape(f)}$", lambda m, f=f: f"{m.group(1)}{sha(wan / f)}  {f}", script)
    script = re.sub(r"NEED=\d+", "NEED=0", script)
    (base / "src" / R.POD_SCRIPT).write_text(script)
    env["CODE_SHA256"] = R.code_sha256({p.name: p.read_bytes() for p in (base / "src").iterdir()})
    return c["args"][0], env


def pod_log(base):
    return "".join(p.read_text() for p in sorted(Path(base).glob("proxy/logs/l16-*-s0-2*.log")) if "-gpu-" not in p.name)


def run_case(name, extra_env, ready, grace):
    with tempfile.TemporaryDirectory() as t:
        script, env = prepare(t)
        env.update(extra_env)
        cname = "l16-term-" + uuid.uuid4().hex[:8]
        cmd = ["run", "-d", "--network", "none", "--name", cname, "-v", f"{t}/bin:/stubbin:ro", "-v", f"{t}/src:/src:ro",
               "-v", f"{t}/work:/work", "-v", f"{t}/proxy:/mnt/proxy", "-v", f"{t}/runs:/mnt/runs",
               "-e", "PATH=/stubbin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"]
        for k, v in env.items():
            cmd += ["-e", f"{k}={v}"]
        cmd += [IMAGE, "bash", "-c", script]
        try:
            r = docker(*cmd)
            assert r.returncode == 0, r.stderr
            end = time.time() + 90
            while ready not in pod_log(t):
                assert time.time() < end, f"{name}: {ready!r} not seen"
                time.sleep(0.3)
            time.sleep(0.5)
            t0 = time.time()
            docker("stop", "-t", str(grace), cname, timeout=grace + 60)
            dt = time.time() - t0
            code = int(docker("inspect", "-f", "{{.State.ExitCode}}", cname).stdout.strip())
            tail = pod_log(t)
            runs = Path(t) / "runs/runs"
            files = {p.name: p.read_text() for p in runs.glob("l16-*/ckpt.pt*")}
            return code, dt, tail, files
        finally:
            docker("rm", "-f", cname)


def main():
    if not available():
        print("SKIPPED: docker or the ubuntu:22.04 image is not available")
        return 0
    code, dt, tail, _ = run_case("wait on the trainer", {}, "TRAINER-RUNNING", 20)
    assert code == 143 and dt < 15, (code, dt, tail[-600:])
    assert "[signal] SIGTERM" in tail
    print(f"during wait on the trainer: exit {code} {dt:.1f} s after docker stop (grace 20 s)")
    code, dt, tail, files = run_case("mid checkpoint write", {"MIDWRITE": "1"}, "TRAINER-RUNNING", 20)
    assert code == 143 and dt < 15, (code, dt, tail[-600:])
    assert files.get("ckpt.pt") == "old\n" and files.get("ckpt.pt.tmp") == "partial\n", files
    print(f"mid write (ckpt.pt.tmp present, old ckpt.pt untouched): exit {code} {dt:.1f} s after docker stop (grace 20 s)")
    code, dt, tail, _ = run_case("before the traps", {"SMI_SLEEP": "1000"}, "SMI-NAME-QUERY", 5)
    assert code == 137 and 4 <= dt < 15, (code, dt, tail[-600:])
    print(f"during the nvidia-smi card read, before the traps: exit {code} {dt:.1f} s after docker stop (grace 5 s)")
    print("all ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
