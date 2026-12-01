"""Extract the Nautilus train Job's own script and env for a run on a Vast.ai instance (RUN-vast.md step 5).

Reads jobs/rendered/job-train-<cfg>-s0.yaml and writes, into --out:
  job-script.sh   the container's bash script (args[0]) byte for byte as rendered and submitted on Nautilus
  job-env.sh      one 'export NAME=value' line per plain env entry of the container (valueFrom entries: none here)
and prints the sha256 of both and of the script text inside the YAML, so the LOG can show the instance runs the Job's
script unchanged. The instance gets the Job's directory layout (/mnt/proxy/{feats,models,logs}, /mnt/runs/runs, /src,
/work), so no path in the script changes. Usage: python3.11 vast/job_to_script.py jobs/rendered/job-train-none-s0.yaml --out <dir>
"""
import argparse
import hashlib
import shlex
import sys
from pathlib import Path

import yaml


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("job_yaml")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    doc = yaml.safe_load(Path(a.job_yaml).read_text())
    c = doc["spec"]["template"]["spec"]["containers"]
    if len(c) != 1 or c[0]["command"] != ["bash", "-c"] or len(c[0]["args"]) != 1:
        sys.exit("unexpected container shape: expected one container running bash -c <one script>")
    script = c[0]["args"][0]
    env = c[0].get("env", [])
    if any("value" not in e for e in env):
        sys.exit("an env entry without a plain value (valueFrom); not handled")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "job-script.sh").write_text(script)
    (out / "job-env.sh").write_text("".join(f"export {e['name']}={shlex.quote(str(e['value']))}\n" for e in env))
    for f in ("job-script.sh", "job-env.sh"):
        print(f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}")
    print(f"{hashlib.sha256(Path(a.job_yaml).read_bytes()).hexdigest()}  {a.job_yaml} (the rendered Job file, as committed)")
    print("env:", " ".join(f"{e['name']}={e['value']}" for e in env))
    print("Job resources (not enforced on the instance):", c[0].get("resources"))


if __name__ == "__main__":
    main()
