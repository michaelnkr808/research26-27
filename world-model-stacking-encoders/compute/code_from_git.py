"""Code for a Nautilus Job comes from a pinned git checkout, never from the Job object or a ConfigMap (NRP policy:
Kubernetes objects are not storage). The renderers import this file; it never contacts the cluster.

  init_container(sources, stamp)  the init container that checks each source's files out of the public repository at its
                                  commit and copies them flat into the emptyDir `code`
  call(script)                    the main container's args: one sha256 over /src against CODE_SHA256 (exit 19), then the
                                  script
  code_sha256(files)              the value of CODE_SHA256 for {name: bytes}

  python3.11 compute/code_from_git.py check FILE...
prints one line per file and exits 1 if a manifest mounts or creates a ConfigMap or Secret volume, carries a string longer
than MAX_STRING in command, args or env, or runs /src without a pinned commit and CODE_SHA256. Run it on a Job file before
every submit: the Job files of finished experiments fail it. "ok" speaks of where the code lives and of nothing else (a Job
that deletes files passes).
"""

import hashlib
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "--show-toplevel"],
                                    text=True).strip())
CODE_REPO = "https://github.com/michaelnkr808/research26-27.git"
CODE_IMAGE = "alpine/git:2.45.2"
MAX_STRING = 2000
VOLUME = "      - name: code\n        emptyDir: {sizeLimit: 1Gi}\n"
MOUNT = "        - {name: code, mountPath: /src, subPath: src, readOnly: true}\n"


class CodeError(Exception):
    pass


def git_show(commit, path):
    r = subprocess.run(["git", "-C", str(REPO), "show", f"{commit}:{path}"], capture_output=True)
    if r.returncode:
        raise CodeError(f"{path} is not in commit {commit}")
    return r.stdout


def check_commit(commit):
    if not re.fullmatch(r"[0-9a-f]{40}", commit or ""):
        raise CodeError(f"a commit must be 40 hex characters, got {commit!r}")
    if subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True).returncode:
        raise CodeError(f"{commit} is not a commit in this repository")


def read_files(sources):
    """{name: bytes} over sources = [(commit env name, commit, [repo paths])]; two files of one name are refused."""
    files = {}
    for _, commit, paths in sources:
        check_commit(commit)
        for p in paths:
            name = p.split("/")[-1]
            if name in files:
                raise CodeError(f"two files are named {name}")
            files[name] = git_show(commit, p)
    return files


def code_sha256(files):
    listing = "".join(f"{hashlib.sha256(files[n]).hexdigest()}  {n}\n" for n in sorted(files))
    return hashlib.sha256(listing.encode()).hexdigest()


def init_container(sources, stamp=False):
    """stamp: the seconds the checkout took go to /src/.checkout_s (a dot file, so outside the hash of the listed files)."""
    names = [(c, c.replace("_GIT_COMMIT", "_FILES")) for c, _, _ in sources]
    takes = "".join(f'          take "${c}" "${f}"\n' for c, f in names)
    env = "".join(f'        - {{name: {c}, value: "{commit}"}}\n        - {{name: {f}, value: "{" ".join(paths)}"}}\n'
                  for (c, f), (_, commit, paths) in zip(names, sources))
    stamped = "          echo $(( $(date +%s) - T0 )) > /code/src/.checkout_s\n" if stamp else ""
    return f"""      initContainers:
      - name: code
        image: {CODE_IMAGE}
        command: ["sh", "-ec"]
        args:
        - |
          rm -rf /code/repo /code/src; mkdir /code/src; {"T0=$(date +%s); " if stamp else ""}git init -q /code/repo; cd /code/repo
          git remote add origin $CODE_REPO
          take() {{
            got=no
            for i in 1 2 3 4 5; do
              git fetch -q --depth 1 --filter=blob:none origin $1 && git checkout -q FETCH_HEAD -- $2 && got=yes && break
              echo "code checkout attempt $i failed"; sleep 20
            done
            [ $got = yes ]
            [ "$(git rev-parse FETCH_HEAD)" = "$1" ]
            cp $2 /code/src/
            echo "code: commit $1 checked out"
          }}
{takes}{stamped}        env:
        - {{name: CODE_REPO, value: "{CODE_REPO}"}}
        - {{name: GIT_HTTP_LOW_SPEED_LIMIT, value: "1000"}}
        - {{name: GIT_HTTP_LOW_SPEED_TIME, value: "60"}}
{env}        resources:
          requests: {{cpu: 500m, memory: 512Mi, ephemeral-storage: 1Gi}}
          limits:   {{cpu: 500m, memory: 512Mi, ephemeral-storage: 1Gi}}
        volumeMounts:
        - {{name: code, mountPath: /code}}
"""


def call(script):
    return (
        '          [ "$(export LC_ALL=C; cd /src && sha256sum * | sha256sum | cut -c1-64)" = "$CODE_SHA256" ] || '
        '{ cd /src && sha256sum *; echo "ABORT: /src is not the code this Job was rendered from (CODE_SHA256 '
        '$CODE_SHA256)"; exit 19; }\n'
        f"          exec bash /src/{script}\n")


def problems(text):
    import yaml
    out = []
    try:
        docs = list(yaml.safe_load_all(text))
    except yaml.YAMLError:
        return ["it is not valid YAML (a template?)"]
    while docs:
        doc = docs.pop(0)
        if not isinstance(doc, dict):
            continue
        docs += doc.get("items") or []
        kind = doc.get("kind")
        if kind in ("ConfigMap", "Secret"):
            out.append(f"it creates a {kind}")
            continue
        spec = doc.get("spec") or {}
        if kind == "CronJob":
            spec = (spec.get("jobTemplate") or {}).get("spec") or {}
        pod = spec if kind == "Pod" else ((spec.get("template") or {}).get("spec") or {})
        for v in pod.get("volumes") or []:
            for k in ("configMap", "secret", "projected"):
                if k in v:
                    out.append(f"volume {v['name']} is a {k}")
        for c in (pod.get("initContainers") or []) + (pod.get("containers") or []):
            if any("configMapRef" in e for e in c.get("envFrom") or []):
                out.append(f"container {c['name']} reads a ConfigMap into its env")
            env = {e["name"]: e for e in c.get("env") or []}
            if any("configMapKeyRef" in (e.get("valueFrom") or {}) for e in env.values()):
                out.append(f"container {c['name']} reads a ConfigMap into its env")
            strings = [*(c.get("command") or []), *(c.get("args") or []), *(str(e.get("value", "")) for e in env.values())]
            if max([len(s) for s in strings], default=0) > MAX_STRING:
                out.append(f"container {c['name']} carries a string of {max(map(len, strings))} characters")
            if any("/src" == m.get("mountPath") for m in c.get("volumeMounts") or []):
                if not re.fullmatch(r"[0-9a-f]{64}", str(env.get("CODE_SHA256", {}).get("value"))):
                    out.append(f"container {c['name']} runs /src without a CODE_SHA256")
                if not re.fullmatch(r"[0-9a-f]{40}", str(env.get("SRC_GIT_COMMIT", {}).get("value"))):
                    out.append(f"container {c['name']} runs /src without a pinned commit")
    return out


def main(argv):
    if len(argv) < 2 or argv[0] != "check":
        print(__doc__)
        return 2
    bad = 0
    for f in argv[1:]:
        p = problems(Path(f).read_text())
        bad += bool(p)
        print(f"{'REFUSED' if p else 'ok'} {f}{': ' + '; '.join(p) if p else ''}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
