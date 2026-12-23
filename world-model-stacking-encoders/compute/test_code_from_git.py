"""Test of code_from_git.py: the init container's script, run as rendered against a local bare clone of this repository,
puts exactly the named files at the named commits into /src; the main container's call runs the script only on those bytes;
the check refuses Job files that keep code in Kubernetes objects.
Run (Mac): /opt/homebrew/bin/python3.11 compute/test_code_from_git.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import code_from_git as G  # noqa: E402

PATH_ENV = {"PATH": "/usr/bin:/bin:/sbin"}
OLD_JOB = HERE.parent / "experiments/2026-11-15-pretrained-start-baseline/jobs/rendered/job-clean-eval.yaml"


def env_of(container):
    return {e["name"]: e["value"] for e in container["env"] if "value" in e}


def exercise(doc, script, expect):
    """Run a rendered Job's init script and main call with /code and /src in a temporary folder; expect = {name: bytes}."""
    pod = doc["spec"]["template"]["spec"]
    init, main = pod["initContainers"][0], pod["containers"][0]
    assert init["volumeMounts"] == [{"name": "code", "mountPath": "/code"}]
    assert {"name": "code", "mountPath": "/src", "subPath": "src", "readOnly": True} in main["volumeMounts"]
    assert {"name": "code", "emptyDir": {"sizeLimit": "1Gi"}} in pod["volumes"]
    assert init["image"] == G.CODE_IMAGE and env_of(init)["CODE_REPO"] == G.CODE_REPO
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        bare, code = t / "origin.git", t / "code"
        subprocess.check_call(["git", "clone", "-q", "--bare", "--shared", str(G.REPO), str(bare)])
        for k in ("uploadpack.allowFilter", "uploadpack.allowAnySHA1InWant"):
            subprocess.check_call(["git", "-C", str(bare), "config", k, "true"])
        code.mkdir()
        env = PATH_ENV | env_of(init) | {"CODE_REPO": f"file://{bare}"}
        text = init["args"][0].replace("/code", str(code)).replace("sleep 20", "sleep 0")

        def checkout(**change):
            return subprocess.run([*init["command"], text], env=env | change, capture_output=True, text=True)

        commits = [k for k in env if k.endswith("_GIT_COMMIT")]
        for _ in range(2):
            r = checkout()
            assert r.returncode == 0, (r.stdout, r.stderr)
            for k in commits:
                assert f"code: commit {env[k]} checked out" in r.stdout, r.stdout
        got = {p.name: p.read_bytes() for p in (code / "src").iterdir() if not p.name.startswith(".")}
        assert got == expect, (sorted(got), sorted(expect))
        for k in commits:
            bad = checkout(**{k: "0" * 40})
            assert bad.returncode != 0 and bad.stdout.count("failed") == 5, (k, bad)
        shim = t / "shim"
        shim.mkdir()
        for k in commits:
            files = env[k.replace("_GIT_COMMIT", "_FILES")]
            (shim / "git").write_text(f'#!/bin/sh\n/usr/bin/git "$@" || exit $?\ncase "$*" in "checkout -q FETCH_HEAD -- {files}") '
                                      f': > {files.split()[0]}; exit 1;; esac\n')
            (shim / "git").chmod(0o755)
            bad = checkout(PATH=f"{shim}:{env['PATH']}")
            assert bad.returncode != 0 and bad.stdout.count("failed") == 5, (k, bad)
            assert f"code: commit {env[k]} checked out" not in bad.stdout, bad.stdout
        assert checkout().returncode == 0
        sha = env_of(main)["CODE_SHA256"]
        assert sha == G.code_sha256(expect)
        call = main["args"][0].replace("/src", str(code / "src"))

        def start(value):
            return subprocess.run(["bash", "-c", call], env=PATH_ENV | {"CODE_SHA256": value}, capture_output=True, text=True)

        (code / "src" / script).write_text('echo "SCRIPT-RAN POD_T0=${POD_T0:-none}"\n')
        r = start(sha)
        assert r.returncode == 19 and "is not the code this Job was rendered from" in r.stdout and "SCRIPT-RAN" not in r.stdout, r
        stub = G.code_sha256({p.name: p.read_bytes() for p in (code / "src").iterdir() if not p.name.startswith(".")})
        r = start(stub)
        assert r.returncode == 0 and "SCRIPT-RAN" in r.stdout, r
        out = r.stdout
        (code / "src" / "extra.py").write_text("")
        assert start(stub).returncode == 19
        (code / "src" / "extra.py").unlink()
        next(p for p in sorted((code / "src").iterdir()) if p.suffix == ".py").unlink()
        assert start(stub).returncode == 19
        return out


def test_problems():
    head = subprocess.check_output(["git", "-C", str(G.REPO), "rev-parse", "HEAD"], text=True).strip()
    good = f"""apiVersion: batch/v1
kind: Job
metadata: {{name: x}}
spec:
  template:
    spec:
{G.init_container([("SRC_GIT_COMMIT", head, ["README.md"])])}      containers:
      - name: main
        command: ["bash", "-c"]
        args:
        - |
{G.call("run.sh")}        env:
        - {{name: SRC_GIT_COMMIT, value: "{head}"}}
        - {{name: CODE_SHA256, value: "{'a' * 64}"}}
        volumeMounts:
{G.MOUNT}      volumes:
{G.VOLUME}"""
    assert G.problems(good) == []
    assert G.problems(good.replace("a" * 64, "FILL"))[0].endswith("without a CODE_SHA256")
    assert any("pinned commit" in p for p in G.problems(good.replace(head, "main")))
    assert "is a configMap" in G.problems(good.replace("emptyDir: {sizeLimit: 1Gi}", "configMap: {name: y}"))[0]
    assert "is a secret" in G.problems(good.replace("emptyDir: {sizeLimit: 1Gi}", "secret: {secretName: y}"))[0]
    assert "carries a string of" in G.problems(good.replace("value: \"" + "a" * 64, "value: \"" + "a" * 3000))[0]
    assert G.problems("kind: List\nitems:\n- {kind: ConfigMap}\n") == ["it creates a ConfigMap"]
    cron = ("kind: CronJob\nspec: {jobTemplate: {spec: {template: {spec: {volumes: [{name: y, configMap: {name: z}}]}}}}}\n")
    assert G.problems(cron) == ["volume y is a configMap"]
    assert G.problems("a: [") == ["it is not valid YAML (a template?)"]
    assert G.problems("kind: ConfigMap\ndata: {a: b}\n") == ["it creates a ConfigMap"]
    assert any("configMap" in p for p in G.problems(OLD_JOB.read_text()))
    assert yaml.safe_load(good)["kind"] == "Job"
    print("the check passes a git-checkout Job and refuses a ConfigMap or Secret volume, a long string, an unpinned commit, "
          "a missing CODE_SHA256, a ConfigMap object (also in a List), a CronJob that mounts one, invalid YAML and a finished experiment's Job file")


def test_read_files():
    head = subprocess.check_output(["git", "-C", str(G.REPO), "rev-parse", "HEAD"], text=True).strip()
    for sources in ([("A_GIT_COMMIT", head[:39], ["README.md"])], [("A_GIT_COMMIT", "0" * 40, ["README.md"])],
                    [("A_GIT_COMMIT", head, ["no/such.file"])],
                    [("A_GIT_COMMIT", head, ["README.md"]), ("B_GIT_COMMIT", head, ["x/README.md"])]):
        try:
            G.read_files(sources)
            raise AssertionError(f"accepted {sources}")
        except G.CodeError:
            pass
    print("a short, an unknown commit, a missing path and two files of one name are refused")


if __name__ == "__main__":
    test_problems()
    test_read_files()
    print("all ok")
