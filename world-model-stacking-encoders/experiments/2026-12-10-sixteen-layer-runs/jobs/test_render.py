"""Test of jobs/render.py: the runs it accepts are exactly the PLAN's four (experiments/2026-12-10-sixteen-layer-runs/
PLAN.md "Runs", written out below from the PLAN text, not from render.py); every replacement matches the 8-layer template
the stated number of times; each rendered Job parses as YAML and carries the GPU resource, the 80 GB pin, micro-batch,
kept blocks, mask, steps, checkpoint interval, TTL, names and output folder that RUN.md gives; the rendered FIT launch block
runs under bash with src/fit_watch.py and a fake trainer (cases: over the line, pass, trainer ends early, watcher
killed). Renders into a temporary folder only.
Run (Mac): /opt/homebrew/bin/python3.11 jobs/test_render.py   (from the experiment folder)
"""
import contextlib
import io
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import render as R  # noqa: E402

PLAN_RUNS = {("none", "J"), ("dinov3", "J"), ("none", "F"), ("dinov3", "F")}
TRIED_CONFIGS = ("none", "dinov3", "c-radiov4", "siglip2", "dinov3+c-radiov4", "dinov3+siglip2", "")
TRIED_MASKS = ("J", "F", "j", "f", "all", "first_frame", "")
EXPECT = {
    "none": {"ckpt": 300, "cap_h": 101, "mem": ("40Gi", "48Gi")},
    "dinov3": {"ckpt": 300, "cap_h": 102, "mem": ("48Gi", "56Gi")},
}


def run(args, out):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            return R.render(args + ["--out-dir", out])
    except SystemExit as e:
        return 1 if e.code not in (0, None) else 0


def main_container(doc):
    return doc["spec"]["template"]["spec"]["containers"][0]


def env_of(doc):
    return {e["name"]: e.get("value") for e in main_container(doc)["env"]}


def test_accepted_runs_equal_plan():
    accepted = set()
    with tempfile.TemporaryDirectory() as t:
        for c in TRIED_CONFIGS:
            for m in TRIED_MASKS:
                if run(["train", c, m], t) == 0:
                    accepted.add((c, m))
        assert run(["train", "none"], t) != 0 and run(["train", "none", "J", "extra"], t) != 0
    assert accepted == PLAN_RUNS, (sorted(accepted - PLAN_RUNS), sorted(PLAN_RUNS - accepted))
    assert set(R.RUNS) == PLAN_RUNS and len(R.RUNS) == 4
    print(f"render.py accepts exactly the PLAN's {len(PLAN_RUNS)} runs")


def test_replacements_exact():
    text = R.TEMPLATE.read_text()
    _, body = R.body_of(text)
    for old, new, count in R.REPLACEMENTS:
        assert body.count(old) == count, (count, body.count(old), old[:80])
    manifest, script = R.derive_all(text)
    derived_body = R.body_of(manifest[len(R.HDR):])[1] + "".join(R.I10 + l if l.strip() else l
                                                                 for l in script.splitlines(keepends=True))
    for old, new, count in R.REPLACEMENTS:
        assert derived_body.count(new) >= count, new[:80]
    head = text[:len(text) - len(body)]
    for i, (old, _, _) in enumerate(R.REPLACEMENTS):
        broken = head + body.replace(old, old + old, 1)
        try:
            R.derive(broken)
            raise AssertionError(f"replacement {i} still rendered on a template where its anchor appears twice")
        except R.RenderError:
            pass
    print(f"all {len(R.REPLACEMENTS)} replacements match the template exactly as often as stated; a changed anchor stops "
          f"the render")


def test_arithmetic():
    assert R.ckpt_every(8.250) == 300 and R.ckpt_every(8.142) == 300
    assert 2700 / 8.250 == 327.27272727272725 and round(2700 / 8.142, 2) == 331.61
    assert R.n_writes(21696, 300) == 72
    proj_d = 21696 * 8.250 + 72 * 55.1
    proj_n = 21696 * 8.142 + 72 * 64.0
    assert round(proj_d, 1) == 182959.2 and round(proj_n, 3) == 181256.832
    for c in ("none", "dinov3"):
        ck, w, proj, cap_h, cap, pod, jobd = R.timing(c)
        assert ck == EXPECT[c]["ckpt"] and w == 72 and cap_h == EXPECT[c]["cap_h"] and cap == cap_h * 3600
        assert pod == -(-(cap + 4680) // 3600) * 3600 and jobd == cap + 604800 + 14 * 3600
        assert 1800 <= ck * R.STEP_S[c] <= 3600
    assert R.timing("dinov3")[6] == 1022400 and R.timing("none")[6] == 1018800
    print("checkpoint interval 300 for both configs (2,475 s and 2,443 s); caps 101 h (none) and 102 h (dinov3); Job "
          "deadline cap + 7 days + 14 h")


def test_rendered_jobs():
    tpl = yaml.safe_load(R.body_of(R.TEMPLATE.read_text())[1].replace("__", "X"))
    tpl_terms = tpl["spec"]["template"]["spec"]["affinity"]["nodeAffinity"][
        "requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"][0]["matchExpressions"]
    with tempfile.TemporaryDirectory() as t:
        for c, m in sorted(PLAN_RUNS):
            assert run(["train", c, m], t) == 0
            p = Path(t) / R.file_name(c, m)
            doc = yaml.safe_load(p.read_text())
            cfgk = c
            mk = {"J": "j", "F": "f"}[m]
            assert doc["metadata"]["name"] == f"stacking-encoders-l16-train-{cfgk}-{mk}-s0"
            assert doc["metadata"]["labels"] == {"experiment": "stacking-l16", "kind": "train", "config": cfgk,
                                                 "mask": mk, "seed": "0"}
            assert doc["spec"]["ttlSecondsAfterFinished"] == 604800
            assert 22 in doc["spec"]["podFailurePolicy"]["rules"][0]["onExitCodes"]["values"]
            spec = doc["spec"]["template"]["spec"]
            terms = spec["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"][
                "nodeSelectorTerms"][0]["matchExpressions"]
            prod = [x for x in terms if x["key"] == "nvidia.com/gpu.product"]
            assert len(prod) == 1 and prod[0]["operator"] == "In"
            assert prod[0]["values"] == ["NVIDIA-A100-SXM4-80GB", "NVIDIA-A100-80GB-PCIe"]
            assert [x for x in terms if x["key"] != "nvidia.com/gpu.product"] == \
                [x for x in tpl_terms if x["key"] != "nvidia.com/gpu.product"]
            assert any(x["key"] == "topology.kubernetes.io/region" and x["values"] == ["us-west"] for x in terms)
            res = main_container(doc)["resources"]
            for side in ("requests", "limits"):
                assert res[side]["nvidia.com/a100"] == "1" and "nvidia.com/gpu" not in res[side]
            assert (res["requests"]["memory"], res["limits"]["memory"]) == EXPECT[c]["mem"]
            gi = lambda s: int(s[:-2])
            assert gi(res["limits"]["memory"]) <= 1.2 * gi(res["requests"]["memory"])
            assert gi(res["limits"]["ephemeral-storage"]) <= 1.2 * gi(res["requests"]["ephemeral-storage"])
            assert (res["requests"]["cpu"], res["limits"]["cpu"]) == ("2", "2400m")
            env = env_of(doc)
            assert env["MICRO_BATCH"] == "4" and env["KEEP"] == "0-15"
            assert env["ACTION_MASK"] == {"J": "all", "F": "first_frame"}[m] and env["MK"] == mk
            assert env["CONFIG"] == c and env["CFGK"] == cfgk and env["SEED"] == "0"
            assert env["CKPT_A100"] == str(EXPECT[c]["ckpt"]) and env["FIT_STEPS"] == "5"
            assert env["TRAIN_TIMEOUT_S"] == str(EXPECT[c]["cap_h"] * 3600)
            assert env["RUN_ROOT"] == "/mnt/runs/runs" and env["SRC_GIT_COMMIT"] == "FILL_AT_SUBMIT"
            script = R.script_text()
            assert "TAG=l16-$CFGK-$MK-s$SEED;" in script and "OUT=$RUN_ROOT/$TAG\n" in script
            assert R.out_dir(c, m) == f"/mnt/runs/runs/l16-{cfgk}-{mk}-s0"
            assert "CLAIM=$OUT.claim" in script
            common = re.search(r'COMMON="([^"]*)"', script).group(1)
            assert "--micro-batch $MICRO_BATCH" in common and "--keep $KEEP" in common
            assert "--action-mask $ACTION_MASK" in common and "--epochs" not in common and "--max-steps" not in common
            assert "--global-batch" not in common
            assert "21,696 steps" in script
            assert "stage diffusion_pytorch_model-00002-of-00003.safetensors" in script
            assert "09ec5ef720d8396f6cfa51fbdcbdb2327e37722afd6e89fd38f1e7e5e782c283  diffusion_pytorch_model-00002" in script
            assert "*A100*80GB*) CKPT_EVERY=$CKPT_A100" in script and "fail 22" in script
            vols = {v["name"]: v for v in spec["volumes"]}
            check_no_code_in_manifest(doc)
            assert vols["code"] == {"name": "code", "emptyDir": {"sizeLimit": "1Gi"}}
            assert [v for v in main_container(doc)["volumeMounts"] if v["name"] == "code"] == \
                [{"name": "code", "mountPath": "/src", "subPath": "src", "readOnly": True}]
            assert vols["runs"]["persistentVolumeClaim"]["claimName"] == "stacking-encoders-runs"
            assert spec["activeDeadlineSeconds"] == R.timing(c)[5] and doc["spec"]["activeDeadlineSeconds"] == R.timing(c)[6]
            assert subprocess.run(["bash", "-n"], input=script, text=True).returncode == 0
            assert re.search(r"__[A-Z0-9_]+__", "\n".join(l for l in p.read_text().splitlines()
                                                         if not l.lstrip().startswith("#"))) is None
            assert "afm" not in script and "L40" not in script
        commit = script_commit()
        assert run(["train", "dinov3", "F", "--commit", commit], t) == 0
        text = (Path(t) / R.file_name("dinov3", "F")).read_text()
        body = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
        assert "FILL_" not in body and body.count(f"{{name: SRC_GIT_COMMIT, value: {commit}}}") == 2
        assert len(re.findall(r"CODE_SHA256, value: [0-9a-f]{64}}", body)) == 1
        assert len(re.findall(r"(?m)^[0-9a-f]{64}  \S", R.script_text())) == 5
        before = subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "1245bc2be13683fc5d21aebf22ecd546631eaf56"],
                                         text=True).strip()
        assert run(["train", "dinov3", "F", "--commit", before], t) != 0
    print("the four rendered Jobs parse; GPU resource, 80 GB pin, region rule, micro-batch, keep, mask, steps, "
          "checkpoint interval, TTL, names, output folders, memory and deadlines as RUN.md; --commit fills every hash")


def script_commit():
    c = subprocess.check_output(["git", "-C", str(HERE), "log", "-1", "--format=%H", "--", R.POD_SCRIPT], text=True).strip()
    assert re.fullmatch(r"[0-9a-f]{40}", c), "jobs/train_pod.sh is not committed yet; commit it, then rerun"
    return c


def check_no_code_in_manifest(doc):
    assert doc["kind"] == "Job"
    spec = doc["spec"]["template"]["spec"]
    for v in spec["volumes"]:
        assert set(v) - {"name"} <= {"emptyDir", "persistentVolumeClaim"}, v
    containers = spec["initContainers"] + spec["containers"]
    assert [c["name"] for c in containers] == ["code", "main"]
    for c in containers:
        assert "envFrom" not in c
        call = " ".join(c["command"] + c["args"])
        assert len(call.encode()) < 800, (c["name"], len(call.encode()))
        assert "<<" not in call and "base64" not in call
        assert sum(len(e["name"]) + len(e.get("value", "")) for e in c["env"]) < 1200
        for e in c["env"]:
            assert set(e) == {"name", "value"} or e["name"] == "JOB_NAME", e


def test_script_file_is_derived():
    assert (HERE / R.POD_SCRIPT).read_text() == R.script_text()
    assert subprocess.run(["bash", "-n", str(HERE / R.POD_SCRIPT)]).returncode == 0
    old = subprocess.check_output(["git", "-C", str(HERE), "show", "1245bc2be13683fc5d21aebf22ecd546631eaf56:"
                                   + R.DIR + "/experiments/2026-12-10-sixteen-layer-runs/jobs/render.py"], text=True)
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "old.py"
        p.write_text(old.replace('HERE = Path(__file__).resolve().parent', f"HERE = Path({str(HERE)!r})"))
        out = subprocess.run([sys.executable, str(p), "train", "none", "J", "--out-dir", t], capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        before = main_container(yaml.safe_load((Path(t) / R.file_name("none", "J")).read_text()))["args"][0]
    a, b = before.splitlines(), R.script_text().splitlines()
    i = next(k for k, l in enumerate(a) if l.startswith('echo "/src = ConfigMap'))
    j = next(k for k, l in enumerate(a) if l.startswith(') || { echo "ABORT: a /src key differs'))
    assert a[:i] == b[:i] and a[j + 1:] == b[i + 2:]
    print(f"jobs/train_pod.sh is the derived script; against the script the Job of 1245bc2b carried in its args, only the "
          f"/src hash block differs (its lines {i + 1} to {j + 1})")


def sh_run(script, env, cwd):
    return subprocess.run(["bash", "-c", script], env={"PATH": "/usr/bin:/bin:/sbin", **env}, cwd=cwd, capture_output=True,
                          text=True)


def test_checkout_and_hash_check():
    commit = script_commit()
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        assert run(["train", "none", "J", "--commit", commit], str(t)) == 0
        doc = yaml.safe_load((t / R.file_name("none", "J")).read_text())
        init, main = doc["spec"]["template"]["spec"]["initContainers"][0], main_container(doc)
        bare = t / "origin.git"
        subprocess.check_call(["git", "clone", "-q", "--bare", "--shared", str(R.REPO), str(bare)])
        for k in ("uploadpack.allowFilter", "uploadpack.allowAnySHA1InWant"):
            subprocess.check_call(["git", "-C", str(bare), "config", k, "true"])
        code = t / "code"
        code.mkdir()
        assert init["volumeMounts"] == [{"name": "code", "mountPath": "/code"}]
        env = {e["name"]: e["value"] for e in init["env"]}
        assert int(env["GIT_HTTP_LOW_SPEED_LIMIT"]) > 0 and 0 < int(env["GIT_HTTP_LOW_SPEED_TIME"]) <= 60
        assert env["CODE_REPO"] == R.CODE_REPO and env["SRC_GIT_COMMIT"] == commit
        env["CODE_REPO"] = f"file://{bare}"
        script = init["args"][0].replace("/code", str(code)).replace("sleep 20", "sleep 0")
        for _ in range(2):
            r = subprocess.run([*init["command"], script], env={"PATH": "/usr/bin:/bin"} | env, capture_output=True, text=True)
            assert r.returncode == 0 and f"code: commit {commit} checked out" in r.stdout, (r.stdout, r.stderr)
        got = sorted(p.name for p in (code / "src").iterdir())
        assert got == sorted(R.KEYS + [R.POD_SCRIPT])
        for p in R.CODE_FILES:
            assert (code / "src" / p.rsplit("/", 1)[1]).read_bytes() == R.git_show(commit, p)
        bad = subprocess.run([*init["command"], script], capture_output=True, text=True,
                             env={"PATH": "/usr/bin:/bin"} | env | {"SRC_GIT_COMMIT": "0" * 40})
        assert bad.returncode != 0 and bad.stdout.count("failed") == 5

        r = subprocess.run([*init["command"], script], env={"PATH": "/usr/bin:/bin"} | env, capture_output=True, text=True)
        assert r.returncode == 0
        call = main["args"][0].replace("/src", str(code / "src"))
        sha = {e["name"]: e.get("value") for e in main["env"]}["CODE_SHA256"]
        (code / "src" / R.POD_SCRIPT).write_text("echo SCRIPT-RAN\n")
        r = sh_run(call, {"CODE_SHA256": sha}, t)
        assert r.returncode == 19 and "is not the code this Job was rendered from" in r.stdout and "SCRIPT-RAN" not in r.stdout, r
        stub = {p.name: p.read_bytes() for p in (code / "src").iterdir()}
        r = sh_run(call, {"CODE_SHA256": R.code_sha256(stub)}, t)
        assert r.returncode == 0 and r.stdout == "SCRIPT-RAN\n", r
        (code / "src" / "extra.py").write_text("")
        assert sh_run(call, {"CODE_SHA256": R.code_sha256(stub)}, t).returncode == 19
        assert sha == R.code_sha256({p.rsplit("/", 1)[1]: R.git_show(commit, p) for p in R.CODE_FILES})
    print("the init script checks the ten files out at the commit (twice in a row works; an unknown commit fails); a changed "
          "or an extra /src file exits 19 before the pod script; the right files run it")


def test_committed_renders_are_fresh():
    files = sorted((HERE / "rendered").glob("*.yaml"))
    commits = set()
    with tempfile.TemporaryDirectory() as t:
        for p in files:
            doc = yaml.safe_load(p.read_text())
            env = env_of(doc)
            pr = doc["spec"]["template"]["spec"].get("priorityClassName", "quota")
            commits.add(env["SRC_GIT_COMMIT"])
            assert run(["train", env["CONFIG"], env["MK"].upper(), "--commit", env["SRC_GIT_COMMIT"], "--priority", pr], t) == 0
            assert (Path(t) / p.name).read_bytes() == p.read_bytes(), f"{p.name} is not what render.py writes"
    assert len(commits) <= 1, commits
    print(f"the {len(files)} committed Job files equal a fresh render at their one commit {', '.join(commits)}")


def test_nrp_preflight():
    found = sorted((Path.home() / ".claude/plugins/cache/sdsc-marketplace/nrp-nautilus").glob(
        "*/skills/nrp/scripts/nrp_preflight.py"))
    assert found, "NRP's preflight is not installed: claude plugin install nrp-nautilus@sdsc-marketplace"
    with tempfile.TemporaryDirectory() as t:
        for c, m in sorted(PLAN_RUNS):
            for pr in R.PRIORITIES:
                assert run(["train", c, m, "--priority", pr, "--commit", script_commit()], t) == 0
                p = Path(t) / R.file_name(c, m, pr)
                r = subprocess.run([sys.executable, str(found[-1]), str(p)], capture_output=True, text=True)
                assert r.returncode == 0 and r.stdout.splitlines()[-1] == "RESULT=ok", (r.stdout, r.stderr)
                print(f"nrp_preflight {found[-1].parents[3].name} {p.name}: {' | '.join(r.stdout.splitlines())}")


SRC_DIR = HERE.parents[2] / "src"
sys.path.insert(0, str(SRC_DIR))
import test_fit_watch as TFW  # noqa: E402

BLOCK_FIRST = "rm -f /work/fit-stop /work/fit-verdict"
BLOCK_LAST = "FIT: NO VERDICT, tell the planning lead before reading anything from this run"


def launch_block():
    """The lines of the rendered dinov3 F script from the fit-stop reset to the end-of-run NO VERDICT check, cut out
    as test_volume_read.py cuts its script out of its manifest."""
    lines = R.script_text().splitlines()
    i = [k for k, l in enumerate(lines) if BLOCK_FIRST in l]
    j = [k for k, l in enumerate(lines) if BLOCK_LAST in l]
    assert len(i) == 1 and len(j) == 1 and i[0] < j[0]
    assert "FIT_TOTAL=$(python -c" in lines[i[0] - 2] and "echo \"FIT: $CARD torch total" in lines[i[0] - 1]
    return "\n".join(lines[i[0]:j[0] + 1]) + "\n"


def run_block(d, peaks, *trainer_args, kill_watcher=False):
    d = Path(d)
    (d / "src").mkdir()
    (d / "work").mkdir()
    (d / "bin").mkdir()
    (d / "src" / "pretrained_train.py").write_text(TFW.FAKE_TRAINER)
    (d / "src" / "fit_watch.py").write_text((SRC_DIR / "fit_watch.py").read_text())
    (d / "bin" / "python").symlink_to(sys.executable)
    block = launch_block().replace("/src/", f"{d}/src/").replace("/work/", f"{d}/work/")
    common = "--peaks " + ",".join(str(x) for x in peaks) + " " + " ".join(trainer_args)
    script = ("set -euo pipefail\n"
              "fail() { exit $1; }\n"
              "timeout() { shift 2; exec \"$@\"; }\n"
              f"LOG={d}/pod.log; FIT_TOTAL={TFW.TOTAL}; FIT_STEPS=5; MICRO_BATCH=4; TRAIN_TIMEOUT_S=600\n"
              f"COMMON='{common}'; CKPT_EVERY=300; OUT={d}/out\n"
              "exec > >(tee -a $LOG) 2>&1\n" + block + "echo \"END rc=$rc\"\n")
    (d / "launch.sh").write_text(script)
    env = {"PATH": f"{d}/bin:/usr/bin:/bin"}
    p = subprocess.Popen(["bash", str(d / "launch.sh")], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env=env)
    if kill_watcher:
        end = time.time() + 20
        while True:
            assert time.time() < end, "watcher not seen"
            r = subprocess.run(["pgrep", "-f", f"{d}/src/fit_watch.py"], capture_output=True, text=True)
            if r.stdout.strip():
                subprocess.run(["kill", "-9", *r.stdout.split()])
                break
            time.sleep(0.05)
    out = p.communicate(timeout=120)[0]
    return p.returncode, out


def test_launch_block_bash():
    with tempfile.TemporaryDirectory() as d:
        rc, out = run_block(d, [74480000000, TFW.LINE + 1, 74590000000], "--delay", "0.2", "--tail-s", "30")
        assert rc == 22, (rc, out)
        assert "FIT: STOP: step line 2 (step 1)" in out and "ABORT: FIT: peak reserved over 0.9" in out
        assert "TRAINER DONE" not in out and "NO VERDICT" not in out and "END rc" not in out
    with tempfile.TemporaryDirectory() as d:
        rc, out = run_block(d, TFW.OK, "--delay", "0.2", "--tail-s", "2.5")
        assert rc == 0 and "END rc=0" in out and "TRAINER DONE" in out, (rc, out)
        assert out.count("FIT: pass:") == 1 and "NO VERDICT" not in out and "ABORT" not in out
    with tempfile.TemporaryDirectory() as d:
        rc, out = run_block(d, TFW.OK[:3], "--delay", "0.2")
        assert rc == 0 and "END rc=0" in out and "FIT: no verdict: trainer pid" in out and "is gone" in out, out
        assert BLOCK_LAST in out
    with tempfile.TemporaryDirectory() as d:
        rc, out = run_block(d, TFW.OK, "--delay", "0.2", "--start-delay", "1.0", kill_watcher=True)
        assert rc == 0 and "END rc=0" in out and "TRAINER DONE" in out, (rc, out)
        assert "FIT: pass" not in out and "FIT: STOP" not in out and BLOCK_LAST in out, out
    print("the rendered launch block under bash with the fake trainer: over the line -> exit 22 and the trainer "
          "stopped; pass -> trainer to its end, one pass line; trainer ends early -> no verdict, NO VERDICT line; "
          "watcher killed -> trainer to its end, NO VERDICT line")


TERM_LINE = "trap 'echo \"[signal] SIGTERM: the pod is being deleted or preempted; stopping the trainer; exit 143\"; kill -TERM ${TP:-} ${FW:-} 2>/dev/null || true; exit 143' TERM"


def script_of(c, m, priority="quota"):
    with tempfile.TemporaryDirectory() as t:
        assert run(["train", c, m, "--priority", priority], t) == 0
        doc = yaml.safe_load((Path(t) / R.file_name(c, m, priority)).read_text())
    assert main_container(doc)["args"][0].splitlines()[-1] == f"exec bash /src/{R.POD_SCRIPT}"
    return R.script_text()


def test_term_trap_present():
    for c, m in sorted(PLAN_RUNS):
        for pr in R.PRIORITIES:
            lines = [l.strip() for l in script_of(c, m, pr).splitlines()]
            assert lines.count(TERM_LINE) == 1 and lines.count("trap finish EXIT") == 1
            assert lines.index(TERM_LINE) == lines.index("trap finish EXIT") + 1
            raw = script_of(c, m, pr).splitlines()
            assert len(raw[lines.index(TERM_LINE)]) - len(raw[lines.index(TERM_LINE)].lstrip()) == \
                len(raw[lines.index("trap finish EXIT")]) - len(raw[lines.index("trap finish EXIT")].lstrip())
    print("the TERM trap line is in all eight renders exactly once, right after trap finish EXIT, same indentation")


def term_harness(d):
    lines = script_of("dinov3", "F").splitlines()
    i = [k for k, l in enumerate(lines) if l.strip().startswith("finish() {")]
    j = [k for k, l in enumerate(lines) if l.strip() == TERM_LINE]
    assert len(i) == 1 and len(j) == 1 and i[0] < j[0]
    d = Path(d)
    (d / "src").mkdir()
    (d / "work").mkdir()
    (d / "bin").mkdir()
    (d / "src" / "fit_watch.py").write_text((SRC_DIR / "fit_watch.py").read_text())
    (d / "bin" / "python").symlink_to(sys.executable)
    (d / "src" / "pretrained_train.py").write_text("import time\ntime.sleep(300)\n")
    e = [k for k, l in enumerate(lines) if l.startswith("exec > >(tee -a $LOG")]
    assert len(e) == 1 and lines[e[0] + 1] == "TEE=$!"
    body = lines[e[0]] + "\n" + lines[e[0] + 1] + "\n" + "\n".join(lines[i[0]:j[0] + 1]) + "\n" + launch_block()
    body = body.replace("/src/", f"{d}/src/").replace("/work/", f"{d}/work/")
    script = ("set -euo pipefail\n"
              "fail() { DECLARED=1; exit $1; }\n"
              "timeout() { shift 2; exec \"$@\"; }\n"
              f"SMI=''; OWN=0; DECLARED=0; GPUCSV={d}/gpu.csv; : > $GPUCSV\n"
              f"LOG={d}/pod.log; FIT_TOTAL={TFW.TOTAL}; FIT_STEPS=5; MICRO_BATCH=4; TRAIN_TIMEOUT_S=600\n"
              f"COMMON=''; CKPT_EVERY=300; OUT={d}/out; CARD=x\n" + body + "echo \"END rc=$rc\"\n")
    (d / "term.sh").write_text(script)
    return d


def test_term_trap_exit_143():
    with tempfile.TemporaryDirectory() as t:
        d = term_harness(t)
        p = subprocess.Popen(["bash", str(d / "term.sh")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             env={"PATH": f"{d}/bin:/usr/bin:/bin"})
        try:
            end = time.time() + 20
            while True:
                assert time.time() < end, "trainer not started"
                r = subprocess.run(["pgrep", "-f", f"{d}/src/pretrained_train.py"], capture_output=True, text=True)
                if r.stdout.strip() and subprocess.run(["pgrep", "-f", f"{d}/src/fit_watch.py"],
                                                       capture_output=True).returncode == 0:
                    break
                time.sleep(0.05)
            time.sleep(0.3)
            p.terminate()
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                raise AssertionError("the script did not end within 20 s of SIGTERM (finish blocked on the log pipe)")
            log = (d / "pod.log").read_text()
            assert p.returncode == 143, (p.returncode, log)
            assert "[signal] SIGTERM: the pod is being deleted or preempted; stopping the trainer; exit 143" in log, log
            assert "=== exit 143" in log and "END rc" not in log, log
            alive = subprocess.run(["pgrep", "-f", f"{d}/src/"], capture_output=True, text=True).stdout.split()
            assert alive == [], alive
        finally:
            if p.poll() is None:
                p.kill()
            subprocess.run(["pkill", "-f", f"{d}/src/"])
    print("SIGTERM to the bash running the launch block during wait, with the script's real tee line: the TERM trap "
          "stops the trainer and the watcher, finish runs, exit 143, the log file ends with === exit 143")


def render_variant(c, m, priority=None):
    with tempfile.TemporaryDirectory() as t:
        args = ["train", c, m] + ([] if priority is None else ["--priority", priority])
        assert run(args, t) == 0
        name = R.file_name(c, m, priority or "quota")
        return name, (Path(t) / name).read_text()


def test_priority_quota_is_default():
    for c, m in sorted(PLAN_RUNS):
        n0, plain = render_variant(c, m)
        n1, quota = render_variant(c, m, "quota")
        assert n0 == n1 == f"job-train-{c}-{ {'J': 'j', 'F': 'f'}[m] }-s0.yaml"
        assert plain == quota
        assert "priorityClassName" not in plain
    print("--priority quota renders byte-equal to the render with no flag, for the four runs")


def test_priority_opportunistic_adds_one_line():
    for c, m in sorted(PLAN_RUNS):
        _, quota = render_variant(c, m)
        name, opp = render_variant(c, m, "opportunistic")
        assert name == f"job-train-{c}-{ {'J': 'j', 'F': 'f'}[m] }-s0-opportunistic.yaml"
        ql, ol = quota.splitlines(), opp.splitlines()
        assert ql[0].startswith("# RENDERED by jobs/render.py: ") and ol[0].startswith("# RENDERED by jobs/render.py: ")
        assert ol[0] == ql[0] + ", priority opportunistic"
        assert len(ol) == len(ql) + 2
        assert not any("L10." in l for l in ql) and sum("#   L10. PRIORITY" in l for l in ol) == 1
        added = [l for l in ol[1:] if l not in ql[1:]]
        assert [l.strip()[:11] for l in added] == ["#   L10. PR", "priorityCla"]
        assert added[1].strip() == "priorityClassName: opportunistic"
        rest = list(ol[1:])
        for a in added:
            rest.remove(a)
        assert rest == ql[1:]
        added = added[1:]
        restart = [l for l in ol if l.strip() == "restartPolicy: Never"]
        assert len(restart) == 1 and len(added[0]) - len(added[0].lstrip()) == len(restart[0]) - len(restart[0].lstrip())
        assert ol.index(added[0]) == ol.index(restart[0]) + 1
        doc = yaml.safe_load(opp)
        assert doc["spec"]["template"]["spec"]["priorityClassName"] == "opportunistic"
        assert "priorityClassName" not in doc["spec"]
        assert [l.strip() for l in ol].count("priorityClassName: opportunistic") == 1
        assert subprocess.run(["bash", "-n"], input=main_container(doc)["args"][0], text=True).returncode == 0
    print("--priority opportunistic differs from quota in the RENDERED line, the L10 header line and one priorityClassName "
          "line beside restartPolicy, for the four runs")


def test_priority_other_values_refused():
    for c, m in sorted(PLAN_RUNS):
        for pr in (None, "quota", "opportunistic"):
            assert "opportunistic2" not in render_variant(c, m, pr)[1]
    with tempfile.TemporaryDirectory() as t:
        for bad in ("opportunistic2", "Opportunistic", "", "high"):
            assert run(["train", "none", "J", "--priority", bad], t) != 0
        assert list(Path(t).iterdir()) == []
    try:
        R.render_text("none", "J", priority="opportunistic2")
        raise AssertionError("render_text accepted opportunistic2")
    except R.RenderError:
        pass
    template = R.TEMPLATE.read_text()
    anchor = R.POD_PRIORITY_OLD
    head, body = R.body_of(template)
    assert body.count(anchor) == 1
    for broken in (head + body.replace(anchor, anchor + anchor, 1), head + body.replace(anchor, "", 1)):
        try:
            R.render_text("none", "J", template_text=broken, priority="opportunistic")
            raise AssertionError("opportunistic render went on with the restartPolicy anchor not matching once")
        except R.RenderError:
            pass
    print("opportunistic2 appears in no render; any --priority value but quota and opportunistic is refused; the "
          "restartPolicy anchor must match exactly once")


def test_priority_keeps_job_identity():
    for c, m in sorted(PLAN_RUNS):
        dq = yaml.safe_load(render_variant(c, m, "quota")[1])
        do = yaml.safe_load(render_variant(c, m, "opportunistic")[1])
        assert dq["metadata"] == do["metadata"]
        assert dq["spec"]["podFailurePolicy"] == do["spec"]["podFailurePolicy"]
        assert dq["spec"]["backoffLimit"] == do["spec"]["backoffLimit"] == 3
        assert dq["spec"]["activeDeadlineSeconds"] == do["spec"]["activeDeadlineSeconds"]
        assert env_of(dq) == env_of(do)
        sq, so = main_container(dq)["args"][0], main_container(do)["args"][0]
        assert sq == so
        assert dq["spec"]["template"]["spec"]["initContainers"] == do["spec"]["template"]["spec"]["initContainers"]
        assert env_of(do)["RUN_ROOT"] == "/mnt/runs/runs"
        pq, po = dict(dq["spec"]["template"]["spec"]), dict(do["spec"]["template"]["spec"])
        assert po.pop("priorityClassName") == "opportunistic" and pq == po
        assert dq["spec"]["template"]["metadata"] == do["spec"]["template"]["metadata"]
    print("Job name, labels, out folder, claim, podFailurePolicy, deadlines, env, script and resources are identical in "
          "both variants")


if __name__ == "__main__":
    test_accepted_runs_equal_plan()
    test_replacements_exact()
    test_arithmetic()
    test_script_file_is_derived()
    test_rendered_jobs()
    test_checkout_and_hash_check()
    test_committed_renders_are_fresh()
    test_nrp_preflight()
    test_launch_block_bash()
    test_term_trap_present()
    test_term_trap_exit_143()
    test_priority_quota_is_default()
    test_priority_opportunistic_adds_one_line()
    test_priority_other_values_refused()
    test_priority_keeps_job_identity()
    print("all ok")
