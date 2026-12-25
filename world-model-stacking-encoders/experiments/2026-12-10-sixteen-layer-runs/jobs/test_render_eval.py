"""Test of jobs/render_eval.py (RUN-eval.md): which Jobs it renders, what differs from the 8-layer evaluations' templates, the code
checkout, NRP's preflight, and the three pod scripts run here with a stand-in simulator and policy: their logs go through
analysis/depth_reading.py. No GPU, no cluster, no real checkpoint, no real outcome. The tests that read the pod scripts from a commit
use the last commit that changed them, so run them after committing.
Run (Mac): /opt/homebrew/bin/python3.11 jobs/test_render_eval.py   (from the experiment folder)
"""
import contextlib
import hashlib
import io
import itertools
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "analysis")]
import render_eval as E  # noqa: E402
import test_code_from_git as TG  # noqa: E402
import depth_reading as R  # noqa: E402

SHA = {c: hashlib.sha256(c.encode()).hexdigest() for c in E.CELLS}
JOBS = ([("bridge", c, "", ()) for c in E.CELLS]
        + [("smoke", c, "", ("--model-sha", SHA[c])) for c in E.CELLS]
        + [("clean", c, s, ("--model-sha", SHA[c], "--rate", "100")) for c in E.CELLS for s in ("41", "42", "43")]
        + [("lp", c, "", ("--model-sha", SHA[c], "--rate", "80")) for c in E.CELLS])


def run(args, out):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            return E.render([str(a) for a in args] + ["--out-dir", str(out)])
    except SystemExit as e:
        return 1 if e.code not in (0, None) else 0


def rendered(out, kind, cell, seed="", more=(), commit=None, card="l40"):
    args = [kind, cell, *([seed] if seed else []), "--card", card, *more, *(["--script-commit", commit] if commit else [])]
    assert run(args, out) == 0, args
    seed = seed or ("41" if kind == "bridge" else "")
    return Path(out) / f"job-{'a100-' if card == 'a100' else ''}{kind}-{cell}-s0{'-e' + seed if seed else ''}.yaml"


def script_commit():
    return subprocess.check_output(["git", "-C", str(E.REPO), "log", "-1", "--format=%H", "--",
                                    *(f"{E.JOBS_REL}/{s}" for s in E.SCRIPTS.values())], text=True).strip()


def env_of(doc):
    return TG.env_of(doc["spec"]["template"]["spec"]["containers"][0])


def test_what_it_renders():
    with tempfile.TemporaryDirectory() as t:
        names = set()
        for (kind, cell, seed, more), card in itertools.product(JOBS, E.CARDS):
            doc = yaml.safe_load(rendered(t, kind, cell, seed, more, card=card).read_text())
            other = yaml.safe_load(rendered(t, kind, cell, seed, more).read_text())
            family, gpu, products = {
                "l40": ("l16", "nvidia.com/gpu", ["NVIDIA-L40", "NVIDIA-L40S"]),
                "a100": ("l16-a100", "nvidia.com/a100", ["NVIDIA-A100-SXM4-80GB", "NVIDIA-A100-80GB-PCIe"])}[card]
            assert doc["metadata"]["name"].startswith(f"stacking-encoders-{family}-{kind}-") and env_of(doc)["FAMILY"] == family
            env, config, mask = env_of(doc), *E.CELLS[cell]
            names.add(doc["metadata"]["name"])
            layers = "8" if kind == "bridge" else "16"
            assert (env["KIND"], env["CELL"], env["CONFIG"], env["ACTION_MASK"], env["LAYERS"]) == (kind, cell, config, mask, layers)
            assert R.CELLS[cell] == (config, mask)
            assert env["RUN_DIR"].split("/")[-1] == (R.RUN8 if kind == "bridge" else R.RUN16)[cell]
            assert env["EXPECT_MODEL_SHA"] == (R.PINS8 if kind == "bridge" else SHA)[cell]
            spec = doc["spec"]["template"]["spec"]
            terms = spec["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
            assert terms[0]["matchExpressions"][0]["values"] == products and len(terms) == 1
            assert env["ENVS"] == "4" and env["CUDA_GRAPH"] == "1"
            if kind == "bridge":
                assert (env["ROLLOUT_CAP_S"], spec["activeDeadlineSeconds"]) == {"none": ("16800", 19200), "dinov3": ("24900", 27000)}[config]
            assert doc["spec"]["activeDeadlineSeconds"] >= 604800 + 3 * spec["activeDeadlineSeconds"]
            res = spec["containers"][0]["resources"]
            for part in res.values():
                assert {k: v for k, v in part.items() if "nvidia" in k} == {gpu: "1"}
            text = yaml.safe_dump(other).replace("nvidia.com/gpu: '1'", f"{gpu}: '1'").replace("stacking-encoders-l16-", f"stacking-encoders-{family}-")
            text = text.replace("name: FAMILY\n          value: l16\n", f"name: FAMILY\n          value: {family}\n")
            for a, b in zip(["NVIDIA-L40\n", "NVIDIA-L40S\n"], products):
                text = text.replace(f"- {a}", f"- {b}\n")
            assert yaml.safe_load(text) == doc, (kind, cell, seed)
            assert res["requests"]["memory"] == ("28Gi" if kind == "bridge" else "36Gi")
            assert res["limits"]["memory"] == ("33Gi" if kind == "bridge" else "43Gi")
            assert "priorityClassName" not in spec and "tolerations" not in spec
            assert doc["spec"]["ttlSecondsAfterFinished"] == 604800
            has_token = any(e["name"] == "HF_TOKEN" for e in spec["containers"][0]["env"])
            assert has_token == (config == "dinov3")
            if kind != "smoke":
                assert int(env["NSHARDS"]) == doc["spec"]["completions"] == doc["spec"]["maxFailedIndexes"]
        assert len(names) == 2 * len(JOBS) == 48 and all(len(n) <= 57 for n in names)
        assert run(["bridge", "none-j"], t) != 0 and run(["bridge", "none-j", "--card", "l4"], t) != 0
        for bad in (["bridge", "none"], ["bridge", "none-j", "42"], ["bridge", "none-j", "--model-sha", SHA["none-j"]],
                    ["clean", "none-j", "41"], ["clean", "none-j", "44", "--model-sha", SHA["none-j"], "--rate", "100"],
                    ["clean", "none-j", "41", "--model-sha", SHA["none-j"]], ["lp", "none-j", "--rate", "100"],
                    ["lp", "none-j", "--model-sha", E.RUN8["none-j"][1], "--rate", "100"],
                    ["smoke", "none-j"], ["smoke", "none-j", "--model-sha", SHA["none-j"], "--rate", "100"],
                    ["bridge", "none-j", "--parallel", "5"], ["bridge", "none-j", "--script-commit", "0" * 40],
                    ["bridge", "none-j", "--script-commit", E.EVAL_COMMIT]):
            assert run([*bad, "--card", "l40"], t) != 0 and run([*bad, "--card", "a100"], t) != 0, bad
    assert E.times(500, 215, 4, 2)[:2] == (16800, 19200) and E.times(1881, 140, 16, 4)[0] == 96800
    print("1 ok: 24 Jobs (4 bridge, 4 smoke, 12 clean, 4 LIBERO-Plus) for each card: cell, checkpoint, pin, mask and depth as "
          "depth_reading.py expects them; the A100 Jobs differ from the L40 ones in card, name and FAMILY only; anything else is refused")


def test_protocol_unchanged():
    flags = lambda text, kind: [l.strip() for l in text.splitlines() if l.strip().startswith(("COMMON=", "BASE="))][0]
    for kind, path in E.TEMPLATES.items():
        old, new = path.read_text(), (HERE / E.SCRIPTS[kind]).read_text()
        assert new == E.derive(kind)[1], f"run render_eval.py script: {E.SCRIPTS[kind]} is not the derived one"
        a = flags(old, kind).replace("/work/full-subset.json", "/src/full-subset.json")
        assert flags(new, kind).replace(" --expect-layers $LAYERS", "") == a and "--expect-layers $LAYERS" in new
        run_lines = lambda text: [l.strip() for l in text.splitlines() if "python /src/rollout.py run" in l]
        assert run_lines(old) == run_lines(new)
        want = {e["name"]: e.get("value") for e in yaml.safe_load(E.body(old))["spec"]["template"]["spec"]["containers"][0]["env"]}
        have = {e["name"]: e.get("value") for e in yaml.safe_load(E.derive(kind)[0])["spec"]["template"]["spec"]["containers"][0]["env"]}
        added = {"SCRIPT_GIT_COMMIT", "CODE_SHA256", "FAMILY", "KIND", "CELL", "LAYERS", "ACTION_MASK"}
        assert set(have) - set(want) == added and all(have[k] == v for k, v in want.items() if k != "SRC_GIT_COMMIT")
    three = ["lp_eval.py", "proxy_wam.py", "rollout.py"]
    for commit, want in (("3d2a1cb", ["rollout.py"]), ("92edabcb", three), ("2a9c0583", three),
                         ("2b9d39ce", ["extract_fastwam.py", "extract_features.py", *three])):
        changed = subprocess.check_output(["git", "-C", str(E.REPO), "diff", "--name-only", commit, E.EVAL_COMMIT, "--",
                                           *(f"{E.DIR}/src/{k}" for k in E.EVAL_KEYS)], text=True).split()
        assert [c.split("/")[-1] for c in changed] == want, (commit, changed)
    print("2 ok: the rollout command and the environment are the 8-layer templates' but for --expect-layers and the names; the files "
          "that differ from the four commits of the 8-layer passes are the ones RUN-eval.md names")


def test_checkout():
    commit = script_commit()
    found = sorted((Path.home() / ".claude/plugins/cache/sdsc-marketplace/nrp-nautilus").glob(
        "*/skills/nrp/scripts/nrp_preflight.py"))
    assert found, "NRP's preflight is not installed: claude plugin install nrp-nautilus@sdsc-marketplace"
    with tempfile.TemporaryDirectory() as t:
        for (kind, cell, seed, more), card in itertools.product(JOBS, E.CARDS):
            p = rendered(t, kind, cell, seed, more, commit, card)
            assert E.G.problems(p.read_text()) == [] and "FILL_" not in p.read_text(), p.name
            r = subprocess.run([sys.executable, str(found[-1]), str(p)], capture_output=True, text=True)
            assert r.returncode == 0 and r.stdout.splitlines()[-1] == "RESULT=ok", (r.stdout, r.stderr)
        for kind, cell in (("bridge", "none-j"), ("lp", "dinov3-f"), ("smoke", "none-j")):
            more = next(m for k, c, _, m in JOBS if (k, c) == (kind, cell))
            template = "clean" if kind == "bridge" else kind
            doc = yaml.safe_load(rendered(t, kind, cell, "", more, commit).read_text())
            files = E.G.read_files(E.sources(template, commit))
            assert ("full-subset.json" in files) == (kind == "lp") and len(files) == (13 if kind == "lp" else 12)
            TG.exercise(doc, E.SCRIPTS[template], files)
    print(f"3 ok: all 24 Jobs of each card pass compute/code_from_git.py's check and NRP preflight {found[-1].parents[3].name} (RESULT=ok); the "
          "init container brings exactly the pinned files, a changed one exits 19 before the pod script")


STUBS = {
    "nvidia-smi": '#!/bin/bash\ncase "$*" in *query-gpu=name*) echo "$FAKE_CARD";; *utilization*) while :; do echo '
                  '"2026/12/23 00:00:00.000, 70 %, 30000 MiB"; sleep 0.2; done;; *) echo smi;; esac\n',
    "timeout": '#!/bin/bash\nshift 2; exec "$@"\n',
    "nproc": "#!/bin/bash\necho 4\n",
    "df": "#!/bin/bash\necho df\n",
    "stat": '#!/bin/bash\nwc -c < "$3"\n',
    "sha256sum": '#!/bin/bash\ncase "$*" in\n*model.pt) echo "$FAKE_SHA  $1";;\n"-c -") read -r want path; case "$path" in '
                 '*task_classification.json) echo ok;; *) [ "$(/sbin/sha256sum "$path" | cut -c1-64)" = "$want" ];; esac;;\n'
                 '*) exec /sbin/sha256sum "$@";;\nesac\n',
}
FAKE_ROLLOUT = '''
import argparse, json, os, sys
sys.path.insert(0, os.environ["SRC"])
p = argparse.ArgumentParser(allow_abbrev=False)
for f in ("run-dir", "t5", "vae-path", "tasks", "clean-seed", "order-seed", "monitor-s", "shard", "envs", "out", "subset", "eval-seeds",
          "clean", "expect-layers", "lp-timing-shard"):
    p.add_argument("--" + f)
p.add_argument("--timing-only", action="store_true")
p.add_argument("--cuda-graph", action="store_true")
a = p.parse_args(sys.argv[3:])
assert sys.argv[1].endswith("/rollout.py") and sys.argv[2] == "run" and a.cuda_graph
env = os.environ
i, n = map(int, a.shard.split("/"))
if a.subset:
    keys = sorted((e["suite"], int(e["id"])) for e in json.load(open(a.subset))["episodes"])
    jobs = [("libero_plus", s, e, k) for k in map(int, a.eval_seeds.split(",")) for s, e in keys]
else:
    jobs = [("libero", s, e, int(a.clean_seed or 41)) for s, e in sorted(map(tuple, json.load(open(env["CLEAN_KEYS"]))), key=lambda x: x[::-1])]
if a.timing_only:
    jobs = jobs[:40]
wins = int(env["WINS"])
done = {(r["benchmark"], r["suite"], r["episode_id"], r["eval_seed"]) for r in map(json.loads, open(a.out))} if os.path.exists(a.out) else set()
bad = json.loads(env.get("RAISES", "[]"))
rec = err = 0
order = {j: x for x, j in enumerate(jobs)}
with open(a.out, "a") as f:
    for j in jobs[i::n]:
        if j in done:
            continue
        if [j[1], j[2]] in bad:
            open(a.out + ".errors.jsonl", "a").write(json.dumps({"job": dict(zip(("benchmark", "suite", "episode_id", "eval_seed"), j)),
                                                               "traceback": "x"}) + "\\n")
            err += 1
            continue
        r = dict(zip(("benchmark", "suite", "episode_id", "eval_seed"), j), config=env["CONFIG"], train_seed=0, checkpoint=a.run_dir.replace(env["ROOT"], ""),
                 layers=int(a.expect_layers), action_mask=env["ACTION_MASK"])
        r.update({"timing_only": True} if a.timing_only else {"success": int(order[j] % (len(jobs) // (3 if a.subset else 1)) < wins)})
        f.write(json.dumps(r) + "\\n")
        rec += 1
print(f"[rollout 1s] finished: {rec} records, {err} errors in 1s", flush=True)
sys.exit(1 if err else 0)
'''


class Pod:
    """Runs the pod script of a rendered Job with /mnt, /src and /work in a temporary folder."""

    def __init__(self, root):
        self.root = Path(root)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        for name, text in STUBS.items():
            (self.bin / name).write_text(text)
        (self.bin / "python").write_text(f'#!/bin/bash\nexec {sys.executable} {self.root}/fake.py "$@"\n')
        for f in self.bin.iterdir():
            f.chmod(0o755)
        (self.root / "fake.py").write_text(FAKE_ROLLOUT)
        self.src = self.root / "src"
        self.src.mkdir()
        for n in ("setup_env.sh", "setup_sim.sh", "rollout.py"):
            (self.src / n).write_text("")
        (self.src / "env_bundle.sh").write_text("echo restored\n")
        (self.src / "full-subset.json").write_bytes(R.SUBSET.read_bytes())
        for c in E.CELLS:
            for d in (E.RUN8[c][0], f"/mnt/runs/runs/l16-{c}-s0"):
                p = self.root / d.strip("/")
                p.mkdir(parents=True)
                (p / "model.pt").write_text("x")
                if c.endswith("-f"):
                    (p / "config.json").write_text('{"action_mask": "first_frame"}')

    def go(self, yaml_path, log, shard=0, **change):
        doc = yaml.safe_load(yaml_path.read_text())
        env = env_of(doc)
        env |= {"SHARD": str(shard), "SRC_GIT_COMMIT": "a" * 40, "SCRIPT_GIT_COMMIT": "b" * 40, "FAKE_CARD": "NVIDIA L40S",
                "FAKE_SHA": env["EXPECT_MODEL_SHA"], "SRC": str(self.src), "ROOT": str(self.root), "WINS": "1800", "CLEAN_KEYS": str(R.CLEAN_KEYS),
                "PATH": f"{self.bin}:/usr/bin:/bin:/sbin"} | change
        env = {k: v.replace("/mnt/", f"{self.root}/mnt/").replace("/work", f"{self.root}/work") if k in ("RUN_DIR", "SIM_DIR") else v
               for k, v in env.items()}
        kind = "clean" if env["KIND"] == "bridge" else env["KIND"]
        text = (HERE / E.SCRIPTS[kind]).read_text()
        for a in ("/mnt/proxy", "/mnt/runs", "/src", "/work"):
            text = text.replace(a, f"{self.root}{a}")
        text = text.replace("TEE=$!", "TEE=0")
        r = subprocess.run(["/bin/bash", "-c", text], env=env, capture_output=True, text=True, timeout=120)
        out = r.stdout.replace(str(self.root), "")
        assert f"=== exit {r.returncode}" in out, (r.returncode, out[-3000:], r.stderr[-2000:])
        if log:
            Path(log).parent.mkdir(parents=True, exist_ok=True)
            Path(log).write_text(out)
        return r.returncode, out


def test_pod_scripts():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        pod = Pod(t)
        args = []
        for c in E.CELLS:
            f = rendered(t / "y", "bridge", c, card="a100")
            for s in range(4):
                rc, out = pod.go(f, t / "logs/bridge" / c / f"{s}.log", s, WINS=str(R.CLEAN8[c][0]), FAKE_CARD="NVIDIA A100 80GB PCIe")
                assert rc == 0 and "CARD NVIDIA A100 80GB PCIe" in out and "/mnt/proxy/rollouts/l16-a100/bridge/" in out and "--expect-layers 8" in out, out[-2000:]
            args += ["--bridge", f"{c}={t / 'logs/bridge' / c}"]
        with contextlib.redirect_stdout(io.StringIO()):
            data = R.main(["bridge", *args])
        assert data["bridge"]["matches"] is True and all(v == 0 for v in data["bridge"]["difference"].values())
        assert data["setup"] == ["A100 80 GB, 4 environments"] and not (t / "mnt/proxy/rollouts/l16").exists()
        f = rendered(t / "y", "bridge", "none-j", card="a100")
        for card in ("NVIDIA L40S", "NVIDIA A100-PCIE-40GB", "NVIDIA A40"):
            rc, out = pod.go(f, None, 1, FAKE_CARD=card)
            assert rc == 15 and "is not the card of the l16-a100 Jobs" in out, (card, rc, out[-1500:])
        f = rendered(t / "y8", "bridge", "none-j", more=("--envs", "8"), card="a100")
        rc, out = pod.go(f, None, 0, FAKE_CARD="NVIDIA A100-SXM4-80GB")
        assert rc == 0 and "MODE: fresh" in out and "COMPLETE:" not in out and "finished: 500 records" in out and "--envs 8" in out

        f = rendered(t / "y", "bridge", "none-j")
        rc, out = pod.go(f, None, 0)
        assert rc == 0 and "COMPLETE:" not in out and "MODE: fresh" in out
        rc, out = pod.go(f, None, 0)
        assert rc == 0 and "COMPLETE:" in out and "PHASE restore" not in out and "=== MODEL " in out and "=== FILE " in out
        rec = next((t / "mnt/proxy/rollouts/l16/bridge/none-j/envs4").glob("*shard0of4*try1.jsonl"))
        rec.write_text("".join(rec.read_text().splitlines(keepends=True)[:499]))
        rc, out = pod.go(f, None, 0)
        assert rc == 0 and "COMPLETE:" not in out and "MODE: resume" in out and "finished: 1 records" in out, out[-1500:]
        errors = rec.with_name(rec.name + ".errors.jsonl")
        errors.write_text("{}\n")
        rc, out = pod.go(f, None, 0)
        assert rc == 0 and "COMPLETE:" not in out and "PHASE restore" in out, out[-1500:]
        errors.unlink()
        for change, code, words in (({"FAKE_CARD": "NVIDIA A100-SXM4-80GB"}, 15, "not the card"), ({"FAKE_CARD": "NVIDIA L4"}, 15, "not the card"), ({"FAKE_SHA": "0" * 64}, 13, "differs from the pinned"),
                                    ({"ACTION_MASK": "first_frame"}, 13, "carries action mask all"),
                                    ({"LAYERS": "16"}, 10, "with LAYERS 16"), ({"RUN_DIR": "/mnt/runs/none"}, 15, "is missing")):
            rc, out = pod.go(f, None, 1, **change)
            assert rc == code and words in out and '"success"' not in out, (change, rc, out[-1500:])
        print("4 ok: the four A100 bridge Jobs' pod scripts, run here with a stand-in rollout, give logs that depth_reading.py reads "
              "as the planted rates, in their own folder; another number of environments starts afresh; a finished shard ends before the restore; a wrong card, checkpoint, mask or depth stops")

        more = ("--model-sha", SHA["dinov3-f"], "--rate", "100")
        f = rendered(t / "y", "clean", "dinov3-f", "42", more)
        d = t / "logs/clean"
        first = json.loads(R.CLEAN_KEYS.read_text())
        bad = sorted(map(tuple, first), key=lambda x: x[::-1])[0]
        for s in range(4):
            raises = {"RAISES": json.dumps([bad])} if s == 0 else {}
            rc, out = pod.go(f, d / f"{s}.log", s, **raises)
            assert rc == (1 if s == 0 else 0)
        pin = lambda **kw: R.tally("dinov3-f", d, "clean", 16, (42,), SHA["dinov3-f"], **kw)
        for why in ("name it with --errors-read", "raised once"):
            try:
                pin(errors_read={(d / "0.log").resolve()} if why == "raised once" else ())
                raise AssertionError("accepted")
            except SystemExit as e:
                rec = next((t / "mnt/proxy/rollouts/l16/clean/dinov3-f/envs4").glob("*shard0of4*try1.jsonl"))
                (d / rec.name).write_bytes(rec.read_bytes())
                assert why in str(e) or "is not there" in str(e), e
        rc, out = pod.go(f, d / "0.log", 0, RAISES=json.dumps([bad]))
        (d / rec.name).write_bytes(rec.read_bytes())
        got = pin(errors_read={(d / "0.log").resolve()})
        assert rc == 1 and got["passes"][42]["missing"] == 1 and got["raised_again"] == [(42, *bad)]
        rc, out = pod.go(f, d / "0.log", 0)
        assert rc == 0 and pin(errors_read={(d / "0.log").resolve()})["passes"][42]["missing"] == 0
        print("5 ok: a rollout that raises fails its shard only, its log withholds the records and prints the errors file; read "
              "when named after a second raise, and complete after a rerun that succeeds")

        a100 = {"FAKE_CARD": "NVIDIA A100-SXM4-80GB"}
        f = rendered(t / "y", "lp", "none-f", "", ("--model-sha", SHA["none-f"], "--rate", "80"), card="a100")
        d = t / "logs/lp"
        for s in range(16):
            rc, out = pod.go(f, d / f"{s}.log", s, WINS="5000", **a100)
            assert rc == 0 and "--expect-layers 16" in out, out[-1500:]
        got = R.tally("none-f", d, "lp", 16, R.SEEDS, SHA["none-f"])
        assert [p["successes"] for p in got["passes"].values()] == [5000] * 3 and got["available"]
        assert got["setups"] == [("A100 80 GB", 4)] and pod.go(f, None, 0)[0] == 15
        rc, out = pod.go(f, None, 0, **a100)
        assert rc == 0 and "COMPLETE:" in out and "PHASE restore" not in out, out[-1500:]
        (pod.src / "full-subset.json").write_text("{}")
        rc, out = pod.go(f, None, 1, EVAL_TRY="2", **a100)
        assert rc == 21 and "differs from the committed episode list" in out
        f = rendered(t / "y", "smoke", "none-j", "", ("--model-sha", SHA["none-j"]), card="a100")
        assert pod.go(f, None)[0] == 15
        rc, out = pod.go(f, None, **a100)
        assert rc == 0 and out.count("=== FILE ") == 2 and '"success"' not in out and '"timing_only": true' in out, out[-2000:]
        assert "[cgroup] anon max" in out and "--lp-timing-shard" in out and "--expect-layers 16" in out
        print("6 ok: on the A100, the 16 LIBERO-Plus shards read back as the planted passes, another episode list stops (21); the smoke prints "
              "timing records and no outcome")


if __name__ == "__main__":
    test_what_it_renders()
    test_protocol_unchanged()
    test_pod_scripts()
    test_checkout()
    print("all ok")
