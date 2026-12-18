"""Test of jobs/job-lp-volume-read-c-radiov4-td1.yaml and jobs/check_volume_read.py on a made-up volume.
The pod's script is cut out of the manifest and run as the pod runs it. Checked: its log is accepted unchanged by
analysis/part_a_reading.py parse_log beside the 13 saved shard logs; the checker passes when the volume equals what the
pods printed and fails when a file, a sidecar or the model differs; the pod stops on a writable mount, a missing file
and an errors file.
Run (Mac): /opt/homebrew/bin/python3.11 jobs/test_volume_read.py   (from the experiment folder)
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "analysis"))
import check_volume_read as C  # noqa: E402
import part_a_reading as P  # noqa: E402

MANIFEST = HERE / "job-lp-volume-read-c-radiov4-td1.yaml"
WANT = {7: 9, 13: 9, 14: 9}
PIN = "ab" * 32


def pod_script():
    t = MANIFEST.read_text(encoding="utf-8")
    m = re.search(r"python3 - <<'PY'\n(.*?)\n {10}PY\n", t, re.S)
    assert m, "no python heredoc in the manifest"
    return textwrap.dedent(m.group(1)) + "\n"


def name(i):
    return f"lp-td1-shard{i}of16-try1.jsonl"


def run_cfg(i):
    return {"action_mask": "all", "config": "c-radiov4", "eval_seeds": "41,42,43", "out": f"/mnt/proxy/x/{name(i)}",
            "run_dir": "/mnt/runs/runs/pairings-c-radiov4-s0", "shard": f"{i}/16", "t_d": 1, "train_seed": 0}


def body(i):
    rows = [{"benchmark": "libero_plus", "suite": "s", "episode_id": 100 * i + j, "eval_seed": s, "t_d": 1,
             "config": "c-radiov4", "train_seed": 0, "success": (i + j + s) % 2,
             "checkpoint": "/mnt/runs/runs/pairings-c-radiov4-s0"} for j in range(3) for s in (41, 42, 43)]
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)


def build(root):
    d = Path(root) / "proxy" / "rollouts" / "td1"
    d.mkdir(parents=True)
    runs = Path(root) / "runs"
    runs.mkdir()
    model = runs / "model.pt"
    model.write_bytes(b"made-up model bytes")
    pin = hashlib.sha256(model.read_bytes()).hexdigest()
    cell = Path(root) / "cell"
    cell.mkdir()
    for i in range(16):
        (d / name(i)).write_text(body(i), encoding="utf-8")
        (d / (name(i) + ".run-config.json")).write_text(json.dumps(run_cfg(i), sort_keys=True), encoding="utf-8")
        if i in WANT:
            continue
        b = body(i)
        log = (f"=== MADE-UP SHARD {i}\n=== MODEL {pin}  /mnt/runs/runs/pairings-c-radiov4-s0/model.pt\n"
               f"[rollout 1s] RUN CONFIG {json.dumps(run_cfg(i), sort_keys=True)}\n"
               f"=== FILE {name(i)} sha256 {hashlib.sha256(b.encode()).hexdigest()} bytes {len(b.encode())} "
               f"lines {b.count(chr(10))}\n{b}=== END {name(i)}\n[errors] no .errors.jsonl for this shard\n=== exit 0\n")
        (cell / f"stacking-encoders-fcd-lp-c-radiov4-s0-td1-{i}-abcde.log").write_text(log, encoding="utf-8")
    mounts = Path(root) / "mounts"
    mounts.write_text(f"a {Path(root) / 'proxy'} ceph ro,relatime 0 0\nb {runs} ceph rw,relatime 0 0\n"
                      f"b {runs} ceph ro,relatime 0 0\n", encoding="utf-8")
    return d, runs, model, cell, mounts, pin


def run_pod(root, d, model, mounts, ro=None):
    env = dict(os.environ, FCD_DIR=str(d), MODEL_PT=str(model), MOUNTS_FILE=str(mounts),
               RO_MOUNTS=ro or f"{Path(root) / 'proxy'},{Path(root) / 'runs'}", WANT_SHARDS="7,13,14", NSHARDS="16")
    r = subprocess.run([sys.executable, "-"], input=pod_script().encode(), env=env, capture_output=True)
    return r.returncode, r.stdout.decode("utf-8"), r.stderr.decode("utf-8")


def vlog(cell, text):
    p = cell / "stacking-encoders-fcd-lp-c-radiov4-s0-td1-volread-zzzzz.log"
    p.write_text(text, encoding="utf-8")
    return p


def test_pass_and_reader_unchanged():
    with tempfile.TemporaryDirectory() as t:
        d, runs, model, cell, mounts, pin = build(t)
        code, text, err = run_pod(t, d, model, mounts)
        assert code == 0, (code, text[-400:], err)
        assert text.rstrip().endswith("=== exit 0") and text.count("=== FILE ") == 3
        assert "RUN CONFIG" not in text and not re.search(r"^=== MODEL ", text, re.M)
        blocks, pins, tds = P.parse_log(text, "volume log")
        assert sorted(n for n, _ in blocks) == sorted(name(i) for i in WANT) and pins == set() and tds == []
        for n, lines in blocks:
            i = int(re.search(r"shard(\d+)of", n).group(1))
            assert "\n".join(lines) + "\n" == body(i)
        p = vlog(cell, text)
        shards, allpins, alltds = [], set(), []
        for f in sorted(cell.glob("*.log")):
            b, pp, tt = P.parse_log(f.read_text(encoding="utf-8"), str(f))
            allpins |= pp
            alltds += tt
            shards += [int(re.search(r"shard(\d+)of", n).group(1)) for n, _ in b]
        assert sorted(shards) == list(range(16)) and allpins == {pin} and set(alltds) == {1}
        bad, notes, agree, nsaved, rows_of = C.check(str(cell), str(p), WANT)
        assert bad == [] and agree == 13 and nsaved == 13 and rows_of == {7: 9, 13: 9, 14: 9}, bad
        assert C.main(["--cell-dir", str(cell), "--volume-log", str(p), "--expect-rows", "7:9,13:9,14:9"]) == 0


def test_checker_refuses_differences():
    with tempfile.TemporaryDirectory() as t:
        d, runs, model, cell, mounts, pin = build(t)
        (d / name(3)).write_text(body(3).replace('"success": 1', '"success": 0', 1), encoding="utf-8")
        code, text, _ = run_pod(t, d, model, mounts)
        bad = C.check(str(cell), str(vlog(cell, text)), WANT)[0]
        assert code == 0 and len(bad) == 1 and bad[0].startswith("shard 3: the volume file differs"), bad
    with tempfile.TemporaryDirectory() as t:
        d, runs, model, cell, mounts, pin = build(t)
        c = run_cfg(7)
        c["t_d"] = 10
        (d / (name(7) + ".run-config.json")).write_text(json.dumps(c, sort_keys=True), encoding="utf-8")
        code, text, _ = run_pod(t, d, model, mounts)
        bad = C.check(str(cell), str(vlog(cell, text)), WANT)[0]
        assert code == 0 and bad == ["shard 7: its sidecar differs from the saved shards' run config in ['t_d']"], bad
    with tempfile.TemporaryDirectory() as t:
        d, runs, model, cell, mounts, pin = build(t)
        model.write_bytes(b"another model")
        code, text, _ = run_pod(t, d, model, mounts)
        bad = C.check(str(cell), str(vlog(cell, text)), WANT)[0]
        assert code == 0 and len(bad) == 1 and bad[0].startswith("the model file on the volume has sha256"), bad
    with tempfile.TemporaryDirectory() as t:
        d, runs, model, cell, mounts, pin = build(t)
        (d / name(13)).write_text(body(13) + body(13).splitlines()[0] + "\n", encoding="utf-8")
        code, text, _ = run_pod(t, d, model, mounts)
        bad = C.check(str(cell), str(vlog(cell, text)), WANT)[0]
        assert code == 0 and any("shard 13: 1 duplicated" in b for b in bad), bad
    with tempfile.TemporaryDirectory() as t:
        d, runs, model, cell, mounts, pin = build(t)
        (d / name(14)).write_text(body(14).replace("pairings-c-radiov4-s0", "pairings-dinov3-s0"), encoding="utf-8")
        code, text, _ = run_pod(t, d, model, mounts)
        bad = C.check(str(cell), str(vlog(cell, text)), WANT)[0]
        assert code == 0 and len(bad) == 1 and bad[0].startswith("shard 14: rows carry checkpoint"), bad
    with tempfile.TemporaryDirectory() as t:
        d, runs, model, cell, mounts, pin = build(t)
        (d / name(7)).write_text(body(7).replace('"train_seed": 0', '"train_seed": 1'), encoding="utf-8")
        code, text, _ = run_pod(t, d, model, mounts)
        bad = C.check(str(cell), str(vlog(cell, text)), WANT)[0]
        assert code == 0 and len(bad) == 1 and bad[0].startswith("shard 7: rows carry train seed"), bad
    with tempfile.TemporaryDirectory() as t:
        d, runs, model, cell, mounts, pin = build(t)
        (d / name(13)).write_text("".join(body(13).splitlines(True)[:4]), encoding="utf-8")
        code, text, _ = run_pod(t, d, model, mounts)
        bad = C.check(str(cell), str(vlog(cell, text)), WANT)[0]
        assert code == 0 and bad == ["shard 13: 4 rows, the full shard has 9"], bad
    with tempfile.TemporaryDirectory() as t:
        d, runs, model, cell, mounts, pin = build(t)
        (d / "lp-td1-shard7of16-try2.jsonl").write_text(body(7), encoding="utf-8")
        code, text, _ = run_pod(t, d, model, mounts)
        bad = C.check(str(cell), str(vlog(cell, text)), WANT)[0]
        assert code == 0 and len(bad) == 1 and bad[0].startswith("shard 7: the volume folder holds other files"), bad
    with tempfile.TemporaryDirectory() as t:
        d, runs, model, cell, mounts, pin = build(t)
        code, text, _ = run_pod(t, d, model, mounts)
        next(cell.glob("*-td1-5-*.log")).unlink()
        bad = C.check(str(cell), str(vlog(cell, text)), WANT)[0]
        assert any(b.startswith("saved pod logs hold shards") for b in bad), bad


def test_pod_stops():
    with tempfile.TemporaryDirectory() as t:
        d, runs, model, cell, mounts, pin = build(t)
        mounts.write_text(f"a {Path(t) / 'proxy'} ceph rw,relatime 0 0\nb {runs} ceph ro 0 0\n", encoding="utf-8")
        code, text, _ = run_pod(t, d, model, mounts)
        assert code == 20 and "=== FILE " not in text and "=== exit 0" not in text
    with tempfile.TemporaryDirectory() as t:
        d, runs, model, cell, mounts, pin = build(t)
        (d / (name(9) + ".run-config.json")).unlink()
        code, text, _ = run_pod(t, d, model, mounts)
        assert code == 30 and "=== FILE " not in text and "=== exit 0" not in text
    with tempfile.TemporaryDirectory() as t:
        d, runs, model, cell, mounts, pin = build(t)
        (d / "lp-td1-shard13of16-try1.errors.jsonl").write_text("{}\n", encoding="utf-8")
        code, text, _ = run_pod(t, d, model, mounts)
        assert code == 32 and "[errors] no .errors.jsonl" not in text and "=== exit 0" not in text
        try:
            P.parse_log(text, "volume log")
            raise AssertionError("the reader accepted a stopped volume log")
        except P.Refused:
            pass


if __name__ == "__main__":
    test_pass_and_reader_unchanged()
    test_checker_refuses_differences()
    test_pod_stops()
    print("all ok")
