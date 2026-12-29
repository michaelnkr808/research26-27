"""RUN-sampler-diag.md section 0: the Mac dry run. Ours.

Builds a scratch machine (a folder standing for /workspace) holding only the commit's files and the uploads the sheet
names, then runs the changed end of machine_setup.sh and the whole of machine_run.sh there, once per outcome of part A.
Our own scripts run for real where the Mac can (config checks, scene check, pick, the recheck's report, checkpoint compare,
gate, sampler checks, readers, guards, manifest). stope_run.sh is started with the machine's arguments and must stop at its
"needs the rented Linux machine" line; eval-fs1-r3's saved episodes then stand in for its output. The part A blocks walk
in the training blocks' dry mode; every python line they log is parsed by the called script's own argparse, and
train-fs1's saved blocks (made worse where a scenario says so) stand in for the predictions. Episode ids are written as <id>."""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
EXP = HERE.parent
REPO = EXP.parent.parent.parent
NAME = "2026-12-05-audio-into-wnm3d"
ARCHIVE = ["hear-lab/src", f"hear-lab/experiments/{NAME}", "hear-lab/experiments/2026-11-21-rung1-wnm3d-baseline",
           "hear-lab/experiments/2026-11-26-step2-audio-check", "hear-lab/experiments/2026-12-03-encoder-check",
           "hear-lab/experiments/2026-11-29-midasheng-spatial-bringup", "hear-lab/experiments/2026-11-29-scene-generator",
           "hear-lab/experiments/2026-12-01-scored-run-10s", "hear-lab/experiments/2026-11-20-route-a-checks"]
UPLOADS = ["train-inputs-v2", "train-split-v2-h20", "targeted-sets-v1", "train-fs1/actions/actions.jsonl",
           "train-fs1/runs/train/model.safetensors", "train-fs1/runs/train/config.json",
           "train-fs1/runs/train/action_normalization.json", "train-fs1/runs/train/experiment_cfg/metadata.json",
           "train-fs1/runs/train/experiment_cfg/conf.yaml"]
SCENARIOS = {"no arm breaks": ((), "SAMPLER S2"), "only S2 breaks": (("S2",), "SAMPLER S1"),
             "S1 and S2 break": (("S1", "S2"), "SAMPLER S0"),
             "S0 does not reproduce the saved run": (("S0",), "SAMPLER none: part A is not readable")}
NOT_ON_MAC = {"convert_interiorgs_to_lerobot.py", "export_poses.py"}
HOST_CHECK_ID = "0710_841546_440"
LINUX = "run mode needs the rented Linux machine"

SHIM = '''#!%(py)s
import json, os, shutil, subprocess, sys
from pathlib import Path
sys.path.insert(0, %(src)r)
import sampler_dryrun as D
sys.exit(D.shim(sys.argv[1:]))
'''


def record(kind, text):
    with open(os.environ["DIAG_DRY_LOG"], "a", encoding="utf-8") as fh:
        fh.write(f"{kind}\t{text}\n")


def fake_arm(folder: Path, name: str, broken: bool, main: Path):
    import sampler_arms as SA
    cfg = SA.load(EXP / "config-sampler-diag.yaml")
    a, d = SA.arm(cfg, name), folder / name
    d.mkdir(parents=True)
    out, n = [], 0
    with open(main / "results/train-fs1/actions/actions.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            r["input_sha256"] = f"{r['index']}"
            if broken:
                r["actions"] = [[x * 0.05, y, t] for x, y, t in r["actions"]]
            out.append(json.dumps(r) + "\n")
            n += 1
    (d / "actions.jsonl").write_text("".join(out), encoding="utf-8")
    (d / "actions_summary.json").write_text(json.dumps({"sampler": a}), encoding="utf-8")
    (folder / f"{name}.log").write_text(forward_line(a) * n, encoding="utf-8")


def forward_line(a: dict) -> str:
    import sampler_arms as SA
    e = SA.expected(a)
    return (f"WNM-3D full inference: video=(1, 9) action=(1, 32) steps={e[0]}/{e[1]} model_forwards={e[2]} "
            f"model_forwards_per_rank={e[2]} cfg={e[3]} dit_cache={e[4]} time=1.0s\n")


def opt(argv, key):
    return argv[argv.index(key) + 1]


def shim(argv) -> int:
    """python on the scratch machine."""
    main, py = Path(os.environ["DIAG_DRY_MAIN"]), sys.executable
    name = Path(argv[0]).name
    if name == "stopd_audio.py":
        from test_train_blocks import parse_with_real_parser
        parse_with_real_parser(HERE / name, argv[1:])
        record("parsed", " ".join(argv[:2]))
        return 0
    if name == "sampler_read.py" and argv[1] in ("a0", "parta"):
        runs, broken = Path(opt(argv, "--runs")), os.environ["DIAG_DRY_BREAK"].split(",")
        for s in (("S0",) if argv[1] == "a0" else ("S1", "S2")):
            if (runs.parent / f"{s}_DONE").exists() and not (runs / s).exists():
                fake_arm(runs, s, s in broken, main)
    kept = Path(os.environ["DIAG_DRY_LOG"]).parent.parent / "scenes_checked.json"
    if name == "stope_audio_service.py" and kept.exists():
        shutil.copy(kept, opt(argv, "--out"))
        record("kept", "check-scenes: the first scenario's output")
        return 0
    rc = subprocess.run([py, *argv]).returncode
    if name == "stope_audio_service.py" and rc == 0:
        shutil.copy(opt(argv, "--out"), kept)
    record("ran", f"{name} {argv[1] if len(argv) > 1 else ''} exit {rc}")
    return rc


def refused_by_stope_run(argv) -> str:
    r = subprocess.run(["/bin/bash", *argv], capture_output=True, text=True)
    text = (r.stdout + r.stderr).strip()
    return "" if r.returncode == 1 and LINUX in text else "stope_run.sh did not accept its arguments: " + text[-300:]


def stope_run(argv) -> int:
    """stope_run.sh on the scratch machine: the real script's own argument checks, then saved episodes as its output."""
    import sampler_arms as SA
    no = refused_by_stope_run(argv)
    if no:
        print(no)
        record("FAILED", no)
        return 3
    variant, root = opt(argv, "--variant"), Path(opt(argv, "--run-root"))
    saved = Path(os.environ["DIAG_DRY_MAIN"]) / "results/eval-fs1-r3" / ("plumbing" if variant == "T" else "recheck") / "runs" / variant
    dest = root / "runs" / variant
    if dest.exists():
        record("FAILED", f"{dest} exists")
        return 3
    shutil.copytree(saved, dest)
    if variant == "T":
        import stope_ckpt as CK
        import yaml
        cfg = yaml.safe_load(Path(opt(argv, "--config")).read_text(encoding="utf-8"))
        sha = cfg["server"]["trained_weights"]["metadata"]["sha256"]
        (dest / CK.REPORT_NAME).write_text(json.dumps({"complete": True, "comparison": {"passed": True},
                                                      "reads": [{"reader": x, "served_sha256": sha} for x in CK.READERS]}))
        a = SA.arm(SA.load(opt(argv, "--sampler-config")), opt(argv, "--sampler"))
        for f in dest.glob("launch_*/server.log"):
            f.write_text(forward_line(a) * 46, encoding="utf-8")
    record("accepted", f"stope_run.sh --variant {variant}" + (f" --sampler {opt(argv, '--sampler')}" if "--sampler" in argv else ""))
    return 0


def put(path: Path, text: str, mode=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(mode)


def commit_files(dest: Path):
    out = subprocess.run(["git", "ls-files", "-z", "-co", "--exclude-standard", "--", *ARCHIVE], cwd=REPO, capture_output=True, text=True)
    for f in filter(None, out.stdout.split("\0")):
        if (REPO / f).is_file():
            (dest / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / f, dest / f)


def sheet_script(sheet: str, start: str) -> str:
    text = (EXP / sheet).read_text(encoding="utf-8")
    body = text.split(f"cat > {start} <<'EOF'\n", 1)[1].split("\n    EOF\n", 1)[0]
    return "\n".join(x[4:] for x in body.splitlines()) + "\n"


def machine(base: Path, main: Path, pending: bool = False) -> Path:
    ws = base / "workspace"
    w = ws / "evalfs1"
    commit_files(w / "repo")
    x = w / "repo/hear-lab/experiments" / NAME
    for u in UPLOADS:
        src, dst = main / "results" / u, x / "results" / u
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_dir():
            for f in src.iterdir():
                if not (dst / f.name).exists():
                    (dst / f.name).symlink_to(f)
        elif not dst.exists():
            dst.symlink_to(src)
    c = x / "config-sampler-diag.yaml"
    t = re.sub(r"(?m)^(  (?:machine|quote_usd|stop_after_create_h): ).*$", r"\g<1>" + ("pending" if pending else "1"), c.read_text(encoding="utf-8"))
    c.write_text(t, encoding="utf-8")
    inputs = w / "inputs"
    shutil.copytree(main / "results/evalfs1-inputs", inputs)
    (inputs / "telephone.wav").symlink_to(main.parent / "2026-11-26-step2-audio-check/results/inputs/telephone.wav")
    for m in ("WEIGHTS_DONE", "UPLOAD_DONE"):
        (inputs / m).touch()
    (w / "out/eval-fs1/env").mkdir(parents=True)
    (w / "hrtf").mkdir()
    mat = main.parent / "2026-12-03-encoder-check/results/inputs/mp3d_material_config.json"
    put(w / "rlr-audio-propagation/RLRAudioPropagationPkg/data/mp3d_material_config.json", mat.read_text(encoding="utf-8"))
    (ws / "GN0/data/scene_datasets").mkdir(parents=True)
    (ws / "GN0/data/scene_datasets/InteriorGS").symlink_to(main / "results/eval-fs1-devset/scenes")
    (ws / "WNM-3D/checkpoints").mkdir(parents=True)
    (ws / "WNM-3D/checkpoints/wnm_3d_stage3_release").symlink_to(main / "results/wnm3d-release-5b8c08dd")
    put(ws / "miniforge3/etc/profile.d/conda.sh", "conda() { :; }\n")
    env_py = ws / "miniforge3/envs/bae/bin/python"
    env_py.parent.mkdir(parents=True)
    env_py.symlink_to(sys.executable)
    put(ws / "tr/hft2", "not-a-token")
    (base / "home").mkdir()
    bin_ = base / "bin"
    text = SHIM % {"py": sys.executable, "src": str(x / "src")}
    put(bin_ / "python", text, 0o755)
    put(bin_ / "stope_run", text.replace("D.shim(", "D.stope_run("), 0o755)
    put(bin_ / "sha256sum", '#!/bin/bash\nexec shasum -a 256 "$@"\n', 0o755)
    put(bin_ / "bash", f'''#!/bin/bash
if [ "$1" = stope_run.sh ]; then exec "{bin_ / "stope_run"}" "$@"; fi
exec /bin/bash "$@"
''', 0o755)
    return ws


def on_scratch(text: str, base: Path) -> str:
    ws = str(base / "workspace")
    return text.replace("/workspace", ws).replace("/dev/shm/hft2", f"{ws}/tr/hft2").replace("/dev/shm/hft", f"{ws}/tr/dry_hft")


def start(script: Path, args: list, base: Path, main: Path, broken) -> subprocess.CompletedProcess:
    env = dict(os.environ, HOME=str(base / "home"), PATH=f"{base / 'bin'}:{os.environ['PATH']}", TRAIN_DRY="1", TRAIN_DRY_ROOT=str(base / "workspace"),
               TRAIN_DRY_PY=sys.executable, DIAG_DRY_MAIN=str(main), DIAG_DRY_LOG=str(base / "calls.log"),
               DIAG_DRY_BREAK=",".join(broken), PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run(["/bin/bash", str(script), *args], cwd=base, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True)


def setup_tail(text: str) -> str:
    head = text.split("mkdir -p $R/env", 1)[0]
    return head + "mkdir -p $R/env\n" + text[text.index("TR=/workspace/tr; "):]


def check_block_lines(base: Path, say, fail):
    from test_train_blocks import parse_with_real_parser
    lines = [l.split("\t") for l in (base / "workspace/tr/dry.log").read_text(encoding="utf-8").splitlines() if l.startswith("DRY\t")]
    n, bad = {}, []
    for l in lines:
        block, argv = l[1], l[3:]
        if argv[0] != "python" or argv[1].startswith("-"):
            continue
        script = Path(argv[1])
        if script.name in NOT_ON_MAC:
            continue
        try:
            parse_with_real_parser(HERE / script.name if (HERE / script.name).exists() else script, argv[2:])
            n[block] = n.get(block, 0) + 1
        except Exception as exc:
            bad.append(f"{block}: {script.name}: {exc}")
    say(f"  the blocks' python lines parsed by the called script's own argparse: {json.dumps(n)}; {len(bad)} refused")
    for b in bad:
        say("  | " + b[:300])
        fail("argparse: " + b[:80])
    return lines


def main_run(a) -> int:
    lines, failures = [], []
    say, fail = lines.append, failures.append
    main = a.main / "hear-lab/experiments" / NAME
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=EXP, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", str(EXP)], cwd=EXP, capture_output=True, text=True).stdout.strip()
    say("RUN-sampler-diag.md section 0, Mac dry run (sampler_dryrun.py)")
    say(f"time {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; python {sys.version.split()[0]}")
    say(f"code: {head} {'with uncommitted changes in the experiment folder' if dirty else '(clean)'}")
    say("saved episodes and blocks stand in for every model output: no number below is a result")
    blocks = HERE / "diag_blocks"
    for name, sheet, start_of in (("setup.sh", "RUN-stope.md", "/workspace/stope/setup.sh"), ("run.sh", "RUN-eval-fs1.md", "/workspace/evalfs1/run.sh")):
        old, new = sheet_script(sheet, start_of).splitlines(), (blocks / f"machine_{name}").read_text(encoding="utf-8").splitlines()
        say("")
        say(f"$ machine_{name} against {sheet}'s {name}: the changed lines")
        for d in difflib.unified_diff(old, new, lineterm="", n=0):
            if d[:1] in "+-" and d[:3] not in ("+++", "---"):
                say("  " + d[:200])
    scratch = Path(tempfile.mkdtemp(prefix="sampler-dryrun-"))
    base = scratch / "pending"
    base.mkdir()
    ws = machine(base, main, pending=True)
    script = base / "setup.sh"
    script.write_text(on_scratch((blocks / "machine_setup.sh").read_text(encoding="utf-8"), base), encoding="utf-8")
    r = start(script, ["1"], base, main, ())
    refused = r.returncode != 0 and "REFUSED: values still pending" in r.stdout and (ws / "evalfs1/out/SETUP_FAILED").exists()
    say("")
    say(f"$ machine_setup.sh with the rental values set back to pending: {'refused before any install' if refused else 'NOT REFUSED'}")
    if not refused:
        fail("pending values not refused")
    base = scratch / "token"
    base.mkdir()
    ws = machine(base, main)
    put(base / "home/.cache/huggingface/token", "not-a-token")
    script = base / "setup.sh"
    script.write_text(on_scratch(setup_tail((blocks / "machine_setup.sh").read_text(encoding="utf-8")), base), encoding="utf-8")
    r = start(script, ["1"], base, main, ())
    refused = r.returncode != 0 and "TOKEN FILE PRESENT" in r.stdout and not (ws / "evalfs1/out/SETUP_DONE").exists()
    say(f"$ machine_setup.sh with a token file left on the disk: {'refused, no SETUP_DONE' if refused else 'NOT REFUSED'}")
    if not refused:
        fail("a token file left on the disk was not refused")
    for label, (broken, want) in SCENARIOS.items():
        base = scratch / re.sub(r"\W+", "-", label)
        base.mkdir()
        ws = machine(base, main)
        out = ws / "evalfs1/out"
        say("")
        say(f"$ scenario: {label}")
        script = base / "setup.sh"
        script.write_text(on_scratch(setup_tail((blocks / "machine_setup.sh").read_text(encoding="utf-8")), base), encoding="utf-8")
        r = start(script, [str(int(time.time()) + 11 * 3600)], base, main, broken)
        ok = r.returncode == 0 and (out / "SETUP_DONE").exists() and not list((ws / "tr").glob("*hft*"))
        say(f"  machine_setup.sh from 'TR=' on: exit {r.returncode}; {'SETUP_DONE, no token left' if ok else 'NOT AS EXPECTED'}")
        if not ok:
            fail(f"{label}: setup")
            lines.extend("  | " + x for x in (r.stdout + r.stderr).splitlines()[-15:])
            continue
        script = base / "run.sh"
        script.write_text(on_scratch((blocks / "machine_run.sh").read_text(encoding="utf-8"), base), encoding="utf-8")
        r = start(script, [head], base, main, broken)
        res = out / "eval-fs1"
        b3 = (res / "B3").exists()
        ran = {s: (res / f"parta/{s}_DONE").exists() for s in ("S0", "S1", "S2")}
        last = (res / "parta/parta.log").read_text(encoding="utf-8").splitlines()[-1] if (res / "parta/parta.log").exists() else "no parta.log"
        ok = (r.returncode == 0 and (out / "WORK_DONE").exists() and not (out / "RUN_FAILED").exists() and last == want
              and b3 == (want == "SAMPLER S0") and ran["S1"] == ran["S2"] == ("S0" not in broken))
        say(f"  machine_run.sh: exit {r.returncode}; last line '{last}'; arms run {[s for s in ran if ran[s]]}; B3 {'run' if b3 else 'not run'}; "
            f"{'as expected' if ok else 'NOT AS EXPECTED'}")
        for x in (res / "steps.log").read_text(encoding="utf-8").splitlines():
            say("  | " + x[21:][:230])
        calls = (base / "calls.log").read_text(encoding="utf-8").splitlines()
        say(f"  scripts run for real or parsed: {len(calls)}; failed: {sum(c.startswith('FAILED') for c in calls)}")
        for c in calls:
            if c.startswith("FAILED"):
                fail(f"{label}: {c[:200]}")
        if not ok:
            fail(label)
            lines.extend("  | " + x for x in (r.stdout + r.stderr).splitlines()[-25:])
        elif want == "SAMPLER S2":
            done = (res / "parta/S0_DONE").stat().st_mtime_ns
            (res / "parta/S0_DONE").rename(base / "S0_DONE")
            r = start(script, [head, "arms"], base, main, broken)
            refused = r.returncode != 0 and not list((res / "parta").glob("failed-*")) and (out / "RUN_FAILED").exists()
            say(f"  machine_run.sh <COMMIT> arms without a finished S0: {'refused, nothing moved' if refused else 'NOT REFUSED'}")
            if not refused:
                fail(f"{label}: arms without S0")
            (base / "S0_DONE").rename(res / "parta/S0_DONE")
            r = start(script, [head, "arms"], base, main, broken)
            kept = sorted(p.name for d in (res / "parta").glob("failed-*") for p in d.iterdir())
            again = (res / "parta/parta.log").read_text(encoding="utf-8").splitlines()[-1]
            ok = (r.returncode == 0 and (out / "WORK_DONE").exists() and not (out / "RUN_FAILED").exists() and again == want
                  and {"S1", "S2", "S1_DONE", "S2_DONE", "parta.json", "partb.json"} <= set(kept)
                  and (res / "parta/S1_DONE").exists() and (res / "parta/S2_DONE").exists()
                  and (res / "parta/S0_DONE").stat().st_mtime_ns == done)
            say(f"  machine_run.sh <COMMIT> arms, on this finished run: exit {r.returncode}; last line '{again}'; put aside {kept}; {'as expected' if ok else 'NOT AS EXPECTED'}")
            if not ok:
                fail(f"{label}: arms again")
                lines.extend("  | " + x for x in (r.stdout + r.stderr).splitlines()[-25:])
        if (ws / "tr/dry.log").exists():
            check_block_lines(base, say, fail)
    say("")
    say("not reachable on the Mac: the installs and downloads, the server, GN0, RLR, E1, the GPU, the model's predictions, the pose export and converter")
    say(f"DRY RUN {'PASSED' if not failures else 'FAILED: ' + '; '.join(failures)}")
    text = "\n".join(lines).replace(str(scratch), "<scratch>").replace(str(a.main), "<REPO>").replace(str(REPO), "<WORKTREE>") + "\n"
    ids = set((main / "results/evalfs1-inputs/candidates.txt").read_text(encoding="utf-8").split())
    ids |= set((main / "results/train-inputs-v2/available_ids.txt").read_text(encoding="utf-8").split())
    ids -= {HOST_CHECK_ID}
    for i in ids:
        text = text.replace(i, "<id>")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text, encoding="utf-8")
    print(text)
    if not a.keep:
        shutil.rmtree(scratch)
    else:
        print(scratch)
    return 0 if not failures else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="RUN-sampler-diag.md section 0: the Mac dry run")
    ap.add_argument("--main", type=Path, required=True, help="the main checkout, with the local results")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--keep", action="store_true")
    return main_run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
