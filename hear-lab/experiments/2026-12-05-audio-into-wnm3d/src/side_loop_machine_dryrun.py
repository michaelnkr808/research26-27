#!/usr/bin/env python3
"""RUN-side-loop.md section 1: the Mac dry run of the driving test's machine chain. Ours.

  side_loop_machine_dryrun.py --main CHECKOUT --out F [--only LABEL]     every way the run can go, each on a scratch machine

A scratch folder stands for /workspace and holds the commit's files and the uploads the sheet names. timer.sh and the whole of
side_loop_blocks/main.sh run there in the training blocks' dry mode: what needs the machine is logged, every logged python line is parsed
by the called script's own argparse, and our checks, guards and readers run for real. eval-fs1-r3's saved episodes stand in for the
two passes before the drive, made-up levels for the sound of the starts, and side_loop_dryrun.py's made-up world for the drive. No number in it is a result."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dagger_dryrun as DD
import sampler_dryrun as SD
import stopa_common as C

RUN, HOURS, INPUTS = "side-test-v1", 11, "side-test-inputs-v1"
UPLOADS = ["evalfs1-inputs", INPUTS, *(f"train-side/runs/train/{f}" for f in
           ("model.safetensors", "config.json", "experiment_cfg/metadata.json", "experiment_cfg/conf.yaml"))]
ALL = ["setup", "loopenv", "starts", "check", "recheck", "plumbing", "drive", "finish"]
FILLED = {"plan_confirmed": "'2000-01-01'", "machine": "made up", "disk_gb": 0, "quote_usd": 0, "stop_after_create_h": HOURS}
PENDING = dict.fromkeys(FILLED, "pending")


def upto(block: str, ended: bool = False) -> list:
    return ALL[:ALL.index(block) + 1] + (["finish"] if ended else [])


NONE = "OUTCOME: no reading. "
SCENARIOS = {
    "everything passes, early stops in the plumbing check": ("", ALL, ["RULE 4: 9 of 10 premature", "PLUMBING PASS", "262 of 262 drawn starts are audible", "the starts are the frozen ones", "reached 2 m: intact 262, exchanged 262, off 262; intact and exchanged both 262 of 262", "OUTCOME: read. intact against exchanged: passes: the side of the sound moves the heading. CLAIM: two-ear sound makes the robot head toward the source"]),
    "a token file left on the disk": ("token", upto("setup"), []),
    "the uploads never arrive": ("no_upload", upto("check"), ["the upload has not arrived within 0 min"]),
    "other weights than the trained ones": ("weights", upto("check"), ["REFUSED: the weights are not the trained ones"]),
    "a config that names other weights": ("config_weights", upto("check"), ["are not the files of the training run on record"]),
    "two starts that cannot be heard": ("two_silent", ALL, ["260 of 262 drawn starts are audible", "reached 2 m: intact 260, exchanged 260, off 260; intact and exchanged both 260 of 260"]),
    "a broken render": ("silent", upto("starts", True), [NONE + "THE STARTS: 251 of 262 drawn starts are audible", "11 inaudible, more than 10"]),
    "a list changed on the way": ("lists", upto("starts"), ["REFUSED: the lists are not the ones on record"]),
    "the release folder builds differently": ("release", upto("check"), ["CHECKPOINT DIFFERS"]),
    "another host": ("host", upto("starts"), ["HOST MISMATCH"]),
    "a room that does not build": ("scene", upto("starts"), ["1 do not build"]),
    "the recheck: our untrained parts change an episode": ("recheck_fail", upto("recheck"), ["RECHECK FAILED: [proposed rule] fail"]),
    "the recheck: the host itself does not repeat": ("recheck_void", upto("recheck"), ["RECHECK FAILED: [proposed rule] void"]),
    "the recheck: audio lost on the way": ("recheck_audio", upto("recheck"), ["RECHECK FAILED: Z0's plumbing"]),
    "the recheck's pass crashes": ("recheck_crash", upto("recheck"), []),
    "the plumbing check: a turn beyond the trained limit": ("turn", upto("plumbing", True), [NONE + "PLUMBING FAIL: largest right turn", "above 13.27 deg"]),
    "the plumbing check: decoded with other statistics": ("decode", upto("plumbing", True), [NONE + "PLUMBING FAIL: a read served a metadata.json other than the config's"]),
    "the plumbing check: no stop of its own": ("no_stop", upto("plumbing", True), [NONE + "PLUMBING FAIL: 0 episodes end by"]),
    "the plumbing pass dies": ("plumbing_dead", upto("plumbing", True), [NONE + "PLUMBING FAIL"]),
    "no time left for the drive": ("late", upto("drive", True), [NONE + "TIME: SKIP drive"]),
    "the first four starts do not run": ("first_dead", upto("drive", True), [NONE + "THE DRIVE IS NOT READ (exit 5): ENDED: the first starts did not all run"]),
    "a pass that is not clean": ("unclean", upto("drive", True), [NONE + "THE DRIVE IS NOT READ (exit 6): ENDED: a pass is not clean"]),
    "too slow for the other two passes": ("slow", upto("drive", True), [NONE + "THE DRIVE IS NOT READ (exit 7): ENDED: no time"]),
}


def rewrite(path: Path, change) -> None:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    path.write_text("".join(json.dumps(r) + "\n" for r in change(rows)), encoding="utf-8")


def with_first(**k):
    return lambda rows: [dict(rows[0], **k), *rows[1:]]


def fake_pass(argv, scene: str) -> int:
    import stope_ckpt as CK
    import yaml
    no = SD.refused_by_stope_run([str(HERE / "stope_run.sh"), *argv])
    config, ids, root, variant = Path(DD.opt(argv, "--config")), Path(DD.opt(argv, "--ids")), Path(DD.opt(argv, "--run-root")), DD.opt(argv, "--variant")
    if no or subprocess.run([sys.executable, str(HERE / "stope_analyze.py"), "--config", str(config), "check-config", "--ids", str(ids)]).returncode:
        print("DRY FAILED: " + (no or "check-config"))
        return 9
    d = root / "runs" / variant
    if d.exists() or scene == "recheck_crash":
        return 1
    if variant == "T" and scene == "plumbing_dead":
        d.mkdir(parents=True)
        return 1
    saved = Path(os.environ["SIDE_DRY_SAVED"]) / ("plumbing/runs/T" if variant == "T" else f"recheck/runs/{'R' if variant == 'R2' else variant}")
    shutil.copytree(saved, d)
    off = with_first(stop="made up")
    if (variant == "Z0" and scene in ("recheck_fail", "recheck_void")) or (variant == "R2" and scene == "recheck_void"):
        f = next((d / "gn0/log").glob("*.json"))
        f.write_text(json.dumps(dict(json.loads(f.read_text(encoding="utf-8")), path_length=99.0)), encoding="utf-8")
    if variant == "Z0" and scene == "recheck_audio":
        rewrite(d / "stope_server_queries.jsonl", lambda rows: rows[:-1])
    if variant == "T":
        sha = yaml.safe_load(config.read_text(encoding="utf-8"))["server"]["trained_weights"]["metadata"]["sha256"]
        C.write_json(d / CK.REPORT_NAME, {"complete": True, "comparison": {"passed": True}, "reads": [{"reader": x, "served_sha256": "0" * 64 if scene == "decode" else sha} for x in CK.READERS]})
        if scene == "turn":
            rewrite(d / "stope_client_frames.jsonl", with_first(forward=[0.0, -1.0, 0.0]))
        if scene == "no_stop":
            rewrite(d / "rung1_episodes.jsonl", lambda rows: [dict(r, stop="distance_to_goal_unchanged") for r in rows])
        if scene == "late":
            DD.put_stop(300)
    return 0


def fake_drive(argv, scene: str) -> int:
    no = SD.refused_by_stope_run([str(HERE / "stope_run.sh"), *argv])
    if no:
        print("DRY FAILED: " + no)
        return 9
    check = ["check-config", "--ids", DD.opt(argv, "--ids"), *(["--subset-of", DD.opt(argv, "--subset-of")] if "--subset-of" in argv else [])]
    if subprocess.run([sys.executable, str(HERE / "stope_analyze.py"), "--config", DD.opt(argv, "--config"), *check]).returncode:
        return 9
    if scene == "first_dead":
        return 1
    for k in ("--scenes-root", "--rlr-root", "--hrtf", "--sound", "--e1-model-dir", "--gain-file"):
        i = argv.index(k)
        argv = argv[:i] + argv[i + 2:]
    rc = subprocess.run([sys.executable, str(HERE / "side_loop_dryrun.py"), "pass", *argv]).returncode
    if scene == "unclean":
        rewrite(Path(DD.opt(argv, "--run-root")) / "runs/T/stope_server_queries.jsonl", with_first(noise_seed=7))
    return rc


def fake_starts(argv, scene: str) -> int:
    ids, out = Path(DD.opt(argv, "--ids")).read_text(encoding="utf-8").split(), Path(DD.opt(argv, "--out"))
    silent = {"two_silent": 2, "silent": 11}.get(scene, 0)
    out.parent.mkdir(parents=True)
    out.write_text("".join(json.dumps({"episode_id": e, "k": 0, "level_dbfs": -90.0 if i < silent else -30.0, "newest_dbfs": -30.0}) + "\n" for i, e in enumerate(ids)), encoding="utf-8")
    return 0


FAKES = {"starts": fake_starts, "pass": fake_pass, "drive": fake_drive, "scenes": DD.fake_scenes, "hostcheck": lambda argv, scene: 4 if scene == "host" else 0}


def machine(base: Path, main: Path, changed: dict, scene: str = "") -> Path:
    ws = base / "workspace"
    SD.commit_files(ws / "tr/repo")
    x = ws / "tr/repo/hear-lab/experiments" / SD.NAME
    for u in UPLOADS:
        src, dst = main / "results" / u, x / "results" / u
        if not src.exists():
            raise SystemExit(f"not on this Mac: results/{u}")
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(src)
    c = x / "config-eval-side.yaml"
    text = c.read_text(encoding="utf-8")
    for k, v in changed.items():
        if changed is FILLED and not re.search(rf"(?m)^ *{k}: pending$", text):
            continue
        text, n = re.subn(rf"(?m)^( *{k}: ).*$", lambda m, v=v: m.group(1) + str(v), text)
        assert n == 1, k
    w = x / "results/train-side/runs/train/model.safetensors"
    if scene == "weights":
        w.unlink()
        w.write_text("other weights", encoding="utf-8")
    if scene == "config_weights":
        w.unlink()
        w.write_text("other weights", encoding="utf-8")
        text = re.sub(r"(model\.safetensors\n    sha256: )\w+", lambda m: m.group(1) + C.sha256_file(w), text)
    if scene == "lists":
        (x / "results" / INPUTS / "starts.jsonl").write_text("", encoding="utf-8")
    if scene == "no_upload":
        text = re.sub(r"(upload_wait_min: )\d+", r"\g<1>0", text)
    c.write_text(text, encoding="utf-8")
    gn0, release = ws / "gn0/GN0", ws / "WNM-3D/checkpoints/wnm_3d_stage3_release"
    SD.put(gn0 / "configs/gn_bench/interiorgs/test_unseen.yaml", "TASK_CONFIG:\n  DATASET: {DATA_PATH: x}\n  ENVIRONMENT: {ITERATOR_OPTIONS: {SHUFFLE: true}}\n")
    p = gn0 / "data/datasets/GN_Matrix/InteriorGS/InteriorGS_test_unseen.parquet"
    p.parent.mkdir(parents=True)
    p.symlink_to(main / "results/gn-matrix-50a68253/InteriorGS/InteriorGS_test_unseen.parquet")
    shutil.copytree(main / "results/wnm3d-release-5b8c08dd", release)
    if scene == "release":
        cfg = json.loads((release / "config.json").read_text(encoding="utf-8"))
        (release / "config.json").write_text(json.dumps(dict(cfg, action_horizon=9)), encoding="utf-8")
    tr = ws / "tr"
    (tr / "dry_environ").write_bytes(b"CONTAINER_ID=123\0CONTAINER_API_KEY=not-a-key\0")
    for f in ("dry_hft", "dry_hft2", *(["dry_hf_token"] if scene == "token" else [])):
        (tr / f).write_text("not-a-token", encoding="utf-8")
    if scene != "no_upload":
        (tr / "UPLOAD_DONE").touch()
    (tr / "commit").write_text("0" * 40 + "\n", encoding="utf-8")
    SD.put(base / "drive.sh", f'exec "{sys.executable}" "{x / "src/side_loop_machine_dryrun.py"}" drive "$@"\n')
    (base / "home").mkdir()
    return ws


def shell(ws: Path, args: list, scene: str, main: Path) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TRAIN_", "SIDE_", "FS1_", "TARGETED_", "WNM_", "SETUP_", "GNM_"))}
    src = ws / "tr/repo/hear-lab/experiments" / SD.NAME / "src"
    env.update(HOME=str(ws.parent / "home"), TRAIN_DRY="1", TRAIN_DRY_ROOT=str(ws), TRAIN_DRY_PY=sys.executable, LOOP_DRY_FAKE=str(src / "side_loop_machine_dryrun.py"),
               LOOP_DRY_PASS=str(ws.parent / "drive.sh"), SIDE_DRY_SCENE=scene, SIDE_DRY_SAVED=str(main / "results/eval-fs1-r3"), SIDE_DRY_MIND="follower",
               SIDE_DRY_INPUTS=str(main / "results" / INPUTS), PYTHONDONTWRITEBYTECODE="1", **({"SIDE_RESERVE_S": "360000"} if scene == "slow" else {}))
    return subprocess.run(["bash", str(src / args[0]), *map(str, args[1:])], cwd=ws, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=7200)


def main_run(a) -> int:
    main = a.main / "hear-lab/experiments" / SD.NAME
    lines, failures = [], []
    say = lines.append
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", str(SD.EXP)], cwd=HERE, capture_output=True, text=True).stdout.strip()
    say("RUN-side-loop.md section 1, Mac dry run of the machine's chain (side_loop_machine_dryrun.py)")
    say(f"time {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; code {head} {'with uncommitted changes in the experiment folder' if dirty else '(clean)'}")
    say("saved episodes of another model and a made-up world stand in for every pass: no number below is a result")
    scratch = Path(tempfile.mkdtemp(prefix="side-loop-dryrun-"))

    def start(label, scene, changed=FILLED, hours=HOURS):
        base = scratch / re.sub(r"\W+", "-", label)
        base.mkdir()
        ws = machine(base, main, changed, scene)
        t = shell(ws, ["train_blocks/timer.sh", RUN, int(time.time()), hours, 2700], scene, main)
        return ws, ws / "tr/out" / RUN, t

    def report(label, ok, detail, out, text):
        say("")
        say(f"$ {label}: {detail}; {'as expected' if ok else 'NOT AS EXPECTED'}")
        if not ok:
            failures.append(label)
            lines.extend("  | " + x[:300] for x in text.splitlines()[-25:])
            for f in sorted((out / "blocks").glob("*.log"), key=lambda p: p.stat().st_mtime)[-2:]:
                lines.extend(f"  | {f.name}: " + x[:300] for x in f.read_text(encoding="utf-8").splitlines()[-12:])

    def walk(label):
        ws, out, t = start(label, SCENARIOS[label][0])
        return ws, out, t, shell(ws, ["side_loop_blocks/main.sh"], SCENARIOS[label][0], main)

    chosen = [x for x in SCENARIOS if a.only in (None, x)]
    with ThreadPoolExecutor(5) as pool:
        walked = dict(zip(chosen, pool.map(walk, chosen)))
    for label in chosen:
        (scene, want, texts), (ws, out, t, m) = SCENARIOS[label], walked[label]
        steps = (out / "steps.log").read_text(encoding="utf-8")
        ran = re.findall(r"main block (\w+)$", steps, re.M)
        done, failed = want[-1] == "finish", sorted(p.name for p in out.glob("*_FAILED"))
        n, bad = DD.python_lines(ws)
        last = (ws / "tr/dry.log").read_text(encoding="utf-8").splitlines()[-1].split("\t")
        missing = [x for x in texts if x not in steps]
        ok = (t.returncode == 0 and ran == want and (m.returncode == 0) == done == (out / "WORK_DONE").exists() == (not failed) and not bad and not missing
              and Path(last[4]).name == "make_manifest.py" and not (ws / "tr/dry_hft").exists() and not (ws / "tr/dry_hft2").exists())
        report(label, ok, f"ran to {ran[-1] if ran else 'nothing'} ({len(ran)} blocks), {'WORK_DONE' if done else 'stopped by ' + str(failed)}; {n} python lines parsed, {len(bad)} refused",
               out, "\n".join(bad + missing) + "\n" + m.stdout)
        for x in steps.splitlines():
            if re.search(r"PASS|FAIL|OUTCOME|TIME|SKIP|FAILED|REFUSED|DIFFERS|MISMATCH|RULE 4|ENDED|inputs ok|arrived", x) and "RULE:" not in x and "RULE (" not in x:
                say("  | " + re.sub(r"^\d{4}-\S+Z ", "", x)[:230])
        if scene == "no_upload":
            (ws / "tr/UPLOAD_DONE").touch()
            (out / "SETUP_FAILED").unlink()
            again = shell(ws, ["side_loop_blocks/main.sh", "check"], "first_dead", main)
            report(f"{label}, then they do and the chain is started again from check", again.returncode == 0 and (out / "PLUMBING_DONE").exists() and (out / "WORK_DONE").exists(),
                   "ran to the end", out, again.stdout)
        if (out / "ENDED").exists():
            again = shell(ws, ["side_loop_blocks/main.sh", "drive"], scene, main)
            report(f"{label}, started again", again.returncode == 2, "refused" if again.returncode == 2 else "NOT REFUSED", out, again.stdout)
    if not a.only:
        ws, out, t = start("the stop time left pending", "", PENDING, "pending")
        report("the stop time left pending: timer.sh", t.returncode != 0 and "REFUSED" in t.stdout, "refused, so the instance is destroyed", out, t.stdout)
        ws, out, t = start("the config left pending", "", PENDING)
        m = shell(ws, ["side_loop_blocks/main.sh"], "", main)
        report("the config left pending: the chain", m.returncode != 0 and not re.search(r"main block", (out / "steps.log").read_text(encoding="utf-8")), "refused before any set-up", out, m.stdout)
    say("")
    say("not reachable on the Mac: the installs and downloads, the server, GN0 and its simulator, the renderer, the encoder, the GPU, the model")
    say("the other early ends inside the drive (a start that fails twice, too many tries, a client that never begins, a later pass that is not clean) are walked by test_side_loop.py, Passes")
    say(f"DRY RUN {'PASSED' if not failures else 'FAILED: ' + '; '.join(failures)}")
    text = "\n".join(lines).replace(str(scratch), "<scratch>").replace(str(a.main), "<REPO>").replace(str(SD.REPO), "<WORKTREE>") + "\n"
    ids = set((main / "results" / INPUTS / "available_ids.txt").read_text(encoding="utf-8").split()) - {SD.HOST_CHECK_ID}
    for i in sorted(ids | {"_".join(i.split("_")[:2]) for i in ids}, key=len, reverse=True):
        text = text.replace(i, "<id>")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text, encoding="utf-8")
    print(text)
    if a.keep:
        print(scratch)
    else:
        shutil.rmtree(scratch)
    return 0 if not failures else 1


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in FAKES:
        return FAKES[argv[0]](argv[1:], os.environ["SIDE_DRY_SCENE"])
    ap = argparse.ArgumentParser(description="RUN-side-loop.md section 1: the Mac dry run of the machine's chain")
    ap.add_argument("--main", type=Path, required=True, help="the main checkout, with the local results")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", help="one scenario")
    ap.add_argument("--keep", action="store_true")
    return main_run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
