"""Checks for also_reported.py on synthetic numbers and synthetic pod logs (no 16-layer outcome is read).
Run: /opt/homebrew/bin/python3.11 -I analysis/test_also_reported.py
"""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
from fractions import Fraction as Fr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import also_reported as A
import depth_reading as R
import test_depth_reading as T

LISTED = json.loads(R.SUBSET.read_text())["episodes"]
CATEGORY = {(e["suite"], int(e["id"])): e["category"] for e in LISTED}
CLEAN16 = {"none-j": (1850, 1840, 1830), "dinov3-j": (1840, 1850, 1830), "none-f": (1830, 1820, 1810),
           "dinov3-f": (1820, 1810, 1800)}
LP16 = {"none-j": (6000, 6010, 6020), "dinov3-j": (5990, 6020, 6020), "none-f": (6100, 6100, 6100),
        "dinov3-f": (6100, 6110, 6090)}


def call(main, *args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        data = main([str(x) for x in args])
    return data, buf.getvalue()


def refused(words, *args):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            A.main([str(x) for x in args])
    except SystemExit as e:
        assert words in str(e), (words, str(e))
        assert buf.getvalue() == "", buf.getvalue()
        return
    raise AssertionError(f"accepted, expected: {words}")


def flags(name, items):
    return [x for i in items for x in (f"--{name}", i)]


def rows_of(item):
    return [json.loads(x) for f in sorted(Path(item.split("=", 1)[1]).glob("*.log")) for x in f.read_text().split("\n")
            if x.startswith('{"benchmark"')]


def by_hand(item, seed, group):
    got = [r["success"] for r in rows_of(item) if r["eval_seed"] == seed and group((r["suite"], r["episode_id"]))]
    return Fr(100 * sum(got), len(got))


def test_outcomes(d):
    R.CLEAN_REPORT = d / "clean-report.json"
    (d / "pins.json").write_text(json.dumps(T.PINS))
    make = lambda tag, bench, depth, wins, **kw: {
        c: T.write_logs(d / tag / c, c, bench, depth, w, seeds=R.SEEDS[:len(w)], **kw) for c, w in wins.items()}
    br = make("bridge", "clean", 8, {c: w[:1] for c, w in R.CLEAN8.items()})
    cl, lp = make("clean", "clean", 16, CLEAN16), make("lp", "lp", 16, LP16)
    c8, l8 = make("clean8", "clean", 8, R.CLEAN8, plain=True), make("lp8", "lp", 8, R.LP8, plain=True)
    old = flags("clean8", c8.values()) + flags("lp8", l8.values())
    data, out = call(A.main, "eight", *old)
    assert "16 layers" not in out and "joint mask: dinov3 is below none in pass 41 (-0.259)" in out
    reading = [*flags("bridge", br.values()), "--pins16", d / "pins.json", *flags("clean", cl.values()), "--no-clean8"]
    call(R.main, "clean", *reading, "--json-out", d / "clean.json")
    call(R.main, "full", *reading, *flags("lp", lp.values()), "--json-out", d / "full.json")
    new = flags("clean", cl.values())
    go = ("outcomes", "--report", d / "full.json", *old, *new, *flags("lp", lp.values()))
    data, out = call(A.main, *go, "--json-out", d / "also.json")
    for bench, items16, items8, wins in (("clean", cl, c8, CLEAN16), ("lp", lp, l8, LP16)):
        kinds = data[bench]
        assert set(kinds) == ({"all", "suite", "category"} if bench == "lp" else {"all", "suite"})
        assert len(kinds["suite"]) == 4 and (bench == "clean" or len(kinds["category"]) == 7)
        for kind, by in kinds.items():
            for c in R.CELLS:
                for i, k in enumerate(R.SEEDS):
                    assert sum(g[c]["16"][k]["successes"] for g in by.values()) == wins[c][i]
                    assert sum(g[c]["16"][k]["evaluated"] for g in by.values()) == R.SIZE[bench]
            for name in list(by)[:2] if kind != "all" else ():
                group = (lambda key: key[0] == name) if kind == "suite" else (lambda key: CATEGORY[key] == name)
                g = by[name]["dinov3-f"]
                assert [g["16"][k]["rate"] for k in R.SEEDS] == [by_hand(items16["dinov3-f"], k, group) for k in R.SEEDS]
                assert g["8"][43]["rate"] == by_hand(items8["dinov3-f"], 43, group)
                assert g["mean_16"] == sum(g["16"][k]["rate"] for k in R.SEEDS) / 3
        assert next(iter(kinds["suite"].values()))["none-j"]["passes_in_mean"] == ([41] if bench == "clean" else [41, 42, 43])
    assert "LIBERO-Plus, 16 layers, joint mask: dinov3 is below none in pass 41 (-0.100), above none in pass 42 (0.100), " \
           "equal to none in pass 43 (0.000)" in out
    assert "clean LIBERO, 16 layers, first-frame mask: dinov3 is below none in pass 41 (-0.500)" in out
    lines = out.splitlines()
    row = lambda head, c: next(x for x in lines[lines.index(head):] if x.startswith(f"  {c}: "))
    head = lambda bench, what, n: f"{bench}, {what}, {n} episodes per pass {R.TAG}"
    assert row(head("LIBERO-Plus", "all episodes", 10030), "none-j").endswith("41, 42, 43: 50.831 at 8, 59.920 at 16")
    g = data["clean"]["suite"]["libero_goal"]["none-j"]
    assert row(head("clean LIBERO", "suite libero_goal", 500), "none-j").endswith(
        f"mean over passes 41: {R.f3(g['8'][41]['rate'])} at 8, {R.f3(g['16'][41]['rate'])} at 16; 16 layers over its 3 passes "
        f"{R.f3(sum(g['16'][k]['rate'] for k in R.SEEDS) / 3)}")
    assert g["mean_16_all_passes"] == sum(g["16"][k]["rate"] for k in R.SEEDS) / 3
    assert all(R.TAG in x for x in out.splitlines() if "episodes per pass" in x or "dinov3 is" in x)
    assert json.loads((d / "also.json").read_text())["lp"]["suite"]["libero_10"]["none-j"]["8"]["41"]["evaluated"] == 2519
    print("1 ok: per suite and per category rates equal a count by hand and add up to the passes; dinov3 against none by mask, "
          "depth and pass")

    clean_only = ("outcomes", "--report", d / "clean-report.json", *flags("clean8", c8.values()), *new)
    data, out = call(A.main, *clean_only)
    assert "lp" not in data and "LIBERO-Plus: not in the report, not opened" in out
    refused("run the full stage", *clean_only, *flags("lp", lp.values()))
    refused("without a LIBERO-Plus reading", *clean_only, *flags("lp8", l8.values()))
    refused("needs --report", "outcomes", *old, *new)
    call(R.main, "bridge", *flags("bridge", br.values()), "--json-out", d / "bridge.json")
    refused("nothing may be opened yet", "outcomes", "--report", d / "bridge.json", *flags("clean8", c8.values()), *new)
    swap = lambda items, name, item: flags(name, [item] + [v for c, v in items.items() if c != item.split("=")[0]])
    other = T.write_logs(d / "other", "none-j", "lp", 16, (6000, 6010, 6021))
    refused("not the ones the report was made from", "outcomes", "--report", d / "full.json", *old, *new, *swap(lp, "lp", other))
    wrong8 = T.write_logs(d / "wrong8", "none-f", "lp", 8, (5233, 5732, 5566), plain=True)
    refused("differ from the successes in depth_reading.py", "eight", *flags("clean8", c8.values()), *swap(l8, "lp8", wrong8))
    refused("must not name the first clean report", *go, "--json-out", R.CLEAN_REPORT)
    refused("--train8 is not read in stage outcomes", *go, "--train8", "none-j=x")

    short = T.write_logs(d / "short", "none-f", "lp", 16, LP16["none-f"], drop=101)
    call(R.main, "full", *reading, *swap(lp, "lp", short), "--json-out", d / "short.json")
    three = flags("lp", [v for c, v in lp.items() if c != "none-f"])
    data, out = call(A.main, "outcomes", "--report", d / "short.json", *old, *new, *three)
    assert "LIBERO-Plus, 16 layers, none-f: not available, not opened" in out
    assert all("16" not in g["none-f"] for by in data["lp"].values() for g in by.values())
    assert "LIBERO-Plus, 16 layers, first-frame mask" not in out and "LIBERO-Plus, 16 layers, joint mask" in out
    refused("--lp needs each of", "outcomes", "--report", d / "short.json", *old, *new, *swap(lp, "lp", short))

    def lose(rows, field, name, n):
        for r in [r for r in rows if r["eval_seed"] == 41 and r["success"] and field((r["suite"], r["episode_id"])) == name][:n]:
            rows.remove(r)
    few = T.write_logs(d / "few", "none-f", "lp", 16, LP16["none-f"],
                       edit=lambda rows: lose(rows, CATEGORY.get, "Camera Viewpoints", 3))
    call(R.main, "full", *reading, *swap(lp, "lp", few), "--json-out", d / "few.json")
    data, out = call(A.main, "outcomes", "--report", d / "few.json", *old, *new, *swap(lp, "lp", few))
    lost = [(name, g["none-f"]["16"][41]) for name, g in data["lp"]["category"].items() if g["none-f"]["16"][41]["missing"]]
    assert sum(p["missing"] for _, p in lost) == 3 and "missing pass 41 " in out
    assert [name for name, _ in lost] == ["Camera Viewpoints"] and lost[0][1]["successes"] > 0
    for name, p in lost:
        assert p["rate"] == by_hand(few, 41, lambda key: CATEGORY[key] == name) == Fr(100 * p["successes"], p["evaluated"])
    kept = {}
    R.tally("none-f", d / "short", "lp", 16, R.SEEDS, T.PINS["none-f"], keep=kept)
    assert kept == {}
    R.tally("none-f", d / "few", "lp", 16, R.SEEDS, T.PINS["none-f"], keep=kept)
    assert [len(v) for v in kept.values()] == [10027, 10030, 10030]
    print("2 ok: opens only what the reading's report has read, with the same successes; an unavailable cell stays closed; "
          "missing rollouts are printed")

    j8 = {c: T.write_logs(d / "j8" / c, c, "clean", 8, w, seeds=(42, 43), plain=True)
          for c, w in (("none-j", (1840, 1830)), ("dinov3-j", (1700, 1690)))}
    R.CLEAN_REPORT.unlink()
    call(R.main, "clean", *reading[:-1], *flags("clean8", j8.values()))
    refused("--clean8-j goes with", *clean_only)
    data, out = call(A.main, *clean_only, *flags("clean8-j", j8.values()))
    assert data["clean"]["suite"]["libero_10"]["none-j"]["passes_in_mean"] == [41, 42, 43]
    pair = lambda item: flags("clean8-j", [item, j8["dinov3-j"]])
    gone = d / "j8/none-j/shard1.log"
    text = gone.read_text()
    gone.unlink()
    refused("not complete, but the clean reading used them", *clean_only, *pair(j8["none-j"]))
    gone.write_text(text)
    off = T.write_logs(d / "off", "none-j", "clean", 8, (1840, 1831), seeds=(42, 43), plain=True)
    refused("not the ones the clean reading was made from", *clean_only, *pair(off))
    key = (42, *T.KEYS["clean"][0])
    rerun = T.write_logs(d / "rerun", "none-j", "clean", 8, (1840, 1830), seeds=(42, 43), plain=True, raised=[key])
    refused("name it with --errors-read", *clean_only, *pair(rerun))
    call(A.main, *clean_only, *pair(rerun), "--errors-read", d / "rerun/shard0.log")
    call(R.main, "clean", *reading, "--after-outcome", "--json-out", d / "later.json")
    refused("description-only", "outcomes", "--report", d / "later.json", *flags("clean8", c8.values()), *new)
    lop = T.write_logs(d / "lop", "none-j", "clean", 16, CLEAN16["none-j"],
                       edit=lambda rows: lose(rows, lambda key: key[0], "libero_10", 20))
    R.CLEAN_REPORT.unlink()
    bridge = flags("bridge", br.values())
    call(R.main, "clean", *bridge, "--pins16", d / "pins.json", *swap(cl, "clean", lop), "--no-clean8")
    data, _ = call(A.main, "outcomes", "--report", d / "clean-report.json", *flags("clean8", c8.values()), *swap(cl, "clean", lop))
    p = data["clean"]["all"]["episodes"]["none-j"]["16"][41]
    suites = [g["none-j"]["16"][41]["rate"] for g in data["clean"]["suite"].values()]
    assert p["missing"] == 20 and p["rate"] == sum(suites) / 4 != Fr(100 * p["successes"], p["evaluated"])
    print("3 ok: the 8-layer joint-mask passes 42 and 43 go with a clean reading that used them, and only then")


def train_log(path, pin, start, end, steps, card="NVIDIA A100-SXM4-80GB", micro=4, code=0, model=True, scale=1.0):
    lines = [f"Wed Dec 23 {start} UTC 2026", f"CARD {card} -> --ckpt-every 300 (rule)"]
    for s in steps:
        r = {"step": s, "loss": 1.0, "loss/vae": round(scale * s / 1e5, 5), "loss/dinov3": 0.5, "loss/action": 0.25,
             "micro_batch": micro}
        lines.append((f"[train {s:7d}s] " if s != 21695 else "") + json.dumps(r))
    lines += ([f"=== MODEL {pin}  /mnt/x/model.pt"] if model else []) + [f"Thu Dec 24 {end} UTC 2026", f"=== exit {code}", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


def test_training(d):
    every = [0, *A.STEPS, 21695]
    old = {c: train_log(d / f"t8/{c}.log", R.PINS8[c], "00:00:00", "06:00:00", every, "NVIDIA L40", 8) for c in R.CELLS}
    t8 = flags("train8", [f"{c}={p}" for c, p in old.items()])
    (d / "one.json").write_text(json.dumps({"none-j": T.PINS["none-j"]}))
    pod = d / "t16/none-j"
    train_log(pod / "b.log", T.PINS["none-j"], "12:00:00", "12:00:00", every[5:])
    train_log(pod / "a.log", "", "00:00:00", "00:00:00", every[:7], code=137, model=False, scale=9.0)
    args = ("training", *t8, "--pins16", d / "one.json", "--train16", f"none-j={pod}")
    data, out = call(A.main, *args)
    new = data["training"][16]["none-j"]
    want = (9 * sum(A.STEPS[:4]) + sum(A.STEPS[4:])) / 1e6
    assert abs(new["mean_of_ten"]["loss/vae"] - want) < 1e-9 and new["last_step"]["loss/vae"] == 0.21695
    assert new["pods"] == 2 and new["wall_h"] == 36.0 and new["micro_batch"] == [4]
    assert "2 x NVIDIA A100-SXM4-80GB; micro-batch 4; 36.00 h wall time" in out and "16 layers, dinov3-f: not given" in out
    assert data["training"][8]["none-f"]["wall_h"] == 30.0 and data["training"][8]["none-f"]["cards"] == ["NVIDIA L40"]
    whole = (pod / "b.log").read_text()
    (pod / "b-early.log").write_text(whole[:whole.index("=== MODEL")] + "[gpu] x\n" * 40)
    (pod / "code.log").write_text("code: commit x checked out\n")
    data, out = call(A.main, *args)
    assert data["training"][16]["none-j"] == {**new, "skipped": ["code.log"]} and "skipped: code.log" in out
    alone = d / "alone"
    train_log(alone / "a.log", T.PINS["none-j"], "00:00:00", "01:00:00", every[:-2] + every[-1:])
    refused("no loss line for steps [21600]", *args[:-1], f"none-j={alone}")
    train_log(alone / "a.log", T.PINS["none-j"], "00:00:00", "01:00:00", every, code=1)
    refused("not the log of the finished", *args[:-1], f"none-j={alone}")
    train_log(alone / "a.log", "0" * 64, "00:00:00", "01:00:00", every)
    refused("not the log of the finished", *args[:-1], f"none-j={alone}")
    refused("--clean8 is not read in stage training", *args, "--clean8", "none-j=x")
    print("4 ok: losses of the same steps at both depths, a resumed run's later record of a step, cards, micro-batch and wall "
          "time; an unfinished run or another model is refused")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test_outcomes(Path(tmp))
        test_training(Path(tmp))
    print("all ok")
