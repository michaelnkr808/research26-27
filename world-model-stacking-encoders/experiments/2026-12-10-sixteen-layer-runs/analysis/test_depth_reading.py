"""Checks for depth_reading.py on synthetic numbers and synthetic pod logs (no 16-layer outcome is read).
Run: /opt/homebrew/bin/python3.11 -I analysis/test_depth_reading.py
"""
import contextlib
import hashlib
import io
import itertools
import json
import sys
import tempfile
from fractions import Fraction as Fr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import depth_reading as R

PINS = {c: hashlib.sha256(c.encode()).hexdigest() for c in R.CELLS}
KEYS = {b: sorted(R.expected_keys(b)) for b in ("clean", "lp")}
S8 = R.statistic({c: R.rates(w, 10030) for c, w in R.LP8.items()})
HALF_H, HALF_G, U8 = S8["H"]["mean"] / 2, S8["G"]["mean"] / 2, S8["U"]["mean"]
EPS = Fr(1, 10 ** 9)


def stat(h, g, u, hk=None):
    flat = lambda v: {"mean": Fr(v), "per_pass": {k: Fr(v) for k in R.SEEDS}}
    out = {"H": flat(h), "G": flat(g), "F": flat(Fr(g) - Fr(h)), "U": flat(u)}
    if hk:
        out["H"]["per_pass"] = dict(zip(R.SEEDS, map(Fr, hk)))
    return out


def test_reference():
    p3 = lambda s, n: [round(float(v), 3) for v in s[n]["per_pass"].values()]
    m3 = lambda s, n: round(float(s[n]["mean"]), 3)
    assert (m3(S8, "G"), m3(S8, "F"), m3(S8, "H"), m3(S8, "U")) == (9.089, -4.443, 13.533, -4.104)
    assert p3(S8, "H") == [6.461, 16.072, 18.066] and p3(S8, "U") == [-1.944, -9.013, -1.356]
    assert (round(float(HALF_H), 3), round(float(HALF_G), 3)) == (6.766, 4.545)
    c = R.statistic({k: {41: R.rates(w, 2000)[41]} for k, w in R.CLEAN8.items()})
    assert (c["H"]["mean"], c["G"]["mean"], c["U"]["mean"]) == (Fr("7.95"), Fr("6.85"), Fr("0.85"))
    assert R.mean(R.rates(R.CLEAN8["none-f"], 2000)) > 90
    own = R.read_benchmark(S8, S8, True)
    assert own["zone"] == "stays" and own["passes_disagree"] and own["u_passes_disagree"]
    assert list(own["bands"].values()) == ["middle", "high", "high"]
    print("1 ok: the 8-layer values of the PLAN (H, G, F, U, per pass, both edges, clean pass 41) and its Prediction 3")


def test_zones():
    z = lambda h, g, u=U8, s8=S8: R.zone(stat(h, g, u), s8)
    low = U8 - 2
    table = [
        (HALF_H, HALF_G + EPS, U8, "stays"), (HALF_H, HALF_G, U8, "stays by the first-frame side"),
        (HALF_H, HALF_G + EPS, low, "stays"), (HALF_H, HALF_G, low, "stays by the first-frame side"),
        (HALF_H - EPS, 9, U8, "partly shrinks"), (HALF_H - EPS, 9, low, "shrinks by the VAE-only side"),
        (HALF_H - EPS, 9, low + EPS, "partly shrinks"), (2 + EPS, 0, U8, "partly shrinks"),
        (2, HALF_G, U8, "gone"), (2, HALF_G + EPS, U8, "gone by the first-frame side"),
        (2, HALF_G, low, "shrinks by the VAE-only side"), (2, HALF_G, low + EPS, "gone"),
        (-5, -5, U8, "gone"), (-5, 9, U8, "gone by the first-frame side"), (30, 30, 0, "stays")]
    for h, g, u, want in table:
        assert z(h, g, u) == want, (float(h), float(g), float(u), want, z(h, g, u))
    for h8, g8, want in ((4, 4, "gone"), (4 - EPS, 9, "no harm to read"), (13, 4 - EPS, "no harm to read"),
                         (13, -1, "no harm to read")):
        assert z(1, 1, 0, stat(h8, g8, 0)) == want
    around = lambda *edges: sorted({Fr(e) + d for e in edges for d in (-1, -EPS, 0, EPS, 1)})
    seen = set()
    for h, g, u in itertools.product(around(2, HALF_H), around(HALF_G), around(low)):
        plan = [("stays by the first-frame side", h >= HALF_H and g <= HALF_G), ("stays", h >= HALF_H),
                ("shrinks by the VAE-only side", u <= low), ("gone", h <= 2 and g <= HALF_G),
                ("gone by the first-frame side", h <= 2), ("partly shrinks", 2 < h < HALF_H and u > low)]
        first = next(name for name, on in plan if on)
        assert z(h, g, u) == first
        seen.add(first)
    assert len(seen) == 6
    print("2 ok: every zone on, just above and just below each edge, in the PLAN's order; no harm to read under 4.0")


def test_labels():
    read = lambda h, hk, g=9, u=U8: R.read_benchmark(stat(h, g, u, hk), S8, True)
    assert read(1, (0, 1, 2))["passes_disagree"] is False and read(1, (0, 1, 2 + EPS))["passes_disagree"]
    assert read(9, (HALF_H,) * 3)["passes_disagree"] is False
    assert read(5, (HALF_H - EPS, 5, 2 + EPS))["bands"] == dict.fromkeys(R.SEEDS, "middle")
    assert R.band(Fr(2), Fr(4)) == "high"
    top = S8["H"]["mean"] + 2
    assert read(top, (top,) * 3)["labels"] == ["grows"] and read(top - EPS, (top,) * 3)["labels"] == []
    assert read(-2, (-2,) * 3)["labels"] == ["reverses"] and read(-2 + EPS, (-2,) * 3)["labels"] == []
    lo, hi = min(S8["H"]["per_pass"].values()), max(S8["H"]["per_pass"].values())
    assert read(1, (lo - EPS,) * 3)["against_8_layer_passes"] == "all three below the smallest"
    assert read(1, (lo,) * 3)["against_8_layer_passes"] == "neither"
    assert read(1, (hi + EPS,) * 3)["against_8_layer_passes"] == "all three above the largest"
    assert read(1, (hi,) * 3)["against_8_layer_passes"] == "neither"
    assert [R.u_label(Fr(v)) for v in (-2, -2 + EPS, 2 - EPS, 2)] == ["costs none", "about the same", "about the same",
                                                                     "helps none"]
    quiet = R.read_benchmark(stat(1, 1, 0), stat(3, 9, 0), True)
    assert quiet["zone"] == "no harm to read" and quiet["bands"] is None and quiet["passes_disagree"] is None
    print("3 ok: passes disagree at the band edges, grows, reverses, the U label, where the passes sit against 8 layers")


def test_cases():
    zones = ["no harm to read", "stays by the first-frame side", "stays", "shrinks by the VAE-only side", "gone",
             "gone by the first-frame side", "partly shrinks"]
    middle = {"no harm to read", "partly shrinks"}
    backed = {("gone", c): "1" for c in middle | {"gone"}} | {("stays", c): "2" for c in middle | {"stays"}} \
        | {("partly shrinks", c): "3" for c in middle | {"gone", "stays"}}
    n = 0
    for lp, dis, clean, gate, bridge, gone in itertools.product(zones, (False, True), zones, (False, True),
                                                                (False, True), ([], ["x"])):
        want = "M" if gone else "V" if not (gate and bridge) else "4" if dis else backed.get((lp, clean), "4")
        got, why = R.decide(gone, gate, bridge, {"zone": lp, "passes_disagree": dis},
                            {"zone": clean, "passes_disagree": True})
        assert got == want and why, (lp, dis, clean, gate, bridge, gone, got, want)
        n += 1
    assert R.decide([], False, False, None, None)[1] == ("baseline below the bar at 16 layers; evaluation differs from 8 "
                                                       "layers")
    print(f"4 ok: exactly one case for each of {n} combinations of zones, label, clean zone, gate, bridge and coverage")


def write_logs(folder, cell, bench, depth, wins, seeds=R.SEEDS, drop=0, shards=2, edit=None, pin=None, plain=False,
               raised=None, code=0, card="NVIDIA A100-SXM4-80GB", envs=4):
    """raised: the rollout keys (pass, suite, id) in shard 0's errors file, one line each; code: shard 0's exit code.
    card and envs: a CARD and an ENVS line, which the plain logs of the older evaluations do not all have."""
    folder.mkdir(parents=True)
    config, mask = R.CELLS[cell]
    run = (R.RUN16 if depth == 16 else R.RUN8)[cell]
    by_suite = sorted(KEYS[bench], key=lambda k: (k[1], k[0]))
    rows = []
    for k, w in zip(seeds, wins):
        for i, (suite, ep) in enumerate(by_suite[:len(by_suite) - (drop if k == seeds[0] else 0)]):
            r = {"benchmark": R.BENCH[bench], "suite": suite, "episode_id": ep, "config": config, "train_seed": 0,
                 "eval_seed": k, "checkpoint": f"/mnt/runs/runs/{run}", "success": int(i < w)}
            rows.append(r if plain else {**r, "layers": depth, "action_mask": mask})
    if edit:
        edit(rows)
    pin = pin or (PINS if depth == 16 else R.PINS8)[cell]
    for s in range(shards):
        body = [json.dumps(r) for r in rows[s::shards]]
        sha = hashlib.sha256(("\n".join(body) + "\n").encode()).hexdigest()
        shown, tail = body, ["[errors] no .errors.jsonl for this shard", "=== exit 0", ""]
        if raised and s == 0:
            jobs = [{"eval_seed": k, "suite": suite, "episode_id": ep} for k, suite, ep in raised]
            tail = [f"=== FILE r{s}.jsonl.errors.jsonl sha256 0 bytes 0 lines {len(jobs)}",
                    *(json.dumps({"job": j, "traceback": "x"}) for j in jobs),
                    f"=== END r{s}.jsonl.errors.jsonl", f"[errors] r{s}.jsonl.errors.jsonl EXISTS: read it before any outcome",
                    f"=== exit {code}", ""]
            if code:
                shown = [f"(records body not printed: pod exit 1; the file is on the PVC at /mnt/r{s}.jsonl)"]
        (folder / f"shard{s}.log").write_text("\n".join(
            [*([] if plain else [f"SRC_GIT_COMMIT=x SHARD={s} NSHARDS={shards} EVAL_TRY=1 ENVS={envs} CUDA_GRAPH=1", f"CARD {card}"]),
             f"=== MODEL {pin}  /mnt/runs/runs/{run}/model.pt", f"[rollout] finished: {len(body)} records, 1 errors in 9s", f"=== FILE r{s}.jsonl sha256 {sha} "
             f"bytes 0 lines {len(body)}", *shown, f"=== END r{s}.jsonl", *tail]))
        if shown is not body:
            (folder / f"r{s}.jsonl").write_text("\n".join(body) + "\n")
    return f"{cell}={folder}"


def call(*args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        data = R.main([str(x) for x in args])
    return data, buf.getvalue()


def refused(words, *args):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            R.main([str(x) for x in args])
    except SystemExit as e:
        assert words in str(e), (words, str(e))
        assert buf.getvalue() == "", buf.getvalue()
        return
    raise AssertionError(f"accepted, expected: {words}")


def flags(name, items):
    return [x for i in items for x in (f"--{name}", i)]


def test_files():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        R.CLEAN_REPORT = d / "clean-report.json"
        fresh = lambda: R.CLEAN_REPORT.unlink(missing_ok=True)
        (d / "pins.json").write_text(json.dumps(PINS))
        pins = ["--pins16", d / "pins.json"]
        same = {c: (R.CLEAN8[c][0],) for c in R.CELLS}
        make = lambda tag, bench, depth, wins, **kw: {
            c: write_logs(d / tag / c, c, bench, depth, w, **kw) for c, w in wins.items()}
        br = make("bridge", "clean", 8, same, seeds=(41,))
        bridge = flags("bridge", br.values())
        data, out = call("bridge", *bridge)
        assert data["bridge"]["matches"] is True and "BRIDGE: matches" in out and "CASE" not in out
        edge = write_logs(d / "edge/none-j", "none-j", "clean", 8, (1851 - 40,), seeds=(41,))
        over = write_logs(d / "over/none-j", "none-j", "clean", 8, (1851 - 41,), seeds=(41,))
        above = write_logs(d / "above/none-j", "none-j", "clean", 8, (1851 + 41,), seeds=(41,))
        swap = lambda new: flags("bridge", [new] + [v for c, v in br.items() if c != "none-j"])
        assert call("bridge", *swap(edge))[0]["bridge"]["matches"] is True
        assert "BRIDGE: bridge fails" in call("bridge", *swap(over))[1]
        assert "BRIDGE: bridge fails" in call("bridge", *swap(above))[1]

        good = {"none-j": (1850, 1840, 1830), "dinov3-j": (1840, 1830, 1820), "none-f": (1830, 1820, 1810),
                "dinov3-f": (1820, 1810, 1800)}
        cl = make("clean", "clean", 16, good)
        clean = flags("clean", cl.values())
        new = ["--no-clean8"]

        def stage(b, c, choice=new, extra=()):
            fresh()
            return call("clean", *b, *pins, *c, *choice, *extra)
        data, out = stage(bridge, clean)
        assert data["clean"]["gate"] is True and "NO CASE YET" in out and "CASE " not in out.replace("NO CASE YET", "")
        assert data["clean"]["reading"]["zone"] == "gone" and len(data["clean"]["s16"]["H"]["per_pass"]) == 1
        assert "read on pass 41 at both depths" in out and data["clean"]["reading"]["passes_disagree"] is None
        assert list(data["clean"]["s16"]["H"]["per_pass"]) == [41]
        uneven = write_logs(d / "uneven", "none-j", "clean", 16, (1950, 1800, 1700))
        others = [v for c, v in cl.items() if c != "none-j"]
        data, _ = stage(bridge, flags("clean", [uneven, *others]))
        assert data["clean"]["s16"]["G"]["mean"] == Fr(1950 - 1840, 20)
        j8 = {c: write_logs(d / "clean8" / c, c, "clean", 8, w, seeds=(42, 43), plain=True)
              for c, w in (("none-j", (1840, 1830)), ("dinov3-j", (1700, 1690)))}
        with8 = flags("clean8", j8.values())
        data, out = stage(bridge, clean, with8)
        assert data["clean"]["fallback"] is None and len(data["clean"]["s16"]["H"]["per_pass"]) == 3
        assert data["clean"]["s8"]["G"]["mean"] == Fr(1851 + 1840 + 1830 - 1714 - 1700 - 1690, 60)
        assert data["clean"]["reading"]["passes_disagree"] is False
        short8 = write_logs(d / "clean8s", "none-j", "clean", 8, (1840, 1830), seeds=(42, 43), plain=True, drop=21)
        data, _ = stage(bridge, clean, flags("clean8", [short8, j8["dinov3-j"]]))
        assert data["clean"]["fallback"] == "an 8-layer J pass is not available"

        def lopsided(rows):
            gone = [r for r in rows if r["suite"] == "libero_10" and r["eval_seed"] == 41][:20]
            for r in gone:
                rows.remove(r)
        lop = write_logs(d / "lop", "none-j", "clean", 16, (1850, 1840, 1830), edit=lopsided)
        rows = [json.loads(x) for f in sorted((d / "lop").glob("*.log")) for x in f.read_text().split("\n")
                if x.startswith("{") and '"eval_seed": 41' in x]
        per = [[r["success"] for r in rows if r["suite"] == s] for s in sorted({r["suite"] for r in rows})]
        want = sum(Fr(100 * sum(v), len(v)) for v in per) / 4
        got = stage(bridge, flags("clean", [lop, *others]))[0]["clean"]["cells"]["none-j"]["passes"][41]
        assert got["missing"] == 20 and got["rate"] == want != Fr(100 * got["successes"], got["evaluated"])
        print("5 ok: bridge at exactly 2.0 points and one rollout over, both signs; clean stage with the pass-41 fallback and "
              "with the 8-layer passes 42 and 43; the four-suite average with uneven missing rollouts")

        gone = {"none-j": (6000, 6010, 6020), "dinov3-j": (5990, 6000, 6010), "none-f": (6100, 6100, 6100),
                "dinov3-f": (6100, 6100, 6100)}
        l = make("lp", "lp", 16, gone)
        lp = flags("lp", l.values())

        def run(b=bridge, c=clean, p=lp, choice=new, extra=()):
            stage(b, c, choice, extra)
            return call("full", *b, *pins, *c, *p, *choice, *extra)
        data, out = run()
        assert data["case"]["case"] == "1" and "CASE 1: depth removes the extra harm" in out, out
        assert data["lp"]["s16"]["H"]["mean"] == Fr(1000, 10030)
        assert all(R.TAG in x for x in out.splitlines() if "mean" in x or " H: " in x)
        call("full", *bridge, *pins, *clean, *lp, *new, "--json-out", d / "out.json")
        saved = json.loads((d / "out.json").read_text())
        assert saved["case"]["case"] == "1" and saved["lp"]["s16"]["H"]["mean"]["exact"] == "100/1003"
        other = lambda items, name, new: flags(name, [new] + [v for c, v in items.items() if c != new.split("=")[0]])
        worse = write_logs(d / "worse", "dinov3-j", "lp", 16, (4500, 4500, 4500))
        assert run(p=other(l, "lp", worse))[0]["case"]["case"] == "4"
        some = write_logs(d / "some", "dinov3-j", "lp", 16, (5600, 5610, 5620))
        data, _ = run(p=other(l, "lp", some))
        assert data["case"]["case"] == "3" and data["lp"]["reading"]["zone"] == "partly shrinks"
        mixed = write_logs(d / "mixed", "dinov3-j", "lp", 16, (5990, 5600, 6010))
        assert run(p=other(l, "lp", mixed))[0]["case"]["why"].endswith('"passes disagree"')
        assert run(b=swap(over))[0]["case"] == {"case": "V", "headline": R.HEADLINE["V"],
                                                "why": "evaluation differs from 8 layers"}
        bar = write_logs(d / "bar", "none-f", "clean", 16, (1800, 1800, 1800))
        under = write_logs(d / "under", "none-f", "clean", 16, (1800, 1800, 1799))
        assert run(c=other(cl, "clean", bar))[0]["clean"]["gate"] is True
        data, out = run(c=other(cl, "clean", under))
        assert data["case"]["case"] == "V" and "GATE" in out and "LIBERO-Plus zone:" in out
        under_j = write_logs(d / "under-j", "none-j", "clean", 16, (1800, 1800, 1799))
        assert run(c=other(cl, "clean", under_j))[0]["case"]["why"] == "baseline below the bar at 16 layers"
        print("6 ok: full stage, cases 1, 3, 4 (zone, passes disagree) and V (bridge, gate at 90.0 and one rollout under "
              "in either none run)")

        c20 = write_logs(d / "c20", "none-j", "clean", 16, good["none-j"], drop=20)
        c21 = write_logs(d / "c21", "none-j", "clean", 16, good["none-j"], drop=21)
        assert run(c=other(cl, "clean", c20))[0]["case"]["case"] == "1"
        nowhere = flags("lp", [f"{c}={d / 'does-not-exist'}" for c in R.CELLS])
        data, out = run(c=other(cl, "clean", c21), p=nowhere)
        assert data["case"]["case"] == "M" and "not opened" in out and "lp" not in data
        line = next(x for x in out.splitlines() if x.startswith("clean, 16 layers, none-j"))
        assert "missing pass 41 21" in line and "/" not in line and R.TAG not in line
        p100 = write_logs(d / "p100", "none-f", "lp", 16, gone["none-f"], drop=100)
        p101 = write_logs(d / "p101", "none-f", "lp", 16, gone["none-f"], drop=101)
        assert run(p=other(l, "lp", p100))[0]["case"]["case"] == "1"
        stage(bridge, clean)
        data, out = call("full", *bridge, *pins, *other(l, "lp", p101), *clean, *new, "--json-out", d / "m.json")
        assert data["case"]["case"] == "M"
        cells = json.loads((d / "m.json").read_text())["lp"]["cells"]
        assert all(set(p) == {"evaluated", "missing"} for p in cells["none-f"]["passes"].values())
        assert "rate" in cells["none-j"]["passes"]["41"]
        data, _ = stage(bridge, other(cl, "clean", c21))
        assert not R.CLEAN_REPORT.exists()
        assert all(set(p) == {"evaluated", "missing"} for p in data["clean"]["cells"]["none-j"]["passes"].values())
        assert run(p=other(l, "lp", "none-f=MISSING"))[0]["case"]["case"] == "M"
        b21 = write_logs(d / "b21", "none-j", "clean", 8, same["none-j"], seeds=(41,), drop=21)
        unread = flags("clean", [f"{c}={d / 'does-not-exist'}" for c in R.CELLS])
        data, out = run(b=swap(b21), c=unread, p=nowhere)
        assert data["case"]["case"] == "M" and set(data) == {"tag", "pins16", "setup", "bridge", "case"} and "16-layer records not opened" in out
        three = {c: v for c, v in PINS.items() if c != "none-f"}
        (d / "three.json").write_text(json.dumps(three))
        no_f = [other(cl, "clean", "none-f=MISSING"), other(l, "lp", "none-f=MISSING")]
        three = ["--pins16", d / "three.json", *new]
        fresh()
        call("clean", *bridge, *three, *no_f[0])
        assert call("full", *bridge, *three, *no_f[0], *no_f[1])[0]["case"]["case"] == "M"
        print("7 ok: coverage at 20 and 21, 100 and 101 missing, no count of an incomplete cell in the JSON; no 16-layer record "
              "opened before the bridge, no LIBERO-Plus record before the clean passes; a run that does not exist; case M")

        last = (41, *max(KEYS["clean"], key=lambda k: (k[1], k[0])))
        first = (41, *min(KEYS["clean"], key=lambda k: (k[1], k[0])))
        raising = lambda name, **kw: write_logs(d / name, "none-j", "clean", 16, good["none-j"], **kw)
        named = lambda it: ("--errors-read", Path(it.split("=", 1)[1]) / "shard0.log")
        attempt = lambda it, *more: ("clean", *bridge, *pins, *other(cl, "clean", it), *new, *more)
        fresh()
        for name, drop, code, keys in (("resumed", 0, 0, [first]), ("again", 1, 1, [first, last, last])):
            it = raising(name, drop=drop, code=code, raised=keys)
            refused("name it with --errors-read", *attempt(it))
            data, out = run(c=other(cl, "clean", it), extra=named(it))
            cell = data["clean"]["cells"]["none-j"]
            assert data["case"]["case"] == "1" and cell["passes"][41]["missing"] == drop
            assert cell["raised_again"] == [last] * drop and cell["errors_read"] == ["shard0.log"]
            assert "none-j: read with --errors-read: shard0.log" in out
            assert (f"1 rollouts raised again and count as missing: pass 41 {last[1]} {last[2]}" in out) == bool(drop)
            fresh()
        many = [(41, *k) for k in sorted(KEYS["clean"], key=lambda k: (k[1], k[0]))[-21:]]
        it = raising("many", drop=21, code=1, raised=many * 2)
        data, out = stage(bridge, other(cl, "clean", it), extra=named(it))
        assert not data["clean"]["cells"]["none-j"]["available"] and "21 rollouts raised again" in out
        once = raising("once", drop=1, code=1, raised=[last])
        refused("raised once and has no record", *attempt(once, *named(once)))
        alien = raising("alien", raised=[(44, *last[1:])])
        refused("is not expected in this cell", *attempt(alien, *named(alien)))
        clear = raising("clear")
        refused("prints no errors file", *attempt(clear, *named(clear)))
        it = f"none-j={d / 'again'}"
        log, copy = d / "again/shard0.log", d / "again/r0.jsonl"
        text = log.read_text()
        log.write_text(text.replace("finished: ", "progress: "))
        refused("did not run to its end", *attempt(it, *named(it)))
        log.write_text(text)
        copy.write_text(copy.read_text().replace('"success": 1', '"success": 0', 1))
        refused("differs from its printed sha256", *attempt(it, *named(it)))
        copy.unlink()
        refused("is not there", *attempt(it, *named(it)))
        assert not R.CLEAN_REPORT.exists()
        print("8 ok: a shard with raised rollouts is read only when named, at its end, and with each missing rollout raised "
              "twice; their keys are printed and count under the limits")

        full = lambda choice, c=clean, b=bridge: ("full", *b, *pins, *c, *lp, *choice)
        refused("run the clean stage and commit its report first", *full(new))
        refused("there is no first clean report", "clean", *bridge, *pins, *clean, *new, "--after-outcome")
        assert "first clean report written" in stage(bridge, clean)[1]
        kept = R.CLEAN_REPORT.read_bytes()
        again = ("clean", *bridge, *pins, *clean)
        assert "equal the first clean report" in call(*again, *new)[1]
        refused("differs from the first clean report", *again, *with8)
        data, out = call(*again, *with8, "--after-outcome", "--json-out", d / "later.json")
        said = out.splitlines()
        assert said[0] == said[-2] and said[0].startswith("DESCRIPTION ONLY") and data["clean"]["fallback"] is None
        assert json.loads((d / "later.json").read_text())["description_only"] is True
        refused("must not name the first clean report", *again, *with8, "--after-outcome", "--json-out", R.CLEAN_REPORT)
        refused("differs from the first clean report", *full(with8))
        refused("differs from the first clean report", *full(new, c=other(cl, "clean", c20)))
        refused("differs from the first clean report", *full(new, c=other(cl, "clean", c21)))
        refused("differs from the first clean report", *full(new, b=swap(edge)))
        moved = {c: Path(it.split("=", 1)[1]) for c, it in cl.items()}
        logs = {f: f.read_text() for f in moved["none-f"].glob("*.log")}
        (d / "pins2.json").write_text(json.dumps({**PINS, "none-f": "1" * 64}))
        for f, text in logs.items():
            f.write_text(text.replace(PINS["none-f"], "1" * 64))
        other_pin = ["--pins16" if x == "--pins16" else d / "pins2.json" if x == pins[1] else x for x in full(new)]
        refused("differs from the first clean report", *other_pin)
        for f, text in logs.items():
            f.write_text(text)
        refused("is for stage clean only", *full(new), "--after-outcome")
        assert call(*full(new))[0]["case"]["case"] == "1" and R.CLEAN_REPORT.read_bytes() == kept
        print("9 ok: the first complete clean report is kept and is the only one the full stage takes; J passes that arrive "
              "later give a description only")

        refused("--clean is not read in stage bridge", "bridge", *bridge, *clean)
        refused("--lp is not read in stage clean", "clean", *bridge, *pins, *clean, *lp)
        refused("--bridge needs each of", "bridge", *bridge[:6])
        refused("--pins16 needs a sha256", "clean", *bridge, *clean, *new)
        refused("or --no-clean8", "clean", *bridge, *pins, *clean)
        refused("or --no-clean8", "clean", *bridge, *pins, *clean, *with8, *new)
        bare = d / "bare"
        bare.mkdir()
        (bare / "r.jsonl").write_text("{}\n")
        refused("no records in", "clean", *bridge, *pins, *clean, *flags("clean8", [f"none-j={bare}", j8["dinov3-j"]]))
        bad = lambda name, words, cell="none-j", **kw: refused(words, "clean", *bridge, *pins, *new, *other(
            cl, "clean", write_logs(d / "bad" / name, cell, "clean", 16, good[cell], **kw)))
        bad("pin", "pinned", pin="0" * 64)
        bad("depth", "layers 8", edit=lambda rows: rows[5].update(layers=8))
        bad("nolayers", "layers None", plain=True)
        bad("mask", "mask first_frame", edit=lambda rows: rows[5].update(action_mask="first_frame"))
        bad("run", "expected l16-none-j-s0", edit=lambda rows: rows[5].update(checkpoint="/mnt/runs/runs/l16-none-f-s0"))
        bad("config", "'config': 'dinov3'", edit=lambda rows: rows[5].update(config="dinov3"))
        bad("twice", "recorded twice", edit=lambda rows: rows.append(dict(rows[0])))
        bad("td", "t_d 1", edit=lambda rows: rows[5].update(t_d=1))
        bad("seed", "evaluation seed 44", edit=lambda rows: rows[5].update(eval_seed=44))
        bad("timing", "timing-only", edit=lambda rows: rows[5].update(timing_only=True))
        for old, put, words in (("=== exit 0", "=== exit 1", "exit code not 0 or an errors file"),
                                ("=== exit 0", "killed", "not a finished pod log"),
                                ('"success": 1', '"success": 0', "differs from its printed sha256"),
                                ("[errors] no .errors.jsonl", "[errors] x EXISTS", "exit code not 0 or an errors file")):
            it = write_logs(d / "bad" / words[:12] / put[:10].strip("=[ "), "none-j", "clean", 16, good["none-j"])
            f = Path(it.split("=", 1)[1]) / "shard0.log"
            f.write_text(f.read_text().replace(old, put, 1))
            refused(words, "clean", *bridge, *pins, *new, *other(cl, "clean", it))
        for name, kw, words in (("l40", {"card": "NVIDIA L40S"}, "A100 80 GB with 4; L40 or L40S with 4"),
                                ("envs8", {"envs": 8}, "A100 80 GB with 4; A100 80 GB with 8"),
                                ("l4", {"card": "NVIDIA L4"}, "expected one L40, L40S or 80 GB A100"),
                                ("small", {"card": "NVIDIA A100-PCIE-40GB"}, "expected one L40, L40S or 80 GB A100")):
            fresh()
            odd = write_logs(d / "setup" / name, "none-j", "clean", 16, good["none-j"], **kw)
            refused(words, "clean", *bridge, *pins, *new, *other(cl, "clean", odd))
            odd = write_logs(d / "setup8" / name, "none-j", "clean", 8, same["none-j"], seeds=(41,), **kw)
            refused(words, "bridge", *swap(odd))
            if name == "l40":
                stage(bridge, clean)
                odd = write_logs(d / "setup-lp", "none-j", "lp", 16, gone["none-j"], **kw)
                refused(words, "full", *bridge, *pins, *clean, *new, *other(l, "lp", odd))
        l40 = make("bridge-l40", "clean", 8, same, seeds=(41,), card="NVIDIA L40")
        l40s = write_logs(d / "bridge-l40s", "none-j", "clean", 8, same["none-j"], seeds=(41,), card="NVIDIA L40S")
        data, out = call("bridge", *other(l40, "bridge", l40s))
        assert data["bridge"]["matches"] and data["setup"] == ["L40 or L40S, 4 environments"] and "on L40 or L40S, 4 env" in out
        assert call("bridge", *bridge)[0]["setup"] == ["A100 80 GB, 4 environments"]
        print("10 ok: refused with nothing printed: two card types or two numbers of environments, another card, a later "
              "stage's records, another model, depth, mask, run, config, t_d or seed, a key twice, timing rows, an unfinished or altered log")


if __name__ == "__main__":
    test_reference()
    test_zones()
    test_labels()
    test_cases()
    test_files()
    print("all ok")
