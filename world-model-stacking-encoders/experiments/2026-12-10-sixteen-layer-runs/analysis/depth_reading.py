"""Reading of experiments/2026-12-10-sixteen-layer-runs (PLAN "Statistic", "Evaluations", "Reading rule", "What each
outcome leads to"): the bridge check, the validity gate, H on clean LIBERO and LIBERO-Plus, the zones, labels and the case.
Written and tested on synthetic numbers before any 16-layer outcome was read.

Usage (Mac: /opt/homebrew/bin/python3.11 -I analysis/depth_reading.py STAGE ...), CELL in none-j, dinov3-j, none-f,
dinov3-f (j the joint mask, f the first-frame mask), DIR a folder with that cell's finished pod logs (*.log):
  bridge     --bridge CELL=DIR (four)
  clean      the above, --pins16 PINS.json, --clean CELL=DIR (four), and either --clean8 none-j=DIR --clean8 dinov3-j=DIR
             (the diagnosis's clean passes 42 and 43 at t_d = 10) or --no-clean8 (they did not exist at the clean reading). The first complete
             clean reading writes analysis/clean-report.json, which is committed at once.
  full       the same arguments as that clean reading, and --lp CELL=DIR (four)
  reference  --ref-clean CELL=DIR, --ref-lp CELL=DIR: recounts the 8-layer records (*.log or *.jsonl) against the
             successes written in this file; no 16-layer record is accepted
DIR holds one log per shard, that of its last attempt; a log of a killed or failed earlier attempt does not belong there.
A cell that will never exist (a run that failed its one rerun) is given as CELL=MISSING. PINS.json: {CELL: sha256 of
model.pt}, from the "=== MODEL" line of each training log. --json-out FILE writes the whole report.

Readings the PLAN does not spell out, pinned here:
 R1  Arithmetic is in exact fractions. The edges are H_8 / 2 and G_8 / 2 themselves; 6.766 and 4.545 in the PLAN are their
     three-decimal prints. Printed values are rounded, compared values are not.
 R2  A LIBERO-Plus pass is successes / evaluated. A clean pass is the mean of the four suites' rates (the mask PLAN line
     59); with no missing rollout that equals successes / 2,000.
 R3  Stages keep the order of reading. Records given for a later stage are refused in an earlier one. No 16-layer record
     is opened unless all four bridge passes are available, and no LIBERO-Plus record unless all four 16-layer
     checkpoints are available on clean LIBERO. A cell that is not available gets its coverage and no rate or success
     count, on the screen and in the JSON. Opening LIBERO-Plus with a run missing for good is the owner's choice and a
     change to this script by its own pull request.
 R4  A cell's coverage is short when any pass misses 21 or more of 2,000 (clean, bridge) or 101 or more of 10,030. The
     script cannot tell "not rerun yet" from "still missing after the rerun": it prints case M with the coverage, and the
     missing rollouts are rerun first.
 R5  Case M is checked before case V, so a missing LIBERO-Plus pass gives M also when the gate failed; the gate's and the
     bridge's results are printed in every stage that has them.
 R6  The bridge compares the clean pass 41 of each 8-layer checkpoint with 92.55, 85.70, 91.70 and 92.80; a difference of
     exactly 2.0 points matches. "bridge fails" gives case V here; in practice it also stops every 16-layer evaluation
     Job until the owner has chosen among the PLAN's options.
 R7  The clean check uses the 8-layer J passes 42 and 43 only when both checkpoints have both passes available. Otherwise
     Hc, Gc and Uc are read on pass 41 at both depths, the three-pass 16-layer values are printed beside, and the clean
     "passes disagree" label is not computed. The gate always uses the three-pass mean. The choice is fixed by what exists
     when the clean reading is made, that is at the first clean stage with all bridge and 16-layer clean passes available:
     its report, clean-report.json, is never overwritten, and it is the one the clean screen and the case use. The full
     stage stops without it or when its own bridge or clean part differs from it. If the J passes 42 and 43 arrive later, a
     clean stage with them runs only with --after-outcome; it is description only and says so.
 R8  Bands of a per-pass h: "high" is checked before "low". The labels "grows" and "reverses" are for LIBERO-Plus only.
 R9  Zones and labels are printed also under case V, with the marks of the PLAN.
 R10 Every 16-layer and bridge record must carry the depth and the action mask that rollout.py --expect-layers writes, and
     every such log must show exit 0, no errors file and the pinned model. A rollout key recorded twice in a cell stops
     the reading, also when a pass was finished by two Jobs. A t_d in a record must be 10 (the unchanged inference) or
     absent.
 R11 A rollout that raises again on its rerun leaves an errors file and a failed pod, whose log withholds the records. Such
     a log is read only when it is named with --errors-read LOG, after the lead has read its error text and keys (no
     success count); the records then come from the log or, when it withheld them, from the records file copied from the
     volume next to the log, whose sha256 must be the one the log printed. The log must show that the shard ran to its end,
     and every raised rollout without a record must stand in the errors file at least twice (the coverage rule's rerun
     raised again). Such rollouts count as missing under the limits of R4, and their number and keys are printed.
 R12 The bridge and every 16-layer pass come from one card type (L40 or L40S, or the 80 GB A100) and one number of
     environments per card (PLAN, amendment of 2026-12-25). Both are read from each pod log; two of either in one reading
     stop it. The card is named in the bridge's line and in the JSON.
The PLAN's "Also reported" (per suite, per category, training losses) is also_reported.py.
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from fractions import Fraction as Fr
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
SUBSET = EXP / "2026-10-27-proxy-calibration/results/full-benchmark/full-subset.json"
SUBSET_SHA = "9f4baa42a971bdfad148e19629c08ce74443aa4f2fe0b1512b512ec4649177b2"
CLEAN_KEYS = EXP / "2026-12-04-first-frame-mask-pair/analysis/clean-keys.json"
CLEAN_KEYS_SHA = "897f2430fac82041410f7ec600efac5b8e0ea1d7a785032699c66947dda200b4"
SEEDS = (41, 42, 43)
CLEAN_REPORT = HERE / "clean-report.json"
CELLS = {"none-j": ("none", "all"), "dinov3-j": ("dinov3", "all"),
         "none-f": ("none", "first_frame"), "dinov3-f": ("dinov3", "first_frame")}
RUN8 = {"none-j": "baseline-none-s0", "dinov3-j": "pairings-dinov3-s0", "none-f": "afm-none-s0",
        "dinov3-f": "afm-dinov3-s0"}
RUN16 = {c: f"l16-{c}-s0" for c in CELLS}
PINS8 = {"none-j": "b25e63e61d6297d523eb75f9e334f179e5faac58c06aaa81da92d4ca3fcdc732",
         "dinov3-j": "81356eb8c77e99cd5fb8bfe6264e3df57c849a5b28f0627a58e66d988d4d59fa",
         "none-f": "921a640297d3661c5577492f91d7f4b0d7bcf9fd6e326819932a7686bcb3824a",
         "dinov3-f": "dc682eb3b36fdb0c6e73da05c6a3975d06af7006c7ed067596ac7af60c3f0474"}
BENCH = {"clean": "libero", "lp": "libero_plus"}
CARDS = {"L40 or L40S": r"L40S?$", "A100 80 GB": r"A100.*80GB"}
SIZE = {"clean": 2000, "lp": 10030}
NA_AT = {"clean": 21, "lp": 101}
LP8 = {"none-j": (5038, 4828, 5429), "dinov3-j": (5012, 3464, 4084),
       "none-f": (5233, 5732, 5565), "dinov3-f": (5855, 5980, 6032)}
CLEAN8 = {"none-j": (1851,), "dinov3-j": (1714,), "none-f": (1834, 1817, 1772), "dinov3-f": (1856, 1760, 1815)}
TWO, FOUR, BAR = Fr(2), Fr(4), Fr(90)
SIDE = ("stays by the first-frame side", "shrinks by the VAE-only side", "gone by the first-frame side")
TAG = "[one training seed: a lead, not a finding]"
HEADLINE = {
    "M": "missing: a checkpoint or an evaluation pass the reading uses is not available",
    "V": "baseline or evaluation not valid; no case 1 to 4 is claimed",
    "1": "depth removes the extra harm",
    "2": "depth does not shrink it",
    "3": "depth shrinks it partly",
    "4": "anything else; speaks for no cause on its own"}


def stop(text):
    raise SystemExit(f"STOP: {text}")


def rates(successes, n):
    return {k: Fr(100 * w, n) for k, w in zip(SEEDS, successes)}


def mean(per_pass):
    return sum(per_pass.values()) / len(per_pass)


def statistic(cells):
    """cells: {cell: {pass: rate}} for the four cells on the same passes -> H, G, F, U, each {"mean", "per_pass"}."""
    passes = sorted(cells["none-j"])
    if any(sorted(v) != passes for v in cells.values()) or set(cells) != set(CELLS):
        raise ValueError("the four cells must have the same passes")
    d = lambda a, b: {k: cells[a][k] - cells[b][k] for k in passes}
    g, f, u = d("none-j", "dinov3-j"), d("none-f", "dinov3-f"), d("none-j", "none-f")
    out = {"H": {k: g[k] - f[k] for k in passes}, "G": g, "F": f, "U": u}
    return {name: {"mean": mean(v), "per_pass": v} for name, v in out.items()}


def zone(s16, s8):
    h, g, u = (s16[x]["mean"] for x in "HGU")
    h8, g8, u8 = (s8[x]["mean"] for x in "HGU")
    if h8 < FOUR or g8 < FOUR:
        return "no harm to read"
    if h >= h8 / 2:
        return "stays by the first-frame side" if g <= g8 / 2 else "stays"
    if u <= u8 - TWO:
        return "shrinks by the VAE-only side"
    if h <= TWO:
        return "gone" if g <= g8 / 2 else "gone by the first-frame side"
    return "partly shrinks"


def band(h, h8):
    return "high" if h >= h8 / 2 else "low" if h <= TWO else "middle"


def u_label(u):
    return "costs none" if u <= -TWO else "helps none" if u >= TWO else "about the same"


def disagree(labels):
    return len(set(labels)) > 1


def read_benchmark(s16, s8, labels):
    """Zone, bands, "passes disagree" (None when not computed), the U label, and on LIBERO-Plus the two extra labels."""
    z = zone(s16, s8)
    h8 = s8["H"]["mean"]
    three = len(s16["H"]["per_pass"]) == len(s8["H"]["per_pass"]) == 3
    bands = {k: band(h, h8) for k, h in s16["H"]["per_pass"].items()} if three and z != "no harm to read" else None
    u = {k: u_label(v) for k, v in s16["U"]["per_pass"].items()}
    out = {"zone": z, "bands": bands, "passes_disagree": disagree(bands.values()) if bands else None,
           "u_label": u_label(s16["U"]["mean"]), "u_passes_disagree": disagree(u.values()) if len(u) == 3 else None}
    if labels:
        h, hk, hk8 = s16["H"]["mean"], s16["H"]["per_pass"].values(), s8["H"]["per_pass"].values()
        out["labels"] = [n for n, on in (("grows", h >= h8 + TWO), ("reverses", h <= -TWO)) if on]
        out["against_8_layer_passes"] = ("all three below the smallest" if max(hk) < min(hk8) else
                                         "all three above the largest" if min(hk) > max(hk8) else "neither")
    return out


def clean_backs(case, clean_zone):
    if clean_zone in SIDE:
        return False
    return clean_zone != {"1": "stays", "2": "gone"}.get(case)


def decide(missing, gate, bridge, lp, clean):
    """Exactly one case, in the PLAN's order. missing: list of what is not available; gate, bridge: bool."""
    if missing:
        return "M", "; ".join(missing)
    if not (gate and bridge):
        return "V", "; ".join(t for t, bad in (("baseline below the bar at 16 layers", not gate),
                                               ("evaluation differs from 8 layers", not bridge)) if bad)
    case = {"gone": "1", "stays": "2", "partly shrinks": "3"}.get(lp["zone"])
    if case is None:
        return "4", f'LIBERO-Plus zone "{lp["zone"]}"'
    if lp["passes_disagree"]:
        return "4", f'LIBERO-Plus zone "{lp["zone"]}" with "passes disagree"'
    if not clean_backs(case, clean["zone"]):
        return "4", f'LIBERO-Plus zone "{lp["zone"]}" not backed by the clean zone "{clean["zone"]}"'
    return case, f'LIBERO-Plus zone "{lp["zone"]}", clean zone "{clean["zone"]}"'


def expected_keys(bench):
    path, sha = (SUBSET, SUBSET_SHA) if bench == "lp" else (CLEAN_KEYS, CLEAN_KEYS_SHA)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        stop(f"{path}: sha256 differs from the committed list")
    data = json.loads(path.read_text())
    keys = {(e["suite"], int(e["id"])) for e in data["episodes"]} if bench == "lp" else {(s, int(i)) for s, i in data}
    if len(keys) != SIZE[bench]:
        stop(f"{path}: {len(keys)} keys, expected {SIZE[bench]}")
    return keys


def setup_of(path):
    """(card type, environments per card) of an evaluation pod log."""
    text = path.read_text(encoding="utf-8").split("\n")
    cards = {x[5:].strip() for x in text if x.startswith("CARD ")}
    types = {name for c in cards for name, pattern in CARDS.items() if re.search(pattern, c)}
    envs = {m[1] for x in text if x.startswith("SRC_GIT_COMMIT=") and (m := re.search(r" ENVS=(\d+)", x))}
    if len(cards) != 1 or len(types) != 1 or len(envs) != 1:
        stop(f"{path}: cards {sorted(cards)}, environments {sorted(envs)}; expected one L40, L40S or 80 GB A100 and one number")
    return types.pop(), int(envs.pop())


def log_rows(path, pin, errors_read=()):
    """The records lines of one finished pod log, and how often each rollout key raised in its errors file."""
    text = path.read_text(encoding="utf-8").split("\n")
    models = {x.split()[2] for x in text if x.startswith("=== MODEL ")}
    if models != {pin}:
        stop(f"{path}: model {sorted(models)}, pinned {pin}")
    if not any(x.startswith("=== exit ") for x in text):
        stop(f"{path}: not a finished pod log (no exit line)")
    named = path.resolve() in errors_read
    if not named and ("=== exit 0" not in text or not any(x.startswith("[errors] no .errors.jsonl") for x in text)):
        stop(f"{path}: exit code not 0 or an errors file; read its errors, then name it with --errors-read (R11)")
    if "=== exit 0" not in text and not any(re.search(r"finished: \d+ records, \d+ errors", x) for x in text):
        stop(f"{path}: the shard did not run to its end; resume it first")
    files = [i for i, x in enumerate(text) if x.startswith("=== FILE ")]
    heads = [i for i in files if not text[i].split()[2].endswith(".errors.jsonl")]
    raised = Counter()
    for i in set(files) - set(heads):
        for x in text[i + 1:text.index(f"=== END {text[i].split()[2]}")]:
            job = json.loads(x)["job"]
            raised[job["eval_seed"], job["suite"], int(job["episode_id"])] += 1
    if named and not raised:
        stop(f"{path}: named with --errors-read, but it prints no errors file")
    if len(heads) != 1:
        stop(f"{path}: {len(heads)} records blocks, expected 1")
    head = text[heads[0]].split()
    end = f"=== END {head[2]}"
    if end not in text:
        stop(f"{path}: no '{end}'")
    block = text[heads[0] + 1:text.index(end)]
    body = [x for x in block if x.startswith("{")]
    if named and not body and any(x.startswith("(records body not printed") for x in block):
        copy = path.parent / head[2]
        if not copy.is_file():
            stop(f"{path}: the log withheld its records and {copy} is not there")
        body = copy.read_text(encoding="utf-8").splitlines()
    if hashlib.sha256(("\n".join(body) + "\n").encode()).hexdigest() != head[4]:
        stop(f"{path}: the records body differs from its printed sha256")
    return body, raised


def tally(cell, folder, bench, depth, seeds, pin, errors_read=(), fields=True, logs=True, keep=None):
    """One cell's passes. fields: every record must carry layers and action_mask. logs: pod logs only, no bare records
    files. keep: a dict that receives {pass: {(suite, id): success}} of an available cell (also_reported.py)."""
    if folder == "MISSING":
        return {"available": False, "passes": None, "why": "declared MISSING"}
    config, mask = CELLS[cell]
    run = (RUN16 if depth == 16 else RUN8)[cell]
    keys = expected_keys(bench)
    files = sorted(Path(folder).glob("*.log")) or ([] if logs else sorted(
        f for f in Path(folder).glob("*.jsonl") if not f.name.endswith(".errors.jsonl")))
    if not files:
        stop(f"{bench} {depth} layers {cell}: no records in {folder}")
    got, raised = {k: {} for k in seeds}, []
    for f in files:
        rows, errors = (log_rows(f, pin, errors_read) if f.suffix == ".log" else
                        (f.read_text(encoding="utf-8").splitlines(), {}))
        for n, line in enumerate((x for x in rows if x.strip()), 1):
            r = json.loads(line)
            at = f"{f} record {n}"
            want = {"benchmark": BENCH[bench], "config": config, "train_seed": 0}
            bad = {k: r.get(k) for k, v in want.items() if r.get(k) != v}
            if bad or r.get("timing_only"):
                stop(f"{at}: {bad or 'timing-only'} in the {bench} folder of {cell}")
            if r["checkpoint"].rstrip("/").split("/")[-1] != run:
                stop(f"{at}: checkpoint {r['checkpoint']}, expected {run}")
            if (fields or "layers" in r) and (r.get("layers"), r.get("action_mask")) != (depth, mask):
                stop(f"{at}: layers {r.get('layers')} mask {r.get('action_mask')}, expected {depth} {mask}")
            if r.get("t_d") not in (None, 10):
                stop(f"{at}: t_d {r['t_d']}, expected 10 or none")
            k, key = r["eval_seed"], (r["suite"], int(r["episode_id"]))
            if k not in got:
                stop(f"{at}: evaluation seed {k}, expected one of {seeds}")
            if key not in keys or r["success"] not in (0, 1):
                stop(f"{at}: key {key} or success {r['success']!r} is not expected")
            if key in got[k]:
                stop(f"{at}: key {key} of pass {k} is recorded twice")
            got[k][key] = r["success"]
        for (k, *key), times in errors.items():
            if k not in got or tuple(key) not in keys:
                stop(f"{f}: a raised rollout {k, *key} is not expected in this cell")
            if tuple(key) not in got[k]:
                if times < 2:
                    stop(f"{f}: rollout {k, *key} raised once and has no record; rerun it first")
                raised.append((k, *key))
    suites = sorted({s for s, _ in keys})
    passes = {}
    for k, res in got.items():
        p = passes[k] = {"evaluated": len(res), "missing": len(keys) - len(res)}
        if p["missing"] < NA_AT[bench]:
            by = [[v for (s, _), v in res.items() if s == name] for name in suites]
            p["successes"] = sum(res.values())
            p["rate"] = (Fr(100 * sum(res.values()), len(res)) if bench == "lp" else
                         sum(Fr(100 * sum(v), len(v)) for v in by) / len(by))
    ok = all("rate" in p for p in passes.values())
    if ok and keep is not None:
        keep.update(got)
    if not ok:
        passes = {k: {"evaluated": p["evaluated"], "missing": p["missing"]} for k, p in passes.items()}
    return {"available": ok, "passes": passes, "why": None if ok else "coverage", "raised_again": sorted(raised),
            "errors_read": [f.name for f in files if f.resolve() in errors_read],
            "setups": sorted({setup_of(f) for f in files}) if fields else []}


def pass_rates(t):
    return {k: p["rate"] for k, p in t["passes"].items()}


def f3(x):
    return f"{float(x):.3f}"


class Report:
    def __init__(self):
        self.lines, self.data, self.setups = [], {"tag": TAG}, set()

    def say(self, text):
        self.lines.append(text)

    def one_setup(self, cells):
        """The one (card type, environments) of every bridge and 16-layer cell read so far (R12)."""
        self.setups |= {s for t in cells.values() for s in t.get("setups", ())}
        if len(self.setups) > 1:
            stop("the bridge and the 16-layer passes must share one card type and one number of environments, got "
                 + "; ".join(f"{card} with {envs}" for card, envs in sorted(self.setups)))
        self.data["setup"] = [f"{card}, {envs} environments" for card, envs in self.setups]

    def cell(self, title, t):
        if t["passes"] is None:
            self.say(f"{title}: NOT AVAILABLE ({t['why']})")
        elif not t["available"]:
            self.say(f"{title}: NOT AVAILABLE, missing " + ", ".join(f"pass {k} {p['missing']}" for k, p in t["passes"].items())
                     + "; no rate is printed")
        else:
            r = pass_rates(t)
            self.say(f"{title}: " + ", ".join(f"pass {k} {f3(r[k])} ({p['successes']}/{p['evaluated']}, missing "
                                              f"{p['missing']})" for k, p in t["passes"].items())
                     + (f"; mean {f3(mean(r))}" if len(r) > 1 else "") + f" {TAG}")

        if t.get("errors_read"):
            self.say(f"{title}: read with --errors-read: {', '.join(t['errors_read'])}")
        if t.get("raised_again"):
            self.say(f"{title}: {len(t['raised_again'])} rollouts raised again and count as missing: "
                     + ", ".join(f"pass {k} {suite} {i}" for k, suite, i in t["raised_again"]))

    def stat(self, title, s16, s8):
        for n in "HGFU":
            show = lambda s: f"{f3(s[n]['mean'])} (" + " / ".join(f3(v) for v in s[n]["per_pass"].values()) + ")"
            self.say(f"{title} {n}: 16 layers {show(s16)}, 8 layers {show(s8)} {TAG}")

    def out(self, path):
        print("\n".join(self.lines))
        if path:
            Path(path).write_text(json.dumps(plain(self.data), indent=1))


def plain(x):
    if isinstance(x, Fr):
        return {"value": float(x), "exact": f"{x.numerator}/{x.denominator}"}
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    return [plain(v) for v in x] if isinstance(x, (list, tuple)) else x


def folders(items, what, need=tuple(CELLS)):
    d = dict(x.split("=", 1) for x in items)
    if len(d) != len(items) or set(d) != set(need):
        stop(f"--{what} needs each of {', '.join(need)} once, got {sorted(d)}")
    return d


def read_pins(path, cells):
    pins = json.loads(Path(path).read_text()) if path else {}
    if set(pins) != set(cells) or not all(re.fullmatch("[0-9a-f]{64}", str(v)) for v in pins.values()):
        stop(f"--pins16 needs a sha256 for each 16-layer checkpoint that exists: {', '.join(cells) or 'none'}")
    if len(set(pins.values()) | set(PINS8.values())) != len(pins) + len(PINS8):
        stop("--pins16: two checkpoints share a sha256")
    return pins


def read_bridge(rep, items, errors_read):
    diffs = {}
    ts = {c: tally(c, f, "clean", 8, (41,), PINS8[c], errors_read) for c, f in folders(items, "bridge").items()}
    rep.one_setup(ts)
    for c, t in ts.items():
        rep.cell(f"bridge, 8 layers on {', '.join(rep.data['setup']) or 'no card'}, {c}", t)
        if t["available"]:
            old = rates(CLEAN8[c], 2000)[41]
            diffs[c] = pass_rates(t)[41] - old
            rep.say(f"bridge {c}: {f3(diffs[c])} against pass 41 on the L4 ({f3(old)}) {TAG}")
    missing = [f"bridge pass of {c}" for c, t in ts.items() if not t["available"]]
    ok = None if missing else all(abs(d) <= TWO for d in diffs.values())
    rep.say("BRIDGE: " + ("not available" if missing else "matches" if ok else "bridge fails"))
    rep.data["bridge"] = {"cells": ts, "difference": diffs, "matches": ok}
    return ok, missing


def read_clean(rep, items, items8, pins, errors_read):
    ts = {c: tally(c, f, "clean", 16, SEEDS, pins.get(c), errors_read) for c, f in items.items()}
    rep.one_setup(ts)
    for c, t in ts.items():
        rep.cell(f"clean, 16 layers, {c}", t)
    j8 = {c: rates(CLEAN8[c], 2000) for c in CLEAN8}
    note = "the 8-layer J passes 42 and 43 did not exist at the clean reading"
    if items8:
        extra = {c: tally(c, f, "clean", 8, (42, 43), PINS8[c], errors_read, fields=False)
                 for c, f in folders(items8, "clean8", ("none-j", "dinov3-j")).items()}
        for c, t in extra.items():
            rep.cell(f"clean, 8 layers, {c}", t)
        note = "an 8-layer J pass is not available"
        if all(t["available"] for t in extra.values()):
            note = None
            for c, t in extra.items():
                j8[c].update(pass_rates(t))
    missing = [f"clean passes of {c} at 16 layers" for c, t in ts.items() if not t["available"]]
    bars = {c: mean(pass_rates(ts[c])) for c in ("none-j", "none-f") if ts[c]["available"]}
    gate = all(v >= BAR for v in bars.values()) if len(bars) == 2 else None
    rep.say("GATE: " + ("not available" if gate is None else ", ".join(f"S({c}) = {f3(v)}" for c, v in bars.items())
                        + f" against 90.0: {'passed' if gate else 'FAILED'} {TAG}"))
    rep.data["clean"] = {"cells": ts, "gate": gate, "fallback": note}
    if missing:
        rep.say("clean zone: not available")
        return gate, missing, None
    r16 = {c: pass_rates(t) for c, t in ts.items()}
    s16 = statistic(r16)
    if note:
        rep.say(f"clean check read on pass 41 at both depths ({note}); three-pass 16-layer values beside: "
                + ", ".join(f"{n}c {f3(s16[n]['mean'])}" for n in "HGFU") + f" {TAG}")
        rep.data["clean"]["three_pass_16"] = s16
        s16 = statistic({c: {41: r[41]} for c, r in r16.items()})
        s8 = statistic({c: {41: r[41]} for c, r in j8.items()})
    else:
        s8 = statistic(j8)
    z = read_benchmark(s16, s8, labels=False)
    rep.stat("clean", s16, s8)
    rep.say(f'clean zone: "{z["zone"]}"' + (', "passes disagree"' if z["passes_disagree"] else "")
            + f"; U at 16 layers: {z['u_label']}" + (', "passes disagree"' if z["u_passes_disagree"] else "")
            + " (the check, not the reading)")
    rep.data["clean"].update(s16=s16, s8=s8, reading=z)
    return gate, [], z


def read_lp(rep, items, pins, errors_read):
    ts = {c: tally(c, f, "lp", 16, SEEDS, pins.get(c), errors_read) for c, f in items.items()}
    rep.one_setup(ts)
    for c, t in ts.items():
        rep.cell(f"LIBERO-Plus, 16 layers, {c}", t)
    rep.data["lp"] = {"cells": ts}
    missing = [f"LIBERO-Plus passes of {c} at 16 layers" for c, t in ts.items() if not t["available"]]
    if missing:
        rep.say("LIBERO-Plus zone: not available")
        return missing, None
    s16 = statistic({c: pass_rates(t) for c, t in ts.items()})
    s8 = statistic({c: rates(w, 10030) for c, w in LP8.items()})
    z = read_benchmark(s16, s8, labels=True)
    rep.stat("LIBERO-Plus", s16, s8)
    rep.say(f'LIBERO-Plus zone: "{z["zone"]}"' + (', "passes disagree"' if z["passes_disagree"] else "")
            + "".join(f', "{x}"' for x in z["labels"])
            + (f"; bands {' / '.join(z['bands'].values())}" if z["bands"] else "")
            + f"; U at 16 layers: {z['u_label']}" + (', "passes disagree"' if z["u_passes_disagree"] else "")
            + f"; the three h_k against the 8-layer passes: {z['against_8_layer_passes']}")
    rep.data["lp"].update(s16=s16, s8=s8, reading=z)
    return [], z


def first_clean_report(rep, stage, complete, after_outcome):
    """The clean reading is made once (R7): write it, or hold this run's bridge and clean parts against it."""
    part = plain({k: rep.data.get(k) for k in ("pins16", "bridge", "clean")})
    if not CLEAN_REPORT.exists():
        if after_outcome:
            stop(f"--after-outcome, but there is no first clean report {CLEAN_REPORT}")
        if complete and stage == "full":
            stop(f"no {CLEAN_REPORT}: run the clean stage and commit its report first")
        if complete:
            with open(CLEAN_REPORT, "x") as f:
                f.write(json.dumps(part, indent=1) + "\n")
            rep.say(f"first clean report written: {CLEAN_REPORT.name}; commit it now")
        else:
            rep.say("no clean report written: the clean reading is made when all its passes are available")
        return
    if json.loads(CLEAN_REPORT.read_text()) == part:
        rep.say(f"bridge and clean parts equal the first clean report, {CLEAN_REPORT.name}")
    elif not after_outcome:
        stop(f"the bridge or clean part differs from the first clean report {CLEAN_REPORT}, which stays the one used (R7)")
    if after_outcome:
        rep.data["description_only"] = True
        note = "DESCRIPTION ONLY, made after the clean outcome was seen: the clean screen and the case use the first report"
        rep.lines = [note, *rep.lines, note]


def reference(rep, ref_clean, ref_lp):
    if not (ref_clean or ref_lp):
        stop("reference needs --ref-clean or --ref-lp")
    for bench, items, table in (("clean", ref_clean, CLEAN8), ("lp", ref_lp, LP8)):
        for c, folder in (x.split("=", 1) for x in items):
            t = tally(c, folder, bench, 8, SEEDS[:len(table[c])], PINS8[c], fields=False, logs=False)
            got = tuple(p.get("successes") for p in t["passes"].values())
            same = got == table[c] and all(p["missing"] == 0 for p in t["passes"].values())
            rep.say(f"reference {bench} {c}: successes {got}, written here {table[c]}: {'equal' if same else 'DIFFERENT'}")
            if not same:
                rep.out(None)
                stop(f"the 8-layer {bench} records of {c} differ from the successes written in this file")


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("stage", choices=("bridge", "clean", "full", "reference"))
    for name in ("bridge", "clean", "clean8", "lp", "ref-clean", "ref-lp"):
        ap.add_argument(f"--{name}", action="append", default=[], metavar="CELL=DIR")
    ap.add_argument("--pins16", help="JSON {CELL: sha256 of model.pt} of the four 16-layer runs")
    ap.add_argument("--no-clean8", action="store_true", help="the 8-layer J passes 42 and 43 did not exist at "
                    "the clean reading")
    ap.add_argument("--after-outcome", action="store_true", help="stage clean: a second clean reading, description only "
                    "(R7)")
    ap.add_argument("--errors-read", action="append", default=[], metavar="LOG", help="a pod log with raised rollouts whose "
                    "errors the lead has read (R11)")
    ap.add_argument("--json-out")
    a = ap.parse_args(argv)
    allowed = {"bridge": {"bridge"}, "clean": {"bridge", "clean", "clean8"}, "full": {"bridge", "clean", "clean8", "lp"},
               "reference": {"ref_clean", "ref_lp"}}[a.stage]
    for name in ("bridge", "clean", "clean8", "lp", "ref_clean", "ref_lp"):
        if getattr(a, name) and name not in allowed:
            stop(f"--{name.replace('_', '-')} is not read in stage {a.stage}")
    rep = Report()
    if a.stage == "reference":
        reference(rep, a.ref_clean, a.ref_lp)
        rep.out(a.json_out)
        return rep.data
    if a.after_outcome and a.stage != "clean":
        stop("--after-outcome is for stage clean only")
    if a.json_out and Path(a.json_out).resolve() == CLEAN_REPORT.resolve():
        stop("--json-out must not name the first clean report")
    errors_read = {Path(x).resolve() for x in a.errors_read}
    if not all(x.is_file() for x in errors_read):
        stop("--errors-read names a log that does not exist")
    if a.stage != "bridge":
        if bool(a.clean8) == a.no_clean8:
            stop("give the 8-layer J passes 42 and 43 with --clean8, or --no-clean8 when they did not "
                 "exist at the clean reading")
        clean_items = folders(a.clean, "clean")
        lp_items = folders(a.lp, "lp") if a.stage == "full" else {}
        pins = read_pins(a.pins16, [c for c in CELLS if {clean_items[c], lp_items.get(c, "MISSING")} != {"MISSING"}])
        rep.data["pins16"] = {c: pins.get(c) for c in CELLS if clean_items[c] != "MISSING"}
    bridge, missing = read_bridge(rep, a.bridge, errors_read)
    if a.stage != "bridge":
        gate = clean = lp = None
        if missing:
            rep.say("16-layer records not opened: the four bridge passes are not all available")
            missing.append("the 16-layer readings (not opened)")
        else:
            gate, missing, clean = read_clean(rep, clean_items, a.clean8, pins, errors_read)
        first_clean_report(rep, a.stage, clean is not None, a.after_outcome)
        if a.stage == "clean":
            rep.say("NO CASE YET: LIBERO-Plus is not read in this stage")
        else:
            if bridge is not None and missing:
                rep.say("LIBERO-Plus records not opened: the 12 clean passes are not all available")
                missing.append("LIBERO-Plus reading (not opened)")
            elif bridge is not None:
                missing, lp = read_lp(rep, lp_items, pins, errors_read)
            case, why = decide(missing, gate, bridge, lp, clean)
            rep.data["case"] = {"case": case, "headline": HEADLINE[case], "why": why}
            rep.say(f"CASE {case}: {HEADLINE[case]} ({why}) {TAG}")
            rep.say("The lead recounts from the raw records before any case is named (PLAN, step 10).")
    rep.out(a.json_out)
    return rep.data


if __name__ == "__main__":
    main()
