"""B1 comparison (post hoc, PLAN amendment 2026-12-05): main-v1's pooled probes retrained at 400 and at 800 epochs on the saved
features, put side by side. Ours; no paper. Reads, and never changes:

  <b1>/e400/{summary.json, loss_history.jsonl}     run_readout.py with config-b1-e400.yaml (lr 1e-3, 400 epochs)
  <b1>/e800/{summary.json, loss_history.jsonl}     the same with config-b1-e800.yaml (800 epochs, same seeds)
  <main>/summary.json                              main-v1's own read-out (default <b1>/../main-v1/readout), for the "beside" column

and writes <b1>/compare.json (it refuses to overwrite an existing one) and prints a table.

  python b1_compare.py --b1 <results>/b1-recheck-v1 [--main <results>/main-v1/readout] [--epochs 400 800]

Converged (the owner's rule, PLAN amendment): a probe, per seed, counts as converged if its final loss on the whole training
set at the long length is within 0.01 of the one at the short length (|loss_800 - loss_400| <= 0.01). That final loss is the
one run_readout.py saves (final_loss), not the last epoch's mean batch loss. The draft's rule (the loss fell by less than 1e-3
over the last 50 epochs) is not used, but is kept as a descriptive flag ("draft_rule_met_short"): under cosine decay it is
nearly always met, because the learning rate is under 4 % of its start in those epochs. Labels and measures are the short
length's; the long length's are put beside them.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CONVERGED_TOL = 0.01
DRAFT_WINDOW, DRAFT_DELTA = 50, 1e-3


def read_run(d):
    d = Path(d)
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    hist = [json.loads(l) for l in (d / "loss_history.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return summary, hist


def pkey(r):
    return (r["encoder"], r["tap"], r["probe"], r["level"], r["class"], r["seed"])


def probe_name(r):
    return "/".join(str(x) for x in (r["probe"], r["level"], r["class"]) if x)


def converged(loss_short, loss_long, tol=CONVERGED_TOL):
    """The rule: the long run's final training loss is within tol of the short run's (|difference| <= tol)."""
    return abs(loss_long - loss_short) <= tol + 1e-12


def draft_rule_met(losses, window=DRAFT_WINDOW, delta=DRAFT_DELTA):
    """The draft's rule, descriptive only: the epoch loss fell by less than delta over the last window epochs."""
    if len(losses) <= window:
        return None
    return (losses[-1 - window] - losses[-1]) < delta


def probe_table(h_short, h_long, n_short, n_long):
    """One entry per probe and seed found in both runs, a list of the keys found in only one. Refuses a history whose epochs differ
    from the length it is said to have."""
    for name, h, n in (("short", h_short, n_short), ("long", h_long, n_long)):
        bad = sorted({r["epochs"] for r in h if r["epochs"] != n} | {len(r["losses"]) for r in h if len(r["losses"]) != n})
        if bad:
            raise ValueError(f"{name} run: expected {n} epochs for every probe, found {bad}")
    a = {pkey(r): r for r in h_short}
    b = {pkey(r): r for r in h_long}
    rows = []
    for k in sorted(set(a) & set(b), key=lambda k: tuple("" if x is None else str(x) for x in k)):
        s, l = a[k], b[k]
        rows.append({"encoder": k[0], "tap": k[1], "probe": k[2], "level": k[3], "class": k[4], "seed": k[5], "n_train": s["n_train"],
                     "final_loss_short": s["final_loss"], "final_loss_long": l["final_loss"],
                     "difference": l["final_loss"] - s["final_loss"], "converged": converged(s["final_loss"], l["final_loss"]),
                     "train_acc_short": s["train_acc"], "train_acc_long": l["train_acc"],
                     "draft_rule_met_short": draft_rule_met(s["losses"]), "draft_rule_met_long": draft_rule_met(l["losses"])})
    return rows, sorted(set(a) ^ set(b), key=lambda k: tuple("" if x is None else str(x) for x in k))


def _reading_parts(rd):
    """Flat {name: value} of one tap's reading: R1 parts, R2 and R3 parts per set (only when R2 and R3 were read), the pass flags."""
    out = {}
    if not rd:
        return out
    r1 = rd.get("R1") or {}
    out["R1/passed"] = r1.get("passed")
    for k, v in (r1.get("parts") or {}).items():
        out[f"R1/{k}"] = v
    for lvl in ("R2", "R3"):
        for s in ("B", "A"):
            x = (rd.get(lvl) or {}).get(s)
            if x is None:
                continue
            out[f"{lvl}/{s}/passed"] = x.get("passed")
            for k, v in (x.get("parts") or {}).items():
                out[f"{lvl}/{s}/{k}"] = v
    return out


def _gate(summary, enc_tap):
    g = (summary.get("gate") or {}).get(enc_tap) or {}
    lr = g.get("lr") or {}
    return {"passed": g.get("passed"), "lr_mean": lr.get("mean"), "lr_lo": lr.get("lo")}


def compare(short_dir, long_dir, main_dir=None, n_short=400, n_long=800):
    s_sum, s_hist = read_run(short_dir)
    l_sum, l_hist = read_run(long_dir)
    m_sum = json.loads((Path(main_dir) / "summary.json").read_text(encoding="utf-8")) if main_dir else None
    rows, unmatched = probe_table(s_hist, l_hist, n_short, n_long)
    taps = {}
    for enc, e in s_sum["reading"].items():
        for tap, rs in e["taps"].items():
            et = f"{enc}/{tap}"
            rl = ((l_sum["reading"].get(enc) or {}).get("taps") or {}).get(tap)
            rm = ((m_sum["reading"].get(enc) or {}).get("taps") or {}).get(tap) if m_sum else None
            labels = {"short": rs["labels"], "long": rl["labels"] if rl else None, "main_v1": rm["labels"] if rm else None}
            pr = [r for r in rows if f"{r['encoder']}/{r['tap']}" == et]
            miss = [k for k in unmatched if f"{k[0]}/{k[1]}" == et]            # probe seeds found in one run only
            feeding = [r for r in pr if r["probe"] in ("one_source", "per_class")]
            parts_s, parts_l, parts_m = _reading_parts(rs), _reading_parts(rl), _reading_parts(rm)
            gates = {"short": _gate(s_sum, et), "long": _gate(l_sum, et), "main_v1": _gate(m_sum, et) if m_sum else None}
            taps[et] = {
                "labels": labels,
                "encoder_labels": {"short": e.get("encoder_labels"), "long": (l_sum["reading"].get(enc) or {}).get("encoder_labels"),
                                   "main_v1": ((m_sum["reading"].get(enc) or {}).get("encoder_labels") if m_sum else None)},
                "labels_differ_short_long": labels["short"] != labels["long"],
                "labels_differ_short_main_v1": None if labels["main_v1"] is None else labels["short"] != labels["main_v1"],
                "gate": gates,
                "reading_parts": {k: {"short": parts_s.get(k), "long": parts_l.get(k), "main_v1": parts_m.get(k) if m_sum else None}
                                  for k in sorted(set(parts_s) | set(parts_l))},
                "converged": {"all_probe_seeds": _share(pr, miss), "reading_probes_one_source_and_per_class": _share(feeding, [k for k in miss if k[2] in ("one_source", "per_class")]),
                              # the probes behind each item of the reading: R1 and the gate use the one-source probe, R2 and R3 their per-class ones
                              "by_item": {"R1_and_gate": _share([r for r in pr if r["probe"] == "one_source"], [k for k in miss if k[2] == "one_source"]),
                                          "R2": _share([r for r in pr if r["probe"] == "per_class" and r["level"] == "R2"], [k for k in miss if k[2] == "per_class" and k[3] == "R2"]),
                                          "R3": _share([r for r in pr if r["probe"] == "per_class" and r["level"] == "R3"], [k for k in miss if k[2] == "per_class" and k[3] == "R3"])}}}
    return {"meta": {"short_dir": str(short_dir), "long_dir": str(long_dir), "main_dir": None if main_dir is None else str(main_dir),
                     "epochs_short": n_short, "epochs_long": n_long, "converged_rule": f"|final_loss_long - final_loss_short| <= {CONVERGED_TOL}",
                     "short_optimizer": s_sum["meta"].get("pooled_optimizer"), "long_optimizer": l_sum["meta"].get("pooled_optimizer"),
                     "labels_and_measures_reported_at": "short; the long one beside",
                     "n_probe_seeds_matched": len(rows), "unmatched_probe_seeds": [list(k) for k in unmatched]},
            "taps": taps, "probes": rows}


def _share(rows, missing=()):
    """Converged count over the probe seeds found in both runs; a seed found in only one run (missing) makes "all" false."""
    n = len(rows)
    c = sum(r["converged"] for r in rows)
    return {"n": n, "n_missing": len(missing), "converged": c, "all": (c == n and not missing) if n else None}


# ------------------------------------------------------------------------------------------------ table
def _f(v):
    return "-" if v is None else (v if isinstance(v, str) else (str(v) if isinstance(v, bool) else f"{v:.3f}"))


def _gate_text(g):
    if not g:
        return "-"
    p = "-" if g["passed"] is None else ("pass" if g["passed"] else "FAIL")
    return f"{_f(g['lr_mean'])} ({_f(g['lr_lo'])}) {p}"


def format_table(res):
    m = res["meta"]
    s, l = m["epochs_short"], m["epochs_long"]
    out = [f"B1 recheck (post hoc): {s} epochs (labels and measures) with {l} epochs beside, main-v1 beside both. "
           f"Converged: {m['converged_rule']}", ""]
    out.append(f"{'encoder/tap':<16} gate left/right mean (lower), pass/FAIL: {s} | {l} | main-v1")
    for et, t in res["taps"].items():
        g = t["gate"]
        out.append(f"{et:<16} " + " | ".join(_gate_text(g[k]) for k in ("short", "long", "main_v1")))
        for name in ("short", "long", "main_v1"):
            lab = t["labels"][name]
            out.append(f"    labels {(str(s) if name == 'short' else str(l) if name == 'long' else 'main-v1'):<8} " + ("-" if lab is None else ", ".join(lab) or "(none)"))
        c = t["converged"]["reading_probes_one_source_and_per_class"]
        a = t["converged"]["all_probe_seeds"]
        bi = t["converged"]["by_item"]
        out.append(f"    converged (probe seeds): R1+gate {bi['R1_and_gate']['converged']}/{bi['R1_and_gate']['n']}, R2 {bi['R2']['converged']}/{bi['R2']['n']}, "
                   f"R3 {bi['R3']['converged']}/{bi['R3']['n']}, reading probes {c['converged']}/{c['n']}, all probes {a['converged']}/{a['n']}"
                   + (f"; LABELS DIFFER {s} vs {l}" if t["labels_differ_short_long"] else ""))
    out += ["", f"Reading parts ({s} | {l} | main-v1):"]
    for et, t in res["taps"].items():
        out.append(f"  {et}")
        for k, v in t["reading_parts"].items():
            out.append(f"    {k:<34} {_f(v['short']):<8} {_f(v['long']):<8} {_f(v['main_v1'])}")
    out += ["", f"Final training loss per probe and seed ({s} -> {l}, C = converged, . = not):"]
    cur = None
    for r in res["probes"]:
        et = f"{r['encoder']}/{r['tap']}"
        if (et, probe_name(r)) != cur:
            cur = (et, probe_name(r))
            seeds = [x for x in res["probes"] if (f"{x['encoder']}/{x['tap']}", probe_name(x)) == cur]
            out.append(f"  {et:<16} {probe_name(r):<28} " + "  ".join(
                f"s{x['seed']} {x['final_loss_short']:.3f}->{x['final_loss_long']:.3f} {'C' if x['converged'] else '.'}" for x in seeds))
    if m["unmatched_probe_seeds"]:
        out.append(f"  not in both runs: {len(m['unmatched_probe_seeds'])} probe seeds (see compare.json meta)")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--b1", required=True, help="results/b1-recheck-v1 (holds e400/, e800/; compare.json is written there)")
    ap.add_argument("--main", help="main-v1's readout folder (default <b1>/../main-v1/readout)")
    ap.add_argument("--epochs", nargs=2, type=int, default=[400, 800], metavar=("SHORT", "LONG"))
    a = ap.parse_args(argv)
    b1 = Path(a.b1)
    out = b1 / "compare.json"
    if out.exists():
        raise FileExistsError(f"{out} exists: a rerun does not overwrite; move it or give another --b1")
    main_dir = Path(a.main) if a.main else b1.parent / "main-v1" / "readout"
    n_s, n_l = a.epochs
    res = compare(b1 / f"e{n_s}", b1 / f"e{n_l}", main_dir, n_s, n_l)
    with open(out, "x", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    sys.stdout.write(format_table(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
