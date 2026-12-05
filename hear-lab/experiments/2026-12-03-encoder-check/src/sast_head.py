"""B2, post hoc (PLAN amendment 2026-12-05): Spatial-AST's own azimuth head on the direction tokens a run saved.

No probe of ours is trained. The release's azimuth head (spatial_ast.py line 107, nn.Linear(768, 360); line 199 applies
doa_norm to the direction token and line 204 applies the head to it; 1-based lines of the copy at the pinned commit) is applied to features/e2/dirtoken/<input>/0/pooled.npz, the doa_norm output that features.py saved
(e2_forward_post_rir, line 456; per file the mean over its 10.0 s windows, e2_files lines 509 to 530). For a 10 s file that is
the head's own input; for a 30 s file it is the mean over three windows, and since the head is linear the logits are the mean
of the three windows' logits. The argmax index k is k degrees in the release's frame and is turned into our azimuth
(+ = left, 0 = straight ahead, wrap180) by each candidate convention of config-b2-sast-head.yaml; all candidates are scored
and kept; the primary one is C1, fixed in this code (PRIMARY; a config naming another primary or another C1 is refused), from
the release's documentation, never from the result.

Scored with readout.score_azimuth and config.yaml scoring (10-degree left/right exclusion, room bootstrap, its seed) on the
known-answer clips and the R1 test sets, plus one convention-free measure: the side change on exchanging the ears
(per file, two-ear against exchanged-ears prediction). Measures only: no bar, no pass/fail label. It changes nothing in
main-v1's reading.

  python sast_head.py --checkpoint PATH --run ../results/main-v1 [--out DIR] [--config C] [--b2-config C2]

Reads the run's features and writes into a run folder of its own beside it (default <run>/../b2-sast-head-v1/, refused if it
exists): summary.json, predictions.jsonl (one line
per group, input and file: the raw argmax index, its logit, our azimuth under every candidate), logits_<input>.npz (uids,
logits (N, 360) float32, every file the head was applied to), and prints a table. Formats: CODE.md.

Ours throughout (the B2 amendment): the loading of only the head, the conventions, the groups. The checkpoint pins, the
known-answer list and the scoring rule are config.yaml's.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

import _paths
import common
import readout as ro
from features import E2_ALLOWED_GLOBALS, _resolve_global, sha256_file

B2_CONFIG = _paths.EXP / "config-b2-sast-head.yaml"
PRIMARY = "C1"                                   # fixed here, not by the config (PLAN amendment 2026-12-05)
PRIMARY_DEF = {"sign": 1, "offset_deg": -90}     # ours = wrap180(k - 90)
OUTPUT_FILES = ("summary.json", "predictions.jsonl")


# ------------------------------------------------------------------------------------------------ config
def load_b2_config(path=None) -> dict:
    p = Path(path) if path else B2_CONFIG
    c = yaml.safe_load(p.read_text(encoding="utf-8"))
    conv = c["conventions"]
    if conv.get("primary") != PRIMARY:
        raise ValueError(f"primary convention {conv.get('primary')!r}: the primary is {PRIMARY}, fixed in sast_head.py")
    c1 = conv["candidates"].get(PRIMARY) or {}
    if {k: c1.get(k) for k in PRIMARY_DEF} != PRIMARY_DEF:
        raise ValueError(f"{PRIMARY} must be {PRIMARY_DEF}, got {c1}")
    for name, cc in conv["candidates"].items():
        if cc["sign"] not in (1, -1):
            raise ValueError(f"convention {name}: sign must be +1 or -1, got {cc['sign']!r}")
    return c


# ------------------------------------------------------------------------------------------------ the head
def load_azimuth_head(ckpt_path, sha256: str, nbytes: int, keys=("azimuth_head.weight", "azimuth_head.bias"),
                      n_classes: int = 360, embed_dim: int = 768, allowed_globals=E2_ALLOWED_GLOBALS):
    """The azimuth head's weight (n_classes, embed_dim) and bias (n_classes,) from the release checkpoint, nothing else kept.
    As features.load_e2_checkpoint: before anything is unpickled the file's size and sha256 must equal the pins
    (config.yaml encoders.e2.checkpoint.bytes and .sha256); then torch.load(weights_only=True) with only the globals the
    file reports as unsafe AND that are on the allow list; a file reporting another global is refused, naming it.
    Returns (W float64, b float64, info)."""
    import torch
    ckpt_path = Path(ckpt_path)
    size = ckpt_path.stat().st_size
    if size != int(nbytes):
        raise RuntimeError(f"{ckpt_path}: {size} bytes, config pins {int(nbytes)}; not loaded")
    got = sha256_file(ckpt_path)
    if got != str(sha256).lower():
        raise RuntimeError(f"{ckpt_path}: sha256 {got}, config pins {sha256}; not loaded")
    unsafe = list(torch.serialization.get_unsafe_globals_in_checkpoint(str(ckpt_path)))
    refused = sorted(n for n in unsafe if n not in set(allowed_globals))
    if refused:
        raise RuntimeError(f"{ckpt_path}: the checkpoint imports globals that are not on the allow list {list(allowed_globals)}: "
                           f"{refused}; not loaded")
    with torch.serialization.safe_globals([_resolve_global(n) for n in unsafe]):
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    missing = [k for k in keys if k not in sd]
    if missing:
        raise KeyError(f"{ckpt_path}: no {missing} in the checkpoint")
    wk, bk = keys
    W = sd[wk].detach().cpu().double().numpy().copy()
    b = sd[bk].detach().cpu().double().numpy().copy()
    if W.shape != (n_classes, embed_dim) or b.shape != (n_classes,):
        raise ValueError(f"head shapes {W.shape}, {b.shape}; expected ({n_classes}, {embed_dim}), ({n_classes},)")
    n_keys = len(sd)
    del ck, sd
    return W, b, {"path": str(ckpt_path), "bytes": size, "sha256": got, "keys_used": list(keys), "n_keys_in_checkpoint": n_keys}


def head_logits(X, W, b) -> np.ndarray:
    """azimuth_head(x) = x W^T + b (nn.Linear), in float64."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != W.shape[1]:
        raise ValueError(f"features {X.shape}, head expects (N, {W.shape[1]})")
    return X @ W.T + b


def argmax_index(logits) -> np.ndarray:
    """The release's evaluation reads torch.argmax over the 360 logits (engine_finetune.py line 145). Ties: lowest index."""
    return np.argmax(np.asarray(logits), axis=1).astype(int)


# ------------------------------------------------------------------------------------------------ conventions
def to_ours(k, conv: dict) -> np.ndarray:
    """Head index k (k degrees in the release's frame) -> our azimuth in [-180, 180): wrap180(sign * k + offset_deg)."""
    return ro.wrap180(conv["sign"] * np.asarray(k, dtype=float) + conv["offset_deg"])


def index_side(k) -> np.ndarray:
    """Side of a head index, the same for every candidate up to a sign that applies to every file alike: +1 for k in
    (90, 270) (left under C1 and C3, right under C2 and C4), -1 for k in [0, 90) or (270, 360), 0 on the axis (k = 90 or 270:
    0 or 180 degrees under every candidate)."""
    k = np.mod(np.asarray(k, dtype=int), 360)
    return np.where((k > 90) & (k < 270), 1, np.where((k == 90) | (k == 270), 0, -1))


def side_change(k_two, k_swap, true, rooms, scoring) -> dict:
    """Side change on exchanging the ears, per file and uid-matched: 1 when the exchanged-ears prediction is on the other side
    from the same file's two-ear prediction. Scored on the files whose true azimuth is scorable for left/right (the
    10-degree rule) and whose two predictions are both off the axis (on-axis files counted, left out). Mean with the room
    bootstrap of config scoring. The same under every candidate: each keeps or reverses every off-axis side on both inputs."""
    s2, ss = index_side(k_two), index_side(k_swap)
    ok = ro.lr_scorable(np.asarray(true, dtype=float), scoring["left_right_exclude_deg"])
    on_axis = ok & ((s2 == 0) | (ss == 0))
    v = np.where(ok & ~on_axis, (s2 != ss).astype(float), np.nan)
    bs = scoring["bootstrap"]
    return {"side_change": ro.boot_mean(v, rooms, bs["resamples"], bs["level"], bs["seed"]),
            "n_items": int(len(v)), "n_lr_scored": int(ok.sum()), "n_on_axis_left_out": int(on_axis.sum())}


def to_theirs(ours, conv: dict) -> np.ndarray:
    """Inverse of to_ours: our azimuth -> the release's degrees in [0, 360) (tests: round trips, made-up heads)."""
    return np.mod(conv["sign"] * (np.asarray(ours, dtype=float) - conv["offset_deg"]), 360.0)


# ------------------------------------------------------------------------------------------------ files
def load_pooled(path):
    z = np.load(path, allow_pickle=False)
    return [str(u) for u in z["uids"]], np.asarray(z["X"], dtype=np.float32)


def group_items(group: dict, scenes, ka) -> list:
    """(uid, room, true azimuth) per file of a group, sorted by uid. R1 scenes have one source."""
    if group["source"] == "known_answer":
        items = [(k["uid"], k["room"], float(k["azimuth_deg"])) for k in ka]
    elif group["source"] == "scenes":
        items = [(s["uid"], s["room"], float(s["sources"][0]["azimuth_deg"])) for s in scenes
                 if s["level"] == group["level"] and int(round(s["length_s"])) == int(group["length_s"]) and s["set"] == group["set"]]
        if any(len(s["sources"]) != 1 for s in scenes if s["uid"] in {i[0] for i in items}):
            raise ValueError(f"{group['name']}: a scene with other than one source")
    else:
        raise ValueError(f"unknown group source {group['source']!r}")
    return sorted(items)


def describe_argmax(k: np.ndarray) -> dict:
    """Descriptive: how many distinct indices the head gave, the most common one and its share."""
    if len(k) == 0:
        return {"n_distinct": 0, "mode_index": None, "mode_share": None}
    vals, cnt = np.unique(k, return_counts=True)
    j = int(np.argmax(cnt))
    return {"n_distinct": int(len(vals)), "mode_index": int(vals[j]), "mode_share": float(cnt[j] / len(k))}


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


# ------------------------------------------------------------------------------------------------ the check
def run(cfg: dict, b2: dict, run_dir, ckpt_path, out_dir=None, ka_csv=None, b2_config_path=None, log=print) -> dict:
    """The whole check; returns the summary written to <out>/summary.json. b2_config_path: recorded with its sha256."""
    run_dir = Path(run_dir)
    out = Path(out_dir) if out_dir else run_dir.parent / b2["out_default"]
    if out.exists():
        raise FileExistsError(f"{out} exists: this check does not overwrite; give another --out")
    fcfg = b2["features"]
    feat_dir = run_dir / "features" / fcfg["encoder"] / fcfg["tap"]
    if not feat_dir.is_dir():
        raise FileNotFoundError(f"{feat_dir}: no saved direction tokens")
    pins = cfg["encoders"]["e2"]["checkpoint"]
    hc = b2["head"]
    W, b, ck_info = load_azimuth_head(ckpt_path, pins["sha256"], pins["bytes"], keys=tuple(hc["keys"]),
                                      n_classes=hc["n_classes"], embed_dim=hc["embed_dim"])
    scenes = [json.loads(l) for l in (run_dir / "scenes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ka_csv = ka_csv or str(_paths.EXP / cfg["known_answer"]["clips_csv"])
    ka = ro.build_known_answer(ka_csv)
    convs = b2["conventions"]["candidates"]
    primary = PRIMARY
    scoring = cfg["scoring"]
    measures = tuple(b2["measures"])

    inputs = sorted({i for g in b2["groups"] for i in g["inputs"]})
    pooled = {}
    for inp in inputs:
        p = feat_dir / inp / fcfg["offset"] / "pooled.npz"
        if p.exists():
            uids, X = load_pooled(p)
            logits = head_logits(X, W, b)
            pooled[inp] = ({u: i for i, u in enumerate(uids)}, uids, logits)

    out.mkdir(parents=True, exist_ok=False)
    rows, counts, kidx = [], {}, {}
    with open(out / "predictions.jsonl", "x", encoding="utf-8") as pf:
        for g in b2["groups"]:
            items = group_items(g, scenes, ka)
            for inp in g["inputs"]:
                base = {"group": g["name"], "input": inp, "n_expected": len(items)}
                if inp not in pooled:
                    rows.append({**base, "n_items": 0, "note": f"no {inp} pooled.npz"})
                    log(f"  {g['name']} / {inp}: no pooled file")
                    continue
                idx, _, logits = pooled[inp]
                have = [it for it in items if it[0] in idx]
                base["n_missing"] = len(items) - len(have)
                if base["n_missing"]:
                    log(f"  {g['name']} / {inp}: {base['n_missing']} of {len(items)} files have no direction token")
                if not have:
                    rows.append({**base, "n_items": 0, "note": "no file of the group in the pooled file"})
                    continue
                L = logits[[idx[u] for u, _, _ in have]]
                k = argmax_index(L)
                true = np.array([t for _, _, t in have])
                rooms = [r for _, r, _ in have]
                preds = {c: to_ours(k, cc) for c, cc in convs.items()}
                for j, (u, r, t) in enumerate(have):
                    pf.write(json.dumps(_clean({"group": g["name"], "input": inp, "uid": u, "room": r, "true_azimuth_deg": t,
                                                "argmax_index": int(k[j]), "max_logit": float(L[j, k[j]]),
                                                "pred_azimuth_deg": {c: float(preds[c][j]) for c in convs}})) + "\n")
                for c in convs:
                    m = ro.score_azimuth(true, preds[c][None, :], rooms, scoring, measures=measures)
                    on_axis = int(np.sum((preds[c] == 0.0) | (np.abs(preds[c]) == 180.0)))
                    rows.append({**base, "convention": c, "primary": c == primary, **m, "n_pred_on_axis": on_axis})
                rows.append({**base, "convention": None, "argmax": describe_argmax(k), "n_items": len(have)})
                counts[f"{g['name']}/{inp}"] = len(have)
                kidx[(g["name"], inp)] = {u: (int(kk), r, t) for (u, r, t), kk in zip(have, k)}
            if "two_ear" in g["inputs"] and "swapped" in g["inputs"] and (g["name"], "two_ear") in kidx and (g["name"], "swapped") in kidx:
                a, s = kidx[(g["name"], "two_ear")], kidx[(g["name"], "swapped")]
                both = sorted(set(a) & set(s))
                m = side_change([a[u][0] for u in both], [s[u][0] for u in both], [a[u][2] for u in both], [a[u][1] for u in both], scoring)
                rows.append({"group": g["name"], "input": "swapped_vs_two_ear", "convention": None, "same_under_every_candidate": True, **m})
    for inp, (_, uids, logits) in pooled.items():
        np.savez(out / f"logits_{inp}.npz", uids=np.asarray(uids, dtype=str), logits=logits.astype(np.float32))
    summary = {
        "meta": {"check": b2["check"], "post_hoc": bool(b2["post_hoc"]), "run": str(run_dir), "features": str(feat_dir),
                 "checkpoint": ck_info, "checkpoint_pins": pins, "known_answer_csv": str(ka_csv),
                 "b2_config": None if b2_config_path is None else {"path": str(b2_config_path), "sha256": sha256_file(b2_config_path)},
                 "scoring": {"left_right_exclude_deg": scoring["left_right_exclude_deg"],
                                                       "bootstrap": scoring["bootstrap"]},
                 "measures": list(measures) + ["side_change"], "n_probe_seeds": 0, "n_files": counts,
                 "conventions": {"primary": primary, "formula": "ours = wrap180(sign * argmax_index + offset_deg)",
                                 "candidates": convs},
                 "notes": ["measures only: no bar and no pass/fail label (PLAN amendment 2026-12-05)",
                           "the head is deterministic: one prediction per file, so pred has one row where a probe has three seeds",
                           "30 s files: the saved token is the mean over three 10.0 s windows, so the logits are the mean of the windows' logits",
                           "readout.side counts a prediction of exactly 0 or -180 as right under every candidate; n_pred_on_axis says how many there are",
                           "flip_share is scored against the TRUE side (on the exchanged-ears input it is 1 - that input's left/right), so it reverses between C1 and C2",
                           "side_change (rows with input swapped_vs_two_ear) compares each file's exchanged-ears prediction with its own two-ear prediction; it is the same under every candidate; on-axis files are left out and counted",
                           "known-answer front/back scores only the 32 clips at +-30 and +-60 degrees (all in front; +-90 is excluded by the 10-degree rule), so it is the share of front clips predicted in front"]},
        "rows": rows,
    }
    (out / "summary.json").write_text(json.dumps(_clean(summary), indent=1), encoding="utf-8")
    return summary


def _fmt(m, key):
    v = (m or {}).get(key) if isinstance(m, dict) else None
    if not isinstance(v, dict) or v.get("mean") is None:
        return "-"
    lo, hi = v.get("lo"), v.get("hi")
    return f"{v['mean']:.3f}" + (f" [{lo:.3f},{hi:.3f}]" if lo is not None and hi is not None else "")


def print_table(summary, f=sys.stdout):
    """Primary convention in full, then left/right and front/back under every candidate. Measures only, no labels."""
    conv = summary["meta"]["conventions"]
    prim = conv["primary"]
    rows = [r for r in summary["rows"] if r.get("convention")]
    f.write(f"B2 (post hoc): Spatial-AST's own azimuth head on the saved direction tokens. Primary convention {prim}; "
            f"measures only, no bar.\n")
    f.write(f"{'group':<16} {'input':<12} {'n':>4}  {'left/right':<22} {'front/back':<22} {'median err deg':<24} {'flip share':<22}\n")
    for r in rows:
        if r["convention"] != prim:
            continue
        f.write(f"{r['group']:<16} {r['input']:<12} {r['n_items']:>4}  {_fmt(r, 'lr'):<22} {_fmt(r, 'fb'):<22} "
                f"{_fmt(r, 'median_err_deg'):<24} {_fmt(r, 'flip_share'):<22}\n")
    names = list(conv["candidates"])
    f.write("\nleft/right | front/back under each candidate (" + ", ".join(f"{c}: {conv['candidates'][c]['sign']:+d} * k {conv['candidates'][c]['offset_deg']:+g}" for c in names) + ")\n")
    f.write(f"{'group':<16} {'input':<12} " + " ".join(f"{c:<14}" for c in names) + "\n")
    keys = []
    for r in rows:
        if (r["group"], r["input"]) not in keys:
            keys.append((r["group"], r["input"]))
    for gk in keys:
        cells = []
        for c in names:
            r = next((x for x in rows if (x["group"], x["input"]) == gk and x["convention"] == c), None)
            lr = (r or {}).get("lr", {}).get("mean")
            fb = (r or {}).get("fb", {}).get("mean")
            cells.append(("-" if lr is None else f"{lr:.3f}") + " | " + ("-" if fb is None else f"{fb:.3f}"))
        f.write(f"{gk[0]:<16} {gk[1]:<12} " + " ".join(f"{c:<14}" for c in cells) + "\n")
    for r in summary["rows"]:
        if r.get("side_change"):
            f.write(f"side change on exchanging ears {r['group']} (any convention): {_fmt(r, 'side_change')} "
                    f"n={r['n_lr_scored'] - r['n_on_axis_left_out']} ({r['n_on_axis_left_out']} on-axis left out)\n")
        elif r.get("convention") is None and r.get("argmax"):
            a = r["argmax"]
            f.write(f"argmax {r['group']}/{r['input']}: {a['n_distinct']} distinct indices, most common {a['mode_index']} "
                    f"({a['mode_share']:.3f})\n")
        elif r.get("note"):
            f.write(f"{r['group']}/{r['input']}: {r['note']}\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="SpatialAST/finetuned.pth (size and sha256 checked against config.yaml)")
    ap.add_argument("--run", required=True, help="run dir with scenes.jsonl and features/e2/dirtoken")
    ap.add_argument("--out", help="output folder (default <run>/../b2-sast-head-v1, beside the run); refused if it exists")
    ap.add_argument("--config", help="config.yaml (default: the experiment's)")
    ap.add_argument("--b2-config", help="config-b2-sast-head.yaml (default: the experiment's)")
    ap.add_argument("--known-answer", help="clips.csv (default: config known_answer.clips_csv)")
    a = ap.parse_args(argv)
    cfg = common.load_config(a.config)
    b2_path = Path(a.b2_config) if a.b2_config else B2_CONFIG
    b2 = load_b2_config(b2_path)
    s = run(cfg, b2, a.run, a.checkpoint, a.out, a.known_answer, b2_config_path=b2_path)
    print_table(s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
