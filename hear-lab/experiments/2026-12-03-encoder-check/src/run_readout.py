"""Run the read-out of the encoder check: probes on the pooled features, scores, the gate, the readings of PLAN section 6.

Reads: scenes.jsonl, <features>/<encoder>/<tap>/<input>/<offset>/pooled.npz (and, for R4 and the per-frame probes,
.../two_ear/0/frames/<uid>.npy with frames_meta.json), the scored run's committed ground truth (R4) and the bring-up's
known-answer clips.csv. Writes <out>/predictions.jsonl, <out>/summary.json and <out>/loss_history.jsonl (formats: CODE.md).

  python run_readout.py --run <run dir>          # <run>/scenes.jsonl, <run>/features, <run>/readout
  python run_readout.py --scenes S --features F --out O [--config C] [--device cpu] [--encoders e1 ref] [--no-r4]

Choices PLAN.md and config.yaml do not fix (ours; also printed in summary.json under "choices"):
  * Probes: one per scene level (R2 and R3 probes are trained on their own level; the R4 per-class frame probes on R2 and R3 frames together).
  * predictions.jsonl has one line per (file, source, probe, input, offset) with the three seeds as a list, not one line per seed
    (a line per seed would be about 3 times larger and the file is committed).
  * The gate runs the R1 probe on the known-answer clips' two-ear features, taken from the same pooled.npz files under the uid 'KA-<clip_id>'.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import _paths
import common
import readout as ro
from features import offset_label

CHOICES = [
    "R2 and R3 probes (per-class, two-slot) are trained on their own level's training scenes; the count probe on R1 to R3 together",
    "per-frame probes: one-source form on R1 training frames; per-class form on R2 and R3 training frames together; frame i is at its centre time (i + 0.5) / rate, truth at the nearest 0.1 s step",
    "bars: swapped flip share and one-channel left/right are read at their point estimates; only two-ear left/right uses its lower bound (the config names)",
    "left/right: sources less than 10 degrees from 0 or 180 are not scored (exactly 10 is scored); front/back uses the same rule around +-90",
    "median angular error: the median over items per seed, then the mean over the seeds; the bootstrap resamples rooms and repeats that",
    "two-slot probe matching uses the argmax centres' total angular error, ties broken by cross-entropy",
    "predictions.jsonl: one line per (file, source, probe, input, offset) with the seeds as a list",
    "R4 splits b_cross into the 1.0 s around the meeting and the rest (descriptive)",
]
LEVELS = common.LEVELS


# ------------------------------------------------------------------------------------------------ files
def load_scenes(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


class Store:
    """Pooled features of one encoder and tap: <root>/<enc>/<tap>/<input>/<offset>/pooled.npz (uids (N,) str, X (N, D))."""

    def __init__(self, root, enc, tap):
        self.dir = Path(root) / enc / tap
        self._c = {}

    def has(self, inp, off):
        return (self.dir / inp / off / "pooled.npz").exists()

    def _load(self, inp, off):
        k = (inp, off)
        if k not in self._c:
            z = np.load(self.dir / inp / off / "pooled.npz", allow_pickle=False)
            uids = [str(u) for u in z["uids"]]
            self._c[k] = ({u: i for i, u in enumerate(uids)}, np.asarray(z["X"], dtype=np.float32))
        return self._c[k]

    def get(self, inp, off, uids):
        """(X rows of the uids that exist, the uids that exist)."""
        if not self.has(inp, off):
            return np.zeros((0, 0), np.float32), []
        idx, X = self._load(inp, off)
        keep = [u for u in uids if u in idx]
        return (X[[idx[u] for u in keep]] if keep else np.zeros((0, X.shape[1]), np.float32)), keep


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


def tstats(models, n):
    return {"n_train": int(n), "train_acc": [m.train_acc for m in models], "final_loss": [m.final_loss for m in models]}


def stack(models, X):
    return np.stack([m.predict(X) for m in models])


def loss_records(enc, tap, kind, level, cls, models, n_train):
    """One loss_history.jsonl line per trained probe and seed (B1 recheck, PLAN amendment 2026-12-05): which probe, the mean batch
    loss of every epoch, and the saved full-training-set final loss and training accuracy. level None for the count probe
    (trained on R1 to R3 together), cls None unless per-class."""
    return [{"encoder": enc, "tap": tap, "probe": kind, "level": level, "class": cls, "seed": int(m.seed), "n_train": int(n_train),
             "epochs": len(m.loss_history), "final_loss": m.final_loss, "train_acc": m.train_acc, "losses": m.loss_history}
            for m in models]


# ------------------------------------------------------------------------------------------------ one encoder and tap
def run_tap(enc, tap, scenes, root, cfg, ka, r4, dev, pred_f, frame_stride, log):
    P, sc = cfg["probes"], cfg["scoring"]
    seeds = P["seeds"]
    store = Store(root, enc, tap)
    rows = []
    notes = []
    train = {lvl: sorted([s for s in scenes if s["level"] == lvl and s["set"] == "train"], key=lambda s: s["uid"]) for lvl in LEVELS}
    Xtr, trs = {}, {}
    for lvl in LEVELS:
        X, keep = store.get("two_ear", "0", [s["uid"] for s in train[lvl]])
        have = set(keep)
        trs[lvl] = [s for s in train[lvl] if s["uid"] in have]
        Xtr[lvl] = X
        if len(keep) != len(train[lvl]):
            notes.append(f"{lvl}: {len(train[lvl]) - len(keep)} training scenes without features")

    one, per_class, two_slot, pc_n = None, {}, {}, {}
    losses = []                                  # loss_history.jsonl lines of this tap
    if len(trs["R1"]):
        one = [ro.AzimuthProbe(P, s, dev).fit(Xtr["R1"], [x["sources"][0]["azimuth_deg"] for x in trs["R1"]]) for s in seeds]
        losses += loss_records(enc, tap, "one_source", "R1", None, one, len(trs["R1"]))
    for lvl in ("R2", "R3"):
        if not len(trs[lvl]):
            continue
        per_class[lvl], pc_n[lvl] = {}, {}
        for c in cfg["generator"]["classes"]:
            sel = [(i, src) for i, x in enumerate(trs[lvl]) for src in x["sources"] if src["class"] == c]
            if len(sel) < 2:
                notes.append(f"{lvl}: class {c} has {len(sel)} training scenes, no probe")
                continue
            ii = [i for i, _ in sel]
            pc_n[lvl][c] = len(ii)
            per_class[lvl][c] = [ro.AzimuthProbe(P, s, dev).fit(Xtr[lvl][ii], [src["azimuth_deg"] for _, src in sel]) for s in seeds]
            losses += loss_records(enc, tap, "per_class", lvl, c, per_class[lvl][c], len(ii))
        if P["two_slot"]["enabled"]:
            az2 = [[src["azimuth_deg"] for src in x["sources"]] for x in trs[lvl]]
            two_slot[lvl] = [ro.TwoSlotProbe(P, s, dev).fit(Xtr[lvl], az2) for s in seeds]
            losses += loss_records(enc, tap, "two_slot", lvl, None, two_slot[lvl], len(trs[lvl]))
    counts = None
    if P["count"]["enabled"]:
        allsc = [x for lvl in LEVELS for x in trs[lvl]]
        if allsc:
            Xc = np.concatenate([Xtr[lvl] for lvl in LEVELS if len(trs[lvl])])
            counts = [ro.CountProbe(P, s, dev).fit(Xc, [len(x["sources"]) for x in allsc]) for s in seeds]
            losses += loss_records(enc, tap, "count", None, None, counts, len(allsc))
    log(f"  {enc}/{tap}: probes trained ({len(seeds)} seeds)")

    def emit(row, uids_srcs, probe, inp, off, preds_by_item):
        row.update({"encoder": enc, "tap": tap, "probe": probe, "input": inp, "offset": off})
        rows.append(row)
        for (uid, sid, cls, true), p in zip(uids_srcs, preds_by_item):
            pred_f.write(json.dumps(clean({"encoder": enc, "tap": tap, "uid": uid, "source_id": sid, "class": cls, "probe": probe,
                                           "seeds": seeds, "input": inp, "offset": off, "true_azimuth_deg": true,
                                           "pred_azimuth_deg": p})) + "\n")

    # ---- gate: the R1 probe on the known-answer clips, two-ear
    gate = {"status": "not_run", "passed": None, "bar": cfg["known_answer"]["min_two_ear_left_right"]}
    if one is not None and ka:
        Xk, keep = store.get("two_ear", "0", [k["uid"] for k in ka])
        if len(keep) == len(ka):
            kk = {k["uid"]: k for k in ka}
            true = np.array([kk[u]["azimuth_deg"] for u in keep])
            pr = stack(one, Xk)
            s = ro.score_azimuth(true, pr, [kk[u]["room"] for u in keep], sc, measures=("lr",))
            gate.update({"status": "run", "n": len(keep), "lr": s["lr"], "passed": bool(s["lr"]["mean"] >= gate["bar"]),
                         "preds": {u: p.tolist() for u, p in zip(keep, pr.T)}})
        else:
            gate["status"] = f"known-answer features missing ({len(keep)} of {len(ka)})"       # passed stays None: "gate_not_run", not a fail
            notes.append(f"known-answer gate not run: {len(keep)} of {len(ka)} clips found under the uids 'KA-<clip_id>'")
    elif ka:
        notes.append("known-answer gate not run: no R1 probe (no R1 training features)")

    # ---- test groups
    groups = defaultdict(list)
    for s in scenes:
        if s["set"] != "train":
            groups[(s["level"], int(round(s["length_s"])), s["set"])].append(s)
    ro_n = cfg["level_rule"]["readout_n"]
    offsets = [offset_label(d) for d in cfg["level_rule"]["readout_offsets_db"]]
    for (lvl, length, st), sl in sorted(groups.items()):
        sl = sorted(sl, key=lambda s: s["uid"])
        for inp in cfg["inputs"]:
            offs = ["0"] + (offsets if (lvl in ro_n and st == cfg["scoring"]["sets_read"].get(lvl) and length == 10) else [])
            for off in offs:
                cur = sl[:ro_n[lvl]] if off != "0" else sl
                X, keep = store.get(inp, off, [s["uid"] for s in cur])
                if not keep:
                    continue
                have = set(keep)
                cur = [s for s in cur if s["uid"] in have]
                rooms = [s["room"] for s in cur]
                base = {"level": lvl, "set": st, "length_s": length, "n_scenes": len(cur)}
                if counts is not None:
                    pc = stack(counts, X)
                    m = ro.score_count([len(s["sources"]) for s in cur], pc, rooms, sc)
                    emit({**base, **m, **tstats(counts, sum(len(trs[l]) for l in LEVELS))}, [(s["uid"], None, None, None) for s in cur],
                         "count", inp, off, pc.T.tolist())
                if lvl == "R1" and one is not None:
                    true = np.array([s["sources"][0]["azimuth_deg"] for s in cur])
                    pr = stack(one, X)
                    m = ro.score_azimuth(true, pr, rooms, sc)
                    emit({**base, **m, **tstats(one, len(trs["R1"]))}, [(s["uid"], s["sources"][0]["source_id"], s["sources"][0]["class"], t) for s, t in zip(cur, true)],
                         "one_source", inp, off, pr.T.tolist())
                if lvl in per_class:
                    items, pr_all, rm_all = [], [], []
                    for j in range(2):
                        for c, models in per_class[lvl].items():
                            idx = [i for i, s in enumerate(cur) if s["sources"][j]["class"] == c]
                            if not idx:
                                continue
                            pc_ = stack(models, X[idx])                                  # (S, len(idx))
                            for k, i in enumerate(idx):
                                src = cur[i]["sources"][j]
                                items.append((cur[i]["uid"], src["source_id"], c, src["azimuth_deg"]))
                                pr_all.append(pc_[:, k])
                                rm_all.append(cur[i]["room"])
                    if items:
                        true = np.array([i[3] for i in items])
                        pr = np.stack(pr_all, axis=1)
                        m = ro.score_azimuth(true, pr, rm_all, sc)
                        ts = {c: tstats(ms, pc_n[lvl][c]) for c, ms in per_class[lvl].items()}
                        emit({**base, **m, "train": ts}, items, "per_class", inp, off, pr.T.tolist())
                if lvl in two_slot:
                    az2 = np.array([[src["azimuth_deg"] for src in s["sources"]] for s in cur])
                    prs = [ro.match_slots(m_.predict(X), az2) for m_ in two_slot[lvl]]          # (S, n, 2)
                    true = np.concatenate([az2[:, 0], az2[:, 1]])
                    pr = np.stack([np.concatenate([p[:, 0], p[:, 1]]) for p in prs])
                    m = ro.score_azimuth(true, pr, rooms + rooms, sc, measures=("acc36", "median_err_deg"))
                    items = [(s["uid"], s["sources"][j]["source_id"], s["sources"][j]["class"], s["sources"][j]["azimuth_deg"]) for j in range(2) for s in cur]
                    emit({**base, **m, **tstats(two_slot[lvl], len(trs[lvl]))}, items, "two_slot", inp, off, pr.T.tolist())
    log(f"  {enc}/{tap}: pooled read-out scored")

    # ---- R4, per frame
    if r4 and cfg["probes"]["per_frame"]["enabled"]:
        try:
            rows += run_r4(enc, tap, trs, root, cfg, r4, dev, pred_f, frame_stride, notes, log)
        except FileNotFoundError as e:
            notes.append(f"R4 not read: {e}")

    # ---- the reading of PLAN section 6
    meas = {}
    for r in rows:
        if r["offset"] != "0" or r["length_s"] != 10:
            continue
        if (r["level"] == "R1" and r["probe"] == "one_source") or (r["level"] in ("R2", "R3") and r["probe"] == "per_class"):
            meas[(r["level"], r["set"], r["input"])] = r
    reading = ro.read_tap(meas, gate["passed"], cfg["scoring"]["bars"], is_reference=(enc == "ref"))
    return {"rows": rows, "gate": gate, "reading": reading, "notes": notes, "loss_records": losses}


def frame_training_set(load, scs, stride, only_class=None):
    """Training rows of a per-frame probe: every stride-th frame of each scene's frame file, labelled with the source's
    azimuth (the scenes are still, so one azimuth per source). only_class None: the first source (R1, one source);
    else every source of that class. Returns (X, azimuths, number of scenes without a frame file)."""
    Xs, azs, missing = [], [], 0
    for s in scs:
        F = load(s["uid"])
        if F is None:
            missing += 1
            continue
        for src in s["sources"]:
            if only_class is None or src["class"] == only_class:
                f = F[::stride]
                Xs.append(f)
                azs.append(np.full(len(f), src["azimuth_deg"]))
                if only_class is None:
                    break
    return (np.concatenate(Xs), np.concatenate(azs), missing) if Xs else (None, None, missing)


def per_frame_probe_cfg(P):
    """The per-frame probes' settings: probes.per_frame.optimizer merged over probes.optimizer (epochs 20 against the pooled
    probes' 300, PLAN amendment 2026-12-04; an updates key there fixes the number of steps)."""
    return dict(P, optimizer={**P["optimizer"], **((P["per_frame"].get("optimizer")) or {})})


def run_r4(enc, tap, trs, root, cfg, r4, dev, pred_f, stride, notes, log):
    P, sc = cfg["probes"], cfg["scoring"]
    seeds = P["seeds"]
    fdir = Path(root) / enc / tap / "two_ear" / "0"
    meta = next((p for p in (fdir / "frames_meta.json", fdir / "frames" / "frames_meta.json") if p.exists()), None)
    if meta is None:
        raise FileNotFoundError(f"{fdir}/frames_meta.json")
    rate = ro.read_frame_rate(meta)

    def frames(uid):
        p = fdir / "frames" / f"{uid}.npy"
        return np.load(p) if p.exists() else None

    def build(scs, only_class=None):
        X, a, n_missing = frame_training_set(frames, scs, stride, only_class)
        msg = f"per-frame training: {n_missing} training scenes without frame features, left out"
        if n_missing and msg not in notes:
            notes.append(msg)
        return X, a

    Pf = per_frame_probe_cfg(P)
    X1, a1 = build(trs["R1"])
    n_rows = {"one_source": 0 if X1 is None else len(X1), "per_class": {}}
    fr1 = [ro.AzimuthProbe(Pf, s, dev).fit(X1, a1) for s in seeds] if X1 is not None else None
    frc = {}
    r23 = trs["R2"] + trs["R3"]
    for c in cfg["generator"]["classes"]:
        Xc, ac = build(r23, only_class=c)
        if Xc is not None:
            n_rows["per_class"][c] = len(Xc)
            frc[c] = [ro.AzimuthProbe(Pf, s, dev).fit(Xc, ac) for s in seeds]
    log(f"  {enc}/{tap}: per-frame probes trained")
    rows = []
    by_group = defaultdict(list)
    for uid, v in sorted(r4.items()):
        by_group[v["group"]].append((uid, v))
    for group, items in sorted(by_group.items()):
        acc = {"all": defaultdict(list), "near_meeting": defaultdict(list), "away": defaultdict(list)}
        skipped = 0
        for uid, v in items:
            F = frames(uid)
            if F is None:
                skipped += 1
                continue
            classes = [s["class"] for s in v["sources"]]
            if len(v["sources"]) == 2 and classes[0] == classes[1]:
                skipped += 1
                continue
            for s in v["sources"]:
                models = fr1 if len(v["sources"]) == 1 else frc.get(s["class"])
                if models is None:
                    skipped += 1
                    continue
                t, true = ro.frame_truth(s["az"], len(F), rate, v["step_s"])
                pr = stack(models, F)
                pred_f.write(json.dumps(clean({"encoder": enc, "tap": tap, "uid": uid, "source_id": s["source_id"], "class": s["class"],
                                               "probe": "frame_one_source" if len(v["sources"]) == 1 else "frame_per_class", "seeds": seeds,
                                               "input": "two_ear", "offset": "0", "t_s": np.round(t, 4), "true_azimuth_deg": true,
                                               "pred_azimuth_deg": pr})) + "\n")
                parts = [("all", np.ones(len(t), bool))]
                if v["meeting_s"] is not None:
                    near = np.abs(t - v["meeting_s"]) <= 1.0
                    parts += [("near_meeting", near), ("away", ~near)]
                for name, mask in parts:
                    a = acc[name]
                    a["true"].append(true[mask]); a["pred"].append(pr[:, mask]); a["room"] += [v["room"]] * int(mask.sum()); a["scenes"].append(uid)
        for name, a in acc.items():
            if not a["true"]:
                continue
            true = np.concatenate(a["true"])
            m = ro.score_azimuth(true, np.concatenate(a["pred"], axis=1), a["room"], sc)
            probe = "frame_one_source" if group.startswith("a_gap") else "frame_per_class"
            rows.append({"encoder": enc, "tap": tap, "level": "R4", "set": group if name == "all" else f"{group}:{name}", "length_s": 10,
                         "input": "two_ear", "offset": "0", "probe": probe, "n_scenes": len(set(a["scenes"])), "n_skipped": skipped, **m,
                         "n_train_rows": n_rows["one_source"] if probe == "frame_one_source" else n_rows["per_class"],
                         "train_frame_stride": stride,
                         "train": tstats(fr1 if probe == "frame_one_source" else sum(frc.values(), []), 0)})
    return rows


# ------------------------------------------------------------------------------------------------ the whole run
def run(cfg, scenes_path, feat_root, out_dir, ka_csv=None, r4_dir=None, device=None, encoders=None, frame_stride=None, log=print):
    """frame_stride None: config probes.per_frame.train_frame_stride, absent = 1 (every frame)."""
    if frame_stride is None:
        frame_stride = int((cfg["probes"]["per_frame"].get("train_frame_stride")) or 1)
    out = Path(out_dir)
    for name in ("predictions.jsonl", "summary.json", "loss_history.jsonl"):
        if (out / name).exists():
            raise FileExistsError(f"{out / name} exists: a rerun does not overwrite committed output; give another --out")
    dev = ro.get_device(device)
    scenes = load_scenes(scenes_path)
    ka = ro.build_known_answer(ka_csv) if ka_csv else []
    r4 = ro.build_r4(r4_dir, cfg["r4"]["scenes"]) if r4_dir else {}
    out.mkdir(parents=True, exist_ok=True)
    summary = {"meta": {"scenes": str(scenes_path), "seeds": cfg["probes"]["seeds"], "bootstrap": cfg["scoring"]["bootstrap"],
                        "bars": cfg["scoring"]["bars"], "n_scenes": len(scenes), "n_known_answer": len(ka), "n_r4_scenes": len(r4),
                        "device": str(dev), "choices": CHOICES,
                        "pooled_optimizer": cfg["probes"]["optimizer"], "per_frame_enabled": bool(cfg["probes"]["per_frame"]["enabled"])},
               "rows": [], "gate": {}, "reading": {}, "notes": {}}
    with open(out / "predictions.jsonl", "x", encoding="utf-8") as pf, open(out / "loss_history.jsonl", "x", encoding="utf-8") as lf:
        for enc, ec in cfg["encoders"].items():
            if encoders and enc not in encoders:
                continue
            tap_reads = {}
            for tap in ec["taps"]:
                if not (Path(feat_root) / enc / tap).exists():
                    continue
                log(f"{enc}/{tap}")
                r = run_tap(enc, tap, scenes, feat_root, cfg, ka, r4, dev, pf, frame_stride, log)
                for rec in r["loss_records"]:
                    lf.write(json.dumps(clean(rec)) + "\n")
                summary["rows"] += r["rows"]
                summary["gate"][f"{enc}/{tap}"] = r["gate"]
                summary["reading"].setdefault(enc, {"taps": {}, "encoder_labels": []})["taps"][tap] = r["reading"]
                summary["notes"][f"{enc}/{tap}"] = r["notes"]
                tap_reads[tap] = r["reading"]
            if tap_reads:
                summary["reading"][enc]["encoder_labels"] = ro.read_encoder(tap_reads)
    labels = sorted({l for e in summary["reading"].values() for t in e["taps"].values() for l in t["labels"]} |
                    {l for e in summary["reading"].values() for l in e["encoder_labels"]})
    summary["labels_reached"] = labels
    (out / "summary.json").write_text(json.dumps(clean(summary), indent=1), encoding="utf-8")
    return summary


def print_summary(summary, f=sys.stdout):
    f.write("encoder/tap          gate   R1     R2(B)  R2(A)  R3(B)  labels\n")
    p = lambda x: "-" if x is None else ("pass" if x else "FAIL")
    for enc, e in summary["reading"].items():
        for tap, r in e["taps"].items():
            g = summary["gate"][f"{enc}/{tap}"]["passed"]
            def lv(l, s):
                return p(((r.get(l) or {}).get(s) or {}).get("passed")) if r.get("R2R3_read") else "-"
            f.write(f"{enc + '/' + tap:<20} {p(g):<6} {p(r['R1']['passed']):<6} {lv('R2', 'B'):<6} {lv('R2', 'A'):<6} {lv('R3', 'B'):<6} {', '.join(r['labels'])}\n")
        if e["encoder_labels"]:
            f.write(f"{enc} (across taps): {', '.join(e['encoder_labels'])}\n")
    f.write("labels reached: " + ", ".join(summary["labels_reached"]) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="run dir: <run>/scenes.jsonl, <run>/features, <run>/readout")
    ap.add_argument("--scenes"); ap.add_argument("--features"); ap.add_argument("--out")
    ap.add_argument("--config"); ap.add_argument("--device")
    ap.add_argument("--known-answer", help="clips.csv (default: config known_answer.clips_csv)")
    ap.add_argument("--r4-gt", help="ground_truth dir (default: config r4.source_run/gen/ground_truth)")
    ap.add_argument("--no-r4", action="store_true")
    ap.add_argument("--encoders", nargs="*")
    ap.add_argument("--train-frame-stride", type=int, default=None, help="use every n-th training frame of the per-frame probes (default: config probes.per_frame.train_frame_stride, else all)")
    a = ap.parse_args(argv)
    cfg = common.load_config(a.config)
    run_dir = Path(a.run) if a.run else None
    scenes = a.scenes or (run_dir / "scenes.jsonl" if run_dir else None)
    feats = a.features or (run_dir / "features" if run_dir else None)
    out = a.out or (run_dir / "readout" if run_dir else None)
    if not (scenes and feats and out):
        ap.error("give --run, or --scenes, --features and --out")
    ka = a.known_answer or str(_paths.EXP / cfg["known_answer"]["clips_csv"])
    r4 = None if a.no_r4 else (a.r4_gt or str(_paths.EXP / cfg["r4"]["source_run"] / "gen" / "ground_truth"))
    s = run(cfg, scenes, feats, out, ka, r4, a.device, a.encoders, a.train_frame_stride)
    print_summary(s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
