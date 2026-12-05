#!/usr/bin/env python3
"""Stop D, the reading: SARL's probe (via the encoder check) on T1 and the two hand-crafted references, binned per
query (S3-5), two-fold cross-fitted over scenes (each fold scored by the probes trained on the other; planning's
choice); section 6's bars on the line-of-sight steps; the occluded-step reading (balanced accuracy, probe (b) as the
headline); the two-draw agreement; the first-wavefront estimate beside them.
Writes RUN/split.json (the folds) and RUN/summary.json (committed: counts, shares and intervals) and RUN/predictions.jsonl
(local). Runs on the machine after the features, and again on the Mac on the copied run (--summary-name).

  stopd_analyze.py report --run RUN [--summary-name summary.json] [--device cpu]
  stopd_analyze.py twodraw-check --run RUN --noise-v1 NOISE_RUN --out FILE     # Mac, after copy-off: clips vs noise-v1
  stopd_analyze.py dryrun-tables --steps-from STOPC_RENDER [--steps-override DIR] [--draw2-steps DIR] --out DIR
                                                                               # Mac dry run only: tables from stop C's
                                                                               # per-step records, SYNTHETIC features

Design and readings: PLAN.md section 6 "Stop D" and the amendment "2026-12-05: stop D design"; values:
../config-stopd.yaml; the probe, its scoring and the room bootstrap: the encoder check's readout.py, imported unchanged
(AzimuthProbe, score_azimuth). Mechanical; the decisions the readings lead to are the owner's.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
X_SRC = EXP.parent / "2026-12-03-encoder-check" / "src"
for _p in (str(HERE),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stopd_lib as lib  # noqa: E402

SYNTH_MARKER = "SYNTHETIC_DRY_RUN"
SETS = ("los", "occluded")
MEASURES = ("lr", "flip_share", "fb", "acc36")      # the median angular error is not asked for here (slow bootstrap)


def load_cfg(path=None) -> dict:
    import stopd_audio
    return stopd_audio.load_cfg(path)


def read_jsonl(p: Path) -> list:
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def load_draw(run: Path, draw: str, inputs) -> tuple:
    """Window rows of one draw and, per feature and input, the (n, bins, D) array aligned with the rows."""
    rows = read_jsonl(run / "windows" / draw / "windows.jsonl")
    eps = list(dict.fromkeys(r["episode_id"] for r in rows))
    feats = {}
    for what, names in (("e1", ("t1",)), ("ref", ("ild_ipd", "ild"))):
        d = run / "features" / draw / what
        per = {e: np.load(d / f"{e}.npz") for e in eps}
        for nm in names:
            for inp in inputs:
                parts = []
                for e in eps:
                    arr = per[e][f"{nm}__{inp}"]
                    n_e = sum(1 for r in rows if r["episode_id"] == e)
                    if arr.shape[0] != n_e:
                        raise SystemExit(f"{draw}/{what}/{e}: {arr.shape[0]} feature rows, {n_e} windows")
                    parts.append(arr)
                feats[(nm, inp)] = np.concatenate(parts)
    order = {e: i for i, e in enumerate(eps)}
    keyed = sorted(range(len(rows)), key=lambda i: (order[rows[i]["episode_id"]], rows[i]["k"]))
    if keyed != list(range(len(rows))):
        raise SystemExit(f"{draw}: windows.jsonl rows are not grouped by episode in k order")
    return rows, feats


def scoring_cfg(cfg: dict) -> dict:
    b = cfg["scoring"]["bootstrap"]
    return {"bootstrap": {"resamples": int(b["resamples"]), "level": float(b["level"]), "seed": int(b["seed"])},
            "left_right_exclude_deg": float(cfg["scoring"]["left_right_exclude_deg"])}


def probe_cfg(cfg: dict, xcfg: dict) -> dict:
    P = copy.deepcopy(xcfg["probes"])
    P["optimizer"] = dict(P["optimizer"], updates=int(cfg["probe"]["updates"]))
    P["seeds"] = list(cfg["probe"]["seeds"])
    return P


def stack_pred(models, X) -> np.ndarray:
    return np.stack([m.predict(X) for m in models]) if len(X) else np.zeros((len(models), 0))


def wavefront_block(rows, mask, scenes, sc, ro) -> dict:
    v = lib.first_wavefront_values([r for r, m in zip(rows, mask) if m])
    rooms = [s for s, m in zip(scenes, mask) if m]
    if not len(v):
        return {"n": 0}
    b = ro.boot_mean(v, rooms, sc["bootstrap"]["resamples"], sc["bootstrap"]["level"], sc["bootstrap"]["seed"])
    return {"n": int(len(v)), "n_right": int(v.sum()), "share": b}


def report(run: Path, cfg: dict, device: str = "cpu", log=print) -> tuple:
    sys.path.insert(0, str(X_SRC))
    import readout as ro
    import yaml
    xcfg = yaml.safe_load((EXP / cfg["features"]["encoder_check_config"]).read_text(encoding="utf-8"))
    inputs = list(cfg["features"]["inputs"])
    rows, F = load_draw(run, "main", inputs)
    d2_inputs = list(cfg["two_draw"]["inputs"])
    have_d2 = (run / "windows" / "draw2" / "windows.jsonl").exists()
    rows2, F2 = load_draw(run, "draw2", d2_inputs) if have_d2 else ([], {})
    min_lat = float(cfg["scoring"]["min_lateral_deg"])
    sc = scoring_cfg(cfg)
    bs = sc["bootstrap"]
    P = probe_cfg(cfg, xcfg)
    seeds = P["seeds"]

    # ---- two-fold cross-fitting over scenes (amendment "stop D choices", item 1 (i)): each fold's windows are scored
    # by the probes trained on the other fold, so every scene is tested once and the bootstrap runs over all scenes
    scenes = [r["scene"] for r in rows]
    cf = lib.crossfit_folds(scenes, int(cfg["split"]["seed"]))
    fold = np.array([cf["fold_of_scene"][s] for s in scenes])
    az = np.array([float(r["azimuth_deg"]) for r in rows])
    enclosed = np.array([bool(r["enclosed"]) for r in rows])
    masks = {s: lib.step_set(rows, s, min_lat) for s in ("los", "occluded", "occluded_any", "los_any")}
    log(f"[cross-fitting] {cf['n_scenes']} scenes: {len(cf['folds'][0])} in fold 0, {len(cf['folds'][1])} in fold 1; "
        f"windows {int((fold == 0).sum())} and {int((fold == 1).sum())}")

    out = {"crossfit": {"folds": 2, "seed": cf["seed"], "n_scenes": cf["n_scenes"],
                        "n_scenes_per_fold": [len(cf["folds"][0]), len(cf["folds"][1])]},
           "n_windows": {"all": len(rows), "fold0": int((fold == 0).sum()), "fold1": int((fold == 1).sum())},
           "test_steps": {}, "probe_training_windows": {}, "scores": {}, "lr": {}, "section6": {}, "occluded": {},
           "two_draw": {}, "wavefront": {}}
    for s in ("los", "occluded"):
        m = masks[s]
        out["test_steps"][s] = {"n": int(m.sum()), "n_scenes": len({x for x, mm in zip(scenes, m) if mm}),
                                "n_enclosed": int((m & enclosed).sum()),
                                "majority_side_share": lib.majority_side_share([r["true_side"] for r, mm in zip(rows, m) if mm])}

    def part_mask(st, part):
        return masks[st] if part == "all" else masks[st] & (enclosed if part == "enclosed" else ~enclosed)

    preds_out = []
    models = {}
    for feat in lib.FEATURES:
        for frm in lib.FORMS:
            Xall = {inp: lib.form(F[(feat, inp)], frm) for inp in inputs}
            for pk in ("a", "b"):
                pred = {inp: np.zeros((len(seeds), len(rows))) for inp in inputs}
                ntr = []
                for f in (0, 1):
                    tr = fold != f
                    if pk == "b":
                        tr = tr & masks[cfg["probe"]["b_train_steps"]]
                    ntr.append(int(tr.sum()))
                    ms = [ro.AzimuthProbe(P, s, device).fit(Xall["two_ear"][tr], az[tr]) for s in seeds]
                    models[(feat, frm, pk, f)] = ms
                    te = np.flatnonzero(fold == f)
                    for inp in inputs:
                        pred[inp][:, te] = stack_pred(ms, Xall[inp][te])
                out["probe_training_windows"][f"{feat}/{frm}/{pk}"] = ntr
                for st in SETS:
                    for part in ("all", "enclosed", "not_enclosed"):
                        if st == "los" and part != "all":
                            continue
                        idx = np.flatnonzero(part_mask(st, part))
                        for inp in inputs:
                            key = f"{feat}/{frm}/{pk}/{st}/{part}/{inp}"
                            pr = pred[inp][:, idx]
                            sc_i = [scenes[i] for i in idx]
                            out["scores"][key] = ro.score_azimuth(az[idx], pr, sc_i, sc, measures=MEASURES) if len(idx) else None
                            out["lr"][key] = (lib.lr_block(az[idx], pr, sc_i, bs["resamples"], bs["level"], bs["seed"])
                                              if len(idx) else {"n": 0})
                            if part == "all" and inp == "two_ear":
                                for j, i in enumerate(idx):
                                    preds_out.append({"key": key, "episode_id": rows[i]["episode_id"], "k": rows[i]["k"],
                                                      "fold": int(fold[i]), "true_azimuth_deg": az[i],
                                                      "pred_azimuth_deg": pr[:, j].tolist()})
                log(f"  {feat}/{frm}/{pk}: probes trained on {ntr[0]} and {ntr[1]} windows (one per fold); scored")

    # ---- section 6 (probe (a), line-of-sight steps; bars unchanged; balanced accuracy beside)
    bars = cfg["scoring"]["bars"]
    passed = {}
    for feat in lib.FEATURES:
        for frm in lib.FORMS:
            g = lambda inp: out["scores"].get(f"{feat}/{frm}/a/los/all/{inp}")
            r = lib.section6_reading(g("two_ear"), g("swapped"), g("one_channel"), bars)
            lr2 = (g("two_ear") or {}).get("lr") or {}
            r["two_ear_lr_half_width"] = (float(lr2["hi"] - lr2["lo"]) / 2.0 if lr2.get("lo") is not None and lr2.get("hi") is not None
                                          else None)
            r["beside"] = {inp: {k: out["lr"][f"{feat}/{frm}/a/los/all/{inp}"].get(k)
                                 for k in ("balanced", "plain", "majority_side_share")} for inp in ("two_ear", "one_channel")}
            out["section6"][f"{feat}/{frm}"] = r
            passed.setdefault(feat, {})[frm] = r["passed"]
    out["section6"]["outcome"] = lib.section6_outcome(passed["t1"], {k: v for k, v in passed.items() if k != "t1"})

    # ---- the occluded reading: every feature, form and probe; the headline is T1 two-ear, headline_probe, headline_form
    rule = cfg["scoring"]["occluded_rule"]
    for feat in lib.FEATURES:
        for frm in lib.FORMS:
            for pk in ("a", "b"):
                g = lambda inp: out["lr"].get(f"{feat}/{frm}/{pk}/occluded/all/{inp}")
                r = lib.occluded_reading(g("two_ear"), g("one_channel"), rule)
                r["swapped_flip"] = (out["scores"].get(f"{feat}/{frm}/{pk}/occluded/all/swapped") or {}).get("flip_share")
                out["occluded"][f"{feat}/{frm}/{pk}"] = r
    hp, hf = rule["headline_probe"], rule["headline_form"]
    out["occluded"]["headline"] = {"probe": hp, "form": hf, "metric": rule["metric"],
                                   "label": out["occluded"][f"t1/{hf}/{hp}"]["label"],
                                   "beside": {f"t1/{f}/{p}": out["occluded"][f"t1/{f}/{p}"]["label"]
                                              for f in lib.FORMS for p in ("a", "b") if (f, p) != (hf, hp)}}

    # ---- the first-wavefront estimate on the same steps (plain share right, as before; balanced beside)
    for st in SETS:
        for part in ("all", "enclosed", "not_enclosed"):
            m = part_mask(st, part)
            blk = wavefront_block(rows, m, scenes, sc, ro)
            idx = np.flatnonzero(m)
            if len(idx):
                cs = np.array([float(rows[i]["cue_side"]) for i in idx])
                # the cue side as a "prediction" at +-90 degrees (0 = no side: counted as not right, at 0 degrees = right
                # side by side_of, so it is set to a wrong side explicitly)
                t = lib.side_of(az[idx])
                pseudo = np.where(cs > 0, 90.0, np.where(cs < 0, -90.0, -90.0 * t))
                blk["lr_block"] = lib.lr_block(az[idx], pseudo[None, :], [scenes[i] for i in idx], bs["resamples"], bs["level"], bs["seed"])
            out["wavefront"][f"{st}/{part}"] = blk

    # ---- front/back and the level per window (reported, no bar)
    gain = json.loads((run / "gain.json").read_text(encoding="utf-8"))
    lv = [r["level_dbfs"] + gain["gain_db"] if r.get("level_dbfs") is not None else None for r in rows]
    out["level_after_gain_dbfs"] = {"all": lib.level_summary(lv)}
    for s, s2 in (("los", "los_any"), ("occluded", "occluded_any")):
        out["level_after_gain_dbfs"][s] = lib.level_summary([v for v, m in zip(lv, masks[s2]) if m])
    out["gain"] = {k: gain[k] for k in ("gain_db", "level_at_percentile_dbfs", "n_windows") if k in gain}

    # ---- two draws (descriptive): each pair scored by the probes that did not train on its scene
    if have_d2:
        pos = {(r["episode_id"], r["k"]): i for i, r in enumerate(rows)}
        pairs = [(pos[(r["episode_id"], r["k"])], j) for j, r in enumerate(rows2) if (r["episode_id"], r["k"]) in pos]
        i1 = np.array([p[0] for p in pairs], dtype=int)
        i2 = np.array([p[1] for p in pairs], dtype=int)
        r1 = [rows[i] for i in i1]
        d2 = {"n_pairs": len(pairs), "n_episodes": len({rows[i]["episode_id"] for i in i1}),
              "reference_wavefront_agree_all_10fps_steps": cfg["two_draw"]["reference_wavefront_agree"], "sets": {}}
        smask = {s: lib.step_set(r1, s, min_lat) for s in ("occluded_any", "occluded", "los_any", "los")}
        wf = lib.wavefront_agreement([rows[i]["cue_side"] for i in i1], [rows2[j]["cue_side"] for j in i2])
        f1 = fold[i1] if len(i1) else np.zeros(0, dtype=int)
        for s, m in smask.items():
            blk = {"n": int(m.sum()), "wavefront_same_side": float(wf[m].mean()) if m.any() else None}
            for feat in lib.FEATURES:
                for frm in lib.FORMS:
                    for pk in ("a", "b"):
                        ag = []
                        for f in (0, 1):
                            mm = m & (f1 == f)
                            if mm.any():
                                ms = models[(feat, frm, pk, f)]
                                X1 = lib.form(F[(feat, "two_ear")][i1[mm]], frm)
                                X2 = lib.form(F2[(feat, "two_ear")][i2[mm]], frm)
                                ag.append(lib.probe_side_agreement(stack_pred(ms, X1), stack_pred(ms, X2)))
                        ag = np.concatenate(ag) if ag else np.zeros(0)
                        blk[f"{feat}/{frm}/{pk}"] = float(ag.mean()) if len(ag) else None
            d2["sets"][s] = blk
        out["two_draw"] = d2
    return out, cf, preds_out


def cmd_report(a, cfg) -> int:
    run = Path(a.run)
    synthetic = (run / SYNTH_MARKER).exists()
    if synthetic and not a.allow_synthetic:
        raise SystemExit(f"REFUSED: {run} holds synthetic dry-run features ({SYNTH_MARKER}); pass --allow-synthetic")
    if synthetic and a.summary_name == "summary.json":
        raise SystemExit("REFUSED: a synthetic dry run never writes summary.json; give another --summary-name")
    out_p = run / a.summary_name
    if out_p.exists():
        raise SystemExit(f"{out_p} exists; results are never overwritten")
    t0 = time.perf_counter()
    out, split, preds = report(run, cfg, a.device)
    cfg_sha = hashlib.sha256(Path(cfg["_path"]).read_bytes()).hexdigest()
    summary = {"what": "stop D, Step 3 (config-stopd.yaml); counts, shares and intervals only", "synthetic": synthetic,
               "config_sha256": cfg_sha, "argv": sys.argv, "repo_commit": os.environ.get("REPO_COMMIT", "not set"),
               **out, "wall_s": time.perf_counter() - t0, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    sp_p = run / ("split.json" if a.summary_name == "summary.json" else a.summary_name.replace(".json", "_split.json"))
    if not sp_p.exists():
        sp_p.write_text(json.dumps(split, indent=1) + "\n", encoding="utf-8")
    out_p.write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    pp = run / a.summary_name.replace(".json", "_predictions.jsonl").replace("summary_predictions", "predictions")
    with open(pp, "w", encoding="utf-8") as fh:
        for r in preds:
            fh.write(json.dumps(r) + "\n")
    for line in summary_lines(summary, cfg):
        print(line)
    print(f"[done] {out_p}")
    return 0


def _ci(d):
    if not d:
        return "none"
    return f"{d['mean']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]" if d.get("lo") is not None else f"{d['mean']:.3f}"


def summary_lines(s: dict, cfg: dict) -> list:
    L = []
    if s.get("synthetic"):
        L.append("[SYNTHETIC DRY RUN: made-up features; nothing below is a result]")
    ts = s["test_steps"]
    L.append(f"[test steps] line of sight {ts['los']['n']} in {ts['los']['n_scenes']} scenes (majority side "
             f"{ts['los']['majority_side_share']}); occluded {ts['occluded']['n']} in {ts['occluded']['n_scenes']} scenes "
             f"({ts['occluded']['n_enclosed']} enclosed; majority side {ts['occluded']['majority_side_share']})")
    for feat in lib.FEATURES:
        for frm in lib.FORMS:
            r = s["section6"][f"{feat}/{frm}"]
            sc = s["scores"].get(f"{feat}/{frm}/a/los/all/two_ear") or {}
            bb = (r.get("beside") or {}).get("two_ear") or {}
            L.append(f"[section 6] {feat}/{frm}: two-ear left/right {_ci(sc.get('lr'))} (half-width {r.get('two_ear_lr_half_width')}; balanced {_ci(bb.get('balanced'))}, "
                     f"majority side {bb.get('majority_side_share')}), parts {r['parts']}, passed {r['passed']}")
    o = s["section6"]["outcome"]
    L.append(f"[section 6] reading: {o['label']}: {o['text']}; T1 fails read as {o['t1_fail_read_as']}")
    def _blk(d):
        return "none" if not d else f"{d['mean']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]" if d.get("lo") is not None else str(d.get("mean"))
    for feat in lib.FEATURES:
        for frm in lib.FORMS:
            for pk in ("b", "a"):
                r = s["occluded"][f"{feat}/{frm}/{pk}"]
                L.append(f"[occluded] {feat}/{frm}/({pk}): {r['metric']} two-ear {_blk(r.get('two_ear'))} (plain "
                         f"{_blk(r.get('plain_two_ear'))}, majority side {r.get('majority_side_share')}); one-channel "
                         f"{_blk(r.get('one_channel'))} (test: {r.get('one_channel_test')}); flip {r.get('swapped_flip')}; half-width "
                         f"{r.get('half_width')}: {r['label']}")
    h = s["occluded"]["headline"]
    L.append(f"[occluded] headline (T1, probe ({h['probe']}), {h['form']}, {h['metric']}): {h['label']}; beside: {h['beside']}")
    w = s["wavefront"].get("occluded/all", {})
    L.append(f"[wavefront] occluded test steps: {w.get('n_right')} of {w.get('n')} right, {_ci(w.get('share'))}")
    if s.get("two_draw"):
        for st, b in s["two_draw"]["sets"].items():
            L.append(f"[two draws] {st}: n {b['n']}, first-wavefront same side {b['wavefront_same_side']}, T1 newest (a) "
                     f"{b.get('t1/newest/a')}, T1 mean10 (a) {b.get('t1/mean10/a')}")
    L.append(f"[level] after the gain ({s['gain'].get('gain_db')} dB): {s['level_after_gain_dbfs']['all']}")
    return L


# ----------------------------------------------------------------------------- Mac checks and the dry run
def cmd_twodraw_check(a, cfg) -> int:
    """After copy-off (Mac): the 12 kept two-ear clips of stop D's main draw against noise-v1's draw 1 (a-w21), and of
    its second draw against noise-v1's (b-x1-d2), by sha256. Descriptive: equal files mean the two draws are the noise
    test's draws, rendered again on this host."""
    run, nv = Path(a.run), Path(a.noise_v1)
    res = {}
    for mine, theirs in (("paths/main", "paths/a-w21"), ("paths/draw2", "paths/b-x1-d2")):
        eq, n = 0, 0
        for e in [x for x in (run / "draw2_ids.txt").read_text().split() if x]:
            f1, f2 = run / mine / "clips" / f"{e}_two_ear.wav", nv / theirs / "clips" / f"{e}_two_ear.wav"
            if f1.exists() and f2.exists():
                n += 1
                eq += hashlib.sha256(f1.read_bytes()).digest() == hashlib.sha256(f2.read_bytes()).digest()
        res[f"{mine} vs noise-v1 {theirs}"] = {"compared": n, "bit_identical": eq}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    for k, v in res.items():
        print(f"[two-draw check] {k}: {v['bit_identical']} of {v['compared']} clips bit-identical")
    return 0


def cmd_dryrun_tables(a, cfg) -> int:
    """Mac dry run of the reading: window tables built from saved per-step records (no audio) and SYNTHETIC features
    (a made-up side signal, weaker on occluded steps, absent in one-channel, reversed with the ears exchanged). Marks the
    folder SYNTHETIC_DRY_RUN; never a result."""
    import stopd_audio
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    rng = np.random.default_rng(0)
    stride = int(cfg["audio"]["source_frame_stride"])
    nb = int(cfg["audio"]["n_bins"])
    dims = {"t1": 768, "ild_ipd": 192, "ild": 64}
    for draw in ("main", "draw2"):
        ids = stopd_audio.draw_ids(cfg, draw)
        wd = out / "windows" / draw
        wd.mkdir(parents=True)
        rows = []
        for e in ids:
            src = Path(a.steps_from)
            if a.steps_override and (Path(a.steps_override) / "episodes" / e / "steps.jsonl").exists():
                src = Path(a.steps_override)
            if draw == "draw2" and a.draw2_steps:
                src = Path(a.draw2_steps)
            sp = src / "episodes" / e / "steps.jsonl"
            if not sp.exists():
                continue
            steps = read_jsonl(sp)
            ep = json.loads((Path(a.steps_from) / "episodes" / e / "episode.json").read_text(encoding="utf-8"))
            for k, fr in enumerate(lib.kept_frames(len(steps), stride)):
                s = steps[fr]
                rows.append({"draw": draw, "episode_id": e, "scene": stopd_audio.scene_of(e), "k": k, "frame": fr,
                             "level_dbfs": None, "enclosed": len(ep.get("source_inside_other_boxes") or []) > 0,
                             **{f: s[f] for f in ("los", "lateral_deg", "azimuth_deg", "true_side", "cue_side")}})
        with open(wd / "windows.jsonl", "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        inputs = cfg["features"]["inputs"] if draw == "main" else cfg["two_draw"]["inputs"]
        for what, names in (("e1", ("t1",)), ("ref", ("ild_ipd", "ild"))):
            fd = out / "features" / draw / what
            fd.mkdir(parents=True)
            for e in dict.fromkeys(r["episode_id"] for r in rows):
                er = [r for r in rows if r["episode_id"] == e]
                arrs = {}
                for nm in names:
                    D = dims[nm]
                    base = rng.normal(size=(len(er), nb, D)).astype(np.float32)
                    sig = np.array([np.sin(np.radians(r["azimuth_deg"])) * (2.0 if r["los"] else 0.6) for r in er])
                    cosv = np.array([np.cos(np.radians(r["azimuth_deg"])) for r in er])
                    for inp in inputs:
                        x = base.copy()
                        s = {"two_ear": sig, "swapped": -sig, "one_channel": 0.0 * sig}[inp]
                        x[:, :, :8] += s[:, None, None]
                        x[:, :, 8:12] += cosv[:, None, None]
                        arrs[f"{nm}__{inp}"] = x
                np.savez(fd / f"{e}.npz", **arrs)
    (out / "gain.json").write_text(json.dumps({"gain_db": 0.0, "synthetic": True}) + "\n", encoding="utf-8")
    (out / SYNTH_MARKER).write_text("made-up features for a dry run of stopd_analyze.py; never a result\n", encoding="utf-8")
    # plumbing check against a committed figure: the noise test's first-wavefront two-draw agreement on ALL steps of the
    # 12 batch episodes (648 of 1,169 occluded), when both draws' records are given
    if a.steps_override and a.draw2_steps:
        agree = n = 0
        for e in stopd_audio.draw_ids(cfg, "draw2"):
            s1 = read_jsonl(Path(a.steps_override) / "episodes" / e / "steps.jsonl")
            s2 = read_jsonl(Path(a.draw2_steps) / "episodes" / e / "steps.jsonl")
            for x, y in zip(s1, s2):
                if not x["los"]:
                    n += 1
                    agree += int(x["cue_side"]) == int(y["cue_side"])
        print(f"[dryrun] first-wavefront two-draw agreement, all occluded 10 fps steps of the 12: {agree} of {n} "
              f"(noise-v1 reported {cfg['two_draw']['reference_wavefront_agree']})")
    print(f"[dryrun] tables and SYNTHETIC features -> {out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("report")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--summary-name", default="summary.json")
    p.add_argument("--device", default="cpu")
    p.add_argument("--allow-synthetic", action="store_true")
    p = sub.add_parser("twodraw-check")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--noise-v1", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("dryrun-tables")
    p.add_argument("--steps-from", type=Path, required=True)
    p.add_argument("--steps-override", type=Path, default=None)
    p.add_argument("--draw2-steps", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    return {"report": cmd_report, "twodraw-check": cmd_twodraw_check, "dryrun-tables": cmd_dryrun_tables}[a.cmd](a, cfg)


if __name__ == "__main__":
    sys.exit(main())
