#!/usr/bin/env python3
"""Post hoc check 2 (PLAN amendment 2026-12-10): stop D's occluded reading with a two-layer MLP probe in place of the
linear layer, on stop D's kept arrays, steps, folds and labels; the linear T1 headline re-run as a pipeline check.

  python posthoc_stopd_mlp.py --run RUN/stopd-v1 --out OUT_DIR [--device cpu]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXP.parent / "2026-12-03-encoder-check" / "src"))

import stopd_analyze as sa  # noqa: E402
import stopd_lib as lib  # noqa: E402
import readout as ro  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

HIDDEN = 64
REPRO_TOL = 1e-6
HEADLINE_KEY = "t1/newest/b/occluded/all/two_ear"
ILD_IPD_KEY = "ild_ipd/newest/b/occluded/all/two_ear"


def train_mlp(Xt, out_dim, batch_loss, opt_cfg, batch_size, seed, device, hidden=HIDDEN):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = nn.Sequential(nn.Linear(Xt.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, out_dim)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=opt_cfg["lr"])
    n = Xt.shape[0]
    steps = int(opt_cfg["updates"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    done = 0
    while done < steps:
        perm = torch.randperm(n, generator=gen)
        for s in range(0, n, batch_size):
            if done >= steps:
                break
            idx = perm[s:s + batch_size].to(device)
            loss = batch_loss(net(Xt[idx]), idx)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            done += 1
    return net


class MLPAzimuthProbe(ro.AzimuthProbe):
    def fit(self, X, az):
        az = np.asarray(az, dtype=float)
        Xt = self._prep(X, fit=True)
        soft = torch.from_numpy(ro.soft_labels(az, self.cfg["soft_label"]["sigma_deg"]).astype(np.float32)).to(self.device)

        def loss_fn(logits, idx):
            return -(soft[idx] * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()

        self.lin = train_mlp(Xt, ro.N_BINS, loss_fn, self.cfg["optimizer"], self.cfg["batch_size"], self.seed, self.device)
        with torch.no_grad():
            logits = ro._logits_all(self.lin, Xt)
        self.final_loss = float(-(soft * torch.log_softmax(logits, dim=1)).sum(dim=1).mean())
        self.train_acc = float((logits.argmax(1).cpu().numpy() == ro.bin_index(az)).mean())
        return self


def balanced_boot(true_az, preds, counts, uniq_index):
    corr = lib.side_correct(true_az, preds)
    t = lib.side_of(true_az)
    S = counts.shape[1]
    isL, isR = (t > 0).astype(float), (t < 0).astype(float)
    cL = np.bincount(uniq_index, weights=corr * isL, minlength=S)
    cR = np.bincount(uniq_index, weights=corr * isR, minlength=S)
    nL = np.bincount(uniq_index, weights=isL, minlength=S)
    nR = np.bincount(uniq_index, weights=isR, minlength=S)
    point = 0.5 * (cL.sum() / nL.sum() + cR.sum() / nR.sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = 0.5 * (counts @ cL / (counts @ nL) + counts @ cR / (counts @ nR))
    return point, boots


def paired_diff(true_az, preds_a, preds_b, scenes, resamples, level, seed):
    uniq, inv = np.unique(np.asarray(scenes), return_inverse=True)
    S = len(uniq)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(S, np.full(S, 1.0 / S), size=int(resamples)).astype(float)
    pa, ba = balanced_boot(true_az, preds_a, counts, inv)
    pb, bb = balanced_boot(true_az, preds_b, counts, inv)
    d = ba - bb
    d = d[~np.isnan(d)]
    a = (1.0 - level) / 2.0
    lo, hi = np.quantile(d, [a, 1.0 - a])
    return {"mean": float(pa - pb), "lo": float(lo), "hi": float(hi), "a": float(pa), "b": float(pb), "n_scenes": int(S)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--predictions", default=None, help="also write the newest, probe (b) predictions on the occluded steps (npz, holds ids)")
    a = ap.parse_args(argv)
    run, out = Path(a.run), Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"REFUSED: {out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg = sa.load_cfg()
    import yaml
    xcfg = yaml.safe_load((EXP / cfg["features"]["encoder_check_config"]).read_text(encoding="utf-8"))
    inputs = list(cfg["features"]["inputs"])
    rows, F = sa.load_draw(run, "main", inputs)
    min_lat = float(cfg["scoring"]["min_lateral_deg"])
    sc = sa.scoring_cfg(cfg)
    bs = sc["bootstrap"]
    P = sa.probe_cfg(cfg, xcfg)
    seeds = P["seeds"]
    rule = cfg["scoring"]["occluded_rule"]
    printed = json.loads((run / "summary.json").read_text(encoding="utf-8"))["lr"]
    stopd_t1 = {k: float(printed[HEADLINE_KEY]["balanced"][k]) for k in ("mean", "lo", "hi")}
    ild_ipd_linear_lo = float(printed[ILD_IPD_KEY]["balanced"]["lo"])
    scenes = [r["scene"] for r in rows]
    cf = lib.crossfit_folds(scenes, int(cfg["split"]["seed"]))
    fold = np.array([cf["fold_of_scene"][s] for s in scenes])
    az = np.array([float(r["azimuth_deg"]) for r in rows])
    masks = {s: lib.step_set(rows, s, min_lat) for s in ("los", "occluded", "occluded_any")}
    occ = np.flatnonzero(masks["occluded"])
    los = np.flatnonzero(masks["los"])
    sc_occ = [scenes[i] for i in occ]
    sc_los = [scenes[i] for i in los]

    def fit_predict(kind, feat, frm, pk):
        Xall = {inp: lib.form(F[(feat, inp)], frm) for inp in inputs}
        pred = {inp: np.zeros((len(seeds), len(rows))) for inp in inputs}
        tr_acc = []
        for f in (0, 1):
            tr = fold != f
            if pk == "b":
                tr = tr & masks[cfg["probe"]["b_train_steps"]]
            cls = ro.AzimuthProbe if kind == "linear" else MLPAzimuthProbe
            ms = [cls(P, s, a.device).fit(Xall["two_ear"][tr], az[tr]) for s in seeds]
            tr_acc.append([m.train_acc for m in ms])
            te = np.flatnonzero(fold == f)
            for inp in inputs:
                pred[inp][:, te] = sa.stack_pred(ms, Xall[inp][te])
        return pred, tr_acc

    res = {"what": "post hoc check 2, PLAN amendment 2026-12-10", "hidden": HIDDEN,
           "probe_cfg": {k: P[k] for k in ("optimizer", "batch_size", "soft_label", "seeds")},
           "n_occluded_steps": int(len(occ)), "n_occluded_scenes": len(set(sc_occ)), "cells": {}}
    preds = {}
    t1_lin, acc_lin = fit_predict("linear", "t1", "newest", "b")
    preds[("linear", "t1", "newest", "b")] = t1_lin
    lin_blk = lib.lr_block(az[occ], t1_lin["two_ear"][:, occ], sc_occ, bs["resamples"], bs["level"], bs["seed"])
    lin_one = lib.lr_block(az[occ], t1_lin["one_channel"][:, occ], sc_occ, bs["resamples"], bs["level"], bs["seed"])
    res["linear_t1_newest_b"] = {"two_ear": lin_blk, "one_channel": lin_one, "train_acc": acc_lin,
                                 "reading": lib.occluded_reading(lin_blk, lin_one, rule)}
    bal = lin_blk["balanced"]
    repro = all(abs(bal[k] - stopd_t1[k]) <= REPRO_TOL for k in ("mean", "lo", "hi"))
    mac_p = run.parent / "stopd-v1-logs" / "summary-mac.json"
    mac = None
    if mac_p.exists():
        mb = json.loads(mac_p.read_text(encoding="utf-8"))["lr"][HEADLINE_KEY]["balanced"]
        mac = {k: float(mb[k]) for k in ("mean", "lo", "hi")}
    res["linear_reproduces_stopd"] = {"ok": bool(repro), "found": {k: bal[k] for k in ("mean", "lo", "hi")},
                                      "stopd_summary": stopd_t1, "stopd_summary_mac_beside": mac, "tolerance": REPRO_TOL,
                                      "torch": torch.__version__, "numpy": np.__version__}
    print(f"[linear re-run] T1 newest (b) balanced {bal['mean']:.6f} [{bal['lo']:.6f}, {bal['hi']:.6f}] reproduces: {repro}",
          flush=True)
    if not repro:
        res["reading"] = {"label": "not_readable", "why": "the linear re-run does not reproduce stop D's printed headline"}
        (out / "summary.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        return 2
    for feat in lib.FEATURES:
        for frm in lib.FORMS:
            for pk in ("b", "a"):
                pred, tr_acc = fit_predict("mlp", feat, frm, pk)
                preds[("mlp", feat, frm, pk)] = pred
                blk = {inp: lib.lr_block(az[occ], pred[inp][:, occ], sc_occ, bs["resamples"], bs["level"], bs["seed"])
                       for inp in inputs}
                flip = ro.score_azimuth(az[occ], pred["swapped"][:, occ], sc_occ, sc, measures=("flip_share",)).get("flip_share")
                los_blk = lib.lr_block(az[los], pred["two_ear"][:, los], sc_los, bs["resamples"], bs["level"], bs["seed"])
                rd = lib.occluded_reading(blk["two_ear"], blk["one_channel"], rule)
                res["cells"][f"{feat}/{frm}/{pk}"] = {"occluded": blk, "swapped_flip": flip, "los_two_ear": los_blk,
                                                     "train_acc": tr_acc, "label": rd["label"]}
                b = blk["two_ear"]["balanced"]
                print(f"[mlp] {feat}/{frm}/{pk}: occluded balanced {b['mean']:.4f} [{b['lo']:.4f}, {b['hi']:.4f}] "
                      f"label {rd['label']}; one-channel {blk['one_channel']['balanced']['mean']:.4f}; "
                      f"{time.time() - t0:.0f} s", flush=True)
    two = lambda k: preds[k]["two_ear"][:, occ]
    if a.predictions:
        np.savez(a.predictions, episode_id=np.array([rows[i]["episode_id"] for i in occ]),
                 k=np.array([rows[i]["k"] for i in occ]), azimuth_deg=az[occ],
                 **{"_".join(x): two(x) for x in preds if x[2:] == ("newest", "b")})
    C = {"C1 mlp t1 - linear t1": (("mlp", "t1", "newest", "b"), ("linear", "t1", "newest", "b")),
         "C2 mlp ild_ipd - mlp t1": (("mlp", "ild_ipd", "newest", "b"), ("mlp", "t1", "newest", "b")),
         "C3 mlp ild - mlp t1": (("mlp", "ild", "newest", "b"), ("mlp", "t1", "newest", "b"))}
    res["contrasts"] = {name: paired_diff(az[occ], two(x), two(y), sc_occ, bs["resamples"], bs["level"], bs["seed"])
                        for name, (x, y) in C.items()}
    h = res["cells"]["t1/newest/b"]
    ii = res["cells"]["ild_ipd/newest/b"]["occluded"]["two_ear"]["balanced"]["mean"]
    one = h["occluded"]["one_channel"]["balanced"]["mean"]
    c2 = res["contrasts"]["C2 mlp ild_ipd - mlp t1"]
    if ii < ild_ipd_linear_lo:
        lab, why = "not_readable", f"MLP ild_ipd point {ii:.4f} below the linear's lower bound {ild_ipd_linear_lo:.4f}"
    elif one > float(rule["one_channel_max"]):
        lab, why = "void", f"MLP T1 one-channel balanced point {one:.4f} above {rule['one_channel_max']}"
    elif res["contrasts"]["C1 mlp t1 - linear t1"]["hi"] < 0 and h["label"] != "carries":
        lab, why = "not_readable_mlp_under_reads_t1", "C1 interval entirely below 0"
    elif h["label"] == "carries":
        lab, why = "t1_holds_the_side_non_linearly", "MLP T1 label carries (lower bound at least 0.70)"
    elif c2["lo"] > 0:
        lab, why = "does_not_stronger_readout_leaves_the_gap", "MLP T1 not carries and C2 lower bound above 0"
    else:
        lab, why = "unsettled", "MLP T1 not carries and C2 interval reaches 0 or below"
    res["reading"] = {"label": lab, "why": why, "mlp_t1_label": h["label"]}
    res["seconds"] = round(time.time() - t0, 1)
    (out / "summary.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"reading": res["reading"], "contrasts": res["contrasts"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
