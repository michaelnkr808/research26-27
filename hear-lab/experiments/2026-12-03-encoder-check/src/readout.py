"""Read-out and scoring of the encoder check (decision 004, part 1): linear probes on frozen features, the measures, the
room bootstrap and the reading rules of PLAN section 6. Pure functions and small classes; the file handling and the
order of work are in run_readout.py. Values come from config.yaml (passed in as the loaded dict).

Which parts follow a paper and which are ours (PLAN section 5 and the PROPOSED choices):
  * SARL (arXiv 2606.05544): linear probe on time-mean features, 36 azimuth classes of 10 degrees, Gaussian soft labels,
    cross-entropy, Adam lr 1e-4, cosine decay, 20 epochs, three seeds. Sigma and the batch size are ours (config, "impl").
    The epochs are ours (PLAN amendment 2026-12-04): 300 for the pooled probes (SARL's number of updates on our 1,000
    training scenes), 20 over every frame for the per-frame probes (config probes.per_frame.optimizer).
  * AURA (arXiv 2611.13687, preprint): two sources scored on the queried source, chosen by its sound class. The probe per
    queried class is ours (E-S7).
  * Ours: the two-slot probe with matching (E-S8), the count probe (E-S9), the per-frame probes (E-S10), the measures
    and bars (E-S12), the hand-crafted reference (features, not here), the reading labels, the room bootstrap.
Implementation choices PLAN.md and config.yaml do not fix are marked "choice:" below and listed in run_readout.py's report.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

N_BINS = 36
BIN_DEG = 10.0
CENTRES = -180.0 + BIN_DEG * np.arange(N_BINS) + BIN_DEG / 2.0   # bin j covers [-180 + 10 j, -170 + 10 j)


# ------------------------------------------------------------------------------------------------ angles and bins
def wrap180(a):
    """Wrap degrees into [-180, 180). 180 maps to -180 (the same direction)."""
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


def ang_err(a, b):
    """Absolute angular difference in degrees, in [0, 180], wrapping around the circle."""
    return np.abs(wrap180(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def bin_index(az):
    """Bin j = [-180 + 10 j, -170 + 10 j); +180 is the same direction as -180 and falls in bin 0."""
    j = np.floor((wrap180(az) + 180.0) / BIN_DEG + 1e-9).astype(int)
    return j % N_BINS


def bin_centre(j):
    return -180.0 + BIN_DEG * np.asarray(j) + BIN_DEG / 2.0


def soft_labels(az, sigma_deg):
    """Gaussian over the circular distance from each bin centre to the azimuth, normalised (SARL's form; sigma is ours)."""
    az = np.atleast_1d(np.asarray(az, dtype=float))
    d = ang_err(CENTRES[None, :], az[:, None])
    w = np.exp(-0.5 * (d / sigma_deg) ** 2)
    return w / w.sum(axis=1, keepdims=True)


def side(az):
    """+1 left (azimuth above 0), -1 right. The azimuth convention is +left, 0 ahead, as the scenes."""
    a = wrap180(az)
    return np.where(a > 0, 1, -1)


def lr_scorable(az, excl_deg):
    """Not scored for left/right: within excl_deg of straight ahead (0) or straight behind (180). choice: exactly excl_deg away is scored."""
    a = np.abs(wrap180(az))
    return (a >= excl_deg) & (a <= 180.0 - excl_deg)


def fb_scorable(az, excl_deg):
    """Front/back (reported, no bar). choice: the same exclusion rule around the left and right ears (+-90)."""
    return np.abs(np.abs(wrap180(az)) - 90.0) >= excl_deg


def is_front(az):
    return np.abs(wrap180(az)) < 90.0


def nearest_step(t_s, n_steps, step_s=0.1):
    """Index of the ground-truth step nearest in time to t_s (steps at 0, 0.1, ...), clamped to the available steps."""
    k = np.rint(np.asarray(t_s, dtype=float) / step_s).astype(int)
    return np.clip(k, 0, n_steps - 1)


def match_slots(pred2, true2):
    """Two-slot matching: reorder the slots of pred2 (n, 2) to the permutation of lower total angular error to true2 (n, 2)."""
    e0 = ang_err(pred2[:, 0], true2[:, 0]) + ang_err(pred2[:, 1], true2[:, 1])
    e1 = ang_err(pred2[:, 1], true2[:, 0]) + ang_err(pred2[:, 0], true2[:, 1])
    swap = e1 < e0                                    # ties keep the given order
    out = pred2.copy()
    out[swap] = pred2[swap][:, ::-1]
    return out


# ------------------------------------------------------------------------------------------------ bootstrap and measures
def _ci(point, boots, level):
    b = boots[~np.isnan(boots)]
    if len(b) == 0:
        return {"mean": _f(point), "lo": None, "hi": None}
    a = (1.0 - level) / 2.0
    lo, hi = np.quantile(b, [a, 1.0 - a])
    return {"mean": _f(point), "lo": float(lo), "hi": float(hi)}


def _f(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def _room_counts(rooms, n_resamples, seed):
    """Resample rooms with replacement: counts (B, n_rooms) of how often each room is drawn, and the item index per room."""
    rooms = np.asarray(rooms)
    uniq, inv = np.unique(rooms, return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)), size=n_resamples)
    return uniq, inv, counts


def boot_mean(values, rooms, n_resamples, level, seed):
    """Mean of per-item values (nan = not scored) with a 95 % interval from a bootstrap over rooms."""
    v = np.asarray(values, dtype=float)
    _, inv, counts = _room_counts(rooms, n_resamples, seed)
    ok = ~np.isnan(v)
    room_sum = np.bincount(inv, weights=np.where(ok, v, 0.0), minlength=counts.shape[1])
    room_n = np.bincount(inv, weights=ok.astype(float), minlength=counts.shape[1])
    num, den = counts @ room_sum, counts @ room_n
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    point = v[ok].mean() if ok.any() else np.nan
    return _ci(point, boots, level)


def boot_median(err_sn, rooms, n_resamples, level, seed):
    """Median angular error (per seed over all items, then the mean over seeds) with a room bootstrap. err_sn: (S, n)."""
    err = np.asarray(err_sn, dtype=float)
    uniq, inv, counts = _room_counts(rooms, n_resamples, seed)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    groups = [order[bounds[i]:bounds[i + 1]] for i in range(len(uniq))]
    point = np.median(err, axis=1).mean()
    boots = np.empty(len(counts))
    ids = np.arange(len(uniq))
    for b, c in enumerate(counts):
        idx = np.concatenate([groups[r] for r in np.repeat(ids, c)])
        boots[b] = np.median(err[:, idx], axis=1).mean()
    return _ci(point, boots, level)


def score_azimuth(true, pred, rooms, scoring, measures=("lr", "fb", "acc36", "median_err_deg", "flip_share")):
    """Measures of PLAN section 6 for per-source azimuth predictions.

    true (n,) degrees; pred (S, n) degrees (S probe seeds); rooms (n,) test-room ids. Each measure is the mean over the
    seeds with a 95 % interval from a bootstrap over rooms (config scoring.bootstrap). flip_share = share of scored
    sources whose predicted side is opposite to the true side (read on the exchanged-ears input)."""
    true = np.asarray(true, dtype=float)
    pred = np.atleast_2d(np.asarray(pred, dtype=float))
    bs = scoring["bootstrap"]
    kw = dict(n_resamples=bs["resamples"], level=bs["level"], seed=bs["seed"])
    excl = scoring["left_right_exclude_deg"]
    out = {"n_items": int(len(true)), "n_seeds": int(pred.shape[0])}
    lr_ok = lr_scorable(true, excl)
    out["n_lr_scored"] = int(lr_ok.sum())
    same_side = (side(pred) == side(true)[None, :]).astype(float)               # (S, n)
    if "lr" in measures:
        v = np.where(lr_ok, same_side.mean(axis=0), np.nan)
        out["lr"] = boot_mean(v, rooms, **kw)
        out["lr_per_seed"] = [_f(np.mean(r[lr_ok])) if lr_ok.any() else None for r in same_side]
    if "flip_share" in measures:
        v = np.where(lr_ok, (1.0 - same_side).mean(axis=0), np.nan)
        out["flip_share"] = boot_mean(v, rooms, **kw)
    if "fb" in measures:
        fb_ok = fb_scorable(true, excl)
        same_fb = (is_front(pred) == is_front(true)[None, :]).astype(float)
        out["fb"] = boot_mean(np.where(fb_ok, same_fb.mean(axis=0), np.nan), rooms, **kw)
    if "acc36" in measures:
        hit = (bin_index(pred) == bin_index(true)[None, :]).astype(float)
        out["acc36"] = boot_mean(hit.mean(axis=0), rooms, **kw)
    if "median_err_deg" in measures:
        out["median_err_deg"] = boot_median(ang_err(pred, true[None, :]), rooms, **kw)
    return out


def score_count(true_count, pred_count, rooms, scoring):
    """Count probe: share of scenes with the right number of sources (mean over seeds, room bootstrap)."""
    bs = scoring["bootstrap"]
    hit = (np.atleast_2d(pred_count) == np.asarray(true_count)[None, :]).astype(float).mean(axis=0)
    return {"n_items": int(len(true_count)),
            "acc": boot_mean(hit, rooms, bs["resamples"], bs["level"], bs["seed"])}


# ------------------------------------------------------------------------------------------------ probes
class Standardizer:
    """Features scaled by the training set's mean and standard deviation (config probes.standardize; ours)."""

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean = X.mean(axis=0)
        sd = X.std(axis=0)
        self.std = np.where(sd < 1e-8, 1.0, sd)       # a constant feature stays at zero
        return self

    def __call__(self, X):
        return ((np.asarray(X, dtype=np.float64) - self.mean) / self.std).astype(np.float32)


def get_device(name: str | None = None):
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


def _train_linear(Xt, out_dim, batch_loss, opt_cfg, batch_size, seed, device, history=None):
    """Adam, cosine decay over all steps, the epochs of the config; returns the trained nn.Linear.
    history: an optional list; when given, the mean of each epoch's batch losses is appended to it (B1 recheck, PLAN
    amendment 2026-12-05). It only reads the loss (detached): no RNG use, no change to a step, so the trained weights are the
    same with and without it (test_readout.py). In the "updates" mode a last, cut-off pass is recorded as its own entry.
    choice: the cosine schedule steps once per batch (SARL says only 'cosine decay').
    opt_cfg may carry "updates" (a fixed number of optimiser steps, ours, for the large per-frame sets): the run then does
    exactly that many steps, cycling through reshuffled epochs, with the cosine decay over that count. Absent: the epochs."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    lin = nn.Linear(Xt.shape[1], out_dim).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=opt_cfg["lr"])
    n = Xt.shape[0]
    updates = opt_cfg.get("updates")
    steps = int(updates) if updates else opt_cfg["epochs"] * math.ceil(n / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    done = 0
    while done < steps:
        perm = torch.randperm(n, generator=gen)
        acc, nb = None, 0
        for s in range(0, n, batch_size):
            if done >= steps:
                break
            idx = perm[s:s + batch_size].to(device)
            loss = batch_loss(lin(Xt[idx]), idx)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            done += 1
            if history is not None:
                acc = loss.detach() if acc is None else acc + loss.detach()
                nb += 1
        if history is not None and nb:
            history.append(float(acc) / nb)
    return lin


def _logits_all(lin, Xt, chunk=65536):
    with torch.no_grad():
        return torch.cat([lin(Xt[i:i + chunk]) for i in range(0, Xt.shape[0], chunk)])


class _Probe:
    def __init__(self, probes_cfg, seed, device=None):
        self.cfg = probes_cfg
        self.seed = seed
        self.device = get_device(device) if not isinstance(device, torch.device) else device
        self.std = Standardizer()
        self.loss_history = []             # mean batch loss of every training epoch (run_readout.py saves it: loss_history.jsonl)

    def _prep(self, X, fit=False):
        if fit:
            self.loss_history.clear()          # a second fit on the same object starts a new history
            self.std.fit(X)
        return torch.from_numpy(self.std(X)).to(self.device)

    def _logits(self, X):
        return _logits_all(self.lin, self._prep(X))


class AzimuthProbe(_Probe):
    """Linear layer, 36 azimuth classes, Gaussian soft labels, cross-entropy (SARL). Predicted azimuth = centre of the argmax bin."""

    def fit(self, X, az):
        az = np.asarray(az, dtype=float)
        Xt = self._prep(X, fit=True)
        soft = torch.from_numpy(soft_labels(az, self.cfg["soft_label"]["sigma_deg"]).astype(np.float32)).to(self.device)

        def loss_fn(logits, idx):
            return -(soft[idx] * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()

        self.lin = _train_linear(Xt, N_BINS, loss_fn, self.cfg["optimizer"], self.cfg["batch_size"], self.seed, self.device,
                                 history=self.loss_history)
        logits = _logits_all(self.lin, Xt)
        self.final_loss = float(-(soft * torch.log_softmax(logits, dim=1)).sum(dim=1).mean())
        self.train_acc = float((logits.argmax(1).cpu().numpy() == bin_index(az)).mean())
        return self

    def predict(self, X):
        return bin_centre(self._logits(X).argmax(1).cpu().numpy())


class TwoSlotProbe(_Probe):
    """Two 36-way heads (E-S8). Loss and scoring use the slot order of lower total angular error between the two heads'
    argmax centres and the two true azimuths. choice: ties in that angular error (as at the start of training, when
    both heads may name the same bin) are broken by the lower summed cross-entropy."""

    def fit(self, X, az2):
        az2 = np.asarray(az2, dtype=float)
        Xt = self._prep(X, fit=True)
        n = len(az2)
        soft = torch.from_numpy(np.stack([soft_labels(az2[:, 0], self.cfg["soft_label"]["sigma_deg"]),
                                          soft_labels(az2[:, 1], self.cfg["soft_label"]["sigma_deg"])], axis=1).astype(np.float32)).to(self.device)
        cen = torch.from_numpy(CENTRES.astype(np.float32)).to(self.device)
        true = torch.from_numpy(az2.astype(np.float32)).to(self.device)

        def terr(a, b):
            d = (a - b + 180.0) % 360.0 - 180.0
            return d.abs()

        def chosen_ce(logits, idx):
            lp = torch.log_softmax(logits.view(-1, 2, N_BINS), dim=2)
            t = soft[idx]
            ce0 = -(t[:, 0] * lp[:, 0]).sum(1) - (t[:, 1] * lp[:, 1]).sum(1)
            ce1 = -(t[:, 1] * lp[:, 0]).sum(1) - (t[:, 0] * lp[:, 1]).sum(1)
            pc = cen[lp.argmax(2)]                                          # (b, 2) predicted centres
            tr = true[idx]
            e0 = terr(pc[:, 0], tr[:, 0]) + terr(pc[:, 1], tr[:, 1])
            e1 = terr(pc[:, 1], tr[:, 0]) + terr(pc[:, 0], tr[:, 1])
            use1 = torch.where(e1 == e0, ce1 < ce0, e1 < e0)
            return torch.where(use1, ce1, ce0)

        self.lin = _train_linear(Xt, 2 * N_BINS, lambda lg, idx: chosen_ce(lg, idx).mean(), self.cfg["optimizer"],
                                 self.cfg["batch_size"], self.seed, self.device, history=self.loss_history)
        logits = _logits_all(self.lin, Xt)
        ce = chosen_ce(logits, torch.arange(n, device=self.device))
        self.final_loss = float(ce.mean())
        pred = self._slots(logits)
        self.train_acc = float((bin_index(match_slots(pred, az2)) == bin_index(az2)).mean())
        return self

    @staticmethod
    def _slots(logits):
        return bin_centre(logits.view(-1, 2, N_BINS).argmax(2).cpu().numpy())

    def predict(self, X):
        """(n, 2) predicted azimuths, slot order as the heads; align with match_slots against the truth."""
        return self._slots(self._logits(X))


class CountProbe(_Probe):
    """Linear layer for one or two sources (E-S9), cross-entropy on hard labels, same optimiser."""

    def __init__(self, probes_cfg, seed, device=None):
        super().__init__(probes_cfg, seed, device)
        self.classes = np.array(probes_cfg["count"]["classes"])

    def fit(self, X, counts):
        y = np.searchsorted(self.classes, np.asarray(counts))
        Xt = self._prep(X, fit=True)
        yt = torch.from_numpy(y).long().to(self.device)
        self.lin = _train_linear(Xt, len(self.classes), lambda lg, idx: nn.functional.cross_entropy(lg, yt[idx]),
                                 self.cfg["optimizer"], self.cfg["batch_size"], self.seed, self.device, history=self.loss_history)
        logits = _logits_all(self.lin, Xt)
        self.final_loss = float(nn.functional.cross_entropy(logits, yt))
        self.train_acc = float((logits.argmax(1) == yt).float().mean())
        return self

    def predict(self, X):
        return self.classes[self._logits(X).argmax(1).cpu().numpy()]


# ------------------------------------------------------------------------------------------------ labels
def build_known_answer(csv_path):
    """The bring-up's 48 known-answer clips (columns clip_id, scene, azimuth_deg, true_side, ...): uid 'KA-<clip_id>', room = its scene."""
    out = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.append({"uid": "KA-" + r["clip_id"], "room": r["scene"], "azimuth_deg": float(r["azimuth_deg"]),
                        "true_side": r["true_side"]})
    return out


def build_r4(gt_dir, kinds=("a_gap-control", "b_cross-control", "b_cross-hard")):
    """R4 labels from the scored run's committed ground truth (gen/ground_truth/<scene_uid>.json): sources[].class and
    sources[].steps[k].azimuth_deg at k * step_s. Returns {scene_uid: {group, room, step_s, meeting_s, sources: [{source_id, class, az (steps)}]}}."""
    out = {}
    for p in sorted(Path(gt_dir).glob("*.json")):
        g = json.loads(p.read_text(encoding="utf-8"))
        group = f"{g['scenario']}-{g['variant']}"
        if group not in kinds:
            continue
        out[g["scene_uid"]] = {
            "group": group, "room": g["scene_id"], "step_s": g["step_s"],
            "meeting_s": (g.get("design") or {}).get("meeting_s"),
            "sources": [{"source_id": s["source_id"], "class": s["class"],
                         "az": np.array([st["azimuth_deg"] for st in s["steps"]], dtype=float)} for s in g["sources"]]}
    return out


_RATE_KEYS = ("frame_rate_hz", "frames_per_s", "frames_per_second", "rate_hz", "fps", "frame_rate")


def read_frame_rate(meta_path):
    """Frame rate (frames per second) from frames_meta.json. choice: CODE.md only says the file holds 'the frame rate', so
    any of a few key names is accepted; frames_per_window with window_s (E2: 64 per 10.0 s) also works."""
    m = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    for k in _RATE_KEYS:
        if k in m:
            return float(m[k])
    if "frames_per_window" in m and "window_s" in m:
        return float(m["frames_per_window"]) / float(m["window_s"])
    raise KeyError(f"no frame rate in {meta_path}: keys {sorted(m)}")


def frame_truth(src_az, n_frames, rate_hz, step_s=0.1):
    """Truth azimuth per frame: frame i is taken at its centre time (i + 0.5) / rate (choice), then the nearest 0.1 s step."""
    t = (np.arange(n_frames) + 0.5) / rate_hz
    return t, src_az[nearest_step(t, len(src_az), step_s)]


# ------------------------------------------------------------------------------------------------ reading rules (PLAN section 6)
def _get(m, *path):
    for p in path:
        if m is None:
            return None
        m = m.get(p) if isinstance(m, dict) else None
    return m


def r1_reading(two_ear, swapped, one_channel, bars):
    """R1 passes if two-ear left/right has its lower bound >= 0.90, the exchanged ears flip >= 0.90 of the scored sources
    (choice: point estimate) and one-channel left/right is <= 0.60 (choice: point estimate). Arguments are score dicts
    (as score_azimuth) or None when not available."""
    a = _get(two_ear, "lr", "lo")
    b = _get(swapped, "flip_share", "mean")
    c = _get(one_channel, "lr", "mean")
    parts = {"two_ear_lr_lower": a, "swapped_flip": b, "one_channel_lr": c}
    if a is None or b is None or c is None:
        return {"passed": None, "parts": parts, "note": "a measure is missing"}
    ok = {"two_ear_lr_lower": a >= bars["two_ear_lr_lower_min"], "swapped_flip": b >= bars["swapped_flip_min"],
          "one_channel_lr": c <= bars["one_channel_lr_max"]}
    return {"passed": all(ok.values()), "parts": parts, "ok": ok}


def r23_reading(two_ear, one_channel, bars):
    """R2 and R3 pass if the class-conditioned per-source left/right has its lower bound >= 0.85 and its point estimate is
    at least 0.20 above the one-channel figure (point estimates, choice)."""
    a = _get(two_ear, "lr", "lo")
    p = _get(two_ear, "lr", "mean")
    c = _get(one_channel, "lr", "mean")
    parts = {"two_ear_lr_lower": a, "two_ear_lr": p, "one_channel_lr": c, "over_one_channel": None if p is None or c is None else p - c}
    if a is None or p is None or c is None:
        return {"passed": None, "parts": parts, "note": "a measure is missing"}
    ok = {"two_ear_lr_lower": a >= bars["two_ear_lr_lower_min"], "over_one_channel": (p - c) >= bars["over_one_channel_min"] - 1e-12}
    return {"passed": all(ok.values()), "parts": parts, "ok": ok}


def read_tap(meas, gate_passed, bars, is_reference=False):
    """PLAN section 6 for one encoder and tap, mechanically.

    meas: {(level, set, input): score dict} for the probes of the read (R1: one_source; R2, R3: per_class), 10 s.
    Returns {"R1":..., "R2": {"B":..,"A":..}, "R3": {...}, "labels": [...]}. Labels:
      stop_R1_or_gate_fails    R1 or the known-answer gate was measured and fails: R2 to R4 reported, not read
      gate_not_run             the known-answer gate was not measured (features or uids missing): nothing is read, and this
                               is not a failed gate
      R1_not_run               R1 was not measured (a measure missing) and the gate did not fail: nothing is read
      R1_passes_R2_fails       one scene-level direction, not one per source
      R1_R2_pass               carries one direction per source (the cross-tap labels below are built from it)
      B_passes_A_fails         per-class read-out does not carry over to new clips (R2 or R3)
      reference_fails_R2       hand-crafted reference only: the cue or the per-class probe, not read as an encoder fault"""
    r1 = r1_reading(meas.get(("R1", "test_a", "two_ear")), meas.get(("R1", "test_a", "swapped")),
                    meas.get(("R1", "test_a", "one_channel")), bars["R1"])
    out = {"gate_passed": gate_passed, "R1": r1, "labels": []}
    # (the one-channel floor of R2 and R3 is taken on the set that is read: B for B, A for A, as PLAN section 6 says)
    if gate_passed is False or r1["passed"] is False:
        out["labels"].append("stop_R1_or_gate_fails")
    elif gate_passed is None:
        out["labels"].append("gate_not_run")
    elif r1["passed"] is None:
        out["labels"].append("R1_not_run")
    if out["labels"]:
        out["R2R3_read"] = False
        return out
    out["R2R3_read"] = True
    for lvl in ("R2", "R3"):
        out[lvl] = {s: r23_reading(meas.get((lvl, f"test_{s.lower()}", "two_ear")), meas.get((lvl, f"test_{s.lower()}", "one_channel")),
                                   bars["R2_R3"]) for s in ("B", "A")}
    b2, a2 = out["R2"]["B"]["passed"], out["R2"]["A"]["passed"]
    if b2 is False:
        out["labels"].append("reference_fails_R2" if is_reference else "R1_passes_R2_fails")
    if b2 is True:
        out["labels"].append("R1_R2_pass")
    for lvl in ("R2", "R3"):
        if out[lvl]["B"]["passed"] is True and out[lvl]["A"]["passed"] is False:
            out["labels"].append("B_passes_A_fails")
            break
    return out


def read_encoder(tap_readings):
    """Cross-tap labels (E1: T1 and T2 against T3). R1_R2_pass is the per-tap label of read_tap."""
    ok = {t: "R1_R2_pass" in r["labels"] for t, r in tap_readings.items()}
    labels = []
    if all(t in ok for t in ("t1", "t2", "t3")):
        if (ok["t1"] or ok["t2"]) and not ok["t3"]:
            labels.append("T1_or_T2_pass_T3_fails")
        if ok["t3"]:
            labels.append("T3_passes")
    return labels
