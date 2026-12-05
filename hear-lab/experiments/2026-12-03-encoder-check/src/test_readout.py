"""Tests of the read-out with made-up features (nothing real is read except two label files of earlier runs).

  pytest test_readout.py -q                      # the tests
  python test_readout.py --dry-run DIR [--fast]  # builds made-up feature files for three cases, runs run_readout.py on each,
                                                 # prints the summaries and the union of the outcome labels
  python test_readout.py --convergence           # does the config's 20 epochs at the config's batch size train the one-source
                                                 # probe to convergence on made-up data the size of ours? (prints numbers)

Made-up features: a latent vector (a direction signal of chosen strength per source, per class block and per input, plus a
count signal and nuisance dimensions) is mapped to D dimensions by a fixed random matrix, plus noise. A strength of 0 plants
no direction at all. The plan of a tap says how strong the signal is at R1, R2, R3, in the known-answer clips, in the
one-channel input and (R2, R3) in the test clips (set A) against the training clips. All ours; no real feature is used.
"""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
import yaml

import _paths
import common
import readout as ro
import run_readout as rr

CLASSES = ["speech", "vacuum_cleaner", "washing_machine", "clock_alarm", "dog"]
LATENT = 32          # [0:2] one-source direction, [2:12] one (cos, sin) block per class, [12] count, [13:] nuisance


# ------------------------------------------------------------------------------------------------ made-up world
def test_cfg(fast=True, resamples=200):
    """The real config; fast=True raises the probe learning rate and trains the pooled probes 20 epochs instead of the
    config's 300 (the made-up sets train at lr 1e-2 in 20 epochs; the tests check logic, not convergence, see --convergence)."""
    cfg = common.load_config()
    cfg = copy.deepcopy(cfg)
    cfg["scoring"]["bootstrap"]["resamples"] = resamples
    if fast:
        cfg["probes"]["optimizer"]["lr"] = 1e-2
        cfg["probes"]["optimizer"]["epochs"] = 20
    return cfg


def make_scenes(rng, n_train, n_test, n_test30, n_train_rooms=12, n_test_rooms=10):
    scenes = []

    def add(level, length, st, i, room, split_clip):
        pool = [0, 1, 2] if split_clip == "train" else [3, 4]
        if level == "R1":
            cls = [CLASSES[rng.integers(5)]]
            az = [rng.uniform(-180, 180)]
        else:
            cls = list(rng.choice(CLASSES, size=2, replace=False))
            if level == "R2":
                l, r = rng.uniform(30, 150), rng.uniform(-150, -30)
                az = [l, r] if rng.random() < 0.5 else [r, l]
            else:
                a = rng.uniform(-180, 180)
                b = float(ro.wrap180(a + rng.choice([-1, 1]) * rng.uniform(30, 60)))
                az = [a, b]
        scenes.append({"uid": common.scene_uid(level, length, st, i), "level": level, "length_s": float(length), "set": st, "index": i,
                       "room": room, "room_split": "train" if st == "train" else "test", "clip_split": split_clip,
                       "sources": [{"source_id": f"s{k}", "class": c, "clip_id": f"{c}_{int(rng.choice(pool))}", "azimuth_deg": float(a_),
                                    "distance_m": 2.0, "elevation_deg": 0.0, "start_offset_samples": 0} for k, (c, a_) in enumerate(zip(cls, az))]})

    for level in common.LEVELS:
        for i in range(n_train):
            add(level, 10, "train", i, f"tr{i % n_train_rooms:02d}", "train")
        for st, split in (("test_a", "test"), ("test_b", "train")):
            for i in range(n_test):
                add(level, 10, st, i, f"te{i % n_test_rooms:02d}", split)
        sp = {"R1": "test_a", "R2": "test_b", "R3": "test_b"}[level]
        for i in range(n_test30):
            add(level, 30, "test_30", i, f"te{i % n_test_rooms:02d}", "test" if sp == "test_a" else "train")
    return scenes


def latent_of(sources, level, spec, inp, clip_split, rng, az_override=None):
    """One latent vector. inp: two_ear, swapped (the sin part, the left-right cue, negated) or one_channel (strength spec['oc'])."""
    s = {"R1": spec.get("r1", 0.0), "R2": spec.get("r2", 0.0), "R3": spec.get("r3", 0.0), "KA": spec.get("ka", 0.0)}[level]
    if level in ("R2", "R3") and clip_split == "test":
        s *= spec.get("clip_scale_r23", 1.0)
    if inp == "one_channel":
        s = spec.get("oc", 0.0)
    sg = -1.0 if inp == "swapped" else 1.0
    z = np.zeros(LATENT)
    if level in ("R1", "KA"):
        a = np.deg2rad(sources[0]["azimuth_deg"] if az_override is None else az_override[0])
        z[0], z[1] = s * np.cos(a), sg * s * np.sin(a)
    else:
        for k, src in enumerate(sources):
            a = np.deg2rad(src["azimuth_deg"] if az_override is None else az_override[k])
            c = CLASSES.index(src["class"])
            z[2 + 2 * c], z[3 + 2 * c] = s * np.cos(a), sg * s * np.sin(a)
    z[12] = (len(sources) - 1.5) * spec.get("count", 4.0)
    z[13:] = rng.normal(size=LATENT - 13)
    return z


class World:
    """Writes made-up files in the formats of CODE.md for one plan {(enc, tap): spec}."""

    def __init__(self, root, plan, D=48, n_train=150, n_test=120, n_test30=30, frames_t=20, n_r4=6, seed=0):
        self.root, self.plan, self.D = Path(root), plan, D
        self.rng = np.random.default_rng(seed)
        self.scenes = make_scenes(self.rng, n_train, n_test, n_test30)
        self.frames_t, self.n_r4 = frames_t, n_r4

    def rng_for(self, *key):
        return np.random.default_rng(zlib.crc32("|".join(map(str, key)).encode()))

    def x_of(self, enc, tap, Z, rng):
        W = self.rng_for("W", enc, tap).normal(size=(LATENT, self.D)) / np.sqrt(LATENT)
        return (Z @ W + 0.3 * rng.normal(size=(Z.shape[0], self.D))).astype(np.float32)

    def write(self):
        root = self.root
        root.mkdir(parents=True, exist_ok=True)
        (root / "scenes.jsonl").write_text("\n".join(json.dumps(s) for s in self.scenes) + "\n", encoding="utf-8")
        # known-answer clips: 8 scenes x 6 azimuths
        ka = []
        for k in range(8):
            for az in (30, -30, 60, -60, 90, -90):
                ka.append({"clip_id": f"r{k:02d}_p0_az{az:+d}", "scene": f"kar{k}", "azimuth_deg": float(az)})
        (root / "ka.csv").write_text("clip_id,scene,position_index,azimuth_deg,true_side\r\n" +
                                     "".join(f"{c['clip_id']},{c['scene']},0,{c['azimuth_deg']},{'left' if c['azimuth_deg'] > 0 else 'right'}\r\n" for c in ka), encoding="utf-8")
        # R4 ground truth, in the scored run's format (subset of fields)
        gt = root / "gt"
        gt.mkdir(exist_ok=True)
        self.r4 = {}
        t = np.arange(100) * 0.1
        for group, scen, var, n in (("a_gap-control", "a_gap", "control", 1), ("b_cross-control", "b_cross", "control", 2), ("b_cross-hard", "b_cross", "hard", 2)):
            for i in range(self.n_r4):
                uid = f"{scen}-{i:02d}-{var}"
                cls = list(self.rng.choice(CLASSES, size=n, replace=False))
                tracks = [45 - 9 * t, -45 + 9 * t][:n]
                g = {"schema_version": 1, "scene_uid": uid, "scenario": scen, "variant": var, "scene_id": f"r4room{i}", "length_s": 10, "step_s": 0.1,
                     "design": {"meeting_s": 5} if scen == "b_cross" else {"start_side": "right"},
                     "sources": [{"source_id": f"s{k}", "class": cls[k], "steps": [{"k": j, "t_s": round(j * 0.1, 1), "azimuth_deg": float(tracks[k][j])} for j in range(100)]} for k in range(n)]}
                (gt / f"{uid}.json").write_text(json.dumps(g), encoding="utf-8")
                self.r4[uid] = g
        for (enc, tap), spec in self.plan.items():
            self.write_tap(enc, tap, spec, ka)
        return self

    def write_tap(self, enc, tap, spec, ka):
        base = self.root / "features" / enc / tap
        for inp in ("two_ear", "swapped", "one_channel"):
            uids, Zs = [], []
            for s in self.scenes:
                uids.append(s["uid"])
                Zs.append(latent_of(s["sources"], s["level"], spec, inp, s["clip_split"], self.rng_for("z", enc, tap, inp, s["uid"])))
            if inp == "two_ear":
                for c in ka:
                    uids.append("KA-" + c["clip_id"])
                    Zs.append(latent_of([{"azimuth_deg": c["azimuth_deg"]}], "KA", spec, inp, "train", self.rng_for("z", enc, tap, c["clip_id"])))
            X = self.x_of(enc, tap, np.array(Zs), self.rng_for("n", enc, tap, inp))
            self.save(base / inp / "0", uids, X)
        # level readout: R1 set A and R2 set B at -10 and +10 dB (two-ear only; same signal)
        sel = [s for s in self.scenes if (s["level"], s["set"], s["length_s"]) in (("R1", "test_a", 10.0), ("R2", "test_b", 10.0))]
        for off in ("m10", "p10"):
            Z = np.array([latent_of(s["sources"], s["level"], spec, "two_ear", s["clip_split"], self.rng_for("zo", off, s["uid"])) for s in sel])
            self.save(base / "two_ear" / off, [s["uid"] for s in sel], self.x_of(enc, tap, Z, self.rng_for("no", off)))
        # per-frame features: still training scenes (constant direction) and R4 (moving)
        fdir = base / "two_ear" / "0" / "frames"
        fdir.mkdir(parents=True, exist_ok=True)
        (base / "two_ear" / "0" / "frames_meta.json").write_text(json.dumps({"frame_rate_hz": 2.0}), encoding="utf-8")
        for s in self.scenes:
            if s["set"] != "train":
                continue
            Z = np.array([latent_of(s["sources"], s["level"], spec, "two_ear", s["clip_split"], self.rng_for("zf", s["uid"], k)) for k in range(self.frames_t)])
            np.save(fdir / f"{s['uid']}.npy", self.x_of(enc, tap, Z, self.rng_for("nf", enc, tap, s["uid"])))
        for uid, g in self.r4.items():
            Zs = []
            for f in range(self.frames_t):
                k = int(ro.nearest_step((f + 0.5) / 2.0, 100))
                srcs = [{"azimuth_deg": sc["steps"][k]["azimuth_deg"], "class": sc["class"]} for sc in g["sources"]]
                Zs.append(latent_of(srcs, "R1" if len(srcs) == 1 else "R2", spec, "two_ear", "train", self.rng_for("zr", uid, f)))
            np.save(fdir / f"{uid}.npy", self.x_of(enc, tap, np.array(Zs), self.rng_for("nr", enc, tap, uid)))

    @staticmethod
    def save(d, uids, X):
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "pooled.npz", uids=np.array(uids), X=X)


STRONG = {"r1": 5.0, "r2": 5.0, "r3": 5.0, "ka": 5.0, "oc": 0.0}
PLANS = {
    # every outcome of PLAN section 6 except the two that need all three E1 taps passing and the gate failing
    "main": {("e1", "t1"): dict(STRONG), ("e1", "t2"): dict(STRONG),
             ("e1", "t3"): dict(STRONG, r2=0.0, r3=0.0),                              # R1 passes, R2 fails
             ("e2", "patches"): dict(STRONG, clip_scale_r23=0.0),                     # R2 and R3 pass on set B, fail on set A
             ("e2", "dirtoken"): dict(STRONG, r1=0.0, ka=0.0),                        # R1 fails
             ("ref", "ild_ipd"): dict(STRONG),
             ("ref", "ild"): dict(STRONG, r2=0.0, r3=0.0)},                           # the reference fails on R2
    "allpass": {("e1", "t1"): dict(STRONG), ("e1", "t2"): dict(STRONG), ("e1", "t3"): dict(STRONG)},   # T3 passes
    "gate": {("e1", "t1"): dict(STRONG, ka=0.0)},                                     # R1 passes, the known-answer gate fails
}
EXPECTED = {
    "main": {"e1/t1": ["R1_R2_pass"], "e1/t2": ["R1_R2_pass"], "e1/t3": ["R1_passes_R2_fails"], "e2/patches": ["R1_R2_pass", "B_passes_A_fails"],
             "e2/dirtoken": ["stop_R1_or_gate_fails"], "ref/ild_ipd": ["R1_R2_pass"], "ref/ild": ["reference_fails_R2"]},
    "allpass": {"e1/t1": ["R1_R2_pass"], "e1/t2": ["R1_R2_pass"], "e1/t3": ["R1_R2_pass"]},
    "gate": {"e1/t1": ["stop_R1_or_gate_fails"]},
}
EXPECTED_ENC = {("main", "e1"): ["T1_or_T2_pass_T3_fails"], ("allpass", "e1"): ["T3_passes"]}
ALL_LABELS = {"stop_R1_or_gate_fails", "R1_passes_R2_fails", "R1_R2_pass", "B_passes_A_fails", "reference_fails_R2",
              "T1_or_T2_pass_T3_fails", "T3_passes"}


def run_case(root, name, cfg, **kw):
    w = World(root, PLANS[name], **kw).write()
    cpath = Path(root) / "config.yaml"
    cpath.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return w, cpath


# ------------------------------------------------------------------------------------------------ unit tests
def test_bins_and_centres():
    assert list(ro.bin_index([-180, -170, -169.9, 0, 179.9, 180, -0.1])) == [0, 1, 1, 18, 35, 0, 17]
    assert ro.bin_centre(0) == -175 and ro.bin_centre(35) == 175 and ro.bin_centre(18) == 5
    assert len(ro.CENTRES) == 36
    # bin j covers [-180 + 10 j, -170 + 10 j): its centre falls back in bin j
    assert list(ro.bin_index(ro.CENTRES)) == list(range(36))


def test_soft_labels_wrap_around():
    w = ro.soft_labels([180.0, 179.0, -179.0, 0.0], 10.0)
    assert np.allclose(w.sum(axis=1), 1.0)
    assert np.isclose(w[0, 35], w[0, 0])                       # 180 is equally far from 175 and -175
    assert w[0, 35] > w[0, 34] and w[0, 0] > w[0, 1] and w[0, 18] < 1e-6
    assert w[1, 35] > w[1, 0] > w[1, 1]                        # 179 is nearer 175 than -175, and -175 is near, not far, across the wrap
    assert w[2, 0] > w[2, 35] > w[2, 34]
    assert np.argmax(w[3]) in (17, 18)


def test_angular_error_wraps():
    assert np.isclose(ro.ang_err(179, -179), 2) and np.isclose(ro.ang_err(-170, 170), 20)
    assert ro.ang_err(0, 180) == 180 and ro.ang_err(90, -90) == 180 and ro.ang_err(30, 30) == 0
    assert np.isclose(ro.ang_err(180, -180), 0)


def test_left_right_exclusion():
    az = np.array([0, 5, 9.9, 10, 30, 90, 170, 170.1, 175, 180, -5, -179, -30])
    ok = ro.lr_scorable(az, 10.0)
    assert list(ok) == [False, False, False, True, True, True, True, False, False, False, False, False, True]
    assert list(ro.side([30, -30, 179, -179])) == [1, -1, 1, -1]


def _scoring(resamples=300):
    return {"left_right_exclude_deg": 10.0, "bootstrap": {"resamples": resamples, "level": 0.95, "seed": 1}}


def test_flip_share_and_excluded_sources():
    true = np.array([30, -30, 60, 5, 175.0])          # the last two are not scored for left/right
    pred = np.array([[-35, 35, 65, -5, -175.0]])      # sides: opposite, opposite, same
    m = ro.score_azimuth(true, pred, ["a", "b", "c", "d", "e"], _scoring())
    assert m["n_lr_scored"] == 3
    assert np.isclose(m["flip_share"]["mean"], 2 / 3) and np.isclose(m["lr"]["mean"], 1 / 3)
    assert np.isclose(m["acc36"]["mean"], 1 / 5 * 1)  # only 60 -> 65 stays in its bin (65 is in [60, 70)); the others differ
    assert np.isclose(m["median_err_deg"]["mean"], np.median(ro.ang_err(pred[0], true)))


def test_mean_over_seeds_and_seed_arrays():
    true = np.array([30.0, -30.0, 60.0, -60.0])
    good, bad = np.array([35, -35, 65, -65.0]), np.array([-35, 35, -65, 65.0])
    m = ro.score_azimuth(true, np.stack([good, good, bad]), list("abcd"), _scoring())
    assert np.isclose(m["lr"]["mean"], 2 / 3) and m["n_seeds"] == 3
    assert np.allclose(m["lr_per_seed"], [1, 1, 0])


def test_room_bootstrap_resamples_rooms_not_items():
    # four rooms with 100 items each; two rooms all right, two all wrong: items within a room agree completely
    v = np.repeat([1.0, 1.0, 0.0, 0.0], 100)
    rooms = np.repeat(list("abcd"), 100)
    a = ro.boot_mean(v, rooms, 4000, 0.95, 7)
    assert a["mean"] == 0.5 and a["hi"] - a["lo"] >= 0.5           # an item bootstrap would give a width near 0.1
    b = ro.boot_mean(v, rooms, 4000, 0.95, 7)
    assert a == b                                                    # same seed, same interval
    c = ro.boot_mean(np.ones(50), np.repeat(list("abcde"), 10), 500, 0.95, 7)
    assert c["lo"] == c["hi"] == 1.0
    # not-scored items (nan) are left out of the room means
    d = ro.boot_mean(np.array([1.0, np.nan, 1.0, np.nan]), np.array(list("aabb")), 200, 0.95, 3)
    assert d["mean"] == 1.0 and d["lo"] == 1.0
    m = ro.boot_median(np.array([np.repeat([1.0, 2.0, 3.0, 40.0], 10)]), np.repeat(list("abcd"), 10), 500, 0.95, 3)
    assert m["mean"] == 2.5 and m["lo"] <= m["mean"] <= m["hi"]


def test_permutation_matching():
    true = np.array([[-95.0, 5.0], [40.0, -40.0], [170.0, -170.0]])
    pred = np.array([[10.0, -100.0], [35.0, -45.0], [-175.0, 175.0]])
    out = ro.match_slots(pred, true)
    assert np.allclose(out, [[-100, 10], [35, -45], [175, -175]])
    tie = np.array([[0.0, 0.0]])
    assert np.allclose(ro.match_slots(tie, np.array([[90.0, -90.0]])), tie)       # equal error keeps the order


def test_nearest_step_and_frame_truth():
    assert list(ro.nearest_step([0.0, 0.04, 0.06, 0.26, 9.9, 50.0, -1.0], 100, 0.1)) == [0, 0, 1, 3, 99, 99, 0]
    az = np.arange(100.0)                                  # truth equals its step index
    t, tr = ro.frame_truth(az, 4, 2.0)                      # frame centres 0.25, 0.75, 1.25, 1.75 s
    assert np.allclose(t, [0.25, 0.75, 1.25, 1.75]) and list(tr) == [2, 8, 12, 18]


def test_read_frame_rate(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"frames_per_s": 25}))
    assert ro.read_frame_rate(p) == 25
    p.write_text(json.dumps({"frames_per_window": 64, "window_s": 10.0}))
    assert ro.read_frame_rate(p) == 6.4
    p.write_text(json.dumps({"hop": 160}))
    with pytest.raises(KeyError):
        ro.read_frame_rate(p)


def test_label_builders_on_the_real_files():
    cfg = common.load_config()
    ka = ro.build_known_answer(_paths.EXP / cfg["known_answer"]["clips_csv"])
    assert len(ka) == 48 and ka[0]["uid"] == "KA-0168_840093_p0_az+30" and ka[0]["azimuth_deg"] == 30.0 and ka[0]["room"] == "0168_840093"
    assert {abs(k["azimuth_deg"]) for k in ka} == {30.0, 60.0, 90.0} and all((k["azimuth_deg"] > 0) == (k["true_side"] == "left") for k in ka)
    r4 = ro.build_r4(_paths.EXP / cfg["r4"]["source_run"] / "gen" / "ground_truth", cfg["r4"]["scenes"])
    groups = {}
    for v in r4.values():
        groups.setdefault(v["group"], []).append(v)
    assert {g: len(v) for g, v in groups.items()} == {"a_gap-control": 60, "b_cross-control": 60, "b_cross-hard": 60}
    a = groups["a_gap-control"][0]
    assert len(a["sources"]) == 1 and len(a["sources"][0]["az"]) == 100 and a["sources"][0]["class"] in CLASSES and a["step_s"] == 0.1
    b = groups["b_cross-hard"][0]
    assert len(b["sources"]) == 2 and b["meeting_s"] == 5


def test_reading_rules_at_the_bars():
    bars = common.load_config()["scoring"]["bars"]
    mk = lambda lo=None, mean=None, flip=None: {"lr": {"lo": lo, "mean": mean}, "flip_share": {"mean": flip}}
    assert ro.r1_reading(mk(lo=0.90), mk(flip=0.90), mk(mean=0.60), bars["R1"])["passed"] is True
    assert ro.r1_reading(mk(lo=0.899), mk(flip=0.95), mk(mean=0.5), bars["R1"])["passed"] is False
    assert ro.r1_reading(mk(lo=0.95), mk(flip=0.89), mk(mean=0.5), bars["R1"])["passed"] is False
    assert ro.r1_reading(mk(lo=0.95), mk(flip=0.95), mk(mean=0.61), bars["R1"])["passed"] is False
    assert ro.r1_reading(None, mk(flip=0.95), mk(mean=0.5), bars["R1"])["passed"] is None
    assert ro.r23_reading(mk(lo=0.85, mean=0.90), mk(mean=0.70), bars["R2_R3"])["passed"] is True
    assert ro.r23_reading(mk(lo=0.849, mean=0.90), mk(mean=0.5), bars["R2_R3"])["passed"] is False
    assert ro.r23_reading(mk(lo=0.9, mean=0.95), mk(mean=0.76), bars["R2_R3"])["passed"] is False      # only 0.19 over one-channel


def _tap_meas(r1=True, r2b=True, r2a=True, r3b=True, r3a=True):
    ok = lambda p: {"lr": {"lo": 0.95 if p else 0.5, "mean": 0.97 if p else 0.55}, "flip_share": {"mean": 0.97 if p else 0.5}}
    oc = {"lr": {"lo": 0.4, "mean": 0.5}, "flip_share": {"mean": 0.5}}
    m = {("R1", "test_a", "two_ear"): ok(r1), ("R1", "test_a", "swapped"): ok(r1), ("R1", "test_a", "one_channel"): oc}
    for lvl, b, a in (("R2", r2b, r2a), ("R3", r3b, r3a)):
        m[(lvl, "test_b", "two_ear")], m[(lvl, "test_a", "two_ear")] = ok(b), ok(a)
        m[(lvl, "test_b", "one_channel")] = m[(lvl, "test_a", "one_channel")] = oc
    return m


def test_every_label_from_the_rules_alone():
    bars = common.load_config()["scoring"]["bars"]
    assert ro.read_tap(_tap_meas(), True, bars)["labels"] == ["R1_R2_pass"]
    assert ro.read_tap(_tap_meas(r2b=False, r2a=False), True, bars)["labels"] == ["R1_passes_R2_fails"]
    assert ro.read_tap(_tap_meas(), False, bars)["labels"] == ["stop_R1_or_gate_fails"]
    assert ro.read_tap(_tap_meas(), None, bars)["labels"] == ["gate_not_run"]
    assert ro.read_tap(_tap_meas(r1=False), True, bars)["labels"] == ["stop_R1_or_gate_fails"]
    assert ro.read_tap(_tap_meas(r3a=False), True, bars)["labels"] == ["R1_R2_pass", "B_passes_A_fails"]
    assert ro.read_tap(_tap_meas(r2b=False, r2a=False), True, bars, is_reference=True)["labels"] == ["reference_fails_R2"]
    ok, no = {"labels": ["R1_R2_pass"]}, {"labels": ["R1_passes_R2_fails"]}
    assert ro.read_encoder({"t1": ok, "t2": no, "t3": no}) == ["T1_or_T2_pass_T3_fails"]
    assert ro.read_encoder({"t1": no, "t2": ok, "t3": ok}) == ["T3_passes"]
    assert ro.read_encoder({"t1": no, "t2": no, "t3": no}) == []
    assert ro.read_encoder({"patches": ok, "dirtoken": ok}) == []


# ------------------------------------------------------------------------------------------------ probes on made-up features
@pytest.fixture(scope="module")
def probe_world(tmp_path_factory):
    w = World(tmp_path_factory.mktemp("w"), {("e1", "t1"): dict(STRONG)}, n_train=150, n_test=60, n_test30=10)
    return w.write()


def _xy(w, level, st, inp="two_ear"):
    z = np.load(w.root / "features/e1/t1" / inp / "0" / "pooled.npz")
    idx = {u: i for i, u in enumerate(z["uids"])}
    sc = [s for s in w.scenes if s["level"] == level and s["set"] == st]
    return sc, z["X"][[idx[s["uid"]] for s in sc]]


def test_one_source_probe_reads_planted_direction_and_records_training(probe_world):
    P = test_cfg()["probes"]
    tr, Xtr = _xy(probe_world, "R1", "train")
    te, Xte = _xy(probe_world, "R1", "test_a")
    m = ro.AzimuthProbe(P, 0, "cpu").fit(Xtr, [s["sources"][0]["azimuth_deg"] for s in tr])
    az = np.array([s["sources"][0]["azimuth_deg"] for s in te])
    pr = m.predict(Xte)
    assert set(pr) <= set(ro.CENTRES)
    ok = ro.lr_scorable(az, 10.0)
    assert (ro.side(pr) == ro.side(az))[ok].mean() > 0.9 and np.median(ro.ang_err(pr, az)) < 25
    assert 0 < m.final_loss < np.log(36) and m.train_acc > 0.3
    _, Xo = _xy(probe_world, "R1", "test_a", "one_channel")
    assert abs((ro.side(m.predict(Xo)) == ro.side(az))[ok].mean() - 0.5) < 0.2               # no direction planted: chance
    _, Xs = _xy(probe_world, "R1", "test_a", "swapped")
    assert (ro.side(m.predict(Xs)) != ro.side(az))[ok].mean() > 0.9                          # the exchanged ears flip the side


def test_two_slot_probe_with_matching(probe_world):
    P = test_cfg()["probes"]
    tr, Xtr = _xy(probe_world, "R2", "train")
    te, Xte = _xy(probe_world, "R2", "test_b")
    az2 = lambda sc: np.array([[x["azimuth_deg"] for x in s["sources"]] for s in sc])
    m = ro.TwoSlotProbe(P, 0, "cpu").fit(Xtr, az2(tr))
    pred = ro.match_slots(m.predict(Xte), az2(te))
    assert pred.shape == (len(te), 2) and m.final_loss > 0 and 0 <= m.train_acc <= 1
    assert (ro.ang_err(pred, az2(te)) < 40).mean() > 0.6                                       # well above chance (a quarter of the circle)


def test_count_probe(probe_world):
    P = test_cfg()["probes"]
    trs = [s for lvl in common.LEVELS for s in _xy(probe_world, lvl, "train")[0]]
    X = np.concatenate([_xy(probe_world, lvl, "train")[1] for lvl in common.LEVELS])
    m = ro.CountProbe(P, 0, "cpu").fit(X, [len(s["sources"]) for s in trs])
    te = [s for lvl in common.LEVELS for s in _xy(probe_world, lvl, "test_a")[0]]
    Xt = np.concatenate([_xy(probe_world, lvl, "test_a")[1] for lvl in common.LEVELS])
    pc = m.predict(Xt)
    assert set(pc) <= {1, 2} and (pc == np.array([len(s["sources"]) for s in te])).mean() > 0.9


def test_probe_is_deterministic_per_seed(probe_world):
    P = test_cfg()["probes"]
    tr, Xtr = _xy(probe_world, "R1", "train")
    az = [s["sources"][0]["azimuth_deg"] for s in tr]
    a = ro.AzimuthProbe(P, 3, "cpu").fit(Xtr, az).predict(Xtr)
    b = ro.AzimuthProbe(P, 3, "cpu").fit(Xtr, az).predict(Xtr)
    assert np.array_equal(a, b)


# ------------------------------------------------------------------------------------------------ the whole read-out, every outcome
@pytest.fixture(scope="module")
def case_summaries(tmp_path_factory):
    out = {}
    cfg = test_cfg()
    for name in PLANS:
        root = tmp_path_factory.mktemp(name)
        w, cpath = run_case(root, name, cfg)
        out[name] = (root, rr.run(cfg, root / "scenes.jsonl", root / "features", root / "readout", root / "ka.csv", root / "gt", "cpu", log=lambda *_: None))
    return out


@pytest.mark.parametrize("name", list(PLANS))
def test_each_case_reaches_its_labels(case_summaries, name):
    s = case_summaries[name][1]
    got = {f"{enc}/{tap}": r["labels"] for enc, ee in s["reading"].items() for tap, r in ee["taps"].items()}
    assert got == EXPECTED[name], got
    for (case, enc), lab in EXPECTED_ENC.items():
        if case == name:
            assert s["reading"][enc]["encoder_labels"] == lab


def test_every_outcome_label_is_reached_across_the_cases(case_summaries):
    reached = set()
    for _, s in case_summaries.values():
        reached |= set(s["labels_reached"])
    assert reached == ALL_LABELS


def test_gate_and_stop_rules(case_summaries):
    main = case_summaries["main"][1]
    assert main["gate"]["e1/t1"]["passed"] is True and main["gate"]["e1/t1"]["n"] == 48
    assert main["gate"]["e2/dirtoken"]["passed"] is False
    g = case_summaries["gate"][1]
    assert g["gate"]["e1/t1"]["passed"] is False and g["reading"]["e1"]["taps"]["t1"]["R1"]["passed"] is True
    assert g["reading"]["e1"]["taps"]["t1"]["R2R3_read"] is False       # reported, not read
    assert any(r["level"] == "R2" and r["probe"] == "per_class" for r in g["rows"])


def test_outputs_have_the_documented_content(case_summaries):
    root, s = case_summaries["main"]
    saved = json.loads((root / "readout" / "summary.json").read_text())
    assert set(saved) >= {"meta", "rows", "gate", "reading", "labels_reached", "notes"}
    rows = saved["rows"]
    kinds = {(r["probe"]) for r in rows}
    assert kinds == {"one_source", "per_class", "two_slot", "count", "frame_one_source", "frame_per_class"}
    one = next(r for r in rows if r["encoder"] == "e1" and r["tap"] == "t1" and r["level"] == "R1" and r["set"] == "test_a" and r["input"] == "two_ear" and r["offset"] == "0" and r["probe"] == "one_source")
    assert one["lr"]["lo"] <= one["lr"]["mean"] <= one["lr"]["hi"] and len(one["train_acc"]) == 3 and len(one["final_loss"]) == 3 and one["n_scenes"] == 120
    pc = next(r for r in rows if r["probe"] == "per_class" and r["level"] == "R2")
    assert set(pc["train"]) == set(CLASSES) and all(len(v["train_acc"]) == 3 for v in pc["train"].values())
    ts = next(r for r in rows if r["probe"] == "two_slot")
    assert "lr" not in ts and "acc36" in ts and "median_err_deg" in ts                         # no left/right for the two-slot read-out
    assert any(r["level"] == "R1" and r["length_s"] == 30 for r in rows) and any(r["offset"] == "m10" for r in rows)
    r4 = {r["set"]: r for r in rows if r["level"] == "R4" and r["encoder"] == "e1" and r["tap"] == "t1"}
    assert {"a_gap-control", "b_cross-control", "b_cross-hard", "b_cross-hard:near_meeting", "b_cross-hard:away"} <= set(r4)
    assert r4["a_gap-control"]["lr"]["mean"] > 0.8
    preds = [json.loads(l) for l in (root / "readout" / "predictions.jsonl").read_text().splitlines()]
    p = next(x for x in preds if x["probe"] == "per_class")
    assert p["seeds"] == [0, 1, 2] and len(p["pred_azimuth_deg"]) == 3 and {"uid", "source_id", "class", "input", "true_azimuth_deg"} <= set(p)
    f = next(x for x in preds if x["probe"] == "frame_per_class")
    assert len(f["t_s"]) == len(f["true_azimuth_deg"]) == len(f["pred_azimuth_deg"][0])


def test_swapped_flips_and_one_channel_is_chance_in_the_scores(case_summaries):
    rows = case_summaries["allpass"][1]["rows"]
    get = lambda lvl, st, inp, probe: next(r for r in rows if r["tap"] == "t1" and r["level"] == lvl and r["set"] == st and r["input"] == inp and r["probe"] == probe and r["offset"] == "0" and r["length_s"] == 10)
    assert get("R1", "test_a", "swapped", "one_source")["flip_share"]["mean"] > 0.9
    assert get("R1", "test_a", "one_channel", "one_source")["lr"]["mean"] < 0.6
    assert get("R2", "test_b", "two_ear", "per_class")["lr"]["lo"] >= 0.85
    assert get("R2", "test_b", "one_channel", "per_class")["lr"]["mean"] < 0.65


def test_refuses_without_confirmation(tmp_path):
    cfg = common.load_config()
    cfg["proposals_confirmed_by_lead"] = "not a date"
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit):
        common.load_config(p)


# ------------------------------------------------------------------------------------------------ review fixes: labels, floors, R4, stride
def _bars():
    return common.load_config()["scoring"]["bars"]


def _meas_r1_pass():
    two = {"lr": {"lo": 0.95, "mean": 0.97, "hi": 0.99}}
    return {("R1", "test_a", "two_ear"): two, ("R1", "test_a", "swapped"): {"flip_share": {"mean": 0.96}},
            ("R1", "test_a", "one_channel"): {"lr": {"mean": 0.5}}}


def test_gate_that_never_ran_is_not_a_failed_gate():
    bars = _bars()
    meas = _meas_r1_pass()
    not_run = ro.read_tap(meas, None, bars)
    assert not_run["labels"] == ["gate_not_run"] and not_run["R2R3_read"] is False
    failed = ro.read_tap(meas, False, bars)
    assert failed["labels"] == ["stop_R1_or_gate_fails"] and failed["R2R3_read"] is False
    assert ro.read_tap(meas, True, bars)["R2R3_read"] is True
    # R1 not measured, gate fine: not a failed R1 either
    assert ro.read_tap({}, True, bars)["labels"] == ["R1_not_run"]
    # gate failed and R1 missing is still a stop
    assert ro.read_tap({}, False, bars)["labels"] == ["stop_R1_or_gate_fails"]


@pytest.fixture(scope="module")
def small_world(tmp_path_factory):
    root = tmp_path_factory.mktemp("small")
    cfg = test_cfg()
    World(root, {("e1", "t1"): dict(STRONG)}, n_train=150, n_test=120, n_test30=10, n_r4=2).write()
    return root, cfg


def test_known_answer_uids_not_matching_gives_gate_not_run(small_world, tmp_path):
    root, cfg = small_world
    wrong = tmp_path / "ka_wrong.csv"          # the clip ids are renamed, so no 'KA-<clip_id>' uid is found in the features
    wrong.write_text((root / "ka.csv").read_text().replace("\nr", "\nzz"), encoding="utf-8")
    s = rr.run(cfg, root / "scenes.jsonl", root / "features", tmp_path / "o1", wrong, root / "gt", "cpu", log=lambda *_: None)
    g = s["gate"]["e1/t1"]
    assert g["passed"] is None and g["status"].startswith("known-answer features missing")
    assert s["reading"]["e1"]["taps"]["t1"]["labels"] == ["gate_not_run"] and s["labels_reached"] == ["gate_not_run"]
    assert any("gate not run" in n for n in s["notes"]["e1/t1"])
    s2 = rr.run(cfg, root / "scenes.jsonl", root / "features", tmp_path / "o2", None, root / "gt", "cpu", log=lambda *_: None)   # no clips at all
    assert s2["reading"]["e1"]["taps"]["t1"]["labels"] == ["gate_not_run"]


def test_one_channel_floor_is_taken_on_the_set_that_is_read():
    bars = _bars()
    meas = _meas_r1_pass()
    for lvl in ("R2", "R3"):
        meas[(lvl, "test_b", "two_ear")] = {"lr": {"lo": 0.90, "mean": 0.95, "hi": 0.99}}
        meas[(lvl, "test_b", "one_channel")] = {"lr": {"mean": 0.50}}                     # B: 0.45 above its floor
        meas[(lvl, "test_a", "two_ear")] = {"lr": {"lo": 0.90, "mean": 0.95, "hi": 0.99}}
        meas[(lvl, "test_a", "one_channel")] = {"lr": {"mean": 0.90}}                     # A: only 0.05 above its own floor
    r = ro.read_tap(meas, True, bars)
    for lvl in ("R2", "R3"):
        assert r[lvl]["B"]["passed"] is True and r[lvl]["B"]["parts"]["one_channel_lr"] == 0.50      # not set A's 0.90
        assert r[lvl]["A"]["passed"] is False and r[lvl]["A"]["parts"]["one_channel_lr"] == 0.90
    assert "B_passes_A_fails" in r["labels"]


def test_floors_in_the_reading_are_the_rows_of_their_own_set(case_summaries):
    s = case_summaries["allpass"][1]
    rows = {(r["level"], r["set"], r["input"]): r for r in s["rows"] if r["tap"] == "t1" and r["probe"] == "per_class" and r["offset"] == "0" and r["length_s"] == 10}
    parts = s["reading"]["e1"]["taps"]["t1"]["R2"]
    assert parts["B"]["parts"]["one_channel_lr"] == rows[("R2", "test_b", "one_channel")]["lr"]["mean"]
    assert parts["A"]["parts"]["one_channel_lr"] == rows[("R2", "test_a", "one_channel")]["lr"]["mean"]


def test_frame_training_set_uses_every_frame_of_every_scene():
    scs = [{"uid": f"u{i}", "sources": [{"class": "dog", "azimuth_deg": 10.0 * i}, {"class": "cat", "azimuth_deg": -10.0 * i}]} for i in range(4)]
    frames = {f"u{i}": np.arange(20 * 3, dtype=np.float32).reshape(20, 3) + i for i in range(3)}          # u3 has no file
    X, a, miss = rr.frame_training_set(frames.get, scs, 1, "dog")
    assert X.shape == (60, 3) and miss == 1 and sorted(set(a)) == [0.0, 10.0, 20.0] and (a == 10.0).sum() == 20   # all 20 frames, not one per scene
    X, a, _ = rr.frame_training_set(frames.get, scs, 4, "cat")
    assert X.shape == (15, 3) and (a == -10.0).sum() == 5 and np.array_equal(X[:5, 0], np.arange(20)[::4] * 3)       # scene u0's frames 0, 4, 8, ...
    X, a, _ = rr.frame_training_set(frames.get, scs, 1, None)                              # one source (R1): the first source of each scene
    assert X.shape == (60, 3) and sorted(set(a)) == [0.0, 10.0, 20.0]


def test_config_epochs_pooled_300_per_frame_20():
    """PLAN amendment 2026-12-04: pooled probes 300 epochs (SARL's number of updates on 1,000 scenes), per-frame 20."""
    P = common.load_config()["probes"]
    assert P["optimizer"]["epochs"] == 300 and P["optimizer"]["lr"] == 1e-4 and P["batch_size"] == 64
    assert "updates" not in P["optimizer"]
    Pf = rr.per_frame_probe_cfg(P)
    assert Pf["optimizer"]["epochs"] == 20 and Pf["optimizer"]["lr"] == 1e-4 and "updates" not in Pf["optimizer"]
    assert P["optimizer"]["epochs"] == 300                      # the merge does not change the pooled settings
    assert not P["per_frame"].get("train_frame_stride")


def test_updates_key_fixes_the_number_of_steps_and_absent_keeps_the_epochs():
    import torch
    Xt = torch.randn(100, 5)
    calls = []

    def loss(lg, idx):
        calls.append(len(idx))
        return lg.pow(2).mean()

    ro._train_linear(Xt, 3, loss, {"lr": 1e-3, "epochs": 2}, 32, 0, "cpu")
    assert len(calls) == 2 * 4                                                              # 100 rows, batch 32: 4 steps an epoch
    calls.clear()
    ro._train_linear(Xt, 3, loss, {"lr": 1e-3, "epochs": 2, "updates": 11}, 32, 0, "cpu")
    assert len(calls) == 11


def _r4_lines(root, enc="e1", tap="t1", probe="frame_per_class"):
    out = []
    for l in (root / "readout" / "predictions.jsonl").read_text().splitlines():
        x = json.loads(l)
        if x["encoder"] == enc and x["tap"] == tap and x["probe"] == probe:
            out.append(x)
    return out


def test_r4_numbers_end_to_end_on_made_up_frames(case_summaries):
    """Frame features carry each source's moving azimuth in its own class's block. The per-class probe of the source's
    class must track it; the other class's probe would read the other source (on the other side, bar the crossing)."""
    root, s = case_summaries["main"]
    rows = {r["set"]: r for r in s["rows"] if r["level"] == "R4" and r["encoder"] == "e1" and r["tap"] == "t1"}
    for g in ("b_cross-control", "b_cross-hard"):
        assert rows[g]["probe"] == "frame_per_class" and rows[g]["n_scenes"] == 6 and rows[g]["n_skipped"] == 0
        assert rows[g]["lr"]["mean"] > 0.9 and rows[g]["median_err_deg"]["mean"] < 20 and rows[g]["flip_share"]["mean"] < 0.1
    # truth in the predictions: each frame at its centre time, nearest 0.1 s step of the ground-truth track (frame rate 2 per s)
    lines = _r4_lines(root)
    gt = json.loads((root / "gt" / "b_cross-00-control.json").read_text()) if (root / "gt" / "b_cross-00-control.json").exists() else None
    assert gt is not None
    seen = 0
    for x in lines:
        g = json.loads((root / "gt" / f"{x['uid']}.json").read_text())
        src = next(q for q in g["sources"] if q["source_id"] == x["source_id"])
        t = (np.arange(len(x["t_s"])) + 0.5) / 2.0
        want = [src["steps"][int(k)]["azimuth_deg"] for k in ro.nearest_step(t, 100)]
        assert np.allclose(x["true_azimuth_deg"], want) and np.allclose(x["t_s"], t)
        err = np.median(ro.ang_err(np.array(x["pred_azimuth_deg"]), np.array(x["true_azimuth_deg"])[None, :]), axis=1)
        assert (err < 25).all(), (x["uid"], x["source_id"], x["class"], err)             # the right class's probe, on the right source
        seen += 1
    assert seen == 2 * 6 * 2                                                               # two groups, six scenes, two sources
    one = rows["a_gap-control"]
    assert one["probe"] == "frame_one_source" and one["lr"]["mean"] > 0.9 and one["median_err_deg"]["mean"] < 20


def test_per_frame_probes_train_on_every_frame_of_every_scene(case_summaries):
    root, s = case_summaries["main"]
    r = next(r for r in s["rows"] if r["level"] == "R4" and r["encoder"] == "e1" and r["tap"] == "t1" and r["set"] == "a_gap-control")
    assert r["n_train_rows"] == 150 * 20 and r["train_frame_stride"] == 1                     # 150 R1 scenes x 20 frames, not 150 rows
    pc = next(r for r in s["rows"] if r["level"] == "R4" and r["encoder"] == "e1" and r["tap"] == "t1" and r["probe"] == "frame_per_class")
    assert sum(pc["n_train_rows"].values()) == 2 * (150 + 150) * 20                            # R2 and R3, two sources each, 20 frames


def test_train_frame_stride_from_config_and_cli_value(small_world, tmp_path):
    root, cfg = small_world
    kw = dict(device="cpu", log=lambda *_: None)
    a = rr.run(cfg, root / "scenes.jsonl", root / "features", tmp_path / "a", root / "ka.csv", root / "gt", **kw)
    c2 = copy.deepcopy(cfg)
    c2["probes"]["per_frame"]["train_frame_stride"] = 4
    c2["probes"]["per_frame"]["optimizer"] = {"updates": 25}
    b = rr.run(c2, root / "scenes.jsonl", root / "features", tmp_path / "b", root / "ka.csv", root / "gt", **kw)
    c = rr.run(cfg, root / "scenes.jsonl", root / "features", tmp_path / "c", root / "ka.csv", root / "gt", frame_stride=5, **kw)
    row = lambda s: next(r for r in s["rows"] if r["level"] == "R4" and r["set"] == "a_gap-control")
    assert row(a)["n_train_rows"] == 150 * 20 and row(b)["n_train_rows"] == 150 * 5 and row(c)["n_train_rows"] == 150 * 4
    assert row(b)["train_frame_stride"] == 4 and row(c)["train_frame_stride"] == 5


def test_rerun_does_not_overwrite_predictions(small_world, tmp_path):
    root, cfg = small_world
    out = tmp_path / "out"
    rr.run(cfg, root / "scenes.jsonl", root / "features", out, root / "ka.csv", root / "gt", "cpu", log=lambda *_: None)
    before = (out / "predictions.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        rr.run(cfg, root / "scenes.jsonl", root / "features", out, root / "ka.csv", root / "gt", "cpu", log=lambda *_: None)
    assert (out / "predictions.jsonl").read_bytes() == before


def test_run_readout_uses_the_features_offset_label():
    import features
    assert rr.offset_label is features.offset_label and not hasattr(rr, "off_name")


# ------------------------------------------------------------------------------------------------ B1: loss recording (PLAN amendment 2026-12-05)
def _reference_train_linear(Xt, out_dim, batch_loss, opt_cfg, batch_size, seed):
    """The loop of main-v1's _train_linear as it was before the recording was added (copied), the reference for the weights."""
    import math
    import torch
    from torch import nn
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    lin = nn.Linear(Xt.shape[1], out_dim)
    opt = torch.optim.Adam(lin.parameters(), lr=opt_cfg["lr"])
    n = Xt.shape[0]
    steps = opt_cfg["epochs"] * math.ceil(n / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    done = 0
    while done < steps:
        perm = torch.randperm(n, generator=gen)
        for s in range(0, n, batch_size):
            if done >= steps:
                break
            idx = perm[s:s + batch_size]
            loss = batch_loss(lin(Xt[idx]), idx)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            done += 1
    return lin


def test_loss_recording_does_not_change_the_trained_weights():
    import torch
    g = torch.Generator().manual_seed(5)
    Xt = torch.randn(150, 7, generator=g)
    y = torch.randint(0, 3, (150,), generator=g)
    loss = lambda lg, idx: torch.nn.functional.cross_entropy(lg, y[idx])
    cfg = {"lr": 1e-2, "epochs": 6}
    ref = _reference_train_linear(Xt, 3, loss, cfg, 64, 4)
    plain = ro._train_linear(Xt, 3, loss, cfg, 64, 4, "cpu")
    hist = []
    rec = ro._train_linear(Xt, 3, loss, cfg, 64, 4, "cpu", history=hist)
    for m in (plain, rec):
        assert torch.equal(m.weight, ref.weight) and torch.equal(m.bias, ref.bias)       # bit for bit
    assert len(hist) == 6


def test_epoch_loss_is_the_mean_of_the_epochs_batch_losses():
    import torch
    Xt = torch.randn(100, 5)
    seen = []

    def loss(lg, idx):
        l = lg.pow(2).mean() + 1.0
        seen.append(float(l.detach()))
        return l

    hist = []
    ro._train_linear(Xt, 3, loss, {"lr": 1e-2, "epochs": 3}, 32, 0, "cpu", history=hist)
    per_epoch = [seen[i * 4:(i + 1) * 4] for i in range(3)]                      # 100 rows, batch 32: 4 batches (32, 32, 32, 4)
    assert len(hist) == 3 and np.allclose(hist, [np.mean(p) for p in per_epoch], rtol=1e-5)
    assert hist[0] > hist[2] > 1.0                                                  # it falls toward the loss's floor of 1
    hist = []
    ro._train_linear(Xt, 3, loss, {"lr": 1e-2, "epochs": 2, "updates": 6}, 32, 0, "cpu", history=hist)
    assert len(hist) == 2                                                           # one full pass of 4 steps, then a cut-off one of 2


def test_every_probe_kind_records_one_loss_per_epoch(probe_world):
    P = test_cfg()["probes"]
    n = P["optimizer"]["epochs"]
    tr, Xtr = _xy(probe_world, "R1", "train")
    a = ro.AzimuthProbe(P, 0, "cpu").fit(Xtr, [s["sources"][0]["azimuth_deg"] for s in tr])
    tr2, X2 = _xy(probe_world, "R2", "train")
    t = ro.TwoSlotProbe(P, 0, "cpu").fit(X2, np.array([[x["azimuth_deg"] for x in s["sources"]] for s in tr2]))
    c = ro.CountProbe(P, 0, "cpu").fit(X2, [len(s["sources"]) for s in tr2])
    for m in (a, t, c):
        assert len(m.loss_history) == n and all(np.isfinite(m.loss_history))
        assert m.loss_history[-1] < m.loss_history[0]
    assert abs(a.loss_history[-1] - a.final_loss) < 0.3        # the last epoch's mean batch loss is near the full-set loss (not equal: the weights move within an epoch)


def test_run_writes_loss_history_and_refuses_to_overwrite_it(small_world, tmp_path):
    root, cfg = small_world
    kw = dict(device="cpu", log=lambda *_: None)
    out = tmp_path / "o"
    s = rr.run(cfg, root / "scenes.jsonl", root / "features", out, root / "ka.csv", root / "gt", **kw)
    recs = [json.loads(l) for l in (out / "loss_history.jsonl").read_text().splitlines()]
    n = cfg["probes"]["optimizer"]["epochs"]
    # e1/t1: one-source (1), per-class (2 levels x 5 classes), two-slot (2), count (1), 3 seeds each
    assert len(recs) == 3 * (1 + 10 + 2 + 1)
    assert {r["probe"] for r in recs} == {"one_source", "per_class", "two_slot", "count"} and {r["seed"] for r in recs} == {0, 1, 2}
    assert all(r["epochs"] == n == len(r["losses"]) and r["encoder"] == "e1" and r["tap"] == "t1" for r in recs)
    one = {r["seed"]: r for r in recs if r["probe"] == "one_source"}
    rows = [x for x in s["rows"] if x["probe"] == "one_source"]
    assert [one[k]["final_loss"] for k in (0, 1, 2)] == rows[0]["final_loss"]
    assert {r["class"] for r in recs if r["probe"] == "per_class"} == set(CLASSES) and all(r["class"] is None for r in recs if r["probe"] != "per_class")
    assert s["meta"]["pooled_optimizer"]["epochs"] == n and s["meta"]["per_frame_enabled"] is True
    lone = tmp_path / "lone"
    lone.mkdir()
    (lone / "loss_history.jsonl").write_text("x", encoding="utf-8")                  # this file alone is enough to refuse
    with pytest.raises(FileExistsError):
        rr.run(cfg, root / "scenes.jsonl", root / "features", lone, root / "ka.csv", root / "gt", **kw)
    assert (lone / "loss_history.jsonl").read_text() == "x" and not (lone / "predictions.jsonl").exists()


def test_per_frame_probes_off_means_no_r4_rows_even_with_r4_given(small_world, tmp_path):
    root, cfg = small_world
    c2 = copy.deepcopy(cfg)
    c2["probes"]["per_frame"]["enabled"] = False
    s = rr.run(c2, root / "scenes.jsonl", root / "features", tmp_path / "o", root / "ka.csv", root / "gt", device="cpu", log=lambda *_: None)
    assert s["meta"]["n_r4_scenes"] > 0 and not any(r["level"] == "R4" for r in s["rows"]) and s["meta"]["per_frame_enabled"] is False
    assert not any("R4" in n for n in s["notes"]["e1/t1"])


@pytest.mark.parametrize("epochs", [400, 800])
def test_b1_config_copies_differ_from_config_yaml_only_in_the_three_values(epochs):
    base = yaml.safe_load((_paths.EXP / "config.yaml").read_text(encoding="utf-8"))
    b1 = yaml.safe_load((_paths.EXP / f"config-b1-e{epochs}.yaml").read_text(encoding="utf-8"))
    expect = copy.deepcopy(base)
    expect["probes"]["optimizer"]["lr"] = 1e-3
    expect["probes"]["optimizer"]["epochs"] = epochs
    expect["probes"]["per_frame"]["enabled"] = False
    assert b1 == expect
    assert base["probes"]["optimizer"]["lr"] == 1e-4 and base["probes"]["optimizer"]["epochs"] == 300 and base["probes"]["per_frame"]["enabled"] is True
    assert common.load_config(_paths.EXP / f"config-b1-e{epochs}.yaml")["probes"]["optimizer"]["epochs"] == epochs
    assert b1["probes"]["optimizer"]["name"] == "adam" and b1["probes"]["optimizer"]["schedule"] == "cosine" and b1["probes"]["batch_size"] == 64
    assert b1["probes"]["seeds"] == [0, 1, 2] and b1["probes"]["soft_label"]["sigma_deg"] == 10.0


def test_cosine_leaves_under_4_percent_of_the_rate_in_the_last_50_epochs():
    """Why the draft's 'fell by less than 1e-3 over the last 50 of 400 epochs' is not the converged rule: under cosine decay the
    steps shrink toward zero there, so the loss flattens whether or not the probe is done."""
    import torch
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.Adam([p], lr=1.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=400)
    lrs = []
    for _ in range(400):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert max(lrs[350:]) < 0.04 and lrs[0] == 1.0


# ------------------------------------------------------------------------------------------------ scripts
def convergence_report():
    """20 epochs at the config's batch size and learning rate, on made-up features the size of ours (1,000 training scenes;
    768 and 3,584 dimensions), against a much longer run of the same probe (400 epochs, lr 1e-3). Numbers are printed."""
    cfg = common.load_config()
    P = cfg["probes"]
    floor = float(-(ro.soft_labels([37.0], P["soft_label"]["sigma_deg"]) * np.log(ro.soft_labels([37.0], P["soft_label"]["sigma_deg"]))).sum())

    def data(n, D, s, seed):
        r = np.random.default_rng(seed)
        az = r.uniform(-180, 180, n)
        W = np.random.default_rng(99).normal(size=(32, D)).astype(np.float32) / np.sqrt(32)
        Z = r.normal(size=(n, 32)).astype(np.float32)
        Z[:, 0], Z[:, 1] = s * np.cos(np.deg2rad(az)), s * np.sin(np.deg2rad(az))
        return (Z @ W + 0.3 * r.normal(size=(n, D))).astype(np.float32), az

    print(f"config: epochs {P['optimizer']['epochs']}, lr {P['optimizer']['lr']}, batch {P['batch_size']}; loss floor (soft-label entropy) {floor:.2f}, chance loss {np.log(36):.2f}")
    print("D     signal  run     train_loss train_acc  test_acc36  test_lr  test_median_err")
    for D in (768, 3584):
        for s in (1.0, 4.0):
            Xtr, atr = data(1000, D, s, 1)
            Xte, ate = data(300, D, s, 2)
            for name, opt in (("config", P["optimizer"]), ("long", dict(P["optimizer"], epochs=400, lr=1e-3))):
                p = copy.deepcopy(P)
                p["optimizer"] = opt
                m = ro.AzimuthProbe(p, 0, "cpu").fit(Xtr, atr)
                pr = m.predict(Xte)
                print(f"{D:<5} {s:<7} {name:<7} {m.final_loss:<10.2f} {m.train_acc:<10.2f} {(ro.bin_index(pr) == ro.bin_index(ate)).mean():<11.2f} "
                      f"{(ro.side(pr) == ro.side(ate)).mean():<8.2f} {np.median(ro.ang_err(pr, ate)):.1f}")


def dry_run(out_dir, fast=False, D=48, n_train=150, n_test=120, resamples=None):
    """Made-up feature files for the three cases, run_readout.py on each (as a command), and the union of the labels."""
    out = Path(out_dir)
    cfg = test_cfg(fast=fast, resamples=resamples or common.load_config()["scoring"]["bootstrap"]["resamples"])
    reached = set()
    for name in PLANS:
        root = out / name
        w, cpath = run_case(root, name, cfg, D=D, n_train=n_train, n_test=n_test)
        print(f"\n=== case {name}: {', '.join(f'{e}/{t}' for e, t in PLANS[name])} ===", flush=True)
        r = subprocess.run([sys.executable, str(Path(__file__).with_name("run_readout.py")), "--run", str(root), "--config", str(cpath),
                            "--known-answer", str(root / "ka.csv"), "--r4-gt", str(root / "gt"), "--device", "cpu"], capture_output=True, text=True)
        print(r.stdout + r.stderr[-2000:])
        reached |= set(json.loads((root / "readout" / "summary.json").read_text())["labels_reached"])
    print("\nlabels reached across the cases:", ", ".join(sorted(reached)))
    print("missing:", ", ".join(sorted(ALL_LABELS - reached)) or "none")
    return reached


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run"); ap.add_argument("--fast", action="store_true"); ap.add_argument("--convergence", action="store_true")
    ap.add_argument("--D", type=int, default=48); ap.add_argument("--n-train", type=int, default=150); ap.add_argument("--resamples", type=int)
    a = ap.parse_args()
    if a.convergence:
        convergence_report()
    if a.dry_run:
        dry_run(a.dry_run, a.fast, a.D, a.n_train, resamples=a.resamples)
