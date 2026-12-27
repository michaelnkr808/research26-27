"""Training inputs of Step 3, built on the Mac (PLAN.md amendment 2026-12-07, Part A: A1 to A5 and "For the training quote").
No network, nothing paid. Every choice not fixed by the brief is marked "ours".

Subcommands (run in this order, each once; a run folder is never overwritten):
  pool      S3-10/S3-11's training pool: Step 2's 686-id order after stop B's filters; must reproduce stop B's counts
            (510 kept, 282 visible, 228 not visible). Overlap with stop D's 38 left-out ids; the available ids.
  split     M0's held-out scenes (S3-14): a seeded 10 % of the available ids' scenes, held out by scene.
  stats     S2's 384 numbers: mean and standard deviation of each of the 192 ild_ipd values over the TRAIN ids only.
  store     one file per available id with T1 and the features (both conditions), copied bit for bit.
  recheck   A4's Mac test: recompute ild_ipd for 3 train ids with stop D's own calls and compare with the kept arrays.
  finalize  manifest.sha256 over every file written, and the committed copies (counts.json, manifest.sha256).

Ids stay local (pool_ids.txt, train_ids.txt, heldout_ids.txt, store/, store_meta.json); counts, hashes and the stats are
committed (hear-lab STANDARDS "Results storage"; results/.gitignore allow-lists */counts.json and */manifest.sha256).

Usage (from this folder): /opt/homebrew/bin/python3.11 train_data.py pool   (then split, stats, store, recheck, finalize)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
EXPERIMENTS = EXP.parent
sys.path.insert(0, str(HERE))
import stopb_lib as sb  # noqa: E402

MAIN_E = Path("/Users/michaelr808/Desktop/research/research26-27/hear-lab/experiments/2026-12-05-audio-into-wnm3d")
MAIN_X = MAIN_E.parent
DEFAULT_RUN = MAIN_E / "results" / "train-inputs-v2"
DEFAULT_STOPD = MAIN_E / "results" / "stopd-v1"
DEFAULT_STOPB = MAIN_E / "results" / "stopb-v1"
DEFAULT_CHECK3 = MAIN_X / "2026-11-20-route-a-checks" / "results" / "2026-11-20-check3-rerun" / "check3_full"
STEP2_ORDER = EXPERIMENTS / "2026-11-26-step2-audio-check" / "episode_order.txt"
STATS_PATH = HERE / "train_feature_stats.json"

MAX_GOAL_BOX_M = 1.5                 # S3-10 (ii), as stop B
EXPECT_POOL = {"n": 510, "visible": 282, "not_visible": 228}      # stop B's counts; refuse otherwise
STOPD_EXTRA_LEFT_OUT = "0273_840788_1768"     # deviation/excluded_episodes.json (stop D's 38th left-out id)
HELDOUT_FRACTION = 0.10              # S3-14: "a seeded 10 % of its scenes"
HELDOUT_SEED = 20261207              # fixed by the brief
MIN_KEPT_FRAMES = 9                  # the release's converter drops a video with fewer than min_output_frames 9 frames at
                                     # stride 3 (route A check 2: "matched=46 short_videos=2", ../2026-11-20-route-a-checks/
                                     # LOG.md 2026-11-21 deviation 4; its two dropped renders have 22 frames = 8 kept, the
                                     # shortest it kept 25 = 9 kept). An id below it cannot be in the converted dataset.
N_BINS, N_FEATS = 10, 192
MIN_STD = 1e-8                       # readout.Standardizer's guard value, reported only (the model applies it)
# Ours: the tolerance the recheck asserts, 1e-4 absolute on every value. Why: the values are float32 (rounding step about
# 1.2e-7 relative; ILD reaches tens of dB, so about 6e-6 absolute) and a machine with another numpy / scipy / FFT build may
# differ by a few rounding steps; 1e-4 leaves about 20 times that room while staying far below the smallest std of the
# stats (0.06), so a wrong window, gain or resampling (which move values by 1e-2 or more) still fails. Chosen from float32
# arithmetic, not from the observed difference (which was exactly 0 on this Mac, read with --dry before it was set).
RECHECK_ATOL = 1e-4


# ------------------------------------------------------------------------------------------------ small helpers
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_ids(p: Path) -> list:
    return [x.strip() for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def write_ids(p: Path, ids) -> None:
    Path(p).write_text("".join(f"{e}\n" for e in ids), encoding="utf-8")


def write_json(p: Path, obj) -> None:
    Path(p).write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")


def read_csv(p: Path) -> list:
    with Path(p).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def refuse_existing(p: Path) -> None:
    if Path(p).exists():
        raise SystemExit(f"REFUSED: {p} exists; results are never overwritten")


def update_counts(run: Path, key: str, obj: dict) -> None:
    """counts.json holds counts only (no ids); one key per command."""
    p = Path(run) / "counts.json"
    cur = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    if key in cur:
        raise SystemExit(f"REFUSED: counts.json already has {key!r}")
    cur[key] = obj
    write_json(p, cur)


# ------------------------------------------------------------------------------------------------ pure parts
def pool_from_order(order, rows_by_id, mirrored, max_goal_box_m=MAX_GOAL_BOX_M):
    """Step 2's order after stop B's filters, in order (stopb_lib.eligible: status ok, scene not possibly mirrored,
    goal point within max_goal_box_m of the target's box). Returns (ids, visible_ids set)."""
    rows = sb.ids_with_rows(order, rows_by_id)
    ids = [e for e, r in zip(order, rows) if sb.eligible(r, mirrored, max_goal_box_m, None)]
    vis = {e for e in ids if rows_by_id[e]["visible_primary"] == "1"}
    return ids, vis


def check_pool_counts(n: int, n_visible: int, n_not_visible: int, expect=EXPECT_POOL) -> None:
    got = {"n": n, "visible": n_visible, "not_visible": n_not_visible}
    if got != expect:
        raise SystemExit(f"REFUSED: the pool does not reproduce stop B's counts: got {got}, expected {expect}")


def split_counts(ids, visible: set) -> dict:
    v = sum(e in visible for e in ids)
    return {"episodes": len(ids), "visible": v, "not_visible": len(ids) - v}


def overlap_counts(pool, visible: set, left_out) -> dict:
    lo = set(left_out)
    inter = [e for e in pool if e in lo]
    return {"n_left_out_ids": len(lo), "n_pool": len(pool), "n_pool_in_left_out": len(inter),
            "n_pool_in_left_out_visible": sum(e in visible for e in inter),
            "n_pool_in_left_out_not_visible": sum(e not in visible for e in inter)}


def heldout_scenes(ids, fraction=HELDOUT_FRACTION, seed=HELDOUT_SEED) -> list:
    """Ours, fixed by the brief: scenes = sorted unique scene names of the ids (sb.scene_of: everything before the last
    underscore-separated field); k = floor(fraction * n_scenes + 0.5); numpy.random.default_rng(seed).choice(scenes, k,
    replace=False). Returned sorted."""
    scenes = sorted({sb.scene_of(e) for e in ids})
    k = int(np.floor(fraction * len(scenes) + 0.5))
    pick = np.random.default_rng(seed).choice(np.array(scenes), k, replace=False)
    return sorted(str(s) for s in pick)


def overfit_pick(train_ids, n=8, seed=HELDOUT_SEED) -> list:
    """R-A's overfit episodes (ours; OPEN for the owner, PLAN note 2026-12-07): n of the TRAIN ids, positions
    sorted(numpy.random.default_rng(seed).choice(len(train_ids), n, replace=False)), so in train order and never from
    M0's held-out scenes."""
    idx = sorted(int(i) for i in np.random.default_rng(seed).choice(len(train_ids), n, replace=False))
    return [train_ids[i] for i in idx]


def split_ids(ids, held_scenes):
    """(train, heldout) in the order of ids; held out by scene."""
    hs = set(held_scenes)
    return [e for e in ids if sb.scene_of(e) not in hs], [e for e in ids if sb.scene_of(e) in hs]


def mean_std_two_pass(loader, ids, d=N_FEATS):
    """Mean and population standard deviation (ddof 0, as readout.Standardizer.fit: X.mean(axis=0), X.std(axis=0)) of each
    of d values over every row of every array loader(id) -> (n, bins, d); float64 accumulation, two passes (the second
    sums squared deviations from the first pass's mean). Returns (mean, std, n_windows, n_rows)."""
    s = np.zeros(d, dtype=np.float64)
    n_rows = n_win = 0
    for e in ids:
        a = np.asarray(loader(e), dtype=np.float64)
        if a.ndim != 3 or a.shape[2] != d:
            raise ValueError(f"{e}: expected (n, bins, {d}), got {a.shape}")
        r = a.reshape(-1, d)
        s += r.sum(axis=0)
        n_rows += r.shape[0]
        n_win += a.shape[0]
    if n_rows == 0:
        raise ValueError("no rows")
    mean = s / n_rows
    ss = np.zeros(d, dtype=np.float64)
    for e in ids:
        r = np.asarray(loader(e), dtype=np.float64).reshape(-1, d)
        ss += ((r - mean) ** 2).sum(axis=0)
    return mean, np.sqrt(ss / n_rows), n_win, n_rows


def third_summary(mean, std) -> dict:
    """Min and max of mean and std per third of the 192 values: ILD | cos | sin; and how many std fall below MIN_STD."""
    out = {}
    for name, sl in (("ild", slice(0, 64)), ("cos", slice(64, 128)), ("sin", slice(128, 192))):
        out[name] = {"mean_min": float(mean[sl].min()), "mean_max": float(mean[sl].max()),
                     "std_min": float(std[sl].min()), "std_max": float(std[sl].max())}
    out["n_std_below_1e-8"] = int((np.asarray(std) < MIN_STD).sum())
    return out


def bitwise_equal(a: np.ndarray, b: np.ndarray) -> bool:
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def check_store_arrays(eid: str, arrays: dict, n_expected: int) -> None:
    """Shapes (n, 10, 768) and (n, 10, 192), float32, n equal to the episode's n_kept, every value finite."""
    want = {"tokens": 768, "tokens_swapped": 768, "feats": N_FEATS, "feats_swapped": N_FEATS}
    for k, d in want.items():
        a = arrays[k]
        if a.dtype != np.float32:
            raise ValueError(f"{eid}: {k} is {a.dtype}, not float32")
        if a.shape != (n_expected, N_BINS, d):
            raise ValueError(f"{eid}: {k} has shape {a.shape}, expected {(n_expected, N_BINS, d)}")
        if not np.isfinite(a).all():
            raise ValueError(f"{eid}: {k} has non-finite values")


def diff_summary(new: np.ndarray, kept: np.ndarray, rel_floor: float = 1e-3) -> dict:
    """Largest absolute and relative difference, overall and per third (ILD | cos | sin). Relative (ours) = |new - kept|
    / max(|kept|, rel_floor): the floor keeps values near zero (cos and sin average to about 0) from dominating."""
    new = np.asarray(new, dtype=np.float64)
    kept = np.asarray(kept, dtype=np.float64)
    if new.shape != kept.shape:
        raise ValueError(f"shape {new.shape} against {kept.shape}")
    ad = np.abs(new - kept)
    rd = ad / np.maximum(np.abs(kept), rel_floor)
    out = {"max_abs": float(ad.max()), "max_rel": float(rd.max()), "rel_floor": rel_floor}
    for name, sl in (("ild", slice(0, 64)), ("cos", slice(64, 128)), ("sin", slice(128, 192))):
        out[f"max_abs_{name}"] = float(ad[..., sl].max())
        out[f"max_rel_{name}"] = float(rd[..., sl].max())
    return out


def pick_recheck_ids(train_ids) -> list:
    """The first, middle (index len // 2, ours) and last of train_ids.txt."""
    t = list(train_ids)
    if len(t) < 3:
        raise ValueError("fewer than 3 train ids")
    return [t[0], t[len(t) // 2], t[-1]]


def manifest_lines(run: Path) -> str:
    files = sorted(p for p in Path(run).rglob("*") if p.is_file() and p.name != "manifest.sha256")
    return "".join(f"{sha256_file(p)}  {p.relative_to(run).as_posix()}\n" for p in files)


# ------------------------------------------------------------------------------------------------ inputs
def load_stopb(a):
    """Stop B's inputs, each checked against the sha256 that results/stopb-v1/counts.json recorded."""
    c3 = Path(a.check3_dir)
    want = json.loads((Path(a.stopb) / "counts.json").read_text(encoding="utf-8"))["inputs_sha256"]
    files = {"scenes.jsonl": c3 / "scenes.jsonl", "train_seen.csv": c3 / "check3_InteriorGS_train_seen.csv",
             "step2_order": Path(a.step2_order)}
    for k, p in files.items():
        if sha256_file(p) != want[k]:
            raise SystemExit(f"REFUSED: {p} differs from stop B's input {k} (sha256 {sha256_file(p)} against {want[k]})")
    mirrored = sb.mirrored_scenes(files["scenes.jsonl"].read_text(encoding="utf-8").splitlines())
    rows = sb.index_rows(read_csv(files["train_seen.csv"]))
    return read_ids(files["step2_order"]), rows, mirrored, {k: sha256_file(p) for k, p in files.items()}


def stopd_left_out(stopd: Path) -> list:
    lo = list(json.loads((stopd / "render_failures_main.json").read_text(encoding="utf-8"))["left_out"])
    ex = json.loads((stopd / "deviation" / "excluded_episodes.json").read_text(encoding="utf-8"))["excluded_id"]
    if ex != STOPD_EXTRA_LEFT_OUT:
        raise SystemExit(f"REFUSED: deviation/excluded_episodes.json names {ex}, expected {STOPD_EXTRA_LEFT_OUT}")
    return lo + [ex]


def clips_n_kept(stopd: Path) -> dict:
    m = json.loads((stopd / "windows" / "main" / "clips_meta.json").read_text(encoding="utf-8"))
    return {e: int(v["n_kept"]) for e, v in m["per_episode"].items()}


def feature_files(stopd: Path, eid: str):
    return stopd / "features" / "main" / "e1" / f"{eid}.npz", stopd / "features" / "main" / "ref" / f"{eid}.npz"


def need(run: Path, name: str) -> Path:
    p = Path(run) / name
    if not p.exists():
        raise SystemExit(f"REFUSED: {p} is missing; run the earlier subcommands first")
    return p


def pool_visible(a, pool_ids):
    order, rows, mirrored, _ = load_stopb(a)
    return {e for e in pool_ids if rows[e]["visible_primary"] == "1"}


# ------------------------------------------------------------------------------------------------ commands
def cmd_pool(a) -> int:
    run, stopd = Path(a.run), Path(a.stopd)
    refuse_existing(run)
    order, rows, mirrored, hashes = load_stopb(a)
    ids, vis = pool_from_order(order, rows, mirrored)
    check_pool_counts(len(ids), len(vis), len(ids) - len(vis))
    left = stopd_left_out(stopd)
    ov = overlap_counts(ids, vis, left)
    nk = clips_n_kept(stopd)
    avail, short = [], []
    for e in ids:
        e1, ref = feature_files(stopd, e)
        if e1.exists() and ref.exists():
            (avail if nk[e] >= MIN_KEPT_FRAMES else short).append(e)
    run.mkdir(parents=True)
    write_ids(run / "pool_ids.txt", ids)
    write_ids(run / "available_ids.txt", avail)
    res = {"n_order": len(order), "pool": split_counts(ids, vis), "stop_b_expected": EXPECT_POOL, "overlap_with_stopd_left_out": ov,
           "available": split_counts(avail, vis), "n_pool_not_available": len(ids) - len(avail),
           "with_features": len(avail) + len(short),
           "too_short_for_converter": {**split_counts(short, vis), "min_kept_frames": MIN_KEPT_FRAMES,
                                       "kept_frames": sorted(nk[e] for e in short)},
           "pool_ids_sha256": sha256_file(run / "pool_ids.txt"), "available_ids_sha256": sha256_file(run / "available_ids.txt"),
           "inputs_sha256": hashes}
    update_counts(run, "pool", res)
    print(json.dumps(res, indent=1))
    return 0


def cmd_split(a) -> int:
    run = Path(a.run)
    refuse_existing(run / "heldout_ids.txt")
    pool = read_ids(need(run, "pool_ids.txt"))
    avail = read_ids(need(run, "available_ids.txt"))
    vis = pool_visible(a, pool)
    nk = clips_n_kept(Path(a.stopd))
    scenes = sorted({sb.scene_of(e) for e in avail})
    held = heldout_scenes(avail)
    train, held_ids = split_ids(avail, held)
    write_ids(run / "train_ids.txt", train)
    write_ids(run / "heldout_ids.txt", held_ids)
    res = {"n_scenes_available": len(scenes), "k_heldout_scenes": len(held), "seed": HELDOUT_SEED,
           "rule": "k = floor(0.10 * n_scenes + 0.5); numpy.random.default_rng(seed).choice(sorted scenes, k, replace=False)",
           "train": {**split_counts(train, vis), "scenes": len(scenes) - len(held), "windows": sum(nk[e] for e in train)},
           "heldout": {**split_counts(held_ids, vis), "scenes": len(held), "windows": sum(nk[e] for e in held_ids)},
           "train_ids_sha256": sha256_file(run / "train_ids.txt"), "heldout_ids_sha256": sha256_file(run / "heldout_ids.txt")}
    update_counts(run, "split", res)
    print(json.dumps(res, indent=1))
    return 0


def cmd_stats(a) -> int:
    run, stopd = Path(a.run), Path(a.stopd)
    refuse_existing(STATS_PATH)
    train = read_ids(need(run, "train_ids.txt"))
    loader = lambda e: np.load(feature_files(stopd, e)[1])["ild_ipd__two_ear"]   # noqa: E731
    mean, std, n_win, n_rows = mean_std_two_pass(loader, train)
    summ = third_summary(mean, std)
    stats = {"mean": mean.tolist(), "std": std.tolist(), "n_windows": n_win, "n_rows": n_rows, "n_episodes": len(train),
             "train_ids_sha256": sha256_file(run / "train_ids.txt"),
             "source": "ild_ipd__two_ear of results/stopd-v1/features/main/ref/<id>.npz (stop D's kept arrays, (n, 10, 192) float32), "
                       "over the TRAIN ids of the run folder only (ours: the held-out scenes are left out so that M0's inputs do not "
                       "set the scaling), every window and each of its 10 bins; float64 accumulation, two passes",
             "std_definition": "population standard deviation (ddof 0, numpy's default), as readout.Standardizer.fit "
                               "(X.std(axis=0), encoder check readout.py lines 194 to 205); the raw value is stored, the guard "
                               "(std below 1e-8 set to 1) is applied by the model"}
    write_json(STATS_PATH, stats)
    shutil.copyfile(STATS_PATH, run / "train_feature_stats.json")
    update_counts(run, "stats", {"n_windows": n_win, "n_rows": n_rows, "n_episodes": len(train), "summary": summ,
                                 "stats_file_sha256": sha256_file(STATS_PATH)})
    print(json.dumps({"n_windows": n_win, "n_rows": n_rows, "n_episodes": len(train), **summ}, indent=1))
    return 0


def write_store(sdir: Path, features_run: Path, ids, nk: dict) -> tuple:
    refuse_existing(sdir)
    sdir.mkdir()
    meta, total, n_win = {}, 0, 0
    for e in ids:
        p1, p2 = feature_files(features_run, e)
        t, f = np.load(p1), np.load(p2)
        arrays = {"tokens": t["t1__two_ear"], "tokens_swapped": t["t1__swapped"],
                  "feats": f["ild_ipd__two_ear"], "feats_swapped": f["ild_ipd__swapped"]}
        check_store_arrays(e, arrays, nk[e])
        out = sdir / f"{e}.npz"
        np.savez(out, **arrays)
        back = np.load(out)
        for k, v in arrays.items():
            if not bitwise_equal(back[k], v):
                raise SystemExit(f"{e}: {k} differs after reload")
        meta[e] = {"n": int(nk[e]), "e1_sha256": sha256_file(p1), "ref_sha256": sha256_file(p2)}
        total += out.stat().st_size
        n_win += nk[e]
    return meta, total, n_win


def cmd_store(a) -> int:
    run, stopd = Path(a.run), Path(a.stopd)
    train = read_ids(need(run, "train_ids.txt"))
    held = read_ids(need(run, "heldout_ids.txt"))
    meta, total, n_win = write_store(run / "store", stopd, train + held, clips_n_kept(stopd))
    write_json(run / "store_meta.json", meta)
    res = {"n_files": len(meta), "n_windows": n_win, "total_bytes": total, "keys": ["tokens", "tokens_swapped", "feats", "feats_swapped"]}
    update_counts(run, "store", res)
    print(json.dumps(res, indent=1))
    return 0


def cmd_recheck(a) -> int:
    run, stopd = Path(a.run), Path(a.stopd)
    refuse_existing(run / "recheck.json")
    import stopd_audio as sa    # stop D's own code, called as is
    import yaml
    train = read_ids(need(run, "train_ids.txt"))
    cfg = sa.load_cfg(EXP / "config-stopd.yaml")
    xcfg_p = EXP / cfg["features"]["encoder_check_config"]
    if sa.sha256_file(xcfg_p) != cfg["features"]["encoder_check_config_sha256"]:
        raise SystemExit("REFUSED: the encoder check's config.yaml sha256 differs from config-stopd.yaml")
    xcfg = yaml.safe_load(xcfg_p.read_text(encoding="utf-8"))
    gain = json.loads((stopd / "gain.json").read_text(encoding="utf-8"))
    rows = sa.read_jsonl(stopd / "windows" / "main" / "windows.jsonl")
    by_ep = {}
    for r in rows:
        by_ep.setdefault(r["episode_id"], []).append(r)
    res = {}
    with tempfile.TemporaryDirectory() as td:
        for e in pick_recheck_ids(train):
            clip = stopd / "windows" / "main" / "clips" / f"{e}.npy"
            if not clip.exists():
                raise SystemExit(f"clip file missing, nothing substituted: {clip}")
            out = Path(td) / f"{e}.npz"
            job = {"episode_id": e, "clip": str(clip), "rows": by_ep[e], "audio": cfg["audio"], "sr": 44100,
                   "gain_db": float(gain["gain_db"]), "ref": xcfg["encoders"]["ref"], "inputs": ["two_ear"],
                   "ref_rate_hz": float(cfg["features"]["ref_rate_hz"]), "out": str(out)}
            sa.ref_episode(job)
            new = np.load(out)["ild_ipd__two_ear"]
            kept = np.load(feature_files(stopd, e)[1])["ild_ipd__two_ear"]
            res[e] = {"n_windows": int(new.shape[0]), **diff_summary(new, kept)}
    worst_abs = max(v["max_abs"] for v in res.values())
    worst_rel = max(v["max_rel"] for v in res.values())
    summary = {"ids": list(res), "max_abs": worst_abs, "max_rel": worst_rel, "atol_asserted": a.atol, "per_id": res}
    print(json.dumps({k: v for k, v in summary.items() if k != "per_id"}, indent=1))
    for e, v in res.items():
        print(e, {k: round(x, 8) if isinstance(x, float) else x for k, x in v.items()})
    if worst_abs > a.atol:
        raise SystemExit(f"recheck FAILED: largest absolute difference {worst_abs} above the asserted tolerance {a.atol}")
    if a.dry:
        return 0
    write_json(run / "recheck.json", {k: v for k, v in summary.items()})
    update_counts(run, "recheck", {"n_ids": len(res), "max_abs": worst_abs, "max_rel": worst_rel, "atol_asserted": a.atol,
                                   "per_id": {f"id{i}": {k: v for k, v in r.items()} for i, r in enumerate(res.values())}})
    return 0


def cmd_splitrun(a) -> int:
    """A split of the base run's available ids at another held-out share (the share is OPEN for the owner: 10 % as the
    PLAN's S3-14 or 20 %), in its own run folder --out: train_ids.txt, heldout_ids.txt, overfit_ids.txt (local),
    train_feature_stats.json (S2 over this split's train ids), counts.json and manifest.sha256 (committed copies via
    --copy-to). The store is the base run's (it does not depend on the split). --stats-out is the committed stats file:
    written if absent; if present it must hold exactly this split's numbers (the 10 % split re-derived)."""
    run, out, stopd = Path(a.run), Path(a.out), Path(a.stopd)
    refuse_existing(out)
    share = float(a.heldout_share)
    pool = read_ids(need(run, "pool_ids.txt"))
    avail = read_ids(need(run, "available_ids.txt"))
    vis = pool_visible(a, pool)
    nk = clips_n_kept(stopd)
    scenes = sorted({sb.scene_of(e) for e in avail})
    held = heldout_scenes(avail, fraction=share)
    train, held_ids = split_ids(avail, held)
    over = overfit_pick(train)
    loader = lambda e: np.load(feature_files(stopd, e)[1])["ild_ipd__two_ear"]   # noqa: E731
    mean, std, n_win, n_rows = mean_std_two_pass(loader, train)
    out.mkdir(parents=True)
    write_ids(out / "train_ids.txt", train)
    write_ids(out / "heldout_ids.txt", held_ids)
    write_ids(out / "overfit_ids.txt", over)
    stats = {"mean": mean.tolist(), "std": std.tolist(), "n_windows": n_win, "n_rows": n_rows, "n_episodes": len(train),
             "train_ids_sha256": sha256_file(out / "train_ids.txt"), "heldout_share": share,
             "source": "ild_ipd__two_ear of results/stopd-v1/features/main/ref/<id>.npz, over the TRAIN ids of this split only "
                       "(the held-out scenes are left out so that M0's inputs do not set the scaling), every window and each "
                       "of its 10 bins; float64 accumulation, two passes",
             "std_definition": "population standard deviation (ddof 0), as readout.Standardizer.fit; the raw value is "
                               "stored, the guard (std below 1e-8 set to 1) is applied by the model"}
    sp = Path(a.stats_out)
    if sp.exists():
        old = json.loads(sp.read_text(encoding="utf-8"))
        if old["mean"] != stats["mean"] or old["std"] != stats["std"] or old["train_ids_sha256"] != stats["train_ids_sha256"]:
            raise SystemExit(f"REFUSED: {sp} exists and does not hold this split's numbers")
        shutil.copyfile(sp, out / "train_feature_stats.json")
    else:
        write_json(sp, stats)
        shutil.copyfile(sp, out / "train_feature_stats.json")
    res = {"base_run": run.name, "base_available_ids_sha256": sha256_file(run / "available_ids.txt"),
           "heldout_share": share, "n_scenes_available": len(scenes), "k_heldout_scenes": len(held), "seed": HELDOUT_SEED,
           "rule": "k = floor(share * n_scenes + 0.5); numpy.random.default_rng(seed).choice(sorted scenes, k, replace=False)",
           "train": {**split_counts(train, vis), "scenes": len(scenes) - len(held), "windows": sum(nk[e] for e in train)},
           "heldout": {**split_counts(held_ids, vis), "scenes": len(held), "windows": sum(nk[e] for e in held_ids)},
           "overfit": {"n": len(over), "scenes": len({sb.scene_of(e) for e in over}), **split_counts(over, vis),
                       "rule": "sorted(numpy.random.default_rng(seed).choice(len(train_ids), 8, replace=False))"},
           "stats": {"n_windows": n_win, "n_rows": n_rows, "summary": third_summary(mean, std),
                     "stats_file": sp.name, "stats_file_sha256": sha256_file(sp)},
           "train_ids_sha256": sha256_file(out / "train_ids.txt"), "heldout_ids_sha256": sha256_file(out / "heldout_ids.txt"),
           "overfit_ids_sha256": sha256_file(out / "overfit_ids.txt")}
    write_json(out / "counts.json", {"splitrun": res})
    (out / "manifest.sha256").write_text(manifest_lines(out), encoding="utf-8")
    dest = Path(a.copy_to)
    dest.mkdir(parents=True, exist_ok=True)
    for n in ("counts.json", "manifest.sha256"):
        shutil.copyfile(out / n, dest / n)
    print(json.dumps(res, indent=1))
    return 0


def cmd_finalize(a) -> int:
    run = Path(a.run)
    refuse_existing(run / "manifest.sha256")
    for n in ("counts.json", "pool_ids.txt", "train_ids.txt", "heldout_ids.txt", "store_meta.json", "recheck.json"):
        need(run, n)
    (run / "manifest.sha256").write_text(manifest_lines(run), encoding="utf-8")
    dest = Path(a.copy_to)
    dest.mkdir(parents=True, exist_ok=True)
    for n in ("counts.json", "manifest.sha256"):
        shutil.copyfile(run / n, dest / n)
    print(f"manifest over {len((run / 'manifest.sha256').read_text().splitlines())} files; copied counts.json and manifest.sha256 to {dest}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["pool", "split", "stats", "store", "recheck", "finalize", "splitrun"])
    ap.add_argument("--run", default=str(DEFAULT_RUN))
    ap.add_argument("--stopd", default=str(DEFAULT_STOPD))
    ap.add_argument("--stopb", default=str(DEFAULT_STOPB))
    ap.add_argument("--check3-dir", default=str(DEFAULT_CHECK3))
    ap.add_argument("--step2-order", default=str(STEP2_ORDER))
    ap.add_argument("--copy-to", default=str(EXP / "results" / "train-inputs-v2"))
    ap.add_argument("--atol", type=float, default=RECHECK_ATOL if RECHECK_ATOL is not None else float("inf"))
    ap.add_argument("--dry", action="store_true", help="recheck: print only, write nothing")
    ap.add_argument("--out", default=None, help="splitrun: the new split's run folder (main checkout results/)")
    ap.add_argument("--heldout-share", type=float, default=HELDOUT_FRACTION, help="splitrun: share of scenes held out for M0")
    ap.add_argument("--stats-out", default=str(STATS_PATH), help="splitrun: the committed stats file of this split")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return {"pool": cmd_pool, "split": cmd_split, "stats": cmd_stats, "store": cmd_store, "recheck": cmd_recheck,
            "finalize": cmd_finalize, "splitrun": cmd_splitrun}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
