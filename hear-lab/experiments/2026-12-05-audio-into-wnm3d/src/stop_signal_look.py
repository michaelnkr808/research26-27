#!/usr/bin/env python3
"""Post hoc, descriptive: what a stop could be tied to in train-fs1's training set, and what the saved closed-loop files
say about the four candidate causes of its early stops. No rule, no bar. Reads saved files only; writes counts, no ids.

  python stop_signal_look.py --results RESULTS_DIR --gn-train PARQUET --gn-dev PARQUET --part routes|probe|loops|bars --out OUT_JSON

routes: how the 377 training routes end (source, goal point, line of sight), how much of the action label is padding at
        7fe2d5f's loader (lerobot_sharded.py 577 to 636, wnm_3d_cotrain.py 264 to 289), and route lengths by pool.
probe:  can the saved audio features say how far the source is, or that the route ends within the next block. Linear
        read-outs, five folds over InteriorGS scenes, all 462 episodes; the penalty is picked inside each training fold.
loops:  every saved policy query of train-fs1 and of the released model: does its block end the episode by the client's rule
        (under 0.15 m in all, or an action with no component above 0.001), against depth, distance from the reference
        route, a held-up block just before, and distance to the source; and the same count open loop. In eval-fs1-r2 the blocks were
        decoded with the wrong statistics, and a block of zeros came out as 0.414 m; there a block asked for at most
        ZERO_MAX_M is called an end, which misses the short blocks that turn or lean to a side.
bars:   the counts the bars of PLAN amendment "2026-12-24: PROPOSED ..." were chosen on (premature own stops per pass and
        in resampled draws, padding by route pool, what the 85 held-out episodes offer).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

import closedloop_decode_check as DC
import early_stop_look as EL
import teacher_turns as TT

BLOCK, HORIZON, STRIDE = TT.BLOCK, TT.HORIZON, TT.STRIDE
NEAR_M = 3.0
SEED = 20261224
FOLDS = 5
C_GRID = (1e-4, 1e-3, 1e-2)
RIDGE_GRID = (1e2, 1e3, 1e4, 1e5)
ZERO_MAX_M = 0.5
STOP_EPS = 1e-3
OWN = ("chunk_low_translation", "action_near_zero")
R2_CONDS = ("intact", "swapped", "off")


def ends(R: Path, ids) -> list:
    out = []
    for e in ids:
        pose = json.loads((R / "stopd-v1" / "export" / "poses" / f"{e}.json").read_text(encoding="utf-8"))
        steps = sorted(EL.rows(R / "stopd-v1" / "paths" / "main" / "episodes" / e / "steps.jsonl"), key=lambda r: r["step"])
        kept = steps[::STRIDE]
        out.append({"id": e, "n": len(kept), "end": kept[-1], "steps": kept,
                    "goal_m": math.dist(pose["goal_gs_xy"], pose["frames"][(len(kept) - 1) * STRIDE]["gs_eye"][:2])})
    return out


def auc(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    if y.all() or not y.any():
        return None
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    end = np.cumsum(cnt)
    rank = ((end - cnt + 1 + end) / 2.0)[inv]
    n1 = int(y.sum())
    return float((rank[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def routes(R: Path, gn_train: Path, gn_dev: Path) -> dict:
    train = EL.ids_of(R / "train-split-v2-h20" / "train_ids.txt")
    E = ends(R, train)
    hd = [x["end"]["horizontal_distance_m"] for x in E]
    n = np.array([x["n"] for x in E])
    first_pad = all_pad = labels = starts = any_pad = 0
    for L in n:
        t = np.arange(L)
        pad = np.clip(HORIZON - (L - 1 - t), 0, HORIZON)
        starts += L
        labels += L * HORIZON
        all_pad += int(pad.sum())
        any_pad += int((pad > 0).sum())
        first_pad += int(np.clip(BLOCK - (L - 1 - t), 0, BLOCK).sum())
    full = np.maximum(n - HORIZON, 0)
    dev = EL.ids_of(R / "evalfs1-inputs" / "dev_set_ids.txt")
    gt, gd = TT.gn_matrix_rows(gn_train), TT.gn_matrix_rows(gn_dev)
    every = np.array([TT.raster_length(r) for r in gt.values() if r is not None])
    dv = np.array([TT.raster_length(gd[e]) for e in dev])
    edges = np.quantile(dv, [0.2, 0.4, 0.6, 0.8])
    return {
        "episodes": len(E), "source_m_at_end": EL.quant(hd), "goal_point_m_at_end": EL.quant(x["goal_m"] for x in E),
        "source_within_3m_at_end": int(sum(v < NEAR_M for v in hd)),
        "source_in_sight_at_end": int(sum(bool(x["end"]["los"]) for x in E)),
        "source_never_in_sight": int(sum(not any(s["los"] for s in x["steps"]) for x in E)),
        "starts": int(starts), "starts_with_padding_in_32_steps": any_pad,
        "action_labels": int(labels), "action_labels_padded": all_pad,
        "first_block_labels": int(starts * BLOCK), "first_block_labels_padded": first_pad,
        "starts_left_without_padding": int(full.sum()), "episodes_left_without_padding": int((full > 0).sum()),
        "route_m_left_without_padding": EL.quant(TT.raster_length(gt[x["id"]]) for x in E if x["n"] > HORIZON),
        "route_m": {"training_377": EL.quant(TT.raster_length(gt[e]) for e in train), "train_seen_all": EL.quant(every),
                    "development_279": EL.quant(dv), "test_unseen_all": EL.quant(TT.raster_length(r) for r in gd.values() if r)},
        "development_quintile_edges_m": [round(float(v), 2) for v in edges],
        "train_seen_per_development_quintile": np.bincount(np.digitize(every, edges), minlength=5).tolist(),
        "training_377_per_development_quintile": np.bincount(
            np.digitize([TT.raster_length(gt[e]) for e in train], edges), minlength=5).tolist()}


def table(R: Path) -> tuple:
    ids = EL.ids_of(R / "train-inputs-v2" / "available_ids.txt")
    level = {}
    for r in EL.rows(R / "stopd-v1" / "windows" / "main" / "windows.jsonl"):
        level[(r["episode_id"], r["k"])] = r["level_dbfs"]
    meta, feats = [], {"t1": [], "ild_ipd": []}
    for x in ends(R, ids):
        z = np.load(R / "train-inputs-v2" / "store" / f"{x['id']}.npz")
        a, b = z["tokens"], z["feats"]
        if len(a) != x["n"] or len(b) != x["n"]:
            raise SystemExit(f"{x['id']}: {len(a)} windows against {x['n']} kept frames")
        for name, v in (("t1", a), ("ild_ipd", b)):
            feats[name].append(np.concatenate([v[:, -1], v.mean(1), v[:, -1] - v[:, 0]], 1).astype(np.float32))
        for t, s in enumerate(x["steps"]):
            meta.append((TT.ER.scene_of(x["id"]), t, x["n"] - 1 - t, s["horizontal_distance_m"], bool(s["los"]),
                         level[(x["id"], t)]))
    m = {k: np.array(v) for k, v in zip(("scene", "t", "left", "dist", "los", "level"), zip(*meta))}
    X = {k: np.concatenate(v) for k, v in feats.items()}
    X["both"] = np.concatenate([X["t1"], X["ild_ipd"]], 1)
    X["level"] = m["level"][:, None].astype(np.float32)
    X["steps_so_far"] = m["t"][:, None].astype(np.float32)
    X["both_and_steps"] = np.concatenate([X["both"], X["steps_so_far"]], 1)
    return m, X


def fold_of(scenes) -> np.ndarray:
    u = np.array(sorted(set(scenes)))
    order = np.random.default_rng(SEED).permutation(len(u))
    f = {u[j]: i % FOLDS for i, j in enumerate(order)}
    return np.array([f[s] for s in scenes])


def cross_fit(X, y, fold, kind):
    from sklearn.linear_model import LogisticRegression, Ridge

    out = np.zeros(len(y))
    for k in range(FOLDS):
        tr, te = fold != k, fold == k
        inner = fold == (k + 1) % FOLDS
        fit, val = tr & ~inner, tr & inner

        def run(c, a, b):
            mu, sd = X[a].mean(0), X[a].std(0)
            sd = np.where(sd < 1e-8, 1.0, sd)
            m = Ridge(alpha=c) if kind == "ridge" else LogisticRegression(C=c, max_iter=300)
            m.fit((X[a] - mu) / sd, y[a])
            z = (X[b] - mu) / sd
            return m.predict(z) if kind == "ridge" else m.decision_function(z)

        grid = RIDGE_GRID if kind == "ridge" else C_GRID
        score = [(-np.mean((run(c, fit, val) - y[val]) ** 2) if kind == "ridge" else auc(y[val], run(c, fit, val))) for c in grid]
        out[te] = run(grid[int(np.argmax(score))], tr, te)
    return out


def scene_ci(scenes, fn, n=2000):
    u, inv = np.unique(scenes, return_inverse=True)
    rows = [np.flatnonzero(inv == i) for i in range(len(u))]
    rng = np.random.default_rng(SEED)
    v = [fn(np.concatenate([rows[i] for i in rng.integers(0, len(u), len(u))])) for _ in range(n)]
    v = [x for x in v if x is not None]
    return [round(float(q), 3) for q in np.quantile(v, [0.025, 0.975])]


def probe(R: Path) -> dict:
    m, X = table(R)
    fold = fold_of(m["scene"])
    logd = np.log2(np.maximum(m["dist"], 0.25))
    end, near, los = m["left"] < BLOCK, m["dist"] < NEAR_M, m["los"].astype(bool)
    rep = {"windows": len(end), "episodes": int((m["left"] == 0).sum()), "scenes": len(set(m["scene"])),
           "ends_in_next_block": int(end.sum()), "within_3m": int(near.sum()), "in_sight": int(los.sum()),
           "true_distance_for_ends_in_next_block": {
               "auc": round(auc(end, -m["dist"]), 3), "auc_in_sight": round(auc(end[los], -m["dist"][los]), 3),
               "auc_out_of_sight": round(auc(end[~los], -m["dist"][~los]), 3)},
           "share_of_windows_within_3m_that_end_in_next_block": round(float(end[near].mean()), 3),
           "share_of_windows_beyond_3m_that_end_in_next_block": round(float(end[~near].mean()), 3), "inputs": {}}
    for name, x in X.items():
        d = cross_fit(x, logd, fold, "ridge")
        r = {"distance": {"r2_log2": round(1 - float(np.mean((d - logd) ** 2) / np.var(logd)), 3),
                          "spearman": EL.spearman(d, m["dist"]),
                          "spearman_in_sight": EL.spearman(d[los], m["dist"][los]),
                          "spearman_out_of_sight": EL.spearman(d[~los], m["dist"][~los]),
                          "median_factor_off": round(float(2 ** np.median(np.abs(d - logd))), 2)}}
        for lab, y in (("within_3m", near), ("ends_in_next_block", end)):
            s = cross_fit(x, y.astype(int), fold, "logistic")
            r[lab] = {"auc": round(auc(y, s), 3), "interval": scene_ci(m["scene"], lambda i: auc(y[i], s[i])),
                      "auc_in_sight": round(auc(y[los], s[los]), 3), "auc_out_of_sight": round(auc(y[~los], s[~los]), 3)}
            if lab == "ends_in_next_block":
                deep = (m["t"] >= 16) & (m["t"] < 48)
                r[lab]["auc_steps_16_to_47"] = round(auc(y[deep], s[deep]), 3)
                q = np.quantile(s, 0.95)
                r[lab]["at_1_in_20_flagged"] = {"ends_flagged": round(float((s[y] >= q).mean()), 3),
                                                "flags_that_are_ends": round(float(y[s >= q].mean()), 3)}
        rep["inputs"][name] = r
    return rep


def yaw(f) -> float:
    return math.atan2(f[1], f[0])


def off_route(eye, fr0, row) -> float:
    path = np.column_stack([np.asarray(row["path_raster_world_x"], float), np.asarray(row["path_raster_world_y"], float)])
    turn = yaw(fr0["forward"]) - math.radians(float(row["start_facing_heading_degrees"]))
    c, s = math.cos(turn), math.sin(turn)
    q = (path - path[0]) @ np.array([[c, s], [-s, c]]) + np.asarray(fr0["eye"][:2], float)
    return float(np.linalg.norm(q - np.asarray(eye[:2], float), axis=1).min())


def one_pass(run: Path, gn: dict) -> list:
    eps, per = EL.rows(run / "rung1_episodes.jsonl"), EL.queries(run)
    if len(eps) != len(per):
        raise SystemExit(f"{run}: {len(eps)} episodes against {len(per)} in the client's log")
    fr, snd = {}, {}
    for x in EL.rows(run / "stope_client_frames.jsonl"):
        fr.setdefault(x["episode_id"], []).append(x)
    for x in EL.rows(run / "stope_render_frames.jsonl"):
        snd.setdefault(x["episode_id"], {})[x["frame"]] = x
    out = []
    for e, q in zip(eps, per):
        f = sorted(fr[e["id"]], key=lambda x: x["frame"])
        at = {}
        for j, x in enumerate(f):
            at.setdefault(x["step_idx"], j)
        P = np.array([x["eye"][:2] for x in f], float)
        done = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        held = None
        for i, (s0, asked) in enumerate(q):
            j = at[s0]
            j1 = at.get(q[i + 1][0], len(f) - 1) if i + 1 < len(q) else len(f) - 1
            moved = float(done[j1] - done[j])
            out.append({"ep": e["id"], "q": i, "step": s0, "asked": asked, "moved": moved, "driven": float(done[j]),
                        "held_before": held, "off": off_route(f[j]["eye"], f[0], gn[e["id"]]),
                        "dist": snd[e["id"]][f[j]["frame"]]["distance_m"], "los": bool(snd[e["id"]][f[j]["frame"]]["los"]),
                        "last": i + 1 == len(q), "stop": e["stop"]})
            held = moved < asked / 2
    return out


def first_stop(rows) -> list:
    out, over = [], set()
    for x in rows:
        if x["ep"] not in over:
            out.append(x)
            if x["ends"]:
                over.add(x["ep"])
    return out


def split(rows, key) -> dict:
    out = {}
    for lab, sel in key.items():
        r = [x for x in rows if sel(x)]
        out[lab] = {"queries": len(r), "ends": sum(x["ends"] for x in r), "episodes": len({x["ep"] for x in r})}
    return out


def would_end(actions) -> bool:
    a = np.asarray(actions, float)
    return EL.chunk_m(a) < EL.STOP_M or bool((np.abs(a) <= STOP_EPS).all(1).any())


def zero_block(trained, served) -> float:
    return BLOCK * float(np.hypot(*DC.redecode(np.zeros(3), trained, served)[:2]))


def loops(R: Path, gn_dev: Path) -> dict:
    gn = TT.gn_matrix_rows(gn_dev)

    def nav(p):
        return json.loads((R / p / "experiment_cfg" / "metadata.json").read_text(encoding="utf-8"))["interiorgs"]["statistics"]["action"]["nav_delta"]

    trained, served = nav("train-fs1/runs/train"), nav("wnm3d-release-5b8c08dd")
    cuts = {"all": lambda x: True, "first query": lambda x: x["q"] == 0, "later": lambda x: x["q"] > 0,
            "later, after a held-up block": lambda x: x["q"] > 0 and x["held_before"],
            "later, not after one": lambda x: x["q"] > 0 and not x["held_before"],
            "later, within 0.5 m of the route": lambda x: x["q"] > 0 and x["off"] < 0.5,
            "later, 0.5 to 1.5 m off": lambda x: x["q"] > 0 and 0.5 <= x["off"] < 1.5,
            "later, more than 1.5 m off": lambda x: x["q"] > 0 and x["off"] >= 1.5,
            "later, source within 3 m": lambda x: x["q"] > 0 and x["dist"] < NEAR_M,
            "later, source beyond 3 m": lambda x: x["q"] > 0 and x["dist"] >= NEAR_M,
            "later, source in sight": lambda x: x["q"] > 0 and x["los"],
            "later, driven under 2 m": lambda x: x["q"] > 0 and x["driven"] < 2,
            "later, driven 2 to 4 m": lambda x: x["q"] > 0 and 2 <= x["driven"] < 4,
            "later, driven 4 to 8 m": lambda x: x["q"] > 0 and 4 <= x["driven"] < 8,
            "later, driven 8 m and more": lambda x: x["q"] > 0 and x["driven"] >= 8}
    rep = {}
    for name, d in EL.PASSES.items():
        rows = one_pass(R / d, gn)
        for x in rows:
            x["ends"] = x["asked"] < EL.STOP_M or (x["last"] and x["stop"] == "action_near_zero")
        last = [x for x in rows if x["last"]]
        rep[name] = {"split": split(rows, cuts), "off_route_m_at_last_query": EL.quant(x["off"] for x in last),
                     "off_route_m_at_other_later_queries": EL.quant(x["off"] for x in rows if x["q"] > 0 and not x["last"])}
    rep["open loop, decision set, intact"] = {}
    for arm in ("S0", "S1", "S2"):
        r = [x for x in EL.rows(R / "sampler-diag-v1" / "parta" / "actions" / arm / "actions.jsonl") if x["condition"] == "intact"]
        hit = [(int(x["step"]), would_end(x["actions"])) for x in r]
        rep["open loop, decision set, intact"][arm] = {
            "blocks": len(hit), "ends": sum(h for _, h in hit), "teacher_ends": sum(would_end(x["ref_actions"][:BLOCK]) for x in r),
            "from_step_24": {"blocks": sum(t >= 24 for t, _ in hit), "ends": sum(h for t, h in hit if t >= 24)}}
    r2 = {"zero_block_asked_m": round(zero_block(trained, served), 3), "called_short_at_or_under_m": ZERO_MAX_M}
    for c in R2_CONDS:
        rows = one_pass(R / "eval-fs1-r2" / c / "runs" / "T", gn)
        for x in rows:
            x["ends"] = x["asked"] <= ZERO_MAX_M
        risk = first_stop(rows)
        first, later = [x for x in risk if x["ends"]], [x for x in risk if x["q"]]
        y = [x["ends"] for x in later]
        marks = {"nearer_source": [-x["dist"] for x in later], "more_steps": [x["step"] for x in later],
                 "further_driven": [x["driven"] for x in later], "further_off_route": [x["off"] for x in later],
                 "held_up_just_before": [float(x["held_before"]) for x in later]}
        r2[c] = {"episodes": len({x["ep"] for x in rows}), "queries": len(rows), "ends": sum(x["ends"] for x in rows),
                 "first_ending_block": {"episodes": len(first), "driven_m": EL.quant(x["driven"] for x in first),
                                       "source_m": EL.quant(x["dist"] for x in first), "source_in_sight": sum(x["los"] for x in first)},
                 "up_to_the_first_ending_block": split(risk, cuts),
                 "auc_of_the_first_ending_block_among_later_queries": {k: round(auc(y, v), 3) for k, v in marks.items()}}
    rep["eval-fs1-r2, wrong statistics"] = r2
    return rep


def premature(own: bool, share: float, left_m: float) -> bool:
    return own and share < 0.5 and left_m > NEAR_M


def padded_share(frames) -> float:
    n = np.maximum(np.round(np.asarray(list(frames), float)), 1).astype(int)
    return float(sum(np.clip(HORIZON - np.arange(k), 0, HORIZON).sum() for k in n) / (HORIZON * n.sum()))


def bars(R: Path, gn_train: Path, gn_dev: Path) -> dict:
    gt, gd = TT.gn_matrix_rows(gn_train), TT.gn_matrix_rows(gn_dev)
    dev = {e: TT.raster_length(gd[e]) for e in EL.ids_of(R / "evalfs1-inputs" / "dev_set_ids.txt")}
    train = ends(R, EL.ids_of(R / "train-split-v2-h20" / "train_ids.txt"))
    held = EL.ids_of(R / "train-split-v2-h20" / "heldout_ids.txt")
    rate = float(np.median([x["n"] / TT.raster_length(gt[x["id"]]) for x in train]))
    rng, passes = np.random.default_rng(0), {}
    for name, d in EL.PASSES.items():
        _, per = EL.rollouts(R / d, dev)
        p = np.array([premature(e["stop"] in OWN, e["driven"] / e["route"], e["left_m"]) for e in per.values()])
        draws = [int(p[rng.integers(0, len(p), len(p))].sum()) for _ in range(10000)]
        passes[name] = {"episodes": len(p), "own_stops": sum(e["stop"] in OWN for e in per.values()), "premature": int(p.sum()),
                        "route_share_driven": EL.quant(e["driven"] / e["route"] for e in per.values()),
                        "resampled_share_with_at_most_3_premature": float(np.mean(np.array(draws) <= 3))}
    longest = sorted(held, key=lambda e: (-TT.raster_length(gt[e]), e))[:30]
    full = mid = 0
    for e in held:
        ext = TT.collector_ext(json.loads((R / "stopd-v1" / "export" / "poses" / f"{e}.json").read_text()))
        for t in range(len(ext)):
            full += EL.chunk_m(TT.nav_actions(ext, t)[:BLOCK]) < EL.STOP_M
            mid += len(ext) - 1 - t >= BLOCK
    return {"premature_means": "own stop before half the route's length was driven, more than 3 m from the goal", "passes": passes,
            "padded_label_share": {"our 377 routes": round(padded_share(x["n"] for x in train), 3),
                                   "all train_seen routes, scaled": round(padded_share(rate * TT.raster_length(r) for r in gt.values() if r), 3),
                                   "development routes, scaled": round(padded_share(rate * m for m in dev.values()), 3)},
            "kept_frames_per_route_m": round(rate, 2),
            "held_out": {"episodes": len(held), "scenes": len({TT.ER.scene_of(e) for e in held}), "starts_with_a_full_stop_block": int(full),
                         "starts_with_a_whole_block_left": int(mid), "longest_30_m": EL.quant(TT.raster_length(gt[e]) for e in longest),
                         "longest_30_scenes": len({TT.ER.scene_of(e) for e in longest})}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--gn-train", type=Path, required=True)
    ap.add_argument("--gn-dev", type=Path, required=True)
    ap.add_argument("--part", choices=("routes", "probe", "loops", "bars"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    rep = {"label": "post hoc, descriptive; no rule and no bar", "part": a.part}
    rep.update(routes(a.results, a.gn_train, a.gn_dev) if a.part == "routes" else
               bars(a.results, a.gn_train, a.gn_dev) if a.part == "bars" else
               probe(a.results) if a.part == "probe" else loops(a.results, a.gn_dev))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
