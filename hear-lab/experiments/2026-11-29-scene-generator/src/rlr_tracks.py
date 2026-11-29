"""Everything that calls the RLR library for the scene generator (Linux x64 only). One RLR context per track: the
scene mesh (materials off, default material on every face), one binaural listener with the MIT KEMAR HRTF at the
fixed listener pose, one source moved along the track; one impulse response per position.

Sources are rendered one track at a time and mixed afterwards (sound propagation is linear, so a mixture is the sum
of the sources rendered alone). The source is moved with RLRA_SetSourcePosition on the same source index (bound in
hear-lab/src/rlr_binding.py; RLRContext has no method for it, so it is called here on ctx.lib with the binding's own
error check), so that temporalCoherence can reuse the previous position's result, as Step 2 does for a moving
listener.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict

import numpy as np

import scenelib as sl

_LIB = None


def library_path(rlr_root: Path) -> Path:
    return Path(rlr_root) / "RLRAudioPropagationPkg/libs/linux/x64/libRLRAudioPropagation.so"


def lib(rlr_root: Path):
    global _LIB
    if _LIB is None:
        import rlr_binding as rlr
        _LIB = rlr.load_library(library_path(rlr_root))
    return _LIB


def set_source_position(ctx, source: int, position) -> None:
    import rlr_binding as rlr
    rlr._check(ctx.lib.RLRA_SetSourcePosition(ctx.ctx, source, rlr._f3(position)), "RLRA_SetSourcePosition")


def render_track(rlr_root: Path, overrides: dict, hrtf: Path, vertices, faces, eye, fwd, positions: np.ndarray,
                 los_end_margin_m: float) -> dict:
    """Impulse responses (one per position, each (2, L) float32), the engine's line of sight per position
    (RLRA_TraceRayAnyHit after the simulation, Step 2's rule), all-zero flags and timings."""
    import poses
    import rlr_binding as rlr

    t0 = time.perf_counter()
    ctx = rlr.RLRContext(lib(rlr_root), dict(overrides), log=lambda *x: None)
    try:
        ctx.add_mesh_object(vertices, faces, None)
        si = ctx.add_source(positions[0])
        li = ctx.add_listener("binaural", eye, poses.listener_quat_from_forward(fwd, ctx.config_used))
        ctx.set_listener_hrtf(li, hrtf)
        t_setup = time.perf_counter() - t0
        irs, los, zero, sim = [], [], [], []
        for k, p in enumerate(positions):
            if k:
                set_source_position(ctx, si, p)
            sim.append(ctx.simulate())
            ir = ctx.get_ir(li, si)
            irs.append(ir)
            zero.append(bool(ir.size == 0 or float(np.abs(ir).max()) == 0.0))
            los.append(not ctx.segment_blocked(eye, p, float(los_end_margin_m)))
        config_used = ctx.config_used
    finally:
        ctx.close()
    return {"irs": irs, "los_engine": np.array(los), "all_zero": np.array(zero), "simulate_s": sim,
            "setup_s": t_setup, "total_s": time.perf_counter() - t0, "config_used": config_used}


def preflight(rlr_root: Path, overrides: dict, hrtf: Path, pf: dict, dc: dict, sr: float) -> dict:
    """Free field (no mesh), direct sound only, the real library and HRTF. For each heading, one source starts 2 m
    to the listener's left (pf source_toward_front_deg toward the front, as Step 2's amended preflight) and is then
    MOVED with RLRA_SetSourcePosition to the mirror point on the right, in the same context: the interaural time
    difference must say left, then right. This checks the side sign and that moving a source takes effect."""
    import poses
    import rlr_binding as rlr
    import step2lib as s2

    ov = dict(overrides, indirect=False)
    res = {"overrides": ov, "cases": []}
    eye = np.array([0.0, 0.0, 1.3])
    tf = math.radians(float(pf["source_toward_front_deg"]))
    for h in pf["headings_deg"]:
        fwd = sl.heading_forward(h)
        _f, left, _r, _u = s2.listener_axes(fwd)
        with rlr.RLRContext(lib(rlr_root), ov, log=lambda *x: None) as ctx:
            res["config_used"] = ctx.config_used
            src_l = eye + float(pf["distance_m"]) * (math.cos(tf) * left + math.sin(tf) * fwd)
            src_r = eye + float(pf["distance_m"]) * (-math.cos(tf) * left + math.sin(tf) * fwd)
            si = ctx.add_source(src_l)
            li = ctx.add_listener("binaural", eye, poses.listener_quat_from_forward(fwd, ctx.config_used))
            ctx.set_listener_hrtf(li, hrtf)
            for name, src in (("left", src_l), ("right_after_move", src_r)):
                if name != "left":
                    set_source_position(ctx, si, src)
                ctx.simulate()
                ir = ctx.get_ir(li, si)
                d = s2.source_direction(eye, fwd, src)
                e = s2.estimate_itd(ir, sr, dc["onset_rel"], dc["window_pre_ms"], dc["window_post_ms"], dc["max_lag_ms"])
                res["cases"].append({"heading_deg": h, "source": name, "true_side": d["true_side"],
                                     "azimuth_deg": d["azimuth_deg"], "itd_ms": e["itd_ms"], "ild_db": e["ild_db"],
                                     "cue_side": e["cue_side"], "pass": e["cue_side"] == d["true_side"]})
    res["pass"] = all(c["pass"] for c in res["cases"])
    return res
