#!/usr/bin/env python3
"""Stop E's render service: RLR at the agent's pose inside the GN-Bench loop (PLAN.md section 6 "Stop E"). Runs in
Step 2's audio environment (step2audio, Linux x86-64: RLR ships Linux binaries only), one process beside the GN0
client, which sends each frame's listener pose and asks for the window at each query (stope_client.py).

  stope_audio_service.py serve --port P --authkey-file K --scenes-root S --rlr-root R --hrtf H --sound W --log L
  stope_audio_service.py serve-encoder --port P --authkey-file K --e1-model-dir M --gain-file G [--device cuda]
        (the encoder check's midasheng environment: E1 per window, the fixed gain, the 10 bins)
  stope_audio_service.py check-scenes --ids F --scenes-root S --rlr-root R --out J
        (which candidate episodes' scenes build Step 2's mesh; the ear-clipping failure is a scene property)

Per episode, the scene set-up is Step 2's render_audio.render_episode lines 164 to 191 (scene files, the target's
box centre as the source, the mesh without the target's box, one RLR context with Step 2's overrides, one binaural
listener with the MIT KEMAR HRTF), restated here because render_episode reads a whole pose file at once. Each sub-step
is one simulate at the frame's pose and Step 2's get_ir (as render_episode's per-step loop); the clip is stop A's
pre-rolled clip built one sub-step at a time (stope_lib.ClosedLoopClip, equal to stopa_audio.preroll_clip, tested).
The start offset is Step 2's rule, numpy default_rng(seed + order position).integers(N), the order position being the
episode's position in the run's id list. Step 2's config.yaml is used unchanged (its sha256 is checked).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]
S2_SRC = EXPERIMENTS / "2026-11-26-step2-audio-check" / "src"
SHARED = EXPERIMENTS.parent / "src"
for _p in (str(HERE), str(S2_SRC), str(SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stope_lib as L  # noqa: E402
import stopa_audio as A  # noqa: E402  (stop A's window rules: preroll_steps, window_samples)
import step2lib as s2  # noqa: E402


class RLRBackend:
    """The RLR side for one episode at a time (Linux only)."""

    def __init__(self, s2cfg: dict, scenes_root: Path, rlr_root: Path, hrtf: Path):
        import render_audio as ra
        self.cfg, self.scenes_root, self.rlr_root, self.hrtf = s2cfg, Path(scenes_root), Path(rlr_root), Path(hrtf)
        self.lib = ra._lib(self.rlr_root)
        self.ctx = None

    def scene_mesh(self, scene: str, target_ins_id: str):
        import c3lib
        import geometry
        scene_dir = self.scenes_root / scene
        _structure, labels = geometry.load_scene_files(scene_dir)
        entries = [e for e in labels if str(e.get("ins_id")) == str(target_ins_id)]
        corners = c3lib.box_corners(entries[0]) if entries else None
        if corners is None:
            raise RuntimeError(f"{scene}: target box {target_ins_id} not found")
        src = corners.mean(axis=0)
        mat = self.rlr_root / "RLRAudioPropagationPkg/data/mp3d_material_config.json"
        excl = [str(target_ins_id)] if self.cfg["source"]["exclude_target_box_from_mesh"] else []
        mesh = geometry.build_scene_mesh(scene_dir, mat, lambda q: np.asarray(q, dtype=np.float64), exclude_ins_ids=excl)
        return src, mesh, labels

    def open(self, scene: str, target_ins_id: str, eye, forward) -> dict:
        import geometry
        import poses
        import rlr_binding as rlr
        if self.ctx is not None:
            raise RuntimeError("previous episode not closed")
        if self.cfg["rlr"]["materials"]:
            raise RuntimeError("materials on is not implemented (Step 2 uses materials off)")
        t0 = time.perf_counter()
        src, mesh, labels = self.scene_mesh(scene, target_ins_id)
        t_mesh = time.perf_counter() - t0
        t0 = time.perf_counter()
        ctx = rlr.RLRContext(self.lib, dict(self.cfg["rlr"]["overrides"]), log=lambda *x: None)
        ctx.add_mesh_object(mesh.vertices, mesh.faces, None)
        self.si = ctx.add_source(src)
        self.li = ctx.add_listener("binaural", list(eye), poses.listener_quat_from_forward(list(forward), ctx.config_used))
        ctx.set_listener_hrtf(self.li, self.hrtf)
        self.ctx, self.src = ctx, src
        return {"source_gs": src.tolist(), "t_mesh_s": t_mesh, "t_context_s": time.perf_counter() - t0,
                "source_inside_other_boxes": geometry.boxes_containing(src, labels, [str(target_ins_id)])}

    def ir(self, eye, forward):
        import poses
        self.ctx.set_listener_pose(self.li, list(eye), poses.listener_quat_from_forward(list(forward), self.ctx.config_used))
        t = self.ctx.simulate()
        return self.ctx.get_ir(self.li, self.si), t

    def los(self, eye) -> bool:
        return not self.ctx.segment_blocked(np.asarray(eye, dtype=np.float64), self.src,
                                            float(self.cfg["direction_check"]["los_end_margin_m"]))

    def close(self) -> None:
        if self.ctx is not None:
            self.ctx.close()
        self.ctx = None


class EpisodeAudio:
    """One episode's closed-loop audio: frames in order, sub-steps per frame, the window per query."""

    def __init__(self, backend, s2cfg: dict, ecfg: dict, source: np.ndarray, log=None):
        self.b, self.s2cfg, self.ecfg, self.source, self.log = backend, s2cfg, ecfg, source, log
        sr = int(s2cfg["rlr"]["sample_rate_hz"])
        fps = float(ecfg["clock"]["video_fps"])
        n = sr / fps
        if abs(n - round(n)) > 1e-9:
            raise ValueError("step length is not a whole number of samples")
        self.N, self.sr = int(round(n)), sr
        self.P = A.preroll_steps(float(ecfg["clock"]["window_s"]), fps)
        if self.P != int(ecfg["clock"]["preroll_steps"]):
            raise ValueError(f"pre-roll {self.P} steps, config says {ecfg['clock']['preroll_steps']}")
        self.n_win = A.window_samples(float(ecfg["clock"]["window_s"]), sr)
        self.per_frame = int(ecfg["clock"]["substeps_per_frame"])
        self.C = int(round(float(s2cfg["clips"]["crossfade_s"]) * sr))
        self.eid = None

    def _check_pose(self, eye, forward):
        eye = np.asarray(eye, dtype=np.float64).reshape(3)
        fwd = np.asarray(forward, dtype=np.float64).reshape(3)
        h = float(self.s2cfg["poses"]["listener_height_m_expected"])
        if abs(eye[2] - h) > 1e-4:
            raise ValueError(f"{self.eid}: ear height {eye[2]:.5f} m, expected {h} m")
        if math.hypot(fwd[0], fwd[1]) < 1e-9:
            raise ValueError(f"{self.eid}: forward has no horizontal part")
        return eye, fwd

    def _record(self, frame: int, eye, fwd, sims) -> dict:
        d = s2.source_direction(eye, fwd, self.b.src)
        rec = {"episode_id": self.eid, "frame": frame, "substeps": len(sims), "simulate_s": sims,
               "los": bool(self.b.los(eye)), "azimuth_deg": d["azimuth_deg"], "lateral_deg": d["lateral_deg"],
               "true_side": d["true_side"], "distance_m": d["distance_m"]}
        if self.log is not None:
            self.log.write(json.dumps(rec) + "\n")
            self.log.flush()
        return rec

    def start(self, episode_id: str, scene: str, target_ins_id: str, order_position: int, eye, forward) -> dict:
        if self.eid is not None:
            raise RuntimeError(f"episode {self.eid} still open")
        self.eid = episode_id
        eye, fwd = self._check_pose(eye, forward)
        info = self.b.open(scene, target_ins_id, eye, fwd)
        offset = int(np.random.default_rng(int(self.s2cfg["seed"]) + int(order_position)).integers(self.N))
        self.clip = L.ClosedLoopClip(self.source, s2.step_block, self.N, offset, self.C, self.P, self.n_win)
        t0 = time.perf_counter()
        ir0, t_sim = self.b.ir(eye, fwd)
        self.clip.start(ir0)
        self.frame = 0
        rec = self._record(0, eye, fwd, [t_sim])
        info.update({"start_offset_samples": offset, "preroll_steps": self.P, "step_samples": self.N,
                     "t_first_frame_s": time.perf_counter() - t0, "frame0": rec})
        return info

    def add_frame(self, frame: int, eye, forward) -> dict:
        if self.eid is None:
            raise RuntimeError("no open episode")
        if int(frame) != self.frame + 1:
            raise ValueError(f"{self.eid}: frame {frame} after frame {self.frame}")
        eye, fwd = self._check_pose(eye, forward)
        t0, sims = time.perf_counter(), []
        for _ in range(L.substeps_of_frame(int(frame), self.per_frame)):
            ir, t = self.b.ir(eye, fwd)
            sims.append(t)
            self.clip.add(ir)
        self.frame = int(frame)
        rec = self._record(self.frame, eye, fwd, sims)
        rec["t_frame_s"] = time.perf_counter() - t0
        return rec

    def window(self, frame: int) -> dict:
        if int(frame) != self.frame:
            raise ValueError(f"{self.eid}: window asked at frame {frame}, last rendered frame {self.frame}")
        want = L.last_substep_of_frame(self.frame, self.per_frame)
        if self.clip.substeps != want + 1:
            raise RuntimeError(f"{self.eid}: {self.clip.substeps} sub-steps rendered, frame {self.frame} needs {want + 1}")
        w = self.clip.window(self.n_win)
        return {"window": w, "sha256": L.array_sha256(w), "frame": self.frame, "substep": want, "sr": self.sr}

    def end(self) -> dict:
        eid, self.eid = self.eid, None
        self.b.close()
        return {"closed": eid}


def load_step2(cfg_path: Path, want_sha: str) -> dict:
    import yaml
    if s2.sha256_file(cfg_path) != want_sha:
        raise SystemExit(f"REFUSED: {cfg_path} sha256 differs from config-stope.yaml")
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def cmd_serve(a) -> int:
    import render_audio as ra
    import rlr_binding as rlr
    import stope_ipc as ipc
    ecfg = load_config(a.config)
    s2cfg = load_step2((HERE.parent / ecfg["audio"]["step2_config"]).resolve(), ecfg["audio"]["step2_config_sha256"])
    hashes = {"library": s2.sha256_file(a.rlr_root / "RLRAudioPropagationPkg/libs/linux/x64/libRLRAudioPropagation.so"),
              "hrtf": s2.sha256_file(a.hrtf), "sound_wav": s2.sha256_file(a.sound)}
    want = {"library": s2cfg["pins"]["rlr_library_sha256"], "hrtf": s2cfg["rlr"]["hrtf"]["sha256"],
            "sound_wav": s2cfg["sound"]["wav_sha256"]}
    bad = {k: (hashes[k], want[k]) for k in hashes if hashes[k] != want[k]}
    if bad:
        raise SystemExit(f"REFUSED: sha256 mismatch {bad}")
    if rlr.struct_sizes() != rlr.EXPECTED_SIZES:
        raise SystemExit(f"REFUSED: ctypes struct sizes {rlr.struct_sizes()}")
    sr = int(s2cfg["rlr"]["sample_rate_hz"])
    source, src_info = ra.load_source(a.sound, sr, float(s2cfg["sound"]["loudness"]["target_dbfs"]))
    pf = ra.preflight(s2cfg, a.rlr_root, a.hrtf)
    if not pf["pass"]:
        raise SystemExit("REFUSED: Step 2's free-field preflight failed (side sign wrong)")
    log = open(a.log, "a", encoding="utf-8", buffering=1)
    ep = EpisodeAudio(RLRBackend(s2cfg, a.scenes_root, a.rlr_root, a.hrtf), s2cfg, ecfg, source, log)

    def handler(op, args):
        if op == "start":
            return ep.start(**args)
        if op == "frame":
            return ep.add_frame(**args)
        if op == "window":
            return ep.window(**args)
        if op == "end":
            return ep.end()
        if op == "hello":
            return {"service": "render", "source": src_info, "preflight": pf["pass"], "hashes": hashes,
                    "pid": os.getpid()}
        raise ValueError(f"unknown op {op!r}")

    ipc.serve(handler, a.port, ipc.read_authkey(a.authkey_file), say=lambda m: print(f"[stope render] {m}", flush=True),
              ready_file=a.ready_file)
    return 0


def cmd_check_scenes(a) -> int:
    """Which candidate ids' scenes build Step 2's mesh (geometry.build_scene_mesh, the whole scene, no box left out:
    the ear-clipping failure Step 2 and stop D met comes from the scene's polygons, not from the target box). The
    target box itself is checked when the episode starts (RLRBackend.scene_mesh). Writes [{episode_id, scene, ok,
    error}] in candidate order; stope_lib.pick_episodes reads it."""
    import geometry
    ecfg = load_config(a.config)
    ids = [x for x in a.ids.read_text(encoding="utf-8").split() if x]
    mat = Path(a.rlr_root) / "RLRAudioPropagationPkg/data/mp3d_material_config.json"
    out, seen = [], {}
    for eid in ids:
        scene = s2.scene_of(eid)
        if scene not in seen:
            try:
                geometry.build_scene_mesh(Path(a.scenes_root) / scene, mat, lambda q: np.asarray(q, dtype=np.float64),
                                          exclude_ins_ids=[])
                seen[scene] = None
            except Exception as exc:  # noqa: BLE001 - recorded; the selection rule reads it
                seen[scene] = repr(exc)
        out.append({"episode_id": eid, "scene": scene, "ok": seen[scene] is None, "error": seen[scene]})
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[check-scenes] {sum(r['ok'] for r in out)} of {len(out)} build; allowed failure text "
          f"{ecfg['episodes']['allowed_failure_text']!r}")
    return 0


class EncoderService:
    """E1 on one window: the fixed gain (S3-6), the encoder check's make_input for the condition's input, E1's T1
    taps (the encoder check's E1Runner, unchanged), S3-5's 10 bins (stop A's bin_frames). Runs in the encoder check's
    midasheng environment."""

    def __init__(self, runner, gain_db: float, acfg: dict, sr: int):
        self.runner, self.g, self.sr = runner, 10.0 ** (float(gain_db) / 20.0), int(sr)
        self.n_tokens, self.fpt, self.nt1 = int(acfg["n_tokens"]), int(acfg["frames_per_token"]), int(acfg["t1_frames"])

    def tokens(self, window, condition: str) -> dict:
        import features as F
        inp, present = L.condition_input(condition)
        w = np.asarray(window, dtype=np.float32)
        t0 = time.perf_counter()
        x = F.make_input(w * self.g, inp)                       # stop D's cmd_features: make_input(w * g, input)
        o = self.runner.run([x], self.sr)[0]
        if o["t1"].shape[0] != self.nt1:
            raise RuntimeError(f"T1 has {o['t1'].shape[0]} frames, config says {self.nt1}")
        tok = A.bin_frames(o["t1"], self.n_tokens, self.fpt).astype(np.float32)
        return {"tokens": tok, "present": float(present), "sha256": L.array_sha256(tok), "input": inp,
                "window_sha256": L.array_sha256(w), "t_encode_s": time.perf_counter() - t0}


def cmd_serve_encoder(a) -> int:
    import stope_ipc as ipc
    ecfg = load_config(a.config)
    import stopa_common as SC
    acfg = SC.load_config(HERE.parent / ecfg["server"]["stopa_config"])["audio"]
    X_SRC = EXPERIMENTS / "2026-12-03-encoder-check" / "src"
    sys.path.insert(0, str(X_SRC))
    import yaml
    import torch
    import run_features as rf
    xp = (HERE.parent / ecfg["audio"]["encoder_check_config"]).resolve()
    if s2.sha256_file(xp) != ecfg["audio"]["encoder_check_config_sha256"]:
        raise SystemExit("REFUSED: the encoder check's config.yaml sha256 differs from config-stope.yaml")
    if s2.sha256_file(a.gain_file) != ecfg["audio"]["gain_file_sha256"]:
        raise SystemExit(f"REFUSED: {a.gain_file} sha256 differs from config-stope.yaml audio.gain_file_sha256")
    gain = json.loads(Path(a.gain_file).read_text(encoding="utf-8"))
    if float(gain["gain_db"]) != float(ecfg["audio"]["gain_db"]):
        raise SystemExit(f"REFUSED: {a.gain_file} gain_db {gain['gain_db']} differs from config-stope.yaml")
    runner = rf.E1Runner(yaml.safe_load(xp.read_text(encoding="utf-8")), Path(a.e1_model_dir), a.device)
    svc = EncoderService(runner, float(gain["gain_db"]), acfg, int(ecfg["audio"]["sample_rate_hz"]))

    def handler(op, args):
        if op == "tokens":
            with torch.inference_mode():
                return svc.tokens(**args)
        if op == "hello":
            return {"service": "encoder", "e1": runner.meta(), "gain_db": float(gain["gain_db"]), "pid": os.getpid(),
                    "device": str(a.device)}
        raise ValueError(f"unknown op {op!r}")

    ipc.serve(handler, a.port, ipc.read_authkey(a.authkey_file), say=lambda m: print(f"[stope encoder] {m}", flush=True),
              ready_file=a.ready_file)
    return 0


def load_config(path=None, allow_pending: bool = False) -> dict:
    """config-stope.yaml; machine commands refuse while a value is 'pending' or plan_confirmed holds no date."""
    import stopa_common as SC
    import yaml
    p = Path(path) if path else HERE.parent / "config-stope.yaml"
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not allow_pending:
        if not SC.confirmed_date(cfg.get("plan_confirmed")):
            raise SystemExit(f"{p}: plan_confirmed is not a date (the stop E amendment is not confirmed)")
        pend = SC.pending_values(cfg)
        if pend:
            raise SystemExit(f"{p}: values still pending: {pend}")
    cfg["_path"] = str(p)
    return cfg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("serve")
    for k in ("--authkey-file", "--scenes-root", "--rlr-root", "--hrtf", "--sound", "--log"):
        p.add_argument(k, type=Path, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--ready-file", type=Path, default=None)
    p = sub.add_parser("serve-encoder")
    for k in ("--authkey-file", "--e1-model-dir", "--gain-file"):
        p.add_argument(k, type=Path, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--ready-file", type=Path, default=None)
    p = sub.add_parser("check-scenes")
    for k in ("--ids", "--scenes-root", "--rlr-root", "--out"):
        p.add_argument(k, type=Path, required=True)
    a = ap.parse_args(argv)
    return {"serve": cmd_serve, "serve-encoder": cmd_serve_encoder, "check-scenes": cmd_check_scenes}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
