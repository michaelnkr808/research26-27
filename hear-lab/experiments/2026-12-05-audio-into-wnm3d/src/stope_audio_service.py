#!/usr/bin/env python3
"""Stop E's render service: RLR at the agent's pose inside the GN-Bench loop (PLAN.md section 6 "Stop E"). Runs in
Step 2's audio environment (step2audio, Linux x86-64: RLR ships Linux binaries only), one process beside the GN0
client, which sends each frame's listener pose and asks for the window at each query (stope_client.py).

  stope_audio_service.py serve --port P --authkey-file K --scenes-root S --rlr-root R --hrtf H --sound W --log L
  stope_audio_service.py serve-encoder --port P --authkey-file K --e1-model-dir M --gain-file G [--device cuda]
        (the encoder check's midasheng environment: E1 per window, the fixed gain, the 10 bins)
  stope_audio_service.py check-scenes --ids F --scenes-root S --rlr-root R --out J
        (which candidate episodes' scenes build Step 2's mesh; the ear-clipping failure is a scene property)
  stope_audio_service.py [--config config-eval.yaml] check-feats --ids-file F --stopd-run D --out J
        (Mac, real kept data: the encoder service's feature path alone, without E1, on stop D's windows of the
        first id of F, against stop D's kept ild_ipd arrays; PLAN amendment 2026-12-07 A4)

With an evaluation config that has a features block (config-eval.yaml; CODE.md "Training build: closed loop with the
second stream") the encoder service also returns stop D's raw level-and-phase features ref/ild_ipd of the same input,
(10, 192) float32, computed by the functions stop D called (stopd_audio.ref_episode). Without that block (config-stope.yaml)
everything is stop E's.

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
from typing import Optional

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]
S2_SRC = EXPERIMENTS / "2026-11-26-step2-audio-check" / "src"
X_SRC = EXPERIMENTS / "2026-12-03-encoder-check" / "src"
SHARED = EXPERIMENTS.parent / "src"
for _p in (str(HERE), str(S2_SRC), str(SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ear_noise  # noqa: E402
import stope_lib as L  # noqa: E402
import stopa_audio as A  # noqa: E402  (stop A's window rules: preroll_steps, window_samples)
import step2lib as s2  # noqa: E402


class RLRBackend:
    """The RLR side for one episode at a time (Linux only)."""

    def __init__(self, s2cfg: dict, scenes_root: Path, rlr_root: Path, hrtf: Path, mesh_rule=None):
        import render_audio as ra
        if mesh_rule not in (None, "repair"):
            raise ValueError(f"unknown mesh rule {mesh_rule!r}")
        self.mesh_rule = mesh_rule
        self.cfg, self.scenes_root, self.rlr_root, self.hrtf = s2cfg, Path(scenes_root), Path(rlr_root), Path(hrtf)
        self.lib = ra._lib(self.rlr_root)
        self.ctx = None

    def scene_mesh(self, scene: str, target_ins_id: str):
        import c3lib
        import geometry
        scene_dir = self.scenes_root / scene
        structure, labels = geometry.load_scene_files(scene_dir)
        entries = [e for e in labels if str(e.get("ins_id")) == str(target_ins_id)]
        corners = c3lib.box_corners(entries[0]) if entries else None
        if corners is None:
            raise RuntimeError(f"{scene}: target box {target_ins_id} not found")
        src = corners.mean(axis=0)
        mat = self.rlr_root / "RLRAudioPropagationPkg/data/mp3d_material_config.json"
        excl = [str(target_ins_id)] if self.cfg["source"]["exclude_target_box_from_mesh"] else []
        if self.mesh_rule == "repair":
            excl = geometry.repaired_excludes(structure, labels, target_ins_id, src)
        self.boxes_left_out = len(excl)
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
                "mesh_rule": self.mesh_rule or "old", "boxes_left_out": self.boxes_left_out,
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
        self.noise = ecfg["audio"].get("ear_noise_dbfs")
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

    def _record(self, frame: int, eye, fwd, sims, extra=None) -> dict:
        d = s2.source_direction(eye, fwd, self.b.src)
        rec = {"episode_id": self.eid, "frame": frame, "substeps": len(sims), "simulate_s": sims,
               "los": bool(self.b.los(eye)), "azimuth_deg": d["azimuth_deg"], "lateral_deg": d["lateral_deg"],
               "true_side": d["true_side"], "distance_m": d["distance_m"]}
        rec.update(extra or {})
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
        self.hiss = None if self.noise is None else ear_noise.Running(episode_id, float(self.noise), self.n_win)
        rec = self._record(0, eye, fwd, [t_sim], {**{k: info[k] for k in ("mesh_rule", "boxes_left_out") if k in info}, **({} if self.noise is None else {"ear_noise_dbfs": float(self.noise)})})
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
        if self.hiss is not None:
            w = w + self.hiss.window(self.clip.blocks_done * self.N, self.n_win)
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
    ep = EpisodeAudio(RLRBackend(s2cfg, a.scenes_root, a.rlr_root, a.hrtf, ecfg["audio"].get("mesh_rule")), s2cfg, ecfg, source, log)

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


def feature_settings(ecfg: dict, xcfg: dict, acfg: Optional[dict] = None) -> Optional[dict]:
    """The second stream's settings, or None when the evaluation config has no features block (stop E's config).
    The reference's values (sample_rate_hz, n_fft, hop, n_mels) are the encoder check's encoders.ref, read from its
    sha-pinned config.yaml (xcfg), never restated; ref_rate_hz, bin_s and n_bins come from the features block (the
    values of config-stopd.yaml). acfg (the stop A config's audio block, when given) must configure the same features:
    both or neither, the same width and token count (ours: a refusal rather than a model fed a stream it was not
    built for), and the same hiss in the ears (audio.ear_noise_dbfs, absent in both or equal)."""
    if acfg is not None and acfg.get("ear_noise_dbfs") != ecfg["audio"].get("ear_noise_dbfs"):
        raise SystemExit(f"REFUSED: the model was trained with ear_noise_dbfs {acfg.get('ear_noise_dbfs')}, the evaluation config has "
                         f"{ecfg['audio'].get('ear_noise_dbfs')}")
    fc = ecfg.get("features")
    if not fc:
        if acfg is not None and acfg.get("features"):
            raise SystemExit("REFUSED: the stop A config has audio.features, the evaluation config has no features block")
        return None
    if fc.get("tap") != "ild_ipd":
        raise SystemExit(f"REFUSED: features.tap is {fc.get('tap')!r}; only stop D's ild_ipd is built")
    ref = xcfg["encoders"]["ref"]
    fs = {"tap": "ild_ipd", "ref": {k: int(ref[k]) for k in ("sample_rate_hz", "n_fft", "hop", "n_mels")},
          "ref_rate_hz": float(fc["ref_rate_hz"]), "bin_s": float(fc["bin_s"]), "n_bins": int(fc["n_bins"]),
          "dim": int(fc["dim"])}
    if fs["ref_rate_hz"] != fs["ref"]["sample_rate_hz"] / fs["ref"]["hop"]:   # features.frame_rates' rule
        raise SystemExit(f"REFUSED: features.ref_rate_hz {fs['ref_rate_hz']} is not the reference's "
                         f"{fs['ref']['sample_rate_hz']} / {fs['ref']['hop']}")
    if fs["dim"] != 3 * fs["ref"]["n_mels"]:
        raise SystemExit(f"REFUSED: features.dim {fs['dim']} is not 3 x n_mels {fs['ref']['n_mels']} (ILD, cos, sin)")
    if acfg is not None:
        af = acfg.get("features")
        if not af:
            raise SystemExit("REFUSED: the evaluation config has a features block, the stop A config has no audio.features")
        if int(af["dim"]) != fs["dim"] or int(af["n_tokens"]) != fs["n_bins"]:
            raise SystemExit(f"REFUSED: features ({fs['n_bins']}, {fs['dim']}) differ from the stop A config's "
                             f"({af['n_tokens']}, {af['dim']})")
    return fs


def ref_feats(x, sr: int, fs: dict) -> np.ndarray:
    """Stop D's reference route on one input x (= make_input(window x gain, input)), the calls of
    stopd_audio.ref_episode: features.ref_resample_16k to the reference's rate, features.ref_frames with encoders.ref,
    tap ild_ipd, stopd_lib.bin_frames with round(ref_rate_hz x bin_s) frames per bin. The same functions, called, not
    re-implemented. Float32 (n_bins, 192), raw (not standardised: the model standardises, stopa_patch.FeatureProjector)."""
    import features as F
    import stopd_lib as D
    r = fs["ref"]
    fpb = int(round(float(fs["ref_rate_hz"]) * float(fs["bin_s"])))
    fr = F.ref_frames(F.ref_resample_16k(x, int(sr), int(r["sample_rate_hz"])), int(r["n_fft"]), int(r["hop"]),
                      int(r["n_mels"]), int(r["sample_rate_hz"]))
    out = D.bin_frames(fr[fs["tap"]], int(fs["n_bins"]), fpb).astype(np.float32)
    if out.shape != (int(fs["n_bins"]), int(fs["dim"])):
        raise RuntimeError(f"features of shape {out.shape}, expected ({fs['n_bins']}, {fs['dim']})")
    return out


class EncoderService:
    """E1 on one window: the fixed gain (S3-6), the encoder check's make_input for the condition's input, E1's T1
    taps (the encoder check's E1Runner, unchanged), S3-5's 10 bins (stop A's bin_frames). Runs in the encoder check's
    midasheng environment. With feature settings (feature_settings; config-eval.yaml) also stop D's raw ref/ild_ipd
    of the SAME input x (so ears exchanged swaps both streams, A3), timed apart from E1 (t_ref_s)."""

    def __init__(self, runner, gain_db: float, acfg: dict, sr: int, feats: Optional[dict] = None):
        self.runner, self.g, self.sr = runner, 10.0 ** (float(gain_db) / 20.0), int(sr)
        self.n_tokens, self.fpt, self.nt1 = int(acfg["n_tokens"]), int(acfg["frames_per_token"]), int(acfg["t1_frames"])
        self.fs = feats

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
        out = {"tokens": tok, "present": float(present), "sha256": L.array_sha256(tok), "input": inp,
               "window_sha256": L.array_sha256(w), "t_encode_s": time.perf_counter() - t0}
        if self.fs is not None:
            out.update(self._feats(x))
        return out

    def _feats(self, x) -> dict:
        t0 = time.perf_counter()
        f = ref_feats(x, self.sr, self.fs)
        return {"feats": f, "feats_sha256": L.array_sha256(f), "t_ref_s": time.perf_counter() - t0}

    def feats_only(self, window, condition: str) -> dict:
        """The feature path alone, without E1 (check-feats on the Mac): the same input rule and the same _feats as
        tokens()."""
        import features as F
        if self.fs is None:
            raise RuntimeError("no feature settings (the config has no features block)")
        inp, present = L.condition_input(condition)
        w = np.asarray(window, dtype=np.float32)
        x = F.make_input(w * self.g, inp)
        out = self._feats(x)
        out.update({"input": inp, "present": float(present), "window_sha256": L.array_sha256(w)})
        return out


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
    xcfg = yaml.safe_load(xp.read_text(encoding="utf-8"))
    fs = feature_settings(ecfg, xcfg, acfg)                     # None with config-stope.yaml (stop E)
    runner = rf.E1Runner(xcfg, Path(a.e1_model_dir), a.device)
    svc = EncoderService(runner, float(gain["gain_db"]), acfg, int(ecfg["audio"]["sample_rate_hz"]), feats=fs)

    def handler(op, args):
        if op == "tokens":
            with torch.inference_mode():
                return svc.tokens(**args)
        if op == "hello":
            hello = {"service": "encoder", "e1": runner.meta(), "gain_db": float(gain["gain_db"]), "pid": os.getpid(),
                     "device": str(a.device)}
            if fs is not None:
                hello["features"] = fs
            return hello
        raise ValueError(f"unknown op {op!r}")

    ipc.serve(handler, a.port, ipc.read_authkey(a.authkey_file), say=lambda m: print(f"[stope encoder] {m}", flush=True),
              ready_file=a.ready_file)
    return 0


def cmd_check_feats(a) -> int:
    """A4's check on real kept data, on the Mac (not a unit test): the windows of the first id of --ids-file, cut from
    stop D's kept clip as stopd_audio.episode_windows cuts them (windows.jsonl's window_end_sample), each through the
    encoder service's feature path alone (EncoderService.feats_only, no E1) for two_ear (intact) and swapped, against
    stop D's kept ild_ipd__two_ear and ild_ipd__swapped rows. Writes one small JSON report (--out, never overwritten)."""
    import platform
    import scipy
    import yaml
    import stopa_common as SC
    import stopd_audio as SD
    if str(X_SRC) not in sys.path:
        sys.path.insert(0, str(X_SRC))
    cfg_path = a.config or (HERE.parent / "config-eval.yaml")
    ecfg = load_config(cfg_path, allow_pending=True)
    xp = (HERE.parent / ecfg["audio"]["encoder_check_config"]).resolve()
    if s2.sha256_file(xp) != ecfg["audio"]["encoder_check_config_sha256"]:
        raise SystemExit("REFUSED: the encoder check's config.yaml sha256 differs from the evaluation config")
    fs = feature_settings(ecfg, yaml.safe_load(xp.read_text(encoding="utf-8")))
    if fs is None:
        raise SystemExit(f"REFUSED: {cfg_path} has no features block")
    run = Path(a.stopd_run)
    gp = run / "gain.json"
    if s2.sha256_file(gp) != ecfg["audio"]["gain_file_sha256"]:
        raise SystemExit(f"REFUSED: {gp} sha256 differs from audio.gain_file_sha256")
    gain_db = float(json.loads(gp.read_text(encoding="utf-8"))["gain_db"])
    if gain_db != float(ecfg["audio"]["gain_db"]):
        raise SystemExit(f"REFUSED: {gp} gain_db {gain_db} differs from audio.gain_db")
    dcfg_p = HERE.parent / "config-stopd.yaml"                 # stop D's window rule (audio.window_s), read only
    cfgA = yaml.safe_load(dcfg_p.read_text(encoding="utf-8"))["audio"]
    acfg = SC.load_config(HERE.parent / ecfg["server"]["stopa_config"], allow_pending=True)["audio"]
    sr = int(ecfg["audio"]["sample_rate_hz"])
    ids = [x for x in Path(a.ids_file).read_text(encoding="utf-8").split() if x]
    eid = ids[0]
    rows = [r for r in SC.read_jsonl(run / "windows" / "main" / "windows.jsonl") if r["episode_id"] == eid]
    clip_p = run / "windows" / "main" / "clips" / f"{eid}.npy"
    kept_p = run / "features" / "main" / "ref" / f"{eid}.npz"
    if not rows:
        raise SystemExit(f"{eid}: no rows in windows.jsonl")
    wins = SD.episode_windows(np.load(clip_p), rows, cfgA, sr)
    kept = np.load(kept_p)
    svc = EncoderService(None, gain_db, acfg, sr, feats=fs)
    per, t_call, t_ref = {}, [], []
    for inp, cond in (("two_ear", "intact"), ("swapped", "swapped")):
        want = kept[f"ild_ipd__{inp}"]
        if want.shape != (len(wins), fs["n_bins"], fs["dim"]):
            raise SystemExit(f"{kept_p}: ild_ipd__{inp} has shape {want.shape}, {len(wins)} windows")
        diffs, n_eq = [], 0
        for i, w in enumerate(wins):
            t0 = time.perf_counter()
            r = svc.feats_only(w, cond)
            t_call.append(time.perf_counter() - t0)
            t_ref.append(r["t_ref_s"])
            diffs.append(float(np.abs(r["feats"].astype(np.float64) - want[i].astype(np.float64)).max()))
            n_eq += bool(np.array_equal(r["feats"], want[i]))
        per[inp] = {"n_windows": len(wins), "max_abs_diff": max(diffs), "n_bit_identical": n_eq}
    rep = {"what": "PLAN amendment 2026-12-07 A4: the closed-loop encoder service's per-query features "
                   "(stope_audio_service.EncoderService.feats_only, no E1) against stop D's kept ild_ipd",
           "episode_id": eid, "ids_file": str(a.ids_file), "ids_file_sha256": s2.sha256_file(a.ids_file),
           "clip_sha256": s2.sha256_file(clip_p), "kept_sha256": s2.sha256_file(kept_p),
           "config": str(cfg_path), "config_sha256": s2.sha256_file(cfg_path),
           "encoder_check_config_sha256": s2.sha256_file(xp), "config_stopd_sha256": s2.sha256_file(dcfg_p),
           "gain_db": gain_db, "settings": fs, "per_input": per,
           "max_abs_diff": max(p["max_abs_diff"] for p in per.values()),
           "n_calls": len(t_call), "mean_s_per_call": float(np.mean(t_call)), "mean_t_ref_s": float(np.mean(t_ref)),
           "timing_note": "Mac wall time per feats_only call (make_input, resample, ref_frames, bins, hash), one process",
           "env": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                   "machine": platform.machine(), "system": platform.system()},
           "argv": sys.argv, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"[check-feats] {eid}: {len(wins)} windows x 2 inputs; largest |difference| {rep['max_abs_diff']!r} "
          f"(two_ear {per['two_ear']['n_bit_identical']}, swapped {per['swapped']['n_bit_identical']} bit-identical); "
          f"{rep['mean_s_per_call']:.4f} s per call -> {out}")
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
    p = sub.add_parser("check-feats")
    for k in ("--ids-file", "--stopd-run", "--out"):
        p.add_argument(k, type=Path, required=True)
    a = ap.parse_args(argv)
    return {"serve": cmd_serve, "serve-encoder": cmd_serve_encoder, "check-scenes": cmd_check_scenes,
            "check-feats": cmd_check_feats}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
