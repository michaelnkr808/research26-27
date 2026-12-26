"""Stop E, the GN0 side (the released remote evaluation client, GN0 c927781, in the bae environment): the agent's pose at
every frame goes to the render service, and every inference request carries the tokens of the window that ends at the
current frame (PLAN.md section 6 "Stop E"). Loaded by stope_client_hook/sitecustomize.py; no GN0 or GN-Bench file is
edited. Ours.

What is wrapped (each only adds; the released call runs unchanged, with the same arguments):
- GN_Bench.Env.reset: keeps the environment (for the episode's target box) and, once, wraps the simulator's
  module-level render_camera_gsplat to keep the eye and look-at target the renderer receives (Step 2's export_poses.py
  records the listener pose the same way);
- gn0.agents.remote.RemoteNavAgent.reset: ends the previous episode's audio, starts the new episode's bookkeeping;
- RemoteNavAgent.act and make_stall_recovery_action: when the observation holds an image (the same condition under
  which the release records the frame, _record_rgb), the pose of that image goes to the render service (frame 0: the
  episode's start and pre-roll; later frames: three 0.1 s sub-steps each);
- gn0.remote.client.RemoteNavClient.request: for an "infer" request only, the window of the current frame is taken
  from the render service, encoded by the encoder service, and the tokens are added to the request under stope.* keys
  (stope_lib.wire_payload). One client row per query (stope_client_queries.jsonl). With an evaluation config that has
  a features block (config-eval.yaml), the encoder's raw ref/ild_ipd features of the same window go along with their
  hash (stope.audio_feats, stope.feats_sha256) and the row records feats_sha256 and t_ref_s.
Any failure raises, so the client stops; nothing is sent without audio once the hook is on.

Environment (RUN-stope.md sets it): STOPE_CONFIG, STOPE_RUN_DIR (logs), STOPE_AUTHKEY, STOPE_RENDER_PORT,
STOPE_ENCODER_PORT, STOPE_CONDITION (intact), RUNG1_EPISODE_IDS (Step 1's filter, also the order positions), STOPE_ORDER_IDS
(a resumed capped pass: the whole list, so that an episode keeps its order position and with it its sound's start).
"""
from __future__ import annotations

import atexit
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import stope_ipc as ipc
import stope_lib as L

_TAG = "stope client"


def _say(msg: str) -> None:
    sys.stderr.write(f"[{_TAG}] {msg}\n")
    sys.stderr.flush()


def renderer_pose(calls, tol: float = 1e-9):
    """The listener pose of a frame from the renderer calls since the previous frame: at least one, all with the same
    eye and target (a frame rendered once, or several sensors at one pose). Returns (eye, forward, n_calls)."""
    if not calls:
        raise RuntimeError("no renderer call since the previous frame")
    e0, t0 = np.asarray(calls[-1][0], dtype=np.float64), np.asarray(calls[-1][1], dtype=np.float64)
    for e, t in calls:
        if np.abs(np.asarray(e) - e0).max() > tol or np.abs(np.asarray(t) - t0).max() > tol:
            raise RuntimeError(f"renderer calls since the previous frame differ in pose ({len(calls)} calls)")
    return e0, t0 - e0, len(calls)


def pose_from_state(position, rotation_xyzw, to_gs):
    """Step 2's export_poses.frame_records rule: forward = the rotation applied to +x, eye and target mapped to GS."""
    from scipy.spatial.transform import Rotation as R
    p = np.asarray(position, dtype=np.float64).reshape(3)
    fwd_w = R.from_quat(np.asarray(rotation_xyzw, dtype=np.float64).reshape(4)).apply(np.array([1.0, 0.0, 0.0]))
    eye = np.asarray(to_gs(p.astype(np.float32)), dtype=np.float64)
    tgt = np.asarray(to_gs((p + fwd_w).astype(np.float32)), dtype=np.float64)
    return eye, tgt - eye


class Session:
    """The bookkeeping of one client process. render and encoder are objects with call(op, **args) (ServiceClient on
    the machine; the Mac tests pass fakes)."""

    def __init__(self, render, encoder, ids, condition: str, out_dir, cross_check_tol_m: float,
                 features: bool = False, order=None):
        self.render, self.encoder = render, encoder
        self.order = list(order) if order is not None else list(ids)
        self.features = bool(features)     # the evaluation config's features block: the second stream on every query
        self.ids = list(ids)
        self.condition = condition
        L.condition_input(condition)
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.q_log = open(self.out / "stope_client_queries.jsonl", "a", encoding="utf-8", buffering=1)
        self.f_log = open(self.out / "stope_client_frames.jsonl", "a", encoding="utf-8", buffering=1)
        self.e_log = open(self.out / "stope_client_episodes.jsonl", "a", encoding="utf-8", buffering=1)
        self.tol = float(cross_check_tol_m)
        self.env = None
        self.gmod = None
        self.calls = []
        self.agent = None
        self.eid = None

    # ------------------------------------------------------------------ renderer and environment
    def record_call(self, gs_pos, gs_target) -> None:
        self.calls.append((np.asarray(gs_pos, dtype=np.float64).copy(), np.asarray(gs_target, dtype=np.float64).copy()))

    def on_env_reset(self, env) -> None:
        self.env = env

    # ------------------------------------------------------------------ episodes
    def start_episode(self, agent) -> None:
        self.end_episode("next episode")
        ep = self.env.current_episode
        ref = Path(ep.ref_json)
        eid = f"{ref.parent.name}_{ref.stem}"
        if eid != agent.episode_id:
            raise RuntimeError(f"environment episode {eid} differs from the agent's {agent.episode_id}")
        if eid not in self.ids:
            raise RuntimeError(f"{eid} is not in the run's id list")
        self.eid, self.agent = eid, agent
        self.scene, self.target = ref.parent.name, str(ep.label_info["ins_id"])
        self.order_position = self.order.index(eid)
        self.eye = None
        self.frame, self.since, self.query = -1, 0, 0
        self.t_episode = time.time()
        self.calls = []   # the start frame's render happens in Env.reset, before the agent's reset: kept by the caller

    def end_episode(self, why: str) -> None:
        if self.eid is None:
            return
        rec = {"episode_id": self.eid, "frames": self.frame + 1, "queries": self.query, "ended_by": why,
               "wall_s": time.time() - self.t_episode}
        self.render.call("end")
        self.e_log.write(json.dumps(rec) + "\n")
        self.eid = None

    def add_frame(self, agent, sim, recovery: bool = False) -> dict:
        if self.eid is None or agent is not self.agent:
            raise RuntimeError("frame outside an episode")
        eye, fwd, n_calls = renderer_pose(self.calls)
        self.calls = []
        diff = None
        if self.gmod is not None and sim is not None:
            st = sim.get_agent_state()
            e2, f2 = pose_from_state(st.position, st.rotation,
                                     lambda p: self.gmod.transform_from_world_to_GS(p, sim.affine, sim.meta))
            diff = max(float(np.abs(e2 - eye).max()), float(np.abs(f2 - fwd).max()))
            if diff > self.tol:
                raise RuntimeError(f"{self.eid}: renderer pose differs from the agent state by {diff:.2e} (tolerance {self.tol})")
        self.frame += 1
        self.eye = eye
        t0 = time.perf_counter()
        if self.frame == 0:
            r = self.render.call("start", episode_id=self.eid, scene=self.scene, target_ins_id=self.target,
                                 order_position=self.order_position, eye=eye.tolist(), forward=fwd.tolist())
        else:
            r = self.render.call("frame", frame=self.frame, eye=eye.tolist(), forward=fwd.tolist())
        self.since += 1
        row = {"episode_id": self.eid, "frame": self.frame, "step_idx": int(agent.step_idx), "renderer_calls": n_calls,
               "pose_cross_check_m": diff, "t_render_s": time.perf_counter() - t0, "eye": eye.tolist(),
               "forward": fwd.tolist(), "recovery": bool(recovery)}
        self.f_log.write(json.dumps(row) + "\n")
        return r

    def audio_for_query(self) -> tuple:
        """The wire keys for the current query and the client row (written after the reply)."""
        agent = self.agent
        t0 = time.perf_counter()
        w = self.render.call("window", frame=self.frame)
        t1 = time.perf_counter()
        enc = self.encoder.call("tokens", window=w["window"], condition=self.condition)
        t2 = time.perf_counter()
        if enc["window_sha256"] != w["sha256"]:
            raise RuntimeError("the encoder received another window than the render service sent")
        if self.features != ("feats" in enc):
            raise RuntimeError(f"features configured {self.features}, the encoder sent features {'feats' in enc}")
        wire = L.wire_payload(enc["tokens"], enc["present"], self.query, self.frame,
                              feats=enc["feats"] if self.features else None)
        if wire[L.WIRE_SHA] != enc["sha256"]:
            raise RuntimeError("token hash changed between the encoder and the request")
        if self.features and wire[L.WIRE_FEATS_SHA] != enc["feats_sha256"]:
            raise RuntimeError("features hash changed between the encoder and the request")
        n_video = len(agent.frames_since_query)
        row = {"episode_id": self.eid, "query_index": self.query, "frame_index": self.frame,
               "step_idx": int(agent.step_idx), "frame_is_step": int(agent.step_idx) == self.frame,
               "video_frames_since_query": n_video, "audio_frames_since_query": self.since,
               "frames_match": n_video == self.since, "substep": w["substep"], "window_sha256": w["sha256"],
               "tokens_sha256": enc["sha256"], "condition": self.condition, "present": enc["present"],
               "t_window_s": t1 - t0, "t_encode_call_s": t2 - t1, "t_encode_s": enc["t_encode_s"]}
        if self.features:
            row.update({"feats_sha256": enc["feats_sha256"], "t_ref_s": enc["t_ref_s"]})
        return wire, row

    def close(self) -> None:
        for f in (self.q_log, self.f_log, self.e_log):
            f.close()

    def after_reply(self, row: dict, t_request_s: float) -> None:
        row["t_request_s"] = t_request_s
        self.q_log.write(json.dumps(row) + "\n")
        self.query += 1
        self.since = 0


def install(session: Session):
    """Arm the import hook for the three modules (stope_client_hook/sitecustomize.py calls this)."""
    import stope_importhook as ih

    def on_gn_bench(module):
        Env = module.Env
        orig = Env.reset

        def reset(self, *a, **k):
            if session.gmod is None:
                from GN_Bench.sims.GN_Bench_simulator import GN_Bench_simulator as gsim
                orig_render = gsim.render_camera_gsplat

                def render_camera_gsplat(gaussians, gs_pos, gs_target, *ra, **rk):
                    session.record_call(gs_pos, gs_target)
                    return orig_render(gaussians, gs_pos, gs_target, *ra, **rk)

                gsim.render_camera_gsplat = render_camera_gsplat
                session.gmod = gsim
                _say("renderer wrapped")
            session.calls = []
            out = orig(self, *a, **k)
            session.on_env_reset(self)
            return out

        Env.reset = reset
        _say("GN_Bench.Env.reset wrapped")

    def on_agent(module):
        A = module.RemoteNavAgent
        o_reset, o_act, o_stall = A.reset, A.act, A.make_stall_recovery_action

        def reset(self, episode_ref, sim=None):
            calls = list(session.calls)          # the start frame's render (Env.reset), kept across the agent reset
            out = o_reset(self, episode_ref, sim)
            session.start_episode(self)
            session.calls = calls
            return out

        def act(self, observations, info):
            if observations.get("rgb") is not None:
                session.add_frame(self, observations.get("sim"))
            return o_act(self, observations, info)

        def make_stall_recovery_action(self, observations, sim, distance):
            if observations.get("rgb") is not None:
                session.add_frame(self, sim, recovery=True)
            return o_stall(self, observations, sim, distance)

        A.reset, A.act, A.make_stall_recovery_action = reset, act, make_stall_recovery_action
        _say("RemoteNavAgent.reset, act, make_stall_recovery_action wrapped")

    def on_client(module):
        C = module.RemoteNavClient
        o_request = C.request

        def request(self, payload):
            if payload.get("endpoint") != "infer":
                return o_request(self, payload)
            wire, row = session.audio_for_query()
            if any(k in payload for k in wire):
                raise RuntimeError("the request already holds stope keys")
            payload = dict(payload)
            payload.update(wire)
            t0 = time.perf_counter()
            out = o_request(self, payload)
            session.after_reply(row, time.perf_counter() - t0)
            return out

        C.request = request
        _say("RemoteNavClient.request wrapped")

    atexit.register(lambda: session.end_episode("process exit") if session.eid is not None else None)
    return ih.arm({"GN_Bench": on_gn_bench, "gn0.agents.remote": on_agent, "gn0.remote.client": on_client}, _TAG)


def session_from_env() -> Session:
    import stopa_common as SC
    cfg_path = os.environ["STOPE_CONFIG"]
    import yaml
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    if not SC.confirmed_date(cfg.get("plan_confirmed")) or SC.pending_values(cfg):
        raise RuntimeError(f"{cfg_path}: not confirmed or values pending")
    key = ipc.read_authkey(os.environ["STOPE_AUTHKEY"])
    wait = float(cfg["services"]["connect_timeout_s"])
    render = ipc.ServiceClient(int(os.environ["STOPE_RENDER_PORT"]), key, wait)
    encoder = ipc.ServiceClient(int(os.environ["STOPE_ENCODER_PORT"]), key, wait)
    ids = [x for x in Path(os.environ["RUNG1_EPISODE_IDS"]).read_text(encoding="utf-8").split() if x]
    order = os.environ.get("STOPE_ORDER_IDS")
    return Session(render, encoder, ids, os.environ.get("STOPE_CONDITION", "intact"), os.environ["STOPE_RUN_DIR"],
                   float(cfg["client"]["pose_cross_check_tol_m"]), features=bool(cfg.get("features")),
                   order=Path(order).read_text(encoding="utf-8").split() if order else None)
