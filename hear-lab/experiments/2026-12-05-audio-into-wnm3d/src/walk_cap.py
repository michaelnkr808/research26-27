"""The capped walk (PLAN amendments 2026-12-25 "heading after 2 m", item 3, and 2026-12-26 "the source beside or behind", item 7): an episode ends
once 2 m are walked, or when the actions of its 8th query are carried out. Ours; standard library and numpy only, because it runs in GN0's environment.

RemoteNavAgent.act is wrapped inside stop E's own wrapper (stope_client_hook/sitecustomize.py arms this first), so the frame that reaches 2 m is rendered
and logged before the episode ends. The end is the release's own STOP action with a reason of ours; no other step is changed and no driving is forced.
GN0's stall recovery backs a stuck robot up by itself; those metres are not walked ones (PLAN note 2026-12-26 "backing up is not walking").
"""
from __future__ import annotations

import sys

import numpy as np

DISTANCE_M = 2.0
MAX_QUERIES = 8
WALKED, QUERIED = "cap_walked_2_m", "cap_8_queries"
STOP = 0
_TAG = "walk cap"


def walked(eyes, recovery=()):
    """The distance walked at every frame; recovery: the frames from which a stall recovery moved the robot, whose steps do not count."""
    step = np.linalg.norm(np.diff(np.asarray(eyes, dtype=np.float64)[:, :2], axis=0), axis=1)
    step[[k for k in recovery if k < len(step)]] = 0.0
    return np.concatenate([[0.0], np.cumsum(step)])


def frame_at(eyes, distance_m: float, recovery=()):
    """Index of the first frame at or beyond the walked distance, or None."""
    s = walked(eyes, recovery)
    return int(np.searchsorted(s, distance_m)) if s[-1] >= distance_m else None


class Cap:
    """Follows the session's frames and says when the walk is over."""

    def __init__(self, session):
        self.session, self.eyes, self.backed, self.given = session, [], [], session.add_frame
        session.add_frame = self.add_frame

    def add_frame(self, agent, sim, recovery=False):
        out = self.given(agent, sim, recovery=recovery)
        if self.session.frame == 0:
            self.eyes, self.backed = [], []
        if recovery:
            self.backed.append(self.session.frame)
        self.eyes.append([float(x) for x in self.session.eye])
        return out

    def reached(self, agent):
        if len(self.eyes) != self.session.frame + 1:
            raise RuntimeError(f"{len(self.eyes)} places followed, the session is at frame {self.session.frame}")
        if frame_at(self.eyes, DISTANCE_M, self.backed) is not None:
            return WALKED
        if agent.query_count > MAX_QUERIES:
            raise RuntimeError(f"query {agent.query_count} of an episode capped at {MAX_QUERIES}")
        if agent.query_count == MAX_QUERIES and not agent.pending_actions:
            return QUERIED
        return None


def wrap_agent(module, cap: Cap) -> None:
    A = module.RemoteNavAgent
    o_act = A.act

    def act(self, observations, info):
        reason = cap.reached(self)
        if reason is None:
            return o_act(self, observations, info)
        self.pending_actions, self.pending_action_metadata = [], []
        self.episode_stop_reason = reason
        return {"action": STOP}

    A.act = act
    sys.stderr.write(f"[{_TAG}] episodes end at {DISTANCE_M} m or after query {MAX_QUERIES}\n")


def install(session) -> Cap:
    import stope_importhook as ih
    cap = Cap(session)
    ih.arm({"gn0.agents.remote": lambda module: wrap_agent(module, cap)}, _TAG)
    return cap
