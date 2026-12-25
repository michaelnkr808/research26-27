"""The DAgger collection, GN0 side (PLAN amendment 2026-12-24, fix (d), item 5): GN0's collector (gn0/collection/dagger.py,
c927781) runs unchanged, and this hook, armed after stope_client.py's, adds three things and removes one. Ours.

- A window is written only at a policy query. GN0's agent also calls its collector at every step in between and at the
  teacher's steps; there the model was given no audio, so those calls are skipped.
- The audio the model was given at that query (T1 tokens and level-and-phase features) is saved beside the window:
  <root>/audio/episode_<index>.npz and one row in <root>/meta/audio_windows.jsonl.
- The collector renders the 32 planned poses through the same renderer whose calls stope_client.py reads as the agent's
  pose. Those calls are taken out of the session again, so the next frame's pose is the agent's.
- The steps the teacher takes itself (after an overridden stop, or when the agent is stuck) are listed in the run folder's
  dagger_teacher_steps.jsonl, by the frame they start at.

Once, early_read_after_min after the start (config-dagger-checks.yaml), the collection is read while it runs: if the
model's own steps are too long (dagger_read.py drive) or no window is written, it ends there with exit 6.
Else collection ends at DAGGER_CAP_MIN minutes after the hook was armed, at the start of a step, with a clean exit; every
window written before that is whole. Environment: DAGGER_ROOT (the client's --dagger-output-root), DAGGER_CAP_MIN.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import stope_lib as L

_TAG = "dagger client"
AUDIO_DIR = "audio"
AUDIO_ROWS = "meta/audio_windows.jsonl"
END_FILE = "collection_end.json"
CHECKS = Path(__file__).resolve().parent.parent / "config-dagger-checks.yaml"
EXIT_BROKEN = 6


def _say(msg: str) -> None:
    sys.stderr.write(f"[{_TAG}] {msg}\n")
    sys.stderr.flush()


class Windows:
    """What the last query was given, and the file it goes to when GN0's collector writes that query's window."""

    def __init__(self, session, root, cap_min: float, clock=time.time):
        if session.condition != "intact":
            raise RuntimeError(f"collection runs with intact audio, the session has {session.condition!r}")
        if not session.features:
            raise RuntimeError("collection needs the second audio stream (the config's features block)")
        import dagger_read
        import stopa_common
        self.reader, self.checks = dagger_read, stopa_common.load_config(CHECKS)
        self.session, self.root, self.clock = session, Path(root), clock
        self.stop_at = clock() + 60.0 * float(cap_min)
        self.cap_min = float(cap_min)
        self.read_at = clock() + 60.0 * float(self.checks["drive"]["early_read_after_min"])
        self.teacher_steps = Path(session.out) / dagger_read.TEACHER_STEPS
        self.teacher_steps.touch()
        self.query = None
        self.written = 0
        self.given = session.audio_for_query
        session.audio_for_query = self.audio_for_query

    def audio_for_query(self) -> tuple:
        self.query = self.given()
        return self.query

    def past_cap(self) -> bool:
        return self.clock() >= self.stop_at

    def teacher_step(self) -> None:
        with open(self.teacher_steps, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"episode_id": self.session.eid, "frame": self.session.frame}) + "\n")

    def early_read(self) -> None:
        if self.read_at is None or self.clock() < self.read_at:
            return
        self.read_at = None
        try:
            says = self.reader.read_drive(self.checks, SimpleNamespace(run=self.session.out))[0]["says"]
            if not self.written:
                raise self.reader.Broken("no window is written")
        except self.reader.Broken as exc:
            self.end(f"the early read: {exc}", EXIT_BROKEN)
        _say(f"the early read passes: {says}, {self.written} windows")

    def end(self, why: str = "cap", code: int = 0) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        rep = {"ended_by": why, "cap_min": self.cap_min, "windows": self.written, "episode_open": self.session.eid is not None}
        (self.root / END_FILE).write_text(json.dumps(rep) + "\n", encoding="utf-8")
        _say(f"the collection ends ({why}; its cap is {self.cap_min:g} min): {self.written} windows written")
        raise SystemExit(code)

    def at_step(self, agent, collect) -> None:
        """One call of the agent's _collect_dagger_after_action; collect() is the released call."""
        query, self.query = self.query, None
        if query is None:
            return
        collector = agent.dagger_collector
        if collector is None:
            raise RuntimeError("the client was started without --dagger")
        if Path(collector.output_root).resolve() != self.root.resolve():
            raise RuntimeError(f"the collector writes to {collector.output_root}, DAGGER_ROOT is {self.root}")
        calls, released = list(self.session.calls), collector.collect

        def collect_and_keep(**k):
            path = released(**k)
            if path is not None:
                self.save(Path(path), k, *query)
            return path

        collector.collect = collect_and_keep
        try:
            collect()
        finally:
            del collector.collect
            self.session.calls = calls

    def save(self, parquet: Path, k: dict, wire: dict, row: dict) -> None:
        index = int(re.fullmatch(r"episode_(\d+)", parquet.stem)[1])
        if (k["episode_id"], int(k["query_step"])) != (row["episode_id"], row["step_idx"]):
            raise RuntimeError(f"window {index} is of {k['episode_id']} step {k['query_step']}, the audio of "
                               f"{row['episode_id']} step {row['step_idx']}")
        if float(wire[L.WIRE_PRESENT]) != 1.0:
            raise RuntimeError(f"window {index}: the audio is marked absent")
        out = self.root / AUDIO_DIR / f"{parquet.stem}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, tokens=wire[L.WIRE_TOKENS], feats=wire[L.WIRE_FEATS])
        rec = {"episode_index": index, "episode_id": row["episode_id"], "query_step": row["step_idx"],
               "query_index": row["query_index"], "frame_index": row["frame_index"], "window_sha256": row["window_sha256"],
               "tokens_sha256": row["tokens_sha256"], "feats_sha256": row["feats_sha256"]}
        with open(self.root / AUDIO_ROWS, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        self.written += 1


def wrap_agent(module, windows: Windows) -> None:
    A = module.RemoteNavAgent
    o_act, o_query, o_collect, o_teacher = A.act, A._query_new_actions, A._collect_dagger_after_action, A._pop_teacher_action

    def act(self, observations, info):
        if windows.past_cap():
            windows.end()
        windows.early_read()
        return o_act(self, observations, info)

    def _query_new_actions(self, observations, sim):
        windows.query = None
        o_query(self, observations, sim)
        if windows.query is None:
            raise RuntimeError("a policy query went out without audio")

    def _collect_dagger_after_action(self, observations, info, sim):
        windows.at_step(self, lambda: o_collect(self, observations, info, sim))

    def _pop_teacher_action(self, sim):
        windows.teacher_step()
        return o_teacher(self, sim)

    A.act, A._query_new_actions, A._collect_dagger_after_action = act, _query_new_actions, _collect_dagger_after_action
    A._pop_teacher_action = _pop_teacher_action
    _say("RemoteNavAgent.act, _query_new_actions, _collect_dagger_after_action, _pop_teacher_action wrapped")


def install(session):
    import stope_importhook as ih
    windows = Windows(session, os.environ["DAGGER_ROOT"], float(os.environ["DAGGER_CAP_MIN"]))
    ih.arm({"gn0.agents.remote": lambda module: wrap_agent(module, windows)}, _TAG)
    return windows
