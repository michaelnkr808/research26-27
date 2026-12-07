"""Stop E of Step 3, the pure parts (numpy and the standard library only; tested on the Mac by test_stope.py).

Stop E (PLAN.md section 6 "Stop E", amendment "2026-12-06: stop E build"): a small closed-loop GN-Bench run with audio.
The closed-loop audio path did not exist; these are the rules it follows, kept apart from the code that needs RLR,
E1, GN0 or WNM-3D so that every number-deciding rule is checked on the Mac.

The audio clock in closed loop (PLAN amendment "stop B", item "Server and client: simulated time per returned
action", and S3-7): one executed action is one environment step and one rendered video frame, with no simulated time.
The closed-loop audio step of a frame is 0.3 s of sound at that frame's pose, the training clock (the converter keeps
every third 10 fps source frame). So the closed-loop clip is built as a virtual 10 fps path:
  - frame 0 (the start pose) is sub-step 0; before it, the pre-roll: copies of sub-step 0's response (stop A's
    preroll_clip rule, S3-4);
  - frame j >= 1 is the sub-steps 3j - 2, 3j - 1 and 3j, all at frame j's pose (one RLR simulate each, as Step 2 did
    one simulate per 0.1 s step);
  - the window of the query at frame j ends after sub-step 3j: stop A's window_end_sample(3j, ...) with
    frame_step_end, the same end as the training window of converted frame j (source frame 3j).
In training the two sub-steps before frame j's own are heard at the reference path's in-between poses; here they are
heard at frame j's pose (the closed loop has no in-between pose). Ours, stated in the PLAN amendment.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

# Keys of the inference request that carry the audio (ours). The client adds them to the request dict; the server
# hook pops them before the release's converter sees the request (stope_server.py).
WIRE_TOKENS = "stope.audio_tokens"
WIRE_PRESENT = "stope.audio_present"
WIRE_SHA = "stope.tokens_sha256"
WIRE_QUERY = "stope.query_index"
WIRE_FRAME = "stope.frame_index"
WIRE_KEYS = (WIRE_TOKENS, WIRE_PRESENT, WIRE_SHA, WIRE_QUERY, WIRE_FRAME)
# The training build's second stream (PLAN amendment 2026-12-07, A1 and A3; CODE.md "Training build: closed loop with
# the second stream"): stop D's raw ref/ild_ipd features of the same window, (10, 192), and their hash. Sent only when
# the evaluation config has a features block; both or neither (ours). Stop E's requests carry neither.
WIRE_FEATS = "stope.audio_feats"
WIRE_FEATS_SHA = "stope.feats_sha256"
WIRE_FEATS_KEYS = (WIRE_FEATS, WIRE_FEATS_SHA)

# The inference conditions of S3-13 and the encoder input each uses (the encoder check's features.make_input names).
CONDITIONS = {"intact": ("two_ear", 1.0), "swapped": ("swapped", 1.0), "off": ("two_ear", 0.0),
              "one_channel": ("one_channel", 1.0)}

OUTCOME_FIELDS = ("success", "spl", "oracle_success", "distance_to_goal", "path_length", "stop")


# ============================================================================================ clock
def substeps_of_frame(frame: int, per_frame: int) -> int:
    """How many 0.1 s sub-steps frame 'frame' adds: 1 for the start frame, per_frame (3) for every later frame."""
    if frame < 0:
        raise ValueError("frame index must be >= 0")
    return 1 if frame == 0 else int(per_frame)


def last_substep_of_frame(frame: int, per_frame: int) -> int:
    """Index of the last sub-step of frame 'frame' (0 for the start frame, per_frame * j after it): the virtual
    10 fps source frame whose training window the query at this frame copies."""
    return 0 if frame == 0 else int(per_frame) * int(frame)


def condition_input(condition: str) -> tuple:
    """(encoder input, audio_present) of an inference condition (S3-13)."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; known: {sorted(CONDITIONS)}")
    return CONDITIONS[condition]


# ============================================================================================ the clip
class ClosedLoopClip:
    """The pre-rolled two-ear clip built one sub-step at a time, sample for sample what stop A's preroll_clip
    (Step 2's step2lib.synthesize over [ir0] * preroll + irs, started preroll * N samples early) gives for the same
    responses. Only the last 'keep' output samples are held.

    step_block(source, ir, start, n) is Step 2's step2lib.step_block (passed in, so the Mac tests use the real one)."""

    def __init__(self, source: np.ndarray, step_block, step_samples: int, start_offset: int, crossfade: int,
                 preroll: int, keep: int):
        if int(crossfade) > int(step_samples):
            raise ValueError("crossfade longer than a step")
        self.source = np.asarray(source)
        self.step_block = step_block
        self.N, self.C, self.P = int(step_samples), int(crossfade), int(preroll)
        self.offset0 = int(start_offset) - self.P * self.N      # stop A's preroll_clip start
        self.keep = int(keep)
        self.blocks_done = 0          # blocks synthesised, the pre-roll included
        self.prev_ir = None
        self.buf = np.zeros((2, 0))
        self.started = False

    def _block(self, ir) -> None:
        start = self.offset0 + self.blocks_done * self.N
        cur = self.step_block(self.source, ir, start, self.N)
        if self.prev_ir is not None and self.C > 0:            # step2lib.synthesize's crossfade, unchanged
            old = self.step_block(self.source, self.prev_ir, start, self.N)
            w = np.arange(self.C + 1, dtype=np.float64) / self.C
            cur[:, : self.C + 1] = old[:, : self.C + 1] * (1.0 - w) + cur[:, : self.C + 1] * w
        self.buf = np.concatenate([self.buf, cur], axis=1)
        if self.buf.shape[1] > self.keep:
            self.buf = self.buf[:, -self.keep:]
        self.prev_ir = ir
        self.blocks_done += 1

    def start(self, ir0) -> None:
        """The pre-roll (preroll copies of the start pose's response) and sub-step 0 itself."""
        if self.started:
            raise RuntimeError("clip already started")
        self.started = True
        for _ in range(self.P + 1):
            self._block(ir0)

    def add(self, ir) -> None:
        if not self.started:
            raise RuntimeError("start() first")
        self._block(ir)

    @property
    def substeps(self) -> int:
        """Sub-steps rendered after the pre-roll (sub-step 0 counts)."""
        return max(0, self.blocks_done - self.P)

    def window(self, n: int) -> np.ndarray:
        """The last n samples, ending after the last sub-step rendered (float32, shape (2, n))."""
        if n > self.buf.shape[1]:
            raise ValueError(f"window of {n} samples, only {self.buf.shape[1]} held")
        return np.ascontiguousarray(self.buf[:, -n:], dtype=np.float32)


# ============================================================================================ hashes and wire
def array_sha256(x) -> str:
    """sha256 of a float32 array: its shape, then its C-order little-endian float32 bytes. The client and the server
    hash the same way, so equal hashes mean the server received the tokens the client sent."""
    a = np.ascontiguousarray(np.asarray(x, dtype="<f4"))
    h = hashlib.sha256()
    h.update(("float32" + json.dumps(list(a.shape))).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def wire_payload(tokens, present: float, query_index: int, frame_index: int, feats=None) -> dict:
    """The stope.* keys of one request. feats (the second stream, (n_tokens, 192)) is added with its hash only when
    given; without it the payload is stop E's, key for key."""
    t = np.ascontiguousarray(np.asarray(tokens, dtype=np.float32))
    if t.ndim != 2:
        raise ValueError(f"tokens must be (n_tokens, dim), got {t.shape}")
    out = {WIRE_TOKENS: t, WIRE_PRESENT: np.asarray(float(present), dtype=np.float32),
           WIRE_SHA: array_sha256(t), WIRE_QUERY: np.asarray(int(query_index), dtype=np.int64),
           WIRE_FRAME: np.asarray(int(frame_index), dtype=np.int64)}
    if feats is not None:
        f = np.ascontiguousarray(np.asarray(feats, dtype=np.float32))
        if f.ndim != 2:
            raise ValueError(f"features must be (n_tokens, dim), got {f.shape}")
        out[WIRE_FEATS] = f
        out[WIRE_FEATS_SHA] = array_sha256(f)
    return out


def pop_wire(obs: dict) -> Optional[dict]:
    """Remove the audio keys from a decoded request (in place). None when the request carries no audio key; a request
    with some but not all keys is an error."""
    found = [k for k in WIRE_KEYS if k in obs]
    found_f = [k for k in WIRE_FEATS_KEYS if k in obs]
    if not found:
        if found_f:
            raise ValueError(f"request carries feature keys without the audio keys: {found_f}")
        return None
    if len(found) != len(WIRE_KEYS):
        raise ValueError(f"request carries only some audio keys: {found}")
    if found_f and len(found_f) != len(WIRE_FEATS_KEYS):
        raise ValueError(f"request carries only some feature keys: {found_f}")
    out = {k: obs.pop(k) for k in WIRE_KEYS}
    sha = out[WIRE_SHA]
    if isinstance(sha, bytes):
        sha = sha.decode()
    tokens = np.array(out[WIRE_TOKENS], dtype=np.float32)        # a copy: msgpack's buffer is read-only
    item = {"tokens": tokens, "present": float(np.asarray(out[WIRE_PRESENT])), "sha_sent": str(sha),
            "sha_received": array_sha256(tokens), "query_index": int(np.asarray(out[WIRE_QUERY])),
            "frame_index": int(np.asarray(out[WIRE_FRAME]))}
    if found_f:
        fo = {k: obs.pop(k) for k in WIRE_FEATS_KEYS}
        fsha = fo[WIRE_FEATS_SHA]
        if isinstance(fsha, bytes):
            fsha = fsha.decode()
        feats = np.array(fo[WIRE_FEATS], dtype=np.float32)       # a copy, as the tokens
        item.update({"feats": feats, "feats_sha_sent": str(fsha), "feats_sha_received": array_sha256(feats)})
    return item


# ============================================================================================ the episodes
def pick_episodes(checked: Sequence[Mapping], n: int, allowed_text: str) -> dict:
    """The first n candidates (in candidate order) whose scene mesh builds. A failure whose text does not hold
    allowed_text (Step 2's ear-clipping error) is not a skip but a stop: the run sheet stops and tells the lead."""
    picked, skipped, other = [], [], []
    for r in checked:
        if len(picked) == n:
            break
        if r["ok"]:
            picked.append(r["episode_id"])
        elif allowed_text in str(r.get("error")):
            skipped.append({"episode_id": r["episode_id"], "error": r.get("error")})
        else:
            other.append({"episode_id": r["episode_id"], "error": r.get("error")})
    ok = len(picked) == n and not other
    return {"ids": picked, "skipped": skipped, "other_failures": other, "pass": ok}


# ============================================================================================ the checks
def join_queries(client_rows: Sequence[Mapping], server_rows: Sequence[Mapping], features: bool = False) -> dict:
    """Per-query check that the audio reached the server: every client query (episode, query index) has exactly one
    server row with the same hash, received intact (sha_sent == sha_received) and consumed by the model's forward;
    and the client's alignment checks held (frame index = the agent's step index; the frames the server got since the
    last query = the audio frames rendered since it). With features (the evaluation config has a features block) the
    same for the second stream's hash (client feats_sha256 = server feats_sha_sent = feats_sha_received); without
    them, a row carrying a features hash is a problem (ours: features nobody configured)."""
    srv: Dict[tuple, list] = {}
    for r in server_rows:
        srv.setdefault((r["session_id"], int(r["query_index"])), []).append(r)
    problems, n = [], 0
    for c in client_rows:
        n += 1
        key = (c["episode_id"], int(c["query_index"]))
        s = srv.pop(key, [])
        if len(s) != 1:
            problems.append({"query": list(key), "why": f"{len(s)} server rows"})
            continue
        s = s[0]
        if s["sha_received"] != s["sha_sent"]:
            problems.append({"query": list(key), "why": "tokens changed on the wire"})
        if s["sha_sent"] != c["tokens_sha256"]:
            problems.append({"query": list(key), "why": "server hash differs from the client's"})
        if not s.get("consumed"):
            problems.append({"query": list(key), "why": "the forward did not take the audio"})
        if int(s["frame_index"]) != int(c["frame_index"]):
            problems.append({"query": list(key), "why": "frame index differs"})
        if not c.get("frame_is_step", False):
            problems.append({"query": list(key), "why": "frame index is not the agent's step index"})
        if not c.get("frames_match", False):
            problems.append({"query": list(key), "why": "audio frames since the last query differ from the video frames"})
        if features:
            if not c.get("feats_sha256") or not s.get("feats_sha_sent"):
                problems.append({"query": list(key), "why": "features configured but no features hash"})
            else:
                if s.get("feats_sha_received") != s["feats_sha_sent"]:
                    problems.append({"query": list(key), "why": "features changed on the wire"})
                if s["feats_sha_sent"] != c["feats_sha256"]:
                    problems.append({"query": list(key), "why": "server features hash differs from the client's"})
        elif c.get("feats_sha256") or s.get("feats_sha_sent"):
            problems.append({"query": list(key), "why": "features sent but not configured"})
    extra = [list(k) for k in srv]
    for k in extra:
        problems.append({"query": k, "why": "server row without a client query"})
    return {"n_client_queries": n, "n_server_rows": len(server_rows), "n_problems": len(problems),
            "problems": problems[:50], "pass": n > 0 and not problems}


def episodes_finished(events: Sequence[Mapping], ids: Sequence[str]) -> dict:
    """Step 1's per-episode event lines (rung1_filter): every requested id finished once."""
    got: Dict[str, int] = {}
    for e in events:
        got[e["id"]] = got.get(e["id"], 0) + 1
    missing = [i for i in ids if i not in got]
    dup = sorted(i for i, k in got.items() if k > 1)
    foreign = sorted(set(got) - set(ids))
    return {"n_requested": len(ids), "n_finished": len(set(got) & set(ids)), "missing": missing, "duplicated": dup,
            "foreign": foreign, "pass": not missing and not dup and not foreign}


def queries_per_episode(client_rows: Sequence[Mapping], ids: Sequence[str]) -> dict:
    by = {i: 0 for i in ids}
    for c in client_rows:
        if c["episode_id"] in by:
            by[c["episode_id"]] += 1
    return {"per_episode": by, "episodes_without_query": [i for i, k in by.items() if k == 0]}


def _same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def compare_outcomes(a: Sequence[Mapping], b: Sequence[Mapping], ids: Sequence[str],
                     fields: Sequence[str] = OUTCOME_FIELDS, labels: Sequence[str] = ("a", "b")) -> dict:
    """Episodes of 'ids' whose outcome differs between two runs: in success alone, and in any of the fields Step 1's
    repeatability check used (success, SPL, oracle success, distance to goal, path length, stop reason; exact).
    'labels' name the two runs (a first, b second; e.g. ("R", "Z")) in the rows and printed lines. A field that is
    None or absent in both runs is not "same": it is listed under fields_missing and counted (n_missing_field), and
    the episode is not reported as agreeing. A field None in one run only differs. The rule (proposed_rule) reads
    n_missing and n_any_differs only, as before."""
    la, lb = labels
    A = {e["id"]: e for e in a}
    B = {e["id"]: e for e in b}
    rows, n_both = [], 0
    for i in ids:
        if i not in A or i not in B:
            rows.append({"id": i, "missing_in": la if i not in A else lb})
            continue
        n_both += 1
        missing = [f for f in fields if A[i].get(f) is None and B[i].get(f) is None]
        diff = [f for f in fields if f not in missing and not _same(A[i].get(f), B[i].get(f))]
        rows.append({"id": i, "fields_differ": diff, "fields_missing": missing, "success_differs": "success" in diff,
                     "values": {f: {la: A[i].get(f), lb: B[i].get(f)} for f in diff}})
    return {"labels": [la, lb], "n_compared": n_both, "n_missing": len(ids) - n_both,
            "n_per_field": {f: sum(1 for r in rows if f in r.get("fields_differ", ())) for f in fields},
            "n_missing_field": sum(1 for r in rows if r.get("fields_missing")),
            "n_success_differs": sum(1 for r in rows if r.get("success_differs")),
            "n_any_differs": sum(1 for r in rows if r.get("fields_differ")),
            "success_a": sum(int(A[i].get("success") or 0) for i in ids if i in A),
            "success_b": sum(int(B[i].get("success") or 0) for i in ids if i in B),
            "episodes": rows}


def comparison_header(name: str, cmp: Mapping) -> str:
    la, lb = cmp["labels"]
    return (f"[{name}] {lb} against {la}: compared {cmp['n_compared']}, missing episodes {cmp['n_missing']}, "
            f"episodes with a field absent in both {cmp['n_missing_field']}; differing: success "
            f"{cmp['n_success_differs']}, any field {cmp['n_any_differs']}")


def episode_lines(name: str, cmp: Mapping, fields: Sequence[str] = OUTCOME_FIELDS) -> list:
    """One printed line per episode of a comparison, the values labelled by run (e.g. "R=1.0 Z=0.0"): which of the
    six fields differ, which are absent in both runs (missing_field), or "same", or which run lacks the episode
    ("missing in R" = no complete outcome in run R). Reported, no bar (PLAN amendment 2026-12-06, item 3)."""
    la, lb = cmp["labels"]
    out = []
    for r in cmp["episodes"]:
        if "missing_in" in r:
            out.append(f"[{name}] {r['id']}: missing in {r['missing_in']} (no complete outcome in that run)")
            continue
        parts = []
        if r["fields_differ"]:
            vals = "; ".join(f"{f} {la}={r['values'][f][la]!r} {lb}={r['values'][f][lb]!r}" for f in r["fields_differ"])
            parts.append(f"differs in {', '.join(r['fields_differ'])} ({vals})")
        if r["fields_missing"]:
            parts.append(f"missing_field {', '.join(r['fields_missing'])} (absent in both {la} and {lb})")
        if not parts:
            parts.append(f"same in all {len(fields)} fields")
        out.append(f"[{name}] {r['id']}: " + "; ".join(parts))
    return out


def proposed_rule(z0_vs_r: Mapping, r2_vs_r: Optional[Mapping]) -> dict:
    """The PROPOSED outcome rule (PLAN amendment "stop E outcome check", PROPOSED; used only once confirmed):
    the audio-modules-only model (Z0) must equal the released model (R) of the same session on every episode, in every
    field. If it does not and the released model was run again (R2): R2 different from R voids the rule (the host is
    not load-to-load reproducible); R2 equal to R makes Z0's difference the wiring's ("fail"). Without R2 a difference
    is "R2 needed"."""
    if z0_vs_r["n_missing"]:
        return {"outcome": "incomplete", "why": f"{z0_vs_r['n_missing']} episodes missing"}
    if z0_vs_r["n_any_differs"] == 0:
        return {"outcome": "pass", "why": "Z0 equals R on every episode and field"}
    if r2_vs_r is None:
        return {"outcome": "R2 needed", "why": f"Z0 differs from R on {z0_vs_r['n_any_differs']} episodes"}
    if r2_vs_r["n_missing"]:
        return {"outcome": "incomplete", "why": "R2 incomplete"}
    if r2_vs_r["n_any_differs"]:
        return {"outcome": "void", "why": f"R2 differs from R on {r2_vs_r['n_any_differs']} episodes: the host does "
                                          "not repeat the released model across loads"}
    return {"outcome": "fail", "why": f"R2 equals R but Z0 differs on {z0_vs_r['n_any_differs']} episodes: the audio "
                                      "path changes the released computation"}


def episode_times(events: Sequence[Mapping], ids: Sequence[str]) -> dict:
    """Wall seconds per episode from Step 1's event lines (rung1_filter.event_line: the time since the previous
    episode was saved; the first of a launch also holds the simulator start-up, so it is reported apart)."""
    rows = [e for e in events if e["id"] in set(ids)]
    w = [float(e["wall_s"]) for e in rows]
    w_rest = [float(e["wall_s"]) for e in rows if not e.get("first_in_launch")]
    return {"n": len(w), "sum_s": float(sum(w)), "mean_s": float(np.mean(w)) if w else None,
            "mean_s_without_first": float(np.mean(w_rest)) if w_rest else None,
            "max_s": float(max(w)) if w else None}


# ============================================================================================ the estimate
def pass_seconds(n_queries: int, n_frames: int, h100_client_s: float, forward_s: float, gpu_factor: float,
                 audio: Optional[Mapping]) -> float:
    """Seconds of one pass of the 10 episodes: the client side as measured (Step 1, H100 host), each query's forward
    times gpu_factor (the A100's slowdown against Step 1's H100, not measured), and with audio the render (sub-steps x
    simulate and synthesis), the pre-roll synthesis, the scene set-up and one E1 pass per query."""
    t = float(h100_client_s) + n_queries * float(forward_s) * float(gpu_factor)
    if audio:
        sub = (n_frames - audio["n_episodes"]) * audio["per_frame"] + audio["n_episodes"]
        t += sub * (audio["simulate_s"] + audio["synth_s"])
        t += audio["n_episodes"] * (audio["preroll"] * audio["synth_s"] + audio["scene_setup_s"])
        t += n_queries * audio["e1_s"]
    return t


def estimate(m: Mapping, low: bool) -> dict:
    """Hours from create to destroy for stop E (RUN-stope.md "Time"), from the measured numbers in config-stope.yaml
    'timing' (each named with its file). low picks the low end of every range."""
    pick = (lambda r: r[0]) if low else (lambda r: r[1])
    s1 = m["step1"]
    client_s = s1["dev10_wall_s"] - s1["dev10_queries"] * s1["forward_s"]
    audio = {"n_episodes": s1["n_episodes"], "per_frame": m["clock"]["substeps_per_frame"],
             "simulate_s": m["stopd"]["simulate_s_per_step"], "synth_s": m["stopd"]["synth_s_per_step"],
             "preroll": m["clock"]["preroll_steps"], "scene_setup_s": m["stopd"]["scene_setup_s_mean"],
             "e1_s": pick(m["e1_s_per_window"])}
    f = pick(m["a100_forward_factor"])
    one = lambda with_audio: pass_seconds(s1["dev10_queries"], s1["dev10_frames"], client_s, s1["forward_s"], f,  # noqa: E731
                                          audio if with_audio else None)
    passes = {"R": one(False), "Z0": one(True), "Z": one(True)}
    if not low:
        passes["R2"] = one(False)
    loads_s = len(passes) * pick(m["server_ready_s"]) + 2 * pick(m["e1_load_s"])
    parts_h = {"create_timer_upload": pick(m["create_to_upload_h"]), "setup": pick(m["setup_h"]),
               "host_check_and_ids": pick(m["host_check_h"]), "model_loads": loads_s / 3600.0,
               "passes": sum(passes.values()) / 3600.0, "copy_off_destroy": pick(m["copy_off_h"])}
    return {"passes_s": passes, "parts_h": parts_h, "total_h": sum(parts_h.values()), "gpu_factor": f,
            "client_side_s": client_s}
