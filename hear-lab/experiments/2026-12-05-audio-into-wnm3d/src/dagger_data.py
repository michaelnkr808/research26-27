"""The retraining's second data source (PLAN amendment 2026-12-24, fix (d), item 5): the windows dagger_client.py wrote,
joined with the audio saved beside each, and drawn together with train-fs1's starts, every start with equal chance. Ours.

GN0's collector writes one 66-frame LeRobot episode per window, of which only frame 33 (the query's frame) may be a
start. WNM-3D's loader reads such a folder as it is (its Stage II). Used by stopa_runtime.on_lerobot when
STOPA_WINDOWS_DIR is set; without it nothing here runs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import dagger_client as DC
import stopa_common as C

FORMAT = "66_frame_simple_window"
START = 33
LENGTH = 66
TOKENS, FEATS = (10, 768), (10, 192)


def is_windows(path) -> bool:
    info = json.loads((Path(path) / "meta" / "info.json").read_text(encoding="utf-8"))
    return (info.get("conversion") or {}).get("format") == FORMAT


def window_rows(root) -> list:
    """meta/episodes.jsonl in order, with "key" the training episode the window was collected on."""
    rows = C.read_jsonl(Path(root) / "meta" / "episodes.jsonl")
    if [int(r["episode_index"]) for r in rows] != list(range(len(rows))):
        raise RuntimeError(f"{root}: the windows are not numbered 0, 1, 2, ... in order")
    return [dict(r, key=r["source_episode_id"]) for r in rows]


def load_audio(root, index: int) -> dict:
    with np.load(Path(root) / DC.AUDIO_DIR / f"episode_{index:06d}.npz") as z:
        out = {k: np.asarray(z[k]) for k in ("tokens", "feats")}
    for k, shape in (("tokens", TOKENS), ("feats", FEATS)):
        if out[k].shape != shape or out[k].dtype != np.float32 or not np.isfinite(out[k]).all():
            raise RuntimeError(f"window {index}: {k} is {out[k].dtype} {out[k].shape}, expected finite float32 {shape}")
    return out


def add_source(spec, windows_dir) -> list:
    """The release's mixture_spec (one element, one tag, one folder) with the windows folder as the tag's second one."""
    if len(spec) != 1 or len(spec[0]["dataset_path"]) != 1:
        raise RuntimeError(f"expected the release's one-source mixture_spec, got {spec}")
    (tag, paths), = spec[0]["dataset_path"].items()
    paths = [str(p) for p in paths] if isinstance(paths, (list, tuple)) else [str(paths)]
    if len(paths) != 1 or not is_windows(windows_dir):
        raise RuntimeError(f"expected one folder beside {windows_dir}, a folder of windows; got {paths}")
    return [dict(spec[0], dataset_path={tag: paths + [str(windows_dir)]})]


class TwoStores:
    """stopa_patch.AudioStore's two calls for the data hook, answered by the dataset a start came from."""

    def __init__(self, base):
        self.base, self._rows, self._cache = base, {}, {}

    def rows(self, path) -> list:
        path = str(path)
        if path not in self._rows:
            self._rows[path] = window_rows(path) if is_windows(path) else None
        return self._rows[path]

    def _keys_for(self, dataset):
        rows = self.rows(dataset.dataset_path)
        return self.base._keys_for(dataset) if rows is None else dict(enumerate(rows))

    def tokens(self, dataset, trajectory_id, step_index) -> dict:
        path = str(dataset.dataset_path)
        if self.rows(path) is None:
            return self.base.tokens(dataset, trajectory_id, step_index)
        if int(step_index) != START:
            raise IndexError(f"window {trajectory_id}: step {step_index} was drawn, only {START} is a start")
        at = (path, int(trajectory_id))
        if at not in self._cache:
            self._cache[at] = load_audio(path, at[1])
        return {"intact": self._cache[at]["tokens"], "feats": self._cache[at]["feats"]}


def starts(dataset, weights) -> int:
    """How many starts of a dataset can be drawn: the kept steps of the trajectories with a weight above zero."""
    return int(sum(len(dataset.step_filter[t]) for t, w in zip(dataset.trajectory_ids, weights) if w > 0))


def equal_chance(datasets, trajectory_weights) -> tuple:
    """(the dataset weights, the trajectory weights, the starts per dataset) under which every start of every dataset is
    drawn with the same chance: a dataset by its number of starts, a trajectory by its number of starts, a start evenly."""
    n = [starts(d, w) for d, w in zip(datasets, trajectory_weights)]
    if not all(n):
        raise RuntimeError(f"a source has no start: {n}")
    out = []
    for d, w in zip(datasets, trajectory_weights):
        k = np.array([len(d.step_filter[t]) if x > 0 else 0 for t, x in zip(d.trajectory_ids, w)], dtype=np.float64)
        out.append(k / k.sum())
    return np.asarray(n, dtype=np.float64) / sum(n), out, n


def apply_statistics(mixture, path, sha256: str) -> None:
    """The action statistics of a saved metadata.json in place of the ones the loader computed over both sources, for
    the transforms and for the metadata.json this run will save."""
    from gammanav.vln.data.schema import DatasetMetadata
    if C.sha256_file(path) != sha256:
        raise RuntimeError(f"{path}: not the metadata.json the config names")
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    for ds in mixture.datasets:
        tag = ds.tag.value
        mixture.merged_metadata[tag] = DatasetMetadata.model_validate(saved[tag])
        ds.set_transforms_metadata(mixture.merged_metadata[tag])


def join(mixture, cfg: dict, windows_dir) -> dict:
    """After stopa_runtime has zeroed the episodes a run may not sample: the check of the two sources, the draw and the
    statistics. Returns the record for stopa_sampling.json."""
    w = cfg["windows"]
    kinds = [is_windows(d.dataset_path) for d in mixture.datasets]
    if sorted(kinds) != [False, True]:
        raise RuntimeError(f"expected one converted dataset and one windows dataset, got {[str(d.dataset_path) for d in mixture.datasets]}")
    got = Path(mixture.datasets[kinds.index(True)].dataset_path).resolve()
    if got != Path(windows_dir).resolve():
        raise RuntimeError(f"the windows dataset is {got}, STOPA_WINDOWS_DIR is {windows_dir}")
    p, per, n = equal_chance(mixture.datasets, mixture._trajectory_sampling_weights)
    base, win = n[kinds.index(False)], n[kinds.index(True)]
    if base != int(w["base_starts"]):
        raise RuntimeError(f"{base} starts of train-fs1's data can be drawn, the config says {w['base_starts']}")
    if win < int(w["min_windows"]):
        raise RuntimeError(f"{win} windows, at least {w['min_windows']} are needed")
    if win != len(window_rows(got)):
        raise RuntimeError(f"{len(window_rows(got)) - win} of the windows are not of a training episode")
    for i in range(win):
        load_audio(got, i)
    mixture._dataset_sampling_weights = p
    mixture._trajectory_sampling_weights = per
    apply_statistics(mixture, C.exp_path(w["statistics_file"]), w["statistics_sha256"])
    return {"base_starts": base, "windows": win, "windows_share_of_draws": win / (base + win),
            "statistics_sha256": w["statistics_sha256"]}
