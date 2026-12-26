"""The fixed hiss in each ear (PLAN.md amendment "2026-12-26: a hiss in both ears"): one draw per episode, independent ears, running on by sample from the
first sample of the pre-rolled clip, so that a saved clip and a drive of the same episode hold the same hiss. Added to the raw sound, before the gain."""
from __future__ import annotations

import zlib

import numpy as np

RAW_DBFS, SEED, DRAW = -44.0, 20261226, 0


def generator(episode_id: str, draw: int = DRAW) -> np.random.Generator:
    return np.random.default_rng([SEED + draw, zlib.crc32(episode_id.encode("utf-8"))])


def take(rng: np.random.Generator, n: int, raw_dbfs: float) -> np.ndarray:
    """The next n samples of both ears."""
    return (rng.standard_normal((n, 2)) * 10 ** (raw_dbfs / 20)).T.astype(np.float32)


def hiss(episode_id: str, n: int, raw_dbfs: float = RAW_DBFS, draw: int = DRAW) -> np.ndarray:
    """Two independent channels of n samples, the same for the same episode."""
    return take(generator(episode_id, draw), n, raw_dbfs)


def with_hiss(clip: np.ndarray, episode_id: str, raw_dbfs: float = RAW_DBFS, draw: int = DRAW) -> np.ndarray:
    clip = np.asarray(clip, dtype=np.float32)
    if clip.ndim != 2 or clip.shape[0] != 2:
        raise ValueError(f"a clip of shape {clip.shape}, not two ears by samples")
    return clip + hiss(episode_id, clip.shape[1], raw_dbfs, draw)


def audible(row: dict, raw_dbfs: float = RAW_DBFS) -> bool:
    """A window's clean sound and that of its newest second are both louder than the hiss. The levels in windows.jsonl are before the gain, as the hiss is."""
    return bool(min(row["level_dbfs"], row["newest_dbfs"]) > raw_dbfs)


class Running:
    """The same hiss for a drive, whose length is not known: only the newest samples are held."""

    def __init__(self, episode_id: str, raw_dbfs: float, keep: int):
        self.rng, self.raw, self.keep, self.done, self.held = generator(episode_id), float(raw_dbfs), int(keep), 0, np.zeros((2, 0), np.float32)

    def window(self, end: int, n: int) -> np.ndarray:
        """Samples end - n to end of the episode's hiss."""
        if end < self.done or n > self.keep:
            raise ValueError("a window that ends before the last one, or is longer than what is held")
        self.held = np.concatenate([self.held, take(self.rng, end - self.done, self.raw)], axis=1)[:, -self.keep:]
        self.done = end
        if n > self.held.shape[1]:
            raise ValueError("a window that begins before the clip")
        return self.held[:, self.held.shape[1] - n:]
