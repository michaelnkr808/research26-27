"""Paths of the encoder check and the code it reuses (the scene generator's library, the shared hear-lab src/)."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
EXPERIMENTS = EXP.parent
GENERATOR = EXPERIMENTS / "2026-11-29-scene-generator"
SCORED = EXPERIMENTS / "2026-12-01-scored-run-10s"
BRINGUP = EXPERIMENTS / "2026-11-29-midasheng-spatial-bringup"
SHARED_SRC = EXPERIMENTS.parent / "src"

for _p in (str(HERE), str(GENERATOR / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
