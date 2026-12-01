"""sys.path for this experiment's scripts: the bring-up's src (midasheng_lib, run_model) and the scene generator's src
(scenelib, generate_scenes; it adds Step 2's src and hear-lab/src itself). Imported, not copied."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
BRINGUP_SRC = EXP.parent / "2026-11-29-midasheng-spatial-bringup" / "src"
GENERATOR_SRC = EXP.parent / "2026-11-29-scene-generator" / "src"
GENERATOR = GENERATOR_SRC.parent
for _p in (str(HERE), str(BRINGUP_SRC), str(GENERATOR_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
