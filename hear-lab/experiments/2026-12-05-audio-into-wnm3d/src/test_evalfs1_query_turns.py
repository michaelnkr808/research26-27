import json
import math
import tempfile
import unittest
from pathlib import Path

import evalfs1_query_turns as Q
import evalfs1_read as R


def _write(p: Path, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _run(root: Path, eps: dict):
    root.mkdir(parents=True, exist_ok=True)
    (root / "ids.txt").write_text("\n".join(eps) + "\n", encoding="utf-8")
    for c in R.CONDS:
        T = root / c / "runs" / "T"
        frames, render, queries = [], [], []
        for e, spec in eps.items():
            yaw, f = 0.0, 0
            frames.append({"episode_id": e, "frame": 0, "forward": [1.0, 0.0, 0.0]})
            for k, (lat, los, turn) in enumerate(spec[c]):
                queries.append({"episode_id": e, "query_index": k, "frame_index": f, "condition": c})
                render.append({"episode_id": e, "frame": f, "lateral_deg": lat, "los": los})
                for s in range(1, 9):
                    yaw += turn / 8.0
                    a = math.radians(yaw)
                    frames.append({"episode_id": e, "frame": f + s, "forward": [math.cos(a), math.sin(a), 0.0]})
                    if s < 8:
                        render.append({"episode_id": e, "frame": f + s, "lateral_deg": 0.0, "los": False})
                f += 8
            render.append({"episode_id": e, "frame": f, "lateral_deg": 0.0, "los": False})
        _write(T / "stope_client_frames.jsonl", frames)
        _write(T / "stope_render_frames.jsonl", render)
        _write(T / "stope_client_queries.jsonl", queries)


class TestUnits(unittest.TestCase):
    def test_blocks_toward_and_strata(self):
        spec = {c: [(30.0, True, 20.0), (-30.0, False, 20.0), (10.0, True, -20.0)] for c in R.CONDS}
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / "run"
            _run(root, {"0001_000001_1": spec})
            u, d = Q.units(root, "intact", {"0001_000001_1"})
        self.assertEqual(d, 0)
        self.assertEqual([x["frame"] for x in u], [0, 8, 16])
        self.assertEqual([x["end"] for x in u], [8, 16, 24])
        self.assertAlmostEqual(u[0]["net_yaw_deg"], 20.0, places=6)
        self.assertEqual([Q.toward(x) for x in u], [1, 0, 0])
        self.assertEqual([x["los"] for x in u], [True, False, True])

    def test_too_few_and_reading(self):
        spec = {"intact": [(30.0, True, 20.0)], "swapped": [(30.0, True, -20.0)], "off": [(30.0, True, 20.0)]}
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / "run"
            _run(root, {"0001_000001_1": spec, "0002_000002_1": spec})
            Q.main([str(root), str(Path(t) / "o.json")])
            res = json.loads((Path(t) / "o.json").read_text())
        los = res["primary"]["los"]
        self.assertEqual((los["intact"]["toward"], los["swapped"]["toward"], los["off"]["toward"]), (2, 0, 2))
        self.assertTrue(los["too_few"])
        self.assertEqual(res["reading_primary"][0], "too few to read (with line of sight)")
        self.assertTrue(res["reading_primary"][1].startswith("4: d_off"))

    def test_reading_branches(self):
        def blk(lo_sw, hi_sw, few=False):
            iv = {"lo": 0.6, "hi": 0.7}
            return {"too_few": few, "intact_minus_swapped": {"lo": lo_sw, "hi": hi_sw},
                    "intact_minus_off": {"lo": -0.1, "hi": 0.1},
                    "intact": {"interval": iv}, "off": {"interval": iv}}
        self.assertTrue(Q.reading(blk(0.01, 0.2), blk(-0.1, 0.1))[1].startswith("1, without line of sight: it does not"))
        self.assertTrue(Q.reading(blk(0.01, 0.2), blk(0.01, 0.1))[1].startswith("1, without line of sight: it uses"))
        r2 = Q.reading(blk(-0.1, 0.1), blk(-0.1, 0.1))
        self.assertTrue(r2[0].startswith("2:") and r2[1].startswith("2, beside"))
        self.assertTrue(Q.reading(blk(-0.3, -0.1), blk(0, 0))[0].startswith("3:"))


if __name__ == "__main__":
    unittest.main()
