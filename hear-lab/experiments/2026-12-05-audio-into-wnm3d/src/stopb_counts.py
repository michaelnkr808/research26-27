"""Stop B, items 1 to 3 (PLAN.md section 6): counts from files already on the Mac. Free, no network.

Reads (all local, none committed, InteriorGS-derived ones local only):
  --check3-dir   route A check 3 rerun folder (check3_InteriorGS_{test_unseen,train_seen}.csv, scenes.jsonl)
  --step2-order  Step 2's frozen train_seen order (686 ids, committed)
  --step2-render Step 2 batch render folder (episode_records.jsonl, episodes/<id>/{episode.json,steps.jsonl})
  --step1-order  Step 1's frozen test_unseen order (results/episode_order.txt)
  --step1-results Step 1 main run rung1_episodes.jsonl (per-episode results of the released model)
Writes into --out (the MAIN checkout's results/stopb-v1/):
  counts.json   counts and quantiles only (no ids, no coordinates, no labels): committed
  dev_set_ids.txt   the S3-12 development set ids in order (local, not committed)
  manifest.sha256   sha256 of every file written: committed

Usage: /opt/homebrew/bin/python3.11 src/stopb_counts.py --check3-dir ... --out ...
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stopb_lib as sb  # noqa: E402

MAX_GOAL_BOX_M = 1.5    # S3-10 (ii)
N_DEV_MAX = 300         # S3-12
N_STEP1 = 1000          # Step 1's first 1,000 ids of its frozen order


def read_csv(p: Path) -> list:
    with p.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_ids(p: Path) -> list:
    return [x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def batch_records(render: Path) -> list:
    recs = {}
    for line in (render / "episode_records.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            recs[r["episode_id"]] = r
    out = []
    for eid, r in recs.items():
        d = render / "episodes" / eid
        e = json.loads((d / "episode.json").read_text(encoding="utf-8"))
        steps = [json.loads(x) for x in (d / "steps.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        steps.sort(key=lambda s: s["step"])
        if not steps or steps[0]["step"] != 0:
            raise ValueError(f"{eid}: no step 0")
        out.append({"enclosed": len(e["source_inside_other_boxes"]) > 0, "los_start": bool(steps[0]["los"]),
                    "ever_los": any(s["los"] for s in steps), "visible_start": bool(r["visible_start"]),
                    "n_label_entries": int(e.get("n_label_entries", 1))})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in ("check3-dir", "step2-order", "step2-render", "step1-order", "step1-results", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args(argv)
    c3 = Path(a.check3_dir)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    inputs = {"scenes.jsonl": c3 / "scenes.jsonl",
              "test_unseen.csv": c3 / "check3_InteriorGS_test_unseen.csv",
              "train_seen.csv": c3 / "check3_InteriorGS_train_seen.csv",
              "step2_order": Path(a.step2_order), "step1_order": Path(a.step1_order),
              "step1_results": Path(a.step1_results),
              "step2_episode_records": Path(a.step2_render) / "episode_records.jsonl"}
    mirrored = sb.mirrored_scenes(inputs["scenes.jsonl"].read_text(encoding="utf-8").splitlines())
    test = sb.index_rows(read_csv(inputs["test_unseen.csv"]))
    train = sb.index_rows(read_csv(inputs["train_seen.csv"]))
    for name, rows in (("test", test), ("train", train)):
        bad = {r["depth_tol_primary_m"] for r in rows.values()} - {"0.15"}
        if bad:
            raise ValueError(f"{name}: unexpected primary tolerance {bad}")
    pool = read_ids(inputs["step2_order"])
    s1_order = read_ids(inputs["step1_order"])
    s1_first = s1_order[:N_STEP1]
    s1_results = [json.loads(x) for x in inputs["step1_results"].read_text(encoding="utf-8").splitlines() if x.strip()]
    if sorted(r["id"] for r in s1_results) != sorted(s1_first):
        raise ValueError("Step 1 results ids differ from the first 1,000 ids of its order")

    dev, n_dev_eligible = sb.dev_set(s1_first, test, mirrored, MAX_GOAL_BOX_M, N_DEV_MAX)
    counts = {
        "settings": {"max_goal_box_m": MAX_GOAL_BOX_M, "n_dev_max": N_DEV_MAX, "n_step1": N_STEP1,
                     "visible_column": "visible_primary (depth tolerance 0.15 m)"},
        "inputs_sha256": {k: sha256(p) for k, p in inputs.items()},
        "item2_mirrored": {
            "n_scenes": len(mirrored),
            "n_scene_records": sum(1 for x in inputs["scenes.jsonl"].read_text(encoding="utf-8").splitlines() if x.strip()),
            "n_test_unseen_episodes": sum(r["scene"] in mirrored for r in test.values()),
            "n_train_seen_sample_episodes": sum(r["scene"] in mirrored for r in train.values()),
            "n_in_step2_pool": sum(sb.scene_of(e) in mirrored for e in pool),
            "n_in_step1_first_1000": sum(sb.scene_of(e) in mirrored for e in s1_first),
            "n_in_dev_set": sum(sb.scene_of(e) in mirrored for e in dev),
        },
        "item3_training_pool": sb.filter_counts(pool, train, mirrored, MAX_GOAL_BOX_M),
        "item3_step1_first_1000": sb.filter_counts(s1_first, test, mirrored, MAX_GOAL_BOX_M),
        "item3_test_unseen_all_5000": sb.filter_counts(list(test), test, mirrored, MAX_GOAL_BOX_M),
        "item3_train_seen_sample_1000": sb.filter_counts(list(train), train, mirrored, MAX_GOAL_BOX_M),
        "item3_dev_set": {"n_eligible_in_step1_first_1000": n_dev_eligible, "n_dev": len(dev),
                          "n_dev_scenes": len({sb.scene_of(e) for e in dev})},
        "item3_test_remainder": sb.test_remainder(test, dev, mirrored, MAX_GOAL_BOX_M),
        "item1_step2_batch": sb.batch_item1(batch_records(Path(a.step2_render))),
        "step1_released_model": {"first_1000": sb.wall_time_summary(s1_results, test),
                                 "dev_set": sb.wall_time_summary(s1_results, test, dev)},
    }
    counts["item1_candidates_not_countable_on_mac"] = {
        "n_training_pool_after_filters": counts["item3_training_pool"]["all"]["n_kept_by_all_filters"],
        "n_dev_set": len(dev),
        "reason": "object boxes (InteriorGS labels) and scene meshes are not on the Mac; only the 12 Step 2 batch "
                  "episodes have per-episode records with the containing boxes and the line-of-sight test",
    }
    (out / "dev_set_ids.txt").write_text("".join(f"{e}\n" for e in dev), encoding="utf-8")
    (out / "counts.json").write_text(json.dumps(counts, indent=1) + "\n", encoding="utf-8")
    files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "manifest.sha256")
    (out / "manifest.sha256").write_text("".join(f"{sha256(p)}  {p.name}\n" for p in files), encoding="utf-8")
    print(json.dumps({k: counts[k] for k in ("item2_mirrored", "item3_dev_set", "item1_step2_batch")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
