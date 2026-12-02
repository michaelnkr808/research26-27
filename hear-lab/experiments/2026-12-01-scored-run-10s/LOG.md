# Experiment log: first scored run (three scenarios, 10 s)

Step-by-step record of running this experiment (rentals, errors, reruns, exact numbers). Append-only, newest at the bottom. The direction's `../../LOG.md` keeps short summaries that point here. Entry template: `_standards/04-documentation.md`.

<!-- Skeleton for the run entry:

## YYYY-MM-DD [agent, lead, experiment] (run <name>: <one-line outcome>)
**Approvals.** (the lead's confirmation of S1 to S6, the rental yes)
**Compute.** (machine, GPU, price per hour, created, destroyed, hours, cost, the estimate given beforehand)
**Code.** (branch, commit, the pinned revisions as run)
**Clips.** (clip check: failed clips, classes kept, flips against the lead's Mac measure)
**Place-only and render.** (pairs per scenario, index skips, retries, TOO_FEW scenarios, timing)
**Peaks and loader.** (peaks.json, loader_check.json, the loader read)
**Model.** (runs, parser check, timing)
**Result.** (verdicts and headlines from score_summary.json)
**Copy-off.** (manifest check)
**Not done.**
-->

## 2026-12-01 [agent, lead, experiment] (Mac place-only pass: crashed on an unmeshable scene; with the mesh skip 60, 60, 60 pairs; nothing paid)
**Approvals.** S1 to S6: the lead's "1. yes to all", passed on by the planning lead 2026-12-01 (PLAN amendment, commit 2d33611). Mac place-only pass: the lead's "2. yes" in the same reply. Mesh skip: the planning lead's OK of 2026-12-01 (PLAN amendment of that date). The user typed "merge 120" and the rental yes ("3. yes") in the experiment window, 2026-12-01 local; the rental is held until the place-only pass on the merged mesh-skip commit gives at least 40 pairs per scenario.
**Compute.** The Mac only (no paid service). Room files: InteriorGS `structure.json` and `labels.json` of the 98 scenes of the frozen order at revision 334dfeea4e0241033b4e5de97c01bc7c9c080530 with the Mac's saved Hugging Face login (11 s, 196 files, none missing), into `results/inputs/scenes/` (local only). RLR material config `mp3d_material_config.json` at rlr-audio-propagation 4fd446b4abb5c71fb7a232a083bbddd65f25fc6f (git blob 9fcff96f4397220a5d180da56735a3727b821179, 59,655 bytes), the only RLR file the place-only path reads, fetched into the scratchpad. The route A scene list (`../2026-11-20-route-a-checks/results/.../scenes.jsonl`, gitignored) was linked into the worktree; pick_scenes `--check` "order OK" (98 scenes, sha256 6aaa2e87...).
**Clips.** `prepare_run.py clip-check` on the Mac (commit 2d33611): 60 clips; 5 fail the 1.0 s rule (ls_174_50561_0008, ls_1462_170145_0000, ls_2035_152373_0009, ls_2086_149220_0010, ls_6319_64726_0018); kept speech 35, vacuum_cleaner 5, washing_machine 5, clock_alarm 5, dog 5; no difference from the lead's Mac measure. Exit 0.
**Place-only, first try** (code at 2d33611, `results/mac-place/place-only-crash-console.log`, local): a_gap pairs 00 to 08 placed, then exit 1 at scene 0810_841216 (order index 10): `geometry.triangulate_polygon` raised "ear clipping failed (polygon not simple?)". The generator raised instead of skipping; the rented run would have stopped the same way.
**Place-only, second try** (2d33611 plus an uncommitted, broad catch of any ValueError from the mesh build, run only to count pairs for the planning lead): exit 0 in 208 s; a_gap 60, b_cross 60, c_same_class 60 pairs; no index skips; order not exhausted; nothing TOO_FEW. Six scenes skipped as unmeshable, the same six in every scenario that reached them: ear clipping failed in 0810_841216, 0245_841008, 0483_840994, 0802_840243, 0898_841277 (order indices 10, 17, 25, 56, 59); "too many values to unpack (expected 2)" in 0273_840788 (index 49; four of its 26 walls are polylines with 6, 31, 31 and 24 points, the only such scene of the 98). The planning lead asked for the catch to match the ear-clipping error only and for the polyline case to be a specific pre-check; both approved and committed with a test (PLAN amendments of 2026-12-01). Other skips were "no valid listener pose", as designed.
**Not done.** The place-only pass on the merged mesh-skip commit (it decides the rental); the rental and run.
