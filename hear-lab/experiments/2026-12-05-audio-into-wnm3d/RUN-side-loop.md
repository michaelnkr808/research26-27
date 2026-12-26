# side-loop-v1: the capped driving test from our own starts

The closed loop of PLAN amendment "2026-12-26: the source beside or behind" (items 7 to 9), read by the bar of "2026-12-25: heading after 2 m": every start is driven with ears intact, ears exchanged and audio off, until the robot has walked 2 m or answered 8 queries. Code: `src/side_loop.py`, `src/walk_cap.py`, `src/side_loop_blocks/passes.sh`; values: `config-eval-side.yaml`; the services, the client and the server are eval-fs1's.

**Not approved, and not ready to rent.** Missing: the new weights and the statistics saved with them, the sound of the starts (`RUN-side-probe.md`), a quote with its own yes. The `pending` values of `config-eval-side.yaml` hold these places, and `check-config` refuses the file while one is left. The hiss in both ears (PLAN amendment 2026-12-26) is built in: the render service adds it, and the encoder service refuses weights whose training config names another hiss or none.

## 1. On the Mac, free

    cd <CODE>/$E/src && <PY> -m unittest test_side_loop test_heading_2m test_stope test_eval_fs1
    <PY> side_loop_dryrun.py run --results <MAIN>/$E/results --check3 <check3_full> --inputs <MAIN>/$E/results/side-probe-inputs --n 24 --work <new local folder> --out <transcript>
    <PY> side_loop.py starts --inputs <MAIN>/$E/results/side-probe-inputs --windows <MAIN>/$E/results/side-probe-v1/<windows.jsonl> --gn-matrix <InteriorGS parquet of the set> --set development --out-dir <D>

The last one drops the starts that are not audible and writes `<D>/ids.txt` in the frozen order. **Its `counts.json` is written into PLAN before the loop,** with what "audible" means there: the first query's window and its newest second, both above the limit, as in the probe. `<D>` holds ids and stays local. The first two must end with OK and DRY RUN PASSED.

## 2. On the machine

Machine, stop timer, upload, set-up, R-E (a) and the plumbing check as `RUN-eval-fs1.md`, with `config-eval-side.yaml` and `<D>` beside the inputs. The scene files are those of the starts' rooms. Then, in the evaluation's environment:

    python side_loop.py exp-config --base <GN0>/<test_unseen.yaml> --parquet <D>/starts.parquet --out <D>/exp-config.yaml
    nohup bash side_loop_blocks/passes.sh <ROOT> <D> ../config-eval-side.yaml <COMMIT> -- <the audio arguments of stope_run.sh, as in RUN-eval-fs1.md> > passes.log 2>&1 < /dev/null &

`passes.sh` drives the first 4 starts, checks them, then all starts intact, exchanged and off, each checked when it ends, and reads the three together. All paths must be absolute. The client stops at a start that fails: that start is tried once more, and if it fails again it is set aside (`<ROOT>/<condition>.aside`), the rest is driven on, and it is left out of all three conditions. Each try is one more load of the server. More than 3 such starts or more than 10 further tries in one condition, or a client that does not begin twice in a row, end the run. A few minutes in, the GPU must be busy.

| Exit | Meaning | What then |
|---|---|---|
| 0 | read | `<ROOT>/read.json`: the difference, the claim allowed by item 7, and beside it, without a bar, the parts, the angles, the first block, how the walks ended |
| 5 | the first 4 starts did not all end as written, more than 3 starts failed twice or more than 10 further tries were needed in a condition, or the client did not begin | copy off, destroy, back to hear-planning |
| 6 | a check said no (`steps.log` names it), nothing is read | the same |

## 3. What a check refuses

A place or heading at the start other than the drawn one (0.05 m, 0.1 degrees); a first sound window that differs between the conditions before the ears are exchanged or the audio is switched off; a source on the other side; a mesh that is not the repaired one; a noise seed that is not 1140 or not logged; exchanged ears that gave the model the same as intact ones; audio that was on with "off" or off with the others; audio changed on its way to the server; frames or queries missing; an end that is not the cap's or one of the model's own.

## 4. Not covered on the Mac

The real simulator, encoder, server and model; a blocked robot and GN0's backing up (only in the tests); the place of a start on the simulator's own map (the dry run fits the map to it; the review of #277 checked all 221 development starts against the maps logged in eval-fs1-r2). In the dry run they are made up (`side_loop_dryrun.py` says which parts are real), so it shows that the pieces fit and that the reader finds what was put in, and nothing about our model.
