# side-loop-v1: the capped driving test from our own starts

The closed loop of PLAN amendment "2026-12-26: the source beside or behind" (items 7 to 9), read by the bar of "2026-12-25: heading after 2 m": every start is driven with ears intact, ears exchanged and audio off, until the robot has walked 2 m or answered 8 queries. Code: `src/side_loop.py`, `src/walk_cap.py`, `src/side_loop_blocks/passes.sh`; values: `config-eval-side.yaml`; the services, the client and the server are eval-fs1's.

**Not approved, and not ready to rent.** Missing: the new weights and the statistics saved with them, the sound of the starts (`RUN-side-probe.md`), the owner's decision about a microphone noise, a quote with its own yes. The `pending` values of `config-eval-side.yaml` hold these places, and `check-config` refuses the file while one is left. If the noise is decided, the render service has to add it before this sheet is used.

## 1. On the Mac, free

    cd <CODE>/$E/src && <PY> -m unittest test_side_loop test_heading_2m test_stope test_eval_fs1
    <PY> side_loop_dryrun.py run --results <MAIN>/$E/results --check3 <check3_full> --inputs <MAIN>/$E/results/side-probe-inputs --n 24 --work <new local folder> --out <transcript>
    <PY> side_loop.py starts --inputs <MAIN>/$E/results/side-probe-inputs --windows <MAIN>/$E/results/side-probe-v1/<windows.jsonl> --gn-matrix <InteriorGS parquet of the set> --set development --out-dir <D>

The last one drops the starts that are not audible and writes `<D>/ids.txt` in the frozen order. **Its `counts.json` is written into PLAN before the loop.** `<D>` holds ids and stays local. The first two must end with OK and DRY RUN PASSED.

## 2. On the machine

Machine, stop timer, upload, set-up, R-E (a) and the plumbing check as `RUN-eval-fs1.md`, with `config-eval-side.yaml` and `<D>` beside the inputs. The scene files are those of the starts' rooms. Then, in the evaluation's environment:

    python side_loop.py exp-config --base <GN0>/<test_unseen.yaml> --parquet <D>/starts.parquet --out <D>/exp-config.yaml
    nohup bash side_loop_blocks/passes.sh <ROOT> <D> ../config-eval-side.yaml <COMMIT> -- <the audio arguments of stope_run.sh, as in RUN-eval-fs1.md> > passes.log 2>&1 < /dev/null &

`passes.sh` drives the first 4 starts, checks them, then all starts intact, exchanged and off, each checked when it ends, and reads the three together. Starts without an outcome are driven once more. A few minutes in, the GPU must be busy.

| Exit | Meaning | What then |
|---|---|---|
| 0 | read | `<ROOT>/read.json`: the difference, the claim allowed by item 7, and beside it, without a bar, the parts, the angles, the first block, how the walks ended |
| 5 | the first 4 starts did not all end as written | copy off, destroy, back to hear-planning |
| 6 | a check said no (`steps.log` names it), nothing is read | the same |

## 3. What a check refuses

A place or heading at the start other than the drawn one (0.05 m, 0.1 degrees); a first sound window that differs between the conditions before the ears are exchanged or the audio is switched off; a source on the other side; a mesh that is not the repaired one; a noise seed that is not 1140 or not logged; audio changed on its way to the server; frames or queries missing; an end that is not the cap's or one of the model's own.

A start that fails twice in one condition is left out of all three and counted.

## 4. Not covered on the Mac

The real simulator, encoder, server and model. In the dry run they are made up (`side_loop_dryrun.py` says which parts are real), so it shows that the pieces fit and that the reader finds what was put in, and nothing about our model.
