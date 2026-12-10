# Note: why 3 LIBERO-Plus passes of the same trained model disagree

2026-12-10, worker of the vis-lab experiment session, branch `lp-pass-spread`. Read-only: nothing ran on Nautilus or any paid machine; the only thing run was `analysis/pass_spread.py` on this Mac over records already saved. Design: `PLAN.md` (committed before any record was opened for this look). Every number below is printed in `results/pass_spread_output.txt` (`analysis/pass_spread.py`, run with `/opt/homebrew/bin/python3.11 -I`); the tests are in `results/test_output.txt` ("all ok 10"). Labels: verified (this session, from the script's output or the named file), recalled (read in another document, not checked at its source), speculative (a lead or a reading, not shown). One training seed per model throughout; every model below was evaluated as 3 passes of the same trained model.

## In plain words

When we run one trained model three times over the same 10,030 LIBERO-Plus episodes, changing only the evaluation seed, the three success rates differ far more than coin-flip luck allows, for nine of the ten checkpoints. The disagreement is not one bad node, card, shard, day or retried pod: the gap between passes is the same size everywhere on the hardware and in time. It sits in the tasks instead: on a given task one pass can succeed often while another almost never does, and which pass wins changes from task to task. The code shows why that is possible: the evaluation seed fixes one starting-noise draw that every episode and every decision of the pass reuses, so a pass is a single fixed version of the policy rather than fresh randomness per episode. That shared draw is the leading explanation, but this look does not prove it: the seed also resets the simulator's random state the same way for every episode, and the simulator code is not on this Mac.

## Gate: recount against the logged rates (verified)

All ten checkpoints were recounted from the raw records with the existing readers' selection (stage 2: `part_a_reading.stage2_select`, the tested mirror of `lp_final.py`; first-frame: every pod log's records block, checked as `lp_reading.py` does), and every per-pass rate equals the logged one: joint `none`, DINOv3, C-RADIOv4, SigLIP 2 (stage 2 LOG line 993), DINOv3+C-RADIOv4 (line 1044), DINOv3+SigLIP 2 (line 1045); first-frame `none`, DINOv3, C-RADIOv4 (mask LOG lines 380 to 382) and DINOv3+C-RADIOv4 (pair README line 18). Each has 10,030 episodes with all three passes. SigLIP 2 and DINOv3+SigLIP 2 (joint mask) have three complete passes, so they are included.

## Q1: how large is the spread against sampling alone?

Null B (each episode its own success probability, the three passes independent draws given it) gives a pass rate a standard deviation of about 0.27 to 0.31 points; Null A (one common rate, the most generous to "just luck") about 0.48 to 0.50 points (verified).

| checkpoint | passes 41 / 42 / 43 | SD of the 3 rates | SD / Null B | Cochran's Q | permutation p |
|---|---|---|---|---|---|
| joint none | 50.229 / 48.136 / 54.128 | 3.041 | 11.21 | 167.47 | 0.0001 |
| joint DINOv3 | 49.970 / 34.536 / 40.718 | 7.768 | 24.94 | 829.21 | 0.0001 |
| joint C-RADIOv4 | 43.559 / 44.277 / 45.982 | 1.244 | 4.10 | 22.46 | 0.0001 |
| joint DINOv3+C-RADIOv4 | 47.827 / 42.672 / 36.740 | 5.548 | 18.20 | 441.51 | 0.0001 |
| joint SigLIP 2 | 36.919 / 40.538 / 47.318 | 5.279 | 17.85 | 424.97 | 0.0001 |
| joint DINOv3+SigLIP 2 | 47.976 / 44.447 / 45.932 | 1.772 | 5.92 | 46.67 | 0.0001 |
| first-frame none | 52.173 / 57.149 / 55.484 | 2.532 | 9.11 | 110.73 | 0.0001 |
| first-frame DINOv3 | 58.375 / 59.621 / 60.140 | 0.907 | 3.34 | 14.83 | 0.0009 |
| first-frame C-RADIOv4 | 62.752 / 62.004 / 61.615 | 0.578 | 2.07 | 5.69 | 0.059 |
| first-frame DINOv3+C-RADIOv4 | 59.212 / 58.933 / 60.927 | 1.080 | 3.72 | 18.43 | 0.0001 |

(verified; percentage points; 0.0001 is the smallest value 10,000 shuffles can give.) By the rule fixed in the PLAN (permutation p below 0.01), nine of ten checkpoints spread more than sampling alone; first-frame C-RADIOv4 does not reach it, though its spread is still about twice Null B's (verified).

Per-episode agreement (verified): all three passes agree on 56.2 to 66.8 percent of episodes, against 25.0 to 29.4 percent if every episode had the same success rate (Null A). So most episodes are reliably easy or reliably hard, and the disagreement lives in the minority with mixed outcomes. Per pair of passes, agreement is close to Null B's expectation given each episode's count (the per-pair lines of the output); the departure shows in who wins the mixed episodes: for joint DINOv3, pass 41 succeeds where pass 42 fails on 2,250 episodes and the reverse on 702 (McNemar p 2.01e-187); for joint `none`, 42 against 43 is 835 against 1,436 (p 9.22e-37) (verified).

## Q2: what does the evaluation seed change? (read from the code)

The selected logs were written by two source commits: `2a9c058` for every joint-mask checkpoint and `92edabc` for every first-frame checkpoint (verified, the `SRC_GIT_COMMIT` lines, printed per checkpoint in the gate lines of the output). `src/rollout.py` is identical at the two commits and `src/lp_eval.py` too; only `src/proxy_wam.py` differs, by the action-mask switch (verified, `git diff --stat 2a9c058 92edabc`). Read at `2a9c058`:

1. **Policy starting noise, shared by the whole pass (verified).** `request_noise(eval_seed, channels)` (rollout.py lines 112 to 118) seeds one CPU generator for the video noise and one for the action noise with the evaluation seed. `Policy.start_noise` draws it once per (evaluation seed, channels) and reuses the same tensors for every inference call (lines 314 to 319; the module docstring, lines 18 to 20, says so: "Reseeding gives the same tensors every call"). So all 10,030 episodes of a pass, and every replanning call inside each episode, start denoising from one and the same noise. The denoising itself has no other random draw: `infer_actions` clones the given noise and runs ten scheduler steps (`src/proxy_wam.py` at `2a9c058`), and the FastWAM 7faa711 scheduler step is `sample + model_output * delta` (`scheduler_continuous.py`, a copy of that commit in this session's scratchpad); the Wan VAE encode returns the mean, not a sample (`wan_video_vae.py` line 1000 to 1008, same copy). Within a pass the policy is therefore one fixed, deterministic function of what it observes (up to GPU arithmetic).
2. **The action noise is the same tensor for every model at a given seed (verified).** Its shape is (32, 7) whatever the model, and its generator is seeded with the evaluation seed only. The video noise has a channel count that depends on the model. Its first 48 channels (the VAE latent channels, which every model has) are the same values whatever the channel count: `analysis/noise_prefix_check.py` calls `request_noise` for seeds 41, 42, 43 at 48 channels against 58, 64, 68 and 74 and finds the action noise equal and the first 48 video channels equal, largest absolute difference 0, in all twelve comparisons (verified, `results/noise_prefix_output.txt`; added by the experiment session with the training venv's torch, CPU generator, after the worker's note; the models' own channel counts were not looked up, the four larger counts are examples). So at one evaluation seed every model starts from the same action noise and the same noise on its VAE channels; only the extra encoder channels' noise is its own.
3. **Simulator seeding, the same for every episode of a pass (verified for the calls; effect not checked).** `libero_env` calls `env.seed(eval_seed)` (line 379) and `run_episode` sets `random`, `numpy` and `torch` global seeds to the evaluation seed at the start of every episode in the simulator worker (lines 392 to 395). What `env.seed` changes inside LIBERO-Plus, and whether the simulator or a perturbation draws random numbers during a rollout, could not be read: the LIBERO-Plus code (github.com/sylvestf/LIBERO-plus @ 4976dc3) is not on this Mac (not under ~/Desktop/research or ~/stacking-data, and `/opt/homebrew/bin/python3.11` has no `libero` or `robosuite` module).
4. **Not changed by the seed (verified).** The episode list (`make_jobs` puts every episode under every seed), the initial state (index 0 of the task's init states for every seed, line 367), the instruction, and the job order (`order_jobs` shuffles with `--order-seed`, 0 in every log read here: "order seed 0").

Is anything shared across all episodes of a pass that could move the whole pass together? Yes: the policy's starting noise (item 1), shown by the code. The per-episode simulator seed (item 3) is also identical across a pass's episodes, but whether it matters is unknown. That the starting noise moves success rates is a lead, not shown: no run here varies it alone (speculative). One earlier measurement points the same way: the imagined-future test found that open-loop action error changes with `request_noise` 41, 42 or 43, by a largest-over-smallest ratio of 1.0627 to 1.4455 across the joint checkpoints (stage 2 LOG line 1166; recalled, read there, not rerun).

## Q3: where does the disagreement sit?

**Not in time inside a pod (verified).** The three passes ran interleaved inside every shard, not one after another: the mean relative position of each pass's records in its shard file is 0.499, 0.502 and 0.499, and the largest gap between passes inside one shard is 0.034 (the same job order for every checkpoint). So "pass" is not confounded with time in the pod.

**Not in one shard, node, card, day or retried pod (verified).** Each record's outcome minus its episode's mean over the 3 passes gives a pass effect that can be compared across groups the record belongs to. Over all ten checkpoints and six groupings (shard, node, card, earlier against final attempt of a resumed shard, pod start date, third of the shard file), 168 tests of "the same pass effect in every group" give 1 below 0.01 (first-frame DINOv3 by node, pass 43, p 0.00408), about what chance gives (1.7 expected). Example: joint DINOv3's pass 41 sits 8.23 points above its episode means overall and between 6.67 and 9.78 in each of the 16 shards. The node of 17 of the 160 final attempts (logs read back from the volume) is in neither the ledger nor a pod JSON and shows as "unknown"; records written by an earlier attempt of a resumed shard are grouped as such (verified, the shard tables in the output).

**In the tasks and perturbation categories (verified).** Within each category, suite and task, Cochran's Q on the episodes is large, and the pass effect differs between groups far beyond chance: for all ten checkpoints the task-level test (sum of the 40 task Qs minus the overall Q, 78 degrees of freedom) gives between 752.8 and 2,243.7, where about 78 would be expected. Between 23 and 38 of the 40 tasks show a pass difference with p below 0.01. Examples of single tasks: joint DINOv3+C-RADIOv4 on "put the white mug on the left plate and put the yellow and white mug on the right plate" 43.2 / 0.0 / 0.3 percent; joint DINOv3 on "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate" 56.8 / 23.2 / 6.4; first-frame C-RADIOv4, whose overall passes agree, on "put the wine bottle on the rack" 60.6 / 12.3 / 30.1. So a pass is good at some tasks and bad at others, and the overall rate is what is left after these partly cancel (speculative as a reading of the numbers above).

## Q4: is the pattern the same across models and masks?

**Same shape, different size (verified).** All ten show the same picture: no hardware or time pattern, strong task-by-pass effects. The spread is larger under the joint mask (SD of the three rates 4.10 to 24.94 times Null B's) than under the first-frame mask (2.07 to 9.11), and within the first-frame checkpoints the no-encoder model spreads most (9.11).

**Which pass is best is not shared (verified).** Joint mask: pass 43 is best for `none`, C-RADIOv4 and SigLIP 2; pass 41 for DINOv3, DINOv3+C-RADIOv4 and DINOv3+SigLIP 2. First-frame mask: pass 42 for `none`, 43 for DINOv3 and the pair, 41 for C-RADIOv4.

**Some families move together (verified).** Correlation of the per-task pass effects between checkpoints: 0.45 to 0.73 within the four first-frame checkpoints, 0.35 to 0.57 within the three joint checkpoints that hold DINOv3, and -0.26 to 0.36 for all other pairs. At the episode level, two checkpoints run with the same evaluation seed agree more often than with different seeds by 2.09 to 4.25 points within the first-frame checkpoints and 4.25 to 6.99 within the joint DINOv3 family, and by -1.07 to 3.10 for all other pairs.

A reading, not shown (speculative): under the first-frame mask the action part cannot read the video noise (recalled, mask LOG done check (iii), as quoted in the future-conditioning PLAN), so the first-frame models share only the action noise and the simulator seeding for a given evaluation seed, both identical across models (Q2 items 2 and 3); that fits their shared per-task pass effects. Item 2 now shows that all joint models share the noise on their VAE channels at a given seed, so shared video noise alone does not explain why the joint DINOv3 family moves together more than the other joint pairs. Both readings are leads.

## What this means for how we read results (speculative; a plan question for the lead and the owner, nothing built)

Each pass behaves like one fixed draw of the policy's noise rather than 10,030 independent tries, so three passes are closer to three samples than to 30,090. A difference between two checkpoints that is smaller than the pass-to-pass spread of either is not separable from this effect with three passes. Ways out, for the lead and the owner to weigh, not done here: more passes per checkpoint, or drawing the starting noise per episode (which would change the evaluation protocol taken from Fast-WAM, rollout.py lines 18 to 20). Separating the starting noise from the simulator seeding would need new rollouts with one held fixed while the other changes.

## Departures from the PLAN

- Q3 by shard, node, card, attempt, date and position: the PLAN planned per-group Cochran's Q on episodes. An episode's three passes usually sit in different shards (the job shuffle spreads them), so these groupings are done on records instead: each record's outcome minus its episode mean, with its Null B variance, compared across groups per pass (docstring of `record_groups`). Category, suite and task stay episode-level Cochran's Q as planned.
- Q4: the PLAN named the correlation of per-category McNemar differences; the script correlates each group's three pass rates minus their mean, per category and per task, and adds the episode-level same-seed agreement comparison. Both were chosen after the records were open (verified that they were not in the PLAN).
- The share of the overall difference per group was not printed as such; the per-group pass effects are printed instead.

## Not checked, and why

- The LIBERO-Plus environment code (what `env.seed` and the global seeds change in the simulator): not on this Mac (Q2 item 3).
- Whether the video starting noise of different models shares leading values: checked after the worker's note with the training venv (Q2 item 2); the worker's own Python had no torch.
- How much the starting noise alone moves success: needs new rollouts; out of scope (read-only look).
- The node of 17 of 160 final attempts, read back from the volume (no node in the ledger, no pod JSON).
- The stage 2 selection on made-up logs is not retested here; it is `part_a_reading.stage2_select`, whose own test compares it with `lp_final.py` (recalled from that file's docstring).

## Reproduce

`/opt/homebrew/bin/python3.11 -I analysis/pass_spread.py` (reads the records from the main checkout, the job-times ledger from this branch's `compute/`; about 10 s) and `/opt/homebrew/bin/python3.11 -I analysis/test_pass_spread.py`.
