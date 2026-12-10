# Plan: why do 3 passes of the same trained model disagree on LIBERO-Plus? (a read-only look at existing records)

2026-12-10, by a worker of the vis-lab experiment session, branch `lp-pass-spread`, base `6f2fc32` (origin/main, which contains `62da52c`). Paths are relative to `world-model-stacking-encoders/`. Labels: verified (this session, from a file or from this folder's script output), recalled (relayed or remembered, not opened here), speculative (a guess or reasoning not measured).

**Read-only.** Nothing runs anywhere: no kubectl, no Job, no pod, no rollout, no GPU, no download. The look reads records already on this Mac and the source code, and runs one stdlib/numpy script on the Mac.

**Test-set use.** These LIBERO-Plus outcomes were already read for the experiments that produced them. No checkpoint, threshold or hyperparameter is chosen from this look. Every cause named here is a lead unless the code or the records show it. If the look points to a change in how we evaluate (for example, how the evaluation seed is used), that is a plan change for the lead and the owner, not something this worker builds.

**Order.** This PLAN is committed before any record is opened for this purpose. The per-pass rates were already known to the lead before this look (for example joint-mask DINOv3 at 49.970, 34.536 and 40.718 percent for evaluation seeds 41, 42 and 43, stage 2 LOG line 993, recalled from the task brief); nothing else about the records is known to this worker when this is written.

## In plain words

One trained model was run three times over the same 10,030 LIBERO-Plus episodes, changing only the evaluation seed. If each run were just a fresh coin flip per episode, the three success rates should land within about a point of each other. Some land 15 points apart. This look asks whether the three runs are really independent draws, what the seed actually changes in the code, and where in the records the disagreement sits.

## Records and readers

- Joint mask (stage 2), training seed 0: `experiments/2026-11-15-pretrained-start-pairings/results/lp/<none|dinov3|c-radiov4|dinov3-c-radiov4>-s0/` (gitignored, read from the main checkout by absolute path). Final-attempt selection as that folder's `lp_final.py`, mirrored by `experiments/2026-12-07-future-conditioning-diagnosis/analysis/part_a_reading.py`. `siglip2-s0` and `dinov3-siglip2-s0` are included only if they have three complete passes; the note says which.
- First-frame mask, `none`, `dinov3`, `c-radiov4`: `experiments/2026-11-30-action-first-frame-mask/results/lp/` (reader `analysis/lp_reading.py` there).
- First-frame mask, the pair `dinov3+c-radiov4`: `experiments/2026-12-04-first-frame-mask-pair/results/lp/` and `results/reading/bodies/lp/` (readers `analysis/pair_reading.py`, `analysis/pair_also_reported.py`, cutter `results/tools/cut_bodies.py` there).
- Pod JSON files beside the logs (node, times), `compute/nautilus-job-times.csv` (per-pod rows), `SRC_GIT_COMMIT` lines in the pod logs.

**Gate.** `analysis/pass_spread.py` first recounts every pass's successes and episodes from the raw records with the same final-attempt rule as the existing readers. Every recounted per-pass rate must equal the logged one (stage 2 LOG line 993 for joint `none`, `dinov3`, `c-radiov4`; line 1044 for the joint pair; the first-frame experiments' READMEs or LOGs for the first-frame checkpoints). If one does not, the look stops there and the mismatch is reported to the lead; nothing below is computed for that checkpoint.

## Notation and the null model ("sampling alone")

For one checkpoint, let i = 1..N index the episodes present in all three passes (matched by the episode identity fields the existing readers use; N should be 10,030, and the number matched is printed), j in {41, 42, 43} the evaluation seed, and x_ij in {0, 1} the final-attempt success. k_i = x_i41 + x_i42 + x_i43. Pass rate r_j = sum_i x_ij / N.

"Sampling alone" is stated two ways, and both are reported.

- **Null A, one common rate.** Every outcome is an independent Bernoulli draw with the pooled rate p = mean of the three pass rates. A pass rate then has standard deviation sqrt(p (1 - p) / N). This ignores that episodes differ in difficulty. Because sum_i p_i (1 - p_i) <= N p (1 - p) for any per-episode p_i with mean p, Null A's spread is the largest that independent draws can give at this rate, so it is generous to the "just sampling" explanation.
- **Null B, each episode its own probability (the main null).** Episode i has its own success probability p_i (unknown, any value), and the three passes are independent draws given p_i, so the three outcomes of an episode are exchangeable. Conditional on each k_i, every arrangement of k_i successes over the three passes is equally likely, independently across episodes. Under this null:
  - each pass total T_j = sum_i x_ij has mean sum_i k_i / 3 and variance sum_i k_i (3 - k_i) / 9, so the null standard deviation of a pass rate is sqrt(sum_i k_i (3 - k_i) / 9) / N;
  - Cochran's Q = 2 * (3 * sum_j T_j^2 - (sum_j T_j)^2) / (3 * sum_i k_i - sum_i k_i^2) is approximately chi-square with 2 degrees of freedom; its p-value is reported from that and from a Monte Carlo permutation test (within each episode, shuffle the three outcomes; 10,000 shuffles, numpy generator seed 0);
  - for each pair of passes (a, b), the McNemar counts n_ab = #(x_a = 1, x_b = 0) and n_ba = #(x_a = 0, x_b = 1); under the null n_ab is Binomial(n_ab + n_ba, 1/2) given n_ab + n_ba; two-sided exact p-value.
- **Per-episode agreement.** Observed: the share of episodes with k_i in {0, 3} (all three passes agree) and, per pair, the share with x_a = x_b. References: (1) under Null A, p^3 + (1 - p)^3 for all three and p^2 + (1 - p)^2 per pair; (2) under Null B, the expected per-pair agreement given the k_i, which is (1 / N) sum_i [k_i (k_i - 1) + (3 - k_i)(2 - k_i)] / 6, the same for every pair. Three-way agreement under Null B is not separately testable (it is fixed by the k_i), so the pass question is carried by the per-pair agreement, McNemar and Cochran's Q. Agreement far above reference (1) says episodes have stable difficulty; per-pair agreement or McNemar splits that differ from reference (2) say the passes are not exchangeable.
- **Fixed in advance.** "Larger than sampling alone" means the Cochran's Q permutation p-value is below 0.01. The ratio of the observed standard deviation of the three pass rates to Null B's is reported beside it. No other threshold is used.

## Questions and what is computed

1. **How large is the pass-to-pass spread, against sampling alone?** For every 8-layer checkpoint with three complete passes (joint and first-frame mask; `none`, `dinov3`, `c-radiov4`, `dinov3+c-radiov4`; plus `siglip2` and `dinov3+siglip2` joint if complete): N, successes and rate per pass (the gate), range and standard deviation of the three rates, Null A and Null B standard deviations, their ratios, Cochran's Q with both p-values, per-pair McNemar counts and p-values, and the agreement shares with both references.
2. **What does the evaluation seed change?** Read from `src/rollout.py`, `src/lp_eval.py` and what they call, at the source commit that wrote the records (`SRC_GIT_COMMIT` in each pod log, read with `git show <commit>:<path>` where the code differs from main), and the LIBERO-Plus environment code if it is on this Mac (the note says if it is not). For each place the seed enters: the policy's starting noise (video and action), the simulator, the episode list and order, initial states, anything else. In particular: is any random draw shared by every episode of a pass (for example one starting-noise tensor reused for every request), which would move a whole pass together? Code reading only; nothing is run.
3. **Where does the disagreement sit?** For each grouping available in the records and pod files (perturbation category, suite, task, shard, pod, node, card, date, start time within the run, attempt count of the shard): per-pass rates in each group, each group's Cochran's Q and McNemar difference n_ab - n_ba per pass pair, and the share of the overall difference each group carries against its share of episodes. Whether the passes ran one after another inside a shard (from record order or timestamps), so that pass is confounded with time in the pod; if so, success against position within the pod. Whether resumed or retried shards differ from single-attempt shards. Whether the pass difference is in one shard, pod or node, or spread everywhere.
4. **Is the pattern the same across models and masks?** The Q1 numbers side by side for all checkpoints; whether the same evaluation seed is best or worst across checkpoints; and, for checkpoints that share episodes, whether the per-category pass differences of one checkpoint correlate with another's (Pearson correlation of the per-category n_ab - n_ba, printed).

## Deliverables

- `analysis/pass_spread.py`: stdlib and numpy only, run with `/opt/homebrew/bin/python3.11 -I`, reads the records by absolute path, prints every number the note uses.
- `analysis/test_pass_spread.py`: tests the statistics and the record parsing on made-up records (including one with a planted pass-level shift and one without).
- `results/pass_spread_output.txt` and `results/test_output.txt`: the full printed output (small text only; no raw record is copied into the repo).
- `NOTE.md`: per question, what the records and code show, each statement labelled, numbers only from the script's output, causes named as leads unless shown.

## Limits

One training seed per model; three passes per checkpoint. A pass-level effect, if found, is measured on these checkpoints only. Code reading can show what the seed feeds; it cannot by itself show how much each shared draw moves the success rate (that would need new rollouts, which are out of scope).

## Amendment (2026-12-10)

Written after the records were open, after an independent review of the first note. The four questions, the nulls and the threshold above are unchanged. The review found that the chance baseline for "SD / Null B" was too small (the expected sample SD of three passes under Null B is the square root of 1.5 times a single pass's variance, because the three totals sum to a constant); the script now uses the corrected baseline and reads the logged rates from the LOG and README files at run time. Added at the reviewer's request, descriptive only and not part of the four questions: (A) the same gate, the Q1 statistics and the per-task test on the three clean LIBERO passes of the four first-frame checkpoints; (B) whether every failure ran to the step limit; (C) the number of mixed episodes beside each task's Q; (D) per checkpoint the mean of the three passes, and per evaluation seed the differences DINOv3 minus none, C-RADIOv4 minus none and DINOv3+C-RADIOv4 minus none, for the joint and the first-frame mask, with their mean. NOTE.md marks these sections as added after the records were open.
