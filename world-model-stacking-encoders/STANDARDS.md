# Stacking Encoders: Topic Standards

> These rules extend the general standards in `../_standards/`. A rule that *relaxes* a general rule must name it and say why.

## Scope
- **Research question:** see `README.md` (decisions/006, 2026-11-12).
- **In scope / out of scope:**
  - **In:** frozen vision encoders; feature-level combination (concatenation); cheap pre-training diagnostics (CKA, conditional probe gain); LIBERO / LIBERO-Plus.
  - **In:** the fusion step of a world action model that starts from the pretrained Wan 2.2 video transformer (decisions/005).
  - **Out for now:** training or fine-tuning encoders; output-averaging ensembles; real-robot evaluation; the specialist-vs-generalist question (H-D) unless it falls out cheaply.

## Domain sources
- Key venues, journals, or conferences: CoRL, RSS, ICRA (robot learning); NeurIPS, ICLR, ICML; CVPR, ICCV (transferability and model selection). arXiv preprints are common; flag them as not peer reviewed (`02`).
- Canonical references or textbooks:
  - liu2026what: the motivating paper; its tables are transcribed and checked in `literature/`.
  - agostinelli2022transferability: closest prior work on choosing model combinations without training (note in literature/notes/; not in references.bib until read, LOG 2026-11-06 [agent, docs] (references.bib cut ...)).
  - For CKA: Kornblith et al. 2019 (recalled, not yet in references.bib; add before citing; still not added as of 2026-11-09; CKA is used throughout, so add before any write-up).
- Trusted datasets or benchmarks: LIBERO (4 suites; HDF5 demos), LIBERO-Plus (perturbation categories; the paper's evaluation). Feasibility work uses libero_goal only (decision 002).
- Sources to treat with caution:
  - liu2026what's composition numbers: one trained checkpoint per combo; the 3 seeds are evaluation seeds.
  - Encoder model cards: variants and resolutions are often unstated.
  - Anything recalled about related work (Cambrian-1, Theia, LogME, etc.) until it's read.
  - alphaXiv's MCP server (connected by the user 2026-11-19, user scope; docs page https://www.alphaxiv.org/docs/mcp, read once through a helper agent on 2026-11-19, not tried): a search and reading aid, not a source. Its paper tool returns an AI-generated report by default: treat that as a lead. A paper fact, number or quote goes into the repo only after it is checked against the paper's own text (the tool's full-text output, or the arXiv PDF or HTML), and the claim is labelled by what was actually read. Its search results are leads like any other search. Agents use its read tools only; nothing in the user's alphaXiv account (follows, folders, saved papers) is changed unless the user asks. Its quota and data handling are not stated on the docs page.

## Methods and evaluation
- Standard baselines (every comparison of predictors includes): (1) B's single-encoder score; (2) symmetric CKA(A, B); (3) the paper's objective-overlap reasoning, coded as a label before seeing results; (4) random ranking.
- Metrics (and why):
  - **Diagnostics:** debiased linear CKA (similarity); action-probe test R² and gain(B|A) (conditional task information, asymmetric).
  - **Predictor quality:** rank correlation (Spearman, or Kendall τ as in agostinelli2022) between predictor and measured combo gain, plus whether the sign of harmful combos is predicted. We use rank metrics because only the ordering matters for choosing combos.
- Required statistical tests or number of runs:
  - Demo-level bootstrap CIs (≥1,000 draws) on every probe number. Frames within a demo are correlated, so frame-level CIs are invalid.
  - Proxy-policy ground truth needs ≥3 training seeds per combo (`07`). Overridden for the stage 2 first pass (2026-11-18), for the action first-frame mask experiment (2026-11-30), and for the first-frame-mask pair run (2026-12-04) only ("Overrides of general standards" below).
  - With 7 pairs, report the tally and don't claim significance.
- Known pitfalls in this field (leakage, confounds, etc.):
  - Treating low similarity as complementarity (mentor point 1).
  - Splitting probe train/test by frame instead of by demo (leakage).
  - Feature dimensionality differences, e.g. RADIO summary 2304-d vs 1024-d: concatenation changes probe capacity, so compare at matched dimensions or with regularization tuned on validation.
  - Single-checkpoint published labels.
  - Domain shift between clean libero_goal features and LIBERO-Plus labels.
  - Image orientation in LIBERO HDF5 (OpenGL convention; rotate 180°).

## Tools and environment
- Languages, libraries, hardware: Python 3.11.14; PyTorch 2.7.1 (CUDA 12.8 build on the cluster), h5py, transformers 4.57.6, timm, open_clip_torch, numpy 2.2.6, with the full pin list in `experiments/2026-10-27-proxy-calibration/requirements.txt` (versions as used on the Mac, 2026-10-28). One Job, the tally extraction Job, pinned `transformers==5.18.0` because SAM 3 is not in 4.57 (comment in `experiments/2026-10-19-feasibility-tally/extract-job.yaml`); it is not a direction-wide pin. Fast-WAM at commit `7faa711` is installed with `--no-deps`. Hardware: a Mac (CPU or MPS) for local tests and Nautilus GPUs and CPU nodes for Jobs (GPU model per run is in each experiment's LOG).
- Environment file: `experiments/2026-10-27-proxy-calibration/requirements.txt` (proxy-calibration code). For the earlier experiments there is no environment file; each Job yaml carries its own `pip install` pins (`experiments/*/job.yaml`, `extract-job.yaml`, `diag-*-job.yaml`), and the proxy round builds its environment with `src/setup_env.sh`.
- Experiment tracker (W&B / MLflow / local logs): local logs. No W&B or MLflow is used (Fast-WAM's wandb pin is left out on purpose; `experiments/2026-10-27-proxy-calibration/requirements.txt`). Each run's config, source commit and metrics go into result JSONs and pod logs under the experiment's `results/`, and the step-by-step record goes into the experiment `LOG.md` (`../_standards/04`).
- Compute budget: **no GPU-hour cap** (Nautilus is free; see override below). All GPU work follows `../_standards/08-compute-nautilus.md`. Specifically:
  - Every reportable run is a **Job** that runs a real command and exits. **Never `sleep infinity`, or any trailing `sleep`, in a Job** (ban risk).
  - Interactive pods are for short debugging only, and are deleted at session end (check `kubectl get pods -n aria-world`).
  - Utilization above 40% of requested GPUs; requests and limits within 20% of each other; start on 1 GPU. What NRP's rule is (rechecked 2026-11-07, `../_standards/08`, verified): the policy allows a user no more than 4 pods outside the ranges (GPU above 40% of the request, CPU 20-200%, RAM 20-150%) at once, the portal checks running pods every 10 minutes and skips pods younger than 30 minutes, and NRP says admins "will ban namespaces with under-utilized resources requests" and that namespaces that keep requesting more than they use "risk being banned". No source says what happens above 4 pods. The docs document no averaging window, further grace period, warning, or kill. NRP's portal backend code (`prp/k8s_portal` at `5b2e3ce8`, read 2026-11-07, [NRP code] in 08; the 1-day, 6-hour and 40% values are hardcoded and apply if the deployed build matches `master`, the 3 h warning threshold, 180-minute minimum runtime and other timings are configurable code defaults, and the live config is not public) does: the Violations page averages GPU utilization over 1 day, an hourly job emails the owner once the pod's average has been under 40% (not only near 0%) for about 3 h, and the admin idle list averages over 6 h but can list a pod from about 3 h of age (the 6 h is a window, not a delay). The 10-minute Violations-page check runs only if `portal.enable_watch_usage` is on (no default in the source; the docs suggest it is). These are separate paths, so a pod can pass one and be flagged on another. An admin delete of an idle pod that emails the identified owner is recorded as a `gpu_idle` violation (counted per user across namespaces, no time limit; admins can delete the rows), with a three-strikes email text (flagged for review and potential suspension on the third). The strike rule is therefore in NRP's own code and email template, not only lab-reported; the ban itself is manual. The user said 2026-11-06 to keep assuming 1 of 3. Our own operating rule on this threshold is unchanged by this note.
  - **Gate (stop and ask):** more than 16 GPUs at once, or a sweep of more than 20 Jobs. (The GPU number was 8 until 2026-12-04; raised on the user's request, see the first row of "Overrides of general standards" below. Every Job still needs the user's OK, and the NRP utilization rules above are unchanged.)
  - Log estimated vs. actual GPU-hours per run anyway, for planning.
- Paid compute (decisions/005, accepted 2026-11-12):
  - The user's decisions (source: direction `LOG.md` 2026-11-12 [agent, lead, planning], user decision (e), chat 2026-11-11 and 2026-11-12):
    - Budget: about $30 a month out of the user's own pocket.
    - Short jobs only.
    - Long training stays on Nautilus.
  - Proposed by the planning lead, accepted by the user's merge OK on PR #26 (2026-11-12):
    - No paid launch without the user's go, as set out in "Rules for every agent" in the workspace `CLAUDE.md`, with the hourly price and the estimated total stated first.
    - Log estimated vs. actual dollars per run in the experiment `LOG.md`.
    - Stop or delete paid resources when the run ends.
  - Candidate providers: Runpod, Modal, Vast.ai. Vast.ai: the user has an account (user in chat, 2026-11-12), nothing set up or billed, no prices read.
- Checkpoint storage location: CephFS PVC `stacking-encoders-proxy` (1Ti, `rook-cephfs`), proxy training checkpoints at `/mnt/proxy/runs/<config>-s<seed>/ckpt.pt` and rollout records at `/mnt/proxy/rollouts/*.jsonl` (`experiments/2026-10-27-proxy-calibration/RUN.md` steps 10 and 11, `jobs/pvc-proxy.yaml`). Cached features are on that PVC and on `stacking-encoders-features` (see `data/README.md`). Stage 2 run outputs go to a second CephFS PVC, `stacking-encoders-runs` (1Ti, `rook-cephfs`), created 2026-11-18 and empty until the first stage 2 run (`experiments/2026-11-15-pretrained-start-pairings/jobs/pvc-runs.yaml`; mounted at `/mnt/runs` by the stage 2 Job templates, PR #60). Checkpoints stay out of git. The personal PVC `michael-persistent` is only 20Gi (`experiments/2026-10-18-extract-libero-goal/job.yaml` line 5). CephFS is not archival (purged after 6 months unaccessed; `data/pvc-features-cephfs.yaml`).

## Conventions
- Notation or terminology: encoders by letter as in Table 10 (D=DINOv3, V=V-JEPA 2.1, L=SigLIP 2, S=SAM 3, G=VGGT-Ω, H=HRP, U=UniTok, R=C-RADIOv4). "Similarity" = CKA; "complementarity" = gain(B|A) on a named task target. Never use the two interchangeably.
- Figure and table conventions:
- Target output format or venue: a publication (user goal, 2026-10-19). Venue to be decided with the mentor.
- Pull requests: `main` moves by PR for conclusion-feeding changes (`../_standards/05`, Git). In this direction that means `experiments/*/` code, experiment PLAN outcome rules and amendments, `decisions/`, `writing/` memos, `reviews/`, and README key findings. Direction `LOG.md` entries (which name the PR), PLAN Now/Next moves, README status lines, and `literature/reading-list/` leads merge directly, and the merging session pushes `main` right after.

## Overrides of general standards
| General rule | Override | Reason |
|---|---|---|
| `07` Compute and cost: "Each direction sets a compute budget: GPU-hours, API dollars, or both." | Nautilus: the budget is a concurrency cap (16 GPUs / 20 Jobs; 8 GPUs until 2026-12-04) plus the `08` utilization rules, not a GPU-hour total. Paid compute: the dollar rule in "Paid compute" above (decisions/005). | NRP Nautilus has no per-hour cost to us. The real risk is idle or under-utilized GPUs in the shared `aria-world` namespace (account at 1/3 idle strikes). Agreed with user 2026-10-16. GPU number raised from 8 to 16 on 2026-12-04: the user's request in the experiment window, relayed by the experiment session ("increase that cap i don't want to be throttled by our own rules"; "yeah 16 is fine"), so that the first-frame mask LIBERO-Plus evaluations need not wait for the clean passes; in force from the merge of the PR that carries this line, on the user's OK in the planning window. |
| `07` Evaluation hygiene: "Use at least 3 seeds for any reported comparison", and this file's "≥3 training seeds per combo". | The first pass of stage 2 of the pretrained-start work (`experiments/2026-11-15-pretrained-start-pairings/`) trains **one training seed per configuration**. Its results are reported as single-training-seed descriptions with the paper's numbers beside them ("same direction as the paper" or not; that PLAN's amendment of 2026-11-18). No claim that one configuration beats another, and no "reproduced", "not reproduced", "harmful" or "helpful" finding, is made from them. Any such claim still needs three training seeds and that PLAN's locked decision rule. The override covers nothing else. | The mentor's advice, relayed by the user on 2026-11-18 ("she said to not go with 3 different seeds and instead to just do one for now"), and the user's "yes" to the amendment the same day. 5 training runs instead of 17. The paper itself reports one trained checkpoint per configuration. |
| `07` Evaluation hygiene: "Use at least 3 seeds for any reported comparison", and this file's "≥3 training seeds per combo". | The action first-frame mask experiment (`experiments/2026-11-30-action-first-frame-mask/`) trains **one training seed per configuration** (`none`, `dinov3`, `c-radiov4`). Its results are reported as single-training-seed descriptions under the same terms as the stage 2 first pass above: a lead for the next design, with no claim that one configuration beats another and no finding. The override covers nothing else. | A diagnostic to separate two explanations left by the imagined-future test, chosen by the user on 2026-11-30 ("I want you to just go and get this done"; three runs, one per configuration, as the lead described them). Three training runs instead of nine. |
| `07` Evaluation hygiene: "Use at least 3 seeds for any reported comparison", and this file's "≥3 training seeds per combo". | The first-frame-mask pair run (`experiments/2026-12-04-first-frame-mask-pair/`) trains **one training seed** of `dinov3+c-radiov4` and compares it with the one-seed `dinov3`, `c-radiov4` and `none` checkpoints of the action first-frame mask experiment. Its results are reported as single-training-seed descriptions under the same terms as the two rows above: a lead for the next design, with no claim that one configuration beats another and no finding. The override covers nothing else. | The user's proposal of 2026-12-04 to retrain the pair under the first-frame mask alongside that experiment's LIBERO-Plus evaluation ("should we start the Pairs"); one training run instead of three. The user's OK of 2026-12-04 ("feel free to just merge that", PR #134); in force from the merge of that PR. |
