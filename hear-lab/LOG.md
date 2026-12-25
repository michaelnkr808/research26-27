# Research Log

## 2026-11-15 [agent, lead, planning] (direction folder set up and merged: PR #45; Vast.ai access working; RMS-AQA scoped for planning; Interspeech 2027 dates checked)
**Goal:** set up the hear-lab direction from the lead's description of the research, and get ready for the PI's first task (get the RMS-AQA benchmark running).

**Did:**
- Wrote the direction folder from `../_template/`: `README.md`, `STANDARDS.md`, `PLAN.md`, `literature/reading-list.md`, `literature/references.bib`. A fresh read-only reviewer fetched every source and found no wrong facts; it asked for softer wording in three places and for the benchmark reference facts to move out of `PLAN.md` (they are below). Fixed on the branch, then merged on the lead's "merge".
- Wrote the role prompt for the experiment lead session (`hear-lab-experiment`). It lives outside this repo, in the lead's agent tool. It says: Vast.ai first, Nautilus second and only with a reason, and the lead's OK before every rental or cluster Job.
- Vast.ai access: the lead installed the `vastai` tool (version 1.11.0) and saved an API key. `vastai show user` now reports the HEAR Lab team account with 200 dollars of credit (`verified`, read 2026-11-15). `vastai show instances` reports no instances (`verified`, read 2026-11-15). Nothing has been rented.
- Read the RMS-AQA paper (v1 web version), its code repository README, its Hugging Face dataset page, and the challenge site, for planning only.
- Read the official Interspeech 2027 dates page.

**PR:** #45 (direction folder). This entry and the small `PLAN.md` and `README.md` updates with it: direct.

**Found:**

RMS-AQA reference facts (all `verified` by reading the named source on 2026-11-15, unless marked):
- Paper: arXiv 2610.00935 (`chen2026rmsaqa`). Latest version is v2 (2026-10-26); the planning lead read v1, so anything v2 changed has not been read.
- Task: two-stage multiple-choice question answering on 10-second, four-channel, 24 kHz first-order Ambisonics clips. The training set is synthetic, the validation set mixes synthetic and recorded clips, and the hidden evaluation set is all recorded (code README).
- Metric: grounded Stage-2 accuracy (the paper's `A_GS2`).
- Baseline: a frozen audio language model with a trainable spatial branch and LoRA adapters (rank 16). Four backbones: Audio Flamingo 3, Audio Flamingo Next, MiDashengLM, Qwen3-Omni.
- Compute stated in the paper: one baseline training setup on four A100 GPUs, batch size 8 per GPU. Training duration is not stated, so the cost of reproducing it is not known yet.
- Code: https://github.com/rmsaqachallenge/rmsaqa-code. Last push 2026-10-21. No license file. Requirements pin torch 2.6.0 and transformers 4.46.3 for Audio Flamingo 3, with a separate environment (`requirements-transformers5.txt`) for the other three backbones. Scripts: `preprocess_audio_features.py`, `train_spatial_plugin.py`, `eval_spatial_plugin.py`, `score.py`. The code has not been run.
- Dataset: Hugging Face `PeacefulData/RMS-AQA`. The page is public; downloads are gated behind a form (full name, email, affiliation, country, intended use). The page says registration gets automatic approval. The lead said they will make the request.
- Challenge (ICASSP 2027 Grand Challenge) dates, which the challenge site marks as preliminary: recorded evaluation data released 2026-11-24, submission deadline 2026-12-10, results 2026-12-24, two-page papers due 2027-01-07.

Interspeech 2027 (`verified`, https://interspeech2027.org/important-dates/ read 2026-11-15):
- Paper submission 2027-02-09, paper update 2027-02-16, acceptance notification 2027-06-02, camera-ready 2027-06-09. Conference 2027-08-29 to 2027-09-02 in São Paulo, Brazil.
- This is earlier than the "end of February" the lead gave. The page does not state a time zone.
- The page lists the call for papers as "Soon", so the paper format and page limit could not be checked.
- `STANDARDS.md` still carries the unchecked "end of February" wording. It changes by pull request, so it is fixed with the next `STANDARDS.md` pull request (`PLAN.md`, Next).

Vast.ai setup note for later sessions: if `vastai show user` reports a personal account instead of HEAR Lab, a leftover two-factor session file in the tool's config folder is the first thing to check. The tool prefers that session over the saved key. The planning lead moved one such stale file aside on 2026-11-15.

From the lead, 2026-11-15:
- By "the cluster" the PI means Vast.ai.
- The 200 dollars is the whole compute budget for now.
- Experiments are run by the `hear-lab-experiment` session, not by the planning lead.
- The base model is open; Wan 2.2 is a candidate. The target is an Interspeech paper.

**Not verified:** anything in RMS-AQA v2 that differs from v1; whether the baseline code runs as published; how long the paper's training took; the Interspeech 2027 paper format.

**Next:** the lead requests dataset access on Hugging Face and asks the PI what "running" means. Once both are back, the planning lead writes the experiment `PLAN.md` and hands it to `hear-lab-experiment`.

**Open questions:**
- What "get RMS-AQA running" means: score an existing model on the validation set, reproduce the paper's trained baseline for one or more backbones, or enter the challenge.
- Whether the 200 dollar budget is meant to cover a training run.
- How RMS-AQA (question answering) connects to the world action model question, and what the Interspeech paper has to show.
- Whether to start the literature survey (waits for the lead's go).

## 2026-11-15 [agent, lead, planning] (addendum: dataset access requested, waiting for approval)
**Did:** the lead reported that the RMS-AQA dataset access request is made and is waiting for approval. The dataset page says approval is automatic, but the dataset's gate setting is manual, so it may need someone on the dataset side to approve it (`speculative` on how long that takes). `PLAN.md` updated.
**PR:** direct.
**Next:** unchanged. When access is granted and the PI has said what "running" means, the planning lead writes the experiment `PLAN.md` and hands it to `hear-lab-experiment`.

## 2026-11-16 [agent, lead, planning] (dataset access still pending; what "the benchmark on the cluster" takes, read from paper v2 and the code)
**Goal:** answer the lead's question whether the dataset wait is over, and take in the lead's reading of what the PI wants from "get RMS-AQA running".

**Did:**
- The lead showed the Hugging Face dataset page: the access request is "awaiting a review from the repository authors".
- Tested the gate with the Hugging Face login saved on the lead's Mac: a header-only request for `dev_QA/dev_QA.tar` returns 403 with the login and 401 without it (`verified`, 2026-11-16). Downloads are still refused. Which Hugging Face account that saved login belongs to was not checked; it is assumed to be the account that made the request.
- Read, for planning only: the dataset's public metadata from the Hugging Face API (revision `9dd39d8`), the web version of the paper's v2 (training setup and dataset table), and the code repository at commit `387a518` (README, `eval_spatial_plugin.py`, the option lists of `train_spatial_plugin.py` and `preprocess_audio_features.py`, both requirements files). No code was run and nothing was rented.

**PR:** direct.

**Found** (all `verified` by reading the named source on 2026-11-16, unless marked):
- Dataset size: the Hugging Face API reports `usedStorage` of 317,147,090,135 bytes, about 317 GB, for 87 files: 61 training audio shards (`train_audio/train-00000` to `train-00060`, `.tar.zst`), 8 validation audio shards (`dev_audio/dev-00000` to `dev-00007`), one question-answer archive per split, and license files. Per-shard sizes were not read. The gate setting is `manual`.
- Split sizes (paper v2, Table 1): training 170K clips and 170K question-answer pairs from 1,348 rooms; validation 5K clips and 6K pairs from 61 rooms; test 2K clips and 3K pairs from 5 rooms.
- Training recipe (paper v2): three epochs, AdamW, gradient-norm clipping at 5.0, four A100 GPUs with batch size 8 per GPU, LoRA rank 16 with dropout 0.05 on all 28 language-model layers; the checkpoint with the best grounded Stage-2 accuracy on the validation set is kept. The code's defaults match what the paper states: `--epochs 3`, `--batch-size 8`, LoRA rank 16, dropout 0.05, 28 layers. The learning rate and weight decay values did not survive the text extraction of the paper page; the code defaults are `--lr 2e-4` and `--weight-decay 1e-2`, not checked against the paper. Default seed in the code: 20260327.
- Inference (paper v2): Stage 1 is decoded greedily, at most 48 new tokens, and the predicted Stage-1 answer is put into the Stage-2 prompt.
- Training time is still not stated: a search of the v2 text for "hours" finds nothing.
- Scoring needs a trained checkpoint. `eval_spatial_plugin.py` (the Audio Flamingo 3 evaluation script) has `--checkpoint` as a required argument, and the README does not name any released trained checkpoint. So with the released Audio Flamingo 3 scripts, no score can be produced without training first. Not checked: whether the evaluation scripts in the other three backbone folders can score a backbone that has not been adapted, and how the paper's unadapted ("zero-shot") rows were produced.
- Paper numbers the bring-up would be checked against (code README Table 1, validation set, grounded Stage-2 accuracy): Audio Flamingo 3 unadapted 15.78, with the spatial branch 39.10; the best adapted backbone is Qwen3-Omni at 48.93.
- Audio Flamingo 3 weights (`nvidia/audio-flamingo-3` on Hugging Face) are not gated; about 22 GB; the license field is "other" and the terms were not read.

From the lead, 2026-11-16: "i think he wants the benchmark on the cluster so i can run experiments through it". This is the lead's reading of the PI, not yet confirmed by the PI.

Planning lead's read of what that takes (`speculative`, a proposal, nothing decided):
- "Running" would then mean a working test bench on Vast.ai: the data, the feature preprocessing, the training script, and the scoring, shown to work by reproducing one row of the paper's table. Because no trained checkpoint is released, the faithful check is to train one baseline with the paper's recipe and compare its validation score with the paper's. Audio Flamingo 3 with the spatial branch is the natural first one: it is the original baseline and has its own pinned environment.
- That needs the whole dataset (about 317 GB), not only the validation part.
- Vast.ai keeps nothing between rentals unless the disk is paid for, so "on the cluster" has to mean a setup that can be rebuilt on a fresh machine from a script, with the small outputs (trained adapter checkpoint, results, logs) copied off before the machine is destroyed. Where those are kept is open (`STANDARDS.md`, checkpoint storage).
- The cost of the training run is unknown until a real batch is timed.

**Not verified:** the cost and duration of a baseline training run; whether the code runs as published; per-shard file sizes; the Audio Flamingo 3 license terms; anything in the three other backbone folders.

**Next:** the lead confirms with the PI what "running" means and asks whether the PI already has dataset access or can nudge the organizers. Once the lead agrees on the bring-up check, the planning lead writes the experiment `PLAN.md` (by pull request) so that `hear-lab-experiment` can start the day access is granted.

**Open questions:**
- Is the bring-up check "reproduce the Audio Flamingo 3 + spatial branch row" (the planning lead's recommendation), or something else?
- Does the PI also want a challenge entry (submission deadline 2026-12-10, preliminary)?
- Where trained checkpoints and results are kept between Vast.ai rentals.
- Still open from 2026-11-15: whether the 200 dollars is meant to cover a training run; how RMS-AQA connects to the world action model question; whether to start the literature survey.

## 2026-11-16 [agent, lead, planning] (addendum: the lead's approach in the lead's words; literature survey started)
**Did:**
- The lead stated the approach (2026-11-16): the question is about "the intersection of world action models and spatial audio", and "the idea is to add an audio encoder to the world action model so it can also make decisions based on audio input". Recorded here in the lead's words. It does not yet say which world action model, which audio encoder, or where spatial audio paired with robot data comes from; those stay open in `README.md`.
- The lead gave the go for the literature survey ("sure go for the literature survey"). Three workers were dispatched, one per topic, each writing one file under `literature/survey/` on its own branch from `main` at `665839d`: audio as an input to robot policies and vision-language-action models; spatial audio in embodied AI (agents, simulators and datasets, reusable spatial audio encoders); world action models and which could take an audio input (including how the term is defined). Each worker must open every paper's page before listing it and record how much of it was read.
- The planning lead suggested to the lead one more question for the PI: how the PI sees RMS-AQA (question answering) connecting to world action models.
**PR:** direct (this entry and the `PLAN.md` status move). The survey files will go by pull request.
**Not verified:** nothing from the survey yet; the workers had not reported when this was written.
**Next:** check the three survey files, have a fresh reviewer fact-check them against the sources, then write the summary of what exists and what is missing, and the `references.bib` entries.

## 2026-11-16 [agent, lead, planning] (literature survey done and merged: PR #49; the lead prefers Wan 2.2 as the base)
**Goal:** run the literature survey the lead approved, and report what exists and what is missing around "add an audio encoder to a world action model".

**Did:**
- Three workers each wrote one survey file under `literature/survey/`: audio in robot policies (17 papers), spatial audio in embodied AI (30 papers), world action models (19 papers). Each paper was opened by the worker, with read depth recorded per paper.
- Review, all posted on the pull request: three fact-check reviewers checked every entry's metadata against the arXiv API and the content against raw page text; a fourth reviewer tried to disprove the "I did not find" claims with its own searches; a second-round reviewer checked the fixes and the new entries. The workers fixed their own files. The lead read the Cosmos 3 model cards and the S2A2 seed sentence from raw text itself.
- Merged on the lead's "yeah merge the pr" (2026-11-16).

**PR:** #49 (the three survey files). This entry and the `PLAN.md` and `README.md` status moves: direct.

**Found** (what the reviewed survey files say; `verified` means read from the paper or page by a worker or reviewer on 2026-11-16, not reproduced; detail and quotes are in the files and the pull request comments):
- No world action model was found that was trained or evaluated with audio as an input to robot control (`verified` only as "not found in these searches").
- Cosmos 3 (NVIDIA, open weights) is a world action model family whose base model accepts and generates two-channel 48 kHz audio; its released robot policy takes cameras and proprioception only, and its audio input is capped at 0.5 s on the model card (`verified`, model cards read by the lead). Whether its two channels carry direction was not checked. The first survey pass missed it; the gap-claim reviewer found it.
- FLUX 3 Action (Black Forest Labs) saw audio in pretraining only (`verified` by a worker and a reviewer).
- Most open world action models read are built on the Wan 2.2 5B family (Fast-WAM, Motus, LingBot-VA, tau0-WM); Ovi and MOVA are joint audio-video generators built on Wan 2.2 (`verified` by a worker and a reviewer; the exact checkpoint is stated only for tau0-WM).
- Closest to the direction: "Audio-Visual World Models" (arXiv 2512.00883) predicts frames and binaural audio under actions, in simulated navigation only, with a small model, not a pretrained video model.
- Spatial audio in acting models is common in simulated navigation, including NaVLA2 (one of the papers the lead has read), which trains on its own 43.9K-episode set rendered with SoundSpaces 2.0 on Habitat and reports an ablation of a mono-downmix branch against a binaural branch. For real-robot manipulation only two were found: S2A2 (microphone arrays, preprint) and SoundAct (stereo, workshop project page).
- No publicly released real-robot dataset with calibrated spatial audio, video and robot actions was found. REASSEMBLE is the closest public one (three separately placed microphones, not an array). FEEL has a 7-microphone array with human, not robot, actions.
- Several spatial audio encoders and spatial audio language models exist that could be reused (BAT's SpatialAST, SPUR, JAEGER, OmniEcho, and the RMS-AQA baseline's spatial branch); release status differs and is recorded per entry.
- One reviewer finding was wrong and not applied (S2A2's real-robot seed count is stated in the paper: a single seed); one first-round finding was reversed (JAEGER has a public checkpoint repository). Both are recorded on the pull request.

From the lead, 2026-11-16:
- "id prefer to work with wan 2.2" as the base. This is the lead's preference, not yet a decision record; which Wan 2.2 world action model is not chosen.
- The lead expects datasets with spatial audio alongside video to exist, and asked what NaVLA2 trained on. Answer from the survey entry: simulator-rendered binaural audio (SoundSpaces 2.0 on Habitat) with navigation actions. So such data exists for simulated navigation; what was not found is the real-robot manipulation case.
- The lead asked what the Audio Flamingo 3 baseline is; the planning lead explained it in chat. Whether it is the first benchmark experiment is still not confirmed.

**Not verified:** nothing in the survey was reproduced. Items each file lists under "Could not verify" (among them the SoundAct OpenReview paper and the Preprints.org embodied-audio survey). Whether the MINav dataset and NaVLA2 weights are released. Section and table labels in entries read through the summarizing page reader.

**Next:** second pull request with the `references.bib` entries for the surveyed papers, a short summary of what exists and what is missing, and a read-first list in `reading-list.md`. Then the open choices for the lead and the PI: navigation in a simulator (data exists) or robot manipulation (no public spatial audio data found); which Wan 2.2 world action model; which spatial audio encoder.

**Open questions:**
- Navigation or manipulation as the setting, given where spatial audio data exists.
- Which Wan 2.2 based world action model, and what it costs to fine-tune on the 200 dollar budget.
- Still open: what the PI means by "running" for RMS-AQA and how it connects to world action models; whether the 200 dollars covers a training run; dataset access (pending).

## 2026-11-16 [agent, lead, planning] (addendum: the lead leans to navigation as the setting; follow-up surveys started; Audio Flamingo 3 size)
**Did:**
- From the lead, 2026-11-16: "why do we need a robot arm doing manipulation with spatial audio? i feel like that doesn't make sense for a task where audio would be useful ... i feel that adding audio to a WAM would help moreso with navigation over like the tasks that a robot arm would do". The lead asked for more datasets like the one NaVLA2 trained on. Recorded as the lead's lean toward navigation as the setting; not yet a decision record, and not yet discussed with the PI.
- From the lead, 2026-11-16, on reproducing the Audio Flamingo 3 baseline as the first benchmark experiment: "the audio flamingo 3 idea doesn't sound too bad", and asked how big it is. Not a go-ahead for an experiment plan yet.
- Dispatched two more survey workers, each writing one new file under `literature/survey/` from `main` at `10f5288`: datasets, benchmarks and simulators with spatial audio, egocentric video and navigation actions (how to get each, release status); and world models and world action models for navigation (what they are built on, whether any use Wan 2.2, whether any take audio). A third worker is writing the `references.bib` entries for the papers in PR #49.
- Read the Audio Flamingo 3 model page (`nvidia/audio-flamingo-3`, Hugging Face, raw model card and file listing, 2026-11-16).
**PR:** direct.
**Found** (`verified`, model card and file listing read 2026-11-16): Audio Flamingo 3 is built from the AF-Whisper audio encoder, an MLP audio adaptor, and a Qwen2.5-7B language model. The weight files total about 18 GB (language model about 15.2 GB in four files, audio encoder about 1.3 GB, plus adapter files). The card lists test hardware as an A100 80 GB. License: NVIDIA OneWay Noncommercial License, with parts under the Qwen Research License; the full terms were not read.
**Not verified:** how much GPU memory the RMS-AQA baseline training needs with this model, and how long it takes; that needs a timed batch on a rented machine.
**Next:** check and review the two new survey files and the bibliography, then bring the lead the navigation data options and the navigation base-model options.

## 2026-11-16 [agent, lead, planning] (survey follow-up merged: PR #50; navigation data and navigation world models; prior-work check started)
**Goal:** follow the lead's lean toward navigation: find data like NaVLA2's, find world models for navigation, and finish the survey outputs (bibliography, summary, read-first list).

**Did:**
- Two survey workers wrote `literature/survey/2026-11-16-spatial-audio-navigation-data.md` (20 datasets and simulators) and `literature/survey/2026-11-16-navigation-world-models.md` (23 papers). A third wrote `literature/references.bib` entries (95 entries, covering all 92 survey keys), with metadata from the arXiv API or each paper's own page. The planning lead wrote `literature/survey/2026-11-16-summary.md` and the read-first list in `literature/reading-list.md`.
- Review, posted on the pull request: one fact-check reviewer per new survey file, then a second-round reviewer for the fixes, the new entries, the summary, the read-first list and a 20-entry bibliography sample. The first round found two Wan 2.2 navigation models the worker had missed (WNM-3D, UniWAM); the second round found one wrong release field (WorldVLN) and nine statements in the summary that said more than the survey files support. All fixed; the resolution is recorded in a comment on the pull request.
- Merged on the lead's "merge pr 50" (2026-11-16).
- The planning lead ran a keyword search of the Hugging Face dataset index (soundspaces, binaural, ambisonic, "audio-visual navigation", audiogoal, "spatial audio", "audio visual world model") on 2026-11-16. It returned audio-only sets and the FAR corpora already in the survey, and no set with video and navigation actions (`verified` as a listing read; the datasets were not opened).

**PR:** #50. This entry and the `PLAN.md` and `README.md` status moves: direct.

**Found** (what the reviewed files say; `verified` means read from the paper or page by a worker or reviewer on 2026-11-16, nothing reproduced; detail in the files):
- Navigation world action models built on Wan2.2-TI2V-5B exist: WNM-3D (training scripts for two of three stages and checkpoints released; weights non-commercial; 16 H100), AstraNav-World (inference code and part of the weights; evaluated in Habitat; 96 H20), and for mobile manipulation UniWAM and ABot-M0.5. None mentions audio (keyword search of each paper's full text).
- WNM-3D's benchmarks are GN-Bench and VLN-CE R2R; the survey entry does not say which simulator runs them. The planning lead had told the lead in chat that WNM-3D is tested in the simulator family that renders spatial audio; that was not supported and was corrected in chat and in the summary.
- NaVLA2's MINav data and checkpoints are listed as unreleased in its repository. No release was found for the Audio-Visual World Models data (AVW-4k) or LH-AVLN. What is public is the means to render such data (SoundSpaces 2.0 on Habitat, with released sound libraries and episode definitions); the navigation data file's closing section lists what has to be obtained and run.
- Public real recordings nearest to the need: OmniEchoBench (first-order Ambisonics at grid points in 30 scanned rooms, frames rendered from meshes), and smart-glasses sets with a 7-microphone array and head trajectories but no navigation actions.
- Audio-Visual World Models (arXiv 2512.00883) uses its audio-visual world model in a planner to improve an audio-visual navigation agent in SoundSpaces 2.0. What exactly it compares (for example a vision-only world model) is not in the survey entry.

From the lead, 2026-11-16:
- Doubts that nobody has measured whether audio improves a world action model: "that seems like it may have already been done before".
- Base model: "ill decide on the base model in a bit".
- Data: "im sure we can find some dataset".
- Budget and base: "thats fine, we wanted to build of wan 2.2 anyway right", in reply to the point that the realistic form starts from released Wan 2.2 based weights and trains only an added part.

**Not verified:** whether a ready dataset exists that the searches missed; whether WNM-3D can be evaluated where SoundSpaces 2.0 renders audio; what fine-tuning from a released checkpoint costs; the answer to the lead's prior-work doubt.

**Next:** a worker is running a focused prior-work check on one question (has anyone measured whether audio improves a world action model or world model for acting), reading the closest papers in full and chasing their citations. Its file goes by pull request with a fact-check. Then the lead picks the base model; the planning lead writes the decision records.

**Open questions:**
- The prior-work check's answer.
- Base model (the lead will decide).
- Where the data comes from: a ready set if one is found, otherwise rendering with SoundSpaces 2.0.
- Still open with the PI: what "running" means for RMS-AQA and how it connects; whether the 200 dollars covers a training run; the navigation setting; what the Interspeech paper has to show. Dataset access for RMS-AQA is still pending.

## 2026-11-16 [agent, lead, planning] (prior-work check merged: PR #51; session close)
**Goal:** answer the lead's doubt that nobody has measured whether audio improves a world action model.

**Did:**
- One worker wrote `literature/survey/2026-11-16-prior-work-check-audio-in-world-action-models.md` (a verdict and nine ranked entries), reading the closest papers in full from raw text and chasing their citations.
- A fact-check reviewer checked the file against the sources, ran its own searches (14 further queries), and posted its findings on the pull request. Three required changes went back to the same worker and landed as a new commit. The planning lead added two bibliography entries (`ji2026dreaming`, `akin2025pixels`) and a paragraph plus pointer in `literature/survey/2026-11-16-summary.md`. Key check after the merge: 94 survey keys, 97 bibliography keys, none missing.
- Merged on the lead's "yeah merge 51" (2026-11-16). Worker worktree and branches removed.
- Filled the project brief the other hear-lab sessions read at start (outside the repo).

**PR:** #51. This entry and the `PLAN.md` move: direct.

**Found** (`verified` means read from the paper's raw text by the worker and the reviewer on 2026-11-16; nothing reproduced):
- Audio-Visual World Models (`wang2025audio`, arXiv 2512.00883), version 3 only, Table 4: navigation success over 500 episodes in SoundSpaces 2.0 with a fixed planner. Baseline without a world model 0.269; world model with its audio forecast removed 0.266; with its vision forecast removed 0.280; full audio-visual world model 0.381; oracle world model 0.423 (`verified`). So only the joint audio and video forecast beat having no world model. The table is absent from version 4 (`verified`). The paper does not state whether the agent's own audio input changed between rows; the file labels that reading as inferred. No mono variant, no pretrained video model, no code or data release found.
- `akin2025pixels` (arXiv 2511.01310), a multi-agent maze task built to need audio, reported a gain from audio but was withdrawn by its authors, who state the results are invalid (`verified` from the arXiv record). It is in the bibliography marked withdrawn and is not to be cited as evidence.
- Not found in the worker's search or the reviewer's own: (a) a comparison of mono against spatial audio inside any world model or world action model; (b) a large pretrained video world action model (Wan, Cosmos, LTX) given audio input and scored on task success. "Not found" is a search result, not proof of absence.
- The lead's doubt was partly right: "audio helps a world model act" has a small-scale precedent. The summary's "not found" item now carries this result and its limits.

Corrections the planning lead made in chat this session (also fixed in the files): WNM-3D is not confirmed to run in the simulator that renders spatial audio (the survey names its benchmarks, not the simulator); "the agent heard audio in every setup" in Audio-Visual World Models is an inference, not a statement in the paper, and removing the vision forecast hurt as much as removing the audio forecast.

Planning lead's suggestion, not a decision (`speculative`): frame the experiment as three versions of one Wan 2.2 navigation model (no audio, one-channel audio, spatial audio), since the spatial comparison is the part not found in prior work. The framing is the lead's and the PI's to decide.

**Not verified:** whether a paper the searches missed does (a) or (b); what Audio-Visual World Models' rows changed about the agent's own inputs.

**Next:** the lead picks the base model and talks to the PI. Then the planning lead writes the decision records (base model, setting, audio encoder, data source) and fills the open `STANDARDS.md` entries by pull request. No experiment is planned or approved. Good point to start a fresh session.

**Open questions:**
- Base model (the lead decides). Candidates in `literature/survey/2026-11-16-summary.md`: WNM-3D, AstraNav-World, UniWAM, or plain Wan 2.2 with an own action head. Open check: whether WNM-3D can be evaluated where SoundSpaces 2.0 renders audio.
- For the PI: what "running" RMS-AQA means (reproduce the Audio Flamingo 3 baseline by training it, or something lighter); how RMS-AQA connects to the world action model work; whether the 200 dollars covers a training run; challenge entry by 2026-12-10; the navigation setting; whether the PI has dataset access or knows a ready dataset.
- RMS-AQA dataset access: still pending on Hugging Face.

## 2026-11-17 [agent, lead, planning] (RMS-AQA access: the challenge has a separate team registration form)
**Goal:** find out why the dataset request is still pending and who to contact.

**Did:**
- Retested the download with the lead's saved Hugging Face login: a gated file returns 403 with the login and 401 without (`verified`, 2026-11-17). The lead's settings page shows the request as PENDING since Nov 15 (the lead's screenshot).
- Read the challenge website's page script (`rmsaqachallenge.github.io`, raw JavaScript bundle; the page itself is rendered by script, which is why the 2026-11-15 read missed this) and the public registration form.

**PR:** direct.

**Found** (`verified`, read 2026-11-17):
- The site's Resources section says: "Teams will register for the challenge by submitting the official registration form." and "The email address on your Hugging Face dataset access request must exactly match the Primary contact email used during challenge registration." The form is a Google Form titled "RMS-AQA Challenge at ICASSP 2027: Team Registration" (`https://forms.gle/vpWYdEp3i6kHX7hV8`). Its description says the primary contact "will receive challenge announcements, data-access instructions, and submission updates". Required fields: primary contact email and name, affiliation, team name, country or region, team members (name, email, affiliation per line), and an eligibility confirmation.
- Organizers' contact address on the site: `rmsaqa.2027@gmail.com`.
- The dataset's Community tab on Hugging Face had no discussions.
- Correction to the 2026-11-15 entry and to `PLAN.md`: access is not only the Hugging Face form. A team registration on the separate Google Form appears to be part of it.

**Not verified:** that the missing team registration is the reason the request is pending (`speculative`; it fits what the site says). Whether the organizers grant access for research use without a challenge entry.

From the lead, 2026-11-17: the direction as stated is too vague and needs to become a concrete question; does not see how Audio Flamingo 3 relates to the research. The planning lead proposed a candidate question in chat (does spatial audio help a Wan 2.2 navigation world action model more than one-channel audio when the target is out of sight); the lead has not chosen yet.

**Next:** the lead decides, with the PI, whether to register a team (which signals a challenge entry) or to ask the organizers for research-only access by email. No form was submitted and no email was sent from this session.

## 2026-11-18 [agent, lead, planning] (options for the research question, for the PI meeting on 2026-11-19)
**Goal:** turn the direction into a concrete question before the lead's weekly PI meeting (Thursdays, per the lead; the next one is 2026-11-19).

**Did:**
- The lead emailed the challenge organizers (`rmsaqa.2027@gmail.com`) from the lead's own account, asking whether dataset access is possible for research use without a team registration. The planning lead drafted the text; nothing was sent from this session, and the team registration form was not submitted.
- Put three candidate research questions to the lead in chat. The lead has not chosen; they go to the PI.

**PR:** direct.

**Found:** nothing new measured or read. The three options (`speculative`, the planning lead's proposals built on `literature/survey/2026-11-16-summary.md` and the prior-work check):
1. Does direction matter: when the target is out of sight, does a Wan 2.2 navigation world action model do better with spatial audio than with one-channel audio or no audio? Three versions of one model, success at reaching a sounding object, split by whether the target was visible at the start; second measure, whether audio improves the predicted frames for regions out of view. The planning lead's recommendation. Known neighbor: NaVLA2 compares one-channel and binaural audio in a navigation model that is not a world model.
2. Option 1 plus an encoder comparison: does a spatial audio encoder that scores well on RMS-AQA also help the world action model navigate? Ties the PI's first task to the paper; each extra encoder is another training run.
3. Does the model need to predict future sound, or is hearing it enough? Wan 2.2 does not generate audio, so this needs a new audio output path; proposed as future work only.

From the lead, 2026-11-18: "i just want the dataset" (not a decision to enter the challenge); wants a direction, or a few options, ready before the PI meeting.

**Not verified:** cost of any option (data must be rendered with SoundSpaces 2.0, and fine-tuning cost for a Wan 2.2 navigation model has not been timed); whether option 1's comparison exists in a paper the searches missed.

**Next:** the lead brings the options to the PI on 2026-11-19, with these questions: which option; what the PI wants taken from RMS-AQA into the world action model work (and whether reproducing the Audio Flamingo 3 baseline is needed at all); whether more compute is available if a timing run shows 200 dollars is not enough; whether to register a challenge team. After the meeting the planning lead writes the research question into `README.md` and a decision record (by pull request).

**Open questions:** the organizers' reply on dataset access; the base model (candidates in the summary; open check whether WNM-3D can run where SoundSpaces 2.0 renders audio).

## 2026-11-18 [agent, lead, planning] (addendum: the lead leans to WNM-3D as the base; simulator check)
**Goal:** record the lead's base model choice and run the open check on it (can WNM-3D run where SoundSpaces 2.0 renders audio).

**Did:**
- The lead asked whether to build on FastWAM (`yuan2026fast`) and then chose WNM-3D: "it makes more sense to do WNM-3D since its a navigation model" (2026-11-18). No decision record yet; the PI meeting is 2026-11-19.
- Read, as raw text on 2026-11-18: the WNM-3D repository's `README.md`, `docs/TRAINING.md`, `docs/DOWNLOADS.md` and its file tree (146 entries, GitHub trees API, branch `master`), and SoundSpaces' `INSTALLATION.md` (branch `main`). The code itself was not read.

**PR:** direct.

**Found** (`verified` as read from those files):
- WNM-3D's released training and evaluation run in its own simulator stack: GN-Bench from the companion GN0 repository, on InteriorGS Gaussian-splat scenes with GN-Matrix annotations. Training data is rendered there (`scripts/evaluation/render_dataset.sh` in GN0) and converted to LeRobot format (`scripts/data/convert_interiorgs_to_lerobot.py`); the trainer reads LeRobot-format data (`gammanav/vln/data/dataset/lerobot.py`). Evaluation talks to a GN-Bench WebSocket client. The words Habitat, R2R, RxR, Matterport and VLN-CE do not appear in the README, the two docs or any file path.
- SoundSpaces 2.0 installs on Habitat only: Python 3.9, habitat-sim on the `RLRAudioPropagationUpdate` branch built with `--audio`, habitat-lab `v0.2.2`.
- So the answer to the open check is no, not as released: WNM-3D's simulator and the audio simulator are different programs. Two things would have to be built to use WNM-3D with spatial audio: (1) audio-visual navigation data rendered in Habitat with SoundSpaces 2.0 and converted to the LeRobot format the trainer reads; (2) a closed-loop evaluation link between WNM-3D's inference server and Habitat.
- FastWAM for comparison (survey entry `yuan2026fast`): Wan2.2-5B plus an action expert, code and checkpoints released, robot-arm benchmarks (LIBERO, RoboTwin 2.0), no future video at test time.

**Not verified:** whether the released WNM-3D checkpoints were trained on any Habitat or Matterport3D data (the paper reports VLN-CE R2R; the repository does not mention it), so how well they transfer to Habitat scenes is unknown; how much work (1) and (2) are; whether AstraNav-World, which is evaluated in Habitat but has no released training script for its video part, would be less work overall (`speculative`: the planning lead thinks WNM-3D is still the better start because its training code exists and its data format is not tied to a simulator).

**Next:** the lead raises the base model and this finding with the PI on 2026-11-19. Then a decision record for the base model (by pull request).

## 2026-11-18 [agent, lead, planning] (addendum 2: the lead's positions before the PI meeting; RMS-AQA parked)
**Goal:** record what the lead decided to bring to the PI meeting on 2026-11-19.

**Did:**
- Gave the lead a status summary and the five questions planned for the PI. The lead answered them directly.
- Moved the RMS-AQA item in `PLAN.md` from "Now" to "Parked", and updated the `README.md` status and the project brief.

**PR:** direct.

**Found:** nothing new measured or read.

From the lead, 2026-11-18 (answers to the planning lead's numbered list):
- On what the PI wants from RMS-AQA and whether the Audio Flamingo 3 baseline is needed: "maybe just drop this for now". The planning lead reads this as parking the RMS-AQA task, not only the question (the lead's answer on the team registration supports that reading). The PI assigned the task and has not been told.
- On the base model: "WNM-3D seems fine but can u reexplain the simulator gap". The gap was explained again in chat (same content as the 2026-11-18 addendum above).
- On the budget: "training run and we can get more later".
- On registering a challenge team: "we can figure this out later and doesn't matter if we drop RMS-aqa".
- Asked for the research question options again; no option chosen.

Consequences the planning lead stated to the lead: with RMS-AQA parked, option 2 (the encoder comparison) loses its tie to the PI's first task; the challenge submission deadline (2026-12-10, preliminary) passes without an entry unless the task is picked up again; the pending access request and the email cost nothing to leave open.

**Not verified:** the PI's view on any of this; what a training run costs (no batch has been timed, and the data has to be rendered first), so whether 200 dollars covers one is unknown.

**Next:** the lead tells the PI on 2026-11-19 that RMS-AQA is parked, and brings the three options, WNM-3D with the simulator gap, and the budget position. After the meeting the planning lead writes the research question into `README.md` and the decision records (base model, setting, audio encoder, data source) by pull request.

**Open questions:** which research question option; the PI's answer on parking RMS-AQA; how much work the two WNM-3D pieces are (Habitat audio-visual data in LeRobot format, and a Habitat evaluation link); whether the released WNM-3D weights transfer to Habitat scenes.

## 2026-11-18 [agent, lead, planning] (addendum 3: novelty check and simulator gap, from the literature session, PR #68 open)
**Goal:** at the lead's ask, have the literature session check the novelty of all three candidate questions and look into the WNM-3D simulator gap, including the lead's question "is the reason we can't reuse the NaVLA paper's benchmark because its a vla?".

**Did:**
- Sent the request to the hear-lab literature session (the lead's words relayed verbatim). It ran two research workers and a fact-check reviewer with its own searches, and opened PR #68 (`literature/survey/2026-11-18-novelty-and-simulator-gap.md`). The reviewer reported no errors; two wording fixes were applied.
- Relayed the provisional verdicts, then the reviewed result, to the lead in chat. The planning lead read the file's verdict section on the PR branch, not the sources.

**PR:** #68 (the literature session's; open, merge waits for the lead's OK in that window). This entry and the `PLAN.md` notes: direct.

**Found** (as reported in the PR #68 file, `verified` there by its workers and reviewer on 2026-11-18; nothing reproduced; detail and sources in the file):
- Question 1 (spatial against one-channel against no audio in a Wan 2.2 navigation world action model, split by target visibility): not found. NaVLA2 remains the only spatial against one-channel comparison in an acting agent (a policy, two different encoders). No audio-visual navigation paper opened splits success by target visibility; in SoundSpaces AudioGoal the target has no visual presence by construction, so the split has to be built. The out-of-view frame measure was also not found.
- Question 2 (does an encoder that ranks better on a spatial audio benchmark navigate better): the claim not found. Nearest: ManiWAV compares three audio encoders by manipulation success, without spatial audio or an upstream benchmark.
- Question 3 (predict future sound, or only hear it): partly done in two other settings. HEAR (manipulation, one microphone, a vision-language-action policy) removes its audio prediction and keeps audio as input, and success drops (0.81 to 0.73 simulation average, as copied in the file). Audio-Visual World Models version 3 removes the audio part of the forecast in a small navigation world model. Nothing for a pretrained video world action model or with spatial audio.
- The lead's question: model type is not the obstacle. WNM-3D's server takes RGB frames, an optional instruction and pose and returns (dx, dy, dyaw) blocks, so it can drive any simulator given a client. MINav's obstacle is its release state (dataset, checkpoints and training scripts unreleased; two data-building scripts are stubs; the evaluation config points at episodes and a checkpoint that are not there), and MINav is a different task (instruction chains, discrete actions).
- No existing benchmark is a drop-in. To build: a Habitat client for WNM-3D's server, an action converter (described in the paper for VLN-CE, not released), a fixed instruction for audio tasks, and a target-visible-at-start flag (SAVi episodes store viewpoints from which the object is visible, so it can be computed). Closest fit by task: SoundSpaces SAVi. Closest by rendering stack: MINav's code (SoundSpaces 2.0 on HM3D), without episodes.
- WNM-3D's R2R result was run in Habitat (appendix B.2) after training on R2R and RxR, but no Habitat or R2R code is in the WNM-3D, GN0 or WNM-3D-RL repositories, and the released checkpoints were trained only on InteriorGS data.
- AstraNav-World is not closer (no training script for its video part, no video weights found). UniWAM (Wan2.2-5B, trained and evaluated in Habitat on HM3D, WebSocket policy server, code and gated checkpoints released) is the closest complete stack found; it has no audio, a different habitat-sim version from SoundSpaces 2.0's audio branch, and a different task.

Planning lead's suggestion to the lead, not a decision (`speculative`): keep WNM-3D as the position for the PI meeting and name UniWAM as the alternative; compare the two properly before any decision record.

**Not verified:** the literature session notes that the arXiv listing API was rate limited, so its sweep for papers newer than 2026-11-16 leaned on web search; "not found" is a search result. How much work the four pieces are. Whether UniWAM's habitat-sim version can be reconciled with SoundSpaces 2.0's.

**Next:** the lead's OK on PR #68 in the literature window; the PI meeting on 2026-11-19; then the research question and the decision records by pull request.

**Open questions:** WNM-3D or UniWAM as the base; which question; the PI's answer on parking RMS-AQA.

## 2026-11-18 [agent, lead, planning] (addendum 4: the lead narrows to two candidate questions; presentation prep handed to the presentations session)
**Goal:** record the lead's choice of candidate questions and hand the PI meeting presentation to the presentations session.

**Did:**
- The lead, 2026-11-18: "okay we'll mark down the two potential research directions as those top two novel ones, pass over to the presentations agent to help me prepare a presentation". The two are questions 1 and 2 of the 2026-11-18 options entry, the ones the novelty check (PR #68, open when this was written) reported as not found. Question 3 is set aside (partly done in other settings; needs a new audio output path).
- Sent the presentations session a hand-off: purpose, the two questions, where the checked facts are, the lead's positions, and the open points.
- Updated `PLAN.md` and the project brief.

**PR:** direct.

**Found:** nothing new measured or read.

Point the planning lead raised with the lead: question 2 needs an upstream spatial audio benchmark to rank the encoders by. RMS-AQA was that benchmark and is parked, so question 2 either brings RMS-AQA back or needs another benchmark (`speculative`: published encoder scores might serve; not checked).

**Not verified:** the PI's view; cost of either question (question 2 adds one training run per extra encoder).

**Next:** the PI meeting on 2026-11-19. Then the chosen question goes into `README.md` and a decision record by pull request, with the base model, setting, audio encoder and data source records.

**Open questions:** which of the two questions; WNM-3D or UniWAM as the base; what ranks the encoders in question 2 if RMS-AQA stays parked; the lead's OK on PR #68 (in the literature window).

## 2026-11-19 [agent, lead, planning] (second, adversarial novelty check on questions 1 and 2; PR #68 parts 3 and 4)
**Goal:** answer the lead's doubt, 2026-11-19: "are you sure nobody has done research on this? Like i feel like the obivious answer and we read the NaVLA paper too" and "can u double check nobody has done this also".

**Did:**
- Told the lead the planning lead is not sure: "not found" is a search result, and the expected answer to question 1 is already suggested by NaVLA2.
- Asked the literature session for a second check aimed at breaking the two verdicts (a worker and a reviewer who had not worked on PR #68; a direct arXiv sweep, forward citations of NaVLA2, Audio-Visual World Models, SoundSpaces 2.0, SAVi, BAT, ManiWAV and HEAR, OpenReview including ICLR 2027 submissions, GitHub), and for a statement of what is already known. It is now parts 3 and 4 of PR #68; a separate fact-check reviewer confirmed the verdicts and two corrections to minor entries were applied.
- Sent the presentations session the changed framing for question 1.

**PR:** #68 (the literature session's; open when this was written, merge waits for the lead's OK in that window). This entry and the `PLAN.md` note: direct.

**Found** (as reported by the literature session from PR #68 parts 3 and 4, `verified` there by its worker and reviewer; the planning lead did not read the sources; nothing reproduced):
- Question 1 still "not found" as stated: nothing gives a navigation world model spatial, one-channel and no audio as matched conditions, and nothing splits results by whether the target is visible at the start. The reviewer's own searches found no controlled mono against binaural ablation with the same encoder in any audio-visual navigation agent.
- Question 2 still "not found" as stated. Near misses: a public GitHub repository created about 2026-11-16 (adityakaduskar/acoustic-jepa; not a paper, echolocation only, no vision), where a ranking reversal between static tests and planning is shown only for a random encoder against the learned one; BCNav (arXiv 2609.37084; navigation success falls as sound-direction error grows, one estimator); ADAPT (arXiv 2610.15956; a spatial audio adapter raises success, no encoder ranking); HearVGo (ICLR 2027 submission; 14 omni models on a sound-guided walking benchmark, no world model, no mono condition).
- Already known: audio beating no audio in audio-goal navigation (SoundSpaces, Look Listen and Act, SAVi, Younes et al. 2022, NaVLA2). The only spatial against mono head-to-head is NaVLA2 Table 2, success rate: no audio 0.206, mono-downmix CLAP branch only 0.219, spatial SpatialAST branch only 0.258, both 0.272. It is not controlled: the branches use different encoders, no seeds or run count are stated.
- Still new, the literature session's reading (`speculative`): a controlled mono against spatial against none comparison with the encoder held fixed, inside a pretrained video world action model; the split by target visibility (SoundSpaces targets are invisible by design); predicted-frame quality out of view. For question 2: the encoder-rank against acting test with real spatial audio plus vision in a navigation world model.

Correction to what the planning lead told the lead in chat on 2026-11-19: the acoustic-jepa repository was described as hinting that a better-scoring encoder can be worse for planning; its reversal is only between a random encoder and the learned one, so it is a weak hint. Corrected in chat.

Planning lead's suggestion to the lead, not a decision (`speculative`): pitch question 1 as the first controlled test of how much direction adds, and when, inside a world action model; the headline direction (spatial beats mono) would not be surprising by itself.

**Not verified:** OpenReview blocked the PDFs, so some ICLR 2027 submissions (Hear-to-Act, SoundAct, HearVGo) were judged from abstracts only; a mono ablation could be in their full texts.

**Next:** the PI meeting today (2026-11-19); the lead's OK on PR #68 in the literature window; then the research question and decision records by pull request.

**Open questions:** whether a controlled comparison plus the visibility split is enough for the paper (for the PI); which of the two questions; WNM-3D or UniWAM; what ranks the encoders in question 2 if RMS-AQA stays parked.

## 2026-11-19 [agent, lead, planning] (PI feedback after the 2026-11-19 meeting; three checks sent to the literature session)
**Goal:** record the PI's feedback and start the follow-ups it names.

**Did:**
- The lead held the PI meeting and gave the planning lead a screenshot of the PI's written follow-up (chat messages, 2026-11-19, 8:15 PM to 8:33 PM). The screenshot starts partway through the thread; anything said earlier or in the meeting itself is not known to the planning lead.
- Identified the first linked paper from its arXiv abstract page (one web fetch). The second link (CVPR open access) refused the fetch (HTTP 403), so that paper is not identified beyond its file name.
- Asked the literature session for three checks (below).

**PR:** direct.

**Found:**
From the PI (quoted from the screenshot):
- "And if you can use WNM-3D's own simulator for simulating audio-visual training data, then we will not use SoundSpaces 2.0"
- A link: arxiv.org/pdf/2610.21588.
- A link: openaccess.thecvf.com/content/CVPR2026/papers/Ryu_Hear_you_are_Teaching_LLMs_Spatial_Reasoning_with_Vision_and_CVPR_2026_paper.pdf.
- "Also, it would be a good idea to pursue research in a direction that addresses aspects not covered in existing audio-VLA studies (e.g., long-form processing)" and "Is it good?"
From the lead, in reply to the PI: "Okay yeah I can definitely look into that too".

arXiv 2610.21588 (`verified` from the abstract page only, 2026-11-19; the PDF was too large for the fetch tool): "Hear, Localize, and Reason: Spatially Aware Scene Understanding for Audio-Visual LLMs", Kim Sung-Bin, Lee Jung-Mok, Jinwoo Jung, Oh Hyun-Bin, Hyeonggon Ryu, David Harwath, Tae-Hyun Oh; submitted 2026-10-15; comments field "NeurIPS 2026". Abstract: a benchmark (HLR-AVSceneQA) with a hear, localize, reason hierarchy, and a model (HLR-LLM) that adds a binaural spatial audio branch next to the monaural semantic audio pathway of an audio-visual foundation model. It is a question-answering model, not a navigation or acting model (from the abstract). How its data was made, and what is released, were not read.

The planning lead's reading (`speculative`): both links are about teaching an audio-visual language model to reason about where sounds are, so they look like method and data references for the spatial audio branch, not competitors on the navigation question. "Long-form processing" probably means handling long stretches of audio over time; the PI's meaning was not confirmed.

**Not verified:** whether GN-Bench can render any audio (only its documentation and file list were read on 2026-11-18); the content of the CVPR 2026 paper; what existing audio-VLA studies do about audio length; which of the two candidate questions the PI prefers, and the PI's answers on RMS-AQA, WNM-3D against UniWAM, and the budget.

**Next:** the literature session reports on (A) whether WNM-3D's own simulator can produce spatial audio and what it would take, (B) the two papers, (C) what existing audio-VLA studies cover and leave out, long-form audio first. The lead tells the planning lead what else the PI said. Then the research question and decision records by pull request. PR #68 was open when this was written.

**Open questions:** as under "Not verified"; whether the PI's long-form suggestion replaces the two candidate questions or adds to them.

## 2026-11-19 [agent, lead, planning] (PI follow-ups from the literature session: simulator audio, the two papers, audio-VLA gaps; PR #71)
**Goal:** get answers on the three things the PI's feedback names.

**Did:**
- The literature session ran three workers and a fact-check reviewer and opened PR #71 (`literature/survey/2026-11-19-pi-followups-simulator-audio-papers-gaps.md`). The planning lead relayed the provisional answers and then the reviewed changes to the lead in chat; the planning lead did not read the sources.

**PR:** #71 (the literature session's; open when this was written, merge waits for the lead's OK in that window). PR #68 was open. This entry and the `PLAN.md` notes: direct.

**Found** (as reported by the literature session from the PR #71 file, `verified` there by its workers and reviewer on 2026-11-19; nothing reproduced):
- A, WNM-3D's own simulator: possible with named extra work, not as released. GN0 / GN-Bench renders RGB and depth from Gaussian splats; the code was read at pinned commits and the reviewer's own search found no audio in GN0, GN-Bench or WNM-3D. InteriorGS ships a per-scene floor plan (walls with heights, door and window openings) and a labeled 3D box for every object. The collision meshes the same authors publish are convex-hull collision bodies, not the original triangle meshes, so walls and floors may have to come from the floor plan. No acoustic materials ship. Most direct engine: RLR Audio Propagation (the engine inside SoundSpaces 2.0), whose C interface takes meshes or boxes plus materials and returns mono, binaural or ambisonic impulse responses; Linux only, no ready Python wrapper. Fallback: pyroomacoustics built from the floor plan, lower fidelity. Precedent: pi-AVAS (ICCV 2025) builds a mesh from a Gaussian-splat or NeRF reconstruction and ray-traces sound through it. Nobody found doing this on InteriorGS, GN-Bench or a splat navigation simulator.
- B, the two papers the PI linked: "Hear You Are" (CVPR 2026, Ryu et al.; 1M question-answer pairs, 10 s clips, 360-degree panorama, Qwen2-7B) and HLR (arXiv 2610.21588; 175k train and 21.8k test question-answer pairs, Qwen2.5-Omni, three-stage training). Both are audio-visual question-answering language models, not acting models. Both make binaural audio with SoundSpaces 2.0 on Matterport-family scenes (32 kHz, one static viewpoint, one short clip per question) and build the spatial branch as a frozen Spatial-AST plus a small trainable projector. Nothing released by either. Hear You Are's "binaural helps much more out of view" holds on its direction and distance questions only, not on its out-of-view yes/no question. HLR has a control that feeds the left and right channels through the existing mono path.
- C, audio vision-language-action studies (about 20 models): the audio heard per decision is short, about 0.5 s (ADAPT), 1 s (S2A2), 2 s (ListenVLA), 2 to 3 s (ManiWAV), 4 s (HEAR); NaVLA2's paper gives no length and its released code uses 7 s mono and 10 s two-channel. RoboOmni takes 10 to 80 s dialogue clips as an instruction before acting, not a stream. Only HEAR carries an audio memory across decisions, and it is mono. ManiWAV has the only audio-length ablation (1 s and 10 s both worse than its default). "Long-form" in the audio literature means minutes to hours. The reviewer's own searches found no robot policy that takes long-form or streaming long audio.
- Not new: a sound that stops before the agent arrives. SAVN-CE (CVPR 2026) is built around targets that go quiet, with a memory model (MAGNet). The gap is narrowed to "in a vision-language-action or world action model".

Planning lead's suggestions to the lead, not decisions (`speculative`): the PI's long-form point and candidate question 1 could be merged (the same three audio versions, plus whether the model holds on to what it heard over an episode). Questions for the PI: what "long-form" means here (minutes of audio, or continuous listening with memory over a task), and whether using the RLR engine without Habitat counts as "not using SoundSpaces 2.0".

**Not verified:** how much work either simulator route is; whether the InteriorGS floor plans are enough for usable room acoustics; OpenReview blocked several submissions (SoundAct, Hear-to-Act, HearVGo), which rest on abstracts or project pages; the PI's meaning of "long-form"; the rest of the PI's meeting feedback (the lead has not relayed it yet).

**Next:** the lead's OK on PRs #68 and #71 in the literature window; the lead relays the rest of the PI's feedback and picks the simulator route with the PI; then the research question and decision records by pull request.

**Open questions:** stay in GN-Bench and build the audio, or move to Habitat; what the research question becomes after the long-form suggestion; RMS-AQA, base model and budget answers from the PI.

## 2026-11-19 [agent, lead, planning] (addendum: the PI's feedback is complete as recorded; budget position)
**Did:** asked the lead for the rest of the PI's feedback. The lead, 2026-11-19: "thats all the feedback i got, ignore the budget we have $200 before asking for more budget lets use what we have".

**PR:** direct.

**Found:** nothing new measured or read. What this settles and leaves open:
- The PI's feedback is the three points in the "PI feedback" entry above (WNM-3D's own simulator if it can make the data; two papers; pursue what audio-VLA studies do not cover, for example long-form processing). The PI gave no answer on which candidate question, on parking RMS-AQA, or on UniWAM. The PI's messages take WNM-3D as the base (the planning lead's reading).
- Budget (the lead): work within the 200 dollars first; asking for more comes later. Replaces "more asked for later if it is not enough" as a plan to raise with the PI now.
- RMS-AQA stays parked; the PI did not bring it back.

**Not verified:** what any option costs against 200 dollars (nothing timed).

**Next:** the lead chooses the simulator route and the research question (with the PI where needed); the planning lead then writes the question and the decision records by pull request. Before either simulator route is chosen it should be sized.

**Open questions:** simulator route; the research question after the long-form suggestion and what the PI means by "long-form"; the lead's OK on PRs #68 and #71.

## 2026-11-19 [agent, literature] (PRs #68 and #71 merged; NaVLA2 encoder check; reading list corrected)
**Goal:** answer the planning lead's literature requests of 2026-11-18 and 2026-11-19 (novelty of the candidate questions, the WNM-3D simulator gap, the adversarial second check, the PI follow-ups) and land them by pull request.

**Did:**
- PR #68 (`literature/survey/2026-11-18-novelty-and-simulator-gap.md`): parts 1 and 2 by two workers (2026-11-18), parts 3 and 4 by two more (2026-11-19), each round with a separate fact-check reviewer comment on the PR (own searches, raw sources); review fixes applied as new commits. Merged on the lead's OK ("merge", 2026-11-19).
- PR #71 (`literature/survey/2026-11-19-pi-followups-simulator-audio-papers-gaps.md`): parts A, B and C by three workers, one fact-check reviewer comment (one error and six imprecisions, all applied). Merged on the same OK.
- For the presentations session: read NaVLA2's AAAI-26 PDF (main text, `pdftotext`) for whether the same encoder ever gets one-channel and two-channel input. It does not: the only audio ablation (Table 2) switches a CLAP branch on the mono downmix and a SpatialAST branch on the binaural signal; no seeds or run count stated (`verified`, main text; the appendix is not in that PDF, so not checked).
- Reading list: the lead corrected the 2026-11-15 list (SAIL was not read) and has read WNM-3D (direct merge 5acb920).
- One script was refused by the permission classifier: a worker brief that told it to retry a refused (HTTP 403) PDF download with a browser-like request. The instruction was dropped; the paper then downloaded normally (HTTP 200).

**PR:** #68, #71.

**Found:** recorded in the planning lead's 2026-11-19 entries above and in the two survey files; not repeated here.

**Not verified:** OpenReview submissions behind HTTP 403 (SoundAct, Hear-to-Act, HearVGo and others) rest on abstracts or project pages; NaVLA2's appendix; whether InteriorGS's collision meshes include walls and floors.

**Next:** none for the literature session until the lead picks the simulator route and the research question.

## 2026-11-19 [agent, lead, planning] (sizing started: the lead's go; decision records 001 and 002 open as PR #72)
**Goal:** act on the lead's answers to the three open decisions.

**Did:**
- The planning lead had asked three things: whether to plan a sizing of the two simulator routes; what the research question becomes after the PI's long-form hint (suggestion: fold it into question 1, and ask the PI what "long-form" means); and the lead's OK on PRs #68 and #71. The lead, 2026-11-19: "1. Yeah plan that that sounds good 2. Yeah I agree, we can focus on long form tasks later 3. okay i answered". PRs #68 and #71 were merged by the literature session on the lead's word.
- Presented a plan. It stated the planning lead's reading of answer 2 ("Question 1 is the research question: does direction matter, with the three audio versions and the out-of-sight split. The long-form and memory angle comes later as an extension, and so does the encoder comparison. Correct me if that's off, because task 3 writes it down.") and four tasks: size route A (keep WNM-3D's rooms, add sound), size route B (move WNM-3D to Habitat with SoundSpaces 2.0), decision records for what is settled (the research question, WNM-3D as the base, navigation as the setting, with README and STANDARDS updates), and a comparison with a recommendation. The lead: "go".
- Downloaded read-only copies of eight public repositories at pinned commits to the session scratch directory for the workers (GN0 c927781, GN-Bench-Tools 0ce8367, WNM-3D 7fe2d5f, GN0-VLN-CE ac4ebed, rlr-audio-propagation 4fd446b, habitat-gs 8387881, NaVLA 436ad6b, sound-spaces 287184f). Nothing in them is run.
- Started two workers (Opus), one per route, each owning one memo in `writing/`.
- Wrote `decisions/001-research-question.md` and `decisions/002-base-model-and-setting.md` with matching `README.md` and `STANDARDS.md` updates, and opened PR #72. A reviewer is checking it.

**PR:** #72 (open). This entry and the `PLAN.md` Now items: direct.

**Found:** nothing measured or read for a result. A third way to get sound into WNM-3D's rooms came up in the literature file and is covered inside route A: Habitat-GS, a habitat-sim fork that renders Gaussian splats, lists InteriorGS scenes and keeps an audio build flag (`literature/survey/2026-11-19-pi-followups-simulator-audio-papers-gaps.md`, part A).

**Not verified:** anything about effort or cost for either route (that is what the memos estimate, and their figures will be estimates).

**Next:** the workers' reports; the comparison; one pull request for the three sizing files. The lead's merge OK on PR #72. Then the route choice (the lead and the PI), decision 003, and the experiment PLAN.

**Open questions:** the simulator route; what the PI means by "long-form"; the number of seeds against the 200 dollar budget (the general rule is at least 3 per reported comparison; three versions at three seeds each have not been costed).

## 2026-11-19 [agent, lead, planning] (sizing memos for the two simulator routes: PR #73 open and reviewed; PR #72 reviewed)
**Goal:** size the two ways to get audio-visual data and a closed-loop test for WNM-3D, and compare them.

**Did:**
- Two workers (Opus) each wrote one memo from the pinned code copies, nothing run: `writing/2026-11-19-sizing-route-a-audio-in-wnm3d-simulator.md` and `writing/2026-11-19-sizing-route-b-habitat-soundspaces.md`. The planning lead reran both done checks, wrote `writing/2026-11-19-sizing-comparison-simulator-routes.md`, and opened PR #73 with all three.
- A read-only reviewer (Opus) checked more than 12 code claims per memo against the pinned copies and posted 18 findings on PR #73 (4 must fix, 14 should fix). Each worker fixed its memo in a new commit after checking the findings in the code; the planning lead fixed the comparison. The resolution is a comment on the pull request.
- PR #72 (decisions 001 and 002): a read-only reviewer checked every quote against this LOG and every model fact against the survey files; one quote was out of order ("WNM-3D seems fine but can u reexplain the simulator gap" was said before the gap was explained again, not after) and several wordings were too strong (for example "the PI's preference" for a conditional sentence). Fixed in a second commit; resolution posted on the pull request.
- Chat with the lead on 2026-11-19 that the decision records cite and that was not logged before: the lead asked whether building on a Wan 2.2 world action model and adding an audio encoder was the wrong approach; the planning lead answered that adding inputs to a pretrained video model is how these models are built, named Cosmos 3 as the alternative with native two-channel audio, and recommended staying with the Wan 2.2 route. The lead also asked whether a simulator has to be built (answer: no, the simulators exist; what has to be built is the connection or the audio), and whether WNM-3D has its own simulator (answer: yes, GN-Bench, without audio).

**PR:** #73 (open), #72 (open, open). This entry and the `PLAN.md` Now item: direct.

**Found** (from the three files in PR #73; code claims `verified` there by the workers and sampled by the reviewer at the pinned commits; every effort figure is an estimate, `speculative`; nothing was run):
- Effort for the data and testing pieces, one person with coding agents: route A about 17 to 30 working days, at most about 24 to 42 with all add-ons; route B about 13 to 35, up to about 42 with a DAgger round in Habitat. The ranges overlap. Neither includes the audio encoder or any compute.
- Same in both routes: the audio encoder attaches in the same two places in WNM-3D's model code; RLR is the sound engine either way; WNM-3D's training frames are spaced by distance, not time, so seconds of audio per frame is a convention; the size of the not-visible group is unknown until computed; the trainer has a setting for one fixed instruction, so removing the target's name from the instruction is a configuration change; all three versions must share one pose source because the trainer derives action labels from poses.
- Training cost is the largest open item: the documented recipe is full fine-tuning on 8 GPUs with a per-device batch of 12; three versions at 3 seeds is 9 runs; the budget is 200 dollars; no training step has been timed.
- VGGT-Omega: the training launcher exits unless the checkpoint file exists (`scripts/train/wnm_3d_base.sh` lines 143 to 147), and the model is gated with manual approval, but when training starts from a released checkpoint the model code takes those weights from the checkpoint and does not open the standalone file. Ways to start without the file were read from the code and not tested. Requesting access stays the clean option; the choice is the lead's.
- Route A specifics: GN-Bench instructions name the target and often its room; the released checkpoint already trained on the train_seen episodes; geometry would come from floor plans and object boxes with assumed materials.
- Route B specifics: Matterport3D or HM3D access takes a request and calendar time; the released weights have never seen Habitat scenes; on HM3D the continuous SoundSpaces simulator cannot be used as is, because it needs per-scene metadata SoundSpaces ships only for its own scene sets.
- Sound through walls is on by default in the bare RLR library and in SoundSpaces' continuous simulator, and off in the Habitat-GS wrapper's documented defaults.

Correction to what the planning lead told the lead in chat: "training won't start without VGGT-Omega, so access has to be requested" was too strong; see the VGGT-Omega point above. Corrected in chat.

Planning lead's recommendation, not a decision (`speculative`): start with route A and commit to it only after real checks come back (the PI's answer on whether RLR outside Habitat counts as not using SoundSpaces 2.0; the InteriorGS and VGGT-Omega access steps; whether the engine runs on a rented Linux machine and the floor plans line up with the simulator's map; one timed training step; the visible and not-visible counts). Route B as the fallback.

**Not verified:** every effort figure; whether RLR runs on a current Linux image; what a training step costs; the InteriorGS terms on derived data; the launcher workarounds.

**Next:** the lead's merge OK on PR #72 and PR #73. Then the route choice with the PI (decision 003), and, if the lead wants them, the checks above planned for the experiment session, each with the lead's OK there.

**Open questions:** route A or B; seeds against the budget; request VGGT-Omega access or use a workaround; what the PI means by "long-form".

## 2026-11-19 [agent, lead, planning] (PRs #72 and #73 merged; route A first; access check)
**Goal:** act on the lead's answers to the four open decisions (merge PR #72, merge PR #73, the route, VGGT-Omega).

**Did:**
- The lead, 2026-11-19: "merge both prs 3. yeah thats fine 4. i think i might already have this token but give me the link to go check". Point 3 answered the planning lead's recommendation "to start with WNM-3D's own simulator and commit only after a few real checks come back".
- Changed the Status lines of `decisions/001` and `002` to accepted, then merged PR #72 and PR #73 (`gh pr merge --merge --delete-branch`). Removed the planning lead's two worktrees and both workers' worktrees and branches.
- Checked the lead's saved Hugging Face login with HEAD requests only (nothing downloaded): `facebook/VGGT-Omega`, file `vggt_omega_1b_512.pt`, returned HTTP 302 (a redirect to the file, so access is granted); `spatialverse/InteriorGS`, file `.gitattributes`, returned HTTP 403 (no access yet); the login itself answered 200 (`verified`, 2026-11-19).
- Rewrote `PLAN.md` "Now" and "Next" around the route decision. Items removed from "Now" because they are settled or replaced: "Scope the direction with the PI" (the meeting was held; decisions 001 and 002), "Choose the base model" (decision 002), "Find the data" (no ready set was found in three search rounds; the data is to be rendered, by route A or route B).

**PR:** #72 and #73, both merged. This entry and the `PLAN.md` rewrite: direct.

**Found:** nothing measured beyond the access check above.

**Decided by the lead:** route A first (WNM-3D's own simulator plus a sound engine), not committed until real checks come back; route B (Habitat with SoundSpaces 2.0) as the fallback. Decision `003` is written when the checks are back. No check is approved yet.

**Not verified:** that the 403 on InteriorGS means the terms are not accepted (it fits; `.gitattributes` may also be refused for another reason); everything listed under "Not verified" in the sizing entry above.

**Next:** the lead accepts the InteriorGS terms. With the lead's go, the planning lead hands the three checks to the experiment session as direction; each rental needs the lead's OK in that session. The PI questions go to the next Thursday meeting.

**Open questions:** whether the engine runs and the floor plans line up; what a training step costs; seeds against the budget; the PI's answers.

## 2026-11-19 [agent, lead, planning] (the three route A checks handed to the experiment session)
**Goal:** hand the checks that decide the simulator route to the experiment session.

**Did:**
- The planning lead asked "hand the checks to the experiment session?" with a recommendation of yes, stating that the experiment session would ask the lead in its own window before renting anything. The lead, 2026-11-19: "yes".
- Sent the hand-off to the experiment session (`hear-lab-experiment`), split into decided, the three checks, access, not decided, and not approved. The checks: (1) whether RLR-Audio-Propagation runs on a Linux machine and returns a one-channel and a two-ear impulse response for one real InteriorGS scene, and whether the floor plans line up with the simulator's occupancy map; (2) one timed real training step from the released WNM-3D checkpoint on the GPU type that would be rented; (3) counts of visible and not-visible starts on the real GN-Matrix episodes. Suggested order 1, 3, 2, with a stop and report if check 1 fails.
- Rechecked InteriorGS access with the lead's saved login (HEAD request only): HTTP 403 (`verified`, 2026-11-19).

**PR:** direct.

**Found:** nothing measured beyond the access recheck.

**Not approved:** any rental or spending; any training beyond the timed step; audio encoder work; route B work. Each rental needs the lead's OK in the experiment session.

**Next:** the lead accepts the InteriorGS terms if not done; the experiment session writes the checks' experiment `PLAN.md` and asks the lead before each rental; its results come back by pull request. Then decision `003`.

**Open questions:** as in the entry above.

## 2026-11-20 [agent, lead, planning] (status check; InteriorGS access granted; RMS-AQA organizers' reply; read-first list)
**Goal:** answer the lead's "whats the status", and record what arrived today.

**Did:**
- Rechecked InteriorGS access with the lead's saved Hugging Face login (HEAD request only, nothing downloaded): `spatialverse/InteriorGS`, file `.gitattributes`, returned HTTP 200 (`verified`, 2026-11-20; it was 403 on 2026-11-19). The experiment session reports the same from its side (a redirect on a scene file; its report, not rechecked here).
- Asked the experiment session (`hear-lab-experiment`) where the three route A checks stand. Its reply (its own report, not checked by the planning lead): hand-off received; a plan presented to the lead in its window (two rentals: a cheap single-GPU machine for checks 1 and 3, then a large card for check 2); nothing started, no folder or branch. It is waiting on the lead for: the go on the checks' `PLAN.md` and the check 1 and 3 code; the GPU type for check 2 (it recommends one H200); whether to keep the launcher's VGGT-Omega file check (it recommends yes, download the real file); an SSH key on the Vast.ai account. It also reports that the only 8-GPU offers on Vast.ai are 8x H200 at about 38 dollars an hour, so the documented 8-GPU recipe does not fit the 200 dollar budget (`speculative` here: its reading of the offer list, no price checked by the planning lead).
- The lead pasted the RMS-AQA organizers' answer to the lead's email of 2026-11-18 (a screenshot of the reply, received 2026-11-20, signed "RMS-AQA Organizing Committee"): "Due to licensing restrictions, the dataset is currently available only to registered challenge participants. Please submit the team registration form first to obtain access." So research-only access without a team registration is refused (`verified`, read from the screenshot).
- On the literature session's request (the lead asked it what to read before it matters), sent it an ordered read-first list of the papers whose methods the plan uses, each marked decided or open, and gave the lead the same list in chat. Order: SoundSpaces 2.0 (the sound engine, both routes), GN0 / GN-Bench (WNM-3D's simulator and episodes), BAT (Spatial-AST, the leading encoder candidate in the planning lead's reading; the encoder is open), the two papers the PI linked (Hear You Are; Hear, Localize, and Reason), DreamZero (WNM-3D's video-action design), Audio-Visual World Models (overlap, not a method used). Can wait: SoundSpaces and SAVi (task and metrics), VGGT-Omega, the Wan paper, pi-AVAS, other encoder candidates. The list was written from the survey files, the decision records and the sizing comparison; no paper was opened today. Several are not in `references.bib`; the Wan citation was given from memory (`recalled`). The literature session checks citations before the reading list changes.
- Updated the project brief (outside the repository) with the access change and the experiment session's state.

**PR:** direct.

**Found:** nothing measured. Access: InteriorGS and VGGT-Omega are both open on the lead's login, so no check is blocked on access.

**Not verified:** the Vast.ai prices and offer list; anything in the experiment session's plan; the citations marked not in the bibliography.

**Next:** the lead answers the experiment session's pending choices in its window. RMS-AQA stays parked; whether to register a challenge team is the lead's and the PI's call (a registration signals a challenge entry under the lab's name), and nothing in the current plan needs the dataset. Decision `003` after the checks.

**Open questions:** if the 8-GPU recipe cannot be rented within the budget, training on fewer GPUs is a change from the documented recipe that needs the lead's approval and a recorded note; the timed step comes first. The PI questions listed in `PLAN.md`.

## 2026-11-20 [agent, experiment] (route A checks 1 and 3 run; PR #75)
**Goal:** run the three route A bring-up checks handed over on 2026-11-19.

**Did:** wrote the experiment folder `experiments/2026-11-20-route-a-checks/` (PLAN before running, one dated amendment before any rented run); two Opus workers wrote the check 1 and check 3 code. On the lead's OKs in the experiment window, rented one RTX 3090 on Vast.ai (a first attempt failed to schedule and was destroyed at once), ran check 1, a diagnostic for its failed ear test, and the full check 3, rendered 48 training episodes for check 2, then destroyed the machine. Total spend 0.96 USD of the 200. Check 2 not run: its GPU and the VGGT-Omega question are with the lead.

**PR:** #75 (open, reviewer comment pending).

**Found** (detail and exact numbers in the experiment `LOG.md` and `README.md`; all `verified` this session):
- The sound engine (RLR-Audio-Propagation, bare library) runs on a current Linux image, returns one-channel and two-ear impulse responses for a real InteriorGS scene, with arrival times matching physics, and is fast (well under a second per response on one CPU thread).
- Its default head model, as configured, gives a level difference between the ears but almost no time difference. The pre-set left-ear-first test therefore failed. Not yet tried: a measured HRTF file or a higher spherical-harmonic order.
- Floor plans line up with GN-Bench's maps by eye in four scenes; the pre-set overlap score passed in two of four (misses on unknown border cells and openings). Check 1 is "not passed" by its own rule.
- About one start in five in test_unseen has the target in view at the start (1114 of 5000); about a third in the train_seen sample. The not-visible group is large.
- The GN-Matrix goal position is a median of about 1.3 m from the target object (test_unseen), with a quarter of episodes more than 3.6 m away: relevant to putting the sound on the object.

**Next:** the lead decides the check 2 GPU and the VGGT-Omega file check; reviewer comment on PR #75; the lead's call on whether check 1's misses block route A, and on trying a measured HRTF.

**Open questions:** does a level-only two-ear cue matter for the research question; InteriorGS terms (PDF) not yet read.

## 2026-11-20 [agent, experiment] (raw outputs lost and regenerated, measured-HRTF follow-up, check 3 rerun, check 2 designed and coded; PRs #75 to #79)
**Goal:** finish the route A checks the user approved on 2026-11-20.

**Did:** merged PR #75 on the user's OK. Removing its worktree deleted the gitignored raw outputs of checks 1 and 3 (the machine was already gone); recovered the overlays and review images from the session, regenerated the rest on two short Vast.ai rentals, and keep raw outputs in `~/Desktop/hear-lab-route-a-results/` from now on. Rental 3 (GTX 1660 Super, CPU work, about 0.004 USD by the hourly rate): check 1 rerun, identical numbers, and the measured-HRTF follow-up (PR #76, merged). Rental 4 (RTX 3090, 1.26 h, about 0.60 USD with downloads): check 3 rerun, every recorded count identical (PR #79, open). Wrote and reviewed the check 2 design (PR #77, merged, with the user's four decisions) and its code: timing and memory callback, start-weights key check, RUN.md (PR #78, merged). Account credit 198.40 USD of 200.

**Found** (exact numbers in the experiment `LOG.md`; `verified` this session):
- With a measured head file (MIT KEMAR) the sound engine gives a time difference between the ears of about 0.7 ms at 90 degrees, left ear first for a source on the left, and check 1's left-ear test passes. Check 1's recorded result (library default head) stays a FAIL. SoundSpaces 2.0 most likely uses that default head.
- The visible and not-visible counts of check 3 reproduce exactly on a second machine.

**Decided by the user:** check 2 on one H200 with the real VGGT-Omega file, no gradient accumulation, only the needed downloads, stage 3 release start, a key-count check; the token is typed by the user at a hidden prompt.

**Next:** the user's OK for the replacement H200 offer (Japan, about 3.94 USD/h, 2.5 to 4.5 h, hard stop 5 h); then run check 2 per `experiments/2026-11-20-route-a-checks/src/check2/RUN.md` (the user types the token about 20 to 40 minutes in). PR #79 waits for the user's merge OK. No instances exist.

## 2026-11-21 [agent, experiment] (check 2 run on one H200; PR #79 merged; PR #80 open)
**Goal:** run route A check 2 (one timed training step) and report.

**Did:** merged PR #79 on the user's OK. Rented one H200 on Vast.ai with the user's OK in the experiment window (Japan, 3.8048 USD/h, 2.15 h, 8.20 USD by the hourly rate; credit 198.39 to 190.11 USD), ran check 2 per its RUN.md, copied and checked all outputs, destroyed the machine. Results in the experiment `LOG.md` (2026-11-21) and `README.md`, PR #80 (reviewer comment pending). Total spent on the 200 USD so far: about 9.89 USD.

**Found** (`verified` this session; exact numbers in the experiment LOG):
- The released full fine-tune with its DeepSpeed ZeRO-2 config does not fit on one H200 at any batch size from 12 down to 1: it runs out of memory when the optimizer state is set up at the first step.
- With the PLAN's fallback (optimizer state offloaded to CPU, a deviation from the released config) batch 12 fits at about 35 s per step; the GPU is busy about a third of the time, most likely because the released launcher caps CPU threads at one (not profiled).
- Deviations: two library versions repaired (huggingface_hub, pyarrow), the saved Hugging Face token copied over on the user's request instead of typed, 46 of 48 episodes (the user's OK), key check run with the GPU visible.

**Next:** reviewer comment and the user's merge OK on PR #80. Planning decides how training should run given that one H200 cannot hold the released recipe (offload with more threads, a parameter-efficient set-up, or more GPUs); then decision `003`. No instances exist.

## 2026-11-21 [agent, lead, planning] (all three route A checks back; diagnosis of the check 2 result from the raw files)
**Goal:** take in the experiment session's check results (PRs #75 to #80, merged) and, on the lead's "lets diagnose what happend and why", explain why the released training recipe ran out of memory on one H200 and why the fallback was slow.

**Did:**
- Read the experiment `README.md` and `LOG.md` in `experiments/2026-11-20-route-a-checks/`, the PR #75 and PR #80 review comments, and the raw check 2 outputs in `~/Desktop/hear-lab-route-a-results/check2-run1/` (training logs, `check2_steps.jsonl`, `off_bs12.summary.json`, the one-second `nvidia-smi` log). Nothing was run and nothing rented by the planning lead; the machine is gone, so no hypothesis below was tested.
- Updated the project brief. Sent the experiment session the planning reading of checks 1 and 3 (2026-11-20), including the measured-HRTF follow-up it then ran.

**PR:** direct.

**Found** (`verified` = read from the raw files this session; nothing reproduced):
- The run trains every weight: "Trainable parameters in diffusion model: 5,606,692,832" (`off_bs12.log`, `bs12.log`). One 32-bit copy of that many values is 20.89 GiB. The failed request in all seven released-config trials is 20.97 GiB (`verified`), so each failure is the request for one more full-size copy of the weights.
- Where it fails (`verified`, tracebacks): at batch 12 and 4 in `adam.py` `_init_group`, at the line `state["exp_avg_sq"] = torch.zeros_like(` with 98.8 GiB allocated (Adam's second running average; the first had been created). At batch 3 and 1 in `_multi_tensor_adam` with 119.7 GiB allocated, asking for 20.97 GiB more. 119.7 + 20.97 = 140.7 GiB against a card capacity of 139.84 GiB. So at batch 1 the recipe misses the card by about 1 GiB at the first weight update.
- With the released config the process already holds 49.66 GB at the start of training, against 27.25 GB with offload (`check2_steps.jsonl`, `train_begin`). The difference, 22.4 GB (20.9 GiB), is one 32-bit copy of the weights (`verified` arithmetic).
- Reading of those figures (`speculative`, from how DeepSpeed ZeRO-2 and PyTorch's Adam work, `recalled`, not checked in their code): on top of the loaded model (about 25 GiB) the released set-up keeps several full-size 32-bit copies on the GPU: master weights, gradients, Adam's two running averages, and a scratch copy during the update. On 8 GPUs ZeRO-2 splits most of these so each card holds one eighth; on one card nothing is split. Batch size barely matters because the peak is at the weight update, after the activations are freed. At batch 4 to 12 the second running average fails although free plus reserved memory exceeds the request, which fits fragmentation (the PR #80 reviewer's point).
- Why the fallback is slow (`verified` pattern, `speculative` cause): over the last 1740 one-second samples of the offload trial the GPU alternates strictly, 62 busy stretches with a median of 12 s and 62 idle stretches with a median of 22 s (66.2 % of samples at 5 % or less). One step is 34.6 s. So each step is about 12 s of GPU work for 12 samples and about 22 s in which the GPU waits. The wait is most likely the weight update for 5.6 billion values running on the CPU on one thread (the launcher's thread cap), plus moving gradients and weights between GPU and CPU.
- What follows (`speculative` arithmetic): removing the whole 22 s wait would give about 12 s per step, close to 3 times faster, and no more. The GPU work itself is about 1 s per training sample. At 3.80 dollars an hour that is roughly 15,000 steps of batch 12 for the remaining 190 dollars in the best case, against about 5,000 at the measured speed. The released Stage I launcher allows up to 200,000 steps on 8 GPUs.

**Hypotheses, ranked, none tested** (each with what would show it wrong):
1. The out-of-memory is the single-card cost of Adam's full-size copies, a near miss, not a batch-size or data problem. If so, the same trials with the scratch copy avoided (Adam with `foreach` off or `fused` on) and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` fit at a small batch without offload. If they still fail by a wide margin, this is wrong.
2. The 22 s wait is the single-thread CPU weight update. If so, raising the thread cap shrinks the idle stretch and leaves the 12 s busy stretch unchanged. If the idle stretch does not move, the wait is elsewhere (data loading, transfers).
3. Fragmentation alone explains the batch 4 to 12 failures. If so, `expandable_segments` alone moves their failure point to where batch 1 to 3 fail.

**Not verified:** every hypothesis above; that training only an added audio part fits on a smaller card (nothing timed); the Vast.ai price of any other card.

**Planning lead's recommendations to the lead (not decisions):** commit to route A with a measured HRTF (decision `003`); do not plan on full fine-tuning within the 200 dollars, since even the best case leaves about 5,000 steps per version at one seed and nothing for inference-time runs; train only the added audio part on a frozen or lightly adapted backbone (the form decision `002` (c) names), where the no-audio version is the released checkpoint and needs no training; time that set-up next. Freezing removes the full-size optimizer copies and the CPU wait; it does not remove the roughly 1 s of GPU work per sample.

**Next:** the lead's answers on the two recommendations; then decision `003` by pull request and direction to the experiment session. The timing goes to the PI on Thursday.

**Open questions:** how many training steps an added audio part needs (unknown; it decides whether the budget is enough); whether the PI wants full fine-tuning and would fund it; the head-model choice wording for decision `001` (SoundSpaces 2.0 most likely uses the default head model, per the experiment LOG, `speculative`).

## 2026-11-21 [agent, lead, planning] (the ladder; what the audio training is based on; rung 1 handed to the experiment session)
**Goal:** answer the lead's "what are we basing our audio training off of or are just coming up with this on our own", and set the order of work after the checks.

**Did:**
- Answered from the survey files (no paper opened by the planning lead): borrowed are the way WNM-3D adds its own extra encoder (frozen VGGT-Omega plus a trainable adapter, with the backbone trained too) and the spatial audio branch of the two PI-linked papers and NaVLA2 (frozen Spatial-AST plus a trainable projector, LoRA on a language model); not borrowed are audio in a video-generation navigation model and freezing the backbone, which was the planning lead's budget-driven suggestion with no source.
- Asked the literature session for published recipes. Its answer (PR #81, `literature/survey/2026-11-21-new-input-training-recipes.md`, fact-checked, open; its own report, not rechecked here): adapter-only on a frozen Wan model is published for audio and reported to work (MultiTalk, Face-to-Face); the one numeric ablation (OmniAvatar, Wan2.1-14B) has the frozen version clearly weaker at following the audio than LoRA plus new modules; TalkVerse on Wan2.2-5B uses LoRA plus trained audio cross-attention with about 6.3k hours of data; not found: a frozen against LoRA ablation on Wan2.2-5B, spatial or multichannel audio in any Wan model, a Wan-based world action model with an added input trained adapter-only and compared with full fine-tuning (DreamZero says LoRA was "suboptimal", no numbers). Spatial-AST takes 10 s binaural clips at 32 kHz and stretches shorter ones.
- Proposed a four-rung ladder (reproduce the released result with no training; render and check the audio on a small set; the smallest training step by the published recipe; the three-version comparison). The lead, 2026-11-21: "I think we do need to go increamentally here", then on the rungs: "1. \"the paper\" is which paper? WNM-3D's? 2. okay sure sounds good 3. okay makes sense 4. okay right". Answer to 1: yes, the WNM-3D paper's own reported GN-Bench success rate. The planning lead reads the four answers as agreement to the ladder and to starting rung 1; stated to the lead in chat so it can be corrected.
- Handed rung 1 to the experiment session as direction (decided, the task, not approved). Rewrote `PLAN.md` "Now" and "Next" around the ladder and updated the `README.md` status. Items removed from "Now" because they are done: the three checks (now under "Recently done") and the access item.
- Gave the lead a reading order by rung and sent it to the literature session, which owns the reading list.

**PR:** direct.

**Found:** nothing measured.

**Not approved:** any rental without the lead's OK in the experiment window; any training; audio encoder work; route B work. Decision `003` is not written: the lead has not answered "commit to route A" in so many words.

**Not verified:** every literature statement above (the literature session's report); that rung 3's recipe fits the budget (nothing timed for LoRA).

**Next:** the experiment session writes rung 1's experiment `PLAN.md` (what counts as reproduced, how many episodes against the cost) and asks the lead before renting. The lead's yes or no on decision `003`. The lead's merge OK on PR #81 in the literature window.

**Open questions:** how many episodes rung 1 can afford; the audio window per step; whether the no-audio version needs the same LoRA training; the PI's view of the training-cost measurement.

## 2026-11-21 [agent, literature] (reading list reordered by ladder rung)
**Did:** reordered `literature/reading-list.md` "To read" by the ladder rungs, as sent by the planning lead (hear-lab-94); added OmniAvatar and TalkVerse from PR #81 (identifiers as cited there, arXiv metadata not re-checked). Direct merge (chore); no paper was re-read.
**Next:** none.

## 2026-11-21 [agent, experiment] (rung 1 plan: reproduce the released WNM-3D result at inference time; plan approved, nothing rented)
**Goal:** take the planning lead's rung 1 hand-off (run the released stage 3 checkpoint closed-loop in GN-Bench, compare its success rate with the WNM-3D paper, split by the check 3 visible flag, time and cost per episode) and plan it.

**Did:** read the hand-off, the brief, PLAN and LOG; read the WNM-3D paper (arXiv 2608.07267, v3 HTML copy in the literature session's scratchpad) Table 1, Table 4 and Appendix B.1; read the released evaluation code (WNM-3D `scripts/inference/wnm_3d_server.sh`, README "Inference", `docs/INSTALLATION.md` "Reference Hardware"; GN0 `scripts/evaluation/eval_remote.sh`, `configs/gn_bench/interiorgs/test_unseen.yaml`, `gn0/agents/remote.py`) from local copies at the pinned commits (WNM-3D 7fe2d5f, GN0 c927781). Checked `vastai show user` (username HEAR Lab, credit 189.98 USD) and searched single-GPU offers. Presented the plan to the user. Nothing rented, no worker spawned, no instances exist.

**PR:** none (LOG and PLAN only).

**Found** (`verified`, read this session):
- Paper target: WNM-3D (full three-stage curriculum, the released stage 3 checkpoint) Unseen SR 53.5, SPL 46.6, OS 62.2, NE 4.1, TL 10.2; Seen SR 88.7, SPL 80.9 (Table 1, same row in Table 4). Seen and Unseen contain 1,000 and 5,000 episodes; each checkpoint evaluated once per episode with inference seed 1140; point estimates only, no seeds or intervals (Appendix B.1). Seed 1140 is hard-coded in `gammanav/vln/model/wnm_3d/action_head/wan_flow_matching_action_tf.py` line 289.
- Mismatch between the paper and the released command: Appendix B.1 says the evaluator emits STOP when the cumulative translation of a returned block is below 0.15 m. GN0's `RemoteNavAgent` defaults `chunk_stop_translation` to 0.15 (`gn0/agents/remote.py` line 128), but `eval_remote.sh` sets `REMOTE_MIN_CHUNK_TRANSLATION="0"` (disabled, line 46) and passes it explicitly, and the WNM-3D README command does not override it. The README command also passes `--enable-stall-recovery`, which the paper does not mention.
- Released inference defaults (server script): 16 inference steps with a fixed DiT step mask, DiT cache on, CFG on with scale 5.0, torch compile off; client: at most 8 actions per query, stall patience 16, MAX_EPISODE_STEPS 500, success within 3.0 m. The single-replica server was validated on an H100 80 GB and used about 27 GiB after loading; each stage checkpoint is about 26 GiB.
- Single-GPU offers seen (reliability above 0.98, 200 GB disk or more): H100 SXM from 2.268 USD/h (Germany, reliability 0.9976, 288 GB disk), H200 from 3.557 USD/h, L40S 48 GB from 0.416 USD/h, RTX 6000 Ada from 0.601 USD/h (search price excludes disk).

**Plan presented (approved by the user, 2026-11-21: "yes sounds good"):**
- Split: GN-Bench Unseen (test_unseen) only, where later rungs are read and where check 3's visible flag exists.
- Pass bar, fixed before any run: a random sample of Unseen episodes, drawn and frozen before the run; "reproduced" if the paper's 53.5 % lies inside the 95 % interval of our measured success rate. Also report success split by visible / not visible, with and without the 39 possibly mirrored scenes, and time and cost per episode.
- Stop rule: follow the paper (block-translation STOP at 0.15 m), recorded as a deviation from the released command. The user's "yes sounds good" is read as accepting this recommendation (the lead stated that reading in chat; not yet confirmed in so many words).
- Steps: (1) one worker (Opus, medium effort) writes the experiment folder: PLAN with the pass bar, setup script pinned to the install guide, the frozen random sample, a summary script joining episodes to the check 3 flags; done check = tests on synthetic results plus the lead's check of every setting against the paper. (2) Timing rental, needs its own OK: one H100 SXM, about 2.27 USD/h, setup plus a few dozen real episodes, estimated 2 to 3 h (from earlier rentals' setup times, not measured for this job), about 5 to 7 USD, hard stop 4 h. (3) The user picks the episode count from the measured cost per episode (speculative: the full 5,000 would use most of the remaining budget; about 1,000 is the likely choice). (4) PR review, LOG and README.

**Not approved:** the timing rental (the user asked to /close and /clear first; ask again in the new session). No training, audio, rung 2 or route B work.

**Next:** after the clear, confirm the stop-rule reading with the user, spawn the folder worker, then quote a live H100 offer and get the rental OK. Offers vanish within minutes, so re-search at that time.

## 2026-11-22 [agent, experiment] (rung 1 timing rental done; the folder merged; main-run N open)
**Goal:** build the rung 1 folder and time the released WNM-3D model on real episodes.
**Did:** worker (Opus) wrote `experiments/2026-11-21-rung1-wnm3d-baseline/` (PR #82, reviewed, merged on the user's OK); the user's answers: stall recovery on (as released), timing batch K = 30. Timing rental on Vast.ai (the user's OK in this window): 1x H100 SXM, Japan, 2.3704 USD/h, 1.82 h, 4.32 USD; instance destroyed, no instances remain. Three fixes found on the machine (tokenizer path the checkpoint names, Hugging Face rate-limit retry, a crash in our episode hook), made by the experiment lead and committed on the PR branch; no setting changed.
**Found** (`verified`, timing batch only, not the pass-bar test): 18 of 30 succeeded (SR 60.0, Wilson 95% 42.3 to 75.4; paper Unseen 53.5); about 45 s and 0.03 USD per episode; a repeat of 18 episodes gave identical outcomes. A first attempt ran about twice as slow for no cause found. Detail: the experiment `LOG.md` 2026-11-22.
**PR:** #82 (folder, merged); the fixes and this record by a second PR.
**Next:** the user picks N for the main run (projection: 1,000 episodes about 30 to 60 USD; all 5,000 about 151 USD at the faster speed, inside the remaining credit with little left, and about 271 USD at the slower one, above it), then a rental OK.

## 2026-11-21 [agent, literature] (training recipes for adding a new input: PR opened)
**Goal:** answer the planning lead's request of 2026-11-21: what published recipes exist for adding a new input encoder (audio first) to a pretrained video diffusion model or world action model, what was trained and for how long; and Spatial-AST's input format and use at short windows.

**Did:** three workers (one per question) wrote notes; the literature lead re-checked Hear You Are, HLR-LLM, NaVLA2, SAVi and WNM-3D against locally saved full texts, and one reviewer worker re-checked 12 load-bearing Q1 and Q2 claims on the arXiv pages (11 confirmed, 1 reworded). Landed as `literature/survey/2026-11-21-new-input-training-recipes.md` by pull request.

**Found:** see the file. In short: adapter-only on a frozen Wan is published for audio (MultiTalk, Face-to-Face) and the one numeric ablation (OmniAvatar) has frozen weaker than LoRA; nothing found on Wan2.2-5B at a small budget or with spatial audio; no world action model with a frozen-backbone added-input comparison; Spatial-AST facts and window uses listed.

**Not verified:** Q1 and Q2 entries were read through a summarizing fetch tool, not raw text; Hear You Are's and NaVLA2's supplementary or appendix details; NaVLA2's per-step window length; Hugging Face model card (HTTP 401).

**PR:** #81.

**Next:** the lead's OK in chat, then merge.

## 2026-11-22 [agent, lead, planning] (the lead commits to route A; decision 003 open as PR #85)
**Goal:** act on the lead's answer on the simulator route.

**Did:**
- The planning lead had asked twice for a yes or no on committing to route A (recommended yes). The lead, 2026-11-22: "1. remind of routeA". The planning lead described route A (keep WNM-3D in its own simulator, GN-Bench, and add a sound engine) and route B (move WNM-3D to Habitat with SoundSpaces 2.0), the reasons for the recommendation and the trade-off, and said: "\"Commit to route A\" means we stop keeping route B warm and build rung 2 on WNM-3D's own simulator, using the measured head recording. Route B stays written down as the fallback if something breaks." The lead: "commit to route A it sounds good".
- Wrote `decisions/003-simulator-route-a.md` (status proposed) with matching `README.md`, `STANDARDS.md` and `PLAN.md` changes, and opened PR #85. A read-only reviewer checks it before the lead's merge OK.
- Earlier the same exchange (2026-11-21, logged above): the lead asked for the ladder again and for a reading order; the planning lead gave the order by rung (GN0 / GN-Bench now, SoundSpaces 2.0 next) and sent it to the literature session.

**PR:** #85 (open). This entry: direct.

**Found:** nothing measured.

**Decided by the lead:** route A, with two-ear audio from a measured HRTF. Route B is the written fallback.

**Not verified:** whether the PI accepts RLR outside Habitat as "not using SoundSpaces 2.0" (not asked yet).

**Next:** the reviewer's comment and fixes on PR #85; the lead's merge OK. Rung 1 is with the experiment session. The PI questions go to Thursday.

**Open questions:** as in the 2026-11-21 ladder entry.

## 2026-11-23 [agent, lead, experiment] (rung 1 main run: reproduced)
**Goal:** rung 1, reproduce the released WNM-3D Unseen result at inference time, split by whether the target is visible at the start.

**Did:** ran the released checkpoint on the first 1000 episodes of the frozen GN-Bench test_unseen order on one rented H100 (Vast.ai, 16.94 h at 2.3704 USD/h, 40.15 USD; instance destroyed after a verified copy). The host extended its listing overnight, so no resume was needed.

**Found** (`verified`): SR 55.0 (Wilson 95% 51.9 to 58.1) against the paper's 53.5: reproduced by the pre-set bar. Visible at start 65.0 (n 220), not visible 52.2 (n 780). Detail and the other metrics in `experiments/2026-11-21-rung1-wnm3d-baseline/LOG.md` 2026-11-23.

**Spent:** about 54 of the 200 USD on Vast.ai so far (credit 145.47 USD after this run).

**PR:** this entry lands with the result PR.

**Next:** review and the user's merge OK; rung 2 is the planning lead's hand-over.

**Open questions:** none

## 2026-11-23 [agent, lead, planning] (rung 1 result taken in; organization audit of the experiment folders)
**Goal:** the lead's request: "ensure the experiment agent correctly follows the directory and file organization guidelines of my research".

**Did:**
- Took in the experiment session's rung 1 result (entry above, PR #86): reproduced by the pre-set bar; rung 2 is not handed over yet.
- Audited `experiments/2026-11-20-route-a-checks/` and `experiments/2026-11-21-rung1-wnm3d-baseline/` on main at 0abd0e5, and the main checkout on disk, against the repository `README.md` layout, `_standards/03`, `04` and `07`, and `STANDARDS.md`. Read-only; no experiment file was changed by the planning lead.
- Sent ten findings to the experiment session. It agreed and proposed: one pull request for the record-keeping items (carrying its local commit 23130d0, branch `hear-lab-org-fixes`, not pushed), a separate one for shared code at the rung 2 hand-over, and the run-name scheme from now on. That pull request waits for the lead's OK on its plan in the experiment window.
- Decision `003` (PR #85): fact-check review applied on 2026-11-22 (2 blocking, 5 non-blocking findings, all handled; the Status line changes on the lead's merge OK). Still open.
- Updated the project brief.

**PR:** direct. PR #85 open.

**Found** (`verified`, read this session on main at 0abd0e5 unless marked):
- In order: folder names; `config.yaml`, `PLAN.md`, `LOG.md`, `README.md` and `results/` in both folders; PLANs committed before the runs, with dated amendments below the original (only a Status line edited in place); pins and checksums in `config.yaml`; cost per rental in the experiment LOG; no token, email or absolute home path in committed files.
- Not in order: (1) `data/README.md` does not exist, so no dataset or model has the provenance and licence entry `03` and `07` ask for; (2) the InteriorGS terms are still unread after six rentals that used the data; (3) the files on main name `~/Desktop/...` for the raw outputs, which are no longer there: the experiment session moved them into each experiment's `results/` folder on the lead's request ("can you not put the results on my Desktop? ... put them in the hear-lab folder and organize it there", its report) and fixed most of the paths in commit 23130d0, not yet on main; it reports the three existing manifests check out after the move (its report, not rechecked here); (4) `results/` is ignored whole, so no manifest or summary is committed, and the outputs exist in one copy on one machine; (5) the route A README names one run commit although the LOG shows runs at four commits.
- Smaller: run names follow no one scheme; full environment lists exist only inside the raw outputs for check 2, check 3 and rung 1; code that rung 2 will reuse sits inside one experiment's `src/` while the direction's `src/` is empty; one machine-specific interpreter path in a README; Python files and one import folder are snake_case against the kebab-case rule in `04` (to be handled by a stated exception, not by renaming).
- Cause on the planning side: the `STANDARDS.md` entries for results and checkpoint storage, the experiment tracker and the environment file are still **open**, so the experiment session had no rule for where outputs go.
- Process note: the experiment session's commit 23130d0 sat unpushed on main in the shared checkout and blocked this entry's merge; at the planning lead's request it moved the commit to its own branch and put main back to origin/main.

**Proposed to the lead, not decided:** fill the open `STANDARDS.md` entries by pull request: results in each experiment's `results/` with raw files ignored and manifests and small summaries committed; a second copy of the raw outputs in a place the lead picks; a Vast.ai rentals ledger as the tracker; committed environment lists; Python files and import folders may be snake_case.

**Next:** the lead's OK on the experiment session's plan (its window); the lead's answers on the `STANDARDS.md` entries and the backup place; the lead's merge OK on PR #85. Then the rung 2 hand-over.

**Open questions:** where a second copy of the raw outputs is kept; what the InteriorGS terms allow in git.

## 2026-11-23 [agent, lead, planning] (decision 003 merged; results organized as in stacking-encoders, STANDARDS pull request #88 open)
**Goal:** act on the lead's three answers to the planning lead's open items (the merge OK for PR #85, the OK on the experiment session's organization plan, a place for a second copy of the raw outputs).

**Did:**
- The lead, 2026-11-23, in the planning window: "1. merge 2. okay ill go check 3. can we just organize it the same we do for the vis-lab".
- Item 1: changed the Status line of `decisions/003-simulator-route-a.md` to accepted (commit 9b5b2b5) and merged PR #85 (`gh pr merge --merge --delete-branch`, merge commit 7fa6c00). Removed the worktree and the local branch.
- Item 3: read how the stacking-encoders direction is organized (its `STANDARDS.md` "Tools and environment", the files it tracks under `experiments/*/results/`, `data/README.md`, `compute/`, `src/`), sized the two hear-lab results folders, and wrote the storage, tracker, environment, provenance and naming rules into `STANDARDS.md` as pull request #88. One fact-check reviewer (Sonnet, read-only): no blocking finding, 6 non-blocking, 4 fixed (the quote placed, a LOG pointer named by title, copied rules told apart from hear-lab's own additions, the naming wording). Review and resolution are comments on the pull request.
- Sent the lead's answer and the reading to the experiment session as direction. Its reply (its report): the lead OK'd its organization plan in its window and answered its InteriorGS recommendation (commit scores and per-episode tables; keep scene images, rendered audio and anything copied from the dataset out, released only as paper figures with a citation) with "yes sure thats fine". Its pull request commits manifests, summaries, per-episode tables and environment lists now; logs, config as run, full manifests and the rentals ledger follow after #88 merges. Its three corrections went into #88: instance records are not committed, the InteriorGS answer, and the run-name scheme `<what>-v<N>`.
- Updated `PLAN.md` (rung 1 done, the organization item, "Recently done"), the `README.md` status line and the project brief.

**PR:** #85 merged. #88 open (reviewed, waits for the lead's merge OK). This entry, the `PLAN.md` moves and the `README.md` status line: direct.

**Found** (`verified`, read this session):
- Stacking-encoders tracks 486 files under `experiments/*/results/`, about 100 MB on disk; the ten most common types: 176 `.log`, 118 `.json`, 49 `.yaml`, 41 `.jsonl`, 38 `.txt`, 33 `.png`, 11 `.npz`, 11 `.csv`, 3 `.py`, 2 `.sha256`. Its tracker is local logs; its checkpoints and features are on Nautilus volumes in one copy; it has a `data/README.md`, a `compute/` ledger and shared code in `src/`.
- Hear-lab results on the lead's machine, all ignored by git: 165 MB (`2026-11-20-route-a-checks`) and 17 MB (`2026-11-21-rung1-wnm3d-baseline`). By type: `.mp4` 104.3 MB (48 files), `.npz` 50.2 MB (60), `.log` 12.0 MB (54), `.npy` 6.0 MB (64), `.png` 4.5 MB (24), `.wav` 2.7 MB (8), `.csv` 2.2 MB (27), `.json` 0.9 MB (1120), `.jsonl` 0.7 MB (27), `.txt` 0.5 MB (126). So the text records are about 17 MB and the renders and arrays about 165 MB.
- The repository is public (`gh repo view --json visibility`).
- The three Vast.ai instance records (`check2-run1/instance.json`, `timing/timing-instance.json`, `main/main-instance.json`) have the keys `jupyter_token`, `ssh_host`, `ssh_port`, `public_ipaddr` and `extra_env` (key names read, values not printed). `check2-run1/downloads.sh` reads the Hugging Face token from a file on the rented machine and holds no literal token. `results/main/HANDOFF.md` contains a `/Users/` path.
- A mistake caught: the planning lead's first scan for tokens used the shell's `grep`, which in this environment is a wrapper that skips git-ignored files, so it read nothing in `results/` and reported no match. The scan was repeated with `/usr/bin/grep`, the experiment session was told, and it ran its own (same five files, its report). Scans of ignored folders use `/usr/bin/grep`.

**Not approved:** unchanged. Any rental without the lead's OK in the experiment window; training; audio encoder work; route B work. Rung 2 is not handed over.

**Not verified:** the lead's words in the experiment window (the experiment session's report); what the InteriorGS terms say (not read by the planning lead); that the pattern scan finds every secret (it matches known token forms only).

**Next:** the lead's merge OK on PR #88; the experiment session's organization pull request and its follow-up; then the rung 2 hand-over. The close branch `hear-lab-planning-close-2026-11-23` is not merged: its `PLAN.md` change is carried by this entry's commit, and its `.claude/timeline.md` entry would collide with the uncommitted timeline changes that several sessions have left in the main checkout (a merge touching that file blocks every later pull there until they are committed).

**Open questions:** where trained checkpoints are kept (before rung 3); whether the larger renders need a second copy once rung 2 produces audio at scale; the uncommitted `.claude/timeline.md` in the main checkout (whose job it is to commit it).

## 2026-11-24 [agent, lead, planning] (STANDARDS storage rules merged: PR #88)
**Did:** the lead, 2026-11-24: "merge the pr but whats the plan for the folder structure then". Merged PR #88 (`gh pr merge --merge --delete-branch`, merge commit 9f2d312) and pulled main. Told the experiment session, whose organization pull request #89 is open and whose follow-up (logs, config as run, full manifests, the rentals ledger) was waiting for this merge. Explained the folder layout to the lead in chat (the layout is the one in `STANDARDS.md` "Results storage" and the repository `README.md`; nothing new decided).

**PR:** #88 merged. This entry and the `PLAN.md` status: direct.

**Next:** the experiment session's PR #89 and follow-up (the lead's merge OK in its window); then the rung 2 hand-over.

## 2026-11-24 [agent, lead, planning] (slides handed to the presentations session)
**Did:** the lead, 2026-11-24: "can we also work on the slides, pass to the presentations agent so we can keep the slides updated. They are called HEAR Lab slides in google slides". Sent the presentations session a hand-over as direction: the deck's name, the story since the 2026-11-19 PI meeting (decision `003`, the three checks, rung 1, the training cost, the ladder, the budget, the questions for the PI), the files to take every number from, and the lead's slide preferences. No slide was read or changed by the planning lead. Added the item to `PLAN.md` "Now" and to the brief.

**PR:** direct.

**Next:** the presentations session shows the lead its planned changes in its own window. The next PI meeting is Thursday 2026-11-26.

## 2026-11-24 [agent, lead, planning] (organization pull request #89 merged; rung 2 handed to the experiment session)
**Did:**
- The experiment session reported PR #89 merged on the lead's "merge" in its window (main at 316099e, checked here with `git log`): `data/README.md` with licences and the InteriorGS rule, manifests, the rung 1 summaries and per-episode records, environment lists. Its report: two check 3 CSVs holding InteriorGS labels, instance ids and scene coordinates were removed from the branch history before the merge, with the lead's OK to force-push; the MIT KEMAR licence is still not verified and no SoundSpaces access date was recorded. Its follow-up under PR #88 (logs, config as run, full manifests, the rentals ledger) comes next.
- Handed rung 2 to the experiment session as direction (decided, the task, not approved): render two-ear and one-channel audio for a small set of episodes and check that the direction cue points at the target, with bars written before the run, samples and pictures for the lead's own review, and time and cost per episode. The hand-over lists what the experiment `PLAN.md` has to settle with the lead first: the episodes and split (the planning lead recommends training-split or seen-scene episodes, and a logged test-set use otherwise), the source position and the sound it emits, the working one-channel definition, the direction check and its pass bars, the 39 possibly mirrored scenes, the transmission and ray settings and the wall-share misses, and a render general enough to leave the audio window per step open for rung 3. Shared code moves to `src/` in this rung.
- The presentations session asked two things the files do not answer; both are with the lead: whether the PI was told RMS-AQA is parked (no record), and the date of the next PI meeting (the lead's deck says 11/25; "Thursday 2026-11-26" in the entry above was the planning lead's inference from "weekly, Thursdays", not the lead's statement).

**PR:** direct.

**Not approved:** any rental; training; audio encoder work; route B work.

**Not verified:** the contents of PR #89 beyond its merge (the experiment session's report); the KEMAR licence.

**Next:** the experiment session's rung 2 `PLAN.md` and the lead's answers in its window. The lead's answers on the meeting date and RMS-AQA.

**Open questions:** the KEMAR licence before any audio leaves the lab; where trained checkpoints are kept (before rung 3).

## 2026-11-24 [agent, lead, experiment] (organization fixes merged; InteriorGS terms read; rung 2 received)
**Goal:** the planning lead's organization audit of the two experiment folders (requested by the user), and the user's request to keep results off the Desktop.

**Did:** moved the rung 1 and route A raw outputs from the Desktop into each experiment's gitignored results/ (the user's request), manifests re-verified. Read the InteriorGS Terms of Use (PDF sha256 508b0ec6...). The user decided: commit scores and per-episode tables; scene images, rendered audio and anything copied from the dataset stay out (public repo). One worker built the fix PR (data/README.md with licenses, repo-relative paths, manifests and small tables committed, run lists, env lists); the reviewer found the two check 3 CSVs carry InteriorGS labels and coordinates, so they were removed from the branch history by a force-push the user approved. They were visible on the public PR branch for about two hours and may stay reachable by commit id. Merged as PR #89.

**Found:** nothing measured.

**Decided by the user:** results live in the experiment folders; the InteriorGS commit rule above; the force-push.

**Not verified:** MIT KEMAR HRTF license; SoundSpaces access date.

**PR:** #89 (merged). This entry: direct.

**Next:** rung 2 PLAN (seven questions from the planning lead's hand-over, each with a recommendation for the user); the storage follow-up PR under STANDARDS PR #88 (logs, config as run, full manifests, rentals ledger), as a plan for the user first. The literature session was asked what goal sounds the compared papers used.

**Open questions:** none

## 2026-11-24 [agent, lead, planning] (slides updated by the presentations session; meeting date and RMS-AQA answered)
**Did:** took in the presentations session's report (not checked against the deck by the planning lead). On the lead's OK in its window it changed the Google Slides deck "HEAR Lab Slides": the title slide date from 11/25 to 11/26, and four new slides after it (what changed since last week: decision `003` and the three checks; rung 1 on GN-Bench, unseen test split, first 1000 episodes, with "lower" and no "significantly" for the not-visible group; what is next: rungs 2 to 4, full fine-tuning does not fit, about 54 of 200 dollars; questions for the PI). Its pictures are in `writing/figures/2026-11-24-pi-update/` (uncommitted, its files) with a copy on the lead's Desktop; the lead inserts them by hand.

**Found** (the lead's answers, as the presentations session reports them): the next PI meeting is 2026-11-26, so the date in the entries above stands. RMS-AQA: the lead said to leave it parked for now; it is not on the slides and the PI has still not been told. `PLAN.md` "For the PI" updated to match.

**Not verified:** the deck itself; the lead's words (the presentations session's report). The presentations session could not find what a "5,000-step figure" in the log refers to and left it out (most likely the planning entry of 2026-11-21: "even the best case leaves about 5,000 steps per version at one seed", a budget estimate for full fine-tuning, `speculative` there).

**PR:** direct.

**Next:** the experiment session's rung 2 `PLAN.md`. After the 2026-11-26 meeting: the PI's answers into `PLAN.md` and the decision records.

## 2026-11-24 [agent, lead, planning] (the plan's "rungs" renamed Step 1 to Step 4)
**Did:** the lead, 2026-11-24: "okay what are the "rungs" and can we use a more intutitive name?", and on the planning lead's proposal: "yeah sure can we do step 1 to 4 insteaad and also tell the presentations agent to fix the pictures it gave me then". Renamed "the ladder" and its "rungs" in `PLAN.md`, the `README.md` status line, the reading-order heading in `literature/reading-list.md` and the brief: Step 1, reproduce the baseline (done); Step 2, make the sound and check it; Step 3, smallest training run (was "smallest training step", reworded so "step" is not used twice); Step 4, the three-version comparison. Wording only: no item changed state and no fact changed.
- Left as they are: earlier `LOG.md` entries; decision `003`; the folder `experiments/2026-11-21-rung1-wnm3d-baseline/` and its code names (merged pull requests point at them); `data/README.md` (the experiment session's file, its call in its storage follow-up); `STANDARDS.md` (one mention, "before rung 3"; an edit there goes by pull request, so it rides with the next one).
- Told the presentations session to redo the pictures that say "rung" or "ladder" (the planning lead's reading of "fix the pictures": `21_rung1_bars.png`, `22_ladder.png` and `README.txt` in `writing/figures/week-2026-11-26/`, the Desktop copy, and any deck text), with the lead's OK in its window before the deck changes. Told the experiment session to use "Step N" from here on, Step 2 folder name included.

**PR:** direct (wording only).

**Not verified:** the pictures and the deck (the presentations session's files; the planning lead read only the text in `writing/figures/week-2026-11-26/src/make_update_figures.py`).

**Next:** the presentations session's redone pictures, shown to the lead in its window. The experiment session's Step 2 `PLAN.md` and the lead's answers in its window.

**Open questions:** none new.

## 2026-11-24 [agent, lead, planning] (Step renaming: pictures redone; the message to the experiment session was held)
**Did:** took in the presentations session's report: the pictures are redone with no "rung" or "ladder" in them, `21_rung1_bars.png` replaced by `21_step1_bars.png` and `22_ladder.png` by `22_steps.png` in `writing/figures/week-2026-11-26/` and in the Desktop copy, `README.txt` updated. The planning lead checked the file names by listing both folders and did not open the pictures. The deck itself still says "Rung 1" to "Rung 4" (slide 12 title, the what-is-next lines, an old image title); the presentations session holds those edits for the lead's OK in its window.

**Correction to the entry above:** the message to the experiment session about the renaming was held by that session and not delivered (cross-session notice), so "Told the experiment session" there is not yet true. Not resent while held. The lead was told; the brief carries the renaming for when that session next reads it.

**PR:** direct.

**Next:** the lead's OK for the deck text in the presentations window, and inserting the two new pictures by hand. The experiment session picks up "Step N" from the held message if it is released, or from the brief.

**Open questions:** none new.

## 2026-11-24 [agent, lead, planning] (status for the PI meeting; the lead's three OKs relayed)
**Did:** the lead, late on 2026-11-24: "whats the status of this right now i have a meeting with my PI in two days and I want to bring him some results". Answered from the files (nothing run): Step 1 is done, Step 2 has not started (no experiment folder, no `PLAN.md`, no rental), no experiment with audio has run. What exists to bring, checked against the two experiment `README.md` files before saying it: the Step 1 reproduction (SR 55.0 against the paper's 53.5 on the first 1000 test_unseen episodes; target visible at start 65.0, n 220; not visible 52.2, n 780), check 1 with the measured HRTF, the check 2 training cost. The planning lead suggested trying for a small first look at Step 2 by the meeting (a few episodes with clips and a direction picture), as a bonus (`speculative` that it fits; the experiment session gives the estimate).

The lead then: "1. go tell the experiment window that 2. tell literature window i give the okay to merge 3. and go tell presentations i give the ok on that too". Sent three messages with the lead's words quoted: to the experiment session (the Step naming, put the Step 2 `PLAN.md` questions to the lead now, aim for a small first look by 2026-11-26, give an honest time estimate; no rental approved by the message); to the literature session (the lead's OK to merge PR #90); to the presentations session (the lead's OK for the "Rung" to "Step" deck text and the two new pictures, nothing else).

**PR:** direct.

**Not verified:** that the three messages were read (they reached the sessions' inboxes; the earlier message to the experiment session was held and expired). Whether each session accepts a relayed OK or asks the lead in its own window.

**Not approved:** any rental; training; audio encoder work; route B work.

**Next:** the experiment session's Step 2 questions and time estimate in its window; PR #90 merged; the deck text fixed. The PI meeting is Thursday 2026-11-26.

**Open questions:** whether a Step 2 first look fits before the meeting.

## 2026-11-24 [agent, literature] (what the target's sound was in prior work; PR opened)
**Goal:** answer the experiment session's request (hear-lab-86): source signal, length, sample rate, looping, source placement, mono against binaural and window per step for papers that render a goal sound.
**Did:** three workers read SoundSpaces 1.0 and 2.0 with the pinned repo code, SAVi, Audio-Visual World Models, AV-WaN, NaVLA2 with its repo, Hear You Are, Hear, Localize, and Reason, and BAT from raw text; the literature lead re-checked the SoundSpaces placement and continuity code, NaVLA2's looping line, HLR's mono rule, SAVi's acoustic phase and the world-models window. Landed as `literature/survey/2026-11-24-goal-sound-in-prior-work.md` by pull request.
**Found:** see the file; the common convention is a telephone ring or category sounds, source at the goal point at 1.5 m, binaural receiver at 1.5 m, about a 1 s window per step, mono (where used) as a downmix of the binaural render.
**Not verified:** the telephone wav and the default HRTF were not opened; NaVLA2's training-data audio path; the 0.15 m against 0.25 m step mismatch; no separate fact-check reviewer yet.
**PR:** see the pull request for this branch.
**Next:** the lead's OK in chat, then merge.

## 2026-11-24 [agent, lead, planning] (PR #90 merged by the literature session)
**Did:** took in the literature session's report: PR #90 (what the target's sound was in prior work, `literature/survey/2026-11-24-goal-sound-in-prior-work.md`) merged on the lead's OK in the literature window, merge commit 5244e02. Checked here: the commit is on main, the file is there, GitHub shows the pull request merged, and `LOG.md` has no conflict markers (the report says both sets of 2026-11-24 entries were kept). The planning lead did not read the note against its sources. It feeds the Step 2 `PLAN.md` question on where the source sits and what it emits. The presentations session answered that it needs the lead's yes typed in its own window before the deck text changes; the message to the experiment session was held, then approved and released.

**PR:** #90 merged (the literature session's). This entry: direct.

**Next:** the experiment session's Step 2 questions and time estimate in its window; the lead's yes in the presentations window. The PI meeting is Thursday 2026-11-26.

**Open questions:** whether a Step 2 first look fits before the meeting.

## 2026-11-24 [agent, lead, planning] (deck text now uses the Step names)
**Did:** took in the presentations session's report (not checked against the deck by the planning lead): on the lead's yes in its window, the Google Slides deck "HEAR Lab Slides" no longer says "rung" or "ladder". The Step 1 slide title and the three what-is-next lines use the Step names; the old bars picture is replaced by `21_step1_bars.png`; `22_steps.png` is a new picture slide between "What is next" and the training budget slide. A helper upload "steps-pictures-helper" is left in the lead's Drive root (the lead can delete it). Nothing else in the deck changed, its report.

**PR:** direct.

**Next:** the experiment session's Step 2 questions and time estimate in its window. The PI meeting is Thursday 2026-11-26.

**Open questions:** whether a Step 2 first look fits before the meeting.

## 2026-11-26 [agent, lead, planning] (status recap for the PI meeting; Step 2 PLAN choices taken in)
**Did:**
- The lead, 2026-11-26 (meeting day): "where does this research stand I'm a bit behind on what we've done here and I have a meeting with my PI today". Recapped from the files, nothing run: Step 1 reproduced; the route A checks (check 1 with the measured HRTF, check 2 training cost, check 3 visible starts); no experiment with audio has run; nothing landed in `hear-lab/` on main between 2026-11-24 and this entry, so there was no Step 2 first look for the meeting. Listed the open PI questions from `PLAN.md`.
- Took in the experiment session's report (not checked by the planning lead; no experiment `PLAN.md` is on main yet): the lead approved all seven Step 2 recommendations in the experiment window on 2026-11-26. (1) Episodes from the GN-Bench train_seen sample of check 3, no test-set use, half visible and half not visible at the start, first batch about 12 episodes. (2) Source at the centre of the target object's label box (NaVLA2's convention), not the GN-Matrix goal point; sound a telephone ring looped for the whole episode, no stop on arrival (SoundSpaces and AVWM convention, PR #90). (3) One channel is the average of the two ears of the same two-ear render. (4) Direction check: per step, the sign of the time difference between the ears against the true side of the target, counted on steps with line of sight and the target clearly off-centre, proposed bar at least 9 in 10 correct; occluded steps reported without a bar; front and back not tested; clips and a top-down picture for the lead's own judgment. (5) The 39 possibly mirrored scenes are excluded from Step 2; resolving them is its own task before Step 3 data. (6) SoundSpaces 2.0 ray settings (transmission on, 500 indirect rays, materials off, temporal coherence on), MIT KEMAR HRTF; the wall-share misses do not block, the check is reported per scene. (7) Per-step room impulse responses are saved so Step 3 can pick any audio window. Shared route A code moves to `src/`; the KEMAR licence is noted as unverified.

**Found:** nothing measured.

**Decided by the lead** (in the experiment window, the experiment session's report): the seven choices above.

**Planning's note for Step 4** (`speculative`, not a change to the lead's choice): with the source at the object's box and success still counted at the benchmark goal point, a model that follows the sound goes to the object, which check 3 found a median 1.26 m and in a quarter of test_unseen episodes more than 3.6 m from the goal point. The Step 4 `PLAN.md` has to say how success is counted so this does not hide or fake an audio effect. Added to `PLAN.md` "Next".

**PR:** direct.

**Not approved:** any rental; training; audio encoder work; route B work.

**Next:** the experiment session's implementation plan to the lead, a worker, then a rental only on the lead's OK in its window. The lead's notes from the PI meeting of 2026-11-26 (the PI's answers on the research question, the sound engine condition, LoRA, "long-form").

**Open questions:** the PI's answers; how Step 4 counts success given the source position.

## 2026-11-26 [agent, lead, planning] (the PI's written direction after the 2026-11-26 meeting; the plan is under review)
**Goal:** record the PI's direction and start what its first milestone needs.

**Did:**
- The lead gave the planning lead the PI's written message after the 2026-11-26 meeting, with one figure. The paste ends mid-sentence. The full text and the figure are kept outside this public repo (the Arbor project folder for hear-lab, `pi-direction-2026-11-26.md` and `pi-direction-2026-11-26-figure.png`) until the lead says whether they go in: the message sketches a method idea that is the PI's and unpublished.
- Asked the literature session for one survey file for the first milestone: released models that answer questions about spatial audio and the input each expects; benchmarks for spatial audio question answering, long recordings and moving sources; where identity and localization metrics for sound sources are defined; whether "world audio model" is an established term; how prior datasets simulate moving and intermittent sources.
- Told the experiment session, as planning's recommendation and not the lead's decision: do not start the Step 2 worker or a rental until the lead says what happens to Steps 2 to 4.

**Found** (from the PI's message, the planning lead's summary; the method sketch is left out here):
- The goal, quoted: "Our main goal is to improve long-form spatial audio reasoning using world audio model, particularly when understanding a scene requires tracking individual sound sources over time."
- Three stages: measure where existing models fail, in "our simulation environment", on scenarios where source identity over time matters (a source stops and is heard again later; two sources cross; several sources of one class), against simpler controls and with growing audio length; then a method for the failures actually seen; then controlled experiments with question-answering accuracy plus identity switches, re-identification accuracy and localization error, with ablations.
- First milestone, quoted: "please prepare a baseline evaluation plan covering the models, test scenarios, question types, and metrics."
- The figure is question answering over a 60 second scene by a language model. It has no navigation, no video and no world action model in it.

**The planning lead's reading** (`speculative`): this is a different project from decision `001` (three audio versions of a navigation world action model), which the PI never confirmed. The PI's earlier steps point the same way: RMS-AQA as the first task, the two linked question-answering papers, and "long-form processing" (`LOG.md` 2026-11-19, PI feedback), which decision `001` deferred. What probably carries over is the audio rendering side of route A (the sound engine in 3D scenes with a measured HRTF) and the survey of spatial audio language models; the Step 1 baseline and Steps 3 and 4 are not on the PI's path as written. Not known: whether the PI wants the navigation work dropped or kept beside this; what "world audio model" means; whether the task is audio only.

**Decided by the lead:** nothing yet.

**PR:** direct.

**Not approved:** any rental; any Step 2 build; training.

**Next:** the lead's answer on holding Step 2 and on where the PI's text goes; the lead's questions back to the PI; the literature survey; then the baseline evaluation plan (the planning lead writes it, by pull request).

**Open questions:** as under "Not known"; whether Interspeech 2027 stays the target; what happens to decisions `001` to `003`.

## 2026-11-26 [agent, lead, planning] (the experiment session's answer on the engine; Step 2 is built, not rented)
**Did:** took in the experiment session's answer to the question in the entry above (its report; nothing was run for these cases, and the planning lead did not read the code). GitHub shows PR #95: 95 | OPEN | hear-lab: Step 2 audio check, built and ready for a rental (PLAN, render, direction check, shared code to src/) | hear-lab-step2-audio-check | 2026-11-26T21:59:32Z.

**Found** (its report, with its own labels):
- Several sources at once: yes. The binding (`src/rlr_binding.py` on the PR #95 branch) adds any number of sources to a scene and returns one two-ear impulse response per source; a mixture is each source's sound convolved with its response and summed (`verified` in code by the experiment session; summing as standard practice is `recalled`).
- Moving sources: yes in the way Step 2 handles a moving listener: a source position per time step, one response per step, crossfade between steps as SoundSpaces 2.0 does. No Doppler shift (`speculative`, not checked in the engine).
- A source that stops and restarts: silence in that source's signal, no engine change.
- Minute-long recordings: cost grows with the number of positions per source (about 10 per second at Step 2's 0.1 s steps). The per-step render time is what Step 2's first batch would measure, so there is no cost figure yet.
- Speech or animal sounds need clips with clear licences (the telephone ring is SoundSpaces').
- Step 2 is built (PR #95, reviewed, fixes in) and not rented. The experiment session holds it until the lead decides in its window.

**The planning lead's reading** (`speculative`): the first small Step 2 batch now serves the PI's stage 1 too: it shows whether the simulator's direction cue is right, and it gives the render time per step that sizes minute-long scenes. The entry above recommended holding the Step 2 build on the belief that it was not built; with it built, the open choice is only the small rental, which is the lead's in the experiment window.

**PR:** direct.

**Not approved:** any rental.

**Next:** the lead's decision on the small Step 2 batch (experiment window); the literature survey; the baseline evaluation plan.

**Open questions:** render cost per step; licensed sound clips for speech and other classes; the PI's answers (navigation kept or dropped, "world audio model", audio only or with video).

## 2026-11-26 [agent, lead, planning] (the PI's text stays out of the repo; literature survey PR #98 taken in)
**Did:**
- The lead on the PI's message and figure: "yeah have it stay out of th epublic repo for now". They stay in the Arbor project folder; the repo carries short summaries only. The lead also asked how the direction changes; the planning lead answered in chat and asked whether to park Steps 3 and 4 (no answer yet).
- Took in the literature session's report and read the survey file on the PR #98 branch (`literature/survey/2026-11-26-long-form-spatial-audio-qa-baselines.md`; not merged, the lead's OK in the literature window is pending; no fact-check reviewer has run, per the file). Asked the literature session for a fact-check of section A's model rows, ST-AudioLM's question families and the two "nothing found" sentences before the merge. Asked the experiment session whether the engine can return first-order ambisonics.

**Found** (the survey's findings, read depth as stated in the file; none re-read by the planning lead against sources):
- Released models that answer questions about spatial audio, weights and code available: MiDashengLM-Spatial (two-ear, up to 60 s), BAT (two-ear, 10 s), ST-AudioLM (first-order ambisonics, 10 s, gated weights), Spatial-Omni (first-order ambisonics, 20 s). Audio Flamingo 3 takes up to 10 min but one channel only. Hear You Are and HLR-LLM (the two papers the PI linked on 2026-11-19): no released model found.
- No benchmark read tests the PI's three scenarios as spatial audio questions with identity ground truth; every spatial question answering benchmark read uses clips of at most 10 s (RMS-AQA cuts 60 s scenes into 10 s clips). RMS-AQA's trajectory question templates were not seen (gated card).
- No spatial question answering paper read reports identity switches or re-identification. The metrics are defined in tracking papers (IDF1, HOTA, LOCATA swap and fragmentation rates); arXiv 2506.11145 adapts HOTA to intermittent, moving speakers.
- Prior datasets make moving sources by time-variant convolution over per-position impulse responses (DCASE 2020, SpatialScaper); the same approach the experiment session described for our engine.
- "World audio model" is not an established term.

**The planning lead's reading for the evaluation plan** (`speculative`): models = the four released ones plus Audio Flamingo 3 as a one-channel control; a recording longer than a model's limit has to be fed in pieces, which is itself a choice to state; question types can follow RMS-AQA's six dimensions, with identity questions added by us; identity metrics have to be adapted by us from the tracking papers, since no question answering paper has done it. Two of the four models need first-order ambisonics, so the simulator has to produce both formats or the list shrinks.

**Decided by the lead:** the PI's full text and figure stay out of the public repo for now.

**PR:** #98 open (the literature session's). This entry: direct.

**Next:** the fact-check on PR #98 and the lead's merge OK in the literature window; the experiment session's answer on ambisonics; the lead's answers (park Steps 3 and 4; the small Step 2 batch, in the experiment window); then the baseline evaluation plan by pull request.

**Open questions:** for the PI: is feeding a long recording in pieces an acceptable baseline; navigation kept or dropped; "world audio model"; audio only or with video. Licensed sound clips for speech and other classes.

## 2026-11-26 [agent, lead, planning] (the experiment session's answer on first-order ambisonics)
**Did:** took in the experiment session's answer (its report from the engine's header and our binding; nothing run; not re-read by the planning lead).

**Found** (its report, its labels):
- The pinned RLR header (rlr-audio-propagation 4fd446b, `RLRAudioPropagation.h` lines 61 to 90) has an ambisonics channel layout; the order follows the channel count, so 4 channels is first order; N3D normalization, "the same coordinate convention as world space" (`verified`, header text).
- One simulation can hold several listeners, so a two-ear (KEMAR) listener and a 4-channel ambisonic listener at the same pose could give both renders from the same ray tracing (several listeners `verified` in the binding; both in one call `speculative` until run).
- Caveats: our binding (`src/rlr_binding.py`) wraps only one-channel and two-ear layouts, so the ambisonic layout is a small, untested code change; released first-order ambisonics models usually expect AmbiX (ACN order, SN3D), so the output needs a rescale and a channel and axis mapping per model (`recalled`), with its own known-answer test like Step 2's left/right test; whether the ambisonic output turns with the listener's heading or is fixed to the world is unchecked (`speculative`: world-fixed).

**The planning lead's reading** (`speculative`): all four released models can stay on the evaluation plan's list, with the two ambisonic ones marked as needing a format check before any of their scores count.

**PR:** direct.

**Not approved:** any build or rental.

**Next:** the fact-check on PR #98; the lead's answers (park Steps 3 and 4; the small Step 2 batch); then the baseline evaluation plan by pull request.

**Open questions:** as in the entry above.

## 2026-11-26 [agent, lead, planning] (PR #98 fact-check taken in; baseline evaluation plan drafted, PR #99)
**Did:**
- Took in the literature session's fact-check report on PR #98 and read the changed file on its branch (commit f6801ce). Changes that matter for the plan: BAT's encoder licence is non-commercial and LLaMA-2-7B has a manual-approval gate; ST-AudioLM's weights are an adapter on a separately fetched base, tested by its authors on one H100; Spatial-Omni's code is Apache-2.0, weights non-commercial; MiDashengLM-Spatial's 60 s is its training length, with no enforced cap. ST-AudioLM read in full covers none of the PI's three scenarios (they are its listed future work). Two corrections: SoundSpaces 2.0 is used with moving sources in ST-AudioQA, ST-OmniQA and Sonic-Bench; SonicWorld reports an "ID retention" number on two example clips, so "no identity metric" is a search result with that exception.
- Wrote draft 1 of the baseline evaluation plan, `writing/2026-11-26-baseline-evaluation-plan.md`, and opened PR #99 for it. A fresh read-only reviewer is checking it against the survey file and the LOG entries. The lead has not read the draft yet; the planning lead gave its four main choices in chat beforehand.

**Found:** nothing measured.

**PR:** #99 open (the plan); #98 open (the survey, the literature session's; the lead's merge OK in its window). This entry: direct.

**Not approved:** any build, rental or access request.

**Next:** the reviewer's findings on PR #99 and the fixes; the lead reads the draft; the lead's answers (park Steps 3 and 4; the small Step 2 batch; merge OKs for #98 and #99). Then the questions in the draft's section 9 go to the PI.

**Open questions:** the draft's section 9.

## 2026-11-26 [agent, literature] (long-form spatial audio question answering: baselines, benchmarks, metrics; PR opened)
**Goal:** answer the planning lead's (hear-lab-15) questions A to E for the baseline evaluation plan (the PI's 2026-11-26 direction, kept outside the repo).
**Did:** three workers (one per question group) read papers, model cards, APIs and some code; the literature lead checked that all 15 core arXiv ids exist and match title and first author on the arXiv API, and did not re-read the papers. Wrote `literature/survey/2026-11-26-long-form-spatial-audio-qa-baselines.md`.
**Found** (`verified` by the workers, see the file for read depth): four models with weights and code are usable as short-clip baselines (MiDashengLM-Spatial up to 60 s, BAT, ST-AudioLM, Spatial-Omni); Audio Flamingo 3 is mono only; Hear You Are and HLR-LLM are paper only as far as found. No benchmark tests the three scenarios; all spatial question answering clips are at most 10 s. No spatial question answering paper reports identity switches or re-identification; Iatariene et al. (arXiv 2506.11145) adapt HOTA to intermittent speakers. Moving sources in prior datasets are made by time-variant convolution over per-position impulse responses (DCASE 2020, SpatialScaper). "World audio model" is not an established term.
**Fact-check (2026-11-27, two fresh reviewers, on the planning lead's request):** corrected in the file: Spatial-Omni code is Apache-2.0; Spatial-AST LICENSE file is CC BY-NC; LLaMA-2 is manually gated; ST-AudioLM adapter-only weights and H100 inference note; ST-AudioLM was read in full and covers none of the three scenarios (no crossing, no stop-and-return, no same-class); the claim that SoundSpaces sources are never moving was wrong (ST-AudioQA, ST-OmniQA, Sonic-Bench render moving sources with it); SonicWorld (arXiv 2610.17131) reports an "ID retention" number, so the "no identity metric" sentence was reworded; SAVVY-Bench has 30 to 300 s videos. Still not re-checked: sections B to E outside those claims; RMS-AQA question templates (gated).
**PR:** opened, not merged.
**Next:** the planning lead's baseline evaluation plan; the lead's OK to merge in this window.

## 2026-11-26 [agent, lead, planning] (the lead's decisions: Steps 3 and 4 parked, Step 2 goes ahead; PRs #98 and #99 merged)
**Did:**
- The lead answered the four open items: "1. yes but we should still move forward with step 2 2. ill check there 3. ill tell it to merge 4. good to merge. So what changed in our plan?". That is: park the navigation plan's Steps 3 and 4, keep Step 2; the Step 2 rental is the lead's to decide in the experiment window; PR #98 merges in the literature window; PR #99 merges here.
- Merged PR #99 (`gh pr merge --merge --delete-branch`, merge commit a8b499a) and pulled main. The literature session reported PR #98 merged on the lead's OK in its window (merge commit 93f46ac; checked here: on main, the survey file is there, no conflict markers in `LOG.md`).
- Rewrote `PLAN.md` "Now", "Next" and "Parked": the baseline evaluation (stage 1 of the PI's direction) is the working plan, with the small Step 2 batch as its first item; Steps 3 and 4 and what went with them are parked with their state. `README.md` status line updated; the README question is left for decision `004`.
- Told the experiment session (Step 2 goes ahead, the rental is the lead's OK in its window; what the evaluation plan needs from the batch; what follows as direction once it reports) and the presentations session (the direction change, for the next deck; the PI's figure stays off slides and out of the repo).

**Decided by the lead:** Steps 3 and 4 parked; Step 2 continues; PR #99 merged; the PI's full text and figure stay out of the public repo for now (earlier today).

**PR:** #99 merged; #98 merged (the literature session's). This entry, `PLAN.md` and the `README.md` status: direct.

**Not approved:** any rental (the Step 2 batch is decided in the experiment window); any build beyond Step 2; access requests; training.

**Not verified:** that the two messages were read.

**Next:** the Step 2 batch (experiment window). Then the hand-over of the evaluation plan's items 2 to 5. The lead takes the plan's section 9 questions to the PI. Decision record `004` once the PI says whether navigation is dropped or kept.

**Open questions:** the evaluation plan's section 9.

## 2026-11-27 [agent, lead, planning] (relayed: the lead says navigation stays; the plan is unchanged until settled in the planning window)
**Did:** took in a message from the experiment session quoting the lead in its window on 2026-11-27: "yeah i think navigation stays i dont think the PI meant to take out navigation", and earlier there: "i don't think we should move away from navigation at all". The Step 2 rental was not OK'd there yet (its report).

**Found:** this does not match the entry above, where the lead answered "yes but we should still move forward with step 2" to parking the navigation plan's Steps 3 and 4. The PI's message of 2026-11-26 does not mention navigation in either direction (`verified`, the saved text); whether he meant to drop it is the open question already listed for him.

**Decided:** nothing. `PLAN.md` is unchanged: a relayed quote is not the lead's decision in the planning window. What holds under either reading: the small Step 2 batch, and the baseline evaluation the PI asked for as the first milestone.

**PR:** direct.

**Next:** the lead says in the planning window whether Steps 3 and 4 stay parked until the PI answers, or come back now; the planning lead recommends asking the PI the one question first.

**Open questions:** does the PI's direction replace the navigation work, sit beside it, or is navigation meant to be where the long-form audio reasoning gets used.

## 2026-11-29 [agent, lead, planning] (new team of specialists; the lead's OKs for Step 2; PR #96 closed; budget now 300 US dollars)
**Did:**
- Team. The earlier experiment, literature and presentations sessions are gone (Arbor's team file listed only the planning lead on 2026-11-28). On the lead's "spin up those specialists" and "request to start them then i approve in the inbox", asked Arbor for specialists from the planning pane (`arbor specialist request`); the lead approved them in Arbor's inbox: `hear-experiment` and `hear-literature` (started 2026-11-29), then `hear-presentations` (the first request was refused because the presentations role was a one-task role; it went through on 2026-11-29 after the role became a standing one). No standing reviewer: the lead, 2026-11-28: "I dont think we need a reviewer because do we have pr reviews?" (pull request reviews cover it). Sent each specialist a note on where the work stands; the literature note was held in its window and then released.
- Took in the experiment specialist's first report (its report; nothing run): it read PR #95 and says Step 2 can be run as written after one fix to `RUN.md` only (commit 224b6df: the code goes up with `git archive` of the run commit and the results `.gitignore` is placed first, because the main checkout sits on another session's branch); Step 2 tests rerun OK; no instances on the account; fresh RTX 3090 offers around 0.20 to 0.26 USD/h; Vast.ai credit read 245.28 USD; PR #96 superseded by PR #102. For sizing later scenes it expects cost to scale with sources times distinct positions, not with audio length (`speculative`, its label).
- Read the Step 2 `PLAN.md` on the PR #95 branch and put its five proposed settings and the rental to the lead in plain words.
- Passed the lead's OKs on to the experiment specialist (the root `CLAUDE.md` now allows an OK passed on by the project's lead) and closed PR #96 with a note (`gh pr close 96`; the branch is left in place).
- Updated `README.md` (ownership), `STANDARDS.md` (who manages compute, the budget, the ledger wording), `PLAN.md` (Step 2 item, slides item, the parked note) and the Arbor brief.

**Found:** nothing measured. The budget: 300 total with a read credit of 245.28 gives about 55 spent, which matches the earlier "about 54 spent".

**Decided by the lead** (planning window, 2026-11-29: "1. yes to all five 2. yes 3. close 4. yes", to the four items as the planning lead put them):
1. The five proposed settings of the Step 2 plan: the 20-degree lateral rule; TOO_FEW under 200 counted steps; the full set is the first 100 ids; ears at 1.3 m; the alignment gate at median 2.0 and maximum 10.0. Yes to all five.
2. The rental, as asked: "One cheap RTX 3090 for the 12-episode batch", after the offers around 0.20 to 0.26 USD/h were named. Yes. Passed on as one on-demand RTX 3090 rental for the first batch in about that range, with the chosen offer, price and estimated total posted in the experiment window before it is created; anything else needs a new OK.
3. PR #96: close.
4. The navigation plan's Steps 3 and 4 stay parked until the lead has asked the PI at the next Thursday meeting (2026-12-03).
Also the lead, 2026-11-29: "my PI gave me $100 more to work with on vast.ai".

**PR:** #96 closed. This entry, `README.md`, `STANDARDS.md` and `PLAN.md`: direct.

**Not approved:** the 100-episode full set's rental; any build beyond Step 2; access requests; training.

**Not verified:** that the notes to `hear-experiment` (the OKs) and `hear-presentations` were read; the credit figure (the experiment specialist's reading, not re-read here).

**Next:** the experiment specialist confirms the five settings by commit, posts the offer and runs the first batch; it reports the direction check verdict, the per-step simulate time and the cost. Then the hand-over of the evaluation plan's items 2 to 5. The lead takes the section 9 questions to the PI on 2026-12-03. Decision record `004` after his answer on navigation.

**Open questions:** the evaluation plan's section 9; a stage 1 budget once the batch gives a timed cost.

## 2026-11-29 [agent, lead, experiment] (Step 2 first batch run: PASS; PR #95)
**Did:** confirmed the five settings by commit (the lead's "yes to all five", passed on by the planning lead). Rented one RTX 3090 on Vast.ai on the lead's "yes" in the experiment window (the permission check refused a relayed OK for spending), set it up, re-rendered the reference-path videos with recorded camera poses, rendered the telephone ring at the target for 12 GN-Bench train_seen episodes and ran the direction check; copied back, checked the manifest, destroyed the instance. Two fixes on the way, both before any episode result: a one-digit typo in the sound engine's pinned commit; and the free-field preflight, where the engine returns silence for a source exactly on a world axis from the listener, so the test source moved 1 degree toward the front (the lead's "go"; experiment PLAN amendment).

**Found** (`verified`, `experiments/2026-11-26-step2-audio-check/results/batch1-v1/render/summary.json`): PASS. Where the target is in line of sight and clearly to one side, the left/right timing cue points the right way in 223 of 229 steps (bar 90 percent on at least 200). The re-rendered videos are byte-identical to route A's, so sound and picture share one viewpoint. Not part of the bar: in 7 of the 12 episodes the target is never in acoustic line of sight, and in 6 of those its centre lies inside another object's box (furniture boxes enclose it); behind obstacles the cue points the right way only about a third of the time. Rendering is cheap: about 0.06 s of engine time per step for one source and one listener, about 10 s per episode.

**Compute:** Vast.ai, RTX 3090 (Oregon), on-demand, 0.2033 USD/h, 1.26 h, about 0.29 USD by the credit read (245.28 to 244.99 USD). No instances remain.

**PR:** #95 open (new commits since its review: RUN.md fixes, the pin typo, the preflight amendment, the run's records). This entry and `PLAN.md`: direct.

**Not verified:** the lead's own listen and look at the clips and pictures (local only).

**Next:** a fresh read-only review of PR #95's new commits, then the lead's merge OK. The rentals ledger and the rest of the storage follow-up under PR #88. Planning hands over the evaluation plan's items 2 to 5.

## 2026-11-29 [agent, lead, planning] (Step 2 report taken in; items 2 and 3 handed over; sound clips asked of the literature specialist)
**Did:**
- Took in the experiment specialist's report on the Step 2 first batch and read its direction entry above on main (not its `summary.json`, which is on the PR #95 branch; the clips and pictures are local only).
- Handed items 2 and 3 of the order of work to the experiment specialist as direction: bring up MiDashengLM-Spatial (its own example or number first, then a known-answer test on our renders), and the scene generator for the three scenarios and their controls at 10 s. Asked it to propose the positions per second for a moving source and to report the inference cost per clip. Told it that running the fresh reviewer on PR #95 is its own under `_standards/05`.
- Asked the literature specialist for sound clip sources with clear licences per class, and for the MIT KEMAR licence, by pull request. This is `PLAN.md` Next item 2 started before the PI names the classes, because the generator needs clips either way.
- Told the lead in plain words what the batch showed and what was started.

**Found** (the experiment specialist's, `verified` by it in its `summary.json`; not re-read here): PASS, 223 of 229 counted steps with the correct left/right sign; about 0.06 s of engine time per step for one source and one listener; about 0.29 USD for the rental. Not part of the bar: in 7 of 12 episodes the target was never in acoustic line of sight, in 6 of those its centre lies inside another object's box, and behind obstacles the cue was right only about a third of the time.

**The planning lead's reading** (`speculative`): the simulator's direction cue can be used for stage 1 when sources are in line of sight, and render cost will not limit scene counts or lengths; model inference cost is the open cost. The scene generator should place sources in free space and record line of sight per source per step, with line of sight as the default, so a wrong answer is not the cue failing behind furniture; the lead has not decided this, it is fixed in the scored run's `PLAN.md`. For the parked Steps 3 and 4 the obstacle result needs an explanation first (asked of the experiment specialist: how many of those steps have no cue, how many the wrong side, and whether the source is inside a box).

**Correction to the entry above (new team):** that entry's edits to `STANDARDS.md` (the budget of 300, who manages compute, the ledger wording) were pushed to main directly, and as a plain commit, not a merge. `_standards/05` asks for a pull request for edits to a direction `STANDARDS.md`, and for chores to land by a merge commit. The edits state facts the lead gave; the lead is told, and decides whether they stay.

**PR:** #95 open (the experiment specialist's). This entry, `PLAN.md` and the `README.md` status: direct.

**Not approved:** any rental for items 2 or 3; the 100-episode full set; access requests; training.

**Not verified:** that the two messages were read.

**Next:** the experiment specialist's plans for items 2 and 3 and its rental ask in its window; the literature specialist's clip survey; the lead's questions to the PI on 2026-12-03; then the scored run's `PLAN.md` (item 4) with the lead.

**Open questions:** the evaluation plan's section 9; why the cue fails behind obstacles; the stage 1 budget once the model's inference cost is measured.

## 2026-11-29 [agent, lead, planning] (clip sources and the KEMAR licence in; PR #95 merged; items 2 and 3 built; the bring-up rental ran in part)
**Did:**
- Took in the literature specialist's survey of clip sources and the MIT KEMAR licence (`literature/survey/2026-11-29-source-clips-and-kemar-licence.md`, PR #104, reviewed and merged by it). For it, listed the SoundSpaces `sounds.tar.xz` archive: 460 wav entries and no README or licence file (recorded in the survey, commit 0b0c399).
- Passed on the lead's "yes go for it" (2026-11-29, in the planning window) to the literature specialist downloading the MIT KEMAR SOFA file (about 1 MB) to read its own licence attribute. Result: PR #107, reviewed and merged by it.
- Took in the experiment specialist's breakdown of the occluded steps of the Step 2 batch (commit cb6ec7f, on main with PR #95).
- When the lead said the experiment specialist's context was being refreshed (evening), read the state of its work, because its notes were older than its last rental: the pull requests, the two new experiment `PLAN.md` files on their branches, the local results folder of the bring-up run, and `vastai show instances` (read-only; nothing on Vast.ai was touched). Wrote the state into the project brief and sent it to the specialist. Its closing report arrived after that and is the record for the run.

**Found:**
- Clip sources (the literature specialist's, `verified` by it): LibriSpeech (CC BY 4.0) for speech; ESC-50 and FSD50K for other classes, keeping only CC0 and CC-BY clips; FMA or MTG-Jamendo for music. The SoundSpaces telephone ring has no stated licence: internal checks and listening only, no scored scene is built on it.
- MIT KEMAR: settled. The owner's page and the SOFA file's own `License` attribute both say the data is provided without usage restrictions and ask for a citation of Gardner and Martin (the survey quotes both, section D). Redistributing the SOFA file itself is not spelled out; the lab does not need to.
- Occluded steps of the Step 2 batch (the experiment specialist's count from the batch records, not recomputed here; its reading `speculative`): of 1169 occluded steps, 596 gave no cue, 190 the wrong side, 383 the right side. The wrong-side steps are mostly sources enclosed in another object's box; in the open but behind a wall the timing cue is mostly absent, seldom wrong. Only the timing cue of the first arrival was checked, not level differences.
- Pull requests: #95 (Step 2) merged 2026-11-29. #105 (MiDashengLM-Spatial bring-up) and #106 (scene generator) open, each with a fresh reviewer's comment and the fixes; each `PLAN.md` has an amendment dated 2026-11-29 that the lead answered "yes to all" to its PROPOSED choices in the experiment window, before any run.
- The bring-up run (the experiment specialist's closing report by message, 2026-11-29; its experiment LOG entry and run-record commit were not pushed when this was written): one A100 80 GB, 1.27 h, about 2.9 USD by its credit read, instance destroyed. Part 1 reproduced: 22 of 22 multiple-choice demo answers match the authors' recorded answers; the authors' STAR-Bench spatial script gave AA 70.25 and ACR 64.14 against the published 70.3 and 64.1. Part 2 (left or right on our renders) stopped by its own rule: 3 of the 4 rooms could not give two clear listener positions. Part 3 (cost per clip) not measured, since it needs the clips; the demo items took about 0.55 s (median) each in float32, file load included. Read by the planning lead in the local `results/bringup-v1/` before the report (`verified` as read, not recomputed): the same Part 1 figures in `demo/demo_summary.json` and `starbench/standard/sr/performance.json`; a first render attempt that ended with "free(): invalid pointer" (`render-try1-crash-console.log`); clips for one scene only.
- Vast.ai (read-only, 2026-11-29 16:15 local): one instance listed (A100, Czechia, 1.13 USD/h, about 1.27 h up), and none 13 seconds later.

**The planning lead's reading** (`speculative`): Part 1 says we run the model as its authors do, so a later failure on our audio cannot be blamed on the setup. Whether it hears left and right in our renders is still open, and that is the check that makes any stage 1 score readable. The Part 2 stop is about our placement rule in furnished rooms, not about the model. Going further down the same frozen scene order is a fair fix: the order was fixed before any result, a scene is skipped for geometry alone, and no model answer on our renders has been seen; it belongs in the experiment `PLAN.md` as a dated amendment before the next run. The lead decides it in the experiment window.

**PR:** #104, #107 (literature) and #95 (experiment) merged by their owners; #105 and #106 open. This entry, `PLAN.md` and the `README.md` status: direct.

**Not approved:** a second rental for the bring-up; the scene generator's listening rental; the 100-episode Step 2 full set; access requests; training.

**Not verified:** the cause of the first render crash; the 2.9 USD (the specialist's credit read; the hourly price times the hours gives about 1.4 USD, so the rest is unexplained here and goes in its rentals ledger); that the specialist's run record is pushed.

**Still open from the entry above:** whether the direct `STANDARDS.md` edits stay (the lead has not answered).

**Next:** the lead's answer in the experiment window on going further down the scene order, then the rest of the bring-up (Part 2 and the cost per clip) on a new rental OK; which clips to fetch for the listening batch; the lead's questions to the PI on 2026-12-03; then the scored run's `PLAN.md` (item 4).

**Open questions:** the evaluation plan's section 9; the stage 1 budget once the cost per clip is measured; which clips for the listening batch.

**Addendum, same day (the lead's answer on the bring-up's scene order):** the experiment specialist's later message says its run record is pushed (commit 401836d on `hear-lab-midasheng-bringup`, PR #105) and gives the cost as 1.44 USD by the hourly rate and 2.93 USD by the credit read, the gap unexplained and logged by it. It asked for a yes or no on a `PLAN.md` amendment: keep the 48 clips and walk further down the same frozen scene order until 8 listener positions are found. The planning lead recommended yes to the lead (the order was fixed before any result; scenes are skipped for geometry only). The lead, 2026-11-29, in the planning window: "1. yes that sounds fine". Passed on to the specialist verbatim, to be written as a dated amendment in the experiment `PLAN.md` before any model answer on our renders is seen. Not asked of the lead: how far down the order, or a cap. Not approved: the second rental (the lead's yes in the experiment window).

## 2026-11-29 [agent, lead, planning] (item 2 done: the first model hears left and right in our renders; inference cost measured; what it means for the scored run)
Local date; the experiment specialist's entry for the same run is dated 2026-11-30 (UTC) in the experiment's `LOG.md`.

**Did:**
- Took in the experiment specialist's report on the second bring-up run (`bringup-v2`) and read its experiment `LOG.md` entry, the `README.md` results line and the scene-walk amendment on the branch `hear-lab-midasheng-bringup` (PR #105, head 0ca5b9d). Did not read `summary.json` or recompute anything; did not listen to clips.
- Checked `vastai show instances` (read-only): none.

**Found** (the experiment specialist's, from its experiment `LOG.md` entry of 2026-11-30; `verified` by it, read here):
- Part 1A again PASS, 22 of 22. Part 1B stands from `bringup-v1` (AA 70.25, ACR 64.14 against the published 70.3 and 64.1).
- Part 2 PASS on 48 clips: two-ear 143 of 144 runs correct; ears exchanged 139 of 144; one-channel 70 of 144, with the one-channel answers leaning left (105 left, 23 right, 16 ahead).
- Part 3, float32 on one A100, tiled clip for the longer lengths: median 0.25 s for 10 s of audio, 0.40 s for 30 s, 0.59 s for 60 s, 1.02 s for 120 s; peak memory about 32 GiB. The bfloat16 timing failed with a dtype error, not looked into (the release evaluates in float32).
- The scene walk kept 4 of the 21 scenes tried; 17 were skipped for geometry (listed in the experiment `LOG.md`). The cap of 24 scenes was the specialist's choice, stated in the amendment; the lead was not asked about a cap. One fix during the run (commit 1b02852): a scene with no candidate position is skipped like the others, not a crash.
- Rental: A100 80 GB, New Jersey, 0.39 h, 0.57 USD by the credit read, on the lead's yes in the experiment window; destroyed.

**The planning lead's reading** (`speculative`):
- The two checks the evaluation plan asked of a model before any scored scene are met for MiDashengLM-Spatial: it behaves as released, and it reads direction from our simulator's two-ear audio, following the ears and not something else in the clip. A wrong answer on the long scenes can now be read as the model's, not the setup's.
- Inference will not limit stage 1 for this model: a clip costs a fraction of a second, so thousands of questions fit in a short rental and the fixed cost per rental (setup and the model download) is the larger part. The timing at 30 to 120 s used a tiled clip and a 4-token answer, so real long scenes need their own reading. The other models are not sized by this.
- For the scored run's `PLAN.md` (item 4): only about one scene in five could host two listener positions with a clear 2 m ring, so the scenes that pass placement are rooms with open floor, and the scene generator's rule (a clear stretch with line of sight) will select the same way; the plan states this as a limit of what stage 1 covers. The one-channel lean to "left" means the correct answers must be balanced across sides and reported per side, or a biased model looks better or worse than it is.

**PR:** #105 open, the experiment specialist's (fresh review of the new commits and the merge are its, under `_standards/05`). This entry, `PLAN.md` and the `README.md` status: direct.

**Not approved:** the scene generator's listening rental; the 100-episode Step 2 full set; access requests; training.

**Not verified:** the figures against `summary.json`; why the credit read and the hourly rate differ on the first rental.

**Next:** which clips to fetch for the scene generator's listening batch (the lead's decision); the listening batch; the lead's questions to the PI on 2026-12-03; then the scored run's `PLAN.md` (item 4) with the lead.

**Open questions:** the evaluation plan's section 9; which clips; whether the direct `STANDARDS.md` edits of 2026-11-29 stay (the lead has not answered).

**Addendum, 2026-11-30 (PR #105 merged):** the experiment specialist reports PR #105 merged (2026-11-30T08:13:25Z, checked with `gh pr view`) after a fresh read-only review, on the lead's "merge 105" in the experiment window (its report). The review's one must-fix was wording: the Part 3 timings are for a 4-token answer. `PLAN.md` and `README.md` status updated with this addendum. Still owed by the experiment specialist: the rentals ledger and the storage follow-up under PR #88. Open with the lead: which clips to fetch for the scene generator's listening batch; whether the direct `STANDARDS.md` edits stay.

## 2026-11-30 [agent, lead, planning] (the lead's two answers: the STANDARDS.md edits stay; the literature specialist picks the listening-batch clips)
**Did:**
- Asked the lead two open questions with a recommendation each. The lead, 2026-11-30, in the planning window: "yes push em to the standards file and yeah that sounds fine on the literature picking".
- `STANDARDS.md`: the planning lead reads the first half as the answer to the open question of 2026-11-29 (whether the edits pushed directly to main in b9bdccf stay: the budget of 300 US dollars, who manages compute, the ledger wording). They stay. Checked on main today that the file carries them (`verified`: the budget line and the `hear-experiment` line are present). Nothing new was pushed to `STANDARDS.md`. The slip itself (a direct push where `_standards/05` asks for a pull request) stands as recorded on 2026-11-29; later edits to that file go by pull request.
- Clips: asked the literature specialist for a short, specific clip list for the scene generator's listening batch from the sources of its survey (PR #104): three LibriSpeech speakers (the generator's scenario (c) wants three distinct clips of one class) and at least two other classes from ESC-50 or FSD50K with CC0 or CC-BY licences, per clip the file id, length, licence, attribution and whether it may be used in scored scenes; by pull request; no audio downloaded by it. The recommendation put to the lead said "two different speakers"; three is what the generator's `PLAN.md` needs, and the lead is told.

**PR:** none. This entry and `PLAN.md`: direct.

**Not approved:** the scene generator's listening rental; fetching the clips (follows the list); the 100-episode Step 2 full set; access requests; training.

**Not verified:** that the literature specialist read the message.

**Next:** the clip list (literature), then the fetch and the listening batch (experiment, the lead's yes in its window for the rental); the lead's questions to the PI on 2026-12-03; then the scored run's `PLAN.md` (item 4).

**Addendum, same day (clip list in, handed to the experiment specialist):** the literature specialist's list is merged (PR #110, reviewed by a fresh reviewer, one must-fix fixed, its report; merge checked with `gh pr view`): `literature/survey/2026-11-30-listening-batch-clip-list.md`. Its content (the specialist's, `verified` by it): three LibriSpeech dev-clean utterances from three speakers (CC BY 4.0) and two ESC-50 CC0 clips (a vacuum cleaner and an alarm clock), with four spare ESC-50 CC0 clips; one first pick was dropped because ESC-50 tags it CC0 while Freesound now shows CC BY 4.0. Not known from metadata: the utterance lengths and each clip's quiet stretches (measured on fetch), and the speakers' sex comes from a secondary copy of the speaker list. No telephone with a clear licence was found; nothing stands in for it. Handed to the experiment specialist as direction for the scene generator's listening batch, with the lead's words on the picking. Not approved: the listening rental (the lead's yes in the experiment window). `PLAN.md` Next item 2 updated with this addendum.

## 2026-11-30 [agent, lead, planning] (the scene generator's listening batch is rendered and waits for the lead's ears; an idle rental; a level question for the scored run)
**Did:**
- Took in the experiment specialist's report on `listen-v1` and read its experiment `LOG.md` entry on the branch `hear-lab-scene-generator` (PR #106, commit 584879a). Checked in the main checkout that the 24 clip files and 6 top-down pictures exist (`results/listen-v1/gen/`), and with `vastai show instances` (read-only) that no instance exists. Did not listen and did not read the ground-truth files.
- Answered its question on playback: yes from planning to local listening copies with one shared gain for all 24 files, in a separate folder, the gain written down, originals and the run's manifest untouched. The lead is told and can overrule.
- Gave two process points as direction: no rented machine is held while a step waits for the lead (copy off, destroy, rent again), and the rentals ledger comes before the next rental ask.

**Found** (the experiment specialist's, from its experiment `LOG.md` entry of 2026-11-30, `verified` by it):
- 12 of 12 scenes rendered, 0 errors, preflight 8 of 8, placements identical to the place-only dry run the lead looked at first. Clips: the five licensed clips of PR #110 and the telephone ring (listening only) in three scenes. Dry signals are exactly zero outside their intervals; the silent stretch of scenario (a) sits about 70 dB below the sounding level after the first half second.
- The rendered files are 32-bit float with peaks above full scale (two-ear 1.83 to 3.19), as the generator's `PLAN.md` sets (nothing renormalised). Ordinary players clip them.
- Rental: a CPU host in New Zealand at 0.058 USD/h, 10.85 h, 0.63 USD by the credit read, against a quote of about 1 h and 5 cents and a stated stop at 2 h. About 10 h of that was the machine waiting idle for the lead's look at the placements. The specialist records this as a deviation. Credit read 240.70 after the destroy.

**The planning lead's reading** (`speculative`): the generator does what item 3 asked on the machine's own checks; whether the scenes sound like the scenarios is the lead's judgment by ear and is not made here. The level above full scale is a question for the scored run's `PLAN.md`: what the models receive must be fixed by one stated rule (a shared gain, not a per-clip one, so loudness differences between sources and distances survive), and the bring-up's known-answer result was obtained on single-source clips, not on mixtures at these levels. The idle hours cost little here and would cost real money on a GPU host, so the rule goes into the run instructions now.

**PR:** #106 open, the experiment specialist's. This entry and `PLAN.md`: direct.

**Not approved:** any further rental; the 100-episode Step 2 full set; access requests; training.

**Not verified:** the figures against the committed records; how the clips sound.

**Next:** the listening copies, then the lead listens and looks; the rentals ledger (experiment specialist); the lead's questions to the PI on 2026-12-03; then the scored run's `PLAN.md` (item 4) with the lead.

**Open questions:** the evaluation plan's section 9; the level rule for model input; which classes are scored (after the PI).

**Addendum, same day (listening copies, the run rule, the rentals ledger):** the experiment specialist reports, and the planning lead checked the first and third: (1) listening copies of the 24 `listen-v1` clips exist in the main checkout at `experiments/2026-11-29-scene-generator/results/listen-v1-listening-copies/` (local, git-ignored; 24 files and a `GAIN.txt` seen there): 16-bit, one shared gain of 0.2797 (-11.07 dB) for all files, originals and the run's manifest unchanged. The lead was given the folder and what to listen for in each scenario; no verdict by ear yet. (2) The scene generator's `RUN.md` now says to copy off and destroy the instance while a step waits for the lead (commit b1b0da1 on PR #106, its report). (3) The rentals ledger is on main: `compute/vastai-rentals.csv` with a README (PR #111, merged 2026-11-30T19:54:17Z on the lead's "merge 111" in the experiment window, its report; merge checked with `gh pr view`): 11 rentals from 2026-11-20 to 2026-11-30, credit drops summing to about 58.6 USD (its sum, not recomputed here). Unknown, for the scored run's level rule: what the model release's own audio loader does with samples beyond 1.0 (the specialist has not read it). Next: the lead listens; the PI on 2026-12-03; the scored run's `PLAN.md`.

## 2026-12-01 [agent, lead, planning] (the lead listened to the scene generator's listening batch)
**Did:** gave the lead the folder of listening copies and what each scenario is meant to sound like; took their answer; passed it to the experiment specialist verbatim.

**Found:** the lead, 2026-12-01, in the planning window, after listening to the two-ear listening copies of `listen-v1` with the scenario descriptions in hand: "yeah i can hear each side and i can hear it move, nothings off but i dont know what you mean by telling hard and control apart everything seems fine as is right now though". This is the lead's judgment by ear; no agent listened.

**The planning lead's reading** (`speculative`): the sides and the movement are audible and nothing sounded wrong (no clicks, echo or masking reported). Not judged yet: whether the hard and the control version of the crossing scenes can be told apart by ear, since the lead did not know what was being asked; explained, and one check asked on `b_cross-01` (from its committed ground truth on the PR #106 branch: the vacuum cleaner starts on the left and the voice on the right; in the hard version they end on swapped sides, in the control each ends on its own side).

**PR:** #106 open (the experiment specialist's; its merge is asked of the lead in the experiment window). This entry: direct.

**Not approved:** any rental; the 100-episode Step 2 full set; access requests; training.

**Next:** the lead's check of the crossing pair; PR #106's merge; the lead's questions to the PI on 2026-12-03; then the scored run's `PLAN.md` (item 4), which fixes the level rule for model input.

**Addendum, same day (the crossing pair, by ear):** asked which side the vacuum cleaner ends on in `b_cross-01` control and hard, with the expected pattern told to them first, the lead answered, 2026-12-01, in the planning window: "yeah that sounds like what happened in the hard they passed through each other and switched". The planning lead's reading: the swap in the hard version is audible to the lead. It is a confirmation with the answer known beforehand, not a blind test. Passed to the experiment specialist verbatim; its fresh review of PR #106 found no must-fix (its report), and the merge is asked of the lead in the experiment window. The presentations specialist was told what has landed since the last deck, for the PI meeting of 2026-12-03.

**Addendum, same day (PR #106 merged; items 1 to 3 of the order of work done):** the experiment specialist reports PR #106 merged on the lead's "merge 106" in the experiment window (merge checked with `gh pr view`: 2026-12-01T18:15:31Z). Its note: `gh pr merge --delete-branch` also removed the branch's local worktree; checked here that the local renders in the main checkout are intact (24 clip files in `results/listen-v1/gen/clips/`, 24 listening copies). With this, items 1 to 3 of the stage 1 order of work are done and merged. No model has been scored on the scenarios. `PLAN.md` and `README.md` status updated with this addendum.

**Next step (hand-off for the next planning session):** draft the scored run's experiment `PLAN.md` (item 4) with PROPOSED choices for the lead, by pull request. It can start before the PI's answers; only the scored classes wait for 2026-12-03. Carried into it from this week: sources in free space and in line of sight, recorded per step; scenes are rooms with open floor (about one in five hosted the placements), stated as a limit; correct answers balanced across sides and reported per side (the model leans to "left" on one-channel input); one stated level rule for what the models are given (renders peak above full scale; read the release's own audio loader first); the questions and identity measures of the evaluation plan, with what "the same source" means when two sources play the same clip; scene counts sized from the measured cost (a fraction of a second per clip); the telephone ring is not used in scored scenes. After the PI: decision record `004` on navigation.

## 2026-12-01 [agent, lead, planning] (the push for a first scored result before the PI meeting: plan written and reviewed twice, build done, clips in; waits for the lead's yes)
**Goal:** the lead, 2026-12-01, two days before the PI meeting of 2026-12-03: "wait where do we stand here we have 2 days before the meeting we can keep pushing for results". Planning's answer: the setup is done and nothing is scored; a first scored run of one model at 10 s can be had by 2026-12-02 without a shortcut, as item 4 of the order of work.

**Did:**
- Wrote the experiment `PLAN.md` for the first scored run, `experiments/2026-12-01-scored-run-10s/PLAN.md` (pull request #117, branch `hear-lab-scored-run-10s-plan`): MiDashengLM-Spatial, the three scenarios and their controls at 10 s from the merged generator, multiple-choice questions computed from the ground truth, one headline per scenario, gates and verdicts fixed beforehand, six PROPOSED choices S1 to S6. Put the six to the lead with a recommendation of yes; no answer yet.
- Had a fresh read-only reviewer (Opus) review it twice. First review: six must-fix items (scenario (c) hard would not have been three voices with the generator as merged; generator changes presented as "settings unchanged"; a gap in the crossing scenario cannot by itself separate switching the sources from not following a moving source; gates that a model answering always "left" or always "one" would pass; no audibility rule outside scenario (a); statistics left to choose after the answers). Second review: one new must-fix (a pair dropped for audibility would redraw the same clips for the next scene) and one item partly fixed. All fixed in the text at ecfd955 and dae1df1, with a reply on the pull request each time. Nothing was built or run before the fixes.
- Took in the experiment specialist's reading of the generator code against the plan (its G1 and G2, the same as the reviewer's first item, and its facts for the level rule) and confirmed its seven build readings; it records them as a dated amendment in its build pull request.
- Asked the literature specialist to extend the clip list; passed the result to the experiment specialist. Asked the experiment specialist to build on top of the plan's branch.
- Told the presentations specialist what has landed since the last deck, for the PI meeting.

**Found** (others', as reported; not recomputed here):
- The level rule's facts (the experiment specialist, read not run): the model release's loader and processor do not clip, scale or normalise; the 48 bring-up clips peak at 1.65 to 3.49 two-ear, all above 1.0, and passed through this path.
- Clip set (the literature specialist, PR #118 merged, and PR #119 with the experiment specialist's measurements): 40 LibriSpeech dev-clean utterances from 40 speakers, 10.1 to 28.9 s, of which 5 fail the plan's quiet-stretch rule, leaving 35; 20 ESC-50 clips in 4 classes (vacuum cleaner, washing machine, alarm clock, dog), CC0 on ESC-50 and on Freesound, all passing the rule (measured on the Mac; the setup measures again with the generator's loader).
- Build (the experiment specialist, PR #120 at 9fe7b6e and two later commits, its report): tests pass on the Mac, the dry pass reaches every verdict, `listen-v1` rebuilds identically with the new options off; a fresh review of it is running. Nothing run, nothing rented.

**The planning lead's reading** (`speculative`): the plan is stricter than its first draft because of the reviews, mainly on what a result may be called. A gap in the crossing scenario is reported as an identity switch only beyond the rate at which the model misplaces a single moving source. The run may well show no gap at 10 s; the plan says beforehand how that is read.

**PR:** #117 (planning, open, not merged before the lead's yes on S1 to S6); #118 and #119 (literature, merged); #120 (experiment, open). This entry and `PLAN.md`: direct.

**Not approved:** the PROPOSED choices S1 to S6; any rental; the 100-episode Step 2 full set; access requests; training.

**Not verified:** the experiment specialist's and the literature specialist's figures; that the build implements every rule of the plan (its review is running).

**Next:** the lead's yes or no on S1 to S6; merge #117, then #120 after its review; the rental quote and the lead's yes in the experiment window; the run on 2026-12-02; the result to the lead and the presentations specialist that evening.

**Open questions:** the parent plan's section 9 (for the PI); which classes are scored after the PI's answer.

**Addendum, 2026-12-01 (evening) [agent, lead, planning]: the lead's yes on S1 to S6 and on the place-only pass; PRs #117 and #120 merged.**
- Asked of the lead, in the planning window, as three numbered items: (1) yes or no to the six PROPOSED choices S1 to S6 of the scored run's `PLAN.md`, planning recommending yes to all; (2) yes or no to the experiment specialist's offer to run the place-only pass on the Mac before renting (it fetches InteriorGS layout files with the saved Hugging Face login; no audio, no model, nothing paid); (3) that "merge 120" and the rental yes after the quote are typed by the lead in the experiment window. The lead's reply, word for word: "1. yes to all 2. yes 3. on it". So S1 to S6 are confirmed and the place-only pass on the Mac is approved. Item 3 is not an approval of anything: the merge of #120 and the rental are the lead's own in the experiment window. No scene had been rendered, no model run and no result seen when the lead answered.
- Merged pull request #117 (the scored run's `PLAN.md`, merge commit 0eaf312) after the lead's yes; a fresh reviewer had posted twice and every must-fix was fixed (ecfd955, dae1df1). Pull request #120 (the build, head ff42f91) was merged a few seconds later (merge commit 4107e53), not by planning: by the experiment specialist's earlier report it was waiting for the lead's "merge 120" in its window (`not verified` by planning who typed what there).
- Since the scored-run entry above, on #120 (the experiment specialist's reports and the pull request's review comment): its first review found one must-fix, that a scenario with fewer than 40 pairs (TOO_FEW) made the other scenarios fail their K gates, against the plan's "the others go on". The planning lead wrote the rule (the second dated amendment in the experiment `PLAN.md`): gates are taken over the scenarios that were run; the pooled K bar is one third with three scenarios and one half with two; with one scenario K cannot be gated; if (a) was not run, (b) is read on its own gates, the excess is not computed and the words "identity switch" are not used. The second review found no must-fix.
- Passed the lead's words to the experiment specialist verbatim, with what they do and do not cover. Asked it for a record-only commit: a third dated amendment in the experiment `PLAN.md` (the confirmation), the Status line, and `config.yaml` `proposals_confirmed_by_lead: 2026-12-01`. The message crossed the merge of #120, so on main at 4107e53 the config still says `pending` and the Status line still says not confirmed; the record commit is owed before any script runs (the scripts refuse without it).
- The experiment specialist's quote as told to planning before the yes (`not verified`, offers are searched again before renting): an A100 80 GB at about 1.10 USD per hour, 2 to 3.5 hours, about 2.2 to 3.9 USD, hard stop at 5 hours. `vastai show instances` read by planning at this entry: no instances.

**Not approved (as far as planning knows at this entry):** the rental for the scored run (the lead's yes in the experiment window, after the quote). **Next:** the record commit; the place-only pass on the Mac and its pair counts per scenario (a scenario under 40 pairs comes back to planning before the rental ask); the rental and the run on 2026-12-02; the result to the lead and the presentations specialist that evening.

**Addendum, 2026-12-01 (late evening local; 2026-12-02 UTC) [agent, lead, planning]: record commit, place-only pass, unmeshable scenes, PR #122, the rental is up.**
- Record commit on main, 2d33611 (the experiment specialist's; read by planning): third amendment of the experiment `PLAN.md` with the lead's words, the Status line, `config.yaml` `proposals_confirmed_by_lead: "2026-12-01"`, and one test that now uses a pending copy of the config. It went straight to main because pull request #120 had been merged a moment before planning's request arrived.
- The rental yes: by the experiment specialist's report the lead typed it in the experiment window ("3. yes") after the quote (`not verified` by planning; nothing about the rental was approved in the planning window).
- Place-only pass on the Mac (the experiment specialist's report, approved by the lead, "2. yes"): it first crashed at scene 0810_841216, whose room outline the shared mesh builder cannot triangulate; the generator raised instead of skipping. In the 98 scenes of the frozen order seven cannot be meshed: six with an outline the ear-clipping triangulation fails on (0810_841216, 0245_841008, 0483_840994, 0802_840243, 0898_841277, 0226_840298) and one with polyline walls (0273_840788). Six were reached by the walks; 0226_840298 (index 87) was not. None had been reached by the bring-up or the listening batch, so nothing that built before fails now.
- The planning lead's decision (inside S1 of the experiment `PLAN.md`, "a scene that cannot host a placement is skipped for geometry only and recorded"; the lead was told, not asked): skip and record such scenes by two narrow checks (the ear-clipping error by its message; a pre-check for walls with other than two points), anything else still raises; dated amendments in the generator's and the scored run's `PLAN.md` naming the scenes, decided before any render or model run; the limit stated in the result README (this run's pool leaves out rooms with a non-simple outline and rooms with polyline walls). Pull request #122 (the experiment specialist's): MERGED, merge commit 65a9f18; by its report a fresh review found no must-fix and two should-fixes, done in 88bda3b.
- Place-only pass on the merged commit 65a9f18 (its report): 60, 60 and 60 pairs for scenarios (a), (b) and (c), nothing TOO_FEW, the same six mesh skips, pairs identical to the earlier pass.
- The rental (its report; `vastai show instances` read by planning at this entry agrees on the id and the card): Vast.ai instance 63630503, A100 SXM4 80 GB, France, 1.00 USD per hour with disk (the quote was 1.10, a later search 1.18), created 2026-12-02T04:43:57Z, hard stop at 5 hours (09:44 UTC). Setup started. Nothing scored yet.

**Later item (added to `PLAN.md`):** repair `src/geometry.py` for the two cases so the seven scenes come back. **Next:** the run's result from the experiment specialist; planning logs it, tells the lead in plain words and tells the presentations specialist for the PI meeting of 2026-12-03. The instance is the experiment specialist's to destroy after copying the results off.

## 2026-12-02 [agent, lead, planning] (the scored run rendered its scenes and stopped at the plan's level check before any model run; the lead chose the shared gain and two additions)
**Goal:** a first scored result before the PI meeting of 2026-12-03 (the scored-run entry of 2026-12-01 and its addenda).

**Did:**
- Took in the experiment specialist's report of run `scored-v1` (its `LOG.md` entry of 2026-12-02 and the rentals ledger, on main at 6acabc1; not recomputed here): all 360 scenes rendered, 60 pairs per scenario, no failed pairs, copied to `results/scored-v1/` in the main checkout. The run stopped at the S3 peak check, as the plan says, with no model run: the largest two-ear peak is 7.664, +6.83 dB over the bring-up's largest (3.4894), against a limit of 6 dB. Two of 720 files are over the limit; 110 of 360 two-ear files are above 3.4894; the two-ear median is 2.72. Instance 63630503 destroyed after 1.50 hours, 1.61 USD by the credit read. `vastai show instances` read by planning afterwards: none.
- Put the decision to the lead (S3: one shared gain, never per clip) with the consequences: option 1, -1 dB on every file (the experiment specialist's and planning's recommendation; close to running the files as they are; about a third of the files stay louder than anything in the known-answer test, which the plan's limit allows; if level does confuse the model the run's gates return NOT_READABLE and a rerun at a lower level uses the saved audio); option 2, -6.83 dB (most files end up quieter than anything tested). Also proposed two additions: a replay of the bring-up's 48 known-answer clips at the scored batch's loudest level on the same machine, and a descriptive readout comparing the loud scenes with the rest, outside every verdict.
- The lead's reply, word for word, 2026-12-02: "option 1 is fine 2. yes 3. yes". Passed on verbatim to the experiment specialist with what it does and does not cover (not the rental).
- Wrote the amendment text for the experiment `PLAN.md` (gain -1 dB, factor 0.8913, largest peak then 6.831, +5.83 dB; the known-answer check with one shared gain of 1.9575 on the 48 clips, the bring-up's own pass bar, and the rule that anything but PASS means the scored stage is not run at this gain and the lead decides; the readout by level with no interval and no verdict). The experiment specialist adds it with its code change in one reviewed pull request. Decided after the render and with the peaks seen, before any model run and any answer.

**Found** (the experiment specialist's, as reported): the shared gain is built as one config value on branch `hear-lab-scored-shared-gain` (a7f520c), null by default; the known-answer replay fits in the same rental (under 10 minutes of machine time, about an hour of build and review); every file's peak is recorded in `model/peaks.json`.

**The planning lead's reading** (`speculative`): the 6 dB limit was a guard chosen without a measurement, and a -1 dB gain satisfies it by a thin margin. The known-answer replay is what makes the choice defensible: it tests the model at the level the scored files reach, instead of assuming level does not matter.

**PR:** none by planning. This entry, `PLAN.md` and `README.md`: direct.

**Not approved:** the new rental (the lead's yes in the experiment window after a fresh quote); the 100-episode Step 2 full set; access requests; training.

**Not verified:** the experiment specialist's figures; that the rendered scenes sound right (nobody has listened to this batch; the generator's listening batch was the check of that).

**Next:** the experiment specialist's pull request (gain, known-answer replay, readout, amendment), its review and merge; the rental; the known-answer replay, then the scored model stage on the saved audio, today; the result to the lead and the presentations specialist before the meeting of 2026-12-03. Budget: about 61 of 300 USD spent, credit read 239.08.

**Open questions:** the parent plan's section 9 (for the PI); which classes are scored after the PI's answer; later, repair `src/geometry.py` so the seven unmeshable scenes come back.

## 2026-12-02 [agent, lead, planning] (second entry: the first scored run is done; all three scenarios NOT_READABLE because the model fails the check questions on the control scenes; it handles one source and breaks at two or three)
**Goal:** the first scored result before the PI meeting of 2026-12-03, and what it may be called.

**Did:**
- Since the entry above: the experiment specialist's pull request #125 (the -1 dB shared gain, the known-answer check at the scored level, the readout by level, the planning lead's amendment with one number corrected, factor 1.9576) was reviewed by a fresh reviewer with no blocker and merged (608fdbd, on the lead's "merge 125" in the experiment window, by its report). Rental 63761389 (A100 SXM4 80 GB, France, 0.988 USD per hour) on the lead's yes in the experiment window: 2.10 hours, 2.165 USD by the credit read, destroyed; `vastai show instances` read by planning afterwards: none.
- Took in run `scored-v1-gain` (the saved audio of `scored-v1` with the -1 dB gain; the experiment specialist's record on main at 5f296fc). Read `results/scored-v1-gain/model/score_summary.json`, `ka_check.json` and `runs.jsonl` in the main checkout; the figures below marked `verified` were read there this session, and the tallies marked "pooled" were counted by planning from `runs.jsonl` this session (shares of runs, descriptive, not the plan's scene-value statistic).
- Told the experiment specialist how the result is worded (below), the presentations specialist the facts and the words not to use, and asked the literature specialist what the model's paper says about training and evaluation with more than one source.

**Found** (`verified` as read in the files named above; 8,616 runs, no parser disagreement, none unparsed):
- Known-answer check at the scored level (48 bring-up clips, +5.83 dB): PASS; shares correct two-ear 0.993, ears exchanged 0.944, one-channel 0.465 (at the bring-up's own level 0.993, 0.965, 0.486, the experiment specialist's report).
- Verdicts: (a) NOT_READABLE, (b) NOT_READABLE, (c) NOT_READABLE. Gates on control scenes, two-ear: K (a) 1.000 pass; K (b) 0.321 [0.217, 0.433] fail against 0.25; K (c) 0.129 [0.071, 0.196] fail; pooled K 0.483 pass; A1 (a) 0.921 [0.853, 0.977] pass against 0.542; B1 (b) 0.564 [0.519, 0.611] fail against 0.525; B2 (b) 0.544 [0.497, 0.594] fail against 0.508.
- Headlines, reported and not read: (a) split rate +0.021 [0.000, +0.058]; (b) B2 +0.008 [-0.056, +0.075]; (c) K +0.129 [+0.071, +0.196]. The excess over the (a) floor is +0.385 [+0.306, +0.452].
- Pooled answers, two-ear. One source ((a)): "One" in 240 of 240 control runs and 235 of 240 hard runs; side at the end 0.921 control, 0.983 hard; the question about a silence in the middle 0.975 on control (truth no) and 0.542 on hard (truth yes). Two sources ((b)): "One" in 163 of 240 control and 160 of 240 hard runs; side of a named source at the start 0.553 and 0.533, at the end 0.549 and 0.535, with "Left" about twice as often as "Right"; "do they swap sides": "Yes" in 106 of 120 control runs and 113 of 120 hard runs. Three sources ((c)): "Two" in 205 of 240 control runs and 239 of 240 hard runs, "Three" in 31 and 0; side of the first and of the last of the three sounds 0.748 and 0.833 on control, 0.956 and 0.920 on hard.
- Pooled answers, one-channel: every side question between 0.40 and 0.55 with "Left" preferred; the counts much as with two ears ("One" for one source, mostly "One" for two, mostly "Two" for three).

**The planning lead's reading** (`speculative`; the lead has not confirmed it):
- The verdict stands as the plan fixed it: no hard-against-control gap is read for any scenario. The words "identity switch" are not used. The score script's console line saying they may be used for (b) follows from the excess interval alone; with (b) NOT_READABLE it does not apply, because on the control the model names a named source's side at about the best constant answer, so a starting-side share of 0.464 on the hard scenes is what guessing gives. The planning lead told the experiment specialist to say so in the README and to correct the line later.
- What the run does show is on the control scenes: on our renders at 10 s the model places a single source and stops being reliable as soon as a second source is present. It undercounts (one for two, two for three, never three for three voices), does not tie a side to a named source when two sound, and answers yes to "do they swap" regardless. That the first and last of three sounds are placed well suggests it can place a sound it has just heard start, not that it tracks three sources.
- Not shown, and not to be claimed: that crossing, a gap or a shared class makes anything harder for this model; that the model cannot do these things on its authors' own data; anything about other models, other wordings (one wording per question was used), longer audio or other classes. The known-answer tests so far covered one source only; there is no check yet that a listener, or the model on its authors' data, answers our multi-source questions.
- For stage 1 this moves the first failure one step earlier than the PI's three difficulties: at more than one source. Whether that is the finding to build on, or whether stage 1 first needs a model (or a simpler ladder of scenes: two static sources far apart, then closer, then moving) that passes the plain version, is for the lead and the PI.

**PR:** #125 (experiment, merged). The experiment specialist's record of the run went to main directly (5f296fc); the planning lead asked for the README's wording points by pull request with a fresh review. This entry, `PLAN.md` and `README.md`: direct.

**Not approved:** any rerun or new rental; the 100-episode Step 2 full set; access requests; training.

**Not verified:** the experiment specialist's record beyond the three files read; that the rendered multi-source scenes are answerable by a listener (nobody has listened to this batch); the cost figures beyond the ledger.

**Next:** the lead's reading of the result and what is said to the PI on 2026-12-03; the literature specialist's note on the model's training and evaluation with several sources; the presentations specialist's material with the lead's OK; after the meeting, decision record `004` and the next experiment's plan (item 5, or a multi-source ladder first). Budget: about 63 of 300 USD spent (credit drops; the ledger is the record).

**Open questions:** the parent plan's section 9 (for the PI), now with: is "existing models already fail with two sources at 10 s" the stage 1 finding, or does stage 1 first need a model that passes the plain version.

**Addendum, 2026-12-02 (evening) [agent, lead, planning]: what the model's paper says about several sources (the literature specialist, PR #127 merged, `literature/survey/2026-12-02-midasheng-spatial-training-and-evaluation.md`; its claims with section and table there, not re-read by planning).**
- Training used mixtures of up to three overlapping sources in scenes of 30 to 60 s; nothing shorter is described, so our 10 s scenes are shorter than its training scenes. Same-class sources: not stated.
- The authors evaluate counting and the direction of a named source only on their own synthetic test sets, with a variant of the model that is not necessarily the released one. Counting is asked per side and is their weakest category (65.2 with no overlap, 39.5 with two overlapping sources, random 25.0); source to direction is 87.6 and 79.0 (random about 29). The paper says the model is less effective on scenes with several overlapping sources and with moving sources.
- What this does to the planning lead's reading above (`speculative`): the undercounting on our scenes fits the authors' own account. The side of a named source near the constant-answer level is worse than their numbers would lead one to expect, and the differences between their test and ours (question form, our renderer and HRTF against theirs, 10 s against 30 to 60 s, how a source is named) could each explain part of it. So the careful statement is: on our scenes the model does not tie a side to a named source when two sound; whether that is the model or our setup is not settled. A check that would settle it is one of the next steps to put to the lead: the model's own kind of multi-source question on our renders, or our questions on scenes of 30 s and more.
- The experiment specialist's README result section is pull request #126 (fact-checked by a fresh reviewer; waits for the lead's "merge 126" in the experiment window).

## 2026-12-03 [agent, lead, planning] (the lead listened to six two-source scenes; the control scenes are not still scenes; the PI points back to the world action model; decision 004)
**Goal:** get the first scored run ready to be said to the PI on 2026-12-03, then turn the meeting's outcome into a direction.

**Did:**
- Before the meeting, on the lead's questions: explained the result, the proposed follow-up check, why MiDashengLM-Spatial was the first model (the evaluation plan's table: two-ear input, trained on 30 to 60 s clips, ungated) and why 10 s (the one length all five models take, the length of the surveyed benchmarks, the fastest first result). Stated as a planning miss: the model's 30 to 60 s training length was read as an upper limit only, so 10 s is outside its training on the short side.
- Asked the literature specialist whether the model's authors released their pipeline (PR #129, merged by it after a fresh review, its report): weights, inference code and scoring scripts for MMAU-Pro and STAR-Bench only; the scene synthesis code, the authors' own test sets and the training data were not found. Their wording for counting per side and for "same side" is in the note.
- Made six listening copies of two-ear (b) scenes of `scored-v1` for the lead (pairs 00 to 03 control, 04 and 05 hard; 16-bit, each file scaled by one factor for both ears so its peak is at -1 dBFS, checked with ffmpeg's astats on a float path; neutral names clip1 to clip6; a question sheet with the run's own questions; local, in `experiments/2026-12-01-scored-run-10s/results/scored-v1/listening-check-2026-12-03/`). The lead listened with the sheet and wrote the answers into it; planning scored them against `questions.json`.
- Read the ground-truth files of all 360 scenes for which sources move, and the trajectories of five (b) scenes.
- Told the presentations specialist the facts, twice corrected (below); it rebuilt the deck's 2026-12-03 section on the lead's yes in its window (its report; not opened by planning). On its question, answered that a control-only counting picture is inside the run's reporting rule (PLAN section 6 and the merged README), after recounting its bars from `runs.jsonl`, and gave the lead a recommendation on side-by-side pictures (counting acceptable as a backup, side questions no); the choice is the lead's.
- After the meeting: on the lead's request asked the literature specialist to check prior work on the three difficulties as navigation tasks (PR #132, merged by it after a fresh review, its report). Wrote decision record `004`, and `PLAN.md` and the `README.md` status to match.

**Found** (`verified` = read or counted by planning this session in the files named):
- Listening check (one listener, six clips, 36 answers; the listener did not know which clips were control or hard; a look, not a measurement): 32 of 36 right. Count: "two" in 6 of 6. Swap: 6 of 6. Start side of a named source: 12 of 12. End side: 8 of 12; the four misses are all "Directly ahead" where the truth is the source's own side, in three control clips (b_cross-00, both sources; b_cross-02, the washing machine; b_cross-03, the person speaking). Both hard clips: 12 of 12. The lead on clip1's swap question: "No they both just go in front".
- Scene design, from `gen/ground_truth/` (`verified`, the `moving` flag counted over all files, azimuths read at steps 0, 50 and 99 of the first scene per group and of five (b) scenes): (a) one moving source in both variants (45, 0, -44 degrees), the hard variant sounding in [0, 3.5] and [6.5, 10] s; (b) two moving sources in both variants, each sounding the whole 10 s: control 45, 0, 44 and -45, 0, -44 degrees (both at directly ahead at 5 s, 2.8 m, 2.0 m, 2.8 m away), hard 45, 0, -44 and -45, 0, 44; (c) three still sources in both variants, in the scene read sounding in [0, 4], [3, 7] and [6, 10] s. So the (a) and (b) controls are not still, in the (b) control the two sources meet directly ahead, and a scene with two still sources sounding together was never run.
- Counting on the control scenes, two-ear, recounted from `results/scored-v1-gain/model/runs.jsonl` (`verified`): one source "One" 240 of 240; two sources "One" 163, "Two" 77; three sources "Two" 205, "Three" 31, "One" 4. On the hard scenes: 235 and 5; 160 and 80; 239 "Two" and 1 "One".
- Levels: the rendered two-ear files are 32-bit float with peaks far above full scale; the six listened files peak at 3.5 to 17.7 dB above full scale before the run's -1 dB gain (`verified`, astats). The known-answer check at the scored level used one source; nothing checks two sources at this level.
- Prior work (PR #132 note; `verified` there by the literature specialist and its reviewer, not re-read by planning): a goal sound that stops, and distractor or moving sounds, are done as navigation with reinforcement-learning agents; distractors once in an audio vision-language-action model (ADAPT, success 60.0 % with localized distractors against 90.6 % clean); a single goal among same-class sounds not found; no world action model or video-generation navigation model found tested on any of the three.
- Interspeech 2027: the official call for papers and its topic list were not found by one web search this session (`verified` as a search outcome only); a third-party tracker gives the paper deadline as 2027-02-09 (not checked at the official site this session), the same date the `README.md` has from the official dates page (read 2026-11-15, `recalled` from the `README.md`).

**Corrections to what planning had said** (to the lead and to the presentations specialist, both corrected the same day): the control scenes were called "easy", "plain" and "still", and per-side counting was proposed "on the still two-source scenes"; there are no such scenes. The statement that stands is: on our 10 s renders the model counts and places one source and is unreliable with two or three. From the listening check, and only for the six (b) clips one listener heard: the listener counted two and named the start sides and the swap, and missed four end-side answers in the non-crossing clips. No (c) scene has been listened to.

**The PI meeting of 2026-12-03** (the lead's account; the PI's words are not on record): "my PI kinda said it could be promising to kinda pivot back towards WAM? since I have more experience there?"; then "not really pivot but he thinks since my expertise is moreso in WAM it could be better to work there instead?". The lead's idea: "could we test where these simplier audio encoders fail, then solve them using WAM navigation? or is that too ambitious". Planning's answer and the lead's "sounds good" to the first three parts are quoted in decision `004`. Whether the PI answered the questions prepared for the meeting (sound classes, navigation, the cut-into-pieces baseline, and the rest of the evaluation plan's section 9) was not reported.

**Decided** (decision `004`): back to the navigation world action model, with the source-tracking question asked there, as a ladder on one task: an encoder check, audio into WNM-3D (the navigation plan's Step 3), the three cases as navigation tests, and a fix only if they fail (not promised). The question answering evaluation closes after its first scored run as a preliminary diagnostic; its item 5 is parked (the lead, asked again the same evening: "4. yes").

**PR:** #137 (decision `004`, `PLAN.md`, `README.md` and this entry). The literature specialist's: #129, #132.

**Not approved:** any rental, any training, any access request, the encoder check's design (its `PLAN.md` is not written), Spatial-AST as the comparison encoder.

**Not verified:** the deck (the presentations specialist's report only); the papers behind PR #132 and PR #129 (not re-read by planning); that the released MiDashengLM-Spatial weights give access to the spatial encoder's features; that no Vast.ai instance exists (not read by planning this session; none was rented this session and the ledger's last row ends 2026-12-03T00:21Z); the lead's listening as anything more than a look (one listener, six clips, per-file loudness different from what the model was given).

**Next:** the literature specialist: published precedent for reading source direction out of a frozen audio encoder's features. The experiment specialist: whether the released weights expose the spatial encoder's features, then the encoder check's experiment `PLAN.md` with its PROPOSED choices for the lead (scenes starting with two still sources far apart, the read-out, the bars, the level rule), reviewed before anything runs; its small pull request for the score script's console line is still owed. The lead: the PI's answers to the open questions in decision `004`. Budget: 236.86 USD of credit after the last rental (`compute/vastai-rentals.csv`).

**Later the same evening:** the experiment specialist drafted the encoder check's plan (pull request #140, `experiments/2026-12-03-encoder-check/`, nothing run, 18 PROPOSED choices, cost bound about 3.6 USD by its report) and the score console fix (pull request #138); the literature specialist's note on the read-out precedent is merged (PR #139). The lead answered two of planning's four asks: listening first through a small CPU-only rental, "2. yes sounds good" (the rental itself still needs the lead's yes in the experiment window with a quote); item 5 stays parked, "4. yes". Not answered yet: the plan's PROPOSED choices and the merge of this pull request.

**Open questions:** decision `004`, Consequences, "For the PI, still open"; the encoder check's PROPOSED choices, Spatial-AST as the comparison encoder among them (the lead).

## 2026-12-03 [agent, lead, planning] (second entry: decision 004 merged; the encoder check's plan written, reviewed and confirmed by the lead; nothing run)
**Goal:** close the day: land decision `004`, get part 1's plan to the point where building can start.

**Did:**
- Pull request #137 (decision `004`, `PLAN.md`, `README.md`, the entry above) merged at 3478dae on the lead's "merge 137". The planning session's own merge command, tried after the review's fixes and before the lead's word, was refused by the session's permission check; nothing was worked around.
- Handed part 1 to the two specialists as direction. The literature specialist's note on the read-out precedent is merged (PR #139, `literature/survey/2026-12-04-frozen-encoder-spatial-readouts-precedent.md`, fresh review, its report). The experiment specialist read the two encoders' released code (nothing run, its report), wrote the plan (pull request #140, `experiments/2026-12-03-encoder-check/`) and fixed the score script's console line (pull request #138).
- Read #140's plan and sent it back on three points: the fresh reviews were not on either pull request (now posted on both); the word "rung"; and a design point, that five clips per non-speech class could make a two-source failure a clip-carry-over failure and not an encoder failure (answered with choice E-S18, two test sets).
- Listed the 18 PROPOSED choices to the lead in plain words and passed the answers on word for word.
- Drafted, on the lead's request, a short message from the lead to the PI (the direction, the three parts, the open questions of decision `004`); the text is in the planning window only and was not sent by an agent.

**Found** (as reported by the specialists; not re-read by planning unless marked):
- The experiment specialist's code reading (`verified` by it at the pinned revisions): MiDashengLM-Spatial's features before the language model can be taken at three points; its spatial branch is given per-ear log-mel level only (no inter-ear phase), with the left-ear semantic branch mixed in; audio over 10.08 s is encoded in separate 10.08 s chunks; the features depend on the input level. Spatial-AST is ungated, takes inter-ear phase as well, and has a fixed window of about 10 s.
- The literature specialist's note (`verified` by it and its reviewer): for one source a linear read-out on mean-pooled frozen features is published (SARL); for two sources the only precedent found is a preprint (AURA, class-conditioned); no count or three-source read-out on a frozen general encoder was found; neither encoder's paper reports the encoder alone with two or three sources; in BAT the inter-ear phase input helps only a little.
- `vastai show instances`, read by planning at close (`verified`): 0 instances.

**The lead's answers** (planning window, 2026-12-03): to "Listening first via the tiny CPU rental (under ten cents)" and "Keep the four extra audio-language models parked": "2. yes sounds good 4. yes". Then "1. give me the choices 2. merge 137". To the 18 choices, listed with a recommendation of yes to all: "yes all these sound fine and if the 10-second scenes prove to be a problem we can increase the time". In the experiment window (the experiment specialist's reports): "merge 138 and 140", then "merge 141".

**PR:** #137 (planning). The experiment specialist's: #138 (194363d), #140 (ef82fa0), #141 (879537e, the lead's confirmation as a PLAN amendment and the config). The literature specialist's: #139. This entry and the `PLAN.md` status line: direct.

**Not approved:** any rental (the small CPU-only listening rental and the main rental each need the lead's yes in the experiment window with a quote), any training, any access request.

**Not verified:** the encoder code reading and the papers (the specialists' reports); the deck; that 10 s training of the read-outs is enough (the lead's condition: a longer length is a new run on their word).

**Next:** the experiment specialist, in a fresh session with its handover: the code by pull request, the free placement-only pass on the Mac, then the listening rental quote. The lead: send the PI message; the PI's answers on the open questions of decision `004`. Planning: when part 1 reports, read it against the outcomes written in its plan before anything is said about it.

**Open questions:** decision `004`, Consequences, "For the PI, still open"; whether the lead can get Shi et al., AAAI 2025, for the literature specialist.

## 2026-12-04 [agent, lead, planning] (encoder check: code merged, placement pass and listening rental done; the lead's yes on the pooled probes' training length; listening tabled to the next day; no encoder run)
Local night of 2026-12-03 to 2026-12-04; a restart of the planning session after its close.

**Goal:** land what the close left owed; hand part 1 of decision `004` to the experiment specialist; carry its questions to the lead.

**Did:**
- Merged the owed branch `hear-lab-planning-log-2026-12-03b` (the second entry of 2026-12-03 above and the `PLAN.md` status line) directly, a759d6d, pushed.
- On the lead's word ("i sent the message and yeah pass it over to the experiment session") handed the encoder check to the experiment specialist: the code by pull request, the free placement pass on the Mac, then the listening quote; no rental approved by planning's message.
- Read the review and the fix comment on pull request #144 and told the experiment specialist the merge was its own under `_standards/05`.
- Put the experiment specialist's two questions on probe training to the lead with options and a recommendation; asked the experiment specialist for a free check of its per-frame shortcut before recommending it.

**Found** (the experiment specialist's reports unless marked; numbers in `experiments/2026-12-03-encoder-check/LOG.md`, 2026-12-04):
- Code merged: pull request #144 (631903a), fresh review posted, fixes in (`verified` by planning: the two PR comments read; the tests were not rerun by planning).
- Mac placement pass `place-v1`: all 5,700 scenes placed; one test room never fits a listener with the sources, so the test sets use 20 rooms, not 21 (pull request #145, 009335c).
- SARL's literal probe recipe (20 epochs, lr 1e-4) gives about 15 times fewer updates on our 1,000 training scenes than on SARL's 15,000 and undertrains on made-up features with a planted direction; 300 epochs trains it nearly fully. The reviewer of #144 reproduced this (its PR comment, read by planning).
- The per-frame shortcut (frame stride 5, a fixed 10,000 updates) failed planning's condition on made-up data (worse read-out than the full recipe, loss still falling) and was withdrawn by the experiment specialist. `PLAN.md`'s per-frame recipe stays; the main rental's cost bound is now about 4.8 h, about 4.8 USD.
- Listening rental `listen-v1` (the lead's yes typed in the experiment window): 24 scenes rendered, blind copies L01 to L24 and an answer sheet in `experiments/2026-12-03-encoder-check/results/listen-v1/listening/copies/` (local only), 0.044 USD in all, instance destroyed (pull request #147, 730142f).
- `vastai show instances`, read by planning at 2026-12-04 03:13 local (`verified`): 0 instances.

**The lead's answers** (planning window): "i sent the message and yeah pass it over to the experiment session" (the message to the PI is sent; no answer yet). To "Yes or no here on training the read-out for the paper's amount of practice. I recommend yes." (300 epochs on our 1,000 scenes, not SARL's literal 20): "2. yes". On the listening: "1. can we move past this i'm about to sleep and want work to be done overnight? Can i table it till tomorrow or is this blocking fully"; planning's answer: tabled to the next day, `PLAN.md` section 7 item 4 of the experiment (the lead listens before the main rental) stands, so no main rental overnight.

**PR:** none of planning's (this entry, the `PLAN.md` status and the `README.md` status phrase: direct). The experiment specialist's: #144, #145, #147.

**Not approved:** the main rental (its own quote and the lead's yes in the experiment window, after the listening result); any training; any access request.

**Not verified:** the specialists' numbers (not rerun by planning); the probe finding is on made-up features, not on encoder features; the deck.

**Next:** the experiment specialist, overnight and free: the PLAN amendment for the pooled probes by pull request (SARL's number of updates, marked ours, before any real feature is seen), `RUN.md` section 2 as far as it does not wait on the listening, the main rental's quote. The lead: listen blind to L01 to L24 and fill the sheet; then the yes to the main rental in the experiment window. Planning: when part 1 reports, read it against the outcomes written in its plan before anything is said about it.

**Open questions:** the PI's answers to the questions of decision `004`; whether the lead can get Shi et al., AAAI 2025, for the literature specialist; the deck does not yet show decision `004`.

## 2026-12-05 [agent, lead, planning] (encoder check: main run read against its plan; two post hoc checks; nothing decided about what it means)
Covers the local afternoon of 2026-12-04 to the night of 2026-12-05. Numbers are in `experiments/2026-12-03-encoder-check/README.md` ("Results") and its `LOG.md`; this entry points there.

**Goal:** carry the encoder check from the listening pass to a reading; keep every reading rule written before its numbers.

**Did:**
- After the lead's blind listening (a pass by the lead, experiment window): read the experiment specialist's rough cue check and asked for a reading caveat before any feature was seen (PR #150): MiDashengLM-Spatial's spatial branch gets level only, Spatial-AST also phase, so a gap between them or an R1 fail of the first may be the renders. Put to the lead, and passed on their yes, a per-file cue measurement on all R1 renders during the main run (PR #151).
- Read `main-v1` (`summary.json`, the console table, `r1_cues.csv`) against PLAN section 6 and gave the experiment specialist the direction for the write-up: labels as printed; a pass stands; a fail is reported with the probe state beside it and not yet read as the encoder's. Read the write-up (PR #153) and its review: it matches.
- Put two free post hoc checks to the lead and passed on their yes: B1 (pooled probes retrained longer on the saved features) and B2 (Spatial-AST's own azimuth head on the saved direction tokens). Passed on the lead's yes to B1's corrected "converged" rule (a second fit at 800 epochs).
- A peer session (arbor-head-2) asked planning to paste a "Rules for the lead" section into the project brief; not done, held for the lead's own word, which has not come.

**Found** (the experiment specialist's reports and write-ups; `verified` by planning only where marked):
- `main-v1` (`verified` by planning from `summary.json`): MiDashengLM-Spatial at T1 (the spatial branch's output) passes the gate, one source (R1) and two sources (R2, R3) on both test sets, label `R1_R2_pass`; T2 passes R1 and misses the two-source lower bound; T3 (after the projector) fails R1 on unseen clips while its gate and set B pass, across taps `T1_or_T2_pass_T3_fails`; Spatial-AST fails the gate (not read); the level-and-phase reference passes, level alone misses R1 at the bound; R4 and the per-frame read-out are weak for every feature, the reference too (descriptive).
- Cue table (1,900 R1 renders, descriptive): the level difference has the right sign in 1,510 of 1,690 lateral files, median size 2.30 dB; the high-band time difference is exactly 0 in 1,074.
- B2 (post hoc, PR #154 and #155): Spatial-AST's own head names the side on 0.667 of the 48 known-answer clips and 0.778 on R1 set A; the gate FAIL is not put on our probe; encoder-on-our-renders against our setup of it is not separated.
- B1 (post hoc, PR #156, results in PR #157, not merged at the time of writing): by the pre-written rule almost no probe "converged" (losses still falling at 800 epochs), so B1 is inconclusive and changes no label; the faster recipe lifted no `main-v1` FAIL; T1 passes as before.
- Cost: `main-v1` 7.9 h and 12.83 USD by credit against a quoted stop of 7.2 h (the Mac lost its network for about 5 h while the machine waited; the experiment specialist's lesson: an end step on the machine). Credit about 223.90 USD.

**Planning's errors, corrected in chat and with the specialist:** planning told the lead the read-outs "hadn't finished learning" and told the specialist the features were not scaled. The features are standardised with training-set statistics (`readout.py`), and a final training loss cannot show whether a probe stopped short (the 1.42 floor is the soft labels' own entropy; no loss curve was saved).

**The lead's answers** (planning window): to the cue measurement, "1. yes"; to the two post hoc checks, "i merged em 1. yeah sure 2. sure"; to B1's corrected rule, "yeah sure"; on parking Spatial-AST the lead asked "why are we parking spatial AST" and has not answered. Merges and rentals were typed by the lead in the experiment window (the experiment specialist's reports).

**PR:** none of planning's (this entry and the status lines: direct). The experiment specialist's: #150 to #157.

**Not approved:** any further rental; any training; a reproduction of Spatial-AST's published number; a held-out stopping rule for the probes (not proposed).

**Not verified:** B1's and B2's numbers (the specialist's reports and reviews, not re-read by planning); the deck.

**Next:** the lead: "merge 157" in the experiment window; whether Spatial-AST is parked (planning recommends yes); whether part 1 of decision `004` is taken as answered for MiDashengLM-Spatial's spatial branch, so that part 2's plan (audio into WNM-3D) can be written. Planning: on that word, the plan for part 2; a small render diagnostic (the same scenes with and without the sound engine's indirect sound) is planning's proposal for before any training, not yet put for approval.

**Open questions:** what the result means for the research (the lead and the PI); the PI's answers to the questions of decision `004`; why the renders' level cue is small; Shi et al., AAAI 2025.

## 2026-12-05 [agent, lead, planning] (second entry: Spatial-AST parked; the PI's reply)
**The lead's answers** (planning window, 2026-12-05): "i guess we can park spatial-AST" (moved to `PLAN.md`, Parked); "my PI was a bit vague and just responded with an emoji so I think the plan is still for interspeech". So Interspeech 2027 stays the target on the lead's reading, and the PI's questions of decision `004` (whether the navigation tests are what the PI wants, sound classes, money for training, the sound engine) are still unanswered.
**PR:** #157 (the experiment specialist's B1 write-up) merged at 63e5d35 on the lead's word in the experiment window (its report). This entry and the Parked move: direct.
**Next:** the lead's word on taking part 1 as answered, then planning writes part 2's plan. Planning's suggestion: raise the PI questions at the Thursday meeting, money for training first.

## 2026-12-05 [agent, lead, planning] (third entry: part 1 taken as answered; part 2's plan confirmed by the lead; Vast.ai credit first)
**The lead's answers** (planning window, 2026-12-05), each with what it answers:
- "yes to your second point": part 1 (the encoder check) is taken as answered and part 2's plan is to be written. Planning sent the direction to the experiment specialist: the question (does the adapted model use the sound when the target is out of sight), the encoder (MiDashengLM-Spatial's spatial branch, T1, frozen), the stops before any training (a timed LoRA training step; the out-of-sight cue, mirrored-box and success-counting items of `PLAN.md` Next item 1; a render diagnostic of the sound engine's indirect sound), outcomes written before anything runs, cost from measured numbers, an end step on the rented machine itself.
- "i think we should use the money on vast thought before asking my PI for his a6000s": Vast.ai credit first; the PI's A6000s (the lead: the PI "DOES have access to a few A6000s") are a fallback, raised with the PI only if the timed step shows the credit will not cover part 2's training.
- "yes to all 8 and lets just keep moving for now and think about the deadline later lets just move as fast as we can right now": the answer to planning's "Yes to all of it as recommended, with my two changes?", asked after planning listed the plan of PR #160 in plain words (its 18 PROPOSED choices in five groups, recommending yes) and its open decisions O1 to O8 with their recommendations. Planning reads it as yes to the 18 choices, to O1 to O8 as recommended (cap after stop A; one seed, a go or no-go and not a finding; the no-audio model at Step 4; weights in the main checkout if small; the 39 scenes left out and the 1.5 m filter; O7 (a), a development set whose scenes leave every later test set; O8 (a) and (c), audio dropped on 10 % of training samples and the bars on intact against ears exchanged) and to planning's two changes. The deadline question (whether Interspeech 2027, 2027-02-09, fits a step that ends in a one-seed go or no-go) is set aside by the lead for now; it stays a question for the PI.

**Planning's two changes to the plan** (ours; sent to the experiment specialist to amend PR #160 before merge): (1) order of stops: B (free, Mac), then the render diagnostic (C) together with the timed step (A), then D and E, because behind obstacles Step 2's left/right cue was right in 383 of 1,169 steps (`verified` in `experiments/2026-11-26-step2-audio-check/README.md` as cited by the plan; not rerun) and out-of-sight targets are the question; (2) a stop rule for C written before it runs: if after indirect sound on and off and the mesh rule of S3-9 the occluded steps still mostly carry no correct cue, no training is asked for until the lead decides.

**Cost picture given to the lead** (from the plan's section 8 and the experiment specialist's report; all `verified` there, none run by planning): the paper trains on 16 H100 at a global batch of 192, and the released launcher allows up to 200,000 steps on 8 GPUs, out of reach of 223.90 USD of credit; no total for part 2 exists before a timed LoRA step; stop A's quote is one A100 80 GB at 0.936 USD/h, about 3.8 h, stop at 5 h on the machine, under about 5 USD. Vast.ai prices read by the experiment specialist on 2026-12-05 08:22 UTC: one A6000 0.44 to 0.48 USD/h, one A100 80 GB 0.87 to 0.94, one H100 2.14, one H200 3.82. Planning's earlier "eight large GPUs" was loose; the record says 16 H100 in the paper and an 8-GPU recipe in the released code.

**PRs:** #159 (the literature specialist's note `literature/survey/2026-12-05-audio-input-per-step-in-navigation-agents.md`: the SoundSpaces line gives agents about 1 s of fresh two-ear audio per step through a small network trained from scratch; no navigation paper reports out-of-sight targets separately; no paper gives a frozen encoder's 10 s chunk per step) merged at bb41a59 on the lead's "merge 159" in the literature window (its report). #160 (part 2's plan, the experiment specialist's; fresh review with 4 must-fix and 9 should-fix, all fixed by its report): open, to be amended with the above, merge on the lead's word in the experiment window. #161 (planning's `STANDARDS.md` change for O2 and O4: the one-seed override for Step 3 and where its weights are kept; fresh review, no must-fix, its should-fix applied): open, waits for the lead's word, since standards files are the lead's. This entry and the `PLAN.md` status lines: direct.

**Not done:** a peer session's request to paste a "Rules for the lead" section into the project brief (held for the lead's own word). Planning's `vastai show instances` was refused by its permission check and not retried; "no instance exists" is the experiment specialist's report.

**Next:** the experiment specialist amends PR #160 and asks the lead, in its window, for the merge and for the quotes of stop C and stop A (each rental its own yes there); stop B on the Mac after the merge. Planning: merge of #161 on the lead's word; the PI questions at the Thursday meeting (money for training, what the paper must show by 2027-02-09).

## 2026-12-05 [agent, lead, planning] (fourth entry: part 2's plan merged; two checks approved; the Mac counts; one question open with the lead)
**What happened after the third entry** (the experiment specialist's reports unless marked):
- PR #160 amended with the lead's confirmation, planning's two changes and stop C's rule (read by planning at 320497a, matches the direction): stop C renders about 150 episodes, and a render fails if the upper 95 % bound (bootstrap over episodes) of the share of occluded steps with a correct side cue is below 0.50; the bar was set after Step 2's 0.36 on the first 12 episodes was known, and the plan says so. Merged at 99c22b0 on the lead's "1. merge it" in the experiment window (`verified` on origin/main by planning).
- The lead's yes in the experiment window, "2. yes C 3. yes A", to two quotes: stop C on an RTX 3090 at 0.203 USD/h, stop 1.5 h, under about 0.35 USD; stop A on an A100 80 GB at 1.176 USD/h, stop 5 h on the machine, under about 7 USD (the plan's 0.936 USD/h offer lacked the disk). Each is rented only after its code pull request is merged. Nothing rented when this was written.
- Stop B done on the Mac, free (PR #162, open, review running; planning read the amendment): in 6 of the 12 Step 2 paths the source sits inside another object's box and only 2 start with the sound in line of sight; the 39 possibly mirrored scenes are in neither the training pool nor the development set; the 1.5 m filter keeps 510 of the pool's 686 episodes (282 visible starts, 228 not visible); the development set is 300 ids in 241 scenes; 1,432 filtered test episodes remain for the end; in closed loop one executed action is one 0.3 s kept frame.

**Answered by planning from the confirmed plan, and told to the lead:** LoRA goes on q, k, v, o of the self-attention and of the existing cross-attention, rank 128, no feed-forward (S3-2; the released code's own LoRA option is rank 4 with the feed-forward included). S3-9 (sources inside another box) is decided with stop C's result, as the plan says.

**Open with the lead (asked in the planning window, not answered):** the released code's LoRA option also trains the state encoder, the action encoder, the action decoder and the 3D Scene-to-Token Adapter; S3-2 lists the adapter as frozen and does not name the other three. Trained as the released option does, or frozen as S3-2 reads (the experiment specialist's recommendation)? **Planning's error, corrected:** planning first put only the three small parts to the lead and recommended training them, before the experiment specialist's review found the fourth; planning told the lead the question was incomplete, withdrew the recommendation until the adapter's size is read from the code, and offered "freeze all four, as the plan says" as the answer that unblocks stop A. Stop A is not rented before the lead's answer.

**Also:** planning's `STANDARDS.md` pull request #161 is reviewed and fixed; planning's own merge of it was refused by its permission check, and standards files are the lead's, so it waits for the lead's "merge 161". The lead gave planning leave to read the lab's Slack workspace; the connection is not signed in yet (the lead restarts the session for it), so nothing was read.

**PRs:** #160 merged (99c22b0). #161 and #162 open. This entry, the `PLAN.md` status and the `README.md` status line: direct.

**Next:** pass the lead's answer on the four parts to the experiment specialist (with the adapter's parameter count, if it has arrived); "merge 161"; read stop C's and stop A's reports when they land and bring S3-9 and the money cap (O1) to the lead; the PI questions on Thursday.

## 2026-12-05 [agent, lead, planning] (fifth entry: stop C and its render noise test read; the audio modules' size; Slack read; four answers still open with the lead)
**Session:** planning restarted after its close of the same day. Figures below are the experiment specialist's reports and write-ups (`experiments/2026-12-05-audio-into-wnm3d/LOG.md` 2026-12-05, PRs #169 and #173) or the literature specialist's notes (PRs #168, #174), not re-computed by planning; planning's readings are marked.

**The lead's words this session (planning window):** "merge 162 and 166 2. pros and cons of both? 3. merge 161 4. yes but thursday is far away". So: PR #161 (`STANDARDS.md`: one-seed override for Step 3, where its weights are kept) merged by planning at 93cdc80; the deck update is approved without hurry; the freeze question got pros and cons and is still unanswered. Merges of the specialists' own pull requests need the lead's word typed in their windows (a relayed "merge 162 and 166" was refused by the experiment specialist's permission check); the lead typed them there: #162 (e22c21f), #166 (5a717b6), #168 (894e38a), #169 (f8c78e5), #172 (6206ceb, the noise test's code, same commits as #171), #173 (0bd4105), #174 (1b25acb, the literature note, fact-checked).

**Slack (Safe-Harbor), read only, through the `claude.ai Slack` connector:** nothing new from the PI. The lead's message of 2026-12-03 (the three-part plan; two questions: are the three cases as navigation tests what the PI meant, does Interspeech 2027 still fit) has an eyes reaction and no written reply. Nothing was posted.

**Settled by planning from the confirmed plan, and told to the lead:**
- Stop C scores the same occluded steps (fixed from the plain mesh's line-of-sight test) in all three renders: what section 6 already says.
- One audio window per training sample is S3-4 in training too: a training sample has the same layout as an inference query (33 clean history frames to time t, then 4 noised blocks; the experiment specialist's code read at the WNM-3D pin), so per-block windows would leak future audio. No change.
- No sparse-block timing inside stop A (it would stretch the quote). The noise test renders Step 2's 12 batch episodes, not 2. Its PLAN note got one guard from planning: identical draws read "no second draw", never "stable".

**New facts:**
- **Size of what S3-3 trains** (the experiment specialist, from shapes at the pin; the literature specialist's arithmetic agrees): audio cross-attention in all 30 blocks is about 1,145M weights with its projector, against 188.7M for the rank-128 LoRA and about 58.8M for the four parts the released LoRA option also trains (state encoder 3.2M, action encoder 28.4M, action decoder 3.2M, 3D Scene-to-Token Adapter 24.0M); about 5 GB per saved checkpoint. "Every block" is ours. TalkVerse, on the same backbone, puts audio cross-attention in 11 of 30 blocks, {0, 3, ..., 27, 29}, at full width (`literature/survey/2026-12-05-audio-cross-attention-placement-and-size.md`, PR #168); that pattern would be about 616M trainable in all, about 2.5 GB per save. No paper compares the two. S3-3's "zero-init: TalkVerse" needs correcting (its paper says it, its released 5B config does not apply it; MusicInfuser states it).
- **Stop C** (`stopc-v1`, one RTX 3090 host, 0.89 h, about 0.21 USD): share of occluded steps with a correct side cue 0.479 [0.398, 0.559] with indirect sound on and 0.497 [0.424, 0.571] with S3-9's mesh rule, both NOT SETTLED against the 0.50 bar (143 episodes of the 150 aimed at); 0.998 with indirect sound off (reported only); R1 median |ILD| 2.25 dB with indirect sound on, 6.74 dB off. "Half" is mostly missing cues, not wrong ones. More episodes would not settle it (about 2,060 needed; Step 2's order has 686).
- **Stop C's host did not reproduce Step 2's renders** (occluded steps keep their side in 568 of 1,169; line-of-sight steps in 270 of 271; free-field preflights agree).
- **Render noise test** (`noise-v1`, CPU-only EPYC host, about 0.07 USD with two hosts that never came up): worker count and order change nothing (bit-identical). The EPYC host reproduces Step 2's batch exactly (all 1,440 steps, all 12 clips); stop C's Intel host is the odd one. Part 1's renders were not re-rendered. A 1 mm listener lift changes the occluded-step side about as often as changing host: 648 of 1,169 agree at 500 rays, 720 at 2,000, 715 at 8,000 ("does not close"); line of sight 267, 263, 262 of 271. S3-9 is NOT released; the stop rule stays "not settled".
- **What the side estimate is:** the sign of the cross-correlation lag in the first 2.25 ms after onset; "no cue" is a lag of exactly 0 samples. Most two-draw flips are the lag landing on or off 0; about 110 to 135 per ray count are outright side reversals.
- **Settings:** indirectRayCount 500, temporal coherence on and transmission on are SoundSpaces 2.0's code; indirectSHOrder 1 and directSHOrder 3 are library defaults that neither we nor SoundSpaces 2.0 set; the library's own default is 5,000 indirect rays with temporal coherence off, and its documentation says not to use temporal coherence when motion is not continuous. Part 1's still scenes were each one simulation in a fresh context with temporal coherence on (that case). The direct sound is HRTF-interpolated; the indirect sound goes through ambisonics (PR #174).
- **Literature (PR #174):** no paper found that measures direction (ITD, ILD, DOA) for occluded sources in SoundSpaces or RLR; SoundSpaces 2.0's validation against real rooms has no direction measure; its continuous AudioGoal reaches 64.7 % success with these settings; agents use more than loudness (SoundSpaces 1.0 ablation), not split by line of sight.

**Planning's readings (`speculative`):** planning first guessed the occluded-step cue was noise from too few rays; the noise test says more rays do not fix it, so that guess was wrong. The occluded-step side, as Step 2's first-wavefront estimate reads it, is fragile in these renders, partly by the estimate's design and partly in the sound; the low-order ambisonic indirect sound is a candidate cause, untested. Whether it matters for a model that gets T1 features of whole seconds is what stop D would show, if its occluded steps are read explicitly. Part 1's pass stands by its rule; its renders were noisier than they needed to be.

**Proposed to the lead, not answered:** stop D next, with the occluded steps read explicitly and a two-draw subset (a PLAN amendment by planning, then a quote); a host check before every render run (re-render Step 2 episode 0710_841546_440 and compare its sha256 with the reference both agreeing hosts produced); TalkVerse's 11 of 30 blocks in place of every block (planning's recommendation); freeze the four parts (planning's recommendation; they are about 4 % of what is trained, so the stakes are low); a note to the PI. A render test with a higher indirect ambisonic order is held until stop D reports.

**Money this session:** about 0.28 USD (stop C about 0.21, noise test about 0.07), by the experiment specialist's reports; no instance exists (its report after the noise test).

**PRs:** #161 (93cdc80), #162, #166, #168, #169, #172, #173, #174 merged; #163, #170, #171 closed as superseded; #167 (stop A code, reviewed) open. This entry, the `PLAN.md` status and the `README.md` status line: direct.

**Next:** the lead's four answers (stop D with occluded steps read; 11 blocks or every block; freeze or train; a PI note); then planning's PLAN amendment (S3-3 pattern and attribution, S3-2 injection wording and freeze, S3-4 one window in training, the host check, stop D's occluded reading) by pull request; stop A after the two answers; the deck update handed to the presentations specialist by 2026-12-08; O4 (where weights are kept) with stop A's measured size.

## 2026-12-05 [agent, lead, planning] (sixth entry: 11 blocks and the four parts frozen; stop D designed and approved; stop A's first numbers; close of the session)
**After the fifth entry.** Figures are the experiment specialist's reports (stop A's are as printed, not yet reviewed); planning's own arithmetic is marked.

**The lead's words (planning window):** "1. yes 2. what do u think here 3. what are we drafting for the PI??", then "2. sure sounds good 3. ill just wait til next meeting cus these questions aren't too importnat i feel". So: yes to stop D next with the out-of-sight steps read explicitly and a two-draw subset; "11 blocks and freeze" as planning recommended (S3-3's audio cross-attention in TalkVerse's 11 of 30 blocks, the four parts the released LoRA option also trains frozen); no note to the PI before Thursday's meeting (2026-12-10), the render finding and its two questions go on the Thursday list. In the experiment window the lead typed the merges and rental words: "merge 167 and texas is ok" (269afaa), "merge 175" (796f32d, the literature specialist's reading list, typed in the experiment window), "merge 176 and stop D" (7687eb4).

**Planning's design calls for stop D** (PLAN amendments of the experiment, PR #176, read by planning at 64dff24; all fixed before any feature on a path was computed): the experiment specialist's size check showed the first rule could not decide anything (28 test scenes, an interval of about 0.14 either side), so: all 686 ids of Step 2's order (only 94 scenes, so the worst-case half-width stays about 0.12; the probe trained on occluded windows gets about 8,900 windows per fold), two-fold cross-fitting, balanced accuracy, the probe trained on occluded windows only as the headline, a one-channel control (point estimate at most 0.60 or the reading is void), and four labels on the run's own interval: "carries" (lower bound at least 0.70), "does not" (upper bound at most 0.60, named "does not (weakly above guessing)" when the lower bound is above 0.50), "partly, above guessing", "not distinguishable from guessing". The two-ear audio and features of all 686 ids are kept for Step 3's build (about 8.4 GB to the Mac). The host check is a standing rule from now on. Also settled in that PR: S3-4 in training is one window per sample.

**Stop D is not rented.** Quote: A100 40 GB at 0.704 USD/h billed with disk, 4.8 to 8.3 h, stop 11.5 h, at most about 8.1 USD. Two instances failed to start after the lead's yes and were destroyed (Slovenia never started; California could not reach Vast's API, so its on-machine stop could not have fired). The experiment specialist asked the lead in its window: a 0.77 USD/h machine now with a shorter stop, or wait for an offer inside the quote (its and planning's recommendation). Not answered when planning closed.

**Stop A is running** (instance 64301280, Texas A100 80 GB; the quotes had left the disk out, so the billed rate is 1.495 USD/h and the stop on the machine was cut from 5 h to 4.6 h, 2026-12-06 02:26Z, to stay under the lead's "under about 7 USD"). As printed: batch 12 fits (peak allocated 63.4 GiB, reserved 75.6); median step 22.22 s over 60 timed steps; about 108 steps per USD; saved trainable file 1.23 GB; 616,083,456 trainable parameters. **Its zero-init check failed as written** (the plan says "equal"): loss differences of 3.6e-5 to 1.7e-4. The diagnostic on the machine: the audio modules alone are bit-identical to the released model; the LoRA wrapping of q, k, v, o with B = 0 gives the whole difference (first differing module: block 0's self-attention output on an identical input; the first action block differs by 0.54 % of its largest value, about one bf16 step). A follow-up on the same machine checks the wrapped weights' layout and a float32 DiT. No training and no stop E until the lead decides the tolerance.

**Planning's arithmetic (`speculative`):** one pass over the 510-episode pool is about 1,700 steps at batch 12 (about 40 kept frames per episode), about 10.5 h and about 16 USD at stop A's rate. At 63 GiB the PI's 48 GB A6000s do not fit batch 12.

**Planning's errors and lessons this session:** the "too few rays" guess (fifth entry) was given to the lead before its test and was wrong; stop D's first thresholds were written before checking that the test set could reach them; the lead's merge word for a specialist's pull request was first collected in the planning window, where it does not count for that specialist's permission check.

**PRs since the fifth entry:** #167, #175, #176 merged; none open. This entry and the `PLAN.md` status: direct.

**Next:** read stop A's reviewed write-up and bring the lead the tolerance, the money cap (O1) and where weights are kept (O4); stop D's rental once the lead answers in the experiment window, then its reading; hand the deck update to the presentations specialist by 2026-12-08; the PI questions on Thursday. Ask the experiment specialist which instances exist before anything else.

## 2026-12-06 [agent, lead, planning] (stop A done and merged, its zero-init reading accepted; stop D rented; deck update handed over)
**Times are UTC; the session ran over the evening of 2026-12-05 Pacific.** Figures are the experiment specialist's reports and PR #177 (its PLAN amendment and its review comment, read by planning at 1b1288a); planning ran nothing. Planning's own arithmetic is marked.

**Goal:** after a close and reopen, find out what is rented, bring the lead stop A's open calls, and hand the deck update to the presentations specialist.

**The lead's words (planning window):** "1. yes 3. yes" (2026-12-06 00:51Z), to planning's questions: (1) accept, on condition the write-up's review confirms the numbers, that stop A's zero-init check "equal" is read as bit-identical with the audio modules alone, identical losses with the DiT in float32, and the bf16 difference reported with its cause; (3) add a "Rules for the lead" section to the project brief (the wording of the stacking-encoders brief, plus two lines of this project: a specialist's pull request and every rental wait for the lead's words in that specialist's window, and pull requests on the lead's files wait for "merge N"). In the experiment window (its report): "merge 177 and slovenia ok".

**Did and found:**
- **Stop A is done and merged** (PR #177, 603cb09; `experiments/2026-12-05-audio-into-wnm3d/LOG.md` and `README.md`; run `stopa-v1`). `verified` by that pull request's fresh reviewer against the result files, not by planning: batch 12 fits an A100 80 GB (peak 63.4 GiB allocated, 75.6 reserved) and does not fit 48 GB (batch 2 fits, batch 4 is under 48 allocated and over it reserved); median step 22.22 s at batch 12, about 108 steps per USD at the billed 1.495 USD/h; 616,083,456 trainable parameters; saved trainable file 1.23 GB.
- **Zero-init check: FAIL as printed, accepted by the lead under the three-point reading** (PLAN amendment of 2026-12-06 in PR #177; planning checked its wording against what the lead was asked). The follow-up: weights and layout bit-equal after the LoRA wrapping, LoRA with adapters disabled gives the same numbers as LoRA on, released and LoRA-only losses identical with the DiT in float32; the likely cause, from a code read (`speculative` there), is peft 0.5.0's lora.Linear returning float32 under bf16 autocast, so the next RMSNorm skips one rounding. Limit stated with the decision: no float32 comparison of the action block (the release's torch.compile hit its recompile limit). Review caveat: the released model's own bf16 loss shifts between separate loads with the same samples and seed (0.2829, 0.2851, 0.2900), more than the wrapper's gap, so every comparison is within one load.
- **Overfit check (stop A item 5): passed by its written rule, by a hair.** After 80 steps on 8 episodes the action loss was 0.0022245 with intact audio, 0.0022278 with ears exchanged (mean difference -3.27e-6, intact lower in 5 of 8) and 0.0024831 with audio off (above intact in 8 of 8). Planning's reading, told to the lead (`speculative`): the audio branch affects the output; there is no sign yet that left against right is used; planning did not check whether audio off was seen in this short run's training; if it was not, its rise can come from the missing branch alone (the plan's own caution, S3-13). Not leaned on either way.
- **Stop A cost 8.20 USD by the invoices (read 01:03Z by the experiment specialist), over the lead's "under about 7" by about 1.2.** 3.63 USD was downloads (92.9 GB at 0.039 USD/GB on that host), which the quote and the on-machine stop did not count. Planning first passed the lead the hourly-only figure (about 4.6 USD) as "under the limit" and corrected it in the next message. **Rule from now on:** every quote adds the download charge (GB pulled times the offer's per-TB price) to the billed rate with the run's disk.
- **O4 (where weights are kept): stands as decided** (`STANDARDS.md`, "Checkpoint storage location"): its condition, small weights, is met at 1.23 GB per save with the final save only kept. No pull request needed.
- **O1 (the money cap): not asked yet.** Planning gave the lead a range for the PI meeting: a first training run is roughly 16 to 37 USD at stop A's rate before setup and downloads (`speculative` arithmetic: one pass over the 510-episode pool is about 1,700 steps; 4,000 steps is MusicInfuser's figure, another model, not transferable). The cap is asked when training is quoted, after stops D and E.
- **Stop D is rented and running** (the lead's "slovenia ok" in the experiment window): Vast 64335810, Slovenia A100 40 GB, 32 cores, 200 GB disk, billed 0.704 USD/h, on-machine stop 2026-12-06 14:35Z (11.5 h), at most about 8.1 USD plus under 0.2 USD of downloads; the two earlier failed launches cost 0.01 and 0.12 USD.
- **Stop E, asked of the experiment specialist before any quote:** its check "outcomes equal Step 1's on those ids" would meet the same bf16 wrapper gap and the load-to-load shift, so its quote comes with a proposed dated amendment that fixes what is compared and what counts as a pass before the run, and says whether Step 1's closed-loop outcomes were reproduced across separate loads. The rule is the lead's to decide.
- **Deck update handed to the presentations specialist** (2026-12-05 23:49Z), material due back to planning by 2026-12-08: decision `004`, part 1's result, the render finding and its two questions; stops A and D follow as an addendum. It changes the deck only on the lead's word in its window.

**PR:** #177 merged (the experiment specialist's; the lead's word in its window). This entry, the `PLAN.md` status and the `README.md` status line: direct.

**Next:** stop D's reading when it reports (copy-off, destroy, write-up pull request, review), then the lead's call on what the out-of-sight reading means; stop E's quote with its pre-written rule; the money cap with the training quote; the addendum to the presentations specialist; the PI questions on Thursday 2026-12-10.

**Open questions:** as in the sixth entry of 2026-12-05, less the zero-init tolerance; added: what stop E's outcome check may compare, given that the released model itself is not bit-stable across loads.

## 2026-12-06 [agent, lead, planning] (second entry: stop D ran, its out-of-sight reading is "partly, above guessing"; the references say the renders carry the side; stop E in preparation)
**Times are UTC.** Figures are from PR #179 at 0ef3024 (the experiment specialist's write-up of `stopd-v1`: its `README.md`, `LOG.md`, PLAN amendment and the fact-check review comment, read by planning) and from the specialist's reports; planning ran nothing. PR #179 is **open**, so nothing here is on main yet beyond this entry.

**Goal:** see stop D through, keep its departures inside the plan or with the lead, and prepare the reading for the lead.

**The lead's words:** in the experiment window (its reports): "merge 177 and slovenia ok" (stop D rented as Vast 64335810); "a" at 05:37Z (episode 0273_840788_1768 left out for a scene-geometry failure before any audio); before sleeping, "just complete stop E as long as its not super expensive".

**Planning's calls during the run:**
- **Pose check done field by field** (planning's word to the experiment specialist, about 04:26Z, told to the lead): the merged check compared whole pose files by sha256, and the files hold per-machine timing and a video path. Conditions set: every other field exact, key sets equal, all 200 shared ids, the output and the patched check saved, named as a departure, the fix by pull request. Planning judged it a fix inside the plan (the check's purpose, identical poses, is kept; no measure or reading rule changes). Result in #179: 200 compared, 0 differ.
- **The geometry failure went to the lead**, because it changes a pre-written exclusion rule; planning and the specialist recommended (a). The amendment is for this run only and for that one id and error text.
- **Stop E:** build on, no hold for stop D's review; the lead's words are taken as a go to prepare, not a rental yes (the specialist's reading, planning agrees). Its PR, its outcome-check rule and its quote each still need the lead's word.

**Found (as written in #179; its reviewer found no wrong reading, interval or label):**
- 648 of 686 ids rendered and read; 37 left out for ear clipping (majority side 15 left, 22 right), 1 for scene geometry (right). Cost 3.141 USD by the invoice read; credit 212.12 USD; no instance exists (destroyed 07:32Z).
- **Line of sight: T1's newest one-second bin passes section 6's bars** (left/right 0.930 [0.908, 0.949], ears exchanged flips 0.926, one-channel 0.505). By the plan, training may be planned. The 10-bin mean fails its bar (lower bound 0.787).
- **Out of sight, the headline** (T1, probe (b), newest bin, balanced accuracy, 12,454 steps in 82 scenes): **0.579 [0.546, 0.609], "partly, above guessing"**; the upper bound is 0.009 above the 0.60 cut of "does not (weakly above guessing)"; not relabelled. One-channel control 0.485, so the reading is not void. Probe (a) and the 10-bin means: 0.575 to 0.588, same label.
- **Beside it, on the same steps:** the level-and-phase reference `ref/ild_ipd` 0.738 to 0.759 ("carries" in three of four forms); the level-only reference `ref/ild` 0.538 to 0.572; Step 2's first-wavefront cue 0.525 [0.456, 0.592], an interval that contains 0.50.
- Two draws (a 1 mm listener lift): T1 gives the same side on 0.694 of occluded steps, the first-wavefront cue on 0.509 (descriptive).
- Level after the shared gain: median -27.5 dBFS on line-of-sight windows, -74.4 on occluded ones.
- Other departures in #179: step 7 re-run with a higher open-file limit (no output kept from the crashed attempt); one scene file re-fetched; one setup log lost.

**Planning's reading (`speculative` where marked), for the lead:**
- By the plan's own split ("a T1 fail with the references passing is the encoder's on these paths"), the out-of-sight weakness is first the encoder's, not the renders': a hand-crafted level-and-phase feature read by the same probe gets the side right about three times in four where T1 gets 0.58.
- **Correction of what planning told the lead earlier** (5 December, fifth entry, and in chat on 6 December before reading #179): that the simulated sound has almost no stable left/right cue behind obstacles. That rested on the first-wavefront estimate, which is the unreliable thing (0.525 here). Over a whole second the two-ear signal does carry the side.
- T1 lands where the level-only reference lands. That fits "the spatial branch reads level, not phase" (`speculative`: untested; the literature specialist is asked what the branch takes as input).
- **Limit:** all probes are linear. A model's cross-attention is not, so "T1 does not carry it linearly" is not "a trained model cannot get it from T1". Also untested: whether the low level of occluded windows (about 47 dB below line-of-sight ones) is what hurts T1.

**Asked of the literature specialist (2026-12-06 07:47Z):** what MiDashengLM-Spatial's spatial branch takes as input (phase or level); precedent for feeding hand-crafted binaural cues beside or in place of a pretrained encoder (navigation agents, localization and detection, spatial audio language models) with ablations; any measurement of a pretrained spatial encoder under occlusion against such cues.

**Proposed to the lead, not answered (the lead was asleep):** "merge 179" in the experiment window (planning's recommendation); then, before any training quote, a free post hoc check on the Mac with the kept features (a small non-linear probe on T1 on the out-of-sight steps, same folds, its rule written first, by pull request), and the choice between training with T1 alone and adding the level-and-phase features as a second audio input (a change of the Step 3 recipe; ours unless the reading finds precedent).

**PR:** #179 open (reviewed; waits for the lead's "merge 179" in the experiment window). This entry and the `PLAN.md` status: direct.

**Next:** the lead's "merge 179"; the lead's answer on the free probe check; the literature note; stop E's PR, rule and quote; then the choice of audio input and the money cap with the training quote; the addendum (stops A and D) to the presentations specialist once #179 is merged; the PI questions on Thursday 2026-12-10, now with this finding.

**Open questions:** does T1 hold the side non-linearly on out-of-sight steps; would a per-window level change T1's read-out there; whether the level-and-phase features go into the model; S3-9 and the held render test with a higher indirect ambisonic order (less pressing now that the whole-second cue is there); what stop E's outcome check may compare.

## 2026-12-06 [agent, lead, planning] (third entry: stop D's and stop E's pull requests merged on the lead's words, stop E rented; the encoder's front end drops phase; the non-linear probe check withdrawn)
**Times are UTC.** Planning ran nothing. Figures are from the merged PRs #179, #181 and #182, the open PR #180 and the specialists' reports; merge times were read by planning on GitHub.

**Goal:** bring the lead the reading of stop D with what the literature says about it, get stop E's rule and quote in front of the lead, and keep the plan documents current.

**The lead's words** (experiment window, as the experiment specialist reported them): "merge 179 181 and yes to the stop e check and yes to the stop e quote" (#179 merged 19:53:51Z at 4272aad, #181 19:54:22Z at a808447); then, the quoted offer being gone, "yes poland and merge 182" (#182 merged 20:25:46Z at 83429fb). Earlier, planning window: "1. yes 3. yes" (the zero-init reading, already logged, and a "Rules for the lead" section in the brief, added).

**Found by the literature specialist (PR #180, `literature/survey/2026-12-06-hand-crafted-binaural-cues-and-spatial-encoder-inputs.md`, reviewed, open; as written there, planning did not re-read the code):**
- MiDashengLM-Spatial's spatial branch takes each ear's log-mel power: complex STFT, then mel of the squared magnitude, then dB (`spatial_audio_encoder.py`, `FrontEndFeatureExtractor`, commit bc0ee484). Phase is dropped there, and no interaural phase or time difference is computed anywhere in the released code. So T1 cannot carry fine timing between the ears; what it has is level per ear over time and frequency.
- Hand-crafted cues beside learned features are standard in localization (BiSELD: interaural time and level maps cut the median error from 17.3 to 4.2 degrees) and used in BAT (cos and sin of the interaural phase difference). In audio-visual navigation only SAVN-CE feeds phase, level difference and magnitude, with no ablation. No paper found measures a pretrained spatial encoder under occlusion against such cues.

**Planning's reading and change of recommendation:**
- This explains stop D's out-of-sight result without a new run: T1 lands where the level-only reference lands (0.58 against 0.54 to 0.57) because level is all it is given, and the level-and-phase reference reads 0.74 to 0.76 because the side behind obstacles is mostly in the phase.
- **Withdrawn: the free non-linear probe check** proposed in the second entry. A non-linear read-out could find more of a level cue but cannot find a phase cue that never entered the encoder, so its result would not change the choice below (planning's reasoning; what such a probe would read is untested).
- **Proposed to the lead, open:** the audio input of the first training run. (1) T1 alone, as the plan stands: stop D's line-of-sight bars passed, so the plan allows it, and the question "does audio help reach an out-of-sight target" is then asked with an input that reads the side weakly there. (2) T1 plus hand-computed level-and-phase features as a second audio input: the cue features have precedent (SAVN-CE, BAT, BiSELD), how they are fused into WNM-3D would be ours, and it is a change of the Step 3 recipe, so a PLAN amendment by reviewed pull request before any training quote. Planning recommends (2).

**Stop E (10-episode end-to-end run), built and rented:**
- Built on the Mac, PR #181 (reviewed; the later per-episode field report, asked for by planning, re-reviewed with no blocking finding). The outcome check, written before anything ran and confirmed by the lead (PLAN amendment "2026-12-06: stop E build and outcome check", `config-stope.yaml`): on 10 development ids in one rental, three server loads: R (the released model), Z0 (the audio modules alone, zero-initialised), Z (the full stop A change at step 0). The plumbing passes or fails; Z0 must equal R exactly in the outcome fields, with a second released load R2 only if it does not (R2 unlike R makes the item void); Z against R is reported with no bar; R against Step 1's outcomes is reported; time per episode is measured.
- Planning recommended the rule as proposed: ten episodes cannot carry a bar for Z against R, and the count is a first estimate of how often a negligible numeric change flips an episode's outcome, which S3-13's paired reading needs later.
- **Rental:** the drafted offer (UAE, 1.042 USD/h, at most about 6.1 USD) was gone. Rented instead on the lead's "yes poland": Vast 64455537, offer 53645770, Poland, A100 SXM4 80 GB, 32 cores, 200 GB disk, **1.27 USD/h billed**, downloads 13.65 USD/TB (about 135 GB, about 1.84 USD). Expected about 4.4 to 6.5 USD; the stop is on the machine at 2026-12-07 01:56Z, so at most about 8.8 USD. The hours rest on a guessed A100 to H100 speed ratio (the experiment specialist's statement).

**Sent:** the addendum for the deck material (stops A and D, the literature finding, stop E running) to the presentations specialist, 2026-12-06, with the material still due back to planning by Tuesday 2026-12-08.

**PR:** #179, #181, #182 merged (the experiment specialist's, each on the lead's words in its window). #180 open (waits for the lead's "merge 180" in the literature window). This entry, `PLAN.md` and `README.md` status: direct.

**Next:** stop E's report and its instance destroyed (the experiment specialist); the lead's choice of audio input; if (2), planning's PLAN amendment by pull request; then the training quote with the money cap (O1); "merge 180"; the deck material on Tuesday; the PI questions on Thursday 2026-12-10, now with "the encoder drops phase" and the option of adding binaural cue features.

**Open questions:** T1 alone or T1 plus level-and-phase features; how such features would be fused (a second token stream through the same audio cross-attention, or otherwise); whether the training pool is rebalanced (282 visible, 228 not-visible starts); how often a negligible numeric change flips an outcome (stop E's Z against R); S3-9 and the higher-order ambisonic render test (held).

## 2026-12-06 [agent, lead, planning] (fourth entry: stop E ran and is merged; silent audio modules change nothing, a negligible numeric change flips 1 of 10 outcomes; all five checks before training are done)
**Times are UTC.** Figures are from PR #184 (merged 23:51:05Z at a6c07eb, the experiment specialist's write-up of `stope-v1`, with its fact-check review comment) and from the specialist's reports. Planning ran no experiment; it recomputed rules 2 and 3 from the committed `results/stope-v1/runs/{R,Z0,Z}/rung1_episodes.jsonl` (`verified`, this session) and did the arithmetic marked below.

**Goal:** see stop E through under its confirmed rule, keep its departures inside the plan, and bring the lead its reading.

**The lead's words** (experiment window, as the specialist reported): "merge 184". Earlier today, for the rental and the rule: third entry.

**Found (PR #184; its reviewer found no wrong number):**
- R (released), Z0 (audio modules alone) and Z (the full stop A change at step 0) each finished all 10 development episodes, each on its own fresh server load (listener pid, start time, variant and build line saved per pass). Cost 4.684 USD by the invoice (downloads 1.33), under the 8.8 cap; instance 64455537 destroyed 23:06Z; credit 207.43 USD; no instance exists.
- **Rule 1, plumbing: pass** (Z0 104 and Z 125 queries, each with one server row, hashes equal).
- **Rule 2, Z0 against R: pass.** No outcome field differs on any of the 10 episodes; R2 not needed. Planning's recomputation: the only differing fields are `launch_id`, `t_end_unix` and `wall_s`.
- **Rule 3, Z against R (no bar):** success differs on 1 of 10 (0499_840794_121, R fail, Z success); `path_length` differs on all 10 (planning's recomputation agrees).
- **Rule 4, R against Step 1 (A100 against H100, no bar):** success differs on 2 of 10, some field on all 10. Successes on these 10: Step 1 7, R 5, Z0 5, Z 6.
- **Rule 5, time per episode (mean):** R 73.9 s, Z0 88.2 s, Z 119.2 s; per query the encoder call about 0.09 s and a request 5.8 s (Z0) to 6.8 s (Z).
- **Departures 1 to 6b** (PLAN amendment "2026-12-06: stop E run departures"), each the specialist's call with planning's agreement during the run: two unit tests asserted the config was unconfirmed; `set -u` broke `conda activate`; six config hashes were of copies without a final newline; the host check had one of three thread caps; one argument order; server cleanup between passes (6 and 6b). Planning's conditions, all met and saved: the test failures at their confirmation lines only; the machine's checkouts at the pinned commits and clean by git; the render service on the host check's caps and the servers on Step 1's environment; per-pass proof of a fresh server load; the on-machine stop shown armed after the too-wide kill. Each cause is fixed in #184. The tree-kill cleanup is tested with dummy processes only (first-use check owed on the training sheet).

**Planning's reading (`speculative` where marked), told to the lead:**
- The chain works end to end, and zero-initialised audio modules are an exact no-op in closed loop on the same machine. Step 1's "outcomes repeat exactly with the same inputs" holds here across two loads (R and Z0).
- A numerically negligible change (Z: the LoRA wrapper's bf16 path, no audio content) changes every path and flipped one success; another GPU model flipped two. So a single episode's outcome says nothing about a condition, and S3-13's sentence "a difference between conditions is caused by the changed input" is true per episode but is not evidence that the sound's content is used. The plan's paired tests over many episodes are the right reading.
- **Power, planning's arithmetic (`speculative`: the flip share between intact and ears exchanged of a trained model is unknown, and 1 of 10 has a 95 % Clopper-Pearson interval of 0.003 to 0.445, 2 of 10 of 0.025 to 0.556):** for M2's bar (5 points on 300 episodes, McNemar), a net 15 episodes among 30 discordant pairs (flip share 0.10) gives z = 2.74, p = 0.006; among 60 (0.20) z = 1.94, p = 0.053; among 90 (0.30) z = 1.58, p = 0.11 (normal approximation, no continuity correction). So M2 may be underpowered at 300 if outcomes flip in a fifth of episodes or more. M1 (the first returned block's turn) is read before paths diverge and is less exposed. Nothing in the plan is changed by this; a change of set size would be a PLAN amendment and the lead's decision.
- Evaluation cost at stop E's time (planning's arithmetic, `speculative`): 3 conditions x 300 episodes x 119 s is about 29.8 h on one A100, about 38 USD at 1.27 USD/h, close to the plan's 34.5 USD estimate.

**PR:** #184 merged (the experiment specialist's, on the lead's word in its window). #180 still open (waits for "merge 180" in the literature window). This entry, `PLAN.md` and `README.md` status: direct.

**Next:** the lead's choice of the first training run's audio input (T1 alone, or T1 plus hand-computed level-and-phase features; planning recommends the second, third entry); if the second, planning's PLAN amendment by reviewed pull request; then the training quote with the money cap (O1), which now has both training and evaluation costs to cover; a power note for M2 before any training result is read; the deck on the lead's OK in the presentations window (material ready, `writing/figures/week-2026-12-10/`); the PI questions on Thursday 2026-12-10.

**Open questions:** how often outcomes flip between two real conditions of a trained model (stop E's 1 of 10 is one load of each on a different contrast); whether M2 needs more than 300 episodes or two clients per card to afford them; the audio input; the training pool's balance (282 visible, 228 not-visible starts).

## 2026-12-07 [agent, lead, planning] (the first training run's audio input chosen: T1 plus level-and-phase features; the M2 reading fixed before any training; PR #185 merged)
**Times are UTC.** Planning ran no experiment and rented nothing. Run this session by planning: an exact power enumeration in the session (reproduced by the committed `experiments/2026-12-05-audio-into-wnm3d/src/m2_power.py`), the done check of PR #185 at each of its four commits, and a read of `experiments/2026-12-05-audio-into-wnm3d/results/stopd-v1/summary.json` (`verified` where marked).

**Goal:** after a close and reopen with every item waiting on the lead: do the M2 power note owed since the fourth entry of 2026-12-06, bring the lead the audio-input choice, and write both into the experiment PLAN before any training quote.

**The lead's words** (planning window): "2. sure that sounds fine" (06:18Z, to keeping 300 episodes and reading an M2 miss as "not settled" unless the result clearly rules out a 5-point gain); "sure 2" (06:25Z, T1 plus the hand-computed features, after asking what the features are and where the encoder's weakness was seen); "yes to all is fine" (about 06:47Z, to the seven items quoted verbatim in the amendment). PR #180 (the literature specialist's) was merged at 77f9581 during the session (seen on main; the lead's word in the literature window was not seen by planning).

**Did:** one worker drafted the dated amendment "2026-12-07: audio input and the M2 reading" to `experiments/2026-12-05-audio-into-wnm3d/PLAN.md`, append only, with `src/m2_power.py` and 13 tests. Two fresh read-only reviews are on PR #185: the first found 2 must-fixes (the "from papers" labels went beyond the literature note; the new M2 labels left reading cases unassigned) and 4 should-fixes; the second, at the commit with the lead's answers, found 1 must-fix (the "no gain of 5 points" cells would have read a significant gain below 5 points as outcome 2 or 4, and a significant loss as outcome 4 instead of outcome 5) and 4 should-fixes. All fixed (87c5c4d, 5a267f4). The experiment specialist gave a feasibility read (buildable; the training T1 must come from stop D's kept arrays at stop D's frozen gain, not stop A's provisional-gain tokens; a pre-written fail action for the rechecks; the Mac comparison within a tolerance). Planning reran the done check at the head (PLAN.md 130 lines added, 0 deleted; 13 tests OK; the table unchanged) and merged.

**PR:** #185, merged by planning at 5455e0c (06:53Z). This entry, `PLAN.md` and `README.md` status: direct.

**Found:**
- **M2 power** (`verified`: `m2_power.py`, exact enumeration, exact two-sided McNemar and the 5-point bar; planning's separate computation and the first reviewer's agree to the third decimal). A true gain of exactly 5 points passes M2 with probability 0.532, 0.445, 0.315 and 0.247 at 300 episodes for a discordant share of 0.10, 0.20, 0.30 and 0.40. The smallest true gain with a pass probability of at least 0.80 at 300: 0.065, 0.075, 0.095, 0.105; with all 369 eligible ids: 0.065, 0.070, 0.085, 0.095. So a larger development set is not the fix; the reading rule is. The discordant share of a trained model's intact against ears-exchanged runs is unknown (`speculative` what it will be).
- **The features' own stop D readings** (`verified`, read by planning from `summary.json`, and by the second reviewer): with line of sight `ild_ipd` newest bin, probe (a): left/right 0.923 [0.902, 0.941], ears exchanged flips 0.914, so they pass the bars T1 passed (T1 0.930). On occluded steps the same side is read in both draws (n 338) on 0.579 (newest, probe a), 0.546 (newest, b), 0.698 (10-bin mean, a) and 0.720 (10-bin mean, b) of steps; T1: 0.694, 0.663, 0.573, 0.515. Reading (`speculative`): out of sight the features are right about three times in four but their newest-second side is not stable between two renders of a step; the 10-bin mean is steadier.
- **A correction of planning's own words to the lead.** Planning first told the lead that feeding such cues alongside learned audio features "comes from papers". The first review showed the literature note does not support that: SAVN-CE uses level and phase as its only audio input, BAT adds phase and BiSELD adds time and level maps beside mel input, ELSA and OmniEcho use ambisonic features. No paper in the note feeds interaural level and phase beside a frozen pretrained encoder; the combination is ours. Planning told the lead so before "yes to all".

**Decided by the lead (amendment, "The owner's answers"):** the features enter as ten extra tokens through a two-layer projector of T1's form (F2) with a fixed standardisation from the training pool (S2); stop A's and stop E's rechecks on the new input run as the first steps of the training and evaluation rentals after free Mac tests, with copy-off and destroy on a fail (not a rental approval); the single-stream ablations in open loop only unless the cap leaves room; the development set stays at 300 and M1 stays primary; an M2 miss reads "not settled" unless the scene-bootstrap interval's upper bound is below 5 points ("no gain of 5 points"); the same for intact against audio off; the McNemar form is the exact two-sided test; an episode without an outcome in one condition is resumed, else left out of both conditions, counted and listed; the two "not settled" sentences in the wording the lead saw.

**Not yet put to the lead (the planning lead's readings, marked so in the amendment), to be put before any training result is read:** the cell "M1 does not pass, M2 passes"; the two "no gain of 5 points" cells with their significance conditions; outcome 5's precedence; the "significant gain, observed below 5 points" sentence beside the "not settled" cells. Outcome 3's "close to intact" stays flagged.

**Next:** the experiment specialist's free Mac items (the 510-id pool written out and its overlap with stop D's 38 left-out ids counted, S2's 384 numbers, the loader change, the Mac tests) and then the training quote with the money cap O1, on the lead's yes in the experiment window; planning puts the unconfirmed reading cells to the lead; the deck on the lead's OK in the presentations window; the PI questions on Thursday 2026-12-10.

**Open questions:** the discordant share of a trained model; whether a cue that is right three times in four but jumps between renders is one the model can learn to average; how many of the 510 pool ids stop D left out; the money cap; outcome 3's wording under the new labels.

## 2026-12-07 [agent, lead, planning] (second entry: the training build merged, PR #186; the lead's answers to the training quote; the first training run, train-v1, rented and running)
**Times are UTC.** Planning ran no experiment and rented nothing. Every figure below is from the experiment specialist's reports and from PR #186 unless marked; planning's own checks this session: PR #186's state and merge commit read with `gh` (`verified`), and its PLAN note "2026-12-07: training build notes" read at the PR's head (afaa6f3).

**Goal:** get from the audio-input decision (first entry) to a training run the lead has approved: direct the build, settle the values inside the plan, and bring the lead the quote's choices with a recommendation for each.

**The lead's words** (experiment window, as the specialist reported them verbatim): about 21:15Z, to the quote's five items, "1. merge 186 2. yeah sure 20% is fine 3. yeah new ones is fine 4. yeah leave it as it comes 5. price seems fine"; then, to the specialist's one follow-up question (two passes, stop on the machine at 22 h, at most about 29 USD: rent?), "yeah rent it". The specialist did not rent on "price seems fine" because it named neither option.

**Did (planning):** directed the specialist (06:55Z) to the free Mac build for the two-stream input by reviewed pull request, a run sheet checked on the Mac, then the quote. Agreed two of its defaults as inside the plan (M0's held-out scenes drawn by scene; the fixed standardisation S2 computed over the trained ids only). Fixed one value: the zero-initialisation recheck's "identical float32 losses" means a relative difference of at most 1e-6 per loss (stop A's was 7.2e-8). Kept M0's sample count after the specialist corrected its own arithmetic (8 frames per held-out episode at a 10 % hold-out, 4 at 20 %, one noise draw, five conditions; about 350 samples settle a mean difference of about 0.2 % of the action loss or more, not less). Put two choices to the lead with recommendations (the M0 hold-out share; the overfit recheck's episodes) and, with the quote, recommended: 20 % held out, the drawn episodes, sampling as the episodes come, two passes, a training cap of 30 USD.

**PR:** #186 (the experiment specialist's; three reviews, 182 tests as it reported), merged at 28794e4 (21:16:09Z, `verified`) on the lead's "merge 186" in the experiment window. This entry, `PLAN.md` and `README.md` status: direct.

**Found (the specialist's build, PR #186):**
- The training pool: 510 ids; 28 are among stop D's left-outs; the review found 20 more too short for the release's converter (they would have stopped the paid run about an hour in), so **462 ids in 72 scenes**. The exclusion of the 23 and 24-frame ids rests on a reading of the converter's rule; on the machine the converter kept all 462 (`short_videos=0`, the specialist's report of 2026-12-08 00:4xZ).
- Splits, one config value: h10 holds out 7 scenes (44 episodes, 418 trained); h20 holds out 14 scenes (85 episodes, 377 trained). With 7 scenes a percentile bootstrap over scenes passes M0 almost only if all agree in sign, which is why planning recommended h20.
- Stop A's 8 overfit episodes are not in stop D's kept arrays, so the recheck's 8 are drawn from the trained ids (free, not like for like with stop A).
- The per-query feature time derived as 0.07 s was measured at 0.53 s on the Mac; to be timed on the machine.

**Decided by the lead:** split h20; the overfit recheck's episodes drawn from the trained ids; sampling as the episodes come (no rebalancing of visible and not-visible starts); two passes; the rental at the quoted price.

**Rented (the experiment specialist, on the lead's "yeah rent it"):** Vast instance 64649510, the quoted Poland A100 80 GB host (stop E's), 1.27 USD/h billed with 200 GB disk, created 2026-12-07T21:19:45Z; the stop is on the machine, armed before any upload, hard stop 2026-12-08T19:19:45Z (22 h), at most about 29 USD. Values (experiment PLAN amendment "2026-12-07: training run values", branch `hear-lab-train-v1`, not yet merged): h20, drawn overfit episodes, sampling as it comes, **2,200 steps** (two passes over h20's 13,168 trained windows at batch 12; the quote's 2,400 was the round figure before the split was chosen), `stop_hours` 22. No resume after a crash: a restart from step 0 needs a new yes.

**As reported from the machine (2026-12-08 00:4xZ, not reviewed):** one departure, the first setup failed 6 minutes in (a conda install under `set -u`; a newer conda-forge openssl made the solver swap the environment's CPython for GraalPy), fixed in scripts only (594055f, python and openssl held at stop D's versions), setup restarted on the same instance, config unchanged. Poses equal stop D's for all 462; preflight ok; zero-initialisation recheck PASS (float32 difference 0.0); batch 12 fits (63.5 GiB); 21.83 s per step; overfit recheck PASS by its rule (intact minus ears exchanged -4.9e-4, 5 of 8 episodes); training started 00:39:49Z, GPU 97.8 %. Expected: training ends about 14:05Z on 2026-12-08, M0 by about 16:00Z, then the machine stops itself.

**Put to the lead, not answered at this entry (planning window, 21:17Z):** the planning lead's three reading rules from the amendment of the first entry, as yes or no with a recommendation of yes: outcome 5 takes precedence when intact is significantly worse than ears exchanged; a significant gain observed below 5 points is reported as "a gain smaller than 5 points", not a pass; "M1 does not pass, M2 passes" is reported as that mix. They are needed before any closed-loop result is read; M0 does not depend on them.

**Next:** the specialist's copy-off, destroy, invoice and the M0 reading (its hand-over is in the experiment `LOG.md`, 2026-12-07/08); planning brings the lead the M0 reading under S3-12's rule; if M0 passes, the closed-loop evaluation gets its own quote (about 38 USD, `speculative`) and its own yes; the three reading rules; the deck on the lead's OK in the presentations window; the PI questions on Thursday 2026-12-10.

**Open questions:** whether two passes are enough for the audio paths to be used at all (one seed, a go or no-go); the discordant share of the trained model; outcome 3's wording under the new labels; whether slides may name the precedent papers.

## 2026-12-08 [agent, lead, planning] (the first training run finished; its open-loop gate M0 reads "null at this size"; the lead's yes on three reading rules, PR #195 open)
**Times are UTC.** Planning ran no experiment and rented nothing. The run's figures are the experiment specialist's reports (its write-up is PR #196, in review at this entry). Planning's own work this session (`verified`): a read of `experiments/2026-12-05-audio-into-wnm3d/results/train-v1/m0/m0.json` and of the per-sample `losses.jsonl` beside it, with the per-sample arithmetic below done in the session (no rerun of the model); the specialist recomputed the same figures from the same file and they agree.

**Goal:** bring the lead the first training run's gate reading under the rule written before the run, and get the reading rules for M1 and M2 confirmed before any such number exists.

**The lead's words** (planning window): "yes to all is fine" (about 20:22Z, to the three reading rules quoted verbatim in the experiment PLAN note of PR #195). In the experiment window, as the specialist reported, 2026-12-07: "yeah rent it" (second entry of 2026-12-07).

**Found (`train-v1`, the specialist's report of 20:27Z and 20:30Z):**
- The run went to its end: 2,200 steps at batch 12 (00:39:49Z to 14:06:42Z), M0 until 15:15Z, the machine stopped itself at 16:00Z, a 3-minute restart for the copy-off, instance 64649510 destroyed 20:26:20Z; no instance exists. Invoice 25.233 USD (may not be final), under the 29 USD cap; credit 182.16 USD.
- **M0 (S3-14; 340 samples, 85 episodes, 14 held-out scenes, 10,000 scene resamples, the action loss):** intact minus ears exchanged, mean -0.000384, interval [-0.000922, +0.0000055], 7 of 14 scenes agree in sign; intact minus audio off, mean -0.000318, [-0.000785, +0.000011], 6 of 14. Both intervals contain 0, so the rule prints **"null at this size: closed-loop evaluation is not asked for"** (the lead may still ask).
- Reported only, no bar (A5, out of distribution): intact minus features zeroed -0.000316 [-0.000797, +0.000019], about the audio-off difference; intact minus T1 zeroed -0.0000039 [-0.0000132, +0.0000022], almost nothing.
- Not the gate: the dynamics (video) part of the loss, intact minus ears exchanged, -0.00077 [-0.00137, -0.00029]; against audio off +0.00014 [-0.00014, +0.00039].
- **Planning's read of the per-sample losses (post hoc, a description, no change of the gate):** the mean action loss is 0.00168 intact, 0.00207 ears exchanged, 0.00200 audio off. One held-out sample (one step of one episode; its id is in the experiment's LOG and in `losses.jsonl`) has intact 0.0044, ears exchanged 0.120 and audio off 0.106: its difference of -0.1156 is 88.6 % of the summed intact minus ears-exchanged difference over all 340 samples (94.3 % for audio off, the specialist's figure). Without it the mean is -0.0000438 (about 2.6 % of the action loss). The median per-sample difference is +6.1e-7; 163 of 340 samples and 43 of 85 episodes are negative. Split by the window's position (planning's arithmetic): first windows (85 samples) median +4.5e-6, 47 % negative; later windows (255) median +2.4e-7, 48 % negative.

**Planning's reading, told to the lead (about 20:29Z):**
- By the rule: outcome 4, "at this size, with this recipe, the model does not use the sound"; it is not read as "spatial audio cannot help WNM-3D", and the plan's list of reasons this check cannot separate applies (too few steps or too little data, weak cues behind obstacles, the pool overlapping the released model's training data, and the others).
- The negative mean is one sample, not a general shift: for a typical held-out sample the ears' order changes nothing (`verified` as arithmetic; what the one sample is, is not known).
- What little the action loss takes from the audio goes through the hand-computed features and not through T1 (`speculative`: the ablations are out of distribution and both intervals contain 0).
- A limit of the gate (`speculative`): it averages the action loss over all windows of an episode, while the plan's question is the first turn with the target out of sight; a narrow effect could be missed. Planning still recommends not overriding the gate.

**Recommended to the lead, not answered at this entry:** no closed-loop evaluation now (about 38 USD, `speculative`); a free, exploratory look on the Mac at what the one sample is (the experiment specialist); the result to the PI on Thursday 2026-12-10 as "no effect at this size" with the reasons and the T1 observation.

**PR:** #195 (planning's; a dated note in the experiment PLAN recording the lead's yes on the three reading rules; two reviews by a fresh read-only reviewer, the first with one must-fix, fixed at f3428fc, the second with none; done check rerun: one file, 0 deletions). The permission check refused planning's merge, so it waits for the lead's "merge 195" in the planning window. #196 (the experiment specialist's write-up of `train-v1`) waits for its review and the lead's "merge 196" in the experiment window. This entry, `PLAN.md` and `README.md` status: direct.

**Still open with the lead:** one reading sentence not shown before ("a significant gain, observed below 5 points" beside a "not settled" M2; planning recommends yes); outcome 3's "close to intact"; the deck OK in the presentations window, which now needs the training result added.

**Next:** the lead's answers (the closed-loop evaluation, the look at the one sample, "merge 195", "merge 196"); the deck material for Thursday updated with the training result (the presentations specialist, on planning's direction); the PI questions on Thursday 2026-12-10, now with "the first training run shows no effect at this size": train longer or on more data, change where the features enter, or first find out whether vision alone already solves the pool's routes.

**Open questions:** what the one sample is; whether M0's averaged action loss can see a first-turn effect at all; whether two passes over 377 episodes are simply too few; whether the released model's training on the same scenes leaves the audio branch nothing to learn (stop A's threat).

## 2026-12-10 [agent, lead, planning] (the PI away, the lead's "we have to keep moving"; two post hoc checks and two readings back; a decision-step test of the trained model designed, not yet quoted; five pull requests merged)
**Times are UTC.** Planning ran no experiment and rented nothing. Figures are the specialists' reports unless marked; planning's own reads this session (`verified`): `results/posthoc-m0-split-v1/outlier.json` and `results/posthoc-stopd-mlp-v1/console.log` in the main checkout, which match the experiment specialist's report. Owed from the entry of 2026-12-08: PR #196 (the write-up of `train-v1`) was merged on 2026-12-08 (4069155); the deck was updated on 2026-12-08 on the lead's "go" in the presentations window (51 slides).

**Goal:** with the PI away, keep the work moving toward the Interspeech 2027 deadline (paper submission 2027-02-09, `verified` on the official dates page on 2026-11-15, not re-read) without waiting for his answers.

**The lead's words** (planning window): "how close are we to a paper i feel like we have no results or anything"; "I think 9 weeks is surely enough time to produce an interspeech worthy result no?"; "my PI today is in neurips so we have to keep moving"; "yes" (about 20:55Z, to having the experiment specialist design and quote a targeted test of the trained model); "can u just go tell them i give the authority to merge, its really irritating having to run around and tell each individual agent to merge" (about 21:05Z); "can you relay this issue to arbor-head but i'll go tell them all individaully".

**Planning's answer on the paper, told to the lead (`speculative` where it judges):** no navigation result exists; two diagnostic findings do (the frozen encoder mostly loses the target's side out of sight while hand-computed level-and-phase features keep it; the simulator's first-wavefront cue is unstable out of sight). **Proposed, NOT confirmed by the lead and not in `PLAN.md`:** two tracks, (A) keep trying to make the navigation model use the sound, (B) harden the encoder finding as a fallback paper, a switch date about 2027-01-15, the last two weeks or so for writing and repeats. The lead answered with "we have to keep moving", not with a yes to the shape.

**Sent on that word, free work only:**
- To the experiment specialist: two post hoc Mac checks, rules written and reviewed before computing (PR #200). To the literature specialist: two reading questions (PRs #199 and #201).

**Found (the specialists' reports; labels theirs):**
- **Check 1, where M0's small difference lives (description only, post hoc; experiment `LOG.md` 2026-12-10):** the one dominant sample is out of sight, the source behind on the right (azimuth -128.4 degrees, enclosed in another object's box, 4.22 m), and the reference path turns around to the right (165.0 degrees net). Its action loss is 0.00442 intact against 0.1200 ears exchanged, 0.1062 audio off, 0.1075 level-and-phase zeroed and 0.00428 encoder stream zeroed (`verified`, planning's read of `outlier.json`). Without it no split of the 340 samples excludes 0 except the far-lateral cell (|lateral| at least 45 degrees, 85 samples: intact minus exchanged -1.95e-4 [-4.98e-4, -5.42e-6]), one of 16 cells read, so a lead and not a finding. 42 of M0's 340 samples are "decision steps" in the sense fixed below.
- **Check 2, a stronger read-out on stop D's kept arrays (read by its pre-written rule):** the linear re-run reproduces stop D to the last digit; a two-layer MLP (width 64) reads T1 at 0.572 [0.539, 0.603] on occluded steps and the level-and-phase reference at 0.727 [0.682, 0.770]; paired difference 0.155 [0.094, 0.215]; printed reading "It does not: a stronger read-out leaves the gap" (`verified`, planning's read of the console). Limit: one MLP width, learning rate and length.
- **Reading Q1 (PR #199, fact-checked by a fresh reviewer):** when the old inputs already explain the training targets, a new input is ignored; the fixes with numbers are an auxiliary target for what the new input adds (TacInno, touch into a pretrained VLA) and a binding loss on demonstration pairs that differ only in sound (ListenVLA; our reference paths give no such pairs); dropping the strong inputs in training is used but nowhere ablated; in audio navigation the sound matters because the task needs it (SoundSpaces AudioGoal and SAVi give no goal input besides the sound; NaVLA2's instruction names the goal by a text sound cue). No paper found does our case with a fix and an ablation.
- **Reading Q2 (PR #201, fact-checked):** no paper found compares a pretrained spatial encoder with hand-computed level-and-phase cues or splits a read-out by line of sight ("not found" on arXiv abstracts, not "does not exist"); the closest diagnostic papers use several encoders, a hand-built positive control, one-channel negative controls, permutation or bootstrap statistics and measured room responses or a checked renderer. The file's eight-item floor for our claim is `speculative`. Against it we lack more than one encoder and anything outside the simulator.

**Planning's reading, told to the lead (`speculative`):** M0 scored four samples per episode, about one in eight of them a step where the sound could decide the turn, and the one sample of that kind with a large turn shows the model using the hand-computed features in the intended way; that is n = 1 and post hoc, and M0's printed "null at this size" stands. **Correction, told to the lead:** planning first said that three quarters of M0's samples sat at the episode end "where there is little left to decide"; the experiment specialist corrected it: "254 of 340 padded" only means the 32-frame action span runs past the episode end, which is common everywhere (2,352 of the 3,547 held-out steps) and does not mark places where sound cannot matter. Leading suspicion for the weak effect (`speculative`): WNM-3D gets a language instruction and the training scenes are ones the released model trained on, so the sound is mostly redundant in training; the candidate fix with the best precedent is a task where the instruction does not give the goal away.

**Decided:**
- By the lead ("yes"): the experiment specialist designs and quotes, and does not rent, a **decision-step test** of `train-v1`'s saved weights. Planning fixed, before any loss on these steps: steps of the 85 held-out episodes chosen by geometry alone (out of sight, |lateral| at least 45 degrees, reference net yaw over 32 frames at least 15 degrees, block 1 not padded: check 1's own thresholds); a control set (line of sight, |lateral| below 20, no turn); M0's 340 samples kept out and reported beside; primary: action loss intact minus ears exchanged with a scene-bootstrap 95 % interval; the "uses the sound's direction" reading needs the interval below 0, also with the single most influential sample left out ("rests on one sample") and with any one scene left out ("rests on one scene"); an interval containing 0 reads "no effect shown at decision steps". A new test with its own rule; the rule goes into the experiment PLAN by reviewed pull request before any rental.
- By planning, told to the lead: the free count gave 544 decision steps in 34 episodes and 9 scenes, and 208 control steps in 9 scenes; planning's own floor guess of 10 scenes was missed by one, and planning said go ahead as written (no threshold changed, no loss seen) and added the leave-one-scene-out clause. The lead was told he can stop it.
- By the lead: merge authority for reviewed pull requests, to be passed on. Planning merged its own PR #195 on it. All three specialists' permission checks **refused** the passed-on word (nothing merged, no workaround), so the lead typed the merges in each window. Reported at the lead's request to the Arbor head session (`arbor-head-2`), which filed it as an owner decision (ARB-156, its report).

**PR:** #195 merged (461a4d3, planning's, on the lead's word in the planning window). Merged by their specialists on the lead's typed words: #197 (f826114, the 2026-12-10 deck material), #199 (f3927bb), #201 (58d77cc), #200 (b6dc705; one append conflict in the experiment PLAN with #195's note, both kept, checked by planning: no conflict markers, both notes present). This entry, `PLAN.md` and the `README.md` status: direct.

**Not approved:** any rental (the decision-step test waits for its quote and the lead's yes in the experiment window); the closed-loop evaluation; any retraining; the two-track shape as the plan.

**Not verified:** the specialists' figures beyond the two files named above; that no Vast instance exists (the experiment specialist's `vastai show instances`, empty at 20:29Z, its report); the Interspeech 2027 conference dates (a web search this session: 2027-08-29 to 2027-09-02, São Paulo; the official site not read).

**Next:** the experiment specialist's PLAN amendment and quote for the decision-step test; the lead's yes there. If it reads "uses the sound's direction": ask for the closed-loop evaluation (M1 primary). If not: a retraining design with the instruction changed so the sound is needed, by a PLAN amendment and a new quote. For track B: size the two gaps (a second encoder; real recordings or a checked simulator). The lead's yes or no on the two-track shape, then `PLAN.md`.

**Open questions:** whether the one sample is a fluke; what our instructions say per episode (not recorded in the Step 3 PLAN); whether the fallback paper is acceptable to the PI; the leftover reading sentence of 2026-12-08 (held); everything listed for the PI in `PLAN.md`.

## 2026-12-10 [agent, lead, planning] (second entry: the decision-step test ran and reads "at decision steps the model uses the sound's direction"; the effect is small; what the instructions say; the closed-loop question open with the lead)
**Times are UTC (the run ended 2026-12-11 02:55Z).** Planning ran nothing and rented nothing. Figures marked `verified` are planning's own reads this session of `experiments/2026-12-05-audio-into-wnm3d/results/targeted-v1/targeted/read.json`, `actions/read.json` and `targeted/losses.jsonl` in the main checkout (the per-condition means are planning's arithmetic on `losses.jsonl`); the rest is the experiment specialist's report.

**Goal:** find out whether the one turn-around sample of the first entry was a fluke, by a test of `train-v1`'s saved weights whose steps and reading rule were fixed before any loss on those steps (experiment PLAN amendment of 2026-12-10, PR #202).

**The lead's words:** in the experiment window, as the specialist reported: "merge 202" and "yes to rent" (the fuller version with the secondary measure), later "merge 207".

**Ran (the specialist's report):** `targeted-v1`, one Vast A100 SXM4 80 GB (instance 65172705, the quoted offer was gone, the lead's fallback rule gave the same host), created 22:04:33Z, destroyed 2026-12-11 02:55:43Z, 4.85 h, 7.04 USD by credit (quoted 6.0 to 8.5, at most about 9.9), credit 175.10 USD, no instance left. Departures: a missing folder for the poses copy; a lost upload marker that idled setup about 26 minutes (about 0.55 USD, the specialist's own error); two Mac tests fixed.

**Found:**
- **Primary, by the pre-written rule (`verified`):** on the decision set (544 steps, 34 episodes, 9 scenes: out of sight, |lateral| at least 45 degrees, the reference turns, M0's samples kept out) the action loss intact minus ears exchanged is -1.43e-4, 95 % scene-bootstrap interval [-2.86e-4, -1.52e-5]; without the most influential sample -1.05e-4 [-2.05e-4, -1.52e-5]; all nine leave-one-scene-out means are below 0 (the least negative, without scene 0383_840202, is -6.7e-5). The rule prints **step 5: "at decision steps the model uses the sound's direction (open loop, held-out scenes of our run, which the released model trained on)"**. Beside it: 7 of 9 scene means below 0; median -2.3e-5; 56.3 % of samples negative; the most influential sample is 26.4 % of the sum and is step 16 of the episode whose step 17 dominated M0.
- **Size (`verified`, planning's arithmetic):** mean action loss on the decision set 0.00331 intact, 0.00345 ears exchanged, 0.00337 audio off, 0.00335 level-and-phase zeroed, 0.00331 encoder stream zeroed: ears exchanged is about 4 % worse than intact. Intact minus audio off -6.3e-5 [-1.29e-4, -1.5e-6]; minus level-and-phase zeroed -4.7e-5 [-1.01e-4, 1.9e-5]; minus encoder stream zeroed -7.4e-6 [-2.2e-5, 2.1e-6].
- **Control set (208 steps, 9 scenes; line of sight, near the median plane, no turn; `verified`):** -7.3e-6 [-1.68e-5, -4.0e-7], and without its top sample the interval contains 0: step 3, "rests on one sample", no consequence. Means 0.00151 intact against 0.00152 exchanged.
- **Secondary (descriptive, no bar; sign check 468 of 474, readable; `verified`):** the sampled first action block turns toward the source's side on 0.879 of the decision steps with intact audio and 0.835 with the ears exchanged; paired difference 0.044 [0.018, 0.075].
- **What the instructions say (the specialist's lookup, on route A check 2's converted copy of the same parquet revision; the held-out episodes' own strings not read):** GN-Matrix's own instruction column, mostly "Go to the <object> in the <room>" or "Go to the <room> and get a <object>", some "Go to the <object>", some free-form lines that name neither.

**Planning's reading, told to the lead (`speculative` beyond the rule's printed sentence):** the one sample was not a fluke: the trained model uses the sound's direction where it should decide the turn, and not where it should not. The use is small: without the correct ears the model still turns toward the source's side on about 83 of 100 decision steps, which fits instructions that name the target and its room in scenes the released model trained on. M0's printed "null at this size" stands; this is a second, post hoc designed test with its own rule. M1's closed-loop bar (intact minus exchanged at least 0.15 on the first turn, development episodes in unseen scenes) is far above the 0.044 seen open loop on seen scenes; whether the use is larger in unseen scenes is not known.

**Decided:** nothing new by the lead in the planning window. By the PLAN amendment, step 5 is the one reading after which the closed-loop evaluation may be asked for; it is the lead's call.

**Recommended to the lead, not answered at this entry:** (1) have the experiment specialist quote the closed-loop evaluation of `train-v1` (planning's estimate about 38 USD, `speculative`), expecting a miss of the bars but wanting the unseen-scene answer, a full-scale run of the evaluation chain, and the "before" numbers; (2) in parallel, free, design the retraining: an instruction that does not give the goal away (the SoundSpaces AudioGoal and SAVi form, PR #199) and more training weight on decision steps (ours).

**PR:** #202 (the test's rules, selection and run sheet; fresh review, three must-fixes fixed) merged 6cde0c8 and #207 (results, ledger row, experiment LOG entry) merged bdf6c73, both by the experiment specialist on the lead's typed words. This entry, `PLAN.md` and the `README.md` status: direct.

**Not approved:** the closed-loop evaluation; any retraining; the two-track shape as the plan.

**Not verified:** the cost and the instance's destruction (the specialist's report); the instruction strings of our own training and held-out episodes.

**Next:** the lead's answer on (1) and (2). Then either a quote for the closed-loop evaluation, or the retraining design as a PLAN amendment by reviewed pull request with its own quote. Track B: size a second encoder and a check outside the simulator.

**Open questions:** does the use of the sound grow in unseen scenes; how the benchmark's success is counted when the instruction no longer names the goal; whether the retrained model is compared on the benchmark's instructions, the new one, or both; the yes or no on the two-track shape; the leftover reading sentence of 2026-12-08.

## 2026-12-10 [agent, lead, planning] (third entry, session close: the PI's reply read; he endorses the three steps and the venue is open; a precedent read on per-source output; the next training change proposed, not answered)
**Times are UTC (this entry covers 2026-12-11 05:00Z to 07:00Z).** Planning ran nothing and rented nothing. No Vast instance exists (the experiment specialist's reports of 2026-12-11 02:56Z and at the merge of PR #207).

**Goal:** take in the PI's reply and say what it changes.

**The lead's words** (planning window): "the PI also gave me this" (with one reply pasted); "you can view my slack dms with the PI right?"; "okay lets pause for today, i've been much more focused on the vis-lab research that i've just been letting u take th lead here which is ifne but tomorrow I want yout o walk me through the story and where we are so far with this lab".

**Found:**
- **The PI's reply (short summary only; the text is kept out of this repo, in the Arbor project folder as `pi-message-2026-12-10.md`; `verified` as read by planning in the Slack DM, read-only, on the lead's permission of 2026-12-05).** It is a thread of four replies under the lead's message of 2026-12-03 (the three-step plan and two questions). The PI says to go ahead with steps 1, 2 and 3 and to discuss next week; that step 2 (audio into the navigation model) sounds like a good idea; that finding and fixing the failure cases of step 3 (the target goes silent, a distractor sound, a similar sound) would be the significant contribution, with a method that has to be new; that for the encoder he suggests bringing in source separation so the output is structured per sound source, but "for now" the lead's own way; and that the venue is open (Interspeech for an audio contribution, a venue like NeurIPS if the work leans to world models), to be decided as the work progresses. He attached a slide file with his own idea (not opened by planning). So the plan's open PI questions on the navigation tests and on the venue are answered: the ladder of decision `004` stands, and 2027-02-09 is no longer a fixed target.
- **Precedent read on per-source output (the literature specialist, PR #208, fact-checked by a fresh reviewer, its report):** attaching per-source outputs to pretrained audio models is published in several forms, and one paper of 2026-11-21 (BiSA, arXiv 2611.29012) adapts MiDashengLM-Spatial itself for two overlapping speakers with a small add-on and no separator; the exact combination the PI names was not found (arXiv searches only). The published add-ons are small; a claim would need a LoRA-only baseline, a zero-audio check and a test with one more source than trained (the file's own list, `speculative`).

**Planning's reading, told to the lead (`speculative`):** the work is on the path the PI wants; the source-separation idea is a candidate for the fix of decision `004`'s part 4, not a change of direction. Step 3's tests only mean something once the model depends on the sound, and the decision-step test showed it does so only a little while the instruction names the goal.

**Recommended to the lead, not answered (he paused for the day):** hold the closed-loop evaluation of `train-v1` (its weights are kept); one retraining with one change, the instruction replaced by a fixed sentence that does not name the goal (the form of SoundSpaces AudioGoal and SAVi, PR #199; the wording would be ours), same recipe and steps from the released checkpoint, gated by the decision-step test, then the closed-loop evaluation of that model; planning's cost guess about 70 USD of the 175.10 USD credit (`speculative`, no quote). Earlier the same evening planning had recommended quoting `train-v1`'s closed-loop evaluation; the PI's reply (no fixed deadline) and the small size of the effect changed that.

**Decided:** nothing. **Not approved:** any rental, any retraining, the two-track shape of the first entry (now less pressing: the deadline it answered is not fixed).

**PR:** #208 (the literature specialist's) waits for the lead's "merge 208" in the literature window. This entry: direct. `PLAN.md` updated in the same commit ("For the PI" and Next item 3).

**Next:** tomorrow the lead wants a walk-through of the whole story and where the lab stands, in the planning window; then his answer on the retraining; "merge 208"; whether planning reads the PI's slide file; a reply to the PI with the day's two results (the lead writes it; planning may draft).

**Open questions:** how the benchmark's success is read once the instruction no longer names the goal; whether the retrained model is also evaluated on the benchmark's own instructions; which venue the lead wants to name to the PI; the leftover reading sentence of 2026-12-08.

## 2026-12-12 [agent, lead, planning] (the walk-through given; the lead's yes to one retraining with an instruction that does not name the goal; the PI's slide file read; PR #208 merged)
**Times are UTC (this entry covers 2026-12-12 04:45Z to 08:45Z).** Planning ran nothing and rented nothing. No Vast instance exists as far as planning knows (the experiment specialist's last report, 2026-12-11 02:56Z; planning cannot query Vast).

**Goal:** give the lead the promised walk-through of the direction so far, then take his answers.

**The lead's words** (planning window): "okay is the new day"; then, to planning's four numbered items (retrain with the "go to the sound" instruction; the PI's slide file; "merge 208"; a reply to the PI): "1. yes 2. its in downloads move it to eh appropariate folder 3. okay 4. sure give it to presentations i'll deal with it there".

**Decided:**
- **One retraining with one change (the lead, "1. yes").** The text instruction becomes a fixed sentence that does not name the goal object or room, at training and at inference time; same recipe, steps, start checkpoint and one seed as `train-v1`; gated by the decision-step test; then the closed-loop evaluation of that model. Why: the decision-step test of 2026-12-10 read that the trained model uses the sound's direction only weakly, and the instructions name the goal in scenes the released model trained on (second entry of 2026-12-10); the literature note of PR #199 gives the precedent (SoundSpaces AudioGoal: the sound is the only goal specification). `train-v1`'s closed-loop evaluation stays on hold, weights kept. The yes covers planning and quoting; it is not a rental OK.

**Did:**
- Sent the experiment specialist the direction above and asked for a PLAN amendment by reviewed pull request and a quote, with three points to settle or flag: the exact sentence and any episode filter; the comparison arms once the instruction no longer names the goal, including whether a matched run without audio is needed; which outcome numbers change meaning.
- Moved the PI's slide file from the lead's Downloads into the Arbor project folder (out of this repo) and read it (`verified` as read; summary in planning's words only). Four slides: the question answering idea of 2026-11-26 (per-object separation, then spatial, semantic and temporal tokens per object into a language model), plus two mechanisms for long recordings: feeding earlier object features back to the separator, and matching present to previous objects so a source keeps its identity. **Planning's reading (`inference`):** the two mechanisms line up with the navigation tests of decision `004` part 3 (a target that goes silent and returns, a distractor, a same-class sound), so the file is a candidate for part 4 (the fix); the PI's own note says to try the lead's way first. No plan change. One caution to raise with the PI (`speculative`): a separator whose output reaches the encoder as per-ear mel power would keep the phase loss measured in stop D.
- Asked the literature specialist for a precedent read on the two mechanisms (PR #208 did not cover them), for the PI meeting of 2026-12-18.
- Asked the presentations specialist to draft the lead's reply to the PI (the two results of 2026-12-10, the next step, BiSA, the venue line left for the lead). The lead sends it himself; no agent writes to Slack.
- PR #208 (the precedent read on separator blocks and per-source output) merged by the literature specialist on the lead's word, merge commit c82a419 (its report).

**Open with the lead:** the rental OK for the retraining, on the experiment specialist's quote, in that window; which venue he prefers (the PI asked); the leftover reading sentence of 2026-12-08.

**Next step:** read the experiment specialist's amendment PR when it is up (fresh reviewer, then merge by the lead's standing word in that window), bring the quote to the lead; bring the literature read and the draft reply before Friday 2026-12-18.

**Addendum, 2026-12-12 21:10Z [agent, lead, planning].** After the entry above: the literature specialist's precedent read on the PI's two mechanisms is PR #210 (reviewed, eight corrections applied, its report; open, waits for the lead's word): each mechanism is published on its own, the combination with stored position, class and time of several objects on a spatial audio language model was not found (arXiv only). The experiment specialist's amendment for the retraining (`train-fs1`) is PR #211 and its build PR #212, both reviewed. The lead's words in the planning window: "1. yes 2. yes 3. later" (the sentence "Go to the sound.", no episode filter, the matched no-audio run later, on its own quote), passed on by planning; then "merge 211, 212 and yes to the rental", which planning did not pass on (a rental waits for his words in the experiment window, and a passed-on merge word was refused on 2026-12-10); he typed them there. Per the experiment specialist's report of 21:05Z: #211 merged (0526942), #212 merged (88ec339), instance 65512158 created 2026-12-12T20:14:36Z (A100 SXM4 80 GB, 1.0422 USD/h billed, the fallback offer under the rental rule since the quoted one was gone), timed stop at 27 h, the instruction check passed on the machine. **One Vast instance exists: 65512158, about 1.04 USD per hour, the experiment specialist's to destroy.** Planning asked for a reviewed pull request for the run commit 24e089d (stop time and two test changes made after the reviewed build). The presentations specialist showed the lead a draft reply to the PI in its window (its report); not sent by any agent.

**Next step:** when the gate of `train-fs1` reads (expected about 2026-12-13 18:00Z), read the files, tell the lead in plain words, and only on reading 5 ask the experiment specialist for the closed-loop quote.

## 2026-12-14 [agent, lead, planning] (`train-fs1` finished and its gate reads 5; planning's check of the files and its cautions; the closed-loop evaluation `eval-fs1` rented on the lead's yes; one Vast instance exists)
**Times are UTC (this entry covers 2026-12-13 01:45Z to 2026-12-14 04:30Z).** Planning ran nothing on rented compute and rented nothing; it read the copied files on the Mac. **One Vast instance exists: 65764286 (`eval-fs1`), about 1.32 USD per hour, stop on the machine at 2026-12-16T06:07:48Z, the experiment specialist's to copy off and destroy** (its report of about 04:25Z; planning cannot query Vast).

**Goal:** read the gate of `train-fs1` against the raw files, tell the lead, and on reading 5 only, ask for the closed-loop quote.

**The lead's words:** planning window: "did it end up finishing?". Experiment window, as the experiment specialist reports them: a yes to restart the stopped instance for the copy-off, a second yes for a helper instance, then "yes to all" and "merge all of them" on its three questions (merges, the closed-loop rental, the copy-off option).

**What happened to the run (`verified` in `results/train-fs1/steps.log` and `endstep.log`, main checkout, unless marked):** training reached its last step 2026-12-13T14:28Z, M0 read 15:44Z, the decision-step losses and the secondary followed, WORK_DONE 20:07Z. No agent copied off inside the 2700 s grace, so the machine's own watcher stopped the instance at 20:52:40Z, before the timed stop. Per the experiment specialist's report: the first restart was refused (the GPU had been taken), a helper instance was rented on the lead's second yes, the queued start then fired, the results were copied straight from 65512158 (1.27 GB, 200 files), and both instances were destroyed; the recovery cost about 0.44 USD. This is the second run whose copy-off depended on someone being there (main-v1, 2026-12-05).

**Found (planning's own check of `results/train-fs1/`; every number below `verified`, recomputed or read this session):**
- `targeted/losses.jsonl` has the sha256 its `read.json` names (a13fff3a...a0c9); the means recomputed from it match `read.json`; `runs/train/model.safetensors` (1,252,389,288 bytes) has the sha256 of the manifest (61378d67...19da). The saved configuration carries `Go to the sound.` on all four transforms (check (ii), `steps.log`).
- **The gate (decision set, 544 steps, 34 episodes, 9 scenes; intact minus ears exchanged, action loss):** mean -0.000188, 95 % scene-bootstrap interval [-0.000294, -0.0000813]; without the most influential sample the upper end is -0.0000813; all 9 leave-one-scene-out means and all 9 per-scene means are below 0. **Reading 5: "at decision steps the model uses the sound's direction (open loop, held-out scenes of our run, which the released model trained on)".** Beside: median -0.0000161, share of negative samples 0.544, the largest sample 0.195 of the summed difference. As a share of the intact action loss on that set (0.00330): 5.7 %; `targeted-v1` on the same steps was -0.000143, 4.3 % (different instruction, reported beside, not compared with a bar).
- **Control set (208 steps):** 0.0000046 [-0.0000141, 0.0000220], reading 1, no consequence.
- **M0 (340 samples, 14 scenes; reported only for this model, amendment F4):** intact minus exchanged -0.0000912 [-0.000149, -0.0000232], below 0, 8 of 14 scenes agreeing in sign (`train-v1`: the interval contained 0).
- **Intact minus audio off contains 0 in both places:** decision set -0.0000445 [-0.0000916, 0.0000104]; M0 -0.0000249 [-0.0000723, 0.0000125].
- **Secondary (descriptive, no bar; sign check 468 of 474, readable):** the first action block turns toward the source's side on 0.868 of decision steps intact [0.832, 0.913] against 0.814 exchanged [0.763, 0.869], paired difference 0.053 [0.037, 0.074]; `targeted-v1`: 0.879 against 0.835, 0.044 [0.018, 0.075].

**Planning's reading, told to the lead (`speculative` beyond the printed reading):** the gate passes by the rule fixed before the run, so the closed-loop evaluation may be asked for. The fixed sentence changed the open-loop picture only a little: the direction effect is somewhat larger and steadier than `train-v1`'s and still small; with the audio off the action loss is not measurably worse, so open loop does not show that the sound carries the goal (amendment F3's second contrast); and the turn toward the source's side mostly survives exchanged ears, as before. Open loop the model is given the recorded path in scenes the released model trained on, which makes it easy to get by on the view; whether the sound gets the model to a target it cannot see is the closed-loop question. One seed: a go or no-go, not a finding.

**Did:**
- Asked the experiment specialist for the result files, ledger and LOG by reviewed pull request, the closed-loop build (the fixed sentence set in our server hook, check (v)) and its quote, and a proposal for copy-off with no agent awake. Its reports: PR #214 (`train-fs1` results; re-review clean), PR #215 (`eval-fs1` build; re-review clean, one wording commit after), PR #216 (a Mac job that pulls the results on a timer; four reviews), PR #217 (the run commit; **merged on the lead's word without its own review**), all merged, main at f619c8c.
- The quote planning passed to the lead with a recommendation of yes: 3 conditions x 300 episodes on `train-fs1`'s final weights, A100 SXM4 80 GB in Poland at 1.323 USD/h with disk, about 49 to 51 USD in the middle case, stop at 50 h, at most about 67.5 USD (hours `speculative`, from stope-v1's means). Higher than planning's earlier guess of about 32 USD: the rate is up, and failed episodes run to the step limit.
- **Rented by the experiment specialist on the lead's words in its window (its report):** instance 65764286, the fallback offer for the quoted one, created 2026-12-14T04:07:48Z, weights uploaded with a matching sha256, setup running at 04:25Z. One launch difference from the run sheet: a waiter on the machine starts the run when setup finishes.

**Decided (the lead, experiment window, per the experiment specialist):** the closed-loop evaluation of `train-fs1` runs now; copy-off by the Mac job (option (a)).

**Not verified by planning:** anything on the rented machines; the credit balance; the review of PR #217 (none).

**PR:** #213 to #217 (the experiment specialist's). This entry, with the `PLAN.md` and `README.md` status lines: direct (chore branch, local merge).

**Next step:** when `eval-fs1` reports (work expected between about 2026-12-15 12:00Z and 2026-12-16 04:00Z, `speculative`), check its report against the raw files in `results/eval-fs1/`, read M1 and M2 by the grid of 2026-12-08 with amendment F4's changed meanings, and tell the lead in plain words before the PI meeting of 2026-12-18. Ask for a review of #217's diff. The matched no-audio run stays "later", on its own quote.

**Open questions:** how to present a passing open-loop gate beside a null audio-off contrast to the PI; whether the Mac will be awake when the copy job needs it; "merge 210" (literature window); the reply to the PI and the venue.

**Addendum, 2026-12-14 21:15Z [agent, lead, planning].** After the entry above, `eval-fs1` did not run an episode. Per the experiment specialist's reports (05:18Z and about 05:45Z) and planning's own read of `results/eval-fs1/scenes_checked.json` (`verified`: 21 of the 300 development ids fail, in 17 of 241 scenes): setup and the instruction checks passed, then the scene check stopped the run at 05:03Z because 21 ids do not build Step 2's acoustic mesh and the run needed all 300 of S3-12 (7 ids "too many values to unpack", 14 ids "ear clipping failed"). The Mac copy job pulled the files unattended at 05:05Z and the instance 65764286 was destroyed at 05:18Z; invoice 3.049 USD (its report; PR #218, the ledger row and the experiment LOG entry, review clean, waits for the lead's word in its window). **No Vast instance exists** (its report). Its free Mac diagnosis: the 7 are scenes with curved walls stored as many-point lines, which our geometry code reads as two points; a scratch change that splits them builds 6 of the 7 and leaves every scene that builds today exactly unchanged (its comparison, not planning's); the Mac scene check gives the same 279 of 300. The dry run had used a made-up scene check that marked every scene as building, which is why this was not caught before the rental. **Decided (the lead, planning window; planning's question "Do you want the evaluation rerun on the 279 episodes that build today, with no code change?"; his words "279 is fine"):** the closed-loop evaluation of `train-fs1` is rerun on the 279 development ids that build with the code as trained with, the same ids in all three conditions, the 21 left out listed; no curved-wall fix now, no replacement ids, no change to the ear clipping. Planning's reasons, told to him: six more episodes would not change the reading, the evaluation then uses exactly the audio code of training, and replacements would use up later test scenes. Passed to the experiment specialist with a request for a PLAN amendment by reviewed pull request (a departure from S3-12, bars and grid unchanged, the interval arithmetic restated at 279), a pick that takes the frozen 279 list, a dry run with the real scene check, and a new quote. **Not approved:** the rerun's rental (his words in the experiment window, on the new quote).

**Next step:** review the amendment when it is up; bring the new quote to the lead; when the rerun reports, check it against the raw files and read M1 and M2 before the PI meeting of 2026-12-18 if it lands in time (a run of about a day and a half started after 2026-12-15 would end close to the meeting).

**Second addendum, 2026-12-15 03:20Z [agent, lead, planning].** Per the experiment specialist's reports: the PLAN amendment for the 279 (PR #219; planning read it and checked the list's sha256, 96d18eec...c3c1, 279 lines, `verified`), the run change (PR #220), the stopped run's record (PR #218) and the run commit (PR #221) are reviewed and merged (main e2ef251e); each episode's target box was checked on the Mac without a download (279 of 279 found; planning read its note). Planning confirmed one wording point the decision settles: the grid's sentences that say "at 300 episodes" are said with the number actually read. Planning recommended the Poland host of attempt 1 over a cheaper host whose host check was untested. **The lead's words in the experiment window, as reported: "merge all of em and yes". One Vast instance exists: 65941993, the `eval-fs1` rerun on the 279, about 1.32 USD per hour, created 2026-12-15T03:13:30Z, stop on the machine 2026-12-17T02:13:30Z, at most about 63.5 USD, the experiment specialist's to copy off (the Mac job) and destroy.** Also in the planning window: the lead asked what planning thinks of karpathy/autoresearch; planning read its README and program file and answered that it is automated tuning on a fast, free, single number and does not fit this direction's runs (no plan change).

**Next step:** when the rerun reports (work expected about 2026-12-16 12:00Z to 14:00Z, `speculative`), check the report against `results/eval-fs1-r2/`, read M1 and M2 and tell the lead before the PI meeting of 2026-12-18.

## 2026-12-16 [agent, lead, planning] (the `eval-fs1` rerun finished: M1 does not pass, M2 reads "not settled" against ears exchanged and "no gain of 5 points" against audio off; planning's check of the files; the instance is destroyed; a question about moving old results to an external disk answered)

**What ran.** The closed-loop evaluation of the `train-fs1` model on the 279 development ids (PLAN amendment 2026-12-14), three conditions on one model, inference seed 1140, the instruction fixed to "Go to the sound." (`verified` from `results/eval-fs1-r2/steps.log` and the Mac copy job's `pull.log`): the scene check built 279 of 279, the recheck passed 2026-12-15T04:53:13Z, intact ran 04:53:20Z to 16:14:04Z, ears exchanged to 2026-12-16T03:00:37Z, audio off to 13:15:35Z, each 279 of 279 finished with 0 audio problems and check (v) passed; WORK_DONE 13:15:36Z; the Mac job pulled at 13:19:12Z with its manifest check OK, unattended. As the experiment specialist reported (`recalled`, planning cannot query Vast): the instance 65941993 had stopped itself, was destroyed at 2026-12-16T18:51:55Z, the invoice is 47.285 USD (credit 145.497 to 98.212), no instance exists and the copy job is uninstalled.

**The reading (the experiment specialist's, PR #226, open, head 7dac62c4, its review pending when this was written; `results/eval-fs1-r2/read.json`).** Read on 279 episodes in 224 scenes, rule (b) drops nothing.
- **M1, the first turn** (208 eligible episodes, source at least 20 degrees off the median plane at frame 0, 174 scenes): toward the source's side intact 113 (0.543), ears exchanged 106 (0.510), audio off 107 (0.514); intact minus exchanged 0.034, scene bootstrap 95 % [0.005, 0.066]. Bar 0.15: **not passed.**
- **M2, success:** intact 40 of 279 (14.3 %), ears exchanged 37 (13.3 %), audio off 43 (15.4 %). Intact against ears exchanged: 18 against 15 discordant, +1.08 points, exact two-sided McNemar p 0.728, scene bootstrap [-2.88, +5.02] points: bar not passed, label **"not settled"** (the upper bound sits on the 5-point line; the seed is fixed by Part B). Intact against audio off: 16 against 19, -1.08 points, p 0.736, [-5.21, +2.95]: **"no gain of 5 points"**. Outcome 5 does not arise (nothing significant the wrong way).
- **Grid cell (2026-12-08, the owner's wording, said with the number read):** M1 does not pass, M2 "not settled": no sign at the first turn that the model uses the sound's direction; whether arrivals differ is not settled at 279 episodes. Outcome 4's bold sentence is not said on M2's account; its list of reasons applies.

**Planning's check (`verified`, run this session on the main checkout's `results/eval-fs1-r2/`).** `ids.txt` sha256 96d18eec...c3c1, the committed list. The three `rung1_episodes.jsonl` files' sha256 equal their `manifest.sha256` lines. Planning's own count script (not the specialist's code) gives the same successes (40, 37, 43), the same discordant pairs (18 and 15; 16 and 19) and the same exact p values. The PR's `src/evalfs1_read.py` at 7dac62c4, run by planning on the raw files, writes a file byte-identical to `read.json`. Planning's own M1 count from `stope_render_frames.jsonl` (lateral angle at frame 0) and `stope_client_frames.jsonl` (forward vectors, frames 0 to 8) gives the same 208 eligible and the same 113, 106 and 107. Not checked by planning: the sign convention that maps a positive net yaw to the positive lateral side (the reviewer's item); with the other sign the difference would be -0.034, and neither passes the bar.

**What planning saw beside the report (`verified` by its own count; post hoc, no bar, not a reading).**
- The first block's net yaw has the same sign in 176, 177 and 178 of the 208 eligible episodes (intact, exchanged, off), while the source is on that side in 99 of them: the first turn is close to one fixed habit whatever the sound says.
- 12 of the 208 eligible episodes start with acoustic line of sight; the rest start behind an obstacle, the case where the render diagnostic found the left/right cue weak and unstable (2026-12-05).
- Oracle success (the benchmark's own field) is 71, 62 and 59 of 279; intact against audio off 17 against 5 discordant, exact p 0.017; intact against ears exchanged 17 against 8, p 0.108. A lead: with the sound the model may pass near the target more often without ending there. It was not a pre-set measure and one of several fields looked at.
- Every episode but one ends by the stall rule ("distance_to_goal_unchanged").

**What it means (planning's reading).** In closed loop, at this size, there is no sign that the model uses the sound: its first turn does not follow the source's side by the plan's bar, and it reaches the target about as often with the sound, with the ears exchanged and with the audio off. With the fixed sentence nothing but the sound names the goal, so the arrivals it does make (about one episode in seven) are what the view alone gives (F4's reading of audio off). The open-loop gate's small effect (ears exchanged 5.7 % worse on the action loss at decision steps, `LOG.md` 2026-12-14) did not turn into behaviour that the two measures catch. It is not read as "spatial audio cannot help WNM-3D": one seed, a go or no-go; the reasons of outcome 4 stand (few steps and little data, weak cues behind obstacles, an encoder that sees level only, binned windows of a moving listener, adapter size, front/back weakness, overlap of the training pool with the released model's training data). By decision `004`'s ladder the next question, for the lead and the PI, is the fix step or a diagnosis before it; planning has not proposed one yet. The matched no-audio run has nothing to compare against now and stays unasked.

**Also this session.** The owner's workflow session asked planning before moving experiment results to an external disk (/Volumes/Lexar, exFAT). Planning's answer: move only `2026-12-01-scored-run-10s/results/scored-v1/gen` and `2026-12-03-encoder-check/results/main-v1/r4` and `main-v1/features` (about 21.5 GB), leave a symlink at each old path, verify against each run's `manifest.sha256`, delete nothing, and leave `2026-12-05-audio-into-wnm3d` (the only copies of the trained weights) alone until after 2026-12-18. The experiment specialist has no objection. Nothing had moved when this was written; the LOG line for the move is planning's to add when the workflow session reports.

**Open with the lead.** "merge 226" in the experiment window once its review is clean; what to tell the PI on 2026-12-18 and what follows Step 3; still from before: "merge 210" in the literature window, the PI reply and venue, the two cautions on the PI's separator idea, the leftover reading sentence of 2026-12-08.

**Next step:** when the experiment specialist reports PR #226's review, read its findings; give the presentations specialist the reading for the lead's update of 2026-12-18; draft for the lead the options after Step 3 (fix or diagnose), with what each costs.

**Addendum, 2026-12-16 19:05Z [agent, lead, planning].** PR #226's review reads clean at head 1809ffb7 (`verified`: the comment's first line on GitHub; `read.json` at that head has the sha256 of the file planning checked, d3326b37...4a4e, and the scoring script is unchanged from 7dac62c4). The reviewer's sign check, as the experiment LOG records it, settles the item planning had not checked: where the first block's net yaw exceeds 10 degrees the source's azimuth moved the opposite way in 213 episodes and the same way in 43, so a positive net yaw is a turn toward the positive lateral side. The reviewer's note, reported and not read: M1's difference interval just excludes 0, far below the bar. **PR #226 is merged on the lead's word in the experiment window ("yeah merge them"), merge commit c8ce4e38** (`verified` on GitHub). The presentations specialist wrote paste-ready lines for the lead's PI update (`writing/figures/week-2026-12-17/pi-update-2026-12-18-closed-loop-DRAFT.md`, local, not committed; the deck is unchanged and waits on the lead's OK in its window). Flagged by the experiment specialist for planning, not decided: the run folders' own `.gitignore` (stop E's init-run allow-list) un-ignores files that hold episode ids, so files there are added by name only. No Vast instance exists.

**Second addendum, 2026-12-16 21:00Z [agent, lead, planning] (a free post hoc check on the evaluation's own files: with acoustic line of sight the turn does not follow the sound's side more with correct ears; PR #227, review clean, not merged when written).** The lead, asked in the planning window whether planning should plan a free check before the PI meeting (for him Thursday 2026-12-17 PST) and whether removing the Mac copies of the folders moved to the external disk is fine, answered "yes both are fine"; he then asked for a recap of the week (given in chat) and said "give it to presentations to update the slides" (passed on; the presentations specialist asks him for the OK in its own window, a passed-on word does not count there). Planning sent the experiment specialist the question (is the closed-loop null because the cue is not usable behind obstacles, or because the model ignores a usable cue) and the proposed measure (M1's form at every policy query, split by acoustic line of sight at the query), with the rules to be written before any number.

**What the experiment specialist did (PR #227, head 4353b52d; `verified` on GitHub: review comments "findings" at ca22710d and "clean" at 4353b52d).** A PLAN amendment "2026-12-16: post hoc check" (post hoc, descriptive, no bar, M1 and M2 unchanged; a too-few line of 100 eligible queries and 30 scenes per condition; five outcome sentences; the limits), then `src/evalfs1_query_turns.py`, tests and `results/eval-fs1-r2/query_turns.json`. The commit record has the amendment (fef35a57, 20:54:47Z) before the result commit (ca22710d, 20:56:09Z), 82 seconds apart; planning can verify the order, not what was computed before the amendment was written.

**The numbers (`verified`: planning's own script on the raw files reproduces every count below; `query_turns.json` in the main checkout has the sha256 of the PR's file, a363de2d...e153).** Eligible queries (|lateral| at least 20 degrees at the query frame), share whose following block turns toward the source's side:
- **With acoustic line of sight:** intact 169 of 336 (0.503, 48 scenes), ears exchanged 128 of 269 (0.476, 40 scenes), audio off 166 of 315 (0.527, 42 scenes). Intact minus exchanged +0.027, scene bootstrap [-0.096, +0.149]; intact minus off -0.024 [-0.133, +0.086]. **Outcome 2 by the amendment: with line of sight the turn does not follow the sound's side more with correct ears than exchanged; the model does not use a cue that is usable there.** The interval is wide: no effect shown, a moderate one not ruled out.
- **Without line of sight:** intact 1371 of 2946 (0.465), exchanged 1380 of 2835 (0.487), off 1281 of 2648 (0.484); intact minus exchanged -0.021 [-0.051, +0.009].
- **Secondary (blocks with |net yaw| at least 15 degrees).** With line of sight 32 of 74, 20 of 55, 30 of 70: too few to read. Without line of sight, reported and not read: intact 401 of 745 (0.538 [0.501, 0.575]), exchanged 334 of 691 (0.483), off 277 of 576 (0.481); intact minus exchanged +0.055 [+0.018, +0.093], intact minus off +0.057 [+0.013, +0.101].

**Planning's reading (`speculative` beyond the outcome sentence).** The closed-loop null is not explained by the weak cue behind obstacles alone: where the cue should be usable the model's turns sit at a coin flip against the source's side in all three conditions. The secondary's small tilt on real turns behind obstacles agrees in size and sign with the open-loop effect (ears exchanged about 5.7 % worse on the action loss): the model takes in a little of the direction and it is far from steering the walk. So the fix step, if the lead and the PI choose one, should aim at how the model learns to act on the sound (the training signal at decision steps, the amount of training, or a task where the sound decides the turn more often), before the audio front end; the PI's separator idea works on the front end. Limits as the amendment lists them: nothing is paired after the first query, line-of-sight queries are selected by the model's own path and come from 40 to 48 scenes, the target may be in view with line of sight, one seed.

**Open with the lead:** "merge 227" in the experiment window; the deck OK in the presentations window. **Next step:** as the entry above, plus: write the options after Step 3 with this check's reading in them.

**Third addendum, 2026-12-16 21:05Z [agent, lead, planning] (three finished result folders now live on an external disk).** On the owner's yes in its own window, the owner's workflow session moved three folders of raw results off the Mac to the external disk "Lexar" (exFAT) and left a symlink at each old path in the main checkout (as it reported; planning checked the links, the file counts through them and a sample of checksums, `verified`):
- `experiments/2026-12-01-scored-run-10s/results/scored-v1/gen` -> `/Volumes/Lexar/research/hear-lab/experiments/2026-12-01-scored-run-10s/results/scored-v1/gen` (2,526 files; its report: 2,526 of 2,526 manifest entries OK; planning's sample 12 of 12 OK).
- `experiments/2026-12-03-encoder-check/results/main-v1/r4` -> `/Volumes/Lexar/research/hear-lab/experiments/2026-12-03-encoder-check/results/main-v1/r4` (1,811 files).
- `experiments/2026-12-03-encoder-check/results/main-v1/features` -> `/Volumes/Lexar/research/hear-lab/experiments/2026-12-03-encoder-check/results/main-v1/features` (11,482 files).
For the two `main-v1` folders every manifest entry that is present checks OK (its report; planning's sample: 11 present, all OK, none differing); the entries that are absent (720 under `r4/gen/clips`, 33,834 under `features/`) were never copied off the rental of 2026-12-05 by design (`experiments/2026-12-03-encoder-check/LOG.md` 2026-12-05, "Copy-off (2j)") and exist nowhere. **The external disk is now the only copy of these three folders, and the paths resolve only while it is mounted at /Volumes/Lexar.** Each run's `manifest.sha256` and small files stay on the Mac; nothing was deleted from the record; nothing under `2026-12-05-audio-into-wnm3d` was touched (its `results/train-fs1` and `results/train-v1` hold the only copies of the trained weights). The Mac's free space went from 48 to 72 GiB.

**Fourth addendum, 2026-12-16 21:10Z [agent, lead, planning].** PR #227 (the post hoc per-query check) is merged on the lead's word in the experiment window ("merge 227"), at the reviewed head 4353b52d, merge commit faa5c74b (`verified` on GitHub). No Vast instance exists (the experiment specialist's report). Open with the lead: the deck OK in the presentations window; what follows Step 3, after the PI meeting.

**Next step:** after the PI meeting (Thursday 2026-12-17 PST), record what the PI said; write the options after Step 3 with the per-query check's reading in them and what each costs (credit about 98 USD).

## 2026-12-18 [agent, lead, planning] (the PI meeting held; the PI's Slack message read: finish the go/no-go, then the three-version comparison, three candidate extensions; the deck is 60 slides; nothing decided)
**Goal:** record what the PI said after the meeting and what it means for the options after Step 3.

**Did:**
- Deck (presentations specialist, on the lead's words in its window, 2026-12-17): now 60 slides; slides 53 to 60 are the week's section with charts drawn from `results/train-fs1/targeted` and `results/eval-fs1-r2`. It recounted the run files and matched planning's counts. One count settled by planning's recount (`verified`, 208 eligible episodes, net heading change over frames 0 to 8): a positive heading change in 176 (intact), 177 (ears exchanged) and 178 (audio off) of 208, each condition taken alone; the same sign in all three conditions in 197 of 208 (171 positive in all three, 26 negative in all three, 11 differ). Planning's earlier "about 177 of 208" is the per-condition count, not an agreement count.
- The PI meeting was held on 2026-12-17 at about 20:00 PST (2026-12-18 13:00 KST). The lead: "meeting went okay". Planning was not in it and has no notes from it.
- Read the PI's Slack DM of 2026-12-17 20:34 PST and its one thread reply (read-only, on the lead's ask). The full text is kept out of this repo with the PI's other material. In our own words: (a) run the planned LoRA go/no-go first; (b) the top priority after it is a clean controlled comparison of no audio, one channel and two channels (planning reads this as the navigation plan's Step 4, the three-version comparison of decision `001`; the PI's names for the stages are not this repo's, so this reading is `speculative`); (c) attaching the encoder's outputs to WNM-3D alone is light as a method for a paper, and he names three candidate extensions to choose among once the comparison shows where gains and failures are: placing the audio cues in the model's 3D frame, using the agent's own motion and memory over time, or an auxiliary prediction objective with a gate on how much to trust the audio; (d) in the thread: he prefers the world action model track to the language-model track.

**Planning's reading (`speculative` unless marked):**
- The message is worded as if the go/no-go is still to run. It has been run: `train-v1`, `train-fs1` and the `eval-fs1` rerun (`verified`, entries of 2026-12-12 to 2026-12-16), and in closed loop it shows no sign the model uses the sound. Whether the PI took that in at the meeting is not known to planning; the lead was there.
- By this plan's own rule the first training is "a go or no-go for Step 4". With the present recipe the three versions would most likely arrive about equally often, because the two-ear model already arrives as often as the view alone gives. The comparison is informative only after a recipe that passes the closed-loop bars, or as a deliberate "no difference" result.
- The PI's third extension (teach the model what the sound will do after its next action) and his first (audio in the 3D frame) both act where the per-query check of 2026-12-16 points: how the model learns to act on the sound, not the audio front end. His second needs a model that uses the sound at all first.
- Cost from `compute/vastai-rentals.csv` (`verified` rows): `train-v1` 25.23 USD, `train-fs1` 26.48 USD, the `eval-fs1` rerun (three conditions, 279 episodes) 47.29 USD; credit about 98.2 USD. Two more trainings (no audio, one channel) and their closed-loop runs would take most of what is left (planning's rough sum, about 85 USD, not a quote).

**Decided:** nothing. No rental exists or is asked for (the experiment specialist's report of 2026-12-16; planning cannot query Vast).

**Open with the lead:** whether the PI saw the closed-loop result as a "no-go"; whether to reply to the PI that the go/no-go is done and ask if he wants the three-version comparison run anyway or one extension tried first; a precedent read by the literature specialist on the three extensions before choosing. Unchanged: "merge 210", the venue preference, the permission rule, the two-track shape (the PI's thread reply bears on it), the leftover reading sentence of 2026-12-08.

**Addendum, 2026-12-19 08:05Z [agent, lead, planning].** The lead answered in the planning window: there is a language barrier with the PI; he asked what the next step is whatever the PI understood, and said yes to the precedent read ("yeah, have hear literature do that"). Planning sent the literature specialist the direction for one precedent read on the PI's three extensions: the closest published work for each, whether the policy was shown to use the audio, what would be new on a world action model, and what fits this project's size; a survey note by its usual pull request flow. Planning's recommendation for the next step, given in chat and not yet answered: (1) one free check on the Mac: whether the A* reference paths the model imitates turn toward the sound's side on the evaluation and training episodes, and whether the model's turns follow those paths (not found in this experiment's PLAN or LOG as already done; the experiment specialist confirms); (2) then one retraining with one change chosen from that check and the precedent read, its rule written before the run; from the ledger one training (25.23 and 26.48 USD) plus one closed-loop run of three conditions (47.29 USD) is about 73 USD of the about 98.2 USD credit, so the credit covers about one try (planning's sum, not a quote); (3) the three-version comparison waits for a recipe that passes the closed-loop bars and for more credit. Nothing is sent to the experiment specialist; nothing is rented.

**Second addendum, 2026-12-19 08:15Z [agent, lead, planning].** The lead's answer: "let's wait for the literature, and then when we decide what we want to change in the training, run that by me so we can I can think about it." The free reference-path check is not approved and is not sent. A short reply to the PI was drafted in chat for the lead to send (the go/no-go is done and reads as no-go; a fix before the three-version comparison; the credit covers about one more training and evaluation); whether he sent it is not known to planning.

**Third addendum, 2026-12-19 08:25Z [agent, lead, planning].** The literature specialist reported DONE: PR #234, one survey note (`literature/survey/2026-12-19-three-extensions-audio-3d-frame-motion-memory-aux-gate.md`, 38 papers read in full text), three review rounds, the last "clean" at 5b8507979ac16617c7ddb59158ae409f8dd9965e (`verified` by planning on GitHub: head and first lines of the three review comments). It waits for the lead's "merge 234" in the literature window. Its findings, as the note states them: none of the three extensions is published on a world action model; nearly no paper exchanges the ears or removes the audio of the trained policy; an extra output that predicts the sound's direction is the smallest change to this recipe and the best-supported family, with single-run gains in reinforcement-learning navigation that range from none to large, and the form that forecasts the change after the next action was not found in any policy; ListenVLA (arXiv 2610.16313) reports that a pairing loss raised mean success from 38.25 to 66.25 on a pretrained imitation model whose audio version otherwise ignored the sound (`verified` by planning in the paper's full text, Table III and section IV-C; monaural manipulation, 100,000 updates, not this project's size); motion and memory has the weakest evidence. Planning's proposal to the lead (`speculative`, given in chat, not answered): one retraining whose single change is an extra training output for where the sound is now and where it will be after the next actions, labels from the simulator; the alternative is a pairing loss, which needs pairs of samples with the same view, a different sound and a different action that this data may not have; planning again recommends the free reference-path check first, extended to count such pairs, because its result chooses between the two.

**Fourth addendum, 2026-12-20 06:35Z [agent, lead, planning].** The lead's answers in the planning window (2026-12-19 about 22:15 PST): he asked for the proposed change to be explained again (done in chat; no yes or no to it yet); on the free reference-path check, "sure go for it once we decide on the training change", so it is approved but is not sent before the change is decided (planning told him it is most useful before the choice and sends it earlier only on his word); on the drafted note to the PI, "no lets not send this", so no reply about the no-go reading goes to the PI; and he asked planning to pass on the two literature merges. The literature specialist did not accept the passed-on words and merged only after the lead typed "merge both" in its window: PR #234 at its reviewed head 5b850797, merge commit f4548a5a7b4ed169ed8957982c4ea68231c2d18e, and PR #210 at head 6fe7bdd0, merge commit 1cfca55e43bc15a2f3e02acb67d618979b5e5667 (`verified` on GitHub: both MERGED with these merge commits). PR #210's review comment is in the older format of 2026-12-12 (eight corrections applied), without the first-line report. No rental exists or is asked for.

**Next step:** the lead's yes or no on the proposed training change (an extra training output for where the sound is now and after the next actions); then the free reference-path check goes to the experiment specialist and planning writes the plan for the one retraining for his approval, with a price, before any rental.

## 2026-12-21 [agent, lead, planning] (the lead's yes to the fix step: one retraining with an auxiliary sound-direction output; the free reference-path check and the plan for it sent to the experiment specialist; nothing rented)
**Goal:** act on the lead's answer about what follows Step 3.

**Did:**
- The lead, in the planning window on 2026-12-20 PST, on the change planning had proposed and explained twice: "yes i like those changes". The change: during training the model is also graded on which direction the sound comes from now and which direction it will come from after the action block it is predicting, with labels from the simulator; nothing else about `train-fs1`'s recipe changes. It is the PI's third extension; per the precedent read (PR #234, merged) an output that predicts the sound's direction is the best-supported of the three families, and the after-the-action form was not found in any paper, so that part is ours (`speculative` that it helps: the published gains are single runs from none to large, in reinforcement-learning navigation, not at this size).
- Sent the experiment specialist the direction (2026-12-21 01:18Z), with the lead's words. Task 1, free, on the Mac, rules written before any number, by pull request and fresh review: whether the A* reference paths turn toward the sound's side on the 279 evaluation ids and the training episodes, whether the model's first turn in `results/eval-fs1-r2` follows the reference path, and how many pairs of training samples share nearly the same view with the source on opposite sides (for the pairing-loss alternative, ListenVLA, arXiv 2610.16313). The lead had approved this check on 2026-12-19 for the time after the change was decided ("sure go for it once we decide on the training change"). Task 2, after task 1 reads: a PLAN amendment and a quote for the one retraining, with the decision-step gate and the closed-loop M1 and M2 on the same 279 ids and bars as before, plus one new diagnostic (the auxiliary output's accuracy with intact audio, ears exchanged and audio off) so that "knows where the sound is but does not act on it" can be told apart from "never learned it".

**Decided (the lead):** the fix step is one retraining with the auxiliary output. No note about the no-go reading goes to the PI for now. The PI's three-version comparison waits for a recipe that passes the closed-loop bars and for more credit (planning's recommendation, not objected to; not a separate decision of the lead's).

**Not decided:** the design of the auxiliary output (the experiment specialist proposes it in the amendment); the rental (the lead's yes in the experiment window on a quote). If task 1 shows the reference paths turn toward the sound about as rarely as the model does, planning takes that to the lead before the plan is final.

**Compute:** no instance exists by the experiment specialist's report of 2026-12-16; planning cannot query Vast. Credit about 98.2 USD; the last training cost 26.48 USD and the last closed-loop run 47.29 USD (`compute/vastai-rentals.csv`).

**Addendum, 2026-12-21 02:00Z [agent, lead, planning].** Task 1 is done: PR #236 (the experiment specialist's; post hoc and descriptive, no bar), review "clean" at b067049456951271cb58e27eee00b65ce535bd6e, waits for the lead's "merge 236" in the experiment window. The two public GN-Matrix files it needed (revision 50a68253) were downloaded only after the lead typed the OK in the experiment window; a passed-on OK was refused.
- Its result (`results/teacher-turns-v1/teacher_turns.json`): on the 208 eligible evaluation ids the reference path's first turn goes toward the sound's side in 149 (0.72, scene interval [0.65, 0.78]) against the model's 113, 106 and 107; teacher minus model +0.17 [0.09, 0.26] for intact audio, +0.21 for ears exchanged, +0.20 for audio off. Over every reference step of those ids 0.79. On `train-fs1`'s 377 training ids: 155 of 217 at the first block (0.71), and per sample 0.86 with acoustic line of sight and 0.82 without. The model's first turn has the reference path's sign in 168, 162 and 163 of 279 (chance agreement 0.50), about the same in every condition. The model turns left first in about 86 % of episodes in every condition; the reference path does in 51 %. Pairs a pairing loss could use (0.3 m, 15 degrees, opposite sides, opposite reference turns): 134 pairs from 96 samples in 7 scenes, read by the pre-written label as "few usable pairs exist".
- Planning's check (`verified`, this session): the PR's script rerun on the main checkout's results gives a file byte-identical to the committed one (sha256 ed10e72d…c8548). An independent recount that does not use the PR's teacher code (the bearing of the parquet path at 0.6, 1.2 and 2.0 m of arc length against the start heading) gives 145, 161 and 173 of 208 toward the sound's side (0.70, 0.77, 0.83), in line with the PR's 0.72 by turn and 0.81 by first-move bearing; the goal point's side equals the rendered source's side in 208 of 208; the model's left-first counts equal planning's of 2026-12-17 (176, 177, 178 of 208). Order of commits: the amendment (01:27:12Z) before the code (01:30:03Z) and the result (01:48:47Z); the training-side numbers reached planning about three minutes after the amendment commit, so planning can verify the order, not what was computed before the amendment was written.
- Planning's reading (`speculative`): imitating these paths can teach "turn toward the sound", and the model has not learned it, so the approved change (the auxiliary output) stands and the pairing loss would need new data. The left-first habit is new and unexplained; planning asked the experiment specialist to find, from files already held, whether it is the released model's, the open-loop predictions' or only the closed-loop first block's, and whether M1 at the first turn needs a companion measure, written into the amendment before any run.

**Second addendum, 2026-12-21 02:10Z [agent, lead, planning]: a caveat on every closed-loop audio reading so far.** While answering the left-habit question the experiment specialist read the experiment PLAN's S3-1 check, written before any training and not read in PR #226 (nor in planning's check of 2026-12-16: a miss by both). Planning recounted it from the raw files (`verified`, this session; `../2026-11-21-rung1-wnm3d-baseline/results/main/runs/main/rung1_episodes.jsonl` against `results/eval-fs1-r2`, the 279 ids): the released model (Step 1) succeeds in 155 of 279 (0.556); `train-fs1` in 40 (intact), 37 (ears exchanged) and 43 (audio off). Audio off against released: 120 episodes only the released model reaches, 8 only ours, exact two-sided McNemar p 9.0e-27, 40.1 points lower. By S3-1's rule this reads "the fine-tune degraded the policy", and every audio reading is reported with that caveat. Also `verified`: all of `train-fs1`'s episodes but one end by "distance_to_goal_unchanged", while the released model ends 162 of the 279 by "chunk_low_translation"; mean path length 6.7 to 7.9 m against 10.6 m.
- The experiment specialist's frame counts (its report, not yet reviewed or recounted by planning): in closed loop `train-fs1` stands still on 54 % of frames (the released model 33 to 35 % on stop E's 10 episodes), turns left on 82 % of frames (54 %), and moves 0.08 m a frame when it moves (0.15 m). The left habit is absent open loop (262 of 544 held-out samples predicted left, the teacher 262) and present in every closed-loop block and condition.
- A confound planning asked to be stated beside the rule's sentence: S3-1 was written when the instruction named the goal; `train-fs1`'s instruction is "Go to the sound.", so if the sound is unused the policy is not told where the goal is, while the released model was. The 40 points therefore mix "the fine-tune degraded driving" with "this policy is not told the goal" (`speculative` how much each).
- What it means (planning's reading): the result of 2026-12-16, "in closed loop there is no sign at this size that the model uses the sound", stands as a count but could not have come out otherwise on a policy that barely drives; it is not evidence about whether the sound's direction can be used. The reference-path check (first addendum) is not touched by this.
- Direction given: the retraining plan (task 2) is paused. First, free, from code and saved files: why closed-loop driving is degraded (open loop against closed loop, the closed-loop inputs against training, the recipe candidates ranked), and a small pull request recording the S3-1 reading and the caveat in the experiment README; then what the free evidence cannot settle and the smallest paid run that would (planning's candidate: `train-v1`, trained with the goal-naming instructions and never run closed loop, against Step 1 on the 279 ids, which is S3-1 as written without the confound), not prepared. The presentations specialist was told of the caveat (no deck change asked). Nothing is rented.

**Third addendum, 2026-12-21 02:15Z [agent, lead, planning]: the closed-loop evaluation `eval-fs1-r2` decoded the actions with the wrong statistics; its readings are void until rerun.** The experiment specialist's interim finding from the code read (its PR follows): the closed-loop server was started with `--model-path checkpoints/wnm_3d_stage3_release`, the inference policy takes its un-normalisation statistics from that folder's metadata, and the hook that loads the trained weights never replaces them; the trainer had recomputed the statistics on the 377 training episodes. The release's range for dx is [-0.656, 1.497] against the run's [-0.410, 0.613], for dyaw [-1.105, 1.276] against [-0.868, 0.820] (the release's numbers are its report; the run's are `verified` by planning in `results/train-fs1/runs/train/experiment_cfg/metadata.json`).
- Planning's check (`verified`, this session): `server_argv.txt` of the intact run holds that model path; with the quoted ranges the decode formula gives 0.052 m forward and +1.7 degrees for a zero action and about 0.35 m for a 0.142 m step (planning's arithmetic); planning's recount of the intact run's frames gives a median first step of 0.352 m, stillness on 0.542 of frames, left on 0.823, mean yaw +1.372 degrees per frame. The mismatch predicts the oversized steps, the left drift, the stalls and that the model cannot end an episode by stopping.
- What is void until rerun: M1 and M2 of 2026-12-16 (PR #226), the per-query check (PR #227), the gap to the released model (second addendum; the S3-1 rule and the goal confound stay to be read on a correct run), and the model-side parts of PR #236. What stands: the open-loop results (M0, the decision-step gate of `train-fs1`, which used the run's own statistics) and PR #236's teacher side and pair count. **Whether `train-fs1` uses the sound in closed loop is not known.** The sentence "in closed loop there is no sign at this size that the model uses the sound" in the entries of 2026-12-16 to 2026-12-21 and in what the lead showed the PI on 2026-12-17 rests on the mis-decoded run. This was missed by the build's reviews of 2026-12-14, by the experiment specialist and by planning's check of 2026-12-16 (planning noted that every episode but one ended by stall and did not follow it up).
- Direction given: a pull request recording the caveat (and adding it to PR #236 before its merge); the fix by its own pull request and review, with an audit of everything else inference takes from the release folder, a test that fails on a mismatch and a free check on the Mac; then two quotes for the lead in the experiment window: a plumbing check of about 10 ids (a few USD), then the 279 ids in three conditions with the same ids, seed and reading rules (about 45 USD, from `eval-fs1-r2`'s timing; the specialist's estimate, not a quote). The retraining with the auxiliary output stays paused: whether a fix is needed is now unknown. Credit about 98.2 USD; after the rerun about 48 USD would remain (planning's arithmetic), enough for one training (about 26 USD) and not for a training plus its closed-loop run (about 73 USD).

**Correction to the second addendum, 2026-12-21 02:20Z [agent, lead, planning].** The second addendum says that by S3-1's rule the comparison with the released model reads "the fine-tune degraded the policy" and that the check was missed in PR #226 and in planning's check. Both statements are wrong. The experiment PLAN's amendment of 2026-12-12 ("one retraining with a fixed instruction"), F4, second bullet, dropped the check for this model before the run: "S3-1's degradation check is dropped for this model", because with an instruction that names nothing, audio off is expected far below the released model by design; it adds that `train-v1` (same recipe, named goal) remains the model that check fits (`verified` by planning in the experiment `PLAN.md` on origin/main). So for `train-fs1` the counts (155 against 40, 37 and 43 of 279) are descriptive only, no reading is printed from them, and nothing was missed on 2026-12-16 on that point. The error was the experiment specialist's (it quoted S3-1 without the later amendment) and planning's (it recorded the reading without reading the amendments). The counts themselves and the third addendum (the decode mismatch, which voids `eval-fs1-r2`'s closed-loop readings until a rerun) are not changed by this. A closed-loop run of `train-v1` would also need the decode fix first: it has the same recomputed statistics.

**Fourth addendum, 2026-12-22 01:25Z [agent, lead, planning].** The records are merged on the lead's word in the experiment window ("merge all those"): PR #237 (the decode finding, what is void and what stands, S3-1 as dropped by F4; reviewed clean at 4961bbd4; planning reran `src/closedloop_decode_check.py` and got the committed file byte for byte, sha256 135c1d15…8c1e) as merge commit f8c1e2f7a9f295af9c680c8db069e05776ac5e9b, and PR #236 (the reference-path check with the caveat that withdraws its model side; reviewed clean at 8ef029a7) as merge commit 69b005d913d16bc11450a7081fc496a1dad2bdd4, after the specialist merged main into the branch to resolve a conflict with #237 (`verified` on GitHub; the merge adds lines only in the six files of #236 and `teacher_turns.json` on main has the reviewed sha256 ed10e72d…c8548). The fix is PR #238 (open, head 622b72a8): the server's metadata readers get the trained run's metadata pinned by sha256, and a plumbing gate is added to the run sheet; a second review found that the strict comparison of configurations would refuse the rerun on the rented machine because asset paths differ between the release and the trained run, so accepted pairs must be added. That needs three small files of the release (about 24 KB, Hugging Face revision 5b8c08dd), and the download waits for the lead's word in the experiment window, not given yet. No instance exists (the specialist's report). Not recounted by planning: PR #238's tests and its audit (planning checks it when it is reported ready).

**Fifth addendum, 2026-12-22 05:10Z [agent, lead, planning].** The lead gave the download word in the experiment window; the release's `conf.yaml`, `metadata.json` and `config.json` (Hugging Face revision 5b8c08dd) are in the gitignored `results/wnm3d-release-5b8c08dd/` (the specialist's report; planning read the files there, sha256 2a0e0e1e…, 623f9ce0…, d84fcf0a…). PR #238 moved to head 3a2201d75c69943dfe0f7403a1d01481b6743dfe: six accepted asset-path pairs, a pin for `wnm_3d_common.py`, the audit table filled from the real files. Reviews at that head: "findings" (two nits, the earlier blocker resolved) and "clean" (codex, verdict only). Planning's check at that head, all `verified` this session in a scratch worktree: the unit tests give 427 OK, 1 skipped; `stope_ckpt.py compare` against the real release files prints "PASSED: 0 differing, 6 accepted asset paths, 0 ignored, 24 metadata leaves differ" (18 action statistics and 6 modality fields); `closedloop_plumbing.py` on eval-fs1-r2's intact pass fails all three rules (median first step 0.352 m, left share 0.823, no self-stops) and on stop E's released-model pass of 10 ids gives 0.156 m, 0.553 and 7 of 10 self-stops (failing only on the checkpoint file that pass never wrote). One must-fix sent back: `src/closedloop_decode_fixcheck.py` crashes at the head (line 91 meets the accepted-paths list that `trained_files` has returned since 622b72a8; no test calls its `run`), so the Mac check cannot be rerun there; with that line changed in a scratch copy the output equals the committed `decode_fix_check.json` in every field but the command (median step 0.1421 m fixed, 0.1428 m reference paths, 0.3451 m with the release's statistics). The server path is not touched by this. Planning also asked that the PLAN amendment say whether the plumbing check and the 279-id passes are one rental with a gate or two, what a plumbing fail costs in each shape, and what happens to the machine on a fail. No instance exists (the specialist's report).

**Sixth addendum, 2026-12-22 19:55Z [agent, lead, planning].** The must-fix landed as two commits (the one line in `run`, a test `FixCheckRun` that calls it, and a moved decorator put back); review first line at head 385868a7f1286178a31105d5cce6b618cb50c518 "clean". Planning's rerun at that head (`verified`): unit tests 428 OK, 1 skipped; `closedloop_decode_fixcheck.py` runs and equals the committed `decode_fix_check.json` in every field but the command. PR #238 is merged on the lead's word in the experiment window ("sure merge") as merge commit b86a5cc2054b4ed4846e21609eb0dc44ce0e6ec2 (`verified` on GitHub and on main). The fix is code and a run sheet only: nothing has been rerun, eval-fs1-r2's closed-loop readings stay void, and whether train-fs1 uses the sound in closed loop is still not known. No instance exists (the specialist's `vastai show instances`, its report).

**Seventh addendum, 2026-12-23 00:35Z [agent, lead, planning].** The specialist had not started the rerun's amendment after the merge (its own report; it waited on nobody) and wrote it on planning's status ask: PR #239, head 0778f1576b3677731ccd9b7a6eb591c6ccad6c16, reviews "findings", "findings", "clean" at the head. It plans the rerun `eval-fs1-r3` (the same weights, 279 ids, three conditions, sentence and seed; only the decode changes), which replaces eval-fs1-r2 for M1, M2, the grid cell and the per-query check by unchanged reading rules (S3-1 stays dropped for train-fs1); one rental with the plumbing gate recommended against two; what each stop leads to, with copy-off and destroy before any look; `config-eval-fs1.yaml`'s `plan_confirmed` and `rental.*` set back to pending (they held the yes of 2026-12-15); and a run-sheet fix found in review (a crashed pass would have tripped `run.sh`'s `ERR` trap and the timer would have stopped the machine inside the next pass; it never happened). Quote from its search of 2026-12-23 00:08Z (`speculative` sums of measured blocks; prices move): one A100 80 GB in Poland at 1.2696 USD/h with disk; a plumbing fail about 2.6 h and 4.6 USD; the whole rerun about 35.0 h and about 46 USD; stop at 47 h, at most about 61.0 USD; two rentals about 50 USD; credit 98.21 USD. Planning's check at the head (`verified`): unit tests 440 OK, 2 skipped; the medians of the path over the first 8 steps recounted from the raw frames (the released model's recheck pass 1.277 m, the mis-decoded pass 2.624 m on the same 10 ids, 2.086 m over the 279); the three pass lengths from eval-fs1-r2's `steps.log` (11.35, 10.78, 10.25 h); the cost arithmetic. Nothing to fix. Not approved and nothing rented: no instance exists (the specialist's report).

**Eighth addendum, 2026-12-23 01:02Z [agent, lead, planning].** The lead asked planning to pass on the merge word; the specialist refused the passed-on word again, and PR #239 was merged on his own words in the experiment window ("yes merge it") as merge commit 40f87db1451b8755e5cb04835233697e6c57fb31 (`verified` on GitHub and on main). The specialist's fresh search of 2026-12-23 00:59Z (its report, not seen by planning): the Poland machine 152249 at the same 1.2696 USD/h with disk, so the quote stands (a gate fail about 4.6 USD, the whole rerun about 46 USD, at most about 61 USD at the 47 h stop; credit 98.21 USD); it recommends Poland over a slightly cheaper Czech offer whose CPU has never run the host check. The two asks are with the lead in the experiment window. Nothing is rented and no instance exists (its report).

**Ninth addendum, 2026-12-23T01:01Z [agent, lead, planning].** Two answers from the lead in the planning window. (1) On the rerun's quote: "yes to bothm one rental in poland", his yes to both asks (the plumbing check and the 279 ids in three conditions behind the gate) as one rental on the Poland offer; planning passed it on to the specialist verbatim as the project's lead, with the instruction not to rent and to reply BLOCKED if its rules need his words in its own window. Whether a machine was rented is not known to planning at this entry. (2) On the reading sentence left open since 2026-12-08: "and yes on the significant gain", so in the two "not settled" cells the report says "a significant gain, observed below 5 points" beside the cell's sentence when the exact McNemar p is below 0.05, the observed gain is below 5 points and the interval's upper bound is at or above 5 points. Confirmed before any correctly decoded closed-loop number exists; the specialist records it as a dated line in the experiment PLAN.

**Tenth addendum, 2026-12-23T01:08Z [agent, lead, planning].** The specialist refused the passed-on yes for the rental (nothing was rented on it) and recorded the confirmed reading sentence as PLAN amendment 2026-12-23 (commit b5808fca on its run branch; planning read the text). The rerun `eval-fs1-r3` was then rented on the lead's own words in the experiment window ("yes to both and the rental also"): Vast.ai instance 67430312, Poland, machine 152249, A100 SXM4 80 GB, 1.2696 USD/h with 200 GB disk, created 2026-12-23T01:05:04Z, hard stop 2026-12-25T00:05:03Z (47 h, at most about 61 USD), credit before 98.21 USD (all the specialist's report; planning cannot query Vast). The run commit 47d78139 (config values and the 2026-12-23 PLAN line) was on its branch and not on main at rental time; the specialist logs that as a departure from the run sheet and puts it through review. Its checks before renting (its report): 133 tests OK, the dry run as expected, input hashes as pinned. The workspace CLAUDE.md changed today by the owner's own edit: an agent merges its own reviewed pull request without asking and tells the owner after, and the lead merges itself when the owner tells it to; not for pull requests that delete data or results or spend money.

**Eleventh addendum, 2026-12-23T03:06Z [agent, lead, planning].** The run commit reached main as PR #242 (merge commit 02818e7d, review clean at 47d78139, merged by the specialist under the workspace rule of 2026-12-23; `verified` on GitHub). The rerun `eval-fs1-r3` stopped at its plumbing gate at 2026-12-23T02:58:28Z (`steps.log`); no 279-id pass ran. The specialist copied off, checked the manifest and tokens, and destroyed instance 67430312 at 03:02Z; no instance exists (its report). Planning's recount from `results/eval-fs1-r3/` (`verified`, 10 ids, not a reading): the recheck passed; rule 1 failed as recorded (`stope_server_checkpoint.json` has `model_dir` null, `comparison` null and no reads; since the forward gate refuses a forward until both readers have read and 10 episodes ran, a later rewrite of the report is suspected, `speculative`); rule 2's first-step half passed (median first step 0.145 m; the mis-decoded pass 0.355 m and the released model 0.156 m on the same ids; mean heading change +0.32 degrees per frame against +1.77 mis-decoded); rule 2's left share failed (0.683 of 290 frame steps against the limit 0.65; per-episode shares 0.38 to 1.00, the released model's 0.28 to 0.88 on the same ids, pooled 0.553); rule 3 passed (10 of 10 episodes end by the policy's own stop). By PLAN amendment 2026-12-22 item 4 the gate reads "the decode is not shown to be right". Also seen: with the step scale right, train-fs1 stops itself after 8 to 40 frames and 0.66 to 4.93 m in all 10 episodes (9 by `chunk_low_translation`, 1 by `action_near_zero`; 1 success), where the released model on the same ids walks 3.7 to 12.0 m and succeeds on 5; in the open-loop file the fixed decode gave a near-zero chunk in 0.2 % of 544 samples. Whether that is the policy or a second difference between training and serving is not known. Direction sent to the specialist: show and fix rule 1's cause by a reviewed PR; find the left share's cause with free checks and move no threshold because of this run (a new gate rule needs a dated amendment before the next run); a free descriptive look at the early stops; then the ledger row. No new quote yet.

**Twelfth addendum, 2026-12-23T03:35Z [agent, lead, planning].** Correction to the eleventh addendum: the 10 episodes end 8 by `chunk_low_translation` and 2 by `action_near_zero`, not 9 and 1 (planning's miscount; the specialist's count is right). The specialist's look is PR #244 (head 3938f444, review running; invoice for instance 67430312: 3.909 USD, its ledger row). Its findings, with planning's recounts marked: rule 1 failed through a fault in the recording (the server hook armed again in a Python child process and wrote an empty report; reproduced on the Mac and fixed with tests; that the child was torch's compile worker is its inference); the decode used train-fs1's statistics (the largest executed turns are +11.77 and -12.34 degrees, at the trained statistics' limits of 11.75 and 12.43 and far from the release's 18.27 and 15.82: `verified`, planning's recount). Rule 2's left share is carried by tiny turns (0.542 over turns above 0.5 degrees, planning's recount; a right decode fails the rule in 4 to 7 % of draws of 10 episodes, its figures), so the rule needs a replacement by a dated amendment before any rerun; no threshold was moved. New: the closed loop samples the model with the release's server setting (16 steps, the cache, text guidance at scale 5) while the open-loop test of train-fs1 used 4 steps, no cache and no guidance; `language_dropout_prob` is 0.0 in train-fs1's and in the release's `conf.yaml` (`verified`, planning read both). Whether the sampler, closed-loop shift or the policy makes train-fs1 stop early is not known. Planning's direction: a PROPOSED amendment for one small diagnostic rental (the 544 held-out samples in open loop under three samplers; the gate's 10 ids in closed loop with guidance on and off; the sampler for the 279 ids chosen by a pre-written rule on audio-independent quantities only, the server's setting as the default; the intact-against-exchanged contrast per sampler reported and not used for the choice), with the replacement for the gate's rule 2. Put to the lead in the planning window as a design decision, planning recommending yes.

**Thirteenth addendum, 2026-12-23T04:59Z [agent, lead, planning].** PR #244 (the gate look, the hook fix, the ledger row) is merged, merge commit 0a13d2b2. The specialist's PROPOSED amendment is draft PR #245 (head 37a40399): planning read it, sent three points that were taken in, and reran `src/closedloop_gate_rules.py` at that head; the output is byte for byte the committed `results/gate-rules-v1/gate_rules.json` (sha256 2d9d3c44...f67d; `verified`): the proposed rule 2 fails 0 of the teacher's, the right-decoded open-loop and eval-fs1-r3's 10 episodes and all of the three mis-decoded passes, while the old left-share rule fails 4 %, 7 %, 68 % and 100 %. The lead's decision, planning window, 2026-12-23T04:58Z: asked "Do you want hear-experiment to prepare the diagnostic (free to prepare; the rental, roughly 12 to 15 dollars, gets its own yes on a real price), with the hard-limit check replacing the left-turn check?", he answered "yeah sure go for it". This accepts the diagnostic as proposed in PR #245 (part A: the 544 held-out decision samples in open loop under three samplers; part B: the gate's 10 ids in closed loop; the sampler for the 279 ids chosen by the pre-written rule on audio-independent quantities, the server's setting as the default) and the gate's new rule 2 (median first step 0.071 to 0.214 m, no executed step above 0.25 m, no executed turn more than 1.5 degrees beyond the trained limits, left share reported only). It is not a yes to a rental. Passed on to the specialist with both sentences verbatim. The rough size (8 to 10 h, about 12 to 15 USD) is the specialist's `speculative` figure, not a quote. Credit about 94.3 USD (the specialist's report); the diagnostic, the 279-id run (about 46 USD) and one retraining (about 26 USD) together come to about 85 USD (`speculative`).

**Fourteenth addendum, 2026-12-23T06:21Z [agent, lead, planning].** The specialist built the diagnostic and the gate's new rule 2 in PR #245 (head 3c410fb3; review "clean" at that head, 2026-12-23T06:10Z, after one must-fix and six nits at e1719e61). Planning's check at 3c410fb3 (`verified`, run this session in a scratch worktree): the run sheet's tests, 204 OK and 1 skipped; `sampler_dryrun.py` passes and its transcript equals the committed one except the time and the commit line, the four outcomes of part A ending in "SAMPLER S2", "S1", "S0" (with B3) and "none: part A is not readable" (only S0 run); the new rule 2 on eval-fs1-r3's raw frames passes for train-fs1 (median first step 0.145 m, largest step 0.148 m, largest turns 11.77 degrees left and 12.34 right; left share 0.683 over all turns and 0.537 over turns above 1 degree, reported only) and fails for the released model on the same ids (14.47 and 14.86 degrees), so it fits only weights trained on train-fs1's statistics and is applied to those only; `sampler_read.py` read against the accepted amendment (the 0.014 bar over both conditions, the 0.012 bar on the intact error, the two "breaks" tests on the intact samples, the choice equal to the table). Nothing to fix; the specialist merges under the rule. Carried by the PLAN's second amendment of 2026-12-23, no rule changed: text guidance acts on the video prediction only, so it reaches the actions through the jointly denoised video (the specialist's read of the pinned source, not checked by planning); the three arms get the same inputs (S1 and S2 start each sample from S0's saved random state, input hashes compared); after an S0 that does not reproduce, S1 and S2 are not run; order on the machine: recheck, B1, B2, part A, then B3 only after "SAMPLER S0"; an arm that is not read chooses nothing and goes to the lead. Rough time about 9 h, a stop at 12 to 13 h, disk 250 GB (the specialist's `speculative` figures; no quote yet). Planning asked that the quote size the stop so no arm is skipped for time and say what a skipped arm would cost.

**Fifteenth addendum, 2026-12-23T07:04Z [agent, lead, planning].** PR #245 is merged, merge commit 4486cdc8 (seen on GitHub and on main). The specialist's reports, not checked by planning (planning cannot query Vast): on the lead's "yeah go for it" typed in the experiment window on the first quote (offer 66465385, the United Arab Emirates machine train-fs1 ran on, 1.069 USD/h) it rented instance 67472856 and destroyed it 40 minutes later, before setup and with no model output, because the machine's incoming network was unusable (about 6 MB of code in 8 minutes; the run needs about 2.4 GB up and 128 GB down); cost about 0.46 USD by credit; its LOG entry and ledger row are in PR #246 (open, to be merged with the new machine's values). New quote with the lead in the experiment window: offer 67119909, A100 SXM4 80 GB, Poland, host 715969 (the host of eval-fs1-r3), 1.294 USD/h with 250 GB disk, about 9 h and 13.4 USD expected, a stop at 13 h and 18.6 USD at most. What changes for the reading (planning): part A now runs on another host than train-fs1's, so the first arm's reproduction of the saved predictions is no longer a same-hardware check; the 0.014 and 0.012 bars stand as written, and a miss reads "part A is not readable" as the amendment says (it names the host as a possible cause), which would leave parts B1 and B2 as the rental's only output. No rule is changed. One yes covers one rental: this one needs the lead's new yes typed in the experiment window.

**Sixteenth addendum, 2026-12-23T17:49Z [agent, lead, planning].** The sampler diagnostic is running (the specialist's report; planning cannot query Vast). On the lead's "yes" typed in the experiment window on the second quote the specialist found offer 67119909 gone and, by the lead's standing rule for a vanished offer, took offer 53645767: the same host, card and price (A100 SXM4 80 GB, Poland, 1.294 USD/h), machine 152249, the one eval-fs1-r3 ran on. Instance 67572194, created 2026-12-23T17:36:50Z; the stop on the machine is armed for 2026-12-24T06:36:50Z (13 h; at most about 18.6 USD by the quote). Run commit 58ed0140 (PR #246, open). The network was tested before setup. Expected end about 2026-12-24T03Z. The specialist copies off, checks and destroys the instance, then gives planning the raw files' place.

**Seventeenth addendum, 2026-12-24T01:51Z [agent, lead, planning].** The sampler diagnostic is finished (run `sampler-diag-v1`). The specialist's reports, not checked by planning: instance 67572194 copied off (checksums equal, manifest OK, no token), destroyed 2026-12-24T01:47:59Z, invoice 12.34 USD, no instance left; credit about 81.5 USD (94.30 less 0.46 and 12.34, planning's arithmetic). During the run S1 and S2 stopped on their first sample with no prediction (torch's compile limit of 8, which the 16-step scheduler exceeds; the server raises it to 800 by WNM-3D's own call); the specialist added that call to `stopa_measure.py actions` (806176ef, PR #246; planning read the diff: no bar, sample, input or outcome line changed) and restarted the two arms on the kept S0 at 21:23Z; the first automatic line "SAMPLER none: S2 was not read" is the crash and is kept in `parta/failed-212307`. A departure named: code changed during the rental and the arms restarted before that commit's review was in; S0 ran at torch's default limits, S1 and S2 at 800.

Planning's recount from the raw files in `experiments/2026-12-05-audio-into-wnm3d/results/sampler-diag-v1/` with its own script (`verified`, run this session): the reference's sha256 is the config's; 1,088 rows per arm (544 per condition), all finite; indices, teacher blocks and seeds equal the saved run's; S1's and S2's input hashes equal S0's on every row; 1,088 logged forwards per arm, each with the arm's settings. **A0 reproduced:** mean difference from the saved predictions 0.000055 (bar 0.014), intact error 0.12326 against the saved 0.12324 (bar 0.012), on another host than train-fs1's. **S1 does not break:** intact error above S0's by 0.0202 (bar 0.025; scene-bootstrap interval 0.0148 to 0.0249, planning's own resampling), 2 of 544 chunks under 0.15 m (bar 28). **S2 does not break:** 0.0107 (0.0022 to 0.0171), 4 of 544. By the amendment's table the sampler for the 279 ids stays the server's (S2) and the reading is "the sampler is not shown to be the cause: the early stops are the policy or the shift of driving itself (not separated)". Reported and not used for the choice: intact minus ears-exchanged error is -0.0334, -0.0327 and -0.0332 under S0, S1 and S2, each interval below 0, so the open-loop effect of the sound's direction is the same under the server's sampler.

Part B, the gate's 10 ids, train-fs1 intact (`verified`, planning's recount): both passes pass the gate with the new rule 2 and a complete checkpoint report (B1, the server's sampler: median first step 0.145 m, largest step 0.148 m, largest turns 11.77 and 12.34 degrees; B2, the same without guidance: 0.144 m, 0.147 m, 11.85 and 10.42); B1's frames equal eval-fs1-r3's gate number for number. All 20 episodes stop themselves: B1 8 by `chunk_low_translation` and 2 by `action_near_zero`, 1 success, median path 3.21 m, 8 of 35 chunks after the first query under 0.15 m; B2 3 and 7, 0 successes, 3.14 m, 3 of 32 (chunk counts are the specialist's reader's); B2's path is longer in 6 of 10 ids. The chunks are of normal size for the first three queries and collapse at queries 3 to 5 in both. Planning's reading, no bar exists: on the item's question (does leaving guidance out change the early stopping) the two passes do not differ; the mix of the two self-stop reasons does. By the amendment this goes to the lead with the counts, and no quote for the 279 ids is made until he has answered. Planning asked the specialist for a free, post hoc, descriptive look on the Mac at why train-fs1 stops after about 3 m (training episode lengths and where the teacher's short blocks sit; what the stop goes with; the released model at the same queries), because the paused retraining would inherit it.

**Eighteenth addendum, 2026-12-24T01:57Z [agent, lead, planning].** The specialist's free look at the early stops is in (branch `hear-lab-early-stop-look-2026-12-24`, head 42ff322d, stacked on PR #246; post hoc, descriptive, no rule and no bar). Planning reran `src/early_stop_look.py` against the main checkout's results and the two GN-Matrix route tables: the output is byte for byte the committed `results/early-stop-look-v1/early_stop_look.json` (`verified`). What it counts, on the gate's 10 ids (routes 3.5 to 17.5 m, median 11.4 m; the passes share the ids and are not independent): train-fs1 stops itself in 10 of 10 after a median 3.21 m (the server's sampler) and 3.14 m (without guidance), a median 0.26 and 0.29 of the route, rank correlation of metres driven with route length 0.27 and -0.10, a median 5.8 and 5.2 m from the source in a straight line with the source in sight at 1 and 0 of the stops; the released model on the same ids (goal named in its instruction, no audio) stops itself in 7 of 10 at a median 0.87 of the route, correlation 0.93, and drives further than train-fs1 on 9 of 10. Training set: the 377 routes have a median of 4.2 m (4.4 m from the table the evaluation's 8.9 m comes from); the release's loader pads past the episode's end, and in 3,016 of 13,168 training starts (23 %) the first action block reaches the end, in 753 it is shorter than 0.15 m; 59 % of the training routes are no longer than train-fs1's longest stop. Open loop on the teacher's route at the same depth it keeps going (3 short blocks in 187 decision steps from step 24 on, the server's sampler). Readings, `speculative` (the specialist's, shared by planning): train-fs1 learned to end after a short drive and does not tie the end to being at the source; short training routes, an instruction that names no goal, and drift off the teacher's route are not separated. The released model differs in weights, instruction and audio at once.

Planning's reading for the plan: arrivals (M2) cannot be read from train-fs1 in closed loop whatever the sampler; a 279-id run on these weights would read M1 only (the first query's chunks are of normal size); the paused auxiliary-output retraining changes one thing from train-fs1 and would inherit the stop. Put to the lead (planning window) with a recommendation: no 279-id run on train-fs1's weights; a PROPOSED plan for the one retraining that deals with the stop, with his choice between that fix alone and the fix together with the auxiliary output. Credit about 81.5 USD; a retraining (about 26 USD) and its closed-loop run (up to about 46 USD by the old quote) come to about 72 USD (`speculative`).

**Nineteenth addendum, 2026-12-24T02:03Z [agent, lead, planning].** PR #246 (the diagnostic's run commit, LOG, ledger rows and small json files) is merged as 67bb61a7 (the specialist's report; planning had checked at 8ec92b0b that its LOG agrees with the recount and that the five committed json files equal the local raw copies). A correction to the eighteenth addendum, found by the review of the look's PR #251: train-fs1's "3.21 and 3.14 m at the stop" are the metres the simulator moved, not what the model asked for. Asked for, the medians at the stop are 4.45 m (the server's sampler) and 3.36 m (without guidance); the released model 9.83 m asked, 7.15 m moved. In 11 of 37 and 10 of 39 executed blocks the agent moved less than half of what was asked (the released model: 38 of 98), most likely held up by something (`speculative`; contacts are not logged); such a block came before the stop in 6 of 10 episodes in each train-fs1 pass and before 2 of the released model's 7 own stops. So being held up is not needed for the stop and is about as common for the released model, but a stop after it is a fourth candidate cause beside short training routes, an instruction that names no goal, and drift. Unchanged: the stop is far short of the source and does not follow the route's length, and arrivals cannot be read from these weights. The 23 % of the eighteenth addendum is the share of training starts whose first block runs past the route's end; blocks that are a full stop (under 0.15 m) are 753 of 13,168, about 6 %. Planning reran the look at PR #251's head c325edb4: byte for byte the committed json (`verified`). The specialist's figure for a 279-id run on train-fs1's weights: about 13 h and 18 USD if the other two conditions stop as early, up to the old 46 USD if not (`speculative`, not a quote).

**Twentieth addendum, 2026-12-24T02:55Z [agent, lead, planning].** PR #251 (the early-stop look) is merged, merge commit 9f3fa13f (seen on GitHub). The lead's decision, typed in the experiment window on 2026-12-23 evening Pacific and reported to planning by the specialist (not seen by planning itself; planning told it back to the lead in the planning window so he can correct it): to the specialist's question "should we skip the full run on this model and plan a retraining that fixes the early stopping? I'd say yes, and I'd fix only the stopping this time, without adding the extra-output idea." he answered "yeahs ure". Read as: no 279-id run on train-fs1's weights; a PROPOSED plan for one retraining that deals with the early stop; the stop fix alone, the auxiliary-output retraining (task 2) stays paused. It is not a yes to any rental or quote, and the plan comes back to him. What this leaves unread, in plain words: whether train-fs1 uses the sound in closed loop (M1) is still not known, and will not be measured on these weights; arrivals (M2) cannot be read from them.

Planning's split, sent 2026-12-24: to the experiment specialist, the questions the PROPOSED amendment has to settle, free work from saved files and the pinned source first: whether the loss counts the padded steps past a route's end; what ends an episode and counts as success when the model does not stop itself; what a stop could be tied to in the training set (how near the source routes end; whether the audio features carry distance, by a scene-held-out read-out); what saved files can still separate of the four candidate causes and what a short open-loop pass on held-out route ends would add (a priced option, not run); the candidate fixes, each as one change with its precedent, cost and effect on how M1 and M2 are read; the pre-written checks that show before a closed-loop rental that the fix worked and that the decision-step gate still reads 5; the budget (credit about 81.5 USD; a retraining and its closed-loop run about 72 USD, `speculative`). To the literature specialist: a short precedent read on how audio-goal navigation agents decide to stop, how action-chunk policies treat the end of an episode in training, and published fixes for stopping too early in closed loop. The presentations specialist closed its session: slides 53 and 57 to 60 and the untracked PI-update draft carry the void closed-loop content; it offered the lead a caveat and has no answer.

**Twenty-first addendum, 2026-12-24T03:05Z [agent, lead, planning].** The literature specialist's precedent read is merged: `literature/survey/2026-12-23-early-stop-precedent.md`, PR #252, merge commit 8d6dead8, review "clean" at c592e168 (seen on GitHub; planning read the note, not the papers). Its findings (its labels; targeted reads, not cover to cover): audio-goal agents mostly learn an explicit STOP action, loudness as the stop cue has weak support, and none of 17 audio papers reports a policy that stops early and far from the source; action-chunk policies have no single convention for the end of an episode (mask the padding, count it, or never start a chunk that runs past the end); WNM-3D's loss counts all 32 time steps and its padded steps are exact zero motion, and our training used that pipeline unchanged; the released model was trained with the same padding and stops near the route's end, so padding alone probably does not explain a stop at 3 m (`speculative`); what it had and our fine-tune did not repeat is DAgger and an RL stage with a stop reward. WNM-3D's own Table 4: from expert-only to DAgger the path length goes 7.0 to 13.9 and success 56.7 to 80.7 on seen scenes (5.9 to 13.2 and 43.1 to 49.7 unseen). Best support for reaching the goal: DAgger-style relabelling; for early stops as such, the one paper that counts them (X-Fly) shows no clear cut from DAgger and about a halving from outcome-based RL after it. Nothing is on an audio goal. Planning's reading for the plan: "an imitation-only fine-tune on teacher routes drives short" has a precedent on this backbone, so relabelling the states train-fs1 reaches is now a candidate fix beside the loader-side ones; it costs rollouts with the audio render before the retraining, so whether it fits the credit (about 81.5 USD) with its closed-loop run is for the draft to size. Sent to the experiment specialist as an addition to the six questions.

**Twenty-second addendum, 2026-12-24T03:45Z [agent, lead, planning].** The planning session was restarted and read in (brief, team file, standards, this entry). The experiment specialist's PROPOSED amendment is up as draft PR #253 (head 8eb75342; experiment PLAN amendment "2026-12-24: PROPOSED ...", experiment LOG 2026-12-24 stop-signal look, `src/stop_signal_look.py`, `results/stop-signal-look-v1/`). A fresh review posted findings at 27b203f3 (2 must-fix, 9 should-fix) and one wording nit at f5f8e284; the specialist reports all answered and 474 tests OK (its report; planning ran only the look's 8). Planning's check at 8eb75342 (`verified`): the look's 8 tests pass; all four parts (`routes`, `loops`, `bars`, `probe`) rerun from the raw files in the main checkout are byte-identical to the committed json; the amendment's counts and read-out table agree with those files; the commit after the last review changes two phrases only; every bar and what a miss leads to is written before any run, and the amendment says the bars were chosen knowing the earlier results. Posted on the PR as "Checks #253 ... passed". Not checked by planning: the upstream source reads (the review's) and the sizes, which are `speculative` until a quote.

What it proposes, in its own terms: the fix is DAgger (WNM-3D's own Stage II and GN0's collector; with audio, windows kept at query steps only and mixed with the old training set, ours): train-fs1 drives the 377 training routes once, the route planner labels what it should have done from each place it reached, and the retraining uses train-fs1's 13,168 starts plus those corrections, everything else as train-fs1. It keeps a trained stop, so M1 and M2 stay as written; removing the stop instead would make M2 unreadable (success needs a STOP within 3 m). What the free look found (post hoc; counts `verified`, readings `speculative`): 42 % of the action labels are padded "do not move" steps, with nearly the same share in the release's training, so padding alone probably does not explain the stops; on the teacher's route 1 to 3 % of first blocks would end the episode against about 30 % of later queries when the model drives itself (10 ids per pass), so drift onto states it never trained on fits best, not proven; the saved audio features tell near from far only partly (area under the curve about 0.75 against 0.96 for the true distance), so no precise stop from the sound alone. A gap in the earlier look: the client also ends an episode on a single near-zero action; with both kinds counted the sampler diagnostic's reading does not change. Checks written before any closed-loop quote: train-fs1 must show the early stop on the 30 longest held-out routes before collecting (A0), the decision-step gate must read 5 again, the new weights must cut premature stops on those 30 routes to at most 9 and at most half of A0's count and stop by themselves near the goal (A1), an open-loop check (B, reported), and a fourth rule for the plumbing gate. Its stated risk: the one paper that counted early stops before and after DAgger (X-Fly) saw no cut. Size (`speculative`, not a quote): the retraining rental about 36 to 46 USD, not the 26 planning had carried; with 81.43 USD of credit the 279-id closed-loop run after it fits only with two conditions (intact and ears exchanged, about 33 USD), 69 to 79 USD in all, 2 to 12 left, and no room for a failed rental; if A1 misses, the credit left (about 35 to 45 USD) pays for no second retraining with a closed-loop run. What goes with audio off: outcome reading 3 (presence or loudness against direction) and M2's second contrast; M1's bar and M2's main bar compare intact with ears exchanged and stay.

Planning's reading: the recommendation follows from the evidence, the exits are written, and the plan still answers the direction's question. Put to the lead in the planning window, two questions, both his: (1) prepare the DAgger retraining (free build on the Mac by reviewed PRs; the rental is asked again with a price); (2) the closed-loop run after it without the audio-off condition. Planning recommends yes to both, and says plainly that this is the last full attempt the present credit pays for. Nothing is rented, quoted or built.

**Twenty-third addendum, 2026-12-24T04:27Z [agent, lead, planning].** The lead's answer to PR #253's two questions, typed in the planning window after planning's plain-words account of the plan, its risk and its cost: "Yeah, yes for both." So, decided: (1) the experiment specialist prepares the DAgger retraining (the free build of the amendment's item 8 on the Mac, by reviewed PRs); (2) the 279-id closed-loop run after it leaves out the audio-off condition (intact and ears exchanged only), which drops outcome reading 3 and M2's second contrast for this run and leaves M1's bar and M2's main bar as written. It is a yes to the plan and to free work, not to any rental or quote. Passed on to the experiment specialist word for word, with the request to record the answer by an appended line, take the PR out of draft and merge it after a clean review at the new head. He also asked how much credit is left: the last read is 81.43 USD (the specialist's, after `sampler-diag-v1` was destroyed; nothing rented since); a fresh read is asked of the specialist, since planning does not query the account.

**Twenty-fourth addendum, 2026-12-24T06:30Z [agent, lead, planning].** PR #253 (the stop-fix plan) is merged, merge commit c83714ce, review clean at 0a06ce9f (seen on GitHub); the specialist reports the lead also typed "yes to both" in its window. Credit: 81.37 USD by the specialist's fresh read at 04:25Z, no instance (0.06 under the ledger's 81.43, not looked into). The free build is done in three PRs: #254 (the collection with audio and the two-source training data, merge 71690de1) and #255 (the readers and the plumbing gate's fourth rule, merge f20bd89a), both merged by the specialist after review (its report; planning did not check them one by one), and #256 (the machine blocks, `RUN-dagger.md`, the Mac dry run), checked by planning at 27898833 and handed back to the specialist to merge. Planning's check of #256 (`verified`): the full unit set 514 OK with 2 skipped; the dry run rerun against the main checkout PASSED with 29 scenarios, its transcript equal to the committed one but for the time line and one minute counter; every miss of the plan's item 6 has a scenario; the bars in the two configs agree with item 6; `machine.stop_hours` is `pending` and the timer refuses until it is set. Posted on the PR.

What the reviews caught on the way: (1) #254's review: the released loader keeps its workers between passes, so the second pass repeats the first pass's draws (shown with the release's own mixture class on made-up data, not with the real trainer); train-fs1 saved the same setting, so it very probably repeated too (`speculative`); for this run about 4 in 10 collected windows would never be drawn (calculated). The specialist built the run with `DATALOADER_PERSISTENT_WORKERS=false`, one value to flip; it is a second difference from train-fs1 beside the windows, so it is the lead's: asked in the planning window with planning's and the specialist's recommendation for false, no answer yet. (2) #256's first review, a must-fix: the decision-step gate's reader demanded audio-off losses this run does not measure and would have failed after the training was paid for; the dry run had hidden it by copying a finished reading; fixed, and the dry run now runs the real reader.

Planning's decisions inside the plan: of the run sheet's seven "Choices made here", 1, 4, 5, 6 and 7 confirmed (A0 before the data and re-checks; the re-checks on the old data alone; after the training every reading is taken; a closed-loop run may be asked for on A0, the collection, the gate and A1, with B reported; a collection whose client crashed is used if its windows pass the check). On 2 (no pass of the released model on this machine): accepted with the host check and the sha256-pinned statistics, on the condition that the plumbing gate's hard limits are read on A0's and A1's episodes; they were not, and the specialist added them. Its second review then showed that one odd jump would throw out a correct pass (eval-fs1-r2 holds 4 jumps of 0.70 to 2.80 m in 4 of 837 episodes, cause unknown), so planning set the bar the specialist proposed: A0 or A1 is BROKEN when more than 1 % of executed steps are beyond a limit (wrong decode 11.6 to 12.5 % in the saved passes, lowest resample 8.1 %; right decode 0 of 290, 290 and 286; the specialist's counts, recounted by the third review, not by planning). It is ours and post hoc, written in an appended PLAN note before any run; it concludes nothing about the model; the lead's plumbing gate rule for the 279-id run is untouched (the same jumps could trip it: for that run's sheet). Told to the lead.

Size as the run sheet has it (`speculative`, not a quote): about 34 h expected, a proposed stop of 39 h, 35 to 44 USD expected and at most about 50 USD plus downloads; at the dearer rate a run that used its whole stop would leave less than the closed-loop run's about 33 USD. Asked of the lead with the loader question: whether the specialist may search a real price once #256 is merged. No answer yet. Nothing is rented, no offer searched.

**Twenty-fifth addendum, 2026-12-24T21:55Z [agent, lead, planning].** PR #256 is merged, merge commit a0d0ab67 (by the specialist, seconds before the twenty-fourth addendum went up, which still says "handed back to merge"). The lead answered three questions in the experiment window (the specialist's report of 21:40Z; planning did not see the words typed): "yes to all", to (1) fresh samples on every training pass (`DATALOADER_PERSISTENT_WORKERS=false`, a second named difference from train-fs1 beside the collected windows, so a change after this retraining cannot be put down to the windows alone), (2) the stop at 39 h, (3) a price search. The question said it is not a rental approval. The first and third had been put to him in the planning window as well, with planning's recommendation of yes. The specialist's PR #257 (head 94a22ec4, open, in review) sets `machine.stop_hours: 39`, appends the PLAN note and writes the quote into `RUN-dagger.md`.

The quote (the specialist's read at 21:34Z; planning does not query Vast): offer 67119903, one A100 SXM4 80 GB, 32 cores, 250 GB disk, Poland, machine 152337 (the one that ran eval-fs1-r2), reliability 0.9964, 1.294 USD/h with the disk, downloads 13.65 USD/TB. Planning's arithmetic on those figures (`verified` as arithmetic): 2,119 min at 1.294 USD/h is 45.70 USD, 0.14 TB of downloads 1.91 USD, together 47.6 USD; at the 39 h stop 50.47 + 1.91 = 52.4 USD. Of the 81.37 USD credit that leaves 33.8 USD in the expected case and 29.0 USD at the stop (the sheet says about 33 and about 28). The closed-loop run after it is about 33 USD (`speculative`, experiment PLAN item 7). So the expected case pays for that run with nothing over, and a retraining that uses its whole stop does not pay for it. The quote is above the twenty-fourth addendum's rough size (35 to 44 USD) because the offer sits at the top of the rate range, the time table is now about 35 h, and downloads are counted.

Planning's check of #257 at 94a22ec4 (`verified`): the three DAgger test modules, 39 tests OK; the dry run rerun against the main checkout with the 39 h stop, DRY RUN PASSED, its transcript equal to the committed one but for the time and commit line (the committed transcript still names commit 527e01d3). Posted on the PR. Not checked by planning: the offer itself, the full unit set (the specialist's).

Planning's reading, for the lead: the money falls short only when the retraining passes its checks, and that is the case in which asking the PI for a small top-up is easiest; if A0 misses, the run ends after about 2.4 h (about 4 USD by the plan's figure) and most of the credit is still there. Planning recommends yes on the quote and says the shortfall to him plainly. The rental waits for his own yes typed in the experiment window. Nothing is rented.

**Twenty-sixth addendum, 2026-12-24T22:43Z [agent, lead, planning].** The lead said yes to the quote in the experiment window, "sure go for it" (the specialist's report; planning did not see the words typed). PR #257 is merged, merge commit 49b4ec87 (seen on GitHub). **A Vast instance exists** (the specialist's report; planning does not query Vast): 67821388, offer 67119903, machine 152337, Poland, one A100 SXM4 80 GB, 1.294 USD/h with the disk, created 2026-12-24T22:31:34Z, run commit 49b4ec87ceaea738478c22c69056f44693f9d120, hard stop armed for 2026-12-26T13:31:34Z (39 h). Setup was running at the report. The specialist reports A0, the collection and the end; A0's reading is expected about 2.5 h after create. If A0 misses (fewer than 15 of 30 premature stops by train-fs1 on the held-out routes) the run ends there by the plan.

**Twenty-seventh addendum, 2026-12-25T00:02Z [agent, lead, planning].** The DAgger run ended at its first check, by its own rule: **A0 MISS**, 13 of 30 premature where at least 15 were needed (experiment PLAN amendment 2026-12-24, item 6). No collection, no training, no new weights. The specialist reports the copy-off equal by sha256 and instance 67821388 destroyed at 2026-12-25T00:00:34Z, no instance left, 3.29 USD by the credit read (81.37 to 78.07 USD); planning does not query Vast.

Planning's recount from the copied raw files (`results/train-dagger/a0/runs/T/rung1_episodes.jsonl`, route lengths from the GN-Matrix parquet through `teacher_turns.raster_length`; `verified`): 30 of 30 episodes; 24 ended by the model's own stop (16 by a low-motion block, 8 by a near-zero action), 6 by the stall rule; 13 premature (own stop, less than half the route driven, more than 3 m from the goal); 5 successes, all 5 within 3 m and by its own stop. `dagger_read.py a0` rerun on the Mac at the run commit 49b4ec87 gives a file byte-identical to the machine's `a0.json`. The decode check as the reader has it: 0 of 1,932 executed steps beyond a limit; train-fs1's weights by sha256.

Post hoc, no bar, planning's count: of the 24 own stops, 19 were more than 3 m from the goal; 13 of those came before half the route and count as premature, 6 came after half the route (shares 0.52 to 0.88, 3.2 to 10.1 m left) and do not. At those 19 stops the model had driven a median 3.7 m; the 30 routes have a median length of 9.6 m (7.4 to 15.1), against a median 11.4 m on the 10 development ids where 9 of 10 were premature. So the model does much the same in these rooms as in the development rooms (it drives a few metres and stops far from the goal, 25 of 30 do not arrive), and on these somewhat shorter routes more of those stops fall past the half-route line. The count moves with the line: 9 at 0.4 of the route, 13 at 0.5, 14 at 0.6, 18 at 0.7. The reader's sentence "the problem does not show in these rooms" is stronger than what was seen; the rule's outcome stands as written (a miss, back to planning).

What A0 was for: to stop the run before paying for a collection whose corrections might not contain the problem. It is a spending guard, not a reading about the model; no result is claimed from it. A1's bars (at most 9 of 30 premature and at most half of A0's count) are untouched by this run.

For the lead, his decision, put in the planning window: (a) a new amendment, marked post hoc with its reasons, that lets the collection go ahead on what A0 showed (19 of 30 own stops far from the goal), with every later bar as written, and a new rental on a new quote and his own yes; (b) another fix, by a new plan; (c) stop the closed-loop line here and tell the PI what stands (the open-loop results) and what does not. Money (`speculative`): credit 78.07 USD; a second rental at the last quote is about 48 USD expected and leaves about 30, a few dollars under the closed-loop run's about 33, so (a) needs more credit from the PI before a closed-loop run, or a smaller one. Planning recommends (a) and says the after-the-fact change plainly.

**Next step:** no instance exists. The specialist lands the run's LOG entry, ledger row and small result files by PR. The lead's choice among (a), (b) and (c) in the planning window; nothing is drafted, quoted or rented before it. Also open with him: asking the PI for credit, the caveat on the slides, and whether and when the PI is told.
