# Plan: encoder check, do frozen spatial audio encoders carry the direction of each source?

Written and committed before anything is built or run. Once the experiment starts, this design is not edited: changes go below as dated amendments that say whether any result had been seen.

**Source of the task:** decision record `004` (PR #137, not merged when this was written), part 1 of its ladder: "with no world model and no training of one, test whether candidate spatial audio encoders' features carry the direction of each source when one and then two sources sound in our renders". The planning lead's request to the experiment specialist, 2026-12-03, with the scored run's lessons to carry in. Drafted by the experiment specialist; nothing built, rendered or run. Base: main at bcee405.

**Labels:** `verified` = read in the named file or code on 2026-12-03; `recalled` = from memory; `speculative` = the experiment specialist's reading or proposal. Every choice marked **PROPOSED** is the owner's to make; the run code will refuse to start until `config.yaml` `proposals_confirmed_by_lead` holds the date of the owner's OK (as the scene generator and the scored run). Where a part of the method comes from a paper and where it is ours is said at each part (section 5 and the table at the end).

## Question

When one source, and then two sources, sound in our renders, does a frozen spatial audio encoder's feature sequence carry the direction of each source? Asked of the encoder alone, before any language model or world model. It settles, in the form a world action model needs, the open question of the scored run (MiDashengLM-Spatial counts and places one source and is unreliable with two; whether that is the model or our setup is open, decision `004`), and it feeds the encoder choice decision `001` left open.

## What is already known (and what this leans on)

- **Our renders give the left/right cue in line of sight** (`../2026-11-26-step2-audio-check/`), and the model behind encoder E1 named the side of one source on our renders at the bring-up's level and at the scored run's loudest level (known-answer check PASS both times: `../2026-11-29-midasheng-spatial-bringup/LOG.md`, `../2026-12-01-scored-run-10s/LOG.md` 2026-12-02). Sources there were at 30, 60 and 90 degrees to each side; nothing behind 90 degrees was tested.
- **The scored run** (`../2026-12-01-scored-run-10s/README.md`): on the control scenes the model counts one source and is unreliable with two or three; all three scenarios NOT_READABLE. Its (a) and (b) control scenes have moving sources (in the (b) control both sources go to directly ahead at 5 s and back), so they are not called easy, plain or still. A scene with two still sources was never run. Its two-ear files peak far above full scale (median 2.72, largest 7.66 before the -1 dB gain), and the level was only ever checked with one source.
- **The owner listened blind** to six two-ear (b) clips (2026-12-03, `../../LOG.md` entry of that date in PR #137): counted two sources in all six, named every start side and every swap, missed four end-side answers, all in non-crossing clips.
- **Training length:** MiDashengLM-Spatial's spatial encoder was trained on 30 to 60 s clips (Stage I, the paper's Sec 5.1, as read in `../../literature/survey/2026-12-04-frozen-encoder-spatial-readouts-precedent.md` (PR #139)); our scenes so far are 10 s.

## What the two encoders give, read from their code (`verified`, 2026-12-03, nothing run)

### E1: MiDashengLM-Spatial (the owner asked for it; first candidate)
Hugging Face `mispeech/midashenglm-spatial` at the bring-up's pinned revision `bc0ee48469f2e46925abfc8d4e1abb0534fabda4` (Apache-2.0); `modeling_midashenglm_spatial.py` and `spatial_audio_encoder.py` read at that revision, sha256 equal to the bring-up's `config.yaml` pins.
- **Input path.** Two channels at 16 kHz (the release's loader resamples). `MiDashengLMSpatialModel._forward_audio_encoder` runs two branches: a semantic branch (`audio_encoder`, Dasheng 1280-d, 32 layers) on the **left ear only** (`FrontEndFeatureExtractor` "MonoLogMel" keeps channel 0), and a spatial branch (`spatial_audio_encoder`, Dasheng base, 768-d, 12 layers) on the log-mel power of **both ears** ("LogMel"; the STFT phase is dropped, so **no inter-ear phase or time difference** reaches it: level and spectral differences only), per-ear BatchNorm (`audio_scalar_spa`), then a learned 2-to-1 channel convolution (`conv_downsample`). The spatial branch is **not pure**: at 4 fusion points the semantic branch is added into it (`x2 = mlps[i](x1) + x2`).
- **Three taps, all per time frame** (25 frames per second: hop 160 at 16 kHz, patches of 4 frames, one frequency patch since 64 mels / 64):
  - T1 spatial branch: output of `spatial_audio_encoder._forward_spec1` (after its `norm`), shape (B, T, 768);
  - T2 joint embedding `x = mlp_fusion(x2) + x1`, shape (B, T, 1280);
  - T3 `audio_projector` output, shape (B, T/5, 3584), what the language model receives (5 frames per second).
  T = 250 for 10 s. 
- **Hook point.** `spatial_audio_encoder.forward` is never called (the loop calls `_forward_spec0` and `_forward_spec1` directly), so a forward hook on the module itself would not fire. T1 is taken by a hook on `spatial_audio_encoder.norm` (called inside `_forward_spec1`); T2 by a hook on `mlp_fusion`'s output plus T1's input, or simply by calling `_forward_audio_encoder` with hooks; T3 is its return value.
- **Length.** Audio over 10.08 s (1008 frames) is padded to a multiple of 10.08 s and cut into 10.08 s chunks, each encoded **separately** (no attention across chunks) and concatenated (`eval_avg: cat`), then trimmed. So 30 s is three independent 10.08 s chunks; whatever 30 s changes, it is not context across chunks.
- **Level dependence.** Log-mel power in dB (`top_db` 120) then BatchNorm with fixed running statistics: the absolute input level shifts the features. Nothing in the path normalises the level (the bring-up's reading of the loader and processor).
- **Weights.** The release has no SELD head for the spatial branch (no `outputlayer` key under `spatial_audio_encoder` in `model.safetensors.index.json`), so the paper's own frame-level direction output cannot be used as a reference. The encoder parts are in shard 7 (spatial branch, fusion, projector, front ends) and shard 1 (`audio_encoder`); about 0.7 B parameters in all, about 3 GB in float32 (`speculative`: arithmetic from `config.json`, not measured), so the 33.5 GB language model need not be loaded.
- Stage I trained the spatial encoder on frame-level detection, direction and distance with up to three overlapping sources, ARI head-related transfer functions, 16 kHz, 30 to 60 s; the paper reports the encoder alone on four test sets, never split by number of sources (`../../literature/survey/2026-12-04-frozen-encoder-spatial-readouts-precedent.md` (PR #139), section 2).

### E2: Spatial-AST (**PROPOSED** comparison encoder: the planning lead's suggestion, not yet the owner's)
GitHub `zszheng147/Spatial-AST` at `a5638035e9a4dd3da3d4a23873af719062710586` (2025-02-13); checkpoint `SpatialAST/finetuned.pth` in the Hugging Face dataset `zhisheng01/SpatialAudio` (revision `c531a88b8334182d463ab013db420c02eb907036`), **not gated**, no access request needed. Read: `spatial_ast.py`, `data/dataset.py`, `scripts/inf.sh`, `README.md`, `LICENSE`.
- **Input.** Two channels at 32 kHz (its dataset resamples with `resample_poly`), log-mel of both ears (128 mels, window 1024, hop 320) plus cos and sin of the **inter-ear phase difference** (IPD) through the mel filters: 4 channels, merged 4-to-1 by a convolution. The dry source is RMS-normalised to -14 dBFS before its room response (`normalize_audio`; `--audio_normalize` in `inf.sh`), the same rule our generator applies to every clip before rendering.
- **Fixed length 10.24 s:** 1024 frames; shorter input is stretched by bicubic interpolation; the position embedding is fixed at 512 patches, so longer audio needs our own chunking (ours: 10.24 s chunks, each encoded alone).
- **Output** of the 12 blocks: (B, 3 + 512, 768): three tokens (distance, direction, class; the paper's heads read the direction token into 360 azimuth and 180 elevation classes) then 512 patch tokens = 64 time steps of 160 ms x 8 frequency patches. Per-time-step features: the 8 frequency patches of a step averaged (ours).
- **RIR argument.** `SpatialAST.forward(waveforms, reverbs)` convolves the room response inside the model. Our audio is already rendered, so features are taken by calling the steps after that line (or by passing a unit impulse as `reverbs`, which gives the same input); ours, checked with a test that both give the same features.
- **Licence mismatch:** `LICENSE` is CC BY-NC 4.0, the README says CC-BY 4.0. Non-commercial research use fits either; `data/README.md` gets an entry before any use.
- Trained on single-source clips (AudioSet convolved with SoundSpaces 2.0 binaural responses of Matterport3D rooms), so two sources and our KEMAR head are outside its training (`../../literature/survey/2026-12-04-frozen-encoder-spatial-readouts-precedent.md` (PR #139), section 2; decision `003`).

## Design

### 1. Scenes (**PROPOSED**, E-S1)
Made with the scene generator of `../2026-11-29-scene-generator/` at its settings (RLR, MIT KEMAR, 44.1 kHz, listener in place, ears at 1.3 m, sources in free space at ear height, line of sight to every source, 0.3 m clearance, no source closer than 1.0 m). Rungs, from plain to hard:
- **R1, one still source:** azimuth uniform over the full circle, distance 1.5 to 3.0 m (as scenario (c)), sounding for the whole length.
- **R2, two still sources far apart, sounding together:** one on the left (azimuth +30 to +150 degrees), one on the right (-30 to -150), distances 1.5 to 3.0 m, both sounding for the whole length. The plain two-source case the scored run never had.
- **R3, two still sources closer together:** azimuths 30 to 60 degrees apart, anywhere on the circle (same side or not), otherwise as R2.
- **R4, moving (10 s only):** the scored run's scenes, rendered again on the machine from the same commit and seed (placements, clips and ground truth are deterministic; `../2026-12-01-scored-run-10s/`): (a) control (one source moving across the front, no gap), (b) control and (b) hard (two sources moving, meeting straight ahead at 5 s). Re-rendering there takes about 13 minutes (measured: 768 s for all 360 scenes including placement, scored-v1) against about an hour to upload the 1.8 GB from the Mac (measured: 0.5 MB/s, scored-v1-gain).
- **Clips (E-S2):** the scored run's set that passes its 1.0 s quiet-stretch rule (35 speech, 5 each of vacuum cleaner, washing machine, alarm clock, dog). In R2 and R3 the two sources are of **different classes** (the class-conditioned read-out of section 5 needs it). Clips loop from a seeded offset, as the generator does.
- **Train and test are kept apart by room and by clip:** the 91 meshable scenes of the frozen order are split by a seeded draw into training and test scenes (about 70 / 21), and each class's clips into training and test clips (about 60 / 40). Several listener poses per InteriorGS scene are allowed (a generator change). R4 uses the scored run's scenes as they are, so its rooms overlap the training rooms; it is a test of moving sources, read with that stated.
- **Counts (E-S3):** per rung at 10 s: 1,000 training and 300 test scenes. At 30 s: 300 test scenes per rung (R1 to R3), read with the probes trained at 10 s (ours; a 30 s training set would triple the encoder time). Why these: SARL trained on 15,000 scenes per epoch rendered on the fly (`../../literature/survey/2026-12-04-frozen-encoder-spatial-readouts-precedent.md` (PR #139)); still sources cost one response per source, so the render is cheap, and the encoder time is what limits (section 8).
- **Lengths (E-S4):** 10 s and 30 s. 30 s is the bottom of E1's training range; for E1 it is three separately encoded chunks, for E2 three of its own 10.24 s windows, so a 30 s difference is about pooling over more frames, not longer context (both `verified` above).

### 2. What each encoder is given
- **Inputs:** two-ear (the render); ears exchanged; one-channel (the mean of the ears, in both channels). These are the bring-up's three inputs. Probes are trained on two-ear only; all three are tested. Expected: exchanged flips left and right, one-channel loses them.
- **Level rule (E-S5, PROPOSED):** every file the encoder gets is scaled by one gain, the same on both ears (so inter-ear differences are kept), that puts its two-ear RMS (over both ears and the whole file) at -20 dBFS; the gain and the resulting peak are recorded per file, and the files stay float (no clipping). Why: both encoders' front ends are level-dependent (log-mel with fixed normalisation), the scored run's renders peak far above full scale with no check beyond one source, and a per-file gain on both ears cannot change a direction cue. Alternatives: the scored run's one shared gain for all files (keeps level differences between scenes; level then varies with room and distance), or no gain. Check at the chosen rule: the bring-up's 48 known-answer clips (one source at 30, 60 and 90 degrees each side, `bringup-v2`) through the same rule and the R1 probe must give at least 0.90 two-ear left/right (the bring-up's own bar for the model) before R2 to R4 are read. **Level readout (descriptive):** 100 R1 and 100 R2 test scenes again at -10 dB and +10 dB around the rule; no bar.
- **Sample rates:** E1 through the release's own loader (16 kHz); E2 resampled to 32 kHz with `scipy.signal.resample_poly`, as its dataset does.

### 3. Features taken
- E1: T1, T2 and T3 (above), per frame; E2: the 512 patch tokens averaged over the 8 frequency patches per time step (64 steps per 10.24 s), and its direction token (clip level).
- For R1 to R3 only the time-mean of each tap is kept (one vector per file and tap), plus the per-frame features of 20 test files per rung for the frame read-out. For R4 the per-frame features of every scene are kept. Features stay on the machine during the run; the probes run there (section 8), and what is copied off is the pooled features (small: 768 to 3,584 numbers per file and tap), the probe outputs and the scores.

### 4. Reference inputs
- **One-channel floor:** the same probes on the one-channel input (above).
- **Hand-crafted reference (ours, PROPOSED E-S6):** per mel band and frame, the inter-ear level difference and the cos and sin of the inter-ear phase difference, computed from the same file at 16 kHz, time-mean pooled, through the same probes. It asks whether the direction is in the audio at all; if it is and an encoder does not carry it, the encoder lost it. A level-only version of the same reference (no phase) is reported beside it, since E1's spatial branch sees level only.

### 5. Read-out (precedent: `../../literature/survey/2026-12-04-frozen-encoder-spatial-readouts-precedent.md` (PR #139))
- **One source, from a paper (SARL, arXiv 2606.05544):** frozen encoder, features mean-pooled over time, a linear classifier over 36 azimuth classes of 10 degrees with Gaussian soft labels, cross-entropy, Adam, learning rate 1e-4, cosine decay, 20 epochs, three seeds. SARL does not say which layer it probes; we read the taps named in section 3.
- **Two sources, from a paper (AURA, arXiv 2611.13687, a preprint under review, the only precedent found for two sources from frozen features):** scored on the queried source, chosen by its sound category (class-conditioned), per axis (left/right; front/back) and as 36 classes. AURA uses ridge probes on mean-pooled features and does not say how its probe is told which source is asked about. **Ours (PROPOSED E-S7):** the queried class is given to the probe as a one-hot vector concatenated to the pooled features; the AURA-literal form (no class input, the target is the queried source) is reported beside it. Linear in both cases, trained as for one source.
- **Ours, beyond the precedent (PROPOSED, each reported without a verdict unless the owner says otherwise):**
  - E-S8 **two-slot read-out without the class:** a linear probe with two azimuth outputs, trained and scored with the matching that gives the lower total angular error (permutation-invariant, Hungarian over two slots). No frozen-probe precedent; the nearest are encoders trained by their authors and scored that way (arXiv 2601.02954, 2610.05610).
  - E-S9 **count read-out:** a linear probe for one or two sources on R1 to R3 pooled features. No precedent found.
  - E-S10 **per-frame read-out for R4:** a linear probe on per-frame features, trained on the still-source training frames (whose labels do not change), tested on R4's frames against the ground-truth azimuth at that time (steps of 0.1 s, nearest step). SARL lists pre-pooled features as open.
- **Matching predictions to sources (E-S11):** class-conditioned (AURA's form) is the main rule for R2 and R3; the two-slot matching is the secondary.

### 6. Measures and reading rules (**PROPOSED**, E-S12; fixed before any feature is seen)
- **Per source:** left/right accuracy (azimuth sign; sources within 10 degrees of straight ahead or behind are not scored for left/right, the scored run's bin rule), front/back accuracy (reported, no bar: KEMAR front/back cues are weak by ear and both encoders were trained on other heads), 36-class accuracy and the median angular error. Mean over the three probe seeds; 95 % interval from a bootstrap over test rooms (10,000 resamples).
- **Gate:** the known-answer check of section 2 (one source, at least 0.90 two-ear left/right). If an encoder fails it, its R2 to R4 results are reported and not read.
- **R1 is read as "carries one source's direction"** if two-ear left/right has its lower bound at or above 0.90, ears exchanged flips at least 0.90 of the scored runs, and one-channel is at or below 0.60 (the bring-up's three bars, reused for the encoder).
- **R2 and R3 are read as "carries each source's direction"** if the class-conditioned per-source left/right has its lower bound at or above 0.85 (above AURA's 72.3 % for a codec with two sources; our choice of number) and above the one-channel figure by at least 0.20.
- **What each outcome is read as, written now:**
  - R1 passes, R2 fails: the encoder carries one scene-level direction, not one per source (the binding failure AURA reports), and a world action model given these features would get no per-source direction; the scored run's two-source failure starts in the encoder.
  - R1 and R2 pass on T1 or T2 but not on T3: the projector to the language model drops it.
  - R1 and R2 pass on T3: the information reaches the language model; the scored run's failure is downstream (the language model or our questions).
  - R1 fails (or the known-answer gate fails): our renders, level or head do not suit the encoder; stop and look before reading anything else.
  - The hand-crafted reference fails on R2: the cue is weak in our renders themselves (for example level-only with two broadband sources), not an encoder fault.
- No result is tuned away; a changed probe, rule or scene set is a new run with an amendment.

### 7. Order of work and stops (nothing is paid until the owner says yes to that step)
1. This PLAN: the owner answers the PROPOSED choices (planning brings them).
2. Code, on the Mac, by pull request with a fresh review: generator changes (a `still` scenario with one or two sources and the azimuth rules of R1 to R3; 30 s for still scenes; several poses per scene; the room and clip split), each switched on only by this experiment's config so earlier runs stay reproducible; feature extraction with the hook points above (tested on a randomly initialised small copy of each encoder's code: shapes, chunking at 30 s, that the unit-impulse and post-RIR paths of E2 agree); the probes, scoring and reading rules (tested on made-up features that reach every outcome of section 6).
3. **Free dry pass on the Mac, placement only** (no audio, no encoder): every rung's placements per room, rejection reasons, and the room and clip split; how many poses per room the counts of section 1 need. Its numbers go to the owner with the rental quote.
4. **Listening pass by the owner before the main rental.** RLR's library is a Linux x86-64 build (`libs/linux/x64/libRLRAudioPropagation.so`, `../2026-11-29-scene-generator/RUN.md`), so the new still scenes cannot be rendered on the Mac. A small CPU-only rental renders about 4 scenes per rung and length (R1 to R3, 10 s and 30 s; 24 files), copies them off and is destroyed; listening copies at one shared gain as for listen-v1. The owner listens blind and says, per file, how many sources and on which side. Measured for a CPU rental of this kind: listen-v1, about 25 minutes of setup and dry run on a 28-core host at 0.0578 USD/h; a static three-source pair about 3 s to render. **This rental needs its own yes.** The alternative is to listen on the main rental's renders before the encoders run, which keeps a GPU machine waiting (listen-v1 waited 10 h).
5. Main rental (its own yes): render on the machine, encoders, probes, copy-off, destroy. A timed batch in the first minutes (100 files through each encoder) is checked against the quote; the run stops if it would go more than 1.5 times over.

### 8. Cost (from measured parts; the total is `speculative`)
- Setup of a GPU machine with the model download: about 36 minutes (scored-v1-gain: created 22:14:56Z, setup done 22:50:43Z, including the 32 GB model download of about 9 minutes). Downloading only the two encoder shards would shorten it (not measured).
- Render on the machine: R4 about 13 minutes (measured above). R1 to R3 still scenes: one response per source; the scored run's static (c) pairs took about 3 s each with 6 workers on a 28-core host (listen-v1). About 4,800 still scenes (section 1) at 30 workers: well under 15 minutes (`speculative`, scaled from those figures).
- Encoders: no encoder-alone timing exists. The upper bound measured is E1's whole generate call, median 0.302 s per run on a 10 s file on an A100 (scored-v1-gain), which includes the encoder and the language model. Files through E1: 10 s: 3,900 training and test two-ear plus 1,800 test files on the other two inputs plus R4's 180 x 3 and the 48 known-answer clips x 3, about 6,400; 30 s: 900 x 3 = 2,700 at about three times the 10 s cost (three chunks; `speculative`). Upper bound: 6,400 x 0.302 s + 2,700 x 0.906 s = about 1.2 h. E2 is a 12-layer 768-d transformer (smaller than E1's 32-layer semantic branch); no timing exists, so the same upper bound is used: about 1.2 h. The level readout adds 400 two-ear files per encoder (200 scenes at two levels), about 0.03 h each at the same bound.
- Probes: linear, on pooled vectors of a few thousand files; not measured, expected to be minutes (`speculative`).
- Copy-off: small (pooled features and scores), so the Mac's measured upload and the download limits do not matter here.
- **Total, upper bound from these parts:** about 0.6 h setup + 0.5 h render + 2.6 h encoders + 0.3 h probes and copy-off, about 4 h on an A100 at the last two rentals' 0.99 to 1.00 USD/h: about 4 USD; less if the encoders run in batches (expected, not measured). E1's encoders need about 3 GB (`speculative`), so a smaller card would likely do; its price is quoted from `vastai search offers` when the rental is asked for, not now. The listening rental of step 7.4: about 0.5 to 1 h at about 0.06 USD/h, under 0.10 USD. Credit after the last rental: 236.86 USD (`../../compute/vastai-rentals.csv`).

## Predictions (before anything runs; guesses, `speculative`)
- E1 and E2 pass R1 on T1 and E2's tokens (both were trained to localise one source), with front/back weaker than left/right.
- R2 (far apart, sounding together) is the real test. E1's spatial branch sees level only and has the left-ear semantic branch mixed in; with two broadband sources on opposite sides, level differences per frequency band may still separate them, so the class-conditioned read-out may pass on T1 and lose part of it by T3. E2 was trained on single sources only; expected weaker on R2 than E1.
- R3 (closer) lower than R2 for both. R4 per-frame: one moving source tracked; two moving sources near the meeting point unreliable.
- 30 s against 10 s: little difference after time pooling.

## Not in this check
- Three sources, a source that stops and returns, same-class pairs: after this check, if it shows two sources are carried.
- Any training of an encoder or a world model; decision `004` part 2.
- Other encoders (PSELDNets, DSpAST, FOACoder are named in `../../literature/survey/2026-12-04-frozen-encoder-spatial-readouts-precedent.md` (PR #139); checkpoints not checked).

## PROPOSED choices (the owner's)
| # | Choice | From a paper or ours |
|---|---|---|
| E-S1 | rungs R1 to R4 as in section 1 (azimuth rules, distances, R4 from the scored run's scenes) | ours (the planning lead's order: plain case first) |
| E-S2 | clips: the scored run's passing set; two sources of different classes | ours |
| E-S3 | counts: 1,000 training and 300 test scenes per rung at 10 s; 300 test at 30 s | ours (SARL used 15,000 per epoch) |
| E-S4 | lengths 10 s and 30 s, probes trained at 10 s | ours |
| E-S5 | level rule: one gain per file on both ears to -20 dBFS RMS; known-answer clips as the gate; level readout at +-10 dB | ours |
| E-S6 | hand-crafted inter-ear reference (with and without phase) | ours |
| E-S7 | one source: SARL's linear probe; two sources: AURA's class-conditioned scoring, with the class given as a one-hot input | SARL (paper); AURA (preprint) for the scoring; the one-hot input is ours |
| E-S8 | two-slot read-out with permutation-invariant matching | ours (no frozen-probe precedent) |
| E-S9 | count read-out | ours (no precedent found) |
| E-S10 | per-frame read-out on R4 | ours |
| E-S11 | class-conditioned as the main matching rule, two-slot matching secondary | AURA's form (preprint) |
| E-S12 | measures, bars (0.90 one source with the bring-up's three bars; 0.85 and +0.20 over one-channel for two sources) and the outcome readings | ours; the one-source bars are the bring-up's |
| E-S13 | E2 = Spatial-AST as the comparison encoder | the planning lead's suggestion |
| E-S14 | E1 taps T1, T2 and T3 all read; none of them is the single headline | ours |

## Status
planned (draft). Nothing built, rendered or run; no rental asked for.

## Amendments
<!-- ### YYYY-MM-DD: what changed, why, and whether any results had been seen yet -->
