# Doors, source placement, ray settings and noise floors in related audio simulators

Direction: hear-lab. Requested by the planning lead (hear-planning), 2026-12-25, to help repair our acoustic mesh (door leaves filling openings the teacher walks through; sources shut inside furniture boxes; hear-experiment's finding, not reviewed when this was written). Reading only.

Labels: verified = read this session at the place named; inferred = my reading. [S] cited sections read, [K] full text keyword-searched only. Code read, not run. "Not found" is not "nobody did it". Commits: sound-spaces@287184fd, SAVN-CE = yichenzeng24/SAVN-CE@c6fc4303, NaVLA2 = felixfjg/NaVLA@436ad6b0, SonicSim = JusperLee/SonicSim@a96e6a55, RLR = rlr-audio-propagation@4fd446b4.

## Short answer
- **Doors:** no SoundSpaces-family paper or code found opens, closes or removes door leaves for sound. Among the works listed below, only PhysHear models door states. No precedent found either way for our door-leaf problem.
- **Source:** SoundSpaces 1.0 uses a pruned grid at 1.5 m; 2.0 uses the goal position + 1.5 m with no free-space check. **NaVLA2 puts it at the centre of the object's box**, with no check that the point is free. That is the same choice as ours, with the same risk.
- **Left/right noise between renders:** no reported measurement found.

## 1. Doors and source placement
| Work | Doors | Where the source goes |
|---|---|---|
| SoundSpaces 1.0, 1912.11474 [S] | Fixed scans; text only says sound travels through open doors | Grid at 1.5 m height (Sec. 8.1). Drops points outside the scene or under 5 cm from geometry. The maintainer says points on furniture were also removed for navigation (sound-spaces#66) |
| SoundSpaces 2.0, 2206.08312 [S] | One fixed mesh, physics off (`continuous_simulator.py` L144). Warns that large mesh holes leak rays | Goal position + 1.5 m up (`continuous_simulator.py` L341, `simulator.py` L390) |
| SAVi, 2012.11583 [K] | Not stated ("door" is a sound event) | Sound belongs to an object, but is rendered from a 1 m grid of points. Success is judged from viewpoints within 1 m of the object's boundary. How object maps to grid point: not found |
| SAVN-CE, 2603.19660 [K] | Not stated | Goal position + 1.5 m up (`savnce/sims/savnce_simulator.py` L701); episodes adapted from SAVi |
| NaVLA2 | Not stated in the code searched (paper not re-read) | `minavbench/build_datasets/1_annotate_object.py` L737: position = `obj.aabb.center`; `save_episode_info.py` L505-512 passes it straight to the audio source. No height offset or free-space test there |
| SonicSim, 2410.01481 [K] | Not stated | Points snapped to the walkable floor (`SonicSim_rir.py` L1050-1060, L1095, L1112, L543), then raised by sensor height (L425) |
| BAT, 2402.01591 [K] | Avoided: source and listener always in the same room | Random points in the room |
| Audio-Visual Rearrangement, 2611.30171 [K] | Not stated | At the avatar's head |
| AVNav-Bench (AVJ-WM), 2611.37579 [K] | Not stated; has goals in other rooms | A sounding object; exact point not found |
| PhysHear, 2612.38003 [S] | **Yes:** open and closed door states change how rooms couple (Sec. 3.1, App. A.2) | Bound to an object, located with the same transform and door state (App. A.3); exact point not found |

- Inferred: in fixed scans a door stays as it was captured and the walkable map comes from the same mesh, so an agent cannot walk through a leaf that blocks sound. Our mismatch arises because the teacher and the acoustic mesh disagree.
- Inferred: + 1.5 m clears low furniture but does not guarantee free space under tall objects.
- Inferred: the closest precedents for a fix are SoundSpaces 1.0's pruning and + 1.5 m placement. The 1.0 rule alone (too open to the outside, or within 5 cm of geometry) would not clearly catch a source shut inside a roomy box. I found no published rule for a source shut inside a box.

## 2. Ray counts, temporal coherence, cue noise
- **SoundSpaces 2.0 code:** 500 indirect rays, temporal coherence on (`continuous_simulator.py` L123-124, `simulator.py` L160-161). The paper gives no counts: fast mode uses fewer rays plus earlier frames, high-quality mode sets all to maximum with coherence off (Sec. 3.5).
- **SAVN-CE:** the same, 500 and on (L471-472). **ENMuS** (ZhanboShiAI/ENMuS@2cf856cd, `sen/simulator.py` L180-181): the same.
- **SonicSim:** 50,000 rays (L187). **NaVLA2:** sets neither (`minav_bench/task/simulator.py` L121-128), so library defaults apply: 5,000 rays, coherence off (RLR header L612, L622).
- **Reported noise:** only reverberation time, 9.5% error of fast against high-quality mode, "despite RT60 calculation being noisy" (Sec. 5.1). The maintainer confirms repeat renders differ for indirect sound but not direct sound (sound-spaces#118). Nothing found on left/right.

## 3. Microphone noise or floor; transmission
- **SoundSpaces 1.0:** test at 40 dB SNR, SPL 0.756 to 0.753 (Replica). **AV-WaN**, 2008.09622: increasing Gaussian noise as a test (Fig. 4b); levels not in the text. Neither says what the level is relative to.
- **SAVN-CE:** only in its "noisy" configs: recorded noise at fixed -20 dB gain, identical in both ears (L444-445, L877-879). Its phase input has no floor (`savnce/tasks/nav.py` L967-969).
- **SoundSpaces 2.0:** no added noise in the two simulator files. **NaVLA2:** none found; phase has no floor, log-mel clamps at 1e-6 (`model/NaVLA/llava/...spatial_ast_encoder.py` L314, L363). Outside RLR: Active Listening (2612.18140) 30-40 dB SNR; Homin (2612.02041) a floor 80 dB below peak.
- **Transmission:** on in SoundSpaces 2.0 (L125 / L162), SAVN-CE (L473), ENMuS (L182), SonicSim (L182); NaVLA2 leaves it unset (RLR header default on, L620; habitat-sim docs say off).

## Kept from the dropped leakage search
- No report found of features or agents reading direction from inaudible simulator sound (19 alphaXiv queries, 48 full texts, GitHub issues, ISCA 2024-2026 titles).
- Nearest: Francl & McDermott 2022 (doi:10.1038/s41562-021-01244-z), where noiseless training gives less human-like localization; 1912.06321, where agents exploit simulator flaws.
- habitat-sim#2632 (open): its audio sensor passes wrong source coordinates (`AudioSensor.cpp` L147-148 @57ee4941). Only matters if we render through that sensor. SoundSpaces 2.0, SAVN-CE, ENMuS, SonicSim and NaVLA2 set their source through it; whether the versions they used have the bug was not checked.

## 4. Adding fixed microphone noise to the two ears (added 2026-12-25)

Asked by hear-planning: we may add noise, independent per ear, so that nothing can read a direction from sound below it.

Labels: [V] read this session at the place named; [C] computed from saved project files; [I] inferred or assumed; [S] retailer listing or search snippet only.

**Bottom line.** Put the noise at about 30 dB SPL per ear (hearing-aid mic self-noise 27-29 dBA, bedroom guideline 30 dB LAeq). With a source assumed at 60 dB SPL at 1 m this is **-44 dBFS RMS on raw renders, -57 dBFS after our -13.4 dB gain**. Line-of-sight windows then sit about 30 dB above it; in the unrepaired renders about two thirds of occluded windows fall below it, but mostly because of sources sealed inside another object's box (about 30% without them). Recount after the repair. The source SPL is the weak assumption.

### 4.1 Who adds noise, how much, why
| Work | Noise and level | Stated reason |
|---|---|---|
| Francl & McDermott 2022, PMC8830739, Methods [V] | Diffuse textures rendered at 3-8 places; SNR uniform 5-30 dB | "To mimick" the usual presence of noise |
| same, "Models with internal noise" [V] | Alternative model: **independent Gaussian noise per cochlear channel**, 60.6 dB below the input's average subband power, "9.4 dB SPL assuming sources at 70 dB SPL" | Check that noiseless training was not driving results |
| May, van de Par, Kohlrausch 2011 (orbit.dtu.dk .../05406118.pdf) [V] | Training at 20, 10, 0 dB SNR, set before spatialization | Uncertainty of binaural features under noise |
| Ma et al. Interspeech 2015 (eprints.whiterose.ac.uk/102628) and arXiv 1904.03006 [V] | 72 uncorrelated white Gaussian sources around the head, 20/10/0 dB SNR | Multi-conditional training for robustness |
| TAU-NIGENS 2020, arXiv 2006.01919; DCASE2022 generator [V] | Recorded room ambience, SNR 30 to 6 dB (`metadata_synthesizer.py:38`, `audio_mixer.py:98`, danielkrause/DCASE2022-data-generator@01745f7) | Completes the synthetic scene recording |
| SpatialScaper, arXiv 2401.12238 [V]; marl/SpatialScaper@dd130d1 | Ambience scaled to `ref_db` (default -60, `core.py:102`, L716), events at ref_db + 5..30 dB (L274, L667): fixed digital level (set on the mean absolute value, not RMS) | Sustained background such as AC or traffic |
| SoundSpaces 1.0, AV-WaN, SAVN-CE | see section 3 above | |

- [I] All of these set noise relative to the signal or to a digital reference. None found that states an absolute mic self-noise in dB SPL, except Francl's internal-noise check. Robot audition: one web search, nothing specific (snippets only); not surveyed properly.

### 4.2 Absolute levels with a source
| Item | Value | Source |
|---|---|---|
| Measurement mic, B&K 4189 | 14.6 dB(A) cartridge thermal noise [V] | https://www.bksv.com/-/media/literature/Product-Data/bp2210.ashx |
| Hearing-aid MEMS mic, InvenSense INMP803 / ADMP801 | EIN 27 dBA typ, 29 max (8 kHz band); 29 dBA (20 kHz) [V] | https://www.farnell.com/datasheets/1838557.pdf ; https://datasheet.octopart.com/ADMP801-InvenSense-datasheet-21161366.pdf |
| Quiet bedroom | 30 dB LAeq guideline (WHO Guidelines for Community Noise 1999) [V, on a mirror] | https://www.ruidos.org/Noise/WHO_Noise_guidelines_4.html |
| Speech, normal effort, 1 m | 63 dB SPL used by the SII (ANSI S3.5-1997) [V, secondary review] | https://pmc.ncbi.nlm.nih.gov/articles/PMC4168961/ |

- The worked example assumes 60 dB at 1 m, a round number below the 63 dB SII figure; our sources are not all speech. ANSI S3.5 (62.35 dB, [S]) and ISO 9921 (60 dBA, recalled) not opened. Hearing threshold not looked up; not needed for a mic-noise floor.
- [I] Room noise is partly shared between ears; only mic self-noise is truly independent. Using 30 dB as independent noise is a deliberate "mic plus quiet room" simplification.

### 4.3 Mapping dB SPL to our scale
- Code and results (experiments/2026-12-05-audio-into-wnm3d; 2026-11-26-step2-audio-check) [V]: source RMS -14 dBFS; RLR `globalVolume` 1.0 (check1 run_record.json), `unitScale` 1; stop D gain -13.395 dB (`results/stopd-v1/gain.json`), applied after rendering. No SPL calibration anywhere: dBFS has no physical meaning until we assume one. The RLR header read at 4fd446b4 gives no pressure unit.
- Direct path [C], saved free-field KEMAR impulse responses (route-a-checks, hrtf-followup2, SoundSpaces settings), frontal, 2 m: energy gain -5.6 dB per ear = 1/1.9, i.e. 1/r with the 0.1 m listener radius. So about **0 dB at 1 m** ([I], one distance; +0.9 dB if r = 0.9 holds). The ring through it: -22.7 dBFS per ear at 2 m, so about -16.7 at 1 m frontal; side angles swing it from about -32 to -13 at 2 m. The ring is weaker than the white-weighted energy gain suggests (8.7 dB down at 2 m frontal against 5.6) because of its spectrum through the KEMAR response.
- Assumption: the dry signal is the source's free-field pressure at 1 m, level L_s. Then `SPL = dBFS_raw + C`, `C = L_s + 14`. Noise: `N_raw = L_n - C`, `N_stored = N_raw - 13.4`.
- Worked, L_s = 60, L_n = 30: C = 74, **N_raw = -44 dBFS, N_stored = -57.4 dBFS**.
- [C] Cross-check, 6,607 line-of-sight windows (`windows/main/windows.jsonl`): median raw level -14.1 dBFS (30 dB over the noise). Near 1 m it is -11.5, about 5 dB over the frontal direct estimate (side angles plus reverberation; plausible, not separated).
- Share of the 25,228 windows (two-ear RMS) below the noise [C]:

These shares are for the unrepaired renders.

| N_raw | all | line of sight | occluded, all | occluded, source sealed in a box (11,893) | occluded, not sealed (6,728) |
|---|---|---|---|---|---|
| -54 (10 dB quieter) | 42% | 0.1% | 57% | 73% | 29% |
| -44 | 51% | 0.7% | 68% | 90% | 30% |
| -34 (10 dB louder) | 55% | 2% | 74% | 95% | 36% |

- Sensitivity: only L_s - L_n matters, dB for dB. A telephone ring could plausibly be 60-80 dB at 1 m ([I], no source), moving the floor down by up to 20 dB. Line-of-sight is insensitive, and so, mostly, are occluded windows whose source is not sealed in (about 7 points over 20 dB).
- Cautions [I]: a window RMS below the noise does not mean direction is unreadable (10 s windows, onsets, narrow-band ring peaks above a broadband floor). dBA treated as flat broadband RMS, good to a few dB at best. White noise added at 44.1 kHz loses about 4 dB when resampled to 16 kHz: decide at which rate the level is defined. Add noise before the fixed gain (or use N_stored after it).

Searched: web search on training noise in Francl & McDermott, May et al., SpatialScaper, DCASE synthetic data, mic datasheets, ANSI S3.5, WHO, robot audition. alphaXiv and ISCA Archive not searched this time. "Not found" is not "nobody did it".
