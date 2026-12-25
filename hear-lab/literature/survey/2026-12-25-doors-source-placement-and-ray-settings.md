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
