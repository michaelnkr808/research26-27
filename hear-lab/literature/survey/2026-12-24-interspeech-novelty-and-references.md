# Interspeech 2027: novelty of the smaller claim, venue fit, references

Direction: hear-lab. Requested by the planning lead (hear-planning), 2026-12-24 (`hear-lab/LOG.md`, twenty-ninth addendum). Reading only.

**Read depth.** Papers were searched by keyword with the cited passages and tables read, not cover to cover, unless an entry says more or less. Claims are `verified` (read) unless marked. "Not found" means not found by the searches listed at the end. It does not mean nobody did it.

## Claim checked

"A navigation world action model given two-ear audio uses where the sound comes from, tested by exchanging the ears; the frozen spatial encoder mostly loses an out-of-sight source's side while level and phase features keep it."

## Short answer

- The broad form of the first half is **done in substance, on offline planning,** by a world model with a planner (AVJ-WM). Audio-trained navigation policies acting on sound toward unseen sources are older still. We never claim to be first to act on sound direction out of sight.
- The narrow form, exchanging the ears on a trained navigation **world action model**, was **not found**. The exchange test itself is not new.
- Our encoder half is **withdrawn** (below). As a combination it was not found; each piece is published.

## 1a. Navigation and policies

| Work | What it already shows | What is left |
|---|---|---|
| AVJ-WM / AVNav-Bench, 2611.37579v1 (27 Nov 2026, no venue printed) | A binaural world model plans to sound goals. Removing its two-ear changes by retraining lowers **offline** sound end-goal success (Table S24: 18.0 to 12.7 without the two-ear loss term, 6.2 without both sound changes). Its closed-loop column there is 2 s image goals and hardly moves. In closed loop with goals in other rooms, no world model reaches a medium or hard sound goal (Sec. J.9) | Exchanging ears at inference (it swaps them only in mirroring augmentation, Table S23); actions output directly; closed loop on sound direction |
| RL audio-goal policies: AV-Nav (SoundSpaces, 1912.11474), SAVi (2012.11583) | Reach sounding targets in closed loop, including unseen ones; on AVNav-Bench's other-room tiers they are the ones that succeed on sound goals (AVJ-WM Table 4, Sec. J.9). SoundSpaces' ablation that keeps only left and right loudness (SPL 0.756 to 0.291 on Replica) drops the spectrograms too, so it is not evidence about direction | A world action model; a within-model exchange test |
| AV-CDiT, "Audio-Visual World Models", 2512.00883 | Used as lookahead on a pretrained RL AV-Nav policy in closed loop (Table 4: SPL 45.1 to at best 47.4) | No direction ablation in closed loop |
| NaVLA2, AAAI 2026, doi:10.1609/aaai.v40i22.38886 | A vision-language-audio-action navigation policy; adding spatial audio raises success (Table 2: 0.206 without audio, 0.258 spatial only, 0.272 both) | Arms are separately trained models; no exchange test found |
| Audio-Visual Rearrangement, 2611.30171 | A binaural agent given interaural phase; success 3.5% monaural, 7.5% spatial (Table 3), closed loop | Exchange test; world action model |
| HearVGo, ICLR 2027 submission, OpenReview 0VS8HvxJyN (**abstract only**) | Exchanges left and right on 14 zero-shot omni models predicting walking paths and reports few reversals | A trained model; open it by hand before submitting |
| ListenVLA, 2610.16313 | Replaces the audio at inference and measures the change in predicted actions (Sec. IV-D), one-channel manipulation | Direction |
| BiSID-AVS, 2611.06074 | Ears exchanged without retraining: segmentation mIoU 0.895 to 0.174, with a mismatched-audio control | Actions |

AVJ-WM also hears two-ear sound along its path and replans every second (Sec. J.5). What differs is that it is given the goal sound and scores candidate plans, while our model outputs actions directly. That is worth **a sentence, not a claim**: RL audio policies and NaVLA2 already output actions from sound.

## 1b. Spatial encoders without line of sight

**Our own result here is withdrawn: it does not hold as stated, see LOG thirty-second addendum.** hear-experiment found, and planning recounted (not rechecked here), that about a third of our out-of-sight windows are near-silent (about -130 dBFS) yet carry a clean left/right cue, probably a straight path through walls in the simulator (cause not shown). Phase features have no floor and read it. On audible out-of-sight windows the encoder and the phase features are about equal and weak. The published work below stands on its own.

| Work | What it already shows |
|---|---|
| Phase encoding in spatial audio foundation models, 2606.14820, Interspeech 2026 | General binaural encoders are weakly sensitive to interaural phase; a phase-input one (Spatial-AST) does better but stays under an analytic reference |
| SARL, 2606.05544, Interspeech 2026 | Linear probes of 13 frozen encoders; binaural input alone does not guarantee good spatial features |
| Hearing What You Cannot See, RA-L 2021, 2007.15739 | Hand-computed features tell which side a hidden vehicle is on (microphone array, real recordings) |
| PhysHear, 2612.38003 | A learned localizer split by occlusion; recall depends on the acoustic simulator used to train it (first-order ambisonics, not two ears) |
| BCNav, 2609.37084, RO-MAN 2026 | A classical phase-based estimator also gets much worse without line of sight (Table I, 8 microphones), though many estimates stay far from random; this cuts against us |
| MiDashengLM-Spatial, 2610.11156 | Its input is two-channel log-mel; its authors run their own ear-exchange test. No occluded test found |

## Wording

Accepted by planning as working wording:

- With a closed-loop answer: "Exchanging the ears of a trained navigation world action model [does/does not] change which way it heads toward an out-of-sight source in closed loop."
- Without one (**both halves: does not hold as stated, see LOG thirty-second addendum**): "In open loop (one seed), exchanging the ears slightly worsens a navigation world action model's predicted actions; without line of sight, source side is barely decodable from its log-mel spatial encoder and partly from level and phase."
What a reviewer can attack (`speculative`): "uses where the sound comes from" (wrong-sided audio hurts, audio is not shown to help); exchanged ears contradict the image, so part of the effect may be mismatch; one seed; open loop is not navigation; "the encoder loses it" when it is never given phase.

## 1c. Published changes that raised success on sound tasks

None of these reports an ear-exchange result before and after, so each gain is in task success.

| Change | Measured effect | Setting |
|---|---|---|
| Two-ear loss term: loss on the left-minus-right ear tokens, beside separately encoded ears (AVJ-WM, Sec. J.7) | Offline sound end goals 12.7 to 18.0 | World model, navigation |
| Binding loss on pairs that differ in sound and action (ListenVLA) | 66.25 full; 38.25 without the binding loss (modulation kept); 59.25 without modulation (binding kept); 31.25 with no audio | VLA, one channel |
| Auxiliary head predicting source yaw and pitch (2304.10773, Table II) | AV-Nav, Replica, unheard sounds: success 0.576 to 0.749 (on AV-WaN only 0.424 to 0.432) | RL navigation |
| Sound direction map with auxiliary loss (2308.00219, Table VI) | AV-Nav success 0.503 to 0.610, one goal | RL navigation |
| Direction and distance head (2604.02391, Table II) | Replica, unheard: plain loss 47.3 to 47.7; variance-aware loss 51.9 | RL navigation |
| Binaural difference attention, an architecture change (2604.05007, Table II) | Replica, unheard success: 47.3 without it or the action-prediction loss, 66.2 with the attention only, 68.6 with both | RL navigation |

Details and caveats (single runs): `2026-12-19-three-extensions-audio-3d-frame-motion-memory-aux-gate.md`.

## 1d. Input level for the encoder

- No stated input level, loudness normalisation or floor was found for MiDashengLM-Spatial (mispeech/midashenglm-spatial@bc0ee484) or Dasheng (XiaoMi/dasheng@a20f30c9). The release resamples to 16 kHz, takes a log-mel with `amin=1e-10` (each bin clamps at -100 dB) and `top_db=120`, then fixed BatchNorm; `do_normalize` is false.
- Dasheng's training code has an optional random gain (about -6 to +10 dB, off by default); it is not a stated input level.
- We apply one fixed gain to every window and add no floor. `speculative`: the constant output is the release's clamp followed by BatchNorm.
- SoundSpaces 1.0 agents use `log1p` with no clamp (facebookresearch/sound-spaces@287184fd, `tasks/nav.py`). NaVLA2 (felixfjg/NaVLA@436ad6b0, `audio_encoder/spatial_ast_encoder.py`) and Spatial-AST (zszheng147/Spatial-AST@a5638035, `data/dataset.py`) normalise the dry source to -14 dBFS before the room, so a quiet received sound stays quiet. The closest per-window gain found, D2AVN (2612.30171), shares one gain across channels of first-order ambisonics.

## 2. Interspeech

**Scan:** titles of the 2024 to 2026 ISCA Archive editions matched by keyword, then 20 papers opened. No title showed audio-guided navigation or a world action model (titles only).

Closest, all 2026: [SARL probing](https://www.isca-archive.org/interspeech_2026/chen26ba_interspeech.html), [interaural phase](https://www.isca-archive.org/interspeech_2026/chen26da_interspeech.html), [self-supervised spatial representations](https://www.isca-archive.org/interspeech_2026/silverman26_interspeech.html), [binaural front end](https://www.isca-archive.org/interspeech_2026/meng26c_interspeech.html), [HRTF-guided extraction](https://www.isca-archive.org/interspeech_2026/ellinson26_interspeech.html), [audio-visual robot action generation](https://www.isca-archive.org/interspeech_2026/hori26_interspeech.html).

**Training runs reported:** 2 of the 20 state more than one seed (SARL: 3, probe runs; the self-supervised paper: 4). The rest state none (keyword search; the phase paper's "100 seeds" are stimulus draws, not training runs). Interspeech 2026 ran several Spatial Audio sessions. The 2027 paper deadline is 2027-02-09. One seed is common, though our open-loop gap is small (`speculative`: a second seed would help).

**Topic area** (`speculative`; the call lists names only): Speech and Audio Signal Analysis, runner-up Technologies and Systems for New Applications. No special session or challenge fits well. The call asks for speech science and technology, so a paper with no speech angle risks reading as off-scope (`speculative`). The call also desk-rejects papers "entirely developed or written by AI" and ones with non-existing references (https://interspeech2027.org/calls/call_for_papers/).

## 3. References

BibTeX is in `../references.bib` under these keys. Entries that were already there (the SoundSpaces papers, SAVi, the waypoint paper, BAT, SARL among them) are still in their arXiv form, so take the venue from this table. "Preprint" means no peer-reviewed version found (DBLP refused scripted queries). "meta" means only metadata was read.

| Key | Peer-reviewed version | arXiv | Read |
|---|---|---|---|
| huang2026wnm | preprint | 2608.07267 | sections |
| wan2025wan | preprint | 2503.20314 | sections |
| hu2026midashenglmspatial | preprint | 2610.11156 | sections |
| dinkel2024dasheng | Interspeech 2024, pp. 547-551, doi:10.21437/Interspeech.2024-246 | 2406.06992 | abstract only |
| gardner1995hrtf | J. Acoust. Soc. Am. 97(6), 3907-3908, 1995, doi:10.1121/1.412407 | none found | MIT Media Lab KEMAR page (full); journal letter metadata only |
| spatialverse2025interiorgs | dataset card | none found | dataset card sections |
| kerbl2023gaussian | ACM Trans. Graphics 42(4), 2023, doi:10.1145/3592433 | 2308.04079 | abstract only |
| hu2022lora | ICLR 2022 | 2106.09685 | abstract only |
| lipman2023flow | ICLR 2023 | 2210.02747 | abstract only |
| bar2025navigation | CVPR 2025, pp. 15791-15801, doi:10.1109/CVPR52734.2025.01472 | 2412.03572 | abstract only |
| chen2020soundspaces | ECCV 2020, LNCS pp. 17-36, doi:10.1007/978-3-030-58539-6_2; Crossref DOI record | 1912.11474 | abstract only |
| chen2021semantic | CVPR 2021, pp. 15511-15520, doi:10.1109/CVPR46437.2021.01526 | 2012.11583 | abstract only |
| villarcorrales2026avjwm | preprint | 2611.37579 | sections |
| fan2026navla | AAAI 2026, 40(22), pp. 18234-18242, doi:10.1609/aaai.v40i22.38886 | none found | sections, AAAI PDF |
| guo2026rearrangement | preprint | 2611.30171 | sections |
| fan2026listenvla | preprint | 2610.16313 | sections |
| ma2026bisid | preprint | 2611.06074 | sections |
| chen2026sarl | Interspeech 2026, pp. 3894-3898, doi:10.21437/Interspeech.2026-2506 | 2606.05544 | sections |
| chen2026phase | Interspeech 2026, pp. 6015-6020, doi:10.21437/Interspeech.2026-2873 | 2606.14820 | sections |
| zheng2024bat | ICML 2024, PMLR 235:61454-61469 | 2402.01591 | sections |
| wilkinghoff2026dspast | ICASSP 2026, pp. 14747-14751, doi:10.1109/ICASSP55912.2026.11460926 | 2509.13927 | sections (arXiv version) |
| panah2026features | EUSIPCO 2026 (no DOI or pages found); eurasip.org EUSIPCO 2026 session index, ASMSP-P5.2 | 2511.13487 | sections |
| schulz2021hearing | IEEE RA-L 6(2), pp. 2587-2594, 2021, doi:10.1109/LRA.2021.3062254 | 2007.15739 | sections |
| kang2026bcnav | IEEE RO-MAN 2026, pp. 2563-2568, doi:10.1109/RO-MAN72286.2026.11714922 | 2609.37084 | sections (arXiv version) |
| ai2026physhear | preprint | 2612.38003 | sections |
| dinkel2025midashenglm | preprint | 2508.03983 | abstract only |
| miao2026sage | ICLR 2026 | 2510.21307 | abstract only |
| wang2025audio | preprint | 2512.00883 | sections |
| chen2021learning | ICLR 2021 | 2008.09622 | abstract only |
| knapp1976generalized | IEEE TASSP 24(4), pp. 320-327, 1976, doi:10.1109/TASSP.1976.1162830 | none found | metadata only |
| rayleigh1907perception | Phil. Mag. 13(74), pp. 214-232, 1907, doi:10.1080/14786440709463595 | none found | metadata only |
| wang2023learning | IEEE RA-L 2023, doi:10.1109/LRA.2023.3272518 (arXiv metadata) | 2304.10773 | sections |
| kondoh2023multigoal | IROS 2023 (arXiv comment only) | 2308.00219 | sections |
| liu2026reliability | IJCNN 2026 (arXiv comment only) | 2604.02391 | sections |
| li2026generalizable | IJCNN 2026 (arXiv comment only) | 2604.05007 | sections |
| mao2026d2avn | preprint | 2612.30171 | sections |

Cite InteriorGS for the scenes directly (the WNM-3D text was not found to mention it). Wan has no separate 2.2 paper; its README asks for 2503.20314. Do not print D2AVN's "accepted at ICLR 2027" note as published. HearVGo is not in the bib (OpenReview put up a browser check).

## Searched

- alphaXiv discovery, 31 queries: ear or channel swap; binaural audio in navigation, VLA and world (action) models; probing of level, phase and log-mel; non-line-of-sight and occlusion; MiDashengLM-Spatial. About 150 arXiv texts keyword-searched; seven without HTML were not read (2404.01611, 2609.27346, 2610.25599, 2610.41543, 2610.41547, 2611.40705, 2612.08881). 11 web queries.
- Semantic Scholar citer lookups failed for 2606.14820, 2611.37579 and 2611.06074.
- ICASSP, NeurIPS, ICLR and CoRL programmes were not read title by title.
