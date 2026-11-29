# Source clips with clear licences for simulated spatial scenes, and the MIT KEMAR licence (2026-11-29)

Direction: hear-lab. Requested by the planning lead (hear-lab-8c) on 2026-11-29 for the scene generator of the baseline evaluation (`writing/2026-11-26-baseline-evaluation-plan.md`). Written by the literature specialist (hear-literature). Four questions: (1) what earlier spatial-audio datasets used as source clips per class; (2) the licence of each candidate source, quoted; (3) practical fit (several instances per class, length, looping); (4) the MIT KEMAR HRTF licence. The PI has not said which classes matter (asked 2026-12-03), so this covers the common ones.

**How to read the labels.** `verified` = read in the primary text (page, licence file, paper PDF text, metadata API) on 2026-11-29. `secondary` = a search-engine summary or a third-party mirror, not the owner's own text. `recalled` = from memory, not checked. `not read` = searched and not found or blocked. Licence interpretations (what NC, SA, ND allow) are my plain reading of the Creative Commons terms, `recalled`, and are not legal advice. No dataset was downloaded. Pages were fetched with `curl`; paper PDFs from arXiv were converted with `pdftotext` and searched for source-clip and licence words with context, so the papers were **not read in full**; only the passages quoted below were read.

## Short answer

- **KEMAR (question 4): settled.** The owner's own page says the data is "provided free with no restrictions on use, provided the authors are cited". The earlier note in the lab ("no formal licence found") read the abstract paragraph, not the copyright paragraph at the bottom of the same page. The SOFA file the lab uses was opened on 2026-11-29 and its own `License` attribute says the same. Details in section D.
- **Sources used by earlier datasets (question 1).** Most spatial question-answering sets draw source clips from AudioSet or VGGSound (YouTube audio, copyright stays with the uploaders; no usable licence for sharing), plus LibriSpeech for speech. The ones built on freely shareable material are SpatialScaper (FSD50K, music from FMA), Sonic-Bench (Mini LibriSpeech, CC BY 4.0), and the DCASE 2020 set (NIGENS, non-commercial, no-derivatives, so not suitable for us). Table in section A.
- **Best fit for us (questions 2 and 3):** speech: LibriSpeech (CC BY 4.0, many speakers, each speaker is a distinct instance). Animals, household sounds, alarms: ESC-50 and FSD50K, keeping only the clips marked CC0 or CC BY, with the per-clip credit list shipped alongside any shared render. Phones: no good dedicated source found (ESC-50 has no telephone class; the SoundSpaces telephone file has no stated licence). Music: FMA or MTG-Jamendo filtered by per-track licence, or MUSDB18 for lab-only use. Table in section B and per-class view in section C.

## A. What earlier datasets used as source clips

| Dataset (id) | Source clips, per what the text says | Read depth |
|---|---|---|
| RMS-AQA (arXiv 2610.00935), training split | "The dry sources are drawn from AudioSet [14], FSD50K [15], ESC-50 [16], and CHiME-Home [17], filtered to 324 domestic classes (e.g., speech, human activities, appliances," (Sec 2, the sentence continues past the line I captured). Validation and test clips are real recordings: scripted actors, 49 sound classes (Sec 2) | passages searched in the PDF text; `verified` for the quote |
| ST-AudioQA (arXiv 2606.14141) | "We use AudioSet clips (Gemmeke et al., 2017) as monaural event waveforms and spatialize each waveform by rendering it through the SoundSpaces FOA RIRs." Speech and music classes are whatever AudioSet labels cover | passage searched; `verified` |
| BAT / SpatialSoundQA (arXiv 2402.01591) | AudioSet clips (monaural source A_s), convolved with SoundSpaces 2.0 impulse responses | passage searched; `verified` |
| HLR-AVSceneQA (arXiv 2610.21588) | "We use non-speech sounds from VGGSound [40]" and LibriSpeech for speech, official train/test splits of both. Its Appendix F says LibriSpeech "is based on public-domain audiobooks and is distributed under a Creative Commons license" | passage searched; `verified` |
| Sonic-Bench / SonicWorld (arXiv 2610.17131), App A.1 | "Sonic-Bench combines speech from Mini LibriSpeech [38], distributed under CC BY 4.0, with scanned indoor scene meshes from HM3D [39]"; one female and one male voice per dual-source clip, speech mono and cropped to 10 s with about 10 ms fades | passage searched; `verified` |
| SpatialScaper (arXiv 2401.12238), Sec 4 | foreground categories "sourced from the FSD50K dataset [25]; our 'music' tracks come from the FMA dataset [26]". It states the DCASE authors "did not share the music files they used", which is why FMA was used | passage searched; `verified` |
| TAU-NIGENS Spatial Sound Events 2020 (Politis et al., arXiv 2006.01919) | "convolved with isolated sound events from the NIGENs dataset"; NIGENS split 6 / 2 for development and evaluation | passage searched; `verified` |
| STARSS23 (arXiv 2306.09126) | no source clips: real Eigenmike recordings, 13 classes including telephone, music (played from a loudspeaker) and musical instruments (played by participants). MIT licence on the dataset | passage searched; licence by DataCite metadata |
| Sridhar, Guo, Visser (arXiv 2602.16334) | AudioSet Strong labelled clips for the spatial ground truth; Spatial LibriSpeech is also mentioned | passage searched |
| SoundSpaces (AudioGoal) | "mono sound files" in a 13 MB download (soundspaces/README.md); the lab's telephone ring is one of them. What the other files are was not stated in the README I read | README read, `verified` |
| ST-OmniQA (arXiv 2608.09435) | 10 s clips over 75 event classes; the source corpus is not named in the passages I searched | `not read` |

Not checked: the DCASE 2023 to 2025 synthetic-data baselines' source corpus (only SpatialScaper's statement that its recipe follows "DCASE" is above); the SoundSpaces 1.0 paper's source list.

## B. Licence of each candidate source

"Share renders" means: may a scene we synthesise from these clips (clips mixed, filtered, convolved with impulse responses) be handed to someone outside the lab, for example released with a paper. My reading, `recalled` CC terms: CC0 yes; CC BY yes with credit; CC BY-NC yes for non-commercial release with credit; CC BY-NC-SA yes for non-commercial release, with the render itself under the same licence; CC BY-NC-ND the adapted material may not be shared at all (whether mixing and convolving counts as an adaptation of a sound recording under ND is a legal question this note does not settle). Using the clips inside the lab for a paper's evaluation is allowed by every licence below.

### B1. Speech

| Source | Licence as written | Share renders | Fit |
|---|---|---|---|
| LibriSpeech (openslr.org/12) | "License: CC BY 4.0" (openslr page, `verified`); "derived from read audiobooks from the LibriVox project" | yes, credit the corpus (Panayotov et al.) | utterances are single-speaker with speaker ids in the corpus layout (`recalled`); many speakers, so "several sources of one class" can be different speakers; a long scene needs several utterances of the same speaker joined, utterance length about 1 to 35 s (`recalled`) |
| Mini LibriSpeech (openslr.org/31) | "License: CC BY 4.0" (`verified`) | yes | the subset Sonic-Bench used (above); small |
| LibriTTS (openslr.org/60) | "License: CC BY 4.0" (`verified`) | yes | 24 kHz re-segmented LibriSpeech material (`recalled`) |
| VCTK 0.92 (Edinburgh DataShare, handle 10283/3443) | the file `license_text.txt` on the item page opens "Creative Commons License: Attribution 4.0 International" (`verified`) | yes, credit | 110 speakers, about 400 sentences each, studio recordings (item page, `verified`) |
| Common Voice | CC0 per Hugging Face dataset cards and Mozilla's 2019 release post (`secondary`: Mozilla's pages blocked automated fetching) | CC0: yes | user-submitted short sentences, variable quality; download needs a site agreement (`recalled`) |

### B2. Animals, household sounds, alarms (Freesound-derived corpora)

| Source | Licence as written | Share renders | Fit |
|---|---|---|---|
| ESC-50 (Piczak; Harvard Dataverse doi 10.7910/DVN/YDEPUT; repo LICENSE) | "The dataset as a whole is available under the terms of the Creative Commons Attribution-NonCommercial license (http://creativecommons.org/licenses/by-nc/3.0/). The ESC-10 subset is licensed as a Creative Commons Attribution 3.0 Unported ... dataset." Each clip is also listed with its Freesound author and licence tag. I counted the tags in the LICENSE file: 2000 clips = 869 CC0, 901 CC-BY, 170 CC-BY-NC, 60 CC-Sampling+ (`verified`, counted from the file) | non-commercial release with credit for the whole set (BY-NC 3.0). For fewer conditions keep the 1770 CC0 or CC-BY clips and ship the per-clip credit list; that route is my reading of the per-clip tags, not a dataset-level grant, and the per-clip licence versions are not stated. CC BY also asks that changes be marked and the licence linked | 5 s clips, 44.1 kHz, mono (DataCite record, `verified`), 50 classes with 40 clips each. Classes include dog, rooster, pig, cow, cat, hen, sheep, crow, frog, door knock, clock alarm, siren, car horn, church bells, glass breaking, washing machine, vacuum cleaner, footsteps, crying baby, laughing. **No speech, no music, no telephone class** (class list parsed from the LICENSE file) |
| FSD50K (Fonseca et al., arXiv 2010.00475; Zenodo 4060432) | paper: "The dataset is licensed under CC-BY license—nonetheless, each clip has its own specific license (CC0, CC-BY, CC-BY-NC or CC Sampling+, where CC0 and CC-BY amount to 84.7% of the dataset)" (`verified`, paper text). The Zenodo page itself blocked my fetch; DataCite lists only "Open Access" | as ESC-50: filter to CC0 and CC-BY clips by the per-clip licence field in the dataset metadata (the metadata files were not opened) | 51,197 clips, 200 classes from the AudioSet ontology, clip length 0.3 to 30 s (paper table, `verified`); Bark and Meow classes confirmed in the paper text; whether a Telephone or Alarm class is present I did not verify |
| UrbanSound8K | Hugging Face mirror card: `license: cc-by-nc-4.0` (`secondary`); the owner's page I fetched states no licence; clips come from Freesound | non-commercial only, unverified | street sounds (siren, car horn, dog bark, children playing, street music), clips up to 4 s (`recalled`) |
| CHiME-Home (used by RMS-AQA) | archive.org listing: "Attribution-Noncommercial-Share Alike 3.0" (`verified` as the host's licence field) | renders must carry the same licence, non-commercial only | domestic audio recordings, 4 s chunks (`recalled`) |
| Freesound directly (API or site) | Freesound FAQ: three licences in use, "zero (cc0)", "attribution (by)", "attribution noncommercial (by-nc)", plus "sampling plus", which the FAQ says "is being removed by creative commons": "you can do pretty much what you could do with the attribution noncommercial license, but additionally you can't make commercial advertisement with the sound" (`verified`) | CC0 and CC BY clips: yes with credit | unlimited instances and lengths; downloading needs an account or API key, so that is a future step for the lead to approve; each clip then carries its licence field |

Freesound is the origin of ESC-50, UrbanSound8K and FSD50K, so their clip licences are Freesound's, and the "Sampling+" clips (60 of ESC-50) should simply be dropped.

### B3. Alarms and telephones

- ESC-50 "Clock alarm": 40 clips from 36 Freesound recordings; 22 CC0, 9 CC-BY, 4 CC-BY-NC, 5 Sampling+ (counted from the LICENSE file, `verified`), so 31 are CC0 or CC-BY. Also "Siren" (28 recordings), "Car horn", "Church bells".
- Telephone ring: the lab's current file is `data/sounds/1s_all/telephone.wav` from the SoundSpaces sound archive (config of the Step 2 audio check, 1 s, mono, 44.1 kHz). The SoundSpaces repository README says "SoundSpaces is CC-BY-4.0 licensed, as found in the LICENSE file" and that the Matterport3D-based datasets are CC BY-NC-SA 3.0 US; neither statement mentions the sound files, so **the telephone file's own licence and origin are not stated in anything I read** (checked by the planning lead on 2026-11-29: `tar -tf` of the lab's copy of the archive, 460 entries, only wav files under `sounds/1s_all`, `sounds/1s_all_distractor` and `sounds/semantic_splits`; no README, licence or text file of any kind). So the gap stands: no stated licence or origin for the telephone file, in the archive or in the README.
- A real telephone recording appears in STARSS23 (a class there), but those are fixed-room recordings, not dry clips (section A).
- Other leads, not verified: BBC Sound Effects (site says "use them in your own personal/educational projects, or licence them for use"; the actual terms page did not load, so sharing renders is unknown), Sonniss game-audio bundles (page blocked; a search listed a licence PDF I did not open).

### B4. Music

| Source | Licence as written | Share renders | Fit |
|---|---|---|---|
| FMA (Defferrard et al., github.com/mdeff/fma) | "The metadata is released under ... CC BY 4.0 ... We do not hold the copyright on the audio and distribute it under the license chosen by the artist." (`verified`) | depends on the track; filter by the per-track licence column (`recalled` that the metadata has one) and drop ND and NC-ND tracks | used by SpatialScaper for exactly this class (section A); 30 s clips in the small versions and full tracks in the large ones (`recalled`); many artists, so distinct instances are easy |
| MTG-Jamendo | "The audio files are licensed under Creative Commons licenses, see individual licenses for details in `audio_licenses.txt`." and "made available solely for non-commercial research and academic use. Any other use ... requires prior written authorization from Jamendo S.A." (repo README, `verified`) | non-commercial only, per track | full tracks, many artists |
| MUSDB18 / MUSDB18-HQ (sigsep) | "MUSDB18 can be used for academic purposes only, with multiple of its tracks licensed under a Creative Commons Non-Commercial Share Alike license (BY-NC-SA)." (source-separation tutorial page, `verified`, a third-party description; the Zenodo licence text was blocked) | treat as lab-only until the Zenodo text is read | 150 songs with separate stems (drums, bass, vocals, other): stems of one song are different instruments playing together, which is natural for "several sources"; the stems are the same class "music", not independent instances |
| MedleyDB | "a dataset of annotated, royalty-free multitrack recordings for noncommercial and academic research" (NYU MARL page, `verified`) | non-commercial; terms for redistributing derived audio not read | multitrack, access by request (`recalled`) |
| NSynth | CC BY 4.0 (`secondary`: search summary citing Magenta's page; the page's licence text did not come through my fetch) | yes with credit if confirmed | 4 s single notes, not music in the sense of a track |

### B5. Datasets that need a closer look before use

- **AudioSet / VGGSound** (used by BAT, ST-AudioQA, RMS-AQA, HLR): AudioSet's download page lists YouTube video ids, times and labels, not audio (page read, `verified`). VGGSound's page says: "The VGG-Sound dataset is available to download for commercial/research purposes under a Creative Commons Attribution 4.0 International License. The copyright remains with the original owners of the video." and "The download links for the VGG-Sound dataset is no longer available from this website." (`verified`). So, in my reading of the page, the licence covers the list, the audio stays with the uploaders, and the clips would have to be pulled from YouTube. Not suited to releasing renders.
- **NIGENS** (DCASE 2020 source): DataCite lists "Creative Commons Attribution Non Commercial No Derivatives 4.0 International" for the NIGENS database (doi 10.5281/zenodo.2535878) and "Creative Commons Attribution Non Commercial 4.0 International" for the TAU-NIGENS Spatial Sound Events 2020 dataset (doi 10.5281/zenodo.4064792) (`verified`, DataCite API; the Zenodo pages blocked automated fetching). The no-derivatives term would block sharing any render made from the NIGENS clips (my reading).

## C. Per-class view for the scene generator

| Class | Candidate sources, in order | Several different instances? | Length and looping |
|---|---|---|---|
| Speech | LibriSpeech (also Mini LibriSpeech, VCTK) | yes: each speaker is one instance; Sonic-Bench used one female and one male voice, so the "two voices" design has precedent | utterances are seconds long; a 120 s scene needs several utterances of one speaker, with natural pauses, not a loop |
| Animals | ESC-50 (dog 38 distinct source recordings in 40 clips; rooster 33; cat 27; cow 27; pig 21; sheep 20), then FSD50K | yes by recording; the clips from one recording are different events of the same animal, so use different recordings for "different instances" | 5 s clips; to fill 10 to 120 s repeat with random gaps, or use longer FSD50K clips (up to 30 s) |
| Household objects | ESC-50 (door knock 36 recordings, clock tick 40, vacuum cleaner 30, washing machine 26, mouse click 38, keyboard typing 37), then FSD50K | yes | the sustained ones (vacuum, washing machine, clock tick) loop; the impulsive ones (knock, click) repeat |
| Alarms | ESC-50 clock alarm (31 CC0 or CC-BY clips) and siren; FSD50K if its alarm classes are present (not checked) | yes (36 recordings for clock alarm) | alarm clips are naturally periodic, so looping is plausible (my judgement, `speculative`) |
| Phones | no verified source; the SoundSpaces telephone ring has no stated licence | not for one 1 s file | looped in Step 2 |
| Music | FMA (filtered by track licence), MTG-Jamendo, or MUSDB18 for lab-only | yes | tracks of minutes, so no looping needed |

The per-class counts in the table are my counts of Freesound ids in the ESC-50 LICENSE file (`verified`, computed 2026-11-29); "distinct recordings" is how many different Freesound files the 40 clips came from. ESC-50's README says the folds keep "fragments from the same original source file" together, so the clips from one recording are not independent.

Whether ESC-50's 5 s clips are padded with silence when the event is shorter was not checked (affects looping).

## D. MIT KEMAR HRTF licence

- **File in use.** `mit_kemar_normal_pinna.sofa`, from `https://sofacoustics.org/data/database/mit/` (directory listing read 2026-11-29: two files, `mit_kemar_large_pinna.sofa` and `mit_kemar_normal_pinna.sofa`, 1.1 MB each, modified 2020-03-24). The SOFA conventions site lists it as "MIT-KEMAR : HRTFs from MIT of the KEMAR dummy head. Reference HRTFs used in many publications." (`verified`).
- **The original measurements: owner's statement, `verified`.** Fetched 2026-11-29 from `https://sound.media.mit.edu/resources/KEMAR.html`, bottom of the page: "This data is Copyright 1994 by the MIT Media Laboratory. It is provided free with no restrictions on use, provided the authors are cited when the data is used in any research or commercial application." The archive's text documentation (`hrtfdoc.txt`, section "Usage restrictions") says the same: "This HRTF data is Copyright 1994 by the MIT Media Lab. It is provided without any usage restrictions. We request that you cite the authors when using this data for research or commercial applications." Authors: Bill Gardner and Keith Martin, MIT Media Lab Machine Listening Group, measurements completed May 1994, last revised July 2000 (page). The page says the report is available "as Perceptual Computing Technical Report #280"; the journal reference is confirmed by the SOFA file's `References` attribute (below).
- **What this changes.** The earlier lab note ("MIT's page says the measurements are 'made available to the research community'; no formal licence found", `LOG.md` 2026-11-20, decision 003) came from the abstract paragraph. The copyright paragraph is lower on the same page. Reading: use in a paper and sharing renders made with it are both permitted, with a citation as the only condition. The grant covers "use"; it does not mention redistributing the HRTF set itself, so shipping the SOFA file alongside renders is not explicitly covered (the renders contain filtered audio, not the HRTF set). This is a plain-language grant, not a standard licence text (not "MIT License"), which a lawyer might still call informal; it is the owner's own wording.
- **The SOFA file's own metadata: read 2026-11-29, `verified`.** The owner (via the planning lead, 2026-11-29: "yes go for it") allowed one download of this file. Fetched from `https://sofacoustics.org/data/database/mit/mit_kemar_normal_pinna.sofa` into a new folder in the scratchpad; 1171764 bytes, sha256 `e7035994f5fd754058424c061380ee92b1d5ed58fccef2887a4266916616acdf`, the same size and sha256 the lab logged on 2026-11-20 (`LOG.md`, route A checks); HDF5 signature present. Treated as untrusted data: only the root attributes were read (h5py in an isolated interpreter, no data arrays opened). Attributes verbatim:
  - `License` = "This HRTF data is provided without any usage restrictions. It is requested that you cite Gardner and Martin (1995) when using this data for research or commercial applications."
  - `Comment` = "Converted by Piotr Majdak (piotr@majdak.com) and Michael Mihocic, Acoustics Research Institute, OeAW"
  - `AuthorContact` = "piotr@majdak.com" (the converter, not the measurement authors)
  - `Organization` = "MIT Media Lab"; `DatabaseName` = "MIT"; `ListenerShortName` = "KEMAR, normal pinna"; `Origin` = "http://sound.media.mit.edu/resources/KEMAR.html"; `History` = "Converted from the MIT database"
  - `References` = "Gardner, W. G., and Martin, K. D. (1995). \"HRTF measurements of a KEMAR,\" J Acoust Soc Am 97, 3907-3908."
  - Format: `SOFAConventions` = "SimpleFreeFieldHRIR" 1.0, `DataType` = "FIR", `RoomType` = "free field"; `DateCreated` = "1999-11-16 20:01:52", `DateModified` = "2020-03-24 13:46:08"; `APIName` = "ARI SOFA API for Matlab/Octave" 1.1.1; `ApplicationName` = "ARI converter".
  - Also present: `Conventions` = "SOFA", `Version` = "1.0", `SOFAConventionsVersion` = "1.0", `Title` = "HRTF", `ApplicationVersion` empty.
  - There is no attribute named `Rights` or `Author` in this file.
  The conversion's licence statement matches the original: no usage restrictions, citation requested. It asks for the 1995 journal paper (Gardner and Martin, JASA 97(6), 3907-3908), which the file itself gives, so cite that (and the 1994 technical report if wanted). Whether the SOFA file itself may be redistributed is still not answered in words by either source ("without any usage restrictions" is the nearest). **Settled.**
- **Citation to ship with any render:** Gardner, W. G. and Martin, K. D. (1995), "HRTF measurements of a KEMAR," J Acoust Soc Am 97, 3907-3908 (as written in the SOFA file's `References` attribute); the original report is MIT Media Lab Perceptual Computing Technical Report #280, 1994 (from the owner's page).

## E. Not found or not checked

- The Zenodo pages (FSD50K, NIGENS, MUSDB18, MedleyDB) blocked automated access, so the dataset-level licence text of those four was taken from papers, DataCite or third-party descriptions where marked.
- Per-clip licence fields of FSD50K and FMA (inside the downloads, not opened).
- Whether FSD50K contains telephone and alarm classes.
- Common Voice, NSynth: licence from search summaries only.
- BBC Sound Effects and Sonniss terms.
- The SoundSpaces sound archive's contents and the licence of the telephone file.
- ST-OmniQA's source corpus; the DCASE 2023 to 2025 baselines' source corpora.
- Papers were searched by passage, not read in full; what a dataset "used" is only as good as the sentence quoted.
- No `references.bib` entries added: the ids above are from the pages and the arXiv ids were taken from the papers' own pages; nothing was checked against the arXiv API in this pass.
