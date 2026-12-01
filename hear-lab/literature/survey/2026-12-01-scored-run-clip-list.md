# Clip list for the scored run (2026-12-01)

Asked by the planning lead (hear-lab-8c), 2026-12-01, for the scored run of `hear-lab/experiments/2026-12-01-scored-run-10s/PLAN.md` (PR #117, section 2). It extends the listening-batch list (`2026-11-30-listening-batch-clip-list.md`, PR #110), whose licence reasoning, sources and caveats apply unchanged. No audio was downloaded. Labels: **verified** = read on 2026-12-01 in the named source; **secondary** = third-party copy; **speculative** = my guess; **unknown** = no metadata gives it.

## Short answer

- **Speech: 40 utterances, one per LibriSpeech dev-clean speaker (20 F, 20 M)**, each 40 to 51 words (exceptions: speaker 3081 with 36 and 7850 with 77). All CC BY 4.0. Length is **not** in any metadata I can read; the word count suggests about 14 to 16 s (speculative, 2.8 words per second). **hear-experiment has the archive: please have it measure the 40 lengths** (a one-line request is in the report).
- **Non-speech: 4 classes, 5 clips each, 20 clips, all CC0 on both ESC-50's LICENSE file and the Freesound page** (read 2026-12-01). Classes: vacuum cleaner, washing machine, alarm clock, dog. Five different authors per class, one clip per Freesound source recording. CC0 means no attribution is required; no CC-BY clips were needed.
- Continuous or not: **unknown from metadata** for every clip. Expectation (speculative, from the sound type and from the long source recordings): vacuum cleaner and washing machine are continuous machine sounds (washing machine may move between fill, tumble and spin within its source); alarm clock and dog are bursty with silent gaps. The generator's quiet-frame share will measure it.
- Same licence reading as PR #110: scored scenes and sharing renders are allowed on my reading (not legal advice). Which classes are scored is the PI's answer on 2026-12-03.

## Changes found while rechecking

- ESC-50 head is still commit `33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6` (verified); the sizes of all 20 files are 441044 bytes (verified in the tree listing); that equals 5 s of mono 16-bit 44.1 kHz audio plus a 44-byte header (inferred, no audio read).
- Two ESC-50 clips are not usable: `3-152020` (vacuum, winsx87): its Freesound page is gone ("Page not found"), so the licence cannot be confirmed. `5-231551` (vacuum): CC BY 4.0 on Freesound, CC0 in ESC-50 (already dropped in PR #110).
- Two clips have an author name that differs between ESC-50 and Freesound today (`3-148297`, `3-180977`; Freesound now shows Felfa for `3-148297` and SuperStudioBR for `3-180977`, ESC-50 says are16ocean and Suprasummun; probably renamed accounts, unconfirmed). I did not use them, to keep the credit trivial.
- Freesound source recordings shorter than 5 s were left out (a 5 s ESC-50 clip cut from them must be padded or repeated, how unknown); the shortest source used is 5.5 s (`3-155312`).

## Non-speech clips (ESC-50, all CC0)

Download: `https://raw.githubusercontent.com/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/audio/<file>`. Published check: the git blob SHA-1 below and the size (`git hash-object <file>`); sha256 has to be recorded on the machine. Attribution: none required (CC0); courtesy credit "ESC-50 (Piczak, doi 10.7910/DVN/YDEPUT), Freesound user <author>, CC0".

| clip id (suggest) | ESC-50 file | class | Freesound id / author / title | Freesound source length | blob SHA-1 | size |
|---|---|---|---|---|---|---|
| esc_vacuum_181999 | 4-181999-A-36.wav | vacuum_cleaner | 181999 / ohrpilot / "Vacuum cleaner type Bomann 2300 Watt" | 0:37.313 | 1102ab0255ddb5dc203eb1e89acd4c67a5725d18 | 441044 |
| esc_vacuum_194680 | 4-194680-A-36.wav | vacuum_cleaner | 194680 / sundet7 / "vacuum cleaner.wav" | 0:54.218 | c90b5fd2cbbf65ceaa16a8398925fa522a98d5ed | 441044 |
| esc_vacuum_141681 | 2-141681-A-36.wav | vacuum_cleaner | 141681 / DJ Burnham / "Vacuum Cleaner in use.aif" | 0:43.500 | 8d68b6c16d791584d1bd4941d2273a2d10a2f8be | 441044 |
| esc_vacuum_159348 | 3-159348-A-36.wav | vacuum_cleaner | 159348 / Huminaatio / "Vacuum Cleaner 01 - " | 1:10.593 | 71c2d59de55d0cacd9b4ca6daa878e6462cf1e18 | 441044 |
| esc_vacuum_146200 | 4-146200-A-36.wav | vacuum_cleaner | 146200 / brumbar / "Vacuum Cleaner.wav" | 0:28.786 | 8f45b5dd557ea0d70521de16197b891517fbbe42 | 441044 |
| esc_washing_32373 | 1-32373-A-35.wav | washing_machine | 32373 / Walter_Odington / "Washing Machine.wav" | 1:34.180 | c976a37cb961e4aff31f254ec8f0c3db010f5899 | 441044 |
| esc_washing_51173 | 2-51173-A-35.wav | washing_machine | 51173 / RutgerMuller / "Washing Machine.wav" | 0:55.398 | 6f42416fc31e114cc546925e9597cdf83d73afe2 | 441044 |
| esc_washing_182710 | 3-182710-A-35.wav | washing_machine | 182710 / FEAMEIS / "washing machine000.aif" | 1:24.640 | e394894023595723bc2f9054beab77c44b5c9aab | 441044 |
| esc_washing_223810 | 5-223810-A-35.wav | washing_machine | 223810 / poorenglishjuggler / "Washing Machine.WAV" | 1:24.213 | f4c2711bc311ea76f4dd6db6bd718dad649a525f | 441044 |
| esc_washing_238021 | 5-238021-A-35.wav | washing_machine | 238021 / eaglechopper / "Washing machine" | 1:12.409 | da4d410dd3d0eba6b46f731e044cedb1bd986e17 | 441044 |
| esc_clock_169508 | 4-169508-A-37.wav | clock_alarm | 169508 / Olalr / "Alarm Clock (High Quality).wav" | 1:13.000 | 6ad6ed87ff689ff72fb93e25faa15e8b009a469d | 441044 |
| esc_clock_14262 | 1-14262-A-37.wav | clock_alarm | 14262 / xyzr_kx / "alarm_clock.wav" | 0:07.782 | 002a5857febaa882dc86fc18383f6fa06cd92b18 | 441044 |
| esc_clock_120526 | 3-120526-A-37.wav | clock_alarm | 120526 / PlayPauseAndRewind / "Alarm Clock's alarm on.wav" | 0:32.728 | a21f74c7fe025d1cab0980d56b81c7605f883061 | 441044 |
| esc_clock_219242 | 5-219242-A-37.wav | clock_alarm | 219242 / ZyryTSounds / "alarm clock.wav" | 0:40.425 | be3433b6d43deeae92edc227fd6264c520d30590 | 441044 |
| esc_clock_210612 | 5-210612-A-37.wav | clock_alarm | 210612 / mefrancis13 / "Alarm Clock" | 0:17.307 | ea6db0c1189b0cda8aa68bc4ab38a9c2cdcb8170 | 441044 |
| esc_dog_155312 | 3-155312-A-0.wav | dog | 155312 / Jace / "Dog Barking" | 0:05.491 | 111a621fcbaf8bf2975d4c7f74ba6a3528dde76e | 441044 |
| esc_dog_184575 | 4-184575-A-0.wav | dog | 184575 / magnus589 / "Dog barking outside" | 0:13.023 | 2fed2c957b743de546df489ebe90242aab95c4ec | 441044 |
| esc_dog_192236 | 4-192236-A-0.wav | dog | 192236 / Ligidium / "Miniature Dachshund Bark - Indoors.wav" | 0:26.297 | 88618e9d65c74bd42aed6bc0e452f0062787e1d1 | 441044 |
| esc_dog_208030 | 5-208030-A-0.wav | dog | 208030 / Mewsel / "Chihuahua Barks" | 0:19.164 | a2cd0eee56099c83e4d580d3ce3903e6496af5c9 | 441044 |
| esc_dog_207124 | 4-207124-A-0.wav | dog | 207124 / ahill86 / "DogBARKING.wav" | 0:13.165 | a0f603ea031b1b82237d713c30d9112501c13acd | 441044 |

Use in scored scenes: licence yes. Share outside the lab: licence yes.

## Speech clips (LibriSpeech dev-clean, CC BY 4.0)

Licence, download and credit exactly as in PR #110: openslr.org/12, `dev-clean.tar.gz` md5 `42e2234ba48799c1f50f24a7926300a1` (`md5sum.txt` on openslr, read 2026-11-30 and again by the reviewer on 2026-12-01: matches); credit "LibriSpeech ASR corpus (Panayotov, Chen, Povey, Khudanpur, ICASSP 2015), CC BY 4.0, openslr.org/12; clips looped, mixed to one channel, level-normalised and spatialised". Utterance ids and word counts come from the Hugging Face dataset viewer rows for `openslr/librispeech_asr`, config `clean`, split `validation` (2703 rows, verified today). Speaker sex from a third-party copy of SPEAKERS.TXT (gist, **secondary**; all 40 dev-clean speakers listed, 20 F and 20 M by that copy). I chose per speaker the shortest utterance with 40 to 55 words (ties broken by numeric id), so every speaker has one except 3081 and 7850, where the longest utterance was taken (36 and 77 words).

| clip id (suggest) | file id | sex (secondary) | words | est. length (speculative) |
|---|---|---|---|---|
| ls_84_121550_0013 | 84-121550-0013 | F | 45 | ~16 s |
| ls_174_50561_0008 | 174-50561-0008 | M | 42 | ~15 s |
| ls_251_136532_0003 | 251-136532-0003 | M | 44 | ~16 s |
| ls_422_122949_0034 | 422-122949-0034 | M | 40 | ~14 s |
| ls_652_130726_0021 | 652-130726-0021 | M | 43 | ~15 s |
| ls_777_126732_0005 | 777-126732-0005 | M | 40 | ~14 s |
| ls_1272_128104_0009 | 1272-128104-0009 | M | 43 | ~15 s |
| ls_1462_170145_0000 | 1462-170145-0000 | F | 41 | ~15 s |
| ls_1673_143396_0000 | 1673-143396-0000 | F | 40 | ~14 s |
| ls_1919_142785_0011 | 1919-142785-0011 | F | 41 | ~15 s |
| ls_1988_148538_0001 | 1988-148538-0001 | F | 40 | ~14 s |
| ls_1993_147149_0024 | 1993-147149-0024 | F | 40 | ~14 s |
| ls_2035_152373_0009 | 2035-152373-0009 | F | 43 | ~15 s |
| ls_2078_142845_0031 | 2078-142845-0031 | M | 41 | ~15 s |
| ls_2086_149220_0010 | 2086-149220-0010 | M | 41 | ~15 s |
| ls_2277_149874_0000 | 2277-149874-0000 | F | 51 | ~18 s |
| ls_2412_153947_0006 | 2412-153947-0006 | F | 41 | ~15 s |
| ls_2428_83699_0000 | 2428-83699-0000 | M | 41 | ~15 s |
| ls_2803_154328_0015 | 2803-154328-0015 | M | 46 | ~16 s |
| ls_2902_9006_0003 | 2902-9006-0003 | M | 40 | ~14 s |
| ls_3000_15664_0010 | 3000-15664-0010 | M | 42 | ~15 s |
| ls_3081_166546_0030 | 3081-166546-0030 | F | 36 | ~13 s |
| ls_3170_137482_0038 | 3170-137482-0038 | M | 42 | ~15 s |
| ls_3536_8226_0005 | 3536-8226-0005 | F | 42 | ~15 s |
| ls_3576_138058_0000 | 3576-138058-0000 | F | 41 | ~15 s |
| ls_3752_4944_0022 | 3752-4944-0022 | M | 46 | ~16 s |
| ls_3853_163249_0017 | 3853-163249-0017 | F | 41 | ~15 s |
| ls_5338_24615_0005 | 5338-24615-0005 | F | 42 | ~15 s |
| ls_5536_43358_0017 | 5536-43358-0017 | M | 45 | ~16 s |
| ls_5694_64029_0024 | 5694-64029-0024 | M | 41 | ~15 s |
| ls_5895_34622_0011 | 5895-34622-0011 | F | 40 | ~14 s |
| ls_6241_61943_0027 | 6241-61943-0027 | M | 49 | ~18 s |
| ls_6295_244435_0016 | 6295-244435-0016 | M | 40 | ~14 s |
| ls_6313_76958_0021 | 6313-76958-0021 | F | 40 | ~14 s |
| ls_6319_64726_0018 | 6319-64726-0018 | F | 42 | ~15 s |
| ls_6345_93306_0022 | 6345-93306-0022 | F | 40 | ~14 s |
| ls_7850_73752_0003 | 7850-73752-0003 | F | 77 | ~28 s |
| ls_7976_110523_0017 | 7976-110523-0017 | M | 46 | ~16 s |
| ls_8297_275154_0014 | 8297-275154-0014 | M | 45 | ~16 s |
| ls_8842_302203_0004 | 8842-302203-0004 | F | 40 | ~14 s |

## Paste-ready entries for clips.yaml

Same fields as PR #110. `sha256` is filled on the machine after the fetch. `use: scored` is the licence position; whether a class is scored is the lead's call after the PI.

```yaml
  - id: ls_84_121550_0013
    class: speech
    path: 84-121550-0013.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 84-121550-0013 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_174_50561_0008
    class: speech
    path: 174-50561-0008.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 174-50561-0008 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_251_136532_0003
    class: speech
    path: 251-136532-0003.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 251-136532-0003 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_422_122949_0034
    class: speech
    path: 422-122949-0034.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 422-122949-0034 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_652_130726_0021
    class: speech
    path: 652-130726-0021.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 652-130726-0021 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_777_126732_0005
    class: speech
    path: 777-126732-0005.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 777-126732-0005 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_1272_128104_0009
    class: speech
    path: 1272-128104-0009.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 1272-128104-0009 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_1462_170145_0000
    class: speech
    path: 1462-170145-0000.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 1462-170145-0000 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_1673_143396_0000
    class: speech
    path: 1673-143396-0000.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 1673-143396-0000 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_1919_142785_0011
    class: speech
    path: 1919-142785-0011.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 1919-142785-0011 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_1988_148538_0001
    class: speech
    path: 1988-148538-0001.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 1988-148538-0001 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_1993_147149_0024
    class: speech
    path: 1993-147149-0024.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 1993-147149-0024 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_2035_152373_0009
    class: speech
    path: 2035-152373-0009.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 2035-152373-0009 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_2078_142845_0031
    class: speech
    path: 2078-142845-0031.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 2078-142845-0031 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_2086_149220_0010
    class: speech
    path: 2086-149220-0010.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 2086-149220-0010 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_2277_149874_0000
    class: speech
    path: 2277-149874-0000.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 2277-149874-0000 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_2412_153947_0006
    class: speech
    path: 2412-153947-0006.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 2412-153947-0006 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_2428_83699_0000
    class: speech
    path: 2428-83699-0000.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 2428-83699-0000 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_2803_154328_0015
    class: speech
    path: 2803-154328-0015.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 2803-154328-0015 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_2902_9006_0003
    class: speech
    path: 2902-9006-0003.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 2902-9006-0003 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_3000_15664_0010
    class: speech
    path: 3000-15664-0010.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 3000-15664-0010 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_3081_166546_0030
    class: speech
    path: 3081-166546-0030.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 3081-166546-0030 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_3170_137482_0038
    class: speech
    path: 3170-137482-0038.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 3170-137482-0038 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_3536_8226_0005
    class: speech
    path: 3536-8226-0005.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 3536-8226-0005 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_3576_138058_0000
    class: speech
    path: 3576-138058-0000.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 3576-138058-0000 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_3752_4944_0022
    class: speech
    path: 3752-4944-0022.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 3752-4944-0022 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_3853_163249_0017
    class: speech
    path: 3853-163249-0017.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 3853-163249-0017 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_5338_24615_0005
    class: speech
    path: 5338-24615-0005.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 5338-24615-0005 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_5536_43358_0017
    class: speech
    path: 5536-43358-0017.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 5536-43358-0017 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_5694_64029_0024
    class: speech
    path: 5694-64029-0024.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 5694-64029-0024 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_5895_34622_0011
    class: speech
    path: 5895-34622-0011.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 5895-34622-0011 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_6241_61943_0027
    class: speech
    path: 6241-61943-0027.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 6241-61943-0027 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_6295_244435_0016
    class: speech
    path: 6295-244435-0016.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 6295-244435-0016 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_6313_76958_0021
    class: speech
    path: 6313-76958-0021.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 6313-76958-0021 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_6319_64726_0018
    class: speech
    path: 6319-64726-0018.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 6319-64726-0018 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_6345_93306_0022
    class: speech
    path: 6345-93306-0022.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 6345-93306-0022 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_7850_73752_0003
    class: speech
    path: 7850-73752-0003.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 7850-73752-0003 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_7976_110523_0017
    class: speech
    path: 7976-110523-0017.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 7976-110523-0017 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_8297_275154_0014
    class: speech
    path: 8297-275154-0014.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 8297-275154-0014 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: ls_8842_302203_0004
    class: speech
    path: 8842-302203-0004.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 8842-302203-0004 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored
  - id: esc_vacuum_181999
    class: vacuum_cleaner
    path: 4-181999-A-36.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 1102ab0255ddb5dc203eb1e89acd4c67a5725d18, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/4-181999-A-36.wav; Freesound 181999
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-12-01)
    use: scored
  - id: esc_vacuum_194680
    class: vacuum_cleaner
    path: 4-194680-A-36.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 c90b5fd2cbbf65ceaa16a8398925fa522a98d5ed, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/4-194680-A-36.wav; Freesound 194680
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-12-01)
    use: scored
  - id: esc_vacuum_141681
    class: vacuum_cleaner
    path: 2-141681-A-36.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 8d68b6c16d791584d1bd4941d2273a2d10a2f8be, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/2-141681-A-36.wav; Freesound 141681
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-12-01)
    use: scored
  - id: esc_vacuum_159348
    class: vacuum_cleaner
    path: 3-159348-A-36.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 71c2d59de55d0cacd9b4ca6daa878e6462cf1e18, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/3-159348-A-36.wav; Freesound 159348
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-12-01)
    use: scored
  - id: esc_vacuum_146200
    class: vacuum_cleaner
    path: 4-146200-A-36.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 8f45b5dd557ea0d70521de16197b891517fbbe42, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/4-146200-A-36.wav; Freesound 146200
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-12-01)
    use: scored
  - id: esc_washing_32373
    class: washing_machine
    path: 1-32373-A-35.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 c976a37cb961e4aff31f254ec8f0c3db010f5899, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/1-32373-A-35.wav; Freesound 32373
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-12-01)
    use: scored
  - id: esc_washing_51173
    class: washing_machine
    path: 2-51173-A-35.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 6f42416fc31e114cc546925e9597cdf83d73afe2, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/2-51173-A-35.wav; Freesound 51173
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-12-01)
    use: scored
  - id: esc_washing_182710
    class: washing_machine
    path: 3-182710-A-35.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 e394894023595723bc2f9054beab77c44b5c9aab, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/3-182710-A-35.wav; Freesound 182710
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-12-01)
    use: scored
  - id: esc_washing_223810
    class: washing_machine
    path: 5-223810-A-35.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 f4c2711bc311ea76f4dd6db6bd718dad649a525f, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/5-223810-A-35.wav; Freesound 223810
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-12-01)
    use: scored
  - id: esc_washing_238021
    class: washing_machine
    path: 5-238021-A-35.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 da4d410dd3d0eba6b46f731e044cedb1bd986e17, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/5-238021-A-35.wav; Freesound 238021
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-12-01)
    use: scored
  - id: esc_clock_169508
    class: clock_alarm
    path: 4-169508-A-37.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 6ad6ed87ff689ff72fb93e25faa15e8b009a469d, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/4-169508-A-37.wav; Freesound 169508
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-12-01)
    use: scored
  - id: esc_clock_14262
    class: clock_alarm
    path: 1-14262-A-37.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 002a5857febaa882dc86fc18383f6fa06cd92b18, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/1-14262-A-37.wav; Freesound 14262
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-12-01)
    use: scored
  - id: esc_clock_120526
    class: clock_alarm
    path: 3-120526-A-37.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 a21f74c7fe025d1cab0980d56b81c7605f883061, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/3-120526-A-37.wav; Freesound 120526
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-12-01)
    use: scored
  - id: esc_clock_219242
    class: clock_alarm
    path: 5-219242-A-37.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 be3433b6d43deeae92edc227fd6264c520d30590, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/5-219242-A-37.wav; Freesound 219242
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-12-01)
    use: scored
  - id: esc_clock_210612
    class: clock_alarm
    path: 5-210612-A-37.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 ea6db0c1189b0cda8aa68bc4ab38a9c2cdcb8170, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/5-210612-A-37.wav; Freesound 210612
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-12-01)
    use: scored
  - id: esc_dog_155312
    class: dog
    path: 3-155312-A-0.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 111a621fcbaf8bf2975d4c7f74ba6a3528dde76e, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/3-155312-A-0.wav; Freesound 155312
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-12-01)
    use: scored
  - id: esc_dog_184575
    class: dog
    path: 4-184575-A-0.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 2fed2c957b743de546df489ebe90242aab95c4ec, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/4-184575-A-0.wav; Freesound 184575
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-12-01)
    use: scored
  - id: esc_dog_192236
    class: dog
    path: 4-192236-A-0.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 88618e9d65c74bd42aed6bc0e452f0062787e1d1, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/4-192236-A-0.wav; Freesound 192236
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-12-01)
    use: scored
  - id: esc_dog_208030
    class: dog
    path: 5-208030-A-0.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 a2cd0eee56099c83e4d580d3ce3903e6496af5c9, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/5-208030-A-0.wav; Freesound 208030
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-12-01)
    use: scored
  - id: esc_dog_207124
    class: dog
    path: 4-207124-A-0.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 a0f603ea031b1b82237d713c30d9112501c13acd, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/4-207124-A-0.wav; Freesound 207124
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-12-01)
    use: scored
```

## Not checked

- Utterance lengths (hear-experiment to measure) and quiet stretches of every clip (unknown).
- Speaker sex against the official SPEAKERS.TXT (the third-party copy covers all 40 speakers; hear-experiment has the archive and was asked).
- Whether the whole-set CC BY-NC of ESC-50 binds its CC0-tagged clips (a reading, as in PR #110); Freesound-direct downloads would avoid the question.
- The author text of the openslr page was not re-read.
- No papers read; this is a metadata and licence task.
