# Clip list for the scene generator's listening batch (2026-11-30)

Asked by the planning lead (hear-lab-8c), 2026-11-30, on the lead's "yeah that sounds fine on the literature picking". For `hear-lab/experiments/2026-11-29-scene-generator/clips.yaml` (PR #106; PLAN sections 3 and 6). Built on the licence survey `2026-11-29-source-clips-and-kemar-licence.md` (PR #104, #107). No audio was downloaded. Everything below comes from licence files, dataset metadata, the GitHub tree listing and Freesound's HTML pages, all read on 2026-11-30.

Labels: **verified** = read today in the named source; **secondary** = from a copy that is not the owner's; **recalled** = from memory, not checked; **unknown** = no metadata gives it. Licence readings are mine, not legal advice.

## Short answer

Five core clips cover what the generator needs: three LibriSpeech speakers (for (c) hard, three distinct clips of one class), one vacuum-cleaner clip and one alarm-clock clip (for (b) two different classes and (c) control three different classes: speech, vacuum, alarm). Four spare ESC-50 clips (a second vacuum, a second alarm, two dog barks) are listed. All are CC BY 4.0 (speech) or CC0 (ESC-50 clips); on my reading the licence allows scored scenes and sharing renders outside the lab. Which class is scored waits for the PI (2026-12-03).

Two things the lead should know:

1. **ESC-50's per-clip licence tags are a snapshot.** One clip I first picked (`5-231551-A-36`, vacuum, user MrAuralization) is tagged CC0 in ESC-50's LICENSE file but its Freesound page now says CC BY 4.0 (verified 2026-11-30). I dropped it. For each ESC-50 clip below I re-read the Freesound page today and it says CC0; still, the Freesound page is the one to trust, and a re-check before any release is cheap.
2. **Clip lengths and quiet stretches are not in any metadata.** ESC-50 clips are all 5 s (file size 441044 bytes = 44-byte header + 5 s of 16-bit mono at 44.1 kHz, verified in the tree listing); how much of each 5 s is quiet is unknown. LibriSpeech utterance lengths are not in the metadata I could read without opening the archive. The generator already records the quiet-frame share of each clip, so it will measure both on first load.

## Speech: LibriSpeech dev-clean (CC BY 4.0)

- Licence: `info.txt` and the dataset page at openslr.org/12 say "CC BY 4.0" (verified 2026-11-30). CC BY 4.0: credit, link the licence, mark changes (loop, mono, level, spatialisation count as changes). Use in a paper and sharing renders: yes with that credit (recalled reading).
- Source: dev-clean, the "clean" development set, 40 speakers; its utterance ids and transcripts were listed from the Hugging Face dataset viewer API (`openslr/librispeech_asr`, config `clean`, split `validation`), 2703 utterances, 54,402 words counted today (verified). That listing is metadata only; no audio fetched.
- Download: https://www.openslr.org/resources/12/dev-clean.tar.gz (322M on the index page). Published checksum: **md5 42e2234ba48799c1f50f24a7926300a1** (`md5sum.txt` and `checksum.md5`, both verified). No per-file checksum is published; sha256 per clip has to be recorded on the machine. Inside the archive the file is `LibriSpeech/dev-clean/<speaker>/<chapter>/<id>.flac` (recalled layout), 16 kHz (the viewer lists sampling rate 16000, verified), so the generator's 44.1 kHz conversion adds no content above 8 kHz.
- Speaker sex from a third-party copy of SPEAKERS.TXT (gist, **secondary**; I did not find the official file without downloading the archive): 1272 M, 2277 F, 251 M.
- Length: **unknown from metadata.** From the transcripts I picked utterances of 36 to 39 words. At about 2.8 words per second (**speculative**: 54,402 words in dev-clean over a recalled 5.4 h) that is about 13 to 14 s, so a 10 s scene would not loop them. Real length: measure on load.
- Quiet stretches: unknown. Read speech has pauses between phrases; the generator's quiet-frame share will show them.

| clip id (suggest) | file id | speaker | sex (secondary) | words | transcript (verified, viewer) |
|---|---|---|---|---|---|
| ls_1272_135031_0024 | 1272-135031-0024 | 1272 | M | 38 | "HAVING RETURNED TO THE ROYAL CAVERN KALIKO FIRST POUNDED THE GONG AND THEN SAT IN THE THRONE WEARING RUGGEDO'S DISCARDED RUBY CROWN AND HOLDING IN HIS HAND THE SCEPTRE WHICH RUGGEDO HAD SO OFTEN THROWN AT HIS HEAD" |
| ls_2277_149896_0032 | 2277-149896-0032 | 2277 | F | 36 | "BY THE TIME HE REACHED HIS OWN STREET HE WAS KEENLY ALIVE TO THE DIFFICULTIES OF HIS SITUATION AND WISHED OVER AND OVER THAT SOME SOLUTION WOULD OFFER ITSELF THAT HE COULD SEE HIS WAY OUT" |
| ls_251_136532_0017 | 251-136532-0017 | 251 | M | 39 | "TONY LATTIMER THE DISCOVERER WAS BEGINNING TO CASH IN ON HIS ATTENTIONS TO GLORIA AND HIS INGRATIATION WITH SID HE WAS ALWAYS EITHER MAKING VOICE AND IMAGE TALKS FOR TELECAST OR LISTENING TO THE NEWS FROM THE HOME PLANET" |

Attribution to give (credit string): "LibriSpeech ASR corpus (Panayotov, Chen, Povey, Khudanpur, ICASSP 2015), CC BY 4.0, openslr.org/12; clips looped, mixed to one channel, level-normalised and spatialised." The title and authors come from the openslr page (verified); the venue line is from that page too. No references.bib entry added.

## Other classes: ESC-50, CC0 clips only

- Pinned source: repository karolpiczak/ESC-50 at commit `33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6` (master on 2026-11-30; verified via the GitHub API). Download URL pattern: `https://raw.githubusercontent.com/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/audio/<file>`.
- Checksum published: only the git blob SHA-1 (from the commit's tree listing, verified) and the size; check with `git hash-object <file>`. sha256 has to be recorded on the machine.
- Licence: the whole dataset is CC BY-NC 3.0; each clip carries its own tag in the repo's LICENSE file (the tags are CC0, CC-BY, CC-BY-NC and Sampling+; two of the 2000 clips have no matching entry in the file by my parse). I use only clips tagged CC0 **and** whose Freesound page says CC0 today. For CC0 the sound's author asks for nothing; the whole-dataset NC licence is a reading question (does it bind CC0 clips taken from the set?). I treat each clip under its own CC0 tag (the repo's per-clip tags exist for that reason), which is a reading, not a settled point. Downloading the same sounds from Freesound itself would avoid the question; that is a separate download I have not asked for.
- Class names from `meta/esc50.csv`; the class has no relation to speech or music.
- Quiet stretches: **unknown**. ESC-50 clips are manual 5 s excerpts of longer Freesound files (source durations read on the Freesound pages: see the table); whether the excerpt contains silence is not in the metadata. Expectation (**speculative**, from the sound type): a running vacuum cleaner is continuous; an alarm clock rings in bursts with gaps; a dog bark is a few short events with long gaps.

### Core

| clip id (suggest) | ESC-50 file | class | Freesound id / author / title | Freesound source length | blob SHA-1 | size |
|---|---|---|---|---|---|---|
| esc_vacuum_181999 | 4-181999-A-36.wav | vacuum_cleaner | 181999 / ohrpilot / "Vacuum cleaner type Bomann 2300 Watt" | 0:37.3 | 1102ab0255ddb5dc203eb1e89acd4c67a5725d18 | 441044 |
| esc_alarm_169508 | 4-169508-A-37.wav | clock_alarm | 169508 / Olalr / "Alarm Clock (High Quality).wav" | 1:13.0 | 6ad6ed87ff689ff72fb93e25faa15e8b009a469d | 441044 |

### Spare

| clip id (suggest) | ESC-50 file | class | Freesound id / author / title | Freesound source length | blob SHA-1 |
|---|---|---|---|---|---|
| esc_vacuum_194680 | 4-194680-A-36.wav | vacuum_cleaner | 194680 / sundet7 / "vacuum cleaner.wav" | 0:54.2 | c90b5fd2cbbf65ceaa16a8398925fa522a98d5ed |
| esc_alarm_14262 | 1-14262-A-37.wav | clock_alarm | 14262 / xyzr_kx / "alarm_clock.wav" | 0:07.8 | 002a5857febaa882dc86fc18383f6fa06cd92b18 |
| esc_dog_155312 | 3-155312-A-0.wav | dog | 155312 / Jace / "Dog Barking" | 0:05.5 | 111a621fcbaf8bf2975d4c7f74ba6a3528dde76e |
| esc_dog_163459 | 3-163459-A-0.wav | dog | 163459 / LittleBigSounds / "LBS_FX DOG Small Alert Bark001.wav" | 0:02.0 (shorter than the 5 s clip, so the clip must be padded or extended; how, unknown) | d5a1cb707d47c2e3c7560d2c99a179f29fb9a04f |

All six: licence CC0 in the ESC-50 LICENSE file (verified) and CC0 on the Freesound page (verified 2026-11-30). Attribution required: none. Courtesy credit I suggest: "ESC-50 (Piczak, doi 10.7910/DVN/YDEPUT), Freesound user <author>, CC0". May be used in scored scenes: licence yes. May be shared outside the lab: licence yes (reading above).

Rejected: `5-231551-A-36` (see the short answer). Every class listed has clear-licence clips. There is still no telephone source with a clear licence (from the first survey), and nothing here stands in for it.

## Paste-ready entries for clips.yaml

Fields follow the existing entry (id, class, path, sha256, source, licence, use). `sha256` must be filled on the machine after the fetch; the published checks are in the comments.

```yaml
  - id: ls_1272_135031_0024
    class: speech
    path: ls_1272_135031_0024.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 1272-135031-0024 (openslr.org/12; archive md5 42e2234ba48799c1f50f24a7926300a1)
    licence: CC BY 4.0 (credit LibriSpeech, Panayotov et al. 2015; mark changes)
    use: scored        # licence allows it; which class is scored waits for the PI, 2026-12-03
  - id: ls_2277_149896_0032
    class: speech
    path: ls_2277_149896_0032.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 2277-149896-0032 (same archive)
    licence: CC BY 4.0 (as above)
    use: scored
  - id: ls_251_136532_0017
    class: speech
    path: ls_251_136532_0017.flac
    sha256: FILL_ON_FETCH
    source: LibriSpeech dev-clean 251-136532-0017 (same archive)
    licence: CC BY 4.0 (as above)
    use: scored
  - id: esc_vacuum_181999
    class: vacuum_cleaner
    path: 4-181999-A-36.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 1102ab0255ddb5dc203eb1e89acd4c67a5725d18, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/4-181999-A-36.wav; Freesound 181999 by ohrpilot
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-11-30)
    use: scored
  - id: esc_alarm_169508
    class: clock_alarm
    path: 4-169508-A-37.wav
    sha256: FILL_ON_FETCH   # published: git blob sha1 6ad6ed87ff689ff72fb93e25faa15e8b009a469d, 441044 bytes
    source: ESC-50 commit 33c8ce9 audio/4-169508-A-37.wav; Freesound 169508 by Olalr
    licence: CC0 (ESC-50 LICENSE and Freesound page, checked 2026-11-30)
    use: scored
```

The spare clips follow the same pattern with the file ids and blob SHA-1 values in the table above.

## Not checked

- Utterance lengths and the speakers' sex from the official SPEAKERS.TXT (needs the 322M archive; the lead can approve that one download, which hear-experiment needs anyway).
- Quiet stretches of every clip (unknown until the audio is read).
- Whether ESC-50's whole-set CC BY-NC binds its CC0-tagged clips (a legal reading; a Freesound-direct download would avoid it, needs a separate OK).
- The Freesound API (needs a key, not used). The dog sources' durations were read from the pages by the reviewer, not by me.
- Paper-level text was not read for this task; it is a metadata and licence task only.
