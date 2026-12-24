# YoloMini Voice Commands

Artem Snigur

Research period 4 to 18 November 2026 · Consolidated 18 November 2026

Voice recognition was an optional item in the original YoloMini request. An inspector on a carriage roof or wearing AR glasses needs both hands, so I added voice commands for the inspection checklist. Recognition runs offline, without Google services, so it can also run on Android glasses such as RealWear and Vuzix.

On a POCO F6 Pro, all 130 synthetic test commands were recognized in quiet conditions, and no ordinary sentence was taken as a command. Accuracy fell to 96% with white noise at 10 dB signal-to-noise ratio, 49% at 0 dB and 12% with background talk at 5 dB. A Samsung Galaxy S22 with Epson Moverio BT-40 glasses gave the same results. Voice commands did not slow down YOLO26n INT8 mixed on either phone. The test voices were synthetic, so the figures describe the recognizer, not real inspectors.

## 1 Design

The recognizer accepts only 13 command phrases. Any other speech is marked as unknown, and a command runs only when the whole utterance is one phrase, so "the next train is late" does nothing.

| Phrase | Action |
|---|---|
| "next step" or "next" | Go to the next step; on the last step, finish the inspection |
| "previous step" or "go back" | Go to the previous step |
| "confirm step" or "confirm" | Save an evidence photo and move on, as auto-validation does |
| "take photo" | Save an evidence photo without moving on |
| "repeat step" or "repeat" | Read the current step aloud |
| "validation on" or "validation off" | Switch auto-validation |
| "filter on" or "filter off" | Switch smart filtering |

A recognized command is confirmed by a short vibration and a status line, for example Voice: heard "next step". Voice commands are switched on in the settings, and microphone permission is requested the first time.

## 2 The Vosk recognizer

Speech is recognized with Vosk, a free open-source recognizer from Alpha Cephei, built on the Kaldi toolkit (Apache 2.0 licence). It works without a network and has models for more than 20 languages, including Portuguese.

Vosk cuts the sound into short slices, a small neural network estimates which speech sounds each slice contains, and a decoder finds the allowed words that best fit those sounds. It does this while the audio arrives, so the answer is ready as soon as the speaker stops.

| Characteristic | vosk-model-small-en-us-0.15 |
|---|---|
| Size | 40 MB download, 68 MB on disk |
| Published word error rate, free speech | 9.85% on LibriSpeech test-clean (read books), 10.38% on TED-LIUM (talks) |
| Large server model, for comparison | 1.8 GB; 5.69% and 6.05% |
| Vocabulary | Can be limited to a list of phrases |

The word error rate is the share of wrongly recognized words in free speech. The small model gets about one word in ten wrong, almost twice as many as the large one, but it is 45 times smaller.

The application limits Vosk to 13 phrases, so the decoder chooses between a few short phrases instead of the whole English vocabulary. This is why every command was recognized in quiet conditions despite the 10% error rate, and why decoding is fast: about 2% of the audio duration on the POCO, which leaves the processor to the detector. Vosk was chosen because it runs offline and allows this limit; the built-in Android recognizer needs Google services on most phones.

## 3 Implementation

The voice commands call the same functions as the on-screen buttons, so voice and touch behave identically. Saving the evidence photo and advancing was moved into one function shared with auto-validation.

The model is loaded in the background so that it does not delay camera frames. The microphone is used only while the inspection screen is visible, and recognition is paused while a step is read aloud. The application uses Vosk Android 0.3.75 with JNA 5.18.1. The model adds about 42 MB to the APK and the native library about 10 MB per processor architecture, aligned to 16 KB pages as Google Play requires. A screen recording from 9 November shows "next step" recognized on the phone.

## 4 Recognition on the phone

I synthesized the 13 phrases and 18 non-commands with ten English macOS voices with different accents. The non-commands were 15 sentences containing command words, such as "can you repeat that please", and three words close to commands: "nest", "repair" and "photo". Each recording was used clean, with white noise at 10 and 0 dB, and with three background talkers at 5 dB. A test on the POCO F6 Pro fed all 1,240 recordings through the application's recognizer in the same 0.2 s chunks as the microphone. A command was correct only if exactly the expected command was produced.

| Condition | Commands correct | False triggers, sentences | False triggers, single words |
|---|---:|---:|---:|
| Quiet | 130 of 130 (100%) | 0 of 150 | 15 of 30 |
| White noise, 10 dB | 125 of 130 (96%) | 13 of 150 | 14 of 30 |
| White noise, 0 dB | 64 of 130 (49%) | 41 of 150 | 5 of 30 |
| Background talk, 5 dB | 16 of 130 (12%) | 5 of 150 | 1 of 30 |

In quiet conditions, the only false triggers were "nest" heard as "next" and "repair" as "repeat". White noise masked the words around a command, so sentences like "can you repeat that please" started to trigger it. With background talk, the recognizer heard the command but joined it with other speech, for example "[unk] next [unk]", so the whole-utterance rule rejected it.

To test another phone, I added the same recordings to the research version of the application from the previous report. It mixes the noise on the phone, so the noisy recordings differ from those above. A participant ran it three times on 17–18 November on a Galaxy S22 with the BT-40 glasses connected, and I ran it twice on the POCO.

| Condition | Commands correct, POCO | Commands correct, Galaxy S22 | False triggers, POCO | False triggers, Galaxy S22 |
|---|---:|---:|---:|---:|
| Quiet | 130 of 130 | 130 of 130 | 15 of 180 | 15–16 of 180 |
| White noise, 10 dB | 126–127 | 126 | 27 | 28–29 |
| White noise, 0 dB | 60–63 | 62–63 | 49–51 | 49–50 |
| Background talk, 5 dB | 18–19 | 18 | 1 | 1–2 |

Both phones gave practically the same results, and the glasses did not affect recognition. Repeated runs on the same phone differed by up to three commands, so smaller differences between phones are not meaningful.

A command came a median of 0.9 s after the end of speech, the pause Vosk waits for; the computation itself took about 6 ms. Loading the model took 0.3–0.6 s on the POCO and 0.8–1.1 s on the Galaxy S22.

## 5 Effect on detection

The research version ran YOLO26n INT8 mixed on the camera, pointed at a static image, in four 30-second blocks in the order off, on, on, off, so that warming affects both settings equally. Both phones had power saving off; the POCO had no thermal throttling and the Galaxy S22 reached light throttling only in the last block. The S22 had the BT-40 glasses connected.

| Measure | POCO, voice off | POCO, voice on | Galaxy S22 + BT-40, voice off | Galaxy S22 + BT-40, voice on |
|---|---:|---:|---:|---:|
| Detection rate | 13.68 FPS | 13.73 FPS | 6.75 FPS | 7.32 FPS |
| Processing time per frame, median | 68.2 ms | 68.1 ms | 129.4 ms | 115.0 ms |
| Application CPU use (100% = one core) | 107.9% | 111.6% | 104.8% | 110.0% |

On both phones, voice commands did not slow down detection and added about 4–5% of one core. The POCO was stable at 13.7 FPS in every block. The Galaxy S22 varied between 6.6 and 7.7 FPS from block to block, so its higher rate with voice on is chance, not a gain. The S22 was about half as fast, but its camera gave larger frames (1280 × 720 against 854 × 480), the glasses were connected and only the POCO was charging, so this is not a comparison of the phones themselves. Two earlier S22 runs were excluded because power saving was on and the phone overheated.

## 6 Conclusions

Voice control of the checklist works offline, reuses the existing checklist logic and can serve the AR-glasses mode. It was reliable in quiet conditions and moderate noise, gave the same results on a Galaxy S22 with glasses, and did not slow down detection. The main weakness is background talk, followed by false triggers from similar words and from sentences in strong noise.

The limitations are synthetic voices and noise, an English-only model, continuous listening without push-to-talk, and about 52 MB added to the APK. Next, the test should be repeated with real speakers and depot noise, commands should work over background talk, for example with push-to-talk, and a Portuguese model may be needed.
