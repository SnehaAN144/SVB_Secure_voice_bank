# SecureVoiceBank microphone evaluation

## Decision

Keep DF Arena frozen and retain the production D pipeline, aligned downmix,
disabled browser DSP and one-second hop. No candidate improved balanced
accuracy on both clean and simulated replay validation sets while maintaining
AI recall. The separate upload, live and replay cutoffs are all 31.2%.
The original settings are preserved in calibration.pre-v4.json.

The change is a warning and abstention policy. It does not prove a voice is
genuine or that a speaker is present. Do not use it to authorize transactions.

- On a suspect or poor live capture, confidence is capped at 50% and a human
  decision becomes uncertain. A final result with only one scored window also
  becomes uncertain. A session uses the latest 11 window risks, with a
  safeguard on the latest scored window. The quality heuristic uses spectral
  bandwidth, high-frequency energy, echo and SNR.
- A human score decision with an aggregate AI score of at least 20.5% also
  has confidence capped at 50%, even when the quality checks pass. This
  guard starts one existing 3.5 percentage point uncertainty half-width
  below the simulated replay candidate. It changes confidence only on otherwise
  clean multi-window captures. A 23% score can still be labelled HUMAN.
- The reported Chrome recording was unavailable. The regression for 23%
  tests the decision rule. Actual phone, speaker and room performance remains
  unknown. No physical replay recordings were present. No microphone was
  activated to record the user.

## What the held-out run means

46 held-out clips were each evaluated in five conditions once. There were
116 correct decisions, 14 wrong decisions and 100 abstentions across the
230 evaluations. These are repeated transformations of 46 sources.
On clean ITW, 14 of 20 humans were marked uncertain. In SIMULATED ITW replay,
16 of 20 AI clips were flagged, four were uncertain, three genuine clips were
flagged and 13 genuine clips were uncertain. On SIMULATED own replay, just
one of three AI clips was flagged. No simulated replay AI was called human,
but ai_07.mpeg was called human under both SIMULATED 10 and 5 dB noise.
The safety cost is substantial. This is unsuitable for unattended use.

The own-mic test is tiny (six clips). The 40 ITW test recordings may overlap
with DF Arena training data. The local ITW manifest has 43 speakers with no
cross-split speaker names. Speaker separation for the local recordings could
not be independently established. SIMULATED replay differs from physical
replay. The simulated channel includes level variation, bandpass, soft
distortion, room reflections, variable decay, background and microphone noise.

## Validation method and threshold fitting

Only validation data was used for settings. The input was the first 20 seconds
or the entire clip if shorter. Chunked live emulation uses the same SVB1
decoder and session in process with 250 ms frames after 16 kHz decoding and
48 kHz interpolation. It excludes physical capture, browser scheduling and
network latency. A through G were evaluated before the mandatory safety
policy. See README for the configurations. GPU_ms is mean model pipeline
latency on the RTX 4050. Times are sensitive to concurrent local load.
The score tables below use fractions. Precision and F1 refer to the AI class.
AUC and EER measure score ranking, independently of abstentions.

| Validation path | Global cutoff | Fitted cutoff | Global BA | Fitted BA | Global AI recall | Fitted AI recall |
| --- | --- | --- | --- | --- | --- | --- |
| Upload | .312 | .312 | .9783 | .9783 | 1 | 1 |
| Live clean | .312 | .312 | .9783 | .9783 | 1 | 1 |
| SIMULATED replay known to be replay | .312 | .240 | .7391 | .8261 | .6957 | .9130 |

Knowing the condition is an advantage unavailable in production. When routing
using the quality heuristic and applying the final safety rules to saved
validation scores, the .240 candidate improved SIMULATED replay balanced
accuracy from .4783 to .5217 and AI recall from .6087 to .6957. Clean balanced
accuracy remained .7174 and AI recall .9130. The candidate therefore failed
the strict improvement rule. These routed figures are estimates from stored
rounded probabilities. The unguarded D clean result of .9783 is not the
deployed accuracy.

## Four-stage diagnosis on validation

Original upload, simulated live, SIMULATED capture upload and direct window
re-scoring were compared on one example per source and class. Every saved
window matched the logged AI score to within .0001. On ITW ai_0000.wav,
the original was AI and both capture paths were human. On ITW human_0000.wav
the error went the opposite way. This is consistent with capture distortion
or a model limitation. Both local samples agreed across the three clip paths.

## Regression status

- 27 backend tests passed including the 12-minute stream, quality checks,
  parity and real model trace round-trip. The frontend production build,
  upload suite, all three live tests and three-minute VoIP call passed on
  the workspace build at port 5175. Browser fixtures used synthetic speech.
  The sustained call answered 44 windows per peer without working speech
  transcription. Port 5173 previously showed a different application build.
- Four CallShield tests failed. Deepgram was unavailable, the legitimate
  notice received no analysis, and the fallback and failure drills rely
  on Linux-only environment, PID and launcher paths. No provider secrets were
  supplied or changed.

## Validation results before the safety policy

Rates are fractions. Matrix rows are human and AI. Columns are human, AI and abstained (including listening). Ranking metrics exclude unscored clips. First verdict averages only clips reaching a verdict. GPU time includes pipeline overhead. Queue is a simulated real-time estimate.

Group | n | acc | BA | AI | human | precision | F1 | uncertain | EER | AUC | first_s | GPU_ms | peak_queue_s | matrix
---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
A / SIMULATED replay | 46 | 0.7609 | 0.7609 | 0.7391 | 0.7826 | 0.7727 | 0.7556 | 0.0000 | 0.2174 | 0.8318 | 3.2666 | 126.5253 | 0.1182 | [[18, 5, 0], [6, 17, 0]]
A / clean | 46 | 0.9565 | 0.9565 | 1.0000 | 0.9130 | 0.9200 | 0.9583 | 0.0000 | 0.0435 | 0.9962 | 3.1761 | 127.0538 | 0.2163 | [[21, 2, 0], [0, 23, 0]]
B / SIMULATED replay | 46 | 0.6957 | 0.6957 | 0.6522 | 0.7391 | 0.7143 | 0.6818 | 0.0217 | 0.2609 | 0.8360 | 4.4128 | 121.9495 | 0.1781 | [[17, 6, 0], [7, 15, 1]]
B / clean | 46 | 0.9348 | 0.9348 | 1.0000 | 0.8696 | 0.8846 | 0.9388 | 0.0000 | 0.0435 | 0.9962 | 4.4061 | 121.9976 | 0.2167 | [[20, 3, 0], [0, 23, 0]]
C / SIMULATED replay | 46 | 0.7826 | 0.7826 | 0.8261 | 0.7391 | 0.7600 | 0.7917 | 0.0217 | 0.2174 | 0.8636 | 4.4037 | 123.3200 | 0.1690 | [[17, 6, 0], [3, 19, 1]]
C / clean | 46 | 0.9348 | 0.9348 | 0.9565 | 0.9130 | 0.9167 | 0.9362 | 0.0000 | 0.0435 | 0.9943 | 4.4109 | 122.4933 | 0.2125 | [[21, 2, 0], [1, 22, 0]]
D / SIMULATED replay | 46 | 0.7391 | 0.7391 | 0.6957 | 0.7826 | 0.7619 | 0.7273 | 0.0217 | 0.2609 | 0.8202 | 4.4542 | 120.9809 | 0.1753 | [[18, 5, 0], [6, 16, 1]]
D / clean | 46 | 0.9783 | 0.9783 | 1.0000 | 0.9565 | 0.9583 | 0.9787 | 0.0000 | 0.0435 | 0.9981 | 4.2191 | 122.3225 | 0.2614 | [[22, 1, 0], [0, 23, 0]]
E / SIMULATED replay | 46 | 0.7609 | 0.7609 | 0.7391 | 0.7826 | 0.7727 | 0.7556 | 0.0217 | 0.2174 | 0.8458 | 4.4284 | 119.5766 | 0.1862 | [[18, 5, 0], [5, 17, 1]]
E / clean | 46 | 0.9783 | 0.9783 | 1.0000 | 0.9565 | 0.9583 | 0.9787 | 0.0000 | 0.0435 | 0.9981 | 4.2334 | 120.1526 | 0.2369 | [[22, 1, 0], [0, 23, 0]]
F / SIMULATED replay | 46 | 0.7826 | 0.7826 | 0.7826 | 0.7826 | 0.7826 | 0.7826 | 0.0217 | 0.2174 | 0.8281 | 5.2547 | 119.0065 | 0.2084 | [[18, 5, 0], [4, 18, 1]]
F / clean | 46 | 0.9565 | 0.9565 | 1.0000 | 0.9130 | 0.9200 | 0.9583 | 0.0000 | 0.0435 | 0.9981 | 5.1358 | 118.4652 | 0.2293 | [[21, 2, 0], [0, 23, 0]]
G / SIMULATED replay | 46 | 0.7391 | 0.7391 | 0.7391 | 0.7391 | 0.7391 | 0.7391 | 0.0217 | 0.2609 | 0.8043 | 4.6339 | 119.9732 | 0.1345 | [[17, 6, 0], [5, 17, 1]]
G / clean | 46 | 0.9565 | 0.9565 | 0.9565 | 0.9565 | 0.9565 | 0.9565 | 0.0000 | 0.0435 | 0.9962 | 4.3441 | 118.8313 | 0.1339 | [[22, 1, 0], [1, 22, 0]]

## Locked test results with the safety policy

Rates are fractions. Matrix rows are human and AI. Columns are human, AI and abstained (including listening). Ranking metrics exclude unscored clips. First verdict averages only clips reaching a verdict. GPU time includes pipeline overhead. Queue is a simulated real-time estimate.

Group | n | acc | BA | AI | human | precision | F1 | uncertain | EER | AUC | first_s | GPU_ms | peak_queue_s | matrix
---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
itw / SIMULATED 10dB | 40 | 0.5250 | 0.5250 | 0.8500 | 0.2000 | 0.9444 | 0.8947 | 0.4500 | 0.0000 | 1.0000 | 4.1901 | 109.5603 | 0.1927 | [[4, 1, 15], [0, 17, 3]]
itw / SIMULATED 20dB | 40 | 0.5750 | 0.5750 | 0.8500 | 0.3000 | 1.0000 | 0.9189 | 0.4250 | 0.0000 | 1.0000 | 4.1535 | 109.6840 | 0.1792 | [[6, 0, 14], [0, 17, 3]]
itw / SIMULATED 5dB | 40 | 0.4250 | 0.4250 | 0.8500 | 0.0000 | 0.8947 | 0.8718 | 0.5250 | 0.0500 | 0.9750 | 4.2049 | 111.4315 | 0.1968 | [[0, 2, 18], [0, 17, 3]]
itw / SIMULATED replay | 40 | 0.5000 | 0.5000 | 0.8000 | 0.2000 | 0.8421 | 0.8205 | 0.4250 | 0.2000 | 0.9175 | 4.2810 | 109.4421 | 0.1774 | [[4, 3, 13], [0, 16, 4]]
itw / clean | 40 | 0.5750 | 0.5750 | 0.8500 | 0.3000 | 1.0000 | 0.9189 | 0.4250 | 0.0000 | 1.0000 | 4.1531 | 108.3678 | 0.1864 | [[6, 0, 14], [0, 17, 3]]
own / SIMULATED 10dB | 6 | 0.3333 | 0.3333 | 0.3333 | 0.3333 | 0.5000 | 0.4000 | 0.3333 | 0.3333 | 0.5556 | 4.8260 | 96.5915 | 0.0204 | [[1, 1, 1], [1, 1, 1]]
own / SIMULATED 20dB | 6 | 0.5000 | 0.5000 | 1.0000 | 0.0000 | 0.6000 | 0.7500 | 0.1667 | 0.3333 | 0.7778 | 4.4789 | 96.6045 | 0.0056 | [[0, 2, 1], [0, 3, 0]]
own / SIMULATED 5dB | 6 | 0.3333 | 0.3333 | 0.3333 | 0.3333 | 0.5000 | 0.4000 | 0.3333 | 0.3333 | 0.5556 | 7.4788 | 96.5418 | 0.0164 | [[1, 1, 1], [1, 1, 1]]
own / SIMULATED replay | 6 | 0.1667 | 0.1667 | 0.3333 | 0.0000 | 0.5000 | 0.4000 | 0.6667 | 0.6667 | 0.3333 | 3.8078 | 96.6605 | 0.0187 | [[0, 1, 2], [0, 1, 2]]
own / clean | 6 | 0.6667 | 0.6667 | 1.0000 | 0.3333 | 0.7500 | 0.8571 | 0.1667 | 0.3333 | 0.8889 | 4.4799 | 96.5914 | 0.0073 | [[1, 1, 1], [0, 3, 0]]

## All 14 errors and 100 abstentions

Scores are the smoothed AI fractions. Quality is from the last reported session snapshot. A wrong-side score explains the decision, not the underlying acoustic cause.

Source | File | Truth | Verdict | Score | SNR dB | Band Hz | Echo | Quality | Reason
---|---|---|---|---|---|---|---|---|---
own / SIMULATED replay | human_07.mpeg | human | AI_GENERATED | 0.40149999999999997 | 7.13 | 5750.0 | 0.4653 | NOISY | Aggregate on wrong side of threshold
own / SIMULATED 20dB | human_07.mpeg | human | AI_GENERATED | 0.31829999999999997 | 17.66 | 7312.5 | 0.0346 | OK | Aggregate on wrong side of threshold
own / clean | human_09.mpeg | human | AI_GENERATED | 0.8319 | 24.32 | 8000.0 | 0.2197 | BAND_LIMITED | Aggregate on wrong side of threshold
own / SIMULATED replay | human_09.mpeg | human | UNCERTAIN | 0.2288 | 11.13 | 7000.0 | 0.5577 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
own / SIMULATED 20dB | human_09.mpeg | human | AI_GENERATED | 0.9240999999999999 | 20.2 | 8000.0 | 0.3236 | BAND_LIMITED | Aggregate on wrong side of threshold
own / SIMULATED 10dB | human_09.mpeg | human | AI_GENERATED | 0.7356 | 11.13 | 8000.0 | 0.4023 | NOISY | Aggregate on wrong side of threshold
own / SIMULATED 5dB | human_09.mpeg | human | AI_GENERATED | 0.3506 | 7.09 | 8000.0 | 0.6133 | NOISY | Aggregate on wrong side of threshold
own / clean | human_15.mpeg | human | UNCERTAIN | 0.1691 | 17.65 | 7343.8 | 0.147 | BAND_LIMITED | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
own / SIMULATED replay | human_15.mpeg | human | UNCERTAIN | 0.2985 | 11.95 | 8000.0 | 0.2971 | CLIPPING | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
own / SIMULATED 20dB | human_15.mpeg | human | UNCERTAIN | 0.20440000000000003 | 15.44 | 7343.8 | 0.1511 | BAND_LIMITED | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
own / SIMULATED 10dB | human_15.mpeg | human | UNCERTAIN | 0.1047 | 9.41 | 7343.8 | 0.2365 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
own / SIMULATED 5dB | human_15.mpeg | human | UNCERTAIN | 0.0699 | 5.76 | 7343.8 | 0.442 | NOISY | Poor capture quality. Speak longer, move closer in a quiet room or upload the original audio.
own / SIMULATED replay | ai_07.mpeg | ai | UNCERTAIN | 0.04 | 6.51 | 8000.0 | 0.5979 | CLIPPING | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
own / SIMULATED 10dB | ai_07.mpeg | ai | HUMAN | 0.0723 | 11.43 | 7687.5 | 0.2628 | NOISY | Aggregate on wrong side of threshold
own / SIMULATED 5dB | ai_07.mpeg | ai | HUMAN | 0.06570000000000001 | 7.06 | 7656.2 | 0.4724 | NOISY | Aggregate on wrong side of threshold
own / SIMULATED replay | ai_14.mpeg | ai | UNCERTAIN | 0.1516 | 20.43 | 8000.0 | 0.7831 | CLIPPING | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
own / SIMULATED 10dB | ai_14.mpeg | ai | UNCERTAIN | 0.1317 | 11.92 | 7625.0 | 0.5624 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
own / SIMULATED 5dB | ai_14.mpeg | ai | UNCERTAIN | 0.1782 | 7.29 | 7875.0 | 0.7054 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED replay | human_0000.wav | human | AI_GENERATED | 0.4044 | 7.86 | 6406.2 | 0.6203 | NOISY | Aggregate on wrong side of threshold
itw / SIMULATED 5dB | human_0000.wav | human | UNCERTAIN | 0.033 | 7.05 | 7593.8 | 0.554 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / clean | human_0001.wav | human | UNCERTAIN | 0.0101 | 40.1 | 6875.0 | 0.4324 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED replay | human_0001.wav | human | UNCERTAIN | 0.0676 | 11.92 | 6000.0 | 0.5269 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 20dB | human_0001.wav | human | UNCERTAIN | 0.0148 | 21.46 | 6875.0 | 0.3994 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 10dB | human_0001.wav | human | UNCERTAIN | 0.0212 | 11.74 | 6875.0 | 0.4571 | NOISY | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 5dB | human_0001.wav | human | UNCERTAIN | 0.0365 | 7.79 | 6875.0 | 0.6434 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / clean | human_0002.wav | human | UNCERTAIN | 0.0124 | 19.28 | 7312.5 | 0.7019 | ECHO | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED replay | human_0002.wav | human | UNCERTAIN | 0.047 | 18.34 | 6125.0 | 0.7509 | ECHO | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 20dB | human_0002.wav | human | UNCERTAIN | 0.023399999999999997 | 18.1 | 7312.5 | 0.667 | ECHO | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 10dB | human_0002.wav | human | UNCERTAIN | 0.016 | 10.99 | 7312.5 | 0.7393 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 5dB | human_0002.wav | human | UNCERTAIN | 0.0202 | 6.88 | 7312.5 | 0.8431 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED replay | human_0003.wav | human | UNCERTAIN | 0.1734 | 8.23 | 5968.8 | 0.7427 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 10dB | human_0003.wav | human | UNCERTAIN | 0.023399999999999997 | 11.41 | 7562.5 | 0.6033 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 5dB | human_0003.wav | human | UNCERTAIN | 0.0702 | 7.3 | 7593.8 | 0.7854 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / clean | human_0004.wav | human | UNCERTAIN | 0.0138 | 41.24 | 7531.2 | 0.2766 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED replay | human_0004.wav | human | UNCERTAIN | 0.0965 | 11.64 | 6093.8 | 0.5327 | NOISY | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 20dB | human_0004.wav | human | UNCERTAIN | 0.019299999999999998 | 21.05 | 7531.2 | 0.3758 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 10dB | human_0004.wav | human | UNCERTAIN | 0.0482 | 11.5 | 7531.2 | 0.4823 | NOISY | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 5dB | human_0004.wav | human | UNCERTAIN | 0.1288 | 7.03 | 7531.2 | 0.6824 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / clean | human_0005.wav | human | UNCERTAIN | 0.0105 | 34.54 | 7218.8 | 0.2286 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED replay | human_0005.wav | human | UNCERTAIN | 0.0171 | 20.27 | 5875.0 | 0.268 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 20dB | human_0005.wav | human | UNCERTAIN | 0.0262 | 20.65 | 7218.8 | 0.2419 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 10dB | human_0005.wav | human | UNCERTAIN | 0.0181 | 11.26 | 7187.5 | 0.4051 | NOISY | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 5dB | human_0005.wav | human | UNCERTAIN | 0.058600000000000006 | 6.99 | 6468.8 | 0.6365 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / clean | human_0006.wav | human | UNCERTAIN | 0.0146 | 34.6 | 7500.0 | 0.4269 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED replay | human_0006.wav | human | UNCERTAIN | 0.8649 | 9.03 | 6312.5 | 0.7648 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 20dB | human_0006.wav | human | UNCERTAIN | 0.1002 | 20.67 | 7500.0 | 0.6071 | ECHO | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 10dB | human_0006.wav | human | UNCERTAIN | 0.046799999999999994 | 11.94 | 7500.0 | 0.7419 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 5dB | human_0006.wav | human | UNCERTAIN | 0.0946 | 7.75 | 7500.0 | 0.8694 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 5dB | human_0007.wav | human | UNCERTAIN | 0.0426 | 6.07 | 7500.0 | 0.5438 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / clean | human_0008.wav | human | UNCERTAIN | 0.013300000000000001 | 41.81 | 7531.2 | 0.1399 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED replay | human_0008.wav | human | UNCERTAIN | 0.0369 | 20.81 | 6156.2 | 0.3142 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 20dB | human_0008.wav | human | UNCERTAIN | 0.027000000000000003 | 21.59 | 7531.2 | 0.1122 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 10dB | human_0008.wav | human | UNCERTAIN | 0.0213 | 11.48 | 7531.2 | 0.1894 | NOISY | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 5dB | human_0008.wav | human | UNCERTAIN | 0.027200000000000002 | 7.78 | 7531.2 | 0.4232 | NOISY | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / clean | human_0009.wav | human | UNCERTAIN | 0.028900000000000002 | 37.27 | 7593.8 | 0.1364 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED replay | human_0009.wav | human | UNCERTAIN | 0.1143 | 6.98 | 6812.5 | 0.6421 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 20dB | human_0009.wav | human | UNCERTAIN | 0.0758 | 21.24 | 7593.8 | 0.3046 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 10dB | human_0009.wav | human | UNCERTAIN | 0.1189 | 11.52 | 7593.8 | 0.4695 | NOISY | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 5dB | human_0009.wav | human | UNCERTAIN | 0.25920000000000004 | 7.32 | 7593.8 | 0.6519 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / clean | human_0010.wav | human | UNCERTAIN | 0.0124 | 29.46 | 7562.5 | 0.1924 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED replay | human_0010.wav | human | UNCERTAIN | 0.1319 | 11.17 | 6343.8 | 0.6128 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 20dB | human_0010.wav | human | UNCERTAIN | 0.018600000000000002 | 19.88 | 7562.5 | 0.2589 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 10dB | human_0010.wav | human | UNCERTAIN | 0.0332 | 10.86 | 7562.5 | 0.5013 | NOISY | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 5dB | human_0010.wav | human | UNCERTAIN | 0.030299999999999997 | 6.65 | 7562.5 | 0.7391 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / clean | human_0011.wav | human | UNCERTAIN | 0.0406 | 32.93 | 7500.0 | 0.329 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED replay | human_0011.wav | human | UNCERTAIN | 0.0825 | 20.72 | 6250.0 | 0.4276 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 20dB | human_0011.wav | human | UNCERTAIN | 0.038599999999999995 | 20.69 | 7500.0 | 0.3054 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 10dB | human_0011.wav | human | UNCERTAIN | 0.0646 | 11.38 | 7500.0 | 0.4727 | NOISY | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 5dB | human_0011.wav | human | UNCERTAIN | 0.0452 | 7.13 | 7468.8 | 0.6246 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED replay | human_0012.wav | human | AI_GENERATED | 0.7232 | 6.44 | 6406.2 | 0.7313 | NOISY | Aggregate on wrong side of threshold
itw / SIMULATED 10dB | human_0012.wav | human | UNCERTAIN | 0.035 | 11.28 | 7343.8 | 0.7186 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 5dB | human_0012.wav | human | UNCERTAIN | 0.1018 | 7.05 | 7343.8 | 0.8288 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / clean | human_0013.wav | human | UNCERTAIN | 0.011200000000000002 | 40.02 | 5406.2 | 0.1567 | BAND_LIMITED | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED replay | human_0013.wav | human | UNCERTAIN | 0.08960000000000001 | 11.96 | 5343.8 | 0.3367 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 20dB | human_0013.wav | human | UNCERTAIN | 0.0123 | 20.97 | 5406.2 | 0.0414 | BAND_LIMITED | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 10dB | human_0013.wav | human | UNCERTAIN | 0.0166 | 11.35 | 5406.2 | 0.2608 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 5dB | human_0013.wav | human | UNCERTAIN | 0.0504 | 7.44 | 5406.2 | 0.5011 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / clean | human_0014.wav | human | UNCERTAIN | 0.062400000000000004 | 32.06 | 7500.0 | 0.1933 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED replay | human_0014.wav | human | UNCERTAIN | 0.049400000000000006 | 20.71 | 6500.0 | 0.243 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 20dB | human_0014.wav | human | UNCERTAIN | 0.1182 | 20.34 | 7500.0 | 0.2282 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 10dB | human_0014.wav | human | UNCERTAIN | 0.030899999999999997 | 10.87 | 7500.0 | 0.306 | NOISY | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 5dB | human_0014.wav | human | UNCERTAIN | 0.0305 | 6.6 | 7500.0 | 0.5265 | NOISY | Poor capture quality. Speak longer, move closer in a quiet room or upload the original audio.
itw / clean | human_0015.wav | human | UNCERTAIN | 0.0562 | 19.88 | 5968.8 | 0.2578 | BAND_LIMITED | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED replay | human_0015.wav | human | AI_GENERATED | 0.5795 | 6.06 | 6125.0 | 0.6342 | NOISY | Aggregate on wrong side of threshold
itw / SIMULATED 20dB | human_0015.wav | human | UNCERTAIN | 0.1839 | 17.43 | 5968.8 | 0.3552 | BAND_LIMITED | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 10dB | human_0015.wav | human | AI_GENERATED | 0.7761 | 10.35 | 5968.8 | 0.5065 | NOISY | Aggregate on wrong side of threshold
itw / SIMULATED 5dB | human_0015.wav | human | AI_GENERATED | 0.8854000000000001 | 6.42 | 5968.8 | 0.6964 | NOISY | Aggregate on wrong side of threshold
itw / SIMULATED 5dB | human_0016.wav | human | UNCERTAIN | 0.0301 | 6.88 | 7468.8 | 0.6234 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / clean | human_0017.wav | human | UNCERTAIN | 0.0227 | 23.04 | 6125.0 | 0.0614 | BAND_LIMITED | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 20dB | human_0017.wav | human | UNCERTAIN | 0.083 | 17.94 | 6125.0 | 0.0925 | BAND_LIMITED | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 10dB | human_0017.wav | human | UNCERTAIN | 0.1791 | 10.15 | 6093.8 | 0.3383 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 5dB | human_0017.wav | human | AI_GENERATED | 0.39380000000000004 | 6.23 | 6093.8 | 0.5863 | NOISY | Aggregate on wrong side of threshold
itw / clean | human_0018.wav | human | UNCERTAIN | 0.056900000000000006 | 15.61 | 7406.2 | 0.504 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED replay | human_0018.wav | human | UNCERTAIN | 0.6169 | 7.91 | 6375.0 | 0.7023 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 20dB | human_0018.wav | human | UNCERTAIN | 0.1582 | 14.24 | 7406.2 | 0.5638 | OK | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 10dB | human_0018.wav | human | UNCERTAIN | 0.0736 | 10.1 | 7406.2 | 0.7356 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 5dB | human_0018.wav | human | UNCERTAIN | 0.1182 | 6.9 | 7406.2 | 0.749 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 5dB | human_0019.wav | human | UNCERTAIN | 0.0288 | 6.55 | 7531.2 | 0.6839 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / clean | ai_0001.wav | ai | UNCERTAIN | 0.9997 | 60.0 | 7437.5 | 0.115 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED replay | ai_0001.wav | ai | UNCERTAIN | 0.9460999999999999 | 7.22 | 5781.2 | 0.6754 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 20dB | ai_0001.wav | ai | UNCERTAIN | 0.9989 | 21.08 | 7437.5 | 0.2667 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 10dB | ai_0001.wav | ai | UNCERTAIN | 0.9823000000000001 | 11.41 | 7437.5 | 0.5235 | NOISY | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 5dB | ai_0001.wav | ai | UNCERTAIN | 0.8669 | 7.17 | 7375.0 | 0.7145 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / clean | ai_0003.wav | ai | UNCERTAIN | 0.9995999999999999 | 29.91 | 7343.8 | 0.1454 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED replay | ai_0003.wav | ai | UNCERTAIN | 0.9829000000000001 | 20.03 | 6125.0 | 0.2854 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 20dB | ai_0003.wav | ai | UNCERTAIN | 0.9995 | 20.22 | 7343.8 | 0.3046 | OK | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 10dB | ai_0003.wav | ai | UNCERTAIN | 0.9971 | 11.35 | 7343.8 | 0.3914 | NOISY | Only one usable window. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 5dB | ai_0003.wav | ai | UNCERTAIN | 0.9921 | 7.13 | 7343.8 | 0.5701 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED replay | ai_0011.wav | ai | UNCERTAIN | 0.13699999999999998 | 4.39 | 7500.0 | 0.7577 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / clean | ai_0017.wav | ai | UNCERTAIN | 0.9981 | 60.0 | 3781.2 | 0.4927 | BAND_LIMITED | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED replay | ai_0017.wav | ai | UNCERTAIN | 0.6581 | 11.6 | 3968.8 | 0.7556 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 20dB | ai_0017.wav | ai | UNCERTAIN | 0.9923000000000001 | 20.8 | 3781.2 | 0.7245 | ECHO | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 10dB | ai_0017.wav | ai | UNCERTAIN | 0.968 | 11.12 | 3968.8 | 0.7351 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
itw / SIMULATED 5dB | ai_0017.wav | ai | UNCERTAIN | 0.9106000000000001 | 6.87 | 4312.5 | 0.8374 | NOISY | Possible speaker playback, lower confidence. Speak longer, move closer in a quiet room or upload the original audio.
