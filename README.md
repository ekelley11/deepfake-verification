# VoiceGate: Deepfake-Resistant Voice Verification

A voice login web app. Every login attempt must pass four checks:

1. **Phrase (liveness):** did the person say the random sentence shown on screen? (Whisper)
2. **Speaker match:** is this the enrolled person? (ECAPA-TDNN via SpeechBrain)
3. **Deepfake detection:** is this human speech, not AI-generated? (AASIST)
4. **Replay detection:** did it come from a person, not a loudspeaker? (LFCC-GMM, trained by us)

Access is granted only if all four pass. If a check fails to run, the answer is no. The app
shows every score, threshold and time.

How it all works, in plain words and in detail: [`docs/detection.md`](docs/detection.md)

## Repository layout

```
app.py           The web app (Gradio): Enroll and Log in tabs
pipeline/        The checks and settings
                   config.py (thresholds), enroll.py, verify.py (speaker), liveness.py (phrase),
                   challenge.py (one-time sentences), detect.py (AASIST), features.py + replay.py
                   (LFCC-GMM), decision.py, attempt_log.py, datasets.py, metrics.py
scripts/         Train, calibrate and evaluate (listed under "Train, calibrate, evaluate")
tests/           Automated tests (made-up sounds only)
experiments/     login_log.csv (scores of every attempt), results.md, comparison/ (the four-setup test)
preprocessing/   Audio preprocessing: mono, 16 kHz resample, silence trim, normalize
verification/    Stand-alone ECAPA-TDNN inference test
detection/       Stand-alone AASIST inference test (+ the cloned AASIST repo, not committed)
docs/            detection.md (how it works), consent form template
data/            Local audio only, never committed
```

**No raw biometric data is in this repository.** Recordings, voiceprints (`enrollments/`),
saved login audio (`experiments/audio/`) and trained models (`models/`) are gitignored and stay
on the demo laptop.

## Setup (Windows, Python 3.11)

Run these in PowerShell, opened in the repo folder:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Always run scripts with `.venv\Scripts\python` (as below). Plain `pip`/`python` can
silently use your system Python instead of the project environment.

Then fetch the AASIST code and pretrained weights (one time):

```powershell
git clone https://github.com/clovaai/aasist.git detection/aasist
```

### Get the replay detector

The trained replay model isn't in the repo, because it was made from our voices. **Without it the
app refuses every login.** Either:

- **Team members:** copy `replay_lfcc_gmm.npz` from the private Drive into a `models/` folder here, or
- **Everyone else:** make your own.
  1. Start the app with `--experimental` and enroll at least one person.
  2. Under *Test mode*, record at least 10 Genuine logins and 6 L1 Replays (play a phone
     recording of the sentence to the laptop). More is better.
  3. Run the two commands below, then start the app normally.

```powershell
.venv\Scripts\python scripts/train_replay.py --dataset app
```

```powershell
.venv\Scripts\python scripts/calibrate_replay.py --dataset app
```

## Run the app

```powershell
.venv\Scripts\python app.py
```

Then open http://127.0.0.1:7860 (first start takes about a minute while the models load).

1. **Enroll:** type a name, record 3 clips of 5–8 seconds each (read a full sentence), press
   *Create voiceprint*. Use the same laptop mic you will log in with.
2. **Log in:** pick the name, press record, wait one second, read the sentence on screen,
   press *Verify my voice*. Each sentence works once and expires after 90 seconds.
3. **Test mode** (under the login button): label an attempt as Genuine, Impostor, L1 Replay,
   L2 AI clone or L2 AI clone (played). Every attempt's scores go to
   `experiments/login_log.csv` and its audio to `experiments/audio/` (local only).

**To test uploaded files**, such as AI clones, start it in experimental mode. Results are clearly
labeled as tests and never say "Access granted":

```powershell
.venv\Scripts\python app.py --experimental
```

The app records the raw microphone signal: it turns off the browser's noise suppression,
echo cancellation and auto-gain, because those filters leave artifacts the deepfake detector
can mistake for synthetic speech.

## Train, calibrate, evaluate

| Script | What it does |
|---|---|
| `scripts/train_replay.py` | Trains the replay detector |
| `scripts/calibrate_replay.py` | Sets its threshold, using recordings it hasn't seen |
| `scripts/compare_pipelines.py` | Compares four setups on held-out recordings; writes `experiments/comparison/` |
| `scripts/evaluate_detection.py` | Scores every recording with each detector into one CSV |
| `scripts/calibrate_detection.py` | Suggests `SPOOF_THRESHOLD` for AASIST |
| `scripts/calibrate.py` | Suggests `VERIFY_THRESHOLD` for speaker match |
| `scripts/analyze_results.py` | Re-scores the login log into `experiments/results.md` and a chart |
| `scripts/test_pitch_robustness.py` | Checks the replay detector on higher-pitched voices (simulated) |

Exact commands, test data instructions and public datasets: [`docs/detection.md`](docs/detection.md#6-commands).
Restart the app after changing `pipeline/config.py` or retraining.

**Automated tests:**

```powershell
.venv\Scripts\python -m pytest
```

They check that the software works, not how accurate the detectors are.

## How the checks work

| Check | Model | Input | How it decides | Trained on |
|---|---|---|---|---|
| Phrase | Whisper `base.en` (encoder-decoder transformer) | 16 kHz audio | Transcribes the attempt; passes if at least 85% of the challenge sentence's words match. A recording made earlier says the wrong sentence. | 680,000 hours of web audio |
| Speaker match | ECAPA-TDNN | 16 kHz audio, silence trimmed | Turns speech into a 192-number voiceprint; compares it with the enrolled voiceprint (average of 3 clips) by cosine similarity. | VoxCeleb 1 + 2: about 7,000 celebrities |
| Deepfake detection | AASIST | ~4 s of raw 16 kHz waveform | A learnable filter bank feeds graph attention over frequency bands (spectral cues) and over time segments (temporal cues), which are then combined. Scores how likely the audio is real speech. | ASVspoof 2019 LA: real speech and 19 text-to-speech / voice-conversion systems |
| Replay detection | LFCC-GMM (two Gaussian mixture models) | 60 spectral numbers per 30 ms frame | Compares how well a "live" model and a "replayed" model explain the sound. Main cue: small loudspeakers lose the bass and change the highs. | Our own 50 live recordings and 6 replays |

## Chosen thresholds (`pipeline/config.py`)

A score at or above the threshold passes.

| Threshold | Value | Why |
|---|---|---|
| `LIVENESS_THRESHOLD` | 0.85 | At most one wrong word in nine. |
| `VERIFY_THRESHOLD` | 0.45 | The right person scored 0.46–0.80 (33 recordings) and the wrong person at most 0.43 (116 comparisons). The margin is thin. |
| `SPOOF_THRESHOLD` | −5.5 | 48 of 50 live recordings pass. The earlier −2.5 refused 31 of 50. It stops only obvious fakes, and has to be re-set once AI clones are recorded. |
| Replay | +0.33 | Saved inside the trained model. Halfway between the lowest live score (+4.58) and the highest replay score (−3.93) on held-out recordings. |

## Attack evaluation

56 recordings made through the app on Dec 11. Each was judged by a replay model and deepfake
threshold that never saw it (cross-validation). Ranges are 95% confidence intervals.

| | Genuine let in | Impostors let in | Replays let in |
|---|---|---|---|
| Without the replay check | 30 of 33 (76–97%) | 0 of 17 (0–18%) | 4 of 6 (30–90%) |
| **With it (the app now)** | 30 of 33 (76–97%) | 0 of 17 (0–18%) | **0 of 6 (0–39%)** |

![Logins let in by each setup](experiments/comparison/performance_comparison.png)

Full report: [`experiments/comparison/report.md`](experiments/comparison/report.md). Every login
the team has made, including the early ones: [`experiments/results.md`](experiments/results.md).

**What was detected**
- **Impostors** (another member's real voice): all 17 were refused by speaker match.
- **Replays** of the correct sentence: all 6 were refused by the replay check. Four of them
  passed every other check.
- **Two AI clones** (Dec 6) score 0.21 and 0.24 on speaker match, so today's 0.45 refuses them.

**What got through, and why**
- **Replays got through until we added a replay check.** AASIST only learned AI-generated speech,
  and a replay is a real voice. Its scores for replays are no better than guessing (AUC 0.52).
- **One AI clone got in on Dec 6**, when the speaker threshold was 0.20.
- **AASIST is weak on our laptop mic.** It learned from clean studio recordings, and our live
  speech scores far lower. A threshold loose enough for us lets 4 of 5 benchmark fakes pass.

**Limits of this evaluation**
- **No AI clones have been recorded through the current app**, so we can't say how well it
  catches them.
- Six replays is few, all into one laptop. The true rate of replays getting in could be up to 39%.
- The speaker threshold was chosen using some of these recordings.
- Six logins first marked Genuine were relabeled Impostor after their audio matched a different
  member's voiceprint. The Dec 6 audio was not saved, so labels from that day can't be checked.

**Next steps:** record AI clones (uploaded and played) and more replays on different devices,
retrain, and re-set `SPOOF_THRESHOLD`.

## Inference tests

```powershell
.venv\Scripts\python verification/test_verification.py data/samples/a.wav data/samples/b.wav
.venv\Scripts\python detection/test_detection.py data/samples/a.wav
.venv\Scripts\python preprocessing/preprocess.py data/raw data/processed
```

## Models

| Role | Model | Citation |
|---|---|---|
| Speaker verification | ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`) | Desplanques, Thienpondt, Demuynck. *ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification.* Interspeech 2020. |
| Toolkit | SpeechBrain | Ravanelli et al. *SpeechBrain: A General-Purpose Speech Toolkit.* arXiv:2106.04624, 2021. |
| Spoof detection | AASIST (pretrained on ASVspoof 2019 LA) | Jung et al. *AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks.* ICASSP 2022. |
| Replay detection | LFCC-GMM, trained on our recordings (settings based on the ASVspoof 2021 baseline) | Sahidullah, Kinnunen, Hanilçi. *A Comparison of Features for Synthetic Speech Detection.* Interspeech 2015. Baseline: Yamagishi et al. *ASVspoof 2021: accelerating progress in spoofed and deepfake speech detection.* ASVspoof 2021 Workshop. |
| Liveness (speech to text) | Whisper (`base.en`) | Radford, Kim, Xu, Brockman, McLeavey, Sutskever. *Robust Speech Recognition via Large-Scale Weak Supervision.* ICML 2023. |
| Benchmark data | ASVspoof 2019 Logical Access | Wang et al. *ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech.* Computer Speech & Language, 2020. |

## Labor division

| Member | Role | Owns |
|---|---|---|
| Elijah Kelley | PM / Integration | Repo, environment, README, final PDF |
| Lukas John | Verification | `verification/`, ECAPA-TDNN test + screenshot, citations |
| Wellborn Fuller| Detection | `detection/`, AASIST test + screenshot, model explanation |
| Roy Cannedy | Data & Preprocessing | `preprocessing/`, consent forms, enrollment recordings, benchmark samples |

## Data & consent

- Recordings are collected only after a signed consent form (`docs/consent_form_template.md`);
  the cloning volunteer also consented to an AI copy of their voice for attack testing.
- Signed forms and all audio stay **out of this repo** (shared privately, e.g. Google Drive).
- Benchmark fakes come from the public ASVspoof 2019 LA dataset (small subset only).
