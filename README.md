# VoiceGate: Deepfake-Resistant Voice Verification

A voice login web app. Every login attempt must pass four checks:

1. **Phrase (liveness):** did the person say the random sentence shown on screen? (Whisper)
2. **Speaker match:** is this the enrolled person? (ECAPA-TDNN via SpeechBrain)
3. **Deepfake detection:** is this human speech, not AI-generated? (wav2vec 2.0)
4. **Replay detection:** did it come from a person, not a loudspeaker? (LFCC-GMM, trained by us)

Access is granted only if all four pass. If a check fails to run, the answer is no. The app
shows every score, threshold and time.

How it all works, in plain words and in detail: [`docs/detection.md`](docs/detection.md)

## Repository layout

```
app.py           The web app (Gradio): Enroll and Log in tabs
pipeline/        The checks and settings
                   config.py (thresholds), enroll.py, verify.py (speaker), liveness.py (phrase),
                   challenge.py (one-time sentences), detect.py + wav2vec.py (deepfake),
                   features.py + replay.py (LFCC-GMM), decision.py, attempt_log.py, datasets.py, metrics.py
scripts/         Train, calibrate and evaluate (listed under "Train, calibrate, evaluate")
tests/           Automated tests (made-up sounds only)
experiments/     login_log.csv (scores of every attempt), results.md, comparison/ (the five-setup test)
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

The models download by themselves the first time the app starts. The deepfake detector is
**1.27 GB**, so do this on good Wi-Fi before a demo. It goes to `.cache\huggingface` in your user
folder, and the app works offline after that. To download it ahead of time:

```powershell
.venv\Scripts\python -c "from pipeline import wav2vec; wav2vec.warm_up(); print('ready')"
```

Optional: our first deepfake detector, AASIST, is only needed to rerun the before/after comparison:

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
2. **Log in:** pick the name, press record, wait one second, read the sentence on screen (or upload a file),
   press *Verify my voice*. Each sentence works once and expires after 90 seconds.
3. **Test mode** (under the login button): label an attempt as Genuine, Impostor, L1 Replay,
   L2 AI clone or L2 AI clone (played). Every attempt's scores go to
   `experiments/login_log.csv` and its audio to `experiments/audio/` (local only).

**Record live or upload a file:** the recorder has a button for each, and uploads get the same four
checks. Uploads are there so we can demonstrate attacks. A real deployment should turn them off,
because an uploaded fake never touches a loudspeaker and the replay check can't catch it:

```powershell
.venv\Scripts\python app.py --mic-only
```

The app records the raw microphone signal: it turns off the browser's noise suppression,
echo cancellation and auto-gain, because those filters leave artifacts the deepfake detector
can mistake for synthetic speech.

## Train, calibrate, evaluate

| Script | What it does |
|---|---|
| `scripts/train_replay.py` | Trains the replay detector |
| `scripts/calibrate_replay.py` | Sets its threshold, using recordings it hasn't seen |
| `scripts/compare_pipelines.py` | Compares five setups on held-out recordings; writes `experiments/comparison/` |
| `scripts/evaluate_detection.py` | Scores every recording with each detector into one CSV |
| `scripts/calibrate_detection.py` | Suggests a threshold for AASIST (the current detector doesn't need it) |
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
| Deepfake detection | wav2vec 2.0 large, trained to spot fakes | The whole recording, raw 16 kHz waveform | A 24-layer transformer turns the sound into features, averages them over time, and gives a "real" and a "fake" score. We use real minus fake. | First, general speech. Then about 56,000 hours of real and 18,000 hours of fake speech from many tools |
| Replay detection | LFCC-GMM (two Gaussian mixture models) | 60 spectral numbers per 30 ms frame | Compares how well a "live" model and a "replayed" model explain the sound. Main cue: small loudspeakers lose the bass and change the highs. | Our own 56 live recordings and 6 replays |

## Chosen thresholds (`pipeline/config.py`)

A score at or above the threshold passes.

| Threshold | Value | Why |
|---|---|---|
| `LIVENESS_THRESHOLD` | 0.85 | At most one wrong word in nine. |
| `VERIFY_THRESHOLD` | 0.45 | The right person scored 0.46–0.80 (33 recordings) and the wrong person at most 0.43 (116 comparisons). The margin is thin. |
| `SPOOF_THRESHOLD` | 0 | The model's own line between "more likely fake" and "more likely real". Not tuned on our recordings. |
| Replay | about +0.48 | Saved inside the trained model, so it changes when you retrain. Halfway between live and replayed scores on held-out recordings. |

## Attack evaluation

98 recordings made through the app on Dec 11 and 12. The replay model and its threshold never saw
the recording being judged (cross-validation), and the deepfake threshold wasn't chosen from our
recordings at all. Ranges are 95% confidence intervals.

| Let in | Genuine | Impostors | Replays | AI clones, uploaded | AI clones, played out loud |
|---|---|---|---|---|---|
| Phrase + speaker + AASIST | 41 of 47 (75–94%) | 1 of 25 (1–20%) | 6 of 10 (31–83%) | 5 of 9 (27–81%) | 1 of 7 (3–51%) |
| + replay check | 41 of 47 (75–94%) | 1 of 25 (1–20%) | **0 of 10 (0–28%)** | 5 of 9 (27–81%) | **0 of 7 (0–35%)** |
| **+ wav2vec 2.0 instead of AASIST (the app now)** | 41 of 47 (75–94%) | 1 of 25 (1–20%) | 0 of 10 (0–28%) | **2 of 9 (6–55%)** | 0 of 7 (0–35%) |

![Logins let in by each setup](experiments/comparison/performance_comparison.png)

Full report: [`experiments/comparison/report.md`](experiments/comparison/report.md). Every login
with saved audio, judged by the current app: [`experiments/results.md`](experiments/results.md).

**What was detected**
- **AI clones** (XTTS-v2 and Chatterbox): the deepfake check caught 7 of 9 uploaded clones and 5 of 7
  played out loud. The other checks refused the 2 played ones it missed. AASIST caught none of the 16.
  71 of 72 live recordings pass the same check.
- **Replays** of the correct sentence: all 10 were refused by the replay check. Six of them passed
  every other check.
- **Impostors** (another member's real voice): 24 of 25 were refused.

**What got through, and why**
- **Two uploaded AI clones still get in** (Dec 12, 12:53 and 12:55 PM). They said the right sentence,
  matched the voiceprint (0.55 and 0.66) and scored +4.7 and +1.2 on the deepfake check, so it took
  them for real speech. An uploaded file never touches a loudspeaker, so the replay check can't help.
- **More got through with the first deepfake detector.** AASIST learned from fakes made in 2019 or
  earlier and rated our clones *above* live people on average (AUC 0.38 and 0.25, where 0.5 is
  guessing). No threshold could have fixed that, so we switched to a model trained on many more tools.
- **Replays got through until we added a replay check.** A replay is a real voice, so a deepfake
  detector lets it pass. The new one does too: 10 of 10.
- **One impostor attempt was let in** (Dec 11, 6:55 PM). Its audio matches the claimed person's
  voiceprint (0.59), so it may be a genuine login with the wrong label. It is counted as an error here.
- **Six genuine logins were refused:** three for the phrase, two for speaker match, and one by the
  deepfake check. One of the speaker mismatches scored only 0.09, so it may be mislabeled too.

**Limits of this evaluation**
- **Sixteen clone attempts is very few**, from two people and two tools.
- Playing a clone out loud hides some of its traces, so the deepfake check misses some of those. The
  replay check is the second line of defense.
- All replays went into one laptop.
- The speaker threshold was chosen using some of these recordings.
- Six logins first marked Genuine were relabeled Impostor after their audio matched a different
  member's voiceprint.

**Next steps:** record more clones, from more people and more tools, and more replays on
different devices.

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
| Deepfake detection | wav2vec 2.0 (`nii-yamagishilab/wav2vec-large-anti-deepfake`, CC BY-NC-SA 4.0) | Ge, Wang, Liu, Yamagishi. *Post-training for Deepfake Speech Detection.* arXiv:2506.21090, 2025. |
| Deepfake detection, first version | AASIST (pretrained on ASVspoof 2019 LA) | Jung et al. *AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks.* ICASSP 2022. |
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
