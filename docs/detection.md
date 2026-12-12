# How VoiceGate detects fakes

1. [The short version, for class](#1-the-short-version-for-class)
2. [What changed](#2-what-changed)
3. [Technical explanation, for the report](#3-technical-explanation-for-the-report)
4. [Results](#4-results)
5. [Known limitations](#5-known-limitations)
6. [Commands](#6-commands)
7. [Recording your own test data](#7-recording-your-own-test-data)
8. [Public datasets](#8-public-datasets)
9. [References](#9-references)

---

## 1. The short version, for class

There are three ways to cheat a voice login, and each one leaves a different clue.

| Attack | The clue | What catches it |
|---|---|---|
| **Impostor:** a different person talks | It's the wrong voice | Speaker match |
| **AI clone:** a computer makes the voice | Tiny patterns in the sound that people don't make | Deepfake detection |
| **Replay:** a recording is played through a speaker | The speaker changes the sound, mostly by losing the bass | Replay detection |

There is also a **random sentence** on screen. A recording made yesterday says the wrong
words, so it fails.

**Why not one detector for everything?** A replay *is* a real human voice. A deepfake detector
that asks "did a human say this?" correctly answers yes. So we ask a second question: "did this
come from a mouth or from a loudspeaker?"

**How replay detection works.** We give the computer two groups of examples: live people, and
phones playing recordings. It learns what each group usually sounds like. For a new recording it
asks, "which group does this sound more like?" Above zero means live, below zero means speaker.

**You need all four checks to pass.** If a check breaks or is missing, the answer is no.

---

## 2. What changed

| Before | Now |
|---|---|
| Three checks | Four: phrase, speaker, deepfake, replay |
| AASIST looked at the first 4 seconds | The same by default. Can also look at the whole recording (`multi_window`) |
| A sentence could be used again and never expired | Each sentence works once, for 90 seconds, in one browser session |
| Audio files could be uploaded at login | Microphone only. Uploads need `--experimental` |
| A quiet or distorted recording got a score | The app asks for another recording |
| Deepfake threshold −2.5 refused 31 of 50 live recordings | −5.5 refuses 2 of 50 |
| Log: 9 columns | The same 9 first, then 15 more. Old logs are upgraded without losing rows |

`spoof_score()`, `check_phrase()` and the existing scripts still work. `spoof_score()` gave
exactly the same numbers before and after on 20 recordings.

---

## 3. Technical explanation, for the report

Every detector uses the same convention: **a higher score means more genuine, and a score at
or above the threshold passes.** Scores are not probabilities. AASIST outputs a raw network
value (a logit) and the replay detector outputs a log-likelihood ratio.

### 3.1 Why AI detection and replay detection are separate

AASIST's pretrained weights come from ASVspoof 2019 *Logical Access*, where every fake is
text-to-speech or voice conversion fed in digitally. There are no loudspeakers in that data.
A replay is real human speech, so it has none of the synthesis artifacts AASIST looks for. What
it has is the fingerprint of an extra recording, loudspeaker, and room. ASVspoof treats replay as
its own task (*Physical Access*) for the same reason.

Our recordings show this: against replays, AASIST's AUC is 0.52, where 0.50 is guessing.

### 3.2 AASIST, and scoring several windows

AASIST takes 64,600 samples of raw audio (4.04 s at 16 kHz). Learned filters turn the waveform
into a time-frequency map. Graph attention then looks for artifacts across frequency bands and
across time, and combines both. The network has two outputs, and we use the bona fide one.

- **`original`** (default): the first 4.04 s. Shorter recordings are repeated to fill the window.
- **`multi_window`:** 4.04 s windows about every 2 s, evenly spaced so the last one ends where the
  recording ends. Windows with under 1 s of speech are skipped. The result keeps every window's
  score plus the mean, median, minimum, maximum and standard deviation. `AASIST_AGGREGATION`
  picks the one used for the decision.

`original` stays the default because `multi_window` didn't change any login result. Our logins
are about 4.5 s long, so the windows almost completely overlap. It would matter for longer
recordings with a fake part in the middle.

### 3.3 LFCC features

The recording is cut into short frames, and each frame is described by a few numbers:

1. Take 30 ms frames every 15 ms and compute a 1024-point spectrum of each.
2. Add up the energy in 70 triangular bands, **evenly spaced** from 0 to 8 kHz.
3. Take the logarithm, then a discrete cosine transform, and keep the first 20 values.
4. Add how those values change over time (delta) and how that change changes (delta-delta).

That gives 60 numbers per frame. Speech recognition normally uses *mel* bands, which are narrow
at low frequencies and wide at high ones, like human hearing. Linear bands keep detail at high
frequencies too, where loudspeakers also leave traces. These are the settings of the ASVspoof
2021 LFCC-GMM baseline. Ours is a Python implementation written from its documented settings,
not a copy of its code.

### 3.4 Gaussian mixture models and the replay score

A Gaussian mixture model describes a cloud of points as a sum of bell curves. We train two with
expectation-maximization: one on frames of live speech and one on frames of replayed speech. For
a new recording with frames *x₁ … x_T*:

```
score = average over frames of [ log p(x | live) − log p(x | replay) ]
```

Positive means the live model explains the sound better. Averaging means the length of the
recording doesn't matter.

| Setting | ASVspoof 2021 baseline | Ours | Why |
|---|---|---|---|
| Components | 512 | 16 | We have minutes of audio, not hours. 512 would memorize it |
| Frames used | all | speech only | So it can't learn from how long people pause |
| Extra training copies | none | pitch raised 3, 6 and 9 semitones | See below |

**Pitch copies.** A small loudspeaker can't play bass. Our four voices are all low (about
95–116 Hz), so "no bass" was an easy clue. But higher voices naturally have less bass, so the
detector could have refused them. In a test that raised the pitch of speakers the model had never
heard, the lowest live score at +8 semitones went from −4.1 without the copies to +3.6 with them.

### 3.5 Thresholds

| Check | Threshold | How it was chosen |
|---|---|---|
| Phrase | 0.85 | At most one wrong word in a nine-word sentence |
| Speaker | 0.45 | The right person scored 0.46 to 0.80 (33 recordings). The wrong person scored at most 0.43 (116 comparisons) |
| Deepfake | −5.5 | Set so about 95% of live people pass. It could not be tuned to catch clones because we have no recordings of them |
| Replay | +0.33 | Halfway between the lowest live score (+4.58) and the highest replay score (−3.93), using only recordings the model had not seen |

The replay threshold is saved inside the model file. `REPLAY_THRESHOLD` in `pipeline/config.py`
overrides it.

### 3.6 Liveness

The sentence comes from a cryptographic random generator (`secrets`). The server keeps it, not
the browser. It is accepted once, within 90 seconds, and only from the browser session it was
shown to. Every attempt gets a new one. With `TWO_STAGE_CHALLENGE = True`, a second sentence
appears six seconds after recording starts, and both must be said in order. That gives an
attacker less time to type the words into a cloning tool.

### 3.7 The decision

`pipeline/decision.py` lets someone in only if all four checks ran and passed. A missing model,
a crash or a score that isn't a number is a refusal. Experimental mode can run with checks
missing, but it never shows "Access granted".

### 3.8 How we avoided fooling ourselves

- **Cross-validation.** We only have a few recordings, so the replay model is trained six times,
  each time leaving out a different sixth. Every recording is judged by a model that never heard
  it, using a threshold that never saw it.
- **Leave one speaker out.** The same test again, with every recording of a person left out.
- **Grouping.** Recordings with the same `source_id` always stay on the same side of the split.
- **Shuffled labels.** With random labels the detector should be useless, and it was (AUC 0.34 to 0.72).
- **ASVspoof:** train on `train`, set the threshold on `dev`, and report on `eval` or 2021 only.

---

## 4. Results

56 recordings made through the app on one laptop on Dec 11: 33 genuine, 17 impostor, 6 replays.
The same recordings are used for all four setups. Ranges are 95% confidence intervals.

| Setup | Genuine let in | Impostors let in | Replays let in | Time per login |
|---|---|---|---|---|
| 1. Original AASIST | 30 of 33 (76–97%) | 0 of 17 (0–18%) | 4 of 6 (30–90%) | about 1.3 s |
| 2. Multi-window AASIST | 30 of 33 (76–97%) | 0 of 17 (0–18%) | 4 of 6 (30–90%) | about 1.4 s |
| **3. Original AASIST + replay (the app)** | 30 of 33 (76–97%) | 0 of 17 (0–18%) | **0 of 6 (0–39%)** | about 1.3 s |
| 4. Multi-window AASIST + replay | 30 of 33 (76–97%) | 0 of 17 (0–18%) | 0 of 6 (0–39%) | about 1.4 s |

Leave-one-speaker-out gives the same counts.

![Logins let in by each setup](../experiments/comparison/performance_comparison.png)

![Held-out scores](../experiments/comparison/score_distributions.png)

**What this shows**
- The replay check stopped the four replays that got past the other three checks, with no extra
  genuine users refused and about 0.01 s of extra time.
- Multi-window AASIST made no difference on recordings this short.
- All three refused genuine logins failed the phrase check. One also failed AASIST.

**What this does not show**
- **Nothing here measures AI clones.** We have no recordings of them.
- Six replays is very few. The true rate of replays getting in could be as high as 39%.

All numbers and charts: [`experiments/comparison/report.md`](../experiments/comparison/report.md)
and [`by_speaker/report.md`](../experiments/comparison/by_speaker/report.md).

---

## 5. Known limitations

- **AI clones are untested through the current app.** On 10 benchmark recordings, AASIST ranked
  every real one above every fake, but at −5.5 it lets 4 of the 5 fakes pass. On our laptop mic,
  live speech scores so low that a stricter threshold would refuse the team. Treat AASIST as
  a check that stops only obvious fakes until clones are recorded.
- **The two AI clones tried on Dec 6** would be refused today by speaker match (0.21 and 0.24
  against 0.45), not by AASIST.
- **The replay detector has heard one setup:** six replays into one laptop. Other speakers,
  especially large ones with good bass, may get past it.
- **A fake fed straight into the computer** (a virtual microphone) never touches a loudspeaker, so
  the replay check won't see it. The app can't tell a virtual microphone from a real one.
- **High voices** may be refused. In the simulation, voices raised a full octave scored as low as −2.4.
- **Choices made on the same data.** The speaker threshold and the pitch copies were chosen using
  some of these recordings, so those results are a little optimistic.
- **Four speakers, one laptop, one day.** New people, microphones and rooms will score differently.

---

## 6. Commands

Run these in PowerShell, from the repo folder, one at a time. Setup is in the
[README](../README.md#setup-windows-python-311).

**Train the replay detector** on the recordings in `experiments/audio` (about a minute):

```powershell
.venv\Scripts\python scripts/train_replay.py --dataset app
```

**Set its threshold.** Until this runs, the app refuses every login:

```powershell
.venv\Scripts\python scripts/calibrate_replay.py --dataset app
```

**Start the app:**

```powershell
.venv\Scripts\python app.py
```

**Start it for testing**, with uploads allowed:

```powershell
.venv\Scripts\python app.py --experimental
```

**Run the four-setup comparison:**

```powershell
.venv\Scripts\python scripts/compare_pipelines.py --split source
```

```powershell
.venv\Scripts\python scripts/compare_pipelines.py --split speaker
```

**Score every recording with each detector** (one CSV row each, in `experiments/evaluation/`):

```powershell
.venv\Scripts\python scripts/evaluate_detection.py --detectors original multi_window replay
```

**Suggest an AASIST threshold:**

```powershell
.venv\Scripts\python scripts/calibrate_detection.py experiments/audio/real experiments/audio/attacks/l2_clone
```

**Run the automated tests:**

```powershell
.venv\Scripts\python -m pytest
```

The tests use made-up sounds and check that the software works. They say nothing about accuracy.

### Reading the numbers

| Term | Meaning |
|---|---|
| FAR | Share of attacks let in. Lower is better |
| FRR | Share of real users refused. Lower is better |
| EER | The error rate at the threshold where FAR equals FRR |
| AUC | 1.0 is perfect separation, 0.5 is guessing |
| 95% interval | The range the true rate plausibly falls in. Wide means too few recordings |

---

## 7. Recording your own test data

Only record people who signed the consent form, and only clone a voice whose owner agreed to it.

**The easy way** is the app. Start it with `--experimental`, pick the attempt type under *Test mode*,
and log in. The audio and label are saved for you.

| Attempt type | How to do it |
|---|---|
| Genuine | Say the sentence as yourself |
| Impostor | Say it while logging in as someone else |
| L1 Replay | Record someone saying the sentence on a phone, then play it to the laptop |
| L2 AI clone | Upload the cloned audio file |
| L2 AI clone (played) | Play the cloned audio to the laptop through a speaker |

Aim for at least 20 of each, and change the phone, distance and volume between replays.
Training needs both live recordings and at least two replays; more is much better.
Then run: train → set the threshold → compare → restart the app.

**Or use folders.** Put audio in `data/`:

```
data/genuine/   data/impostor/   data/ai_clone/   data/replay/   data/replay_ai/
data/metadata.csv      (optional)
```

```
file,speaker_id,source_id,microphone_device,playback_device,generator
replay/r1.wav,ann,ann_01,laptop,iPhone 15,
```

Give a recording and every replay of it the same `source_id`, so they can't end up on both sides
of a test. Then use `--dataset local` to train and calibrate, or `--source local` to evaluate.

---

## 8. Public datasets

Optional, large, and **never downloaded automatically**. We have not trained on or tested with
them; the loaders were tested on small made-up folders with the same layout.

### ASVspoof 2019 Physical Access (training and threshold setting)

Download `PA.zip` from <https://doi.org/10.7488/ds/2555> and unzip it into `data/asvspoof2019_pa/`:

```
data/asvspoof2019_pa/PA/
  ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt   (also dev.trl, eval.trl)
  ASVspoof2019_PA_train/flac/*.flac                               (also _dev, _eval)
```

These commands keep it separate from the team's model:

```powershell
.venv\Scripts\python scripts/train_replay.py --dataset asvspoof2019 --components 512 --init random_from_data --output models/replay_asvspoof.npz
```

```powershell
.venv\Scripts\python scripts/calibrate_replay.py --dataset asvspoof2019 --model models/replay_asvspoof.npz
```

Add `--small` to either one for a quick trial with 100 recordings per class. The replays in this
set are *simulated* with room acoustics software, so a model trained on it may not work on our laptop.

### ASVspoof 2021 Physical Access (final testing only)

Seven parts, about 45 GB in total: <https://zenodo.org/record/4834716>. Also download the answer
keys: <https://www.asvspoof.org/asvspoof2021/PA-keys-full.tar.gz>. Unpack both into
`data/asvspoof2021_pa/`:

```
data/asvspoof2021_pa/
  ASVspoof2021_PA_eval/flac/*.flac
  keys/PA/CM/trial_metadata.txt
```

```powershell
.venv\Scripts\python scripts/evaluate_detection.py --source asvspoof2021 --detectors replay --limit 2000
```

Never train or set thresholds on this set. The scripts don't offer it as an option.

To keep the files on another drive, set the folder first (for this PowerShell window only):

```powershell
$env:ASVSPOOF2019_PA = "D:\asvspoof2019_pa"
```

---

## 9. References

**Detectors and features**
- Jung et al. *AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention
  Networks.* ICASSP 2022. Code and weights: <https://github.com/clovaai/aasist>
- Sahidullah, Kinnunen, Hanilçi. *A Comparison of Features for Synthetic Speech Detection.*
  Interspeech 2015. (LFCC for spoofing detection)
- Tak et al. *Spoofing Attack Detection using the Non-linear Fusion of Sub-band Classifiers.*
  Interspeech 2020. (The LFCC-GMM setup used by the 2021 baseline)
- ASVspoof 2021 baselines: <https://github.com/asvspoof-challenge/2021>

**Datasets**
- Todisco et al. *ASVspoof 2019: Future Horizons in Spoofed and Fake Audio Detection.*
  Interspeech 2019.
- Wang et al. *ASVspoof 2019: A large-scale public database of synthesized, converted and
  replayed speech.* Computer Speech & Language, 2020.
- Yamagishi et al. *ASVspoof 2021: accelerating progress in spoofed and deepfake speech
  detection.* ASVspoof 2021 Workshop.
- Liu et al. *ASVspoof 2021: Towards Spoofed and Deepfake Speech Detection in the Wild.*
  arXiv:2210.02437.

Speaker verification and speech recognition models are cited in the [README](../README.md#models).
