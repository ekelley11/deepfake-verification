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
| AASIST decides what is a deepfake | wav2vec 2.0 decides (Dec 12). AASIST rated our AI clones *above* live people, so no threshold could catch them |
| The deepfake check heard the first 4 seconds | It hears the whole recording |
| A sentence could be used again and never expired | Each sentence works once, for 90 seconds, in one browser session |
| | Login takes the microphone or an uploaded file, for demos. `--mic-only` turns uploads off |
| A quiet or distorted recording got a score | The app asks for another recording |
| Deepfake threshold tuned on our recordings (−2.5, then −5.5) | 0, the model's own dividing line, not tuned on anything of ours |
| Log: 9 columns | The same 9 first, then 15 more. Old logs are upgraded without losing rows |

To go back to AASIST, set `DEEPFAKE_METHOD = "original"` in `pipeline/config.py`.

---

## 3. Technical explanation, for the report

Every detector uses the same convention: **a higher score means more genuine, and a score at
or above the threshold passes.** Scores are not probabilities. The deepfake detector outputs
the difference between two raw network values (logits) and the replay detector outputs a log-likelihood ratio.

### 3.1 Why AI detection and replay detection are separate

AASIST's pretrained weights come from ASVspoof 2019 *Logical Access*, where every fake is
text-to-speech or voice conversion fed in digitally. There are no loudspeakers in that data.
A replay is real human speech, so it has none of the synthesis artifacts AASIST looks for. What
it has is the fingerprint of an extra recording, loudspeaker, and room. ASVspoof treats replay as
its own task (*Physical Access*) for the same reason.

Our recordings show this: against replays, AASIST's AUC is 0.57, where 0.50 is guessing.

### 3.2 The deepfake detector: wav2vec 2.0

**How it works.** wav2vec 2.0 is a large network (24 transformer layers, 317 million numbers)
that first learned how speech sounds by filling in hidden parts of ordinary recordings. The
National Institute of Informatics in Japan then trained it further on about 56,000 hours of real
and 18,000 hours of fake speech, and published it as
[wav2vec-large-anti-deepfake](https://huggingface.co/nii-yamagishilab/wav2vec-large-anti-deepfake).
For each recording:

1. Scale the 16 kHz waveform to a standard volume.
2. Turn every 20 ms into 1,024 numbers that describe the sound in context.
3. Average them over the recording, and let one last layer give a "fake" and a "real" score.
4. Our score is real minus fake. Below 0, the model thinks fake is more likely.

**Why it replaced AASIST.** AASIST learned from fakes made in 2019 or earlier. It gave our
XTTS-v2 and Chatterbox clones *higher* scores than live people. The new model heard many more
tools during training. In its authors' test on real-world deepfakes (*In-the-Wild*), its error rate
was 1.9%, against 43% for AASIST. On a harder set (*Deepfake-Eval-2024*) it was 33%, so
it is not a complete answer either. XTTS and Chatterbox are not named in its training list.

**How we run it.** The authors load it with a package that is hard to install on Windows. We put
the same published weights into torchaudio's built-in copy of the network. Loading is strict:
if any part of the model is missing, the check fails and the login is refused. Recordings over 20
seconds are scored in pieces, and the lowest piece counts.

### 3.2b AASIST, our first detector

Kept for the before/after comparison.


AASIST takes 64,600 samples of raw audio (4.04 s at 16 kHz). Learned filters turn the waveform
into a time-frequency map. Graph attention then looks for artifacts across frequency bands and
across time, and combines both. The network has two outputs, and we use the bona fide one.

- **`original`**: the first 4.04 s. Shorter recordings are repeated to fill the window.
- **`multi_window`:** 4.04 s windows about every 2 s, evenly spaced so the last one ends where the
  recording ends. Windows with under 1 s of speech are skipped. The result keeps every window's
  score plus the mean, median, minimum, maximum and standard deviation. `AASIST_AGGREGATION`
  picks the one used for the decision.

`multi_window` didn't change any login result. Our logins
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
| Deepfake | 0 | The model's own line between "fake is more likely" and "real is more likely". Not chosen from our recordings, so our clone results are a fair test of it |
| Replay | about +0.48 | Halfway between live and replayed scores, using only recordings the model had not seen. It changes when the model is retrained |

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

98 recordings made through the app on one laptop on Dec 11 and 12: 47 genuine, 25 impostor,
10 replays, 9 AI clones uploaded and 7 AI clones played out loud. All five setups are tested on the
same recordings. Ranges are 95% confidence intervals.

| Logins let in | Genuine | Impostors | Replays | Clones, uploaded | Clones, played |
|---|---|---|---|---|---|
| 1. Original AASIST | 41 of 47 (75–94%) | 1 of 25 (1–20%) | 6 of 10 (31–83%) | 5 of 9 (27–81%) | 1 of 7 (3–51%) |
| 2. Multi-window AASIST | 41 of 47 (75–94%) | 1 of 25 (1–20%) | 6 of 10 (31–83%) | 5 of 9 (27–81%) | 1 of 7 (3–51%) |
| 3. Original AASIST + replay | 41 of 47 (75–94%) | 1 of 25 (1–20%) | 0 of 10 (0–28%) | 5 of 9 (27–81%) | 0 of 7 (0–35%) |
| 4. Multi-window AASIST + replay | 41 of 47 (75–94%) | 1 of 25 (1–20%) | 0 of 10 (0–28%) | 5 of 9 (27–81%) | 0 of 7 (0–35%) |
| **5. wav2vec 2.0 + replay (the app)** | 41 of 47 (75–94%) | 1 of 25 (1–20%) | 0 of 10 (0–28%) | **2 of 9 (6–55%)** | 0 of 7 (0–35%) |

The two deepfake detectors on their own, live people against each kind of clone:

| Detector | AUC, uploaded clones | AUC, played clones | Clones it lets pass | Live people it refuses |
|---|---|---|---|---|
| AASIST | 0.38 | 0.25 | 16 of 16 | 4 of 72 |
| wav2vec 2.0 | 0.99 | 0.98 | 4 of 16 | 1 of 72 |

An AUC below 0.5 means the detector has it backwards: AASIST found our clones *more* real than us.

![Logins let in by each setup](../experiments/comparison/performance_comparison.png)

![Held-out scores](../experiments/comparison/score_distributions.png)

**What this shows**
- Each part stops something the others miss: the replay check stops replays, and wav2vec 2.0 stops
  most clones that never touched a loudspeaker.
- Switching to wav2vec 2.0 didn't refuse more genuine users: 41 of 47 get in either way. It adds
  about 0.6 seconds per login on an idle laptop, and more when other programs are running.

**What this does not show**
- **That the app stops AI clones in general.** It let in 2 of 9 uploaded clones. With so few attempts,
  from two people and two tools, the true share could be anywhere from 6% to 55%.

Leaving out every recording of the test speaker gives the same counts for the app. Setups 1 and 3
let in one more genuine login (42 of 47).

All numbers and charts: [`experiments/comparison/report.md`](../experiments/comparison/report.md)
and [`by_speaker/report.md`](../experiments/comparison/by_speaker/report.md).

---

## 5. Known limitations

- **Some clones pass the deepfake check.** Of 9 uploaded clones, 2 scored above the line (+4.7 and
  +1.2) and got in. The other 7 scored −6.1 or lower. Of 7 played out loud, 2 passed (+2.0 and +0.4),
  but the phrase, speaker and replay checks refused them. Playing and re-recording a clone hides some
  of its traces. Raising the threshold enough to stop the +4.7 clone would also refuse live people.
- **One genuine login scored −2.4** and would be refused. Trying again usually works: the same
  person scored +8.0 and +10.0 later that morning.
- **New cloning tools** keep appearing, and no detector catches them all. On a hard public test
  the new model's error rate was 33%.
- **The replay detector has heard one setup:** replays into one laptop. Other speakers,
  especially large ones with good bass, may get past it.
- **A fake fed straight into the computer** (an uploaded file or a virtual microphone) never touches a
  loudspeaker, so the replay check won't see it. Only the deepfake check is left to catch it. Uploads
  are on for demos; a real deployment should run with `--mic-only`.
- **High voices** may be refused by the replay check. In the simulation, voices raised a full octave
  scored as low as −2.4.
- **Choices made on the same data.** The speaker threshold and the pitch copies were chosen using
  some of these recordings, so those results are a little optimistic.
- **Four speakers, one laptop, two days.** New people, microphones and rooms will score differently.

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

**Start it without a trained replay detector** (never grants access):

```powershell
.venv\Scripts\python app.py --experimental
```

**Run the five-setup comparison** (needs the optional AASIST download):

```powershell
.venv\Scripts\python scripts/compare_pipelines.py --split source
```

```powershell
.venv\Scripts\python scripts/compare_pipelines.py --split speaker
```

**Score every recording with each detector** (one CSV row each, in `experiments/evaluation/`):

```powershell
.venv\Scripts\python scripts/evaluate_detection.py --detectors wav2vec2 original multi_window replay
```

**Suggest an AASIST threshold** (not needed for the current detector):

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

**The easy way** is the app. Start it, pick the attempt type under *Test mode*,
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
- Ge, Wang, Liu, Yamagishi. *Post-training for Deepfake Speech Detection.* arXiv:2506.21090, 2025.
  Model (CC BY-NC-SA 4.0): <https://huggingface.co/nii-yamagishilab/wav2vec-large-anti-deepfake>
- Baevski et al. *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech
  Representations.* NeurIPS 2020.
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
