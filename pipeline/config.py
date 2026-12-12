"""Shared paths and decision thresholds.

The thresholds below are starting values. Calibrate them on the team's own
recordings (same laptops/mics as the demo) before reporting results.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENROLL_DIR = ROOT / "enrollments"            # saved voiceprints (gitignored)
LOG_FILE = ROOT / "experiments" / "login_log.csv"
SAMPLE_RATE = 16000

# Thresholds are tuned to minimize false accepts (impostors and fakes getting in),
# from experiments/login_log.csv and the saved Dec 11 recordings.

# Speaker verification: cosine similarity between the login clip and the enrolled
# voiceprint. On the 50 live Dec 11 recordings the right person scored 0.463-0.80 (33) and
# the wrong person at most 0.434 (116 comparisons), so 0.45 splits them with a thin margin.
VERIFY_THRESHOLD = 0.45

# Deepfake detection. Which detector decides:
#   "wav2vec2"       wav2vec 2.0 (pipeline/wav2vec.py). Used since Dec 12.
#   "original"       AASIST, first ~4 s. It scored our XTTS and Chatterbox clones HIGHER than
#   "multi_window"   AASIST, whole recording.    live people, so no threshold could catch them.
DEEPFAKE_METHOD = "wav2vec2"
# wav2vec2: 0 is the model's own line between "more likely fake" and "more likely real". It was
# not tuned on our recordings. 4 uploaded clones scored -10.6 to -6.1, 6 played out loud -3.0 to
# +2.0 (2 passed), and 67 of 68 live recordings +1.0 to +10.5 (the other: -2.4).
# AASIST: set where about 95% of live recordings pass. It stops only very obvious fakes.
SPOOF_THRESHOLDS = {"wav2vec2": 0.0, "original": -5.5, "multi_window": -5.5}
SPOOF_THRESHOLD = SPOOF_THRESHOLDS[DEEPFAKE_METHOD]

# Liveness: share of the challenge sentence's words Whisper must hear. Genuine logins
# matched 1.00 or 0.89, plus 4 below 0.75, so 0.85 (at most one wrong word of nine)
# rejects no extra genuine logins compared with 0.75, while blocking a recording that
# gets two words wrong.
LIVENESS_THRESHOLD = 0.85

# ---------------------------------------------------------------- recording quality
MIN_SPEECH_SECONDS = 1.5   # less speech than this: ask for another recording
MAX_CLIPPED_SHARE = 0.01   # more samples than this stuck at full volume: distorted

# ---------------------------------------------------------------- AASIST windows (comparisons only)
AASIST_AGGREGATION = "mean"       # multi_window only: "mean", "median", "min" or "max"
WINDOW_STRIDE_SECONDS = 2.0       # ~4 s windows every 2 s = 50% overlap
MIN_WINDOW_SPEECH = 1.0           # skip windows with less speech (seconds)

# ---------------------------------------------------------------- replay detector (LFCC-GMM)
REPLAY_MODEL = ROOT / "models" / "replay_lfcc_gmm.npz"   # trained locally, gitignored
# None = use the threshold scripts/calibrate_replay.py saved inside the model. A number
# here overrides it.
REPLAY_THRESHOLD = None
# Feature settings live in pipeline/features.py (LfccConfig), training settings in
# pipeline/replay.py (GmmConfig). Both are saved inside the trained model.

# ---------------------------------------------------------------- datasets
DATA_DIR = ROOT / "data"
ATTEMPT_AUDIO_DIR = ROOT / "experiments" / "audio"       # recordings the app saved
# Set the environment variable to keep the big downloads on another drive.
ASVSPOOF2019_PA = Path(os.environ.get("ASVSPOOF2019_PA", DATA_DIR / "asvspoof2019_pa"))
ASVSPOOF2021_PA = Path(os.environ.get("ASVSPOOF2021_PA", DATA_DIR / "asvspoof2021_pa"))
RANDOM_SEED = 0

# ---------------------------------------------------------------- app behaviour
CHALLENGE_SECONDS = 90            # a challenge sentence stops working after this long
TWO_STAGE_CHALLENGE = False       # reveal a second sentence while the user is recording
SECOND_STAGE_DELAY = 6.0          # seconds after recording starts
# Login accepts uploaded files as well as the microphone, so attacks can be demonstrated. A real
# deployment should not: an uploaded fake never touches a loudspeaker, so the replay check can't
# catch it. Microphone only:  python app.py --mic-only
ALLOW_UPLOADS = True
# Experimental mode runs even when a detector is missing, and never says "Access granted".
# Turn it on with:  python app.py --experimental
EXPERIMENTAL_MODE = os.environ.get("VOICEGATE_EXPERIMENTAL", "") == "1"
