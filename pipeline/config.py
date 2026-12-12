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

# Spoof detection: AASIST bona fide score. We have no AI clones recorded through the app, so
# this can't be tuned to catch them: it is set where 48 of our 50 live Dec 11 recordings pass
# (they scored -7.0 to +1.3). The earlier -2.5 refused 31 of those 50. At this level AASIST
# only stops very obvious fakes. Re-set it once clones have been recorded.
SPOOF_THRESHOLD = -5.5

# Liveness: share of the challenge sentence's words Whisper must hear. Genuine logins
# matched 1.00 or 0.89, plus 4 below 0.75, so 0.85 (at most one wrong word of nine)
# rejects no extra genuine logins compared with 0.75, while blocking a recording that
# gets two words wrong.
LIVENESS_THRESHOLD = 0.85

# ---------------------------------------------------------------- recording quality
MIN_SPEECH_SECONDS = 1.5   # less speech than this: ask for another recording
MAX_CLIPPED_SHARE = 0.01   # more samples than this stuck at full volume: distorted

# ---------------------------------------------------------------- AASIST windows
AASIST_METHOD = "original"        # "original" (first ~4 s) or "multi_window" (whole recording)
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
# Experimental mode allows file uploads and missing detectors, and never says "Access
# granted". Turn it on with:  python app.py --experimental
EXPERIMENTAL_MODE = os.environ.get("VOICEGATE_EXPERIMENTAL", "") == "1"
