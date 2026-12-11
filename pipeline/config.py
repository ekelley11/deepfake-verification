"""Shared paths and decision thresholds.

The thresholds below are starting values. Calibrate them on the team's own
recordings (same laptops/mics as the demo) before reporting results.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENROLL_DIR = ROOT / "enrollments"            # saved voiceprints (gitignored)
LOG_FILE = ROOT / "experiments" / "login_log.csv"
SAMPLE_RATE = 16000

# Thresholds are tuned to minimize false accepts (impostors and fakes getting in),
# from experiments/login_log.csv and the saved Dec 11 recordings.

# Speaker verification: cosine similarity between the login clip and the enrolled
# voiceprint. 27 live Dec 11 clips scored against all four voiceprints: the right person
# got 0.463-0.83, the wrong person at most 0.448 (81 comparisons), so 0.45 splits them.
# The margin is thin, and Lukas's and Wellborn's new voiceprints still need real logins.
VERIFY_THRESHOLD = 0.45

# Spoof detection: AASIST bona fide score. Provisional, and known to be too strict: live
# Dec 11 recordings scored -5.6 to +1.3, so -2.5 rejects 12 of 27 of them while catching
# only 1 of 4 replays. Re-set once AI clones have been recorded through the app.
SPOOF_THRESHOLD = -2.5

# Liveness: share of the challenge sentence's words Whisper must hear. Genuine logins
# matched 1.00 or 0.89, plus 4 below 0.75, so 0.85 (at most one wrong word of nine)
# rejects no extra genuine logins compared with 0.75, while blocking a recording that
# gets two words wrong.
LIVENESS_THRESHOLD = 0.85
