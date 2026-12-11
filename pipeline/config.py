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
# from experiments/login_log.csv (56 attempts, Dec 6 + Dec 11).

# Speaker verification: cosine similarity between the login clip and the enrolled
# voiceprint. Impostors scored 0.07-0.12 and AI clones 0.21-0.24, so 0.30 blocks every
# one with a margin. (0.20 let a clone in.) Members whose genuine logins fall below
# this should re-enroll through the app's mic rather than lowering it.
VERIFY_THRESHOLD = 0.30

# Spoof detection: AASIST bona fide score. With the raw-mic recording path, genuine
# logins scored -4.7 to +1.3 (median -1.5), up from -6.6 to -2.1 with the browser's
# filters on. -2.5 passes most genuine raw-mic logins. Provisional: re-check once
# AI clones have been recorded through the raw-mic path.
SPOOF_THRESHOLD = -2.5

# Liveness: share of the challenge sentence's words Whisper must hear. Genuine logins
# matched 1.00 or 0.89, plus 4 below 0.75, so 0.85 (at most one wrong word of nine)
# rejects no extra genuine logins compared with 0.75, while blocking a recording that
# gets two words wrong.
LIVENESS_THRESHOLD = 0.85
