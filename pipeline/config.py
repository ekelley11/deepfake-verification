"""Shared paths and decision thresholds.

The thresholds below are starting values. Calibrate them on the team's own
recordings (same laptops/mics as the demo) before reporting results.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENROLL_DIR = ROOT / "enrollments"            # saved voiceprints (gitignored)
LOG_FILE = ROOT / "experiments" / "login_log.csv"
SAMPLE_RATE = 16000

# Speaker verification: cosine similarity between the login clip and the
# enrolled voiceprint. 0.25 is SpeechBrain's default for this model.
# Interim value: re-check once impostor ("Other") attempts are logged.
VERIFY_THRESHOLD = 0.20

# Spoof detection: AASIST bona fide score. On our laptop mics, 28 genuine logins
# scored -3.0 to -6.6, so the threshold sits just below the lowest (-6.6 - 0.4).
SPOOF_THRESHOLD = -7.0

# Liveness: share of the phrase's words Whisper must hear. On our 9-word phrases,
# 0.75 forgives two misheard words.
LIVENESS_THRESHOLD = 0.75
