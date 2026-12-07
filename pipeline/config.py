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
VERIFY_THRESHOLD = 0.25

# Spoof detection: AASIST bona fide score. 0 separated ASVspoof clips perfectly,
# but live laptop-mic audio scores lower, so this will likely need lowering.
SPOOF_THRESHOLD = 0.0
