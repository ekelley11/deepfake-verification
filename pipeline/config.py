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
VERIFY_THRESHOLD = 0.40

# Spoof detection: AASIST bona fide score. 2.4 is halfway between our real and fake
# ASVspoof clips. Replace it with what scripts/calibrate_detection.py gives for our mics.
SPOOF_THRESHOLD = 2.4

# Liveness: share of the phrase's words Whisper must hear. On our 9-word phrases,
# 0.75 forgives two misheard words.
LIVENESS_THRESHOLD = 0.75
