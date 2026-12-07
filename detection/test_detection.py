"""Inference test for spoof / deepfake detection (AASIST).

One-time setup (from the repo root):
    git clone https://github.com/clovaai/aasist.git detection/aasist

Usage:
    python detection/test_detection.py <audio> [<audio> ...]

Prints a bona fide score per clip. Higher = more likely real human speech,
lower = more likely spoofed / AI-generated. Run it on a few real and a few
fake ASVspoof clips and screenshot the output.

Scores are relative, not a fixed real/fake verdict: audio from outside
ASVspoof 2019 (different mics, accents, compression) shifts every score.
The accept/reject threshold gets calibrated on our own data later.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import detect  # noqa: E402  (import after path setup)


def load_labels() -> dict:
    """Ground-truth labels from an ASVspoof protocol file in data/asvspoof, if present."""
    labels = {}
    for proto in (ROOT / "data" / "asvspoof").glob("*.cm.*.txt"):
        for line in proto.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5:
                _, utt, _, attack, label = parts
                labels[utt] = label if label == "bonafide" else f"spoof ({attack})"
    return labels


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    labels = load_labels()
    print("Model: AASIST (pretrained on ASVspoof 2019 LA)")
    print("Bona fide score: higher = more likely real speech, lower = more likely spoofed\n")
    print(f"{'file':22s} {'score':>9s}   {'true label':16s}")
    print("-" * 52)
    for path in sys.argv[1:]:
        truth = labels.get(Path(path).stem, "unknown")
        print(f"{Path(path).name:22s} {detect.spoof_score(path):9.4f}   {truth:16s}")


if __name__ == "__main__":
    main()
