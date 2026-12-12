"""Pick an AASIST threshold from the team's own recordings.

The app now uses wav2vec 2.0, whose threshold (0) is the model's own and needs no tuning. This
is for comparisons, or to look at its scores with --method wav2vec2.

Usage (from the repo root):
    python scripts/calibrate_detection.py data/raw
    python scripts/calibrate_detection.py data/raw data/attacks

    data/raw/<member>/       real recordings from the laptop mic
    data/attacks/<type>/     fake recordings, e.g. replay/ and clone/ (optional)

Use the ORIGINAL recordings, not data/processed: see pipeline/detect.py for why.
Record the fakes through the same mic as the real clips, or the comparison is unfair.

Add --method multi_window to calibrate the whole-recording version instead of the original
(then also set DEEPFAKE_METHOD = "multi_window" in pipeline/config.py).

The threshold is set so at least 95% of real clips pass, and as many fakes as
possible are rejected. Run it again whenever new recordings come in.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import detect  # noqa: E402  (import after path setup)

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}
REAL_PASS_RATE = 0.95


def score_folder(folder: Path, method: str = "original") -> dict[str, list[float]]:
    """Score every clip, grouped by the subfolder it is in."""
    groups: dict[str, list[float]] = {}
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() in AUDIO_EXTS:
            value = detect.analyze(path, method).score
            groups.setdefault(path.parent.name, []).append(value)
            print(f"  {path.relative_to(folder)!s:40s} {value:8.2f}")
    if not groups:
        sys.exit(f"No audio files found in {folder}")
    return groups


def pick_threshold(real: list[float], fake: list[float]) -> float:
    real = sorted(real)
    lowest_passing = real[int((1 - REAL_PASS_RATE) * len(real) + 1e-9)]
    fakes_below = [s for s in fake if s < lowest_passing]
    if fakes_below:  # halfway between the real clips we keep and the closest fake we reject
        return (lowest_passing + max(fakes_below)) / 2
    return lowest_passing - 0.5  # no fakes to compare with: leave a little room


def main() -> None:
    method = "original"
    if "--method" in sys.argv:
        i = sys.argv.index("--method")
        method = sys.argv[i + 1] if i + 1 < len(sys.argv) else ""
        del sys.argv[i:i + 2]
    if len(sys.argv) not in (2, 3) or method not in detect.METHODS:
        sys.exit(__doc__)

    print("Real clips")
    real = score_folder(Path(sys.argv[1]), method)
    fake = {}
    if len(sys.argv) == 3:
        print("\nFake clips")
        fake = score_folder(Path(sys.argv[2]), method)

    all_real = sum(real.values(), [])
    all_fake = sum(fake.values(), [])
    threshold = pick_threshold(all_real, all_fake)

    print(f"\n{'group':20s} {'clips':>5s} {'lowest':>8s} {'median':>8s} {'highest':>8s}   accepted")
    print("-" * 66)
    for name, scores in [*real.items(), *((f"FAKE {k}", v) for k, v in fake.items())]:
        accepted = sum(s >= threshold for s in scores)
        print(
            f"{name:20s} {len(scores):5d} {min(scores):8.2f} {np.median(scores):8.2f} "
            f"{max(scores):8.2f}   {accepted} of {len(scores)}"
        )

    real_ok = sum(s >= threshold for s in all_real)
    print(f"\nReal clips accepted: {real_ok} of {len(all_real)}")
    if all_fake:
        fake_ok = sum(s < threshold for s in all_fake)
        print(f"Fake clips rejected: {fake_ok} of {len(all_fake)}")
    print(f"\nIn pipeline/config.py, set:  SPOOF_THRESHOLDS[{method!r}] = {threshold:.2f}")


if __name__ == "__main__":
    main()
