
import sys
from pathlib import Path
from itertools import combinations

import numpy as np
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.enroll import extract_embedding


def calibrate(data_dir):

    data_dir = Path(data_dir)
    embeddings = []

    for speaker_dir in sorted(data_dir.iterdir()):

        if not speaker_dir.is_dir():
            continue

        for audio_path in sorted(speaker_dir.glob("*.wav")):

            print(f"Processing: {audio_path}")

            embedding = extract_embedding(audio_path)

            embeddings.append(
                (speaker_dir.name, embedding)
            )

    genuine_scores = []
    impostor_scores = []

    for a, b in combinations(embeddings, 2):

        speaker_a, embedding_a = a
        speaker_b, embedding_b = b

        score = F.cosine_similarity(
            embedding_a,
            embedding_b,
            dim=0
        ).item()

        if speaker_a == speaker_b:
            genuine_scores.append(score)
        else:
            impostor_scores.append(score)

    if not genuine_scores or not impostor_scores:
        raise ValueError(
            "Need at least two speakers and multiple recordings."
        )

    genuine = np.array(genuine_scores)
    impostor = np.array(impostor_scores)

    thresholds = np.linspace(-1, 1, 2001)

    best_threshold = None
    best_error = float("inf")

    for threshold in thresholds:

        far = np.mean(impostor >= threshold)
        frr = np.mean(genuine < threshold)

        error = (far + frr) / 2

        if error < best_error:
            best_error = error
            best_threshold = threshold

    far = np.mean(impostor >= best_threshold)
    frr = np.mean(genuine < best_threshold)

    print("\n--- Calibration Results ---")

    print(f"Genuine comparisons: {len(genuine)}")
    print(f"Impostor comparisons: {len(impostor)}")

    print(f"\nSame-speaker mean: {genuine.mean():.4f}")
    print(f"Same-speaker minimum: {genuine.min():.4f}")
    print(f"Same-speaker maximum: {genuine.max():.4f}")

    print(f"\nDifferent-speaker mean: {impostor.mean():.4f}")
    print(f"Different-speaker minimum: {impostor.min():.4f}")
    print(f"Different-speaker maximum: {impostor.max():.4f}")

    print(f"\nRecommended threshold: {best_threshold:.4f}")
    print(f"False Acceptance Rate: {far:.2%}")
    print(f"False Rejection Rate: {frr:.2%}")
    print(f"Balanced accuracy: {1 - best_error:.2%}")

    return float(best_threshold)


if __name__ == "__main__":

    if len(sys.argv) != 2:
        print("Usage: calibrate.py data_directory")
        sys.exit(1)

    calibrate(sys.argv[1])
