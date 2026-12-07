
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.verify import embed, similarity
from preprocessing.preprocess import preprocess


def calibrate(data_dir):

    data_dir = Path(data_dir)
    speakers = {}

    for speaker_dir in sorted(data_dir.iterdir()):

        if not speaker_dir.is_dir():
            continue

        files = sorted(
            speaker_dir.glob("*.wav"),
            key=lambda p: (
                int(p.stem.rsplit("_", 1)[-1])
                if p.stem.rsplit("_", 1)[-1].isdigit()
                else 9999,
                p.name
            )
        )

        if len(files) < 7:
            print(f"Skipping {speaker_dir.name}: need 7 clips")
            continue

        embeddings = []

        for audio_path in files[:7]:
            print(f"Processing: {audio_path}")
            wav = preprocess(audio_path)
            embeddings.append(embed(wav))

        voiceprint = F.normalize(
            torch.stack(embeddings[:3]).mean(dim=0),
            dim=0
        )

        speakers[speaker_dir.name] = {
            "voiceprint": voiceprint,
            "login_clips": embeddings[3:7]
        }

    if len(speakers) < 2:
        raise ValueError(
            "Calibration requires at least two speakers "
            "with seven recordings each."
        )

    genuine_scores = []
    impostor_scores = []

    for name, data in speakers.items():

        for login_embedding in data["login_clips"]:

            for target, target_data in speakers.items():

                score = similarity(
                    login_embedding,
                    target_data["voiceprint"]
                )

                if name == target:
                    genuine_scores.append(score)
                else:
                    impostor_scores.append(score)

    genuine = np.array(genuine_scores)
    impostor = np.array(impostor_scores)

    thresholds = np.linspace(-1, 1, 2001)

    errors = []

    for threshold in thresholds:
        far = np.mean(impostor >= threshold)
        frr = np.mean(genuine < threshold)
        errors.append((far + frr) / 2)

    errors = np.array(errors)
    best_error = errors.min()

    candidates = thresholds[
        np.isclose(errors, best_error)
    ]

    midpoint = (
        genuine.min() + impostor.max()
    ) / 2

    best_threshold = candidates[
        np.argmin(np.abs(candidates - midpoint))
    ]

    far = np.mean(impostor >= best_threshold)
    frr = np.mean(genuine < best_threshold)

    print("\n--- Calibration Results ---")
    print(f"Speakers: {len(speakers)}")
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
