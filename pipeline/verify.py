
import sys

import torch
import torch.nn.functional as F

try:
    from .enroll import extract_embedding, VOICEPRINT_DIR
except ImportError:
    from enroll import extract_embedding, VOICEPRINT_DIR


# Temporary threshold until calibration is completed.
DEFAULT_THRESHOLD = 0.50


def verify(username, audio_path, threshold=DEFAULT_THRESHOLD):

    if not username or not username.isascii() or not username.isalnum():
        raise ValueError("Invalid username")

    voiceprint_path = VOICEPRINT_DIR / f"{username}.pt"

    if not voiceprint_path.exists():
        raise FileNotFoundError(
            f"No enrolled voiceprint found for {username}"
        )

    voiceprint = torch.load(
        voiceprint_path,
        map_location="cpu",
        weights_only=True
    )

    embedding = extract_embedding(audio_path)

    score = F.cosine_similarity(
        voiceprint.flatten(),
        embedding.flatten(),
        dim=0
    ).item()

    return {
        "username": username,
        "score": score,
        "threshold": threshold,
        "verified": score >= threshold
    }


if __name__ == "__main__":

    if len(sys.argv) not in (3, 4):
        print("Usage: verify.py username audio_path [threshold]")
        sys.exit(1)

    threshold = (
        float(sys.argv[3])
        if len(sys.argv) == 4
        else DEFAULT_THRESHOLD
    )

    result = verify(
        sys.argv[1],
        sys.argv[2],
        threshold
    )

    print(f"Username:         {result['username']}")
    print(f"Similarity score: {result['score']:.4f}")
    print(f"Threshold:        {result['threshold']:.4f}")
    print(f"Speaker verified: {result['verified']}")
