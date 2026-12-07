
from pathlib import Path
from functools import lru_cache

import torch
import torch.nn.functional as F
import librosa

from speechbrain.inference.speaker import SpeakerRecognition
from speechbrain.utils.fetching import LocalStrategy

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "pretrained_models" / "spkrec-ecapa-voxceleb"
VOICEPRINT_DIR = ROOT / "data" / "voiceprints"


@lru_cache(maxsize=1)
def get_model():
    return SpeakerRecognition.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(MODEL_DIR),
        local_strategy=LocalStrategy.COPY
    )


def extract_embedding(audio_path):
    model = get_model()

    audio, _ = librosa.load(
        audio_path, sr=16000, mono=True
    )

    audio, _ = librosa.effects.trim(audio, top_db=30)

    if len(audio) == 0 or not audio.any():
        raise ValueError("Empty or silent recording")

    waveform = torch.tensor(audio).float().unsqueeze(0)

    with torch.no_grad():
        embedding = model.encode_batch(waveform)

    return F.normalize(embedding.flatten(), dim=0)


def enroll(username, audio_paths):
    if len(audio_paths) != 3:
        raise ValueError("Enrollment requires exactly 3 recordings")

    if not username or not username.isascii() or not username.isalnum():
        raise ValueError("Use an alphanumeric username")

    embeddings = [
        extract_embedding(path)
        for path in audio_paths
    ]

    voiceprint = torch.stack(embeddings).mean(dim=0)
    voiceprint = F.normalize(voiceprint, dim=0)

    VOICEPRINT_DIR.mkdir(parents=True, exist_ok=True)

    save_path = VOICEPRINT_DIR / f"{username}.pt"

    torch.save(voiceprint, save_path)

    return str(save_path)


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 5:
        print("Usage: enroll.py username clip1 clip2 clip3")
        sys.exit(1)

    result = enroll(sys.argv[1], sys.argv[2:])
    print(f"Enrollment successful: {result}")
