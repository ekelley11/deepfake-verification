"""Enrollment: turn a few clips of a speaker into one saved voiceprint."""
import re
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F

from pipeline.config import ENROLL_DIR
from pipeline.verify import embed, similarity


def clean_name(name: str) -> str:
    return re.sub(r"[^a-z0-9_]", "", name.strip().lower().replace(" ", "_"))


def enroll(name: str, clips: list[np.ndarray]) -> float:
    """Save the average embedding of `clips` under `name`.

    Returns the mean pairwise similarity between the clips, a quick check that
    the recordings are consistent (low values mean noise or a bad clip).
    """
    embs = [embed(c) for c in clips]
    voiceprint = F.normalize(torch.stack(embs).mean(dim=0), dim=0)
    ENROLL_DIR.mkdir(exist_ok=True)
    np.save(ENROLL_DIR / f"{clean_name(name)}.npy", voiceprint.numpy())
    pairs = [similarity(a, b) for a, b in combinations(embs, 2)]
    return float(np.mean(pairs)) if pairs else 1.0


def load_voiceprint(name: str) -> torch.Tensor:
    return torch.from_numpy(np.load(ENROLL_DIR / f"{clean_name(name)}.npy"))


def enrolled_users() -> list[str]:
    if not ENROLL_DIR.exists():
        return []
    return sorted(p.stem for p in ENROLL_DIR.glob("*.npy"))
