"""Liveness challenge: the user must say a random phrase shown at login.

A pre-recorded replay cannot contain a phrase it has never seen, so checking
that the spoken words match the challenge blocks Level 1 replay attacks.

TODO (detection/liveness owner): implement check_phrase() with Whisper
speech-to-text. Until then the app shows liveness as "Pending" and decides
on spoof detection + speaker verification only.
"""
import random

COLORS = ["blue", "orange", "silver", "green", "purple", "yellow", "red", "black", "white", "gold"]
NOUNS = ["river", "table", "mountain", "window", "engine", "castle", "garden", "planet", "rocket", "forest"]
NUMBERS = ["seven", "forty", "nineteen", "twelve", "sixty", "three", "eighty", "fifteen", "nine", "thirty"]


def random_phrase() -> str:
    return f"{random.choice(COLORS)} {random.choice(NOUNS)} {random.choice(NUMBERS)}"


def check_phrase(audio_path: str, phrase: str) -> tuple[bool, str]:
    """Return (passed, transcript): did the speaker say `phrase`?

    Suggested approach: transcribe with Whisper (e.g. the faster-whisper
    package, "base.en" model), lowercase and strip punctuation, then pass if
    every word of the phrase appears in the transcript.
    """
    raise NotImplementedError
