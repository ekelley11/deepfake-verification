"""Liveness: did the speaker say the random phrase we just showed them? (Whisper)

An old recording of someone's voice fails because it says the wrong words.
Use a new phrase for every login attempt, or a replay would work again.

Try it from the repo root:
    python -m pipeline.liveness                        print a phrase to record
    python -m pipeline.liveness <audio> "<phrase>"     check the recording
"""
import secrets
import sys
from functools import lru_cache

import whisper
from whisper.normalizers import EnglishTextNormalizer

from pipeline.audio import load_untrimmed
from pipeline.config import LIVENESS_THRESHOLD

WHISPER_MODEL = "base.en"

# Everyday words that are hard to mistake for each other. Numbers that sound like
# other words (two/to, four/for, eight/ate) are left out. A recording of an old phrase
# has about a 1 in 900 chance of being close enough to a new one to pass.
ADJECTIVES = "purple yellow golden silver hungry friendly happy angry lazy gentle broken famous".split()
ANIMALS = "tiger monkey rabbit dolphin lizard donkey elephant octopus crocodile kangaroo chicken buffalo".split()
VERBS = "carried painted borrowed collected delivered discovered counted returned".split()
NUMBERS = "three five six seven nine eleven twelve twenty".split()
OBJECTS = "lemons pencils candles buttons blankets baskets bottles pumpkins hammers umbrellas balloons sandwiches".split()
PLACES = "kitchen garden library hospital museum airport castle forest village elevator stadium market".split()

_normalize = EnglishTextNormalizer()  # lowercase, no punctuation, "seven" -> "7"


def random_phrase() -> str:
    """A random phrase, e.g. "The purple tiger carried seven lemons in the kitchen."."""
    pick = secrets.choice
    return (
        f"The {pick(ADJECTIVES)} {pick(ANIMALS)} {pick(VERBS)} "
        f"{pick(NUMBERS)} {pick(OBJECTS)} in the {pick(PLACES)}."
    )


@lru_cache(maxsize=1)
def _model():
    return whisper.load_model(WHISPER_MODEL, device="cpu")


def transcribe(path) -> str:
    # Never give Whisper the expected phrase (initial_prompt): it would be biased toward
    # hearing it, and could pass someone who said something else.
    result = _model().transcribe(load_untrimmed(path), temperature=0, fp16=False)
    return result["text"].strip()


def match(phrase: str, heard: str) -> float:
    """1 minus the word error rate: wrong, missing and extra words all cost points."""
    want, got = _normalize(phrase).split(), _normalize(heard).split()
    # Edit distance, one row at a time. row[j] = edits to turn want[:i] into got[:j].
    row = list(range(len(got) + 1))
    for i, w in enumerate(want, 1):
        prev, row = row, [i]
        for j, g in enumerate(got, 1):
            row.append(min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (w != g)))
    return max(0.0, 1 - row[-1] / len(want))


def match_all(phrases, heard: str) -> float:
    """Match for one sentence, or for several read one after the other.

    With several, the words heard are cut where the sentences fit best, and the worst
    sentence's match is returned: reading only one of them well is not enough.
    """
    if len(phrases) == 1:
        return match(phrases[0], heard)
    words = heard.split()
    first, rest = phrases[0], phrases[1:]
    return max(min(match(first, " ".join(words[:i])), match_all(rest, " ".join(words[i:])))
               for i in range(len(words) + 1))


def check_phrase(audio_path, phrase: str) -> tuple[bool, str]:
    """Return (passed, transcript): did the speaker say `phrase`?"""
    heard = transcribe(audio_path)
    return match(phrase, heard) >= LIVENESS_THRESHOLD, heard


def warm_up() -> None:
    _model()


def main() -> None:
    if len(sys.argv) == 1:
        print(random_phrase())
    elif len(sys.argv) == 3:
        audio, phrase = sys.argv[1:]
        passed, heard = check_phrase(audio, phrase)
        print(f"Phrase:  {phrase}")
        print(f"Heard:   {heard}")
        print(f"Score:   {match(phrase, heard):.2f}  (needs {LIVENESS_THRESHOLD})")
        print(f"Result:  {'PASS' if passed else 'FAIL'}")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
