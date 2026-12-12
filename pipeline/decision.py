"""Turn the four checks into one decision. No models in here, so every rule is easy to test.

Access needs all four required checks to PASS. A check that failed, crashed, is missing or
isn't trained is a refusal: the system never lets someone in because a detector was broken.
"""
from dataclasses import dataclass

REQUIRED = ("phrase", "speaker", "deepfake", "replay")
REASONS = {
    "phrase": "Incorrect phrase",
    "speaker": "Speaker mismatch",
    "deepfake": "Suspected AI-generated speech",
    "replay": "Suspected audio playback",
}
TITLES = {"phrase": "Phrase match", "speaker": "Speaker match", "deepfake": "Deepfake detection", "replay": "Replay detection"}
STATUSES = ("pass", "fail", "unavailable", "error")


@dataclass(frozen=True)
class Check:
    key: str
    status: str
    score: float | None = None
    threshold: float | None = None
    seconds: float = 0.0
    detail: str = ""

    def __post_init__(self):
        if self.key not in REQUIRED or self.status not in STATUSES:
            raise ValueError(f"bad check {self.key!r} / {self.status!r}")


@dataclass(frozen=True)
class Decision:
    outcome: str                 # "ACCEPT", "REJECT" or "INCOMPLETE" (experimental mode only)
    title: str
    reasons: tuple[str, ...]

    @property
    def granted(self) -> bool:
        return self.outcome == "ACCEPT"


def passes(score: float, threshold: float) -> bool:
    """Scores at the threshold pass. NaN never does."""
    return score >= threshold


def decide(checks: list[Check], experimental: bool = False) -> Decision:
    by_key = {c.key: c for c in checks}
    if len(by_key) != len(checks):
        raise ValueError("The same check was given twice.")
    reasons, broken = [], []
    for key in REQUIRED:
        check = by_key.get(key)
        if check is None or check.status in ("unavailable", "error"):
            broken.append(f"{TITLES[key]} unavailable")
        elif check.status == "fail":
            reasons.append(REASONS[key])
    if experimental:
        # Never claim access was granted here: files can be uploaded and checks can be missing.
        if reasons:
            return Decision("REJECT", "Experiment: would be denied", tuple(reasons + broken))
        if broken:
            return Decision("INCOMPLETE", "Experiment: incomplete", tuple(broken))
        return Decision("ACCEPT", "Experiment: would pass", ())
    if reasons or broken:
        return Decision("REJECT", "Access denied", tuple(reasons + broken))
    return Decision("ACCEPT", "Access granted", ())
