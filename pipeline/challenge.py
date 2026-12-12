"""Login challenges: random sentences that work once, for one browser session, for a short time.

The server remembers every sentence it issued. The browser only ever sees the text, so it
can't choose its own sentence, reuse an old one, or use one given to someone else.
"""
import secrets
import threading
import time
from dataclasses import dataclass

from pipeline import config
from pipeline.liveness import random_phrase


class ChallengeError(Exception):
    """The challenge can't be used. The message is shown to the user."""


@dataclass
class Challenge:
    token: str
    session: str
    phrases: tuple[str, ...]
    issued_at: float
    revealed: int = 1        # how many of the phrases the user has been shown
    used: bool = False


class ChallengeStore:
    def __init__(self, lifetime: float = config.CHALLENGE_SECONDS, two_stage: bool = config.TWO_STAGE_CHALLENGE,
                 clock=time.monotonic):
        self.lifetime, self.two_stage, self._clock = lifetime, two_stage, clock
        self._items: dict[str, Challenge] = {}
        self._lock = threading.Lock()

    def issue(self, session: str = "") -> Challenge:
        """A new challenge. The session's previous unused ones stop working."""
        first = random_phrase()
        phrases = [first]
        while self.two_stage and len(phrases) < 2:
            second = random_phrase()
            if second != first:
                phrases.append(second)
        now = self._clock()
        item = Challenge(secrets.token_urlsafe(16), session, tuple(phrases), now)
        with self._lock:
            self._items = {t: c for t, c in self._items.items()
                           if now - c.issued_at <= 10 * self.lifetime and not (c.session == session and not c.used)}
            self._items[item.token] = item
        return item

    def reveal_next(self, token: str, session: str = "") -> Challenge | None:
        """Show the second sentence. None if this challenge is no longer open."""
        with self._lock:
            c = self._items.get(token)
            if not c or c.session != session or c.used or self._clock() - c.issued_at > self.lifetime:
                return None
            c.revealed = len(c.phrases)
            return c

    def consume(self, token: str, session: str = "") -> Challenge:
        """Use the challenge up. Works exactly once, even for two requests at the same moment."""
        with self._lock:
            c = self._items.get(token)
            if not c or c.session != session:
                raise ChallengeError("That sentence is no longer valid.")
            if c.used:
                raise ChallengeError("That sentence was already used.")
            c.used = True
            if self._clock() - c.issued_at > self.lifetime:
                raise ChallengeError(f"That sentence expired. Each one works for {self.lifetime:g} seconds.")
            if c.revealed < len(c.phrases):
                raise ChallengeError("Keep recording until the second sentence appears, then read it too.")
            return c
