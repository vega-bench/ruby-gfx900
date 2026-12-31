"""Ephemeral per-turn cancellation. Browser tickets never reach inference."""
import secrets
import time
from dataclasses import dataclass

import ruby_ops


@dataclass
class Turn:
    expires: float
    pending: str = ""
    request: str = ""


class Turns:
    """Two one-use identifiers bridge the console and router without exposing an admin key."""

    def __init__(self, router):
        self.router = router
        self.turns = {}

    def reserve(self):
        with self.router.cond:
            now = time.monotonic()
            for key, turn in list(self.turns.items()):
                if not turn.pending and turn.expires < now:
                    del self.turns[key]
            if len(self.turns) >= 256:
                return None
            key = secrets.token_hex(32)
            self.turns[key] = Turn(now + 60)
            return key

    def claim(self, key):
        with self.router.cond:
            turn = self.turns.get(key)
            if not turn or turn.pending or turn.expires < time.monotonic():
                return None
            turn.pending = secrets.token_hex(32)
            return turn.pending

    def bind(self, nonce, req):
        # Called between router admission and acquisition of a slot.
        with self.router.cond:
            for turn in self.turns.values():
                if nonce == turn.pending and not turn.request:
                    turn.request = req.id
                    return
            # Stop won the race before the router could bind this turn.
            req.cancelled = True

    def finish(self, key, stop=False):
        with self.router.cond:
            turn = self.turns.pop(key, None)
            if not turn:
                return False
            if stop and turn.request:
                try:
                    ruby_ops.action(self.router, {"action": "cancel", "id": turn.request})
                except ValueError:
                    return False  # already completed
            return True
