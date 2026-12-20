"""The two keys of the bar.

Right Option held alone films a take; tapped alone it sends the sentence that is waiting. Right Command tapped
alone cancels. "Alone" means no other key went down in between, so shortcuts and accented letters typed with
these keys never start, send or cancel anything.
"""
from __future__ import annotations

TAP = 0.3  # seconds: let go sooner than this and the press was a tap
OURS = ("option", "command")


class Keys:
    """Feed it every key going down and our two keys going up; it answers what the bar should do.

    press()   -> "start"  right Option went down alone: start filming now (it may still turn out to be a tap)
                 "abort"  another key joined a take in progress: throw the take away
    release() -> "stop"   right Option was held: the take ends here
                 "send"   right Option was tapped: drop the frames of the tap, send the waiting sentence
                 "cancel" right Command was tapped
    """

    def __init__(self, tap: float = TAP):
        self.tap = tap
        self.down: dict[str, list] = {}  # key -> [when it went down, still alone]

    def press(self, key: str, now: float, clean: bool = True) -> str | None:
        """clean = no other modifier was already held when it went down."""
        filming = self.down.get("option", [0, False])[1]
        if key not in OURS or self.down or not clean:
            for d in self.down.values():
                d[1] = False
            if key in OURS:
                self.down[key] = [now, False]
            return "abort" if filming else None
        self.down[key] = [now, True]
        return "start" if key == "option" else None

    def forget(self, held) -> None:
        """Drop the keys we believe are down that the system says are up: their release never reached us (the screen
        locked, a password field took the keyboard). Without this one lost release would make every later press count
        as "not alone", and the bar would stop reacting for good."""
        for key in [k for k in self.down if k not in held]:
            del self.down[key]

    def release(self, key: str, now: float) -> str | None:
        d = self.down.pop(key, None)
        if d is None or not d[1]:
            return None
        tapped = now - d[0] < self.tap
        if key == "option":
            return "send" if tapped else "stop"
        return "cancel" if tapped else None
