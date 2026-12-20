"""Type a sentence where the cursor is, in whatever app is in front: the way a dictation app puts its text.

The sentence goes out as key events that carry the characters themselves, so the keyboard layout and an input method
that happens to be on do not change what arrives. One Return follows if asked. Nothing else is ever pressed.
macOS allows this only for an app that is switched on under Privacy & Security > Accessibility.
"""
import time

import ApplicationServices as AS
import Quartz
from AppKit import NSWorkspace

RETURN = 36
PIECE = 16  # characters per key event: macOS drops what is beyond about twenty


def keys(text: str = "", press_return: bool = False, pid: int | None = None, gap: float = 0.004) -> None:
    """The characters of text, then Return if asked: to one process when pid is given, else to whatever is in front."""
    post = (lambda e: Quartz.CGEventPostToPid(pid, e)) if pid else (lambda e: Quartz.CGEventPost(Quartz.kCGHIDEventTap, e))
    for i in range(0, len(text), PIECE):
        piece = text[i:i + PIECE]
        for down in (True, False):
            e = Quartz.CGEventCreateKeyboardEvent(None, 0, down)
            Quartz.CGEventSetFlags(e, 0)  # no modifier the user happens to be holding
            Quartz.CGEventKeyboardSetUnicodeString(e, len(piece), piece)
            post(e)
        time.sleep(gap)
    if press_return:
        time.sleep(0.03)  # let the app take the text in before the key that sends it
        for down in (True, False):
            e = Quartz.CGEventCreateKeyboardEvent(None, RETURN, down)
            Quartz.CGEventSetFlags(e, 0)
            post(e)


def push(text: str, press_return: bool = True) -> dict:
    """Type text into the app in front. Reports where it went; whether the app took it cannot be known from here."""
    if not AS.AXIsProcessTrusted():
        raise RuntimeError("Typing for you needs Accessibility switched on for the app this was started from.")
    front = NSWorkspace.sharedWorkspace().frontmostApplication()
    t0 = time.perf_counter()
    keys(text, press_return)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    return {"accepted": True, "typed_into": front.localizedName() if front else "?", "write_ms": ms, "sent_ms": ms if press_return else None}
