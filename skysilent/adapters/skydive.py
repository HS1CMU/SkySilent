"""Put a command into Skydive's text field through Accessibility.

push() is the live path: the sentence is typed into the field with key events sent to Skydive's process, read back,
and one Return follows. write() and send() are the first, simpler probes (the value set directly). Nothing here
presses Esc (twice stops a task, once can clear a draft) or Control+Space (opens and minimizes Skydive), and a
draft of the user's is never overwritten.

Skydive listening for a voice shows a small pill ("Listening") with no text field. Its own button there, "Expand
voice input", opens the field ("Talk or type"); this presses that button through Accessibility, which moves no
mouse and leaves the app in front where it is. The button beside it, "Stop Skydive", is never pressed.
"""
import time

import ApplicationServices as AS
import Quartz
from AppKit import NSRunningApplication

BUNDLE = "com.openai.sky.dive"
RETURN = 36
FIELDS = {"AXTextArea", "AXTextField", "AXComboBox", "AXSearchField"}
EXPAND = "Expand voice input"  # the name of the button, read from Skydive on 2026-12-18
_unsent = None  # text this program wrote that Return did not send: it may be replaced, a draft of the user's may not


def _get(el, name):
    err, v = AS.AXUIElementCopyAttributeValue(el, name, None)
    return v if err == 0 else None


def _app():
    if not AS.AXIsProcessTrusted():
        raise SystemExit("Accessibility is off for this terminal. Turn it on in System Settings > Privacy & Security > "
                         "Accessibility, then restart the terminal.")
    apps = NSRunningApplication.runningApplicationsWithBundleIdentifier_(BUNDLE)
    if not apps:
        raise SystemExit("Skydive is not open. Open it first.")
    pid = apps[0].processIdentifier()
    root = AS.AXUIElementCreateApplication(pid)
    AS.AXUIElementSetMessagingTimeout(root, 1.0)
    return pid, root


def _walk(root):
    stack = [(w, 0) for w in reversed(_get(root, "AXWindows") or [])]
    seen = 0
    while stack and seen < 3000:
        el, depth = stack.pop()
        seen += 1
        yield el, depth
        stack.extend((c, depth + 1) for c in reversed(_get(el, "AXChildren") or []))


def _controls(root) -> list[str]:
    """Labels of Skydive's own buttons: how we notice Pause, Continue or Stop appearing."""
    out = []
    for el, _ in _walk(root):
        if _get(el, "AXRole") == "AXButton":
            name = _get(el, "AXTitle") or _get(el, "AXDescription") or _get(el, "AXHelp")
            out.append(f"{name or '?'}{'' if _get(el, 'AXEnabled') else ' (off)'}")
    return out


def _fields(root) -> list:
    return [el for el, _ in _walk(root) if _get(el, "AXRole") in FIELDS]


def _expand(root, wait: float = 1.5) -> list:
    """Skydive shows only its Listening pill: press its "Expand voice input" and wait for the field to appear."""
    button = next((el for el, _ in _walk(root) if _get(el, "AXRole") == "AXButton"
                   and EXPAND in (_get(el, "AXTitle"), _get(el, "AXDescription"))), None)
    if button is None or AS.AXUIElementPerformAction(button, "AXPress") != 0:
        return []
    until = time.perf_counter() + wait
    while time.perf_counter() < until:
        fields = _fields(root)
        if fields:
            return fields
        time.sleep(0.02)
    return []


def _click(field) -> bool:
    """A real click in the field, the pointer put back where it was: what is done when the focus given through
    Accessibility was not enough. Seen on 2026-12-18: text set from outside sat in the field and Return did nothing
    until the user clicked the field with the mouse."""
    frame = _get(field, "AXFrame")
    ok, rect = AS.AXValueGetValue(frame, AS.kAXValueCGRectType, None) if frame is not None else (False, None)
    if not ok or rect.size.width < 4 or rect.size.height < 4:
        return False
    spot = (rect.origin.x + min(40.0, rect.size.width / 2), rect.origin.y + rect.size.height / 2)
    was = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
    for kind in (Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp):
        e = Quartz.CGEventCreateMouseEvent(None, kind, spot, Quartz.kCGMouseButtonLeft)
        Quartz.CGEventSetFlags(e, 0)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, e)
        time.sleep(0.02)
    Quartz.CGWarpMouseCursorPosition(was)
    Quartz.CGAssociateMouseAndMouseCursorPosition(True)  # no pause in the pointer after it was moved
    until = time.perf_counter() + 0.4
    while time.perf_counter() < until and not _get(field, "AXFocused"):
        time.sleep(0.01)
    return bool(_get(field, "AXFocused"))


def showing() -> bool:
    """Is Skydive on the screen with something to write into: its field, or the Listening pill that opens one?
    False when it is closed, hidden, or cannot be asked. Nothing is pressed."""
    if not AS.AXIsProcessTrusted():
        return False
    apps = NSRunningApplication.runningApplicationsWithBundleIdentifier_(BUNDLE)
    if not apps:
        return False
    root = AS.AXUIElementCreateApplication(apps[0].processIdentifier())
    AS.AXUIElementSetMessagingTimeout(root, 0.5)
    for el, _ in _walk(root):
        role = _get(el, "AXRole")
        if role in FIELDS or (role == "AXButton" and EXPAND in (_get(el, "AXTitle"), _get(el, "AXDescription"))):
            return True
    return False


def _field(root):
    fields = _fields(root) or _expand(root)
    if not fields:
        raise SystemExit("Skydive shows no text field. Open it so that it says Listening or Talk or type.")
    return next((f for f in fields if _get(f, "AXFocused")), fields[0])


def write(text: str) -> dict:
    """Fill the field and report what changed. Nothing is sent."""
    _, root = _app()
    field = _field(root)
    old = _get(field, "AXValue") or ""
    if old.strip() and old != _get(field, "AXPlaceholderValue"):
        raise SystemExit("Skydive's field already holds a draft. Send or clear it yourself first.")
    before, t = _controls(root), time.perf_counter()
    err = AS.AXUIElementSetAttributeValue(field, "AXValue", text)
    ms = (time.perf_counter() - t) * 1000
    time.sleep(1.0)
    return {"error": err, "ms": round(ms, 1), "accepted": _get(field, "AXValue") == text,
            "before": before, "after": _controls(root)}


def send(text: str) -> dict:
    """write(), then one Return straight to Skydive's process, whatever app is in front."""
    r = write(text)
    if not r["accepted"]:
        return r
    pid, root = _app()
    AS.AXUIElementSetAttributeValue(_field(root), "AXFocused", True)
    for down in (True, False):
        e = Quartz.CGEventCreateKeyboardEvent(None, RETURN, down)
        Quartz.CGEventSetFlags(e, 0)  # no modifier the user happens to be holding
        Quartz.CGEventPostToPid(pid, e)
    time.sleep(1.0)
    r["field_cleared"] = not (_get(_field(root), "AXValue") or "").strip()
    r["after_return"] = _controls(root)
    return r


def _same(a: str, b: str) -> bool:
    """The same words, whatever the field did to capitals and punctuation while they were typed."""
    letters = lambda t: "".join(ch for ch in t.casefold() if ch.isalnum())
    return bool(letters(a)) and letters(a) == letters(b)


def _put(pid: int, field, text: str) -> str | None:
    """Type text into the field with key events and see that it arrived; that also proves Return will arrive.

    Seen on 2026-12-18: keys sent to Skydive are dropped while its field is not focused, and the focus takes a moment
    after Accessibility is told to give it (a Return sent at once went nowhere). So: focus, type, read back; if the
    words are not there, click the field for real and type again; last, set the value the way this did before."""
    from .cursor import keys
    for how in ("focused", "clicked"):
        if how == "focused":
            if not _get(field, "AXFocused"):
                AS.AXUIElementSetAttributeValue(field, "AXFocused", True)
                until = time.perf_counter() + 0.4
                while time.perf_counter() < until and not _get(field, "AXFocused"):
                    time.sleep(0.01)
        elif not _click(field):
            continue
        for _ in range(3):  # the focus may land a moment after the field says it has it
            keys(text, pid=pid)
            until = time.perf_counter() + 0.25 + 0.002 * len(text)  # a long line (--direct: some 600 characters) takes longer to arrive
            while time.perf_counter() < until:
                if _same(_get(field, "AXValue") or "", text):
                    return how
                time.sleep(0.01)
            if (_get(field, "AXValue") or "").strip() not in ("", (_get(field, "AXPlaceholderValue") or "").strip()):
                AS.AXUIElementSetAttributeValue(field, "AXValue", "")  # a part arrived: start clean
                time.sleep(0.05)
    AS.AXUIElementSetAttributeValue(field, "AXValue", text)
    return "set" if _get(field, "AXValue") == text else None


def push(text: str, press_return: bool = True, wait: float = 2.0) -> dict:
    """The live path: put the sentence into Skydive's field and press Return. Reports how the text got in, the
    milliseconds until it was there and until the field emptied after Return (which is how a sent command shows)."""
    global _unsent
    from .cursor import keys
    t0 = time.perf_counter()
    pid, root = _app()
    field = _field(root)
    old = _get(field, "AXValue") or ""
    if old.strip() and old not in (_get(field, "AXPlaceholderValue"), _unsent):
        raise RuntimeError("Skydive's field already holds a draft. Send or clear it yourself first.")
    if old.strip() and old == _unsent:
        AS.AXUIElementSetAttributeValue(field, "AXValue", "")
    how = _put(pid, field, text)
    r = {"accepted": how is not None, "how": how, "write_ms": round((time.perf_counter() - t0) * 1000, 1), "sent_ms": None}
    if not (press_return and r["accepted"]):
        _unsent = text if r["accepted"] else None
        return r
    for attempt in ("return", "click, return"):
        if attempt != "return" and not _click(field):  # Return did nothing: click the field as a hand would, once
            break
        keys(press_return=True, pid=pid)
        until = time.perf_counter() + (0.8 if attempt == "return" else wait)
        while time.perf_counter() < until:
            if not (_get(field, "AXValue") or "").strip():  # the field emptied: that is how a sent command shows
                r["sent_ms"], r["sent_by"] = round((time.perf_counter() - t0) * 1000, 1), attempt
                break
            time.sleep(0.005)
        if r["sent_ms"] or not _same(_get(field, "AXValue") or "", text):  # sent, or the field holds something else now
            break
    _unsent = None if r["sent_ms"] else text
    return r


def clear() -> bool:
    """Empty the field without sending. Only for text this program put there itself."""
    _, root = _app()
    field = _field(root)
    AS.AXUIElementSetAttributeValue(field, "AXValue", "")
    return not (_get(field, "AXValue") or "").strip()


def main(action: str, text: str = ""):
    if action == "inspect":
        _, root = _app()
        for el, depth in _walk(root):
            role = _get(el, "AXRole")
            settable = AS.AXUIElementIsAttributeSettable(el, "AXValue", None)[1] if role in FIELDS else None
            name = _get(el, "AXTitle") or _get(el, "AXDescription") or ""
            print("  " * depth + f"{role} {name!r}" + (f"  value settable: {settable}" if role in FIELDS else ""))
        return
    if not text.strip():
        raise SystemExit("Give the command text.")
    for k, v in (write if action == "write" else send)(text).items():
        print(f"{k}: {v}")
