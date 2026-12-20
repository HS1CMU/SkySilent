import argparse


def main():
    p = argparse.ArgumentParser(prog="skysilent", description="Silent input for Skydive: hold a key, mouth a sentence at the camera, let go.")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate", help="record the 40 calibration sentences where you sit now, about four minutes "
                                         "(the first time as calib, the second time as calib2)")
    c.add_argument("--camera", default="auto", help="part of the camera's name (default: the Mac's own)")
    c.add_argument("--if-needed", action="store_true", help="only when no calibration is recorded yet (what the launchers ask for)")
    r = sub.add_parser("record", help="record one session by name; `record more` is 80 further sentences to tune on, about eight minutes")
    r.add_argument("session", nargs="?", default="more", choices=["more", "calib", "calib2"])
    r.add_argument("--camera", default="auto", help="part of the camera's name (default: the Mac's own)")
    g = sub.add_parser("go", help="the floating bar: hold right Option, mouth a sentence, let go (only shown unless --send)")
    g.add_argument("--bar", action="store_true", help="accepted and not needed: the bar is the only interface")
    g.add_argument("--readers", nargs="+", default=None, help="which lip readers to combine: names, or one set (trio, two, three, four, five); see skysilent/versions.py")
    g.add_argument("--model", default="gpt-6.3-astra")
    g.add_argument("--effort", default="low")
    g.add_argument("--tier", default=None, help="fast = OpenAI's Fast mode, twice the price")
    g.add_argument("--fast", action="store_true", help="for speed: two readers (--readers two, without BRAVEn, whose search is the "
                   "slowest), the camera films 0.2 s after the key in place of 0.4, and GPT is asked on the fast tier. "
                   "--readers and --tier still say otherwise")
    g.add_argument("--calib", default="calib", choices=["calib", "calib2", "calib+more", "calib2+more", "auto"],
                   help="which recording the readers are tuned on; calib2 = the same sentences recorded again where you sit now; "
                        "+more = those and the 80 sentences of `more`; auto = the newest calibration that is all there, "
                        "with `more` if that is all there too")
    g.add_argument("--camera", default="auto")
    g.add_argument("--send", action="store_true", help="really send: into Skydive's field with Return; when Skydive is not on the "
                   "screen, the sentence is typed where the cursor is instead (dictation, no Return)")
    g.add_argument("--type", action="store_true", help="always type the sentence where the cursor is, in any app (dictation), even "
                   "while Skydive is on the screen")
    g.add_argument("--return", dest="enter", action="store_true", help="also press Return after a sentence typed where the cursor is "
                   "(Skydive always gets its Return)")
    g.add_argument("--confirm", action="store_true", help="the sentence waits on the bar; tap right Option to send it, tap right "
                   "Command to drop it (without this it is sent as soon as it is there)")
    g.add_argument("--direct", action="store_true", help="no GPT of ours when the sentence is for Skydive. The readers' guesses go "
                   "into Skydive as they are and Skydive works out the sentence itself; it has to be told how once "
                   "(`skysilent instructions`). Needs no OpenAI key; a sentence typed at the cursor is still combined by GPT "
                   "when there is a key")
    g.add_argument("--nod", action="store_true", help="experimental: hold the key and nod, lips shut, and Skydive gets \"yes, go "
                   "ahead\"; shake your head and it gets \"no, stop, do not do that\". Seen on this Mac in the frames the bar films "
                   "anyway: no lip reader and no GPT. Only while Skydive is on the screen. Try it first: skysilent nod")
    g.add_argument("--bar-scale", type=float, default=1.0, help="size of the bar; 2 is readable in a screen recording")
    g.add_argument("--stack", action="store_true", help="where the readers read different words, show the others small below "
                   "and above the line; without it the place turns from one word to the next, in one line")
    g.add_argument("--model-at", choices=("row", "alone", "line"), default="row", help="where the model is named. row: a "
                   "capsule after the readers' under the bar; alone: the only capsule once it combines, the readers' gone; "
                   "line: at the right end of the bar while it combines")
    nd = sub.add_parser("nod", help="nod or shake your head and see at once what was seen and by how much; nothing is sent "
                                    "(for `go --nod`)")
    nd.add_argument("--camera", default="auto", help="part of the camera's name")
    sub.add_parser("instructions", help="print what Skydive has to be told once for --direct (paste it into Skydive's settings > "
                                        "Custom instructions): uv run skysilent instructions | pbcopy")
    sd = sub.add_parser("skydive", help="check or drive Skydive's text field")
    sd.add_argument("action", choices=["inspect", "write", "send"])
    sd.add_argument("text", nargs="?", default="")
    a = p.parse_args()
    if a.cmd == "calibrate":
        from . import ready, takes, versions
        from .record import calibrate
        ready.models(())
        if a.if_needed:
            if any(takes.complete(s) for s in ("calib", "calib2")):
                return
            print("\nNo calibration yet, so it starts now: the lip readers have to be tuned to your face once.", flush=True)
        calibrate(a.camera)
    elif a.cmd == "record":
        from . import ready
        from .record import run
        ready.models(())
        run(a.session, a.camera)
    elif a.cmd == "go":
        from . import ready, versions
        if a.direct and a.confirm:
            raise SystemExit("--direct does not go with --confirm: there is no sentence here to wait on the bar.")
        if a.nod and a.confirm:
            raise SystemExit("--nod does not go with --confirm: a nod is sent at once, like a sentence.")
        if a.fast:
            a.readers, a.tier = a.readers or ["two"], a.tier or "fast"
        names = versions.names(a.readers) if a.readers else versions.DEFAULT
        # what is missing is said now, with the next step, not after minutes of loading and tuning
        ready.models(names)
        if a.calib == "auto":
            a.calib = versions.calib_here()
            print(f"Calibration: {a.calib}")
        if not a.direct:
            ready.key()
        elif a.send:
            ready.skydive_told()
        from . import bar
        from .record import FAST_ROLL, POST_ROLL
        post_roll = FAST_ROLL if a.fast else POST_ROLL
        bar.run(a.camera, a.send or a.type, names, a.model, a.effort, a.tier, a.calib, a.bar_scale, a.confirm,
                "cursor" if a.type else "auto", a.enter, a.stack, a.model_at, a.direct, post_roll, a.nod)
    elif a.cmd == "nod":
        from .nod import run
        run(a.camera)
    elif a.cmd == "instructions":
        from .combine import DIRECT
        print(DIRECT)
    elif a.cmd == "skydive":
        from .adapters import skydive
        skydive.main(a.action, a.text)


if __name__ == "__main__":
    main()
