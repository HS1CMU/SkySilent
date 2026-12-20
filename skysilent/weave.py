"""Several readers' guesses woven into one line, and that line closing into the sentence made of them.

Nothing here draws. join() lines the guesses up word by word into columns; stacks() says which words stand in
each column and how many readers said each; plan() puts the columns and the sentence's words in one order.
frame() says what stands where at a given moment. A word the readers agree on stands still, brighter the more of
them said it. Where they read different words there are two ways to show it: the place turns from one word to the
next, each staying longer the more readers said it (one line, always); or, with stack, the word most of them said
stands on the line and the others stand small below and above it. When the sentence arrives every place settles
on its word, left to right, and the line draws together. The width of a word is asked of a function (word, type
size), so none of this needs a screen.
"""
from __future__ import annotations

from difflib import SequenceMatcher

GAP = 0.7                  # the cost of a word with no partner; two unlike words paired cost at most 1, so they are paired
MAIN, ALT = 14.0, 11.0     # type sizes: the line, and (stacked) a word that stands below or above it
LINE, STEP = 18.0, 13.0    # the height of one line; how far below or above it the other words stand
SPACE = 4.0                # between words
SHOWN = 4                  # at most this many different words take turns in one place
IN, CLOSE, TINT = 0.28, 0.32, 0.9  # seconds: a reader's words joining; the line taking the sentence's height; a word of GPT's own losing its colour
DWELL, TURN, ROLL = 0.45, 0.26, 9.0  # seconds a word stays for each reader that said it; seconds a change takes; points a word travels in it
WAVE = 0.025               # seconds between one place settling on its word and the next, left to right


def _alike(a: str, b: str) -> float:
    return 1.0 if a == b else 0.6 * SequenceMatcher(None, a, b).ratio()


def _line_up(columns: list, words: list) -> list:
    """The cheapest way to pair words with columns, both kept in order: [(column index or None, word index or None)]."""
    n, m = len(columns), len(words)
    fit = [[1 - max(_alike(w, x) for x in set(c["words"].values())) for w in words] for c in columns]
    cost = [[(i + j) * GAP for j in range(m + 1)] for i in range(n + 1)]
    back = [["skip" if j == 0 else "new" for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i][j], _, back[i][j] = min((cost[i - 1][j - 1] + fit[i - 1][j - 1], 0, "pair"), (cost[i - 1][j] + GAP, 1, "skip"),
                                            (cost[i][j - 1] + GAP, 2, "new"))  # of equals, a pair first
    pairs, i, j = [], n, m
    while i or j:
        how = back[i][j]
        if how == "pair":
            i, j = i - 1, j - 1
            pairs.append((i, j))
        elif how == "skip":
            i -= 1
            pairs.append((i, None))
        else:
            j -= 1
            pairs.append((None, j))
    return pairs[::-1]


def join(guesses: list) -> list:
    """[(who, words)] in the order the readers answered -> columns, each {"id", "words": {who: word}}.

    A later reader can only add its word to a column or put a new column between two: what the earlier readers made
    stays as it was. So a column keeps its id (who made it, and with which of its words) for the whole take, and
    whoever draws can follow a word from one moment to the next."""
    columns = []
    for who, words in guesses:
        out = []
        for i, j in _line_up(columns, words):
            if i is None:
                out.append({"id": (who, j), "words": {who: words[j]}})
            else:
                out.append(columns[i] if j is None else {"id": columns[i]["id"], "words": {**columns[i]["words"], who: words[j]}})
        columns = out
    return columns


def stacks(columns: list) -> list:
    """For each column its different words, the one most readers said first (and of equals, the one said first):
    [{"id", "words": [{"key", "word", "said"}]}]."""
    out = []
    for c in columns:
        said = {}
        for w in c["words"].values():
            said[w] = said.get(w, 0) + 1
        out.append({"id": c["id"], "words": [{"key": (c["id"], w), "word": w, "said": said[w]} for w in sorted(said, key=lambda w: -said[w])[:SHOWN]]})
    return out


def plan(guesses: list, final: list | None = None) -> dict:
    """The places of the line in order: {"slots": [...], "steps": how many readers have answered}.

    guesses = [(who, words)] in the order the readers answered; final = the sentence's words once it is there.
    A slot: id; born = which answer made it (None: only the sentence has it); cands = for that answer and each one
    after it, the words in this place as [(word, how many readers said it)], most said first; final = the sentence's
    word here (None: the sentence has nothing here); own = no reader had that word in this place, it is GPT's."""
    made = {}
    for k in range(len(guesses)):
        for c in stacks(join(guesses[:k + 1])):
            made.setdefault(c["id"], {"id": c["id"], "born": k, "cands": []})["cands"].append([(w["word"], w["said"]) for w in c["words"]])
    columns = join(guesses)
    if final is None:
        slots = [{**made[c["id"]], "final": None, "own": False} for c in columns]
    else:
        slots = []
        for i, j in _line_up(columns, final):
            if i is None:
                slots.append({"id": ("own", j), "born": None, "cands": [], "final": final[j], "own": True})
            else:
                word = final[j] if j is not None else None
                slots.append({**made[columns[i]["id"]], "final": word, "own": word is not None and word not in columns[i]["words"].values()})
    return {"slots": slots, "steps": len(guesses), "ends": final is not None}


def _ease(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return 1 - (1 - u) ** 3


def _out(q: float) -> float:
    """How much of a word that is leaving is still there, the change having gone q of its way: gone before the next is strong."""
    return 1 - min(1.0, q / 0.6)


def _in(q: float) -> float:
    return max(0.0, (q - 0.4) / 0.6)


def _room(before: float, after: float, q: float) -> float:
    """How wide a place is while its word changes: it widens before a longer word comes in and narrows only after a
    longer word has left, so a word never runs into its neighbour."""
    return before + (after - before) * (min(1.0, q / 0.5) if after > before else max(0.0, (q - 0.5) / 0.5))


def _strength(said: int, total: int) -> float:
    return 0.18 + 0.82 * min(1.0, said / max(1, total))


def _showing(slot: dict, k: int, t: float, at: list, idx: int, still: bool = False) -> tuple:
    """What stands in a place at time t, the k-th answer being the newest: (word leaving or None, word there, how far
    the change has gone 0..1). One word: it stands. Several: they take turns, the most said first, each for DWELL
    seconds times the readers that said it, beginning a moment after the answer came (not all places at once)."""
    cands = slot["cands"][k - slot["born"]]
    words = [w for w, _ in cands]
    if still or len(words) == 1:
        return None, words[0], 1.0
    before = None
    if k > slot["born"]:  # what stood here when this answer came
        old, new, q = _showing(slot, k - 1, at[k], at, idx)
        before = new if old is None or q >= 0.5 else old
    stood = before if before in words else words[0]
    tau = t - at[k] - (0.12 + (idx * 0.29) % 0.6)
    if tau < 0:
        return None, stood, 1.0
    first = (words.index(stood) + 1) % len(words)  # the turns begin with the word after the one that stood there
    words, stays = words[first:] + words[:first], [DWELL * said for _, said in cands[first:] + cands[:first]]
    laps, pos = divmod(tau, sum(stays))
    i = 0
    while pos >= stays[i]:
        pos -= stays[i]
        i += 1
    return (words[i - 1] if i or laps else stood), words[i], _ease(pos / TURN)


def _woven(pl: dict, at: list, total: int, t: float, width, room: float, still: bool = False, stack: bool = False) -> dict:
    """The line while the readers answer, at time t. "cells": {slot index: {"x", "row", "box" (how wide the place is),
    "was", "word", "q", "a_was", "a", "others": [(word, strength, how far it has come out 0..1, +1 below or -1 above)]}};
    "rows"; "band" (the height of a row) and "base" (where in it the middle of the line is); "wide" (as wide as the
    line can get with the words there are now, so the bar need not follow every turn); "end" (where the line ends)."""
    k = max((n for n in range(min(pl["steps"], len(at))) if at[n] <= t), default=None)
    out = {"rows": 1, "wide": 0.0, "cells": {}, "end": (0.0, 0), "band": LINE, "base": LINE / 2}
    if k is None:
        return out
    live = [(idx, slot, slot["cands"][k - slot["born"]]) for idx, slot in enumerate(pl["slots"]) if slot["born"] is not None and slot["born"] <= k]
    if stack:
        below, above = any(len(c) > 1 for *_, c in live), any(len(c) > 2 for *_, c in live)
        out["band"], out["base"] = LINE + STEP * (below + above), STEP * above + LINE / 2
    u = 1.0 if still else _ease((t - at[k]) / IN)   # how far the newest answer has come in
    x = most = 0.0
    row = 0
    for idx, slot, cands in live:
        earlier = slot["cands"][k - 1 - slot["born"]] if k > slot["born"] else None

        def strength(w):
            now, before = _strength(dict(cands).get(w, 0), total), _strength(dict(earlier)[w], total) if earlier and w in dict(earlier) else None
            return (now if before is None else before + (now - before) * u) * (u if earlier is None else 1.0)

        others = []
        if stack:  # the word most said on the line, the next two below and above it; a new answer can change which is which
            was, word, q = None, cands[0][0], 1.0
            if earlier and earlier[0][0] != word and u < 1:
                was, q = earlier[0][0], (1.0 if still else _ease((t - at[k]) / TURN))
            others = [(w, 0.5 * (u if earlier is None else 1.0), 1.0 if earlier and w in dict(earlier) and w != earlier[0][0] else u, side)
                      for (w, _), side in zip(cands[1:3], (1, -1))]
            span = lambda cs: max([width(cs[0][0], MAIN)] + [width(w, ALT) for w, _ in cs[1:3]])
            widest = span(cands)
            box = widest if earlier is None else span(earlier) + (widest - span(earlier)) * u
        else:
            was, word, q = _showing(slot, k, t, at, idx, still)
            widest = max(width(w, MAIN) for w, _ in cands)
            box = width(word, MAIN) if was is None else _room(width(was, MAIN), width(word, MAIN), q)
        if most > 0 and most + widest > room:
            out["wide"], x, most, row = max(out["wide"], most - SPACE), 0.0, 0.0, row + 1
        out["cells"][idx] = {"x": x, "row": row, "box": box, "was": was, "word": word, "q": q, "a_was": strength(was) if was else 0.0, "a": strength(word),
                             "others": others}
        x += (u if earlier is None and k > 0 else 1.0) * (box + SPACE)  # a place the newest answer made opens up
        most += widest + SPACE
    out["rows"], out["wide"], out["end"] = row + 1, max(out["wide"], most - SPACE), (x, row)
    return out


def _settled(pl: dict, width, room: float) -> dict:
    """The sentence standing alone: {slot index: {"x", "row"}} for the slots it has a word in, "rows", "wide", "end"."""
    out = {"rows": 1, "wide": 0.0, "cells": {}, "end": (0.0, 0)}
    x, row = 0.0, 0
    for idx, slot in enumerate(pl["slots"]):
        if slot["final"] is None:
            continue
        w = width(slot["final"], MAIN)
        if x > 0 and x + w > room:
            out["wide"], x, row = max(out["wide"], x - SPACE), 0.0, row + 1
        out["cells"][idx] = {"x": x, "row": row}
        x += w + SPACE
    out["rows"], out["wide"], out["end"] = row + 1, max(out["wide"], x - SPACE), (x, row)
    return out


def extent(pl: dict, total: int, width, room: float, room_end: float, stack: bool = False) -> dict:
    """How much room the line needs: "wide" and "high" while the readers answer, "end_wide" and "end_high" for the
    sentence (None before it is there)."""
    lat = _woven(pl, [0.0] * pl["steps"], total, float("inf"), width, room, True, stack)
    fin = _settled(pl, width, room_end) if pl["ends"] else None
    return {"wide": lat["wide"], "high": lat["rows"] * lat["band"], "end_wide": fin["wide"] if fin else None, "end_high": fin["rows"] * LINE if fin else None}


def _run(word, x, y, w, alpha, size=MAIN, own=0.0, calm=0.0) -> dict:
    return {"word": word, "x": x, "y": y, "w": w, "alpha": alpha, "size": size, "own": own, "calm": calm}


def frame(pl: dict, at: list, end_at: float | None, now: float, total: int, width, room: float, room_end: float, stack: bool = False) -> list:
    """Every word at the moment `now`: [{"word", "x", "y", "w", "alpha", "size", "own", "calm"}], x from the left of
    the room, y from the middle of the block (a word on its way in or out is a little below or above its line).

    Before the sentence: the line as _woven() has it. From end_at on, every place settles on the sentence's word, one
    after the other from the left: the word that stood there turns into it, or stays and brightens when it is the
    same; a place the sentence left out empties; a word no reader had comes in marked as GPT's own (own = 1) and
    loses the mark over TINT seconds; stacked, a word from below or above that the sentence chose moves onto the line
    and the others sink away. Each place is as wide as what stands in it just then, so the line draws together as its
    places settle. calm = how far the line has come to where the sentence stands, 0..1. now = infinity gives what
    it all ends as, with nothing turning."""
    still = now == float("inf")
    closing = pl["ends"] and (still or end_at is None or now >= end_at)
    lat = _woven(pl, at, total, (end_at if end_at is not None else now) if closing else now, width, room, still or (closing and end_at is None), stack)
    high = lat["rows"] * lat["band"]
    line = lambda row: row * lat["band"] + lat["base"] - high / 2
    centre = (lambda x, box, w: x + (box - w) / 2) if stack else (lambda x, box, w: x)
    runs = []
    if not closing:
        for c in lat["cells"].values():
            y = line(c["row"])
            for word, a, come, side in c["others"]:
                runs.append(_run(word, centre(c["x"], c["box"], width(word, ALT)), y + side * STEP * come, width(word, ALT), a * come, ALT))
            if c["was"]:
                w = width(c["was"], MAIN)
                runs.append(_run(c["was"], centre(c["x"], c["box"], w), y - ROLL * c["q"], w, c["a_was"] * _out(c["q"])))
            w = width(c["word"], MAIN)
            runs.append(_run(c["word"], centre(c["x"], c["box"], w), y + (ROLL * (1 - c["q"]) if c["was"] else 0.0), w, c["a"] * (_in(c["q"]) if c["was"] else 1.0)))
        return runs
    fin = _settled(pl, width, room_end)
    t = float("inf") if still or end_at is None else now - end_at
    p = _ease(t / CLOSE)
    x, row = 0.0, 0
    for idx, slot in enumerate(pl["slots"]):
        c, f, word = lat["cells"].get(idx), fin["cells"].get(idx), slot["final"]
        if f and f["row"] > row:
            x, row = 0.0, f["row"]
        stood = (c["word"], c["a"]) if c and (not c["was"] or c["q"] >= 0.5) else (c["was"], c["a_was"]) if c else None
        q = _ease((t - idx * WAVE) / TURN)
        up = line(c["row"] if c else lat["end"][1])
        y = up + ((row - (fin["rows"] - 1) / 2) * LINE - up) * p
        before = ((c["box"] if stack else width(stood[0], MAIN)) + SPACE) if stood else 0.0
        after = (width(word, MAIN) + SPACE) if word is not None else 0.0
        wide = _room(before, after, q)  # the place is as wide as what stands in it just then
        box = max(0.0, wide - SPACE)
        chosen = next((o for o in c["others"] if o[0] == word), None) if c else None
        for o, a, come, side in (c["others"] if c else []):  # stacked: the words below and above
            if chosen and o == word:  # the sentence chose this one: it moves onto the line and grows
                size = ALT + (MAIN - ALT) * q
                runs.append(_run(o, centre(x, box, width(o, size)), y + side * STEP * (1 - q), width(o, size), a + (1 - a) * q, size, calm=p))
            else:  # the others sink towards the line and are gone
                runs.append(_run(o, centre(x, box, width(o, ALT)), y + side * STEP * (1 - 0.5 * q), width(o, ALT), a * _out(q), ALT, calm=p))
        if stood and stood[0] != word:  # what stood here leaves, upwards
            w = width(stood[0], MAIN)
            runs.append(_run(stood[0], centre(x, box, w), y - ROLL * q, w, stood[1] * _out(q), calm=p))
        if word is not None and not chosen:
            same, w = stood is not None and stood[0] == word, width(word, MAIN)
            mark = (1 - min(1.0, max(0.0, (t - idx * WAVE - TURN) / TINT))) if slot["own"] else 0.0
            runs.append(_run(word, centre(x, box, w), y + (0.0 if same else ROLL * (1 - q)), w, stood[1] + (1 - stood[1]) * q if same else _in(q), own=mark, calm=p))
        x += wide
    return runs
