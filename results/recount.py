"""Recount the README's numbers from the saved runs: python3 results/recount.py (no model, video or key needed)."""
import json
import pathlib
import re


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower().replace("&", " and "))


def errors(said: list[str], meant: list[str]) -> int:
    """Word edits (wrong, missing or extra words) between what came out and what was meant."""
    row = list(range(len(meant) + 1))
    for i, a in enumerate(said, 1):
        prev, row[0] = row[0], i
        for j, b in enumerate(meant, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (a != b))
    return row[-1]


for path in sorted(pathlib.Path(__file__).with_name("runs").glob("*.json")):
    run = json.loads(path.read_text())
    pairs = [(words(r["text"]), words(r["ref"])) for r in run["rows"]]
    wrong, total = sum(errors(a, b) for a, b in pairs), sum(len(b) for _, b in pairs)
    times = sorted(r["total_s"] for r in run["rows"])
    print(f"{path.stem:24s} readers: {', '.join(run['readers']):36s} tuned on: {run['calib'] if any('tuned' in n for n in run['readers']) else 'nothing':12s}"
          f" words right {1 - wrong / total:.1%}   sentences word for word {sum(a == b for a, b in pairs)}/{len(pairs)}"
          f"   key release to sentence, median {(times[len(times) // 2 - 1] + times[len(times) // 2]) / 2:.2f} s")
