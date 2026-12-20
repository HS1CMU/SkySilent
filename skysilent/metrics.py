"""How a sentence is written for comparing and for sending: lower case, no punctuation."""
import re


def norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", text.lower().replace("&", " and ")))
