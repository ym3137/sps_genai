"""Rule-based reward for the Assignment 5 answer format.

A well-formed answer opens with "That is a great question" and closes with
"let me know if you have any other questions", with an actual answer in
between. As in DeepSeek-R1-Zero, a fixed rule checks the text; there is no
learned judge.

Hitting the full phrase by chance is very rare for the Module 9 model (it
starts an answer with "That" about 0.3% of the time), so the reward is shaped:
partial credit for how many leading characters of the answer already match
the opening, and for how much of the closing already appears at the end. An
answer starting "The" earns a little, "That" more, "That is a" more again,
which gives the policy a gradient to climb long before it ever produces the
full phrase. Two penalties guard the obvious loopholes: an answer that is only the
two phrases, and an answer that repeats a phrase to collect credit.
"""

import re

OPENING = "That is a great question"
CLOSING = "let me know if you have any other questions"

OPENING_WORDS = OPENING.lower().split()
CLOSING_WORDS = CLOSING.lower().split()
MIN_BODY_WORDS = 5

_CONTRACTIONS = {"that's": "that is", "it's": "it is"}


def _words(text: str) -> list[str]:
    text = text.lower().replace("’", "'")
    for short, full in _CONTRACTIONS.items():
        text = re.sub(rf"\b{short}\b", full, text)
    return re.findall(r"[a-z0-9']+", text)


def _lcs(a: list[str], b: list[str]) -> int:
    """Length of the longest common subsequence of two word lists."""
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def _closing_credit(words: list[str]) -> float:
    """Partial credit in [0, 1] for how close the ending is to the closing.

    Half comes from the closing words that already appear, in order, among the
    last few words ("if you have any questions" earns 5 of 9), half from how
    many trailing characters already match exactly.
    """
    closing = " ".join(CLOSING_WORDS)
    tail = words[-(len(CLOSING_WORDS) + 4) :]
    in_order = _lcs(tail, CLOSING_WORDS) / len(CLOSING_WORDS)
    exact = _prefix_match(" ".join(words)[::-1], closing[::-1]) / len(closing)
    return 0.5 * in_order + 0.5 * exact


def _prefix_match(a, b) -> int:
    """Length of the common prefix of two sequences."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def score_format(text: str, finished: bool = True) -> dict:
    """Score one generated answer.

    `finished` says whether generation stopped on its own (end-of-text token)
    rather than hitting the length cap. A truncated answer cannot have a
    proper ending, so it earns no closing credit.
    """
    words = _words(text)
    flat = " ".join(words)
    opening, closing = " ".join(OPENING_WORDS), " ".join(CLOSING_WORDS)

    open_ok = words[: len(OPENING_WORDS)] == OPENING_WORDS
    close_ok = finished and words[-len(CLOSING_WORDS) :] == CLOSING_WORDS
    body = len(words) - open_ok * len(OPENING_WORDS) - close_ok * len(CLOSING_WORDS)

    open_chars = _prefix_match(flat, opening)
    reward = open_chars / len(opening) + (_closing_credit(words) if finished else 0.0)
    if open_ok and close_ok:
        reward += 1.0
    if (open_ok or close_ok) and body < MIN_BODY_WORDS:
        reward -= 1.5

    repeats = max(flat.count(opening), flat.count(closing))
    if repeats > 1:
        reward -= 0.5 * (repeats - 1)

    return {
        "reward": reward,
        "open_ok": open_ok,
        "close_ok": close_ok,
        "format_ok": open_ok and close_ok and body >= MIN_BODY_WORDS and repeats <= 1,
        "body_words": body,
    }


def score_opening(text: str) -> float:
    """Reward for the first few tokens alone, used for short exploration rollouts."""
    words = _words(text)
    opening = " ".join(OPENING_WORDS)
    chars = _prefix_match(" ".join(words), opening)
    return chars / len(opening) + (words[: len(OPENING_WORDS)] == OPENING_WORDS)


def score_closing(text: str, finished: bool) -> float:
    """Reward for how the answer ends alone, used for short exploration rollouts."""
    if not finished:
        return 0.0
    words = _words(text)
    return _closing_credit(words) + (words[-len(CLOSING_WORDS) :] == CLOSING_WORDS)


def format_ok(text: str) -> bool:
    return score_format(text)["format_ok"]
