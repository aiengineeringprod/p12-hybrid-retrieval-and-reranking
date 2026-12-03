"""Deterministic, offline text normalisation shared by the fixture embedder and fixture reranker.

The concept map is a small hand-written synonym table. It lets the fixture dense
retriever match "vacation" to "leave", which the full-text retriever cannot do without
the same table. It is a stand-in for a semantic model, not one, and the eval
harness reports synonym queries separately so the gap is visible.
"""

import re

CONCEPTS: dict[str, str] = {
    "vacation": "leave",
    "vacations": "leave",
    "holiday": "leave",
    "holidays": "leave",
    "pto": "leave",
    "telework": "remote",
    "wfh": "remote",
    "remote": "remote",
    "stipend": "allowance",
    "allowance": "allowance",
    "reimbursement": "expense",
    "reimburse": "expense",
    "reimbursed": "expense",
    "expenses": "expense",
    "laptop": "device",
    "computer": "device",
    "notebook": "device",
    "passphrase": "password",
    "passphrases": "password",
    "password": "password",
    "phishing": "phishing",
    "hotel": "lodging",
    "lodging": "lodging",
}

STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in is it me my of on or our so that the "
    "this to we what when where which who why will with you your do get much many".split()
)


def tokens(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with synonyms mapped to their concept, stopwords kept."""
    return [CONCEPTS.get(token, token) for token in re.findall(r"[a-z0-9]+", text.lower())]


def content_tokens(text: str) -> list[str]:
    return [token for token in tokens(text) if token not in STOPWORDS]
