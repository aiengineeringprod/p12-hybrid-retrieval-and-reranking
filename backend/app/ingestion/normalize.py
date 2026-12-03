"""Stage 2 - normalize: Unicode NFC, line endings and control characters. Content hash derives from this."""

import hashlib
import re
import unicodedata

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    lines = [line.rstrip() for line in text.split("\n")]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return text.strip()


def content_hash(normalized_text: str) -> str:
    """Hash of normalized text. Uniqueness is enforced per tenant by the database constraint."""
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()
