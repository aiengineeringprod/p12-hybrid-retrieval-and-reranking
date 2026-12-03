"""Stage 1 - load: validate the name, size, encoding and content. Never trust the filename."""

import re
from dataclasses import dataclass

from ..contracts import DomainError

ALLOWED_EXTENSIONS = frozenset({".txt", ".md"})
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9 ._-]")


@dataclass(frozen=True)
class LoadedDocument:
    filename: str
    text: str


def sanitize_filename(raw: str) -> str:
    """Keep only the final path segment with safe characters. Reject unknown extensions."""
    leaf = re.split(r"[\\/]", raw)[-1]
    name = _UNSAFE_NAME_CHARS.sub("_", leaf).strip(" .")
    if not name:
        raise DomainError(422, "FILENAME_INVALID", "Filename has no usable characters")
    extension = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if extension not in ALLOWED_EXTENSIONS:
        raise DomainError(422, "UNSUPPORTED_FILE_TYPE", "Allowed types: .txt, .md")
    return name[:255]


def load_document(filename: str, text: str, max_bytes: int) -> LoadedDocument:
    name = sanitize_filename(filename)
    size = len(text.encode("utf-8"))
    if size > max_bytes:
        raise DomainError(413, "DOCUMENT_TOO_LARGE", f"Limit is {max_bytes} bytes")
    if "\x00" in text:
        raise DomainError(422, "BINARY_CONTENT_REJECTED", "NUL characters indicate binary content")
    if not text.strip():
        raise DomainError(422, "EMPTY_DOCUMENT", "Document has no text")
    return LoadedDocument(filename=name, text=text)
