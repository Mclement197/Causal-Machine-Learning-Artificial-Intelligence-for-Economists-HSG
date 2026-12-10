"""Consistent fingerprints for the course CSV across Git checkout settings."""

import hashlib
from pathlib import Path


def csv_sha256(path: Path) -> str:
    """Hash CSV bytes after normalising CRLF line endings to LF."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line.replace(b"\r\n", b"\n"))
    return digest.hexdigest()
