"""Short-lived ZIP archives for preset and gallery exports."""

from __future__ import annotations

import json
import time
import uuid
import zipfile
from pathlib import Path

TTL = 24 * 60 * 60  # Keep export archives for one day.


def purge(folder: Path, ttl: int = TTL) -> None:
    """Remove archives that outlived the download window."""
    cutoff = time.time() - ttl
    for path in folder.glob("*.zip"):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            continue


def build(
    folder: Path,
    prefix: str,
    document_name: str,
    document: dict,
    files,
    ttl: int = TTL,
) -> tuple[Path, str]:
    """Write a ZIP with one JSON document and the referenced images."""
    purge(folder, ttl)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = f"{prefix}-{stamp}-{uuid.uuid4().hex[:6]}.zip"
    path = folder / name
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            document_name,
            json.dumps(document, ensure_ascii=False, indent=2),
        )
        for arcname, source in files:
            archive.write(source, arcname)
    return path, name
