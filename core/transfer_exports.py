"""Disk-backed builders for resumable large exports."""

from __future__ import annotations

import time
import zipfile
from dataclasses import replace

from .backup_format import BackupLimits
from .preset_stream import write_gallery_document, write_preset_document

# The older synchronous endpoints keep their historical limits. The transfer
# sessions opt into these larger bounds while preserving every validator.
TRANSFER_BACKUP_LIMITS = replace(
    BackupLimits(),
    archive_bytes=1024 * 1024 * 1024,
    total_bytes=2 * 1024 * 1024 * 1024,
    document_bytes=256 * 1024 * 1024,
    entries=50000,
    section_items=100000,
)

ZIP_JSON = zipfile.ZIP_DEFLATED
ZIP_IMAGE = zipfile.ZIP_STORED


def _counting(iterator, bucket):
    for item in iterator:
        bucket[0] += 1
        yield item


def _preset_defaults(repo, wanted):
    defaults = repo.defaults()
    if wanted is None:
        return defaults
    return {
        model: value if value in wanted else ""
        for model, value in defaults.items()
    }


def _write_presets(repo, out, wanted):
    counts = [0, 0]
    defaults = _preset_defaults(repo, wanted)
    write_preset_document(
        out,
        _counting(repo.iter_preset_rows("presets", wanted), counts),
        _counting(repo.iter_preset_rows("fragments", wanted), counts),
        defaults,
    )
    return {"presets": counts[0], "fragments": counts[1]}


def _write_previews(archive, repo, wanted):
    for kind in ("presets", "fragments"):
        for item in repo.iter_preset_rows(kind, wanted):
            preview = repo.preview_path(item["id"])
            if preview.is_file():
                archive.write(
                    preview,
                    f"previews/{item['id']}.png",
                    compress_type=ZIP_IMAGE,
                )


def build_presets_export(repo, path, ids=None, bare=False):
    wanted = {str(value) for value in ids} if ids else None
    if bare:
        with open(path, "wb") as out:
            counts = _write_presets(repo, out, wanted)
        if not counts["presets"] and not counts["fragments"]:
            raise ValueError("没有可导出的预设")
        return counts
    with zipfile.ZipFile(path, "w", allowZip64=True) as archive:
        info = zipfile.ZipInfo("presets.json")
        info.compress_type = ZIP_JSON
        info.external_attr = 0o600 << 16
        with archive.open(info, "w", force_zip64=True) as out:
            counts = _write_presets(repo, out, wanted)
        if not counts["presets"] and not counts["fragments"]:
            raise ValueError("没有可导出的预设")
        _write_previews(archive, repo, wanted)
    return counts


def build_gallery_export(repo, path, ids=None):
    wanted = {str(value) for value in ids} if ids else None
    exported = time.strftime("%Y-%m-%d %H:%M:%S")
    count = [0]
    with zipfile.ZipFile(path, "w", allowZip64=True) as archive:
        info = zipfile.ZipInfo("gallery.json")
        info.compress_type = ZIP_JSON
        info.external_attr = 0o600 << 16
        with archive.open(info, "w", force_zip64=True) as out:
            items = (
                item
                for item, _original in repo.iter_gallery_rows(wanted)
            )
            write_gallery_document(out, _counting(items, count), exported)
        if not count[0]:
            raise ValueError("没有可导出的图片")
        for item, original in repo.iter_gallery_rows(wanted):
            archive.write(
                original,
                f"images/{item['id']}{original.suffix}",
                compress_type=ZIP_IMAGE,
            )
    return {"items": count[0]}


def build_backup_export(service, caller, path, sections=None,
                        limits=TRANSFER_BACKUP_LIMITS):
    with open(path, "wb") as out:
        service.export_to(caller, out, sections=sections, limits=limits, stream=True)
    return {"sections": list(sections) if sections else []}
