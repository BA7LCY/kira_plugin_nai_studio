"""Transactional plugin data with optimistic preset updates and a durable task ledger."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import time
import uuid
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict
from itertools import chain
from operator import itemgetter
from pathlib import Path

from . import gallery_index
from .asset_repository import (
    initialize_asset_schema,
    initialize_task_asset_refs,
    require_task_asset_schema,
)
from .backup_blobs import BackupBlob, blob_digest, read_blob
from .domain import (
    ACTIVE,
    CATEGORIES,
    MAX_DOCUMENT_BYTES,
    MODELS,
    Fragment,
    Preset,
    family,
    fragment_record,
    preset_document,
)
from .fragment_repository import accept_fragments, initialize_fragment_schema
from .fragment_service import PreparedFragments
from .gallery_backup import GalleryImage, gallery_index_record
from .gallery_query import GalleryQuery, index_text, search_text
from .preset_stream import TRANSFER_DOCUMENT_BYTES, read_preset_document
from .recipe_repository import initialize_recipe_schema
from .search import PictureSearch, normalized_handle

# Fields a free-text preset query searches, joined into one lower-cased
# haystack per row so the page filter is a single SQL predicate.
SEARCH_FIELDS = ("name", "description", "artist_prompt", "negative_prompt", "prompt")
# Categories the browser groups counts by. Presets always count as "style".
PAGE_CATEGORIES = ("style", *CATEGORIES)
# Fragment rows are stored after every preset row in the global order so a
# plain ``ORDER BY position`` reproduces the document's preset-then-fragment
# order without materialising both lists.
FRAGMENT_BASE = 1_000_000
# Keep backup preset identifiers identical to the validated v2 archive format.
_PRESET_ID = re.compile(r"[A-Za-z0-9_-]{1,80}")
# Read-only connections map the database instead of issuing one syscall per
# 4 KiB page; at tens of thousands of rows that alone is the difference
# between a ~15 ms and a ~5 ms filtered scan.
MMAP_BYTES = 256 * 1024 * 1024
# Stored images carry the extension of their real bytes: the official API
# sends PNG, but a relay may answer with JPEG or WEBP.
IMAGE_SUFFIXES = (".png", ".jpg", ".webp")
# Preset previews live beside the whole-image screens in one folder, and a
# preview keeps its picture, its list thumbnail and a cached screen.
PREVIEW_SUFFIXES = (".png", ".jpg", ".webp", ".jpeg")
WEBP_SIGNATURE = (b"RIFF", b"WEBP")
# The task row keeps a small, whitelisted copy of the picture's own metadata.
# Values the renderer understands and the gallery can display are copied; the
# original request stays beside them as the fallback for older rows.
IMAGE_METADATA_FIELDS = (
    "prompt",
    "negative_prompt",
    "seed",
    "steps",
    "scale",
    "sampler",
    "width",
    "height",
    "model",
    "source",
)
IMAGE_METADATA_SOURCES = frozenset({"nai", "a1111", "comfy", "other"})
IMAGE_PROMPT_LIMIT = 4000
IMAGE_LABEL_LIMIT = 200
# Gallery pages are read one SQL window at a time. Some rows have no image on
# disk (failed or externally deleted files), so a window may yield fewer
# matches than it returned candidates; the reader keeps asking for the next
# window instead of loading the whole task table.
GALLERY_CHUNK = 256
# 图库索引的回填一次只读一小批，并限制总的启动耗时；没补完时索引保持未就绪，
# 搜索自动走旧的全表扫描，下次启动接着补，绝不阻塞启动。
GALLERY_INDEX_BATCH = 200
GALLERY_INDEX_BUDGET = 0.5

LOGGER = logging.getLogger(__name__)


def _forget_gallery_rows(db, identities):
    """任务删除后同步移除索引行；索引异常只记日志，不影响删除本身。"""
    try:
        gallery_index.forget(db, identities)
    except Exception as error:
        LOGGER.warning("图库索引删除失败，搜索将退回全表扫描：%s", error)


def image_suffix(data: bytes) -> str:
    """Pick the file suffix from magic bytes; unknown bytes stay ".png"."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data[:4] == WEBP_SIGNATURE[0] and data[8:12] == WEBP_SIGNATURE[1]:
        return ".webp"
    return ".png"


def _metadata_text(value, limit=None, *, allow_empty=False):
    """保留可用文字；负向明确空和缺失不同，完整检索不在此截断。"""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text and not allow_empty:
        return None
    return text[:limit] if limit is not None else text


def _metadata_integer(value, minimum=None):
    """An integer from a JSON number, rejecting booleans and fractions."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    number = int(value)
    if minimum is not None and number < minimum:
        return None
    return number


def _metadata_number(value):
    """仅保留可写入标准 JSON 的有限非负数值。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return round(number, 3)


def normalize_image_metadata(info):
    """Whitelist and type-check a parsed image-metadata summary.

    ``metadata.read`` reports the negative prompt as ``negative``; the gallery
    contract calls the same value ``negative_prompt``, so both spellings are
    accepted and normalised. Unknown keys are dropped, which keeps arbitrary
    caller data out of the task row and gives every stored summary one shape.
    Returns ``None`` when nothing usable was supplied.
    """
    if not isinstance(info, Mapping):
        return None
    values = dict(info)
    if "negative_prompt" not in values and "negative" in values:
        values["negative_prompt"] = values["negative"]
    summary = {
        "prompt": _metadata_text(values.get("prompt")),
        "negative_prompt": _metadata_text(values.get("negative_prompt"), allow_empty=True),
        "seed": _metadata_integer(values.get("seed")),
        "steps": _metadata_integer(values.get("steps"), minimum=1),
        "scale": _metadata_number(values.get("scale")),
        "sampler": _metadata_text(values.get("sampler"), IMAGE_LABEL_LIMIT),
        "uc_preset": _metadata_text(values.get("uc_preset"), IMAGE_LABEL_LIMIT, allow_empty=True),
        "smea": values.get("smea") if isinstance(values.get("smea"), bool) else None,
        "smea_dyn": values.get("smea_dyn") if isinstance(values.get("smea_dyn"), bool) else None,
        "width": _metadata_integer(values.get("width"), minimum=1),
        "height": _metadata_integer(values.get("height"), minimum=1),
        "model": _metadata_text(values.get("model"), IMAGE_LABEL_LIMIT),
        "source": _metadata_text(values.get("source"), 32),
    }
    if summary["source"] is not None:
        summary["source"] = summary["source"].casefold()
        if summary["source"] not in IMAGE_METADATA_SOURCES:
            summary["source"] = None
    return {key: value for key, value in summary.items() if value is not None} or None


class Conflict(ValueError):
    pass


class Repository:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.database = self.root / "studio.sqlite3"
        self._document = None
        with self.connect() as db:
            require_task_asset_schema(db)
            for folder in ("images", "references", "previews", "exports", "images/originals"):
                (self.root / folder).mkdir(exist_ok=True)
            db.execute(
                "CREATE TABLE IF NOT EXISTS documents (name TEXT PRIMARY KEY, revision INTEGER NOT NULL, data TEXT NOT NULL)"
            )
            # ``state`` and ``favorite`` are denormalised out of the JSON so a
            # gallery page can filter and order in SQL.
            db.execute(
                "CREATE TABLE IF NOT EXISTS tasks (id TEXT PRIMARY KEY, owner TEXT NOT NULL, "
                "created REAL NOT NULL, state TEXT NOT NULL DEFAULT '', "
                "favorite INTEGER NOT NULL DEFAULT 0, data TEXT NOT NULL)"
            )
            db.execute("CREATE TABLE IF NOT EXISTS notices (id TEXT PRIMARY KEY)")
            # Platform ids of messages this plugin sent, so a reply can be tied
            # back to our own image instead of guessed from chat history.
            db.execute(
                "CREATE TABLE IF NOT EXISTS sent_messages ("
                "session_id TEXT NOT NULL, message_id TEXT NOT NULL, created REAL NOT NULL, "
                "PRIMARY KEY (session_id, message_id))"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS sent_messages_age ON sent_messages(created)"
            )
            # Presets live one row per entry. The stored ``data`` column keeps
            # the JSON the API returns; the scalar columns beside it are the
            # denormalised index the paged browser filters and orders on, so a
            # page request never has to parse the whole library.
            db.execute(
                "CREATE TABLE IF NOT EXISTS preset_rows ("
                "kind TEXT NOT NULL, id TEXT NOT NULL, "
                "model TEXT NOT NULL DEFAULT 'nai4', name TEXT NOT NULL DEFAULT '', "
                "folded TEXT NOT NULL DEFAULT '', "
                "shared INTEGER NOT NULL DEFAULT 0, default_only INTEGER NOT NULL DEFAULT 0, "
                "favorite INTEGER NOT NULL DEFAULT 0, category TEXT NOT NULL DEFAULT 'style', "
                "haystack TEXT NOT NULL DEFAULT '', position INTEGER NOT NULL DEFAULT 0, "
                "data TEXT NOT NULL, PRIMARY KEY (kind, id))"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS preset_meta ("
                "id INTEGER PRIMARY KEY CHECK (id = 1), revision INTEGER NOT NULL, "
                "defaults TEXT NOT NULL, bytes INTEGER NOT NULL DEFAULT 0)"
            )
            db.execute(
                "INSERT OR IGNORE INTO preset_meta (id, revision, defaults, bytes) "
                "VALUES (1, 0, ?, 0)",
                (json.dumps({model: "" for model in MODELS}, ensure_ascii=False),),
            )
            # Runtime health of each image connection. Kept out of the config
            # document so saving settings never rewrites counters, and a
            # restart keeps the breaker's cooling deadline.
            db.execute(
                "CREATE TABLE IF NOT EXISTS provider_stats (id TEXT PRIMARY KEY, data TEXT NOT NULL)"
            )
            initialize_asset_schema(db)
            initialize_recipe_schema(db)
            initialize_fragment_schema(db)
            self._create_indexes(db)
            initialize_task_asset_refs(db)
            # 可选索引只加速关键词候选；任何异常都留给全表扫描。首次启动在这里
            # 小批量回填已有任务，没补完的部分下次启动继续，不阻塞启动。
            if gallery_index.ensure(db):
                gallery_index.prune(db)
                self._backfill_gallery_index(db)

    @classmethod
    def _create_indexes(cls, db):
        """Indexes that keep every page shape an ordered, covering scan.

        Gallery reads filter by owner or favourite and order newest first, so
        the task indexes lead with the filter and end with ``created``. The
        preset indexes answer windows in document order (``preset_names``),
        sidebar counters including the search haystack (``preset_counts``) and
        exact name lookups (``preset_folded``); ``preset_category`` narrows a
        category window to that category before walking its positions.
        """
        statements = (
            "CREATE INDEX IF NOT EXISTS task_owner ON tasks(owner, created)",
            "CREATE INDEX IF NOT EXISTS task_created ON tasks(created)",
            "CREATE INDEX IF NOT EXISTS task_handle ON tasks(id COLLATE NOCASE)",
            "CREATE INDEX IF NOT EXISTS task_handle_unicode ON tasks(id) "
            "WHERE length(CAST(id AS BLOB)) != length(id)",
            "CREATE INDEX IF NOT EXISTS task_state ON tasks(state, created)",
            "CREATE INDEX IF NOT EXISTS task_favorite ON tasks(favorite, created)",
            "CREATE INDEX IF NOT EXISTS task_batch ON tasks(json_extract(data,'$.batch'), created)",
            "CREATE INDEX IF NOT EXISTS preset_names ON preset_rows("
            "kind, position, default_only, category, id, name, folded, model, shared)",
            "CREATE INDEX IF NOT EXISTS preset_category ON preset_rows("
            "kind, category, position, default_only, model, shared, favorite)",
            "CREATE INDEX IF NOT EXISTS preset_counts ON preset_rows("
            "default_only, favorite, category, model, shared, haystack)",
            "CREATE INDEX IF NOT EXISTS preset_folded ON preset_rows(folded, kind)",
        )
        for statement in statements:
            db.execute(statement)

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.database, timeout=10)
        try:
            connection.execute(f"PRAGMA mmap_size={MMAP_BYTES}")
            with connection:
                yield connection
        finally:
            connection.close()

    def _forget_cache(self):
        """Drop the cached document after a write so the next read reloads it."""
        self._document = None

    def provider_stats(self):
        with self.connect() as db:
            rows = db.execute("SELECT id, data FROM provider_stats").fetchall()
        result = {}
        for identifier, payload in rows:
            try:
                value = json.loads(payload)
            except ValueError:
                continue
            if isinstance(value, dict):
                result[identifier] = value
        return result

    def save_provider_stat(self, identifier, data):
        with self.connect() as db:
            db.execute(
                "INSERT INTO provider_stats (id, data) VALUES (?, ?) "
                "ON CONFLICT(id) DO UPDATE SET data = excluded.data",
                (str(identifier), json.dumps(data, ensure_ascii=False)),
            )

    def clear_provider_stat(self, identifier):
        with self.connect() as db:
            db.execute("DELETE FROM provider_stats WHERE id = ?", (str(identifier),))

    def clear_provider_stats(self):
        with self.connect() as db:
            db.execute("DELETE FROM provider_stats")

    @classmethod
    def _columns(cls, kind, entry):
        """The denormalised columns stored beside one entry's JSON."""
        name = str(entry.get("name", ""))
        return {
            "model": str(entry.get("model", "nai4")),
            "name": name,
            "folded": name.casefold(),
            "shared": int(bool(entry.get("shared"))),
            "default_only": int(bool(entry.get("default_only"))) if kind == "presets" else 0,
            "favorite": int(bool(entry.get("favorite"))),
            "category": (
                "style"
                if kind == "presets"
                else str(entry.get("category") or "unclassified")
            ),
            "haystack": cls._search_text(entry),
        }

    @staticmethod
    def _search_text(entry):
        """Lower-cased haystack the free-text query terms are matched against."""
        return "\n".join(str(entry.get(field) or "").casefold() for field in SEARCH_FIELDS)

    @staticmethod
    def _parse_row(kind, data):
        """JSON row with the defaults every reader expects filled in."""
        entry = json.loads(data)
        entry.setdefault("favorite", False)
        entry.setdefault("shared", False)
        if kind == "presets":
            entry.setdefault("default_only", False)
            entry.setdefault("append_quality", False)
        else:
            entry.setdefault("model", "nai4")
        return entry

    @classmethod
    def _insert_row(cls, db, kind, entry, position):
        columns = cls._columns(kind, entry)
        encoded = json.dumps(entry, ensure_ascii=False)
        db.execute(
            "INSERT OR REPLACE INTO preset_rows "
            "(kind, id, model, name, folded, shared, default_only, favorite, "
            "category, haystack, position, data) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                kind,
                entry["id"],
                columns["model"],
                columns["name"],
                columns["folded"],
                columns["shared"],
                columns["default_only"],
                columns["favorite"],
                columns["category"],
                columns["haystack"],
                position,
                encoded,
            ),
        )
        return len(encoded.encode("utf-8"))

    @classmethod
    def _insert_rows(cls, db, kind, entries):
        """Insert ``(entry, position)`` pairs in one batch; returns bytes written."""
        script = (
            "INSERT OR REPLACE INTO preset_rows "
            "(kind, id, model, name, folded, shared, default_only, favorite, "
            "category, haystack, position, data) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        rows = []
        total = 0
        for entry, position in entries:
            columns = cls._columns(kind, entry)
            encoded = json.dumps(entry, ensure_ascii=False)
            total += len(encoded.encode("utf-8"))
            rows.append(
                (
                    kind,
                    entry["id"],
                    columns["model"],
                    columns["name"],
                    columns["folded"],
                    columns["shared"],
                    columns["default_only"],
                    columns["favorite"],
                    columns["category"],
                    columns["haystack"],
                    position,
                    encoded,
                )
            )
        if rows:
            db.executemany(script, rows)
        return total

    @staticmethod
    def _revision(db):
        (revision,) = db.execute("SELECT revision FROM preset_meta WHERE id=1").fetchone()
        return revision

    @staticmethod
    def _defaults(db):
        """Stored per-model default selection (one small JSON parse)."""
        (defaults,) = db.execute("SELECT defaults FROM preset_meta WHERE id=1").fetchone()
        return {model: str(json.loads(defaults).get(model, "")) for model in MODELS}

    @staticmethod
    def _stored_bytes(db):
        (total,) = db.execute("SELECT bytes FROM preset_meta WHERE id=1").fetchone()
        return int(total)

    def _bump(self, db, defaults=None, bytes_total=None):
        """Advance the revision and store new defaults and/or the byte total."""
        revision = self._revision(db)
        db.execute(
            "UPDATE preset_meta SET revision=?, defaults=?, bytes=? WHERE id=1",
            (
                revision + 1,
                json.dumps(
                    defaults if defaults is not None else self._defaults(db),
                    ensure_ascii=False,
                ),
                self._stored_bytes(db) if bytes_total is None else int(bytes_total),
            ),
        )
        return revision + 1

    @staticmethod
    def _guard_bytes(total, limit=None):
        if limit is None:
            limit = MAX_DOCUMENT_BYTES
        if total > limit:
            raise ValueError(
                f"预设数据超过 {limit // 1024 // 1024}MB，请分批保存"
            )

    @staticmethod
    def _sync_positions(db, kind, order_ids):
        """Renumber one kind's rows to match ``order_ids``.

        Only rows whose position actually changed are rewritten, so appending
        at the end costs no updates while a reorder moves the affected kind
        once.
        """
        stored = dict(db.execute("SELECT id, position FROM preset_rows WHERE kind=?", (kind,)))
        base = 0 if kind == "presets" else FRAGMENT_BASE
        updates = []
        for index, identity in enumerate(order_ids):
            if stored.get(identity) != base + index:
                updates.append((base + index, kind, identity))
        if updates:
            db.executemany(
                "UPDATE preset_rows SET position=? WHERE kind=? AND id=?", updates
            )
        ordered = set(order_ids)
        extra = [identity for identity in stored if identity not in ordered]
        if extra:
            offset = len(order_ids)
            db.executemany(
                "UPDATE preset_rows SET position=? WHERE kind=? AND id=?",
                [(base + offset + index, kind, identity) for index, identity in enumerate(extra)],
            )

    def _write_all(self, db, document):
        """Replace every row; used by explicit whole-document saves."""
        db.execute("DELETE FROM preset_rows")
        total = 0
        for kind in ("presets", "fragments"):
            entries = document.get(kind, ())
            base = 0 if kind == "presets" else FRAGMENT_BASE
            total += self._insert_rows(
                db, kind, ((entry, base + index) for index, entry in enumerate(entries))
            )
        defaults = {model: str(document["defaults"].get(model, "")) for model in MODELS}
        self._guard_bytes(total)
        return self._bump(db, defaults, total)

    def document(self):
        """Shared read-only view of the cached document.

        This still materialises the whole library, so it is reserved for
        whole-library flows (the JSON export endpoint and merges). Page reads,
        chat selection and fragment resolution use the SQL helpers below.
        The revision and the rows are read in one transaction so a concurrent
        write can never hand back new rows under an old revision.
        """
        with self.connect() as db:
            db.execute("BEGIN")
            revision = self._revision(db)
            snapshot = self._document
            if snapshot is not None and snapshot["revision"] == revision:
                return snapshot
            document = {"presets": [], "fragments": [], "defaults": self._defaults(db), "revision": revision}
            for kind, data in db.execute("SELECT kind, data FROM preset_rows ORDER BY position"):
                document[kind].append(self._parse_row(kind, data))
        self._document = document
        return document

    def presets(self):
        return copy.deepcopy(self.document())

    def backup_preset_entries(self):
        """直接生成独立的平铺备份数据，不为导出另建或深拷贝完整文档缓存。"""
        with self.connect() as db:
            db.execute("BEGIN")
            rows = []
            for kind in ("presets", "fragments"):
                for (data,) in db.execute("SELECT data FROM preset_rows WHERE kind=? ORDER BY position", (kind,)):
                    entry = self._parse_row(kind, data)
                    entry["kind"] = kind
                    rows.append(entry)
            return tuple(rows)

    def revision(self):
        with self.connect() as db:
            return self._revision(db)

    def defaults(self):
        with self.connect() as db:
            return self._defaults(db)

    def page(self, kind, category, model, terms, favorites, offset, limit, *, include_ids=False):
        """One filtered window of the library, straight from SQL.

        ``counts`` deliberately ignores the kind/category filters so the
        sidebar can show every category total while one category is listed;
        the window itself applies them. Default-only rows never appear, shared
        rows appear for both models, and every term must match the row's
        lower-cased haystack (``instr`` avoids LIKE wildcard escaping).

        A "presets" window and a "style" category window are the same rows, so
        every non-whole-library window is answered by one single-kind query on
        the covering ``preset_names`` index. The whole-library window runs the
        preset query first and continues with fragments, which is exactly the
        document's preset-then-fragment order.
        """
        offset, limit = max(0, int(offset)), max(1, int(limit))
        clauses = ["(model=? OR shared=1)", "default_only=0"]
        params = [model]
        if favorites:
            clauses.append("favorite=1")
        for term in terms or ():
            term = str(term).casefold()
            if not term:
                continue
            if include_ids:
                clauses.append("(instr(haystack, ?) > 0 OR instr(id, ?) > 0)")
                params.extend((term, term))
            else:
                clauses.append("instr(haystack, ?) > 0")
                params.append(term)
        where = " AND ".join(clauses)
        with self.connect() as db:
            db.execute("BEGIN")
            revision = self._revision(db)
            counts = {"all": 0}
            counts.update(dict.fromkeys(PAGE_CATEGORIES, 0))
            for name, count in db.execute(
                "SELECT category, COUNT(*) FROM preset_rows INDEXED BY preset_counts "
                f"WHERE {where} GROUP BY category",
                params,
            ):
                counts["all"] += count
                if name in counts:
                    counts[name] += count
            if kind == "all" and category == "all":
                # Document order is every preset, then every fragment.
                presets = counts["style"]
                rows = []
                if offset < presets:
                    rows = self._window(db, "presets", None, clauses, params, offset, limit)
                    remaining = limit - len(rows)
                    if remaining > 0:
                        rows.extend(
                            self._window(db, "fragments", None, clauses, params, 0, remaining)
                        )
                else:
                    rows = self._window(
                        db, "fragments", None, clauses, params, offset - presets, limit
                    )
            elif kind == "presets" or category == "style":
                # Presets always carry the "style" category.
                rows = self._window(
                    db,
                    "presets",
                    None if category in ("all", "style") else category,
                    clauses,
                    params,
                    offset,
                    limit,
                )
            elif kind == "fragments" or category != "all":
                rows = self._window(
                    db,
                    "fragments",
                    None if category == "all" else category,
                    clauses,
                    params,
                    offset,
                    limit,
                )
            else:
                rows = []
        if kind == "all":
            total = counts["all"] if category == "all" else counts.get(category, 0)
        elif kind == "presets":
            total = counts["style"] if category in ("all", "style") else 0
        elif category == "all":
            total = counts["all"] - counts["style"]
        elif category == "style":
            total = 0
        else:
            total = counts.get(category, 0)
        items = [self._parse_row(row_kind, data) for row_kind, data in rows]
        return {
            "revision": revision,
            "counts": counts,
            "total": total,
            "offset": offset,
            "limit": limit,
            "has_more": offset + len(items) < total,
            "items": items,
        }

    @staticmethod
    def _window(db, kind, category, clauses, params, offset, limit):
        filters = [*clauses, "kind=?"]
        arguments = [*params, kind]
        index = "preset_names"
        if category is not None:
            filters.append("category=?")
            arguments.append(category)
            # Equality on (kind, category) then document order: a category
            # window reads its own rows instead of scanning the whole kind.
            index = "preset_category"
        return db.execute(
            f"SELECT kind, data FROM preset_rows INDEXED BY {index} WHERE "
            + " AND ".join(filters)
            + " ORDER BY position LIMIT ? OFFSET ?",
            [*arguments, limit, offset],
        ).fetchall()

    def entry(self, identity):
        """Look one entry up by id, then by casefolded name, presets first."""
        identity = str(identity or "")
        if not identity:
            return None
        with self.connect() as db:
            for kind in ("presets", "fragments"):
                row = db.execute(
                    "SELECT data FROM preset_rows WHERE kind=? AND id=? LIMIT 1",
                    (kind, identity),
                ).fetchone()
                if row is not None:
                    return {"kind": kind, "item": self._parse_row(kind, row[0])}
            for kind in ("presets", "fragments"):
                row = db.execute(
                    "SELECT data FROM preset_rows WHERE kind=? AND folded=? LIMIT 1",
                    (kind, identity.casefold()),
                ).fetchone()
                if row is not None:
                    return {"kind": kind, "item": self._parse_row(kind, row[0])}
        return None

    def has_entry(self, identity, kind=None):
        sql = "SELECT 1 FROM preset_rows WHERE id=?"
        params = [str(identity)]
        if kind is not None:
            sql += " AND kind=?"
            params.append(kind)
        with self.connect() as db:
            return db.execute(sql + " LIMIT 1", params).fetchone() is not None

    def find_preset(self, model, identity_or_name):
        """The preset a model may select by id or (casefolded) name."""
        identity = str(identity_or_name or "")
        if not identity:
            return None
        with self.connect() as db:
            row = db.execute(
                "SELECT data FROM preset_rows WHERE kind='presets' AND id=? "
                "AND (model=? OR shared=1) LIMIT 1",
                (identity, model),
            ).fetchone()
            if row is None:
                row = db.execute(
                    "SELECT data FROM preset_rows WHERE kind='presets' AND folded=? "
                    "AND (model=? OR shared=1) LIMIT 1",
                    (identity.casefold(), model),
                ).fetchone()
        return self._parse_row("presets", row[0]) if row else None

    def fragments_for(self, model, references):
        """Resolve fragment names/ids exactly like the domain helper did.

        Only the referenced rows are read; the result is de-duplicated by id
        and ordered by category the way prompt composition expects.
        """
        model = family(model)
        if references is None:
            return []
        if (
            not isinstance(references, list)
            or len(references) > 16
            or any(not isinstance(value, str) for value in references)
        ):
            raise ValueError("分类预设需为最多 16 项的名称或 ID 列表")
        if not references:
            return []
        marks = ",".join("?" * len(references))
        with self.connect() as db:
            found = {}
            # Two seeks instead of one OR scan: ids hit the primary key, names
            # hit the folded-name index, and both stay bounded by the reference
            # list rather than the size of the fragment library.
            for position, identity, data in db.execute(
                "SELECT position, id, data FROM preset_rows WHERE kind='fragments' "
                f"AND (model=? OR shared=1) AND id IN ({marks}) ORDER BY position",
                [model, *references],
            ):
                found.setdefault(identity, (position, data))
            for position, identity, data in db.execute(
                "SELECT position, id, data FROM preset_rows INDEXED BY preset_folded "
                "WHERE kind='fragments' AND (model=? OR shared=1) "
                f"AND folded IN ({marks}) ORDER BY position",
                [model, *(value.casefold() for value in references)],
            ):
                found.setdefault(identity, (position, data))
        rows = [
            (identity, data)
            for identity, (_, data) in sorted(found.items(), key=lambda item: item[1][0])
        ]
        by_id = {}
        by_name = {}
        for identity, data in rows:
            entry = self._parse_row("fragments", data)
            by_id.setdefault(entry["id"], entry)
            by_name.setdefault(str(entry.get("name", "")).casefold(), entry)
        chosen = {}
        for value in references:
            entry = by_id.get(value) or by_name.get(value.casefold())
            if entry is None:
                raise ValueError(f"{model} 分类预设不存在或属于其他模型：{value[:120]}")
            chosen[entry["id"]] = Fragment.parse(entry)
        return sorted(chosen.values(), key=lambda item: CATEGORIES.index(item.category))

    def all_names(self):
        """(kind, id, name, model, shared) in document order, without payloads."""
        with self.connect() as db:
            rows = []
            for kind in ("presets", "fragments"):
                rows.extend(
                    (kind, identity, name, model, bool(shared))
                    for identity, name, model, shared in db.execute(
                        "SELECT id, name, model, shared FROM preset_rows "
                        "WHERE kind=? ORDER BY position",
                        (kind,),
                    )
                )
        return rows

    def default_entries(self):
        """Default-only presets without loading the rest of the library."""
        with self.connect() as db:
            revision = self._revision(db)
            rows = db.execute(
                "SELECT data FROM preset_rows WHERE kind='presets' AND default_only=1 "
                "ORDER BY position"
            ).fetchall()
        return {
            "revision": revision,
            "items": [self._parse_row("presets", data) for (data,) in rows],
        }

    def rows_by_ids(self, kind, ids):
        """Stored rows for ``ids`` in document order, ignoring unknown ids."""
        wanted = [str(value) for value in ids if value]
        if not wanted:
            return []
        found = []
        with self.connect() as db:
            for start in range(0, len(wanted), 900):
                chunk = wanted[start : start + 900]
                marks = ",".join("?" * len(chunk))
                found.extend(
                    db.execute(
                        "SELECT position, data FROM preset_rows "
                        f"WHERE kind=? AND id IN ({marks})",
                        [kind, *chunk],
                    ).fetchall()
                )
        found.sort(key=lambda row: row[0])
        return [self._parse_row(kind, data) for _, data in found]

    def save_presets(self, revision: int, data: dict):
        self._forget_cache()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if self._revision(db) != revision:
                raise Conflict("其他窗口已更新预设，请重新加载后再保存")
            if data.get("fragments") is None:
                # Read the kept fragments on this connection: opening a second
                # one while BEGIN IMMEDIATE is held would wait on its own lock.
                data = {
                    **data,
                    "fragments": [
                        self._parse_row("fragments", row[0])
                        for row in db.execute(
                            "SELECT data FROM preset_rows WHERE kind='fragments' "
                            "ORDER BY position"
                        )
                    ],
                }
            normalized = preset_document(data)
            saved = self._write_all(db, normalized)
        return {"revision": saved, **normalized}

    def commit_patch(self, revision: int, data: dict, touched=None, reorder=False):
        """Persist a patch by writing only the rows it changed.

        The caller already validated every op, so it can name the entries it
        touched and this writes just those rows. The byte cap is checked
        against the running total kept in ``preset_meta``, so a favourite
        toggle never re-serialises or scans the whole library. ``reorder``
        says the payload order changed, which is the one case that has to
        resync positions. Without ``touched`` every entry is compared, which is
        the safe fallback for callers that cannot say.
        """
        payload = {
            "presets": data["presets"],
            "fragments": data.get("fragments", []),
            "defaults": data["defaults"],
        }
        self._forget_cache()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if self._revision(db) != revision:
                raise Conflict("其他窗口已更新预设，请重新加载后再保存")
            if touched is None:
                total = self._patch_all(db, payload)
            else:
                total = self._patch_rows(db, payload, set(touched), reorder)
            self._guard_bytes(total)
            saved = self._bump(db, payload["defaults"], total)
        return {"revision": saved, **payload}

    def set_favorites(self, ops, revision: int):
        """Apply favourite-only ops without touching the rest of the library."""
        self._forget_cache()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if self._revision(db) != revision:
                raise Conflict("其他窗口已更新预设，请重新加载后再保存")
            total = self._stored_bytes(db)
            for op in ops:
                kind = op.get("kind", "presets")
                if kind not in ("presets", "fragments"):
                    raise ValueError("条目类型无效")
                identity = op.get("id")
                if not isinstance(identity, str) or not identity:
                    raise ValueError("收藏的条目标识无效")
                favorite = op.get("favorite")
                if type(favorite) is not bool:
                    raise ValueError("收藏状态需为布尔值")
                row = db.execute(
                    "SELECT data, position, length(CAST(data AS BLOB)) FROM preset_rows "
                    "WHERE kind=? AND id=?",
                    (kind, identity),
                ).fetchone()
                if row is None:
                    raise ValueError("收藏的条目不存在")
                entry = self._parse_row(kind, row[0])
                entry["favorite"] = favorite
                total += self._insert_row(db, kind, entry, row[1]) - row[2]
            self._guard_bytes(total)
            saved = self._bump(db, bytes_total=total)
        return saved

    @staticmethod
    def _checked_defaults(db, defaults):
        """与旧整库补丁同样清理失效默认项，只读两个型号的当前指向。"""
        for model, identity in defaults.items():
            if not identity or identity == f"builtin-quality-{model}":
                continue
            if identity == "none" or identity.startswith("builtin-quality-") or not db.execute(
                "SELECT 1 FROM preset_rows WHERE kind='presets' AND id=? AND (model=? OR shared=1)",
                (identity, model),
            ).fetchone():
                defaults[model] = ""
        return defaults

    def _patch_one_entry(self, db, kind, item):
        if not isinstance(item, dict):
            raise ValueError("条目无效")
        identity = item.get("id")
        if not isinstance(identity, str) or not identity:
            raise ValueError("条目标识无效")
        if identity.startswith("builtin-quality-"):
            raise ValueError("内置预设不能修改")
        row = db.execute(
            "SELECT data, position, length(CAST(data AS BLOB)) FROM preset_rows WHERE kind=? AND id=?",
            (kind, identity),
        ).fetchone()
        if kind == "fragments" and row:
            previous = self._parse_row(kind, row[0])
            item = {**{key: previous[key] for key in ("selection_mode", "choices", "locked_index")
                       if key in previous}, **item}
        parsed = Preset.parse(item) if kind == "presets" else Fragment.parse(item)
        entry = asdict(parsed) if kind == "presets" else fragment_record(parsed)
        if entry.get("default_only"):
            raise ValueError("默认预设请通过默认预设接口保存")
        if db.execute(
            "SELECT 1 FROM preset_rows WHERE kind=? AND id=?",
            ("fragments" if kind == "presets" else "presets", parsed.id),
        ).fetchone():
            raise ValueError("画风和分类预设 ID 不能重复")
        scoped = tuple(MODELS) if entry.get("shared") else (entry["model"],)
        marks = ",".join("?" * len(scoped))
        if db.execute(
            "SELECT 1 FROM preset_rows INDEXED BY preset_folded WHERE kind=? AND folded=? "
            f"AND id!=? AND (shared=1 OR model IN ({marks})) LIMIT 1",
            (kind, entry["name"].casefold(), parsed.id, *scoped),
        ).fetchone():
            raise ValueError("同模型内的预设名称不能重复")
        if row:
            _, position, previous_bytes = row
        else:
            (head,) = db.execute(
                "SELECT MIN(position) FROM preset_rows WHERE kind=?", (kind,)
            ).fetchone()
            position = (head if head is not None else (0 if kind == "presets" else FRAGMENT_BASE)) - 1
            previous_bytes = 0
        return self._insert_row(db, kind, entry, position) - previous_bytes

    def patch_one_preset_op(self, revision, op):
        """在同一修订号保护下完成单次条目保存、分类或相对排序。"""
        action = op["op"]
        kind = op.get("kind", "presets")
        self._forget_cache()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if self._revision(db) != revision:
                raise Conflict("其他窗口已更新预设，请重新加载后再保存")
            if kind not in ("presets", "fragments"):
                raise ValueError("条目类型无效")
            total = self._stored_bytes(db)
            if action == "upsert":
                total += self._patch_one_entry(db, kind, op.get("item"))
            elif action == "move":
                if kind != "fragments":
                    raise ValueError("画风预设没有分类")
                category = op.get("category")
                if category not in CATEGORIES:
                    raise ValueError("分类无效")
                targets = op["ids"]
                for start in range(0, len(targets), 900):
                    chunk = targets[start:start + 900]
                    marks = ",".join("?" * len(chunk))
                    rows = db.execute(
                        "SELECT data, position, length(CAST(data AS BLOB)) FROM preset_rows "
                        f"WHERE kind=? AND id IN ({marks})", (kind, *chunk),
                    ).fetchall()
                    if len(rows) != len(chunk):
                        raise ValueError("要移动的条目不存在")
                    for raw, position, size in rows:
                        entry = self._parse_row(kind, raw)
                        entry["category"] = category
                        total += self._insert_row(db, kind, entry, position) - size
            elif action == "place":
                identity, relative = op.get("id"), op.get("relative_id")
                if not all(isinstance(value, str) and value for value in (identity, relative)):
                    raise ValueError("排序的条目标识无效")
                positions = dict(db.execute(
                    "SELECT id, position FROM preset_rows WHERE kind=? AND id IN (?, ?)",
                    (kind, identity, relative),
                ))
                if identity not in positions or relative not in positions:
                    raise ValueError("排序的条目不存在")
                old, new = positions[identity], positions[relative]
                if old != new:
                    # 相当于移出原下标再插入相邻目标下标；中间不可见条目也保持相对顺序。
                    where = "position>? AND position<=?" if old < new else "position>=? AND position<?"
                    db.execute(
                        f"UPDATE preset_rows SET position=position+? WHERE kind=? AND {where}",
                        (-1 if old < new else 1, kind, min(old, new), max(old, new)),
                    )
                    db.execute(
                        "UPDATE preset_rows SET position=? WHERE kind=? AND id=?", (new, kind, identity)
                    )
            else:
                raise ValueError("未知操作")
            self._guard_bytes(total)
            defaults = self._checked_defaults(db, self._defaults(db))
            return self._bump(db, defaults, total)

    def copy_preset_draft(self, identity, target_model=""):
        """只读取源条目和同名索引；复制的草稿不入库。"""
        if target_model and target_model not in MODELS:
            raise ValueError("模型无效")
        with self.connect() as db:
            db.execute("BEGIN")
            for kind in ("presets", "fragments"):
                row = db.execute(
                    "SELECT data FROM preset_rows WHERE kind=? AND id=? AND default_only=0",
                    (kind, identity),
                ).fetchone()
                if row:
                    entry = self._parse_row(kind, row[0])
                    if target_model:
                        entry["model"] = target_model
                    return {"kind": kind, "item": self._free_name(db, {}, kind, entry)}
        return None

    def _patch_rows(self, db, payload, touched, reorder=False):
        """Write only the named entries, deleting the ones that vanished.

        Only the touched entries are picked out of the payload, so a one-row
        patch stays O(touched) even though the caller hands over the whole
        document. The id list is built with C-level ``map``/``zip`` and a kind
        whose payload cannot contain any touched id is skipped outright. New
        entries take a place in front of everything (the payload puts them
        first), so an insert never renumbers the library; positions are only
        resynced when the patch itself reordered rows.
        """
        total = self._stored_bytes(db)
        if not touched and not reorder:
            return total
        marks = ",".join("?" * len(touched))
        stored_kind = dict(
            db.execute(
                f"SELECT id, kind FROM preset_rows WHERE id IN ({marks})", list(touched)
            )
        ) if touched else {}
        new_ids = [identity for identity in touched if identity not in stored_kind]
        wanted = set(touched)
        for kind in ("presets", "fragments"):
            base = 0 if kind == "presets" else FRAGMENT_BASE
            needed = reorder or bool(new_ids) or kind in stored_kind.values()
            identities = list(map(itemgetter("id"), payload[kind])) if needed else []
            if needed and len(wanted) <= 8:
                # A handful of touched ids: locate each one directly instead of
                # walking the whole payload.
                chosen = {}
                for identity in touched:
                    try:
                        index = identities.index(identity)
                    except ValueError:
                        continue
                    chosen[identity] = payload[kind][index]
            elif needed:
                chosen = {
                    identity: entry
                    for identity, entry in zip(identities, payload[kind])
                    if identity in wanted
                }
            else:
                chosen = {}
            existing = dict(
                db.execute(
                    f"SELECT id, position FROM preset_rows WHERE kind=? AND id IN ({marks})",
                    [kind, *touched],
                )
            ) if touched else {}
            if not chosen and not existing:
                if reorder:
                    self._sync_positions(db, kind, identities)
                continue
            lengths = dict(
                db.execute(
                    f"SELECT id, length(CAST(data AS BLOB)) FROM preset_rows "
                    f"WHERE kind=? AND id IN ({marks})",
                    [kind, *touched],
                )
            ) if touched else {}
            removed = [identity for identity in existing if identity not in chosen]
            for identity in removed:
                db.execute("DELETE FROM preset_rows WHERE kind=? AND id=?", (kind, identity))
                total -= lengths.get(identity, 0)
            new = [identity for identity in chosen if identity not in existing]
            if new:
                (head,) = db.execute(
                    "SELECT MIN(position) FROM preset_rows WHERE kind=?", (kind,)
                ).fetchone()
                position = head if head is not None else base
                new.sort(key=identities.index)
                for identity in reversed(new):
                    position -= 1
                    total += self._insert_row(db, kind, chosen[identity], position)
            for identity, position in existing.items():
                if identity in chosen:
                    total += self._insert_row(
                        db, kind, chosen[identity], position
                    ) - lengths.get(identity, 0)
            if reorder:
                self._sync_positions(db, kind, identities)
        return total

    def _patch_all(self, db, payload):
        """Compare every entry and write only the rows that differ."""
        stored = {
            (kind, identity): row
            for kind, identity, row in db.execute("SELECT kind, id, data FROM preset_rows")
        }
        for kind in ("presets", "fragments"):
            entries = payload[kind]
            base = 0 if kind == "presets" else FRAGMENT_BASE
            for index, entry in enumerate(entries):
                key = (kind, entry["id"])
                if stored.get(key) == json.dumps(entry, ensure_ascii=False):
                    continue
                self._insert_row(db, kind, entry, base + index)
            keep = {entry["id"] for entry in entries}
            for row_kind, identity in list(stored):
                if row_kind == kind and identity not in keep:
                    db.execute("DELETE FROM preset_rows WHERE kind=? AND id=?", (kind, identity))
                    stored.pop((row_kind, identity), None)
        (total,) = db.execute(
            "SELECT COALESCE(SUM(length(CAST(data AS BLOB))), 0) FROM preset_rows"
        ).fetchone()
        return total

    def replace_presets(self, data: dict):
        self._forget_cache()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            saved = self._write_all(db, data)
        return {"revision": saved, **data}

    def add_entries(self, presets=(), fragments=(), defaults=None, revision=None):
        """Append already-validated rows without reading or rewriting the library."""
        self._forget_cache()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if revision is not None and self._revision(db) != revision:
                raise Conflict("其他窗口已更新预设，请重新加载后再保存")
            total = self._stored_bytes(db)
            for kind, entries in (("presets", list(presets)), ("fragments", list(fragments))):
                if not entries:
                    continue
                base = 0 if kind == "presets" else FRAGMENT_BASE
                (tail,) = db.execute(
                    "SELECT MAX(position) FROM preset_rows WHERE kind=?", (kind,)
                ).fetchone()
                position = tail if tail is not None else base - 1
                total += self._insert_rows(
                    db,
                    kind,
                    (
                        (entry, position + offset + 1)
                        for offset, entry in enumerate(entries)
                    ),
                )
            self._guard_bytes(total)
            saved = self._bump(db, defaults, total)
        return saved

    @staticmethod
    def _name_taken(db, cache, kind, folded, scopes):
        """Whether ``folded`` already occupies any of the entry's model scopes."""
        rows = cache.get(folded)
        if rows is None:
            rows = [
                (row[0], bool(row[1]))
                for row in db.execute(
                    "SELECT model, shared FROM preset_rows INDEXED BY preset_folded "
                    "WHERE kind=? AND folded=?",
                    (kind, folded),
                )
            ]
            cache[folded] = rows
        return any(shared or model in scopes for model, shared in rows)

    def _free_name(self, db, cache, kind, entry):
        """``entry`` with a name no visible sibling uses, suffixed like before."""
        base = str(entry.get("name", "")).strip() or "未命名"
        scopes = tuple(MODELS) if entry.get("shared") else (str(entry.get("model", "nai4")),)
        candidate, suffix = base, 2
        while self._name_taken(db, cache, kind, candidate.casefold(), scopes):
            ending = f" ({suffix})"
            candidate = base[:120 - len(ending)] + ending
            suffix += 1
        cache.setdefault(candidate.casefold(), []).append(
            (str(entry.get("model", "nai4")), bool(entry.get("shared")))
        )
        return {**entry, "name": candidate}

    def append_entries(self, incoming, revision=None):
        """Append a validated import document in O(incoming), not O(library).

        Only ids and names the incoming file can collide with are read; ids
        that already exist are remapped and names get the usual numeric suffix.
        Bytes are tracked incrementally so the size cap costs one addition.
        """
        presets = list(incoming.get("presets", ()))
        fragments = list(incoming.get("fragments", ()))
        self._forget_cache()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if revision is not None and self._revision(db) != revision:
                raise Conflict("其他窗口已更新预设，请重新加载后再保存")
            known = set()
            wanted = {entry["id"] for entry in presets} | {
                entry["id"] for entry in fragments
            }
            wanted = list(wanted)
            for kind in ("presets", "fragments"):
                for start in range(0, len(wanted), 900):
                    chunk = wanted[start : start + 900]
                    marks = ",".join("?" * len(chunk))
                    # kind first so the (kind, id) primary key can seek.
                    known.update(
                        row[0]
                        for row in db.execute(
                            f"SELECT id FROM preset_rows WHERE kind=? AND id IN ({marks})",
                            [kind, *chunk],
                        )
                    )
            caches = {"presets": {}, "fragments": {}}
            for kind, entries in (("presets", presets), ("fragments", fragments)):
                folded = list({str(entry.get("name", "")).casefold() for entry in entries})
                for start in range(0, len(folded), 900):
                    chunk = folded[start : start + 900]
                    marks = ",".join("?" * len(chunk))
                    for name in chunk:
                        # Names absent from the result are known to be free.
                        caches[kind].setdefault(name, [])
                    for name, model, shared in db.execute(
                        f"SELECT folded, model, shared FROM preset_rows "
                        f"INDEXED BY preset_folded WHERE kind=? AND folded IN ({marks})",
                        [kind, *chunk],
                    ):
                        caches[kind].setdefault(name, []).append((model, bool(shared)))
            total = self._stored_bytes(db)
            defaults = self._defaults(db)
            remapped = {}
            added = []
            for kind, entries in (("presets", presets), ("fragments", fragments)):
                if not entries:
                    continue
                base = 0 if kind == "presets" else FRAGMENT_BASE
                (tail,) = db.execute(
                    "SELECT MAX(position) FROM preset_rows WHERE kind=?", (kind,)
                ).fetchone()
                position = tail if tail is not None else base - 1
                batch = []
                for entry in entries:
                    identity = entry["id"]
                    if identity in known:
                        identity = uuid.uuid4().hex
                    known.add(identity)
                    item = self._free_name(
                        db, caches[kind], kind, {**entry, "id": identity}
                    )
                    if kind == "presets":
                        remapped[entry["id"]] = identity
                    position += 1
                    batch.append((item, position))
                    added.append((kind, item))
                total += self._insert_rows(db, kind, batch)
            incoming_defaults = incoming.get("defaults") or {}
            for model in MODELS:
                identity = remapped.get(incoming_defaults.get(model, ""))
                if not defaults.get(model) and identity:
                    entry = next(
                        (
                            item
                            for kind, item in added
                            if kind == "presets" and item["id"] == identity
                        ),
                        None,
                    )
                    if entry is not None and (
                        entry.get("model") == model or entry.get("shared")
                    ):
                        defaults[model] = identity
            self._guard_bytes(total)
            saved = self._bump(db, defaults, total)
            counts = {}
            for kind in ("presets", "fragments"):
                counts[kind] = db.execute(
                    "SELECT COUNT(*) FROM preset_rows INDEXED BY preset_names WHERE kind=?",
                    (kind,),
                ).fetchone()[0]
        return {
            "revision": saved,
            "presets": counts.get("presets", 0),
            "fragments": counts.get("fragments", 0),
        }

    def iter_preset_rows(self, kind, ids=None):
        """Yield one stored entry at a time in document order for streaming export."""
        wanted = None if ids is None else {str(value) for value in ids if value}
        if wanted is not None and not wanted:
            return
        with self.connect() as db:
            db.execute("BEGIN")
            if wanted is None:
                rows = db.execute(
                    "SELECT data FROM preset_rows WHERE kind=? ORDER BY position", (kind,)
                )
                for (data,) in rows:
                    yield self._parse_row(kind, data)
            else:
                rows = db.execute(
                    "SELECT id, data FROM preset_rows WHERE kind=? ORDER BY position", (kind,)
                )
                for identity, data in rows:
                    if identity in wanted:
                        yield self._parse_row(kind, data)

    def iter_gallery_rows(self, ids=None):
        """Yield gallery items whose original still exists, with its file path."""
        wanted = None if ids is None else {str(value) for value in ids if value}
        if wanted is not None and not wanted:
            return
        with self.connect() as db:
            db.execute("BEGIN")
            rows = db.execute("SELECT id, data FROM tasks ORDER BY created DESC, id DESC")
            for identity, data in rows:
                if wanted is not None and identity not in wanted:
                    continue
                try:
                    job = json.loads(data)
                except (TypeError, ValueError):
                    continue
                path = self.image_path(identity)
                if not path.is_file():
                    continue
                yield self._gallery_item(job), path

    def iter_gallery_snapshot(self, *, maximum: int, document_bytes: int):
        """Yield gallery backup indexes one at a time without retaining every row."""
        if type(maximum) is not int or maximum < 0 or type(document_bytes) is not int or document_bytes < 1:
            raise ValueError("图库备份限额无效")
        count, size = 0, 0
        with self.connect() as db:
            db.execute("BEGIN")
            for row in db.execute("SELECT id,owner,created,favorite,data FROM tasks ORDER BY id"):
                if not self.image_path(row[0]).is_file():
                    continue
                if count >= maximum:
                    raise ValueError("图库备份超过数量限制")
                index = self._gallery_stored_index(row)
                size += len(json.dumps(index, ensure_ascii=False, allow_nan=False).encode("utf-8"))
                if size > document_bytes:
                    raise ValueError("图库索引超过备份文档大小限制")
                count += 1
                yield index

    def merge_backup_presets(self, records, *, limit=None):
        """Merge backup presets row by row, preserving the legacy conflict rules."""
        if limit is None:
            limit = MAX_DOCUMENT_BYTES
        self._forget_cache()
        added = skipped = renamed = 0
        warnings = []
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            total = self._stored_bytes(db)
            caches = {"presets": {}, "fragments": {}}
            tails = {}
            for kind in ("presets", "fragments"):
                base = 0 if kind == "presets" else FRAGMENT_BASE
                (tail,) = db.execute("SELECT MAX(position) FROM preset_rows WHERE kind=?", (kind,)).fetchone()
                tails[kind] = tail if tail is not None else base - 1

            def fresh_identity():
                for _ in range(64):
                    identity = uuid.uuid4().hex
                    if db.execute("SELECT 1 FROM preset_rows WHERE id=? LIMIT 1", (identity,)).fetchone() is None:
                        return identity
                raise ValueError("预设编号生成失败，请重新导入")

            for record in records:
                if not isinstance(record, dict):
                    raise ValueError("备份预设记录需为对象")
                kind = record.get("kind", "presets")
                if kind not in ("presets", "fragments"):
                    raise ValueError("备份预设类型无效")
                entry = {key: value for key, value in record.items() if key != "kind"}
                name = str(entry.get("name", "")).strip() or "未命名"
                entry["name"] = name
                changed = False
                identity = entry.get("id")
                existing = None
                if isinstance(identity, str) and identity:
                    existing = db.execute("SELECT kind,name FROM preset_rows WHERE id=? LIMIT 1", (identity,)).fetchone()
                if existing is not None:
                    if existing[0] == kind and str(existing[1]).strip().casefold() == name.casefold():
                        skipped += 1
                        warnings.append(f"预设“{name}”已存在，已跳过")
                        continue
                    entry["id"] = fresh_identity()
                    changed = True
                    warnings.append(f"预设“{name}”的编号已被占用，导入时改用新编号")
                if not isinstance(entry.get("id"), str) or not _PRESET_ID.fullmatch(entry["id"]):
                    entry["id"] = fresh_identity()
                    changed = True
                chosen = self._free_name(db, caches[kind], kind, entry)
                if chosen["name"].casefold() != name.casefold():
                    changed = True
                    warnings.append(f"预设“{name}”重名，导入为“{chosen['name']}”")
                if changed:
                    renamed += 1
                if kind == "presets":
                    entry = asdict(Preset.parse(chosen))
                else:
                    entry = fragment_record(Fragment.parse(chosen))
                tails[kind] += 1
                total += self._insert_row(db, kind, entry, tails[kind])
                self._guard_bytes(total, limit)
                added += 1
            saved = self._bump(db, None, total) if added else self._revision(db)
        return {"revision": saved, "added": added, "skipped": skipped, "renamed": renamed,
                "warnings": tuple(warnings)}

    def restore_gallery_stream(self, records, *, transaction: sqlite3.Connection):
        """Restore gallery records one at a time and remove new files on failure."""
        allocated, mapping, written = set(), [], []
        now = time.time()
        try:
            for record, data in records:
                if not isinstance(record, GalleryImage) or not isinstance(data, (bytes, BackupBlob)):
                    raise ValueError("图库导入记录无效")
                if len(data) != record.byte_size or blob_digest(data) != record.image_digest:
                    raise ValueError("图库原图摘要或大小不一致")
                identity = record.id
                for _ in range(32):
                    if identity not in allocated and not self._gallery_original_exists(identity) and transaction.execute(
                        "SELECT 1 FROM tasks WHERE id=?", (identity,)
                    ).fetchone() is None:
                        break
                    identity = uuid.uuid4().hex
                else:
                    raise ValueError("无法分配新的图库编号")
                allocated.add(identity)
                job = record.restored_job(identity, now)
                try:
                    path = self.write_gallery_original(job["id"], read_blob(data))
                except (OSError, ValueError) as exc:
                    raise ValueError("图库原件写入失败，导入记录已回滚") from exc
                written.append(path)
                transaction.execute("INSERT INTO tasks(id,owner,created,state,favorite,data) VALUES(?,?,?,?,?,?)",
                                    self._task_row(job))
                self._index_gallery_rows(transaction, [job])
                mapping.append((record.id, identity))
        except BaseException:
            for path in written:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        return tuple(mapping)

    def import_preset_stream(self, source, *, replace=False,
                             limit=None, default_model="nai4"):
        """Import a large preset document row by row inside one transaction.

        The source is parsed incrementally; only ids and names needed for
        collision checks are retained. Any parse or validation failure rolls
        the whole transaction back, so a partial file never lands.
        """
        if limit is None:
            limit = TRANSFER_DOCUMENT_BYTES
        default_model = family(str(default_model)) if default_model is not None else None
        self._forget_cache()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            stored_defaults = self._defaults(db)
            total = self._stored_bytes(db)
            if replace:
                db.execute("DELETE FROM preset_rows")
                total = 0
            caches = {"presets": {}, "fragments": {}}
            seen_incoming = set()
            used_ids = set()
            preset_ids = set()
            remapped = {}
            names = {model: set() for model in MODELS}
            tails = {}
            for kind in ("presets", "fragments"):
                base = 0 if kind == "presets" else FRAGMENT_BASE
                (tail,) = db.execute(
                    "SELECT MAX(position) FROM preset_rows WHERE kind=?", (kind,)
                ).fetchone()
                tails[kind] = tail if tail is not None else base - 1
            batches = {"presets": [], "fragments": []}
            counts = {"presets": 0, "fragments": 0}

            def flush(kind):
                nonlocal total
                if batches[kind]:
                    total += self._insert_rows(db, kind, batches[kind])
                    batches[kind].clear()
                    self._guard_bytes(total, limit)

            def on_entry(kind, value):
                if not isinstance(value, dict):
                    raise ValueError("预设条目格式无效")
                if default_model is not None and value.get("model") is None:
                    value = {**value, "model": default_model}
                if kind == "presets":
                    entry = asdict(Preset.parse(value))
                else:
                    entry = fragment_record(Fragment.parse(value))
                original = entry["id"]
                if original in seen_incoming:
                    raise ValueError(
                        "预设 ID 重复" if kind == "presets" else "分类预设 ID 重复"
                    )
                seen_incoming.add(original)
                model = str(entry.get("model", "nai4"))
                shared = bool(entry.get("shared"))
                scopes = MODELS if shared else (model,)
                folded = str(entry.get("name", "")).casefold()
                if any(folded in names[scope] for scope in scopes):
                    raise ValueError("同模型内的预设名称不能重复")
                for scope in scopes:
                    names[scope].add(folded)
                identity = original
                if not replace:
                    clash = db.execute(
                        "SELECT 1 FROM preset_rows WHERE kind=? AND id=? "
                        "UNION ALL SELECT 1 FROM preset_rows WHERE kind=? AND id=? LIMIT 1",
                        (kind, identity, "fragments" if kind == "presets" else "presets", identity),
                    ).fetchone()
                    if clash is not None:
                        while identity in used_ids or db.execute(
                            "SELECT 1 FROM preset_rows WHERE kind=? AND id=? LIMIT 1",
                            (kind, identity),
                        ).fetchone() is not None:
                            identity = uuid.uuid4().hex
                while identity in used_ids:
                    identity = uuid.uuid4().hex
                used_ids.add(identity)
                if kind == "presets":
                    preset_ids.add(identity)
                    remapped[original] = identity
                item = self._free_name(
                    db, caches[kind], kind, {**entry, "id": identity}
                )
                tails[kind] += 1
                batches[kind].append((item, tails[kind]))
                counts[kind] += 1
                if len(batches[kind]) >= 128:
                    flush(kind)

            incoming_defaults = read_preset_document(
                source, on_entry, max_bytes=limit
            )
            flush("presets")
            flush("fragments")
            selected = {}
            for model in MODELS:
                identity = str(incoming_defaults.get(model, ""))
                builtin = f"builtin-quality-{model}"
                chosen = ""
                final = remapped.get(identity) if identity else None
                if final and final in preset_ids:
                    row = db.execute(
                        "SELECT model, shared FROM preset_rows "
                        "WHERE kind='presets' AND id=?",
                        (final,),
                    ).fetchone()
                    if row is not None and (row[0] == model or bool(row[1])):
                        chosen = final
                if replace:
                    if not chosen and identity == builtin:
                        chosen = builtin
                    selected[model] = chosen
                else:
                    selected[model] = stored_defaults.get(model, "") or chosen
            self._guard_bytes(total, limit)
            saved = self._bump(db, selected, total)
            final_counts = {}
            for kind in ("presets", "fragments"):
                final_counts[kind] = db.execute(
                    "SELECT COUNT(*) FROM preset_rows INDEXED BY preset_names WHERE kind=?",
                    (kind,),
                ).fetchone()[0]
        return {
            "revision": saved,
            "presets": final_counts.get("presets", 0),
            "fragments": final_counts.get("fragments", 0),
            "added_presets": counts["presets"],
            "added_fragments": counts["fragments"],
        }

    def save_default_preset(self, value: dict):
        """Upsert one default-only preset and select it for its model."""
        if str(value.get("id", "")).startswith("builtin-quality-"):
            raise ValueError("内置预设不能修改")
        preset = Preset.parse({**value, "default_only": True})
        entry = asdict(preset)
        self._forget_cache()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute(
                "SELECT default_only, position, length(CAST(data AS BLOB)) FROM preset_rows "
                "WHERE kind='presets' AND id=?",
                (preset.id,),
            ).fetchone()
            if current is not None and not current[0]:
                raise ValueError("只能修改默认预设")
            clash = db.execute(
                "SELECT 1 FROM preset_rows WHERE kind='presets' AND id<>? "
                "AND folded=? AND (model=? OR shared=1) LIMIT 1",
                (preset.id, preset.name.casefold(), preset.model),
            ).fetchone()
            if clash is not None:
                raise ValueError("同模型内的预设名称不能重复")
            defaults = self._defaults(db)
            total = self._stored_bytes(db)
            if current is None:
                # New entries go first so they stay visible on page one.
                (head,) = db.execute(
                    "SELECT MIN(position) FROM preset_rows WHERE kind='presets'"
                ).fetchone()
                position = (head if head is not None else 0) - 1
                old_length = 0
            else:
                position, old_length = current[1], current[2]
            total += self._insert_row(db, "presets", entry, position) - old_length
            self._guard_bytes(total)
            saved = self._bump(db, {**defaults, preset.model: preset.id}, total)
        return saved

    def set_default(self, model: str, identity: str):
        if model not in MODELS:
            raise ValueError("默认预设模型无效")
        if identity.startswith("builtin-quality-"):
            if identity != f"builtin-quality-{model}":
                raise ValueError("默认预设不存在或属于其他模型")
        elif identity:
            with self.connect() as db:
                found = db.execute(
                    "SELECT 1 FROM preset_rows WHERE kind='presets' AND id=? "
                    "AND (model=? OR shared=1)",
                    (identity, model),
                ).fetchone()
            if found is None:
                raise ValueError("默认预设不存在或属于其他模型")
        self._forget_cache()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            saved = self._bump(db, {**self._defaults(db), model: identity})
        return saved

    def delete_default_preset(self, identity: str):
        if identity.startswith("builtin-quality-"):
            raise ValueError("内置预设不能删除")
        self._forget_cache()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT model, shared, default_only, length(CAST(data AS BLOB)) "
                "FROM preset_rows WHERE kind='presets' AND id=?",
                (identity,),
            ).fetchone()
            if row is None or not row[2]:
                raise ValueError("默认预设不存在")
            entry_model, shared = row[0], bool(row[1])
            db.execute("DELETE FROM preset_rows WHERE kind='presets' AND id=?", (identity,))
            defaults = self._defaults(db)
            total = self._stored_bytes(db) - row[3]
            scopes = tuple(MODELS) if shared else (entry_model,)
            if any(defaults.get(model) == identity for model in scopes):
                fallback = ""
                if not shared:
                    remaining = db.execute(
                        "SELECT id FROM preset_rows WHERE kind='presets' AND default_only=1 "
                        "AND (model=? OR shared=1) LIMIT 1",
                        (entry_model,),
                    ).fetchone()
                    fallback = remaining[0] if remaining else ""
                for model in scopes:
                    if defaults.get(model) == identity:
                        defaults[model] = fallback
            saved = self._bump(db, defaults, total)
        return saved


    def remember_sent(self, sid: str, message_id: str, keep: int = 200):
        """Record one message we sent, keeping only the newest ``keep`` per session."""
        if not message_id:
            return
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO sent_messages VALUES (?, ?, ?)",
                (str(sid), str(message_id), time.time()),
            )
            db.execute(
                "DELETE FROM sent_messages WHERE session_id=? AND message_id NOT IN "
                "(SELECT message_id FROM sent_messages WHERE session_id=? "
                "ORDER BY created DESC LIMIT ?)",
                (str(sid), str(sid), keep),
            )

    def sent_by_us(self, sid: str, message_ids) -> bool:
        """True when any replied-to id is a message this session sent."""
        wanted = [str(value) for value in message_ids if value]
        if not wanted:
            return False
        marks = ",".join("?" for _ in wanted)
        with self.connect() as db:
            row = db.execute(
                f"SELECT 1 FROM sent_messages WHERE session_id=? AND message_id IN ({marks}) LIMIT 1",
                [str(sid), *wanted],
            ).fetchone()
        return row is not None

    def state(self, owner: str):
        with self.connect() as db:
            row = db.execute(
                "SELECT data FROM documents WHERE name=?", ("user:" + owner,)
            ).fetchone()
        return json.loads(row[0]) if row else {}

    def save_state(self, owner: str, data: dict):
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO documents VALUES (?, 0, ?)",
                ("user:" + owner, json.dumps(data, ensure_ascii=False)),
            )

    def jobs(self, owner=None):
        with self.connect() as db:
            rows = db.execute(
                "SELECT data FROM tasks"
                + (" WHERE owner=?" if owner is not None else "")
                + " ORDER BY created DESC",
                (owner,) if owner is not None else (),
            )
            return [json.loads(row[0]) for row in rows]

    def picture_job(self, value, owner=None):
        """按一次完整编号定位；兼顾历史 Unicode 编号的 casefold 规则。"""
        wanted = normalized_handle(value)
        if not wanted:
            return None
        with self.connect() as db:
            rows = db.execute(
                "SELECT id, data FROM tasks WHERE rowid IN ("
                "SELECT rowid FROM tasks WHERE id COLLATE NOCASE=? UNION ALL "
                "SELECT rowid FROM tasks WHERE length(CAST(id AS BLOB)) != length(id)) "
                "AND state='done'" + (" AND owner=?" if owner is not None else "")
                + " ORDER BY created DESC, rowid DESC",
                (wanted, owner) if owner is not None else (wanted,),
            )
            for identity, data in rows:
                if identity.casefold() == wanted and self.image_path(identity).is_file():
                    return json.loads(data)
        return None

    def find_pictures(self, owner=None, *, query="", kind="", date="", days_ago=None, limit=8):
        """SQL 先缩小范围，再按原标签权重排序；丢失原件不会被推荐。"""
        selection = PictureSearch.parse(query, kind, date, days_ago, limit)
        where, params = ["state='done'"], []
        if owner is not None:
            where.append("owner=?")
            params.append(owner)
        if selection.bounds:
            where.extend(("created>=?", "created<?"))
            params.extend(selection.bounds)
        if selection.kind:
            where.append(
                "(json_extract(data,'$.category')=? OR EXISTS ("
                "SELECT 1 FROM json_each(tasks.data,'$.fragments') AS part "
                "WHERE CASE WHEN part.type='object' THEN json_extract(part.value,'$.category') END=?))"
            )
            params.extend((selection.kind, selection.kind))
        with self.connect() as db:
            if selection.terms:
                ids = gallery_index.candidates(db, selection.terms)
                if ids is not None:
                    if not ids:
                        return []
                    where.append("id IN (SELECT value FROM json_each(?))")
                    params.append(json.dumps(sorted(ids), ensure_ascii=False))
            rows = db.execute("SELECT data FROM tasks WHERE " + " AND ".join(where)
                              + " ORDER BY created DESC, rowid DESC", params)
            return selection.rank((json.loads(data) for (data,) in rows), newest_first=True,
                                  available=lambda identity: self.image_path(identity).is_file())

    def _select_jobs(self, clauses, parameters, *, limit=None):
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        statement = "SELECT data FROM tasks" + where + " ORDER BY created DESC"
        if limit is not None:
            statement += " LIMIT ?"
            parameters = [*parameters, limit]
        with self.connect() as db:
            return [json.loads(row[0]) for row in db.execute(statement, parameters)]

    def active_jobs(self, owner=None):
        """只解析活动任务，不为执行队列读取全部历史。"""
        states = sorted(ACTIVE)
        clauses = ["state IN (" + ",".join("?" for _ in states) + ")"]
        parameters = states
        if owner is not None:
            clauses.append("owner=?")
            parameters.append(owner)
        return self._select_jobs(clauses, parameters)

    def jobs_by_batch(self, batch: str, owner=None):
        if not isinstance(batch, str):
            raise ValueError("任务批次应为字符串")
        clauses, parameters = ["json_extract(data,'$.batch')=?"], [batch]
        if owner is not None:
            clauses.append("owner=?")
            parameters.append(owner)
        return self._select_jobs(clauses, parameters)

    def stop_queued_batch(self, owner: str, batch: str) -> list[dict]:
        """只停仍在排队、且没有生成/请求证据的任务，整组写入同一事务。"""
        if not isinstance(batch, str) or not batch:
            return []
        stopped, stamp = [], time.time()
        note = "同批有一张没成功，已按设置停住排队；这一轮没有继续请求接口，可在任务页确认后重画"
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute(
                "SELECT data, favorite FROM tasks WHERE owner=? AND state='queued' "
                "AND json_extract(data,'$.batch')=?", (owner, batch),
            ).fetchall()
            for data, favorite in rows:
                job = json.loads(data)
                if job.get("generated") or job.get("request_started"):
                    continue
                request = job.get("request")
                if isinstance(request, dict):
                    request = dict(request)
                    seed = request.get("seed")
                    if type(seed) is int and seed == 0:
                        saved = job.get("seed")
                        seed = (saved if type(saved) is int and 0 < saved < 4294967296
                                else int.from_bytes(os.urandom(4), "big") or 1)
                        request["seed"] = seed
                        job.update(request=request, seed=seed, seed_frozen=True)
                job.update(
                    state="cancelled", updated=stamp, finished=stamp,
                    favorite=bool(favorite), request_started=False, stopped_before_request=True,
                    error=note, notes=list(job.get("notes") or []) + [note],
                )
                self._prepare_job(job)
                changed = db.execute(
                    "UPDATE tasks SET state='cancelled', data=? "
                    "WHERE id=? AND owner=? AND state='queued'",
                    (json.dumps(job, ensure_ascii=False), job["id"], owner),
                ).rowcount
                if changed:
                    stopped.append(job)
        return stopped

    def count_jobs(self, states, owner=None):
        """只计数指定状态，不反序列化历史请求。"""
        states = tuple(states)
        if not states:
            return 0
        where = "state IN (" + ",".join("?" for _ in states) + ")"
        parameters = list(states)
        if owner is not None:
            where += " AND owner=?"
            parameters.append(owner)
        with self.connect() as db:
            return db.execute("SELECT count(*) FROM tasks WHERE " + where, parameters).fetchone()[0]

    def recent_jobs(self, owner=None, *, limit: int = 200, states=None):
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("近期任务数量应为 1-1000 的整数")
        # 导入图库是只读历史，不进入任务页和新任务的冷却判断。
        clauses = ["coalesce(json_extract(data,'$.gallery_restore'),0)!=1"]
        if owner is not None:
            clauses.append("owner=?")
        parameters = [owner] if owner is not None else []
        if states is not None:
            states = tuple(states)
            if not states:
                return []
            clauses.append("state IN (" + ",".join("?" for _ in states) + ")")
            parameters.extend(states)
        return self._select_jobs(clauses, parameters, limit=limit)

    def latest_session_image(self, sid: str, owner: str):
        """按原用户和会话查原件编号，不解析全部历史请求。"""
        with self.connect() as db:
            rows = db.execute(
                "SELECT id FROM tasks WHERE owner=? AND json_extract(data,'$.sid')=? "
                "ORDER BY created DESC", (owner, sid),
            )
            for (identity,) in rows:
                path = self.image_path(identity)
                if path.is_file():
                    return path.read_bytes()
        return None

    def job(self, identity: str, owner: str | None = None):
        with self.connect() as db:
            row = db.execute("SELECT data FROM tasks WHERE id=?" + (" AND owner=?" if owner is not None else ""),
                             (identity, owner) if owner is not None else (identity,)).fetchone()
        return json.loads(row[0]) if row else None

    @staticmethod
    def _prepare_job(job: dict):
        """Normalise an optional ``image_metadata`` summary in place."""
        if "image_metadata" in job:
            summary = normalize_image_metadata(job.get("image_metadata"))
            if summary:
                job["image_metadata"] = summary
            else:
                job.pop("image_metadata", None)
        return job

    @staticmethod
    def _task_row(job: dict):
        return (
            job["id"],
            job["owner"],
            job["created"],
            str(job.get("state") or ""),
            1 if job.get("favorite") else 0,
            json.dumps(job, ensure_ascii=False),
        )

    def enqueue(self, payloads: list[dict], *, fragment_plan: PreparedFragments | None = None):
        now = time.time()
        jobs = [
            self._prepare_job(
                {**p, "id": uuid.uuid4().hex, "state": "queued", "created": now + n / 1000000,
                 "request_started": False, "generated": False, "unaccepted": False}
            )
            for n, p in enumerate(payloads)
        ]
        with self.connect() as db:
            if fragment_plan is not None or any(job.get("parent") for job in jobs):
                db.execute("BEGIN IMMEDIATE")
            if fragment_plan is not None:
                accept_fragments(db, fragment_plan, jobs)
            # 新任务与父任务的防重标记必须一起落库；失败就整组回滚。
            for job in jobs:
                parent = job.get("parent")
                if not parent:
                    continue
                row = db.execute("SELECT data FROM tasks WHERE id=? AND owner=?",
                                 (parent, job["owner"])).fetchone()
                if row is None:
                    raise ValueError("找不到要重画的原任务")
                original = json.loads(row[0])
                if original.get("retried_as"):
                    raise Conflict("这条任务已经重新排队，请刷新任务列表")
                if original["state"] not in {"failed", "uncertain", "cancelled"}:
                    raise Conflict("原任务状态已经变化，请刷新任务列表")
                original.update(retried_as=job["id"], updated=now)
                db.execute("UPDATE tasks SET data=? WHERE id=?",
                           (json.dumps(original, ensure_ascii=False), parent))
            db.executemany(
                "INSERT INTO tasks (id, owner, created, state, favorite, data) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [self._task_row(job) for job in jobs],
            )
            self._index_gallery_rows(db, jobs)
        return jobs

    def add_finished(self, payload: dict):
        """Insert a row that is already complete.

        Upscale finishes inside the request instead of through the worker, so
        the row is written as ``done`` up front and the worker never sees it.
        """
        now = time.time()
        job = self._prepare_job(
            {**payload, "id": uuid.uuid4().hex, "state": "done", "created": now}
        )
        with self.connect() as db:
            db.execute(
                "INSERT INTO tasks (id, owner, created, state, favorite, data) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                self._task_row(job),
            )
            self._index_gallery_rows(db, [job])
        return job

    def transition(self, job: dict, state: str | None, **updates):
        """Persist a state change without discarding concurrent row edits.

        The worker holds the row it dequeued, while the WebUI may toggle
        ``favorite`` from another thread. Writing that stale in-memory copy back
        is how a star used to disappear, so the stored row is the base here and
        only the caller's explicit updates are applied on top. The caller's dict
        is refreshed with the persisted view, including any favourite set
        meanwhile.

        state=None 只更新字段，保留库里的状态，失败备注不会覆盖同时发生的取消。
        """
        now = time.time()
        with self.connect() as db:
            row = db.execute("SELECT data FROM tasks WHERE id=?", (job["id"],)).fetchone()
            if row is None:
                job.update(updates, state=job.get("state") if state is None else state, updated=now)
                return
            stored = json.loads(row[0])
            if state is None:
                state = stored["state"]
            stored.update(updates, state=state, updated=now)
            self._prepare_job(stored)
            created = stored.get("created", job.get("created", now))
            if "favorite" in updates:
                # An explicit favourite update is rare but must win over the
                # stored value, exactly like any other transition field.
                flag = 1 if stored.get("favorite") else 0
                db.execute(
                    "UPDATE tasks SET data=json_set(?, '$.favorite', json(?)), "
                    "favorite=?, created=?, state=? WHERE id=?",
                    (
                        json.dumps(stored, ensure_ascii=False),
                        "true" if flag else "false",
                        flag,
                        created,
                        state,
                        job["id"],
                    ),
                )
            else:
                # Keep the favourite currently in the row. The worker's copy
                # may be older than a WebUI star clicked while it was queued,
                # and a plain data replace used to erase that star.
                db.execute(
                    "UPDATE tasks SET data=json_set(?, '$.favorite', json(CASE favorite WHEN 1 THEN 'true' ELSE 'false' END)), "
                    "created=?, state=? WHERE id=?",
                    (
                        json.dumps(stored, ensure_ascii=False),
                        created,
                        state,
                        job["id"],
                    ),
                )
            self._index_gallery_rows(db, [stored])
            current = db.execute(
                "SELECT favorite FROM tasks WHERE id=?", (job["id"],)
            ).fetchone()
        if current is not None:
            stored["favorite"] = bool(current[0])
        job.clear()
        job.update(stored)

    def claim_delivery(self, job):
        """一次只认领一回补发；崩溃后仍由原来的 ready/sending 状态机接管。"""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT data FROM tasks WHERE id=? AND owner=?",
                             (job["id"], job["owner"])).fetchone()
            if row is None:
                raise ValueError("找不到这条任务")
            stored = json.loads(row[0])
            if stored["state"] != "send_uncertain":
                raise Conflict("任务已经在处理，请刷新任务列表")
            stored.update(state="ready", generated=True, manual_delivery=True, updated=time.time())
            db.execute("UPDATE tasks SET state='ready', data=? WHERE id=?",
                       (json.dumps(stored, ensure_ascii=False), job["id"]))
        job.clear()
        job.update(stored)

    def claim_notice(self, identity):
        with self.connect() as db:
            return db.execute("INSERT OR IGNORE INTO notices VALUES (?)", (identity,)).rowcount == 1

    @staticmethod
    def _gallery_stored_index(row) -> dict:
        identity, owner, created, favorite, data = row
        job = json.loads(data)
        job.update(id=identity, owner=owner, created=created, favorite=bool(favorite))
        return gallery_index_record(job)

    def gallery_index(self, identity: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT id,owner,created,favorite,data FROM tasks WHERE id=?", (identity,)).fetchone()
        return self._gallery_stored_index(row) if row else None

    def gallery_snapshot(self, *, maximum: int, document_bytes: int) -> tuple[dict, ...]:
        """跨会话读取存在原件的索引；内存和记录数量按备份限额收口。"""
        if type(maximum) is not int or maximum < 0 or type(document_bytes) is not int or document_bytes < 1:
            raise ValueError("图库备份限额无效")
        result, size = [], 0
        with self.connect() as db:
            db.execute("BEGIN")
            for row in db.execute("SELECT id,owner,created,favorite,data FROM tasks ORDER BY id"):
                if not self.image_path(row[0]).is_file():
                    continue
                if len(result) >= maximum:
                    raise ValueError("图库备份超过数量限制")
                index = self._gallery_stored_index(row)
                size += len(json.dumps(index, ensure_ascii=False, allow_nan=False).encode("utf-8"))
                if size > document_bytes:
                    raise ValueError("图库索引超过备份文档大小限制")
                result.append(index)
        return tuple(result)

    def _gallery_original_exists(self, identity: str) -> bool:
        digest = hashlib.sha256(identity.encode()).hexdigest()
        folder = self.root / "images" / "originals"
        return any((folder / (digest + suffix)).exists() or (folder / (digest + suffix)).is_symlink()
                   for suffix in IMAGE_SUFFIXES)

    def write_gallery_original(self, identity: str, data: bytes) -> Path:
        """恢复只独占创建原件，不更新旧文件，不清理其它格式。"""
        if self._gallery_original_exists(identity):
            raise ValueError("图库编号已有原件，不能覆盖")
        digest = hashlib.sha256(identity.encode()).hexdigest()
        folder = self.root / "images" / "originals"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (digest + image_suffix(data))
        try:
            with path.open("xb") as target:
                target.write(data)
        except OSError as exc:
            raise ValueError("无法独占写入图库原件，旧文件没有被覆盖") from exc
        return path

    def restore_gallery(self, records: tuple[tuple[GalleryImage, bytes | BackupBlob], ...], *,
                        transaction: sqlite3.Connection) -> tuple[tuple[str, str], ...]:
        """在调用方事务内追加历史行；先完整预分配，原归属与原时间不变。"""
        allocated, prepared, mapping = set(), [], []
        now = time.time()
        for record, data in records:
            if not isinstance(record, GalleryImage) or not isinstance(data, (bytes, BackupBlob)):
                raise ValueError("图库导入记录无效")
            if len(data) != record.byte_size or blob_digest(data) != record.image_digest:
                raise ValueError("图库原图摘要或大小不一致")
            identity = record.id
            for _ in range(32):
                if identity not in allocated and not self._gallery_original_exists(identity) and transaction.execute(
                    "SELECT 1 FROM tasks WHERE id=?", (identity,)
                ).fetchone() is None:
                    break
                identity = uuid.uuid4().hex
            else:
                raise ValueError("无法分配新的图库编号")
            allocated.add(identity)
            prepared.append((record.restored_job(identity, now), data))
            mapping.append((record.id, identity))
        for job, data in prepared:
            try:
                self.write_gallery_original(job["id"], read_blob(data))
            except OSError as exc:
                raise ValueError("图库原件写入失败，导入记录已回滚") from exc
        jobs = [job for job, _ in prepared]
        transaction.executemany("INSERT INTO tasks(id,owner,created,state,favorite,data) VALUES(?,?,?,?,?,?)",
                                [self._task_row(job) for job in jobs])
        self._index_gallery_rows(transaction, jobs)
        return tuple(mapping)

    def _find_original(self, folder, digest):
        """只探测当前原件目录的三个合法文件名，不读取原图内容。"""
        for suffix in IMAGE_SUFFIXES:
            candidate = folder / (digest + suffix)
            if candidate.is_file():
                return candidate
        return None

    def image_path(self, identity: str):
        """只从当前原件目录读取 PNG、JPEG 或 WebP，不扫描其它目录。"""
        digest = self._job_digest(identity)
        folder = self.root / "images" / "originals"
        return self._find_original(folder, digest) or folder / (digest + ".png")

    def write_image(self, identity: str, data: bytes):
        """原件独立存放；同一编号更新格式时，只替换当前目录里的文件。"""
        digest = hashlib.sha256(identity.encode()).hexdigest()
        suffix = image_suffix(data)
        folder = self.root / "images" / "originals"
        path = folder / (digest + suffix)
        self.write(path, data)
        for other in IMAGE_SUFFIXES:
            if other != suffix:
                (folder / (digest + other)).unlink(missing_ok=True)
        return path

    def _remove_image(self, identity: str):
        digest = hashlib.sha256(identity.encode()).hexdigest()
        folder = self.root / "images" / "originals"
        for suffix in IMAGE_SUFFIXES:
            (folder / (digest + suffix)).unlink(missing_ok=True)
        self.image_thumbnail_path(identity).unlink(missing_ok=True)

    def purge_orphan_images(self, min_age: float = 0) -> int:
        """Delete picture files no task row can reach.

        Retention removes the row before unlinking the file, so a crash or a
        plugin reload in between leaves a picture the gallery will never show.
        Files younger than ``min_age`` are left alone so an in-flight write is
        never raced.
        """
        folder = self.root / "images" / "originals"
        if not folder.is_dir():
            return 0
        cutoff = time.time() - max(0.0, float(min_age))
        with self.connect() as db:
            known = {
                self._job_digest(identity)
                for (identity,) in db.execute("SELECT id FROM tasks")
            }
        removed = 0
        for path in folder.iterdir():
            if not path.is_file() or path.suffix not in IMAGE_SUFFIXES:
                continue
            try:
                if path.stat().st_mtime > cutoff:
                    continue
            except OSError:
                continue
            if path.stem in known:
                continue
            try:
                path.unlink()
            except OSError:
                continue
            removed += 1
        return removed

    def reference_path(self, identity: str):
        return self.root / "references" / (hashlib.sha256(identity.encode()).hexdigest() + ".png")

    def live_references(self, *, transaction=None) -> set[str]:
        """从同一快照读取任务、用户状态和素材引用，支持共用清理事务。"""
        if transaction is None:
            with self.connect() as db:
                db.execute("BEGIN")
                return self.live_references(transaction=db)
        live: set[str] = set()

        def include_fields(table, fields, arrays, *, users=False):
            # 只拼固定表名，路径绑定参数；历史大文本不返回到解释器。
            if table not in {"tasks", "documents"}:
                raise ValueError("引用来源表无效")
            where = " WHERE name LIKE 'user:%'" if users else ""
            source = ("(SELECT CASE WHEN json_valid(data) THEN data ELSE '{}' END AS body "
                      f"FROM {table}{where}) AS records")
            columns = ",".join(
                "CASE WHEN json_type(body, ?)='text' THEN json_extract(body, ?) END"
                for _ in fields
            )
            bindings = tuple(value for path in fields for value in (path, path))
            for row in transaction.execute(f"SELECT {columns} FROM {source}", bindings):
                live.update(value for value in row if isinstance(value, str) and value)
            for path in arrays:
                query = (f"SELECT part.value FROM {source}, "
                         "json_each(CASE WHEN json_type(body, ?)='array' "
                         "THEN json_extract(body, ?) ELSE '[]' END) AS part "
                         "WHERE part.type='text'")
                live.update(value for (value,) in transaction.execute(query, (path, path)) if value)

        include_fields("tasks", (
            "$.reference", "$.request.reference", "$.source_images.image",
            "$.source_images.parameters", "$.vibe", "$.source_images.vibe",
            # 局部重画把干净原图和蒙版单独存成引用，清理时同样要算存活。
            "$.mask", "$.derived_from",
        ), ("$.director", "$.source_images.director",
            # 多张风格参考存成数组；旧任务仍是单个字符串，走上面的文本分支。
            "$.vibe", "$.source_images.vibe"))
        include_fields("documents", ("$.last.reference", "$.last_assets.vibe"),
                       ("$.last_assets.director", "$.last_assets.vibe"), users=True)
        live.update(identity for (identity,) in transaction.execute("SELECT image_reference FROM image_assets"))
        live.discard("")
        return live

    def purge_orphan_references(self, min_age: float = 0) -> int:
        """清理资格判断和unlink共用写锁，不能跨越新的文件登记事务。"""
        folder = self.root / "references"
        if not folder.is_dir() or next(folder.glob("*.png"), None) is None:
            return 0
        cutoff = time.time() - max(0.0, float(min_age))
        removed = 0
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            live = {self.reference_path(identity).stem for identity in self.live_references(transaction=db)}
            for path in folder.glob("*.png"):
                if path.stem in live:
                    continue
                try:
                    if path.stat().st_mtime > cutoff:
                        continue
                except OSError:
                    continue
                try:
                    path.unlink()
                except OSError:
                    continue
                removed += 1
        return removed

    def preview_path(self, identity: str):
        return self.root / "previews" / (hashlib.sha256(identity.encode()).hexdigest() + ".png")

    def image_screen_path(self, identity: str):
        digest = hashlib.sha256(("screen-i:" + identity).encode()).hexdigest()
        return self.root / "previews" / (digest + ".jpg")

    def preview_screen_path(self, identity: str):
        digest = hashlib.sha256(("screen-p:" + identity).encode()).hexdigest()
        return self.root / "previews" / (digest + ".jpg")

    def thumbnail_path(self, identity: str):
        return self.preview_path(identity).with_suffix(".webp")

    def image_thumbnail_path(self, identity: str):
        digest = hashlib.sha256(("thumb-i:" + identity).encode()).hexdigest()
        return self.root / "previews" / (digest + ".webp")

    def forget_previews(self, identities) -> int:
        """Delete the pictures of presets that just left the library.

        Deleting rows only touches SQL, so without this a removed preset left
        its preview behind, and re-importing the same id without a picture
        showed the old one next to it.
        """
        removed = 0
        for identity in identities:
            if not identity:
                continue
            for path in (
                self.preview_path(identity),
                self.thumbnail_path(identity),
                self.preview_screen_path(identity),
            ):
                try:
                    path.unlink()
                except OSError:
                    continue
                removed += 1
        return removed

    def purge_orphan_previews(self, min_age: float = 0) -> int:
        """Delete preview files no preset row or gallery item can reach.

        ``replace_presets`` and row deletions only touch SQL, and a crash
        between a write and its unlink leaves files behind, so the folder is
        swept as well. Gallery screens share it, so their hashes stay live.
        """
        folder = self.root / "previews"
        if not folder.is_dir():
            return 0
        cutoff = time.time() - max(0.0, float(min_age))
        with self.connect() as db:
            presets = [identity for (identity,) in db.execute("SELECT id FROM preset_rows")]
            gallery = [identity for (identity,) in db.execute("SELECT id FROM tasks")]
        live: set[str] = set()
        for identity in presets:
            live.add(hashlib.sha256(identity.encode()).hexdigest())
            live.add(hashlib.sha256(("screen-p:" + identity).encode()).hexdigest())
        for identity in gallery:
            live.add(hashlib.sha256(("screen-i:" + identity).encode()).hexdigest())
            live.add(hashlib.sha256(("thumb-i:" + identity).encode()).hexdigest())
        removed = 0
        for path in folder.iterdir():
            if not path.is_file() or path.suffix not in PREVIEW_SUFFIXES:
                continue
            if path.stem in live:
                continue
            try:
                if path.stat().st_mtime > cutoff:
                    continue
            except OSError:
                continue
            try:
                path.unlink()
            except OSError:
                continue
            removed += 1
        return removed

    @staticmethod
    def write(path: Path, data: bytes):
        temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
        try:
            temporary.write_bytes(data)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def reference(self, owner: str, data: bytes, *, transaction=None):
        """文件重写与登记共用写事务；已有事务不能再次开连接抢锁。"""
        if transaction is None:
            with self.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                return self.reference(owner, data, transaction=db)
        if not transaction.in_transaction:
            raise ValueError("图片登记必须使用已开启的写事务")
        identity = hashlib.sha256(owner.encode() + data).hexdigest()
        self.write(self.reference_path(identity), data)
        return identity

    @staticmethod
    def _job_digest(identity: str):
        return hashlib.sha256(identity.encode()).hexdigest()

    def _stored_image_digests(self):
        """只扫描当前原件目录，保留 PNG、JPEG 和 WebP 的可见性。"""
        digests = set()
        folder = self.root / "images" / "originals"
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    stem, suffix = os.path.splitext(entry.name)
                    if suffix in IMAGE_SUFFIXES and entry.is_file():
                        digests.add(stem)
        except FileNotFoundError:
            pass
        return digests

    def _gallery_search_row(self, job: dict) -> tuple[str, str, str]:
        """分别存候选超集和精确展示正文，避免翻页解码不展示的任务。"""
        item = self._gallery_item(job, full_text=True)
        display = search_text(item, job)
        return str(job["id"]), index_text(item, job, display=display), display

    def _index_gallery_rows(self, db, jobs):
        """把刚写入的任务同步进可选索引；失败只记日志，绝不影响保存。"""
        try:
            rows = [
                self._gallery_search_row(job)
                for job in jobs
                if isinstance(job, dict) and job.get("id")
            ]
            if rows:
                gallery_index.remember_many(db, rows)
        except Exception as error:
            LOGGER.warning("图库索引同步失败，搜索将退回全表扫描：%s", error)
            gallery_index.invalidate(db, stale=True)

    def _backfill_gallery_index(self, db):
        """启动时小批量补齐旧任务；超出预算就留到下次启动继续。"""
        deadline = time.monotonic() + GALLERY_INDEX_BUDGET
        try:
            while True:
                rows = gallery_index.pending(db, GALLERY_INDEX_BATCH)
                if not rows:
                    gallery_index.mark_ready(db)
                    return
                entries = []
                for identity, data in rows:
                    try:
                        job = json.loads(data)
                    except (TypeError, ValueError):
                        job = {}
                    if not isinstance(job, dict):
                        job = {}
                    if not job.get("id"):
                        job["id"] = identity
                    entries.append(self._gallery_search_row({**job, "id": identity}))
                if not gallery_index.remember_many(db, entries):
                    return
                if time.monotonic() >= deadline:
                    return
        except Exception as error:
            LOGGER.warning("图库索引回填失败，搜索将退回全表扫描：%s", error)
            gallery_index.invalidate(db)

    @staticmethod
    def _gallery_item(job: dict, *, full_text=False):
        """元数据按字段优先；查询使用完整文字，返回展示时才截断。"""
        request = job.get("request")
        if not isinstance(request, dict):
            request = {}
        metadata = normalize_image_metadata(job.get("image_metadata")) or {}

        def preferred(key, default):
            value = metadata.get(key)
            return default if value is None else value

        def caption(key, default):
            value = preferred(key, default)
            return value if full_text or not isinstance(value, str) else value[:IMAGE_PROMPT_LIMIT]

        seed = metadata.get("seed")
        if seed is None:
            seed = job.get("seed")
        if seed is None:
            seed = request.get("seed")
        try:
            seed = int(seed or 0)
        except (TypeError, ValueError):
            seed = 0
        negative = preferred("negative_prompt", request.get("negative_prompt", ""))
        # Provenance for the WebUI: the picture's own UC text wins over the
        # stored request, and the detail pane tells the user which one it read.
        if metadata.get("negative_prompt") is not None:
            negative_source = "image"
        elif isinstance(negative, str) and negative.strip():
            negative_source = "request"
        else:
            negative_source = ""
        uc_preset = preferred("uc_preset", request.get("uc_preset", ""))
        if not isinstance(uc_preset, str):
            uc_preset = ""
        uc_preset = uc_preset.strip()
        # "none" is the client-side word for "no preset", not a name the
        # gallery should print next to the picture's real negative prompt.
        if uc_preset.casefold() == "none":
            uc_preset = ""
        return {
            "id": job["id"],
            "created": job.get("created", 0),
            "state": job.get("state", ""),
            "owner": job.get("owner", ""),
            "favorite": bool(job.get("favorite", False)),
            "batch": job.get("batch") if isinstance(job.get("batch"), str) else "",
            # The picture's own model string is more specific than the request
            # family ("nai4"), and the WebUI already knows how to shorten it.
            "model": preferred("model", request.get("model", "")),
            "prompt": caption("prompt", request.get("prompt", "")),
            "negative_prompt": caption("negative_prompt", request.get("negative_prompt", "")),
            "negative_source": negative_source,
            "width": preferred("width", request.get("width", 0)),
            "height": preferred("height", request.get("height", 0)),
            "seed": seed,
            "steps": preferred("steps", request.get("steps", 0)),
            "scale": preferred("scale", request.get("scale", 0)),
            "sampler": preferred("sampler", request.get("sampler", "")),
            "noise_schedule": request.get("noise_schedule", ""),
            "uc_preset": uc_preset,
            "reference": bool(request.get("reference")),
            "provider": job.get("provider", ""),
            "fallback_from": job.get("fallback_from") or "",
            "source": metadata.get("source", ""),
            "metadata_source": metadata.get("source", ""),
        }

    def gallery_items(self, owner=None, *, favorites=False, offset=0, limit=None,
                      query="", date_from="", date_to="", batch=""):
        selection = GalleryQuery(query, date_from, date_to, batch)
        return self._gallery_page(owner, favorites, offset, limit, selection, count=False)["items"]

    def _gallery_page(self, owner, favorites, offset, limit, selection, *, count):
        """一次有序扫描计数；原件存在性实时验证，只有展示行读取完整请求。"""
        offset = max(0, int(offset))
        limit = None if limit is None else max(0, int(limit))
        if limit == 0:
            return {"items": [], "total": 0, "offset": offset, "more": False}
        clauses, params = selection.sql()
        if owner is not None:
            clauses.append("t.owner=?")
            params.append(owner)
        if favorites:
            clauses.append("t.favorite=1")
        items, page, total = [], [], 0
        with self.connect() as db:
            db.execute("BEGIN")
            columns, source = "t.id, NULL, NULL", "tasks AS t"
            if selection.terms:
                candidates = gallery_index.candidates(db, selection.terms)
                if candidates is not None:
                    if not candidates:
                        return {"items": [], "total": 0, "offset": offset, "more": False}
                    clauses.append("t.id IN (SELECT value FROM json_each(?))")
                    params.append(json.dumps(sorted(candidates), ensure_ascii=False))
                if gallery_index.is_ready(db):
                    columns = "t.id, g.display, CASE WHEN g.display IS NULL THEN t.data END"
                    source += " LEFT JOIN gallery_index_rows AS g ON g.id=t.id"
                else:
                    columns = "t.id, NULL, t.data"
            where = " WHERE " + " AND ".join(clauses) if clauses else ""
            order = " ORDER BY t.created DESC, t.id DESC"
            try:
                rows = db.execute(f"SELECT {columns} FROM {source}{where}{order}", params)
            except sqlite3.OperationalError:
                if "g.display" not in columns:
                    raise
                # 可选索引结构异常，不让图库查询失效。
                fallback, fallback_params = selection.sql()
                if owner is not None:
                    fallback.append("t.owner=?")
                    fallback_params.append(owner)
                if favorites:
                    fallback.append("t.favorite=1")
                where = " WHERE " + " AND ".join(fallback) if fallback else ""
                rows = db.execute("SELECT t.id, NULL, t.data FROM tasks AS t" + where + order,
                                  fallback_params)

            def flush():
                if not page:
                    return
                wanted = [identity for identity, job in page if job is None]
                stored = {}
                if wanted:
                    stored = dict(db.execute(
                        "SELECT id,data FROM tasks WHERE id IN (SELECT value FROM json_each(?))",
                        (json.dumps(wanted, ensure_ascii=False),),
                    ))
                items.extend(self._gallery_item(job if job is not None else json.loads(stored[identity]))
                             for identity, job in page)
                page.clear()

            first = rows.fetchmany(33)
            # 少量候选直接探测，同样能发现外部删除；大集合再扫一次目录，不建陈旧缓存。
            digests = self._stored_image_digests() if len(first) == 33 else None
            originals = self.root / "images" / "originals"
            for identity, text, data in chain(first, rows):
                digest = self._job_digest(identity)
                if digests is None:
                    if self._find_original(originals, digest) is None:
                        continue
                elif digest not in digests:
                    continue
                job = None
                if selection.terms:
                    if text is None:
                        job = json.loads(data)
                        if not selection.accepts(self._gallery_item(job, full_text=True), job):
                            continue
                    elif not selection.accepts_text(text):
                        continue
                if total >= offset and (limit is None or len(items) + len(page) < limit):
                    page.append((identity, job))
                    if len(page) >= GALLERY_CHUNK:
                        flush()
                total += 1
                if not count and limit is not None and len(items) + len(page) >= limit:
                    break
            flush()
        return {"items": items, "total": total, "offset": offset,
                "more": limit is not None and offset + len(items) < total}

    def gallery(self, offset=0, limit=48, owner=None, favorites=False, *,
                query="", date_from="", date_to="", batch=""):
        limit = max(1, min(100, int(limit)))
        selection = GalleryQuery(query, date_from, date_to, batch)
        return self._gallery_page(owner, favorites, offset, limit, selection, count=True)

    def task_owned_by(self, identity, owner=None):
        """Return whether a task exists and belongs to the requested owner."""
        with self.connect() as db:
            row = db.execute("SELECT data FROM tasks WHERE id=?", (str(identity),)).fetchone()
        if row is None:
            return False
        if owner is None:
            return True
        try:
            return json.loads(row[0]).get("owner") == owner
        except (TypeError, ValueError):
            return False

    def delete_tasks(self, ids, owner=None):
        wanted = [str(value) for value in ids if value][:200]
        removed = []
        with self.connect() as db:
            for identity in wanted:
                if owner is None:
                    cursor = db.execute("DELETE FROM tasks WHERE id=?", (identity,))
                else:
                    cursor = db.execute(
                        "DELETE FROM tasks WHERE id=? AND json_extract(data, '$.owner')=?",
                        (identity, owner),
                    )
                if cursor.rowcount:
                    removed.append(identity)
            if removed:
                _forget_gallery_rows(db, removed)
        for identity in removed:
            self._remove_image(identity)
            self.image_thumbnail_path(identity).unlink(missing_ok=True)
            self.image_screen_path(identity).unlink(missing_ok=True)
        return removed

    def _remove_identity_files(self, identity):
        """Delete the stored image and its derived cache files for one task."""
        self._remove_image(identity)
        self.image_thumbnail_path(identity).unlink(missing_ok=True)
        self.image_screen_path(identity).unlink(missing_ok=True)

    def _remove_job_files(self, job):
        self._remove_identity_files(job["id"])

    @staticmethod
    def _delete_cleanup_rows(db, identities):
        """回收未收藏的普通出图，返回实际删除的编号。

        删除时再次校验收藏和恢复标记，避免快照之后的变化导致误删原图。
        """
        removed = []
        for identity in identities:
            cursor = db.execute(
                "DELETE FROM tasks WHERE id=? AND favorite=0 "
                "AND COALESCE(json_extract(data, '$.gallery_restore'), 0) != 1 "
                "AND state NOT IN (" + ",".join("?" for _ in ACTIVE) + ")",
                (identity, *ACTIVE),
            )
            if cursor.rowcount:
                removed.append(identity)
        if removed:
            _forget_gallery_rows(db, removed)
        return removed

    def enforce_image_limit(self, max_images, retention_days=0):
        """Trim stored gallery images, keeping rows and files in agreement.

        Rows are deleted in the same transaction that chooses them, then their
        files are unlinked; a crash can leave an orphan file, never a row whose
        picture is gone. Images with a retained row are therefore never
        removed, and favourites are never auto-cleaned.
        """
        max_images = int(max_images)
        retention_days = int(retention_days)
        if max_images <= 0 and retention_days <= 0:
            return 0

        active_batches = {
            (job.get("owner"), job.get("batch")) for job in self.active_jobs()
            if job.get("batch")
        }
        groups = {}
        with self.connect() as db:
            rows = db.execute(
                "SELECT id,owner,created,favorite FROM tasks "
                "WHERE COALESCE(json_extract(data, '$.gallery_restore'), 0) != 1 "
                "AND state NOT IN (" + ",".join("?" for _ in ACTIVE) + ")",
                tuple(ACTIVE),
            )
            for identity, owner, created, favorite in rows:
                if not self.image_path(identity).is_file():
                    continue
                model, batch = db.execute(
                    "SELECT json_extract(data,'$.request.model'),json_extract(data,'$.batch') "
                    "FROM tasks WHERE id=?", (identity,),
                ).fetchone()
                if (owner, batch) in active_batches:
                    continue
                job = {"id": identity, "created": created, "favorite": favorite}
                groups.setdefault(model or "", []).append(job)

        cutoff = time.time() - retention_days * 86400 if retention_days > 0 else None
        forgotten = []
        with self.connect() as db:
            for images in groups.values():
                doomed = []
                if cutoff is not None:
                    doomed.extend(
                        job
                        for job in images
                        if not job.get("favorite") and job.get("created", 0) < cutoff
                    )
                if max_images > 0:
                    expired = {job["id"] for job in doomed}
                    remaining = [job for job in images if job["id"] not in expired]
                    removable = [job for job in remaining if not job.get("favorite")]
                    removable.sort(key=lambda job: job.get("created", 0))
                    excess = max(0, len(remaining) - max_images)
                    doomed.extend(removable[:excess])
                if doomed:
                    forgotten.extend(
                        self._delete_cleanup_rows(db, [job["id"] for job in doomed])
                    )

        # Commit first, unlink second: a file is only removed after the row
        # that referenced it is gone, and a retained row never loses its file.
        for identity in forgotten:
            self._remove_identity_files(identity)
        return len(forgotten)

    def favorite_gallery_image(self, identity, favorite, owner=None):
        if type(favorite) is not bool:
            raise ValueError("收藏状态需为布尔值")
        if not self.image_path(identity).is_file():
            raise ValueError("图片不存在或已清理")
        with self.connect() as db:
            row = db.execute("SELECT data FROM tasks WHERE id=?", (identity,)).fetchone()
            if row is None:
                raise ValueError("图片不存在或已清理")
            job = json.loads(row[0])
            if owner is not None and job.get("owner") != owner:
                raise ValueError("图片不存在或已清理")
            flag = 1 if favorite else 0
            # Patch only the favourite in the stored JSON: a transition may be
            # writing other fields at the same time and must not be undone.
            cursor = db.execute(
                "UPDATE tasks SET data=json_set(data, '$.favorite', json(?)), favorite=? "
                "WHERE id=?",
                ("true" if flag else "false", flag, identity),
            )
            if not cursor.rowcount:
                raise ValueError("图片不存在或已清理")
        return favorite
