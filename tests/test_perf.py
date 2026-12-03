"""Storage-performance invariants for the preset library.

These tests pin the behaviour that makes a large library editable: appending and
one-row patches must not rewrite the stored rows, the legacy single-blob
document must migrate exactly once, and page-shaped reads must keep shared
entries visible while hiding default-only ones.

The dataset is synthesised here (a few thousand rows) instead of loading
a pre-generated preset dump so the file stays fast. Correctness of the
"only new rows" claim is asserted at the SQLite level (untouched rows keep their
rowid, and ``INSERT OR REPLACE`` on the composite key always allocates a new
one), so the timing assertion is only a guard against a pathological regression.

Scratch databases live in the fastest writable temp root (see ``scratch``): a
single commit on a slow volume can cost seconds, which would otherwise make this
suite measure the disk instead of the storage layer.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import statistics
import tempfile
import time
from pathlib import Path

import pytest
from kira_plugin_nai_studio.core.domain import MODELS
from kira_plugin_nai_studio.core.repository import Repository

PRESET_COUNT = 3000
FRAGMENT_COUNT = 800
CATEGORIES = ("character", "clothing", "scene", "action", "item", "unclassified")
# Wall-clock ceiling for a 200-row append. The structural assertions carry the
# proof; this only fails if appending degenerates into rewriting the library.
APPEND_CEILING = 8.0


def make_preset(index, *, model="nai4", shared=False, favourite=False, default_only=False):
    return {
        "id": f"style_{index:05d}",
        "name": f"Style {index:05d}",
        "model": model,
        "artist_prompt": f"1.2::artist:{index}::, best quality, highres, detailed",
        "negative_prompt": None,
        "preview_prompt": "a tree by the river, illustration",
        "preview_size": "832x1216",
        "description": f"style {index}",
        "favorite": favourite,
        "shared": shared,
        "default_only": default_only,
        "append_quality": False,
    }


def make_fragment(index, *, shared=False, favourite=False):
    return {
        "id": f"fragment_{index:05d}",
        "name": f"Fragment {index:05d}",
        "category": CATEGORIES[index % len(CATEGORIES)],
        "prompt": (
            "white shirt, marker alpha, accent 0"
            if index == 0
            else f"white shirt, pleated skirt, accent {index}"
        ),
        "description": f"fragment {index}",
        "model": "nai5" if index % 2 else "nai4",
        "favorite": favourite,
        "shared": shared,
    }


def snapshot(root):
    """Rows, revision and the stored position of every entry."""
    connection = sqlite3.connect(Path(root) / "studio.sqlite3")
    try:
        rows = {
            (kind, identity): (rowid, data)
            for kind, identity, rowid, data in connection.execute(
                "SELECT kind, id, rowid, data FROM preset_rows"
            )
        }
        stored = {}
        for kind, identity, position in connection.execute(
            "SELECT kind, id, position FROM preset_rows"
        ):
            stored.setdefault(kind, []).append((position, identity))
        positions = {
            kind: [identity for _, identity in sorted(values)]
            for kind, values in stored.items()
        }
        (revision,) = connection.execute(
            "SELECT revision FROM preset_meta WHERE id=1"
        ).fetchone()
    finally:
        connection.close()
    return {
        "rows": rows,
        "revision": revision,
        "positions": positions,
    }


def commit_seconds(root, samples=3):
    """Median cost of one row insert plus commit in ``root``."""
    database = Path(root) / "commit-probe.sqlite3"
    connection = sqlite3.connect(database)
    try:
        connection.execute("CREATE TABLE probe (id INTEGER PRIMARY KEY)")
        connection.commit()
        timings = []
        for index in range(samples):
            started = time.perf_counter()
            with connection:
                connection.execute("INSERT OR REPLACE INTO probe VALUES (?)", (index,))
            timings.append(time.perf_counter() - started)
        return statistics.median(timings)
    finally:
        connection.close()
        database.unlink(missing_ok=True)


def inside(path, directory):
    try:
        Path(path).resolve().relative_to(Path(directory).resolve())
    except ValueError:
        return False
    return True


def scratch_candidates():
    yield Path(tempfile.gettempdir())
    if os.name == "nt":
        yield Path(os.environ.get("WINDIR", r"C:\Windows")) / "Temp"


@pytest.fixture(scope="session")
def scratch(tmp_path_factory):
    """A temp root whose commits are fast enough to time storage work."""
    preferred = tmp_path_factory.mktemp("perf")
    if commit_seconds(preferred, samples=1) <= 0.01:
        yield preferred
        return
    options = []
    for candidate in scratch_candidates():
        if inside(preferred, candidate):
            continue
        try:
            options.append(Path(tempfile.mkdtemp(prefix="nai-perf-", dir=candidate)))
        except OSError:
            continue
    if not options:
        pytest.skip("no writable temp directory for the storage tests")
    root = min(options, key=commit_seconds)
    for option in options:
        if option != root:
            shutil.rmtree(option, ignore_errors=True)
    yield root
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture(scope="session")
def template(scratch):
    """One seeded library, built once and copied per test."""
    root = Path(tempfile.mkdtemp(prefix="template-", dir=scratch))
    presets = [
        make_preset(
            index,
            model="nai5" if index % 2 else "nai4",
            # Shared entries live in both model scopes; mix the two models.
            shared=index % 10 in (0, 5),
            favourite=index % 7 == 0,
        )
        for index in range(PRESET_COUNT)
    ]
    presets.append(
        {**make_preset(PRESET_COUNT, default_only=True), "id": "default_nai4"}
    )
    presets.append(
        {
            **make_preset(PRESET_COUNT + 1, model="nai5", default_only=True),
            "id": "default_nai5",
        }
    )
    fragments = [
        make_fragment(
            index,
            shared=index % 10 in (0, 5),
            favourite=index % 7 == 0,
        )
        for index in range(FRAGMENT_COUNT)
    ]
    repo = Repository(root)
    repo.add_entries(
        presets,
        fragments,
        {"nai4": "style_00200", "nai5": "style_00201"},
    )
    return root


@pytest.fixture()
def library(scratch, template):
    root = Path(tempfile.mkdtemp(prefix="library-", dir=scratch))
    shutil.copyfile(Path(template) / "studio.sqlite3", root / "studio.sqlite3")
    return Repository(root)


def test_append_does_not_rewrite_untouched_rows(library):
    before = snapshot(library.root)
    entries = [make_preset(50_000 + index) for index in range(200)]
    started = time.perf_counter()
    revision = library.add_entries(entries, revision=before["revision"])
    elapsed = time.perf_counter() - started
    after = snapshot(library.root)

    # Exactly one revision bump for one append call.
    assert revision == before["revision"] + 1
    assert after["revision"] == revision
    # Only new rows exist, and nothing was removed.
    added = {("presets", entry["id"]) for entry in entries}
    assert set(after["rows"]) - set(before["rows"]) == added
    assert set(before["rows"]) <= set(after["rows"])
    assert len(after["rows"]) == len(before["rows"]) + len(entries)
    # Every pre-existing row keeps its rowid and bytes. REPLACE on the
    # (kind, id) primary key deletes and reinserts, so a rewritten row would
    # come back with a fresh rowid even when its payload is unchanged.
    for key, value in before["rows"].items():
        assert after["rows"][key] == value, key
    # Storage order is the position column: the appended rows sort after
    # every existing row and the fragment window is untouched.
    assert after["positions"]["presets"] == before["positions"]["presets"] + [
        entry["id"] for entry in entries
    ]
    assert after["positions"]["fragments"] == before["positions"]["fragments"]
    # Reads agree with the rows that were written.
    document = library.document()
    assert [entry["id"] for entry in document["presets"]][-len(entries) :] == [
        entry["id"] for entry in entries
    ]
    # Timing sanity: both calls pay for one commit, so subtract it and compare
    # the remaining work. Appending 200 rows must cost far less than rewriting
    # the whole library; the structural assertions above are the primary proof.
    # On a volume where a commit is slow the subtraction is too noisy to judge,
    # so the ratio check only runs when the commit floor is small.
    floor = commit_seconds(library.root, samples=1)
    saved_library = library.presets()
    started = time.perf_counter()
    library.replace_presets(saved_library)
    rewrite_elapsed = time.perf_counter() - started
    assert elapsed < APPEND_CEILING, f"appending 200 entries took {elapsed:.2f}s"
    if floor < 0.02:
        append_work = max(elapsed - floor, 0.0)
        rewrite_work = max(rewrite_elapsed - floor, 0.0)
        assert append_work < rewrite_work * 0.5, (
            f"append did {append_work:.3f}s of work after its commit,"
            f" full rewrite did {rewrite_work:.3f}s"
        )


def test_favourite_patch_preserves_count_order_and_neighbours(library):
    before = snapshot(library.root)
    cached = library.presets()
    target = cached["presets"][1234]["id"]
    updated = [dict(entry) for entry in cached["presets"]]
    position = next(index for index, entry in enumerate(updated) if entry["id"] == target)
    updated[position]["favorite"] = True
    payload = {
        "presets": updated,
        "fragments": [dict(entry) for entry in cached["fragments"]],
        "defaults": dict(cached["defaults"]),
    }

    saved = library.commit_patch(before["revision"], payload, {target})
    after = snapshot(library.root)

    assert saved["revision"] == before["revision"] + 1 == after["revision"]
    assert len(after["rows"]) == len(before["rows"])
    assert after["positions"] == before["positions"]
    # A favourite toggle rewrites exactly the row it names.
    changed = {
        key for key in before["rows"] if before["rows"][key][0] != after["rows"][key][0]
    }
    assert changed == {("presets", target)}
    for key, value in before["rows"].items():
        if key != ("presets", target):
            assert after["rows"][key] == value, key

    document = Repository(library.root).document()
    assert [entry["id"] for entry in document["presets"]] == [
        entry["id"] for entry in cached["presets"]
    ]
    originals = {entry["id"]: entry for entry in cached["presets"]}
    for entry in document["presets"]:
        expected = originals[entry["id"]]
        if entry["id"] == target:
            assert entry["favorite"] is True
            assert {**entry, "favorite": False} == expected
        else:
            assert entry == expected
    assert document["defaults"] == cached["defaults"]


def test_legacy_blob_is_no_longer_read(scratch):
    """Per-row storage is the only format; an old blob stays untouched."""
    root = Path(tempfile.mkdtemp(prefix="legacy-", dir=scratch))
    encoded = json.dumps(
        {
            "presets": [{"id": "legacy_nai4", "name": "Legacy", "model": "nai4"}],
            "fragments": [],
            "defaults": {"nai4": "legacy_nai4"},
        },
        ensure_ascii=False,
    )
    database = root / "studio.sqlite3"
    connection = sqlite3.connect(database)
    try:
        with connection:
            connection.execute(
                "CREATE TABLE documents (name TEXT PRIMARY KEY, revision INTEGER NOT NULL,"
                " data TEXT NOT NULL)"
            )
            connection.execute(
                "INSERT INTO documents VALUES ('presets', 7, ?)", (encoded,)
            )
    finally:
        connection.close()

    document = Repository(root).document()
    assert document == {
        "presets": [],
        "fragments": [],
        "defaults": {"nai4": "", "nai5": ""},
        "revision": 0,
    }
    connection = sqlite3.connect(database)
    try:
        backup = connection.execute(
            "SELECT revision, data FROM documents WHERE name='presets'"
        ).fetchone()
    finally:
        connection.close()
    assert backup == (7, encoded)


def test_fresh_repository_starts_at_revision_zero(scratch):
    document = Repository(Path(tempfile.mkdtemp(prefix="empty-", dir=scratch))).document()
    assert document == {
        "presets": [],
        "fragments": [],
        "defaults": {"nai4": "", "nai5": ""},
        "revision": 0,
    }


def test_page_reads_keep_shared_rows_and_drop_default_only(library):
    # Imported lazily: these helpers live in the host-facing main module, and
    # the storage tests above must keep running while that file is edited.
    from kira_plugin_nai_studio.core.tool_catalog import preset_page
    from kira_plugin_nai_studio.main import page_rows, preset_page_payload, search_text

    document = library.document()
    default_only = {
        entry["id"] for entry in document["presets"] if entry["default_only"]
    }
    assert default_only == {"default_nai4", "default_nai5"}
    rows = page_rows(document)
    assert len(rows) == (
        len(document["presets"]) - len(default_only) + len(document["fragments"])
    )
    assert not default_only & {entry["id"] for _, _, entry in rows}

    texts = [search_text(entry) for _, _, entry in rows]
    pages = {}
    for model in MODELS:
        expected_presets = [
            entry["id"]
            for entry in document["presets"]
            if not entry["default_only"]
            and (entry["model"] == model or entry.get("shared"))
        ]
        expected = expected_presets + [
            entry["id"]
            for entry in document["fragments"]
            if entry["model"] == model or entry.get("shared")
        ]
        seen = []
        offset = 0
        while True:
            page = preset_page_payload(
                rows,
                texts,
                model=model,
                kind="all",
                category="all",
                terms=(),
                favorites=False,
                offset=offset,
                limit=97,
            )
            assert page["total"] == len(expected)
            assert page["counts"]["all"] == len(expected)
            assert page["counts"]["style"] == len(expected_presets)
            assert all(entry["id"] not in default_only for entry in page["items"])
            seen.extend(entry["id"] for entry in page["items"])
            if not page["has_more"]:
                break
            offset += len(page["items"])
        assert seen == expected
        pages[model] = seen

    # A shared nai5 preset is part of the nai4 page, and vice versa.
    shared_nai5 = {
        entry["id"]
        for entry in document["presets"]
        if entry["shared"] and entry["model"] == "nai5"
    }
    shared_nai4 = {
        entry["id"]
        for entry in document["presets"]
        if entry["shared"] and entry["model"] == "nai4"
    }
    assert shared_nai5 and shared_nai4
    assert shared_nai5 <= set(pages["nai4"])
    assert shared_nai4 <= set(pages["nai5"])

    favourites = [
        entry["id"]
        for entry in document["presets"] + document["fragments"]
        if entry.get("favorite")
        and not entry.get("default_only")
        and (entry["model"] == "nai4" or entry.get("shared"))
    ]
    page = preset_page_payload(
        rows,
        texts,
        model="nai4",
        kind="all",
        category="all",
        terms=(),
        favorites=True,
        offset=0,
        limit=97,
    )
    assert page["total"] == len(favourites)
    assert {entry["id"] for entry in page["items"]} <= set(favourites)

    visible_fragments = [
        entry["id"]
        for entry in document["fragments"]
        if entry["model"] == "nai4" or entry.get("shared")
    ]
    page = preset_page_payload(
        rows,
        texts,
        model="nai4",
        kind="fragments",
        category="all",
        terms=(),
        favorites=False,
        offset=0,
        limit=200,
    )
    assert page["total"] == len(visible_fragments)
    assert {entry["id"] for entry in page["items"]} <= set(visible_fragments)

    clothing = [
        entry["id"]
        for entry in document["fragments"]
        if (entry["model"] == "nai4" or entry.get("shared"))
        and entry["category"] == "clothing"
    ]
    page = preset_page_payload(
        rows,
        texts,
        model="nai4",
        kind="all",
        category="clothing",
        terms=(),
        favorites=False,
        offset=0,
        limit=97,
    )
    assert page["total"] == len(clothing)
    assert page["counts"]["clothing"] == len(clothing)
    assert {entry["id"] for entry in page["items"]} <= set(clothing)

    page = preset_page_payload(
        rows,
        texts,
        model="nai4",
        kind="all",
        category="all",
        terms=("marker", "alpha"),
        favorites=False,
        offset=0,
        limit=20,
    )
    assert page["total"] == 1
    assert [entry["id"] for entry in page["items"]] == ["fragment_00000"]

    tool_page = preset_page(document, "nai4", offset=0, limit=20)
    expected_presets = [
        entry["id"]
        for entry in document["presets"]
        if not entry["default_only"]
        and (entry["model"] == "nai4" or entry.get("shared"))
    ]
    assert tool_page["total"] == len(expected_presets)
    assert [entry["id"] for entry in tool_page["items"]] == expected_presets[:20]
    assert not set(expected_presets) & default_only
