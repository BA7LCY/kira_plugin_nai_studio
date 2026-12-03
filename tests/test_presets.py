"""Large-library latency checks for the storage queries the WebUI uses.

The fixture seeds one database with the shape of a real installation: 20,000
presets, 1,000 fragments and 5,000 finished gallery rows.  Each page-shaped
query is warmed once and then measured three times; the fastest run is compared
against a generous wall-clock ceiling.  The point is to catch a query that
silently fell back to parsing the whole library, not to benchmark a machine.
"""

from __future__ import annotations

import statistics
import time

import pytest
from kira_plugin_nai_studio.core.repository import Repository

PRESET_COUNT = 20_000
FRAGMENT_COUNT = 1_000
GALLERY_COUNT = 5_000
OWNERS = 8
CATEGORIES = ("character", "clothing", "scene", "action", "item", "unclassified")
CEILING_SECONDS = 0.150
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


def make_preset(index):
    return {
        "id": f"style_{index:05d}",
        "name": f"Style {index:05d}",
        "model": "nai5" if index % 2 else "nai4",
        "artist_prompt": f"1.2::artist:{index}::, best quality, highres, detailed",
        "negative_prompt": "lowres, bad anatomy" if index % 3 else "",
        "preview_prompt": f"a tree by the river number {index}",
        "preview_size": "832x1216",
        "description": f"style {index}",
        "favorite": index % 11 == 0,
        "shared": index % 10 == 0,
        "default_only": False,
        "append_quality": False,
    }


def make_fragment(index):
    return {
        "id": f"fragment_{index:05d}",
        "name": f"Fragment {index:05d}",
        "category": CATEGORIES[index % len(CATEGORIES)],
        "prompt": f"accent {index}, white shirt, pleated skirt",
        "description": f"fragment {index}",
        "model": "nai5" if index % 2 else "nai4",
        "favorite": index % 7 == 0,
        "shared": index % 10 == 0,
    }


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    root = tmp_path_factory.mktemp("large-library")
    repo = Repository(root)
    presets = [make_preset(index) for index in range(PRESET_COUNT)]
    fragments = [make_fragment(index) for index in range(FRAGMENT_COUNT)]
    repo.add_entries(
        presets,
        fragments,
        {"nai4": "style_00000", "nai5": "style_00001"},
    )

    payloads = [
        {
            "owner": f"owner-{index % OWNERS}",
            "request": {
                "prompt": f"gallery prompt {index}",
                "negative_prompt": "lowres",
                "model": "nai4" if index % 2 else "nai5",
                "width": 512,
                "height": 512,
                "seed": index,
            },
            "image_metadata": {
                "prompt": f"gallery prompt {index}",
                "negative": "lowres",
                "seed": index,
                "steps": 28,
                "scale": 5.0,
                "sampler": "Euler a",
                "width": 512,
                "height": 512,
                "source": "nai",
            },
        }
        for index in range(GALLERY_COUNT)
    ]
    jobs = repo.enqueue(payloads)
    # One bulk statement instead of 5,000 worker transitions: the fixture is
    # about read latency, and state does not affect gallery membership.
    with repo.connect() as db:
        db.execute("UPDATE tasks SET state='done', data=json_set(data, '$.state', 'done')")
        favourite = [job["id"] for index, job in enumerate(jobs) if index % 7 == 0]
        for start in range(0, len(favourite), 900):
            chunk = favourite[start : start + 900]
            marks = ",".join("?" * len(chunk))
            db.execute(
                f"UPDATE tasks SET favorite=1, "
                f"data=json_set(data, '$.favorite', json('true')) "
                f"WHERE id IN ({marks})",
                chunk,
            )
    for job in jobs:
        repo.write(repo.image_path(job["id"]), PNG)
    return repo


def test_large_library_queries_stay_fast(library):
    repo = library
    timings = {}

    def timed(name, call):
        call()  # warm the page cache and any lazily created SQLite structures
        samples = []
        for _ in range(3):
            started = time.perf_counter()
            result = call()
            samples.append(time.perf_counter() - started)
        timings[name] = min(samples)
        return result

    gallery = timed("gallery page", lambda: repo.gallery(limit=48))
    assert gallery["total"] == GALLERY_COUNT
    assert len(gallery["items"]) == 48
    assert gallery["items"][0]["prompt"] == f"gallery prompt {GALLERY_COUNT - 1}"

    owner = timed("gallery owner", lambda: repo.gallery(limit=48, owner="owner-3"))
    assert owner["total"] == GALLERY_COUNT // OWNERS

    favourites = timed(
        "gallery favourites", lambda: repo.gallery(limit=48, favorites=True)
    )
    assert favourites["total"] == (GALLERY_COUNT + 6) // 7

    offset = timed(
        "gallery offset", lambda: repo.gallery(offset=2400, limit=48)
    )
    assert len(offset["items"]) == 48

    page = timed(
        "preset page",
        lambda: repo.page("presets", "all", "nai4", (), False, 0, 48),
    )
    assert page["total"] == PRESET_COUNT // 2

    style = timed(
        "preset style page",
        lambda: repo.page("presets", "style", "nai4", (), False, 0, 48),
    )
    assert style["total"] == PRESET_COUNT // 2

    searched = timed(
        "preset search",
        lambda: repo.page("presets", "all", "nai4", ("style 1999",), False, 0, 48),
    )
    assert searched["total"] == 5

    category = timed(
        "fragment category",
        lambda: repo.page("fragments", "character", "nai4", (), False, 0, 48),
    )
    assert category["total"] == (FRAGMENT_COUNT + len(CATEGORIES) - 1) // len(CATEGORIES)

    whole = timed(
        "whole library page",
        lambda: repo.page("all", "all", "nai5", (), False, 0, 48),
    )
    # nai5 rows plus the shared rows that every model can see.
    assert whole["total"] == 12_600

    entry = timed("entry by id", lambda: repo.entry("style_19999"))
    assert entry is not None and entry["item"]["id"] == "style_19999"

    found = timed(
        "find preset by name", lambda: repo.find_preset("nai5", "Style 19999")
    )
    assert found is not None and found["id"] == "style_19999"

    names = timed("all names", repo.all_names)
    assert len(names) == PRESET_COUNT + FRAGMENT_COUNT

    rows = timed(
        "rows by ids",
        lambda: repo.rows_by_ids(
            "presets", ["style_00000", "style_01000", "style_19999"]
        ),
    )
    assert len(rows) == 3

    report = ", ".join(
        f"{name}={seconds * 1000:.1f}ms" for name, seconds in timings.items()
    )
    print(f"large-library timings: {report}")

    slow = {
        name: seconds for name, seconds in timings.items() if seconds > CEILING_SECONDS
    }
    assert not slow, (
        "queries over the 150 ms ceiling: "
        + ", ".join(f"{name}={seconds * 1000:.1f}ms" for name, seconds in slow.items())
    )
    assert statistics.median(timings.values()) < CEILING_SECONDS / 3


def test_large_library_uses_the_intended_indexes(library):
    with library.connect() as db:
        def plan(sql, params=()):
            return " ".join(
                str(row[-1]) for row in db.execute("EXPLAIN QUERY PLAN " + sql, params)
            )

        assert "task_owner" in plan(
            "SELECT data FROM tasks WHERE owner=? ORDER BY created DESC LIMIT 48",
            ("owner-3",),
        )
        assert "task_favorite" in plan(
            "SELECT data FROM tasks WHERE favorite=1 ORDER BY created DESC LIMIT 48"
        )
        assert "preset_category" in plan(
            "SELECT data FROM preset_rows WHERE kind='fragments' AND category='character' "
            "ORDER BY position LIMIT 48"
        )
        assert "preset_names" in plan(
            "SELECT data FROM preset_rows WHERE kind='presets' AND default_only=0 "
            "ORDER BY position LIMIT 48"
        )
