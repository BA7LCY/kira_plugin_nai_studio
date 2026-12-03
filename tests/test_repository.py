"""Storage-layer tests for gallery metadata, favourites, retention and upgrades.

The tests drive the public repository API only, so they stay valid if the
internal SQL changes.  Every test works on its own temporary root and leaves no
files behind.
"""

from __future__ import annotations

import time

import pytest
from kira_plugin_nai_studio.core.repository import Repository, normalize_image_metadata

# The repository only sniffs magic bytes, so a header plus a short body is
# enough to exercise every image path without shipping a binary fixture.
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


def request(**overrides):
    payload = {
        "prompt": "request prompt",
        "negative_prompt": "request negative",
        "width": 512,
        "height": 512,
        "steps": 20,
        "scale": 5.0,
        "sampler": "Euler a",
        "model": "nai4",
        "seed": 7,
    }
    payload.update(overrides)
    return payload


def enqueue(repo, owner="alice", **overrides):
    return repo.enqueue([{"owner": owner, "request": request(**overrides)}])[0]


def finish(repo, owner="alice", created=None, favorite=False, metadata=None, **overrides):
    """A done task whose image exists on disk."""
    job = enqueue(repo, owner, **overrides)
    updates = {}
    if created is not None:
        updates["created"] = created
    if metadata is not None:
        updates["image_metadata"] = metadata
    repo.transition(job, "done", **updates)
    repo.write(repo.image_path(job["id"]), PNG)
    if favorite:
        assert repo.favorite_gallery_image(job["id"], True, owner=owner) is True
    return job


def test_write_image_replaces_the_previous_format(tmp_path):
    """A retry that comes back as JPEG must not leave the old PNG in place.

    ``image_path`` scans the suffixes in a fixed order, so a leftover PNG would
    keep being served while the new picture sits next to it unread.
    """
    repo = Repository(tmp_path)
    job = enqueue(repo)
    png = repo.write_image(job["id"], PNG)
    assert png.suffix == ".png"
    jpeg = b"\xff\xd8\xff\xe0" + b"\x00" * 32
    written = repo.write_image(job["id"], jpeg)
    assert written.suffix == ".jpg"
    assert repo.image_path(job["id"]) == written
    assert not png.exists()


def test_metadata_is_stored_and_preferred_field_by_field(tmp_path):
    repo = Repository(tmp_path)
    job = finish(
        repo,
        metadata={
            "prompt": "metadata prompt",
            "negative": "metadata negative",
            "seed": 42,
            "steps": 28,
            "scale": 4.5,
            "sampler": "DPM++ 2M",
            "width": 832,
            "height": 1216,
            "model": "nai-diffusion-4-5-full",
            "source": "NAI",
            "ignored": "not part of the contract",
        },
    )

    item, = repo.gallery_items()
    assert item["id"] == job["id"]
    assert item["prompt"] == "metadata prompt"
    assert item["negative_prompt"] == "metadata negative"
    assert item["seed"] == 42
    assert item["steps"] == 28
    assert item["scale"] == 4.5
    assert item["sampler"] == "DPM++ 2M"
    assert item["width"] == 832
    assert item["height"] == 1216
    assert item["model"] == "nai-diffusion-4-5-full"
    assert item["source"] == "nai"
    assert item["metadata_source"] == "nai"
    # Fields the picture metadata does not own still come from the request.
    assert item["noise_schedule"] == ""
    assert item["uc_preset"] == ""
    assert item["reference"] is False

    stored = repo.jobs()[0]["image_metadata"]
    assert "ignored" not in stored
    assert stored["negative_prompt"] == "metadata negative"


def test_each_metadata_field_falls_back_to_the_request(tmp_path):
    repo = Repository(tmp_path)
    finish(repo, metadata={"prompt": "only the prompt"})

    item, = repo.gallery_items()
    assert item["prompt"] == "only the prompt"
    assert item["negative_prompt"] == "request negative"
    assert item["seed"] == 7
    assert item["steps"] == 20
    assert item["scale"] == 5.0
    assert item["sampler"] == "Euler a"
    assert item["width"] == 512
    assert item["height"] == 512
    assert item["model"] == "nai4"
    assert item["source"] == ""


def test_zero_valued_metadata_is_not_treated_as_missing(tmp_path):
    repo = Repository(tmp_path)
    finish(repo, metadata={"prompt": "", "seed": 0, "scale": 0})

    item, = repo.gallery_items()
    # An empty prompt is not usable metadata, so the request prompt wins.
    assert item["prompt"] == "request prompt"
    # Zero is a real seed and a real scale, so it must win over the request.
    assert item["seed"] == 0
    assert item["scale"] == 0.0


@pytest.mark.parametrize(
    "raw, expected",
    [
        (None, None),
        ({}, None),
        ("not a mapping", None),
        ({"prompt": "   "}, None),
        (
            {"negative": "bad", "source": "NAI", "steps": "30", "junk": 1},
            {"negative_prompt": "bad", "source": "nai"},
        ),
        (
            {"negative": "alias", "negative_prompt": "explicit"},
            {"negative_prompt": "explicit"},
        ),
        (
            {"steps": 0, "width": 0, "height": -1, "seed": True, "scale": -2},
            None,
        ),
        (
            {"steps": 12.5, "seed": 12.0, "scale": 7.1234, "source": "unknown"},
            {"seed": 12, "scale": 7.123},
        ),
    ],
)
def test_normalize_image_metadata_contract(raw, expected):
    assert normalize_image_metadata(raw) == expected


def test_transition_merges_the_stored_row_and_keeps_arbitrary_updates(tmp_path):
    repo = Repository(tmp_path)
    job = repo.enqueue([{"owner": "alice", "request": request(), "notes": ["queued"]}])[0]

    repo.transition(job, "ready", provider="nai", seed=99, extra={"kept": True})
    assert job["state"] == "ready"
    assert job["provider"] == "nai"
    assert job["seed"] == 99

    # A second call from the same (now slightly stale) dict must not drop the
    # fields written by the first one.
    repo.transition(job, "done")
    stored = repo.jobs()[0]
    assert stored["state"] == "done"
    assert stored["provider"] == "nai"
    assert stored["seed"] == 99
    assert stored["extra"] == {"kept": True}
    assert stored["notes"] == ["queued"]


def test_transition_does_not_erase_a_favourite_set_meanwhile(tmp_path):
    repo = Repository(tmp_path)
    job = repo.enqueue([{"owner": "alice", "request": request()}])[0]
    stale = dict(job)
    repo.write(repo.image_path(job["id"]), PNG)
    assert repo.favorite_gallery_image(job["id"], True) is True

    # The worker still holds the pre-favourite row; its completion must keep
    # the star that the WebUI clicked in the meantime.
    repo.transition(stale, "done", image_metadata={"prompt": "chosen prompt"})

    assert stale["favorite"] is True
    stored = repo.jobs()[0]
    assert stored["favorite"] is True
    assert stored["state"] == "done"
    item, = repo.gallery_items(favorites=True)
    assert item["id"] == job["id"]
    assert item["prompt"] == "chosen prompt"


def test_transition_can_set_favourite_explicitly(tmp_path):
    repo = Repository(tmp_path)
    job = finish(repo)

    repo.transition(job, "done", favorite=True)
    assert job["favorite"] is True
    assert repo.jobs()[0]["favorite"] is True
    assert repo.gallery(favorites=True)["total"] == 1

    repo.transition(job, "done", favorite=False)
    assert repo.jobs()[0]["favorite"] is False
    assert repo.gallery(favorites=True)["total"] == 0


def test_favourite_toggle_filter_and_restart(tmp_path):
    repo = Repository(tmp_path)
    first = finish(repo, owner="alice")
    second = finish(repo, owner="alice")

    assert repo.favorite_gallery_image(first["id"], True) is True
    assert [item["id"] for item in repo.gallery_items(favorites=True)] == [first["id"]]
    assert repo.gallery(favorites=True)["total"] == 1
    assert repo.gallery(favorites=True)["items"][0]["favorite"] is True

    reopened = Repository(tmp_path)
    assert [item["id"] for item in reopened.gallery_items(favorites=True)] == [first["id"]]
    assert reopened.gallery(favorites=True)["total"] == 1
    assert reopened.jobs()[0]["favorite"] is False
    assert next(job for job in reopened.jobs() if job["id"] == first["id"])["favorite"] is True

    assert reopened.favorite_gallery_image(first["id"], False) is False
    assert reopened.gallery_items(favorites=True) == []
    assert reopened.gallery(favorites=True)["total"] == 0
    assert second["id"] != first["id"]


def test_favourite_is_scoped_to_the_owner(tmp_path):
    repo = Repository(tmp_path)
    alice = finish(repo, owner="alice")
    bob = finish(repo, owner="bob")

    with pytest.raises(ValueError, match="不存在"):
        repo.favorite_gallery_image(bob["id"], True, owner="alice")
    with pytest.raises(ValueError, match="布尔"):
        repo.favorite_gallery_image(alice["id"], 1, owner="alice")

    assert repo.favorite_gallery_image(alice["id"], True, owner="alice") is True
    assert [item["id"] for item in repo.gallery_items("alice", favorites=True)] == [alice["id"]]
    assert repo.gallery_items("bob", favorites=True) == []


def test_expected_indexes_cover_task_and_preset_queries(tmp_path):
    repo = Repository(tmp_path)
    finish(repo, owner="alice")
    repo.add_entries(
        presets=[{"id": "preset-one", "name": "Preset One", "model": "nai4"}],
        fragments=[
            {"id": "fragment-one", "name": "Fragment One", "category": "character", "model": "nai4"}
        ],
    )
    with repo.connect() as db:
        task_indexes = {row[1] for row in db.execute("PRAGMA index_list(tasks)")}
        preset_indexes = {row[1] for row in db.execute("PRAGMA index_list(preset_rows)")}
        assert {"task_owner", "task_created", "task_state", "task_favorite"} <= task_indexes
        assert {
            "preset_names",
            "preset_category",
            "preset_counts",
            "preset_folded",
        } <= preset_indexes
        assert [row[2] for row in db.execute("PRAGMA index_info(task_owner)")] == [
            "owner",
            "created",
        ]
        assert [row[2] for row in db.execute("PRAGMA index_info(task_favorite)")] == [
            "favorite",
            "created",
        ]
        assert [row[2] for row in db.execute("PRAGMA index_info(preset_category)")] == [
            "kind",
            "category",
            "position",
            "default_only",
            "model",
            "shared",
            "favorite",
        ]

        def plan(sql, params=()):
            return " ".join(
                str(row[-1]) for row in db.execute("EXPLAIN QUERY PLAN " + sql, params)
            )

        assert "task_owner" in plan(
            "SELECT data FROM tasks WHERE owner=? ORDER BY created DESC LIMIT 48",
            ("alice",),
        )
        assert "task_favorite" in plan(
            "SELECT data FROM tasks WHERE favorite=1 ORDER BY created DESC LIMIT 48"
        )
        assert "task_state" in plan(
            "SELECT data FROM tasks WHERE state='done' ORDER BY created DESC LIMIT 48"
        )
        assert "preset_category" in plan(
            "SELECT data FROM preset_rows WHERE kind='fragments' AND category='character' "
            "ORDER BY position LIMIT 48"
        )
        assert "preset_names" in plan(
            "SELECT data FROM preset_rows WHERE kind='presets' AND default_only=0 "
            "ORDER BY position LIMIT 48"
        )


def test_gallery_pagination_matches_a_slice_of_the_full_list(tmp_path):
    repo = Repository(tmp_path)
    jobs = [finish(repo, owner="alice") for _ in range(9)]
    # Two rows have no picture; a page must skip them exactly like the full
    # read does instead of counting them as gallery entries.
    repo.image_path(jobs[2]["id"]).unlink()
    repo.image_path(jobs[6]["id"]).unlink()
    repo.favorite_gallery_image(jobs[8]["id"], True)

    full = repo.gallery_items()
    assert len(full) == 7
    for offset in range(0, 9):
        assert repo.gallery_items(offset=offset, limit=3) == full[offset : offset + 3]
    assert repo.gallery_items(limit=0) == []
    assert repo.gallery_items(offset=100, limit=3) == []

    page = repo.gallery(offset=2, limit=3)
    assert page["items"] == full[2:5]
    assert page["total"] == len(full)
    assert page["more"] is True
    assert repo.gallery(offset=6, limit=3)["more"] is False

    favourites = repo.gallery_items(favorites=True)
    assert [item["id"] for item in favourites] == [jobs[8]["id"]]
    assert repo.gallery_items(favorites=True, offset=0, limit=1) == favourites


def test_enforce_deletes_rows_and_files_together(tmp_path):
    repo = Repository(tmp_path)
    now = time.time()
    jobs = [finish(repo, created=now - index * 60) for index in range(3)]
    oldest = jobs[2]["id"]
    screen = repo.image_screen_path(oldest)
    thumbnail = repo.image_thumbnail_path(oldest)
    repo.write(screen, b"screen")
    repo.write(thumbnail, b"thumb")

    assert repo.enforce_image_limit(2) == 1
    survivors = {job["id"] for job in repo.jobs()}
    assert survivors == {jobs[0]["id"], jobs[1]["id"]}
    assert not repo.image_path(oldest).exists()
    assert not screen.exists()
    assert not thumbnail.exists()
    assert not repo.task_owned_by(oldest)
    for job in jobs[:2]:
        assert repo.image_path(job["id"]).is_file()


def test_enforce_keeps_favourites_and_never_deletes_their_files(tmp_path):
    repo = Repository(tmp_path)
    now = time.time()
    jobs = [finish(repo, created=now - index * 60) for index in range(3)]
    repo.favorite_gallery_image(jobs[2]["id"], True)

    # The favourite is older than both non-favourites, so a naive oldest-first
    # cleanup would remove it.
    assert repo.enforce_image_limit(2) == 1
    assert repo.image_path(jobs[2]["id"]).is_file()
    assert repo.task_owned_by(jobs[2]["id"])
    assert repo.gallery(favorites=True)["total"] == 1


def test_enforce_retention_uses_a_strict_cutoff(tmp_path):
    repo = Repository(tmp_path)
    now = time.time()
    expired = finish(repo, created=now - 8 * 86400)
    fresh = finish(repo, created=now - 6 * 86400)

    assert repo.enforce_image_limit(0, retention_days=7) == 1
    assert not repo.image_path(expired["id"]).exists()
    assert not repo.task_owned_by(expired["id"])
    assert repo.image_path(fresh["id"]).is_file()
    assert repo.task_owned_by(fresh["id"])


def test_enforce_ignores_active_tasks_and_zero_settings(tmp_path):
    repo = Repository(tmp_path)
    now = time.time()
    done = [finish(repo, created=now - index * 60) for index in range(2)]
    active = repo.enqueue([{"owner": "alice", "request": request()}])[0]
    repo.write(repo.image_path(active["id"]), PNG)
    assert active["state"] == "queued"

    assert repo.enforce_image_limit(1) == 1
    assert repo.image_path(active["id"]).is_file()
    assert repo.task_owned_by(active["id"])
    assert sum(repo.image_path(job["id"]).is_file() for job in done) == 1

    before = {job["id"] for job in repo.jobs()}
    assert repo.enforce_image_limit(0, retention_days=0) == 0
    assert {job["id"] for job in repo.jobs()} == before
    assert repo.image_path(active["id"]).is_file()
