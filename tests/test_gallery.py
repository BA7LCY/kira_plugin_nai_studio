"""Gallery-facing repository tests: metadata-first rows, favourites, paging.

The WebUI reads the gallery through two repository shapes: ``gallery`` for a
page and ``gallery_items`` for the export path.  Both have to agree about which
rows still have a picture, which metadata wins, and whether a star survives a
restart.
"""

from __future__ import annotations

import io
import json
import struct
import zlib

from kira_plugin_nai_studio.core.metadata import read as read_metadata
from kira_plugin_nai_studio.core.repository import Repository
from PIL import Image

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
# The comment the official API writes into a finished PNG.  ``uc`` is where
# the negative prompt lives; there is no preset name anywhere in the picture.
NAI_COMMENT = {
    "prompt": "1girl, solo, a tree",
    "uc": "lowres, bad hands",
    "steps": 28,
    "scale": 5,
    "seed": 123456789,
    "width": 832,
    "height": 1216,
    "sampler": "k_euler",
    "model": "nai-diffusion-4-5-full",
}


def png_chunk(kind, body):
    crc = zlib.crc32(kind + body) & 0xFFFFFFFF
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)


def png_with_comment(payload):
    """A real PNG with one NAI ``Comment`` tEXt chunk inserted before IEND."""
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), "#224466").save(buffer, "PNG")
    raw = buffer.getvalue()
    index = raw.rindex(b"IEND") - 4
    chunk = png_chunk(b"tEXt", b"Comment\x00" + json.dumps(payload).encode("utf-8"))
    return raw[:index] + chunk + raw[index:]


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


def finish(repo, owner="alice", created=None, metadata=None, **overrides):
    job = repo.enqueue([{"owner": owner, "request": request(**overrides)}])[0]
    updates = {}
    if created is not None:
        updates["created"] = created
    if metadata is not None:
        updates["image_metadata"] = metadata
    repo.transition(job, "done", **updates)
    repo.write(repo.image_path(job["id"]), PNG)
    return job


def test_purge_removes_pictures_without_a_task_row(tmp_path):
    repo = Repository(tmp_path)
    job = finish(repo)
    folder = tmp_path / "images" / "originals"
    extra = folder / ("0" * 64 + ".png")
    extra.write_bytes(PNG)

    assert repo.purge_orphan_images() == 1
    assert not extra.exists()
    assert repo.image_path(job["id"]).is_file()


def test_purge_leaves_a_fresh_orphan_alone(tmp_path):
    repo = Repository(tmp_path)
    extra = tmp_path / "images" / "originals" / ("1" * 64 + ".png")
    extra.write_bytes(PNG)

    assert repo.purge_orphan_images(min_age=3600) == 0
    assert extra.exists()


def test_purge_references_keeps_the_pictures_a_job_points_at(tmp_path):
    repo = Repository(tmp_path)
    digest = repo.reference("alice", PNG)
    repo.enqueue([{"owner": "alice", "request": request(), "reference": digest}])
    orphan = tmp_path / "references" / ("e" * 64 + ".png")
    orphan.write_bytes(PNG)

    assert repo.purge_orphan_references() == 1
    assert not orphan.exists()
    assert repo.reference_path(digest).is_file()


def test_purge_references_drops_pictures_after_their_job_is_deleted(tmp_path):
    repo = Repository(tmp_path)
    digest = repo.reference("alice", PNG)
    job = repo.enqueue(
        [{"owner": "alice", "request": request(), "reference": digest}]
    )[0]
    repo.delete_tasks([job["id"]])

    assert repo.purge_orphan_references() == 1
    assert not repo.reference_path(digest).is_file()


def test_purge_references_leaves_a_fresh_orphan_alone(tmp_path):
    repo = Repository(tmp_path)
    extra = tmp_path / "references" / ("f" * 64 + ".png")
    extra.write_bytes(PNG)

    assert repo.purge_orphan_references(min_age=3600) == 0
    assert extra.exists()


def test_gallery_page_uses_image_metadata_before_the_request(tmp_path):
    repo = Repository(tmp_path)
    finish(
        repo,
        metadata={
            "prompt": "the prompt that made the picture",
            "negative": "the negative that made the picture",
            "seed": 1234,
            "steps": 32,
            "scale": 6.5,
            "sampler": "DPM++ 2M Karras",
            "width": 1024,
            "height": 1536,
            "model": "nai-diffusion-4-5-full",
            "source": "nai",
        },
    )

    page = repo.gallery()
    assert page["total"] == 1
    item = page["items"][0]
    assert item["prompt"] == "the prompt that made the picture"
    assert item["negative_prompt"] == "the negative that made the picture"
    assert item["seed"] == 1234
    assert item["steps"] == 32
    assert item["scale"] == 6.5
    assert item["sampler"] == "DPM++ 2M Karras"
    assert item["width"] == 1024
    assert item["height"] == 1536
    assert item["model"] == "nai-diffusion-4-5-full"
    assert item["source"] == "nai"


def test_gallery_prefers_the_preset_name_from_the_picture(tmp_path):
    repo = Repository(tmp_path)
    finish(
        repo,
        uc_preset="none",
        metadata={
            "negative": "the negative that made the picture",
            "uc_preset": "服装022",
            "source": "nai",
        },
    )

    item = repo.gallery()["items"][0]
    assert item["negative_prompt"] == "the negative that made the picture"
    assert item["negative_source"] == "image"
    assert item["uc_preset"] == "服装022"


def test_gallery_page_falls_back_to_the_request_for_missing_fields(tmp_path):
    repo = Repository(tmp_path)
    finish(repo, metadata={"prompt": "metadata prompt"})

    item = repo.gallery()["items"][0]
    assert item["prompt"] == "metadata prompt"
    assert item["negative_prompt"] == "request negative"
    assert item["seed"] == 7
    assert item["steps"] == 20
    assert item["scale"] == 5.0
    assert item["sampler"] == "Euler a"
    assert item["width"] == 512
    assert item["height"] == 512
    assert item["model"] == "nai4"
    assert item["source"] == ""


def test_gallery_page_skips_missing_images_across_sql_windows(tmp_path):
    repo = Repository(tmp_path)
    jobs = repo.enqueue(
        [{"owner": "alice", "request": request()} for _ in range(300)]
    )
    # Mark the batch done in one statement; gallery membership only depends on
    # the image file, and this keeps the fixture cheap.
    with repo.connect() as db:
        db.execute(
            "UPDATE tasks SET state='done', data=json_set(data, '$.state', 'done')"
        )
    # Only the oldest 21 rows have a file.  A page therefore has to read past
    # the first 256-row window, where no candidate matches.
    for job in jobs[:21]:
        repo.write(repo.image_path(job["id"]), PNG)

    assert repo.gallery(limit=10)["total"] == 21
    first = repo.gallery(limit=10)
    expected = [job["id"] for job in reversed(jobs[:21])][:10]
    assert [item["id"] for item in first["items"]] == expected
    assert first["more"] is True

    rest = repo.gallery(offset=15, limit=10)
    assert [item["id"] for item in rest["items"]] == [
        job["id"] for job in reversed(jobs[:6])
    ]
    assert len(rest["items"]) == 6
    assert rest["more"] is False

    assert repo.gallery(offset=21, limit=10)["items"] == []


def test_gallery_page_prefers_newest_and_respects_offset(tmp_path):
    repo = Repository(tmp_path)
    jobs = [finish(repo) for _ in range(5)]

    page = repo.gallery(offset=1, limit=2)
    assert [item["id"] for item in page["items"]] == [
        jobs[3]["id"],
        jobs[2]["id"],
    ]
    assert page["total"] == 5
    assert page["offset"] == 1
    assert page["more"] is True

    assert [item["id"] for item in repo.gallery(offset=4, limit=10)["items"]] == [
        jobs[0]["id"]
    ]
    assert repo.gallery(offset=4, limit=10)["more"] is False
    assert repo.gallery_items() == [repo.gallery(offset=index, limit=1)["items"][0] for index in range(5)]


def test_gallery_page_favourite_filter_and_restart(tmp_path):
    repo = Repository(tmp_path)
    first = finish(repo)
    second = finish(repo)
    repo.favorite_gallery_image(first["id"], True)

    page = repo.gallery(favorites=True)
    assert page["total"] == 1
    assert [item["id"] for item in page["items"]] == [first["id"]]
    assert page["items"][0]["favorite"] is True
    assert [item["id"] for item in repo.gallery()["items"]] == [second["id"], first["id"]]

    reopened = Repository(tmp_path)
    assert [item["id"] for item in reopened.gallery(favorites=True)["items"]] == [
        first["id"]
    ]
    assert reopened.gallery(favorites=True)["total"] == 1
    assert reopened.favorite_gallery_image(first["id"], False) is False
    assert reopened.gallery(favorites=True)["total"] == 0
    assert reopened.gallery()["total"] == 2


def test_gallery_owner_and_favourite_filters_combine(tmp_path):
    repo = Repository(tmp_path)
    alice = finish(repo, owner="alice")
    bob = finish(repo, owner="bob")
    repo.favorite_gallery_image(bob["id"], True)

    assert [item["id"] for item in repo.gallery(owner="alice")["items"]] == [alice["id"]]
    assert repo.gallery(owner="alice", favorites=True)["total"] == 0
    assert repo.gallery_items("alice", favorites=True) == []
    assert [item["id"] for item in repo.gallery(owner="bob", favorites=True)["items"]] == [
        bob["id"]
    ]
    assert repo.gallery(owner="bob", favorites=True)["total"] == 1


def test_gallery_ignores_rows_whose_picture_is_gone(tmp_path):
    repo = Repository(tmp_path)
    gone = finish(repo)
    kept = finish(repo)
    repo.image_path(gone["id"]).unlink()

    page = repo.gallery()
    assert page["total"] == 1
    assert [item["id"] for item in page["items"]] == [kept["id"]]
    assert [item["id"] for item in repo.gallery_items()] == [kept["id"]]


def test_gallery_uses_metadata_captured_when_the_picture_completed(tmp_path):
    """当前完成流程先存原图摘要，图库只读取该摘要。"""
    repo = Repository(tmp_path)
    data = png_with_comment(NAI_COMMENT)
    job = finish(repo, negative_prompt="", uc_preset="none", metadata=read_metadata(data))
    repo.write(repo.image_path(job["id"]), data)

    item = repo.gallery()["items"][0]
    assert item["negative_prompt"] == "lowres, bad hands"
    assert item["negative_source"] == "image"
    assert item["uc_preset"] == ""
    assert item["prompt"] == "1girl, solo, a tree"
    assert item["seed"] == 123456789
    assert item["steps"] == 28
    assert item["width"] == 832
    assert item["model"] == "nai-diffusion-4-5-full"
    assert item["source"] == "nai"
    stored = repo.job(job["id"], "alice")
    assert stored["image_metadata"]["negative_prompt"] == "lowres, bad hands"
    assert "image_metadata_checked" not in stored


def test_gallery_does_not_reparse_or_rewrite_an_old_metadata_cache(tmp_path):
    repo = Repository(tmp_path)
    job = finish(repo, negative_prompt="", uc_preset="none",
                 metadata={"seed": 123456789, "steps": 28, "source": "nai"})
    with repo.connect() as db:
        db.execute("UPDATE tasks SET data=json_set(data, '$.image_metadata_checked', json('true')) WHERE id=?",
                   (job["id"],))
        before = db.execute("SELECT data FROM tasks WHERE id=?", (job["id"],)).fetchone()[0]
    repo.write(repo.image_path(job["id"]), png_with_comment(NAI_COMMENT))
    item = repo.gallery()["items"][0]
    assert item["negative_prompt"] == ""
    assert item["negative_source"] == ""
    assert repo.gallery(query="lowres")["total"] == 0
    with repo.connect() as db:
        assert db.execute("SELECT data FROM tasks WHERE id=?", (job["id"],)).fetchone()[0] == before
    stored = repo.job(job["id"], "alice")
    assert stored["image_metadata_checked"] is True
    assert stored["image_metadata"]["seed"] == 123456789


def test_gallery_keeps_a_real_preset_name_beside_picture_metadata(tmp_path):
    repo = Repository(tmp_path)
    job = finish(repo, uc_preset="服装022", metadata=read_metadata(png_with_comment(NAI_COMMENT)))
    repo.write(repo.image_path(job["id"]), png_with_comment(NAI_COMMENT))

    item = repo.gallery()["items"][0]
    assert item["uc_preset"] == "服装022"
    assert item["negative_prompt"] == "lowres, bad hands"
    assert item["negative_source"] == "image"


def test_gallery_reports_the_request_when_the_picture_has_no_uc(tmp_path):
    repo = Repository(tmp_path)
    finish(repo)

    item = repo.gallery()["items"][0]
    assert item["negative_prompt"] == "request negative"
    assert item["negative_source"] == "request"
    assert item["uc_preset"] == ""


def test_gallery_listing_never_reads_original_bytes_or_backfills_a_summary(tmp_path, monkeypatch):
    repo = Repository(tmp_path)
    job = finish(repo, negative_prompt="")
    repo.write(repo.image_path(job["id"]), png_with_comment(NAI_COMMENT))
    with repo.connect() as db:
        before = db.execute("SELECT data FROM tasks WHERE id=?", (job["id"],)).fetchone()[0]
    def unexpected_read(identity):
        raise AssertionError("图库不得通过原图回填旧元数据")
    monkeypatch.setattr(repo, "image_path", unexpected_read)
    first = repo.gallery()["items"]
    assert first[0]["negative_prompt"] == ""
    assert repo.gallery()["items"] == first
    assert repo.gallery_items(query="lowres") == []
    with repo.connect() as db:
        assert db.execute("SELECT data FROM tasks WHERE id=?", (job["id"],)).fetchone()[0] == before


def test_gallery_without_a_summary_does_not_add_a_cache_marker(tmp_path, monkeypatch):
    repo = Repository(tmp_path)
    job = finish(repo)
    with repo.connect() as db:
        before = db.execute("SELECT data FROM tasks WHERE id=?", (job["id"],)).fetchone()[0]
    def unexpected_read(identity):
        raise AssertionError("图库不应为无摘要行读取文件或新增缓存标记")
    monkeypatch.setattr(repo, "image_path", unexpected_read)
    assert repo.gallery()["items"][0]["negative_prompt"] == "request negative"
    assert repo.gallery()["items"]
    with repo.connect() as db:
        assert db.execute("SELECT data FROM tasks WHERE id=?", (job["id"],)).fetchone()[0] == before
    stored = repo.job(job["id"], "alice")
    assert "image_metadata_checked" not in stored
    assert "image_metadata" not in stored


def test_gallery_survives_a_missing_or_unreadable_picture(tmp_path, monkeypatch):
    repo = Repository(tmp_path)
    gone = finish(repo, negative_prompt="")
    unreadable = finish(repo, negative_prompt="")
    repo.image_path(gone["id"]).unlink()

    class Broken:
        def read_bytes(self):
            raise OSError("unreadable")

    original = repo.image_path

    def image_path(identity):
        return Broken() if identity == unreadable["id"] else original(identity)

    monkeypatch.setattr(repo, "image_path", image_path)

    page = repo.gallery()
    assert page["total"] == 1
    assert [item["id"] for item in page["items"]] == [unreadable["id"]]
    assert page["items"][0]["negative_prompt"] == ""
    assert page["items"][0]["negative_source"] == ""
