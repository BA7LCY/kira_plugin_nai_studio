"""图库按编号和分页的语义、解码数量回归。"""

import json
from unittest.mock import patch

from kira_plugin_nai_studio.core import gallery_index
from kira_plugin_nai_studio.core.repository import Repository

PNG = b"\x89PNG\r\n\x1a\n"


def add(repo, rows):
    jobs = []
    for index, row in enumerate(rows):
        jobs.append({"id": f"{index:032x}", "owner": "alice", "state": "done", "created": index,
                     "request": {"prompt": "wide, cat", "negative_prompt": "lowres"}, **row})
    with repo.connect() as db:
        db.executemany("INSERT INTO tasks(id,owner,created,state,favorite,data) VALUES(?,?,?,?,?,?)",
                       [repo._task_row(job) for job in jobs])
        repo._index_gallery_rows(db, jobs)
    for job in jobs:
        if not job.get("missing"):
            repo.write_image(job["id"], PNG)
    return jobs


def test_handle_checks_only_the_matching_rows(tmp_path):
    repo = Repository(tmp_path)
    jobs = add(repo, [{}, {"id": "SS", "missing": True}, {"id": "ß"},
                      {"id": "AB12", "owner": "bob"}, {"id": "AB123", "state": "failed"}])
    loads = json.loads
    with patch.object(json, "loads", wraps=loads) as decoded:
        assert repo.picture_job(" NAI-Ss ", "alice") == jobs[2]
        assert repo.picture_job("nai-ab12", "alice") is None
        assert repo.picture_job("nai-ab12") == jobs[3]
        assert repo.picture_job("nai-ab123") is None
        assert repo.picture_job(jobs[0]["id"][:10], "alice") is None
        assert decoded.call_count == 2


def test_chat_search_keeps_raw_phrase_and_weights(tmp_path):
    repo = Repository(tmp_path)
    jobs = add(repo, [
        {"request": {"prompt": "cat white", "negative_prompt": "dress"},
         "image_metadata": {"prompt": "other", "negative_prompt": "changed"}},
        {"preset": "white dress", "category": "character"},
        {"preset": "white dress", "missing": True},
        {"preset": "white dress", "owner": "bob"},
        {"preset": "white dress", "state": "failed"},
    ])
    assert repo.find_pictures("alice", query="white dress") == [jobs[1], jobs[0]]
    assert repo.find_pictures("alice", query="white dress", kind="character") == [jobs[1]]
    assert repo.find_pictures("alice", limit=1) == [jobs[1]]
    assert [item["id"] for item in repo.gallery(query="white dress", owner="alice")["items"]] == [
        jobs[4]["id"], jobs[1]["id"],
    ]


def test_ranked_search_checks_originals_only_for_contenders(tmp_path):
    repo = Repository(tmp_path)
    jobs = add(repo, [{} for _ in range(80)] + [
        {"preset": "cat"}, {"preset": "cat", "missing": True},
    ])
    with patch.object(repo, "image_path", wraps=repo.image_path) as originals:
        assert repo.find_pictures("alice", query="cat", limit=3) == [jobs[-2], jobs[-3], jobs[-4]]
        assert originals.call_count == 4


def test_broad_search_and_deep_page_decode_only_page(tmp_path):
    repo = Repository(tmp_path)
    jobs = add(repo, [{"missing": not index % 11} for index in range(960)])
    expected = [job["id"] for job in reversed(jobs) if not job["missing"]]
    loads = json.loads
    for query in ("", "wide"):
        with patch.object(json, "loads", wraps=loads) as decoded:
            page = repo.gallery(604, 4, owner="alice", query=query)
            assert [item["id"] for item in page["items"]] == expected[604:608]
            assert page["total"] == len(expected)
            assert page["more"] is True
            assert decoded.call_count == 4
    with repo.connect() as db:
        gallery_index.invalidate(db, stale=True)
    assert repo.gallery(604, 4, owner="alice", query="wide") == page
    reopened = Repository(tmp_path)
    assert reopened.gallery(604, 4, owner="alice", query="wide") == page


def test_small_candidate_set_does_not_scan_original_directory(tmp_path):
    repo = Repository(tmp_path)
    jobs = add(repo, [{"preset": "unique needle"}, {}, {"preset": "unique needle", "missing": True}])
    with patch.object(repo, "_stored_image_digests", side_effect=AssertionError("不应遍历原件目录")):
        page = repo.gallery(query="unique needle")
    assert [item["id"] for item in page["items"]] == [jobs[0]["id"]]
    assert page["total"] == 1
