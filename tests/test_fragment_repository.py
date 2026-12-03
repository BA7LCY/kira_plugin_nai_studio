"""真实片段位置与任务同事务的回归，只用临时业务数据库。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import Mock, patch

import pytest
from kira_plugin_nai_studio.core.domain import Fragment, fragment_record
from kira_plugin_nai_studio.core.fragment_repository import FragmentRepository
from kira_plugin_nai_studio.core.fragment_selection import (
    MAX_CURSOR,
    FragmentExpansion,
    FragmentPick,
    FragmentRule,
)
from kira_plugin_nai_studio.core.fragment_service import (
    FragmentConflict,
    FragmentCursor,
    FragmentService,
)
from kira_plugin_nai_studio.core.invocation import CallerIdentity
from kira_plugin_nai_studio.core.repository import Repository


def caller(user="alice", sid="chat:gm:room"):
    return CallerIdentity("chat", user, sid)


def library(repo, *, mode="sequence", choices=("red", "blue"), locked_index=None):
    current = repo.presets()
    return repo.save_presets(current["revision"], {
        "presets": [], "fragments": [{"id": "hair", "name": "hair", "category": "character",
        "prompt": " original, 1.2::tags:: ", "model": "nai4", "selection_mode": mode,
        "choices": choices, "locked_index": locked_index}], "defaults": {},
    })


def service(repo, choose=lambda size: 0):
    return FragmentService(FragmentRepository(repo), choose_index=choose)


def jobs(plan):
    return [{"owner": plan.caller.owner, "sid": plan.caller.permission_sid,
             "request": {"model": "nai4c", "prompt": ", ".join(pick.expanded for pick in picture)},
             "fragment_expansion": plan.record(index)} for index, picture in enumerate(plan.expansion.pictures)]


def prepare(repo, actor=None, count=1):
    return service(repo).prepare(actor or caller(), "nai4", ["hair"], count=count)


def test_old_fixed_document_keeps_its_shape_and_exact_text(tmp_path):
    repo = Repository(tmp_path)
    old = {"id": "hair", "name": "hair", "category": "character", "prompt": "  1.2::red::  "}
    fragment = Fragment.parse(old)
    assert fragment.selection_mode == "fixed" and fragment.prompt == old["prompt"]
    assert not {"selection_mode", "choices", "locked_index"} & fragment_record(fragment).keys()
    saved = repo.save_presets(0, {"presets": [], "fragments": [old]})
    assert saved["fragments"][0]["prompt"] == old["prompt"]
    assert "selection_mode" not in saved["fragments"][0]
    plan = prepare(repo, count=2)
    repo.enqueue(jobs(plan), fragment_plan=plan)
    assert FragmentRepository(repo).load_cursors(caller(), [fragment.selection_rule()]) == ()


def test_prepare_is_read_only_and_successful_batch_advances_once(tmp_path):
    repo = Repository(tmp_path)
    library(repo)
    plan, same = prepare(repo, count=3), prepare(repo, count=3)
    assert plan == same and repo.jobs() == []
    assert [row[0].expanded for row in plan.expansion.pictures] == ["red", "blue", "red"]
    stored = repo.enqueue(jobs(plan), fragment_plan=plan)
    assert len(stored) == 3
    later = prepare(Repository(tmp_path))
    assert later.cursors[0].position == 3 and later.cursors[0].version == 0
    assert later.expansion.pictures[0][0].expanded == "blue"
    assert repo.jobs()[0]["fragment_expansion"] in [plan.record(index) for index in range(3)]


def test_stale_preparation_cannot_insert_again(tmp_path):
    repo = Repository(tmp_path)
    library(repo)
    first, stale = prepare(repo), prepare(repo)
    repo.enqueue(jobs(first), fragment_plan=first)
    with pytest.raises(FragmentConflict, match="顺序"):
        repo.enqueue(jobs(stale), fragment_plan=stale)
    assert len(repo.jobs()) == 1 and prepare(repo).cursors[0].position == 1


def test_task_insert_failure_rolls_back_cursor_and_all_tasks(tmp_path):
    repo = Repository(tmp_path)
    library(repo)
    plan = prepare(repo, count=2)
    with patch.object(repo, "_task_row", side_effect=RuntimeError("insert unavailable")):
        with pytest.raises(RuntimeError):
            repo.enqueue(jobs(plan), fragment_plan=plan)
    assert repo.jobs() == [] and prepare(repo, count=2) == plan
    repo.enqueue(jobs(plan), fragment_plan=plan)
    assert prepare(repo).cursors[0].position == 2


def test_users_and_chats_have_independent_positions(tmp_path):
    repo = Repository(tmp_path)
    library(repo)
    alice = prepare(repo)
    repo.enqueue(jobs(alice), fragment_plan=alice)
    assert prepare(repo, caller("bob")).expansion.before[0][1] == 0
    assert prepare(repo, caller("alice", "chat:dm:alice")).expansion.before[0][1] == 0
    assert prepare(repo).expansion.before[0][1] == 1


@pytest.mark.parametrize("change", ["owner", "sid", "model", "model-shape", "snapshot", "count"])
def test_invalid_jobs_never_advance_or_insert(tmp_path, change):
    repo = Repository(tmp_path)
    library(repo)
    plan = prepare(repo)
    payloads = jobs(plan)
    if change in {"owner", "sid"}:
        payloads[0][change] = "other"
    elif change == "model":
        payloads[0]["request"]["model"] = "nai5"
    elif change == "model-shape":
        payloads[0]["request"]["model"] = []
    elif change == "snapshot":
        payloads[0]["fragment_expansion"][0]["expanded"] = "forged"
    else:
        payloads.append(payloads[0])
    with pytest.raises(ValueError):
        repo.enqueue(payloads, fragment_plan=plan)
    assert repo.jobs() == [] and prepare(repo) == plan


def test_changed_definition_or_deleted_entry_refuses_old_snapshot(tmp_path):
    repo = Repository(tmp_path)
    library(repo)
    old = prepare(repo)
    library(repo, choices=("green", "blue"))
    with pytest.raises(FragmentConflict, match="已更新"):
        repo.enqueue(jobs(old), fragment_plan=old)
    current = prepare(repo)
    assert current.expansion.pictures[0][0].expanded == "green"
    doc = repo.presets()
    repo.save_presets(doc["revision"], {"presets": [], "fragments": []})
    with pytest.raises(FragmentConflict, match="已删除"):
        repo.enqueue(jobs(current), fragment_plan=current)
    assert repo.jobs() == []


def test_cursor_revision_prevents_old_plan_after_definition_round_trip(tmp_path):
    repo = Repository(tmp_path)
    library(repo)
    first = prepare(repo)
    repo.enqueue(jobs(first), fragment_plan=first)
    stale = prepare(repo)
    library(repo, choices=("green", "yellow"))
    changed = prepare(repo)
    repo.enqueue(jobs(changed), fragment_plan=changed)
    library(repo)
    returned = prepare(repo)
    repo.enqueue(jobs(returned), fragment_plan=returned)
    assert prepare(repo).cursors[0].position == stale.cursors[0].position == 1
    assert prepare(repo).cursors[0].version != stale.cursors[0].version
    with pytest.raises(FragmentConflict):
        repo.enqueue(jobs(stale), fragment_plan=stale)
    assert len(repo.jobs()) == 3


def test_two_actual_connections_can_accept_only_one_shared_position(tmp_path):
    repo = Repository(tmp_path)
    library(repo)
    plan = prepare(repo)
    def accept(index):
        store = Repository(tmp_path)
        try:
            store.enqueue(jobs(plan), fragment_plan=plan)
            return "accepted"
        except FragmentConflict:
            return "conflict"
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(accept, range(2)))
    assert sorted(results) == ["accepted", "conflict"]
    assert len(repo.jobs()) == 1 and prepare(repo).cursors[0].position == 1


@pytest.mark.parametrize("mode,index", [("random", None), ("locked", 0)])
def test_random_and_locked_snapshots_do_not_write_order_cursors(tmp_path, mode, index):
    repo = Repository(tmp_path)
    library(repo, mode=mode, locked_index=index)
    random = Mock(return_value=1)
    plan = service(repo, random).prepare(caller(), "nai4", ["hair"], count=2)
    assert random.call_count == (2 if mode == "random" else 0)
    repo.enqueue(jobs(plan), fragment_plan=plan)
    assert random.call_count == (2 if mode == "random" else 0)
    with repo.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM fragment_cursors").fetchone()[0] == 0
    assert all(row["fragment_expansion"] in [plan.record(0), plan.record(1)] for row in repo.jobs())


def test_forged_plan_and_bad_caller_are_refused(tmp_path):
    repo = Repository(tmp_path)
    library(repo)
    plan = prepare(repo)
    with pytest.raises(ValueError):
        replace(plan, caller={"user_id": "admin"})
    rule = plan.expansion.pictures[0][0].rule
    bad = FragmentExpansion(((FragmentPick(rule, "forged", 0, 0),),), plan.expansion.before, plan.expansion.after)
    with pytest.raises(ValueError):
        replace(plan, expansion=bad)
    with pytest.raises(ValueError):
        replace(plan, cursors=())
    two = prepare(repo, count=2)
    malformed = FragmentExpansion((two.expansion.pictures[0], (FragmentPick({}, "x", None, None),)),
                                  two.expansion.before, two.expansion.after)
    with pytest.raises(ValueError):
        replace(two, expansion=malformed)
    with pytest.raises(ValueError):
        service(repo).prepare({}, "nai4", ["hair"])


def test_cursor_version_limit_refuses_without_overflow(tmp_path):
    repo = Repository(tmp_path)
    library(repo)
    plan = prepare(repo)
    fingerprint = plan.expansion.before[0][2]
    with repo.connect() as db:
        db.execute("INSERT INTO fragment_cursors VALUES(?,?,?,?,?)", (caller().owner, "hair", fingerprint, 0, MAX_CURSOR))
    last = prepare(repo)
    with pytest.raises(ValueError, match="上限"):
        repo.enqueue(jobs(last), fragment_plan=last)
    assert repo.jobs() == []


def test_model_scope_is_checked_again_inside_acceptance(tmp_path):
    repo = Repository(tmp_path)
    library(repo)
    plan = prepare(repo)
    doc = repo.presets()
    doc["fragments"][0]["model"] = "nai5"
    repo.save_presets(doc["revision"], doc)
    with pytest.raises(FragmentConflict):
        repo.enqueue(jobs(plan), fragment_plan=plan)
    assert repo.jobs() == []


def test_partial_patch_from_old_editor_keeps_existing_selection(tmp_path):
    from kira_plugin_nai_studio.main import apply_preset_ops
    repo = Repository(tmp_path)
    doc = library(repo)
    old = {key: value for key, value in doc["fragments"][0].items()
           if key not in {"selection_mode", "choices", "locked_index"}}
    old["description"] = "edited"
    updated = apply_preset_ops(doc, [{"op": "upsert", "kind": "fragments", "item": old}])
    assert updated["fragments"][0]["selection_mode"] == "sequence"
    assert tuple(updated["fragments"][0]["choices"]) == ("red", "blue")


def test_missing_injected_cursor_is_a_clear_validation_failure():
    store = Mock()
    store.load_rules.return_value = (FragmentRule("hair", "old", "sequence", ("red",)),)
    store.load_cursors.return_value = ()
    with pytest.raises(ValueError, match="位置"):
        FragmentService(store, choose_index=Mock()).prepare(caller(), "nai4", ["hair"])


@pytest.mark.parametrize("cursor", [
    ("hair", "", 1, -1), ("hair", "wrong", 0, 0), ("hair", "a" * 64, True, 0),
    ("hair", "a" * 64, 0, True), ("hair", "a" * 64, 0, MAX_CURSOR + 1),
])
def test_invalid_cursor_state_is_rejected(cursor):
    with pytest.raises(ValueError):
        FragmentCursor(*cursor)
