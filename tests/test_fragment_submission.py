"""真实队列接受片段快照，拒绝和诊断故障不得另开一批任务。"""

import asyncio
import logging
from copy import deepcopy
from dataclasses import replace
from unittest.mock import Mock, patch

import pytest
from kira_plugin_nai_studio.core.fragment_repository import FragmentRepository
from kira_plugin_nai_studio.core.fragment_service import FragmentConflict, FragmentService
from kira_plugin_nai_studio.core.repository import Repository
from kira_plugin_nai_studio.core.submission import SubmissionService
from kira_plugin_nai_studio.core.worker import Worker
from kira_plugin_nai_studio.tests.test_submission import context, payload


def queue(repo, *, capacity=10):
    worker = Worker(repo, {"capacity": capacity, "per_user": 8}, Mock(), Mock())
    worker.start = Mock()
    worker.spawn = Mock()
    return worker


def plan_for(repo, *, count=2, mode="sequence"):
    current = repo.presets()
    repo.save_presets(current["revision"], {"presets": [], "fragments": [{
        "id": "hair", "name": "hair", "category": "character", "model": "nai4",
        "prompt": "old", "selection_mode": mode, "choices": ["red", "blue"],
    }]})
    return FragmentService(FragmentRepository(repo), choose_index=Mock(return_value=1)).prepare(
        context().caller, "nai4", ["hair"], count=count,
    )


def jobs_for(plan):
    jobs = []
    for index, picture in enumerate(plan.expansion.pictures):
        job = payload(context())
        job["request"] = {"model": "nai4c", "prompt": ", ".join(pick.expanded for pick in picture), "seed": 77 + index}
        job["fragment_expansion"] = plan.record(index)
        jobs.append(job)
    return jobs


def position(repo):
    with repo.connect() as db:
        row = db.execute("SELECT position FROM fragment_cursors").fetchone()
        return row[0] if row else 0


def test_real_submission_accepts_the_plan_and_independent_snapshots(tmp_path):
    repo = Repository(tmp_path)
    plan = plan_for(repo)
    worker = queue(repo)
    jobs = jobs_for(plan)
    identities = SubmissionService(worker).submit(context(), jobs, fragment_plan=plan)
    assert len(identities) == 2 and position(repo) == 2 and worker.spawn.call_count == 2
    jobs[0]["fragment_expansion"][0]["expanded"] = "edited"
    jobs[0]["target"]["sender"]["user_id"] = "other"
    stored = repo.jobs()
    assert {row["request"]["prompt"] for row in stored} == {"red", "blue"}
    assert all(row["target"]["sender"]["user_id"] == "alice" for row in stored)
    with pytest.raises(FragmentConflict):
        SubmissionService(worker).submit(context(), jobs_for(plan), fragment_plan=plan)
    assert len(repo.jobs()) == 2 and position(repo) == 2


def test_real_capacity_refusal_does_not_advance_the_prepared_position(tmp_path):
    repo = Repository(tmp_path)
    plan = plan_for(repo)
    with pytest.raises(ValueError, match="队列"):
        SubmissionService(queue(repo, capacity=1)).submit(context(), jobs_for(plan), fragment_plan=plan)
    assert repo.jobs() == [] and position(repo) == 0
    SubmissionService(queue(repo)).submit(context(), jobs_for(plan), fragment_plan=plan)
    assert position(repo) == 2


def test_real_task_insert_failure_rolls_back_and_leaves_the_same_plan_valid(tmp_path):
    repo = Repository(tmp_path)
    plan = plan_for(repo)
    worker = queue(repo)
    with patch.object(repo, "_task_row", side_effect=OSError("insert unavailable")):
        with pytest.raises(OSError):
            SubmissionService(worker).submit(context(), jobs_for(plan), fragment_plan=plan)
    assert repo.jobs() == [] and position(repo) == 0 and worker.spawn.call_count == 0
    SubmissionService(worker).submit(context(), jobs_for(plan), fragment_plan=plan)
    assert position(repo) == 2


@pytest.mark.parametrize("change", ["caller", "count", "snapshot", "model", "bad-plan"])
def test_invalid_plan_is_refused_before_an_injected_queue_can_accept(tmp_path, change):
    repo = Repository(tmp_path)
    plan = plan_for(repo)
    jobs = jobs_for(plan)
    if change == "caller":
        plan = replace(plan, caller=replace(plan.caller, user_id="bob"))
    elif change == "count":
        jobs.pop()
    elif change == "snapshot":
        jobs[1]["fragment_expansion"][0]["expanded"] = "forged"
    elif change == "model":
        jobs[0]["request"]["model"] = "nai5"
    else:
        plan = {"caller": "admin"}
    worker = Mock()
    with pytest.raises(ValueError):
        SubmissionService(worker).submit(context(), jobs, fragment_plan=plan)
    worker.submit.assert_not_called()


def test_random_plan_is_frozen_through_real_queue_acceptance(tmp_path):
    repo = Repository(tmp_path)
    plan = plan_for(repo, mode="random")
    snapshot = deepcopy(plan)
    identities = SubmissionService(queue(repo)).submit(context(), jobs_for(plan), fragment_plan=plan)
    assert len(identities) == 2 and plan == snapshot
    assert all(job["request"]["prompt"] == "blue" for job in repo.jobs())
    with repo.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM fragment_cursors").fetchone()[0] == 0


def test_failed_diagnostics_report_only_the_failure_type(capsys):
    from kira_plugin_nai_studio.core.accepted_diagnostics import record_after_accept
    logger = Mock()
    logger.log.side_effect = OSError("private diagnostic body")
    assert record_after_accept(logger, logging.INFO, "private prompt") is False
    fallback = capsys.readouterr().err
    assert "OSError" in fallback and "private" not in fallback
    with patch("kira_plugin_nai_studio.core.accepted_diagnostics.sys.stderr.write", side_effect=OSError("stderr unavailable")):
        assert record_after_accept(logger, logging.ERROR, "private prompt") is False
    assert logger.log.call_count == 2


def test_successful_diagnostics_do_not_write_a_fallback(capsys):
    from kira_plugin_nai_studio.core.accepted_diagnostics import record_after_accept
    logger = Mock()
    assert record_after_accept(logger, logging.INFO, "task %s", "id") is True
    logger.log.assert_called_once_with(logging.INFO, "task %s", "id")
    assert capsys.readouterr().err == ""


class FailingDiagnostic(logging.Handler):
    def emit(self, record):
        if record.msg.startswith(("收下 ", "已入队任务启动")):
            raise OSError("diagnostic unavailable")


def test_registered_coroutines_keep_executing_when_task_diagnostics_fail(tmp_path):
    async def run():
        repo = Repository(tmp_path)
        plan = plan_for(repo)
        executed, completed = [], []
        async def execute(job):
            executed.append(job["id"])
            repo.transition(job, "done")
        async def finish(job):
            completed.append(job["id"])
        worker = Worker(repo, {"capacity": 10, "per_user": 8}, execute, finish)
        worker.start = Mock()
        class FailedTaskLog(logging.Handler):
            def emit(self, record):
                if record.msg.startswith("任务 "):
                    raise OSError("task diagnostic unavailable")
        logger = logging.getLogger("kira_plugin_nai_studio.core.worker")
        handler, old_level = FailedTaskLog(), logger.level
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
        try:
            identities = SubmissionService(worker).submit(context(), jobs_for(plan), fragment_plan=plan)
            results = await asyncio.gather(*worker.tasks.values(), return_exceptions=True)
        finally:
            logger.removeHandler(handler)
            logger.setLevel(old_level)
        assert not any(isinstance(result, BaseException) for result in results), results
        assert sorted(executed) == sorted(completed) == sorted(identities)
        assert len(repo.jobs()) == 2 and {job["state"] for job in repo.jobs()} == {"done"}
        assert worker.tasks == {} and position(repo) == 2
    asyncio.run(run())


@pytest.mark.parametrize("spawn_error", [False, True])
def test_post_acceptance_diagnostic_failure_keeps_one_batch_and_cursor(tmp_path, spawn_error):
    repo = Repository(tmp_path)
    plan = plan_for(repo)
    worker = queue(repo)
    if spawn_error:
        worker.spawn.side_effect = RuntimeError("scheduler unavailable")
    logger = logging.getLogger("kira_plugin_nai_studio.core.worker")
    handler = FailingDiagnostic()
    old_level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        identities = SubmissionService(worker).submit(context(), jobs_for(plan), fragment_plan=plan)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
    assert len(identities) == 2 and len(repo.jobs()) == 2 and position(repo) == 2
    assert worker.spawn.call_count == 2
    assert {job["state"] for job in repo.jobs()} == ({"failed"} if spawn_error else {"queued"})
