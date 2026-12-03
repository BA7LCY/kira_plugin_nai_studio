"""入队服务的纯逻辑回归：不加载框架、不访问网络。"""

from copy import deepcopy
from dataclasses import replace

import pytest
from kira_plugin_nai_studio.core.invocation import CallerIdentity, DeliveryTarget, InvocationContext
from kira_plugin_nai_studio.core.submission import SubmissionService


class MemoryQueue:
    def __init__(self):
        self.jobs = []

    def submit(self, jobs):
        self.jobs.extend(jobs)
        return ["job-one"]


def context():
    return InvocationContext(
        CallerIdentity("chat", "alice", "chat:gm:room", "stable-room"),
        DeliveryTarget("chat:gm:room", "stable-room", "bot"), "request-one",
    )


def payload(caller):
    return {
        "owner": caller.caller.owner, "sid": caller.delivery.sid,
        "request": {"prompt": "original", "seed": 123},
        "target": {"internal_id": "stable-room", "self_id": "bot",
                   "sender": {"user_id": "alice"}},
    }


def test_submission_keeps_each_snapshot_independent_of_the_original_draft():
    caller = context()
    queue = MemoryQueue()
    job = payload(caller)
    assert SubmissionService(queue).submit(caller, [job, job]) == ["job-one"]
    job["request"]["prompt"] = "edited later"
    queue.jobs[0]["target"]["sender"]["user_id"] = "edited task"
    assert queue.jobs[0]["request"]["prompt"] == "original"
    assert queue.jobs[1]["target"]["sender"]["user_id"] == "alice"


@pytest.mark.parametrize("where,key,value", [
    ("job", "owner", "another-owner"),
    ("job", "sid", "chat:gm:other"),
    ("target", "internal_id", "new-room"),
    ("target", "self_id", "another-bot"),
    ("sender", "user_id", "bob"),
])
def test_submission_refuses_to_redirect_any_identity(where, key, value):
    caller = context()
    queue = MemoryQueue()
    job = payload(caller)
    destination = {"job": job, "target": job["target"], "sender": job["target"]["sender"]}[where]
    destination[key] = value
    with pytest.raises(ValueError, match="原用户或原聊天"):
        SubmissionService(queue).submit(caller, [job])
    assert queue.jobs == []


@pytest.mark.parametrize("jobs", [[], None, [None], [{"target": "broken"}]])
def test_invalid_jobs_do_not_partially_enter_the_queue(jobs):
    queue = MemoryQueue()
    with pytest.raises(ValueError):
        SubmissionService(queue).submit(context(), jobs)
    assert queue.jobs == []


def test_a_bad_second_job_does_not_enqueue_the_first_job():
    caller = context()
    queue = MemoryQueue()
    first = payload(caller)
    second = deepcopy(first)
    second["owner"] = "bob"
    with pytest.raises(ValueError):
        SubmissionService(queue).submit(caller, [first, second])
    assert queue.jobs == []


def test_unresolved_delivery_and_model_supplied_context_are_rejected():
    queue = MemoryQueue()
    caller = context()
    unresolved = replace(caller, delivery=replace(caller.delivery, session_id=None))
    for candidate in (unresolved, {"user_id": "alice"}):
        with pytest.raises(ValueError):
            SubmissionService(queue).submit(candidate, [payload(caller)])
    assert queue.jobs == []


def test_queue_errors_propagate_without_a_second_submit():
    class RefusingQueue:
        calls = 0

        def submit(self, jobs):
            self.calls += 1
            raise ValueError("队列已满")

    queue = RefusingQueue()
    caller = context()
    with pytest.raises(ValueError, match="队列已满"):
        SubmissionService(queue).submit(caller, [payload(caller)])
    assert queue.calls == 1
