"""队列重试只认整条请求链的安全证据，计费结果不明的请求不自动重放。"""

import asyncio
import tempfile
import time
import unittest
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

import test_fallback_facts as facts
from kira_plugin_nai_studio.core import worker as worker_module
from kira_plugin_nai_studio.core.client import ImageClient, RemoteError, retry_after
from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.core.repository import Repository
from kira_plugin_nai_studio.core.worker import Worker


def payload(owner="synthetic-owner", **extra):
    return {
        "owner": owner,
        "sid": "qq:dm:synthetic",
        "count": 1,
        "batch": "synthetic",
        "request": asdict(ImageRequest("nai4", "a cat", width=64, height=64, seed=17)),
        "attempts": 0,
        "attempts_max": 1,
        **extra,
    }


class RetryAfterTests(unittest.TestCase):
    def test_seconds_and_bounds(self):
        for value, expected in (("12", 12), ("-1", 0), ("999", 91), ("0.5", 0.5)):
            with self.subTest(value=value):
                self.assertEqual(retry_after({"Retry-After": value}), expected)

    def test_http_date_including_naive_clock(self):
        now = datetime(2020, 1, 1, tzinfo=timezone.utc)
        header = format_datetime(now + timedelta(seconds=20), usegmt=True)
        self.assertEqual(retry_after({"retry-after": header}, now=now), 20)
        self.assertEqual(retry_after({"Retry-After": header}, now=now.replace(tzinfo=None)), 20)

    def test_bad_or_non_finite_values_are_not_waits(self):
        for value in (None, "", "bad", "nan", "inf", "-inf"):
            with self.subTest(value=value):
                self.assertIsNone(retry_after({"Retry-After": value}))
        self.assertIsNone(retry_after({}))


class ChainSafetyTests(unittest.IsolatedAsyncioTestCase):
    async def fail_chain(self, failures):
        client = ImageClient(facts.config("first", "second"))
        client.generate_once = AsyncMock(side_effect=failures)
        notes = []
        with self.assertRaises(RemoteError) as caught:
            await client.generate(ImageRequest("nai4", "a cat", seed=17), notes=notes)
        self.assertEqual(client.generate_once.await_count, 2)
        self.assertEqual(len(notes), 2)
        self.assertIn("换下一家", notes[0])
        self.assertIn("没有别的接口", notes[1])
        return caught.exception

    async def test_unknown_first_then_429_cannot_be_replayed(self):
        result = await self.fail_chain(
            [
                RemoteError("first timed out", unaccepted=False),
                RemoteError("second limited", 429),
            ]
        )
        self.assertIs(result.unaccepted, False)
        self.assertIs(result.retry_safe, False)
        self.assertIn("first timed out", str(result))
        self.assertIn("second limited", str(result))

    async def test_rejected_key_then_429_is_not_transient_retry_proof(self):
        result = await self.fail_chain(
            [
                RemoteError("key rejected", 401),
                RemoteError("limited", 429),
            ]
        )
        self.assertIs(result.unaccepted, True)
        self.assertIs(result.retry_safe, False)

    async def test_preconnect_and_429_both_prove_no_generation(self):
        result = await self.fail_chain(
            [
                RemoteError("connection refused", unaccepted=True, retry_safe=True),
                RemoteError("limited", 429),
            ]
        )
        self.assertIs(result.unaccepted, True)
        self.assertIs(result.retry_safe, True)

    async def test_all_connections_keep_the_longest_required_wait(self):
        result = await self.fail_chain(
            [
                RemoteError("first limited", 429, retry_after=80),
                RemoteError("second limited", 429, retry_after=12),
            ]
        )
        self.assertEqual(result.retry_after, 80)

    async def test_transport_timeout_is_sent_once_then_moves_on(self):
        limited = facts.Response(429, b"{}")
        limited.headers["Retry-After"] = "0"
        wire = facts.Wire([asyncio.TimeoutError(), limited, limited, limited])
        client = ImageClient(facts.config("first", "second"))
        with (
            patch.object(facts.transport.aiohttp, "ClientSession", wire.session),
            patch.object(facts.transport.asyncio, "sleep", new=AsyncMock()),
        ):
            with self.assertRaises(RemoteError) as caught:
                await client.generate(ImageRequest("nai4", "a cat", seed=17))
        self.assertEqual(len(wire.calls), 4)
        self.assertIs(caught.exception.unaccepted, False)
        self.assertIs(caught.exception.retry_safe, False)


class WorkerSafetyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Repository(Path(self.tmp.name))
        self.config = {
            "workers": 1,
            "capacity": 8,
            "per_user": 8,
            "cooldown": 0,
            "retries": 1,
            "retry_delay": 0,
            "retry_jitter": 0,
        }
        self.workers = []

    async def asyncTearDown(self):
        for worker in self.workers:
            await worker.close()
        self.tmp.cleanup()

    def worker(self, execute=None):
        worker = Worker(self.repo, self.config, execute or AsyncMock(), AsyncMock())
        self.workers.append(worker)
        return worker

    def row(self, **extra):
        return self.repo.enqueue([payload(**extra)])[0]

    async def test_safe_rejection_retries_same_seed_and_first_started_once(self):
        row = self.row()
        calls = []

        async def execute(job):
            calls.append((job["request"]["seed"], job["started"]))
            self.repo.transition(job, "requesting", request_started=True)
            if len(calls) == 1:
                raise RemoteError("limited", 429)
            self.repo.transition(job, "done", generated=True)

        worker = self.worker(execute)
        await worker.run(row)
        stored = self.repo.job(row["id"])
        self.assertEqual(stored["state"], "done")
        self.assertEqual(stored["attempts"], 1)
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(calls[0][0], 17)
        self.assertIn("种子不变", stored["notes"][0])
        worker.completed.assert_awaited_once()

    async def test_unknown_and_permanent_failures_never_retry(self):
        cases = (
            (RemoteError("unknown", 502), "uncertain"),
            (RemoteError("denied", 401), "failed"),
            (RemoteError("no proof", unaccepted=True), "failed"),
            (RemoteError("unsafe chain", 429, retry_safe=False), "failed"),
        )
        for failure, state in cases:
            with self.subTest(failure=str(failure)):
                row = self.row()
                execute = AsyncMock()

                async def reject(job):
                    self.repo.transition(job, "requesting", request_started=True)
                    raise failure

                execute.side_effect = reject
                worker = self.worker(execute)
                await worker.run(row)
                execute.assert_awaited_once()
                self.assertEqual(self.repo.job(row["id"])["state"], state)

    async def test_generated_evidence_blocks_automatic_retry(self):
        row = self.row()

        async def reject(job):
            self.repo.transition(job, "requesting", request_started=True, generated=True)
            raise RemoteError("limited", 429)

        execute = AsyncMock(side_effect=reject)
        await self.worker(execute).run(row)
        execute.assert_awaited_once()
        stored = self.repo.job(row["id"])
        self.assertEqual(stored["state"], "uncertain")
        self.assertTrue(stored["generated"])

    async def test_cancellation_covers_waiting_for_retry(self):
        self.config["retry_delay"] = 30
        row = self.row()
        waiting = asyncio.Event()

        async def reject(job):
            self.repo.transition(job, "requesting", request_started=True)
            raise RemoteError("limited", 429)

        async def sleep(_seconds):
            waiting.set()
            await asyncio.Event().wait()

        execute = AsyncMock(side_effect=reject)
        worker = self.worker(execute)
        with patch.object(worker_module.asyncio, "sleep", side_effect=sleep):
            task = asyncio.create_task(worker.run(row))
            await asyncio.wait_for(waiting.wait(), 1)
            stored = self.repo.job(row["id"])
            self.assertEqual(stored["state"], "queued")
            self.assertFalse(stored["request_started"])
            self.assertGreater(stored["retry_ready_at"], time.time())
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(self.repo.job(row["id"])["state"], "cancelled")
        execute.assert_awaited_once()
        worker.completed.assert_awaited_once()

    async def test_restart_waits_remaining_backoff_without_generating_early(self):
        row = self.row()
        started = time.time() - 10
        self.repo.transition(
            row, "queued", attempts=1, started=started, retry_ready_at=time.time() + 30
        )

        async def finish(job):
            self.repo.transition(job, "done", generated=True)

        execute = AsyncMock(side_effect=finish)
        worker = self.worker(execute)
        with patch.object(worker_module.asyncio, "sleep", new=AsyncMock()) as sleep:
            await worker.run(row)
        sleep.assert_awaited_once()
        self.assertGreater(sleep.await_args.args[0], 20)
        execute.assert_awaited_once()
        stored = self.repo.job(row["id"])
        self.assertEqual(stored["started"], started)
        self.assertEqual(stored["retry_ready_at"], 0)

    async def test_expired_restart_budget_does_not_request_any_image(self):
        row = self.row()
        self.repo.transition(row, "queued", attempts=1, created=time.time() - 301)
        execute = AsyncMock()
        await self.worker(execute).run(row)
        execute.assert_not_awaited()
        stored = self.repo.job(row["id"])
        self.assertEqual(stored["state"], "failed")
        self.assertIn("预算已用完", stored["error"])

    def test_retry_after_is_a_lower_bound_and_budget_is_frozen(self):
        self.config.update(retry_delay=5, retry_jitter=25)
        worker = self.worker()
        row = self.row()
        with patch.object(worker_module.random, "uniform", return_value=0.75):
            self.assertEqual(
                worker._retry_plan(row, RemoteError("limited", 429, retry_after=12))[0], 12
            )
            self.assertEqual(
                worker._retry_plan(row, RemoteError("limited", 429, retry_after=200))[0], 91
            )
        for changes in ({"attempts_max": 0}, {"attempts": 1}, {"created": time.time() - 301}):
            with self.subTest(changes=changes):
                self.assertIsNone(
                    worker._retry_plan({**row, **changes}, RemoteError("limited", 429))
                )
        bad_seed = {**row, "request": {**row["request"], "seed": 0}}
        self.assertIsNone(worker._retry_plan(bad_seed, RemoteError("limited", 429)))

    def test_replay_obeys_capacity_every_owner_and_submission_cooldown(self):
        worker = self.worker()
        with patch.object(worker, "start"), patch.object(worker, "spawn"):
            self.repo.enqueue([payload(owner="second")])
            worker.config["per_user"] = 1
            with self.assertRaisesRegex(ValueError, "当前用户"):
                worker.replay([payload(owner="first"), payload(owner="second")])
            self.assertEqual(len(self.repo.jobs()), 1)
            worker.config.update(per_user=8, capacity=1)
            with self.assertRaisesRegex(ValueError, "队列已满"):
                worker.replay([payload(owner="first")])
            worker.config.update(capacity=8, cooldown=999)
            with self.assertRaisesRegex(ValueError, "提交冷却中"):
                worker.replay([payload(owner="second")])
            self.assertEqual(len(self.repo.jobs()), 1)
            worker.spawn.assert_not_called()

    def test_new_submissions_read_current_options_and_freeze_them(self):
        worker = self.worker()
        worker.config.update(retries=2, retry_delay=7, retry_jitter=25, failure_strategy="continue")
        first = payload()
        first.pop("attempts_max")
        with patch.object(worker, "start"), patch.object(worker, "spawn"):
            identity = worker.submit([first])[0]
            worker.config.update(
                retries=3, retry_delay=50, retry_jitter=100, failure_strategy="stop"
            )
            second = payload(batch="another-batch")
            second.pop("attempts_max")
            other = worker.submit([second])[0]
        saved = self.repo.job(identity)
        latest = self.repo.job(other)
        self.assertEqual(
            (
                saved["attempts_max"],
                saved["retry_delay"],
                saved["retry_jitter"],
                saved["failure_strategy"],
            ),
            (2, 7, 25, "continue"),
        )
        self.assertEqual(
            (
                latest["attempts_max"],
                latest["retry_delay"],
                latest["retry_jitter"],
                latest["failure_strategy"],
            ),
            (3, 50, 100, "stop"),
        )
        with patch.object(worker_module.random, "uniform", return_value=1):
            self.assertEqual(worker._retry_plan(saved, RemoteError("limited", 429))[0], 7)

    def test_bad_failure_strategy_has_a_clear_error(self):
        for strategy in (None, True, "pause", [], {}):
            with self.subTest(strategy=strategy):
                self.config["failure_strategy"] = strategy
                with self.assertRaisesRegex(ValueError, "只能选"):
                    self.worker()

    def test_invalid_stored_retry_controls_do_not_trigger_automatic_replay(self):
        worker = self.worker()
        for field, value in (
            ("retry_delay", None),
            ("retry_delay", -1),
            ("retry_jitter", "bad"),
            ("retry_jitter", 101),
            ("retry_jitter", True),
        ):
            with self.subTest(field=field, value=value):
                self.assertIsNone(
                    worker._retry_plan(self.row(**{field: value}), RemoteError("limited", 429))
                )

    async def test_continue_strategy_allows_next_queued_picture(self):
        called = []

        async def execute(job):
            called.append(job["source"])
            self.repo.transition(job, "requesting", request_started=True)
            if job["source"] == "first":
                raise RemoteError("no picture", 502)
            self.repo.transition(job, "done", generated=True)

        worker = self.worker(execute)
        identities = worker.submit([payload(source="first"), payload(source="second")])
        tasks = list(worker.tasks.values())
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 3)
        self.assertEqual(called, ["first", "second"])
        self.assertEqual(self.repo.job(identities[0])["state"], "uncertain")
        self.assertEqual(self.repo.job(identities[1])["state"], "done")
        self.assertFalse(worker.tasks)

    async def test_stop_strategy_does_not_cancel_running_or_other_batch(self):
        self.config.update(workers=2, failure_strategy="stop")
        started, release = asyncio.Event(), asyncio.Event()
        called = []

        async def execute(job):
            called.append(job["source"])
            self.repo.transition(job, "requesting", request_started=True)
            if job["source"] == "first":
                await started.wait()
                raise RemoteError("no picture", 502)
            if job["source"] == "running":
                started.set()
                await release.wait()
            self.repo.transition(job, "done", generated=True)

        worker = self.worker(execute)
        zero_seed = {**asdict(ImageRequest("nai4", "a cat", width=64, height=64)), "seed": 0}
        identities = worker.submit(
            [
                payload(source="first"),
                payload(source="running"),
                payload(source="waiting", request=zero_seed),
                payload(source="other", batch="other-batch"),
            ]
        )
        tasks = [worker.tasks[identity] for identity in identities]
        await asyncio.wait_for(tasks[0], 3)
        await asyncio.wait_for(tasks[3], 3)
        self.assertEqual(self.repo.job(identities[1])["state"], "requesting")
        self.assertFalse(tasks[1].cancelled())
        stopped = self.repo.job(identities[2])
        self.assertEqual(stopped["state"], "cancelled")
        self.assertTrue(stopped["stopped_before_request"])
        self.assertTrue(stopped["seed_frozen"])
        self.assertTrue(0 < stopped["request"]["seed"] < 4294967296)
        self.assertIn("确认后重画", stopped["notes"][-1])
        self.assertNotIn("waiting", called)
        self.assertEqual(self.repo.job(identities[3])["state"], "done")
        release.set()
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 3)
        self.assertEqual(self.repo.job(identities[1])["state"], "done")
        self.assertFalse(worker.tasks)

    def test_stop_group_is_scoped_and_keeps_generated_or_started_evidence(self):
        waiting = self.row(request={**payload()["request"], "seed": 0}, source="kept")
        self.repo.transition(waiting, None, favorite=True)
        others = [
            self.row(owner="another-owner"),
            self.row(batch="another-batch"),
            self.row(),
            self.row(),
            self.row(),
        ]
        self.repo.transition(others[2], None, generated=True)
        self.repo.transition(others[3], None, request_started=True)
        self.repo.transition(others[-1], "requesting", request_started=True)
        stopped = self.repo.stop_queued_batch(waiting["owner"], waiting["batch"])
        self.assertEqual([row["id"] for row in stopped], [waiting["id"]])
        saved = self.repo.job(waiting["id"])
        self.assertTrue(saved["favorite"])
        self.assertEqual(saved["source"], "kept")
        self.assertGreater(saved["request"]["seed"], 0)
        for row in others:
            self.assertNotEqual(self.repo.job(row["id"])["state"], "cancelled")
        self.assertEqual(self.repo.stop_queued_batch(waiting["owner"], ""), [])

    def test_stopping_group_rolls_back_all_rows_on_write_failure(self):
        first = self.row(request={**payload()["request"], "seed": 0})
        second = self.row(request={**payload()["request"], "seed": 0})
        prepare = self.repo._prepare_job
        count = 0

        def reject_second(job):
            nonlocal count
            count += 1
            if count == 2:
                raise ValueError("synthetic failure")
            return prepare(job)

        with patch.object(self.repo, "_prepare_job", side_effect=reject_second):
            with self.assertRaisesRegex(ValueError, "synthetic failure"):
                self.repo.stop_queued_batch(first["owner"], first["batch"])
        for row in (first, second):
            saved = self.repo.job(row["id"])
            self.assertEqual(saved["state"], "queued")
            self.assertEqual(saved["request"]["seed"], 0)
            self.assertNotIn("stopped_before_request", saved)

    async def test_restarted_waiting_task_obeys_persisted_batch_stop(self):
        failed = self.row(failure_strategy="stop")
        self.repo.transition(failed, "failed", stop_batch=True)
        waiting = self.row(failure_strategy="stop", request={**payload()["request"], "seed": 0})
        worker = self.worker()
        worker.start()
        await asyncio.wait_for(
            asyncio.gather(*list(worker.tasks.values()), return_exceptions=True), 3
        )
        worker.execute.assert_not_awaited()
        self.assertEqual(self.repo.job(waiting["id"])["state"], "cancelled")
        self.assertFalse(worker.tasks)

    async def test_old_unconfigured_tasks_keep_previous_continue_behavior(self):
        self.config["failure_strategy"] = "stop"
        called = []

        async def execute(job):
            called.append(job["id"])
            self.repo.transition(job, "requesting", request_started=True)
            if len(called) == 1:
                raise RemoteError("no picture", 502)
            self.repo.transition(job, "done", generated=True)

        first, second = self.row(), self.row()
        worker = self.worker(execute)
        worker.start()
        # 这里只检查恢复行为，不把 Windows 上同步落库的耗时当成性能断言。
        await asyncio.wait_for(
            asyncio.gather(*list(worker.tasks.values()), return_exceptions=True), 20
        )
        self.assertEqual(len(called), 2)
        self.assertNotEqual(self.repo.job(second["id"])["state"], "cancelled")
        self.assertEqual(self.repo.job(first["id"])["state"], "uncertain")

    async def test_finishing_old_coroutine_does_not_remove_new_delivery_task(self):
        waiting, release_old, release_new = asyncio.Event(), asyncio.Event(), asyncio.Event()
        row = self.row()

        async def execute(job):
            self.repo.transition(job, "done", generated=True)

        async def completed(job):
            waiting.set()
            await release_old.wait()

        worker = self.worker(execute)
        worker.completed = completed
        worker.spawn(row)
        old = worker.tasks[row["id"]]
        await asyncio.wait_for(waiting.wait(), 3)
        new = asyncio.create_task(release_new.wait())
        worker.tasks[row["id"]] = new
        release_old.set()
        await asyncio.wait_for(old, 3)
        self.assertIs(worker.tasks[row["id"]], new)
        release_new.set()
        await asyncio.wait_for(new, 3)
