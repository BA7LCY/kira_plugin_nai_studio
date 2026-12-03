"""费用说明只用持久证据；队列、批次统计和清理全部使用合成数据。"""

import asyncio
import json
import tempfile
import unittest
from dataclasses import asdict
from unittest.mock import AsyncMock, Mock, patch

import test_studio as fixtures
from kira_plugin_nai_studio.core import repository as repository_module
from kira_plugin_nai_studio.core.client import RemoteError
from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.core.repository import Repository
from kira_plugin_nai_studio.core.worker import Worker
from kira_plugin_nai_studio.main import NaiStudio


class CostEvidenceTests(unittest.TestCase):
    def test_cancelled_after_generation_never_claims_no_charge(self):
        word = NaiStudio.failure_word({
            "state": "cancelled", "request_started": True, "generated": True,
        })
        self.assertIn("可能已经扣费", word)
        self.assertNotIn("没有扣费", word)

    def test_local_failure_after_request_never_claims_no_charge(self):
        word = NaiStudio.failure_word({
            "state": "failed", "error": "[io] disk full", "request_started": True,
        })
        self.assertIn("可能已经扣费", word)

    def test_cancelled_before_request_has_explicit_zero_request_evidence(self):
        word = NaiStudio.failure_word({
            "state": "cancelled", "request_started": False, "generated": False,
        })
        self.assertEqual(word, "取消了，没有扣费")

    def test_old_terminal_state_alone_is_not_payment_evidence(self):
        for state in ("cancelled", "failed", "uncertain", "send_uncertain"):
            with self.subTest(state=state):
                word = NaiStudio.failure_word({"state": state, "error": "[io] local error"})
                self.assertIn("可能已经扣费", word)
                self.assertNotIn("没有扣费", word)

    def test_explicit_unaccepted_result_is_safe_but_cannot_override_generated(self):
        safe = {"state": "failed", "error": "[provider_error] rejected", "unaccepted": True}
        self.assertIn("没有扣费", NaiStudio.failure_word(safe))
        self.assertIn("可能已经扣费", NaiStudio.failure_word({**safe, "generated": True}))

    def test_no_connection_precheck_keeps_its_existing_safe_wording(self):
        self.assertIn("没有扣费", NaiStudio.failure_word({
            "state": "uncertain", "error": "还没有可用的图片接口",
        }))


class QueueHardeningTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ctx = fixtures.context(self.tmp.name)
        config = fixtures.defaults()
        config["access"]["allowlist"] = ["alice"]
        config["queue"].update({"capacity": 8, "per_user": 8, "cooldown": 0})
        self.plugin = NaiStudio(self.ctx, config)
        await self.plugin.initialize()
        await self.plugin.worker.close()
        self.event = fixtures.event(user="alice")
        self.ctx.sessions[self.event.sid] = self.event.session
        self.owner = self.plugin.owner(self.event)
        _, self.target = await self.plugin._submission_context(self.event)
        self.plugin.client.generate = AsyncMock(return_value=(fixtures.PNG, "conn-1", None, 123))

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    def enqueue(self, count=1, batch="synthetic-batch", **extra):
        rows = self.plugin.repo.enqueue([{
            "owner": self.owner, "sid": self.event.sid, "batch": batch, "count": count,
            "request": asdict(ImageRequest(model="nai5", prompt="portrait")),
            "target": self.target, **extra,
        } for _ in range(count)])
        for index, row in enumerate(rows):
            row["created"] = 1000 + index
            self.plugin.repo.transition(row, row["state"])
        return rows

    def test_enqueue_initializes_progress_and_does_not_trust_payload_flags(self):
        row = self.enqueue(request_started=True, generated=True, unaccepted=True)[0]
        stored = self.plugin.repo.job(row["id"], self.owner)
        self.assertIs(stored["request_started"], False)
        self.assertIs(stored["generated"], False)
        self.assertIs(stored["unaccepted"], False)

    def test_queue_positions_are_fifo_and_do_not_include_self(self):
        rows = self.enqueue(3)
        overview = self.plugin.queue_overview()
        waiting = {row["id"]: row["waiting"] for row in overview["recent"]}
        self.assertEqual([waiting[row["id"]] for row in rows], [0, 1, 2])
        self.assertEqual(overview["queued"], 3)
        self.assertEqual(overview["running"], 0)

    def test_queue_and_status_do_not_decode_all_history(self):
        self.enqueue(3)
        with patch.object(self.plugin.repo, "jobs", side_effect=AssertionError("whole history decoded")):
            overview = self.plugin.queue_overview()
            facts = self.plugin.queue_facts()
        self.assertEqual(overview["queued"], 3)
        self.assertEqual(facts["排队"], "前面还有 3 个")

    def test_reference_maintenance_does_not_expand_unrelated_task_or_state_json(self):
        request = asdict(ImageRequest(model="nai5", prompt="p" * 2048, reference="8" * 64))
        self.enqueue(96, request=request, reference="1" * 64, vibe="2" * 64,
                     director=["3" * 64], source_images={
                         "image": "4" * 64, "vibe": "5" * 64,
                         "parameters": "6" * 64, "director": ["7" * 64],
                     })
        self.plugin.repo.save_state(self.owner, {
            "last": {"prompt": "q" * 2048, "reference": "9" * 64},
            "last_assets": {"vibe": "a" * 64, "director": ["b" * 64]},
        })
        (self.plugin.repo.root / "references").mkdir(exist_ok=True)
        original = repository_module.json.loads
        with patch.object(repository_module.json, "loads", wraps=original) as decode:
            live = self.plugin.repo.live_references()
            removed = self.plugin.repo.purge_orphan_references(3600)
            self.assertEqual(decode.call_count, 0, "引用维护不应解码完整任务或状态")
        self.assertEqual(live, {character * 64 for character in "123456789ab"})
        self.assertEqual(removed, 0)

    async def test_ready_delivery_keeps_generated_evidence_without_new_request(self):
        row = self.enqueue()[0]
        self.plugin.repo.write_image(row["id"], fixtures.PNG)
        self.plugin.repo.transition(row, "ready", generated=True)
        await self.plugin.process(row)
        stored = self.plugin.repo.job(row["id"], self.owner)
        self.assertIs(stored["generated"], True)
        self.assertEqual(stored["state"], "done")
        self.plugin.client.generate.assert_not_awaited()
        self.ctx.send_message_chain.assert_awaited_once()

    async def test_generation_evidence_precedes_local_image_write_failure(self):
        row = self.enqueue()[0]
        with patch.object(self.plugin.repo, "write_image", side_effect=OSError("synthetic disk failure")):
            with self.assertRaises(OSError):
                await self.plugin.process(row)
        stored = self.plugin.repo.job(row["id"], self.owner)
        self.assertIs(stored["request_started"], True)
        self.assertIs(stored["generated"], True)
        self.assertEqual(stored["seed"], 123)
        self.assertIn("可能已经扣费", NaiStudio.failure_word({**stored, "state": "failed"}))
        self.plugin.client.generate.assert_awaited_once()
        self.ctx.send_message_chain.assert_not_awaited()

    async def test_worker_requires_proof_of_unaccepted_request(self):
        for status, unaccepted, expected in ((500, False, "uncertain"), (401, True, "failed")):
            with self.subTest(status=status):
                row = self.enqueue(batch=f"status-{status}")[0]

                async def execute(job):
                    self.plugin.repo.transition(job, "requesting", request_started=True)
                    raise RemoteError("synthetic remote error", status=status, unaccepted=unaccepted)

                worker = Worker(self.plugin.repo, self.plugin.plugin_cfg["queue"], execute, AsyncMock())
                await worker.run(row)
                stored = self.plugin.repo.job(row["id"], self.owner)
                self.assertEqual(stored["state"], expected)
                self.assertIs(stored["unaccepted"], unaccepted)
                self.assertGreater(stored["started"], 0)
                self.assertGreaterEqual(stored["finished"], stored["started"])

    async def test_worker_writes_elapsed_time_for_normal_execution(self):
        row = self.enqueue()[0]

        async def execute(job):
            await asyncio.sleep(0.02)
            self.plugin.repo.transition(job, "done", generated=True)

        worker = Worker(self.plugin.repo, self.plugin.plugin_cfg["queue"], execute, AsyncMock())
        await worker.run(row)
        stored = self.plugin.repo.job(row["id"], self.owner)
        self.assertGreater(stored["finished"], stored["started"])
        self.assertIsNotNone(self.plugin.queue_overview()["seconds"])

    async def test_batch_notice_counts_before_retention_trims_rows(self):
        rows = self.enqueue(4)
        for row in rows:
            self.plugin.repo.write_image(row["id"], fixtures.PNG)
            self.plugin.repo.transition(row, "done", generated=True)

        def trim(*_):
            with self.plugin.repo.connect() as db:
                db.executemany("DELETE FROM tasks WHERE id=?", [(row["id"],) for row in rows[:-1]])
            return 3

        with patch.object(self.plugin.repo, "enforce_image_limit", side_effect=trim), \
                patch.object(self.plugin.repo, "purge_orphan_images", return_value=0), \
                patch.object(self.plugin.repo, "purge_orphan_references", return_value=0):
            await self.plugin.completed(rows[-1])
        self.ctx.event_bus.publish.assert_awaited_once()
        notice = self.ctx.event_bus.publish.await_args.args[0]
        facts = notice.message.extra["nai_studio_facts"]
        self.assertEqual(sum("画好了" in fact for fact in facts), 4)
        self.assertIn("4", json.dumps(facts, ensure_ascii=False))
        self.assertEqual(len(self.plugin.repo.jobs()), 1)

    def test_retention_keeps_terminal_siblings_of_an_active_batch(self):
        rows = self.enqueue(4)
        for row in rows[:-1]:
            self.plugin.repo.write_image(row["id"], fixtures.PNG)
            self.plugin.repo.transition(row, "done", generated=True)
        with patch.object(self.plugin.repo, "_remove_identity_files", new=Mock()):
            self.plugin.repo.enforce_image_limit(1)
            self.assertEqual(len(self.plugin.repo.jobs()), 4)
            self.plugin.repo.write_image(rows[-1]["id"], fixtures.PNG)
            self.plugin.repo.transition(rows[-1], "done", generated=True)
            self.plugin.repo.enforce_image_limit(1)
        self.assertEqual(len(self.plugin.repo.jobs()), 1)
        for row in rows:
            self.assertTrue(self.plugin.repo.image_path(row["id"]).is_file())

    async def test_initialization_takes_instance_lock_before_any_cleanup(self):
        other = NaiStudio(self.ctx, self.plugin.plugin_cfg)
        with patch.object(Worker, "start", side_effect=ValueError("synthetic occupied lock")), \
                patch.object(Repository, "enforce_image_limit", new=Mock()) as trim, \
                patch.object(Repository, "purge_orphan_images", new=Mock()) as purge:
            with self.assertRaises(ValueError):
                await other.initialize()
            trim.assert_not_called()
            purge.assert_not_called()
        await other.terminate()


if __name__ == "__main__":
    unittest.main()
