"""真实入队后辅助记录失败不得重复接单，只用合成数据与本地队列。"""

import json
import logging
import unittest
from unittest.mock import Mock, patch

from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.main import StudioTool
from kira_plugin_nai_studio.tests import test_studio as fixtures


def reply(result):
    """统一读取工具回包：执行层现返回字典，旧字符串形态仍兼容。"""
    return result if isinstance(result, dict) else json.loads(result)


class SubmissionAcceptanceTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.PluginTests.asyncSetUp
    asyncTearDown = fixtures.PluginTests.asyncTearDown

    def setup_queue(self):
        self.plugin.worker.spawn = Mock()
        self.event = fixtures.event(user="alice")
        self.caller = self.plugin.invocations.capture(self.event).context.caller
        self.plugin.extra(self.event)

    def recipe(self):
        return self.plugin.recipe_service.save(
            self.caller, "scene", {"model": "nai4c", "prompt": "a tree", "seed": 42},
        )

    def accepted(self, result, count=1):
        self.assertEqual(reply(result)["状态"], "已提交")
        self.assertEqual(len(self.plugin.repo.jobs(self.caller.owner)), count)
        self.assertTrue(self.event.extra["nai_studio_submitted"])
        self.plugin.client.generate.assert_not_awaited()

    async def test_generate_state_write_failure_preserves_claim_and_reports_acceptance(self):
        self.setup_queue()
        self.event.extra["nai_studio_claims"] = {"unrelated": "preparing"}
        with patch.object(self.plugin.repo, "save_state", side_effect=OSError("state unavailable")):
            result = await self.plugin.nai_generate(self.event, prompt="a tree", raw=True)
            repeated = await self.plugin.nai_generate(self.event, prompt="a tree", raw=True)
        self.accepted(result)
        self.assertIn("请勿重复提交", reply(result)["说明"])
        self.assertIn("本轮相同请求", repeated)
        self.assertEqual(self.event.extra["nai_studio_claims"]["unrelated"], "preparing")
        self.assertIn("submitted", self.event.extra["nai_studio_claims"].values())

    async def test_recipe_state_write_failure_cannot_release_an_accepted_claim(self):
        self.setup_queue()
        item = self.recipe()
        with patch.object(self.plugin.repo, "save_state", side_effect=OSError("state unavailable")):
            result = await self.plugin.nai_generate(self.event, recipe=item.id)
            repeated = await self.plugin.nai_generate(self.event, recipe=item.id)
        self.accepted(result)
        self.assertIn("本轮相同请求", repeated)
        self.assertEqual(self.plugin.repo.jobs()[0]["source_recipe"]["revision"], 1)

    async def test_selected_roll_state_write_failure_cannot_enqueue_again(self):
        self.setup_queue()
        item = self.recipe()
        with patch.object(self.plugin.repo, "save_state", side_effect=OSError("state unavailable")):
            result = await self.plugin.nai_reroll(self.event, recipe=item.id, count=2)
            repeated = await self.plugin.nai_reroll(self.event, recipe=item.id, count=2)
        self.accepted(result, count=2)
        self.assertIn("本轮相同请求", repeated)
        self.assertTrue(all(job["source_roll"]["id"] == item.id for job in self.plugin.repo.jobs()))

    async def test_auxiliary_state_read_failure_is_reported_after_acceptance(self):
        self.setup_queue()
        with patch.object(self.plugin.repo, "state", side_effect=OSError("read unavailable")):
            result = await self.plugin.submit(self.event, ImageRequest("nai4c", "a tree"), "a tree", 1)
        self.accepted(result)
        self.assertIn("请勿重复提交", reply(result)["说明"])

    async def test_ack_record_failure_preserves_known_acceptance(self):
        self.setup_queue()
        with patch.object(self.plugin, "remember_ack", side_effect=OSError("ack unavailable")):
            result = await self.plugin.nai_generate(self.event, prompt="a tree", raw=True)
            repeated = await self.plugin.nai_generate(self.event, prompt="a tree", raw=True)
        self.accepted(result)
        self.assertIn("请勿重复提交", reply(result)["说明"])
        self.assertIn("本轮相同请求", repeated)
        self.assertEqual(self.plugin.repo.state(self.caller.owner)["last_batch"], [self.plugin.repo.jobs()[0]["id"]])

    async def test_current_tool_does_not_resubmit_after_failed_post_acceptance_record(self):
        self.setup_queue()
        tool = self.plugin.tools(self.event)[0]
        self.assertEqual(tool.name, "nai")
        with patch.object(self.plugin.repo, "save_state", side_effect=OSError("state unavailable")):
            result = await tool.execute(self.event, action="generate", prompt="a tree", raw=True)
            repeated = await tool.execute(self.event, action="generate", prompt="a tree", raw=True)
        self.accepted(result)
        self.assertIn("本轮相同请求", repeated)
        self.assertEqual(self.plugin.worker.spawn.call_count, 1)

    async def test_spawn_failure_after_database_acceptance_does_not_resubmit(self):
        self.setup_queue()
        self.plugin.worker.spawn.side_effect = RuntimeError("scheduler unavailable")
        result = await StudioTool(self.plugin, "nai_generate", "", {}).execute(self.event, prompt="a tree", raw=True)
        repeated = await self.plugin.nai_generate(self.event, prompt="a tree", raw=True)
        self.accepted(result)
        self.assertIn("本轮相同请求", repeated)
        self.assertEqual(self.plugin.repo.jobs()[0]["state"], "failed")
        self.assertEqual(self.plugin.worker.spawn.call_count, 1)

    async def test_state_commit_then_error_does_not_release_acceptance(self):
        self.setup_queue()
        original = self.plugin.repo.save_state
        def saved_then_failed(owner, state):
            self.assertTrue(self.event.extra["nai_studio_submitted"])
            self.assertIn("submitted", self.event.extra["nai_studio_claims"].values())
            original(owner, state)
            raise OSError("reply unavailable after saving")
        with patch.object(self.plugin.repo, "save_state", side_effect=saved_then_failed):
            result = await self.plugin.nai_generate(self.event, prompt="a tree", raw=True)
            repeated = await self.plugin.nai_generate(self.event, prompt="a tree", raw=True)
        self.accepted(result)
        self.assertIn("本轮相同请求", repeated)
        self.assertEqual(self.plugin.repo.state(self.caller.owner)["last_batch"], [self.plugin.repo.jobs()[0]["id"]])

    async def test_registered_task_is_not_failed_by_a_later_spawn_error(self):
        self.setup_queue()
        def registered_then_failed(job):
            type(self.plugin.worker).spawn(self.plugin.worker, job)
            raise RuntimeError("registration reply unavailable")
        self.plugin.worker.spawn.side_effect = registered_then_failed
        result = await self.plugin.nai_generate(self.event, prompt="a tree", raw=True)
        self.accepted(result)
        job = self.plugin.repo.jobs()[0]
        self.assertEqual(job["state"], "queued")
        self.assertIn(job["id"], self.plugin.worker.tasks)
        await fixtures.PluginTests.finish(self)
        self.assertEqual(self.plugin.client.generate.await_count, 1)
        self.assertEqual(len(self.plugin.repo.jobs()), 1)

    async def test_scheduler_and_failure_record_errors_do_not_create_another_task(self):
        self.setup_queue()
        self.plugin.worker.spawn.side_effect = RuntimeError("scheduler unavailable")
        with patch.object(self.plugin.repo, "transition", side_effect=OSError("failure record unavailable")):
            result = await self.plugin.nai_generate(self.event, prompt="a tree", raw=True)
            repeated = await self.plugin.nai_generate(self.event, prompt="a tree", raw=True)
        self.accepted(result)
        self.assertIn("本轮相同请求", repeated)
        self.assertEqual(self.plugin.repo.jobs()[0]["state"], "queued")
        self.assertEqual(self.plugin.worker.spawn.call_count, 1)

    async def test_invalid_internal_claim_is_refused_before_acceptance(self):
        self.setup_queue()
        with self.assertRaises(ValueError):
            await self.plugin.submit(self.event, ImageRequest("nai4c", "a tree"), "a tree", 1, _claim_key="missing")
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.assertFalse(self.event.extra.get("nai_studio_submitted"))

    async def test_diagnostic_failures_after_acceptance_keep_the_submitted_reply(self):
        self.setup_queue()
        from kira_plugin_nai_studio.main import logger
        class FailingAcceptedLog(logging.Handler):
            def emit(self, record):
                if record.msg.startswith(("接单 batch=", "已入队批次记录")):
                    raise OSError("accepted diagnostic unavailable")
        handler = FailingAcceptedLog()
        logger.addHandler(handler)
        try:
            with patch.object(self.plugin.repo, "save_state", side_effect=OSError("state unavailable")):
                result = await StudioTool(self.plugin, "nai_generate", "", {}).execute(self.event, prompt="a tree", raw=True)
                repeated = await self.plugin.nai_generate(self.event, prompt="a tree", raw=True)
        finally:
            logger.removeHandler(handler)
        self.accepted(result)
        self.assertIn("请勿重复提交", reply(result)["说明"])
        self.assertIn("本轮相同请求", repeated)
        self.assertEqual(self.plugin.worker.spawn.call_count, 1)

    async def test_queue_refusal_keeps_the_explicit_retry_available(self):
        self.setup_queue()
        with patch.object(self.plugin.worker, "submit", side_effect=ValueError("queue full")):
            with self.assertRaises(ValueError):
                await self.plugin.nai_generate(self.event, prompt="a tree", raw=True)
        self.assertFalse(self.event.extra.get("nai_studio_submitted"))
        self.assertEqual(self.event.extra.get("nai_studio_claims"), {})
        self.assertEqual(self.plugin.repo.jobs(), [])
        result = await self.plugin.nai_generate(self.event, prompt="a tree", raw=True)
        self.accepted(result)
