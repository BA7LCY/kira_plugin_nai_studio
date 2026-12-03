"""直调动作的回包必须是带「状态」的字典（T2-b）。

插件自己不写聊天句子，模型只能看到动作回包里的字段；回包缺「状态」或干脆是空串，
模型就无从判断成败。这里守住两件事：每个动作都能被直调并且回包带状态，
动作没写回包时按缺陷报出来，而不是编一句话顶上。
"""

import tempfile
import unittest
from unittest.mock import AsyncMock

import test_studio as fixtures
from kira_plugin_nai_studio.main import NaiStudio

# 本轮固定的动作清单：常驻 21 个，点名 AI 超分时才多挂一个 ai_upscale。
ACTIONS = (
    "presets",
    "fragments",
    "select",
    "find",
    "tasks",
    "cancel",
    "retrieve",
    "resend",
    "inspect",
    "assets",
    "recipes",
    "status",
    "generate",
    "edit",
    "reroll",
    "upscale",
    "inpaint",
    "outpaint",
    "augment",
    "sample",
    "ai_upscale",
    "tags",
)


class ToolReplyShapeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ctx = fixtures.context(self.tmp.name)
        config = fixtures.defaults()
        config["access"]["allowlist"] = ["alice"]
        config["access"]["extra_image_tools"] = True
        config["ai_upscale"]["enabled"] = True
        self.plugin = NaiStudio(self.ctx, config)
        await self.plugin.initialize()
        await self.plugin.worker.close()
        self.event = fixtures.event(user="alice", text="用 AI 超分这张图 2 倍")
        self.ctx.sessions[self.event.sid] = self.event.session

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    def catalog_names(self):
        return [
            spec.name.removeprefix("nai_")
            for spec in self.plugin.tools(self.event)[0].catalog
        ]

    def fresh(self, text):
        """每段话一个独立作用域，模拟真实对话里一条消息一轮准备。"""
        event = fixtures.event(user="alice", text=text)
        self.ctx.sessions[event.sid] = event.session
        return event

    async def call(self, action, event=None):
        return await self.plugin.run_registered_tool(
            "nai", event or self.event, action="prepare", operation=action
        )

    async def test_the_turn_exposes_the_whole_action_catalog(self):
        # 清单变了就更新用例：少一个动作说明有人把能力漏掉了。
        self.assertEqual(tuple(self.catalog_names()), ACTIONS)

    async def test_every_action_answers_with_a_status_dict(self):
        for name in ACTIONS:
            event = self.fresh(
                "用 AI 超分这张图 2 倍" if name == "ai_upscale" else f"试一下 {name} 这个动作"
            )
            prepared = await self.call(name, event)
            self.assertEqual(prepared["状态"], "已准备", (name, prepared))
            result = await self.plugin.run_registered_tool("nai", event, action=name)
            self.assertIsInstance(result, dict, name)
            self.assertTrue(result.get("状态"), (name, result))

    async def test_read_only_actions_get_a_status_too(self):
        # 这些动作本来只回数据；补的「成功」让调用方不必按动作名猜成败。
        for name in ("presets", "fragments", "find", "assets", "recipes", "status"):
            event = self.fresh(f"试一下 {name} 这个动作")
            await self.call(name, event)
            result = await self.plugin.run_registered_tool("nai", event, action=name)
            self.assertEqual(result["状态"], "成功", (name, result))

    async def test_an_empty_reply_is_reported_as_a_defect(self):
        await self.call("tasks")
        self.plugin.nai_tasks = AsyncMock(return_value=None)
        result = await self.plugin.run_registered_tool("nai", self.event, action="tasks")
        self.assertEqual(result["状态"], "参数不对")
        self.assertIn("回包缺失", result["说明"])

    async def test_an_empty_text_reply_is_reported_as_a_defect(self):
        await self.call("tasks")
        self.plugin.nai_tasks = AsyncMock(return_value="   ")
        result = await self.plugin.run_registered_tool("nai", self.event, action="tasks")
        self.assertEqual(result["状态"], "参数不对")
        self.assertIn("回包缺失", result["说明"])

    async def test_a_plain_text_reply_keeps_its_words(self):
        await self.call("tasks")
        self.plugin.nai_tasks = AsyncMock(return_value="共 2 个任务")
        result = await self.plugin.run_registered_tool("nai", self.event, action="tasks")
        self.assertEqual(result["状态"], "成功")
        self.assertEqual(result["说明"], "共 2 个任务")

    async def test_prompt_template_replies_borrow_the_status_from_facts(self):
        # 设置里填了结果提示词时回包是 {facts, instruction}，状态在 facts 里。
        await self.call("tasks")
        self.plugin.nai_tasks = AsyncMock(
            return_value={"facts": {"状态": "已提交"}, "instruction": "稍等"}
        )
        result = await self.plugin.run_registered_tool("nai", self.event, action="tasks")
        self.assertEqual(result["状态"], "已提交")
        self.assertEqual(result["instruction"], "稍等")


if __name__ == "__main__":
    unittest.main()
