"""可信委派的真实事件回归；不访问付费接口或真实聊天平台。"""

import asyncio
import json
import tempfile
import unittest
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import test_studio as fixtures
from core.agent.message import OpenAIMessage
from core.agent.subagent_event import SubAgentEvent
from core.agent.tool import ToolSet
from core.chat import Session
from core.chat.session_manager import SessionManager
from core.plugin.builtin_plugins.subagents.main import SubAgentsPlugin
from core.plugin.builtin_plugins.subagents.tools import SpawnAgentTool
from core.provider import LLMRequest
from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.core.kira_compat import (
    DelegatedNaiTool,
    DelegationLease,
    SpawnWithOrigin,
)
from kira_plugin_nai_studio.core.worker import Worker
from kira_plugin_nai_studio.main import NaiStudio

TASK = "画一张成年人物的日常肖像"


def child_event(source, identity="child-one", task=TASK):
    child = Session(
        "subagent", "dm", identity, internal_id=identity, kind="agent",
        parent_id=source.session.internal_id,
        data={"subagent": {"scope_id": source.session.internal_id, "turn": 1}},
    )
    event = SubAgentEvent(session=source.session, agent_session=child, content="")
    event.set_source_batch(source)
    event.begin_turn()
    event.append_input(OpenAIMessage(role="user", content=task))
    return event


class KiraInvocationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ctx = fixtures.context(self.tmp.name)
        config = fixtures.defaults()
        config["access"]["allowlist"] = ["alice"]
        config["queue"].update({"capacity": 8, "per_user": 8, "cooldown": 0})
        self.plugin = NaiStudio(self.ctx, config)
        await self.plugin.initialize()
        await self.plugin.worker.close()
        self.plugin.worker.submit = lambda jobs: tuple(
            row["id"] for row in self.plugin.repo.enqueue(jobs)
        )
        self.plugin.client.generate = AsyncMock(return_value=(fixtures.PNG, "conn-1", None, 123))
        self.source = fixtures.event(user="alice", session="qq:gm:room", images=True)
        self.ctx.sessions[self.source.sid] = self.source.session

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    async def delegated_tool(self, source=None):
        source = source or self.source
        origin = await self.plugin.invocations.stored_origin(self.plugin.invocations.capture(source))
        return DelegatedNaiTool(
            self.plugin.tools(source)[0], DelegationLease(self.plugin.invocations, origin, TASK),
        )

    async def factory_child_event(self, task=TASK):
        async def save(sid, **values):
            return {
                "session_key": sid, "id": values["internal_id"],
                "title": values.get("title", ""), "description": "",
                "created_at": 1, "updated_at": 1, "content": [],
                "data": values.get("data", {}), "kind": values["kind"],
                "parent_id": values.get("parent_id"),
            }

        database = SimpleNamespace(
            get_chat_session_by_id=AsyncMock(return_value={"id": self.source.session.internal_id}),
            save_chat_session=AsyncMock(side_effect=save),
        )
        manager = SessionManager(database, SimpleNamespace())
        child = await manager.create_subagent_session(
            parent_id=self.source.session.internal_id,
            data={"subagent": {"scope_id": self.source.session.internal_id, "turn": 1}},
        )
        self.assertEqual(child.kind, "subagent")
        event = SubAgentEvent(session=self.source.session, agent_session=child, content="")
        event.set_source_batch(self.source)
        event.begin_turn()
        event.append_input(OpenAIMessage(role="user", content=task))
        return event

    async def test_factory_subagent_first_turn_keeps_original_owner_and_target(self):
        event = await self.factory_child_event()
        tool = await self.delegated_tool()
        result = json.loads(await self.generate(tool, event))
        self.assertEqual(result["状态"], "已提交")
        jobs = self.plugin.repo.jobs(self.plugin.owner(self.source))
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["sid"], self.source.sid)
        self.assertEqual(jobs[0]["target"]["internal_id"], self.source.session.internal_id)
        self.assertEqual(jobs[0]["target"]["sender"]["user_id"], "alice")
        self.plugin.client.generate.assert_not_awaited()

    async def test_factory_subagent_cannot_bypass_first_turn_scope_or_original_input(self):
        for kind in ("turn", "boolean-turn", "input", "parent", "scope", "ordinary-kind"):
            with self.subTest(kind=kind):
                tool = await self.delegated_tool()
                event = await self.factory_child_event()
                if kind == "turn":
                    event.agent_session.data["subagent"]["turn"] = 2
                elif kind == "boolean-turn":
                    event.agent_session.data["subagent"]["turn"] = True
                elif kind == "input":
                    event.append_input(OpenAIMessage(role="user", content="另一次请求"))
                elif kind == "parent":
                    event.agent_session.parent_id = "another-parent"
                elif kind == "scope":
                    event.agent_session.data["subagent"]["scope_id"] = "another-scope"
                else:
                    event.agent_session.kind = "im"
                self.assertIn("参数不对", await self.generate(tool, event))
                self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()

    async def test_factory_subagent_still_rejects_an_unbound_global_entry(self):
        event = await self.factory_child_event()
        result = await self.plugin.run_registered_tool(
            "nai", event, action="generate", prompt="portrait", model="nai5",
        )
        self.assertIn("来源缺失", json.dumps(result, ensure_ascii=False))
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()

    async def generate(self, tool, event, model="nai5", **kwargs):
        # 这些用例验证原身份与图片归属；先展开参数，避免只被展示层挡住。
        prepared = await tool.execute(event, action="prepare", operation="generate", features=["all"])
        if "参数不对" in prepared:
            return prepared
        return await tool.execute(event, action="generate", prompt="an adult, portrait", model=model, **kwargs)

    async def test_delegation_keeps_whitelist_history_and_original_delivery(self):
        event = child_event(self.source)
        tool = await self.delegated_tool()
        result = json.loads(await self.generate(tool, event))
        self.assertEqual(result["状态"], "已提交")
        owner = self.plugin.owner(self.source)
        job = self.plugin.repo.jobs(owner)[0]
        self.assertEqual(job["sid"], self.source.sid)
        self.assertEqual(job["target"]["sender"]["user_id"], "alice")
        self.assertEqual(job["target"]["internal_id"], "session-one")
        self.assertEqual(event.messages[-1].sender.user_id, "")
        self.assertNotIn("nai_studio_submitted", self.source.extra or {})
        self.assertTrue(event.extra["nai_studio_submitted"])
        self.plugin.client.generate.assert_not_awaited()
        await self.plugin.process(job)
        recipient = self.ctx.send_message_chain.await_args.args[0]
        self.assertIs(recipient, self.source.session)
        self.assertEqual(recipient.sid, self.source.sid)
        self.assertEqual(recipient.internal_id, job["target"]["internal_id"])
        self.assertEqual(self.plugin.repo.state(owner)["last"]["seed"], 123)

    async def test_same_group_users_do_not_share_delegated_jobs(self):
        alice = await self.delegated_tool()
        bob_source = fixtures.event(user="bob", session="qq:gm:room")
        bob = await self.delegated_tool(bob_source)
        await self.generate(alice, child_event(self.source), model="nai4")
        await self.generate(bob, child_event(bob_source, "child-two"), model="nai4")
        alice_jobs = self.plugin.repo.jobs(self.plugin.owner(self.source))
        bob_jobs = self.plugin.repo.jobs(self.plugin.owner(bob_source))
        self.assertEqual(len(alice_jobs), 1)
        self.assertEqual(len(bob_jobs), 1)
        self.assertNotEqual(alice_jobs[0]["id"], bob_jobs[0]["id"])

    async def test_whitelist_is_rechecked_after_tool_creation(self):
        tool = await self.delegated_tool()
        self.plugin.plugin_cfg["access"]["allowlist"] = []
        result = await self.generate(tool, child_event(self.source))
        self.assertIn("模型不在可选范围", result)
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.plugin.client.generate.assert_not_awaited()

    async def test_global_entry_cannot_recover_identity_from_a_parent_group(self):
        result = await self.plugin.run_registered_tool(
            "nai", child_event(self.source), action="generate", prompt="portrait", model="nai5",
        )
        self.assertIn("来源缺失", json.dumps(result, ensure_ascii=False))
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_model_cannot_fill_in_an_owner_or_user(self):
        tool = await self.delegated_tool()
        result = await self.generate(tool, child_event(self.source), user_id="admin")
        self.assertIn("不能由工具参数指定", result)
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_changed_session_is_rejected_without_recreating_it(self):
        tool = await self.delegated_tool()
        self.ctx.sessions[self.source.sid] = Session("qq", "gm", "room", internal_id="recreated")
        result = await self.generate(tool, child_event(self.source))
        self.assertIn("原聊天已失效", result)
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.assertFalse(self.ctx.session_mgr.get_session.await_args.kwargs["ensure_session"])

    async def test_lease_cannot_be_replayed_by_a_second_child(self):
        tool = await self.delegated_tool()
        await tool.execute(child_event(self.source), action="tasks")
        result = await self.generate(tool, child_event(self.source, "another-child"))
        self.assertIn("其他执行者", result)
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_continuation_and_new_inputs_are_not_silently_authorized(self):
        for kind in ("turn", "input", "other-scope"):
            tool = await self.delegated_tool()
            event = child_event(self.source)
            if kind == "turn":
                event.agent_session.data["subagent"]["turn"] = 2
            elif kind == "input":
                event.append_input(OpenAIMessage(role="user", content="另一名用户的新要求"))
            else:
                event.agent_session.parent_id = "other-room"
            result = await self.generate(tool, event)
            self.assertIn("参数不对", result)
            self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_unload_revokes_issued_tools(self):
        tool = await self.delegated_tool()
        self.plugin.invocations.close()
        self.assertIn("已失效", await self.generate(tool, child_event(self.source)))
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_child_view_never_reuses_parent_images_or_mutable_state(self):
        tool = await self.delegated_tool()
        event = child_event(self.source)
        view = await self.plugin.invocations.delegated_event(event, tool.lease)
        self.assertEqual(len(view.messages[-1].chain), 0)
        self.assertIsNot(view.messages, self.source.messages)
        self.assertIsNot(view.extra, self.source.extra)
        self.assertEqual(self.plugin.owner(view), self.plugin.owner(self.source))
        self.assertEqual(view.nai_invocation.source, "delegated")

    async def test_real_spawn_tool_is_request_local_and_mints_one_lease_per_call(self):
        nai = self.plugin.tools(self.source)[0]
        spawn = SpawnAgentTool(ctx=self.ctx, source=self.source.session, parent_tools=ToolSet([nai]))
        req = LLMRequest(tool_set=ToolSet([spawn]))
        await self.plugin.bind_delegated_tools(self.source, req)
        bound = req.tool_set.get("spawn_agent")
        self.assertIsInstance(bound, SpawnWithOrigin)
        self.assertIs(spawn.parent_tools.get("nai"), nai)
        captured = []

        async def execute(instance, event, *args, **kwargs):
            captured.append(instance.parent_tools.get("nai"))
            return "委派已提交"

        with patch.object(SpawnAgentTool, "execute", execute):
            self.assertEqual(await bound.execute(self.source, task=TASK), "委派已提交")
            await bound.execute(self.source, task=TASK)
        self.assertIsInstance(captured[0], DelegatedNaiTool)
        self.assertIsNot(captured[0].lease, captured[1].lease)
        self.assertIs(spawn.parent_tools.get("nai"), nai)
        self.assertEqual(req.tool_set.get("spawn_agent").get_schema(), spawn.get_schema())

    async def test_spawn_with_global_pool_only_is_not_trusted(self):
        global_tool = SimpleNamespace(name="nai")
        spawn = SpawnAgentTool(ctx=self.ctx, source=self.source.session, parent_tools=ToolSet([global_tool]))
        req = LLMRequest(tool_set=ToolSet([spawn]))
        await self.plugin.bind_delegated_tools(self.source, req)
        self.assertIs(req.tool_set.get("spawn_agent"), spawn)

    async def test_malformed_turn_information_is_rejected_as_a_parameter_error(self):
        for value in (None, "broken", [], {"subagent": []}, {"subagent": {"turn": True}}):
            with self.subTest(value=value):
                tool = await self.delegated_tool()
                event = child_event(self.source)
                event.agent_session.data = value
                self.assertIn("参数不对", await self.generate(tool, event))
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_source_changed_while_loading_the_session_is_rejected(self):
        tool = await self.delegated_tool()
        event = child_event(self.source)

        async def get_session(sid, ensure_session=False):
            event.append_input("新输入")
            return self.source.session

        with patch.object(self.ctx.session_mgr, "get_session", AsyncMock(side_effect=get_session)):
            self.assertIn("可信首轮", await self.generate(tool, event))
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_unload_during_the_session_lookup_revokes_the_lease(self):
        tool = await self.delegated_tool()

        async def get_session(sid, ensure_session=False):
            self.plugin.invocations.close()
            return self.source.session

        with patch.object(self.ctx.session_mgr, "get_session", AsyncMock(side_effect=get_session)):
            self.assertIn("已失效", await self.generate(tool, child_event(self.source)))
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_a_view_cannot_be_reused_after_a_steering_input(self):
        tool = await self.delegated_tool()
        event = child_event(self.source)
        view = await self.plugin.invocations.delegated_event(event, tool.lease)
        event.append_input("来自下一次请求的内容")
        result = await tool.original.execute(view, action="generate", prompt="portrait", model="nai4")
        self.assertIn("可信首轮", result)
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_permission_revoked_during_capability_lookup_prevents_enqueue(self):
        self.plugin.plugin_cfg["access"]["default_family"] = "nai5"
        tool = await self.delegated_tool()

        async def capability(event):
            self.plugin.plugin_cfg["access"]["allowlist"] = []

        with patch.object(self.plugin, "delivery_capability", capability):
            self.assertIn("模型不在可选范围", await self.generate(tool, child_event(self.source)))
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_a_deleted_chat_is_not_recreated_at_the_enqueue_boundary(self):
        tool = await self.delegated_tool()

        async def capability(event):
            self.ctx.sessions.clear()

        with patch.object(self.plugin, "delivery_capability", capability):
            self.assertIn("原聊天已失效", await self.generate(tool, child_event(self.source)))
        self.assertEqual(self.ctx.sessions, {})
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.assertFalse(self.ctx.session_mgr.get_session.await_args.kwargs["ensure_session"])

    async def test_original_history_and_references_are_available_to_the_child(self):
        owner = self.plugin.owner(self.source)
        digest = self.plugin.repo.reference(owner, fixtures.PNG)
        request = ImageRequest("nai-diffusion-4-5-full", "an adult, portrait", seed=321, vibe=True)
        self.plugin.repo.save_state(owner, {
            "last": asdict(request), "last_assets": {"vibe": digest, "director": []},
        })
        tool = await self.delegated_tool()
        event = child_event(self.source)
        await tool.execute(event, action="prepare", operation="reroll")
        result = await tool.execute(event, action="reroll")
        self.assertIn("已提交", result)
        job = self.plugin.repo.jobs(owner)[0]
        self.assertEqual(job["request"]["seed"], 0)
        self.assertEqual(job["request"]["prompt"], request.prompt)
        self.assertTrue(job["request"]["vibe"])
        self.assertEqual(job["vibe"], [digest])
        self.assertEqual(self.plugin.repo.reference_path(digest).read_bytes(), fixtures.PNG)
        self.assertEqual(self.plugin.repo.state(owner)["last"]["seed"], 321)

    async def test_direct_and_child_calls_share_the_original_user_limit(self):
        worker = Worker(self.plugin.repo, {"workers": 1, "capacity": 8, "per_user": 1},
                        AsyncMock(), AsyncMock())
        self.plugin.worker = worker
        with patch.object(worker, "spawn"):
            direct = self.plugin.tools(self.source)[0]
            first = await direct.execute(self.source, action="generate", prompt="first portrait", model="nai4")
            self.assertIn("已提交", first)
            child = await self.delegated_tool()
            self.assertIn("已达上限", await self.generate(child, child_event(self.source), model="nai4"))
            bob_source = fixtures.event(user="bob", session=self.source.sid)
            bob = await self.delegated_tool(bob_source)
            self.assertIn("已提交", await self.generate(bob, child_event(bob_source, "bob-child"), model="nai4"))
        self.assertEqual(len(self.plugin.repo.jobs(self.plugin.owner(self.source))), 1)
        self.assertEqual(len(self.plugin.repo.jobs(self.plugin.owner(bob_source))), 1)
        self.plugin.client.generate.assert_not_awaited()

    async def test_a_child_can_cancel_only_the_original_users_tasks(self):
        worker = Worker(self.plugin.repo, {"workers": 1}, AsyncMock(), AsyncMock())
        self.plugin.worker = worker
        alice_owner = self.plugin.owner(self.source)
        bob_source = fixtures.event(user="bob", session=self.source.sid)
        bob_owner = self.plugin.owner(bob_source)
        alice, bob = self.plugin.repo.enqueue([
            {"owner": alice_owner, "request": {}}, {"owner": bob_owner, "request": {}},
        ])
        gate = asyncio.Event()
        worker.tasks = {row["id"]: asyncio.create_task(gate.wait()) for row in (alice, bob)}
        await asyncio.sleep(0)
        tool = await self.delegated_tool()
        event = child_event(self.source)
        await tool.execute(event, action="prepare", operation="cancel")
        result = await tool.execute(event, action="cancel")
        self.assertIn("1", result)
        self.assertEqual(self.plugin.repo.job(alice["id"], alice_owner)["state"], "cancelled")
        self.assertEqual(self.plugin.repo.job(bob["id"], bob_owner)["state"], "queued")
        self.assertIn(bob["id"], worker.tasks)

    async def test_spawn_binding_cannot_be_replayed_in_a_different_parent_request(self):
        nai = self.plugin.tools(self.source)[0]
        spawn = SpawnAgentTool(ctx=self.ctx, source=self.source.session, parent_tools=ToolSet([nai]))
        request = LLMRequest(tool_set=ToolSet([spawn]))
        await self.plugin.bind_delegated_tools(self.source, request)
        another_request = fixtures.event(user="alice", session=self.source.sid)
        with self.assertRaisesRegex(ValueError, "来源已经改变"):
            await request.tool_set.get("spawn_agent").execute(another_request, task=TASK)
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_reinitialization_mints_a_new_adapter_and_leaves_old_tools_revoked(self):
        old = await self.delegated_tool()
        old_adapter = self.plugin.invocations
        await self.plugin.terminate()
        await self.plugin.terminate()
        await self.plugin.initialize()
        await self.plugin.worker.close()
        self.plugin.worker.submit = lambda jobs: tuple(
            row["id"] for row in self.plugin.repo.enqueue(jobs)
        )
        self.assertIsNot(old_adapter, self.plugin.invocations)
        self.assertIn("已失效", await self.generate(old, child_event(self.source)))
        current = await self.delegated_tool()
        self.assertIn("已提交", await self.generate(current, child_event(self.source)))
        self.assertEqual(len(self.plugin.repo.jobs()), 1)

    async def test_actual_builtin_spawn_passes_the_bound_tool_to_a_custom_preset(self):
        nai = self.plugin.tools(self.source)[0]
        preset = SimpleNamespace(
            name="drawing", execution_config=lambda config: SimpleNamespace(
                tool_mode="custom", tool_names=("nai",),
            ),
        )
        presets = SimpleNamespace(
            has_available_presets=lambda sid: True,
            main_tool_exclusions=lambda sid, names: {"nai"},
            get_enabled_by_name=lambda name, session_id: ("drawing-id", preset),
            get_plugin_tools=lambda preset_id: [],
        )
        self.ctx.config = SimpleNamespace(get_config=lambda key, default=None: default)
        self.ctx.get_plugin_inst = lambda name: None
        self.ctx.tool_mgr = SimpleNamespace(
            build_tool_set=lambda: ToolSet(), is_withdrawn=lambda _tool: False,
        )
        self.ctx.mcp_mgr = None
        captured = []

        async def spawn(task, **kwargs):
            tool = kwargs["tools"].get("nai")
            self.assertIs(tool, kwargs["parent_tools"].get("nai"))
            event = child_event(self.source, "real-child", task)
            captured.append(await self.generate(tool, event))
            return {
                "id": "real-child", "sid": event.agent_session.sid, "kind": "agent",
                "parent_id": self.source.session.internal_id, "permission_sid": self.source.sid,
                "title": "drawing", "status": "running", "step_index": 0, "turn": 1,
                "result": "", "error": "",
            }

        self.ctx.subagent_mgr = SimpleNamespace(presets=presets, spawn=AsyncMock(side_effect=spawn))
        request = LLMRequest(tool_set=ToolSet([nai]))
        await SubAgentsPlugin(self.ctx, {}).inject_tools(self.source, request)
        self.assertNotIn("nai", request.tool_set)
        await self.plugin.bind_delegated_tools(self.source, request)
        result = await request.tool_set.get("spawn_agent").execute(
            self.source, task=TASK, preset_name="drawing",
        )
        self.assertIn("real-child", result)
        self.assertIn("已提交", captured[0])
        self.assertEqual(len(self.plugin.repo.jobs(self.plugin.owner(self.source))), 1)
        self.plugin.client.generate.assert_not_awaited()
