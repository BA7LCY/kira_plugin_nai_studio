"""人工处置只能使用原任务，整组预检、防重复计费与原聊天权限都保留。"""

import asyncio
import tempfile
import unittest
from dataclasses import asdict
from unittest.mock import AsyncMock, patch

import test_studio as fixtures
from fastapi import HTTPException
from kira_plugin_nai_studio.core.client import RemoteError
from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.core.invocation import CallerIdentity
from kira_plugin_nai_studio.core.repository import Conflict
from kira_plugin_nai_studio.core.worker import Worker
from kira_plugin_nai_studio.main import NaiStudio, TaskResolve
from pydantic import ValidationError


class ResolveBodyTests(unittest.TestCase):
    def test_extra_fields_wrong_action_and_coerced_types_are_rejected(self):
        body = {"ids": ["a" * 32], "action": "retry", "confirm": True}
        for changes in (
            {"owner": "other"},
            {"action": "generate"},
            {"confirm": "true"},
            {"ids": [123]},
            {"ids": []},
            {"ids": ["a" * 32] * 21},
        ):
            with self.subTest(changes=changes):
                with self.assertRaises(ValidationError):
                    TaskResolve(**{**body, **changes})
        self.assertIs(TaskResolve(**body).confirm, True)


class TaskResolutionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ctx = fixtures.context(self.tmp.name)
        config = fixtures.defaults()
        config["access"].update(mode="public", allowlist=[])
        config["queue"].update(
            capacity=8, per_user=8, cooldown=0, retries=0, retry_delay=0, retry_jitter=0
        )
        self.plugin = NaiStudio(self.ctx, config)
        await self.plugin.initialize()
        await self.plugin.worker.close()
        self.plugin.worker = Worker(
            self.plugin.repo, self.plugin.plugin_cfg["queue"], self.plugin.process, AsyncMock()
        )
        self.event = fixtures.event(user="alice")
        self.ctx.sessions[self.event.sid] = self.event.session
        self.owner = self.plugin.owner(self.event)
        _, self.target = await self.plugin._submission_context(self.event)
        self.plugin.client.generate = AsyncMock(return_value=(fixtures.PNG, "conn-1", None, 77))

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    def row(self, state="failed", **extra):
        request = asdict(ImageRequest("nai4", "a cat", width=64, height=64, seed=77))
        row = self.plugin.repo.enqueue(
            [
                {
                    "owner": self.owner,
                    "sid": self.event.sid,
                    "batch": "synthetic-batch",
                    "count": 4,
                    "request": request,
                    "target": self.target,
                    **extra,
                }
            ]
        )[0]
        self.plugin.repo.transition(row, state)
        return row

    async def resolve(self, rows, action="retry", confirm=True):
        return await self.plugin.api_tasks_resolve(
            TaskResolve(ids=[row["id"] for row in rows], action=action, confirm=confirm)
        )

    async def settle(self):
        while self.plugin.worker.tasks:
            await asyncio.gather(*list(self.plugin.worker.tasks.values()))

    async def assert_rejected(self, rows, action="retry", confirm=True, status=422):
        before = {job["id"] for job in self.plugin.repo.jobs()}
        with self.assertRaises(HTTPException) as caught:
            await self.resolve(rows, action, confirm)
        self.assertEqual(caught.exception.status_code, status)
        self.assertEqual({job["id"] for job in self.plugin.repo.jobs()}, before)
        self.plugin.client.generate.assert_not_awaited()
        self.ctx.send_message_chain.assert_not_awaited()
        return caught.exception

    async def test_web_retry_uploads_saved_file_and_sends_link(self):
        self.plugin.plugin_cfg["upload"].update(enabled=True, delivery="link", url="https://example.com/upload")
        link = "https://img.example.com/demo.png"
        self.plugin.uploads.transport = AsyncMock(return_value=link)
        parent = self.row()
        await self.resolve([parent])
        await self.settle()
        child = self.plugin.repo.job(self.plugin.repo.job(parent["id"])["retried_as"])
        self.assertEqual(child["state"], "done")
        self.plugin.client.generate.assert_awaited_once()
        self.plugin.uploads.transport.assert_awaited_once()
        self.assertEqual(self.plugin.repo.image_path(child["id"]).read_bytes(),
                         self.plugin.uploads.transport.await_args.args[2])
        self.assertEqual(self.ctx.send_message_chain.await_args.args[1].message_list[0].text, link)

    async def test_retry_requires_explicit_payment_confirmation(self):
        row = self.row()
        error = await self.assert_rejected([row], confirm=False)
        self.assertIn("再次计费", error.detail)
        self.assertFalse(self.plugin.repo.job(row["id"]).get("retried_as"))

    async def test_whole_batch_is_validated_before_retry_adopt_or_drop(self):
        for action in ("retry", "adopt", "drop"):
            with self.subTest(action=action):
                first = self.row("send_uncertain" if action == "adopt" else "failed")
                if action == "adopt":
                    self.plugin.repo.write_image(first["id"], fixtures.PNG)
                invalid = self.row("done")
                await self.assert_rejected([first, invalid], action=action)
                self.assertEqual(self.plugin.repo.job(first["id"])["state"], first["state"])
                self.assertFalse(self.plugin.repo.job(first["id"]).get("retried_as"))

    async def test_duplicate_and_concurrent_retry_create_only_one_new_task(self):
        row = self.row()
        replies = await asyncio.gather(self.resolve([row, row]), self.resolve([row]))
        identifiers = {reply["results"][0]["new_id"] for reply in replies}
        self.assertEqual(len(identifiers), 1)
        await self.settle()
        self.plugin.client.generate.assert_awaited_once()
        made = self.plugin.repo.job(identifiers.pop())
        original = self.plugin.repo.job(row["id"])
        self.assertEqual(original["retried_as"], made["id"])
        self.assertEqual(made["parent"], row["id"])
        self.assertEqual(made["request"]["seed"], 77)
        self.assertEqual(made["count"], 1)
        self.assertEqual(made["state"], "done")
        self.assertEqual(made["owner"], self.owner)
        self.assertEqual(made["sid"], self.event.sid)

    async def test_manual_retry_obeys_per_user_quota_and_cooldown(self):
        row = self.row()
        active = self.row("queued")
        self.plugin.worker.config["per_user"] = 1
        with patch.object(self.plugin.worker, "start"):
            error = await self.assert_rejected([row])
        self.assertIn("当前用户", error.detail)
        self.plugin.repo.transition(active, "cancelled")
        self.plugin.worker.config.update(per_user=8, cooldown=999)
        error = await self.assert_rejected([row])
        self.assertIn("冷却中", error.detail)
        self.assertFalse(self.plugin.repo.job(row["id"]).get("retried_as"))

    async def test_missing_seed_or_reference_or_original_identity_is_not_guessed(self):
        for field in ("seed", "reference", "target"):
            with self.subTest(field=field):
                request = asdict(ImageRequest("nai4", "a cat", width=64, height=64, seed=77))
                if field == "seed":
                    request["seed"] = 0
                if field == "reference":
                    request["reference"] = "a" * 64
                row = self.row(request=request, **({"target": {}} if field == "target" else {}))
                await self.assert_rejected([row])
                self.assertFalse(self.plugin.repo.job(row["id"]).get("retried_as"))

    async def test_retry_requires_full_reference_counts_even_when_remaining_files_exist(self):
        identity = self.plugin.repo.reference(self.owner, fixtures.PNG)
        common = {"width": 64, "height": 64, "seed": 77}
        cases = (
            (ImageRequest("nai4", "a cat", vibes=({}, {}), **common), {"vibe": [identity]}),
            (
                ImageRequest(
                    "nai4",
                    "a cat",
                    director=({"description": "character"}, {"description": "character"}),
                    **common,
                ),
                {"director": [identity]},
            ),
            (ImageRequest("nai4", "a cat", **common), {"vibe": [identity]}),
        )
        for request, references in cases:
            with self.subTest(references=references):
                row = self.row(request=asdict(request), **references)
                error = await self.assert_rejected([row])
                self.assertIn("记录不完整", error.detail)
                self.assertFalse(self.plugin.repo.job(row["id"]).get("retried_as"))
        # 旧单串写法与完整的多参考都保留，不为了修缺图而拒绝有效任务。
        classic = self.row(
            request=asdict(ImageRequest("nai4", "a cat", vibe=True, **common)), vibe=identity
        )
        self.assertEqual(self.plugin.resolve_payload(classic)["vibe"], identity)
        complete = self.row(
            request=asdict(
                ImageRequest(
                    "nai4",
                    "a cat",
                    vibes=({}, {}),
                    director=({"description": "character"},),
                    **common,
                )
            ),
            vibe=[identity, identity],
            director=[identity],
        )
        payload = self.plugin.resolve_payload(complete)
        self.assertEqual(payload["vibe"], [identity, identity])
        self.assertEqual(payload["director"], [identity])

    async def test_current_permissions_are_checked_for_the_original_user(self):
        row = self.row(request=asdict(ImageRequest("nai5", "a cat", width=64, height=64, seed=77)))
        self.plugin.plugin_cfg["access"]["mode"] = "nai5_allowlist"
        error = await self.assert_rejected([row], status=403)
        self.assertIn("原用户现在不能", error.detail)

    async def test_non_admin_cannot_act_on_another_owners_task(self):
        row = self.row()
        caller = CallerIdentity("webchat", "other", "webchat:dm:other")
        with patch.object(self.plugin.invocations, "web_caller", return_value=caller):
            await self.assert_rejected([row], status=403)

    async def test_forged_stored_owner_and_missing_session_are_rejected(self):
        row = self.row(owner="b" * 64)
        await self.assert_rejected([row], status=403)
        own = self.row()
        with patch.object(self.ctx.session_mgr, "get_session", new=AsyncMock(return_value=None)):
            error = await self.assert_rejected([own])
        self.assertIn("已失效", error.detail)

    async def test_original_session_is_rechecked_when_retry_starts(self):
        row = self.row()
        with patch.object(
            self.ctx.session_mgr,
            "get_session",
            new=AsyncMock(side_effect=[self.event.session, None]),
        ):
            reply = await self.resolve([row])
            await self.settle()
        self.plugin.client.generate.assert_not_awaited()
        made = self.plugin.repo.job(reply["results"][0]["new_id"])
        self.assertEqual(made["state"], "failed")
        self.assertFalse(made["generated"])
        self.assertIn("已失效", made["error"])

    async def test_model_permissions_are_rechecked_when_retry_starts(self):
        row = self.row(request=asdict(ImageRequest("nai5", "a cat", width=64, height=64, seed=77)))
        reply = await self.resolve([row])
        self.plugin.plugin_cfg["access"]["mode"] = "nai5_allowlist"
        await self.settle()
        self.plugin.client.generate.assert_not_awaited()
        made = self.plugin.repo.job(reply["results"][0]["new_id"])
        self.assertEqual(made["state"], "failed")
        self.assertIn("原用户现在不能", made["error"])

    async def test_adopt_sends_saved_bytes_only_once_without_generating(self):
        row = self.row("send_uncertain")
        self.plugin.repo.write_image(row["id"], fixtures.PNG)
        first = await self.resolve([row], action="adopt", confirm=False)
        second = await self.resolve([row], action="adopt", confirm=False)
        self.assertTrue(first["results"][0]["ok"])
        self.assertTrue(second["results"][0]["already"])
        self.assertEqual(self.plugin.repo.job(row["id"])["state"], "done")
        self.plugin.client.generate.assert_not_awaited()
        self.ctx.send_message_chain.assert_awaited_once()

    async def test_adopt_failure_remains_uncertain_and_never_redraws(self):
        row = self.row("send_uncertain")
        self.plugin.repo.write_image(row["id"], fixtures.PNG)
        self.ctx.send_message_chain = AsyncMock(side_effect=TimeoutError())
        reply = await self.resolve([row], action="adopt")
        self.assertFalse(reply["results"][0]["ok"])
        self.assertEqual(self.plugin.repo.job(row["id"])["state"], "send_uncertain")
        self.plugin.client.generate.assert_not_awaited()
        self.ctx.send_message_chain.assert_awaited_once()

    async def test_adopt_is_registered_and_start_does_not_restore_a_second_send(self):
        row = self.row("send_uncertain")
        self.plugin.repo.write_image(row["id"], fixtures.PNG)

        async def inspect(*_, **__):
            self.assertIsNotNone(self.plugin.worker.lock)
            self.assertIn(row["id"], self.plugin.worker.tasks)
            self.plugin.worker.start()
            await asyncio.sleep(0)

        self.ctx.send_message_chain = AsyncMock(side_effect=inspect)
        await self.resolve([row], "adopt")
        await self.settle()
        self.assertEqual(self.ctx.send_message_chain.await_count, 1)
        self.assertNotIn(row["id"], self.plugin.worker.tasks)
        self.plugin.client.generate.assert_not_awaited()

    async def test_closing_plugin_cancels_manual_send_and_keeps_it_uncertain(self):
        row = self.row("send_uncertain")
        self.plugin.repo.write_image(row["id"], fixtures.PNG)
        entered = asyncio.Event()

        async def stall(*_, **__):
            entered.set()
            await asyncio.Future()

        self.ctx.send_message_chain = AsyncMock(side_effect=stall)
        resolving = asyncio.create_task(self.resolve([row], "adopt"))
        await asyncio.wait_for(entered.wait(), 3)
        await self.plugin.worker.close()
        with self.assertRaises(asyncio.CancelledError):
            await resolving
        saved = self.plugin.repo.job(row["id"])
        self.assertEqual(saved["state"], "send_uncertain")
        self.assertIn("送达情况不明", saved["error"])
        self.plugin.client.generate.assert_not_awaited()

    async def test_drop_never_generates_or_deletes_the_saved_image(self):
        row = self.row("uncertain")
        path = self.plugin.repo.write_image(row["id"], fixtures.PNG)
        await self.resolve([row], action="drop", confirm=False)
        self.assertEqual(self.plugin.repo.job(row["id"])["state"], "cancelled")
        self.assertEqual(path.read_bytes(), fixtures.PNG)
        self.plugin.client.generate.assert_not_awaited()
        self.ctx.send_message_chain.assert_not_awaited()

    def test_retry_snapshot_is_deep_and_database_parent_claim_rolls_back_as_a_group(self):
        first, second = self.row(), self.row()
        a = self.plugin.resolve_payload(first)
        b = self.plugin.resolve_payload(second)
        a["target"]["sender"]["user_id"] = "changed"
        self.assertEqual(self.plugin.repo.job(first["id"])["target"]["sender"]["user_id"], "alice")
        self.plugin.repo.transition(second, "failed", retried_as="f" * 32)
        with self.assertRaises(Conflict):
            self.plugin.repo.enqueue([a, b])
        self.assertFalse(self.plugin.repo.job(first["id"]).get("retried_as"))
        self.assertEqual(len(self.plugin.repo.jobs()), 2)

    def test_delivery_claim_and_field_only_updates_keep_current_database_state(self):
        row = self.row("send_uncertain")
        stale = dict(row)
        self.plugin.repo.claim_delivery(row)
        with self.assertRaises(Conflict):
            self.plugin.repo.claim_delivery(stale)
        self.plugin.repo.transition(stale, None, notes=["late note"])
        current = self.plugin.repo.job(row["id"])
        self.assertEqual(current["state"], "ready")
        self.assertTrue(current["manual_delivery"])
        self.assertEqual(current["notes"], ["late note"])

    async def test_process_freezes_zero_seed_and_keeps_failure_notes(self):
        request = asdict(ImageRequest("nai4", "a cat", width=64, height=64, seed=0))
        row = self.row("queued", request=request)

        async def fail(request, _reference, *, notes, **_):
            stored = self.plugin.repo.job(row["id"])
            self.assertGreater(stored["request"]["seed"], 0)
            self.assertEqual(stored["request"]["seed"], request.seed)
            self.assertTrue(stored["seed_frozen"])
            notes.extend(["first 没出图，换下一家", "second 没出图，没有别的接口"])
            raise RemoteError("all failed", 502)

        self.plugin.client.generate = AsyncMock(side_effect=fail)
        with self.assertRaises(RemoteError):
            await self.plugin.process(row)
        stored = self.plugin.repo.job(row["id"])
        self.assertEqual(len(stored["notes"]), 2)
        self.assertGreater(stored["seed"], 0)
