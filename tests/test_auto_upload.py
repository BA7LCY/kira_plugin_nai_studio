"""仅用回环服务器和离线替身，不连接外部图床或生图服务。"""

import asyncio
import json
import unittest
from copy import deepcopy
from unittest.mock import AsyncMock, Mock

import test_studio as fixtures
from aiohttp import web
from aiohttp.test_utils import TestServer
from core.chat.message_elements import Text
from kira_plugin_nai_studio.core.backup_format import settings_snapshot
from kira_plugin_nai_studio.core.png_metadata import attach
from kira_plugin_nai_studio.core.settings import normalize, with_defaults
from kira_plugin_nai_studio.core.upload_queue import (
    UploadQueue,
    destination,
    merge_config,
)
from kira_plugin_nai_studio.core.upload_transport import (
    Retryable,
    UnknownUpload,
    UploadError,
    form_items,
    parse_link,
    upload,
)
from kira_plugin_nai_studio.main import upload_fields

LINK = "https://img.example.com/test.png"
WORKER_PARAMS = '{"prompt":"{prompt}","model":"{model}","type":"image"}'


def config(**kwargs):
    return dict(
        with_defaults({})["upload"], enabled=True, url="https://upload.example.com/new", **kwargs
    )


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    def test_only_whole_values_expand_once_and_invalid_fields_are_optional(self):
        params = {
            "caption": "{prompt}",
            "model": "{model}",
            "type": "image",
            "album": "固定-{prompt}",
            "custom": "{unknown}",
            "file": "{prompt}",
        }
        fixed = {"type": "image", "album": "固定-{prompt}", "custom": "{unknown}"}

        def render(**values):
            return dict(form_items(params, "file", values))

        self.assertEqual(render(), fixed)
        self.assertEqual(render(prompt="  ", model=123), fixed)
        self.assertEqual(
            render(prompt="{model}", model="test"), {**fixed, "caption": "{model}", "model": "test"}
        )
        self.assertEqual(render(prompt="\ud800", model="ok"), {**fixed, "model": "ok"})
        prompt, model = "星🌙" * 10922 + "月\n", "🌙" * 128
        self.assertEqual(
            render(prompt=prompt, model=model), {**fixed, "caption": prompt, "model": model}
        )
        self.assertEqual(render(prompt=prompt + "x", model=model + "x"), fixed)
        self.assertEqual(
            render(prompt="风\r\n雨\r天", model=model + "x"), {**fixed, "caption": "风\n雨\n天"}
        )

    def test_generation_fields_are_per_image_and_allowlisted(self):
        request = {"prompt": "fallback", "model": "requested", "negative_prompt": "private"}
        job = {
            "request": request,
            "image_metadata": {"source": "nai", "model": "stored"},
            "owner": "private",
        }
        raw = attach(fixtures.PNG, comment=json.dumps({"prompt": "actual", "uc": "private"}))
        self.assertEqual(upload_fields(job, raw), {"prompt": "actual", "model": "stored"})
        job["image_metadata"] = {"source": "other", "prompt": "arbitrary EXIF note"}
        self.assertEqual(
            upload_fields(job, fixtures.PNG), {"prompt": "fallback", "model": "requested"}
        )
        self.assertEqual(upload_fields({}, fixtures.PNG), {})

    async def test_timeout_redirect_and_malformed_response(self):
        release = asyncio.Event()
        seen = []

        async def respond(req):
            seen.append(req.path)
            await req.read()
            if req.path == "/slow":
                await release.wait()
            if req.path == "/redirect":
                raise web.HTTPTemporaryRedirect("/other")
            return web.Response(text="not-a-link")

        app = web.Application()
        app.router.add_post("/{path}", respond)
        async with TestServer(app, host="127.0.0.1") as server:
            cfg = config(timeout=1, format="post")
            try:
                for name, error in [
                    ("redirect", UploadError),
                    ("bad", UnknownUpload),
                    ("slow", UnknownUpload),
                ]:
                    cfg["url"] = str(server.make_url("/" + name))
                    with self.assertRaises(error):
                        await upload(cfg, "test.png", fixtures.PNG, "image/png")
            finally:
                release.set()
        self.assertEqual(seen, ["/redirect", "/bad", "/slow"])

    async def test_upload_bytes_and_headers(self):
        received = []

        async def accept(req):
            if req.content_type == "multipart/form-data":
                form = await req.post()
                data = form["picture"].file.read()
                self.assertEqual(form["album"], "art")
            else:
                data = await req.read()
            received.append((req.method, req.path, req.headers["Authorization"], data))
            if req.path.startswith("/bucket/"):
                return web.Response(status=200)
            if req.method == "PUT":
                return web.Response(text=LINK)
            return web.json_response({"result": [{"image": "/test.png"}]})

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", accept)
        async with TestServer(app, host="127.0.0.1") as server:
            base = str(server.make_url("/")).rstrip("/")
            cfg = config(
                auth_value="Demo offline",
                params='{"album":"art"}',
                file_field="picture",
                result_path="result.0.image",
                link_prefix="https://img.example.com",
            )
            cfg["url"] = base + "/upload/{filename}"
            for kind in ("multipart", "post", "put"):
                cfg["format"] = kind
                self.assertEqual(
                    await upload(cfg, "date/test.png", fixtures.PNG, "image/png"), LINK
                )
            cfg.update(
                backend="s3",
                bucket="bucket",
                endpoint=base,
                public_url="https://img.example.com",
                access_key="testid",
                secret_key="offline",
            )
            result = await upload(cfg, "a b/test.png", fixtures.PNG, "image/png")
            self.assertEqual(result, "https://img.example.com/a%20b/test.png")
        self.assertEqual([r[0] for r in received], ["POST", "POST", "PUT", "PUT"])
        self.assertEqual(received[-1][1], "/bucket/a b/test.png")
        self.assertIn("AWS4-HMAC-SHA256 Credential=testid/", received[-1][2])
        for item in received[:3]:
            self.assertEqual(item[1:3], ("/upload/test.png", "Demo offline"))
        self.assertTrue(all(r[3] == fixtures.PNG for r in received))

    def test_secrets_and_invalid_links(self):
        current = {"upload": config(auth_value="offline-value")}
        current["upload"].update(
            headers='{"Accept":"image/png"}', params=WORKER_PARAMS,
            endpoint="https://storage.example.test", access_key="demo-id", secret_key="demo-value",
        )
        self.assertNotIn("upload", settings_snapshot(current))
        self.assertEqual(merge_config({}, current), current)
        for address, keys in (("url", ("auth_value", "headers", "params")),
                              ("endpoint", ("access_key", "secret_key"))):
            for key in keys:
                with self.subTest(field=key):
                    view = deepcopy(current)
                    view["upload"][key] = "••••••••"
                    self.assertEqual(merge_config(view, current), current)
                    view["upload"][address] = "https://other.example.test"
                    for name in keys:
                        if name != key:
                            view["upload"][name] = ""
                    with self.assertRaisesRegex(ValueError, "更换上传服务"):
                        merge_config(view, current)
                    view["upload"][key] = current["upload"][key]
                    with self.assertRaisesRegex(ValueError, "更换上传服务"):
                        merge_config(view, current)
                    view["upload"][key] = ""
                    self.assertEqual(merge_config(view, current), view)
        for raw in (
            b"{}",
            b"javascript:bad",
            b"https://user:pass@example.org",
            b"https://example.org/ hi",
        ):
            with self.assertRaises(UnknownUpload):
                parse_link(raw, config())
        with self.assertRaises(ValueError):
            normalize({"upload": {"enabled": True}})


class DeliveryTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.PluginTests.asyncSetUp
    asyncTearDown = fixtures.PluginTests.asyncTearDown
    generate = fixtures.PluginTests.generate
    finish = fixtures.PluginTests.finish

    def setup_upload(self, mode="link"):
        self.plugin.plugin_cfg["upload"] = config(delivery=mode)
        self.plugin.uploads.transport = AsyncMock(return_value=LINK)
        return self.plugin.uploads.transport

    async def test_worker_batch_matches_each_original_and_reuses_links(self):
        received = {}
        calls = []

        async def accept(req):
            form = await req.post()
            self.assertFalse(req.query)
            self.assertEqual(sorted(form), ["file", "model", "prompt", "type"])
            self.assertEqual(form["type"], "image")
            data = form["file"].file.read()
            received[data] = (form["prompt"], form["model"])
            calls.append(data)
            return web.json_response({"success": True, "data": {"url": LINK}})

        app = web.Application()
        app.router.add_post("/upload", accept)
        async with TestServer(app, host="127.0.0.1") as server:
            cfg = config(delivery="link", params=WORKER_PARAMS)
            cfg["url"] = str(server.make_url("/upload"))
            self.plugin.plugin_cfg["upload"] = cfg
            expected = [("星空🌙\n蓝色，{model}", "relay-A"), ("山林\n白云", "relay-B")]
            self.plugin.client.generate.side_effect = [
                (
                    attach(fixtures.PNG, comment=json.dumps({"prompt": p, "model": m})),
                    "primary",
                    None,
                    i,
                )
                for i, (p, m) in enumerate(expected, 1)
            ]
            await self.generate(count=2)
            await self.finish()
            jobs = self.plugin.repo.jobs()
            self.assertEqual(len(jobs), 2)
            self.assertCountEqual(received.values(), expected)
            for job in jobs:
                data = self.plugin.repo.image_path(job["id"]).read_bytes()
                self.assertEqual(
                    received[data],
                    (job["image_metadata"]["prompt"], job["image_metadata"]["model"]),
                )
                self.assertEqual(job["state"], "done")
                await self.plugin.nai_retrieve(fixtures.event(), task_id=job["id"])
            self.assertEqual(len(calls), 2)
            self.assertEqual(self.ctx.send_message_chain.await_count, 4)
            self.assertEqual(cfg["params"], WORKER_PARAMS)

    async def test_history_uses_matching_request_or_omits_unavailable_fields(self):
        forms = []

        async def accept(req):
            form = dict(await req.post())
            self.assertEqual(form.pop("file").file.read(), fixtures.PNG)
            forms.append(form)
            return web.json_response({"data": {"url": LINK}})

        app = web.Application()
        app.router.add_post("/upload", accept)
        async with TestServer(app, host="127.0.0.1") as server:
            cfg = config(delivery="link", params=WORKER_PARAMS)
            cfg["url"] = str(server.make_url("/upload"))
            self.plugin.plugin_cfg["upload"] = cfg
            event = fixtures.event()
            owner = self.plugin.owner(event)
            self.ctx.sessions[event.sid] = event.session
            previous = {"prompt": "unrelated", "model": "other"}
            self.plugin.repo.save_state(owner, {"last": previous})
            long_prompt = "秋天\n" * 3000
            for request in (
                {"prompt": long_prompt, "model": "old-model"},
                {},
                {"prompt": "🌙" * 16385, "model": "ok"},
            ):
                row = self.plugin.repo.add_finished(
                    {
                        "owner": owner,
                        "sid": event.sid,
                        "batch": "",
                        "count": 1,
                        "source": "test",
                        "request": request,
                    }
                )
                self.plugin.repo.write_image(row["id"], fixtures.PNG)
                await self.plugin.nai_retrieve(event, task_id=row["id"])
                await self.plugin.nai_resend(event, image=row["id"])
            self.assertEqual(
                forms,
                [
                    {"type": "image", "prompt": long_prompt, "model": "old-model"},
                    {"type": "image"},
                    {"type": "image", "model": "ok"},
                ],
            )
            self.plugin.client.generate.assert_not_awaited()

    async def test_ordinary_host_and_non_form_never_evaluate_image_fields(self):
        received = []

        async def accept(req):
            if req.content_type == "multipart/form-data":
                fields = dict(await req.post())
                data = fields.pop("file").file.read()
            else:
                data = await req.read()
                fields = req.query
            received.append((data, dict(fields)))
            return web.json_response({"data": {"url": LINK}})

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", accept)
        async with TestServer(app, host="127.0.0.1") as server:
            cfg = config(params='{"album":"art"}')
            cfg["url"] = str(server.make_url("/upload"))
            self.plugin.plugin_cfg["upload"] = cfg
            metadata = Mock(return_value={"prompt": "not-for-url", "model": "secret-model"})
            for kind in ("multipart", "post", "put", "s3"):
                if kind == "s3":
                    cfg.update(
                        backend="s3",
                        bucket="bucket",
                        endpoint=str(server.make_url("/")),
                        public_url="https://img.example.com",
                        access_key="testid",
                        secret_key="offline",
                    )
                elif kind != "multipart":
                    cfg.update(format=kind, params=WORKER_PARAMS)
                await self.plugin.uploads.schedule(
                    kind, destination(cfg), lambda: fixtures.PNG, metadata=metadata
                )
            metadata.assert_not_called()
            self.assertEqual(
                received,
                [
                    (fixtures.PNG, {"album": "art"}),
                    (fixtures.PNG, json.loads(WORKER_PARAMS)),
                    (fixtures.PNG, json.loads(WORKER_PARAMS)),
                    (fixtures.PNG, {}),
                ],
            )

    async def test_three_variants_survive_partial_upload_failure(self):
        await self.generate()
        await self.finish()
        transport = self.setup_upload()
        transport.side_effect = [UnknownUpload("超时"), LINK, LINK]
        self.ctx.send_message_chain.reset_mock()
        self.plugin.client.augment = AsyncMock(return_value=[fixtures.PNG] * 3)
        result = await self.plugin.nai_augment(fixtures.event(), effect="bg-removal")
        self.assertEqual(result["已确认链接数"], 2)
        self.assertEqual(len(result["产物"]), 3)
        self.assertEqual(transport.await_count, 3)
        self.assertEqual(self.ctx.send_message_chain.await_count, 2)
        self.assertEqual(len(self.plugin.repo.jobs()), 4)

    async def test_derived_image_and_first_resend_use_selected_batch_item(self):
        event = fixtures.event()
        self.ctx.sessions[event.sid] = event.session
        owner = self.plugin.owner(event)
        requests = [
            {"model": "nai-diffusion-4-5-full", "prompt": "selected tree"},
            {"model": "nai-diffusion-4-5-full", "prompt": "unrelated sky"},
        ]
        ids = []
        for request in requests:
            job = self.plugin.repo.add_finished(
                {
                    "owner": owner,
                    "sid": event.sid,
                    "batch": "",
                    "count": 1,
                    "request": request,
                    "source": "test",
                }
            )
            self.plugin.repo.write_image(job["id"], fixtures.PNG)
            ids.append(job["id"])
        self.plugin.repo.save_state(owner, {"last_batch": ids, "last": requests[-1]})
        transport = self.setup_upload()
        self.plugin.plugin_cfg["upload"]["params"] = WORKER_PARAMS
        await self.plugin.nai_resend(event, index=1)
        await self.plugin.nai_upscale(event, index=1, local=True)
        self.plugin.client.augment = AsyncMock(return_value=[fixtures.PNG])
        await self.plugin.nai_augment(event, effect="colorize", index=1)
        self.assertEqual(transport.await_count, 3)
        for call in transport.await_args_list:
            self.assertEqual(call.kwargs["image_fields"], requests[0])
        self.plugin.client.generate.assert_not_awaited()

    async def test_local_upscale_only_sends_link(self):
        await self.generate()
        await self.finish()
        transport = self.setup_upload()
        self.ctx.send_message_chain.reset_mock()
        result = await self.plugin.nai_upscale(fixtures.event(), local=True)
        self.assertIn("链接", result["投递"])
        self.ctx.send_message_chain.assert_awaited_once()
        self.assertEqual(self.ctx.send_message_chain.await_args.args[1].message_list[0].text, LINK)
        transport.assert_awaited_once()
        self.plugin.client.generate.assert_awaited_once()

    async def test_image_reply_does_not_wait(self):
        start, release = asyncio.Event(), asyncio.Event()

        async def slow(*args, image_fields):
            start.set()
            await release.wait()
            return LINK

        transport = self.setup_upload("image")
        self.plugin.plugin_cfg["upload"]["params"] = WORKER_PARAMS
        transport.side_effect = slow
        await self.generate()
        await asyncio.wait_for(start.wait(), 15)
        await asyncio.wait_for(self.finish(), 15)
        self.ctx.send_message_chain.assert_awaited_once()
        self.ctx.event_bus.publish.assert_awaited_once()
        self.assertFalse(release.is_set())
        (job,) = self.plugin.repo.jobs()
        self.assertEqual(job["state"], "done")
        self.assertEqual(
            transport.await_args.args[2], self.plugin.repo.image_path(job["id"]).read_bytes()
        )
        release.set()
        await asyncio.gather(*self.plugin.uploads.pending.values())
        fields = transport.await_args.kwargs["image_fields"]
        self.assertEqual(fields, {k: job["request"][k] for k in ("prompt", "model")})

    async def test_one_generation_slot_two_images_partial_failure(self):
        self.plugin.worker.semaphore = asyncio.Semaphore(1)
        start, release = asyncio.Event(), asyncio.Event()

        async def slow(*args):
            if not start.is_set():
                start.set()
                await release.wait()
                return LINK
            raise UnknownUpload("超时")

        transport = self.setup_upload()
        transport.side_effect = slow
        both = asyncio.Event()

        async def generate(*args, **kwargs):
            if self.plugin.client.generate.await_count == 2:
                both.set()
            return fixtures.PNG, "primary", None, 7

        self.plugin.client.generate.side_effect = generate
        await self.generate(count=2)
        await asyncio.wait_for(start.wait(), 15)
        await asyncio.wait_for(both.wait(), 15)
        self.ctx.send_message_chain.assert_not_awaited()
        release.set()
        await self.finish()
        self.assertEqual(
            sorted(j["state"] for j in self.plugin.repo.jobs()), ["done", "send_uncertain"]
        )
        self.assertEqual(transport.await_count, 2)
        self.ctx.send_message_chain.assert_awaited_once()
        (element,) = self.ctx.send_message_chain.await_args.args[1].message_list
        self.assertIsInstance(element, Text)
        self.assertEqual(element.text, LINK)
        self.ctx.event_bus.publish.assert_awaited_once()
        extra = self.ctx.event_bus.publish.await_args.args[0].message.extra
        self.assertNotIn(LINK, str(extra))
        self.assertIn("链接", str(extra))

    async def test_history_first_upload_and_reuse_after_restart(self):
        await self.generate()
        await self.finish()
        (job,) = self.plugin.repo.jobs()
        transport = self.setup_upload()
        event = fixtures.event()
        with self.assertRaises(ValueError):
            await self.plugin.nai_retrieve(fixtures.event(user="other"), task_id=job["id"])
        transport.assert_not_awaited()
        await asyncio.gather(
            *(self.plugin.nai_retrieve(event, task_id=job["id"]) for _ in range(2))
        )
        await self.plugin.uploads.close()
        self.plugin.uploads = UploadQueue(
            self.tmp.name,
            lambda: self.plugin.plugin_cfg["upload"],
            self.plugin.uploads.log,
            transport=transport,
        )
        await self.plugin.nai_resend(event)
        transport.assert_awaited_once()
        self.assertEqual(self.ctx.send_message_chain.await_args.args[1].message_list[0].text, LINK)
        self.plugin.client.generate.assert_awaited_once()

    async def test_unknown_never_retried_and_disabled_reverts(self):
        transport = self.setup_upload()
        transport.side_effect = UnknownUpload("超时")
        await self.generate()
        await self.finish()
        (job,) = self.plugin.repo.jobs()
        self.assertTrue(job["upload_failed"])
        with self.assertRaises(UnknownUpload):
            await self.plugin.uploads.schedule(
                job["id"], destination(self.plugin.plugin_cfg["upload"]), lambda: fixtures.PNG
            )
        self.ctx.send_message_chain.assert_not_awaited()
        self.plugin.plugin_cfg["upload"]["enabled"] = False
        await self.plugin.nai_retrieve(fixtures.event(), task_id=job["id"])
        self.assertNotIsInstance(
            self.ctx.send_message_chain.await_args.args[1].message_list[0], Text
        )
        transport.assert_awaited_once()

    async def test_disabled_mid_generation_never_falls_back(self):
        transport = self.setup_upload()
        await self.generate()
        self.plugin.plugin_cfg["upload"]["enabled"] = False
        await self.finish()
        self.ctx.send_message_chain.assert_not_awaited()
        transport.assert_not_awaited()
        self.assertEqual(self.plugin.repo.jobs()[0]["state"], "send_uncertain")

    async def test_link_send_failure_reuses_upload(self):
        transport = self.setup_upload()
        self.ctx.send_message_chain.return_value = fixtures.KiraIMSentResult(ok=False)
        await self.generate()
        await self.finish()
        (job,) = self.plugin.repo.jobs()
        self.assertFalse(job["upload_failed"])
        self.assertEqual(job["state"], "send_uncertain")
        self.ctx.send_message_chain.return_value = fixtures.KiraIMSentResult(ok=True)
        await self.plugin.nai_retrieve(fixtures.event(), task_id=job["id"])
        transport.assert_awaited_once()
        self.plugin.client.generate.assert_awaited_once()

    async def test_retry_and_queue_limit(self):
        transport = self.setup_upload()
        transport.side_effect = [Retryable("连接失败"), LINK]
        queue = self.plugin.uploads
        queue.capacity = 1
        target = destination(self.plugin.plugin_cfg["upload"])
        task = queue.schedule("first", target, lambda: fixtures.PNG)
        self.assertIs(task, queue.schedule("first", target, lambda: fixtures.PNG))
        with self.assertRaises(UploadError):
            queue.schedule("second", target, lambda: fixtures.PNG)
        self.assertEqual(await task, LINK)
        self.assertEqual(transport.await_count, 2)
        self.assertEqual(transport.await_args_list[0].args[1], transport.await_args_list[1].args[1])
