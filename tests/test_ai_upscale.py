"""三种外接超分的可重复验收；只使用合成图片和回环服务。"""

import asyncio
import io
import json
import os
import sys
from contextlib import asynccontextmanager

import pytest
from aiohttp import web
from kira_plugin_nai_studio.core import ai_upscale, upscale_comfy, upscale_script
from kira_plugin_nai_studio.core.backup_format import settings_snapshot
from kira_plugin_nai_studio.core.settings import normalize
from PIL import Image, PngImagePlugin


def picture(size=(8, 12), *, metadata=False):
    out = io.BytesIO()
    info = PngImagePlugin.PngInfo()
    if metadata:
        info.add_text("Comment", "do-not-send-this-metadata")
    Image.new("RGBA", size, (31, 71, 122, 152)).save(out, "PNG", pnginfo=info)
    return out.getvalue()


@asynccontextmanager
async def service(routes):
    app = web.Application()
    for method, path, handler in routes:
        app.router.add_route(method, path, handler)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        yield f"http://127.0.0.1:{runner.addresses[0][1]}"
    finally:
        await runner.cleanup()


async def form(request):
    parts = await request.multipart()
    data = {}
    async for part in parts:
        data[part.name] = (await part.read()) if part.name == "image" else (await part.text())
    return data


async def permitted():
    return None


def test_current_message_selection_and_defaults():
    assert not normalize({})["ai_upscale"]["enabled"]
    for text in (
        "帮我给这幅图超分 2 倍",
        "请用 AI 超分 nai-abc123 到四倍",
        "please AI upscale this picture",
    ):
        assert ai_upscale.requested(text)
    for text in (
        "不要给这张图做超分",
        "帮我介绍这张图怎么超分",
        "会不会给这张图擅自超分",
        "请检查 (`帮我 AI 超分这张图`)",
    ):
        assert not ai_upscale.requested(text)
    assert ai_upscale.selection("请超分第二张图，两倍") == ("", 2, 2)
    assert ai_upscale.selection("给 NAI-ABC123 做 AI 超分 4x") == ("nai-abc123", None, 4)
    assert ai_upscale.selection("请 AI 超分这张图") == ("", None, 2)
    for text in (
        "请 AI 超分这张图 3 倍",
        "AI 超分 2 倍还是 4 倍",
        "给 nai-a 和 nai-b 超分",
        "给第一张和第二张超分",
        "AI 超分第20张",
    ):
        with pytest.raises(ValueError):
            ai_upscale.selection(text)


@pytest.mark.parametrize(
    "url",
    [
        "file:///test",
        "http://name:pw@127.0.0.1/x",
        "http://127.0.0.1/a?token=x",
        "http://127.0.0.1/a#f",
        "http://127.0.0.1:0",
    ],
)
def test_address_cannot_include_credentials_or_extra_protocol(url):
    with pytest.raises(ValueError, match="完整 HTTP"):
        normalize({"ai_upscale": {"enabled": True, "backend": "http", "http_url": url}})


def test_deployment_setting_is_not_exported():
    settings = {
        "ai_upscale": {"enabled": True, "script_path": "/path/in/private/runtime"},
        "access": {"mask_grow": 9},
    }
    assert settings_snapshot(settings) == {"access": {"mask_grow": 9}}
    assert "ai_upscale" in settings


def test_image_limits_and_metadata():
    clean, size = ai_upscale.png(picture(metadata=True), factor=4)
    assert size == (8, 12)
    assert b"do-not-send-this-metadata" not in clean
    for data, factor in ((b"not an image", 2), (picture((2049, 1)), 2), (picture()[:37], 2)):
        with pytest.raises(ValueError):
            ai_upscale.png(data, factor=factor)


def test_http_end_to_end_once():
    async def work():
        calls = []

        async def consent():
            calls.append("consent")

        async def handle(request):
            calls.append("post")
            parts = await form(request)
            assert parts["scale"] == "4"
            assert b"do-not-send-this-metadata" not in parts["image"]
            with Image.open(io.BytesIO(parts["image"])) as source:
                assert source.size == (8, 12)
            return web.Response(body=picture((32, 48)), content_type="image/png")

        async with service([("POST", "/upscale", handle)]) as address:
            config = ai_upscale.options(
                {"enabled": True, "backend": "http", "http_url": address + "/upscale"}
            )
            result = await ai_upscale.Upscaler().run(
                config, picture(metadata=True), 4, before_transfer=consent
            )
        assert result.original == (8, 12) and result.size == (32, 48)
        assert calls == ["consent", "post"]

    asyncio.run(work())


@pytest.mark.parametrize(
    "reason", ["redirect", "wrong-size", "wrong-type", "timeout", "denied", "disabled"]
)
def test_http_failure_does_not_retry_or_follow_redirect(reason):
    async def work():
        calls = []

        async def destination(_):
            calls.append("redirect")
            return web.Response()

        async def handler(_):
            calls.append("post")
            if reason == "redirect":
                raise web.HTTPTemporaryRedirect("/other")
            if reason == "timeout":
                await asyncio.sleep(0.4)
            if reason == "wrong-type":
                return web.json_response({"url": "/other"})
            return web.Response(body=picture(), content_type="image/png")

        async def consent():
            if reason == "denied":
                raise ValueError("权限已经撤回")

        async with service(
            [("POST", "/upscale", handler), ("*", "/other", destination)]
        ) as address:
            config = ai_upscale.Options(
                reason != "disabled",
                "http",
                address + "/upscale",
                timeout=0.2 if reason == "timeout" else 10,
            )
            with pytest.raises(ValueError):
                await ai_upscale.Upscaler().run(config, picture(), 2, before_transfer=consent)
        assert calls == ([] if reason in {"disabled", "denied"} else ["post"])

    asyncio.run(work())


@pytest.mark.parametrize("mode", ["builtin", "custom", "wrong-file", "failed"])
def test_comfyui_binds_selected_graph_and_reads_one_result(mode):
    async def work():
        calls, wire = [], {}

        async def upload(request):
            calls.append("upload")
            parts = await request.multipart()
            image = await parts.next()
            wire["name"] = image.filename
            assert b"do-not-send-this-metadata" not in await image.read()
            assert await (await parts.next()).text() == "input"
            return web.json_response({"name": wire["name"], "subfolder": "", "type": "input"})

        async def prompt(request):
            calls.append("prompt")
            graph = (await request.json())["prompt"]
            assert graph["1"]["inputs"]["image"] == wire["name"]
            assert graph["4"]["inputs"]["width"] == 16 and graph["4"]["inputs"]["height"] == 24
            assert graph["2"]["inputs"]["model_name"] == (
                "custom.pth" if mode == "custom" else upscale_comfy.MODEL
            )
            wire["prefix"] = graph["5"]["inputs"]["filename_prefix"]
            return web.json_response({"prompt_id": "task-1"})

        async def history(request):
            assert request.match_info["id"] == "task-1"
            calls.append("history")
            if calls.count("history") == 1:
                return web.json_response({})
            name = "old_00001_.png" if mode == "wrong-file" else wire["prefix"] + "_00001_.png"
            record = {
                "outputs": {
                    "5": {"images": [{"filename": name, "type": "output", "subfolder": ""}]}
                },
                "status": {
                    "completed": True,
                    "status_str": "error" if mode == "failed" else "success",
                },
            }
            return web.json_response({"task-1": record})

        async def view(request):
            calls.append("view")
            assert dict(request.query) == {
                "filename": wire["prefix"] + "_00001_.png",
                "subfolder": "",
                "type": "output",
            }
            return web.Response(body=picture((16, 24)), content_type="image/png")

        routes = [
            ("POST", "/upload/image", upload),
            ("POST", "/prompt", prompt),
            ("GET", "/history/{id}", history),
            ("GET", "/view", view),
        ]
        async with service(routes) as address:
            graph = upscale_comfy.validate_workflow("")
            graph["2"]["inputs"]["model_name"] = "custom.pth"
            config = ai_upscale.options(
                {
                    "enabled": True,
                    "comfy_url": address,
                    "workflow": json.dumps(graph) if mode == "custom" else "",
                }
            )
            operation = ai_upscale.Upscaler().run(
                config, picture(metadata=True), 2, before_transfer=permitted
            )
            if mode in {"wrong-file", "failed"}:
                with pytest.raises(ValueError):
                    await operation
            else:
                assert (await operation).size == (16, 24)
        assert calls == ["upload", "prompt", "history", "history"] + (
            [] if mode in {"wrong-file", "failed"} else ["view"]
        )

    asyncio.run(work())


def test_comfyui_rejects_ui_json_and_ambiguous_bindings():
    for value in ('{"nodes":[]}', '{"x":{},"x":{}}', '{"x":{}}'):
        with pytest.raises(ValueError):
            upscale_comfy.validate_workflow(value)
    graph = upscale_comfy.validate_workflow("")
    graph["6"] = graph["5"]
    with pytest.raises(ValueError, match="只允许一个"):
        upscale_comfy.validate_workflow(json.dumps(graph))


def test_only_registered_python_runs(monkeypatch, tmp_path):
    script = tmp_path / "test image.py"
    script.write_text(
        "import os\nfrom pathlib import Path\nassert os.environ['NAI_SCALE'] == '4'\n"
        "assert 'PRIVATE_TEST_KEY' not in os.environ\n"
        "assert Path(os.environ['NAI_INPUT']).read_bytes().startswith(b'\\x89PNG')\n"
        f"Path(os.environ['NAI_OUTPUT']).write_bytes(bytes.fromhex('{picture((32, 48)).hex()}'))\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(upscale_script.REGISTRY, "{}")
    values = {"enabled": True, "backend": "script", "script_path": str(script)}
    with pytest.raises(ValueError, match="未由 Kira 部署者登记"):
        ai_upscale.options(values)
    monkeypatch.setenv(upscale_script.REGISTRY, json.dumps({str(script): sys.executable}))
    monkeypatch.setenv("PRIVATE_TEST_KEY", "fixture-must-not-pass")
    result = asyncio.run(
        ai_upscale.Upscaler().run(
            ai_upscale.options(values), picture(), 4, before_transfer=permitted
        )
    )
    assert result.size == (32, 48)


@pytest.mark.skipif(os.name != "nt", reason=".bat 仅 Windows")
def test_registered_windows_bat_with_space(monkeypatch, tmp_path):
    script = tmp_path / "test image.bat"
    script.write_bytes(
        b'@echo off\r\nif not "%NAI_SCALE%"=="2" exit /b 3\r\ncopy /b "%~dp0result.png" "%NAI_OUTPUT%" >nul\r\n'
    )
    (tmp_path / "result.png").write_bytes(picture((16, 24)))
    monkeypatch.setenv(upscale_script.REGISTRY, json.dumps({str(script): None}))
    values = {"enabled": True, "backend": "script", "script_path": str(script)}
    result = asyncio.run(
        ai_upscale.Upscaler().run(
            ai_upscale.options(values), picture(), 2, before_transfer=permitted
        )
    )
    assert result.size == (16, 24)


def test_timeout_releases_local_script(monkeypatch, tmp_path):
    script = tmp_path / "wait.py"
    script.write_text("import time\ntime.sleep(90)\n", encoding="utf-8")
    monkeypatch.setenv(upscale_script.REGISTRY, json.dumps({str(script): sys.executable}))

    async def work():
        with pytest.raises(asyncio.TimeoutError):
            await upscale_script.upscale(str(script), picture(), 2, timeout=0.25)

    asyncio.run(work())
