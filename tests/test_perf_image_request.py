"""资产准备、跳过无效参考、取消与大正文的离线协议回归。"""

import asyncio
import base64
import io
import json
import random
import threading
from unittest.mock import AsyncMock, patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from kira_plugin_nai_studio.core import precise_buckets
from kira_plugin_nai_studio.core.client import ImageClient, RemoteError
from kira_plugin_nai_studio.core.domain import DirectorReference, ImageRequest
from kira_plugin_nai_studio.core.image_request_buffers import (
    LARGE_IMAGE_JSON,
    image_work,
    json_body,
)
from PIL import Image, ImageChops


def png(image):
    with io.BytesIO() as output:
        image.save(output, format="PNG")
        return output.getvalue()


def test_ref_strip_allocates_only_the_bucket(monkeypatch):
    # 旧做法会先放大到 256×1048576；禁止测试自己分配它。
    image = Image.new("RGB", (16, 65536), "red")
    image.paste((19, 133, 199), (0, 31000, 16, 34536))
    source = png(image)
    resize = Image.Image.resize
    sizes = []

    def checked(self, size, *args, **kwargs):
        sizes.append((size, kwargs.get("box")))
        assert size == (256, 4096)
        return resize(self, size, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "resize", checked)
    output = Image.open(io.BytesIO(precise_buckets.prepare(source)))
    assert sizes == [((256, 4096), (0.0, 32640.0, 16.0, 32896.0))]
    assert output.size == (256, 4096)
    assert output.getpixel((0, 0)) == (19, 133, 199)
    assert output.getpixel((128, 2048)) == (19, 133, 199)


def test_reference_preserves_rgb_and_integer_center_crop():
    width, height = 197, 257
    source = Image.frombytes(
        "RGBA", (width, height), random.Random(12).randbytes(width * height * 4)
    )
    tw, th = precise_buckets.nearest(width, height)
    ratio = max(tw / width, th / height)
    sw, sh = max(tw, int(width * ratio + 0.5)), max(th, int(height * ratio + 0.5))
    left, top = (sw - tw) // 2, (sh - th) // 2
    expected = (
        source.convert("RGB").resize((sw, sh), Image.LANCZOS).crop((left, top, left + tw, top + th))
    )
    actual = Image.open(io.BytesIO(precise_buckets.prepare(png(source))))
    assert actual.mode == "RGB" and actual.size == (tw, th)
    # 等效源框的浮点系数可能相差一个 RGB 色阶，不允许可见像素偏移。
    assert max(maximum for _, maximum in ImageChops.difference(actual, expected).getextrema()) <= 1


def test_v5_infill_does_not_open_skipped_reference():
    async def run():
        transport = ImageClient({})
        transport.route = AsyncMock(
            return_value=[("relay", "native", "https://synthetic.invalid", ["test"], "")]
        )
        transport.generate_once = AsyncMock(return_value=(b"picture", "relay", None, 9))
        request = ImageRequest("nai5", "tree", seed=9, director=(DirectorReference("style"),))
        notes = []
        with patch.object(
            precise_buckets, "prepare", side_effect=AssertionError("重画不应解码参考")
        ):
            result = await transport.generate(
                request, reference=b"base", mask=b"mask", director_images=(b"skipped",), notes=notes
            )
        assert result[0] == b"picture"
        assert not transport.generate_once.await_args.kwargs["directors"]
        assert notes == ["当前型号重绘不带精确参考，这次只按原图和蒙版重画"]

    asyncio.run(run())


def test_fallback_reuses_encoded_references_from_worker_thread():
    async def run():
        transport = ImageClient({})
        transport.route = AsyncMock(
            return_value=[
                ("one", "native", "https://one.invalid", ["test"], ""),
                ("two", "nai", "https://two.invalid", ["test"], ""),
            ]
        )
        source = png(Image.new("RGB", (64, 64), "blue"))
        transport.post_once = AsyncMock(side_effect=[RemoteError("图片接口 HTTP 502", 502), source])
        request = ImageRequest("nai5", "tree", seed=13, director=(DirectorReference("style"),))
        ids = []
        loop_thread = threading.get_ident()

        def prepare(data):
            ids.append(threading.get_ident())
            assert data == source
            return source

        with patch.object(precise_buckets, "prepare", side_effect=prepare):
            result = await transport.generate(request, director_images=(source,))
        assert result == (source, "two", "one", 13)
        assert len(ids) == 1 and ids[0] != loop_thread
        first, second = [call.args[4]["parameters"] for call in transport.post_once.await_args_list]
        assert first == second
        assert first["director_reference_images"] == [base64.b64encode(source).decode("ascii")]
        assert first["director_reference_strength_values"] == [0.6]
        assert first["director_reference_secondary_strength_values"] == [0.0]

    asyncio.run(run())


def test_cancelled_image_thread_keeps_slot_until_actual_stop():
    async def run():
        slot = asyncio.Lock()
        started = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()

        def work():
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)

        first = asyncio.create_task(image_work(slot, work))
        await asyncio.wait_for(started.wait(), timeout=5)
        first.cancel()
        await asyncio.sleep(0)
        first.cancel()
        second = asyncio.create_task(image_work(slot, lambda: "second"))
        try:
            await asyncio.sleep(0)
            assert slot.locked() and not first.done() and not second.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert await second == "second"

    asyncio.run(run())


@pytest.mark.parametrize("multipart", [False, True])
def test_large_json_retries_once_with_same_protocol_and_body(multipart):
    payload = {
        "input": "汉字 🌲",
        "parameters": {"director_reference_images": ["A" * LARGE_IMAGE_JSON]},
    }
    expected = json.dumps(payload, ensure_ascii=not multipart).encode("utf-8")
    assert json_body(payload, ensure_ascii=not multipart) == expected

    async def run():
        bodies = []

        async def receive(request):
            if multipart:
                body = await request.multipart()
                part = await body.next()
                assert part.name == "request" and part.filename is None
                assert part.headers["Content-Type"] == "application/json"
                bodies.append(bytes(await part.read()))
                part = await body.next()
                assert part.name == "image" and await part.read() == b"test image"
                assert await body.next() is None
            else:
                assert request.content_type == "application/json"
                assert request.content_length == len(expected)
                bodies.append(await request.read())
            if len(bodies) == 1:
                return web.json_response(
                    {"message": "retry"}, status=429, headers={"Retry-After": "0"}
                )
            return web.Response(body=b"test")

        app = web.Application(client_max_size=4 * LARGE_IMAGE_JSON)
        app.router.add_post("/fixture", receive)
        async with TestServer(app) as server:
            transport = ImageClient({})
            files = [("image", "image.png", "image/png", b"test image")] if multipart else None
            with patch("kira_plugin_nai_studio.core.client.json_body", wraps=json_body) as encode:
                assert (
                    await transport.post_once(
                        "relay",
                        str(server.make_url("/")),
                        "test",
                        "/fixture",
                        payload,
                        files=files,
                        retries=1,
                    )
                    == b"test"
                )
            assert encode.call_count == 1
        assert bodies == [expected, expected]

    asyncio.run(run())
