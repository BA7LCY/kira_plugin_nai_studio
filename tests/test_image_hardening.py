"""客户端与元数据补强回归：全部为合成字节和注入传输，不访问远端。"""

import asyncio
import base64
import io
import json
import random
import struct
import unittest
import zipfile
import zlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import aiohttp
from kira_plugin_nai_studio.core import client as transport
from kira_plugin_nai_studio.core import metadata
from kira_plugin_nai_studio.core.client import ImageClient, RemoteError
from kira_plugin_nai_studio.core.domain import ImageRequest
from PIL import Image

MODEL = "nai-diffusion-4-5-full"


def picture(size=(64, 64), image_format="PNG", exif=None):
    output = io.BytesIO()
    options = {"exif": exif} if exif else {}
    Image.new("RGB", size, "#235577").save(output, image_format, **options)
    return output.getvalue()


PNG = picture()


def chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def png_chunks(*items, source=PNG):
    offset = source.rindex(b"IEND") - 4
    return source[:offset] + b"".join(items) + source[offset:]


def comment(values):
    return chunk(b"tEXt", b"Comment\x00" + json.dumps(values).encode())


def compressed(key, value, kind=b"zTXt"):
    header = key.encode() + (b"\x00\x00" if kind == b"zTXt" else b"\x00\x01\x00\x00\x00")
    return chunk(kind, header + zlib.compress(value))


def zipped(*entries):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, value in entries:
            archive.writestr(name, value)
    return output.getvalue()


def config(protocol="native", **extra):
    connections = [{
        "id": name, "name": name, "protocol": protocol,
        "base_url": "" if protocol == "novelai" else "https://synthetic.example/" +
        ("v1" if protocol == "openai" else "native"), "keys": ["synthetic-one", "synthetic-two"],
    } for name in ("first", "second")]
    return {"connections": json.dumps(connections), "chain": "[]", "breaker_cooldown": 0, **extra}


class Response:
    def __init__(self, status=200, body=PNG, error=None):
        self.status, self.body, self.error = status, body, error
        self.headers = {"X-Request-Id": "synthetic-request"}
        self.content = self

    async def iter_chunked(self, size):
        if self.error:
            raise self.error
        for offset in range(0, len(self.body), size):
            yield self.body[offset:offset + size]

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None


class Wire:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def session(self, **_):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None

    def post(self, endpoint, **options):
        self.calls.append((endpoint, options))
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer


class TransportBoundaryTests(unittest.IsolatedAsyncioTestCase):
    async def execute(self, answers, *, reference=None, protocol="native"):
        client = ImageClient(config(protocol))
        wire = Wire(answers)
        with patch.object(transport.aiohttp, "ClientSession", wire.session), patch.object(
            transport.asyncio, "sleep", new=AsyncMock()
        ):
            try:
                result = await client.generate(ImageRequest(MODEL, "synthetic", seed=73), reference)
            except RemoteError as failure:
                return client, wire, failure
        return client, wire, result

    async def test_read_timeout_falls_over_to_the_next_connection(self):
        client, wire, result = await self.execute([
            Response(error=asyncio.TimeoutError()), Response(),
        ], reference=PNG)
        self.assertEqual(result[0], PNG)
        self.assertEqual((result[1], result[2]), ("second", "first"))
        self.assertEqual(len(wire.calls), 2)
        row = client.health.snapshot()["first"]
        self.assertEqual((row["attempts"], row["successes"]), (1, 0))
        self.assertEqual(client.health.snapshot()["second"]["successes"], 1)

    async def test_disconnect_and_payload_error_fall_over(self):
        for error in (aiohttp.ServerDisconnectedError(), aiohttp.ClientPayloadError("synthetic")):
            with self.subTest(error=type(error).__name__):
                _, wire, result = await self.execute([Response(error=error), Response()])
                self.assertEqual(result[0], PNG)
                self.assertEqual((result[1], result[2]), ("second", "first"))
                self.assertEqual(len(wire.calls), 2)

    async def test_every_failed_response_falls_over_to_the_next_connection(self):
        # 只要没拿到图就换下一家接着画：408/409/425 是还没轮到出图的模糊结果，
        # 500/501 是服务端真出错，502/503/504 是网关自己坏掉。失败的那家照旧
        # 进账本，换家的经过写进任务备注。
        for status in (408, 409, 425, 500, 501, 502, 503, 504):
            with self.subTest(status=status):
                client, wire, result = await self.execute([Response(status, b"{}"), Response()])
                self.assertEqual(result[0], PNG)
                self.assertEqual((result[1], result[2]), ("second", "first"))
                self.assertEqual(len(wire.calls), 2)
                snapshot = client.health.snapshot()
                self.assertEqual(
                    (snapshot["first"]["attempts"], snapshot["first"]["successes"]), (1, 0)
                )
                self.assertEqual(
                    (snapshot["second"]["attempts"], snapshot["second"]["successes"]), (1, 1)
                )

    async def test_bad_2xx_image_and_zip_fall_over(self):
        # 2xx 但内容不是图：这家算没出图，换下一家接着画。
        for body in (b"{}", zipped(("notes.txt", b"junk")), b"PK\x03\x04broken"):
            with self.subTest(body=body[:8]):
                client, wire, result = await self.execute([Response(body=body), Response()])
                self.assertEqual(result[0], PNG)
                self.assertEqual((result[1], result[2]), ("second", "first"))
                self.assertEqual(len(wire.calls), 2)
                self.assertEqual(client.health.snapshot()["first"]["attempts"], 1)

    async def test_known_authentication_rejection_can_change_key(self):
        _, wire, result = await self.execute([Response(401, b"{}"), Response()])
        self.assertEqual(result[0], PNG)
        self.assertEqual(len(wire.calls), 2)
        self.assertNotEqual(wire.calls[0][1]["headers"], wire.calls[1][1]["headers"])
        self.assertEqual(wire.calls[0][1]["json"]["parameters"]["seed"], 73)
        self.assertEqual(wire.calls[1][1]["json"]["parameters"]["seed"], 73)

    async def test_known_parameter_rejection_can_change_provider(self):
        _, wire, result = await self.execute([Response(422, b"{}"), Response()])
        self.assertEqual((result[1], result[2]), ("second", "first"))
        self.assertEqual(len(wire.calls), 2)

    async def test_429_is_retried_only_after_explicit_rejection(self):
        _, wire, result = await self.execute([Response(429, b"{}"), Response()])
        self.assertEqual(result[0], PNG)
        self.assertEqual(len(wire.calls), 2)
        self.assertEqual(wire.calls[0][1]["headers"], wire.calls[1][1]["headers"])

    async def test_connection_establishment_failure_has_bounded_safe_retry(self):
        connector = aiohttp.ClientConnectorError(
            SimpleNamespace(host="synthetic.example", port=443, ssl=True), OSError("synthetic")
        )
        _, wire, result = await self.execute([connector, connector, Response()])
        self.assertEqual(result[0], PNG)
        self.assertEqual(len(wire.calls), 3)

    async def test_explicit_unknown_does_not_rotate_the_key(self):
        # 明确标了「结果不明」就不在同一家换密钥重发（这张可能已经出图计费），
        # 只按顺序换下一家；两家都没出图才把失败列出来。
        client = ImageClient(config())
        client.generate_once = AsyncMock(side_effect=RemoteError("synthetic", 401, unaccepted=False))
        notes = []
        with self.assertRaises(RemoteError) as raised:
            await client.generate(ImageRequest(MODEL, "synthetic"), None, notes)
        self.assertEqual(client.generate_once.await_count, 2)
        self.assertEqual(
            [call.args[2] for call in client.generate_once.await_args_list], ["first", "second"]
        )
        self.assertIn("2 个接口都没有成功", str(raised.exception))
        # 每一次没出图都留一句：最后一家没有下一家可换，也要写清楚。
        self.assertEqual(len(notes), 2)
        self.assertIn("first", notes[0])
        self.assertIn("换下一家", notes[0])
        self.assertIn("second", notes[1])
        self.assertIn("没有别的接口", notes[1])

    async def test_notes_say_which_connection_missed(self):
        # 换家不是悄悄发生：任务备注里留一句，真被重复扣费也能对上账。
        client = ImageClient(config())
        client.generate_once = AsyncMock(side_effect=[
            RemoteError("图片接口 HTTP 502", 502), (PNG, "second", "first", 73),
        ])
        notes = []
        result = await client.generate(ImageRequest(MODEL, "synthetic", seed=73), None, notes)
        self.assertEqual(result[0], PNG)
        self.assertEqual(len(notes), 1)
        self.assertIn("first", notes[0])
        self.assertIn("HTTP 502", notes[0])
        self.assertIn("换下一家", notes[0])

    async def test_post_keeps_trying_until_a_connection_answers(self):
        client = ImageClient(config())
        client.post_once = AsyncMock(side_effect=[RemoteError("synthetic", 500), b'{"ok":true}'])
        body, provider, fallback = await client.post("/ai/upscale", {})
        self.assertEqual(body, b'{"ok":true}')
        self.assertEqual((provider, fallback), ("second", "first"))
        self.assertEqual(client.post_once.await_count, 2)

    async def test_post_names_every_connection_when_none_answers(self):
        client = ImageClient(config())
        client.post_once = AsyncMock(side_effect=RemoteError("synthetic", 503))
        with self.assertRaises(RemoteError) as raised:
            await client.post("/ai/upscale", {})
        self.assertEqual(client.post_once.await_count, 2)
        self.assertIn("2 个接口都没有成功", str(raised.exception))
        snapshot = client.health.snapshot()
        self.assertEqual(snapshot["first"]["attempts"], 1)
        self.assertEqual(snapshot["second"]["attempts"], 1)

    async def test_openai_bad_json_b64_and_candidate_count_fall_over(self):
        # 两家连接都是 openai 协议：第二家要给回一条合法的 b64 响应才算真出图。
        good = json.dumps({"data": [{"b64_json": base64.b64encode(PNG).decode()}]}).encode()
        bodies = (b"{}", b'{"data":[{"b64_json":"%%%"}]}', b'{"data":[{},{}]}')
        for body in bodies:
            with self.subTest(body=body):
                _, wire, result = await self.execute(
                    [Response(body=body), Response(body=good)], protocol="openai"
                )
                self.assertEqual(result[0], PNG)
                self.assertEqual((result[1], result[2]), ("second", "first"))
                self.assertEqual(len(wire.calls), 2)

    async def test_download_404_is_not_generation_rejection(self):
        # 图生成了但下载不到：不是「这家拒绝」，也算没出图，换下一家再试。
        client = ImageClient(config("openai"))
        client.post_once = AsyncMock(return_value=b'{"data":[{"url":"https://synthetic.example/p.png"}]}')
        failure = RemoteError("synthetic download", 404, unaccepted=False)
        with patch.object(transport, "download", new=AsyncMock(side_effect=failure)):
            with self.assertRaises(RemoteError) as raised:
                await client.generate(ImageRequest(MODEL, "synthetic"))
        self.assertIs(raised.exception, failure)
        self.assertEqual(client.post_once.await_count, 2)
        self.assertIn("2 个接口都没有成功", str(raised.exception))

    async def test_download_status_constructor_explicitly_marks_unknown(self):
        wire = Wire([Response(404)])
        wire.get = lambda *_args, **_kwargs: wire.answers.pop(0)
        with patch.object(transport.aiohttp, "ClientSession", wire.session):
            with self.assertRaises(RemoteError) as raised:
                await transport.download("https://synthetic.example/p.png")
        self.assertFalse(raised.exception.unaccepted)

    async def test_strength_adjustment_only_follows_parameter_rejection(self):
        for status, expected in ((400, 2), (422, 2), (401, 1), (429, 1), (500, 1), (408, 1)):
            with self.subTest(status=status):
                client = ImageClient(config())
                client.generate_once = AsyncMock(side_effect=[RemoteError("synthetic", status), (PNG, "first", None, 73)])
                options = {"vibes": (), "directors": (), "mask": None, "notes": []}
                try:
                    await client.generate_on(
                        ImageRequest(MODEL, "synthetic", strength=0.8), PNG,
                        "first", "https://synthetic.example", "synthetic", None,
                        "native", **options,
                    )
                except RemoteError:
                    pass
                self.assertEqual(client.generate_once.await_count, expected)
                if expected == 2:
                    self.assertEqual(client.generate_once.await_args.args[0].strength, 0.6)

    async def test_cancellation_is_not_wrapped_or_replayed(self):
        client = ImageClient(config())
        wire = Wire([asyncio.CancelledError(), Response()])
        with patch.object(transport.aiohttp, "ClientSession", wire.session):
            with self.assertRaises(asyncio.CancelledError):
                await client.generate(ImageRequest(MODEL, "synthetic"))
        self.assertEqual(len(wire.calls), 1)

    async def test_valid_image_with_malformed_metadata_still_returns_original(self):
        data = png_chunks(chunk(b"tEXt", b'prompt\x00{"1":{"class_type":"KSampler","inputs":[1]}}'))
        _, wire, result = await self.execute([Response(body=data)])
        self.assertEqual(result[0], data)
        self.assertEqual(metadata.read(result[0]), {})
        self.assertEqual(len(wire.calls), 1)


class MetadataBoundaryTests(unittest.TestCase):
    def test_known_actual_zero_false_and_empty_negative_are_not_missing(self):
        data = png_chunks(comment({
            "seed": 0, "scale": 0, "smea": False, "smea_dyn": False,
            "uc": "legacy", "negative_prompt": "", "tag_hint_uc_preset": "",
            "v4_negative_prompt": {"caption": {"base_caption": "other-carrier"}},
        }))
        self.assertEqual(metadata.read(data), {
            "source": "nai", "seed": 0, "scale": 0, "smea": False,
            "smea_dyn": False, "negative": "", "uc_preset": "",
        })

    def test_missing_fields_do_not_become_known_empty_defaults(self):
        self.assertEqual(metadata.read(png_chunks(comment({"seed": 73}))), {"source": "nai", "seed": 73})
        self.assertNotIn("smea", metadata.read(png_chunks(comment({"smea": "invalid"}))))

    def test_empty_negative_is_known_in_plain_and_linked_carriers(self):
        parameters = b"synthetic\nNegative prompt: \nSteps: 7, Seed: 73"
        data = png_chunks(chunk(b"tEXt", b"parameters\x00" + parameters))
        self.assertEqual(metadata.read(data)["negative"], "")
        graph = {"1": {"class_type": "KSampler", "inputs": {"negative": ["2", 0]}},
                 "2": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}}}
        data = png_chunks(chunk(b"tEXt", b"prompt\x00" + json.dumps(graph).encode()))
        self.assertEqual(metadata.read(data)["negative"], "")
        graph = {"nodes": [
            {"id": 1, "type": "KSampler", "inputs": [{"name": "negative", "link": 7}]},
            {"id": 2, "type": "CLIPTextEncode", "widgets_values": [""]},
        ], "links": [[7, 2, 0]]}
        self.assertEqual(metadata.from_comfy(json.dumps(graph))["negative"], "")

    def test_explicit_negative_prompt_preserves_empty_beside_v4_content(self):
        value = {"v4_negative_prompt": {"caption": {"base_caption": "synthetic"}}}
        self.assertEqual(metadata.from_nai_json(json.dumps(value))["negative"], "synthetic")
        value["negative_prompt"] = ""
        self.assertEqual(metadata.from_nai_json(json.dumps(value))["negative"], "")

    def test_canonical_negative_and_legacy_carriers_have_distinct_priority(self):
        structured = {"caption": {"base_caption": "structured", "char_captions": []}}
        characters = {"caption": {"base_caption": "", "char_captions": [{"char_caption": "character"}]}}
        cases = [
            ({"negative_prompt": "", "uc": "legacy", "v4_negative_prompt": structured}, ""),
            ({"negative_prompt": "canonical", "uc": "legacy", "v4_negative_prompt": structured}, "canonical"),
            ({"uc": "", "v4_negative_prompt": structured}, "structured"),
            ({"uc": ""}, ""),
            ({"uc": "", "v4_negative_prompt": characters}, "character"),
            ({}, None),
            ({"uc": "legacy", "v4_negative_prompt": structured}, "legacy"),
        ]
        for source, expected in cases:
            with self.subTest(source=source):
                info = metadata.from_nai_json(json.dumps(source))
                if expected is None:
                    self.assertNotIn("negative", info)
                else:
                    self.assertEqual(info["negative"], expected)
                    self.assertEqual(metadata.read(png_chunks(comment(source)))["negative"], expected)

    def test_wrong_shaped_api_nodes_never_raise(self):
        for shape in ([], [1], "synthetic", 1, True, None):
            with self.subTest(shape=shape):
                graph = {"1": {"class_type": "KSampler", "inputs": shape}}
                self.assertEqual(metadata.from_comfy(json.dumps(graph)), {})
                self.assertEqual(metadata.read(png_chunks(chunk(b"tEXt", b"prompt\x00" + json.dumps(graph).encode()))), {})

    def test_linked_nodes_and_model_inputs_are_guarded(self):
        graph = {
            "1": {"class_type": "KSampler", "inputs": {"positive": ["2", 0], "latent_image": ["3", 0], "seed": 73}},
            "2": {"class_type": "CLIPTextEncode", "inputs": [1]},
            "3": {"class_type": "EmptyLatentImage", "inputs": "synthetic"},
            "4": {"class_type": "CheckpointLoaderSimple", "inputs": [1]},
        }
        self.assertEqual(metadata.from_comfy(json.dumps(graph)), {"source": "comfy", "seed": 73})

    def test_valid_api_links_dimensions_and_model_still_parse(self):
        graph = {
            "1": {"class_type": "KSampler", "inputs": {"positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0], "seed": 0, "cfg": 0}},
            "2": {"class_type": "Conditioning", "inputs": {"conditioning": ["5", 0]}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "negative"}},
            "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 832, "height": 1216}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "synthetic"}},
            "6": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "synthetic"}},
        }
        info = metadata.from_comfy(json.dumps(graph))
        self.assertEqual((info["prompt"], info["negative"], info["seed"], info["scale"]), ("synthetic", "negative", 0, 0))
        self.assertEqual((info["width"], info["height"], info["model"]), (832, 1216, "synthetic"))

    def test_workflow_link_collections_and_widget_shapes_are_guarded(self):
        for shape in (1, "synthetic", {"0": "synthetic"}, [[1]], None):
            graph = {"nodes": [
                {"id": 1, "type": "KSampler", "inputs": [{"name": "positive", "links": shape}], "widgets_values": shape},
                {"id": 2, "type": "EmptyLatentImage", "widgets_values": shape},
                {"id": 3, "type": "CheckpointLoaderSimple", "widgets_values": shape},
            ], "links": [[[1], {}, 0], [1, 2, 0]]}
            with self.subTest(shape=shape):
                self.assertIsInstance(metadata.from_comfy(json.dumps(graph)), dict)

    def test_cyclic_api_conditioning_has_bounded_recursion(self):
        graph = {"1": {"class_type": "KSampler", "inputs": {"positive": ["2", 0]}},
                 "2": {"class_type": "Conditioning", "inputs": {"conditioning": ["2", 0]}}}
        self.assertEqual(metadata.from_comfy(json.dumps(graph)), {"source": "comfy"})

    def test_unknown_and_duplicate_keywords_are_not_inflated(self):
        data = png_chunks(*[compressed(f"unknown-{index}", b"x" * metadata.MAX_TEXT) for index in range(64)],
                          compressed("Comment", b'{"seed":73}'), compressed("Comment", b"y" * metadata.MAX_TEXT))
        with patch.object(metadata, "inflate_bytes", wraps=metadata.inflate_bytes) as inflate:
            texts = metadata.png_text(data)
        self.assertEqual(inflate.call_count, 1)
        self.assertEqual(texts, {"Comment": '{"seed":73}'})

    def test_plain_compressed_and_international_single_chunk_caps(self):
        for kind in (b"tEXt", b"zTXt", b"iTXt"):
            for amount, accepted in ((metadata.MAX_TEXT, True), (metadata.MAX_TEXT + 1, False)):
                item = chunk(kind, b"Comment\x00" + b"x" * amount) if kind == b"tEXt" else compressed("Comment", b"x" * amount, kind)
                with self.subTest(kind=kind, amount=amount):
                    self.assertEqual("Comment" in metadata.png_text(png_chunks(item)), accepted)

    def test_cumulative_expanded_bytes_stay_at_boundary(self):
        keys = ("Comment", "comment", "parameters", "prompt", "workflow")
        data = png_chunks(*[compressed(key, b"x" * metadata.MAX_TEXT) for key in keys])
        texts = metadata.png_text(data)
        self.assertEqual(sum(len(value) for value in texts.values()), metadata.MAX_PNG_TEXT_BYTES)
        self.assertEqual(set(texts), set(keys[:4]))

    def test_failed_inflation_also_consumes_cumulative_budget(self):
        keys = ("Comment", "comment", "parameters", "prompt", "workflow")
        data = png_chunks(*[compressed(key, b"x" * (metadata.MAX_TEXT + 1)) for key in keys])
        with patch.object(metadata, "inflate_bytes", wraps=metadata.inflate_bytes) as inflate:
            self.assertEqual(metadata.png_text(data), {})
        self.assertEqual(inflate.call_count, 4)

    def test_text_chunk_count_boundary_and_overflow(self):
        for amount, accepted in ((metadata.MAX_PNG_TEXT_CHUNKS, True), (metadata.MAX_PNG_TEXT_CHUNKS + 1, False)):
            chunks = [chunk(b"tEXt", b"unknown\x00x")] * (amount - 1) + [comment({"seed": 73})]
            with self.subTest(amount=amount):
                self.assertEqual(bool(metadata.read(png_chunks(*chunks))), accepted)

    def test_total_chunk_count_boundary_and_overflow(self):
        for amount, accepted in ((metadata.MAX_PNG_CHUNKS, True), (metadata.MAX_PNG_CHUNKS + 1, False)):
            # IHDR、IDAT、IEND 三块由真实底图提供。
            items = [chunk(b"vpAg", b"")] * (amount - 4) + [comment({"seed": 73})]
            with self.subTest(amount=amount):
                self.assertEqual(bool(metadata.read(png_chunks(*items))), accepted)

    def test_total_text_input_boundary_and_overflow(self):
        known = comment({"seed": 73})
        known_length = len(known) - 12
        for extra, accepted in ((0, True), (1, False)):
            length = metadata.MAX_PNG_TEXT_INPUT - known_length + extra
            unknown = chunk(b"tEXt", b"unknown\x00" + b"x" * (length - 8))
            with self.subTest(extra=extra):
                self.assertEqual(bool(metadata.read(png_chunks(unknown, known))), accepted)

    def test_large_valid_idat_does_not_hide_later_metadata(self):
        pixels = random.Random(13515).randbytes(700 * 700 * 3)
        source = Image.frombytes("RGB", (700, 700), pixels)
        output = io.BytesIO()
        source.save(output, "PNG", compress_level=0)
        raw = output.getvalue()
        # 合并 IDAT，形成真实有效且大于单文本上限的一个数据块。
        offset, chunks, bodies = 8, [], []
        while offset < len(raw):
            length = struct.unpack(">I", raw[offset:offset + 4])[0]
            kind, body = raw[offset + 4:offset + 8], raw[offset + 8:offset + 8 + length]
            if kind == b"IDAT":
                bodies.append(body)
            elif kind != b"IEND":
                chunks.append(chunk(kind, body))
            offset += length + 12
        data = metadata.PNG_SIGNATURE + b"".join(chunks) + chunk(b"IDAT", b"".join(bodies)) + comment({"seed": 73}) + chunk(b"IEND", b"")
        self.assertGreater(sum(map(len, bodies)), metadata.MAX_CHUNK)
        self.assertEqual(transport.verify_image(data), data)
        self.assertEqual(metadata.read(data)["seed"], 73)

    def test_truncated_chunks_do_not_expose_partial_metadata(self):
        self.assertEqual(metadata.read(png_chunks(comment({"seed": 73}))[:-10]), {})

    def test_utf16_bom_and_complete_terminators_preserve_last_digit(self):
        text = "测试 Steps: 7"
        for codec, prefix in (("utf-16-le", b"\xff\xfe"), ("utf-16-be", b"\xfe\xff"), ("utf-16-be", b"")):
            for terminators in (b"", b"\x00\x00", b"\x00\x00\x00\x00"):
                with self.subTest(codec=codec, prefix=prefix, terminators=terminators):
                    self.assertEqual(metadata.user_comment(b"UNICODE\x00" + prefix + text.encode(codec) + terminators), text)
        self.assertEqual(metadata.decode_unicode(b"\x00x\x00"), "")
        self.assertEqual(metadata.user_comment(b"ASCII\x00\x00\x00Steps: 7\x00"), "Steps: 7")

    def test_real_jpeg_and_webp_unicode_usercomment_parse(self):
        text = "synthetic\nNegative prompt: negative\nSteps: 7, Seed: 73, CFG scale: 0"
        for image_format in ("JPEG", "WEBP"):
            for codec, prefix in (("utf-16-le", b"\xff\xfe"), ("utf-16-be", b"\xfe\xff")):
                with self.subTest(image_format=image_format, codec=codec):
                    exif = Image.Exif()
                    exif[metadata.EXIF_USER_COMMENT] = b"UNICODE\x00" + prefix + text.encode(codec) + b"\x00\x00"
                    data = picture(image_format=image_format, exif=exif)
                    self.assertEqual(transport.verify_image(data), data)
                    info = metadata.read(data)
                    self.assertEqual((info["steps"], info["seed"], info["scale"]), (7, 73, 0))


class ArchiveBoundaryTests(unittest.TestCase):
    def test_magic_order_original_formats_and_first_only_are_preserved(self):
        for image_format in ("PNG", "JPEG", "WEBP"):
            data = picture(image_format=image_format)
            archive = zipped(("notes.png", b"junk"), ("sample.bin", data), ("second.bin", PNG))
            with self.subTest(image_format=image_format):
                self.assertEqual(transport.unwrap_images(archive), [data, PNG])
                self.assertEqual(transport.verify_image(archive), data)
                self.assertEqual(transport.image_size(archive), (64, 64))
                self.assertEqual(transport.verify_image(data), data)

    def test_garbage_only_reads_prefix_and_first_picture_skips_rest(self):
        archive = zipped(*[(f"junk-{index}.png", b"x" * (1024 * 1024)) for index in range(16)],
                         ("first.bin", PNG), ("later.bin", PNG))
        original_read = zipfile.ZipExtFile.read
        reads = []

        def measured(source, size=-1):
            value = original_read(source, size)
            reads.append((source.name, size, len(value)))
            return value

        with patch.object(zipfile.ZipExtFile, "read", measured), patch.object(
            zipfile.ZipFile, "read", side_effect=AssertionError("不得整项读取")
        ):
            self.assertEqual(transport.verify_image(archive), PNG)
        self.assertEqual(sum(amount for _, _, amount in reads), 16 * 12 + len(PNG))
        self.assertNotIn("later.bin", {name for name, _, _ in reads})
        self.assertTrue(all(size == 12 for name, size, _ in reads if name.startswith("junk-")))

    def test_total_entries_include_junk_and_directories(self):
        for count, accepted in ((transport.MAX_ARCHIVE_ENTRIES, True), (transport.MAX_ARCHIVE_ENTRIES + 1, False)):
            archive = zipped(*[(f"directory-{index}/", b"") for index in range(count - 1)], ("first.bin", PNG))
            with self.subTest(count=count):
                if accepted:
                    self.assertEqual(transport.verify_image(archive), PNG)
                else:
                    with self.assertRaisesRegex(ValueError, "预算"):
                        transport.verify_image(archive)

    def test_declared_budget_boundary_counts_even_unread_garbage(self):
        with patch.object(transport, "MAX_ARCHIVE_BYTES", 1024):
            for extra, accepted in ((0, True), (1, False)):
                archive = zipped(("first.bin", PNG), ("junk.bin", b"x" * (1024 - len(PNG) + extra)))
                with self.subTest(extra=extra):
                    if accepted:
                        self.assertEqual(transport.verify_image(archive), PNG)
                    else:
                        with self.assertRaisesRegex(ValueError, "展开预算"):
                            transport.verify_image(archive)

    def test_default_48mib_declared_budget_boundary(self):
        for extra, accepted in ((0, True), (1, False)):
            archive = zipped(("first.bin", PNG), ("junk-one", b"x" * transport.MAX_IMAGE),
                             ("junk-two", b"x" * (transport.MAX_IMAGE - len(PNG) + extra)))
            with self.subTest(extra=extra):
                if accepted:
                    self.assertEqual(transport.verify_image(archive), PNG)
                else:
                    with self.assertRaisesRegex(ValueError, "展开预算"):
                        transport.verify_image(archive)

    def test_default_central_directory_budget_boundary(self):
        for extra, accepted in ((0, True), (1, False)):
            names = [character * 65535 for character in "abc"]
            # 中央目录每项固定 46 字节；最后一项补齐真实 256 KiB 边界。
            names.append("d" * (transport.MAX_ARCHIVE_DIRECTORY - 55 - 3 * (46 + 65535) - 46 + extra))
            archive = zipped(("first.bin", PNG), *[(name, b"") for name in names])
            with self.subTest(extra=extra):
                if accepted:
                    self.assertEqual(transport.verify_image(archive), PNG)
                else:
                    with self.assertRaisesRegex(ValueError, "目录预算"):
                        transport.verify_image(archive)

    def test_actual_expanded_budget_is_checked_independently(self):
        archive = zipped(("first.bin", PNG))
        original_read = zipfile.ZipExtFile.read

        def forged(source, size=-1):
            value = original_read(source, size)
            return value + b"x" * 1024 if size > 12 and value else value

        with patch.object(transport, "MAX_ARCHIVE_BYTES", 1024), patch.object(zipfile.ZipExtFile, "read", forged):
            with self.assertRaisesRegex(ValueError, "展开预算"):
                transport.verify_image(archive)

    def test_corrupt_archive_and_central_directory_limit_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "读不出来"):
            transport.verify_image(b"PK\x03\x04broken")
        archive = zipped(("a" * 100 + ".png", PNG))
        with patch.object(transport, "MAX_ARCHIVE_DIRECTORY", 64):
            with self.assertRaisesRegex(ValueError, "目录预算"):
                transport.verify_image(archive)


class UpscaleBoundaryTests(unittest.IsolatedAsyncioTestCase):
    async def test_equal_or_shrunk_dimension_is_not_a_success(self):
        for size in ((64, 64), (32, 128), (128, 32)):
            with self.subTest(size=size):
                client = ImageClient(config())
                client.post_once = AsyncMock(return_value=picture(size))
                with self.assertRaises(RemoteError) as raised:
                    await client.upscale(PNG, 64, 64)
                self.assertFalse(raised.exception.unaccepted)
                self.assertIn("没有比原图大", str(raised.exception))
                self.assertEqual(client.post_once.await_count, 2)
                for name in ("first", "second"):
                    self.assertEqual(client.health.snapshot()[name]["successes"], 0)

    async def test_strict_growth_without_shrinking_is_a_success(self):
        for size in ((64, 128), (128, 64), (128, 128)):
            with self.subTest(size=size):
                data = picture(size)
                client = ImageClient(config())
                client.post_once = AsyncMock(return_value=data)
                self.assertEqual(await client.upscale(PNG, 64, 64), data)
                self.assertEqual(client.post_once.await_count, 1)
                self.assertEqual(client.health.snapshot()["first"]["successes"], 1)
