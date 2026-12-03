"""Wire-format contracts for the official NovelAI payload and its extras."""

import asyncio
import base64
import io
import json
import struct
import unittest
import zipfile
import zlib
from unittest.mock import patch

from aiohttp import web
from kira_plugin_nai_studio.core import precise_buckets
from kira_plugin_nai_studio.core.client import (
    COST_PIXELS,
    ImageClient,
    RemoteError,
    augment_defry,
    offered_sizes,
    size_snap,
    vibe_encoding,
)
from kira_plugin_nai_studio.core.domain import (
    GRID_POSITIONS,
    QUALITY_PRESETS,
    QUALITY_TAGS,
    QUALITY_TAGS_BY_MODEL,
    DirectorReference,
    ImageRequest,
    anlas_cost,
    character_centers,
    inherit_from_metadata,
    position_value,
    quality_preset,
    quality_tags,
    strip_multi_character_uc,
    supports,
)
from kira_plugin_nai_studio.core.providers import detect_protocol, load_connections
from PIL import Image as PILImage

OFFICIAL = "nai-diffusion-5-full"
V45 = "nai-diffusion-4-5-full"


def picture(size=(64, 64), mode="RGB", color="#228866") -> bytes:
    buffer = io.BytesIO()
    PILImage.new(mode, size, color).save(buffer, "PNG")
    return buffer.getvalue()


PNG = picture()
BIGPNG = picture((128, 128))


def jpeg(size=(64, 64)) -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", size, "#882266").save(buffer, "JPEG")
    return buffer.getvalue()


def zipped(*entries) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, blob in entries:
            archive.writestr(name, blob)
    return buffer.getvalue()


def as_transport(fake):
    """把 (body, provider, fallback) 形状的旧桩接到 post_once 这一层。

    内容检查现在在 post 里由 accept 完成；桩只有落在 post_once 上，
    换家循环和「200 但回的是错误页」的判断才会真的跑起来。
    """

    async def once(
        name, base_url, key, suffix, payload, *, files=None, retries=2, timeout=None
    ):
        body, _provider, _fallback = await fake(suffix, payload, files=files)
        return body

    return once


def connection(identifier, url, key, protocol="openai", name=None, stream=False, cost_limit=False):
    # 回环服务器给出主机地址，夹具补齐当前接口结尾；不改变请求和次数断言。
    if url and protocol in {"openai", "native"} and not url.rstrip("/").endswith(("/v1", "/native", "/ai")):
        url = url.rstrip("/") + ("/v1" if protocol == "openai" else "/native")
    return {
        "id": identifier,
        "name": name or identifier,
        "protocol": protocol,
        "base_url": url,
        "keys": [key],
        "stream": stream,
        "cost_limit": cost_limit,
    }


def connection_config(*entries, chain=None):
    return {
        "connections": json.dumps(list(entries), ensure_ascii=False),
        "chain": json.dumps(chain or [], ensure_ascii=False),
    }


def official_config(key="official-key"):
    return {
        **connection_config(
            connection("novelai", "", key, protocol="novelai", name="NovelAI 官方")
        ),
        "breaker_cooldown": 0,
    }


def png_with_text(keyword: str, value: str, size=(64, 64)) -> bytes:
    """Add one PNG tEXt chunk in front of IEND, keeping the rest untouched."""
    base = picture(size)
    body = keyword.encode("latin-1") + b"\x00" + value.encode("latin-1")
    chunk = (
        struct.pack(">I", len(body))
        + b"tEXt"
        + body
        + struct.pack(">I", zlib.crc32(b"tEXt" + body) & 0xFFFFFFFF)
    )
    return base[:-12] + chunk + base[-12:]


def generation(captured):
    """The generate-image parameters among the captured calls."""
    calls = [item for item in captured if item["suffix"] == "/ai/generate-image"]
    return calls[0]["payload"]["parameters"]


class PayloadCase(unittest.IsolatedAsyncioTestCase):
    """使用捕获传输构建请求，默认保持官方连接。"""

    async def payloads(self, request, *, reference=None, protocol="novelai", **kwargs):
        captured = []

        async def capture(name, base_url, key, suffix, payload, files=None, **kwargs):
            captured.append(
                {"payload": payload, "files": files, "suffix": suffix, **kwargs}
            )
            if suffix == "/ai/encode-vibe":
                # The real endpoint answers with a bare base64 string.
                return base64.b64encode(picture())
            raise RemoteError("stop", 400)

        config = official_config() if protocol == "novelai" else connection_config(
            connection(protocol, "https://example.test", "test-key", protocol=protocol)
        )
        client = ImageClient(config)
        client.post_once = capture
        with self.assertRaises(RemoteError):
            await client.generate(request, reference, **kwargs)
        return captured

    async def parameters(self, request, *, reference=None, **kwargs):
        captured = await self.payloads(request, reference=reference, **kwargs)
        return generation(captured)


class CostLimitTests(unittest.IsolatedAsyncioTestCase):
    async def params(self, cost_limit, width, height):
        captured = []

        async def capture(name, base_url, key, suffix, payload, files=None, **kwargs):
            captured.append(
                {"payload": payload, "files": files, "suffix": suffix, **kwargs}
            )
            return picture((8, 8))

        config = connection_config(
            connection(
                "relay",
                "",
                "relay-key",
                protocol="novelai",
                cost_limit=cost_limit,
            )
        )
        client = ImageClient(config)
        client.post_once = capture
        await client.generate(
            ImageRequest(OFFICIAL, "a tree", width=width, height=height)
        )
        return generation(captured)

    async def test_cost_limit_keeps_the_request_under_one_megapixel(self):
        parameters = await self.params(True, 1600, 896)
        self.assertLess(parameters["width"] * parameters["height"], 1_048_576)
        self.assertEqual(parameters["width"] % 64, 0)
        self.assertEqual(parameters["height"] % 64, 0)

    async def test_cost_limit_off_keeps_the_requested_size(self):
        parameters = await self.params(False, 1600, 896)
        self.assertEqual(
            (parameters["width"], parameters["height"]), (1600, 896)
        )

    async def test_a_megapixel_square_is_already_within_the_limit(self):
        # 1024×1024 正好是 1,048,576 像素，本身就在便宜档里，不该被缩。
        parameters = await self.params(True, 1024, 1024)
        self.assertEqual(
            (parameters["width"], parameters["height"]), (1024, 1024)
        )

    async def test_shrinking_keeps_the_shape_instead_of_cutting_one_side(self):
        parameters = await self.params(True, 1600, 896)
        ratio = parameters["width"] / parameters["height"]
        self.assertAlmostEqual(ratio, 1600 / 896, delta=0.1)
        self.assertEqual(parameters["width"] % 64, 0)
        self.assertEqual(parameters["height"] % 64, 0)

    async def test_a_tall_picture_lands_on_a_size_relays_accept(self):
        parameters = await self.params(True, 1024, 1536)
        self.assertEqual(
            (parameters["width"], parameters["height"]), (832, 1216)
        )

    async def test_text_to_image_is_clamped_before_an_openai_request(self):
        captured = []

        async def capture(name, base_url, key, suffix, payload, files=None, **kwargs):
            captured.append(payload)
            if suffix == "/v1/images/generations":
                blob = base64.b64encode(picture((8, 8))).decode()
                return json.dumps({"data": [{"b64_json": blob}]}).encode()
            return picture((8, 8))

        client = ImageClient(
            connection_config(
                connection(
                    "relay",
                    "https://relay.example",
                    "relay-key",
                    protocol="openai",
                    cost_limit=True,
                )
            )
        )
        client.post_once = capture
        await client.generate(
            ImageRequest("nai-diffusion-4-5-full", "a tree", width=1600, height=896)
        )
        width, height = (int(part) for part in captured[0]["size"].split("x"))
        self.assertLess(width * height, 1_048_576)
        self.assertEqual((width % 64, height % 64), (0, 0))

    async def test_image_to_image_is_clamped_before_the_official_request(self):
        captured = []

        async def capture(name, base_url, key, suffix, payload, files=None, **kwargs):
            captured.append(payload)
            return picture((8, 8))

        client = ImageClient(
            connection_config(
                connection(
                    "relay",
                    "",
                    "relay-key",
                    protocol="novelai",
                    cost_limit=True,
                )
            )
        )
        client.post_once = capture
        await client.generate(
            ImageRequest("nai-diffusion-4-5-full", "a tree", width=1600, height=896),
            reference=picture((64, 64)),
        )
        parameters = captured[0]["parameters"]
        self.assertLess(parameters["width"] * parameters["height"], 1_048_576)
        self.assertEqual(
            (parameters["width"] % 64, parameters["height"] % 64), (0, 0)
        )

    async def test_infill_retries_with_the_same_generation_base_model(self):
        calls = []

        async def post(name, base_url, key, suffix, payload, files=None, **kwargs):
            calls.append(payload["model"])
            if payload["model"].endswith("-inpainting"):
                raise RemoteError(
                    "bad model",
                    404,
                    hint="模型名不被这个接口支持 (request_id=x)",
                )
            return picture((8, 8))

        client = ImageClient(
            connection_config(
                connection(
                    "relay",
                    "",
                    "relay-key",
                    protocol="novelai",
                    cost_limit=False,
                )
            )
        )
        client.post_once = post
        request = ImageRequest("nai-diffusion-4-5-full", "a tree", width=832, height=832)
        await client.generate(
            request, reference=picture((64, 64)), mask=picture((64, 64))
        )
        self.assertEqual(
            calls,
            ["nai-diffusion-4-5-full-inpainting", "nai-diffusion-4-5-full"],
        )
        await client.generate(
            request, reference=picture((64, 64)), mask=picture((64, 64))
        )
        self.assertEqual(calls[2:], ["nai-diffusion-4-5-full"])


class SizeHintTests(unittest.TestCase):
    """A relay that only takes fixed sizes tells us which ones it takes."""

    def test_the_listed_sizes_are_read_from_the_rejection(self):
        body = (
            '{"error": {"message": "parameters.size 960x1024 被拒绝：generate '
            '只支持 832x1216、1216x832、1024x1024、768x512、512x512"}}'
        ).encode()
        self.assertEqual(
            offered_sizes(body),
            (
                (960, 1024),
                (832, 1216),
                (1216, 832),
                (1024, 1024),
                (768, 512),
                (512, 512),
            ),
        )

    def test_a_message_without_size_words_gives_nothing(self):
        self.assertEqual(
            offered_sizes('{"message": "bad 832x1216 or 1216x832"}'.encode()), ()
        )

    def test_one_size_alone_is_not_a_list(self):
        self.assertEqual(
            offered_sizes('{"message": "size 1024x1024 不支持"}'.encode()), ()
        )

    def test_the_rejected_size_is_not_a_candidate(self):
        sizes = ((960, 1024), (832, 1216), (1024, 1024), (768, 512))
        self.assertEqual(size_snap(960, 1024, sizes, limit=COST_PIXELS), (1024, 1024))

    def test_the_closest_shape_wins_under_the_cost_limit(self):
        sizes = ((832, 1216), (1216, 832), (1024, 1024), (768, 512))
        self.assertEqual(size_snap(1600, 896, sizes, limit=COST_PIXELS), (768, 512))

    def test_a_bigger_size_is_never_chosen_without_asking(self):
        # 3024×1792 的请求被拒，只给出更大的档位时，不能悄悄放大再扣一次钱。
        sizes = ((1536, 1024), (1792, 1024))
        self.assertIsNone(size_snap(1024, 1024, sizes, limit=1024 * 1024))

    def test_a_size_over_the_cost_limit_is_refused(self):
        sizes = ((1536, 1024), (1216, 832))
        self.assertEqual(size_snap(1600, 896, sizes, limit=COST_PIXELS), (1216, 832))
        # 没有便宜的可选时就不换：为了过校验而加价，用户没答应。
        self.assertIsNone(size_snap(1600, 896, ((1536, 1024),), limit=COST_PIXELS))


class CharacterCoordsTests(PayloadCase):
    async def test_two_characters_send_their_centers(self):
        parameters = await self.parameters(
            ImageRequest(OFFICIAL, "two girls | red hair | blue hair")
        )
        caption = parameters["v4_prompt"]["caption"]
        self.assertIs(parameters["v4_prompt"]["use_coords"], True)
        centers = [item["centers"] for item in caption["char_captions"]]
        self.assertEqual(
            centers,
            [
                [{"x": 0.5, "y": 0.25}],
                [{"x": 0.5, "y": 0.75}],
            ],
        )
        self.assertEqual(
            [item["center"] for item in parameters["characterPrompts"]],
            [{"x": 0.5, "y": 0.25}, {"x": 0.5, "y": 0.75}],
        )
        self.assertEqual(
            [item["char_caption"] for item in caption["char_captions"]],
            ["red hair", "blue hair"],
        )

    async def test_three_characters_send_their_centers(self):
        parameters = await self.parameters(
            ImageRequest(OFFICIAL, "three girls | red hair | blue hair | green hair")
        )
        self.assertIs(parameters["v4_prompt"]["use_coords"], True)
        centers = [
            item["centers"][0] for item in parameters["v4_prompt"]["caption"]["char_captions"]
        ]
        expected = [{"x": x, "y": y} for x, y in character_centers(3)]
        self.assertEqual(centers, expected)
        self.assertEqual([item["y"] for item in centers], [0.2, 0.5, 0.8])
        self.assertEqual(
            [item["center"] for item in parameters["characterPrompts"]],
            expected,
        )

    async def test_single_character_keeps_coords_off(self):
        for prompt in ("a tree", "solo | a girl"):
            with self.subTest(prompt=prompt):
                parameters = await self.parameters(ImageRequest(OFFICIAL, prompt))
                self.assertIs(parameters["v4_prompt"]["use_coords"], False)
        parameters = await self.parameters(ImageRequest(OFFICIAL, "solo | a girl"))
        caption = parameters["v4_prompt"]["caption"]
        self.assertEqual(len(caption["char_captions"]), 1)
        self.assertEqual(caption["char_captions"][0]["centers"], [{"x": 0.5, "y": 0.5}])
        self.assertEqual(parameters["characterPrompts"][0]["center"], {"x": 0.5, "y": 0.5})

    async def test_character_cap_follows_the_family(self):
        prompt = "girls | one | two | three | four | five | six | seven"
        for model, expected in ((V45, 6), (OFFICIAL, 7)):
            with self.subTest(model=model):
                parameters = await self.parameters(ImageRequest(model, prompt))
                caption = parameters["v4_prompt"]["caption"]
                self.assertEqual(len(caption["char_captions"]), expected)
                self.assertEqual(len(parameters["characterPrompts"]), expected)
                self.assertIs(parameters["v4_prompt"]["use_coords"], True)


class QualityTests(PayloadCase):
    async def test_positive_tags_follow_the_family(self):
        self.assertEqual(QUALITY_TAGS, "location, very aesthetic, masterpiece, no text")
        self.assertEqual(quality_tags(V45), QUALITY_TAGS_BY_MODEL["nai4"])
        self.assertEqual(quality_tags(OFFICIAL), "very aesthetic, masterpiece, no text")
        self.assertNotEqual(QUALITY_TAGS_BY_MODEL["nai4"], QUALITY_TAGS_BY_MODEL["nai5"])
        self.assertEqual(
            quality_tags("nai4c"),
            "location, masterpiece, no text, -0.8::feet::, rating:general",
        )

    async def test_quality_field_name_per_family(self):
        for model, quality, sent in (
            (V45, "none", "none"),
            (V45, "standard", "standard"),
            (OFFICIAL, "none", "none"),
            (OFFICIAL, "standard", "standard"),
            (OFFICIAL, "light", "light"),
        ):
            with self.subTest(model=model, quality=quality):
                parameters = await self.parameters(
                    ImageRequest(model, "a tree", quality=quality)
                )
                self.assertEqual(parameters["qualityPresetId"], sent)
                self.assertNotIn("qualityToggle", parameters)

    async def test_nai4_clamps_the_unsupported_light_tier(self):
        parameters = await self.parameters(ImageRequest(V45, "a tree", quality="light"))
        self.assertEqual(parameters["qualityPresetId"], "standard")
        self.assertEqual(quality_preset(V45, "light"), "standard")
        self.assertEqual(quality_preset(OFFICIAL, "light"), "light")

    async def test_unknown_quality_is_rejected(self):
        self.assertEqual(QUALITY_PRESETS, ("none", "standard", "light"))
        with self.assertRaises(ValueError):
            quality_preset(OFFICIAL, "hdr")
        with self.assertRaises(ValueError):
            ImageRequest(OFFICIAL, "a tree", quality="hdr")


class SmeaTests(PayloadCase):
    async def test_no_family_sends_the_legacy_smea_fields(self):
        for model in (V45, OFFICIAL):
            for smea, smea_dyn in ((False, False), (True, False), (True, True)):
                with self.subTest(model=model, smea=smea, smea_dyn=smea_dyn):
                    parameters = await self.parameters(
                        ImageRequest(model, "a tree", smea=smea, smea_dyn=smea_dyn)
                    )
                    self.assertIs(parameters["autoSmea"], False)
                    self.assertNotIn("sm", parameters)
                    self.assertNotIn("sm_dyn", parameters)


class UcCleanupTests(PayloadCase):
    def test_weighted_and_plain_group_tags_are_dropped(self):
        negative = "bad hands, 1.2::extra characters::, little dolls, worst quality"
        self.assertEqual(
            strip_multi_character_uc(negative, 2, from_preset=True),
            "bad hands, worst quality",
        )
        mixed = "1.3::little dolls, extra characters, bad anatomy::"
        self.assertEqual(
            strip_multi_character_uc(mixed, 3, from_preset=True), "1.3::bad anatomy::"
        )
        self.assertEqual(
            strip_multi_character_uc("2::little dolls, extra characters::", 2, from_preset=True),
            "",
        )

    def test_user_and_single_character_negatives_are_untouched(self):
        negative = "little dolls, extra characters"
        self.assertEqual(strip_multi_character_uc(negative, 2, from_preset=False), negative)
        self.assertEqual(strip_multi_character_uc(negative, 1, from_preset=True), negative)
        self.assertEqual(strip_multi_character_uc("extra characters (art)", 2, from_preset=True),
                         "extra characters (art)")

    async def test_wire_negative_keeps_user_text_and_cleans_preset_text(self):
        prompt = "two girls | red hair | blue hair"
        preset = await self.parameters(
            ImageRequest(
                OFFICIAL,
                prompt,
                negative_prompt="little dolls, extra characters, bad hands",
                negative_from_preset=True,
            )
        )
        self.assertEqual(preset["negative_prompt"], "bad hands")
        self.assertEqual(
            preset["v4_negative_prompt"]["caption"]["base_caption"], "bad hands"
        )
        mine = await self.parameters(
            ImageRequest(
                OFFICIAL,
                prompt,
                negative_prompt="little dolls, extra characters, bad hands",
            )
        )
        self.assertEqual(mine["negative_prompt"], "little dolls, extra characters, bad hands")
        solo = await self.parameters(
            ImageRequest(
                OFFICIAL,
                "solo | a girl",
                negative_prompt="little dolls, extra characters",
                negative_from_preset=True,
            )
        )
        self.assertEqual(solo["negative_prompt"], "little dolls, extra characters")


class FidelityTests(PayloadCase):
    """Every knob the caller set must reach the official wire unchanged."""

    async def test_requested_values_reach_the_wire(self):
        request = ImageRequest(
            V45,
            "solo | a girl",
            negative_prompt="bad hands",
            width=1024,
            height=1024,
            steps=19,
            scale=7.5,
            sampler="k_euler",
            noise_schedule="exponential",
            cfg_rescale=0.25,
            seed=1234567,
            quality="standard",
        )
        parameters = await self.parameters(request)
        self.assertEqual(parameters["seed"], 1234567)
        self.assertEqual(parameters["steps"], 19)
        self.assertEqual(parameters["scale"], 7.5)
        self.assertEqual(parameters["sampler"], "k_euler")
        self.assertEqual(parameters["noise_schedule"], "exponential")
        self.assertEqual(parameters["cfg_rescale"], 0.25)
        self.assertEqual((parameters["width"], parameters["height"]), (1024, 1024))
        self.assertEqual(parameters["negative_prompt"], "bad hands")
        self.assertEqual(
            parameters["v4_negative_prompt"]["caption"]["base_caption"], "bad hands"
        )
        self.assertEqual(parameters["qualityPresetId"], "standard")
        self.assertEqual(parameters["n_samples"], 1)
        self.assertEqual(parameters["image_format"], "png")

    async def test_a_two_character_prompt_keeps_the_requested_canvas(self):
        parameters = await self.parameters(
            ImageRequest(V45, "two girls | red hair | blue hair", width=1216, height=832)
        )
        self.assertEqual((parameters["width"], parameters["height"]), (1216, 832))

    async def test_variety_plus_is_sent_only_where_the_model_supports_it(self):
        parameters = await self.parameters(ImageRequest(V45, "a tree", variety_plus=True))
        self.assertAlmostEqual(parameters["skip_cfg_above_sigma"], 58.0)
        v5 = await self.parameters(ImageRequest(OFFICIAL, "a tree", variety_plus=True))
        self.assertNotIn("skip_cfg_above_sigma", v5)
        off = await self.parameters(ImageRequest(V45, "a tree"))
        self.assertNotIn("skip_cfg_above_sigma", off)

    async def test_variety_sigma_matches_reference_canvas_and_pixel_area(self):
        # 四个潜空间通道在分子分母抵消，尺寸变化只按像素面积的平方根缩放。
        for width, height in ((832, 1216), (1216, 832), (512, 512),
                              (1024, 1024), (1024, 2048)):
            with self.subTest(width=width, height=height):
                parameters = await self.parameters(ImageRequest(
                    V45, "a tree", width=width, height=height, variety_plus=True
                ))
                expected = 58 * (width * height / (832 * 1216)) ** 0.5
                self.assertAlmostEqual(parameters["skip_cfg_above_sigma"], expected)

    async def test_reference_pictures_add_the_extra_noise_seed(self):
        captured = await self.payloads(
            ImageRequest(V45, "solo | a girl", seed=100), reference=PNG
        )
        sent = [item for item in captured if item["suffix"] == "/ai/generate-image"][0]
        self.assertEqual(sent["payload"]["action"], "img2img")
        self.assertEqual(sent["files"], [("image", "image.png", "image/png", PNG)])
        parameters = generation(captured)
        self.assertNotIn("image", parameters)
        self.assertNotIn("img2img", parameters)
        self.assertEqual(parameters["seed"], 100)
        self.assertEqual(parameters["extra_noise_seed"], 99)
        self.assertEqual(parameters["strength"], 0.6)
        self.assertEqual(parameters["noise"], 0.1)

    async def test_native_reference_sends_original_bytes_as_json(self):
        # seed=0 原本随机；固定随机结果为 0 仅用于检查 uint32 回绕。
        for model, seed, reference, extra_seed in (
            (V45, 100, PNG, 99),
            (OFFICIAL, 0, jpeg(), 4294967295),
        ):
            with self.subTest(model=model, seed=seed), patch(
                "kira_plugin_nai_studio.core.client.secrets.randbits", return_value=0
            ):
                request = ImageRequest(model, "a tree", seed=seed, strength=0.37, noise=0.24)
                captured = await self.payloads(request, reference=reference, protocol="native")
                sent = [item for item in captured if item["suffix"] == "/ai/generate-image"][0]
                self.assertEqual(sent["payload"]["action"], "img2img")
                self.assertIsNone(sent["files"])
                parameters = generation(captured)
                self.assertEqual(parameters["image"], base64.b64encode(reference).decode("ascii"))
                self.assertEqual(base64.b64decode(parameters["image"], validate=True), reference)
                self.assertEqual(
                    parameters["img2img"], {"strength": request.strength, "color_correct": True}
                )
                self.assertIs(parameters["img2img"]["color_correct"], True)
                self.assertEqual(parameters["seed"], seed)
                self.assertEqual(parameters["extra_noise_seed"], extra_seed)
                self.assertEqual(parameters["strength"], request.strength)
                self.assertEqual(parameters["noise"], request.noise)

    async def test_text_to_image_has_no_reference_fields(self):
        for protocol in ("novelai", "native"):
            for reference in (None, b""):
                with self.subTest(protocol=protocol, reference=reference):
                    captured = await self.payloads(
                        ImageRequest(V45, "a tree", seed=100), reference=reference, protocol=protocol
                    )
                    parameters = generation(captured)
                    for key in ("image", "img2img", "extra_noise_seed", "strength", "noise"):
                        self.assertNotIn(key, parameters)
                    sent = [item for item in captured if item["suffix"] == "/ai/generate-image"][0]
                    self.assertEqual(sent["payload"]["action"], "generate")
                    self.assertIsNone(sent["files"])

    async def test_use_coords_tracks_the_caption_count(self):
        one = await self.parameters(ImageRequest(V45, "solo | a girl"))
        self.assertIs(one["v4_prompt"]["use_coords"], False)
        two = await self.parameters(ImageRequest(V45, "two girls | red hair | blue hair"))
        self.assertIs(two["v4_prompt"]["use_coords"], True)


class AnlasTests(unittest.TestCase):
    def test_known_costs(self):
        self.assertEqual(anlas_cost(V45, 832, 1216, 23), 17)
        self.assertEqual(anlas_cost(OFFICIAL, 832, 1216, 28, True, False), 36)
        self.assertEqual(anlas_cost(OFFICIAL, 832, 1216, 28, True, True), 42)
        self.assertEqual(anlas_cost(V45, 1024, 1024, 28), 20)
        self.assertEqual(anlas_cost(OFFICIAL, 512, 768, 23), 11)
        self.assertEqual(anlas_cost(V45, 64, 64, 1), 2)

    def test_reference_surcharges_match_the_price_list(self):
        base = anlas_cost(V45, 832, 1216, 23)
        self.assertEqual(base, 17)
        self.assertEqual(anlas_cost(V45, 832, 1216, 23, director=1), base + 5)
        self.assertEqual(anlas_cost(V45, 832, 1216, 23, director=2), base + 10)
        self.assertEqual(anlas_cost(V45, 832, 1216, 23, vibes=4), base)
        self.assertEqual(anlas_cost(V45, 832, 1216, 23, vibes=6), base + 4)
        self.assertEqual(anlas_cost(V45, 832, 1216, 23, encodings=1), base + 2)

    def test_free_opus_tier_and_hard_limit(self):
        self.assertEqual(anlas_cost(V45, 512, 512, 20, opus=True), 0)
        self.assertEqual(anlas_cost(V45, 512, 512, 20), 4)
        self.assertEqual(anlas_cost(V45, 1024, 1024, 28, opus=True), 0)
        self.assertEqual(anlas_cost(V45, 1088, 1024, 28, opus=True), 22)
        # Above the per-sample ceiling the service reports "invalid".
        self.assertEqual(anlas_cost(OFFICIAL, 2048, 2048, 28, True, True), -3)

    def test_smea_and_model_multipliers_stack(self):
        base = anlas_cost(V45, 832, 1216, 28)
        self.assertEqual(base, 20)
        self.assertEqual(anlas_cost(V45, 832, 1216, 28, True, False), 24)
        self.assertEqual(anlas_cost(V45, 832, 1216, 28, True, True), 28)
        self.assertEqual(anlas_cost(OFFICIAL, 832, 1216, 28), 30)
        self.assertGreater(anlas_cost(OFFICIAL, 832, 1216, 28), base)


class ProtocolTests(unittest.TestCase):
    def test_official_hosts_are_detected(self):
        for url in (
            "https://api.novelai.net",
            "https://x.novelai.net:8443",
            "HTTPS://API.NOVELAI.NET",
            "https://novelai.net/",
            "api.novelai.net",
            "https://NovelAI.net.",
        ):
            with self.subTest(url=url):
                self.assertEqual(detect_protocol(url), "novelai")
        for url in (
            "https://relay.example.com",
            "https://novelai.net.evil.example",
            "https://notnovelai.net",
            "",
        ):
            with self.subTest(url=url):
                self.assertEqual(detect_protocol(url), "openai")

    def test_connections_follow_the_address(self):
        config = {
            "connections": json.dumps(
                [
                    {"id": "a", "name": "A", "base_url": "https://api.novelai.net", "keys": ["k"]},
                    {"id": "b", "name": "B", "base_url": "https://relay.example.com/v1", "keys": ["k"]},
                    {
                        "id": "c",
                        "name": "C",
                        "protocol": "openai",
                        "base_url": "https://api.novelai.net",
                        "keys": ["k"],
                    },
                    {"id": "d", "name": "D", "protocol": "novelai", "base_url": "", "keys": ["k"]},
                ]
            )
        }
        entries = {entry["id"]: entry["protocol"] for entry in load_connections(config)}
        # 官方域名仍识别为官方接口；第三方夹具使用当前 /v1 结尾。
        self.assertEqual(entries, {"a": "novelai", "b": "openai", "c": "novelai", "d": "novelai"})


class UpscaleTests(unittest.TestCase):
    def test_upscale_posts_the_official_parts(self):
        calls = []

        async def post(suffix, payload, *, files=None):
            calls.append({"suffix": suffix, "payload": payload, "files": files})
            return zipped(("result.png", BIGPNG)), "NovelAI 官方", None

        client = ImageClient(official_config())
        client.post_once = as_transport(post)
        result = self._run(client.upscale(PNG, 64, 64))
        self.assertEqual(result, BIGPNG)
        self.assertEqual(calls[0]["suffix"], "/ai/upscale")
        self.assertEqual(
            calls[0]["payload"],
            {"image": "image", "model": "nai-diffusion-5-curated", "declared_blur_sigma": 0},
        )
        self.assertEqual(calls[0]["files"], [("image", "blob", "image/png", PNG)])

    def test_upscale_rejects_a_smaller_result(self):
        async def post(suffix, payload, *, files=None):
            return PNG, "NovelAI 官方", None

        client = ImageClient(official_config())
        client.post_once = as_transport(post)
        with self.assertRaises(RemoteError) as caught:
            self._run(client.upscale(PNG, 128, 128))
        self.assertIn("没有比原图大", str(caught.exception))

    def test_upscale_rejects_garbage(self):
        async def post(suffix, payload, *, files=None):
            return b"not a picture", "NovelAI 官方", None

        client = ImageClient(official_config())
        client.post_once = as_transport(post)
        with self.assertRaises(RemoteError) as caught:
            self._run(client.upscale(PNG, 64, 64))
        self.assertIn("无法读取", str(caught.exception))

    @staticmethod
    def _run(awaitable):
        return asyncio.run(awaitable)


class AugmentTests(unittest.TestCase):
    """Picture tools: one picture in, one or three pictures out, order kept."""

    def test_emotion_posts_the_picture_and_the_mood(self):
        calls = []

        async def post(suffix, payload, *, files=None):
            calls.append({"suffix": suffix, "payload": payload, "files": files})
            return zipped(("result.png", BIGPNG)), "NovelAI 官方", None

        client = ImageClient(official_config())
        client.post_once = as_transport(post)
        result = self._run(client.augment(PNG, 64, 64, "emotion", prompt="happy;;smile", defry=2))
        self.assertEqual(result, [BIGPNG])
        self.assertEqual(calls[0]["suffix"], "/ai/augment-image")
        self.assertEqual(
            calls[0]["payload"],
            {
                "req_type": "emotion",
                "use_new_shared_trial": True,
                "width": 64,
                "height": 64,
                "image": "image",
                "prompt": "happy;;smile",
                "defry": 2,
            },
        )
        self.assertEqual(calls[0]["files"], [("image", "blob", "image/png", PNG)])

    def test_colorize_sends_an_empty_prompt_and_clamps_defry(self):
        calls = []

        async def post(suffix, payload, *, files=None):
            calls.append(payload)
            return zipped(("result.png", PNG)), "NovelAI 官方", None

        client = ImageClient(official_config())
        client.post_once = as_transport(post)
        self._run(client.augment(PNG, 64, 64, "colorize"))
        self.assertEqual(calls[0]["prompt"], "")
        self.assertEqual(calls[0]["defry"], 0)
        self._run(client.augment(PNG, 64, 64, "colorize", prompt="#ff8800", defry=9))
        self.assertEqual(calls[1]["prompt"], "#ff8800")
        self.assertEqual(calls[1]["defry"], 5)

    def test_background_removal_keeps_three_pictures_in_archive_order(self):
        # 尺寸故意各不相同：顺序按压缩包条目，不按大小猜。
        cut, backdrop, blend = picture((64, 64)), picture((96, 96)), picture((48, 48))

        async def post(suffix, payload, *, files=None):
            # 去背景只认图和尺寸；提示词和 defry 不是官方字段。
            self.assertEqual(payload["req_type"], "bg-removal")
            self.assertNotIn("prompt", payload)
            self.assertNotIn("defry", payload)
            return (
                zipped(("masked.png", cut), ("generated.png", backdrop), ("blend.png", blend)),
                "NovelAI 官方",
                None,
            )

        client = ImageClient(official_config())
        client.post_once = as_transport(post)
        self.assertEqual(
            self._run(client.augment(PNG, 64, 64, "bg-removal")), [cut, backdrop, blend]
        )

    def test_extra_pictures_are_dropped_and_short_replies_kept(self):
        three = [picture((64, 64)), picture((48, 48)), picture((96, 96))]

        async def post(suffix, payload, *, files=None):
            entries = [
                (f"{index}.png", item) for index, item in enumerate([*three, picture((80, 80))])
            ]
            return zipped(*entries), "NovelAI 官方", None

        client = ImageClient(official_config())
        client.post_once = as_transport(post)
        self.assertEqual(self._run(client.augment(PNG, 64, 64, "bg-removal")), three)

        async def short(suffix, payload, *, files=None):
            return zipped(("1.png", three[0]), ("2.png", three[1])), "NovelAI 官方", None

        client.post_once = as_transport(short)
        self.assertEqual(self._run(client.augment(PNG, 64, 64, "bg-removal")), three[:2])

    def test_a_non_picture_reply_is_a_readable_error(self):
        async def post(suffix, payload, *, files=None):
            return b"not a picture", "NovelAI 官方", None

        client = ImageClient(official_config())
        client.post_once = as_transport(post)
        with self.assertRaises(RemoteError) as caught:
            self._run(client.augment(PNG, 64, 64, "colorize"))
        self.assertIn("图片工具返回的图片无法读取", str(caught.exception))

    def test_an_endpoint_that_does_not_exist_says_so(self):
        async def post(suffix, payload, *, files=None):
            raise RemoteError("图片接口 HTTP 404", 404, request_id="req-404")

        client = ImageClient(official_config())
        client.post_once = as_transport(post)
        with self.assertRaises(RemoteError) as caught:
            self._run(client.augment(PNG, 64, 64, "emotion"))
        self.assertEqual(str(caught.exception), "这个接口不支持图片工具，request_id=req-404")
        self.assertEqual(caught.exception.hint, "这个接口不支持图片工具")
        self.assertEqual(caught.exception.status, 404)

    def test_an_unknown_tool_never_reaches_the_wire(self):
        calls = []

        async def post(suffix, payload, *, files=None):
            calls.append(payload)
            return zipped(("result.png", PNG)), "NovelAI 官方", None

        client = ImageClient(official_config())
        client.post_once = as_transport(post)
        with self.assertRaises(ValueError) as caught:
            self._run(client.augment(PNG, 64, 64, "inpaint"))
        self.assertEqual(
            str(caught.exception),
            "图片工具只能选 emotion、colorize、bg-removal、lineart、sketch、declutter",
        )
        self.assertEqual(calls, [])

    def test_transparent_pictures_come_back_untouched(self):
        # 中间留着人、四周透明，才是能用的抠图；编码原样返回。
        canvas = PILImage.new("RGBA", (32, 32), (0, 0, 0, 0))
        canvas.paste(PILImage.new("RGBA", (16, 16), "#228866"), (8, 8))
        buffer = io.BytesIO()
        canvas.save(buffer, "PNG")
        clear = buffer.getvalue()

        async def post(suffix, payload, *, files=None):
            return clear, "NovelAI 官方", None

        client = ImageClient(official_config())
        client.post_once = as_transport(post)
        self.assertEqual(self._run(client.augment(clear, 32, 32, "bg-removal")), [clear])

    def test_background_removal_rejects_a_thumbnail(self):
        small = [picture((32, 32)), picture((32, 32)), picture((32, 32))]

        async def post(suffix, payload, *, files=None):
            return (
                zipped(*((f"{index}.png", item) for index, item in enumerate(small))),
                "NovelAI 官方",
                None,
            )

        client = ImageClient(official_config())
        client.post_once = as_transport(post)
        with self.assertRaises(RemoteError) as caught:
            self._run(client.augment(PNG, 64, 64, "bg-removal"))
        self.assertIn("去背景没抠好", str(caught.exception))
        self.assertIn("32×32", str(caught.exception))

    def test_background_removal_rejects_an_almost_empty_cutout(self):
        canvas = PILImage.new("RGBA", (64, 64), (0, 0, 0, 0))
        canvas.paste(PILImage.new("RGBA", (2, 2), "#228866"), (0, 0))
        buffer = io.BytesIO()
        canvas.save(buffer, "PNG")
        empty = [buffer.getvalue(), picture((64, 64)), picture((64, 64))]

        async def post(suffix, payload, *, files=None):
            return (
                zipped(*((f"{index}.png", item) for index, item in enumerate(empty))),
                "NovelAI 官方",
                None,
            )

        client = ImageClient(official_config())
        client.post_once = as_transport(post)
        with self.assertRaises(RemoteError) as caught:
            self._run(client.augment(PNG, 64, 64, "bg-removal"))
        self.assertIn("去背景没抠好", str(caught.exception))
        self.assertIn("抠完只剩", str(caught.exception))

    def test_a_bad_cutout_moves_on_to_the_next_connection(self):
        cut, backdrop, blend = picture((64, 64)), picture((64, 64)), picture((64, 64))
        good = [cut, backdrop, blend]
        calls = []

        async def post(name, base_url, key, suffix, payload, *, files=None, **kwargs):
            calls.append(name)
            if len(calls) == 1:
                # 第一家的 200 是“抠空了”的图：换下一家，不算这一家的成果。
                return zipped(("1.png", picture((16, 16))), ("2.png", cut), ("3.png", blend))
            return zipped(*((f"{index}.png", item) for index, item in enumerate(good)))

        client = ImageClient(
            connection_config(
                connection("first", "https://first.test", "k1", name="甲"),
                connection("second", "https://second.test", "k2", name="乙"),
            )
        )
        client.post_once = post
        self.assertEqual(
            self._run(client.augment(PNG, 64, 64, "bg-removal")), good
        )
        self.assertEqual(calls, ["first", "second"])

    def test_defry_is_clamped_and_junk_reads_as_zero(self):
        for value, expected in (
            (0, 0),
            (3, 3),
            (5, 5),
            (9, 5),
            (-2, 0),
            ("3", 3),
            ("x", 0),
            (None, 0),
        ):
            with self.subTest(value=value):
                self.assertEqual(augment_defry(value), expected)

    @staticmethod
    def _run(awaitable):
        return asyncio.run(awaitable)


class LoopbackTests(unittest.IsolatedAsyncioTestCase):
    """Talk to a real HTTP endpoint so the multipart body is the wire body."""

    async def asyncSetUp(self):
        self.calls = []
        self.reply = lambda path: (200, zipped(("result.png", BIGPNG)))

        async def handler(request):
            self.calls.append(
                {
                    "path": request.path,
                    "body": await request.read(),
                    "headers": dict(request.headers),
                }
            )
            answer = self.reply(request.path)
            status, body = answer[0], answer[1]
            headers = answer[2] if len(answer) > 2 else None
            return web.Response(status=status, body=body, headers=headers)
        app = web.Application()
        app.router.add_post("/{tail:.*}", handler)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await self.site.start()
        port = self.site._server.sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self.client = ImageClient(
            {
                **connection_config(
                    connection("native", self.base_url, "official-key", protocol="native")
                ),
                "breaker_cooldown": 0,
            }
        )

    async def asyncTearDown(self):
        await self.runner.cleanup()

    async def test_upscale_multipart_wire_shape(self):
        result = await self.client.upscale(PNG, 64, 64)
        self.assertEqual(result, BIGPNG)
        self.assertEqual(self.calls[0]["path"], "/native/ai/upscale")
        self.assertEqual(self.calls[0]["headers"]["Authorization"], "Bearer official-key")
        body = self.calls[0]["body"]
        self.assertIn(b'name="image"', body)
        self.assertIn(b'filename="blob"', body)
        self.assertIn(b"Content-Type: image/png", body)
        self.assertIn(b'name="request"', body)
        self.assertIn(b"Content-Type: application/json", body)
        self.assertIn(b'"model": "nai-diffusion-5-curated"', body)
        self.assertIn(b'"image": "image"', body)
        self.assertIn(b'"declared_blur_sigma": 0', body)
        self.assertEqual(body.count(b"Content-Disposition"), 2)
        self.assertIn(b"\r\n\r\n" + PNG + b"\r\n", body)

    async def test_upscale_passes_a_bare_picture_through(self):
        self.reply = lambda path: (200, BIGPNG)
        result = await self.client.upscale(PNG, 64, 64)
        self.assertEqual(result, BIGPNG)

    async def test_upscale_surfaces_http_errors(self):
        self.reply = lambda path: (400, b'{"message": "bad image"}')
        with self.assertRaises(RemoteError) as caught:
            await self.client.upscale(PNG, 64, 64)
        self.assertEqual(caught.exception.status, 400)
        self.assertIn("图片接口 HTTP 400", str(caught.exception))

    async def test_error_message_carries_the_human_hint(self):
        # A relay answers 403 with a quota body; the message the model and the
        # job log see should say what happened, not just the status code.
        self.reply = lambda path: (
            403,
            '{"error": {"message": "Not enough quota to pre-consume for this request"}}'.encode(),
        )
        with self.assertRaises(RemoteError) as caught:
            await self.client.generate(ImageRequest(OFFICIAL, "solo | a girl"))
        message = str(caught.exception)
        self.assertIn("HTTP 403", message)
        self.assertIn("余额不足", message)

    async def test_a_body_that_is_not_an_object_still_reports_the_status(self):
        # A relay may answer an error with a JSON array; reading it as an
        # object must not raise inside the error path itself.
        self.reply = lambda path: (403, b'["not", "an", "object"]')
        with self.assertRaises(RemoteError) as caught:
            await self.client.generate(ImageRequest(OFFICIAL, "solo | a girl"))
        self.assertIn("HTTP 403", str(caught.exception))

    async def test_a_redirect_is_not_followed_with_the_key(self):
        # A relay answering 30x would otherwise make aiohttp replay the POST,
        # key included, at whatever host the Location header names.
        self.reply = lambda path: (
            307,
            b"",
            {"Location": self.base_url + "/elsewhere"},
        )
        with self.assertRaises(RemoteError) as caught:
            await self.client.generate(ImageRequest(OFFICIAL, "solo | a girl"))
        self.assertEqual(caught.exception.status, 307)
        self.assertEqual([call["path"] for call in self.calls], ["/native/ai/generate-image"])

    async def test_wrongly_shaped_openai_pictures_read_as_no_image(self):
        client = ImageClient(
            {
                **connection_config(
                    connection("relay", self.base_url, "relay-key", protocol="openai")
                ),
                "breaker_cooldown": 0,
            }
        )
        self.reply = lambda path: (200, b'{"images": "nope", "choices": {"a": 1}}')
        with self.assertRaises(RemoteError) as caught:
            await client.generate(ImageRequest(OFFICIAL, "solo | a girl"))
        self.assertIn("接口未返回唯一图片", str(caught.exception))

    async def test_native_protocol_keeps_the_official_body(self):
        client = ImageClient(
            {
                **connection_config(
                    connection("relay", self.base_url, "relay-key", protocol="native")
                ),
                "breaker_cooldown": 0,
            }
        )
        data, provider, fallback, seed = await client.generate(
            ImageRequest(OFFICIAL, "solo | a girl", steps=17, seed=11)
        )
        self.assertEqual(provider, "relay")
        self.assertEqual((fallback, seed), (None, 11))
        self.assertEqual(self.calls[0]["path"], "/native/ai/generate-image")
        body = json.loads(self.calls[0]["body"])
        self.assertEqual(body["parameters"]["seed"], 11)
        self.assertEqual(body["parameters"]["steps"], 17)
        self.assertEqual(body["input"], "solo | a girl")
        self.assertTrue(data)

    async def test_native_img2img_uses_json_wire_body(self):
        # 不替换传输方法，检查实际 HTTP 请求而非捕获到的 Python 载荷。
        reference = jpeg()
        request = ImageRequest(V45, "a tree", seed=100, strength=0.37, noise=0.24)
        data, provider, fallback, seed = await self.client.generate(request, reference)
        self.assertEqual((data, provider, fallback, seed), (BIGPNG, "native", None, 100))
        self.assertEqual(len(self.calls), 1)
        sent = self.calls[0]
        self.assertEqual(sent["path"], "/native/ai/generate-image")
        self.assertEqual(sent["headers"]["Content-Type"], "application/json")
        body = json.loads(sent["body"])
        self.assertEqual(body["action"], "img2img")
        parameters = body["parameters"]
        self.assertEqual(parameters["image"], base64.b64encode(reference).decode("ascii"))
        self.assertEqual(base64.b64decode(parameters["image"], validate=True), reference)
        self.assertEqual(
            parameters["img2img"], {"strength": request.strength, "color_correct": True}
        )
        self.assertIs(parameters["img2img"]["color_correct"], True)
        self.assertEqual(parameters["seed"], 100)
        self.assertEqual(parameters["extra_noise_seed"], 99)
        self.assertEqual(parameters["strength"], request.strength)
        self.assertEqual(parameters["noise"], request.noise)

    async def test_generated_bytes_survive_untouched(self):
        source = jpeg()
        self.reply = lambda path: (200, zipped(("image.jpg", source)))
        data, provider, fallback, seed = await self.client.generate(
            ImageRequest(OFFICIAL, "solo | a girl", seed=7)
        )
        self.assertEqual(data, source)
        self.assertEqual((provider, fallback, seed), ("native", None, 7))
        self.assertEqual(self.calls[0]["path"], "/native/ai/generate-image")
        # No reference image means a plain JSON body, so the payload is exactly
        # what the official API sees.
        sent = json.loads(self.calls[0]["body"])
        self.assertEqual(sent["model"], OFFICIAL)
        self.assertEqual(sent["action"], "generate")
        self.assertEqual(sent["parameters"]["seed"], 7)
        self.assertNotIn("strength", sent["parameters"])

    async def test_archive_skips_junk_even_when_it_looks_like_an_image(self):
        # Relays in the wild zip an HTML error page next to the picture, and
        # some name that page "error.png"; only magic bytes may decide.
        self.reply = lambda path: (
            200,
            zipped(
                ("error.png", b"<html>upstream said no</html>"),
                ("result.png", BIGPNG),
            ),
        )
        data, provider, fallback, seed = await self.client.generate(
            ImageRequest(OFFICIAL, "a tree", seed=3)
        )
        self.assertEqual(data, BIGPNG)
        self.assertEqual((provider, fallback, seed), ("native", None, 3))

    async def test_archive_without_a_real_picture_is_an_error(self):
        self.reply = lambda path: (200, zipped(("result.png", b"not an image")))
        with self.assertRaises(RemoteError) as caught:
            await self.client.generate(ImageRequest(OFFICIAL, "a tree"))
        self.assertIn("官方接口图片包无效", str(caught.exception))

    async def test_a_successful_non_image_body_is_rejected(self):
        self.reply = lambda path: (200, b'{"image": "https://example.invalid/a.png"}')
        with self.assertRaises(RemoteError) as caught:
            await self.client.generate(ImageRequest(OFFICIAL, "a tree"))
        self.assertIn("官方接口返回的不是图片", str(caught.exception))
        self.assertIsNone(caught.exception.status)

    async def test_upscale_403_says_the_endpoint_is_not_supported(self):
        self.reply = lambda path: (403, b'{"message": "forbidden"}')
        with self.assertRaises(RemoteError) as caught:
            await self.client.upscale(PNG, 64, 64)
        self.assertEqual(str(caught.exception), "这个接口不支持放大")
        self.assertEqual(caught.exception.status, 403)

    async def test_upscale_404_keeps_the_request_id(self):
        self.reply = lambda path: (
            404,
            b'{"message": "not found"}',
            {"X-Request-Id": "req-404"},
        )
        with self.assertRaises(RemoteError) as caught:
            await self.client.upscale(PNG, 64, 64)
        self.assertEqual(caught.exception.status, 404)
        self.assertEqual(caught.exception.request_id, "req-404")
        self.assertIn("这个接口不支持放大", str(caught.exception))
        self.assertIn("request_id=req-404", str(caught.exception))

    async def test_augment_multipart_wire_shape(self):
        result = await self.client.augment(PNG, 64, 64, "colorize", prompt="#ff8800", defry=3)
        self.assertEqual(result, [BIGPNG])
        self.assertEqual(self.calls[0]["path"], "/native/ai/augment-image")
        self.assertEqual(self.calls[0]["headers"]["Authorization"], "Bearer official-key")
        body = self.calls[0]["body"]
        self.assertIn(b'name="image"', body)
        self.assertIn(b'filename="blob"', body)
        self.assertIn(b"Content-Type: image/png", body)
        self.assertIn(b'name="request"', body)
        self.assertIn(b'"req_type": "colorize"', body)
        self.assertIn(b'"use_new_shared_trial": true', body)
        self.assertIn(b'"prompt": "#ff8800"', body)
        self.assertIn(b'"defry": 3', body)
        self.assertEqual(body.count(b"Content-Disposition"), 2)
        self.assertIn(b"\r\n\r\n" + PNG + b"\r\n", body)

    async def test_augment_says_when_the_relay_has_no_picture_tools(self):
        self.reply = lambda path: (404, b'{"message": "not found"}', {"X-Request-Id": "req-404"})
        with self.assertRaises(RemoteError) as caught:
            await self.client.augment(PNG, 64, 64, "emotion", prompt="happy;;")
        self.assertEqual(caught.exception.status, 404)
        self.assertEqual(caught.exception.hint, "这个接口不支持图片工具")
        self.assertIn("request_id=req-404", str(caught.exception))


    async def test_a_rejected_size_is_retried_once_with_a_listed_size(self):
        self.client = ImageClient(
            {
                **connection_config(
                    connection(
                        "native",
                        self.base_url,
                        "official-key",
                        protocol="native",
                        cost_limit=True,
                    )
                ),
                "breaker_cooldown": 0,
            }
        )
        answers = [
            (
                400,
                (
                    '{"error": {"message": "parameters.size 1344x768 被拒绝：generate '
                    '只支持 832x1216、1216x832、1024x1024、768x512"}}'
                ).encode(),
            ),
            (200, BIGPNG),
        ]
        self.reply = lambda path: answers.pop(0)
        notes = []
        result = await self.client.generate(
            ImageRequest(OFFICIAL, "a tree", width=1600, height=896), notes=notes
        )
        self.assertEqual(result[0], BIGPNG)
        sizes = [
            (body["parameters"]["width"], body["parameters"]["height"])
            for body in (json.loads(call["body"].decode()) for call in self.calls)
        ]
        self.assertEqual(sizes, [(1344, 768), (768, 512)])
        self.assertEqual(notes, ["接口只认固定尺寸，改成 768×512 重试过"])

    async def test_a_size_rejection_without_a_list_is_not_retried(self):
        self.reply = lambda path: (400, b'{"message": "parameters.size is invalid"}')
        with self.assertRaises(RemoteError) as caught:
            await self.client.generate(
                ImageRequest(OFFICIAL, "a tree", width=1600, height=896)
            )
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(caught.exception.sizes, ())


class KeyCoolingTests(unittest.TestCase):
    """A 403 is not always about the key, so benching one must be deliberate."""

    def client(self):
        return ImageClient(
            connection_config(connection("relay", "https://relay.example", "relay-key"))
        )

    def test_a_401_benches_the_key(self):
        exc = RemoteError("rejected", 401, hint="HTTP 401，密钥或额度问题")
        self.assertTrue(self.client().cool_key("relay", "relay-key", exc))

    def test_a_403_without_key_wording_keeps_the_key(self):
        # Upscaling on a generation-only relay answers 403; the key is fine.
        exc = RemoteError("forbidden", 403, hint="HTTP 403，这个接口不支持放大")
        self.assertFalse(self.client().cool_key("relay", "relay-key", exc))

    def test_a_403_that_blames_the_key_benches_it(self):
        exc = RemoteError("forbidden", 403, hint="HTTP 403，密钥无效")
        self.assertTrue(self.client().cool_key("relay", "relay-key", exc))


class Img2ImgRetryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.calls = []

    def client(self, failure):
        async def generate_once(
            request,
            reference,
            name,
            base_url,
            key,
            fallback_from=None,
            protocol="openai",
            **_,
        ):
            self.calls.append(request)
            if len(self.calls) <= failure["times"]:
                raise RemoteError("provider said no", failure["status"])
            return b"png", name, fallback_from, request.seed

        client = ImageClient(official_config())
        client.generate_once = generate_once
        return client

    async def test_a_parameter_rejection_gets_one_conservative_strength_retry(self):
        client = self.client({"status": 400, "times": 1})
        data, provider, _fallback, _seed = await client.generate(
            ImageRequest(OFFICIAL, "a tree", strength=0.8), PNG
        )
        self.assertEqual(data, b"png")
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.calls[0].strength, 0.8)
        self.assertEqual(self.calls[1].strength, 0.6)

    async def test_unknown_img2img_failure_does_not_retry_or_lower_strength(self):
        client = self.client({"status": 500, "times": 1})
        with self.assertRaises(RemoteError) as caught:
            await client.generate(ImageRequest(OFFICIAL, "a tree", strength=0.8, seed=123), PNG)
        self.assertFalse(caught.exception.unaccepted)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual((self.calls[0].strength, self.calls[0].seed), (0.8, 123))

    async def test_an_auth_error_is_not_retried(self):
        client = self.client({"status": 401, "times": 9})
        with self.assertRaises(RemoteError) as caught:
            await client.generate(ImageRequest(OFFICIAL, "a tree", strength=0.8), PNG)
        self.assertEqual(caught.exception.status, 401)
        self.assertEqual(len(self.calls), 1)

    async def test_a_text_to_image_request_is_not_retried(self):
        client = self.client({"status": 500, "times": 9})
        with self.assertRaises(RemoteError):
            await client.generate(ImageRequest(OFFICIAL, "a tree", strength=0.8))
        self.assertEqual(len(self.calls), 1)

    async def test_an_already_conservative_request_is_not_retried(self):
        client = self.client({"status": 500, "times": 9})
        with self.assertRaises(RemoteError):
            await client.generate(ImageRequest(OFFICIAL, "a tree", strength=0.6), PNG)
        self.assertEqual(len(self.calls), 1)


class VibeEncodingTests(unittest.TestCase):
    """The encoder answer arrives as raw bytes on the official endpoint."""

    def test_raw_bytes_become_base64_text(self):
        self.assertEqual(
            vibe_encoding(picture()), base64.b64encode(picture()).decode("ascii")
        )

    def test_base64_text_is_kept_as_is(self):
        text = base64.b64encode(picture())
        self.assertEqual(vibe_encoding(text), text.decode("ascii"))

    def test_an_empty_answer_is_an_error(self):
        with self.assertRaises(RemoteError):
            vibe_encoding(b"")


class VibeTests(PayloadCase):
    async def test_one_vibe_encodes_the_picture_and_sends_defaults(self):
        captured = await self.payloads(
            ImageRequest(V45, "a tree", vibe=True), vibe_image=PNG
        )
        encode = captured[0]
        self.assertEqual(encode["suffix"], "/ai/encode-vibe")
        self.assertEqual(
            encode["payload"],
            {"image": "image", "model": V45, "information_extracted": 0.7},
        )
        self.assertEqual(encode["files"], [("image", "blob", "image/png", PNG)])
        parameters = generation(captured)
        self.assertEqual(
            parameters["reference_image_multiple"],
            [base64.b64encode(picture()).decode("ascii")],
        )
        self.assertEqual(parameters["reference_strength_multiple"], [0.6])
        # The encoding already carries the extracted information; sending the
        # separate list again is what the official client avoids.
        self.assertNotIn("reference_information_extracted_multiple", parameters)
        self.assertIs(parameters["normalize_reference_strength_multiple"], False)

    async def test_two_vibes_normalize_their_strengths(self):
        captured = await self.payloads(
            ImageRequest(V45, "a tree", vibe=True),
            vibe_image=[PNG, BIGPNG],
        )
        self.assertEqual([item["suffix"] for item in captured].count("/ai/encode-vibe"), 2)
        parameters = generation(captured)
        self.assertEqual(len(parameters["reference_image_multiple"]), 2)
        self.assertEqual(parameters["reference_strength_multiple"], [0.5, 0.5])
        self.assertIs(parameters["normalize_reference_strength_multiple"], True)

    async def test_the_plain_reference_can_be_the_vibe_source(self):
        captured = await self.payloads(
            ImageRequest(V45, "a tree", vibe=True), reference=PNG
        )
        self.assertEqual(captured[0]["suffix"], "/ai/encode-vibe")
        self.assertEqual(captured[0]["files"], [("image", "blob", "image/png", PNG)])

    async def test_a_vibe_request_without_a_picture_sends_nothing(self):
        parameters = await self.parameters(ImageRequest(V45, "a tree", vibe=True))
        self.assertNotIn("reference_image_multiple", parameters)

    async def test_v5_drops_the_vibe_request_entirely(self):
        captured = await self.payloads(
            ImageRequest(OFFICIAL, "a tree", vibe=True), vibe_image=PNG
        )
        self.assertEqual([item["suffix"] for item in captured], ["/ai/generate-image"])
        self.assertNotIn("reference_image_multiple", generation(captured))


class DirectorTests(PayloadCase):
    async def test_director_references_send_five_fields(self):
        request = ImageRequest(
            V45,
            "a tree",
            director=(DirectorReference("character, red hair", 0.8, 0.5, fidelity=0.25),),
        )
        parameters = await self.parameters(request, director_images=(PNG,))
        # V4.5 的参考图会先铺进官方画布（64×64 是方图，落到 1472×1472），所以不比对原字节。
        padded = PILImage.open(
            io.BytesIO(base64.b64decode(parameters["director_reference_images"][0]))
        )
        self.assertEqual((padded.width, padded.height), (1472, 1472))
        self.assertEqual(
            parameters["director_reference_descriptions"],
            [
                {
                    "caption": {"base_caption": "character, red hair", "char_captions": []},
                    "legacy_uc": False,
                }
            ],
        )
        self.assertEqual(parameters["director_reference_information_extracted"], [0.5])
        self.assertEqual(parameters["director_reference_strength_values"], [0.8])
        self.assertAlmostEqual(
            parameters["director_reference_secondary_strength_values"][0], 0.75
        )
        self.assertIs(parameters["normalize_reference_strength_multiple"], True)

    async def test_fidelity_defaults_to_full_and_v5_ignores_it(self):
        request = ImageRequest(V45, "a tree", director=(DirectorReference("x"),))
        parameters = await self.parameters(request, director_images=(PNG,))
        self.assertEqual(parameters["director_reference_secondary_strength_values"], [0.0])
        # 官方客户端对每个精准参考固定发 1，个别中转只接受 1，所以默认必须也是 1。
        self.assertEqual(parameters["director_reference_information_extracted"], [1.0])
        request = ImageRequest(
            OFFICIAL, "a tree", director=(DirectorReference("x", fidelity=0.25),)
        )
        parameters = await self.parameters(request, director_images=(PNG,))
        self.assertEqual(parameters["director_reference_secondary_strength_values"], [0.0])

    async def test_v5_director_references_use_outfit_captions_and_bucket_crops(self):
        request = ImageRequest(
            OFFICIAL,
            "a tree",
            director=(
                DirectorReference(kind="character", prefer_same_outfit=True, strength=2.5),
            ),
        )
        parameters = await self.parameters(request, director_images=(PNG,))
        self.assertEqual(
            parameters["director_reference_descriptions"],
            [
                {
                    "caption": {"base_caption": "character_mainoutfit", "char_captions": []},
                    "legacy_uc": False,
                }
            ],
        )
        self.assertEqual(parameters["director_reference_strength_values"], [2.5])
        self.assertEqual(parameters["director_reference_secondary_strength_values"], [0.0])
        image = PILImage.open(
            io.BytesIO(base64.b64decode(parameters["director_reference_images"][0]))
        )
        self.assertIn((image.width, image.height), precise_buckets.BUCKETS)

    async def test_v45_reference_pictures_are_padded_to_the_official_canvas(self):
        # V4.5 只认 1024×1536 / 1536×1024 / 1472×1472 这几种参考画布，
        # 竖图铺上去要留黑边，原样送会被上游当非法请求退回。
        request = ImageRequest(V45, "a tree", director=(DirectorReference("x"),))
        parameters = await self.parameters(request, director_images=(picture((64, 128)),))
        image = PILImage.open(
            io.BytesIO(base64.b64decode(parameters["director_reference_images"][0]))
        )
        self.assertEqual((image.width, image.height), (1024, 1536))
        self.assertEqual(image.getpixel((4, 4)), (0, 0, 0))
        self.assertEqual(image.getpixel((512, 768)), (0x22, 0x88, 0x66))

    async def test_v45_reference_pictures_use_the_wide_canvas_for_wide_pictures(self):
        request = ImageRequest(V45, "a tree", director=(DirectorReference("x"),))
        parameters = await self.parameters(request, director_images=(picture((128, 64)),))
        image = PILImage.open(
            io.BytesIO(base64.b64decode(parameters["director_reference_images"][0]))
        )
        self.assertEqual((image.width, image.height), (1536, 1024))
        self.assertEqual(image.getpixel((8, 8)), (0, 0, 0))
        self.assertEqual(image.getpixel((768, 512)), (0x22, 0x88, 0x66))

    async def test_director_references_win_over_a_vibe_picture(self):
        request = ImageRequest(V45, "a tree", vibe=True, director=(DirectorReference("x"),))
        captured = await self.payloads(request, vibe_image=PNG, director_images=(PNG,))
        self.assertEqual([item["suffix"] for item in captured], ["/ai/generate-image"])
        self.assertNotIn("reference_image_multiple", generation(captured))

    def test_director_references_are_truncated_to_sixteen(self):
        request = ImageRequest(
            V45,
            "a tree",
            director=tuple(DirectorReference(str(index)) for index in range(20)),
        )
        self.assertEqual(len(request.director), 16)


class CenterTests(PayloadCase):
    async def test_explicit_centers_replace_the_automatic_layout(self):
        request = ImageRequest(
            OFFICIAL,
            "two girls | red hair | blue hair",
            character_centers=(GRID_POSITIONS["A1"], GRID_POSITIONS["C3"]),
        )
        parameters = await self.parameters(request)
        self.assertIs(parameters["v4_prompt"]["use_coords"], True)
        self.assertEqual(
            [item["centers"] for item in parameters["v4_prompt"]["caption"]["char_captions"]],
            [[{"x": 0.1, "y": 0.1}], [{"x": 0.5, "y": 0.5}]],
        )
        self.assertEqual(
            [item["center"] for item in parameters["characterPrompts"]],
            [{"x": 0.1, "y": 0.1}, {"x": 0.5, "y": 0.5}],
        )

    async def test_one_character_with_a_center_keeps_use_coords_off(self):
        # A single caption cannot be placed against anything else, so the
        # official contract asks for the flag off even when a center exists.
        request = ImageRequest(
            OFFICIAL, "solo | a girl", character_centers=(GRID_POSITIONS["C3"],)
        )
        parameters = await self.parameters(request)
        self.assertIs(parameters["v4_prompt"]["use_coords"], False)
        self.assertEqual(
            parameters["v4_prompt"]["caption"]["char_captions"][0]["centers"],
            [{"x": 0.5, "y": 0.5}],
        )
        self.assertEqual(
            parameters["characterPrompts"][0]["center"], {"x": 0.5, "y": 0.5}
        )


class CapabilityTests(unittest.TestCase):
    def test_v5_rejects_sm_and_vibe_but_takes_director(self):
        self.assertFalse(supports(OFFICIAL, "sm"))
        self.assertFalse(supports(OFFICIAL, "vibe"))
        self.assertFalse(supports(OFFICIAL, "variety_plus"))
        # V5 用电影级参考替代了 V4.5 的精确参考，但仍支持精确参考参数本身。
        self.assertTrue(supports(OFFICIAL, "director"))

    def test_45_takes_director_and_variety_plus(self):
        self.assertTrue(supports(V45, "director"))
        self.assertTrue(supports(V45, "variety_plus"))
        self.assertTrue(supports(V45, "vibe"))
        self.assertFalse(supports(V45, "sm"))

    def test_an_unknown_model_supports_nothing(self):
        self.assertFalse(supports("not-a-model", "vibe"))


class MetadataInheritTests(unittest.TestCase):
    def test_only_known_keys_come_back(self):
        text = (
            "a tree\n"
            "Steps: 23, Sampler: k_euler_ancestral, CFG scale: 5, Seed: 424242, "
            "Size: 832x1216, Model: nai-diffusion-5-full"
        )
        self.assertEqual(
            inherit_from_metadata(png_with_text("parameters", text)),
            {
                "seed": 424242,
                "steps": 23,
                "scale": 5,
                "sampler": "k_euler_ancestral",
                "width": 832,
                "height": 1216,
            },
        )

    def test_a_picture_without_metadata_gives_an_empty_dict(self):
        self.assertEqual(inherit_from_metadata(PNG), {})
        self.assertEqual(inherit_from_metadata(b"not an image"), {})


class PositionValueTests(unittest.TestCase):
    """Spoken positions and the 1-9 shorthand map onto the A1..E5 grid."""

    def test_grid_covers_five_columns_and_five_rows(self):
        self.assertEqual(len(GRID_POSITIONS), 25)
        self.assertEqual(GRID_POSITIONS["A1"], (0.1, 0.1))
        self.assertEqual(GRID_POSITIONS["C3"], (0.5, 0.5))
        self.assertEqual(GRID_POSITIONS["E5"], (0.9, 0.9))

    def test_grid_labels_keep_their_case_insensitive_spelling(self):
        for label in GRID_POSITIONS:
            for written in (label, label.lower(), f" {label} "):
                with self.subTest(label=label, written=written):
                    self.assertEqual(position_value(written), label)

    def test_numbers_read_row_by_row_like_a_keypad(self):
        expected = ["A1", "B1", "C1", "A2", "B2", "C2", "A3", "B3", "C3"]
        self.assertEqual(
            [position_value(str(number)) for number in range(1, 10)], expected
        )
        self.assertEqual([position_value(number) for number in range(1, 10)], expected)
        self.assertEqual(position_value(" 7 "), "A3")
        self.assertEqual(position_value("第9个"), "C3")

    def test_chinese_side_words_take_the_middle_cell(self):
        words = {
            "左": "A2", "左边": "A2", "左侧": "A2",
            "右": "C2", "右边": "C2", "右侧": "C2",
            "中": "B2", "中间": "B2", "中央": "B2",
            "上": "B1", "上面": "B1", "上方": "B1",
            "下": "B3", "下面": "B3", "下方": "B3",
        }
        for word, label in words.items():
            with self.subTest(word=word):
                self.assertEqual(position_value(word), label)

    def test_chinese_diagonals_take_their_corner(self):
        words = {
            "左上": "A1", "左上方": "A1", "右上": "C1", "右上方": "C1",
            "左下": "A3", "左下方": "A3", "右下": "C3", "右下方": "C3",
        }
        for word, label in words.items():
            with self.subTest(word=word):
                self.assertEqual(position_value(word), label)

    def test_english_words_ignore_case_and_separators(self):
        words = {
            "left": "A2", "right": "C2", "center": "B2", "top": "B1", "bottom": "B3",
            "top left": "A1", "top right": "C1", "bottom left": "A3", "bottom right": "C3",
        }
        for word, label in words.items():
            variants = (
                word,
                word.upper(),
                word.title(),
                word.replace(" ", "-"),
                word.replace(" ", "_"),
                word.replace(" ", "").title(),
            )
            for written in variants:
                with self.subTest(word=word, written=written):
                    self.assertEqual(position_value(written), label)

    def test_row_phrases_name_a_whole_cell(self):
        phrases = {
            "上排左": "A1", "上排中": "B1", "上排右": "C1",
            "中排左": "A2", "中排中": "B2", "中排右": "C2",
            "下排左": "A3", "下排中": "B3", "下排右": "C3",
        }
        for phrase, label in phrases.items():
            with self.subTest(phrase=phrase):
                self.assertEqual(position_value(phrase), label)

    def test_unknown_and_empty_input_is_none(self):
        for value in (
            "", "   ", None, "F1", "A6", "0", "10", "上排", "中间偏左",
            "top middle", "middle", "left top", "第九个", "左边上",
        ):
            with self.subTest(value=value):
                self.assertIsNone(position_value(value))
        for value in (3.5, [], {}, True):
            with self.subTest(value=value):
                self.assertIsNone(position_value(value))


