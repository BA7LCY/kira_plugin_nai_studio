"""增强放大：档位、目标尺寸、防糊词、3MP 与请求布线。"""

import io
import json
import unittest

from kira_plugin_nai_studio.core.client import ImageClient, RemoteError
from kira_plugin_nai_studio.core.domain import (
    ENHANCE_AREA_LIMIT,
    ImageRequest,
    anlas_cost,
    enhance_level,
    enhance_plan,
    enhance_prompt,
)
from kira_plugin_nai_studio.main import NaiStudio
from PIL import Image as PILImage

V45 = "nai-diffusion-4-5-full"
V5 = "nai-diffusion-5-full"


def picture(size=(64, 64), color="#336699") -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", size, color).save(buffer, "PNG")
    return buffer.getvalue()


def request(**fields):
    values = {"model": V45, "prompt": "一只黑猫"}
    values.update(fields)
    return ImageRequest(**values)


def official_config(cost_limit=False):
    return {
        "connections": json.dumps(
            [
                {
                    "id": "novelai",
                    "name": "NovelAI 官方",
                    "protocol": "novelai",
                    "base_url": "",
                    "keys": ["official-key"],
                    "stream": False,
                    "cost_limit": cost_limit,
                }
            ],
            ensure_ascii=False,
        ),
        "chain": "[]",
        "breaker_cooldown": 0,
    }


def openai_config():
    return {
        "connections": json.dumps(
            [
                {
                    "id": "relay",
                    "name": "中转",
                    "protocol": "openai",
                    "base_url": "https://example.test/v1",
                    "keys": ["relay-key"],
                    "stream": False,
                    "cost_limit": False,
                }
            ],
            ensure_ascii=False,
        ),
        "chain": "[]",
        "breaker_cooldown": 0,
    }


class LevelTests(unittest.TestCase):
    def test_zero_turns_it_off_and_five_is_the_top(self):
        self.assertEqual(enhance_level(0), 0)
        self.assertEqual(enhance_level(5), 5)

    def test_bad_levels_are_refused(self):
        for value in (True, 6, -1, 2.0, "3", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    enhance_level(value)


class PlanTests(unittest.TestCase):
    def test_a_small_base_doubles_up_to_the_megapixel(self):
        plan = enhance_plan(V45, 512, 512, 3)
        self.assertEqual((plan.width, plan.height), (1024, 1024))
        self.assertEqual(plan.factor, 2.0)
        self.assertFalse(plan.max_scale)
        self.assertEqual((plan.strength, plan.noise), (0.5, 0.0))

    def test_a_megapixel_base_uses_the_one_and_a_half_factor(self):
        plan = enhance_plan(V45, 1024, 1024, 3)
        self.assertEqual((plan.width, plan.height), (1536, 1536))
        self.assertEqual(plan.factor, 1.5)
        self.assertLessEqual(plan.width * plan.height, ENHANCE_AREA_LIMIT)

    def test_a_large_base_keeps_its_size_instead_of_going_over_three_megapixels(self):
        plan = enhance_plan(V45, 2048, 1024, 3)
        self.assertEqual((plan.width, plan.height), (2048, 1024))
        self.assertEqual(plan.factor, 1.0)

    def test_level_five_keeps_the_size_for_v45(self):
        plan = enhance_plan(V45, 512, 512, 5)
        self.assertEqual((plan.width, plan.height), (1024, 1024))
        self.assertFalse(plan.max_scale)
        self.assertEqual((plan.strength, plan.noise), (0.7, 0.1))

    def test_v5_level_five_asks_the_server_to_upscale_a_small_base(self):
        plan = enhance_plan(V5, 512, 512, 5)
        self.assertTrue(plan.max_scale)
        self.assertEqual((plan.width, plan.height), (512, 512))
        self.assertEqual(plan.factor, 1.0)

    def test_v5_level_five_rounds_a_loose_base_to_the_grid(self):
        plan = enhance_plan(V5, 1600, 1500, 5)
        self.assertTrue(plan.max_scale)
        self.assertEqual((plan.width, plan.height), (1600, 1472))

    def test_v5_level_five_does_not_use_the_server_past_the_area_gate(self):
        plan = enhance_plan(V5, 1792, 1472, 5)
        self.assertFalse(plan.max_scale)
        self.assertEqual(plan.factor, 1.0)

    def test_level_zero_is_not_a_plan(self):
        with self.assertRaises(ValueError):
            enhance_plan(V45, 512, 512, 0)


class PromptTests(unittest.TestCase):
    def test_the_official_weights_are_appended_once(self):
        self.assertEqual(enhance_prompt("一只黑猫"), "一只黑猫, -2::upscaled, blurry::,")
        once = enhance_prompt("一只黑猫")
        self.assertEqual(enhance_prompt(once), once)

    def test_a_text_block_gets_the_weights_in_front_of_it(self):
        self.assertEqual(
            enhance_prompt("一只黑猫, text:白色背景"),
            "一只黑猫, -2::upscaled, blurry::,text:白色背景",
        )

    def test_an_existing_marker_is_left_alone(self):
        prompt = "一只黑猫, -2::upscaled, blurry::,"
        self.assertEqual(enhance_prompt(prompt), prompt)


class ValidationTests(unittest.TestCase):
    def test_a_plain_request_stays_under_two_megapixels(self):
        with self.assertRaises(ValueError):
            request(width=2048, height=1088)

    def test_an_enhanced_request_may_use_three_megapixels(self):
        built = request(width=2048, height=1024, enhance=3, enhanced=True)
        self.assertEqual((built.width, built.height), (2048, 1024))

    def test_the_flag_and_the_level_must_agree(self):
        with self.assertRaises(ValueError):
            request(enhance=3)
        with self.assertRaises(ValueError):
            request(enhance=0, enhanced=True)
        with self.assertRaises(ValueError):
            request(enhance=1, enhanced=False, upscaled_enhance=True)

    def test_the_level_range_is_enforced_on_the_request(self):
        with self.assertRaises(ValueError):
            request(enhance=6, enhanced=True)


class EnhanceRequestTests(unittest.TestCase):
    def test_the_plan_replaces_size_and_sampling_but_not_an_explicit_choice(self):
        base = request()
        plan = enhance_plan(V45, 512, 512, 3)
        built = NaiStudio.enhance_request(
            base, plan, 3, strength_explicit=False, noise_explicit=False
        )
        self.assertEqual((built.width, built.height), (1024, 1024))
        self.assertEqual((built.strength, built.noise), (0.5, 0.0))
        self.assertEqual(built.enhance, 3)
        self.assertTrue(built.enhanced)
        self.assertFalse(built.upscaled_enhance)
        self.assertIn("upscaled, blurry", built.prompt)

        kept = NaiStudio.enhance_request(
            request(strength=0.4, noise=0.3),
            plan,
            3,
            strength_explicit=True,
            noise_explicit=True,
        )
        self.assertEqual((kept.strength, kept.noise), (0.4, 0.3))

    def test_the_preview_names_the_level_and_the_output_size(self):
        plan = enhance_plan(V45, 512, 512, 3)
        built = NaiStudio.enhance_request(
            request(), plan, 3, strength_explicit=False, noise_explicit=False
        )
        facts = NaiStudio.preview_facts(built, 1)
        self.assertEqual(facts["增强"], "第 3 档，出图 1024x1024")
        self.assertEqual(facts["尺寸"], "1024x1024")
        self.assertNotEqual(facts["费用"], "在免费额度内，这张不花 Anlas")

    def test_the_server_upscale_is_priced_at_the_three_megapixel_ceiling(self):
        plan = enhance_plan(V5, 512, 512, 5)
        built = NaiStudio.enhance_request(
            request(model=V5), plan, 5, strength_explicit=False, noise_explicit=False
        )
        facts = NaiStudio.preview_facts(built, 1)
        self.assertTrue(built.upscaled_enhance)
        self.assertEqual(facts["增强"], "第 5 档，服务端放大到约 3MP")
        expected = anlas_cost(V5, 2048, 1536, built.steps)
        self.assertEqual(facts["费用"], f"按服务端放大到 3MP 上限算，预计消耗 {expected} Anlas")


class WireTests(unittest.IsolatedAsyncioTestCase):
    async def parameters(self, built, *, config=None, reference=None):
        captured = []

        async def capture(name, base_url, key, suffix, payload, files=None, **kwargs):
            captured.append(payload)
            return picture((8, 8))

        client = ImageClient(config or official_config())
        client.post_once = capture
        await client.generate(built, reference or picture())
        return captured[0]["parameters"]

    async def test_the_server_upscale_flag_reaches_the_payload(self):
        built = request(
            model=V5, width=512, height=512, enhance=5, enhanced=True, upscaled_enhance=True
        )
        parameters = await self.parameters(built)
        self.assertIs(parameters["upscaled_enhance"], True)
        self.assertEqual((parameters["width"], parameters["height"]), (512, 512))

    async def test_an_enhanced_request_is_not_shrunk_by_the_cost_limit(self):
        built = request(width=1600, height=896, enhance=3, enhanced=True)
        parameters = await self.parameters(built, config=official_config(cost_limit=True))
        self.assertEqual((parameters["width"], parameters["height"]), (1600, 896))

        plain = request(width=1600, height=896)
        shrunk = await self.parameters(plain, config=official_config(cost_limit=True))
        self.assertLess(shrunk["width"] * shrunk["height"], 1_048_576)

    async def test_an_openai_relay_refuses_the_server_upscale(self):
        built = request(
            model=V5, width=512, height=512, enhance=5, enhanced=True, upscaled_enhance=True
        )
        with self.assertRaises(RemoteError) as caught:
            await self.parameters(built, config=openai_config())
        self.assertIn("这条连接不支持增强放大", str(caught.exception))
