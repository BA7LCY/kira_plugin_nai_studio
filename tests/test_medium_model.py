"""V5 Medium（Turbo）档：模型归一、固定参数、计费与 wire 字段。"""

import json
import unittest

from kira_plugin_nai_studio.core.domain import (
    MEDIUM_ID,
    MEDIUM_STEPS,
    MODEL_IDS,
    ImageRequest,
    anlas_cost,
    family,
    free_sample,
    is_medium,
    model_id,
    precise_capabilities,
    quality_key,
    quality_tags,
    samplers_for,
    supports,
)
from kira_plugin_nai_studio.core.generation_application import GenerationApplication
from kira_plugin_nai_studio.core.tool_catalog import tool_specs
from test_payload import PayloadCase, generation

MEDIUM = "nai5m"
FULL = "nai-diffusion-5-full"


class KeyTests(unittest.TestCase):
    """短键与完整 id 都指向 Medium，且仍属于 V5 族。"""

    def test_short_key_and_full_ids_resolve_to_medium(self):
        self.assertEqual(MODEL_IDS[MEDIUM], MEDIUM_ID)
        self.assertEqual(model_id(MEDIUM), "nai-diffusion-5-full-medium")
        self.assertEqual(model_id("nai-diffusion-5-full-medium"), "nai-diffusion-5-full-medium")
        self.assertEqual(family(MEDIUM), "nai5")
        self.assertEqual(family(MEDIUM_ID), "nai5")
        self.assertEqual(family(f"{MEDIUM_ID}-inpainting"), "nai5")

    def test_medium_detection_covers_inpainting_and_rejects_others(self):
        for value in (MEDIUM, "nai-diffusion-5-full-medium", f"{MEDIUM_ID}-inpainting"):
            with self.subTest(value=value):
                self.assertTrue(is_medium(value))
        for value in ("nai5", "nai5c", FULL, "nai4", "", "unknown"):
            with self.subTest(value=value):
                self.assertFalse(is_medium(value))

    def test_capabilities_follow_v5(self):
        self.assertTrue(supports(MEDIUM, "director"))
        self.assertFalse(supports(MEDIUM, "vibe"))
        self.assertFalse(supports(MEDIUM, "variety_plus"))
        precise = precise_capabilities(MEDIUM)
        self.assertTrue(precise.supported)
        self.assertTrue(precise.outfit)
        self.assertTrue(precise.buckets)
        self.assertFalse(precise.infill)
        self.assertEqual(precise.strength_max, 5.0)
        self.assertEqual(samplers_for(MEDIUM), samplers_for("nai5"))
        self.assertEqual(quality_key(MEDIUM), "nai5")
        self.assertEqual(quality_tags(MEDIUM), quality_tags("nai5"))

    def test_model_error_lists_the_medium_key(self):
        with self.assertRaises(ValueError) as caught:
            family("nai-diffusion-6-full")
        self.assertIn("nai5m", str(caught.exception))


class NormalizeTests(unittest.TestCase):
    """服务端固定的参数在请求里就写成真值，预览、报价和存档看到同一份。"""

    def test_medium_forces_the_official_settings(self):
        request = ImageRequest(
            MEDIUM,
            "a tree",
            steps=28,
            sampler="k_euler",
            uc_preset="light",
            negative_prompt="bad",
            negative_from_preset=True,
            cfg_rescale=0.7,
            variety_plus=True,
        )
        self.assertEqual(request.steps, MEDIUM_STEPS)
        self.assertEqual(request.sampler, "k_euler_ancestral")
        self.assertEqual(request.uc_preset, "heavy")
        self.assertEqual(request.negative_prompt, "")
        self.assertFalse(request.negative_from_preset)
        self.assertEqual(request.cfg_rescale, 0)
        self.assertFalse(request.variety_plus)
        self.assertEqual(request.model, MEDIUM)

    def test_inpainting_id_is_normalized_too(self):
        request = ImageRequest(f"{MEDIUM_ID}-inpainting", "a tree", steps=28)
        self.assertEqual(request.steps, MEDIUM_STEPS)

    def test_v5_full_keeps_what_the_user_asked(self):
        request = ImageRequest(FULL, "a tree", steps=28, sampler="k_euler", uc_preset="light")
        self.assertEqual(request.steps, 28)
        self.assertEqual(request.sampler, "k_euler")
        self.assertEqual(request.uc_preset, "light")


class BillingTests(unittest.TestCase):
    """计费按 14 步与官方 stepCostFactor，而不是用户填的 28 步。"""

    def test_medium_is_cheaper_than_a_full_v5_sample(self):
        medium = anlas_cost(MEDIUM, 832, 1216, 28)
        full = anlas_cost(FULL, 832, 1216, 28)
        self.assertEqual(medium, 17)
        self.assertEqual(full, 30)
        self.assertEqual(anlas_cost(MEDIUM, 512, 512, 28), 5)
        self.assertEqual(anlas_cost(MEDIUM, 1024, 1024, 28), 18)

    def test_medium_request_bills_the_normalized_steps(self):
        request = ImageRequest(MEDIUM, "a tree", width=832, height=1216, steps=28)
        self.assertEqual(anlas_cost(request.model, request.width, request.height, request.steps), 17)

    def test_medium_stays_inside_the_free_sample(self):
        self.assertTrue(free_sample(1024, 1024, MEDIUM_STEPS))
        self.assertFalse(free_sample(1024, 1024, 29))


class MediumWireTests(PayloadCase):
    """原生与 OpenAI 两种 payload 都不发 Medium 不认的字段。"""

    async def test_native_payload_drops_the_unsupported_fields(self):
        request = ImageRequest(
            MEDIUM,
            "a tree",
            negative_prompt="bad",
            cfg_rescale=0.7,
            variety_plus=True,
        )
        captured = await self.payloads(request)
        self.assertEqual(captured[0]["payload"]["model"], MEDIUM_ID)
        parameters = generation(captured)
        self.assertEqual(parameters["steps"], MEDIUM_STEPS)
        self.assertEqual(parameters["sampler"], "k_euler_ancestral")
        self.assertEqual(parameters["ucPresetId"], "heavy")
        self.assertEqual(parameters["negative_prompt"], "")
        self.assertNotIn("noise_schedule", parameters)
        self.assertNotIn("cfg_rescale", parameters)
        self.assertNotIn("skip_cfg_above_sigma", parameters)

    async def test_openai_payload_drops_the_unsupported_fields(self):
        request = ImageRequest(MEDIUM, "a tree", cfg_rescale=0.7)
        captured = await self.payloads(request, protocol="openai")
        payload = captured[0]["payload"]
        self.assertEqual(payload["model"], MEDIUM_ID)
        self.assertEqual(payload["steps"], MEDIUM_STEPS)
        self.assertEqual(payload["sampler"], "k_euler_ancestral")
        self.assertNotIn("noise_schedule", payload)
        self.assertNotIn("cfg_rescale", payload)

    async def test_full_v5_still_sends_both_fields(self):
        request = ImageRequest(FULL, "a tree", cfg_rescale=0.7)
        parameters = await self.parameters(request)
        self.assertIn("noise_schedule", parameters)
        self.assertEqual(parameters["cfg_rescale"], 0.7)


class ComposeTests(unittest.TestCase):
    """工具里写 nai5m 时，组装出来的请求与入队报价都是 Medium。"""

    def composed(self):
        return GenerationApplication().compose(
            requested=MEDIUM, model="nai5", settings={}, subject="a tree"
        )

    def test_compose_keeps_the_medium_wire_id(self):
        request = self.composed().request
        self.assertEqual(request.model, MEDIUM_ID)
        self.assertEqual(request.steps, MEDIUM_STEPS)

    def test_jobs_bill_the_medium_price(self):
        request = self.composed().request
        job = GenerationApplication().jobs(
            request, 1, owner="owner", sid="sid", batch="", target={}, source="",
        )[0]
        self.assertEqual(job["request"]["model"], MEDIUM_ID)
        self.assertEqual(job["anlas"], 17)


class CatalogTests(unittest.TestCase):
    """工具列表与设置页都把 Medium 当可选档位。"""

    def test_tool_spec_offers_medium_with_an_explanation(self):
        specs = tool_specs(
            enabled=True,
            allowlisted=True,
            batch=4,
            automatic=True,
            models=["nai4", "nai4c", "nai5", "nai5c", MEDIUM],
        )
        generate = next(item for item in specs if item.name == "nai_generate")
        field = generate.properties["model"]
        self.assertIn(MEDIUM, field["enum"])
        self.assertIn("Medium", field["description"])

    def test_settings_schema_offers_the_medium_id(self):
        with open("settings_schema.json", encoding="utf-8") as handle:
            schema = json.load(handle)
        options = schema["nai5"]["fields"]["model"]["options"]
        self.assertIn("nai-diffusion-5-full-medium", options)


if __name__ == "__main__":
    unittest.main()
