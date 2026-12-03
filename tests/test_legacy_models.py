"""退出旧 V4/V3 运行支持；旧图片与参数仍可只读保留。"""

import io
import json
import unittest
from pathlib import Path

from kira_plugin_nai_studio.core import metadata, png_metadata
from kira_plugin_nai_studio.core.domain import (
    MODEL_IDS,
    MODELS,
    ImageRequest,
    family,
    is_medium,
    model_id,
)
from kira_plugin_nai_studio.core.settings import normalize
from kira_plugin_nai_studio.tests import test_studio as fixtures
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RETIRED = (
    "nai40",
    "nai40c",
    "nai3",
    "nai3f",
    "nai-diffusion-4-full",
    "nai-diffusion-4-full-inpainting",
    "nai-diffusion-4-curated-preview",
    "nai-diffusion-4-curated-inpainting",
    "nai-diffusion-3",
    "nai-diffusion-3-inpainting",
    "nai-diffusion-furry-3",
    "nai-diffusion-furry-3-inpainting",
)
CURRENT = {
    "nai4": "nai-diffusion-4-5-full",
    "nai4c": "nai-diffusion-4-5-curated",
    "nai5": "nai-diffusion-5-full",
    "nai5c": "nai-diffusion-5-curated",
    "nai5m": "nai-diffusion-5-full-medium",
}


class RetiredModelTests(unittest.TestCase):
    def test_current_aliases_keep_full_curated_and_medium(self):
        self.assertEqual(MODELS, {"nai4": CURRENT["nai4"], "nai5": CURRENT["nai5"]})
        self.assertEqual(MODEL_IDS, CURRENT)
        for alias, wire in CURRENT.items():
            with self.subTest(model=alias):
                expected = "nai4" if alias.startswith("nai4") else "nai5"
                self.assertEqual(family(alias), expected)
                self.assertEqual(family(wire), expected)
                self.assertEqual(model_id(alias), wire)
                self.assertEqual(model_id(wire), wire)
        self.assertTrue(is_medium("nai5m"))

    def test_retired_models_are_rejected(self):
        for model in RETIRED:
            with self.subTest(model=model):
                with self.assertRaisesRegex(ValueError, "模型"):
                    family(model)
                with self.assertRaisesRegex(ValueError, "模型"):
                    model_id(model)
                with self.assertRaises(ValueError):
                    ImageRequest(model, "a tree")

    def test_two_model_settings_keep_existing_values(self):
        saved = normalize(
            {
                "nai4": {"steps": 19, "scale": 6.5},
                "nai5": {"steps": 21},
                "access": {"default_family": "nai5"},
            }
        )
        self.assertEqual(saved["nai4"]["steps"], 19)
        self.assertEqual(saved["nai4"]["scale"], 6.5)
        self.assertEqual(saved["nai5"]["steps"], 21)
        self.assertEqual(saved["access"]["default_family"], "nai5")
        for alias in ("nai40", "nai3", "nai3f"):
            self.assertNotIn(alias, saved)
        for filename in ("schema.json", "settings_schema.json"):
            with self.subTest(schema=filename):
                schema = json.loads((ROOT / filename).read_text(encoding="utf-8"))
                sections = {
                    key: value for key, value in schema.items() if value.get("type") == "section"
                }
                self.assertEqual(
                    set(sections) & {"nai4", "nai5", "nai40", "nai3", "nai3f"}, {"nai4", "nai5"}
                )
                self.assertEqual(
                    sections["access"]["fields"]["default_family"]["options"], ["nai4", "nai5"]
                )
                self.assertEqual(sum(len(value["fields"]) for value in sections.values()), 59)

    def test_historical_png_metadata_keeps_original_model_and_values(self):
        stream = io.BytesIO()
        Image.new("RGB", (2, 2), (34, 136, 102)).save(stream, format="PNG")
        original = stream.getvalue()
        for model, fingerprint in (
            ("nai-diffusion-4-full", "37442FCA"),
            ("nai-diffusion-4-curated-preview", "7ABFFA2A"),
            ("nai-diffusion-3", "B0BDF6C1"),
            ("nai-diffusion-furry-3", "4BE8C60C"),
        ):
            with self.subTest(model=model):
                comment = json.dumps(
                    {
                        "model": model,
                        "prompt": "a small cat",
                        "width": 2,
                        "height": 2,
                        "steps": 23,
                        "scale": 5.5,
                        "seed": 99,
                    }
                )
                source = png_metadata.source_for(model)
                self.assertIn(fingerprint, source)
                data = png_metadata.attach(original, comment=comment, source=source)
                before = bytes(data)
                info = metadata.read(data)
                self.assertEqual(info["model"], model)
                self.assertEqual(info["prompt"], "a small cat")
                self.assertEqual(info["seed"], 99)
                self.assertEqual(info["steps"], 23)
                self.assertIn("模型 " + model, metadata.facts(info))
                self.assertEqual(data, before)
                self.assertEqual(png_metadata.read_back(data), info)
        self.assertEqual(png_metadata.source_for("nai3"), "")


class RetiredModelApiTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.ApiTests.asyncSetUp
    asyncTearDown = fixtures.ApiTests.asyncTearDown

    def seed_current_presets(self):
        rows = [
            {**fixtures.preset(name="保留-" + model, identity="retained_" + model), "model": model}
            for model in MODELS
        ]
        defaults = {row["model"]: row["id"] for row in rows}
        self.plugin.repo.save_presets(0, {"presets": rows, "fragments": [], "defaults": defaults})
        self.http.cookies.set("kira_token", self.token)
        return rows, defaults

    async def test_retired_page_models_are_rejected_and_current_defaults_remain(self):
        _, defaults = self.seed_current_presets()
        path = "/api/plugin/kira_plugin_nai_studio/presets/page"
        for model in RETIRED:
            with self.subTest(model=model):
                response = await self.http.get(path, params={"model": model})
                self.assertEqual(response.status_code, 422, response.text)
                self.assertIn("模型", response.json()["detail"])
        for model, expected in (
            ("nai4", "nai4"),
            ("nai5", "nai5"),
            (CURRENT["nai4c"], "nai4"),
            (CURRENT["nai5m"], "nai5"),
        ):
            with self.subTest(model=model):
                response = await self.http.get(path, params={"model": model})
                self.assertEqual(response.status_code, 200, response.text)
                page = response.json()
                self.assertEqual(page["defaults"], defaults)
                self.assertEqual([row["id"] for row in page["items"]], [defaults[expected]])

    async def test_retired_import_is_whole_document_rejection(self):
        rows, _ = self.seed_current_presets()
        path = "/api/plugin/kira_plugin_nai_studio/presets"
        before = (await self.http.get(path)).json()
        for model in RETIRED:
            with self.subTest(model=model):
                bad = {**fixtures.preset(name="不导入", identity="retired_import"), "model": model}
                response = await self.http.post(
                    path + "/import",
                    json={"document": {"presets": [rows[0], bad], "fragments": [], "defaults": {}}},
                )
                self.assertEqual(response.status_code, 422, response.text)
                self.assertIn("模型", response.json()["detail"])
                self.assertEqual((await self.http.get(path)).json(), before)


class RetiredModelEntryTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.PluginTests.asyncSetUp
    asyncTearDown = fixtures.PluginTests.asyncTearDown
    finish = fixtures.PluginTests.finish
    gallery_picture = fixtures.PluginTests.gallery_picture
    inpaint_mask_asset = fixtures.PluginTests.inpaint_mask_asset

    async def test_retired_generation_never_reaches_the_client(self):
        for model in RETIRED:
            with self.subTest(model=model):
                with self.assertRaises(ValueError):
                    await self.plugin.nai_generate(
                        fixtures.event(), model=model, prompt="a tree", preview=True
                    )
        self.plugin.client.generate.assert_not_awaited()
        self.assertFalse(self.plugin.worker.tasks)

    async def check_current_explicit_model(self, action):
        """只撤掉旧型号；当前完整型号仍应优先于同族设置默认。"""
        self.plugin.plugin_cfg["access"]["mode"] = "public"
        image = self.gallery_picture(fixtures.PNG)
        parameters = {"image": image}
        if action == "inpaint":
            asset = await self.inpaint_mask_asset()
            parameters.update(mask=asset.id, focus=False)

        def paint(request, **_):
            buffer = io.BytesIO()
            Image.new("RGB", (request.width, request.height), "#3366cc").save(buffer, "PNG")
            return buffer.getvalue(), "primary", None, 7

        self.plugin.client.generate.side_effect = paint
        for alias, wire in CURRENT.items():
            with self.subTest(action=action, model=wire):
                family_name = family(wire)
                # 故意设置成另一型号，避免“恰好与默认相同”的假通过。
                opposite = CURRENT["nai4c"] if family_name == "nai4" else CURRENT["nai5c"]
                if wire == opposite:
                    opposite = CURRENT[family_name]
                self.plugin.plugin_cfg[family_name]["model"] = opposite
                self.plugin.client.generate.reset_mock()
                method = getattr(self.plugin, "nai_" + action)
                await method(fixtures.event(), prompt="make the sky blue", model=wire, **parameters)
                self.plugin.client.generate.assert_awaited_once()
                request = self.plugin.client.generate.await_args.args[0]
                self.assertEqual(request.model, wire)
                if alias == "nai5m":
                    self.assertEqual(request.steps, 14)

    async def test_current_complete_inpaint_models_are_not_overwritten(self):
        await self.check_current_explicit_model("inpaint")

    async def test_current_complete_outpaint_models_are_not_overwritten(self):
        await self.check_current_explicit_model("outpaint")
