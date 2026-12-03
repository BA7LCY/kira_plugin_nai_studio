"""图库比较保留合法长负面词，已知和缺失值仍严格区分。"""

import io
import json
import unittest
import zipfile
from dataclasses import asdict
from unittest.mock import AsyncMock

import test_studio as fixtures
from kira_plugin_nai_studio.core import search
from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.core.gallery_comparison import (
    GalleryComparisonService,
    known_comparison_fields,
)
from kira_plugin_nai_studio.core.invocation import CallerIdentity
from kira_plugin_nai_studio.core.metadata import read as read_metadata


class GalleryComparisonBoundaryTests(unittest.TestCase):
    def test_negative_prompt_uses_the_generation_domain_limit(self):
        for size in (12000, 12001, 16000):
            with self.subTest(size=size):
                text = "n" * size
                self.assertEqual(known_comparison_fields({"negative_prompt": text})["negative_prompt"], text)
        self.assertNotIn("negative_prompt", known_comparison_fields({"negative_prompt": "n" * 16001}))

    def test_different_legal_long_negative_prompts_are_visible_differences(self):
        records = {"one": "a" * 12001, "two": "b" * 16000}
        caller = CallerIdentity("user", "scope", "owner")
        service = GalleryComparisonService(lambda actor, identity: {
            "id": identity, "fields": {"negative_prompt": records[identity]},
        })
        result = service.compare(caller, ["one", "two"])
        row = next(row for row in result["rows"] if row["field"] == "negative_prompt")
        self.assertEqual(row["values"], [records["one"], records["two"]])
        self.assertTrue(row["different"])

    def test_empty_negative_and_zero_seed_remain_known_values(self):
        fields = known_comparison_fields({"negative_prompt": "", "seed": 0, "scale": 0})
        self.assertEqual(fields, {"negative_prompt": "", "seed": 0, "scale": 0})

    def test_nonfinite_numbers_never_reach_the_response(self):
        for value in (float("inf"), float("-inf"), float("nan")):
            with self.subTest(value=value):
                self.assertNotIn("scale", known_comparison_fields({"scale": value}))

    def test_positive_prompt_uses_the_actual_generation_domain_limit(self):
        for size in (12000, 12001, 16000):
            with self.subTest(size=size):
                text = "p" * size
                self.assertEqual(ImageRequest(model="nai5", prompt=text).prompt, text)
                self.assertEqual(known_comparison_fields({"prompt": text})["prompt"], text)
        self.assertNotIn("prompt", known_comparison_fields({"prompt": "p" * 16001}))

    def test_invalid_text_never_reaches_json_response(self):
        for key in ("prompt", "negative_prompt", "model", "sampler"):
            with self.subTest(key=key):
                self.assertNotIn(key, known_comparison_fields({key: "\ud800"}))


class GalleryHandleBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.jobs = [{"id": "abcdef" + "1" * 26}, {"id": "abcdef" + "2" * 26}]

    def test_new_handles_are_complete_and_never_collide(self):
        self.assertNotEqual(search.handle(self.jobs[0]["id"]), search.handle(self.jobs[1]["id"]))
        for row in self.jobs:
            self.assertEqual(search.handle(row["id"]), "nai-" + row["id"])
            self.assertIs(search.resolve(self.jobs, search.handle(row["id"])), row)

    def test_ambiguous_legacy_prefix_never_selects_newest(self):
        self.assertIsNone(search.resolve(self.jobs, "nai-abcdef"))
        self.assertIsNone(search.resolve(reversed(self.jobs), "abcdef"))

    def test_only_full_id_case_and_generator_are_preserved(self):
        row = self.jobs[0]
        for value in (row["id"], " NAI-" + row["id"].upper() + " "):
            self.assertIs(search.resolve(iter([row]), value), row)
        self.assertIsNone(search.resolve(iter([row]), "nai-abcdef"))
        self.assertIsNone(search.resolve(self.jobs, "nai-missing"))
        self.assertIsNone(search.resolve(self.jobs, ""))

    def test_exact_id_beats_another_rows_prefix(self):
        row = {"id": "abcdef"}
        self.assertIs(search.resolve([self.jobs[0], row], "nai-abcdef"), row)


class GalleryActualApiBoundaryTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.ApiTests.asyncSetUp
    asyncTearDown = fixtures.ApiTests.asyncTearDown

    async def async_setup_access(self):
        self.http.cookies.set("kira_token", self.token)
        self.plugin.client.generate = AsyncMock(side_effect=AssertionError("只读图库不出图"))
        return f"/api/plugin/{fixtures.PLUGIN_ID}/gallery"

    def save_picture(self, data, **request):
        item = self.plugin.repo.enqueue([{"owner": "synthetic-owner", "request": asdict(ImageRequest(
            model="nai5", prompt="stored", negative_prompt="stored negative", seed=73, **request,
        ))}])[0]
        self.plugin.repo.transition(item, "done", image_metadata=read_metadata(data))
        self.plugin.repo.write_image(item["id"], data)
        return item

    async def test_export_preserves_each_original_format_and_bytes(self):
        from PIL import Image

        path = await self.async_setup_access()
        pictures = {}
        for image_format, suffix in (("PNG", "png"), ("JPEG", "jpg"), ("WEBP", "webp")):
            stream = io.BytesIO()
            Image.new("RGB", (64, 64), "red").save(stream, image_format)
            data = stream.getvalue()
            row = self.save_picture(data)
            pictures[row["id"]] = (suffix, data)
        response = await self.http.get(path + "/export")
        self.assertEqual(response.status_code, 200, response.text)
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            self.assertEqual(set(archive.namelist()), {"gallery.json", *(f"images/{identity}.{suffix}" for identity, (suffix, _) in pictures.items())})
            for identity, (suffix, data) in pictures.items():
                self.assertEqual(archive.read(f"images/{identity}.{suffix}"), data)
                self.assertEqual(self.plugin.repo.image_path(identity).read_bytes(), data)
            self.assertEqual(len(json.loads(archive.read("gallery.json"))["items"]), 3)
        self.plugin.client.generate.assert_not_awaited()

    async def test_zero_empty_and_long_original_query_reach_actual_gallery(self):
        from test_generation_entry_hardening import picture

        path = await self.async_setup_access()
        prompt = "a " + "p" * 4500 + ", tailneedle"
        item = self.save_picture(picture({"prompt": prompt, "uc": "", "seed": 0, "scale": 0, "steps": 20}))
        before = self.plugin.repo.job(item["id"])
        self.assertEqual(before["request"]["seed"], 73)
        self.assertEqual(before["image_metadata"]["seed"], 0)
        for attempt in range(2):
            with self.subTest(attempt=attempt):
                response = await self.http.get(path)
                self.assertEqual(response.status_code, 200, response.text)
                record = next(row for row in response.json()["items"] if row["id"] == item["id"])
                self.assertEqual(record["seed"], 0)
                self.assertEqual(record["scale"], 0)
                self.assertEqual(record["negative_prompt"], "")
                found = await self.http.get(path, params={"query": "tailneedle"})
                self.assertEqual(found.status_code, 200, found.text)
                self.assertEqual(found.json()["total"], 1)
                absent = await self.http.get(path, params={"query": "stored negative"})
                self.assertEqual(absent.status_code, 200, absent.text)
                self.assertEqual(absent.json()["total"], 0)
                self.assertEqual(self.plugin.repo.job(item["id"]), before)
        self.plugin.client.generate.assert_not_awaited()

    async def test_nonfinite_original_metadata_keeps_actual_response_serializable(self):
        from test_generation_entry_hardening import picture

        path = await self.async_setup_access()
        self.save_picture(picture({"prompt": "safe", "seed": 0, "scale": float("inf")}))
        response = await self.http.get(path)
        self.assertEqual(response.status_code, 200, response.text)
        json.dumps(response.json(), allow_nan=False)
        self.plugin.client.generate.assert_not_awaited()
