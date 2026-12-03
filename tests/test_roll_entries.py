"""指定来源重画的真实入口回归，只用本地队列和合成图片。"""

import json
import unittest
from dataclasses import asdict
from unittest.mock import Mock, patch

from kira_plugin_nai_studio.core.domain import DirectorReference, ImageRequest
from kira_plugin_nai_studio.core.recipes import RecipeInputs
from kira_plugin_nai_studio.core.search import handle
from kira_plugin_nai_studio.main import PLUGIN_ID
from kira_plugin_nai_studio.tests import test_studio as fixtures
from kira_plugin_nai_studio.tests.test_recipe_entries import picture


class RollToolTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.PluginTests.asyncSetUp
    asyncTearDown = fixtures.PluginTests.asyncTearDown

    def caller(self, user="alice"):
        return self.plugin.invocations.capture(fixtures.event(user=user)).context.caller

    def gallery(self, user="alice", **changes):
        request = ImageRequest("nai4c", "actual final words", seed=42, width=512, height=512,
                               steps=7, **changes)
        item = self.plugin.repo.enqueue([{"owner": self.caller(user).owner, "sid": "qq:gm:group",
                                         "request": asdict(request), "batch": "source"}])[0]
        self.plugin.repo.transition(item, "done", seed=77)
        self.plugin.repo.write_image(item["id"], picture("PNG"))
        return item

    def capture(self):
        values = []
        self.plugin.worker.submit = Mock(side_effect=lambda jobs: values.extend(jobs) or ["job" + str(i) for i in range(len(jobs))])
        return values

    async def test_gallery_roll_uses_actual_snapshot_and_only_changes_seed(self):
        item = self.gallery()
        values = self.capture()
        self.plugin.plugin_cfg["nai4"]["steps"] = 20
        result = await self.plugin.nai_reroll(fixtures.event(user="alice"), image=handle(item["id"]), count=3)
        self.assertEqual(json.loads(result)["张数"], 3)
        self.assertEqual([job["request"]["seed"] for job in values], [0, 0, 0])
        self.assertTrue(all(job["request"]["prompt"] == "actual final words" and job["request"]["steps"] == 7 for job in values))
        self.assertEqual(values[0]["source_roll"]["id"], item["id"])
        self.assertEqual(values[0]["source_roll"]["seed"], 77)
        values[0]["source_roll"]["assets"].append("mutated")
        self.assertEqual(values[1]["source_roll"]["assets"], [])
        self.plugin.client.generate.assert_not_awaited()

    async def test_recipe_roll_fixes_version_and_does_not_reuse_fixed_seed(self):
        item = self.plugin.recipe_service.save(self.caller(), "scene", {"model": "nai4c", "prompt": "frozen words", "seed": 42}, seed_policy="fixed")
        self.plugin.worker.spawn = Mock()
        event = fixtures.event(user="alice")
        await self.plugin.nai_reroll(event, recipe="scene", count=2)
        repeated = await self.plugin.nai_reroll(event, recipe="scene", count=2)
        self.assertIn("本轮相同请求", repeated)
        self.plugin.recipe_service.save(self.caller(), "edited", {"model": "nai4c", "prompt": "changed", "seed": 11},
                                        identity=item.id, expected_revision=1)
        jobs = self.plugin.repo.jobs(self.caller().owner)
        self.assertEqual(len(jobs), 2)
        self.assertTrue(all(job["request"]["prompt"] == "frozen words" and job["request"]["seed"] == 0 for job in jobs))
        self.assertTrue(all(job["source_roll"]["revision"] == 1 for job in jobs))

    async def test_explicit_seed_spreads_and_count_is_not_clamped(self):
        item = self.gallery()
        values = self.capture()
        await self.plugin.nai_reroll(fixtures.event(user="alice"), image=handle(item["id"]), count=2, seed=4294967295)
        self.assertEqual([job["request"]["seed"] for job in values], [4294967295, 0])
        for options in ({"count": 5}, {"count": True}, {"seed": False}, {"count": 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                await self.plugin.nai_reroll(fixtures.event(user="alice"), image=handle(item["id"]), **options)
        self.assertEqual(self.plugin.worker.submit.call_count, 1)

    async def test_foreign_missing_and_conflicting_sources_do_not_enqueue(self):
        item = self.gallery("bob")
        values = self.capture()
        for options in ({"image": handle(item["id"])}, {"recipe": "missing"}, {"image": "bad", "recipe": "scene"},
                        {"count": 2}, {"seed": 1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                await self.plugin.nai_reroll(fixtures.event(user="alice"), **options)
        self.assertEqual(values, [])

    async def test_gallery_requires_all_original_inputs_without_downgrade(self):
        item = self.gallery(vibe=True, director=(DirectorReference(),))
        values = self.capture()
        with self.assertRaises(ValueError):
            await self.plugin.nai_reroll(fixtures.event(user="alice"), image=handle(item["id"]))
        self.assertEqual(values, [])
        identity = self.plugin.repo.reference(self.caller().owner, picture("PNG"))
        self.plugin.repo.transition(item, "done", vibe=identity, director=[identity])
        await self.plugin.nai_reroll(fixtures.event(user="alice"), image=handle(item["id"]))
        self.assertTrue(values[0]["request"]["vibe"])
        self.assertEqual(len(values[0]["director"]), 1)
        self.assertEqual(self.plugin.repo.reference_path(values[0]["vibe"][0]).read_bytes(), picture("PNG"))

    async def test_recipe_original_jpeg_is_kept_and_task_image_is_normalized(self):
        data = picture()
        asset = self.plugin.asset_service.save_image(self.caller(), data, "base")
        item = self.plugin.recipe_service.save(self.caller(), "image scene", {"model": "nai4c", "prompt": "a tree", "width": 512, "height": 512},
                                               inputs=RecipeInputs(image=asset.id))
        values = self.capture()
        await self.plugin.nai_reroll(fixtures.event(user="alice"), recipe=item.id)
        self.assertTrue(self.plugin.repo.reference_path(values[0]["request"]["reference"]).read_bytes().startswith(b"\x89PNG"))
        self.assertEqual(self.plugin.asset_service.read_image(self.caller(), asset.id)[1], data)
        self.assertEqual(values[0]["source_roll"]["assets"], [asset.id])

    async def test_changed_caller_after_prepare_is_rejected(self):
        item = self.gallery()
        values = self.capture()
        event = fixtures.event(user="alice")
        original = self.plugin.roll_service.prepare
        def changed(*args, **kwargs):
            value = original(*args, **kwargs)
            event.messages[-1].sender.user_id = "bob"
            return value
        with patch.object(self.plugin.roll_service, "prepare", side_effect=changed), self.assertRaises(ValueError):
            await self.plugin.nai_reroll(event, image=handle(item["id"]))
        self.assertEqual(values, [])


    async def test_random_policy_recipe_still_records_its_original_seed(self):
        item = self.plugin.recipe_service.save(self.caller(), "random scene", {"model": "nai4c", "prompt": "words", "seed": 42})
        values = self.capture()
        await self.plugin.nai_reroll(fixtures.event(user="alice"), recipe=item.id)
        self.assertEqual(values[0]["request"]["seed"], 0)
        self.assertEqual(values[0]["source_roll"]["seed"], 42)

    async def test_permission_is_checked_again_after_submission_wait(self):
        self.plugin.plugin_cfg["access"]["allowlist"] = ["alice"]
        item = self.plugin.recipe_service.save(self.caller(), "limited", {"model": "nai5", "prompt": "words"})
        values = self.capture()
        original = self.plugin.ctx.session_mgr.get_session
        async def revoked(*args, **kwargs):
            result = await original(*args, **kwargs)
            self.plugin.plugin_cfg["access"]["allowlist"] = []
            return result
        with patch.object(self.plugin.ctx.session_mgr, "get_session", side_effect=revoked), self.assertRaises(ValueError):
            await self.plugin.nai_reroll(fixtures.event(user="alice"), recipe=item.id)
        self.assertEqual(values, [])

    async def test_queue_refusal_releases_the_claim_for_an_explicit_retry(self):
        item = self.gallery()
        event = fixtures.event(user="alice")
        self.plugin.worker.submit = Mock(side_effect=ValueError("队列已满"))
        with self.assertRaises(ValueError):
            await self.plugin.nai_reroll(event, image=handle(item["id"]))
        values = self.capture()
        await self.plugin.nai_reroll(event, image=handle(item["id"]))
        self.assertEqual(len(values), 1)


class RollApiTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.ApiTests.asyncSetUp
    asyncTearDown = fixtures.ApiTests.asyncTearDown

    async def test_auth_prepare_and_strict_body_are_read_only(self):
        endpoint = f"/api/plugin/{PLUGIN_ID}/roll/prepare"
        payload = {"source_kind": "recipe", "source": "scene", "count": 2}
        self.assertEqual((await self.http.post(endpoint, json=payload)).status_code, 401)
        self.http.cookies.set("kira_token", self.token)
        caller = self.plugin.invocations.web_caller()
        item = self.plugin.recipe_service.save(caller, "scene", {"model": "nai4c", "prompt": "source", "seed": 42}, seed_policy="fixed")
        response = await self.http.post(endpoint, json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        value = response.json()
        self.assertEqual(value["request"]["seed"], 0)
        self.assertEqual(value["source_roll"]["id"], item.id)
        self.assertEqual(value["source_roll"]["revision"], 1)
        self.assertNotIn("reference", value["request"])
        self.assertNotIn("owner", value)
        self.assertEqual(self.plugin.repo.jobs(), [])
        for changes in ({"owner": "other"}, {"source_kind": "last"}, {"count": True}, {"count": 5}):
            result = await self.http.post(endpoint, json={**payload, **changes})
            self.assertEqual(result.status_code, 422, result.text)
        self.plugin.invocations.close()
        self.assertEqual((await self.http.post(endpoint, json=payload)).status_code, 503)

    async def test_foreign_recipe_and_shutdown_after_wait_are_rejected(self):
        self.http.cookies.set("kira_token", self.token)
        endpoint = f"/api/plugin/{PLUGIN_ID}/roll/prepare"
        caller = self.plugin.invocations.web_caller()
        foreign = type(caller)("qq", "alice", "qq:gm:room")
        item = self.plugin.recipe_service.save(foreign, "private", {"model": "nai4c", "prompt": "source"})
        response = await self.http.post(endpoint, json={"source_kind": "recipe", "source": item.id})
        self.assertEqual(response.status_code, 404, response.text)
        own = self.plugin.recipe_service.save(caller, "own", {"model": "nai4c", "prompt": "source"})
        original = self.plugin.roll_service.prepare
        def closed(*args, **kwargs):
            result = original(*args, **kwargs)
            self.plugin.invocations.close()
            return result
        with patch.object(self.plugin.roll_service, "prepare", side_effect=closed):
            response = await self.http.post(endpoint, json={"source_kind": "recipe", "source": own.id})
        self.assertEqual(response.status_code, 503, response.text)
