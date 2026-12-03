"""方案用户入口验证归属、明确字段和实际图片边界，不调用真实接口。"""

import io
import json
import unittest
from dataclasses import asdict
from unittest.mock import patch

from kira_plugin_nai_studio.core import sampling_memory
from kira_plugin_nai_studio.core.assets import CreationConflict
from kira_plugin_nai_studio.core.domain import DirectorReference, ImageRequest
from kira_plugin_nai_studio.core.recipes import RecipeInputs
from kira_plugin_nai_studio.main import PLUGIN_ID
from kira_plugin_nai_studio.tests import test_studio as fixtures
from PIL import Image as PillowImage


def picture(format="JPEG"):
    output = io.BytesIO()
    PillowImage.new("RGB", (64, 64), "red").save(output, format=format)
    return output.getvalue()


class RecipeToolTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.PluginTests.asyncSetUp
    asyncTearDown = fixtures.PluginTests.asyncTearDown
    finish = fixtures.PluginTests.finish

    def caller(self, user="alice"):
        return self.plugin.invocations.capture(fixtures.event(user=user)).context.caller

    def save(self, *, name="scene", user="alice", inputs=None, **values):
        request = ImageRequest(model="nai4c", prompt="a tree", width=512, height=512,
                               seed=42, steps=7, negative_prompt="old negative", **values)
        return self.plugin.recipe_service.save(self.caller(user), name, request,
                                               inputs=inputs or RecipeInputs(), seed_policy="fixed")

    async def test_save_last_request_and_management_do_not_generate(self):
        request = ImageRequest(model="nai4c", prompt="a tree", seed=23)
        self.plugin.repo.save_state(self.caller().owner, {"last": asdict(request)})
        event = fixtures.event(user="alice")
        result = await self.plugin.nai_recipes(event, recipe_action="save", name="旧图")
        self.assertEqual(result["request"]["seed"], 23)
        self.assertNotIn("reference", result["request"])
        self.assertNotIn("owner", result)
        self.assertEqual((await self.plugin.nai_recipes(event, query="旧"))["total"], 1)
        self.plugin.client.generate.assert_not_awaited()
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_edit_delete_and_foreign_lookup_keep_version_and_owner(self):
        item = self.save()
        self.save(user="bob")
        event = fixtures.event(user="alice")
        updated = await self.plugin.nai_recipes(event, recipe_action="update", recipe=item.id,
                                                revision=1, name="changed", favorite=True)
        self.assertEqual(updated["revision"], 2)
        with self.assertRaises(CreationConflict):
            await self.plugin.nai_recipes(event, recipe_action="update", recipe=item.id, revision=1, name="stale")
        with self.assertRaises(ValueError):
            await self.plugin.nai_recipes(fixtures.event(user="carol"), recipe_action="get", recipe=item.id)
        with self.assertRaises(ValueError):
            await self.plugin.nai_recipes(event, recipe_action="delete", recipe=item.id)
        result = await self.plugin.nai_recipes(event, recipe_action="delete", recipe=item.id, revision=2)
        self.assertTrue(result["deleted"])
        self.assertEqual(self.plugin.recipe_service.page(self.caller("bob"))["total"], 1)
        self.plugin.client.generate.assert_not_awaited()

    async def test_partial_and_custom_preparation_preserve_explicit_values(self):
        item = self.save()
        event = fixtures.event(user="alice")
        result = await self.plugin.nai_recipes(event, recipe_action="apply", recipe=item.id, recipe_mode="prompts")
        self.assertEqual(result["request"]["steps"], self.plugin.plugin_cfg["nai4"]["steps"])
        self.assertEqual(result["request"]["negative_prompt"], "old negative")
        result = await self.plugin.nai_recipes(event, recipe_action="apply", recipe=item.id,
                                              recipe_mode="custom", selected_fields=["seed", "steps"],
                                              overrides={"seed": 0, "negative_prompt": "", "smea": False})
        self.assertEqual(result["request"]["seed"], 0)
        self.assertEqual(result["request"]["negative_prompt"], "")
        self.assertEqual(result["request"]["steps"], 7)
        self.assertFalse(result["request"]["smea"])
        self.assertEqual(result["field_sources"]["seed"], "explicit")
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_generate_uses_complete_recipe_without_adding_old_style(self):
        item = self.save()
        await self.plugin.nai_generate(fixtures.event(user="alice"), recipe=item.id, count=2)
        await self.finish()
        jobs = sorted(self.plugin.repo.jobs(), key=lambda job: job["created"])
        self.assertEqual([call.args[0].seed for call in self.plugin.client.generate.await_args_list], [42, 43])
        self.assertEqual([job["request"]["seed"] for job in jobs], [7, 7])
        self.assertTrue(all(job["request"]["prompt"] == "a tree" for job in jobs))
        self.assertTrue(all(job["request"]["model"] == "nai-diffusion-4-5-curated" for job in jobs))
        self.assertEqual(jobs[0]["source_recipe"]["id"], item.id)
        self.assertEqual(jobs[0]["source_recipe"]["revision"], 1)
        self.assertEqual(jobs[0]["owner"], self.caller().owner)

    async def test_recipe_generation_remembers_the_sampling_values(self):
        item = self.save()
        await self.plugin.nai_generate(
            fixtures.event(user="alice"), recipe=item.id, steps=11, scale=6.5
        )
        await self.finish()
        request = self.plugin.client.generate.await_args.args[0]
        state = self.plugin.repo.state(self.caller().owner)
        saved = state["sampling"][sampling_memory.key(fixtures.event(user="alice").sid, "nai4")]
        for name in sampling_memory.SAMPLING_FIELDS:
            self.assertEqual(saved[name], getattr(request, name), name)
        self.assertEqual((saved["steps"], saved["scale"]), (11, 6.5))

    async def test_top_level_zero_seed_and_empty_negative_override_fixed_recipe(self):
        item = self.save()
        result = await self.plugin.nai_generate(fixtures.event(user="alice"), recipe=item.id,
                                                seed=0, prompt="a cat", overrides={"negative_prompt": ""}, preview=True)
        data = json.loads(result)
        self.assertEqual(data["套用"]["request"]["seed"], 0)
        self.assertEqual(data["正向"], "a cat")
        self.assertEqual(data["负向"], "")
        self.plugin.client.generate.assert_not_awaited()
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_image_original_is_preserved_and_generation_bytes_are_normalized(self):
        data = picture()
        asset = self.plugin.asset_service.save_image(self.caller(), data, "base", mode="image")
        item = self.save(inputs=RecipeInputs(image=asset.id))
        await self.plugin.nai_generate(fixtures.event(user="alice"), recipe=item.id)
        await self.finish()
        request, raw = self.plugin.client.generate.await_args.args[:2]
        self.assertTrue(request.reference)
        self.assertTrue(raw.startswith(b"\x89PNG"))
        self.assertEqual(PillowImage.open(io.BytesIO(raw)).size, (512, 512))
        self.assertEqual(self.plugin.asset_service.read_image(self.caller(), asset.id)[1], data)

    async def test_vibe_and_multiple_directors_keep_original_order(self):
        data = picture()
        first = self.plugin.asset_service.save_image(self.caller(), data, "first", mode="vibe")
        second = self.plugin.asset_service.save_image(self.caller(), picture("PNG"), "second", mode="director")
        vibe = self.save(inputs=RecipeInputs(vibe=first.id), vibe=True)
        await self.plugin.nai_generate(fixtures.event(user="alice"), recipe=vibe.id)
        await self.finish()
        self.assertEqual(self.plugin.client.generate.await_args.kwargs["vibe_image"], data)
        directors = self.save(name="people", inputs=RecipeInputs(director=(first.id, second.id)),
                              director=(DirectorReference(strength=0.2), DirectorReference(strength=0.8)))
        await self.plugin.nai_generate(fixtures.event(user="alice"), recipe=directors.id)
        await self.finish()
        call = self.plugin.client.generate.await_args
        self.assertEqual([item.strength for item in call.args[0].director], [0.2, 0.8])
        self.assertEqual(len(call.kwargs["director_images"]), 2)
        self.assertTrue(all(raw.startswith(b"\x89PNG") for raw in call.kwargs["director_images"]))

    async def test_missing_foreign_and_conflicting_inputs_never_generate(self):
        item = self.save()
        for options in ({"recipe": "missing"}, {"recipe": {}}, {"recipe": item.id, "preset": "something"},
                        {"recipe": item.id, "overrides": {"owner": "other"}},
                        {"recipe": item.id, "recipe_mode": "custom", "selected_fields": []},
                        {"recipe": item.id, "_edit": True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                await self.plugin.nai_generate(fixtures.event(user="alice"), **options)
        with self.assertRaises(ValueError):
            await self.plugin.nai_generate(fixtures.event(user="bob"), recipe=item.id)
        self.plugin.client.generate.assert_not_awaited()
        self.assertEqual(self.plugin.repo.jobs(), [])

    async def test_repeat_calls_and_later_edits_do_not_change_queued_snapshot(self):
        item = self.save()
        event = fixtures.event(user="alice")
        await self.plugin.nai_generate(event, recipe=item.id)
        result = await self.plugin.nai_generate(event, recipe=item.id)
        self.assertIn("本轮相同请求", result)
        await self.plugin.nai_recipes(event, recipe_action="update", recipe=item.id, revision=1,
                                      request={"model": "nai4c", "prompt": "edited", "seed": 12})
        await self.finish()
        self.assertEqual(len(self.plugin.repo.jobs()), 1)
        job = self.plugin.repo.jobs()[0]
        self.assertEqual(job["request"]["prompt"], "a tree")
        self.assertEqual(job["source_recipe"]["revision"], 1)

    async def test_prepare_wait_rechecks_original_caller(self):
        item = self.save()
        event = fixtures.event(user="alice")
        original = self.plugin.recipe_service.apply
        def changed(*args, **kwargs):
            result = original(*args, **kwargs)
            event.messages[-1].sender = fixtures.event(user="bob").messages[-1].sender
            return result
        with patch.object(self.plugin.recipe_service, "apply", side_effect=changed), self.assertRaises(ValueError):
            await self.plugin.nai_generate(event, recipe=item.id)
        self.assertEqual(self.plugin.repo.jobs(), [])


class RecipeApiTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.ApiTests.asyncSetUp
    asyncTearDown = fixtures.ApiTests.asyncTearDown

    def path(self, suffix=""):
        return f"/api/plugin/{PLUGIN_ID}/recipes{suffix}"

    async def create(self, **changes):
        self.http.cookies.set("kira_token", self.token)
        value = {"name": "scene", "request": {"model": "nai4c", "prompt": "a tree", "seed": 42},
                 "seed_policy": "fixed", **changes}
        result = await self.http.post(self.path(), json=value)
        self.assertEqual(result.status_code, 200, result.text)
        return result.json()

    async def test_auth_current_owner_and_strict_record(self):
        self.assertEqual((await self.http.get(self.path())).status_code, 401)
        item = await self.create()
        self.assertNotIn("owner", item)
        self.assertNotIn("reference", item["request"])
        caller = self.plugin.invocations.web_caller()
        foreign = type(caller)("qq", "alice", "qq:gm:room")
        value = self.plugin.recipe_service.save(foreign, "private", {"model": "nai4", "prompt": "private"})
        self.assertEqual((await self.http.get(self.path("/" + value.id))).status_code, 404)
        self.assertEqual((await self.http.get(self.path(), params={"owner": foreign.owner})).json()["total"], 1)
        wrong = await self.http.post(self.path(), json={"name": "wrong", "request": {"model": "nai4", "prompt": "a"}, "owner": foreign.owner})
        self.assertEqual(wrong.status_code, 422)

    async def test_apply_is_readonly_and_explicit_fields_are_not_defaults(self):
        item = await self.create()
        result = await self.http.post(self.path("/" + item["id"] + "/apply"), json={
            "mode": "custom", "selected_fields": ["seed"], "explicit": {"seed": 0, "negative_prompt": ""},
        })
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["request"]["seed"], 0)
        self.assertEqual(result.json()["request"]["negative_prompt"], "")
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.assertNotIn("reference", result.json()["request"])
        self.assertEqual((await self.http.post(self.path("/" + item["id"] + "/apply"), json={"explicit": {"owner": "other"}})).status_code, 422)

    async def test_entry_comments_only_describe_local_functional_boundaries(self):
        import ast
        import re
        import tokenize
        from pathlib import Path

        for path in (fixtures.source("recipe_api.py"), Path(__file__)):
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text)
            comments = [token.string for token in tokenize.generate_tokens(io.StringIO(text).readline)
                        if token.type == tokenize.COMMENT]
            comments += [value for node in ast.walk(tree)
                         if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                         and (value := ast.get_docstring(node))]
            for comment in comments:
                self.assertRegex(comment, r"[\u4e00-\u9fff]")
                self.assertIsNone(re.search(r"参考|借鉴|模仿|Kira|AstrBot|WOF|W\.O\.F|Flutter|Riverpod", comment, re.I))

    async def test_template_returns_only_public_defaults_without_saving_or_generating(self):
        self.assertEqual((await self.http.get(self.path("/template"))).status_code, 401)
        self.http.cookies.set("kira_token", self.token)
        jobs = self.plugin.repo.jobs()
        with patch.object(self.plugin.recipe_service, "resolve", side_effect=AssertionError("unexpected lookup")):
            response = await self.http.get(self.path("/template"))
        self.assertEqual(response.status_code, 200, response.text)
        value = response.json()
        self.assertEqual(set(value), {"request", "inputs", "seed_policy"})
        self.assertEqual(value["request"]["prompt"], "")
        self.assertNotIn("reference", value["request"])
        self.assertNotIn("owner", value["request"])
        self.assertEqual(value["seed_policy"], "random")
        self.assertEqual(value["inputs"], {"image": "", "vibe": "", "director": []})
        self.assertEqual(self.plugin.recipe_service.page(self.plugin.invocations.web_caller())["total"], 0)
        self.assertEqual(self.plugin.repo.jobs(), jobs)
        self.plugin.invocations.close()
        self.assertEqual((await self.http.get(self.path("/template"))).status_code, 503)

    async def test_versions_paging_and_closed_adapter(self):
        item = await self.create()
        payload = {"name": "changed", "request": item["request"], "revision": 1}
        self.assertEqual((await self.http.put(self.path("/" + item["id"]), json=payload)).status_code, 200)
        self.assertEqual((await self.http.put(self.path("/" + item["id"]), json=payload)).status_code, 409)
        self.assertEqual((await self.http.get(self.path(), params={"limit": 0})).status_code, 422)
        self.assertEqual((await self.http.delete(self.path("/" + item["id"]), params={"revision": 1})).status_code, 409)
        self.assertTrue((await self.http.delete(self.path("/" + item["id"]), params={"revision": 2})).json()["deleted"])
        self.plugin.invocations.close()
        self.assertEqual((await self.http.get(self.path())).status_code, 503)
