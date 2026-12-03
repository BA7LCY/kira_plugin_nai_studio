"""纯生成组装保留逐图语义和旧任务形状，不绑定聊天或网络。"""

from dataclasses import asdict

import pytest
from kira_plugin_nai_studio.core.domain import ImageRequest, Preset
from kira_plugin_nai_studio.core.generation_application import GenerationApplication


def compose(**kwargs):
    return GenerationApplication().compose(requested="nai4c", model="nai4", settings={}, subject="a tree", **kwargs)


def test_per_picture_terms_control_actual_negative_and_size_without_defaults_leaking():
    app = GenerationApplication()
    settings = {"negative_prompt": "red_hair, blue_hair, blurry", "steps": 24}
    red = app.compose(requested="nai4c", model="nai4", settings=settings, subject="a tree", fragment_prompt="red_hair, 640x384")
    blue = app.compose(requested="nai4c", model="nai4", settings=settings, subject="a tree", fragment_prompt="blue_hair, 384x640")
    assert red.request.prompt == "red_hair,  , a tree"
    assert red.request.negative_prompt == "blue_hair, blurry"
    assert blue.request.negative_prompt == "red_hair, blurry"
    assert (red.request.width, red.request.height) == (640, 384)
    assert (blue.request.width, blue.request.height) == (384, 640)
    assert red.size_in_text and blue.size_in_text and settings["steps"] == 24


def test_explicit_size_and_seed_zero_keep_old_priorities():
    result = compose(fragment_prompt="red_hair, 640x384", size="512x512", seed=0, strength=0, noise=0)
    assert (result.request.width, result.request.height, result.request.seed) == (512, 512, 0)
    assert result.request.strength == 0 and result.request.noise == 0


def test_empty_preset_negative_is_explicit_and_quality_is_not_invented():
    selected = Preset.parse({"id": "one", "name": "one", "model": "nai4", "artist_prompt": "style_tags", "negative_prompt": ""})
    result = GenerationApplication().compose(requested="nai4c", model="nai4", settings={"negative_prompt": "bad"},
                                             subject="a tree", selected=selected)
    assert result.request.prompt == "a tree, style_tags" and result.artist_prefix == "style_tags"
    assert result.request.negative_prompt == "" and result.request.negative_from_preset
    assert result.request.quality == "none" and result.negative_source == "预设 one"


def test_layout_and_cost_function_are_supplied_not_read_from_external_services():
    calls = []
    result = compose(role_prompts=("1girl", "1boy"), centers=((0.25, 0.5), (0.75, 0.5)),
                     fit_size=lambda width, height: calls.append((width, height)) or (512, 512))
    assert calls == [(832, 1216)] and result.request.prompt == "a tree | 1girl | 1boy"
    assert result.request.character_centers == ((0.25, 0.5), (0.75, 0.5))


@pytest.mark.parametrize("kwargs", [{"fragment_prompt": "中文"}, {"role_prompts": ("中文",)}])
def test_actual_composed_text_is_validated_before_queue_or_network(kwargs):
    with pytest.raises(ValueError, match="中文"):
        compose(**kwargs)


def test_batch_snapshots_preserve_json_metadata_and_seed_wrap_independently():
    request = ImageRequest("nai4c", "a tree", seed=4294967295)
    target = {"sender": {"user_id": "alice"}}
    recipe = {"inputs": {"director": ("one", "two")}}
    roll = {"kind": "gallery", "id": "one"}
    jobs = GenerationApplication().jobs(request, 3, owner="owner", sid="chat", batch="batch", target=target,
                                         source="a tree", source_recipe=recipe, source_roll=roll)
    assert [job["request"]["seed"] for job in jobs] == [4294967295, 0, 1]
    assert jobs[0]["request"] == asdict(request) and jobs[0]["source_recipe"]["inputs"]["director"] == ["one", "two"]
    jobs[0]["target"]["sender"]["user_id"] = "changed"
    jobs[0]["source_roll"]["id"] = "changed"
    assert jobs[1]["target"]["sender"]["user_id"] == "alice" and jobs[1]["source_roll"]["id"] == "one"
    assert target["sender"]["user_id"] == "alice" and roll["id"] == "one"


def test_random_seed_is_not_sampled_by_task_composition():
    jobs = GenerationApplication().jobs(ImageRequest("nai4c", "a tree"), 2, owner="owner", sid="chat", batch="batch",
                                         target={}, source="a tree")
    assert [job["request"]["seed"] for job in jobs] == [0, 0]


@pytest.mark.parametrize("requested,model,default,expected", [
    ("nai4", "nai4", "nai-diffusion-4-5-full", "nai-diffusion-4-5-full"),
    ("nai4c", "nai4", "nai-diffusion-4-5-full", "nai-diffusion-4-5-curated"),
    ("nai-diffusion-4-5-curated", "nai4", "nai-diffusion-4-5-full", "nai-diffusion-4-5-curated"),
    ("nai-diffusion-4-5-full", "nai4", "nai-diffusion-4-5-curated", "nai-diffusion-4-5-full"),
    ("nai5", "nai5", "nai-diffusion-5-curated", "nai-diffusion-5-curated"),
    ("nai-diffusion-5-curated", "nai5", "nai-diffusion-5-curated", "nai-diffusion-5-curated"),
])
def test_explicit_model_identifiers_override_only_the_family_default(requested, model, default, expected):
    settings = {"model": default}
    result = GenerationApplication().compose(requested=requested, model=model, settings=settings, subject="a tree")
    assert result.request.model == expected
    assert settings == {"model": default}


def test_explicit_model_in_another_family_is_not_silently_replaced():
    with pytest.raises(ValueError, match="族不一致"):
        GenerationApplication().compose(requested="nai-diffusion-5-curated", model="nai4",
                                        settings={"model": "nai-diffusion-4-5-curated"}, subject="a tree")
