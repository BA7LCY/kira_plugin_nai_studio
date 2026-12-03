"""稳定意图与逐图文字组装可独立测试，未知图片或错模型不进入任务。"""

import json
from dataclasses import replace
from unittest.mock import Mock

import pytest
from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.core.fragment_generation import compose_fragment_batch, fragment_intent
from kira_plugin_nai_studio.core.fragment_selection import FragmentRule, expand_fragments
from kira_plugin_nai_studio.core.fragment_service import PreparedFragments
from kira_plugin_nai_studio.core.generation_application import GenerationApplication
from kira_plugin_nai_studio.core.invocation import CallerIdentity


def prepared():
    indices = iter((0, 1))
    rule = FragmentRule("hair", "original", "random", ("red_hair, 640x384", "blue_hair, 384x640"))
    expansion = expand_fragments((rule,), {}, count=2, choose_index=lambda size: next(indices))
    return PreparedFragments(CallerIdentity("chat", "alice", "room", "stored"), "nai4", expansion)


def options():
    return {"requested": "nai4c", "model": "nai4", "settings": {"negative_prompt": "red_hair, blue_hair, blurry"},
            "subject": "a tree", "seed": 42}


def test_intent_is_canonical_and_uses_original_parameters_not_sampling_state():
    one = fragment_intent({"prompt": "a tree", "fragments": ["hair"], "seed": 0})
    assert one == fragment_intent({"seed": 0, "fragments": ["hair"], "prompt": "a tree"})
    assert one.startswith("fragment-intent:") and len(one.split(":")[1]) == 64
    assert one != fragment_intent({"prompt": "another tree", "fragments": ["hair"], "seed": 0})


@pytest.mark.parametrize("value", [None, [], {"scale": float("nan")}, {"text": "\ud800"}, {"value": object()}])
def test_invalid_or_unfreezable_intent_is_explicitly_rejected(value):
    with pytest.raises(ValueError):
        fragment_intent(value)


def test_intent_has_an_exact_utf8_byte_bound():
    overhead = len(json.dumps({"prompt": ""}, separators=(",", ":")).encode())
    text = "a" * (256 * 1024 - overhead)
    assert fragment_intent({"prompt": text})
    with pytest.raises(ValueError, match="过长"):
        fragment_intent({"prompt": text + "a"})


def test_each_frozen_choice_is_composed_before_negative_size_and_seed_are_built():
    plan = prepared()
    before = plan.record(0)
    compose = Mock(wraps=GenerationApplication().compose)
    pictures = compose_fragment_batch(plan, compose, options())
    assert compose.call_count == 2
    assert [item.request.negative_prompt for item in pictures] == ["blue_hair, blurry", "red_hair, blurry"]
    assert [(item.request.width, item.request.height) for item in pictures] == [(640, 384), (384, 640)]
    assert plan.record(0) == before


@pytest.mark.parametrize("overrides", [{"fragment_prompt": "forged"}, {"model": "nai5"}])
def test_source_options_cannot_replace_the_frozen_fragment_or_model(overrides):
    compose = Mock()
    with pytest.raises(ValueError, match="模型"):
        compose_fragment_batch(prepared(), compose, {**options(), **overrides})
    compose.assert_not_called()


@pytest.mark.parametrize("kind", ["wrong_model", "image", "not_composed"])
def test_composition_callback_cannot_return_unknown_image_or_wrong_model(kind):
    item = GenerationApplication().compose(**options())
    if kind == "wrong_model":
        item = replace(item, request=replace(item.request, model="nai5"))
    elif kind == "image":
        item = replace(item, request=replace(item.request, reference="a" * 64))
    else:
        item = object()
    with pytest.raises(ValueError, match="组装结果"):
        compose_fragment_batch(prepared(), Mock(return_value=item), options())


def test_per_image_jobs_keep_their_actual_requests_and_independent_original_records():
    plan = prepared()
    pictures = compose_fragment_batch(plan, GenerationApplication().compose, options())
    records = tuple(plan.record(index) for index in range(2))
    jobs = GenerationApplication().jobs(pictures[0].request, 2, owner=plan.caller.owner, sid="room", batch="one",
                                         target={"sender": {"user_id": "alice"}}, source="a tree",
                                         request_series=tuple(item.request for item in pictures), fragment_records=records)
    assert [job["request"]["seed"] for job in jobs] == [42, 43]
    assert [job["request"]["width"] for job in jobs] == [640, 384]
    jobs[0]["fragment_expansion"][0]["original"]["choices"][0] = "changed"
    assert records[0][0]["original"]["choices"][0] != "changed"
    assert jobs[1]["fragment_expansion"][0]["original"]["choices"][0] != "changed"


@pytest.mark.parametrize("series,records", [([], None), ((ImageRequest("nai4c", "a tree"),), None),
                                           (None, []), (None, ([],))])
def test_per_image_request_or_record_count_is_strict(series, records):
    with pytest.raises(ValueError, match="逐图"):
        GenerationApplication().jobs(ImageRequest("nai4c", "a tree"), 2, owner="owner", sid="room", batch="one",
                                      target={}, source="a tree", request_series=series, fragment_records=records)
