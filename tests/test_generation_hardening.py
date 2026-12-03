"""合成图片的角色来源直接进入真实请求载荷；所有外部操作由替身截断。"""

import asyncio
import copy
import hashlib
import io
import json
from types import SimpleNamespace

import pytest
from kira_plugin_nai_studio.core.client import ImageClient
from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.core.invocation import CallerIdentity
from kira_plugin_nai_studio.core.picture_application import (
    PictureApplicationService,
    image_request_fields,
)
from kira_plugin_nai_studio.core.request_application import apply_request_source
from PIL import Image
from PIL.PngImagePlugin import PngInfo

FORMATS = ("PNG", "JPEG", "WEBP")


def picture(data, image_format):
    output = io.BytesIO()
    if image_format == "PNG":
        info = PngInfo()
        info.add_text("Comment", json.dumps(data))
        options = {"pnginfo": info}
    else:
        exif = Image.Exif()
        exif[0x9286] = b"ASCII\x00\x00\x00" + json.dumps(data).encode("ascii")
        options = {"exif": exif}
    Image.new("RGB", (64, 64)).save(output, image_format, **options)
    return output.getvalue()


def source_fields(count=2, model="nai-diffusion-4-5-curated"):
    def caption(index, negative=False):
        return {"char_caption": (f"unwanted{index}" if negative else f"person{index}"),
                "centers": [{"x": (index + 1) / (count + 1), "y": 0.25 + index / (2 * count)}]}
    return {
        "model": model, "prompt": "display flattening", "uc": "", "seed": 13,
        "v4_prompt": {"caption": {"base_caption": "scene", "char_captions": [caption(index) for index in range(count)]},
                      "use_coords": count >= 2, "use_order": True},
        "v4_negative_prompt": {"caption": {"base_caption": "bad scene", "char_captions": [caption(index, True) for index in range(count)]},
                               "legacy_uc": False},
    }


class PayloadReady(Exception):
    pass


def native_payload(request):
    captured = []
    async def post_once(name, base_url, key, endpoint, payload, **kwargs):
        assert not base_url and not key
        assert endpoint == "/ai/generate-image"
        captured.append(payload)
        raise PayloadReady
    transport = SimpleNamespace(cost_limit=lambda name: False, _infill_base=set(), post_once=post_once)
    with pytest.raises(PayloadReady):
        asyncio.run(ImageClient.generate_once(transport, request, b"", "synthetic", "", "", protocol="nai"))
    assert len(captured) == 1
    return captured[0]


@pytest.mark.parametrize("image_format", FORMATS)
@pytest.mark.parametrize("model,count", [("nai-diffusion-4-5-curated", 2), ("nai-diffusion-4-5-full", 6),
                                        ("nai-diffusion-5-curated", 32)])
def test_original_role_negative_and_center_order_reach_native_payload(image_format, model, count):
    raw = source_fields(count, model)
    data = picture(raw, image_format)
    digest = hashlib.sha256(data).hexdigest()
    fields = image_request_fields(data)
    assert fields["prompt"] != "display flattening"
    assert fields["negative_prompt"] == "bad scene"
    assert fields["character_centers"] == tuple((entry["centers"][0]["x"], entry["centers"][0]["y"])
                                                for entry in raw["v4_prompt"]["caption"]["char_captions"])
    request = apply_request_source(ImageRequest("nai4c", "local scene"), fields).request
    payload = native_payload(request)
    assert payload["model"] == model
    parameters = payload["parameters"]
    assert parameters["v4_prompt"]["caption"]["char_captions"] == raw["v4_prompt"]["caption"]["char_captions"]
    assert parameters["v4_negative_prompt"]["caption"] == raw["v4_negative_prompt"]["caption"]
    assert parameters["v4_prompt"]["use_coords"] == raw["v4_prompt"]["use_coords"]
    assert parameters["v4_prompt"]["use_order"] is True
    assert parameters["v4_negative_prompt"]["legacy_uc"] is False
    assert [entry["uc"] for entry in parameters["characterPrompts"]] == [f"unwanted{index}" for index in range(count)]
    assert hashlib.sha256(data).hexdigest() == digest


@pytest.mark.parametrize("image_format", FORMATS)
@pytest.mark.parametrize("count", [0, 1])
def test_zero_and_single_character_structures_keep_the_coordinate_switch(image_format, count):
    raw = source_fields(count)
    fields = image_request_fields(picture(raw, image_format))
    request = apply_request_source(ImageRequest("nai4c", "local"), fields).request
    parameters = native_payload(request)["parameters"]
    assert parameters["v4_prompt"]["use_coords"] is False
    assert parameters["v4_prompt"]["caption"]["char_captions"] == raw["v4_prompt"]["caption"]["char_captions"]
    assert parameters["v4_negative_prompt"]["caption"] == raw["v4_negative_prompt"]["caption"]


@pytest.mark.parametrize("image_format", FORMATS)
def test_negative_only_empty_caption_remains_explicit_without_inventing_roles(image_format):
    raw = {"prompt": "scene", "uc": "legacy text",
           "v4_negative_prompt": {"caption": {"base_caption": "", "char_captions": []}, "legacy_uc": False}}
    assert image_request_fields(picture(raw, image_format)) == {"prompt": "scene", "negative_prompt": ""}


@pytest.mark.parametrize("image_format", FORMATS)
def test_empty_negative_zero_and_false_are_not_lost_or_replaced_by_alternates(image_format):
    fields = image_request_fields(picture({"prompt": "scene", "uc": "", "negative_prompt": "", "negative": "",
                                          "seed": 0, "noise": 0, "strength": 0, "sm": False, "sm_dyn": False,
                                          "vibe": True, "reference": "a" * 64, "owner": "untrusted"}, image_format))
    assert fields == {"prompt": "scene", "negative_prompt": "", "seed": 0, "noise": 0, "strength": 0,
                      "smea": False, "smea_dyn": False}
    application = apply_request_source(ImageRequest("nai4c", "local", negative_prompt="bad", seed=42,
                                                    noise=0.3, strength=0.7, smea=True), fields)
    assert application.request.negative_prompt == "" and application.request.seed == 0
    assert application.request.noise == 0 and application.request.strength == 0
    assert application.request.smea is False and application.request.smea_dyn is False
    assert {"model", "steps", "width", "height", "character_centers"} <= set(application.missing_fields)


@pytest.mark.parametrize("image_format", FORMATS)
def test_prompt_only_metadata_does_not_create_empty_defaults(image_format):
    assert image_request_fields(picture({"prompt": "scene"}, image_format)) == {"prompt": "scene"}
    assert image_request_fields(picture({}, image_format)) == {}


@pytest.mark.parametrize("image_format", FORMATS)
def test_empty_structured_negative_overrides_flattened_legacy_negative(image_format):
    raw = source_fields()
    raw["uc"] = "untrusted flattening"
    raw["v4_negative_prompt"]["caption"]["base_caption"] = ""
    for role in raw["v4_negative_prompt"]["caption"]["char_captions"]:
        role["char_caption"] = ""
    fields = image_request_fields(picture(raw, image_format))
    assert fields["negative_prompt"] == ""
    assert fields["prompt"] == "scene | person0 | person1"
    assert native_payload(apply_request_source(ImageRequest("nai4c", "local"), fields).request)["parameters"]["negative_prompt"] == ""


def unusable_source(kind):
    raw = source_fields()
    positive = raw["v4_prompt"]["caption"]["char_captions"]
    negative = raw["v4_negative_prompt"]["caption"]["char_captions"]
    if kind == "multi_center":
        positive[0]["centers"].append({"x": 0.2, "y": 0.4})
    elif kind == "partial_center":
        positive[1]["centers"] = []
    elif kind == "center_mismatch":
        negative[0]["centers"] = [{"x": 0.9, "y": 0.1}]
    elif kind == "negative_count":
        negative.pop()
    elif kind == "missing_positive":
        raw.pop("v4_prompt")
    elif kind == "bad_caption":
        positive[0]["char_caption"] = None
    elif kind == "empty_caption":
        positive[0]["char_caption"] = ""
    elif kind == "nested_negative":
        negative[0]["char_caption"] = "(unwanted)"
    elif kind == "pipe_caption":
        positive[0]["char_caption"] = "person | other"
    elif kind == "literal_negative":
        positive[0]["char_caption"] = "person negative(literal)"
    elif kind == "no_coords":
        raw["v4_prompt"]["use_coords"] = False
    elif kind == "no_order":
        raw["v4_prompt"]["use_order"] = False
    elif kind == "legacy_negative":
        raw["v4_negative_prompt"]["legacy_uc"] = True
    elif kind == "bad_center":
        positive[0]["centers"] = [{"x": True, "y": 0.5}]
    elif kind == "bad_model":
        raw["model"] = []
    elif kind == "missing_base":
        raw["v4_prompt"]["caption"].pop("base_caption")
    elif kind == "unknown_model_over_six":
        raw = source_fields(7)
        raw.pop("model")
    return raw


@pytest.mark.parametrize("image_format", FORMATS)
@pytest.mark.parametrize("kind", ["multi_center", "partial_center", "center_mismatch", "negative_count",
                                  "missing_positive", "bad_caption", "empty_caption", "nested_negative",
                                  "pipe_caption", "literal_negative", "no_coords", "no_order",
                                  "legacy_negative", "bad_center", "bad_model", "missing_base", "unknown_model_over_six"])
def test_unrepresentable_role_structure_is_rejected_instead_of_flattened(image_format, kind):
    with pytest.raises(ValueError):
        image_request_fields(picture(unusable_source(kind), image_format))


def test_partial_structure_preserves_unknown_negative_and_positions_without_default_fields():
    raw = source_fields()
    raw.pop("uc")
    raw.pop("v4_negative_prompt")
    for role in raw["v4_prompt"]["caption"]["char_captions"]:
        role.pop("centers")
    raw["v4_prompt"].pop("use_coords")
    raw["v4_prompt"].pop("use_order")
    fields = image_request_fields(picture(raw, "PNG"))
    assert fields["prompt"] == "scene | person0 | person1"
    assert "negative_prompt" not in fields and "character_centers" not in fields


def test_picture_application_preserves_current_asset_boundary_and_explicit_priorities():
    fields = image_request_fields(picture(source_fields(), "PNG"))
    before = copy.deepcopy(fields)
    def forbidden(*args):
        raise AssertionError("未选素材不能读取或恢复图片引用")
    service = PictureApplicationService(SimpleNamespace(read_image=forbidden),
                                        lambda caller, kind, identity: (identity, fields))
    result = service.apply(CallerIdentity("test", "synthetic", "test:room"), "gallery", "synthetic",
                           ImageRequest("nai4c", "local"), mode="prompts",
                           explicit={"negative_prompt": "", "seed": 0, "smea": False})
    assert result.application.request.prompt == fields["prompt"]
    assert result.application.request.character_centers == fields["character_centers"]
    assert result.application.request.negative_prompt == "" and result.application.request.seed == 0
    assert not result.application.request.reference and not result.application.request.vibe
    assert not result.application.request.director and fields == before
