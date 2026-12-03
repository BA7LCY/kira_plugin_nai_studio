"""图片参数来源只准备草稿，缺失信息不从历史或默认值伪造。"""

import io
import json
from dataclasses import asdict
from unittest.mock import patch

import pytest
from kira_plugin_nai_studio.core.asset_repository import AssetRepository
from kira_plugin_nai_studio.core.asset_service import AssetService
from kira_plugin_nai_studio.core.client import image_size, verify_image
from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.core.invocation import CallerIdentity
from kira_plugin_nai_studio.core.picture_application import (
    PictureApplicationService,
    image_request_fields,
    picture_application_record,
)
from kira_plugin_nai_studio.core.recipes import RecipeInputs
from kira_plugin_nai_studio.core.repository import Repository
from PIL import Image
from PIL.PngImagePlugin import PngInfo


def png(parameters=None):
    info = PngInfo()
    if parameters is not None:
        info.add_text("Comment", json.dumps(parameters))
    out = io.BytesIO()
    Image.new("RGB", (64, 64)).save(out, "PNG", pnginfo=info)
    return out.getvalue()


def caller(user="alice"):
    return CallerIdentity("qq", user, "qq:gm:room")


def services(tmp_path):
    repo = Repository(tmp_path)
    assets = AssetService(AssetRepository(repo.connect), repo, validate_image=verify_image, image_dimensions=image_size)
    return repo, assets


def base():
    return asdict(ImageRequest("nai4", "local prompt", negative_prompt="local negative", seed=42, width=512, height=512))


def test_actual_false_zero_and_empty_negative_remain_known():
    fields = image_request_fields(png({"prompt":"source prompt", "uc":"", "seed":0, "sm":False, "sm_dyn":False,
                                      "tag_hint_uc_preset":0, "noise":0, "owner":"someone", "reference":"a" * 64,
                                      "vibe":True, "director":[{"description":"wrong"}]}))
    assert fields["prompt"] == "source prompt"
    assert fields["negative_prompt"] == ""
    assert fields["seed"] == 0
    assert fields["smea"] is False
    assert fields["smea_dyn"] is False
    assert fields["uc_preset"] == "heavy"
    assert fields["noise"] == 0
    assert not {"owner", "reference", "vibe", "director"} & fields.keys()
    assert "steps" not in fields and "strength" not in fields


@pytest.mark.parametrize("data", [b"", None, "data", b"x" * (24 * 1024 * 1024 + 1)], ids=["empty", "null", "text", "oversized"])
def test_bad_image_input_is_rejected(data):
    with pytest.raises(ValueError):
        image_request_fields(data)


def test_partial_picture_does_not_fill_unrecorded_values(tmp_path):
    _, assets = services(tmp_path)
    service = PictureApplicationService(assets, lambda actor, kind, source: (source, {"steps":24, "owner":"evil"}))
    result = service.apply(caller(), "gallery", "one", base(), mode="parameters", explicit={"seed":0})
    assert result.application.request.prompt == "local prompt"
    assert result.application.request.steps == 24
    assert result.application.request.seed == 0
    assert "width" in result.application.missing_fields and "owner" not in result.application.applied_fields
    public = picture_application_record(result)
    assert public["source_id"] == "one" and public["inputs"] == {"image":"", "vibe":"", "director":()}
    assert "reference" not in public["request"] and "owner" not in public


def test_unselected_current_image_is_not_replaced_from_metadata(tmp_path):
    _, assets = services(tmp_path)
    image = assets.save_image(caller(), png(), "original", identity="kept")
    service = PictureApplicationService(assets, lambda actor, kind, source: (source, {"prompt":"source prompt", "reference":"bad"}))
    result = service.apply(caller(), "gallery", "one", base(), current_inputs=RecipeInputs(image="kept"))
    assert result.inputs.image == image.id
    assert result.application.request.reference == image.image_reference
    assert result.application.request.prompt == "source prompt"
    assert "reference" not in picture_application_record(result)["request"]
    with pytest.raises(ValueError):
        service.apply(caller("bob"), "gallery", "one", base(), current_inputs=RecipeInputs(image="kept"))


def test_current_vibe_model_capability_is_checked(tmp_path):
    _, assets = services(tmp_path)
    assets.save_image(caller(), png(), "style", identity="style")
    request = base()
    request["vibe"] = True
    service = PictureApplicationService(assets, lambda actor, kind, source: (source, {"steps":24}))
    result = service.apply(caller(), "asset", "one", request, current_inputs=RecipeInputs(vibe="style"))
    assert result.application.request.vibe is True and result.inputs.vibe == "style"
    with pytest.raises(ValueError):
        service.apply(caller(), "asset", "one", request, explicit={"model":"nai5"}, current_inputs=RecipeInputs(vibe="style"))


def test_no_metadata_is_a_failure_and_never_reads_last_state(tmp_path):
    repo, assets = services(tmp_path)
    service = PictureApplicationService(assets, lambda actor, kind, source: (source, image_request_fields(png())))
    with patch.object(repo, "state", side_effect=AssertionError("history must not be read")):
        with pytest.raises(ValueError, match="没有可套用"):
            service.apply(caller(), "asset", "one", base())


@pytest.mark.parametrize("change", [{"explicit":{"owner":"evil"}}, {"explicit":{"reference":"a" * 64}},
                                  {"source_kind":"unknown"}, {"selector":{}}, {"current_inputs":{"image":"x"}},
                                  {"mode":"custom", "selected_fields":["reference"]}])
def test_bad_context_and_selection_never_prepare(tmp_path, change):
    _, assets = services(tmp_path)
    service = PictureApplicationService(assets, lambda actor, kind, source: (source, {"prompt":"source"}))
    values = {"source_kind":"gallery", "selector":"one"}
    values.update(change)
    with pytest.raises(ValueError):
        service.apply(caller(), base=base(), **values)
