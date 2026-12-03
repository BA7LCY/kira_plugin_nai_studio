"""逐图尺寸和角色边界只验证纯请求，不进入框架或提交队列。"""

from dataclasses import asdict

import pytest
from kira_plugin_nai_studio.core.domain import DirectorReference, ImageRequest
from kira_plugin_nai_studio.core.fragment_image_application import (
    FragmentImageBatch,
    FragmentImageSource,
    inherit_fragment_request,
    prepare_fragment_images,
)
from kira_plugin_nai_studio.core.generation_application import GenerationApplication

DEFAULTS = {"size": "832x1216", "steps": 23, "scale": 5, "sampler": "k_euler_ancestral"}


def inherit(fields, **explicit):
    flags = dict(size_explicit=False, size_in_text=False, steps_explicit=False,
                 scale_explicit=False, seed_explicit=False)
    flags.update(explicit)
    return inherit_fragment_request(ImageRequest("nai4c", "a tree"), fields, DEFAULTS, **flags)


@pytest.mark.parametrize("size", [(2048, 1024), (1024, 2048), (64, 2048), (2048, 64), (512, 512)])
def test_valid_size_is_inherited_as_one_pair(size):
    request, applied = inherit(dict(zip(("width", "height"), size)))
    assert (request.width, request.height) == size and applied


@pytest.mark.parametrize("fields", [
    {"width": 2048, "height": 2048}, {"width": 2048}, {"height": 1024},
    {"width": 65, "height": 64}, {"width": 64, "height": 2112},
    {"width": True, "height": 64}, {"width": 64, "height": False},
])
def test_bad_size_never_partially_changes_the_request(fields):
    request, applied = inherit(fields)
    assert (request.width, request.height) == (832, 1216) and not applied


def test_invalid_scalar_does_not_cancel_a_valid_size_or_other_scalar():
    request, applied = inherit({"width": 2048, "height": 1024, "scale": 0.5,
                                "seed": 77, "steps": 24})
    assert applied
    assert (request.width, request.height, request.seed, request.steps, request.scale) == (2048, 1024, 77, 24, 5)
    assert request.sampler == DEFAULTS["sampler"]


def test_invalid_size_still_allows_independent_scalars():
    request, applied = inherit({"width": 2048, "height": 2048, "steps": 24, "scale": 7, "seed": 77})
    assert applied
    assert (request.width, request.height, request.steps, request.scale, request.seed) == (832, 1216, 24, 7, 77)


@pytest.mark.parametrize("explicit", [{"size_explicit": True}, {"size_in_text": True}])
def test_size_priority_and_explicit_zero_seed_remain_unchanged(explicit):
    request, applied = inherit({"width": 2048, "height": 1024, "seed": 77}, seed_explicit=True, **explicit)
    assert not applied and (request.width, request.height, request.seed) == (832, 1216, 0)


@pytest.mark.parametrize("model,count", [("nai4c", 5), ("nai4c", 6), ("nai5", 32)])
def test_position_labels_allow_each_model_role_limit(model, count):
    settings_model = "nai4" if model == "nai4c" else "nai5"
    picture = GenerationApplication().compose(requested=model, model=settings_model, settings={}, subject="a scene",
                                              role_prompts=tuple(f"person{index}" for index in range(count)),
                                              centers=tuple((0.5, 0.5) for _ in range(count)))
    labels = tuple(f"role{index}" for index in range(count))
    batch = FragmentImageBatch((picture,), FragmentImageSource(), "", (), ("",), labels)
    assert batch.labels == labels and len(batch.pictures[0].request.character_centers) == count


@pytest.mark.parametrize("model,count", [("nai4c", 7), ("nai5", 33)])
def test_position_labels_above_model_limit_are_rejected(model, count):
    picture = GenerationApplication().compose(requested=model, model="nai4" if model == "nai4c" else "nai5",
                                              settings={}, subject="a scene")
    with pytest.raises(ValueError, match="批次无效"):
        FragmentImageBatch((picture,), FragmentImageSource(), "", (), ("",), tuple("role" for _ in range(count)))


def test_mixed_batch_obeys_the_lower_request_model_limit():
    app = GenerationApplication()
    pictures = tuple(app.compose(requested=model, model=model, settings={}, subject="a scene") for model in ("nai4", "nai5"))
    with pytest.raises(ValueError, match="批次无效"):
        FragmentImageBatch(pictures, FragmentImageSource(), "", (), ("", ""), tuple("role" for _ in range(7)))


def test_director_image_cap_is_sixteen_and_not_the_character_cap():
    fields = tuple(DirectorReference("a person") for _ in range(16))
    identities = tuple(format(index, "x") * 64 for index in range(16))
    assert len(FragmentImageSource(director=identities, director_fields=fields).director) == 16
    with pytest.raises(ValueError, match="来源无效"):
        FragmentImageSource(director=(*identities, "f" * 64), director_fields=(*fields, DirectorReference("a person")))


def test_actual_fragment_preparation_uses_the_paired_size_without_external_operations():
    picture = GenerationApplication().compose(requested="nai4c", model="nai4", settings={}, subject="a scene")
    before = asdict(picture.request)
    source = FragmentImageSource(inherit=True, inherited_fields=(("width", 2048), ("height", 1024)))
    def forbidden(*args, **kwargs):
        raise AssertionError("纯继承不应读取、转码或保存图片")
    result = prepare_fragment_images((picture,), source, load=forbidden, normalize=forbidden,
                                     store=forbidden, defaults=DEFAULTS)
    assert (result.pictures[0].request.width, result.pictures[0].request.height) == (2048, 1024)
    assert result.notes == ("",) and asdict(picture.request) == before


@pytest.mark.parametrize("field", ["prompt", "negative_prompt", "sampler", "noise_schedule"])
@pytest.mark.parametrize("text", ["\ud800", "\udfff"])
def test_request_rejects_invalid_unicode_before_it_can_enter_storage(field, text):
    values = dict(model="nai4c", prompt="a tree")
    values[field] = text
    with pytest.raises(ValueError):
        ImageRequest(**values)


def test_valid_unicode_and_existing_sampler_names_remain_unchanged():
    text = "\U0001f600" * 100
    request = ImageRequest("nai4c", text, negative_prompt=text, sampler="k_euler", noise_schedule="exponential")
    assert request.prompt == request.negative_prompt == text
    assert (request.sampler, request.noise_schedule) == ("k_euler", "exponential")


def test_invalid_inherited_sampler_is_unknown_instead_of_poisoning_the_request():
    for sampler in ("\ud800", "\udfff"):
        request, applied = inherit({"sampler": sampler})
        assert request.sampler == DEFAULTS["sampler"] and not applied
    request, applied = inherit({"sampler": "k_euler"})
    assert request.sampler == "k_euler" and applied


def test_director_description_cannot_poison_a_serialized_request():
    with pytest.raises(ValueError):
        DirectorReference(description="\ud800")
    assert DirectorReference(description="\U0001f600").description == "\U0001f600"
