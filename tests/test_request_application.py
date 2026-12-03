"""选择性套用的纯规则回归：不排队、不联网，不替用户生成图片。"""

import ast
import io
import tokenize
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from kira_plugin_nai_studio.core.domain import MODEL_IDS, DirectorReference, ImageRequest
from kira_plugin_nai_studio.core.request_application import (
    PARAMETER_FIELDS,
    PROMPT_FIELDS,
    REFERENCE_FIELDS,
    SOURCE_FIELDS,
    apply_request_source,
    choose_seed,
    selection_fields,
)


def current():
    return ImageRequest(MODEL_IDS["nai4"], "1girl, current scene", seed=123)


def source():
    return ImageRequest(
        MODEL_IDS["nai5c"], "1girl, source scene", negative_prompt="source negative",
        uc_preset="light", width=1024, height=1024, steps=28, scale=7, seed=789,
        character_centers=((0.2, 0.4),),
    )


def test_prompts_only_preserves_current_model_parameters_and_seed():
    before = current()
    result = apply_request_source(before, source(), mode="prompts")
    assert result.request.prompt == source().prompt
    assert result.request.negative_prompt == source().negative_prompt
    assert result.request.character_centers == source().character_centers
    for key in PARAMETER_FIELDS | REFERENCE_FIELDS:
        assert getattr(result.request, key) == getattr(before, key)
    assert set(result.applied_fields) == PROMPT_FIELDS
    assert result.missing_fields == ()


def test_parameters_only_preserves_all_prompt_fields():
    before = current()
    result = apply_request_source(before, source(), mode="parameters")
    for key in PROMPT_FIELDS:
        assert getattr(result.request, key) == getattr(before, key)
    for key in PARAMETER_FIELDS:
        assert getattr(result.request, key) == getattr(source(), key)
    assert set(result.applied_fields) == PARAMETER_FIELDS


def test_custom_selection_does_not_apply_other_source_fields():
    before = current()
    result = apply_request_source(before, source(), mode="custom", selected_fields=["steps"])
    assert result.request == replace(before, steps=28)
    assert result.applied_fields == ("steps",)


def test_explicit_zero_false_empty_negative_and_default_valued_numbers_win():
    result = apply_request_source(
        current(), replace(source(), negative_from_preset=True),
        explicit={"seed": 0, "scale": 5, "steps": 23, "negative_prompt": "", "negative_from_preset": False},
    )
    assert result.request.seed == 0
    assert result.request.scale == 5
    assert result.request.steps == 23
    assert result.request.negative_prompt == ""
    assert result.request.negative_from_preset is False
    origins = dict(result.field_sources)
    for key in ("seed", "scale", "steps", "negative_prompt", "negative_from_preset"):
        assert origins[key] == "explicit"
        assert key not in result.applied_fields


def test_unknown_source_fields_and_reference_metadata_cannot_create_assets():
    incoming = asdict(source()) | {
        "reference": "a" * 64, "vibe": True,
        "director": [{"description": "a person"}], "vibe_id": "b" * 64,
        "owner": "other-user", "future_field": 4,
    }
    result = apply_request_source(current(), incoming)
    assert result.request.reference == ""
    assert result.request.vibe is False
    assert result.request.director == ()
    assert REFERENCE_FIELDS.isdisjoint(result.applied_fields)
    assert set(asdict(result.request)).isdisjoint({"owner", "future_field", "vibe_id"})


def test_missing_source_values_stay_unknown_even_when_defaults_are_available():
    result = apply_request_source(current(), {"prompt": "source scene", "seed": None})
    assert result.request.seed == 123
    assert "seed" in result.missing_fields
    assert "width" in result.missing_fields
    assert "prompt" not in result.missing_fields
    assert dict(result.field_sources)["seed"] == "current"
    fallback = apply_request_source({"model": "nai4", "prompt": "base"}, {"prompt": "source"})
    assert fallback.request.width == 832
    assert dict(fallback.field_sources)["width"] == "default"
    assert "width" in fallback.missing_fields


def test_input_mappings_and_nested_character_centers_are_not_mutated():
    base = asdict(current())
    incoming = asdict(source())
    incoming["character_centers"] = [[0.2, 0.4]]
    explicit = {"character_centers": [[0.8, 0.9]]}
    before = (asdict(current()), incoming.copy(), explicit.copy())
    result = apply_request_source(base, incoming, explicit=explicit)
    assert (base, incoming, explicit) == before
    incoming["character_centers"][0][0] = 0.7
    explicit["character_centers"][0][0] = 0.1
    assert result.request.character_centers == ((0.8, 0.9),)


def test_invalid_selected_parameters_leave_the_current_request_unchanged():
    before = current()
    with pytest.raises(ValueError):
        apply_request_source(before, {"width": 5000})
    assert before == current()


def test_short_curated_model_keeps_the_exact_curated_identity():
    result = apply_request_source(current(), {"model": "nai5c"}, mode="parameters")
    assert result.request.model == MODEL_IDS["nai5c"]


@pytest.mark.parametrize("mode", ["unknown", "", None, [], False])
def test_unknown_or_malformed_mode_is_not_treated_as_apply_all(mode):
    with pytest.raises(ValueError, match="套用方式"):
        apply_request_source(current(), source(), mode=mode)


@pytest.mark.parametrize("fields", [[], None, "seed", {"seed": True}, ["reference"], ["owner"], [None]])
def test_custom_selection_rejects_missing_or_unsafe_field_names(fields):
    with pytest.raises(ValueError):
        selection_fields("custom", fields)


@pytest.mark.parametrize("value", [None, [], "not a document", 5])
def test_source_shape_errors_are_parameter_errors(value):
    with pytest.raises(ValueError, match="套用来源"):
        apply_request_source(current(), value)


@pytest.mark.parametrize("key,value", [("prompt", None), ("negative_prompt", False), ("sampler", [])])
def test_explicit_non_text_values_are_rejected(key, value):
    with pytest.raises(ValueError, match="需为文本"):
        apply_request_source(current(), source(), explicit={key: value})


def test_caller_or_connection_fields_cannot_enter_explicit_drawing_input():
    with pytest.raises(ValueError, match="未知绘图字段"):
        apply_request_source(current(), source(), explicit={"owner": "somebody"})


@pytest.mark.parametrize("feature", ["vibe", "variety_plus"])
def test_changing_model_does_not_silently_drop_incompatible_current_features(feature):
    changes = {feature: True}
    before = replace(current(), **changes)
    with pytest.raises(ValueError, match="模型不支持"):
        apply_request_source(before, {"model": "nai5"}, mode="parameters")
    assert getattr(before, feature)


def test_changing_model_keeps_features_the_new_model_supports():
    # V5 也认 director 这个字段，换模型时不应把已选的条目丢掉。
    before = replace(current(), director=(DirectorReference("person"),))
    result = apply_request_source(before, {"model": "nai5"}, mode="parameters")
    assert result.request.director == before.director
    assert result.request.model == MODEL_IDS["nai5"]


def test_explicit_cancellation_can_resolve_an_incompatible_feature():
    result = apply_request_source(
        replace(current(), vibe=True), {"model": "nai5"}, mode="parameters", explicit={"vibe": False}
    )
    assert result.request.vibe is False
    assert result.request.model == MODEL_IDS["nai5"]


def test_a_recipe_random_seed_policy_does_not_reuse_a_saved_seed():
    result = apply_request_source(current(), source(), seed_policy="random")
    assert result.request.seed == 0
    assert dict(result.field_sources)["seed"] == "seed_policy"
    assert "seed" not in result.applied_fields


def test_fixed_seed_policy_and_explicit_random_seed_are_distinct():
    assert apply_request_source(current(), source(), seed_policy="fixed").request.seed == 789
    result = apply_request_source(current(), source(), seed_policy="fixed", explicit={"seed": 0})
    assert result.request.seed == 0
    assert dict(result.field_sources)["seed"] == "explicit"


def test_prompt_only_application_cannot_sneak_in_a_seed_policy():
    with pytest.raises(ValueError, match="未选择种子"):
        apply_request_source(current(), source(), mode="prompts", seed_policy="random")


@pytest.mark.parametrize("seed", [None, 0, False, -1, 4294967296, "123", 1.5])
def test_fixed_seed_requires_a_real_reproducible_integer(seed):
    with pytest.raises(ValueError):
        choose_seed("fixed", seed)


@pytest.mark.parametrize("seed", [None, False, -1, 4294967296, "123", 1.5])
def test_explicit_seed_is_validated_instead_of_falling_back(seed):
    with pytest.raises(ValueError):
        choose_seed("random", 123, explicit_seed=seed)


@pytest.mark.parametrize("policy", ["unknown", None, [], False])
def test_seed_policy_must_be_explicit_and_valid(policy):
    with pytest.raises(ValueError, match="种子策略"):
        choose_seed(policy, 123)


def test_selection_groups_are_disjoint_and_do_not_include_unverified_assets():
    assert PROMPT_FIELDS.isdisjoint(PARAMETER_FIELDS)
    assert SOURCE_FIELDS == PROMPT_FIELDS | PARAMETER_FIELDS
    assert SOURCE_FIELDS.isdisjoint(REFERENCE_FIELDS)


def test_new_creation_comments_only_describe_our_own_functional_boundaries():
    root = Path(__file__).resolve().parents[1]
    names = (
        "invocation.py", "kira_compat.py", "ports.py", "submission.py", "services.py",
        "request_application.py", "assets.py", "asset_repository.py", "asset_service.py", "vibe_cache.py",
        "recipes.py", "recipe_repository.py", "recipe_service.py", "tests/test_recipes.py",
        "backup_format.py", "backup_repository.py", "backup_service.py", "tests/test_backup.py",
        "picture_application.py", "picture_api.py", "tests/test_picture_application.py", "tests/test_picture_entries.py",
        "roll_service.py", "roll_api.py", "tests/test_roll_service.py", "tests/test_roll_entries.py",
        "gallery_query.py", "tests/test_gallery_query.py", "tests/test_gallery_query_entries.py",
        "gallery_comparison.py", "gallery_comparison_api.py", "tests/test_gallery_comparison.py", "tests/test_gallery_comparison_entries.py",
        "tests/test_assets.py", "tests/test_vibe_cache.py", "tests/test_vibe_runtime.py",
        "tests/test_invocation.py", "tests/test_kira_invocation.py", "tests/test_submission.py",
        "tests/test_request_application.py", "tests/test_submission_acceptance.py",
        "fragment_selection.py", "fragment_service.py", "fragment_repository.py",
        "tests/test_fragment_selection.py", "tests/test_fragment_repository.py",
        "generation_application.py", "tests/test_generation_application.py", "tests/test_generation_application_entries.py",
        "accepted_diagnostics.py", "tests/test_fragment_submission.py",
        "fragment_generation.py", "tests/test_fragment_generation.py", "tests/test_fragment_generation_entries.py",
        "fragment_image_application.py", "tests/test_fragment_images.py",
        "fragment_preparation.py", "fragment_preparation_api.py",
        "tests/test_fragment_preparation.py", "tests/test_fragment_preparation_entries.py",
        "tests/test_fragment_history.py", "tests/test_fragment_recombination_entries.py",
    )
    forbidden = ("参考", "借鉴", "模仿", "Kira", "W.O.F", "WOF", "AstrBot")
    for name in names:
        path = root / name if name.startswith("tests/") else root / "core" / name
        code = path.read_text("utf-8")
        comments = [
            token.string for token in tokenize.generate_tokens(io.StringIO(code).readline)
            if token.type == tokenize.COMMENT
        ]
        for node in ast.walk(ast.parse(code)):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                documentation = ast.get_docstring(node)
                if documentation:
                    comments.append(documentation)
        for comment in comments:
            assert not any(word in comment for word in forbidden), name
            assert any("\u4e00" <= character <= "\u9fff" for character in comment), name
