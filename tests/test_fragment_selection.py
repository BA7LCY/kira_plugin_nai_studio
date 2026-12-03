"""片段模式与不可变准备结果；不访问队列、存储或网络。"""

from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
from unittest.mock import Mock

import pytest
from kira_plugin_nai_studio.core.fragment_selection import (
    MAX_CURSOR,
    FragmentRule,
    expand_fragments,
)


def test_total_candidate_bytes_have_an_exact_bound_and_use_utf8():
    choices = ("a" * 16000,) * 4 + ("b" * 1536,)
    assert FragmentRule("hair", "original", "random", choices).choices == choices
    with pytest.raises(ValueError, match="64KiB"):
        FragmentRule("hair", "original", "random", choices[:-1] + ("b" * 1537,))
    with pytest.raises(ValueError, match="64KiB"):
        FragmentRule("hair", "original", "random", ("汉" * 4000,) * 6)
    with pytest.raises(ValueError, match="编码"):
        FragmentRule("hair", "original", "random", ("\ud800",))


def test_old_fragment_defaults_to_exact_fixed_text():
    text = "  1.2::red hair::, {long_hair}, -1::hat::  "
    rule = FragmentRule.parse("old", text)
    random = Mock(side_effect=AssertionError("固定片段不应抽样"))
    plan = expand_fragments([rule], {}, count=2, choose_index=random)
    assert [picture[0].expanded for picture in plan.pictures] == [text, text]
    assert plan.before == plan.after == ()
    random.assert_not_called()


def test_sequence_wraps_per_picture_without_advancing_input_positions():
    rule = FragmentRule("hair", "original", "sequence", ("red", "blue"))
    positions = {"hair": 1, "another": 7}
    before = deepcopy(positions)
    plan = expand_fragments([rule], positions, count=3, choose_index=Mock())
    assert [picture[0].expanded for picture in plan.pictures] == ["blue", "red", "blue"]
    assert [picture[0].position for picture in plan.pictures] == [1, 2, 3]
    assert plan.before == (("hair", 1, rule.fingerprint),)
    assert plan.after == (("hair", 4, rule.fingerprint),)
    assert positions == before


def test_random_source_is_explicit_and_each_picture_keeps_its_choice():
    rule = FragmentRule("hair", "original", "random", ("red", "blue"))
    random = Mock(side_effect=[1, 0, 1])
    plan = expand_fragments([rule], {}, count=3, choose_index=random)
    assert [picture[0].choice_index for picture in plan.pictures] == [1, 0, 1]
    assert random.call_count == 3
    assert all(call.args == (2,) for call in random.call_args_list)
    assert plan.before == plan.after == ()


def test_locked_zero_is_explicit_and_never_draws_or_advances_sequence():
    rule = FragmentRule("hair", "original", "locked", ("red", "blue"), 0)
    random = Mock(side_effect=AssertionError("锁定片段不应抽样"))
    positions = {"hair": 12}
    plan = expand_fragments([rule], positions, count=2, choose_index=random)
    assert [picture[0].expanded for picture in plan.pictures] == ["red", "red"]
    assert positions == {"hair": 12}
    assert plan.before == plan.after == ()
    random.assert_not_called()


def test_fixed_mode_retains_candidates_for_later_switch_without_rewriting_original():
    rule = FragmentRule("hair", " original ", choices=("red", "blue"), locked_index=1)
    plan = expand_fragments([rule], {}, choose_index=Mock())
    assert plan.pictures[0][0].expanded == " original "
    assert rule.choices == ("red", "blue")
    assert replace(rule, mode="locked").locked_index == 1


def test_rule_and_result_records_are_independent_of_input_and_other_copies():
    settings = {"mode": "random", "choices": ["red", "blue"]}
    rule = FragmentRule.parse("hair", " original ", settings)
    settings["choices"][0] = "changed"
    plan = expand_fragments([rule], {}, choose_index=lambda limit: 0)
    first, second = plan.record(0), plan.record(0)
    first[0]["original"]["choices"][0] = "edited"
    assert second[0]["original"]["choices"] == ["red", "blue"]
    assert second[0]["original"]["prompt"] == " original "
    assert second[0]["expanded"] == "red"
    with pytest.raises(FrozenInstanceError):
        rule.prompt = "changed"
    with pytest.raises(FrozenInstanceError):
        plan.pictures = ()


def test_fingerprint_changes_for_each_selection_definition_change():
    rule = FragmentRule("hair", "original", "sequence", ("red", "blue"))
    changes = [replace(rule, prompt="edited"), replace(rule, mode="random"),
               replace(rule, choices=("blue", "red")), replace(rule, locked_index=0)]
    assert len({rule.fingerprint, *(changed.fingerprint for changed in changes)}) == 5


@pytest.mark.parametrize("settings", [
    {"mode": "unknown"}, {"mode": "sequence"}, {"mode": "random", "choices": "red"},
    {"choices": [""]}, {"choices": [" "]}, {"choices": [False]},
    {"choices": ["a" * 16001]}, {"choices": ["a"] * 65},
    {"mode": "locked", "choices": ["red"]},
    {"mode": "locked", "choices": ["red"], "locked_index": True},
    {"mode": "locked", "choices": ["red"], "locked_index": -1},
    {"mode": "locked", "choices": ["red"], "locked_index": 1},
    {"owner": "someone"}, {"prompt": "injected"},
], ids=["mode", "empty-sequence", "text-choices", "empty", "blank", "bool", "long", "many",
        "no-lock", "bool-lock", "negative-lock", "large-lock", "owner", "prompt"])
def test_invalid_selection_settings_are_rejected(settings):
    with pytest.raises(ValueError):
        FragmentRule.parse("hair", "original", settings)


@pytest.mark.parametrize("identity,prompt", [("../hair", "original"), ("", "original"),
                                           ("hair", ""), ("hair", " "), ("hair", "a" * 16001)],
                         ids=["path", "empty-id", "empty-prompt", "blank-prompt", "long-prompt"])
def test_invalid_source_text_and_id_are_rejected(identity, prompt):
    with pytest.raises(ValueError):
        FragmentRule(identity, prompt)


@pytest.mark.parametrize("position", [True, -1, 0.5, "1", MAX_CURSOR, MAX_CURSOR + 1])
def test_all_positions_are_validated_before_any_random_draw(position):
    random = Mock()
    rules = [FragmentRule("random", "original", "random", ("red",)),
             FragmentRule("sequence", "original", "sequence", ("blue",))]
    with pytest.raises(ValueError):
        expand_fragments(rules, {"sequence": position}, choose_index=random)
    random.assert_not_called()


@pytest.mark.parametrize("count", [True, 0, -1, 9, "1", 1.0])
def test_bad_count_never_draws(count):
    random = Mock()
    with pytest.raises(ValueError):
        expand_fragments([FragmentRule("hair", "original")], {}, count=count, choose_index=random)
    random.assert_not_called()


@pytest.mark.parametrize("index", [True, -1, 2, "0", None])
def test_bad_random_output_is_rejected_without_mutating_positions(index):
    positions = {"sequence": 0}
    rules = [FragmentRule("sequence", "original", "sequence", ("one",)),
             FragmentRule("random", "original", "random", ("red", "blue"))]
    with pytest.raises(ValueError):
        expand_fragments(rules, positions, choose_index=lambda limit: index)
    assert positions == {"sequence": 0}


def test_duplicate_fragments_are_refused_and_empty_selection_is_valid():
    rule = FragmentRule("hair", "original")
    random = Mock()
    with pytest.raises(ValueError):
        expand_fragments([rule, rule], {}, choose_index=random)
    random.assert_not_called()
    assert expand_fragments([], {}, count=2, choose_index=random).pictures == ((), ())


@pytest.mark.parametrize("picture", [-1, True, 1, "0"])
def test_snapshot_picture_index_is_strict(picture):
    plan = expand_fragments([FragmentRule("hair", "original")], {}, choose_index=Mock())
    with pytest.raises(ValueError):
        plan.record(picture)
