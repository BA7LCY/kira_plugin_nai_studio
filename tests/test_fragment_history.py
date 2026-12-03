"""保存的片段原定义和选择只恢复不重抽，损坏记录不能伪造原快照。"""

from copy import deepcopy
from dataclasses import replace
from unittest.mock import Mock

import pytest
from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.core.fragment_selection import (
    FragmentRule,
    expand_fragments,
    fragment_picks,
)
from kira_plugin_nai_studio.core.invocation import CallerIdentity
from kira_plugin_nai_studio.core.roll_service import RollService, RollSource


def records():
    rules = [FragmentRule("fixed", " original "),
             FragmentRule("sequence", "old", "sequence", ("red", "blue")),
             FragmentRule("random", "old", "random", ("cat", "dog")),
             FragmentRule("locked", "old", "locked", ("first", "second"), 0)]
    return expand_fragments(rules, {"sequence": 3}, choose_index=lambda size: 1).record(0)


def test_all_modes_restore_the_exact_original_and_choice_without_a_random_source():
    value = records()
    picks = fragment_picks(value)
    assert [pick.record() for pick in picks] == value
    value[0]["original"]["prompt"] = "changed"
    value[1]["original"]["choices"][0] = "changed"
    assert picks[0].rule.prompt == " original " and picks[1].rule.choices == ("red", "blue")
    assert picks[1].position == 3 and picks[2].choice_index == 1 and picks[3].choice_index == 0
    assert fragment_picks(()) == ()


@pytest.mark.parametrize("changes", [
    {"expanded": "forged"}, {"fingerprint": "0" * 64}, {"choice_index": True},
    {"choice_index": -1}, {"choice_index": 99}, {"position": True},
    {"position": -1}, {"position": 2}, {"owner": "forged"},
])
def test_invalid_sequence_history_is_rejected(changes):
    value = records()
    value[1].update(changes)
    with pytest.raises(ValueError):
        fragment_picks(value)


@pytest.mark.parametrize("index,changes", [
    (0, {"choice_index": 0}), (0, {"position": 0}), (2, {"position": 0}),
    (3, {"choice_index": 1}), (3, {"position": 0}),
])
def test_fixed_random_and_locked_positions_cannot_be_changed(index, changes):
    value = records()
    value[index].update(changes)
    with pytest.raises(ValueError):
        fragment_picks(value)


@pytest.mark.parametrize("value", [None, {}, "text", [None], [{}], [{"original": {}}]])
def test_invalid_record_shapes_are_rejected(value):
    with pytest.raises(ValueError):
        fragment_picks(value)


def test_duplicate_ids_unknown_original_fields_and_excessive_count_are_rejected():
    for value in ([records()[0]] * 2, [records()[0]] * 17):
        with pytest.raises(ValueError):
            fragment_picks(value)
    value = records()
    value[0]["original"]["target"] = "forged"
    with pytest.raises(ValueError):
        fragment_picks(value)


def test_roll_source_freezes_original_choices_and_never_advances_them():
    value = records()
    caller = CallerIdentity("chat", "alice", "chat:gm:room")
    source = RollSource(caller.owner, "gallery", "source", ImageRequest("nai4c", "frozen final", seed=42),
                        fragments=fragment_picks(value))
    original = deepcopy(value)
    logic = RollService(Mock(return_value=source), validate_image=Mock())
    prepared = logic.prepare(caller, "gallery", "source", count=2)
    assert prepared.request.seed == 0
    assert [pick.record() for pick in prepared.source.fragments] == original
    value[1]["original"]["choices"][0] = "edited"
    assert prepared.source.fragments[1].rule.choices == ("red", "blue")
    forged = replace(source, fragments=(replace(source.fragments[1], expanded="forged"),))
    logic.read_source.return_value = forged
    with pytest.raises(ValueError):
        logic.prepare(caller, "gallery", "source")
