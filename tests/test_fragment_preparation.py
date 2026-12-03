"""共享准备的真实异步边界、冻结参数与公开结果回归。"""

import asyncio
from dataclasses import replace
from unittest.mock import Mock

import pytest
from kira_plugin_nai_studio.core.fragment_image_application import (
    FragmentImageBatch,
    FragmentImageSource,
)
from kira_plugin_nai_studio.core.fragment_preparation import (
    FragmentPreparationService,
    preparation_record,
)
from kira_plugin_nai_studio.core.fragment_selection import FragmentRule
from kira_plugin_nai_studio.core.fragment_service import FragmentCursor, FragmentService
from kira_plugin_nai_studio.core.generation_application import GenerationApplication
from kira_plugin_nai_studio.core.invocation import CallerIdentity


class Store:
    def __init__(self, rule):
        self.rule = rule

    def load_rules(self, model, references):
        return (self.rule,)

    def load_cursors(self, caller, rules):
        return (FragmentCursor(self.rule.id),) if self.rule.mode == "sequence" else ()


def setup(rule=None):
    rule = rule or FragmentRule("hair", "old_hair", "sequence", ("red_hair, 640x384", "blue_hair, 384x640"))
    fragments = FragmentService(Store(rule), choose_index=Mock(return_value=0))
    fragments.prepare = Mock(wraps=fragments.prepare)
    generation = GenerationApplication()
    generation.compose = Mock(wraps=generation.compose)
    service = FragmentPreparationService(fragments, generation)
    caller = CallerIdentity("chat", "alice", "chat:dm:alice", "session-a")
    options = {"requested": "nai4c", "model": "nai4", "subject": "a tree",
               "settings": {"negative_prompt": "red_hair, blue_hair, blurry"}, "seed": 42}
    return service, fragments, generation, caller, options


async def finish(pictures):
    return FragmentImageBatch(pictures, FragmentImageSource(), "", (), tuple("" for _ in pictures))


async def confirm():
    return None


def test_actual_pipeline_remembers_before_confirmation_and_returns_independent_per_image_values():
    service, fragments, generation, caller, options = setup()
    calls = []
    async def check():
        calls.append("confirm")
    async def complete(pictures):
        calls.append("finish")
        return await finish(pictures)
    result = asyncio.run(service.prepare(caller, "nai4c", ["hair"], count=2, options=options,
                                        remember=lambda plan: calls.append("remember"), confirm=check, finish=complete))
    assert calls == ["remember", "confirm", "finish", "confirm"]
    assert generation.compose.call_count == 2
    fragments.prepare.assert_called_once()
    records = preparation_record(result)
    assert [item["request"]["seed"] for item in records["pictures"]] == [42, 43]
    assert [item["request"]["negative_prompt"] for item in records["pictures"]] == ["blue_hair, blurry", "red_hair, blurry"]
    assert [(item["request"]["width"], item["request"]["height"]) for item in records["pictures"]] == [(640, 384), (384, 640)]
    assert all("reference" not in item["request"] for item in records["pictures"])
    records["pictures"][0]["fragments"][0]["original"]["choices"][0] = "changed"
    assert preparation_record(result)["pictures"][0]["fragments"][0]["original"]["choices"][0] != "changed"


def test_options_are_frozen_before_first_async_operation():
    service, fragments, _, caller, options = setup()
    async def run_sync(function, *args, **kwargs):
        options["subject"] = "changed"
        options["settings"]["negative_prompt"] = "changed"
        return function(*args, **kwargs)
    service.run_sync = run_sync
    result = asyncio.run(service.prepare(caller, "nai4", ["hair"], count=1, options=options,
                                        remember=Mock(), confirm=confirm, finish=finish))
    assert "a tree" in result.batch.pictures[0].request.prompt
    assert result.batch.pictures[0].request.negative_prompt == "blue_hair, blurry"
    fragments.prepare.assert_called_once()


def test_composition_failure_has_already_remembered_the_random_plan():
    service, fragments, _, caller, options = setup(FragmentRule("hair", "old", "random", ("中文",)))
    remembered = []
    with pytest.raises(ValueError, match="中文"):
        asyncio.run(service.prepare(caller, "nai4", ["hair"], count=1, options=options,
                                    remember=remembered.append, confirm=confirm, finish=finish))
    assert len(remembered) == 1
    fragments.choose_index.assert_called_once()


def test_confirmation_failure_prevents_composition_and_image_operations():
    service, _, generation, caller, options = setup()
    remembered = Mock()
    async def invalid():
        raise ValueError("上下文变化")
    with pytest.raises(ValueError, match="上下文"):
        asyncio.run(service.prepare(caller, "nai4", ["hair"], count=1, options=options,
                                    remember=remembered, confirm=invalid, finish=finish))
    remembered.assert_called_once()
    generation.compose.assert_not_called()


@pytest.mark.parametrize("count", [True, 0, 9, "2"])
def test_bad_count_is_rejected_before_sampling(count):
    service, fragments, _, caller, options = setup()
    with pytest.raises(ValueError):
        asyncio.run(service.prepare(caller, "nai4", ["hair"], count=count, options=options,
                                    remember=Mock(), confirm=confirm, finish=finish))
    fragments.prepare.assert_not_called()


def test_wrong_plan_caller_is_rejected_before_remembering():
    service, fragments, _, caller, options = setup()
    plan = fragments.prepare(caller, "nai4", ["hair"])
    fragments.prepare = Mock(return_value=replace(plan, caller=replace(caller, permission_session_id="other")))
    remembered = Mock()
    with pytest.raises(ValueError, match="调用者"):
        asyncio.run(service.prepare(caller, "nai4", ["hair"], count=1, options=options,
                                    remember=remembered, confirm=confirm, finish=finish))
    remembered.assert_not_called()


def test_wrong_finished_count_and_final_identity_change_are_not_returned():
    service, _, _, caller, options = setup()
    async def short(pictures):
        return await finish(pictures[:1])
    with pytest.raises(ValueError, match="不一致"):
        asyncio.run(service.prepare(caller, "nai4", ["hair"], count=2, options=options,
                                    remember=Mock(), confirm=confirm, finish=short))
    checks = []
    async def changed():
        checks.append(1)
        if len(checks) == 2:
            raise ValueError("最终上下文变化")
    with pytest.raises(ValueError, match="最终"):
        asyncio.run(service.prepare(caller, "nai4", ["hair"], count=1, options=options,
                                    remember=Mock(), confirm=changed, finish=finish))
    assert len(checks) == 2


def test_reference_list_is_copied_before_await_and_wrong_model_plan_is_rejected():
    service, fragments, _, caller, options = setup()
    references = ["hair"]
    async def run_sync(function, *args, **kwargs):
        references[0] = "changed"
        assert args[2] == ["hair"]
        return function(*args, **kwargs)
    service.run_sync = run_sync
    asyncio.run(service.prepare(caller, "nai4", references, count=1, options=options,
                                remember=Mock(), confirm=confirm, finish=finish))
    service.run_sync = asyncio.to_thread
    plan = fragments.prepare(caller, "nai4", ["hair"])
    fragments.prepare = Mock(return_value=replace(plan, model="nai5"))
    remembered = Mock()
    with pytest.raises(ValueError, match="计划"):
        asyncio.run(service.prepare(caller, "nai4", ["hair"], count=1, options=options,
                                    remember=remembered, confirm=confirm, finish=finish))
    remembered.assert_not_called()
