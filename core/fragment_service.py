"""片段准备应用服务；随机源可替换，预览不改变持久位置。"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from .domain import MODELS, family
from .fragment_selection import (
    MAX_CURSOR,
    FragmentExpansion,
    FragmentPick,
    FragmentRule,
    expand_fragments,
)
from .invocation import CallerIdentity


class FragmentConflict(ValueError):
    """准备后片段或位置已变化，未接受该批任务。"""


def _positions(rules, states) -> dict[str, int]:
    if not isinstance(rules, (list, tuple)) or len(rules) > 16 or any(not isinstance(rule, FragmentRule) for rule in rules):
        raise ValueError("片段定义无效")
    if len({rule.id for rule in rules}) != len(rules):
        raise ValueError("片段定义重复")
    if not isinstance(states, tuple) or any(not isinstance(state, FragmentCursor) for state in states):
        raise ValueError("片段原始位置无效")
    by_id = {state.id: state for state in states}
    if len(by_id) != len(states) or set(by_id) != {rule.id for rule in rules if rule.mode == "sequence"}:
        raise ValueError("片段位置与顺序定义不一致")
    return {rule.id: by_id[rule.id].position if by_id[rule.id].fingerprint == rule.fingerprint else 0
            for rule in rules if rule.mode == "sequence"}


@dataclass(frozen=True, slots=True)
class FragmentCursor:
    id: str
    fingerprint: str = ""
    position: int = 0
    version: int = -1

    def __post_init__(self):
        if not isinstance(self.id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", self.id):
            raise ValueError("片段位置编号无效")
        if type(self.position) is not int or not 0 <= self.position <= MAX_CURSOR:
            raise ValueError("片段位置无效")
        if type(self.version) is not int or not -1 <= self.version <= MAX_CURSOR:
            raise ValueError("片段位置版本无效")
        if self.version == -1:
            if self.fingerprint != "" or self.position != 0:
                raise ValueError("未保存的位置必须为空")
        elif not isinstance(self.fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", self.fingerprint):
            raise ValueError("片段位置摘要无效")


@dataclass(frozen=True, slots=True)
class PreparedFragments:
    caller: CallerIdentity
    model: str
    expansion: FragmentExpansion
    cursors: tuple[FragmentCursor, ...] = ()

    def __post_init__(self):
        if not isinstance(self.caller, CallerIdentity) or not isinstance(self.model, str) or self.model not in MODELS:
            raise ValueError("片段准备缺少真实归属或模型")
        if not isinstance(self.expansion, FragmentExpansion):
            raise ValueError("片段展开结果无效")
        pictures = self.expansion.pictures
        if not isinstance(pictures, tuple) or not 1 <= len(pictures) <= 8 or any(
            not isinstance(picture, tuple) or any(
                not isinstance(pick, FragmentPick) or not isinstance(pick.rule, FragmentRule) for pick in picture
            )
            for picture in pictures
        ):
            raise ValueError("片段逐图结果无效")
        rules = tuple(pick.rule for pick in pictures[0])
        positions = _positions(rules, self.cursors)
        indices = iter(pick.choice_index for picture in pictures for pick in picture if pick.rule.mode == "random")
        expected = expand_fragments(rules, positions, count=len(pictures), choose_index=lambda size: next(indices, None))
        if expected != self.expansion:
            raise ValueError("片段快照与原始定义或顺序位置不一致")

    def record(self, picture: int) -> list[dict]:
        return self.expansion.record(picture)


def validate_fragment_jobs(plan: PreparedFragments, jobs: list[dict]) -> None:
    if not isinstance(plan, PreparedFragments) or not isinstance(jobs, list) or len(jobs) != len(plan.expansion.pictures):
        raise ValueError("片段准备与入队张数不一致")
    for index, job in enumerate(jobs):
        if not isinstance(job, dict):
            raise ValueError("片段任务格式无效")
        request = job.get("request")
        if (job.get("owner") != plan.caller.owner or job.get("sid") != plan.caller.permission_sid
                or not isinstance(request, dict) or not isinstance(request.get("model"), str)
                or family(request["model"]) != plan.model
                or job.get("fragment_expansion") != plan.record(index)):
            raise ValueError("片段准备与实际用户、模型或任务快照不一致")


class FragmentStore(Protocol):
    """只读取准备所需片段与实际用户位置，接收由存储事务完成。"""

    def load_rules(self, model: str, references: list[str] | None) -> Sequence[FragmentRule]: ...

    def load_cursors(self, caller: CallerIdentity, rules: Sequence[FragmentRule]) -> tuple[FragmentCursor, ...]: ...


class FragmentService:
    def __init__(self, store: FragmentStore, *, choose_index: Callable[[int], int]):
        self.store = store
        self.choose_index = choose_index

    def prepare(self, caller: CallerIdentity, model: str, references: list[str] | None, *, count: int = 1) -> PreparedFragments:
        if not isinstance(caller, CallerIdentity):
            raise ValueError("缺少真实片段调用者")
        if not isinstance(model, str):
            raise ValueError("片段模型无效")
        model = family(model)
        if model not in MODELS or type(count) is not int or not 1 <= count <= 8:
            raise ValueError("片段模型或张数无效")
        rules = tuple(self.store.load_rules(model, references))
        states = self.store.load_cursors(caller, rules)
        positions = _positions(rules, states)
        expansion = expand_fragments(rules, positions, count=count, choose_index=self.choose_index)
        return PreparedFragments(caller, model, expansion, states)
