"""片段选择的纯规则；只准备不可变结果，不写游标或接收入队。"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

MODES = frozenset({"fixed", "sequence", "random", "locked"})
MAX_CHOICES = 64
MAX_CHOICE_BYTES = 64 * 1024
MAX_CURSOR = 2**63 - 1


@dataclass(frozen=True, slots=True)
class FragmentRule:
    id: str
    prompt: str
    mode: str = "fixed"
    choices: tuple[str, ...] = ()
    locked_index: int | None = None

    def __post_init__(self):
        if not isinstance(self.id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", self.id):
            raise ValueError("片段编号无效")
        if not isinstance(self.prompt, str) or not self.prompt.strip() or len(self.prompt) > 16000:
            raise ValueError("片段原文应为1-16000字符")
        if not isinstance(self.mode, str) or self.mode not in MODES:
            raise ValueError("片段模式应为fixed、sequence、random或locked")
        if not isinstance(self.choices, tuple) or len(self.choices) > MAX_CHOICES:
            raise ValueError("候选片段应为最多64项的列表")
        if any(not isinstance(text, str) or not text.strip() or len(text) > 16000 for text in self.choices):
            raise ValueError("每个候选片段应为1-16000字符")
        if self.mode != "fixed" and not self.choices:
            raise ValueError("该片段模式需要候选文字")
        try:
            self.prompt.encode("utf-8")
            size = sum(len(text.encode("utf-8")) for text in self.choices)
        except UnicodeError as exc:
            raise ValueError("片段文字编码无效") from exc
        if size > MAX_CHOICE_BYTES:
            raise ValueError("候选文字合计不能超过64KiB")
        if self.locked_index is not None and (
            type(self.locked_index) is not int or not 0 <= self.locked_index < len(self.choices)
        ):
            raise ValueError("锁定位置不在候选范围内")
        if self.mode == "locked" and self.locked_index is None:
            raise ValueError("锁定模式需要明确的候选位置")

    @classmethod
    def parse(cls, identity: str, prompt: str, value: Mapping | None = None) -> FragmentRule:
        if value is None:
            return cls(identity, prompt)
        if not isinstance(value, Mapping) or set(value) - {"mode", "choices", "locked_index"}:
            raise ValueError("片段选择设置无效")
        choices = value.get("choices", ())
        if not isinstance(choices, (list, tuple)):
            raise ValueError("候选片段必须为列表")
        return cls(identity, prompt, value.get("mode", "fixed"), tuple(choices), value.get("locked_index"))

    def record(self) -> dict:
        return {"id": self.id, "prompt": self.prompt, "mode": self.mode,
                "choices": list(self.choices), "locked_index": self.locked_index}

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(self.record(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class FragmentPick:
    rule: FragmentRule
    expanded: str
    choice_index: int | None
    position: int | None

    def record(self) -> dict:
        return {"original": self.rule.record(), "expanded": self.expanded,
                "choice_index": self.choice_index, "position": self.position,
                "fingerprint": self.rule.fingerprint}


def fragment_picks(values) -> tuple[FragmentPick, ...]:
    """只恢复已存原定义和实际选择，不读取位置或重新抽样。"""
    if not isinstance(values, (list, tuple)) or len(values) > 16:
        raise ValueError("原始片段记录需为最多16项的列表")
    result = []
    for value in values:
        if not isinstance(value, Mapping) or set(value) != {"original", "expanded", "choice_index", "position", "fingerprint"}:
            raise ValueError("原始片段选择记录无效")
        original = value["original"]
        if not isinstance(original, Mapping) or set(original) != {"id", "prompt", "mode", "choices", "locked_index"}:
            raise ValueError("原始片段定义无效")
        rule = FragmentRule.parse(original["id"], original["prompt"], {
            "mode": original["mode"], "choices": original["choices"], "locked_index": original["locked_index"],
        })
        index, position = value["choice_index"], value["position"]
        if rule.mode == "fixed":
            if index is not None or position is not None:
                raise ValueError("固定片段不能带抽样位置")
        else:
            if type(index) is not int or not 0 <= index < len(rule.choices):
                raise ValueError("片段原始候选位置无效")
            if rule.mode == "sequence":
                if type(position) is not int or not 0 <= position <= MAX_CURSOR or index != position % len(rule.choices):
                    raise ValueError("片段原始顺序位置无效")
            elif position is not None or (rule.mode == "locked" and index != rule.locked_index):
                raise ValueError("片段原始锁定或随机位置无效")
        expanded = rule.prompt if index is None else rule.choices[index]
        if value["expanded"] != expanded or value["fingerprint"] != rule.fingerprint:
            raise ValueError("片段原始定义、实际文字与摘要不一致")
        result.append(FragmentPick(rule, expanded, index, position))
    if len({pick.rule.id for pick in result}) != len(result):
        raise ValueError("原始片段记录重复")
    return tuple(result)


@dataclass(frozen=True, slots=True)
class FragmentExpansion:
    pictures: tuple[tuple[FragmentPick, ...], ...]
    before: tuple[tuple[str, int, str], ...]
    after: tuple[tuple[str, int, str], ...]

    def record(self, picture: int) -> list[dict]:
        if type(picture) is not int or not 0 <= picture < len(self.pictures):
            raise ValueError("图片位置无效")
        return [pick.record() for pick in self.pictures[picture]]


def expand_fragments(
    rules: Sequence[FragmentRule], positions: Mapping[str, int], *, count: int = 1,
    choose_index: Callable[[int], int],
) -> FragmentExpansion:
    if not isinstance(rules, (list, tuple)) or len(rules) > 16 or any(not isinstance(rule, FragmentRule) for rule in rules):
        raise ValueError("需要最多16项已校验的片段")
    if len({rule.id for rule in rules}) != len(rules):
        raise ValueError("不能重复展开同一片段")
    if not isinstance(positions, Mapping) or type(count) is not int or not 1 <= count <= 8:
        raise ValueError("片段展开张数应为1-8")
    if not callable(choose_index):
        raise ValueError("缺少可用随机源")
    cursors = {}
    for rule in rules:
        if rule.mode == "sequence":
            cursor = positions.get(rule.id, 0)
            if type(cursor) is not int or not 0 <= cursor <= MAX_CURSOR - count:
                raise ValueError("片段顺序位置无效或已达上限")
            cursors[rule.id] = cursor
    # 先核全部顺序位置，再取随机值；本函数从不改动传入的游标。
    before = tuple((rule.id, cursors[rule.id], rule.fingerprint) for rule in rules if rule.mode == "sequence")
    pictures = []
    for _ in range(count):
        picks = []
        for rule in rules:
            index = None
            position = None
            if rule.mode == "sequence":
                position = cursors[rule.id]
                index = position % len(rule.choices)
                cursors[rule.id] += 1
            elif rule.mode == "random":
                index = choose_index(len(rule.choices))
                if type(index) is not int or not 0 <= index < len(rule.choices):
                    raise ValueError("随机源返回了无效的候选位置")
            elif rule.mode == "locked":
                index = rule.locked_index
            expanded = rule.prompt if index is None else rule.choices[index]
            picks.append(FragmentPick(rule, expanded, index, position))
        pictures.append(tuple(picks))
    after = tuple((rule.id, cursors[rule.id], rule.fingerprint) for rule in rules if rule.mode == "sequence")
    return FragmentExpansion(tuple(pictures), before, after)
