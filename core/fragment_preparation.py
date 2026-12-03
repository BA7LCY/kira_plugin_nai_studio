"""共享逐图片段准备；来源复核与图片操作由入口注入，不接收入队。"""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass, replace

from .domain import family
from .fragment_generation import compose_fragment_batch
from .fragment_image_application import FragmentImageBatch
from .fragment_service import FragmentService, PreparedFragments
from .generation_application import ComposedGeneration, GenerationApplication
from .invocation import CallerIdentity


@dataclass(frozen=True, slots=True)
class FragmentPreparation:
    plan: PreparedFragments
    batch: FragmentImageBatch

    def __post_init__(self):
        if (not isinstance(self.plan, PreparedFragments) or not isinstance(self.batch, FragmentImageBatch)
                or len(self.plan.expansion.pictures) != len(self.batch.pictures)
                or any(family(item.request.model) != self.plan.model for item in self.batch.pictures)):
            raise ValueError("片段准备和逐图结果不一致")


class FragmentPreparationService:
    def __init__(self, fragments: FragmentService, generation: GenerationApplication, *, run_sync=asyncio.to_thread):
        self.fragments = fragments
        self.generation = generation
        self.run_sync = run_sync

    async def prepare(self, caller: CallerIdentity, model: str, references: list[str] | None, *, count: int,
                      options: Mapping, remember: Callable[[PreparedFragments], None],
                      confirm: Callable[[], Awaitable[None]],
                      finish: Callable[[tuple[ComposedGeneration, ...]], Awaitable[FragmentImageBatch]]) -> FragmentPreparation:
        if (not isinstance(caller, CallerIdentity) or not isinstance(model, str) or not isinstance(options, Mapping)
                or type(count) is not int or not 1 <= count <= 8
                or options.get("model") != family(model)
                or not all(callable(value) for value in (remember, confirm, finish))):
            raise ValueError("片段准备缺少实际调用者、模型或操作边界")
        snapshot = copy.deepcopy(dict(options))
        references = copy.deepcopy(references)
        plan = await self.run_sync(self.fragments.prepare, caller, model, references, count=count)
        if (not isinstance(plan, PreparedFragments) or plan.caller != caller or plan.model != family(model)
                or len(plan.expansion.pictures) != count):
            raise ValueError("片段计划与实际调用者或张数不一致")
        # 在参数和图片校验前保留已抽结果，失败不能隐式换候选。
        remember(plan)
        await confirm()
        pictures = compose_fragment_batch(plan, self.generation.compose, snapshot)
        batch = await finish(pictures)
        result = FragmentPreparation(plan, batch)
        await confirm()
        return result


def preparation_record(value: FragmentPreparation) -> dict:
    if not isinstance(value, FragmentPreparation):
        raise ValueError("片段准备结果无效")
    pictures = []
    for index, item in enumerate(value.batch.pictures):
        request = replace(item.request, seed=(item.request.seed + index) % 4294967296) if item.request.seed else item.request
        record = asdict(request)
        record.pop("reference", None)
        pictures.append({"request": record, "fragments": value.plan.record(index), "note": value.batch.notes[index]})
    return {"count": len(pictures), "pictures": pictures}
