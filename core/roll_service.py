"""指定来源重画的准备规则，只冻结参数和原图，不排队或联网。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

from .domain import ImageRequest
from .fragment_selection import FragmentPick, FragmentRule, fragment_picks
from .invocation import CallerIdentity
from .request_application import choose_seed, request_snapshot

MAX_PICTURE_BYTES = 24 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class RollSource:
    owner: str
    kind: str
    identity: str
    request: ImageRequest
    revision: int = 0
    image_data: bytes | None = None
    vibe_data: tuple[bytes, ...] = ()
    director_data: tuple[bytes, ...] = ()
    asset_ids: tuple[str, ...] = ()
    fragments: tuple[FragmentPick, ...] = ()


@dataclass(frozen=True, slots=True)
class RollPlan:
    source: RollSource
    request: ImageRequest
    count: int

    @property
    def provenance(self) -> dict:
        return {
            "kind": self.source.kind, "id": self.source.identity,
            "revision": self.source.revision, "seed": self.source.request.seed,
            "assets": list(self.source.asset_ids),
        }


def roll_record(plan: RollPlan) -> dict:
    request = asdict(plan.request)
    request.pop("reference")
    return {"request": request, "count": plan.count, "source_roll": plan.provenance}


class RollService:
    def __init__(self, read_source: Callable[[CallerIdentity, str, str], RollSource], *,
                 validate_image: Callable[[bytes], object]):
        self.read_source = read_source
        self.validate_image = validate_image

    def prepare(self, caller: CallerIdentity, kind: str, selector: str, *,
                count: int = 1, max_count: int = 8, seed: int = 0) -> RollPlan:
        if not isinstance(caller, CallerIdentity):
            raise ValueError("重画调用者来源无效")
        if not isinstance(kind, str) or kind not in {"gallery", "recipe"}:
            raise ValueError("重画来源需为 gallery 或 recipe")
        if not isinstance(selector, str) or not selector.strip() or len(selector) > 120:
            raise ValueError("重画来源编号或名称需为 1-120 字符")
        if type(max_count) is not int or not 1 <= max_count <= 8:
            raise ValueError("重画张数上限需为 1-8 的整数")
        if type(count) is not int or not 1 <= count <= max_count:
            raise ValueError(f"重画张数需为 1-{max_count} 的整数，本次没有提交")
        seed = choose_seed("random", explicit_seed=seed)
        source = self.read_source(caller, kind, selector)
        if (not isinstance(source, RollSource) or source.owner != caller.owner
                or source.kind != kind or not isinstance(source.identity, str)
                or not source.identity.strip() or len(source.identity) > 120):
            raise ValueError("重画来源归属或编号不一致")
        if type(source.revision) is not int or source.revision < 0:
            raise ValueError("重画来源版本无效")
        if kind == "gallery" and source.identity != selector:
            raise ValueError("图库来源编号不一致")
        request = request_snapshot(source.request)
        if not request.prompt.strip() or len(request.prompt) > 12000:
            raise ValueError("来源画面描述需为 1-12000 字符")
        if (not isinstance(source.director_data, tuple)
                or len(source.director_data) != len(request.director)
                or len(source.vibe_data) != request.vibe_count()
                or bool(source.image_data) != bool(request.reference)):
            raise ValueError("来源图片与绘图用途不一致，不能取消用途后重画")
        if (not isinstance(source.asset_ids, tuple)
                or any(not isinstance(item, str) or not item for item in source.asset_ids)):
            raise ValueError("来源素材编号无效")
        pictures = ((source.image_data,) if source.image_data is not None else ())
        pictures += source.vibe_data
        pictures += source.director_data
        for data in pictures:
            if not isinstance(data, bytes) or not 0 < len(data) <= MAX_PICTURE_BYTES:
                raise ValueError("来源图片内容无效或超过 24 MiB")
            self.validate_image(data)
        if (not isinstance(source.fragments, tuple) or any(
            not isinstance(pick, FragmentPick) or not isinstance(pick.rule, FragmentRule) for pick in source.fragments
        )):
            raise ValueError("来源片段记录无效")
        fragments = fragment_picks(tuple(pick.record() for pick in source.fragments))
        # 原参数、图片和片段选择保留在来源快照，任务只改变本次明确选择的种子。
        frozen = replace(source, request=request, fragments=fragments)
        return RollPlan(frozen, replace(request, seed=seed), count)
