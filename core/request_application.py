"""选择性套用的纯业务规则，不读取框架、存储、配置或网络。"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass

from .domain import MAX_DIRECTOR_REFERENCES, ImageRequest, bounded, model_id, supports

REQUEST_FIELDS = frozenset(ImageRequest.__dataclass_fields__)
# 素材归属和可用性必须由应用服务核验，不能从图片元数据猜出这些引用。
REFERENCE_FIELDS = frozenset({"reference", "vibe", "director"})
PROMPT_FIELDS = frozenset(
    {"prompt", "negative_prompt", "uc_preset", "negative_from_preset", "character_centers"}
)
SOURCE_FIELDS = REQUEST_FIELDS - REFERENCE_FIELDS
PARAMETER_FIELDS = SOURCE_FIELDS - PROMPT_FIELDS
_UNSET = object()


@dataclass(frozen=True, slots=True)
class RequestApplication:
    request: ImageRequest
    applied_fields: tuple[str, ...]
    missing_fields: tuple[str, ...]
    field_sources: tuple[tuple[str, str], ...]


def selection_fields(mode: str, selected_fields: Iterable[str] = ()) -> frozenset[str]:
    """自选只接受明确的可套用字段，未知字段或素材字段不降级为全选。"""
    if not isinstance(mode, str):
        raise ValueError("套用方式需为 all、prompts、parameters 或 custom")
    groups = {"all": SOURCE_FIELDS, "prompts": PROMPT_FIELDS, "parameters": PARAMETER_FIELDS}
    if mode in groups:
        return groups[mode]
    if mode != "custom":
        raise ValueError("套用方式需为 all、prompts、parameters 或 custom")
    if isinstance(selected_fields, (str, bytes, Mapping)):
        raise ValueError("自选字段需为字段名列表")
    try:
        chosen = tuple(selected_fields)
    except TypeError as exc:
        raise ValueError("自选字段需为字段名列表") from exc
    if not chosen or any(not isinstance(item, str) or item not in SOURCE_FIELDS for item in chosen):
        raise ValueError("自选字段为空或含未知字段；素材引用需单独核验")
    return frozenset(chosen)


def choose_seed(policy: str, source_seed=None, *, explicit_seed=_UNSET) -> int:
    """零表示随机；固定策略必须有已知的非零种子。"""
    if not isinstance(policy, str) or policy not in {"random", "fixed"}:
        raise ValueError("种子策略需为 random 或 fixed")
    if explicit_seed is not _UNSET:
        return bounded(explicit_seed, "种子", 0, 4294967295, integer=True)
    if policy == "random":
        return 0
    return bounded(source_seed, "固定种子", 1, 4294967295, integer=True)


def _values(value, label: str, *, strict: bool) -> dict:
    if isinstance(value, ImageRequest):
        return asdict(value)
    if not isinstance(value, Mapping):
        raise ValueError(f"{label}需为绘图参数对象")
    if strict and any(key not in REQUEST_FIELDS for key in value):
        raise ValueError(f"{label}含未知绘图字段")
    return {key: copy.deepcopy(item) for key, item in value.items() if key in REQUEST_FIELDS}


def _request(values: dict) -> ImageRequest:
    # 合并后先校验文本类型，再复用现有参数范围校验。
    text_fields = (
        "model", "prompt", "negative_prompt", "uc_preset", "sampler", "noise_schedule",
        "quality", "reference",
    )
    for key in text_fields:
        if key in values and not isinstance(values[key], str):
            raise ValueError(f"{key}需为文本")
    if "model" in values:
        values["model"] = model_id(values["model"])
    try:
        request = ImageRequest(**values)
    except (TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("绘图参数缺少必要内容或格式无效") from exc
    # 套用模型不能静默取消原有图片输入或特殊功能。
    for enabled, feature, label in (
        (request.vibe, "vibe", "风格参考"),
        (bool(request.director), "director", "精确参考"),
        (request.variety_plus, "variety_plus", "Variety+"),
    ):
        if enabled and not supports(request.model, feature):
            raise ValueError(f"模型不支持当前{label}，请明确取消该功能或更换模型")
    return request


DIRECTOR_ITEM_FIELDS = ("description", "strength", "info", "kind", "prefer_same_outfit", "fidelity")


class RequestFieldError(ValueError):
    """参数用了不认识的字段；附带可直接照着改的字段清单。"""

    def __init__(self, message: str, facts: dict):
        super().__init__(message)
        self.facts = dict(facts)


def request_snapshot(value: Mapping | ImageRequest) -> ImageRequest:
    """严格校验并复制请求，不接受身份、连接或未知字段。"""
    values = _values(value, "绘图快照", strict=True)
    directors = values.get("director", ())
    if not isinstance(directors, (list, tuple)) or len(directors) > MAX_DIRECTOR_REFERENCES:
        raise ValueError(f"绘图快照人物参数最多 {MAX_DIRECTOR_REFERENCES} 项")
    for item in directors:
        if not isinstance(item, Mapping):
            continue
        extra = sorted(set(item) - set(DIRECTOR_ITEM_FIELDS))
        if extra:
            raise RequestFieldError(
                "绘图快照人物参数含未知字段或文本无效",
                {
                    "原因码": "unknown_field",
                    "字段": extra,
                    "允许": list(DIRECTOR_ITEM_FIELDS),
                    "相关输入": "inputs.director",
                },
            )
        if "description" in item and not isinstance(item["description"], str):
            raise ValueError("绘图快照人物参数含未知字段或文本无效")
    centers = values.get("character_centers", ())
    if not isinstance(centers, (list, tuple)) or len(centers) > 22:
        raise ValueError("绘图快照角色位置最多 22 项")
    return _request(values)


def apply_request_source(
    base: Mapping | ImageRequest,
    source: Mapping | ImageRequest,
    *,
    mode: str = "all",
    selected_fields: Iterable[str] = (),
    explicit: Mapping | None = None,
    seed_policy: str | None = None,
) -> RequestApplication:
    """明确输入 > 选中来源 > 当前草稿/缺省；保留来源缺失与实际字段来源。"""
    selected = selection_fields(mode, selected_fields)
    values = _values(base, "当前草稿", strict=True)
    incoming = _values(source, "套用来源", strict=False)
    overrides = _values({} if explicit is None else explicit, "明确输入", strict=True)
    origins = {key: "current" for key in values}
    applied = set()
    missing = set()
    for key in selected:
        if key not in incoming or incoming[key] is None:
            missing.add(key)
            continue
        values[key] = incoming[key]
        origins[key] = "source"
        applied.add(key)
    # 不能按“是否等于默认值”猜测是否明确输入，0/False/空负面词同样是明确选择。
    for key, value in overrides.items():
        values[key] = value
        origins[key] = "explicit"
        applied.discard(key)
    if seed_policy is not None:
        if "seed" not in selected:
            raise ValueError("未选择种子字段，不能应用种子策略")
        values["seed"] = choose_seed(
            seed_policy, incoming.get("seed"), explicit_seed=overrides.get("seed", _UNSET)
        )
        origins["seed"] = "explicit" if "seed" in overrides else "seed_policy"
        applied.discard("seed")
    request = _request(values)
    # 缺省补全不是“图片已知参数”，仍在 missing_fields 中标明来源未知。
    for key in REQUEST_FIELDS - origins.keys():
        origins[key] = "default"
    return RequestApplication(
        request=request,
        applied_fields=tuple(sorted(applied)),
        missing_fields=tuple(sorted(missing)),
        field_sources=tuple(sorted(origins.items())),
    )
