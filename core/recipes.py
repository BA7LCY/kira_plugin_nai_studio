"""完整方案保存不可变参数、图片用途和种子策略，不保存调用凭据。"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

from .assets import valid_identity, valid_owner, valid_revision, valid_timestamp
from .domain import MAX_DIRECTOR_REFERENCES, ImageRequest
from .request_application import choose_seed, request_snapshot

MAX_RECIPE_BYTES = 1024 * 1024


class RecipeMissing(ValueError):
    """方案不存在或不属于当前调用者。"""


@dataclass(frozen=True, slots=True)
class RecipeInputs:
    image: str = ""
    vibe: str = ""
    director: tuple[str, ...] = ()

    def __post_init__(self):
        for identity in (self.image, self.vibe):
            if not isinstance(identity, str):
                raise ValueError("方案图片编号需为文本")
            if identity:
                valid_identity(identity)
        if not isinstance(self.director, (tuple, list)) or len(self.director) > MAX_DIRECTOR_REFERENCES:
            raise ValueError(f"方案人物图片最多 {MAX_DIRECTOR_REFERENCES} 项")
        identities = tuple(valid_identity(identity) for identity in self.director)
        if len(identities) != len(set(identities)):
            raise ValueError("方案人物图片编号不能重复")
        if sum(bool(value) for value in (self.image, self.vibe, identities)) > 1:
            raise ValueError("同一方案只能选择一种图片输入方式")
        object.__setattr__(self, "director", identities)

    @property
    def identities(self) -> tuple[str, ...]:
        return ((self.image,) if self.image else ()) + ((self.vibe,) if self.vibe else ()) + self.director


@dataclass(frozen=True, slots=True)
class CreationRecipe:
    id: str
    owner: str
    name: str
    request: ImageRequest
    inputs: RecipeInputs = RecipeInputs()
    seed_policy: str = "random"
    description: str = ""
    favorite: bool = False
    tags: tuple[str, ...] = ()
    revision: int = 0
    created_at: float = 0.0
    updated_at: float = 0.0
    schema_version: int = 1

    def __post_init__(self):
        valid_identity(self.id)
        valid_owner(self.owner)
        valid_revision(self.revision)
        if not isinstance(self.name, str) or not self.name.strip() or len(self.name.strip()) > 120:
            raise ValueError("方案名称应为 1-120 字符")
        object.__setattr__(self, "name", self.name.strip())
        if not isinstance(self.description, str) or len(self.description) > 4000:
            raise ValueError("方案说明最多 4000 字符")
        if type(self.favorite) is not bool:
            raise ValueError("方案收藏标记需为布尔值")
        if not isinstance(self.tags, (tuple, list)) or len(self.tags) > 32:
            raise ValueError("方案标签最多 32 项")
        if any(not isinstance(tag, str) or not tag.strip() or len(tag.strip()) > 40 for tag in self.tags):
            raise ValueError("方案标签应为 1-40 字符")
        object.__setattr__(self, "tags", tuple(dict.fromkeys(tag.strip() for tag in self.tags)))
        if not isinstance(self.inputs, RecipeInputs):
            raise ValueError("方案图片用途无效")
        raw = asdict(self.request) if isinstance(self.request, ImageRequest) else self.request
        if not isinstance(raw, Mapping):
            raise ValueError("方案需包含有效绘图参数")
        if raw.get("reference"):
            raise ValueError("方案只能保存已核验素材编号，不能保存原图地址")
        centers = raw.get("character_centers", ())
        directors = raw.get("director", ())
        if not isinstance(centers, (list, tuple)) or len(centers) > 22:
            raise ValueError("方案角色位置最多 22 项")
        if not isinstance(directors, (list, tuple)) or len(directors) > MAX_DIRECTOR_REFERENCES:
            raise ValueError(f"方案人物参数最多 {MAX_DIRECTOR_REFERENCES} 项")
        request = request_snapshot(raw)
        if request.vibe != bool(self.inputs.vibe) or len(request.director) != len(self.inputs.director):
            raise ValueError(
                "方案图片编号与风格或人物参数不一致："
                f"参数里风格参考{'要' if request.vibe else '不要'}、人物参考 {len(request.director)} 条，"
                f"素材里风格参考{'有' if self.inputs.vibe else '没有'}、人物素材 {len(self.inputs.director)} 条；"
                "两边数量要一样，人物素材按人物参考的顺序填"
            )
        object.__setattr__(self, "request", request)
        choose_seed(self.seed_policy, request.seed)
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("方案格式版本不受支持")
        valid_timestamp(self.created_at)
        valid_timestamp(self.updated_at)
        if len(json.dumps(recipe_record(self), ensure_ascii=False).encode("utf-8")) > MAX_RECIPE_BYTES:
            raise ValueError("单个方案超过 1 MB")


def recipe_record(recipe: CreationRecipe) -> dict:
    """公开记录不包含归属、内部图片地址或连接设置。"""
    record = asdict(recipe)
    record.pop("owner")
    record["request"].pop("reference")
    record["kind"] = "recipe"
    return record


def parse_recipe_inputs(value: Mapping | RecipeInputs) -> RecipeInputs:
    """图片用途只接受已保存编号，未知字段不忽略。"""
    if isinstance(value, RecipeInputs):
        return value
    if not isinstance(value, Mapping) or set(value) - {"image", "vibe", "director"}:
        raise ValueError("方案图片用途无效")
    return RecipeInputs(**value)


def recipe_from_record(owner: str, value: Mapping) -> CreationRecipe:
    """存储和导入共用严格解析，归属只由外部调用边界指定。"""
    if not isinstance(value, Mapping):
        raise ValueError("方案需为对象")
    allowed = set(CreationRecipe.__dataclass_fields__) - {"owner"}
    if set(value) - allowed - {"kind"} or value.get("kind", "recipe") != "recipe":
        raise ValueError("方案含未知字段或类型无效")
    data = dict(value)
    data.pop("kind", None)
    raw_inputs = data.get("inputs", {})
    if not isinstance(raw_inputs, Mapping) or set(raw_inputs) - {"image", "vibe", "director"}:
        raise ValueError("方案图片用途无效")
    data["inputs"] = RecipeInputs(**raw_inputs)
    try:
        return CreationRecipe(owner=owner, **data)
    except TypeError as exc:
        raise ValueError("方案缺少必要字段") from exc
