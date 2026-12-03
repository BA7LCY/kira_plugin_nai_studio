"""方案应用服务共用严格校验与素材读取，不提交任务或访问网络。"""

from __future__ import annotations

import copy
import hashlib
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace
from typing import Protocol

from .asset_service import AssetService
from .assets import CreationConflict, ImageAsset, valid_identity, valid_revision
from .domain import DirectorReference, ImageRequest
from .invocation import CallerIdentity
from .recipes import CreationRecipe, RecipeInputs, RecipeMissing, recipe_record
from .request_application import (
    RequestApplication,
    apply_request_source,
    request_snapshot,
    selection_fields,
)


class RecipeStore(Protocol):
    def get_recipe(self, owner: str, identity: str) -> CreationRecipe | None: ...

    def resolve_recipe(self, owner: str, selector: str) -> CreationRecipe | None: ...

    def page_recipes(self, owner: str, *, query: str = "", offset: int = 0, limit: int = 40) -> dict: ...

    def save_recipe(self, recipe: CreationRecipe, *, expected_revision: int,
                    expected_assets: tuple[tuple[str, int], ...] = ()) -> CreationRecipe: ...

    def delete_recipe(self, owner: str, identity: str, *, expected_revision: int) -> bool: ...


@dataclass(frozen=True, slots=True)
class AppliedRecipe:
    application: RequestApplication
    recipe_id: str
    recipe_revision: int
    inputs: RecipeInputs
    input_source: str
    assets: tuple[ImageAsset, ...]
    image_data: bytes | None = None
    vibe_data: bytes | None = None
    director_data: tuple[bytes, ...] = ()

    @property
    def request(self) -> ImageRequest:
        return self.application.request


def application_record(value: AppliedRecipe) -> dict:
    """公开准备结果只含参数、编号和字段来源，不含原图或内部地址。"""
    request = asdict(value.request)
    request.pop("reference")
    return {
        "request": request, "recipe_id": value.recipe_id, "recipe_revision": value.recipe_revision,
        "inputs": asdict(value.inputs), "input_source": value.input_source,
        "applied_fields": list(value.application.applied_fields),
        "missing_fields": list(value.application.missing_fields),
        "field_sources": dict(value.application.field_sources),
    }


class RecipeService:
    def __init__(self, store: RecipeStore, assets: AssetService, *, identity_factory: Callable[[], str] = lambda: uuid.uuid4().hex):
        self.store = store
        self.assets = assets
        self.identity_factory = identity_factory

    @staticmethod
    def _owner(caller):
        if not isinstance(caller, CallerIdentity):
            raise ValueError("方案调用者来源无效")
        return caller.owner

    @staticmethod
    def _owned(recipe, owner, identity=None):
        if recipe is not None and (not isinstance(recipe, CreationRecipe) or recipe.owner != owner
                                   or (identity is not None and recipe.id != identity)):
            raise ValueError("方案存储归属不一致")
        return recipe

    def _pictures(self, caller, inputs):
        if not isinstance(inputs, RecipeInputs):
            raise ValueError("方案图片用途无效")
        owner = self._owner(caller)
        pictures = []
        for identity in inputs.identities:
            asset, data = self.assets.read_image(caller, identity)
            if not isinstance(asset, ImageAsset) or asset.owner != owner or asset.id != identity:
                raise ValueError("方案素材存储归属不一致")
            if not isinstance(data, bytes) or len(data) != asset.byte_size or hashlib.sha256(data).hexdigest() != asset.image_digest:
                raise ValueError("方案素材图片内容不一致")
            pictures.append((asset, data))
        return tuple(pictures)

    def save(self, caller: CallerIdentity, name: str, request: Mapping | ImageRequest, *,
             identity: str | None = None, expected_revision: int = 0, inputs: RecipeInputs = RecipeInputs(),
             seed_policy: str = "random", description: str = "", favorite: bool = False,
             tags: tuple[str, ...] = ()) -> CreationRecipe:
        owner = self._owner(caller)
        valid_revision(expected_revision)
        if not isinstance(inputs, RecipeInputs):
            raise ValueError("方案图片用途无效")
        if identity is not None:
            valid_identity(identity)
            previous = self._owned(self.store.get_recipe(owner, identity), owner, identity)
            if (previous.revision if previous else 0) != expected_revision:
                raise CreationConflict("方案已更新，请重新加载后保存")
        elif expected_revision != 0:
            raise CreationConflict("新方案的初始版本应为 0")
        request = request_snapshot(request)
        if request.reference and not inputs.image:
            raise ValueError("来源有图片输入，请明确选择已保存的素材")
        # 磁盘位置不进入方案；图片编号由本次明确选择并单独核验。
        recipe = CreationRecipe(identity if identity is not None else self.identity_factory(), owner, name,
                                replace(request, reference=""), inputs=inputs, seed_policy=seed_policy,
                                description=description, favorite=favorite, tags=tags)
        pictures = self._pictures(caller, inputs)
        versions = tuple((asset.id, asset.revision) for asset, _ in pictures)
        return self.store.save_recipe(recipe, expected_revision=expected_revision, expected_assets=versions)

    def get(self, caller: CallerIdentity, identity: str) -> CreationRecipe:
        owner = self._owner(caller)
        recipe = self._owned(self.store.get_recipe(owner, identity), owner, identity)
        if recipe is None:
            raise RecipeMissing("方案不存在或不属于当前用户")
        return recipe

    def resolve(self, caller: CallerIdentity, selector: str) -> CreationRecipe:
        owner = self._owner(caller)
        recipe = self._owned(self.store.resolve_recipe(owner, selector), owner)
        if recipe is None:
            raise RecipeMissing("方案不存在或不属于当前用户")
        return recipe

    def page(self, caller: CallerIdentity, *, query: str = "", offset: int = 0, limit: int = 40) -> dict:
        owner = self._owner(caller)
        page = self.store.page_recipes(owner, query=query, offset=offset, limit=limit)
        return {**page, "items": [recipe_record(self._owned(recipe, owner)) for recipe in page["items"]]}

    def delete(self, caller: CallerIdentity, identity: str, *, expected_revision: int) -> bool:
        return self.store.delete_recipe(self._owner(caller), identity, expected_revision=expected_revision)

    def apply(self, caller: CallerIdentity, selector: str, base: Mapping | ImageRequest | None = None, *,
              mode: str = "all", selected_fields=(), explicit: Mapping | None = None,
              current_inputs: RecipeInputs = RecipeInputs(), inputs: RecipeInputs | None = None,
              apply_inputs: bool | None = None, _preserve_seed: bool = False) -> AppliedRecipe:
        recipe = self.resolve(caller, selector)
        if type(_preserve_seed) is not bool:
            raise ValueError("保留来源种子标记需为布尔值")
        fields = selection_fields(mode, selected_fields)
        if apply_inputs is None:
            apply_inputs = mode == "all"
        if type(apply_inputs) is not bool:
            raise ValueError("套用图片标记需为布尔值")
        if explicit is not None and (not isinstance(explicit, Mapping) or set(explicit) & {"reference", "vibe", "director"}):
            raise ValueError("明确图片输入需使用已保存的素材编号")
        if inputs is not None:
            selected, origin = inputs, "explicit_inputs"
        elif apply_inputs:
            selected, origin = recipe.inputs, "recipe_inputs"
        else:
            selected, origin = current_inputs, "current_inputs"
        if not isinstance(selected, RecipeInputs):
            raise ValueError("方案图片用途无效")
        if base is None:
            values = {"model": recipe.request.model, "prompt": recipe.request.prompt}
        elif isinstance(base, ImageRequest):
            values = asdict(base)
        elif isinstance(base, Mapping):
            values = copy.deepcopy(dict(base))
        else:
            raise ValueError("当前草稿需为绘图参数对象")
        if values.get("reference"):
            raise ValueError("当前图片需用已保存素材编号，不能直接指定磁盘引用")
        old_directors = values.get("director", ())
        old_vibe = values.get("vibe", False)
        if origin == "current_inputs" and (old_vibe != bool(selected.vibe) or bool(old_directors) != bool(selected.director)):
            raise ValueError("当前草稿图片标记与素材编号不一致")
        values.update(reference="", vibe=False, director=())
        incoming = asdict(recipe.request)
        application = apply_request_source(values, incoming, mode=mode, selected_fields=tuple(sorted(fields)),
                                           explicit=explicit, seed_policy=recipe.seed_policy if "seed" in fields and not _preserve_seed else None)
        pictures = self._pictures(caller, selected)
        settings = recipe.request.director if origin == "recipe_inputs" else old_directors
        if selected.director:
            if not settings:
                settings = tuple(DirectorReference() for _ in selected.director)
            if not isinstance(settings, (list, tuple)) or len(settings) != len(selected.director):
                raise ValueError("人物图片数量与参数不一致")
        else:
            settings = ()
        request = request_snapshot(replace(application.request,
                                          reference=pictures[0][0].image_reference if selected.image else "",
                                          vibe=bool(selected.vibe), director=settings))
        sources = dict(application.field_sources)
        sources.update(reference=origin, vibe=origin, director=origin)
        application = replace(application, request=request, field_sources=tuple(sorted(sources.items())))
        # 输出只含本次不可变快照，后续编辑不会回写已经准备好的参数或图片。
        return AppliedRecipe(application, recipe.id, recipe.revision, selected, origin,
                             tuple(asset for asset, _ in pictures),
                             image_data=pictures[0][1] if selected.image else None,
                             vibe_data=pictures[0][1] if selected.vibe else None,
                             director_data=tuple(data for _, data in pictures) if selected.director else ())
