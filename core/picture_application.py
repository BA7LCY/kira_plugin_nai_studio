"""图片来源只提供已有参数；素材编号和用户归属由应用服务核验。"""

from __future__ import annotations

import copy
import hashlib
import json
import struct
import zlib
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace

from . import metadata
from .asset_service import AssetService
from .assets import ImageAsset
from .domain import (
    MAX_CHARACTERS,
    UC_PRESETS,
    ImageRequest,
    bounded,
    family,
    split_character_negative,
    split_characters,
)
from .invocation import CallerIdentity
from .recipes import RecipeInputs
from .request_application import (
    SOURCE_FIELDS,
    RequestApplication,
    apply_request_source,
    request_snapshot,
)

MAX_PICTURE_BYTES = 24 * 1024 * 1024


def _caption_fields(raw: dict, key: str) -> tuple[str, list[tuple[str, tuple | None]]] | None:
    if key not in raw:
        return None
    block = raw[key]
    caption = block.get("caption") if isinstance(block, dict) else None
    if not isinstance(caption, dict) or not isinstance(caption.get("base_caption"), str):
        raise ValueError("图片角色信息缺少画面描述，不能完整套用")
    characters = caption.get("char_captions", [])
    if not isinstance(characters, list) or len(characters) > max(MAX_CHARACTERS.values()):
        raise ValueError("图片角色列表无效，不能完整套用")
    result = []
    for character in characters:
        if not isinstance(character, dict) or not isinstance(character.get("char_caption"), str):
            raise ValueError("图片角色描述无效，不能完整套用")
        centers = character.get("centers", [])
        if not isinstance(centers, list) or len(centers) > 1:
            raise ValueError("图片含无法恢复的多中心角色位置，不能完整套用")
        center = None
        if centers:
            position = centers[0]
            if not isinstance(position, dict) or "x" not in position or "y" not in position:
                raise ValueError("图片角色位置不完整，不能完整套用")
            center = (bounded(position["x"], "角色横坐标", 0, 1),
                      bounded(position["y"], "角色纵坐标", 0, 1))
        result.append((character["char_caption"], center))
    return caption["base_caption"], result


def _structured_prompt_fields(raw: dict) -> dict:
    positive = _caption_fields(raw, "v4_prompt")
    negative = _caption_fields(raw, "v4_negative_prompt")
    if positive is None and negative is None:
        return {}
    result = {}
    if negative is not None:
        result["negative_prompt"] = negative[0]
        if ("legacy_uc" in raw["v4_negative_prompt"]
                and raw["v4_negative_prompt"]["legacy_uc"] is not False):
            raise ValueError("图片负面角色模式无法恢复，不能完整套用")
    if positive is None:
        if negative[1]:
            raise ValueError("图片缺少与负面角色对应的正向角色，不能完整套用")
        return result
    base, characters = positive
    model = raw.get("model")
    if model is not None and not isinstance(model, str):
        raise ValueError("图片模型格式无效，不能完整套用")
    # 未留下模型的角色结构只能使用两族都可表达的数量，不能猜较高上限。
    cap = MAX_CHARACTERS[family(model)] if model else min(MAX_CHARACTERS.values())
    if len(characters) > cap:
        raise ValueError(f"图片角色数超过可恢复上限 {cap}，不能完整套用")
    if ("use_coords" in raw["v4_prompt"]
            and raw["v4_prompt"]["use_coords"] is not (len(characters) >= 2)):
        raise ValueError("图片角色坐标开关无法恢复，不能完整套用")
    if "use_order" in raw["v4_prompt"] and raw["v4_prompt"]["use_order"] is not True:
        raise ValueError("图片角色顺序开关无法恢复，不能完整套用")
    negative_characters = negative[1] if negative is not None else []
    if (negative is not None
            and "char_captions" in raw["v4_negative_prompt"]["caption"]
            and len(negative_characters) != len(characters)):
        raise ValueError("图片正负面角色数量不一致，不能完整套用")
    centers = [center for _, center in characters]
    if any(center is not None for center in centers):
        if any(center is None for center in centers):
            raise ValueError("图片只有部分角色位置，不能完整套用")
        result["character_centers"] = tuple(centers)
    segments = []
    for index, (caption, center) in enumerate(characters):
        if not caption.strip():
            raise ValueError("图片角色描述为空，不能完整套用")
        uc = ""
        if negative_characters:
            uc, negative_center = negative_characters[index]
            if ("centers" in raw["v4_negative_prompt"]["caption"]["char_captions"][index]
                    and negative_center != center):
                raise ValueError("图片正负面角色位置不一致，不能完整套用")
        segment = f"{caption}, negative({uc})" if uc else caption
        # 当前请求通过单管道和负面词块表达角色，碰到歧义时不能改成扁平文本。
        if split_character_negative(segment) != (caption.strip(), uc.strip()):
            raise ValueError("图片角色描述含无法恢复的负面词结构，不能完整套用")
        segments.append(segment)
    prompt = " | ".join([base, *segments]) if segments else base
    recovered_base, recovered_roles = split_characters(prompt, model or "nai4")
    if (recovered_base.strip() != base.strip()
            or recovered_roles != [segment.strip() for segment in segments]):
        raise ValueError("图片角色描述含无法恢复的分隔符，不能完整套用")
    result["prompt"] = prompt
    return result


def image_request_fields(data: bytes) -> dict:
    """仅保留实际存在的字段，不把缺省值或图片内的地址当作已知参数。"""
    if not isinstance(data, bytes) or not data or len(data) > MAX_PICTURE_BYTES:
        raise ValueError("图片内容为空或超过 24 MB")
    try:
        known = metadata.read(data)
        text = ""
        if data.startswith(metadata.PNG_SIGNATURE):
            texts = metadata.png_text(data)
            text = texts.get("Comment") or texts.get("comment") or ""
        elif data[:2] == b"\xff\xd8":
            text = metadata.user_comment(metadata.exif_tag(metadata.jpeg_exif(data), metadata.EXIF_USER_COMMENT))
        elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            text = metadata.user_comment(metadata.exif_tag(metadata.webp_exif(data), metadata.EXIF_USER_COMMENT))
        raw = json.loads(text) if text.lstrip().startswith("{") else {}
    except (TypeError, ValueError, IndexError, KeyError, RecursionError, struct.error, zlib.error) as exc:
        raise ValueError("图片生成信息损坏或层级过深") from exc
    aliases = {"negative": "negative_prompt"}
    result = {aliases.get(key, key): copy.deepcopy(value) for key, value in known.items()
              if aliases.get(key, key) in SOURCE_FIELDS and value is not None and value != ""}
    if isinstance(raw, dict):
        # 原始字段的存在性保留零、关闭开关和明确空负面词，未知字段永不进入草稿。
        for key, value in raw.items():
            target = {"uc": "negative_prompt", "negative": "negative_prompt", "tag_hint_uc_preset": "uc_preset",
                      "sm": "smea", "sm_dyn": "smea_dyn"}.get(key, key)
            if key == "tag_hint_uc_preset" and type(value) is int and 0 <= value < len(UC_PRESETS):
                value = UC_PRESETS[value]
            if target not in SOURCE_FIELDS or value is None:
                continue
            result[target] = copy.deepcopy(value)
        # 展示投影会压平角色；执行来源改从原结构恢复，不复制投影的空白缺省。
        result.update(_structured_prompt_fields(raw))
    return result


def picture_characters(data: bytes):
    """角色资料只从图片自带的结构化请求里读，不猜。

    一张多角色图会带着每个人的描述和站位；单角色图或普通图片没有这部分，
    直接说没有，不把画面描述硬当成角色参数。
    """
    try:
        fields = image_request_fields(data)
    except ValueError as exc:
        raise ValueError(f"这张图的角色资料读不出来：{exc}") from exc
    prompt = fields.get("prompt")
    if not isinstance(prompt, str) or "|" not in prompt:
        raise ValueError("这张图里没有角色资料，只有画面描述")
    _, roles = split_characters(prompt, "nai5")
    if not roles:
        raise ValueError("这张图里没有角色资料，只有画面描述")
    centers = tuple(fields.get("character_centers") or ())
    if len(centers) != len(roles):
        centers = ()
    return [(role, centers[index] if centers else None) for index, role in enumerate(roles)]


@dataclass(frozen=True, slots=True)
class PictureApplication:
    application: RequestApplication
    source_kind: str
    source_id: str
    inputs: RecipeInputs


def picture_application_record(value: PictureApplication) -> dict:
    request = asdict(value.application.request)
    request.pop("reference")
    return {
        "request": request, "inputs": asdict(value.inputs),
        "source_kind": value.source_kind, "source_id": value.source_id,
        "applied_fields": list(value.application.applied_fields),
        "missing_fields": list(value.application.missing_fields),
        "field_sources": dict(value.application.field_sources),
    }


class PictureApplicationService:
    def __init__(self, assets: AssetService, read_source: Callable[[CallerIdentity, str, str], tuple[str, Mapping]]):
        self.assets = assets
        self.read_source = read_source

    def apply(self, caller: CallerIdentity, source_kind: str, selector: str, base: Mapping | ImageRequest, *,
              mode: str = "all", selected_fields=(), explicit: Mapping | None = None,
              current_inputs: RecipeInputs = RecipeInputs()) -> PictureApplication:
        if not isinstance(caller, CallerIdentity):
            raise ValueError("图片套用调用者来源无效")
        if source_kind not in ("gallery", "asset", "attachment") or not isinstance(selector, str) or len(selector) > 120:
            raise ValueError("图片来源需为图库、素材或本次附图的明确编号")
        if not isinstance(current_inputs, RecipeInputs):
            raise ValueError("当前素材用途无效")
        if explicit is not None and (not isinstance(explicit, Mapping) or set(explicit) & {"reference", "vibe", "director"}):
            raise ValueError("图片用途只能由当前已保存素材编号指定")
        identity, source = self.read_source(caller, source_kind, selector)
        if not isinstance(identity, str) or not identity or len(identity) > 120 or not isinstance(source, Mapping):
            raise ValueError("图片来源响应格式无效")
        source = {key: copy.deepcopy(value) for key, value in source.items() if key in SOURCE_FIELDS}
        if not source:
            raise ValueError("这张图片没有可套用的生成信息")
        values = asdict(base) if isinstance(base, ImageRequest) else copy.deepcopy(dict(base)) if isinstance(base, Mapping) else None
        if values is None or values.get("reference"):
            raise ValueError("当前草稿需为参数对象，图片用途使用已保存素材编号")
        directors = values.get("director", ())
        if bool(values.get("vibe", False)) != bool(current_inputs.vibe) or bool(directors) != bool(current_inputs.director):
            raise ValueError("当前草稿图片标记与素材编号不一致")
        pictures = []
        for asset_id in current_inputs.identities:
            asset, data = self.assets.read_image(caller, asset_id)
            if not isinstance(asset, ImageAsset) or asset.owner != caller.owner or asset.id != asset_id:
                raise ValueError("当前素材归属不一致")
            if not isinstance(data, bytes) or len(data) != asset.byte_size or hashlib.sha256(data).hexdigest() != asset.image_digest:
                raise ValueError("当前素材图片内容不一致")
            pictures.append(asset)
        if current_inputs.director and len(directors) != len(current_inputs.director):
            raise ValueError("当前人物图片数量与参数不一致")
        values.update(reference="", vibe=False, director=())
        application = apply_request_source(values, source, mode=mode, selected_fields=selected_fields, explicit=explicit)
        request = request_snapshot(replace(application.request,
                                           reference=pictures[0].image_reference if current_inputs.image else "",
                                           vibe=bool(current_inputs.vibe), director=directors))
        origins = dict(application.field_sources)
        origins.update(reference="current_inputs", vibe="current_inputs", director="current_inputs")
        application = replace(application, request=request, field_sources=tuple(sorted(origins.items())))
        return PictureApplication(application, source_kind, identity, current_inputs)
