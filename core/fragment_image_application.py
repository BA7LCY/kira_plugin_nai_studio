"""图片原来源与逐图请求分离；读写和转码只通过注入操作完成。"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

from .domain import (
    INHERITABLE_FIELDS,
    MAX_CHARACTERS,
    MAX_DIRECTOR_REFERENCES,
    DirectorReference,
    ImageRequest,
    dimensions,
    family,
    supports,
)
from .generation_application import ComposedGeneration


@dataclass(frozen=True, slots=True)
class FragmentImageSource:
    image: str = ""
    vibe: str = ""
    parameters: str = ""
    director: tuple[str, ...] = ()
    director_fields: tuple[DirectorReference, ...] = ()
    inherit: bool = False
    inherited_fields: tuple[tuple[str, object], ...] = ()

    def __post_init__(self):
        if (type(self.inherit) is not bool or not isinstance(self.director, tuple)
                or not isinstance(self.director_fields, tuple)
                or len(self.director) > MAX_DIRECTOR_REFERENCES
                or len(self.director) != len(self.director_fields)
                or any(not isinstance(item, DirectorReference) for item in self.director_fields)):
            raise ValueError("逐图图片来源无效")
        for identity in (self.image, self.vibe, self.parameters, *self.director):
            if not isinstance(identity, str) or (identity and not re.fullmatch(r"[a-f0-9]{64}", identity)):
                raise ValueError("逐图图片编号无效")
        if any(not identity for identity in self.director) or not isinstance(self.inherited_fields, tuple):
            raise ValueError("逐图图片来源无效")
        if (len(self.inherited_fields) > len(INHERITABLE_FIELDS)
                or any(not isinstance(item, tuple) or len(item) != 2 or item[0] not in INHERITABLE_FIELDS
                       or not isinstance(item[1], (str, int, float, bool, type(None))) for item in self.inherited_fields)
                or len({item[0] for item in self.inherited_fields}) != len(self.inherited_fields)):
            raise ValueError("逐图继承参数无效")

    def record(self) -> dict:
        return {"image": self.image, "vibe": self.vibe, "parameters": self.parameters, "director": list(self.director)}


@dataclass(frozen=True, slots=True)
class FragmentImageBatch:
    pictures: tuple[ComposedGeneration, ...]
    source: FragmentImageSource
    vibe: str
    director: tuple[str, ...]
    notes: tuple[str, ...]
    labels: tuple[str, ...] = ()
    preview: str = ""

    def __post_init__(self):
        if (not isinstance(self.pictures, tuple) or not 1 <= len(self.pictures) <= 8
                or any(not isinstance(item, ComposedGeneration) for item in self.pictures)
                or not isinstance(self.source, FragmentImageSource) or self.vibe != self.source.vibe
                or not isinstance(self.director, tuple) or len(self.director) != len(self.source.director)
                or not isinstance(self.notes, tuple) or len(self.notes) != len(self.pictures)
                or any(not isinstance(note, str) or len(note) > 2000 for note in self.notes)
                or not isinstance(self.labels, tuple)
                or any(len(self.labels) > MAX_CHARACTERS[family(item.request.model)]
                       for item in self.pictures)
                or any(not isinstance(label, str) or len(label) > 120 for label in self.labels)
                or not isinstance(self.preview, str) or len(self.preview) > 120):
            raise ValueError("冻结的逐图图片批次无效")
        for identity in self.director:
            if not isinstance(identity, str) or not re.fullmatch(r"[a-f0-9]{64}", identity):
                raise ValueError("冻结的精确图片编号无效")
        for item in self.pictures:
            if (bool(item.request.reference) != bool(self.source.image)
                    or item.request.vibe != bool(self.vibe)
                    or len(item.request.director) != len(self.director)):
                raise ValueError("冻结的图片用途与实际请求不一致")


def inherit_fragment_request(request: ImageRequest, fields: Mapping, defaults: Mapping, *,
                             size_explicit: bool, size_in_text: bool, steps_explicit: bool,
                             scale_explicit: bool, seed_explicit: bool = False) -> tuple[ImageRequest, bool]:
    updates = {}
    value = fields.get("seed")
    if not seed_explicit and not request.seed and type(value) is int and 0 <= value <= 4294967295:
        updates["seed"] = value
    value = fields.get("steps")
    if not steps_explicit and request.steps == defaults.get("steps") and type(value) is int and 1 <= value <= 28:
        updates["steps"] = value
    value = fields.get("scale")
    if (not scale_explicit and request.scale == defaults.get("scale") and isinstance(value, (int, float))
            and not isinstance(value, bool) and 0 < value <= 20):
        updates["scale"] = value
    value = fields.get("sampler")
    if request.sampler == defaults.get("sampler") and isinstance(value, str) and value:
        updates["sampler"] = value
    if (not size_explicit and not size_in_text
            and (request.width, request.height) == dimensions(defaults.get("size", "832x1216"))):
        wide, tall = fields.get("width"), fields.get("height")
        if type(wide) is int and type(tall) is int and wide and tall:
            updates.update(width=wide, height=tall)
    applied = False
    if "width" in updates:
        # 宽高共同满足面积限制，中间半尺寸既不能误拒，也不能部分继承。
        size = {field: updates.pop(field) for field in ("width", "height")}
        try:
            request = replace(request, **size)
        except ValueError:
            pass
        else:
            applied = True
    for field, value in updates.items():
        try:
            request = replace(request, **{field: value})
        except ValueError:
            continue
        applied = True
    return request, applied


def prepare_fragment_images(pictures: tuple[ComposedGeneration, ...], source: FragmentImageSource, *,
                            load: Callable[[str], bytes], normalize: Callable, store: Callable[[bytes], str],
                            defaults: Mapping, size_explicit: bool = False, steps_explicit: bool = False,
                            scale_explicit: bool = False, vibe_strength: float = 0.6,
                            vibe_info: float = 1.0, seed_explicit: bool = False) -> FragmentImageBatch:
    if (not isinstance(pictures, tuple) or not 1 <= len(pictures) <= 8
            or any(not isinstance(item, ComposedGeneration) for item in pictures)
            or not isinstance(source, FragmentImageSource) or not isinstance(defaults, Mapping)
            or any(type(value) is not bool for value in (size_explicit, steps_explicit, scale_explicit, seed_explicit))):
        raise ValueError("逐图图片准备无效")
    raw = {}
    for identity in (source.image, source.vibe, source.parameters, *source.director):
        if identity and identity not in raw:
            data = load(identity)
            if not isinstance(data, bytes) or not data or len(data) > 24 * 1024 * 1024:
                raise ValueError("逐图原图已失效或超过24MB")
            raw[identity] = data
    if sum(map(len, raw.values())) > 128 * 1024 * 1024:
        raise ValueError("本次图片原图合计超过128MB")

    def save(data):
        identity = store(data)
        if not isinstance(identity, str) or not re.fullmatch(r"[a-f0-9]{64}", identity):
            raise ValueError("逐图图片存储编号无效")
        return identity

    director = tuple(save(normalize(raw[identity])) for identity in source.director)
    result, notes = [], []
    for item in pictures:
        request = item.request
        if request.reference or request.vibe or request.director:
            raise ValueError("逐图图片只能从本次已验证来源加入")
        note = ""
        if source.inherit:
            request, applied = inherit_fragment_request(
                request, dict(source.inherited_fields), defaults, size_explicit=size_explicit,
                size_in_text=item.size_in_text, steps_explicit=steps_explicit, scale_explicit=scale_explicit,
                seed_explicit=seed_explicit,
            )
            if not applied:
                note = "参考图没留下可继承的生成参数，这张图没有继承。"
        if source.image:
            reference = save(normalize(raw[source.image], (request.width, request.height)))
            request = replace(request, reference=reference)
        if source.vibe:
            if not supports(request.model, "vibe"):
                raise ValueError("当前模型不支持风格参考")
            request = replace(request, vibe=True, vibe_strength=vibe_strength, vibe_info=vibe_info)
        if director:
            if not supports(request.model, "director"):
                raise ValueError("当前模型不支持精确参考")
            request = replace(request, director=source.director_fields)
        result.append(replace(item, request=request))
        notes.append(note)
    return FragmentImageBatch(tuple(result), source, source.vibe, director, tuple(notes))
