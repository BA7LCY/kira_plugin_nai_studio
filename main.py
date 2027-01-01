"""Kira-native image generation and authenticated preset management."""

from __future__ import annotations

import asyncio
import base64
import copy
import gzip
import hashlib
import json
import logging
import math
import re
import secrets
import time
import uuid
import weakref
import zlib
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from typing import Literal

from core.adapter import IMCapability
from core.chat import Group, KiraIMMessage, KiraMessageEvent, MessageChain, User
from core.chat.message_elements import Image, Reply, Text
from core.plugin import BasePlugin, PageMenu, PluginPage, Priority, logger, on, register
from core.prompt_manager import Prompt
from core.utils.tool_utils import BaseTool
from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, Response
from PIL import Image as PILImage
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr

from .core import (
    ai_upscale,
    archive,
    diagnostics,
    focused_inpaint,
    local_upscale,
    marks,
    outpaint,
    providers,
    sampling_memory,
)
from .core.accepted_diagnostics import record_after_accept
from .core.asset_api import AssetAPI, AssetFromGallery, AssetUpdate
from .core.asset_service import validate_original_image
from .core.assets import MAX_ASSET_BYTES, AssetMissing, asset_record
from .core.attachments import candidates, local_bytes, reference
from .core.backup_api import BackupAPI
from .core.client import (
    MAX_IMAGE,
    RemoteError,
    fit_cost,
    image_bytes,
    image_size,
    screen_bytes,
    thumbnail_bytes,
    verify_image,
)
from .core.domain import (
    ACTIVE,
    ANLAS_INVALID,
    AUGMENT_ACTIONS,
    AUGMENT_BASE_ACTIONS,
    AUGMENT_EMOTIONS,
    AUGMENT_EXTRA_ACTIONS,
    AUGMENT_LOCAL_ACTION,
    AUGMENT_TITLES,
    AUGMENT_VARIANTS,
    BUILTIN_PRESET,
    CATEGORIES,
    ERROR_LABELS,
    GRID_POSITIONS,
    MAX_CHARACTERS,
    MAX_DIRECTOR_REFERENCES,
    MAX_DOCUMENT_BYTES,
    MAX_VIBE_REFERENCES,
    MODELS,
    QUALITY_PRESET_TIERS,
    UC_PRESETS,
    VIBE_INFO,
    VIBE_STRENGTH,
    DirectorReference,
    Fragment,
    ImageRequest,
    Preset,
    VibeReference,
    anlas_cost,
    augment_cost,
    bounded,
    character_centers,
    dimensions,
    enhance_level,
    enhance_plan,
    enhance_prompt,
    family,
    fragment_record,
    free_sample,
    inherit_from_metadata,
    join_prompts,
    model_id,
    position_value,
    preset_document,
    quality_preset,
    quality_tags,
    rename_duplicates,
    supports,
)
from .core.fragment_generation import fragment_intent
from .core.fragment_image_application import (
    FragmentImageBatch,
    FragmentImageSource,
    inherit_fragment_request,
    prepare_fragment_images,
)
from .core.fragment_preparation_api import FragmentPreparationAPI, FragmentPrepare
from .core.fragment_selection import fragment_picks
from .core.fragment_service import PreparedFragments
from .core.gallery_comparison_api import GalleryCompare, GalleryComparisonAPI
from .core.generation_application import HAN
from .core.instructions import (
    DRAW_TOOLS,
    PLACEHOLDER,
    notification_prompt,
    render_prompt,
)
from .core.invocation import CallerIdentity
from .core.kira_compat import KiraInvocationAdapter, session_peer_id
from .core.metadata import facts as metadata_facts
from .core.metadata import read as read_metadata
from .core.picture_api import PictureAPI, PictureApply
from .core.picture_application import (
    image_request_fields,
    picture_application_record,
    picture_characters,
)
from .core.png_metadata import SOFTWARE, attach, build_comment, read_back, source_for
from .core.preset_stream import TRANSFER_DOCUMENT_BYTES
from .core.recipe_api import RecipeAPI, RecipeApply, RecipeWrite
from .core.recipe_service import application_record
from .core.recipes import RecipeInputs, parse_recipe_inputs, recipe_record
from .core.repository import Conflict, image_suffix, normalize_image_metadata
from .core.request_application import RequestFieldError, request_snapshot
from .core.roll_api import RollAPI, RollPrepare
from .core.roll_service import RollSource
from .core.search import describe_age, excerpt, handle, normalized_handle, split_terms
from .core.services import Services
from .core.settings import canonical, normalize, revision, schema, with_defaults
from .core.tool_catalog import tool_specs, tool_templates
from .core.tool_discovery import (
    FEATURE_FIELDS,
    IMAGE_OPERATIONS,
    CallProblem,
    FieldTypeError,
    PreparedLimitError,
    ScopeMemory,
    ToolScope,
    alternative_actions,
    infer_scope,
    normalize_types,
    prepare_result,
    project_spec,
    reject_identity_fields,
    validate_call,
)
from .core.transfer_api import TransferAPI
from .core.transfer_exports import (
    TRANSFER_BACKUP_LIMITS,
    build_backup_export,
    build_gallery_export,
    build_presets_export,
)
from .core.transfer_store import TransferStore
from .core.upload_queue import UploadError, UploadQueue, merge_config, policy, public_config

PLUGIN_ID = "kira_plugin_nai_studio"
# 接单只说明已入队；原句对齐 AIIMG，不放进固定工具定义。
ACK_QUEUED = (
    "已经排上队了，出图后会直接通知你；这条请求不要再提交，也不要再调用生成工具。"
    "回用户时用你自己的话说，别把字段名或这段 JSON 念出来。"
)
# 完成指令只跟在本轮事实后面，不改工具块，也不持久化到会话历史。
COMPLETION_HINT = (
    "\n\n这一轮只说明结果，不要再调用工具。"
    "不要调用任何工具，也不要在回复里用 <file> 或图片标签重发；只回一两句人设化的话。"
    "只说明结果，不要描述画面内容——你看不到图，照着提示词描绘等于编造。"
    "回用户时用你自己的话说，别把字段名或这段 JSON 念出来。"
)
_UNSET_INPUT = object()

# The counters a connection starts with before it has been tried. ``latency``
# holds milliseconds, the same unit the health page prints.
HEALTH_DEFAULTS = {
    "attempts": 0,
    "successes": 0,
    "consecutive": 0,
    "cooling_until": 0.0,
    "last_at": 0.0,
    "last_error": "",
    "latency": [],
}

# A metadata read must answer within one tool turn even when the attachment
# only lives on a chat CDN.
INSPECT_SECONDS = 25

# Balance and latency are diagnostics: one slow provider must not hold up the
# status answer, and asking twice in a row reuses the same measurement.
DIAGNOSTIC_WAIT_SECONDS = 12.0
DIAGNOSTIC_CACHE_SECONDS = 60.0


class PictureUnavailable(ValueError):
    """The attachment exists but its bytes are not readable right now."""


def p50_ms(samples):
    """Median of recorded millisecond latencies; no samples means zero."""
    values = sorted(
        float(value)
        for value in samples or []
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    )
    if not values:
        return 0.0
    middle = len(values) // 2
    if len(values) % 2:
        return round(values[middle], 3)
    return round((values[middle - 1] + values[middle]) / 2, 3)


class PresetUpdate(BaseModel):
    revision: int = Field(ge=0)
    presets: list[dict]
    defaults: dict[str, str]
    fragments: list[dict] | None = None


class PresetPatch(BaseModel):
    revision: int = Field(ge=0)
    ops: list[dict]
    defaults: dict[str, str] | None = None


class FolderImport(BaseModel):
    path: str
    replace: bool = False
    rename_duplicates: bool = False


class PresetImport(BaseModel):
    document: dict
    replace: bool = False


class ConfigUpdate(BaseModel):
    revision: str
    config: dict
    allow_reload: bool = False


class GalleryFavorite(BaseModel):
    favorite: bool


class ProviderTarget(BaseModel):
    id: str = ""


class GalleryDelete(BaseModel):
    ids: list[str]


class TaskResolve(BaseModel):
    """人工处置：收下已经画好的图、重新排队再画一次，或者放弃。"""

    model_config = ConfigDict(extra="forbid")

    ids: list[StrictStr] = Field(min_length=1, max_length=20)
    action: Literal["adopt", "retry", "drop"]
    confirm: StrictBool = False


class DefaultPreset(BaseModel):
    id: str
    name: str
    model: str
    artist_prompt: str = ""
    negative_prompt: str | None = None
    append_quality: bool = False


class DefaultUpdate(BaseModel):
    model: str
    id: str = ""


UNSUPPORTED_SCHEMA_KEYS = {
    "default", "minimum", "maximum", "minItems", "maxItems",
    "additionalProperties", "examples", "pattern", "format",
}

CHINESE_COUNTS = ("", "一", "两", "三", "四", "五", "六", "七", "八", "九", "十")


def chinese_count(value):
    """Say a count the way a person does: 2 is 两, anything above ten stays digits."""
    return CHINESE_COUNTS[value] if 0 < value <= 10 else str(value)


def grid_cell(value):
    """Canonical cell label for A1-E5, its 1-9 shorthand or a spoken side."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("角色位置要写 A1 到 E5 或 1 到 9")
    label = value.strip().upper()
    if label.isdigit():
        cell = int(label)
        if not 1 <= cell <= 9:
            raise ValueError(f"角色位置 {value} 不在 1 到 9 之内")
        label = "ABC"[(cell - 1) % 3] + str((cell - 1) // 3 + 1)
    if label not in GRID_POSITIONS:
        spoken = position_value(value)
        if spoken is None:
            raise ValueError(f"角色位置 {value} 不认识，用 A1 到 E5 或 1 到 9")
        label = spoken
    return label


def free_center(value):
    """Validate a free 0..1 character point for V5 and return it as a tuple."""
    if not isinstance(value, dict):
        raise ValueError("center 要写成 {\"x\": 0.5, \"y\": 0.5} 这样的坐标")
    point = []
    for axis in ("x", "y"):
        number = value.get(axis)
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number):
            raise ValueError(f"center 的 {axis} 要是 0 到 1 之间的数字")
        if not 0 <= number <= 1:
            raise ValueError(f"center 的 {axis} 要在 0 到 1 之间")
        point.append(float(number))
    return tuple(point)


def character_roles(values, model):
    """Normalise the characters argument into caption + optional cell pairs."""
    if values is None:
        return []
    if not isinstance(values, list):
        raise ValueError("characters 需要数组")
    limit = MAX_CHARACTERS[model]
    if len(values) > limit:
        raise ValueError(f"{model} 最多 {limit} 个角色")
    roles = []
    for item in values:
        if not isinstance(item, dict):
            raise ValueError("characters 每一项都要是对象")
        prompt = item.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("characters 每一项都要有 prompt")
        position = item.get("position")
        center = item.get("center")
        if position is not None and center is not None:
            raise ValueError("角色位置要么给格子，要么给 center 坐标，只填一种")
        if center is not None:
            if model != "nai5":
                raise ValueError("NAI 4.5 的角色位置用 A1 到 E5 格子，V5 才能用 center 坐标")
            center = free_center(center)
        roles.append({
            "prompt": prompt.strip(),
            "position": grid_cell(position) if position is not None else "",
            "center": center,
        })
    return roles


def character_layout(roles):
    """Centers for the cells the caller named; empty when nobody named one.

    A character without a cell keeps the automatic layout of that count, so
    naming one cell never silently repositions the others.
    """
    if not any(role["position"] or role.get("center") for role in roles):
        return (), ()
    automatic = character_centers(len(roles))
    centers, labels = [], []
    for index, role in enumerate(roles):
        if role["position"]:
            centers.append(GRID_POSITIONS[role["position"]])
            labels.append(role["position"])
        elif role.get("center"):
            # 从图片带进来的站位原样保留，不再取整到格位。
            centers.append(tuple(role["center"]))
            labels.append("原位")
        else:
            centers.append(automatic[index])
            labels.append("自动")
    return tuple(centers), tuple(labels)


def derived_request(last, *, width: int, height: int) -> dict:
    """派生图沿用来源那次的生成参数，只把尺寸换成结果图自己的。

    图库卡片拿任务里的 request 补参数，所以这里写结果图的真实尺寸；同一份
    request 也会写进 PNG 文本块，给官网和启动器看。
    """
    request = dict(last) if isinstance(last, dict) else {}
    request["width"] = int(width)
    request["height"] = int(height)
    return request


def upload_fields(job, data):
    """只读取这张图的生成字段；普通 EXIF 备注不作为提示词。"""
    fields = {}
    for source in (job.get("request"), job.get("image_metadata"), read_metadata(data)):
        if not isinstance(source, dict) or source.get("source") == "other":
            continue
        for name in ("prompt", "model"):
            value = source.get(name)
            if isinstance(value, str) and value.strip():
                fields[name] = value
    return fields


def picture_metadata(data: bytes, request, *, model: str = "") -> bytes:
    """把生成参数写进官网和启动器都认的 PNG 文本块。

    图里已经有能读的 Comment 就原样留着：中转可能比我们的请求更清楚它实际
    用了哪个型号。这里只补齐 Software 与 Source；非 PNG 或读不出尺寸时原样
    返回，保存不会因为元数据失败。
    """
    if image_suffix(data) != ".png":
        return data
    fields = request if isinstance(request, dict) else asdict(request)
    source_model = str(model or fields.get("model") or "")
    comment = ""
    if not read_back(data).get("prompt"):
        try:
            width, height = image_size(data)
        except (OSError, ValueError):
            width, height = 0, 0
        if width and height:
            comment = build_comment(
                request, width=width, height=height, source_model=source_model
            )
    return attach(
        data, comment=comment, software=SOFTWARE, source=source_for(source_model)
    )


def director_entries(values):
    """Precise references, capped at the API limit with a log instead of an error."""
    if values is None:
        return []
    if not isinstance(values, list):
        raise ValueError("references 需要数组")
    if len(values) > MAX_DIRECTOR_REFERENCES:
        logger.info(
            "精确参考 %d 条超过上限，只保留前 %d 条",
            len(values),
            MAX_DIRECTOR_REFERENCES,
        )
        values = values[:MAX_DIRECTOR_REFERENCES]
    entries = []
    for item in values:
        if not isinstance(item, dict):
            raise ValueError("references 每一项都要是对象")
        index = item.get("image_index")
        gallery = item.get("image") or ""
        if not isinstance(gallery, str):
            raise ValueError("references 的 image 要是图库编号")
        if gallery and index is not None:
            raise ValueError("references 每项只能填 image_index（第几张附图）或 image（图库编号）其中一个")
        if not gallery and (type(index) is not int or not 1 <= index <= 16):
            raise ValueError("references 的 image_index 要是 1 到 16 的整数")
        description = item.get("description") or ""
        if not isinstance(description, str):
            raise ValueError("references 的 description 要是文字")
        kind = item.get("kind")
        if kind is not None and not isinstance(kind, str):
            raise ValueError("references 的 kind 要是文字")
        prefer_same_outfit = item.get("prefer_same_outfit")
        if prefer_same_outfit is not None and not isinstance(prefer_same_outfit, bool):
            raise ValueError("references 的 prefer_same_outfit 要是真/假")
        strength = bounded(item.get("strength", 0.6), "参考强度", 0, 5)
        info = bounded(item.get("info", 1.0), "参考信息量", 0, 1)
        fidelity = bounded(item.get("fidelity", 1.0), "参考保真度", 0, 1)
        entries.append((
            None if gallery else index,
            DirectorReference(
                description=description,
                strength=strength,
                info=info,
                kind=kind,
                prefer_same_outfit=prefer_same_outfit,
                fidelity=fidelity,
            ),
            gallery,
        ))
    return entries


def reference_list(value):
    """提交和执行共用的风格参考编号规范化；片段可给单张底图。"""
    if value is None or value == "":
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)) and all(
        isinstance(item, str) and item for item in value
    ):
        return list(value)
    raise ValueError("风格参考图片编号无效")


def vibe_entries(values, strength=VIBE_STRENGTH, info=VIBE_INFO):
    """解析 vibe_refs：可填 all、第几张附图、图库编号，或带强度/信息量的对象。"""
    if values is None or values == "":
        return []
    if values == "all":
        return [("all", VibeReference(strength=strength, info=info), "")]
    if not isinstance(values, list):
        raise ValueError("vibe_refs 需要数组，或者填 all")
    if len(values) > MAX_VIBE_REFERENCES:
        raise ValueError(f"风格参考最多 {MAX_VIBE_REFERENCES} 张")
    entries = []
    for item in values:
        if isinstance(item, str):
            index, gallery, extra = None, item, {}
        elif type(item) is int:
            index, gallery, extra = item, "", {}
        elif isinstance(item, dict):
            gallery = item.get("image") or ""
            index = item.get("image_index")
            if not isinstance(gallery, str):
                raise ValueError("vibe_refs 的 image 要是图库编号")
            if gallery and index is not None:
                raise ValueError(
                    "vibe_refs 每项只能填 image_index（第几张附图）或 image（图库编号）其中一个"
                )
            if not gallery and (type(index) is not int or not 1 <= index <= 16):
                raise ValueError("vibe_refs 的 image_index 要是 1 到 16 的整数")
            extra = item
        else:
            raise ValueError("vibe_refs 每项要是图片序号、图库编号或对象")
        ref = VibeReference(
            strength=bounded(extra.get("strength", strength), "风格参考强度", 0, 1),
            info=bounded(extra.get("info", info), "风格参考信息量", 0, 1),
        )
        entries.append((index, ref, gallery))
    if not entries:
        raise ValueError("vibe_refs 至少要有一张图")
    return entries


def provider_schema(value):
    """Strip JSON Schema keywords Gemini-compatible proxies reject.

    A single unsupported keyword can make the proxy drop the whole tool, so
    the model reports that the tool is not loaded even though it was injected.
    """
    if isinstance(value, dict):
        return {
            key: provider_schema(item)
            for key, item in value.items()
            if key not in UNSUPPORTED_SCHEMA_KEYS
        }
    if isinstance(value, list):
        return [provider_schema(item) for item in value]
    return value


# 聊天里点名的型号词：默认一律按设置写死，只有用户自己说了型号才换。
MODEL_MENTIONS = (
    ("nai5", ("nai5", "nai-5", "v5")),
    ("nai4", ("nai4", "nai-4", "v4.5", "v4", "4.5")),
)


def named_family(text):
    """用户这轮自己点名了哪一族，没点名返回 None。"""
    flat = str(text or "").lower().replace("-", "").replace(" ", "")
    for key, words in MODEL_MENTIONS:
        if any(word.replace("-", "") in flat for word in words):
            return key
    return None


class LinkSendError(UploadError):
    """上传已成功，仅链接的聊天发送结果未确认。"""


class StudioTool(BaseTool):
    def __init__(self, plugin, name, description, properties, required=()):
        self.plugin, self.name, self.description = plugin, name, description
        self.parameters = provider_schema({
            "type": "object",
            "properties": properties,
            "required": list(required),
        })

    def get_schema(self):
        """Serialize this instance.

        BaseTool.get_schema is a classmethod that reads class attributes, so
        instance-level tools used to serialize with null names and providers
        silently dropped them.
        """
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    async def execute(self, event, **kwargs):
        try:
            # 完成通知轮只报告结果：工具留在工具块里是为了前缀缓存，不是让人再画一张。
            if self.plugin.is_completion(event):
                raise ValueError("这一轮只报告结果，不要再调用工具")
            result = await getattr(self.plugin, self.name)(event, **kwargs)
            if result is None:
                # 动作没写回包等于用户什么也看不到；当成 bug 报出来，不编一句话顶上。
                raise ValueError("回包缺失")
            return result
        except UploadError as exc:
            return json.dumps({"状态": "已生成，未确认投递", "说明": str(exc)}, ensure_ascii=False)
        except RequestFieldError as exc:
            return json.dumps(
                {"状态": "参数不对", **exc.facts, "动作": self.name.removeprefix("nai_")},
                ensure_ascii=False,
            )
        except ValueError as exc:
            return json.dumps({"状态": "参数不对", "说明": str(exc)}, ensure_ascii=False)
        except (RemoteError, asyncio.TimeoutError) as exc:
            kind = self.plugin.error_kind(exc)
            facts = {"状态": "没画成", "原因": ERROR_LABELS.get(kind, "未知")}
            if kind == "no_connection":
                # Say what is missing and what to do next in plain language, so
                # the answer does not turn into a support checklist.
                facts["原因"] = "还没有可用的图片接口"
                facts["说明"] = "在插件设置里加一条就能画"
            fact = json.dumps(facts, ensure_ascii=False)
            logger.warning("工具 %s 失败 原因=%s", self.name, kind)
            return self.plugin.with_prompt(fact, "result_prompt")
        except Exception as exc:
            logger.error("工具 %s 出错 type=%s", self.name, type(exc).__name__)
            fact = json.dumps({"状态": "没画成", "原因": ERROR_LABELS["internal_error"]}, ensure_ascii=False)
            return self.plugin.with_prompt(fact, "result_prompt")


class NaiTool(StudioTool):
    """固定的短入口；本轮动作字段通过 prepare 返回，执行时复检。"""

    # 出图门禁覆盖全部新图片动作，不复用仅供绘图字段分组的 IMAGE_OPERATIONS。
    IMAGE_ACTIONS = IMAGE_OPERATIONS | frozenset({
        "inpaint", "outpaint", "upscale", "augment", "ai_upscale", "reroll", "sample",
    })

    def __init__(
        self, plugin, spec, *, catalog=(), scope=None, scope_text=None,
        input_text="", scope_context=None,
    ):
        super().__init__(plugin, "nai", spec.description, spec.properties, spec.required)
        self.catalog = tuple(catalog)
        self.parts = {item.name.removeprefix("nai_"): item for item in self.catalog}
        self.scope = scope if scope is not None else ToolScope()
        self.scope_text, self.input_text = scope_text, input_text
        self._nai_adapter = plugin.invocations
        self._scope_context, self._nai_schema = scope_context, None

    def get_schema(self):
        # Kira 在轮开始保存工具快照；原位复用固定字典，不靠重走宿主钩子。
        schema = super().get_schema()
        if self._nai_schema is None:
            self._nai_schema = schema
        else:
            self._nai_schema.clear()
            self._nai_schema.update(schema)
        return self._nai_schema

    def for_delegation(self, task):
        # 子代理不继承父调用加载状态，AI 超分仍只认实际用户的本条选图消息。
        catalog = tuple(item for item in self.catalog if item.name != "nai_ai_upscale")
        scope = infer_scope(task, active=True)
        return NaiTool(
            self.plugin, project_spec(catalog),
            catalog=catalog, scope=scope, scope_text=task, input_text=task,
        )

    def refresh_state(self, live):
        """换成这次调用真正可用的动作与参数组；对外的工具定义保持固定。

        以前这里把展开后的定义换进工具，模型请求的工具块跟着变，缓存断在那里。
        现在字段只经 prepare 的返回文本交给模型，工具块一个字节都不动。
        """
        self.parts, self.catalog, self.scope = live.parts, live.catalog, live.scope
        self.input_text = live.input_text

    @staticmethod
    def needed_groups(action, payload):
        """按这次实际传的字段，算出该动作要用到哪些参数组。"""
        if action not in IMAGE_OPERATIONS:
            return set()
        used = set(payload)
        if "director" in used:
            used.add("references")
        return {name for name, fields in FEATURE_FIELDS.items() if fields & used}

    @staticmethod
    def merge_facts(result, facts):
        """回包是字典或 json 文本时补上事实字段；解析不了就原样返回。"""
        if not facts:
            return result
        parsed = result
        if isinstance(result, str):
            try:
                parsed = json.loads(result)
            except ValueError:
                return result
        if not isinstance(parsed, dict):
            return result
        return {**parsed, **facts}

    def settle_model(self, event, kwargs, live):
        """型号以设置和用户的话为准，模型自己挑的不算数。

        工具定义里 model 不是必填，模型看见可选列表就爱自己挑最新的那一档，
        用户明明只在设置里选了 nai4。所以：用户这轮没点名型号时一律回到设置里
        的默认；点名了就必须按点名的那一族来。沿用上次参数（recall/inherit）时
        以记录为准，不动。
        """
        given = kwargs.get("model")
        if not isinstance(given, str) or not given.strip():
            return
        if kwargs.get("recall") is True or kwargs.get("inherit") is True:
            return
        default = self.plugin.option("access", "default_family", "nai4")
        mentioned = named_family(live.input_text)
        try:
            self.plugin.model_allowed(event, family(given))
        except ValueError:
            # 越权挑的型号要让权限检查自己报错，不能偷偷换成默认档混过去。
            return
        if mentioned is None:
            if family(given) != family(default):
                logger.info("模型 %s 是这轮自己挑的，用户没点名型号，按设置用 %s", given, default)
                kwargs["model"] = default
            return
        if family(given) != mentioned:
            logger.info("用户点名 %s，模型填的是 %s，按用户说的来", mentioned, given)
            kwargs["model"] = mentioned

    async def execute(self, event, **kwargs):
        corrections = []
        try:
            event = self._nai_adapter.event_for_direct_call(event)
            reject_identity_fields(kwargs)
            if self.plugin.is_completion(event) or self.plugin.route(event)[0] == "optout":
                raise ValueError("这轮不调用 NAI 工具")
            context = self._nai_adapter.capture(event).context
            if self._scope_context is not None and self._scope_context != context:
                raise ValueError("这不是当前用户本轮的工具，请从本轮的短入口重新准备")
            self._scope_context = context
            live = self.plugin.tools(event)[0]
            self.refresh_state(live)
            action = kwargs.pop("action", "")
            if not isinstance(action, str):
                raise ValueError("action 要是操作名")
            action = action.strip().lower()
            params = kwargs.pop("params", {})
            if isinstance(params, str):
                try:
                    params = json.loads(params)
                except ValueError as exc:
                    raise ValueError("params 要是对象，不是文本") from exc
            if not isinstance(params, dict):
                raise ValueError("params 要是对象")
            reject_identity_fields(params)
            kwargs = {**params, **kwargs}
            if action == "prepare":
                return json.dumps(prepare_result(kwargs, live.catalog, live.scope), ensure_ascii=False,
                                  separators=(",", ":"))
            if action in IMAGE_OPERATIONS and "director" in kwargs:
                if "references" in kwargs:
                    raise ValueError("references 和 director 只能填一个")
                kwargs["references"] = kwargs.pop("director")
            scope = ToolScope(action, self.needed_groups(action, kwargs), preview_only=live.scope.preview_only)
            corrections = normalize_types(action, kwargs, live.catalog, scope)
            if scope.preview_only and action in self.IMAGE_ACTIONS:
                if action not in IMAGE_OPERATIONS:
                    raise ValueError("这项操作没有只预览模式，这轮不会提交或出图")
                if kwargs.get("preview", True) is not True:
                    raise ValueError("本轮只要求预览，不能下调 preview 上限；未提交")
                kwargs["preview"] = True
            refusal = self.plugin.ai_upscale_refusal(action, kwargs, live.input_text)
            if refusal is not None:
                return refusal
            if (action in self.IMAGE_ACTIONS and context.source != "delegated"
                    and self.plugin.route(event)[0] not in {"explicit", "reply"}
                    and not (action in IMAGE_OPERATIONS and kwargs.get("preview") is True)):
                raise ValueError("本轮没有点名 NAI，也没有回复本插件图片；这次没有提交或出图。不要再尝试 NAI 生图，改用本轮其他绘图工具。")
            self.settle_model(event, kwargs, live)
            validate_call(action, kwargs, live.catalog, scope)
        except PreparedLimitError as exc:
            facts = dict(exc.facts)
            if corrections:
                facts["已修正"] = corrections
            return facts
        except FieldTypeError as exc:
            facts = dict(exc.facts)
            if corrections:
                facts["已修正"] = corrections
            return {"状态": "参数不对", **facts}
        except CallProblem as exc:
            facts = dict(exc.facts)
            alternatives = alternative_actions(action, kwargs, live.catalog, live.input_text)
            if alternatives:
                facts["可用替代"] = alternatives
            if corrections:
                facts["已修正"] = corrections
            return {"状态": "参数不对", **facts}
        except ValueError as exc:
            return self._nai_adapter.error_result(str(exc))
        # 校验之后才构造真正执行的动作；其余二十个动作不再重复转 schema。
        part = live.parts[action]
        result = await StudioTool(self.plugin, part.name, part.description, part.properties, part.required).execute(
            event, **kwargs
        )
        facts = {}
        if corrections:
            facts["已修正"] = corrections
        return self.merge_facts(result, facts)


# Compact preset browser (GET /presets/page): the categories the response
# groups counts by, the categories a preset can belong to (presets are always
# "style"), the fields the free-text query searches and its term separators.
PAGE_CATEGORIES = ("style", "character", "clothing", "scene", "action", "item", "unclassified")
PAGE_KINDS = ("presets", "fragments", "all")
PAGE_FIELDS = ("name", "description", "artist_prompt", "negative_prompt", "prompt")
PAGE_TERMS = re.compile(r"[\s,，]+")
# Forget acknowledgement watches after this many seconds; a turn never lasts
# that long, so the sweep only exists to keep the dict from growing.
ACK_WATCH_TTL = 180.0
# States where the picture already exists on disk. An acknowledgement that still
# promises "I will send it later" is stale from the moment the image is written,
# so these count as delivered even before the upload is confirmed.
ACK_DELIVERED_STATES = frozenset({"ready", "sending", "done"})

# Every term becomes its own SQL condition, so a pasted paragraph must not turn
# into thousands of them: the first few words are what people actually search.
PAGE_TERM_LIMIT = 12
PAGE_QUERY_LIMIT = 200


def search_terms(query):
    """Split a free-text query into lower-case terms (whitespace or commas)."""
    terms = [term for term in PAGE_TERMS.split(str(query or "").casefold()) if term]
    return terms[:PAGE_TERM_LIMIT]


def search_text(entry):
    """Lower-cased haystack the query terms are matched against."""
    return "\n".join(str(entry.get(field) or "").casefold() for field in PAGE_FIELDS)


def page_rows(document):
    """Flatten a preset document into (kind, category, entry) rows.

    Presets always belong to the "style" category and default-only ones are
    dropped here: they are built-in rows of the full document that the browser
    never lists or counts.

    The plugin itself no longer builds these rows — ``Repository.page`` does
    the same filtering in SQL — but the pure helpers stay for tests and for
    callers that already hold a document.
    """
    rows = [
        ("presets", "style", entry)
        for entry in document.get("presets", ())
        if not entry.get("default_only")
    ]
    rows.extend(
        ("fragments", entry.get("category") or "unclassified", entry)
        for entry in document.get("fragments", ())
    )
    return rows


def preset_page_payload(
    rows,
    texts,
    *,
    model,
    kind,
    category,
    terms,
    favorites,
    offset,
    limit,
):
    """Filter the flattened rows once and cut the requested window.

    Counts ignore ``kind`` and ``category`` on purpose so the sidebar can show
    totals for every category while a single category/kind is displayed.
    """
    counts = {"all": 0}
    counts.update(dict.fromkeys(PAGE_CATEGORIES, 0))
    items = []
    total = 0
    end = offset + limit
    for index, (entry_kind, entry_category, entry) in enumerate(rows):
        if entry.get("model") != model and not entry.get("shared"):
            continue
        if favorites and not entry.get("favorite"):
            continue
        if terms and not all(term in texts[index] for term in terms):
            continue
        counts["all"] += 1
        if entry_category in counts:
            counts[entry_category] += 1
        if category != "all" and entry_category != category:
            continue
        if kind != "all" and entry_kind != kind:
            continue
        position = total
        total += 1
        if offset <= position < end:
            items.append(entry)
    return {
        "counts": counts,
        "total": total,
        "offset": offset,
        "limit": limit,
        # True when rows after this window remain, so the browser can keep paging.
        "has_more": offset + len(items) < total,
        "items": items,
    }


# Bounds for one POST /presets/patch payload. The WebUI sends a handful of
# ops per save, so a larger batch is a client bug or abuse, never an import.
MAX_PATCH_OPS = 512
MAX_PATCH_IDS = 200000
PATCH_KINDS = ("presets", "fragments")
PATCH_ACTIONS = ("upsert", "delete", "favorite", "move", "reorder")
# Only these ops rewrite an entry row; reorder just changes the order list.
PATCH_ROW_ACTIONS = ("upsert", "delete", "favorite", "move")


def patch_ids(op, message="操作 ID 列表无效"):
    """Validate an op's ``ids`` field as a list of unique non-empty strings."""
    values = op.get("ids")
    if not isinstance(values, list) or len(values) > MAX_PATCH_IDS:
        raise ValueError(message)
    for identity in values:
        if not isinstance(identity, str) or not identity:
            raise ValueError(message)
    return list(dict.fromkeys(values))


def entry_scopes(entry):
    """Models whose visible set this entry occupies."""
    return tuple(MODELS) if entry.get("shared") else (entry.get("model", "nai4"),)


def name_index(entries):
    """(model, folded name) -> count, for duplicate-name checks in one pass."""
    index = {}
    for entry in entries:
        add_name(index, entry)
    return index


def add_name(index, entry, delta=1):
    folded = str(entry.get("name", "")).casefold()
    for model in entry_scopes(entry):
        index[(model, folded)] = index.get((model, folded), 0) + delta


def claim_name(index, entry):
    folded = str(entry.get("name", "")).casefold()
    for model in entry_scopes(entry):
        if index.get((model, folded), 0) > 0:
            raise ValueError("同模型内的预设名称不能重复")


def touched_ids(ops):
    """Entry ids whose stored row a patch rewrites."""
    touched = set()
    for op in ops:
        if op.get("op") not in PATCH_ROW_ACTIONS:
            continue
        item = op.get("item")
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            touched.add(item["id"])
        if isinstance(op.get("id"), str):
            touched.add(op["id"])
        for identity in op.get("ids", ()):
            if isinstance(identity, str):
                touched.add(identity)
    return touched


def favorites_only(payload):
    """True when a patch contains only favourite toggles.

    That is the WebUI's star button and the one write that must stay fast on a
    twenty-thousand-row library, so it bypasses the whole-document path.
    """
    if payload.defaults is not None or not payload.ops:
        return False
    return all(
        isinstance(op, dict) and op.get("op") == "favorite" for op in payload.ops
    )


def reorders(ops):
    """True when a patch contains a reorder op, the only one that moves rows.

    Every other op keeps the stored position order, so the repository can skip
    comparing the whole payload order for them.
    """
    return any(isinstance(op, dict) and op.get("op") == "reorder" for op in ops)


def free_name(index, entry):
    """Return a name that no entry in ``index`` occupies, adding (2), (3)..."""
    base = str(entry.get("name", "")).strip() or "未命名"
    scopes = entry_scopes(entry)
    candidate, suffix = base, 2
    while any(index.get((model, candidate.casefold()), 0) for model in scopes):
        candidate = f"{base} ({suffix})"
        suffix += 1
    return candidate


def apply_preset_ops(document, ops, defaults=None):
    """Apply incremental preset edits and return a brand-new document.

    ``document`` (and the repository cache it is copied from) is never mutated:
    a rejected patch raises ``ValueError`` and leaves both exactly as they were,
    so a 422 can never leave a half-applied or corrupted preset list behind.
    Every op is validated before its edit is kept; unknown targets are a 422
    except for ``delete``, where ids that live in the other kind (or were
    already removed) are ignored on purpose.
    """
    if not isinstance(ops, list) or len(ops) > MAX_PATCH_OPS:
        raise ValueError("单次保存的改动过多")
    entries = {
        kind: [dict(entry) for entry in document.get(kind, ())] for kind in PATCH_KINDS
    }
    identities = {kind: {entry.get("id") for entry in entries[kind]} for kind in PATCH_KINDS}
    names = {kind: name_index(entries[kind]) for kind in PATCH_KINDS}
    removed = set()
    for op in ops:
        if not isinstance(op, dict):
            raise ValueError("操作格式无效")
        action = op.get("op")
        if action not in PATCH_ACTIONS:
            raise ValueError("未知操作")
        kind = op.get("kind", "presets")
        if kind not in PATCH_KINDS:
            raise ValueError("条目类型无效")
        # Re-read the list: a previous delete replaced it.
        values = entries[kind]
        if action == "upsert":
            item = op.get("item")
            if not isinstance(item, dict):
                raise ValueError("条目无效")
            identity = item.get("id")
            if not isinstance(identity, str) or not identity:
                raise ValueError("条目标识无效")
            if identity.startswith("builtin-quality-"):
                raise ValueError("内置预设不能修改")
            if kind == "fragments":
                previous = next((entry for entry in values if entry.get("id") == identity), {})
                item = {**{key: previous[key] for key in ("selection_mode", "choices", "locked_index")
                           if key in previous}, **item}
            parsed = Preset.parse(item) if kind == "presets" else Fragment.parse(item)
            normalized = asdict(parsed) if kind == "presets" else fragment_record(parsed)
            if normalized.get("default_only"):
                raise ValueError("默认预设请通过默认预设接口保存")
            other = "fragments" if kind == "presets" else "presets"
            if parsed.id in identities[other]:
                raise ValueError("画风和分类预设 ID 不能重复")
            index = next(
                (position for position, entry in enumerate(values) if entry.get("id") == parsed.id),
                None,
            )
            if index is not None:
                add_name(names[kind], values[index], -1)
            claim_name(names[kind], normalized)
            add_name(names[kind], normalized)
            identities[kind].add(parsed.id)
            if index is None:
                # New entries go first so they stay visible on page one.
                values.insert(0, normalized)
            else:
                values[index] = normalized
        elif action == "delete":
            targets = patch_ids(op)
            if any(identity.startswith("builtin-quality-") for identity in targets):
                raise ValueError("内置预设不能删除")
            kept = []
            for entry in values:
                if entry.get("id") in targets:
                    if entry.get("default_only"):
                        raise ValueError("默认预设请通过默认预设接口删除")
                    add_name(names[kind], entry, -1)
                    identities[kind].discard(entry.get("id"))
                    if kind == "presets":
                        removed.add(entry.get("id"))
                else:
                    kept.append(entry)
            entries[kind] = kept
        elif action == "favorite":
            identity = op.get("id")
            if not isinstance(identity, str) or not identity:
                raise ValueError("收藏的条目标识无效")
            favorite = op.get("favorite")
            if type(favorite) is not bool:
                raise ValueError("收藏状态需为布尔值")
            entry = next((entry for entry in values if entry.get("id") == identity), None)
            if entry is None:
                raise ValueError("收藏的条目不存在")
            entry["favorite"] = favorite
        elif action == "move":
            if kind != "fragments":
                raise ValueError("画风预设没有分类")
            category = op.get("category")
            if category not in CATEGORIES:
                raise ValueError("分类无效")
            targets = patch_ids(op)
            if any(identity not in identities[kind] for identity in targets):
                raise ValueError("要移动的条目不存在")
            moved = set(targets)
            for entry in values:
                if entry.get("id") in moved:
                    entry["category"] = category
        else:
            targets = patch_ids(op)
            if any(identity not in identities[kind] for identity in targets):
                raise ValueError("排序的条目不存在")
            rank = {identity: position for position, identity in enumerate(targets)}
            values.sort(key=lambda entry: rank.get(entry.get("id"), len(rank)))
    merged = dict(document.get("defaults") or {})
    explicit = set()
    if defaults is not None:
        if not isinstance(defaults, dict):
            raise ValueError("默认预设格式无效")
        for model, identity in defaults.items():
            if model not in MODELS:
                raise ValueError("默认预设模型无效")
            if not isinstance(identity, str):
                raise ValueError("默认预设格式无效")
            merged[model] = identity
            explicit.add(model)
    presets_by_id = {entry.get("id"): entry for entry in entries["presets"]}
    selected = {}
    for model in MODELS:
        identity = merged.get(model, "")
        if not isinstance(identity, str) or identity == "none":
            identity = ""
        if identity.startswith("builtin-quality-"):
            if identity != f"builtin-quality-{model}":
                # A builtin of another model (legacy or buggy client write)
                # can never be used here; clearing keeps future saves working.
                identity = ""
        elif identity:
            entry = presets_by_id.get(identity)
            if entry is None or not (entry.get("model") == model or entry.get("shared")):
                if entry is None and identity not in removed and model in explicit:
                    raise ValueError(f"{model} 默认预设不存在或属于其他模型")
                # The patch deleted or re-modelled the current default: a stale
                # client copy is cleared instead of failing the whole save.
                identity = ""
        selected[model] = identity
    return {
        "revision": document.get("revision", 0),
        "presets": entries["presets"],
        "fragments": entries["fragments"],
        "defaults": selected,
    }


# What an ImageRequest accepts. Job rows and per-user snapshots outlive a
# plugin upgrade, so a dict written by another version may carry a key this
# build no longer knows; rebuilding the request must not die on it.
REQUEST_FIELDS = frozenset(ImageRequest.__dataclass_fields__)


def stored_request(snapshot, what="绘图参数"):
    """Rebuild an ImageRequest from a dict written by any plugin version.

    A field added since the row was written simply takes its default. A key
    that no longer exists is dropped instead of raising TypeError, and a row
    that lost a required field reads as a plain user-facing error rather than
    a traceback in the job log.
    """
    if not isinstance(snapshot, dict):
        raise ValueError(f"{what}已损坏，重新画一张就好")
    filtered = {key: value for key, value in snapshot.items() if key in REQUEST_FIELDS}
    try:
        return ImageRequest(**filtered)
    except TypeError as exc:
        raise ValueError(f"{what}缺少必要内容，重新画一张就好") from exc


class _BackupPresets:
    """备份服务用的预设端口：整份读出，保存时带修订号防止覆盖别的窗口。"""

    def __init__(self, repo):
        self.repo = repo

    def read(self):
        return self.repo.presets()

    def export_entries(self):
        return self.repo.backup_preset_entries()

    def iter_export_entries(self):
        """Yield preset and fragment rows without materialising the whole library."""
        for kind in ("presets", "fragments"):
            for entry in self.repo.iter_preset_rows(kind):
                yield {**entry, "kind": kind}

    def merge_stream(self, records, *, limit):
        """Merge a staged backup preset iterator inside one repository transaction."""
        return self.repo.merge_backup_presets(records, limit=limit)

    def save(self, document):
        # 修订号来自本地库；真写坏了也要给一句能看懂的话，而不是让裸 int()
        # 把备份导入变成一条 500。
        try:
            revision = int((document or {}).get("revision", 0))
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("预设库的修订号已损坏，重新载入后再导入") from exc
        return self.repo.save_presets(revision, document)


class _BackupSettings:
    """备份服务用的设置端口：只提供导出，导入的设置由插件层自己应用。"""

    def __init__(self, plugin):
        self.plugin = plugin

    def read(self):
        return canonical(with_defaults(self.plugin.plugin_cfg))


def merge_backup_connections(current, incoming):
    """把备份里的连接并到现有列表：同名保留原编号、密钥与代理。

    备份只带名称、协议和地址，密钥绝不落盘到备份里。同名连接沿用现有那条，
    只更新名称；新连接给新编号并留空密钥，需要用户自己补。备份里标了停用的
    直接跳过，超过上限就整体报错，不偷偷截断。
    """
    records = [
        item for item in incoming
        if isinstance(item, dict) and item.get("enabled", True) is not False
    ]

    def rank(item):
        try:
            return int(item.get("priority", 0))
        except (TypeError, ValueError):
            return 0

    records.sort(key=rank)
    merged, seen = [], set()
    for record in records:
        name = str(record.get("name") or "").strip()
        if not name:
            continue
        found = next(
            (entry for entry in current
             if entry["name"].casefold() == name.casefold() and entry["id"] not in seen),
            None,
        )
        if found is not None:
            merged.append({**found, "name": name})
        else:
            merged.append({
                "id": uuid.uuid4().hex,
                "name": name,
                "protocol": str(record.get("protocol") or "native").strip().lower(),
                "base_url": str(record.get("address") or "").strip(),
                "keys": [],
                "proxy": "",
                "stream": False,
                "cost_limit": True,
                "priority": rank(record),
            })
        seen.add(merged[-1]["id"])
    for entry in current:
        if entry["id"] not in seen:
            merged.append(entry)
    if len(merged) > providers.MAX_CONNECTIONS:
        raise ValueError(
            f"连接太多：备份里加上现有的超过 {providers.MAX_CONNECTIONS} 条，先删几条再导入"
        )
    return merged


class NaiStudio(BasePlugin):
    def __init__(self, ctx, cfg, *, services=None):
        super().__init__(ctx, with_defaults(cfg))
        self.services = services if services is not None else Services()
        self.invocations = KiraInvocationAdapter(getattr(ctx, "session_mgr", None))
        self._tool_scope_memory = ScopeMemory()
        self._completion_tools = {}
        self._tool_blocks = {}
        self._tag_lookup = self.services.tag_lookup(enabled=self.tag_lookup_enabled)
        self._ai_upscaler = ai_upscale.Upscaler()
        self.repo = None
        self.worker = None
        self.asset_store = None
        self.asset_service = None
        self.vibe_cache = None
        self._vibe_cache_bound = False
        self.client = self.services.image_client(self.plugin_cfg.get("connection", {}))
        self.presets_lock = asyncio.Lock()
        self.config_lock = asyncio.Lock()
        self.resolve_lock = asyncio.Lock()
        # Serialized GET /presets payload and preview id list, cached until the
        # document revision or the preview files change.
        self._presets_json = None
        self._preview_ids = None
        self._preview_key = None
        self._preview_version = 0
        # Turns that submitted a batch and still owe the user an acknowledgement.
        self._ack_watch = {}
        self._transfer_cleanup = None
        # Parsed connection list, cached by the serialized connection config.
        self._connection_cache = None
        # Balance and latency answer, cached by the serialized connection config so
        # asking for it twice in a row does not probe every provider twice.
        self._doctor_cache = (0.0, "", {})

    def connection_entries(self):
        """Configured connections in display order, tolerant of a bad config."""
        # 测试里注入的假客户端可能没有 config，这里只做展示名解析，缺了就当作没有连接。
        config = getattr(self.client, "config", None)
        raw = config if isinstance(config, dict) else {}
        key = json.dumps(raw, sort_keys=True, ensure_ascii=False)
        cached = self._connection_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        try:
            entries = providers.load_connections(raw)
        except (TypeError, ValueError):
            entries = []
        self._connection_cache = (key, entries)
        return entries

    def connection_label(self, identifier):
        """Display name of a connection id, always falling back to the id."""
        value = str(identifier or "")
        if not value:
            return ""
        for entry in self.connection_entries():
            if entry["id"] == value:
                return entry["name"] or value
        return value

    def connection_labels(self, rows):
        """Display names for the provider ids used by a batch of jobs."""
        ids = {row[key] for row in rows for key in ("provider", "fallback_from") if row.get(key)}
        if not ids:
            return {}
        labels = {entry["id"]: entry["name"] or entry["id"] for entry in self.connection_entries()}
        return {value: labels.get(str(value), str(value)) for value in ids}

    def health_map(self):
        """Every configured connection plus any runtime counters, side-effect free.

        Connections that never ran still show up with their zero counters, so
        the page can render a row for each one instead of claiming the health
        data is unavailable. The merge reads the snapshot only; nothing here
        creates a health entry or writes to the repository.
        """
        entries = self.connection_entries()
        names = {entry["id"]: entry["name"] or entry["id"] for entry in entries}
        snapshot = self.client.health.snapshot()
        identifiers = [entry["id"] for entry in entries]
        identifiers += [key for key in snapshot if key not in names]
        result = {}
        for identifier in identifiers:
            found = snapshot.get(identifier) or {}
            item = dict(HEALTH_DEFAULTS)
            item.update(found)
            item["latency"] = list(found.get("latency") or [])
            item["name"] = names.get(identifier) or identifier
            attempts = int(item.get("attempts") or 0)
            successes = int(item.get("successes") or 0)
            item["attempts"] = attempts
            item["successes"] = successes
            item["rate"] = round(successes / attempts, 4) if attempts else 0.0
            item["p50_ms"] = p50_ms(item["latency"])
            result[identifier] = item
        return result

    def _bind_vibe_cache(self, cache):
        binder = getattr(self.client, "bind_vibe_cache", None)
        self._vibe_cache_bound = cache is not None and callable(binder)
        if callable(binder):
            binder(cache)

    @staticmethod
    def _cache_error(error):
        logger.warning("编码缓存不可用：%s", type(error).__name__)

    async def initialize(self):
        if self.worker is not None and not self.worker.closed:
            return
        if self.vibe_cache is not None:
            await self.vibe_cache.close()
            self._bind_vibe_cache(None)
        if self.invocations.closed:
            self.invocations = KiraInvocationAdapter(getattr(self.ctx, "session_mgr", None))
            self._ai_upscaler = ai_upscale.Upscaler()
            self._tag_lookup = self.services.tag_lookup(enabled=self.tag_lookup_enabled)
        root = self.ctx.get_plugin_data_dir()
        if root is None:
            raise ValueError("无法定位 NAI Studio 数据目录，请通过 Kira 插件管理器加载")
        self.repo = self.services.repository(root)
        self.uploads = UploadQueue(root, lambda: self.plugin_cfg.get("upload", {}), logger)
        # Health lives in the repository so a restart keeps breaker cooldowns.
        self.client.bind_health(self.repo)
        self.asset_store = self.services.assets(self.repo.connect)
        self.asset_service = self.services.asset_service(
            self.asset_store, self.repo, validate_image=verify_image, image_dimensions=image_size,
        )
        self.asset_api = AssetAPI(self.asset_service, self.invocations.web_caller, self._asset_gallery_image,
                                  thumbnail_image=thumbnail_bytes)
        self.recipe_store = self.services.recipes(self.repo.connect)
        self.recipe_service = self.services.recipe_service(self.recipe_store, self.asset_service)
        self.recipe_api = RecipeAPI(self.recipe_service, self.invocations.web_caller,
                                    default_request=self._default_recipe_request)
        self.picture_service = self.services.picture_application(self.asset_service, self._picture_request_source)
        self.picture_api = PictureAPI(self.picture_service, self.invocations.web_caller)
        self.roll_service = self.services.roll_service(self._roll_source, validate_image=verify_image)
        self.roll_api = RollAPI(self.roll_service, self.invocations.web_caller, batch_limit=self._roll_limit)
        self.gallery_comparison = self.services.gallery_comparison(self._comparison_item)
        self.gallery_comparison_api = GalleryComparisonAPI(self.gallery_comparison, self.invocations.web_caller)
        self.fragment_preparation_api = FragmentPreparationAPI(
            self._fragment_preparation_service, self.invocations.web_caller,
            options=self._fragment_http_options, batch_limit=self._roll_limit, allowed=self._fragment_http_allowed,
        )
        self.backup_store = self.services.backup_store(self.repo.connect)
        self.backup_service = self.services.backup_service(
            self.backup_store, self.repo, validate_image=verify_image, image_dimensions=image_size,
            presets=_BackupPresets(self.repo), settings=_BackupSettings(self),
            gallery=self.repo, gallery_actor=self.invocations.web_caller,
        )
        self.backup_api = BackupAPI(self.backup_service, self.invocations.web_caller)
        self.transfer_store = TransferStore(root)
        self.transfer_api = TransferAPI(
            self.transfer_store,
            self.invocations.web_caller,
            builders={
                "presets": lambda options, path, caller: build_presets_export(
                    self.repo, path, options.get("ids") or None, bool(options.get("bare"))
                ),
                "gallery": lambda options, path, caller: build_gallery_export(
                    self.repo, path, options.get("ids") or None
                ),
                "backup": lambda options, path, caller: build_backup_export(
                    self.backup_service, caller, path, options.get("sections"),
                    TRANSFER_BACKUP_LIMITS,
                ),
            },
            commits={
                "presets": self._commit_preset_transfer,
                "asset": self._commit_asset_transfer,
                "backup": self._commit_backup_transfer,
            },
            max_sizes={
                "presets": TRANSFER_DOCUMENT_BYTES,
                "asset": MAX_ASSET_BYTES,
                "backup": TRANSFER_BACKUP_LIMITS.archive_bytes,
            },
        )
        self.vibe_cache = self.services.vibe_cache(self.asset_store, on_error=self._cache_error)
        try:
            self._bind_vibe_cache(self.vibe_cache)
            self.worker = self.services.worker(
                self.repo, self.plugin_cfg.get("queue", {}), self.process, self.completed
            )
            self.worker.start()
            self.repo.enforce_image_limit(
                int(
                    bounded(
                        self.plugin_cfg.get("queue", {}).get("max_images", 0),
                        "最多保留图片数",
                        0,
                        100000,
                        integer=True,
                    )
                ),
                int(
                    bounded(
                        self.plugin_cfg.get("queue", {}).get("retention_days", 0),
                        "保留天数",
                        0,
                        36500,
                        integer=True,
                    )
                ),
            )
            orphans = self.repo.purge_orphan_images(3600)
            if orphans:
                logger.info("removed orphan images count=%s", orphans)
            stale_previews = self.repo.purge_orphan_previews(0)
            if stale_previews:
                logger.info("removed orphan previews count=%s", stale_previews)
            self.register_global_tools()
            self._transfer_cleanup = asyncio.create_task(
                self.transfer_api.cleanup_periodically()
            )
        except Exception:
            # 启动失败以前只向上抛，日志里什么都没有；先留一份完整堆栈再收尾。
            logger.exception("初始化失败，正在关闭后台任务")
            try:
                if self.worker:
                    await self.worker.close()
            finally:
                await self.vibe_cache.close()
                self._bind_vibe_cache(None)
            raise
        logger.info(
            "initialized author=BA7LCY data=%s workers=%s capacity=%s",
            self.ctx.get_plugin_data_dir(),
            self.option("queue", "workers", 1),
            self.option("queue", "capacity", 1),
        )

    def register_global_tools(self):
        """Expose the tools through Kira's global registry.

        Tools injected only into a request never appear in the tool list the
        prompt shows the model, so the model reports that they do not exist.
        """
        manager = getattr(self.ctx, "tool_mgr", None)
        if manager is None or getattr(self, "_registered_tools", None):
            return
        self._registered_tools = []
        specs = tool_specs(
            enabled=True, allowlisted=True, batch=8, automatic=True,
            models=["nai4", "nai4c", "nai5", "nai5c", "nai5m"],
            extra_effects=self.option("access", "extra_image_tools", False),
            enhance=self.option("access", "enhance", False),
            ai_upscale=self.option("ai_upscale", "enabled", False) is True,
            tag_lookup=self.tag_lookup_enabled(),
            default_model=self.option("access", "default_family", "nai4"),
        )
        spec = project_spec(specs)
        tool = NaiTool(self, spec, catalog=specs)
        manager.register_tool(
            name=spec.name,
            description=spec.description,
            parameters=tool.parameters,
            func=partial(self.run_registered_tool, spec.name),
        )
        self._registered_tools.append(spec.name)

    async def run_registered_tool(self, name, event, **kwargs):
        try:
            self.invocations.event_for_direct_call(event)
        except ValueError as exc:
            return {"状态": "参数不对", "说明": str(exc)}
        tool = next((item for item in self.tools(event) if item.name == name), None)
        if tool is None:
            return {"状态": "不可用", "说明": "NAI 工具当前不可用"}
        try:
            return self.tool_reply(await tool.execute(event, **kwargs))
        except ValueError as exc:
            return {"状态": "参数不对", "说明": str(exc)}

    @staticmethod
    def tool_reply(result):
        """直调回包统一成带「状态」的字典。

        动作没写回包等于用户什么也看不到，所以空回包按缺陷报出来，不编一句话顶上。
        """
        if isinstance(result, dict):
            if "状态" in result:
                return result
            facts = result.get("facts")
            if isinstance(facts, dict) and "状态" in facts:
                return {"状态": facts["状态"], **result}
            # 只读查询本来就只回数据；补一个状态，让调用方不必按动作名猜成败。
            return {"状态": "成功", **result}
        text = result.strip() if isinstance(result, str) else ""
        if not text:
            raise ValueError("回包缺失")
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            # 自己 json.dumps 的回包与直接返回字典走同一套归一，规则只留一份。
            return NaiStudio.tool_reply(parsed)
        return {"状态": "成功", "说明": text}

    async def terminate(self):
        cleanup = self._transfer_cleanup
        self._transfer_cleanup = None
        if cleanup is not None:
            cleanup.cancel()
            try:
                await cleanup
            except asyncio.CancelledError:
                pass
        self.invocations.close()
        self._tool_scope_memory.clear()
        if getattr(self, "uploads", None):
            await self.uploads.close()
        await self._ai_upscaler.close()
        await self._tag_lookup.close()
        manager = getattr(self.ctx, "tool_mgr", None)
        for name in getattr(self, "_registered_tools", ()) or ():
            if manager is not None:
                manager.unregister_tool(name)
        self._registered_tools = []
        try:
            if self.worker:
                await self.worker.close()
        finally:
            if self.vibe_cache is not None:
                await self.vibe_cache.close()
                self._bind_vibe_cache(None)

    def option(self, section, key, default=None):
        return self.plugin_cfg.get(section, {}).get(key, default)

    def model_defaults(self, model):
        """当前用户配置的模型默认值（缺失时用 schema 默认兜底），供继承判定用。"""
        configured = self.plugin_cfg.get(model, {})
        if not isinstance(configured, dict):
            configured = {}
        return {**with_defaults({}).get(model, {}), **configured}

    def message(self, key, default=""):
        return str(self.option("access", key, default) or "").strip()

    def with_prompt(self, fact, key):
        """Return structured facts plus an optional caller instruction."""
        template = self.option("access", key, "")
        text = render_prompt(template, fact)
        if not text:
            return fact
        if PLACEHOLDER in str(template or ""):
            return text
        return json.dumps(
            {"facts": json.loads(fact), "instruction": text},
            ensure_ascii=False,
        )

    @staticmethod
    def user_facing(result):
        """Turn a tool result into user text; never expose raw JSON."""
        try:
            data = json.loads(result)
        except (TypeError, ValueError):
            return str(result)
        if not isinstance(data, dict):
            return str(result)
        instruction = str(data.get("instruction") or "").strip()
        if instruction:
            return instruction
        detail = str(data.get("说明") or data.get("reason") or "").strip()
        if detail:
            return detail
        return "这次没有出图。"

    @staticmethod
    def error_kind(value):
        text = str(value or "").lower()
        if "还没有可用的图片接口" in text or "添加一条连接" in text:
            return "no_connection"
        # Timeouts win over the generic "接口" wording: a hung request is not a
        # provider error, and the user should hear that we waited too long.
        if "timeout" in text or "超时" in text:
            return "timeout"
        if "http" in text or "接口" in text:
            return "provider_error"
        if "没有生成" in text or "未全部完成" in text:
            return "no_image"
        return "internal_error"

    def number(self, section, key, default, low, high):
        """Read an integer option defensively; a blank or hand-edited value must
        not break the request hook (that would hide every tool from the model)."""
        try:
            value = int(self.option(section, key, default))
        except (TypeError, ValueError):
            value = default
        return max(low, min(high, value))

    @staticmethod
    def extra(event):
        if event.extra is None:
            event.extra = {}
        return event.extra

    @staticmethod
    def sender(event):
        if not event.messages or event.messages[-1].sender is None:
            raise ValueError("当前事件没有用户身份")
        return event.messages[-1].sender

    def owner(self, event):
        return hashlib.sha256(f"{event.sid}\0{self.sender(event).user_id}".encode()).hexdigest()

    def allowlisted(self, event):
        ids = {
            str(self.sender(event).user_id),
            f"{event.adapter.name}:{self.sender(event).user_id}",
        }
        return event.sid == "webchat:dm:admin" or bool(
            ids & set(map(str, self.option("access", "allowlist", [])))
        )

    def model_allowed(self, event, model):
        """Accept the model only when the tool list would offer it.

        Permission lives in ``tools()``: what the model can see is what it may
        use. This check is the fallback for a hallucinated or stale call, so it
        reads like a parameter error rather than a permission refusal.
        """
        self._check_model_allowed(model, self.allowlisted(event))

    def _check_model_allowed(self, model, allowlisted):
        mode = self.option("access", "mode", "nai5_allowlist")
        if mode == "public" or allowlisted:
            return
        if mode == "nai5_allowlist" and model != "nai5":
            return
        raise ValueError("模型不在可选范围")

    def allows(self, event, model):
        """Boolean form of :meth:`model_allowed` for routing decisions."""
        try:
            self.model_allowed(event, model)
        except ValueError:
            return False
        return True

    @staticmethod
    def is_completion(event):
        return any((message.extra or {}).get("nai_studio_completion") for message in event.messages)

    @staticmethod
    def builtin_preset(model):
        return Preset.parse(
            {
                "id": f"builtin-quality-{model}",
                "name": BUILTIN_PRESET,
                "model": model,
                "artist_prompt": quality_tags(model),
                "negative_prompt": None,
                "default_only": True,
                "append_quality": True,
            }
        )

    def selected_preset(self, event, model, explicit=None):
        state = self.repo.state(self.owner(event))
        identity = explicit
        if identity is None:
            identity = state.get("presets", {}).get(model)
        if identity is None:
            identity = self.repo.defaults().get(model, "")
        if identity in ("", "none", None):
            return None
        if identity == f"builtin-quality-{model}":
            return self.builtin_preset(model)
        match = self.repo.find_preset(model, identity)
        if match is None:
            raise ValueError("指定预设已不存在，请重新选择")
        return Preset.parse(match)

    async def reference_bytes(self, images, image_index=None):
        """只读所选单张原图，保留元数据；未指定序号时取最新一张。"""
        index = len(images) if image_index is None else image_index
        if type(index) is not int or not 1 <= index <= len(images):
            raise ValueError("图片序号无效，从 1 开始")
        try:
            path = await images[index - 1].to_path()
            data = await asyncio.to_thread(local_bytes, path)
            return await asyncio.to_thread(validate_original_image, data, verify_image)
        except (ValueError, OSError):
            raise ValueError("参考图读取失败，不会改为文生图") from None

    def inline_preset(self, model, value):
        """Resolve an explicit preset by exact id or exact name.

        Artist presets are tried before fragments; inside a kind the longest
        name wins and favourites win ties.  Names are compared verbatim (case
        folded), never fuzzily, and message text is never searched here: the
        caller has to hand the name over.
        """
        wanted = str(value or "").strip()
        if not wanted or wanted.lower() in {"none", "无"}:
            return None, ""
        if wanted == f"builtin-quality-{model}":
            return self.builtin_preset(model), ""
        folded = wanted.casefold()
        for kind in ("presets", "fragments"):
            rows = [
                item
                for item in self.repo.document()[kind]
                if isinstance(item, dict)
                and (item.get("model") == model or item.get("shared"))
                and str(item.get("name", "")).strip().casefold() == folded
            ]
            if not rows:
                continue
            best = max(
                rows,
                key=lambda item: (
                    len(str(item.get("name", ""))),
                    bool(item.get("favorite")),
                ),
            )
            if kind == "fragments":
                logger.info(
                    "inline 预设按分类片段匹配 name=%s id=%s",
                    best.get("name"),
                    best.get("id"),
                )
                return None, str(best.get("prompt", ""))
            logger.info(
                "inline 预设按画风预设匹配 name=%s id=%s",
                best.get("name"),
                best.get("id"),
            )
            return Preset.parse(best), ""
        match = self.repo.find_preset(model, wanted)
        if match is None:
            raise ValueError("指定预设已不存在，请重新选择")
        logger.info(
            "inline 预设按画风预设 ID 匹配 name=%s id=%s",
            match.get("name"),
            match.get("id"),
        )
        return Preset.parse(match), ""

    async def delivery_capability(self, event):
        adapter = self.ctx.adapter_mgr.get_adapter(event.adapter.name)
        if adapter is None:
            raise ValueError("适配器不可用")
        capability = adapter.get_capability(IMCapability)
        if "img" not in (await capability.get_message_metadata()).supported_elements:
            raise ValueError("当前适配器不能发送图片")
        return capability

    def compose_log(self, model, chosen, selected, style, negative, uc_preset, source="设置"):
        """One line showing what the prompt was actually made of."""
        if selected is None:
            default = "无"
        elif selected.id.startswith("builtin-quality-"):
            default = "内置画质"
        else:
            default = f"预设 {selected.id}"
        logger.info(
            "拼装提示词 model=%s 分类=%s 画风=%s 追加画风=%s 排除预设=%s 负向来源=%s 负向=%s",
            model,
            ",".join(item.name for item in chosen) or "无",
            default,
            "是" if style else "否",
            uc_preset,
            source,
            " ".join(str(negative or "").split())[:120] or "无",
        )

    async def _submission_context(self, event, *, check_delivery=True):
        """先固定真实消息来源，再确认当前仍是同一会话代次。"""
        if self.is_completion(event):
            raise ValueError("当前不允许提交生图")
        origin = self.invocations.capture(event)
        if check_delivery:
            await self.delivery_capability(event)
        current = await self.invocations.stored_origin(
            origin, ensure_session=getattr(event, "nai_invocation", None) is None,
        )
        if self.invocations.capture(event).context != origin.context:
            raise ValueError("异步读取后的调用者或原聊天上下文已变化")
        message = event.messages[-1]
        target = {
            "internal_id": current.context.delivery.session_id,
            "sender": asdict(message.sender),
            "self_id": message.self_id,
            "group_name": message.group.group_name if message.group else None,
        }
        return current.context, target

    async def _action_context(self, event, model, expected=None):
        """付费入口在最后一次异步准备之后仍须确认权限和原聊天。"""
        self.model_allowed(event, family(model))
        context, target = await self._submission_context(event)
        if expected is not None and context != expected:
            raise ValueError("准备后的调用者或原聊天上下文已变化")
        self.model_allowed(event, family(model))
        return context, target

    async def submit(
        self,
        event,
        request,
        source,
        count,
        *,
        prefix="",
        raw=False,
        preview="",
        vibe="",
        director=(),
        note="",
        preset="",
        fragments=(),
        source_recipe=None,
        source_roll=None,
        _claim_key="",
        _fragment_plan=None,
        _request_series=None,
        _expected_context=None,
        _source_images=None,
        _fragment_records=None,
    ):
        self.model_allowed(event, family(request.model))
        context, target = await self._submission_context(event)
        if _expected_context is not None and context != _expected_context:
            raise ValueError("片段准备后的调用者或原聊天上下文已变化")
        batch = uuid.uuid4().hex
        if not self.client.connections(include_cooling=True):
            # Nothing to send to: fail before a job exists, so the first answer
            # never promises a picture that cannot arrive. 冷却中的密钥也算可
            # 用：先在冷却里试一遍，总比直接说没有接口好。
            raise RemoteError("还没有可用的图片接口，先添加一条连接")
        vibe_ids = reference_list(vibe)
        series = {} if _fragment_plan is None else {
            "request_series": _request_series,
            "fragment_records": tuple(_fragment_plan.record(index) for index in range(count)),
        }
        if _fragment_records is not None:
            if _fragment_plan is not None:
                raise ValueError("新片段计划与原始选择记录不能同时提交")
            series["fragment_records"] = _fragment_records
        if _source_images is not None:
            series["source_images"] = _source_images
        jobs = self.services.generation_application().jobs(
            request, count, owner=context.caller.owner, sid=event.sid, batch=batch,
            target=target, source=source, prefix=prefix, preset=preset, fragments=fragments,
            raw=raw, preview=preview, vibe=vibe_ids, director=director,
            source_recipe=source_recipe, source_roll=source_roll, **series,
        )
        # 上面的异步读取期间权限可能变化，实际入队前再按当前配置检查。
        self.model_allowed(event, family(request.model))
        accepted_extra = self.extra(event)
        claims = accepted_extra.get("nai_studio_claims", {})
        if _claim_key and (not isinstance(claims, dict) or claims.get(_claim_key) != "preparing"):
            raise ValueError("本次提交防重记录已失效，没有提交图片")
        for job in jobs:
            job.update(policy(self.plugin_cfg.get("upload", {})))
        submission = self.services.submission(self.worker)
        identities = (submission.submit(context, jobs) if _fragment_plan is None
                      else submission.submit(context, jobs, fragment_plan=_fragment_plan))
        # 真正接受后立即确认本次防重，辅助记录失败不能释放已接受的请求。
        accepted_extra["nai_studio_submitted"] = True
        if _claim_key:
            claims[_claim_key] = "submitted"
        warnings = []
        try:
            state = self.repo.state(context.caller.owner)
            state["last_batch"] = list(identities)
            state["last_assets"] = {"vibe": list(vibe_ids), "director": [str(item) for item in director]}
            self.repo.save_state(context.caller.owner, state)
        except Exception as exc:
            warnings.append("任务已入队，但最近批次记录暂未保存；请以任务页为准，请勿重复提交。")
            record_after_accept(logger, logging.ERROR, "已入队批次记录保存失败 batch=%s type=%s", batch, type(exc).__name__)
        try:
            self.remember_ack(event, batch)
        except Exception as exc:
            warnings.append("任务已入队，但接单回复记录暂未保存；请以任务页为准，请勿重复提交。")
            record_after_accept(logger, logging.ERROR, "已入队接单回复记录失败 batch=%s type=%s", batch, type(exc).__name__)
        if not record_after_accept(
            logger, logging.INFO,
            "接单 batch=%s 来源=%s model=%s 张数=%d 预估=%d Anlas ids=%s 提示词=%s",
            batch,
            source,
            request.model,
            count,
            sum(job["anlas"] for job in jobs),
            ",".join(identities),
            " ".join(str(request.prompt or "").split())[:120],
        ):
            warnings.append("任务已入队，但诊断日志暂不可用；请以任务页为准，请勿重复提交。")
        # 保留原有事实字段；已入队不代表已出图，由模型按原句自然转述。
        facts = {"状态": "已提交", "张数": count, "下一步": ACK_QUEUED}
        if note:
            facts["说明"] = note
        if warnings:
            facts["说明"] = " ".join([str(facts.get("说明", "")), *warnings]).strip()
        fact = json.dumps(facts, ensure_ascii=False)
        return fact

    async def nai_generate(
        self,
        event,
        prompt=None,
        model=None,
        count=1,
        preset=None,
        size=None,
        steps=None,
        scale=None,
        strength=_UNSET_INPUT,
        noise=_UNSET_INPUT,
        image_index=None,
        image="",
        previous=False,
        seed=_UNSET_INPUT,
        raw=_UNSET_INPUT,
        fragments=None,
        characters=None,
        characters_from="",
        characters_mode="",
        references=None,
        director=None,
        vibe=False,
        vibe_strength=VIBE_STRENGTH,
        vibe_info=VIBE_INFO,
        vibe_refs="",
        inherit=False,
        enhance=0,
        quality="",
        sampler="",
        noise_schedule="",
        cfg_rescale=None,
        uc_preset="",
        variety_plus=None,
        preview=False,
        asset="",
        asset_mode="",
        recipe="",
        recipe_mode="all",
        selected_fields=(),
        overrides=None,
        inputs=None,
        apply_inputs=None,
        new_combination=False,
        recall=False,
        _edit=False,
        _preview="",
        **_,
    ):
        if references is not None:
            if director is not None:
                raise ValueError("references 和 director 只能填一个")
            director = references
        if type(new_combination) is not bool:
            raise ValueError("new_combination 必须是布尔值")
        if not isinstance(recipe, str):
            raise ValueError("方案编号或名称必须为文字")
        if raw is _UNSET_INPUT:
            raw = bool(recipe)
        if recipe:
            if new_combination:
                raise ValueError("完整方案不重新选分类片段；换组合请沿用原画面描述和片段进行生成")
            for key, value in (("raw", raw), ("vibe", vibe), ("inherit", inherit)):
                if type(value) is not bool:
                    raise ValueError(f"{key} 必须是布尔值")
            if (preset or fragments or characters or characters_from or director or vibe or vibe_refs
                    or inherit or enhance or sampler or noise_schedule or cfg_rescale is not None
                    or uc_preset or variety_plus is not None
                    or image_index is not None or image or previous or recall or _preview):
                raise ValueError("方案生成不能混入预设拼装、附图序号或自动继承；修改参数请用 overrides")
            return await self._generate_recipe(
                event, recipe, prompt=prompt, model=model, count=count, mode=recipe_mode,
                selected_fields=selected_fields, overrides=overrides, inputs=inputs, apply_inputs=apply_inputs,
                size=size, steps=steps, scale=scale, strength=strength, noise=noise, seed=seed,
                preview=preview, asset=asset, asset_mode=asset_mode, edit=_edit, raw=raw, quality=quality,
            )
        if recipe_mode != "all" or selected_fields or overrides is not None or inputs is not None or apply_inputs is not None:
            raise ValueError("方案套用字段需要同时指定 recipe")
        _seed_explicit = seed is not _UNSET_INPUT and seed is not None
        seed = 0 if seed is _UNSET_INPUT else seed
        _strength_explicit = strength is not _UNSET_INPUT
        _noise_explicit = noise is not _UNSET_INPUT
        strength = 0.6 if strength is _UNSET_INPUT else strength
        noise = 0.1 if noise is _UNSET_INPUT else noise
        enhance = enhance_level(0 if enhance is None else enhance)
        if enhance and not self.option("access", "enhance", False):
            raise ValueError("增强放大默认没开：先在设置里打开「增强放大」再用")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 12000:
            raise ValueError("画面描述需为 1-12000 字符")
        for name, value in (
            ("raw", raw),
            ("vibe", vibe),
            ("inherit", inherit),
            ("preview", preview),
            ("previous", previous),
            ("recall", recall),
        ):
            if type(value) is not bool:
                raise ValueError(f"{name} 必须是布尔值")
        parsed_vibes = vibe_entries(vibe_refs, vibe_strength, vibe_info) if vibe_refs else []
        if parsed_vibes:
            vibe = True
        _intent_model, _intent_count = model, count
        requested = model or self.option("access", "default_family", "nai4")
        model = family(requested)
        self.model_allowed(event, model)
        origin = self.invocations.capture(event).context
        if seed is None:
            seed = 0
        if type(seed) is not int or not 0 <= seed <= 4294967295:
            raise ValueError("种子要在 0 到 4294967295 之间")
        # Reject nonsense counts outright, but clamp a too-large roll down to
        # the configured batch ceiling instead of failing the whole request.
        if isinstance(count, bool) or not isinstance(count, int):
            raise ValueError("数量 必须是整数")
        if count < 1:
            raise ValueError("数量 必须大于 0")
        max_count = min(8, self.number("queue", "batch", 4, 1, 8))
        if count > max_count:
            logger.info("张数 count=%d 超过上限 batch=%d，按上限画", count, max_count)
            count = max_count
        if not isinstance(asset, str) or not isinstance(asset_mode, str):
            raise ValueError("素材编号、名称和用法必须是文字")
        if not isinstance(characters_from, str) or not isinstance(characters_mode, str):
            raise ValueError("角色资料编号和用法必须是文字")
        if characters_mode and not characters_from:
            raise ValueError("角色资料用法需要同时指定 characters_from")
        if characters_mode not in ("", "append", "replace"):
            raise ValueError("角色资料用法只有 append 追加、replace 覆盖两种")
        chosen = self.repo.fragments_for(model, fragments)
        dynamic = any(item.selection_mode != "fixed" for item in chosen)
        cached = self.extra(event).get("nai_fragment_prepared", {})
        intent = None
        if dynamic or new_combination or cached:
            intent_values = {
                "prompt": prompt, "model": _intent_model, "count": _intent_count, "preset": preset,
                "fragments": fragments, "size": size, "steps": steps, "scale": scale, "seed": seed,
                "strength": strength, "noise": noise, "characters": characters, "director": director,
                "seed_explicit": bool(inherit and _seed_explicit),
                "vibe": vibe, "vibe_strength": vibe_strength, "vibe_info": vibe_info,
                "vibe_refs": vibe_refs, "inherit": inherit,
                "enhance": enhance, "quality": quality,
                "sampler": sampler, "noise_schedule": noise_schedule, "cfg_rescale": cfg_rescale,
                "uc_preset": uc_preset, "variety_plus": variety_plus,
                "image_index": image_index, "asset": asset, "asset_mode": asset_mode,
                "raw": raw, "edit": _edit, "preview_source": _preview,
            }
            if new_combination:
                intent_values["new_combination"] = True
            intent = fragment_intent(intent_values)
            if intent in self.extra(event).get("nai_studio_claims", {}) and not preview:
                return "本轮相同请求已提交或正在准备，请勿重复调用"
            if isinstance(cached, dict) and intent in cached:
                return await self._generate_fragment_text(
                    event, intent, model, fragments, count, prompt, (), None, (),
                    preview=preview, raw=raw, image_options=None, options=None,
                )
        if new_combination and not any(item.selection_mode in {"sequence", "random"} for item in chosen):
            raise ValueError("换组合需已选择顺序或随机片段；固定和锁定片段不会重新选择")
        named_data = None
        named_mode = ""
        if asset:
            if image_index is not None or director or image:
                raise ValueError("命名素材、附图序号和图库编号只选择一种")
            caller = self.invocations.capture(event).context.caller
            named = await asyncio.to_thread(self.asset_service.resolve_asset, caller, asset)
            named, named_data = await asyncio.to_thread(self.asset_service.read_image, caller, named.id)
            self._recipe_check_caller(event, caller)
            named_mode = asset_mode or ("image" if _edit else named.mode)
            if named_mode not in {"image", "vibe", "director"}:
                raise ValueError("素材用法应为 image、vibe 或 director")
            if vibe and named_mode != "vibe":
                raise ValueError("风格参数和素材用法不一致")
            if _edit and named_mode != "image":
                raise ValueError("改图时素材必须作为底图")
            if named_mode == "vibe":
                vibe = True
        elif asset_mode:
            raise ValueError("素材用法需要同时指定素材")
        if image and image_index is not None:
            raise ValueError("图库编号和附图序号只选择一种")
        if previous and (asset or image or image_index is not None or director):
            raise ValueError("用上一张和素材、图库编号、附图序号、精确参考只选择一种")
        gallery_data = None
        if image:
            if not isinstance(image, str):
                raise ValueError("图库编号必须为文字")
            gallery_data = await asyncio.to_thread(
                self.gallery_reference, event, origin.caller.owner, image
            )
        roles = character_roles(characters, model)
        if characters_from:
            imported = await asyncio.to_thread(
                self.imported_roles, event, origin.caller.owner, characters_from
            )
            roles = imported if characters_mode == "replace" else [*roles, *imported]
            if not roles:
                raise ValueError("这张图里的角色资料是空的，换一张多人图")
            limit = MAX_CHARACTERS[model]
            if len(roles) > limit:
                raise ValueError(f"{model} 最多 {limit} 个角色，这张图的角色加上现在的超过了上限")
        precise = [(1, DirectorReference(), "")] if named_mode == "director" else director_entries(director)
        if precise and not supports(model, "director"):
            raise ValueError("当前模型不支持精确参考")
        if vibe and not supports(model, "vibe"):
            raise ValueError("当前模型不支持风格参考")
        vibe_strength = bounded(
            VIBE_STRENGTH if vibe_strength is None else vibe_strength,
            "vibe_strength",
            0,
            1,
        )
        vibe_info = bounded(
            VIBE_INFO if vibe_info is None else vibe_info, "vibe_info", 0, 1
        )
        if preset:
            selected, inline_style = self.inline_preset(model, preset)
        else:
            selected, inline_style = self.selected_preset(event, model), ""
        settings = self.plugin_cfg.get(model, {})
        centers, labels = character_layout(roles)
        if dynamic or cached:
            if intent in self.extra(event).get("nai_studio_claims", {}) and not preview:
                return "本轮相同请求已提交或正在准备，请勿重复调用"
            if dynamic or (isinstance(cached, dict) and intent in cached):
                return await self._generate_fragment_text(
                    event, intent, model, fragments, count, prompt, chosen, selected, labels,
                    preview=preview, raw=raw,
                    image_options={"named_data": named_data, "named_mode": named_mode, "precise": tuple(precise),
                                   "vibe": vibe, "inherit": inherit, "edit": _edit, "image_index": image_index,
                                   "image": image, "previous": previous,
                                   "strength": strength, "noise": noise, "size": size, "steps": steps, "scale": scale,
                                   "vibe_strength": vibe_strength, "vibe_info": vibe_info,
                                   "vibe_refs": vibe_refs, "preview": _preview,
                                   "enhance": enhance, "quality": quality,
                                   "sampler": sampler, "noise_schedule": noise_schedule,
                                   "cfg_rescale": cfg_rescale, "uc_preset": uc_preset,
                                   "variety_plus": variety_plus,
                                   "strength_explicit": _strength_explicit, "noise_explicit": _noise_explicit,
                                   "seed_explicit": _seed_explicit},
                    options={
                        "requested": requested, "model": model, "settings": dict(settings), "subject": prompt,
                        "selected": selected, "inline_style": inline_style,
                        "role_prompts": tuple(role["prompt"] for role in roles), "centers": centers,
                        "size": size, "steps": steps, "scale": scale, "seed": seed,
                        "strength": strength, "noise": noise,
                        "fit_size": fit_cost if getattr(self.client, "any_cost_limit", lambda: False)() else None,
                    },
                )
        composed = self.services.generation_application().compose(
            requested=requested, model=model, settings=settings, subject=prompt,
            fragment_prompt=join_prompts(*(item.prompt for item in chosen)),
            selected=selected, inline_style=inline_style,
            role_prompts=tuple(role["prompt"] for role in roles), centers=centers,
            size=size, steps=steps, scale=scale, seed=seed, strength=strength, noise=noise,
            fit_size=fit_cost if getattr(self.client, "any_cost_limit", lambda: False)() else None,
        )
        request = self.quality_request(composed.request, quality)
        request = self.sampling_request(
            request, sampler=sampler, noise_schedule=noise_schedule,
            cfg_rescale=cfg_rescale, uc_preset=uc_preset, variety_plus=variety_plus,
        )
        artist_prefix, style = composed.artist_prefix, composed.style
        negative, negative_source = request.negative_prompt, composed.negative_source
        size_in_text = composed.size_in_text
        # 先保留原字节读取参数，再按最终尺寸转码；用途不能由回退路径改变。
        plain = (named_mode == "image" or _edit or previous or enhance > 0
                 or not (vibe or precise or inherit))
        note = ""
        if recall:
            remembered = sampling_memory.recall(
                self.repo.state(origin.caller.owner), event.sid, model
            )
            if not remembered:
                note = "这个会话还没在这个模型上记过参数，这次按设置里的默认值来。"
            else:
                applied = dict(remembered)
                if steps is not None:
                    applied.pop("steps", None)
                if scale is not None:
                    applied.pop("scale", None)
                if applied:
                    try:
                        request = replace(request, **applied)
                    except ValueError:
                        # 过去记下的算法可能在新版本里被收窄，换成设置里的值，不让整单失败。
                        for field in ("sampler", "noise_schedule"):
                            applied.pop(field, None)
                        request = replace(request, **applied)
                        note = "上次记下的生成算法现在不支持，这次按设置里的来：" + (
                            sampling_memory.describe(applied)
                        )
                    else:
                        note = "按上次记下的参数：" + sampling_memory.describe(applied)
        reference_data = None
        source_images = {"image": "", "vibe": [], "parameters": "", "director": []}
        self.compose_log(
            model, chosen, selected, style, negative, request.uc_preset, negative_source
        )
        try:
            skip_reply = named_data is not None or gallery_data is not None or previous
            images = [] if skip_reply else await candidates(event, self.ctx)
        except ValueError as exc:
            if "引用消息未保留" not in str(exc):
                raise
            # 引用失效就停：绝不拿另一张“最近的图”顶替，用户没点名就不换源。
            raise ValueError(
                "引用的那条消息没留下图片，这次不会拿别的图顶替；"
                "重新附图，用 image 填图库编号，或明确说“用上一张”"
            ) from exc
        if named_data is not None:
            reference_data = named_data
        elif gallery_data is not None:
            reference_data = gallery_data
        elif previous:
            reference_data = await asyncio.to_thread(
                self.repo.latest_session_image, event.sid, origin.caller.owner
            )
            if reference_data is None:
                raise ValueError("这个会话还没有能用的上一张图，先画一张或者给个图库编号")
        elif images and (plain or vibe or inherit or image_index is not None):
            reference_data = await self.reference_bytes(images, image_index)
        elif image_index is not None and not images:
            raise ValueError("图片序号无效，从 1 开始")
        elif _edit and reference_data is None:
            raise ValueError("改图需要附图、图库编号，或者明确说用上一张")
        elif reference_data is None and (strength != 0.6 or noise != 0.1):
            raise ValueError("图生图参数需要附图")
        if reference_data is not None:
            await asyncio.to_thread(validate_original_image, reference_data, verify_image)
            source_id = self.repo.reference(origin.caller.owner, reference_data)
            if plain:
                source_images["image"] = source_id
            if inherit:
                source_images["parameters"] = source_id
            if vibe and not parsed_vibes:
                source_images["vibe"].append(source_id)
        if inherit:
            if reference_data is None:
                raise ValueError("继承参数需要附图")
            request, applied = inherit_fragment_request(
                request, inherit_from_metadata(reference_data), self.model_defaults(model),
                size_explicit=bool(size), size_in_text=size_in_text, steps_explicit=steps is not None,
                scale_explicit=scale is not None, seed_explicit=_seed_explicit,
            )
            if not applied:
                note = "参考图没留下生成参数，这次没有继承。"
        if enhance:
            if reference_data is None:
                raise ValueError("增强需要一张底图：用 image 填图库编号、附图，或明确说用上一张")
            width, height = await asyncio.to_thread(image_size, reference_data)
            plan = enhance_plan(model, width, height, enhance)
            request = self.enhance_request(
                request, plan, enhance,
                strength_explicit=_strength_explicit, noise_explicit=_noise_explicit,
            )
        if plain and reference_data is not None:
            prepared_image = await asyncio.to_thread(
                image_bytes, reference_data, (request.width, request.height)
            )
            request = replace(request, reference=self.repo.reference(origin.caller.owner, prepared_image))
        vibe_ids = list(source_images["vibe"])
        if vibe:
            if parsed_vibes:
                resolved, identities = [], []
                for index, reference_item, gallery in parsed_vibes:
                    if index == "all":
                        if not images:
                            raise ValueError("vibe_refs 填 all 需要附图")
                        picked = [
                            await self.reference_bytes(images, number)
                            for number in range(1, len(images) + 1)
                        ]
                    elif gallery:
                        picked = [
                            await asyncio.to_thread(
                                self.gallery_reference, event, origin.caller.owner, gallery
                            )
                        ]
                    else:
                        if not images:
                            raise ValueError("风格参考需要附图")
                        if index > len(images):
                            raise ValueError(
                                f"风格参考的 image_index 超出范围，现在只有 {len(images)} 张附图"
                            )
                        picked = [await self.reference_bytes(images, index)]
                    for data in picked:
                        if len(resolved) >= MAX_VIBE_REFERENCES:
                            raise ValueError(f"风格参考最多 {MAX_VIBE_REFERENCES} 张")
                        await asyncio.to_thread(validate_original_image, data, verify_image)
                        resolved.append(reference_item)
                        identities.append(self.repo.reference(origin.caller.owner, data))
                if not resolved:
                    raise ValueError("vibe_refs 至少要有一张图")
                request = replace(
                    request, vibe=True, vibes=tuple(resolved),
                    vibe_strength=vibe_strength, vibe_info=vibe_info,
                )
                vibe_ids = identities
                source_images["vibe"] = identities
            else:
                if not vibe_ids:
                    raise ValueError("风格参考需要附图")
                request = replace(
                    request, vibe=True, vibe_strength=vibe_strength, vibe_info=vibe_info
                )
        director_ids = []
        if precise:
            director_images = [named_data] if named_data is not None else []
            loaded_gallery = {normalized_handle(image): gallery_data} if gallery_data is not None else {}
            # 命名素材本身就是那张参考图，不再按序号去附图里找。
            for index, item, gallery in (precise if named_data is None else ()):
                if gallery:
                    identity = normalized_handle(gallery)
                    if identity not in loaded_gallery:
                        loaded_gallery[identity] = await asyncio.to_thread(
                            self.gallery_reference, event, origin.caller.owner, gallery
                        )
                    director_images.append(loaded_gallery[identity])
                    continue
                if not images:
                    raise ValueError("精确参考需要附图")
                if index > len(images):
                    raise ValueError(
                        f"精确参考的 image_index 超出范围，现在只有 {len(images)} 张附图"
                    )
                director_images.append(await self.reference_bytes(images, index))
            for data in director_images:
                await asyncio.to_thread(validate_original_image, data, verify_image)
                source_images["director"].append(self.repo.reference(origin.caller.owner, data))
                prepared_image = await asyncio.to_thread(image_bytes, data)
                director_ids.append(self.repo.reference(origin.caller.owner, prepared_image))
            request = replace(request, director=tuple(item for _index, item, _gallery in precise))
        await self._action_context(event, model, origin)
        if preview:
            return json.dumps(
                self.preview_facts(request, count, labels if roles else (), note),
                ensure_ascii=False,
            )
        key = json.dumps(
            {"request": asdict(request), "count": count, "index": image_index, "raw": raw,
             "source_images": source_images},
            sort_keys=True,
        )
        claims = self.extra(event).setdefault("nai_studio_claims", {})
        if key in claims:
            return "本轮相同请求已提交或正在准备，请勿重复调用"
        claims[key] = "preparing"
        try:
            result = await self.submit(
                event,
                request,
                prompt,
                count,
                prefix=artist_prefix,
                raw=raw,
                preview=_preview,
                vibe=vibe_ids,
                director=director_ids,
                note=note,
                preset=selected.name if selected is not None else "",
                fragments=[
                    {"name": item.name, "category": item.category} for item in chosen
                ],
                _claim_key=key,
                _expected_context=origin,
                _source_images=source_images if any(source_images.values()) else None,
            )
            claims[key] = "submitted"
            self._remember_sampling(origin.caller.owner, event.sid, request)
            return result
        finally:
            if claims.get(key) == "preparing":
                claims.pop(key)

    def imported_roles(self, event, owner, image):
        """按图库编号读角色资料，只认图片自带的结构化描述。"""
        data = self.gallery_reference(event, owner, image)
        return [{"prompt": caption, "position": "", "center": center}
                for caption, center in picture_characters(data)]

    async def _fragment_image_source(self, event, context, options):
        """只读本次真实图片一次，原字节独立保存，参数继承不从转码结果读取。"""
        named = options["named_data"]
        if options.get("previous"):
            if named is not None:
                raise ValueError("用上一张和命名素材只选择一种")
            named = await asyncio.to_thread(
                self.repo.latest_session_image, event.sid, context.caller.owner
            )
            if named is None:
                raise ValueError("这个会话还没有能用的上一张图，先画一张或者给个图库编号")
        try:
            images = [] if named is not None else await candidates(event, self.ctx)
        except ValueError as exc:
            if "引用消息未保留" not in str(exc):
                raise
            raise ValueError(
                "引用的那条消息没留下图片，这次不会拿别的图顶替；"
                "重新附图，用 image 填图库编号，或明确说“用上一张”"
            ) from exc
        loaded = {}
        async def read(index=None, gallery=""):
            chosen = normalized_handle(gallery) if gallery else (0 if named is not None else (len(images) if index is None else index))
            if chosen not in loaded:
                if gallery:
                    data = await asyncio.to_thread(
                        self.gallery_reference, event, context.caller.owner, gallery
                    )
                elif named is not None:
                    data = named
                else:
                    if type(chosen) is not int or not 1 <= chosen <= len(images):
                        raise ValueError("图片序号无效，从1开始；不会改为文生图")
                    location = await self.load_picture(images[chosen - 1], 40)
                    data = await asyncio.to_thread(local_bytes, location)
                loaded[chosen] = await asyncio.to_thread(validate_original_image, data, verify_image)
            return loaded[chosen]
        needed = (named is not None or images or options["vibe"] or options["inherit"] or options["precise"]
                  or options["edit"] or options["image_index"] is not None or options.get("image")
                  or options["strength"] != 0.6 or options["noise"] != 0.1)
        selected = await read(options["image_index"], options.get("image", "")) if needed else None
        director_data = tuple([
            await read(index, gallery) for index, _item, gallery in options["precise"]
        ])
        if sum(len(data) for data in loaded.values()) > 128 * 1024 * 1024:
            raise ValueError("本次图片原图合计超过128MB")
        current, _ = await self._submission_context(event, check_delivery=False)
        if current != context:
            raise ValueError("读取图片期间的调用者或原聊天上下文已变化")
        async def store(data):
            return await asyncio.to_thread(self.repo.reference, context.caller.owner, data) if data is not None else ""
        plain = (options["named_mode"] == "image" or options["edit"]
                 or not (options["vibe"] or options["inherit"] or options["precise"]))
        return FragmentImageSource(
            image=await store(selected) if plain else "", vibe=await store(selected) if options["vibe"] else "",
            parameters=await store(selected) if options["inherit"] else "",
            director=tuple([await store(data) for data in director_data]),
            director_fields=tuple(item for _index, item, _gallery in options["precise"]),
            inherit=options["inherit"],
            inherited_fields=tuple(inherit_from_metadata(selected).items()) if options["inherit"] else (),
        )

    def _fragment_original(self, owner, identity):
        data = local_bytes(self.repo.reference_path(identity))
        if hashlib.sha256(owner.encode() + data).hexdigest() != identity:
            raise ValueError("本次图片原件已改变，不能自动更换来源")
        return validate_original_image(data, verify_image)

    def _fragment_preparation_service(self):
        fragments = self.services.fragment_service(self.services.fragments(self.repo), choose_index=secrets.randbelow)
        return self.services.fragment_preparation(fragments, self.services.generation_application())

    def _fragment_http_allowed(self, caller, model):
        mode = self.option("access", "mode", "nai5_allowlist")
        identities = {caller.user_id, f"{caller.platform}:{caller.user_id}"}
        allowed = self.invocations.is_gallery_admin(caller) or bool(
            identities & set(map(str, self.option("access", "allowlist", [])))
        )
        if mode == "public" or allowed or (mode == "nai5_allowlist" and model != "nai5"):
            return
        raise ValueError("模型不在可选范围")

    def _fragment_http_options(self, caller, payload):
        requested = payload.model or self.option("access", "default_family", "nai4")
        model = family(requested)
        self._fragment_http_allowed(caller, model)
        selected, inline_style = self.inline_preset(model, payload.preset)
        return {
            "requested": requested, "model": model, "settings": dict(self.plugin_cfg.get(model, {})),
            "subject": payload.prompt, "selected": selected, "inline_style": inline_style,
            "size": payload.size, "steps": payload.steps, "scale": payload.scale, "seed": payload.seed,
            "fit_size": fit_cost if getattr(self.client, "any_cost_limit", lambda: False)() else None,
        }

    async def _generate_fragment_text(self, event, key, model, references, count, prompt, chosen, selected, labels,
                                      *, preview, raw, image_options, options):
        """计划、原图片和每图最终参数都只准备一次，失败重试不换来源或候选。"""
        extra = self.extra(event)
        claims = extra.setdefault("nai_studio_claims", {})
        cache = extra.setdefault("nai_fragment_prepared", {})
        if not isinstance(claims, dict) or not isinstance(cache, dict):
            raise ValueError("片段准备记录无效")
        if claims.get(key) == "preparing" or (not preview and key in claims):
            return "本轮相同请求已提交或正在准备，请勿重复调用"
        origin = self.invocations.capture(event).context
        if key not in claims:
            claims[key] = "preparing"
        try:
            context, _ = await self._submission_context(event, check_delivery=not preview)
            expected = replace(origin, caller=replace(origin.caller, permission_session_id=context.caller.permission_session_id),
                               delivery=replace(origin.delivery, session_id=context.delivery.session_id))
            if context != expected:
                raise ValueError("片段准备前的调用者或原聊天上下文已变化")
            if not preview and not self.client.connections(include_cooling=True):
                raise RemoteError("还没有可用的图片接口，先添加一条连接")
            prepared = cache.get(key)
            if prepared is None:
                if len(cache) >= 8:
                    raise ValueError("本轮片段准备过多，请在新的消息中重新操作")
                self.model_allowed(event, model)
                metadata = tuple((item.name, item.category) for item in chosen)
                def remember(plan):
                    cache[key] = (context, plan, (), selected.name if selected is not None else "", metadata)
                async def confirm():
                    current, _ = await self._submission_context(event, check_delivery=False)
                    if current != context:
                        raise ValueError("片段准备后的调用者或原聊天上下文已变化")
                    self.model_allowed(event, model)
                async def finish(pictures):
                    if image_options.get("vibe_refs"):
                        raise ValueError(
                            "自动分类片段暂时不能配多张风格参考：先固定分类片段，或去掉 vibe_refs"
                        )
                    source = await self._fragment_image_source(event, context, image_options)
                    level = image_options["enhance"]
                    if level:
                        if not source.image:
                            raise ValueError("增强需要一张底图：用 image 填图库编号或附图")
                        base = await asyncio.to_thread(
                            self._fragment_original, context.caller.owner, source.image
                        )
                        width, height = await asyncio.to_thread(image_size, base)
                        plan = enhance_plan(model, width, height, level)
                        pictures = tuple(
                            replace(item, request=self.enhance_request(
                                item.request, plan, level,
                                strength_explicit=image_options["strength_explicit"],
                                noise_explicit=image_options["noise_explicit"],
                            ))
                            for item in pictures
                        )
                    wanted = image_options["quality"]
                    if wanted:
                        pictures = tuple(
                            replace(item, request=self.quality_request(item.request, wanted))
                            for item in pictures
                        )
                    chosen_sampling = {
                        "sampler": image_options["sampler"],
                        "noise_schedule": image_options["noise_schedule"],
                        "cfg_rescale": image_options["cfg_rescale"],
                        "uc_preset": image_options["uc_preset"],
                        "variety_plus": image_options["variety_plus"],
                    }
                    if any(value not in ("", None) for value in chosen_sampling.values()):
                        pictures = tuple(
                            replace(item, request=self.sampling_request(item.request, **chosen_sampling))
                            for item in pictures
                        )
                    batch = await asyncio.to_thread(
                        prepare_fragment_images, pictures, source,
                        load=partial(self._fragment_original, context.caller.owner), normalize=image_bytes,
                        store=lambda data: self.repo.reference(context.caller.owner, data),
                        defaults=self.model_defaults(model), size_explicit=image_options["size"] is not None,
                        steps_explicit=image_options["steps"] is not None, scale_explicit=image_options["scale"] is not None,
                        seed_explicit=image_options["seed_explicit"],
                        vibe_strength=image_options["vibe_strength"], vibe_info=image_options["vibe_info"],
                    )
                    return replace(batch, labels=tuple(labels), preview=image_options["preview"])
                result = await self._fragment_preparation_service().prepare(
                    context.caller, model, references, count=count, options=options,
                    remember=remember, confirm=confirm, finish=finish,
                )
                prepared = (context, result.plan, result.batch, cache[key][3], metadata)
                cache[key] = prepared
            if (not isinstance(prepared, tuple) or len(prepared) != 5 or prepared[0] != context
                    or not isinstance(prepared[1], PreparedFragments) or prepared[1].caller != context.caller
                    or (prepared[2] != () and not isinstance(prepared[2], FragmentImageBatch))):
                raise ValueError("片段准备与实际调用者、上下文或张数不一致")
            if prepared[2] == ():
                raise ValueError("本轮片段已抽取，但生成参数校验未通过；请在新消息中明确重新准备，不自动换候选")
            _, plan, batch, preset_name, metadata = prepared
            if len(batch.pictures) != count:
                raise ValueError("片段准备与实际张数不一致")
            self.model_allowed(event, plan.model)
            identities = {batch.source.image, batch.source.vibe, batch.source.parameters,
                          *batch.source.director, *batch.director,
                          *(item.request.reference for item in batch.pictures)} - {""}
            for identity in identities:
                await asyncio.to_thread(self._fragment_original, context.caller.owner, identity)
            current, _ = await self._submission_context(event, check_delivery=False)
            if current != context:
                raise ValueError("片段准备后的调用者或原聊天上下文已变化")
            requests = tuple(item.request for item in batch.pictures)
            if preview:
                values = [self.preview_facts(replace(request, seed=(request.seed + index) % 4294967296)
                                            if request.seed else request, 1, batch.labels, batch.notes[index])
                          for index, request in enumerate(requests)]
                facts = self.preview_facts(requests[0], count, batch.labels, batch.notes[0])
                facts["逐图"] = values
                return json.dumps(facts, ensure_ascii=False)
            return await self.submit(
                event, requests[0], prompt, count, prefix=batch.pictures[0].artist_prefix, raw=raw,
                preview=batch.preview, vibe=batch.vibe, director=batch.director,
                note=" ".join(dict.fromkeys(note for note in batch.notes if note)),
                preset=preset_name, fragments=[{"name": name, "category": category} for name, category in metadata],
                _claim_key=key, _fragment_plan=plan, _request_series=requests, _expected_context=context,
                _source_images=batch.source.record() if any((batch.source.image, batch.source.vibe,
                                                            batch.source.parameters, batch.source.director)) else None,
            )
        finally:
            if claims.get(key) == "preparing":
                claims.pop(key)

    @staticmethod
    def sampling_request(request, *, sampler="", noise_schedule="", cfg_rescale=None,
                         uc_preset="", variety_plus=None):
        """按次覆盖生成算法、细节生成方式、强度修正、排除预设与变化加强。

        没填的项沿用设置或方案里的值；填了就必须是当前模型认可的选项，
        不做静默替换，免得调用者以为改了其实没生效。
        """
        values = {}
        if sampler:
            if not isinstance(sampler, str):
                raise ValueError("生成算法要填文字")
            values["sampler"] = sampler.strip()
        if noise_schedule:
            if not isinstance(noise_schedule, str):
                raise ValueError("细节生成方式要填文字")
            values["noise_schedule"] = noise_schedule.strip()
        if cfg_rescale is not None:
            values["cfg_rescale"] = bounded(cfg_rescale, "强度修正", 0, 20)
        if uc_preset:
            if not isinstance(uc_preset, str) or uc_preset not in UC_PRESETS:
                raise ValueError(
                    "排除内容预设需为 heavy、light、humanFocus、furryFocus 或 none"
                )
            values["uc_preset"] = uc_preset
        if variety_plus is not None:
            if type(variety_plus) is not bool:
                raise ValueError("变化加强开关必须是布尔值")
            values["variety_plus"] = variety_plus
        return replace(request, **values) if values else request

    @staticmethod
    def quality_request(request, quality):
        """按用户点名的档位补上质量词；自定义词就原样追加。

        空字符串表示沿用预设自己的画质设置。档位必须在模型支持的列表里，
        不做静默降级：NAI 4.5 没有节约档，直接说清楚。自定义词由本地拼进
        提示词，线上报 none，避免服务端再追加一套质量词。
        """
        if quality is None:
            return request
        if not isinstance(quality, str):
            raise ValueError("画质要填 none、standard、light 或自定义质量词")
        value = quality.strip()
        if not value:
            return request
        name = family(request.model)
        tier = value.lower()
        if tier in ("none", "standard", "light"):
            if tier not in QUALITY_PRESET_TIERS[name]:
                raise ValueError(
                    f"{name} 没有 {tier} 这一档，只能选 "
                    + "、".join(QUALITY_PRESET_TIERS[name])
                )
            tags = quality_tags(request.model, tier)
            wire = quality_preset(request.model, tier)
        else:
            tags, wire = value, "none"
        prompt = request.prompt if not tags or tags in request.prompt else join_prompts(request.prompt, tags)
        return replace(request, prompt=prompt, quality=wire)

    @staticmethod
    def enhance_request(request, plan, level, *, strength_explicit, noise_explicit):
        """把普通请求换成增强请求：换目标尺寸、注入防糊词、套上档位强度。

        用户明确给了 strength/noise 就保留自己的，不明确才用档位表里的值。
        """
        return replace(
            request,
            prompt=enhance_prompt(request.prompt),
            width=plan.width,
            height=plan.height,
            enhance=level,
            enhanced=True,
            upscaled_enhance=plan.max_scale,
            strength=request.strength if strength_explicit else plan.strength,
            noise=request.noise if noise_explicit else plan.noise,
        )

    @staticmethod
    def anlas_facts(request, count):
        """预览里说清这次大概花多少，以及是否落在订阅的免费额度内。

        报价规则和真正入队时用同一份 anlas_cost：精准参考每张五 Anlas、
        第五个起的风格参考每个两 Anlas、风格编码两 Anlas；图生图按强度打折；
        超过单张 140 Anlas 上限时官方接口会直接拒收，所以先在这里提醒。
        这里不做扣费，也不改动请求。
        """
        director = len(request.director)
        wanted = request.vibe_count()
        # 精准参考存在时客户端不发风格参考，这里也不该按带参考报价。
        vibes = 0 if director else wanted
        encodings = vibes if supports(request.model, "vibe_encoding") else 0
        if free_sample(
            request.width,
            request.height,
            request.steps,
            count=count,
            reference=bool(request.reference),
            director=director,
            vibes=vibes,
            encodings=encodings,
            enhanced=bool(request.enhance),
        ):
            return "在免费额度内，这张不花 Anlas"
        # Max 档由服务端放大，请求宽高仍是原图，按 3MP 上限估才不会被低估。
        width, height = request.width, request.height
        if request.upscaled_enhance:
            width, height = 2048, 1536
        each = anlas_cost(
            request.model,
            width,
            height,
            request.steps,
            request.smea,
            request.smea_dyn,
            director=director,
            vibes=vibes,
            encodings=encodings,
        )
        if each == ANLAS_INVALID:
            return "单张会超过 140 Anlas 上限，官方接口不会接，先调小尺寸或步数"
        prefix = "按服务端放大到 3MP 上限算，" if request.upscaled_enhance else ""
        if request.reference and request.strength < 1:
            each = max(math.ceil(each * request.strength), 2)
            prefix += f"按重画强度 {request.strength:g} 算，"
        if count > 1:
            return f"{prefix}每张约 {each} Anlas，{count} 张共 {each * count}"
        return f"{prefix}预计消耗 {each} Anlas"

    @staticmethod
    def preview_facts(request, count, labels=(), note=""):
        facts = {
            "状态": "预览",
            "模型": request.model,
            "正向": request.prompt,
            "负向": request.negative_prompt,
            "尺寸": f"{request.width}x{request.height}",
            "步数": request.steps,
            "缩放": request.scale,
            "采样器": request.sampler,
            "种子": request.seed if request.seed else -1,
            "张数": count,
            "费用": NaiStudio.anlas_facts(request, count),
        }
        if labels:
            facts["角色位置"] = ",".join(labels)
        if request.vibe:
            refs = request.effective_vibes()
            strengths = "/".join(f"{item.strength:g}" for item in refs)
            infos = "/".join(f"{item.info:g}" for item in refs)
            if len(refs) > 1:
                facts["风格参考"] = f"{len(refs)} 张，强度 {strengths}，信息 {infos}"
            else:
                facts["风格参考"] = f"强度 {strengths}，信息 {infos}"
        if request.director:
            facts["精确参考"] = f"{len(request.director)} 张"
        if request.enhance:
            if request.upscaled_enhance:
                facts["增强"] = f"第 {request.enhance} 档，服务端放大到约 3MP"
            else:
                facts["增强"] = f"第 {request.enhance} 档，出图 {request.width}x{request.height}"
        if note:
            facts["说明"] = note
        return facts

    async def nai_edit(self, event, **kwargs):
        return await self.nai_generate(event, **kwargs, _edit=True)

    def _remember_sampling(self, owner, sid, request):
        """把这次请求的六项采样设置记到本人的会话里；记不住也不影响出图。"""
        try:
            state = self.repo.state(owner)
            state["sampling"] = sampling_memory.remember(
                state, sid, family(request.model), request
            )
            self.repo.save_state(owner, state)
        except Exception as exc:
            record_after_accept(
                logger, logging.ERROR,
                "采样记忆保存失败 model=%s type=%s", request.model, type(exc).__name__,
            )

    async def _generate_recipe(self, event, selector, *, prompt=None, model=None, count=1, mode="all",
                               selected_fields=(), overrides=None, inputs=None, apply_inputs=None,
                               size=None, steps=None, scale=None, strength=_UNSET_INPUT, noise=_UNSET_INPUT,
                               seed=_UNSET_INPUT, preview=False, asset="", asset_mode="", edit=False,
                               raw=True, quality=""):
        """方案读取和图片校验先完成，提交时只使用本次不可变准备结果。"""
        caller = self.invocations.capture(event).context.caller
        if type(preview) is not bool:
            raise ValueError("preview 必须是布尔值")
        if type(count) is not int or count < 1:
            raise ValueError("数量必须为正整数")
        count = min(count, min(8, self.number("queue", "batch", 4, 1, 8)))
        if overrides is not None and not isinstance(overrides, dict):
            raise ValueError("overrides 需为绘图参数对象")
        explicit = dict(overrides or {})
        for key, value in (("prompt", prompt), ("model", model), ("steps", steps), ("scale", scale)):
            if value is not None:
                explicit[key] = value
        for key, value in (("strength", strength), ("noise", noise), ("seed", seed)):
            if value is not _UNSET_INPUT:
                explicit[key] = value
        if size is not None:
            explicit["width"], explicit["height"] = dimensions(size)
        selected_inputs = parse_recipe_inputs(inputs) if inputs is not None else None
        if not isinstance(asset, str) or not isinstance(asset_mode, str):
            raise ValueError("素材编号和用法必须为文字")
        if asset:
            if selected_inputs is not None:
                raise ValueError("单素材选择和方案图片对象只选择一种")
            selected = await asyncio.to_thread(self.asset_service.resolve_asset, caller, asset)
            use = asset_mode or ("image" if edit else selected.mode)
            if use not in {"image", "vibe", "director"}:
                raise ValueError("素材用法需为 image、vibe 或 director")
            selected_inputs = RecipeInputs(**{use: (selected.id,) if use == "director" else selected.id})
        elif asset_mode:
            raise ValueError("素材用法需要同时指定素材")
        base = await asyncio.to_thread(self._default_recipe_request, caller, selector)
        self._recipe_check_caller(event, caller)
        prepared = await asyncio.to_thread(
            self.recipe_service.apply, caller, selector, base, mode=mode, selected_fields=selected_fields,
            explicit=explicit, inputs=selected_inputs, apply_inputs=apply_inputs,
        )
        self._recipe_check_caller(event, caller)
        request = self.quality_request(prepared.request, quality)
        self.model_allowed(event, family(request.model))
        if not isinstance(request.prompt, str) or not request.prompt.strip() or len(request.prompt) > 12000:
            raise ValueError("画面描述需为 1-12000 字符")
        if family(request.model) == "nai4" and HAN.search(request.prompt + "\n" + request.negative_prompt):
            raise ValueError("提示词里还有中文，当前模型只收英文 tags，这次没有发请求")
        if edit and prepared.image_data is None:
            raise ValueError("改图需要方案底图或明确选择底图素材")
        if getattr(self.client, "any_cost_limit", lambda: False)():
            width, height = fit_cost(request.width, request.height)
            request = request_snapshot(replace(request, width=width, height=height))
        if preview:
            result = application_record(prepared)
            result["request"].update(width=request.width, height=request.height, prompt=request.prompt,
                                     quality=request.quality)
            result["raw"] = raw
            return json.dumps({**self.preview_facts(request, count), "套用": result}, ensure_ascii=False)
        vibe_id, director_ids = "", []
        if prepared.image_data is not None:
            data = await asyncio.to_thread(image_bytes, prepared.image_data, (request.width, request.height))
            identity = await asyncio.to_thread(self.repo.reference, caller.owner, data)
            request = replace(request, reference=identity)
        if prepared.vibe_data is not None:
            vibe_id = await asyncio.to_thread(self.repo.reference, caller.owner, prepared.vibe_data)
        for data in prepared.director_data:
            normalized = await asyncio.to_thread(image_bytes, data)
            director_ids.append(await asyncio.to_thread(self.repo.reference, caller.owner, normalized))
        self._recipe_check_caller(event, caller)
        key = json.dumps({"request": asdict(request), "count": count, "raw": raw,
                          "vibe": vibe_id, "director": director_ids}, sort_keys=True)
        claims = self.extra(event).setdefault("nai_studio_claims", {})
        if key in claims:
            return "本轮相同请求已提交或正在准备，请勿重复调用"
        claims[key] = "preparing"
        try:
            result = await self.submit(
                event, request, request.prompt, count, raw=raw, vibe=vibe_id, director=director_ids,
                source_recipe={"id": prepared.recipe_id, "revision": prepared.recipe_revision,
                               "inputs": asdict(prepared.inputs)}, _claim_key=key,
            )
            claims[key] = "submitted"
            self._remember_sampling(caller.owner, event.sid, request)
            return result
        finally:
            if claims.get(key) == "preparing":
                claims.pop(key)

    def _default_recipe_request(self, caller, selector):
        """缺省草稿使用当前设置，不把未选择字段冒充方案参数。"""
        recipe = self.recipe_service.resolve(caller, selector) if selector else None
        model = family(self.option("access", "default_family", "nai4"))
        settings = self.plugin_cfg.get(model, {})
        width, height = dimensions(settings.get("size", "832x1216"))
        values = {key: settings[key] for key in (
            "model", "negative_prompt", "uc_preset", "steps", "scale", "sampler", "noise_schedule",
            "cfg_rescale", "smea", "smea_dyn", "variety_plus",
        ) if key in settings}
        values.update(model=settings.get("model", MODELS[model]), prompt=recipe.request.prompt if recipe else "a tree",
                      width=width, height=height)
        return request_snapshot(values)

    def _recipe_check_caller(self, event, caller):
        if self.invocations.capture(event).context.caller != caller:
            raise ValueError("方案调用者已变化，请重新操作")

    def _recipe_gallery_request(self, caller, identity):
        owner = None if self.invocations.is_gallery_admin(caller) else caller.owner
        job = self.repo.job(identity, owner)
        if job is None or job.get("state") != "done":
            raise AssetMissing("图片不存在或不属于当前用户")
        request = stored_request(job.get("request"))
        return replace(request, seed=job.get("seed", request.seed))

    def _picture_request_source(self, caller, kind, selector):
        """图库使用对应实际请求；素材使用原图已有信息，不借用最近一张的参数。"""
        if kind == "gallery":
            self._asset_gallery_image(caller, selector)
            return selector, asdict(self._recipe_gallery_request(caller, selector))
        if kind == "asset":
            asset = self.asset_service.resolve_asset(caller, selector)
            asset, data = self.asset_service.read_image(caller, asset.id)
            return asset.id, image_request_fields(data)
        raise ValueError("图片来源需为图库或已保存素材")

    async def _apply_attached_picture(self, event, caller, fields):
        images = await candidates(event, self.ctx)
        if not images:
            raise ValueError("请附图或明确指定图库/素材来源")
        index = fields.get("image_index", len(images))
        if type(index) is not int or not 1 <= index <= len(images):
            raise ValueError("图片序号无效，从 1 开始")
        path = await self.load_picture(images[index - 1], 40)
        data = await asyncio.to_thread(local_bytes, path)
        await asyncio.to_thread(verify_image, data)
        self._recipe_check_caller(event, caller)
        def reader(actor, kind, selector):
            if actor != caller or kind != "attachment" or selector != str(index):
                raise ValueError("图片来源调用者已变化")
            return str(index), image_request_fields(data)
        service = self.services.picture_application(self.asset_service, reader)
        return service, "attachment", str(index)

    async def nai_recipes(self, event, recipe_action="list", recipe="", query="", offset=0, limit=12, **fields):
        caller = self.invocations.capture(event).context.caller
        if recipe_action == "apply_image":
            permitted = {"image", "asset", "image_index", "base", "recipe_mode", "selected_fields", "overrides", "inputs"}
            if recipe or set(fields) - permitted or not isinstance(fields.get("base"), dict):
                raise ValueError("图片套用需要当前 base 草稿，不能混入方案编号或保存字段")
            image, asset = fields.get("image", ""), fields.get("asset", "")
            if not isinstance(image, str) or not isinstance(asset, str) or (image and asset):
                raise ValueError("图库和素材来源只选择一种")
            if (image or asset) and "image_index" in fields:
                raise ValueError("指定来源后不能同时指定附图序号")
            if image:
                service, kind, selector = self.picture_service, "gallery", self.picked(caller.owner, event=event, image=image)
            elif asset:
                service, kind, selector = self.picture_service, "asset", asset
            else:
                service, kind, selector = await self._apply_attached_picture(event, caller, fields)
            self._recipe_check_caller(event, caller)
            result = await asyncio.to_thread(
                service.apply, caller, kind, selector, fields["base"], mode=fields.get("recipe_mode", "all"),
                selected_fields=fields.get("selected_fields", ()), explicit=fields.get("overrides", {}),
                current_inputs=parse_recipe_inputs(fields.get("inputs", {})),
            )
            self._recipe_check_caller(event, caller)
            return {"状态": "图片参数已准备，尚未保存或生成", **picture_application_record(result)}
        allowed = {"name", "request", "inputs", "seed_policy", "description", "favorite", "tags", "revision",
                   "image", "base", "recipe_mode", "selected_fields", "overrides", "apply_inputs"}
        if set(fields) - allowed:
            raise ValueError("方案操作包含不适用的字段")
        if recipe_action == "list":
            if fields:
                raise ValueError("查询方案只填写搜索和分页字段")
            result = await asyncio.to_thread(self.recipe_service.page, caller, query=query, offset=offset, limit=limit)
            self._recipe_check_caller(event, caller)
            return result
        if recipe_action == "save":
            if not isinstance(fields.get("name"), str) or not fields["name"].strip():
                raise ValueError("保存方案需要名称")
            if recipe or set(fields) & {"base", "recipe_mode", "selected_fields", "overrides", "apply_inputs"}:
                raise ValueError("保存新方案不填写已有编号或套用字段")
            request = fields.pop("request", None)
            image = fields.pop("image", "")
            if request is not None and image:
                raise ValueError("绘图参数和图库来源只选择一种")
            if image:
                identity = self.picked(caller.owner, event=event, image=image)
                request = await asyncio.to_thread(self._recipe_gallery_request, caller, identity)
            elif request is None:
                request = self.repo.state(caller.owner).get("last")
                if request is None:
                    raise ValueError("没有上次生成参数，请明确提供绘图参数或图库来源")
            inputs = parse_recipe_inputs(fields.pop("inputs", {}))
            revision_value = fields.pop("revision", 0)
            self._recipe_check_caller(event, caller)
            saved = await asyncio.to_thread(self.recipe_service.save, caller, request=request, inputs=inputs,
                                             expected_revision=revision_value, **fields)
            self._recipe_check_caller(event, caller)
            return {"状态": "已保存方案", **recipe_record(saved)}
        item = await asyncio.to_thread(self.recipe_service.resolve, caller, recipe)
        self._recipe_check_caller(event, caller)
        if recipe_action == "get":
            if fields:
                raise ValueError("查看方案只填写编号或名称")
            return recipe_record(item)
        if recipe_action == "delete":
            if set(fields) - {"revision"}:
                raise ValueError("删除方案只填写编号和版本")
            removed = await asyncio.to_thread(self.recipe_service.delete, caller, item.id,
                                               expected_revision=fields.get("revision"))
            self._recipe_check_caller(event, caller)
            return {"状态": "已删除方案", "deleted": removed}
        if recipe_action == "update":
            if set(fields) - {"name", "request", "inputs", "seed_policy", "description", "favorite", "tags", "revision"}:
                raise ValueError("编辑方案不能混入其他来源或套用字段")
            revision_value = fields.pop("revision", None)
            request = fields.pop("request", item.request)
            inputs = parse_recipe_inputs(fields.pop("inputs", item.inputs))
            values = {key: fields.pop(key, getattr(item, key)) for key in (
                "name", "seed_policy", "description", "favorite", "tags",
            )}
            saved = await asyncio.to_thread(self.recipe_service.save, caller, request=request, identity=item.id,
                                             expected_revision=revision_value, inputs=inputs, **values)
            self._recipe_check_caller(event, caller)
            return {"状态": "已更新方案", **recipe_record(saved)}
        if recipe_action == "apply":
            if set(fields) - {"base", "inputs", "recipe_mode", "selected_fields", "overrides", "apply_inputs"}:
                raise ValueError("套用方案不能混入保存字段")
            base = fields.get("base")
            if base is None:
                base = self._default_recipe_request(caller, item.id)
            value = await asyncio.to_thread(
                self.recipe_service.apply, caller, item.id, base,
                mode=fields.get("recipe_mode", "all"), selected_fields=fields.get("selected_fields", ()),
                explicit=fields.get("overrides", {}),
                inputs=parse_recipe_inputs(fields["inputs"]) if "inputs" in fields else None,
                apply_inputs=fields.get("apply_inputs"),
            )
            self._recipe_check_caller(event, caller)
            return {"状态": "方案已准备，尚未生成", **application_record(value)}
        raise ValueError("方案操作需为 list、save、get、update、delete 或 apply")

    def _comparison_item(self, caller, identity):
        owner = None if self.invocations.is_gallery_admin(caller) else caller.owner
        job = self.repo.job(identity, owner)
        if job is None:
            raise AssetMissing("比较图片不存在或不属于当前用户")
        try:
            data = local_bytes(self.repo.image_path(identity))
        except (ValueError, OSError) as exc:
            raise AssetMissing("比较原图已丢失或无法读取") from exc
        fields = dict(job["request"]) if isinstance(job.get("request"), dict) else {}
        if job.get("seed") is not None:
            fields["seed"] = job["seed"]
        metadata = normalize_image_metadata(job.get("image_metadata")) or {}
        metadata.update(image_request_fields(data))
        fields.update(metadata)
        return {"id": identity, "fields": fields}

    def _asset_gallery_image(self, caller, identity):
        """图库读取沿用现有管理权限，普通用户只能读自己的记录。"""
        owner = None if self.invocations.is_gallery_admin(caller) else caller.owner
        job = self.repo.job(identity, owner)
        if job is None or job.get("state") != "done":
            raise AssetMissing("图片不存在或不属于当前用户")
        try:
            return local_bytes(self.repo.image_path(identity))
        except (ValueError, OSError) as exc:
            raise AssetMissing("图库原图已丢失或无法读取") from exc

    async def nai_assets(self, event, asset_action="list", asset="", query="", offset=0, limit=12, **fields):
        caller = self.invocations.capture(event).context.caller
        if set(fields) - {"name", "description", "favorite", "tags", "asset_mode", "image", "image_index", "revision"}:
            raise ValueError("素材操作包含不适用的字段")
        if asset_action == "list":
            page = await asyncio.to_thread(self.asset_service.page_assets, caller, query=query, offset=offset, limit=limit)
            if self.invocations.capture(event).context.caller != caller:
                raise ValueError("素材调用者已变化，请重新操作")
            return page
        if asset_action == "save":
            if not isinstance(fields.get("name"), str) or not fields["name"].strip():
                raise ValueError("保存素材需要名称")
            if asset:
                raise ValueError("保存新素材不填写已有素材编号")
            image = fields.pop("image", "")
            index = fields.pop("image_index", None)
            if image:
                if index is not None:
                    raise ValueError("图库编号和附图序号只选一种")
                identity = self.picked(caller.owner, event=event, image=image)
                data = await asyncio.to_thread(self._asset_gallery_image, caller, identity)
            else:
                images = await candidates(event, self.ctx)
                if not images:
                    raise ValueError("请附图或指定图库图片编号")
                index = len(images) if index is None else index
                if type(index) is not int or not 1 <= index <= len(images):
                    raise ValueError("图片序号无效，从 1 开始")
                path = await self.load_picture(images[index - 1], 40)
                data = await asyncio.to_thread(local_bytes, path)
            self.invocations.capture(event)
            fields["mode"] = fields.pop("asset_mode", "image")
            fields["expected_revision"] = fields.pop("revision", 0)
            saved = await asyncio.to_thread(self.asset_service.save_image, caller, data, **fields)
            return {"状态": "已保存素材", **asset_record(saved)}
        item = await asyncio.to_thread(self.asset_service.resolve_asset, caller, asset)
        self.invocations.capture(event)
        if asset_action == "get":
            return asset_record(item)
        if asset_action == "update":
            if set(fields) & {"image", "image_index"}:
                raise ValueError("名称编辑不能更换图片")
            if "asset_mode" in fields:
                fields["mode"] = fields.pop("asset_mode")
            revision_value = fields.pop("revision", None)
            saved = await asyncio.to_thread(self.asset_service.update_metadata, caller, item.id,
                                            expected_revision=revision_value, **fields)
            return {"状态": "已更新素材", **asset_record(saved)}
        if asset_action == "delete":
            if set(fields) - {"revision"}:
                raise ValueError("删除素材仅填写编号和版本")
            removed = await asyncio.to_thread(self.asset_service.delete_asset, caller, item.id,
                                              expected_revision=fields.get("revision"))
            return {"状态": "已删除素材", "deleted": removed}
        raise ValueError("素材操作需为 list、save、get、update 或 delete")

    async def nai_tasks(self, event, **_):
        jobs = self.repo.jobs(self.owner(event))[:10]
        lines = []
        for index, job in enumerate(jobs):
            if index == 0:
                when = "刚"
            elif index == 1:
                when = "上一次"
            else:
                when = f"再往前 {index} 次"
            lines.append(when + self.task_word(job))
        return "\n".join(lines) or "此用户在当前会话没有绘图任务"

    def task_word(self, job):
        """One plain description of a job, no ids and no status labels."""
        state = job.get("state")
        if state == "done":
            return "画好了"
        if state in ACTIVE:
            return "还在画"
        if state == "cancelled":
            return "取消了"
        if state == "uncertain":
            return "画没画成说不准（结果没确认）"
        if state == "send_uncertain" and job.get("upload_failed"):
            return "画好了，但上传未确认，没有发链接"
        if state == "send_uncertain":
            return "画好了但没发出去，说不准（发送没确认）"
        reason = ERROR_LABELS.get(self.error_kind(job.get("error")), "没成")
        return f"没成（{reason}）"

    async def nai_cancel(self, event, task_id="", index=0, all=False, **_):
        if type(all) is not bool:
            raise ValueError("all 必须是布尔值")
        if all and (task_id or index):
            raise ValueError("all=true 不能和 task_id 或 index 同时填写")
        if not all and not task_id and not index:
            raise ValueError("请指定 task_id、index，或明确传 all=true 取消全部活动任务")
        if task_id and index:
            raise ValueError("task_id 和 index 只选一种目标方式")
        if index and not task_id:
            jobs = self.repo.jobs(self.owner(event))[:10]
            if isinstance(index, bool) or not isinstance(index, int):
                raise ValueError("序号 必须是整数")
            if not 1 <= index <= len(jobs):
                raise ValueError(
                    f"任务列表现在只有 {len(jobs)} 条，序号要在 1 到 {len(jobs)} 之间"
                )
            task_id = jobs[index - 1]["id"]
        count = await self.worker.cancel(self.owner(event), task_id)
        return f"取消了 {count} 个本地任务，已提交的远端请求仍可能计费"

    def scope(self, event, owner):
        """Admin chat history matches the gallery; everyone else stays on their own."""
        return None if event is not None and event.sid == "webchat:dm:admin" else owner

    def stored(self, owner, event=None):
        """Pictures still on disk, newest first, scoped like the gallery."""
        return [
            job
            for job in self.repo.jobs(self.scope(event, owner))
            if job.get("state") == "done" and self.repo.image_path(job["id"]).is_file()
        ]

    def picked(self, owner, *, event=None, task_id="", image="", index=None):
        """Resolve whichever way the model named one stored picture."""
        if task_id:
            return str(task_id)
        if image:
            job = self.repo.picture_job(image, self.scope(event, owner))
            if job is None:
                raise ValueError("这个编号没有对应的图片，先找一遍再取")
            return job["id"]
        if index is not None:
            if isinstance(index, bool) or not isinstance(index, int):
                raise ValueError("序号 必须是整数")
            found = self.repo.state(owner).get("find") or []
            if not 1 <= index <= len(found):
                raise ValueError(
                    f"最近一次找图只有 {len(found)} 张，序号要在 1 到 {len(found)} 之间"
                )
            return found[index - 1]
        raise ValueError("要说清取哪一张：传编号或序号")

    def gallery_pick(self, event, owner, image):
        """按图库编号取任务和原图字节；范围和图库一致，普通用户只能取自己的图。"""
        job = self.repo.picture_job(image, self.scope(event, owner))
        if job is None:
            raise ValueError("这个图库编号没有对应的图片，先查一遍再选")
        caller = self.invocations.capture(event).context.caller
        return job, self._asset_gallery_image(caller, job["id"])

    def gallery_reference(self, event, owner, image):
        """只要图片本身时用这个；要记来源就用 gallery_pick。"""
        return self.gallery_pick(event, owner, image)[1]

    def _find_entry(self, job):
        try:
            # 只读命中图的文件头，不把整个原图读进内存，也不把请求尺寸当成成图尺寸。
            with PILImage.open(self.repo.image_path(job["id"])) as picture:
                size = f"{picture.width}×{picture.height}"
        except (OSError, ValueError, PILImage.DecompressionBombError):
            size = "未知"
        return {
            "编号": handle(job["id"]),
            "什么时候": describe_age(job.get("created")),
            "内容": excerpt(job),
            "尺寸": size,
        }

    async def nai_find(self, event, query="", kind="", days_ago=None, date="", limit=8, **_):
        owner = self.owner(event)
        hits = await asyncio.to_thread(
            self.repo.find_pictures,
            self.scope(event, owner),
            query=query,
            kind=kind,
            date=date,
            days_ago=days_ago,
            limit=limit,
        )
        logger.info(
            "找图 原话=%s 翻译=%s 分类=%s 时间=%s 命中=%d",
            query,
            " / ".join(split_terms(query)) or "空",
            kind or "全部",
            date or (f"{days_ago} 天前" if days_ago is not None else "不限"),
            len(hits),
        )
        state = self.repo.state(owner)
        state["find"] = [job["id"] for job in hits]
        self.repo.save_state(owner, state)
        found = await asyncio.to_thread(lambda: [self._find_entry(job) for job in hits])
        return json.dumps({"找到": len(found), "图片": found}, ensure_ascii=False)

    async def nai_retrieve(self, event, task_id="", image="", index=None, **_):
        owner = self.owner(event)
        identity = self.picked(owner, event=event, task_id=task_id, image=image, index=index)
        job = self.repo.job(identity, self.scope(event, owner))
        if not job or not self.repo.image_path(identity).is_file():
            raise ValueError("没有属于当前用户和会话的可取回图片")
        if job["state"] in ACTIVE:
            raise ValueError("任务尚在处理")
        route = policy(self.plugin_cfg.get("upload", {}))
        await self._send_result(event.sid, job, await asyncio.to_thread(self.repo.image_path(identity).read_bytes),
                                route, event.session.internal_id if route["delivery_mode"] == "link" else None, history=True)
        if route["delivery_mode"] == "link":
            return "已发送保存图片的链接，没有重新生成"
        return "已发送保存的图片，没有重新生成"

    async def nai_resend(self, event, index=1, task_index=0, query="", image="", **_):
        owner = self.owner(event)
        state = self.repo.state(owner)
        batch = state.get("last_batch") or []
        listed = None
        if query or image:
            # An old picture is named by what it looks like, never by a task id.
            job = None
            if image:
                job = self.repo.picture_job(image, self.scope(event, owner))
            elif query:
                hits = await asyncio.to_thread(
                    self.repo.find_pictures, self.scope(event, owner), query=query, limit=1
                )
                job = hits[0] if hits else None
            if job is None:
                logger.info("重发 没找到 原话=%s 编号=%s", query, image)
                return json.dumps({"状态": "没有找到"}, ensure_ascii=False)
            batch = [job["id"]]
            index = 1
            listed = job
        elif task_index:
            # "Resend the last one" names a job, not a picture of the batch that
            # happens to be current, so the list the user just saw is the source.
            if isinstance(task_index, bool) or not isinstance(task_index, int):
                raise ValueError("序号 必须是整数")
            jobs = self.repo.jobs(owner)[:10]
            if not 1 <= task_index <= len(jobs):
                raise ValueError(
                    f"任务列表现在只有 {len(jobs)} 条，序号要在 1 到 {len(jobs)} 之间"
                )
            listed = jobs[task_index - 1]
            batch = [listed["id"]]
            index = 1
        if not batch:
            raise ValueError("还没有发过的批次，先画一张再说")
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("序号 必须是整数")
        if not 1 <= index <= len(batch):
            raise ValueError(
                f"上一次提交只有 {len(batch)} 张，序号要在 1 到 {len(batch)} 之间"
            )
        identity = batch[index - 1]
        path = self.repo.image_path(identity)
        if not path.is_file():
            raise ValueError("那张图已经被清理了，重发不了")
        data = await asyncio.to_thread(path.read_bytes)
        route = policy(self.plugin_cfg.get("upload", {}))
        if route["delivery_mode"] == "link":
            job = self.repo.job(identity, self.scope(event, owner))
            if not job:
                raise ValueError("没有属于当前用户的图片")
            await self._send_result(event.sid, job, data, route, event.session.internal_id, history=True)
            return "已重发图片链接，没有重新生成"
        await self.send_image(event.sid, data)
        logger.info(
            "重发 第 %d 张 id=%s 路径=%s 字节=%d 来源=%s",
            index,
            identity,
            path,
            len(data),
            "按内容找的旧图" if listed else "上一次提交",
        )
        if task_index and listed:
            when = f"任务列表第 {task_index} 条"
        elif listed:
            when = "按内容找到的那张"
        else:
            when = f"第 {index} 张"
        return f"{when}又发了一次，没有重新画"

    @staticmethod
    def _upscale_text(event):
        messages = event.messages or []
        if not messages or getattr(messages[-1], "is_notice", False):
            return ""
        return " ".join(element.text for element in messages[-1].chain if isinstance(element, Text))

    def ai_upscale_refusal(self, action, payload, text):
        """AI 超分关着时，本条消息点名要它就别让别的放大顶上。

        只认这条消息里明确的 AI 超分说法；普通「放大」照原样执行。本机放大不拦，
        它本来就不联网，回包会写「本机」。拦在这里而不是各入口里，动作还没加载
        也能立刻给出原因码，模型不必先学会 prepare 才知道这件事。
        """
        if action not in {"ai_upscale", "upscale"}:
            return None
        if self.option("ai_upscale", "enabled", False) is True:
            return None
        if not ai_upscale.requested(text or ""):
            return None
        if action == "ai_upscale":
            return {"状态": "未执行", "原因码": "ai_upscale_off", "动作": "ai_upscale"}
        if payload.get("local"):
            return None
        return {"状态": "拒绝", "原因码": "ai_upscale_substitute", "动作": "upscale"}

    async def nai_ai_upscale(self, event, image="", image_index=None, factor=2, **extra):
        """只处理本条消息点选的一张图，不改用普通放大。"""
        if extra:
            raise ValueError("AI 超分只接受图库编号、附图序号和倍数")
        if self.option("ai_upscale", "enabled", False) is not True:
            # 从工具进来时前面已经拦过；直接调用也回同一份事实，不抛句子。
            return {"状态": "未执行", "原因码": "ai_upscale_off", "动作": "ai_upscale"}
        text = self._upscale_text(event)
        if not ai_upscale.requested(text):
            raise ValueError("请在这条消息明确说「用 AI 超分这张图 2 倍」")
        if type(factor) is not int or factor not in (2, 4):
            raise ValueError("AI 超分只支持 2 倍或 4 倍")
        if not isinstance(image, str) or len(image) > 80:
            raise ValueError("图库编号格式无效")
        where, selected, requested_factor = ai_upscale.selection(text)
        if factor != requested_factor:
            raise ValueError("倍数和本条消息不一致；没说时用 2 倍")
        if image.strip() and image.strip().lower() != where:
            raise ValueError("请在本条消息写出这个图库编号，不会替你挑别的图")
        if image_index is not None and (type(image_index) is not int or image_index != (selected or 1) or where):
            raise ValueError("附图序号和本条消息不一致")
        flags = self.extra(event)
        if flags.get("nai_ai_upscale_started"):
            raise ValueError("这条消息的 AI 超分已提交过，不会再提交")
        config = dict(self.plugin_cfg["ai_upscale"])
        options = ai_upscale.options(config)
        model = self.option("access", "default_family", "nai4")
        context, target = await self._action_context(event, model)
        route = policy(self.plugin_cfg.get("upload", {}))
        source_request, source_id = {}, ""
        if where:
            picked, data = await asyncio.to_thread(self.gallery_pick, event, context.caller.owner, where)
            source_id = picked["id"]
            if isinstance(picked.get("request"), dict):
                source_request = picked["request"]
        else:
            images = await candidates(event, self.ctx, latest_only=True)
            if not images:
                raise ValueError("请在本条消息附图、引用图片，或写图库编号")
            if selected is None and len(images) != 1:
                raise ValueError("有多张候选图，请说清楚要超分第几张")
            data = await reference(images, selected)

        async def check_current():
            await self._action_context(event, model, context)
            if self.plugin_cfg.get("ai_upscale") != config:
                raise ValueError("AI 超分设置在这次操作中改过，请确认后再试")

        async def before_transfer():
            await check_current()
            if flags.get("nai_ai_upscale_started"):
                raise ValueError("这条消息的 AI 超分已提交过，不会再提交")
            flags["nai_ai_upscale_started"] = True

        result = await self._ai_upscaler.run(options, data, factor, before_transfer=before_transfer)
        request = derived_request(source_request, width=result.size[0], height=result.size[1])
        picture = await asyncio.to_thread(picture_metadata, result.data, request) if source_request else result.data
        await check_current()
        job = self.repo.add_finished({
            "owner": context.caller.owner,
            "sid": context.delivery.sid,
            "count": 1,
            "request": request,
            "source": "ai_upscale",
            "raw": True,
            "target": target,
            "derived_from": source_id,
        })
        self.repo.write_image(job["id"], picture)
        try:
            await self._send_result(context.delivery.sid, job, picture, route, context.delivery.session_id)
        except UploadError:
            raise
        except Exception:
            raise ValueError(f"AI 超分图已存到图库 {handle(job['id'])}，聊天发图未确认；不会重新超分") from None
        return (
            f"AI 超分完成：{result.original[0]}×{result.original[1]} → {result.size[0]}×{result.size[1]}，"
            f"已发送{'链接' if route['delivery_mode'] == 'link' else ''}，新图编号 {handle(job['id'])}，原图保留"
        )

    async def nai_upscale(self, event, index=1, image="", local=False, factor=2, **_):
        """Enlarge a gallery picture or one picture of the last batch."""
        if type(local) is not bool:
            raise ValueError("本机放大开关必须是布尔值")
        owner = self.owner(event)
        state = self.repo.state(owner)
        model = (state.get("last") or {}).get("model") or self.option("access", "default_family", "nai4")
        context, target = await self._action_context(event, model)
        route = policy(self.plugin_cfg.get("upload", {}))
        where = str(image or "").strip()
        if where:
            picked, data = await asyncio.to_thread(
                self.gallery_pick, event, owner, where
            )
            identity = picked["id"]
            origin = f"图库 {where}"
        else:
            batch = state.get("last_batch") or []
            if not batch:
                raise ValueError("还没有发过的批次，先画一张或给个图库编号")
            if isinstance(index, bool) or not isinstance(index, int):
                raise ValueError("序号 必须是整数")
            if not 1 <= index <= len(batch):
                raise ValueError(
                    f"上一次提交只有 {len(batch)} 张，序号要在 1 到 {len(batch)} 之间"
                )
            identity = batch[index - 1]
            path = self.repo.image_path(identity)
            if not path.is_file():
                raise ValueError("那张图已经被清理了，放大不了")
            data = await asyncio.to_thread(path.read_bytes)
            picked = await asyncio.to_thread(self.repo.job, identity, owner) or {}
            origin = f"第 {index} 张"
        source_request = picked.get("request") or {}
        width, height = await asyncio.to_thread(image_size, data)
        await self._action_context(event, model, context)
        if local:
            # 接口不可用或使用者明确要求时，在这台机器上放大：只做整数倍重采样，
            # 不联网也不花 Anlas；结果照样写 PNG 元数据、进图库。
            try:
                bigger = await asyncio.to_thread(local_upscale.upscale, data, factor)
            except local_upscale.LocalUpscaleError as exc:
                raise ValueError(str(exc)) from exc
        else:
            try:
                bigger = await self.client.upscale(data, width, height)
            except RemoteError as exc:
                exc.args = (f"放大没有成功：{exc}",)
                raise
        big_width, big_height = await asyncio.to_thread(image_size, bigger)
        request = derived_request(
            source_request, width=big_width, height=big_height
        )
        job = self.repo.add_finished(
            {
                "owner": context.caller.owner,
                "sid": context.delivery.sid,
                "batch": "",
                "count": 1,
                "request": request,
                "source": "upscale",
                "artist": "",
                "raw": True,
                "preview": "",
                "target": target,
                "provider": self.extra(event).get("provider", ""),
                "derived_from": identity,
            }
        )
        bigger = await asyncio.to_thread(picture_metadata, bigger, request)
        self.repo.write_image(job["id"], bigger)
        await self._action_context(event, model, context)
        await self._send_result(context.delivery.sid, job, bigger, route, context.delivery.session_id)
        logger.info(
            "放大 %s 原图=%dx%d 结果=%dx%d 字节=%d id=%s",
            origin,
            width,
            height,
            big_width,
            big_height,
            len(bigger),
            job["id"],
        )
        facts = {
            "状态": "成功",
            "动作": "upscale",
            "编号": handle(job["id"]),
            "宽": big_width,
            "高": big_height,
            "字节": len(bigger),
            "已发送": True,
        }
        if local:
            facts["本机"] = True
        if route["delivery_mode"] == "link":
            facts["投递"] = "只发了链接，未直接发图"
        return facts

    async def nai_augment(
        self,
        event,
        effect="",
        image="",
        index=1,
        mood="",
        prompt="",
        defry=0,
        **_,
    ):
        """Run one picture tool on a picture and keep every picture it returns.

        ``image`` names a gallery handle and wins over ``index``; without it the
        picture comes from the last batch. Emotion, colorize and background
        removal are always available; lineart, sketch, declutter and the local
        pixel snap only after the extra-tools switch is on. Only emotion takes
        ``mood`` (one of the 24 official words) and a prompt; colorize takes a
        prompt; the rest take neither. Pixel snap processes the source locally. The
        three pictures of a background removal are stored and sent in the
        official order (masked, generated, blend).
        """
        action = str(effect or "").strip()
        offered = self.augment_actions()
        if not action:
            raise ValueError(
                "要说清用哪个图片工具："
                + "、".join(f"{item} {AUGMENT_TITLES[item]}" for item in offered)
            )
        if action not in offered:
            if action in AUGMENT_EXTRA_ACTIONS or action == AUGMENT_LOCAL_ACTION:
                raise ValueError(
                    "这项图片工具默认没开：先在设置里打开「额外图片工具」再用"
                )
            raise ValueError(
                "图片工具只有 "
                + "、".join(offered)
                + (" 三种" if len(offered) == 3 else " 七种")
                + "，换一个"
            )
        extra = str(prompt or "").strip()
        if action == "emotion":
            mood = str(mood or "").strip()
            if mood not in AUGMENT_EMOTIONS:
                raise ValueError(
                    "情绪要从 24 个英文词里挑一个，happy、sad、surprised 这些都行"
                )
            # 官网格式是「情绪;;附加提示词」；附加留空也保留分隔符。
            word = f"{mood};;{extra}"
        elif action == "colorize":
            word = extra
        else:
            word = ""
        keep = bounded(defry, "defry", 0, 5, integer=True)
        owner = self.owner(event)
        state = self.repo.state(owner)
        model = (state.get("last") or {}).get("model") or self.option(
            "access", "default_family", "nai4"
        )
        context, target = await self._action_context(event, model)
        route = policy(self.plugin_cfg.get("upload", {}))
        # 图库卡片会拿任务请求补参数；从图库选图时用那张图自己的请求，
        # 免得卡片把上一次生成的提示词、步数、种子算到这张图上。
        where = str(image or "").strip()
        if where:
            picked, data = await asyncio.to_thread(
                self.gallery_pick, event, owner, where
            )
            identity = picked["id"]
            origin = f"图库 {where}"
        else:
            batch = state.get("last_batch") or []
            if not batch:
                raise ValueError("还没有发过的批次，先画一张或给个图库编号")
            if isinstance(index, bool) or not isinstance(index, int):
                raise ValueError("序号 必须是整数")
            if not 1 <= index <= len(batch):
                raise ValueError(
                    f"上一次提交只有 {len(batch)} 张，序号要在 1 到 {len(batch)} 之间"
                )
            identity = batch[index - 1]
            path = self.repo.image_path(identity)
            if not path.is_file():
                raise ValueError("那张图已经被清理了，做不了图片工具")
            data = await asyncio.to_thread(path.read_bytes)
            picked = await asyncio.to_thread(self.repo.job, identity, owner) or {}
            origin = f"第 {index} 张"
        source_request = picked.get("request") or {}
        width, height = await asyncio.to_thread(image_size, data)
        await self._action_context(event, model, context)
        if action == AUGMENT_LOCAL_ACTION:
            # 像素对齐在本地算，不向生成服务传原图，也不花 Anlas。
            from .core.pixel_snap import PixelSnapError, snap

            try:
                pictures = [await asyncio.to_thread(snap, data)]
            except PixelSnapError as exc:
                raise ValueError(str(exc)) from exc
        else:
            try:
                pictures = await self.client.augment(
                    data, width, height, action, prompt=word, defry=keep
                )
            except RemoteError as exc:
                exc.args = (f"图片工具没有成功：{exc}",)
                raise
        variants = AUGMENT_VARIANTS.get(action, ())
        saved = []
        delivery_errors = []
        for position, picture in enumerate(pictures):
            # 每张按自己的实际尺寸记，去背景三张也各记各的。
            made_width, made_height = await asyncio.to_thread(image_size, picture)
            request = derived_request(
                source_request, width=made_width, height=made_height
            )
            made = self.repo.add_finished(
                {
                    "owner": context.caller.owner,
                    "sid": context.delivery.sid,
                    "batch": "",
                    "count": 1,
                    "request": request,
                    "source": "augment",
                    "artist": "",
                    "raw": True,
                    "preview": "",
                    "target": target,
                    "provider": self.extra(event).get("provider", ""),
                    "derived_from": identity,
                }
            )
            picture = await asyncio.to_thread(picture_metadata, picture, request)
            self.repo.write_image(made["id"], picture)
            # 三张图各自是一条任务、各自发一次；发送前再核一次聊天仍有效。
            await self._action_context(event, model, context)
            try:
                await self._send_result(context.delivery.sid, made, picture, route, context.delivery.session_id)
            except UploadError as exc:
                delivery_errors.append(f"第 {position + 1} 张：{exc}")
            saved.append(
                {
                    "id": made["id"],
                    "variant": variants[position] if position < len(variants) else "",
                    "bytes": len(picture),
                    "width": made_width,
                    "height": made_height,
                }
            )
        logger.info(
            "图片工具 %s 来源=%s 尺寸=%dx%d 出图=%d ids=%s",
            action,
            origin,
            width,
            height,
            len(saved),
            ",".join(item["id"] for item in saved),
        )
        products = []
        for item in saved:
            entry = {
                "编号": handle(item["id"]),
                "宽": item["width"],
                "高": item["height"],
                "字节": item["bytes"],
            }
            if item["variant"]:
                entry["类型"] = item["variant"]
            products.append(entry)
        if len(products) == 1:
            facts = {"状态": "成功", "动作": "augment", **products[0]}
        else:
            facts = {"状态": "成功", "动作": "augment", "产物": products}
        if action == AUGMENT_LOCAL_ACTION:
            # 像素对齐在本机算，不经过接口也不花钱。
            facts["本机"] = True
        else:
            # 官方按「这张图的名义尺寸跑 28 步」估价，去背景三张按 3 倍加 5 算。
            facts["费用"] = augment_cost(width, height, action)
        if route["delivery_mode"] == "link":
            facts["已确认链接数"] = len(saved) - len(delivery_errors)
            facts["投递"] = "只投递链接，未直接发图"
            if delivery_errors:
                facts["状态"] = "已生成，部分投递未确认" if facts["已确认链接数"] else "已生成，投递未确认"
                facts["说明"] = delivery_errors
        return facts

    def augment_actions(self):
        """当前设置下可用的图片工具。

        改表情、上色、去背景一直开着；线稿化、草图、清理杂物要花 Anlas，
        像素对齐只对像素画有用，都放在设置开关后面，默认关。
        """
        if self.option("access", "extra_image_tools", False):
            return AUGMENT_ACTIONS + (AUGMENT_LOCAL_ACTION,)
        return AUGMENT_BASE_ACTIONS

    async def nai_outpaint(
        self,
        event,
        image="",
        index=1,
        direction="all",
        percent=25,
        prompt="",
        model=None,
        steps=None,
        seed=0,
        **_,
    ):
        """往边上长出一块新画布，把新画的部分和原图拼成一张更大的图。

        ``image`` 给图库编号，不给就用最近一次提交的第 ``index`` 张。
        画布朝 ``direction`` 方向扩 ``percent`` 百分比，扩展区留透明，
        连同蒙版一起交给局部重画；出来后按画布尺寸存成新图，不裁回原尺寸。
        """
        owner = self.owner(event)
        state = self.repo.state(owner)
        requested = (
            model
            or (state.get("last") or {}).get("model")
            or self.option("access", "default_family", "nai4")
        )
        context, target = await self._action_context(event, requested)
        route = policy(self.plugin_cfg.get("upload", {}))
        text = str(prompt or "").strip()
        if len(text) > 4000:
            raise ValueError("扩图描述最多 4000 字符")
        seed = 0 if seed is None else seed
        if type(seed) is not int or not 0 <= seed <= 4294967295:
            raise ValueError("种子要在 0 到 4294967295 之间")
        where = str(image or "").strip()
        if where:
            picked, data = await asyncio.to_thread(
                self.gallery_pick, event, owner, where
            )
            identity = picked["id"]
        else:
            batch = state.get("last_batch") or []
            if not batch:
                raise ValueError("还没有发过的批次，先画一张或给个图库编号")
            if isinstance(index, bool) or not isinstance(index, int):
                raise ValueError("序号 必须是整数")
            if not 1 <= index <= len(batch):
                raise ValueError(
                    f"上一次提交只有 {len(batch)} 张，序号要在 1 到 {len(batch)} 之间"
                )
            identity = batch[index - 1]
            path = self.repo.image_path(identity)
            if not path.is_file():
                raise ValueError("那张图已经被清理了，做不了扩图")
            data = await asyncio.to_thread(path.read_bytes)
            if not text:
                picked = await asyncio.to_thread(self.repo.job, identity, owner)
        if not text:
            source_request = (picked or {}).get("request") or {}
            text = str(source_request.get("prompt") or "").strip()
        if not text:
            raise ValueError("扩图要写一句扩出来画什么，比如「延伸的草地和天空」")
        width, height = await asyncio.to_thread(image_size, data)
        try:
            frame = await asyncio.to_thread(
                outpaint.plan, (width, height), direction=direction, percent=percent
            )
            canvas, mask_data = await asyncio.to_thread(outpaint.prepare, data, frame)
        except ValueError as exc:
            raise ValueError(f"扩图没算好：{exc}") from exc
        family_name = family(requested)
        self.model_allowed(event, family_name)
        settings = self.plugin_cfg.get(family_name, {})
        wire_model = (
            model_id(requested)
            if requested != family_name
            else settings.get("model", MODELS[family_name])
        )
        negative = settings.get("negative_prompt", "")
        if family(wire_model) == "nai4" and HAN.search(text + "\n" + negative):
            raise ValueError(
                "提示词里还有中文，NAI 4.5 只收英文 tags：先翻成英文再提交，"
                "这次没有发请求，也没有扣费"
            )
        keep = (
            settings.get("steps", 23 if family_name == "nai4" else 28)
            if steps is None
            else bounded(steps, "步数", 1, 28, integer=True)
        )
        request = ImageRequest(
            model=wire_model,
            prompt=text,
            negative_prompt=negative,
            uc_preset=settings.get("uc_preset", "none"),
            width=frame.width,
            height=frame.height,
            steps=keep,
            scale=settings.get("scale", 5),
            sampler=settings.get("sampler", "k_euler_ancestral"),
            noise_schedule=settings.get("noise_schedule", "karras"),
            cfg_rescale=settings.get("cfg_rescale", 0),
            seed=seed,
            strength=1.0,
            noise=0.0,
            outpaint=True,
        )
        notes = []
        await self._action_context(event, wire_model, context)
        try:
            drawn, provider, _fallback, actual_seed = await self.client.generate(
                request, reference=canvas, notes=notes, mask=mask_data
            )
        except RemoteError as exc:
            exc.args = (f"扩图没有成功：{exc}",)
            raise
        picture = await asyncio.to_thread(outpaint.restore, data, drawn, frame)
        request = replace(request, seed=actual_seed)
        picture = await asyncio.to_thread(picture_metadata, picture, request)
        job = self.repo.add_finished(
            {
                "owner": context.caller.owner,
                "sid": context.delivery.sid,
                "batch": "",
                "count": 1,
                "request": asdict(request),
                "source": "outpaint",
                "artist": "",
                "raw": True,
                "preview": "",
                "target": target,
                "provider": provider,
                "derived_from": identity,
            }
        )
        self.repo.write_image(job["id"], picture)
        await self._action_context(event, wire_model, context)
        await self._send_result(context.delivery.sid, job, picture, route, context.delivery.session_id)
        logger.info(
            "扩图 provider=%s 画布=%sx%s 原图=%sx%s 种子=%d 字节=%d id=%s",
            self.connection_label(provider),
            frame.width,
            frame.height,
            frame.source_width,
            frame.source_height,
            actual_seed,
            len(picture),
            job["id"],
        )
        made_width, made_height = await asyncio.to_thread(image_size, picture)
        facts = {
            "状态": "成功",
            "动作": "outpaint",
            "编号": handle(job["id"]),
            "宽": made_width,
            "高": made_height,
            "字节": len(picture),
            "已发送": True,
            "种子": actual_seed,
        }
        if notes:
            facts["备注"] = "；".join(notes)
        if route["delivery_mode"] == "link":
            facts["投递"] = "只发了链接，未直接发图"
        return facts

    async def nai_inpaint(
        self,
        event,
        prompt,
        image_index=None,
        image="",
        marked="",
        mask="",
        task="",
        size=None,
        model=None,
        seed=0,
        strength=1.0,
        focus=True,
        **_,
    ):
        """只重画标记或显式蒙版选中的区域，保存快照并保持其余地方不动。"""
        requested = model or self.option("access", "default_family", "nai4")
        context, target = await self._action_context(event, requested)
        route = policy(self.plugin_cfg.get("upload", {}))
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4000:
            raise ValueError("画面描述需为 1-4000 字符")
        if image_index is not None and (
            isinstance(image_index, bool) or not isinstance(image_index, int)
        ):
            raise ValueError("图片序号 必须是整数")
        seed = 0 if seed is None else seed
        if type(seed) is not int or not 0 <= seed <= 4294967295:
            raise ValueError("种子要在 0 到 4294967295 之间")
        strength = bounded(strength, "strength", 0, 1)
        if type(focus) is not bool:
            raise ValueError("聚焦重绘开关必须是布尔值")
        if not isinstance(task, str):
            raise ValueError("上一次重画的编号必须是文字")
        for label, selector in (("原图编号", image), ("标记图编号", marked), ("蒙版素材编号", mask)):
            if not isinstance(selector, str):
                raise ValueError(f"{label}必须是文字")
        if mask and (not image or marked or task or image_index is not None):
            raise ValueError("蒙版素材要和 image 原图编号一起用，与 marked、task、附图序号只选择一种")
        gallery = bool(image or marked)
        if gallery and image_index is not None:
            raise ValueError("图库编号和附图序号只选择一种")
        if task and (gallery or image_index is not None):
            raise ValueError("接着改同一块地方和附图、图库编号只选择一种")
        images = [] if gallery or task else await candidates(event, self.ctx)
        if not images and not gallery and not task:
            raise ValueError("没有可用的图，先发一张带标记的图")
        original = None
        if task:
            marked_bytes, saved_mask = await asyncio.to_thread(
                self.reuse_inpaint, event, task
            )
            # 存下来的蒙版就是上次找到的圈，直接当成已找到继续用。
            mark = marks.Mark(saved_mask, "saved", 1.0, "沿用上次的蒙版")
        elif mask:
            original = await asyncio.to_thread(
                self.gallery_reference, event, context.caller.owner, image
            )
            asset, mask_bytes = await asyncio.to_thread(
                self.asset_service.read_image, context.caller, mask
            )
            if asset.mode != "image":
                raise ValueError("蒙版请选择图片素材，不是风格参考素材")
            original_size = await asyncio.to_thread(image_size, original)
            mark = await asyncio.to_thread(marks.from_mask, mask_bytes, original_size)
            marked_bytes = original
        elif gallery:
            # 图库编号两图一组：image 是原图、marked 是画了标记的那张；
            # 只给 marked 时按单图形状找圈。
            if not marked:
                raise ValueError("按图库编号重画时还要给 marked，填画了标记的那张图的编号")
            owner = self.owner(event)
            marked_bytes = await asyncio.to_thread(self.gallery_reference, event, owner, marked)
            if image:
                original = await asyncio.to_thread(self.gallery_reference, event, owner, image)
        else:
            if image_index is None:
                # People send the clean copy first and the marked copy second.
                index = len(images)
            else:
                if not 1 <= image_index <= len(images):
                    raise ValueError(
                        f"只有 {len(images)} 张图，序号要在 1 到 {len(images)} 之间"
                    )
                index = image_index
            marked_bytes = await reference(images, index=index)
            if len(images) > 1:
                # Two pictures make the mask color-independent: everything that
                # changed is the mark, whatever pen the user picked.
                other = next(
                    position
                    for position in range(1, len(images) + 1)
                    if position != index
                )
                original = await reference(images, index=other)
        marked = marked_bytes
        if task or mask:
            # 保存的蒙版和画布蒙版都是最终选区，不重新猜圈。
            pass
        elif original is not None:
            mark = await asyncio.to_thread(marks.from_difference, original, marked)
        else:
            allow_block = any(
                word in prompt for word in ("色块", "涂", "填", "block", "paint")
            )
            mark = await asyncio.to_thread(
                marks.detect, marked, allow_block=allow_block
            )
        if not mark.found:
            logger.info(
                "inpaint detect bytes=%d kind=%s score=%.2f detail=%s",
                len(marked),
                mark.kind,
                mark.confidence,
                mark.reason,
            )
            return json.dumps(
                {
                    "状态": "没画成",
                    "原因": "没找到圈或色块",
                    "说明": "把原图和画好标记的图一起发，或者把圈画粗一点",
                },
                ensure_ascii=False,
            )
        grow = self.option("access", "mask_grow", 0)
        if type(grow) is not int or not 0 <= grow <= marks.MAX_BRUSH_PIXELS:
            raise ValueError("蒙版扩张需为 0 到 64 的整数")
        padding = self.option("access", "inpaint_padding", 96)
        try:
            padding = focused_inpaint.clamp_padding(padding)
        except ValueError as exc:
            raise ValueError(f"留白设置不对：{exc}") from exc
        if grow and not (task or mask):
            # 自动找圈时才补缺口和外扩；续改与画布蒙版已是最终选区，不能重复扩大。
            try:
                mark = replace(
                    mark,
                    mask=await asyncio.to_thread(
                        marks.brush_mask, mark.mask, dilate=grow, close=grow
                    ),
                )
            except ValueError as exc:
                return json.dumps(
                    {
                        "状态": "没画成",
                        "原因": "蒙版扩张设置不对",
                        "说明": str(exc),
                    },
                    ensure_ascii=False,
                )
        family_name = family(requested)
        self.model_allowed(event, family_name)
        settings = self.plugin_cfg.get(family_name, {})
        wire_model = (
            model_id(requested)
            if requested != family_name
            else settings.get("model", MODELS[family_name])
        )
        negative = settings.get("negative_prompt", "")
        if family(wire_model) == "nai4" and HAN.search(prompt + "\n" + negative):
            raise ValueError(
                "提示词里还有中文，NAI 4.5 只收英文 tags：先翻成英文再提交，"
                "这次没有发请求，也没有扣费"
            )
        # With two pictures the clean one is the base: the marked copy only
        # supplies the mask, so the pen stroke never reaches the model.
        clean = original or marked
        source_width, source_height = await asyncio.to_thread(image_size, marked)
        focus_plan = None
        base = clean
        if focus:
            if size:
                raise ValueError("size 和聚焦重绘不能同时用：要固定请求尺寸就加 focus=false")
            # 单张标记图时先把笔迹糊掉，免得裁出来的底图还带着圈。
            if original is None:
                base = (
                    await asyncio.to_thread(
                        marks.prepare,
                        clean,
                        mark.mask,
                        source_width,
                        source_height,
                        erase=True,
                    )
                )[0]
            area_limit = (
                focused_inpaint.FOCUSED_TARGET_AREA_PIXELS
                if getattr(self.client, "any_cost_limit", lambda: False)()
                else focused_inpaint.MAX_REQUEST_AREA_PIXELS
            )
            try:
                picture, mask_data, focus_plan = await asyncio.to_thread(
                    focused_inpaint.prepare,
                    base,
                    mark.mask,
                    padding=padding,
                    area_limit=area_limit,
                )
            except ValueError as exc:
                return json.dumps(
                    {"状态": "没画成", "原因": "聚焦重绘没算好", "说明": str(exc)},
                    ensure_ascii=False,
                )
            width, height = focus_plan.width, focus_plan.height
        else:
            width, height = source_width, source_height
            if size:
                width, height = dimensions(size)
            else:
                width, height = max(64, width // 64 * 64), max(64, height // 64 * 64)
            if getattr(self.client, "any_cost_limit", lambda: False)():
                width, height = fit_cost(width, height)
            if width * height > 4_194_304:
                raise ValueError("底图太大，局部重画最多 4MP")
        request = ImageRequest(
            model=wire_model,
            prompt=prompt,
            negative_prompt=negative,
            uc_preset=settings.get("uc_preset", "none"),
            width=width,
            height=height,
            steps=settings.get("steps", 23 if family_name == "nai4" else 28),
            scale=settings.get("scale", 5),
            sampler=settings.get("sampler", "k_euler_ancestral"),
            noise_schedule=settings.get("noise_schedule", "karras"),
            cfg_rescale=settings.get("cfg_rescale", 0),
            seed=seed,
            strength=strength,
            noise=0.0,
        )
        if focus_plan is None:
            try:
                picture, mask_data = await asyncio.to_thread(
                    marks.prepare,
                    clean,
                    mark.mask,
                    width,
                    height,
                    erase=original is None,
                )
            except ValueError:
                return json.dumps(
                    {
                        "状态": "没画成",
                        "原因": "标记太小了",
                        "说明": "把圈画大一点，或者直接把原图和标记图一起发",
                    },
                    ensure_ascii=False,
                )
        notes = []
        await self._action_context(event, wire_model, context)
        try:
            data, provider, fallback_from, actual_seed = await self.client.generate(
                request, reference=picture, notes=notes, mask=mask_data
            )
        except RemoteError as exc:
            exc.args = (f"局部重画没有成功：{exc}",)
            raise
        # The server should already respect the mask, but pasting the result
        # back over the clean base guarantees that nothing outside the mark
        # moves, including compression noise at the border.
        if focus_plan is None:
            data = await asyncio.to_thread(marks.composite, clean, data, mark.mask)
        else:
            data = await asyncio.to_thread(
                focused_inpaint.compose, base, data, mark.mask, focus_plan
            )
            notes.append(focused_inpaint.describe(focus_plan))
        # 图库里记的要是贴回后的整图尺寸：聚焦时 request 里只有放大的局部画布，
        # 直接照 request 记，卡片和实际文件会差一大截。
        actual_width, actual_height = await asyncio.to_thread(image_size, data)
        request = replace(request, seed=actual_seed)
        fields = derived_request(
            asdict(request), width=actual_width, height=actual_height
        )
        data = await asyncio.to_thread(picture_metadata, data, request)
        # 存下这次用的原图和蒙版：以后能在同一块地方接着改，任务页也看得到。
        mask_bytes = await asyncio.to_thread(marks.encode_mask, mark.mask)
        mask_id = await asyncio.to_thread(
            self.repo.reference, context.caller.owner, mask_bytes
        )
        clean_id = await asyncio.to_thread(self.repo.reference, context.caller.owner, clean)
        job = self.repo.add_finished(
            {
                "owner": context.caller.owner,
                "sid": context.delivery.sid,
                "batch": "",
                "count": 1,
                "request": fields,
                "source": "inpaint",
                "artist": "",
                "raw": True,
                "preview": "",
                "target": target,
                "provider": provider,
                "derived_from": clean_id,
                "mask": mask_id,
                "mark": mark.kind,
            }
        )
        self.repo.write_image(job["id"], data)
        await self._action_context(event, wire_model, context)
        await self._send_result(context.delivery.sid, job, data, route, context.delivery.session_id)
        logger.info(
            "局部重画 provider=%s 画布=%sx%s 成品=%sx%s 原图=%sx%s 标记=%s seed=%d 字节=%d id=%s",
            self.connection_label(provider),
            width,
            height,
            actual_width,
            actual_height,
            source_width,
            source_height,
            mark.kind,
            actual_seed,
            len(data),
            job["id"],
        )
        facts = {
            "状态": "成功",
            "动作": "inpaint",
            "编号": handle(job["id"]),
            "宽": actual_width,
            "高": actual_height,
            "字节": len(data),
            "已发送": True,
            "种子": actual_seed,
        }
        if notes:
            facts["备注"] = "；".join(notes)
        if route["delivery_mode"] == "link":
            facts["投递"] = "只发了链接，未直接发图"
        return facts

    def reuse_inpaint(self, event, task):
        """读回上一次局部重画的原图和蒙版，接着改同一块地方。"""
        owner = self.owner(event)
        job = self.repo.picture_job(task, self.scope(event, owner))
        if job is None:
            raise ValueError("这个编号没有对应的任务，先用 tasks 查一遍再选")
        if job.get("source") != "inpaint" or not job.get("mask"):
            raise ValueError("这张不是局部重画的结果，没有存下的蒙版可以接着用")
        clean_id, mask_id = str(job.get("derived_from") or ""), str(job["mask"])
        if not clean_id or not mask_id:
            raise ValueError("上次的原图或蒙版没有留下来，重新发两张图")
        clean_path = self.repo.reference_path(clean_id)
        mask_path = self.repo.reference_path(mask_id)
        if not clean_path.is_file() or not mask_path.is_file():
            raise ValueError("上次的原图或蒙版已经被清理了，重新发两张图")
        return clean_path.read_bytes(), marks.load_mask(mask_path.read_bytes())

    async def load_picture(self, image, seconds=20):
        """Resolve an attachment to a local file without hanging the turn.

        A picture that only lives on a chat CDN has to be downloaded first; when
        that stalls, the tool call would otherwise wait forever and the model
        never gets a result to answer with.
        """
        try:
            return await asyncio.wait_for(image.to_path(), seconds)
        except (asyncio.TimeoutError, OSError) as exc:
            raise PictureUnavailable("这张图还没下载下来，稍后再试") from exc

    def missing_picture(self, detail=""):
        """A picture that cannot be read yet is a fact, not a parameter error."""
        logger.warning("解析元数据失败 %s", detail or "没有可读的图片")
        return json.dumps(
            {"状态": "没找到", "说明": "这张图还没下载下来，稍后再试"},
            ensure_ascii=False,
        )

    async def nai_inspect(self, event, image_index=None, fields=None, **_):
        """Report generation settings; always answers within INSPECT_SECONDS."""
        try:
            return await asyncio.wait_for(
                self.inspect_picture(event, image_index, fields), INSPECT_SECONDS
            )
        except asyncio.TimeoutError:
            return self.missing_picture(f"超时 image_index={image_index}")
        except PictureUnavailable as exc:
            return self.missing_picture(f"image_index={image_index} 原因={exc}")

    async def inspect_picture(self, event, image_index=None, fields=None):
        """Read one attached picture and summarise it in plain Chinese."""
        images = await candidates(event, self.ctx)
        if not images:
            raise ValueError("请附图或引用图片")
        if image_index is None:
            # The newest picture is the one the user just sent or just got, so
            # ask nothing and read that one.
            index = len(images)
            chosen = images[-1]
            logger.info("没有指定 image_index，默认读最新一张 %s", index)
        else:
            if isinstance(image_index, bool) or not isinstance(image_index, int):
                raise ValueError("图片序号无效，从 1 开始")
            if not 1 <= image_index <= len(images):
                raise ValueError("图片序号无效，从 1 开始")
            index = image_index
            chosen = images[index - 1]
        path = await self.load_picture(chosen)
        try:
            # Read the original bytes: re-encoding would drop the text chunks.
            data = await asyncio.to_thread(local_bytes, path)
        except (OSError, ValueError) as exc:
            raise PictureUnavailable("这张图读不出来，稍后再试") from exc
        info = read_metadata(data)
        provenance = "来源：图片自带的生成信息"
        logger.info(
            "解析元数据 image_index=%s source=%s 字段=%s",
            index,
            info.get("source") or "无",
            ",".join(sorted(info)) or "无",
        )
        if not info:
            return "这张图没有带生成信息"
        if fields:
            return json.dumps({"来源": provenance, "字段": {key: info[key] for key in fields if key in info},
                               "缺失": [key for key in fields if key not in info]}, ensure_ascii=False)
        lines = metadata_facts(info)
        lines.append(provenance)
        return "\n".join(lines)

    def _roll_limit(self):
        return min(8, self.number("queue", "batch", 4, 1, 8))

    def _roll_source(self, caller, kind, selector):
        """先按现图库或方案权限读取，再复制本次需要的原图字节。"""
        if kind == "recipe":
            prepared = self.recipe_service.apply(caller, selector, _preserve_seed=True)
            return RollSource(
                caller.owner, kind, prepared.recipe_id, prepared.request, prepared.recipe_revision,
                prepared.image_data,
                (prepared.vibe_data,) if prepared.vibe_data is not None else (),
                prepared.director_data,
                tuple(asset.id for asset in prepared.assets),
            )
        if kind != "gallery":
            raise ValueError("重画来源需为图库或完整方案")
        verify_image(self._asset_gallery_image(caller, selector))
        owner = None if self.invocations.is_gallery_admin(caller) else caller.owner
        job = self.repo.job(selector, owner)
        if job is None or job.get("state") != "done":
            raise AssetMissing("来源图片已失效，请重新选择")
        request = stored_request(job.get("request"))
        request = replace(request, seed=job.get("seed", request.seed))
        identities = job.get("director", ()) if request.director else ()
        if not isinstance(identities, (tuple, list)) or any(not isinstance(item, str) for item in identities):
            raise ValueError("来源人物图片编号无效")
        def read(identity):
            if not isinstance(identity, str) or not identity:
                raise ValueError("来源图片编号缺失，不能取消用途后重画")
            try:
                return local_bytes(self.repo.reference_path(identity))
            except (ValueError, OSError) as exc:
                raise AssetMissing("来源输入图片已丢失，不能取消用途后重画") from exc
        return RollSource(
            caller.owner, kind, selector, request,
            image_data=read(request.reference) if request.reference else None,
            vibe_data=(
                tuple(read(item) for item in reference_list(job.get("vibe")))
                if request.vibe else ()
            ),
            director_data=tuple(read(identity) for identity in identities),
            fragments=fragment_picks(job.get("fragment_expansion", ())),
        )

    async def _reroll_source(self, event, kind, selector, count, seed):
        caller = self.invocations.capture(event).context.caller
        prepared = await asyncio.to_thread(
            self.roll_service.prepare, caller, kind, selector,
            count=count, max_count=self._roll_limit(), seed=seed,
        )
        self._recipe_check_caller(event, caller)
        request = prepared.request
        self.model_allowed(event, family(request.model))
        if family(request.model) == "nai4" and HAN.search(request.prompt + "\n" + request.negative_prompt):
            raise ValueError("提示词里还有中文，当前模型只收英文 tags，这次没有发请求")
        source = prepared.source
        vibe, directors = [], []
        if source.image_data is not None:
            data = await asyncio.to_thread(image_bytes, source.image_data, (request.width, request.height))
            identity = await asyncio.to_thread(self.repo.reference, caller.owner, data)
            request = replace(request, reference=identity)
        for data in source.vibe_data:
            vibe.append(await asyncio.to_thread(self.repo.reference, caller.owner, data))
        for data in source.director_data:
            normalized = await asyncio.to_thread(image_bytes, data)
            directors.append(await asyncio.to_thread(self.repo.reference, caller.owner, normalized))
        self._recipe_check_caller(event, caller)
        provenance = prepared.provenance
        key = json.dumps({"request": asdict(request), "count": count, "source_roll": provenance,
                          "vibe": vibe, "director": directors}, sort_keys=True)
        claims = self.extra(event).setdefault("nai_studio_claims", {})
        if key in claims:
            return "本轮相同请求已提交或正在准备，请勿重复调用"
        claims[key] = "preparing"
        try:
            result = await self.submit(
                event, request, request.prompt, count, raw=True, vibe=vibe, director=directors,
                source_roll=provenance, _claim_key=key,
                _fragment_records=tuple([pick.record() for pick in source.fragments] for _ in range(count))
                if source.fragments else None,
            )
            claims[key] = "submitted"
            return result
        finally:
            if claims.get(key) == "preparing":
                claims.pop(key)

    async def nai_reroll(self, event, image="", recipe="", count=1, seed=0, **_):
        if not isinstance(image, str) or not isinstance(recipe, str) or (image and recipe):
            raise ValueError("图库图片和完整方案只选择一种")
        if image or recipe:
            caller = self.invocations.capture(event).context.caller
            selector = self.picked(caller.owner, event=event, image=image) if image else recipe
            return await self._reroll_source(event, "gallery" if image else "recipe", selector, count, seed)
        if type(count) is not int or count != 1 or type(seed) is not int or seed != 0:
            raise ValueError("多张或指定种子的重画需明确图库图片或完整方案")
        state = self.repo.state(self.owner(event))
        snapshot = state.get("last")
        if not snapshot:
            raise ValueError("当前用户没有历史参数")
        # Reusing the stored seed would rebuild the same picture, so reroll
        # always draws with a fresh random seed.
        request = replace(stored_request(snapshot), seed=0)
        # Stored references are digests, and the picture behind one may have
        # been deleted. A reroll that cannot carry them must say so through
        # the request itself, or the estimate and the result text would claim
        # a vibe/precise reference the API never received.
        assets = state.get("last_assets") or {}
        vibe = reference_list(assets.get("vibe")) if request.vibe else []
        directors = (
            [str(item) for item in assets.get("director") or ()]
            if request.director
            else []
        )
        if request.vibe and (
            len(vibe) != request.vibe_count()
            or not all(self.reference_present(item) for item in vibe)
        ):
            request = replace(request, vibe=False, vibes=())
            vibe = []
        if request.director:
            kept = [item for item in directors if self.reference_present(item)]
            if len(kept) != len(request.director):
                kept = []
                request = replace(request, director=())
            directors = kept
        original_fragments = fragment_picks(state.get("last_fragment_expansion", ()))
        return await self.submit(
            event, request, "", 1, raw=True, vibe=vibe, director=directors,
            _fragment_records=([pick.record() for pick in original_fragments],) if original_fragments else None,
        )

    def reference_present(self, identity):
        """Whether a stored reference picture is still on disk."""
        return bool(identity) and self.repo.reference_path(identity).is_file()

    def preset_page_result(self, model, query="", offset=0, limit=20):
        """Compact nai_presets payload built from one SQL window."""
        if not isinstance(query, str) or len(query) > 120:
            raise ValueError("搜索词需为不超过 120 字符的文字")
        offset = int(bounded(offset, "起始位置", 0, 20000, integer=True))
        limit = int(bounded(limit, "每页数量", 1, 20, integer=True))
        page = self.repo.page(
            "presets",
            "all",
            model,
            search_terms(query),
            False,
            offset,
            limit,
            include_ids=True,
        )
        items = [
            {
                "id": item["id"],
                "name": item["name"],
                "model": item["model"],
                "shared": bool(item.get("shared")),
                "description": str(item.get("description", ""))[:250],
                "artist_prompt_preview": str(item.get("artist_prompt", ""))[:300],
                "prompt_truncated": len(str(item.get("artist_prompt", ""))) > 300,
            }
            for item in page["items"]
        ]
        return {
            "model": model,
            "query": query,
            "total": page["total"],
            "offset": offset,
            "has_more": page["has_more"],
            "items": items,
        }

    def fragment_page_result(self, model, category=None, query="", offset=0, limit=12):
        """Compact nai_fragments payload built from one SQL window."""
        if category is not None and category not in CATEGORIES:
            raise ValueError("分类编号无效")
        if not isinstance(query, str) or len(query) > 120:
            raise ValueError("搜索词需为不超过 120 字符的文字")
        offset = int(bounded(offset, "起始位置", 0, 1600, integer=True))
        limit = int(bounded(limit, "每页数量", 1, 20, integer=True))
        page = self.repo.page(
            "fragments",
            category or "all",
            model,
            search_terms(query),
            False,
            offset,
            limit,
            include_ids=True,
        )
        items = [
            {
                "id": item["id"],
                "name": item["name"],
                "model": item["model"],
                "shared": bool(item.get("shared")),
                "category": item["category"],
                "description": str(item.get("description", ""))[:250],
                "prompt_preview": item["prompt"][:600],
                "prompt_truncated": len(item["prompt"]) > 600,
            }
            for item in page["items"]
        ]
        return {
            "model": model,
            "query": query,
            "total": page["total"],
            "offset": offset,
            "has_more": page["has_more"],
            "items": items,
        }

    async def nai_presets(self, event, model=None, query="", offset=0, limit=20, **_):
        selected = family(model or self.option("access", "default_family", "nai4"))
        return json.dumps(
            self.preset_page_result(selected, query, offset, limit),
            ensure_ascii=False,
        )

    async def nai_select(self, event, model, preset, **_):
        model = family(model)
        selected = self.selected_preset(event, model, preset)
        state = self.repo.state(self.owner(event))
        state.setdefault("presets", {})[model] = selected.id if selected else "none"
        self.repo.save_state(self.owner(event), state)
        return f"{model} 已选择 {selected.name if selected else '无预设'}"

    async def nai_fragments(
        self, event, category=None, model=None, query="", offset=0, limit=12
    ):
        selected_model = family(model or self.option("access", "default_family", "nai4"))
        return json.dumps(
            self.fragment_page_result(selected_model, category, query, offset, limit),
            ensure_ascii=False,
        )

    def queue_facts(self):
        """Queue depth and a rough wait, measured from the jobs on disk."""
        ahead = self.repo.count_jobs(ACTIVE)
        recent = self.repo.recent_jobs(
            limit=200, states={"done", "failed", "cancelled", "uncertain"},
        )
        durations = []
        for job in recent:
            start = job.get("started") or job.get("created")
            finish = job.get("finished") or job.get("updated")
            if (type(start) in (int, float) and type(finish) in (int, float)
                    and finish > start and math.isfinite(finish - start)):
                durations.append(finish - start)
                if len(durations) == 10:
                    break
        average = sum(durations) / len(durations) if durations else 12.0
        return {"排队": f"前面还有 {ahead} 个", "预计秒": round(average * ahead)}

    async def doctor_facts(self):
        """余额和接口延迟，查不到就说查不到，绝不因此让状态查询失败。"""
        config = getattr(self.client, "config", None)
        raw = config if isinstance(config, dict) else {}
        key = json.dumps(raw, sort_keys=True, ensure_ascii=False)
        cached_at, cached_key, cached = self._doctor_cache
        if cached and cached_key == key and time.monotonic() - cached_at < DIAGNOSTIC_CACHE_SECONDS:
            return dict(cached)
        try:
            balance, latency = await asyncio.wait_for(
                asyncio.gather(self.client.subscription(), self.client.probe_detail()),
                DIAGNOSTIC_WAIT_SECONDS,
            )
        except Exception:  # 诊断失败不影响状态；具体原因在各自的日志里
            return {"余额": diagnostics.NO_BALANCE, "延迟": diagnostics.NO_LATENCY}
        facts = {
            "余额": diagnostics.balance_line(balance),
            "延迟": diagnostics.latency_line(latency),
        }
        self._doctor_cache = (time.monotonic(), key, facts)
        return dict(facts)

    def tag_lookup_enabled(self):
        return self.option("access", "tag_lookup", True) is True

    async def nai_tags(self, event, tag, match="exact"):
        if not self.tag_lookup_enabled():
            return json.dumps({"状态": "查标签已关闭"}, ensure_ascii=False)
        self.invocations.capture(event)
        if self.option("access", "mode", "nai5_allowlist") == "allowlist" and not self.allowlisted(event):
            raise ValueError("当前用户不在白名单，不能查标签")
        result = await self._tag_lookup.lookup(tag, mode=match)
        return json.dumps(result.facts(), ensure_ascii=False)

    async def nai_status(self, event, probe=False, **_):
        if type(probe) is not bool:
            raise ValueError("余额与测速开关必须是布尔值")
        last = self.repo.state(self.owner(event)).get("last")
        estimate = None
        if last:
            estimate = anlas_cost(
                last["model"],
                last["width"],
                last["height"],
                last["steps"],
                last.get("smea", False),
                last.get("smea_dyn", False),
            )
        facts = {
            "models": {
                name: self.plugin_cfg.get(name, {}).get("model", MODELS[name])
                for name in MODELS
            },
            "last": last,
            "预估 Anlas": estimate,
            **self.queue_facts(),
        }
        if probe:
            facts.update(await self.doctor_facts())
        return json.dumps(facts, ensure_ascii=False)

    async def nai_sample(self, event, model, preset, **_):
        model = family(model)
        selected = self.selected_preset(event, model, preset)
        if selected is None:
            raise ValueError("请指定存在的预设")
        return await self.nai_generate(
            event,
            selected.preview_prompt,
            model=model,
            preset=selected.id,
            size=selected.preview_size,
            _preview=selected.id,
        )

    def tools(self, event, *, scope_text=None):
        context = self.invocations.capture(event).context
        text = scope_text if scope_text is not None else (
            event._nai_lease.task if context.source == "delegated" else self._upscale_text(event)
        )
        active = context.source == "delegated" or self.route(event)[0] in {"explicit", "reply"}
        scope = infer_scope(text, active=active)
        mode = self.option("access", "mode", "nai5_allowlist")
        allowlisted = self.allowlisted(event)
        models = (
            ["nai4", "nai4c", "nai5", "nai5c", "nai5m"]
            if mode == "public" or allowlisted
            else ["nai4", "nai4c"]
        )
        drawing_enabled = not (mode == "allowlist" and not allowlisted)
        specs = tool_templates(
            enabled=drawing_enabled,
            allowlisted=allowlisted,
            batch=min(8, self.number("queue", "batch", 4, 1, 8)),
            automatic=bool(self.option("access", "auto_fragments", True)),
            models=tuple(models),
            extra_effects=bool(self.option("access", "extra_image_tools", False)),
            enhance=bool(self.option("access", "enhance", False)),
            tag_lookup=self.tag_lookup_enabled(),
            default_model=self.option("access", "default_family", "nai4"),
            # 只看设置，不看这一轮说的话：工具定义一变，系统提示里的整块清单就变。
            ai_upscale=context.source == "direct"
            and self.option("ai_upscale", "enabled", False) is True,
        )
        return [NaiTool(
            self, project_spec(specs), catalog=specs, scope=scope,
            scope_text=scope_text, input_text=text, scope_context=context,
        )]

    def route(self, event):
        """只识别本轮聊天的 NAI 点名、回复和拒用，返回 (mode, model)。

        optout 表示拒用，explicit 表示点名，reply 表示回复本插件已发送图片，
        其他消息默认 silent。工具定义常驻，实际出图授权在执行层复检。
        """
        try:
            chain = event.messages[-1].chain
            text = " ".join(element.text for element in chain if isinstance(element, Text))
        except (AttributeError, IndexError):
            return "silent", self.option("access", "default_family", "nai4")
        # 图库编号只定位图片，不代表用户选择了 NAI。
        text = re.sub(r"(?i)(?<![a-z])nai-(?!diffusion[-_ ]?[45](?![0-9]))[a-z0-9_-]+", " ", text)
        match = re.search(r"(?<![A-Za-z])nai(?:-diffusion)?[-_ ]?([45])(?![0-9])", text, re.I)
        model = f"nai{match.group(1)}" if match else self.option(
            "access", "default_family", "nai4"
        )
        named = re.search(r"(?<![A-Za-z])nai(?![A-Za-z])|novelai", text, re.I)
        # 只有「别用 nai」这种直接拒绝才算 optout。中间夹着「生成/出图/画」时是在说别真出图，
        # 比如「只预览，不要生成：用 nai5 画一张」，这种还要留着工具做预览。
        refuses_before = (
            r"(?:别|不要|不用|禁止|停止)\s*(?:再|去|要)?\s*(?:用|使用|调用)?\s*"
            r"(?:这个|那个|这|那)?\s*(?:nai|novelai)"
        )
        refuses_after = (
            r"(?:nai(?:-diffusion)?[-_ ]?[45]?|novelai)\s*(?:就|也|先)?\s*"
            r"(?:不用|别用|不要用|免了|停止)"
        )
        if re.search(refuses_before, text, re.I) or re.search(refuses_after, text, re.I):
            return "optout", model
        if named:
            return "explicit", model
        replied = [
            element.message_id
            for element in chain
            if isinstance(element, Reply) and element.message_id
        ]
        if replied and self.repo.sent_by_us(event.sid, replied):
            return "reply", model
        return "silent", model

    # 工具定义固定、每轮都挂着，模型请求的工具块不再随 scope 变化。实际出图
    # 必须点名、回复本插件图片或来自可信委托，执行层仍复检权限和防重。

    def offers_tools(self, event):
        """这一轮该不该把绘图工具交给模型；只看能力和配置，不看措辞。"""
        mode = self.option("access", "mode", "nai5_allowlist")
        return not (mode == "allowlist" and not self.allowlisted(event))

    def drop_tools(self, req):
        """把本插件的工具从这一轮的请求里收回来。"""
        req.tool_set.remove(*DRAW_TOOLS)

    def place_tools(self, req, tools):
        """把自家工具放回工具块最前面，同名的旧实例丢掉。

        注入和最后刷新两处都走这一个函数：不同宿主版本、不同插件上调用的先后
        不一样，只有位置固定，工具块才每次都一样。
        """
        names = {tool.name for tool in tools}
        kept = [tool for tool in req.tool_set.tools if tool.name not in names]
        req.tool_set.tools = [*tools, *kept]

    # 每轮一句意图提示，追加到用户消息末尾：这一段本来就每轮不同，放在前面才坏事。
    TURN_HINTS = {
        "explicit": "这一轮用户点名了 NAI（型号 {model}）：要画图、改图、处理图片或管理图库就直接用 nai 工具，参数拿不准先 prepare。",
        "reply": "这一轮用户回复的是本插件发的消息：要接着画、改这张图或换个尺寸就用 nai 工具。",
        "optout": "用户这一轮说不要用 NAI：不要调用 nai 工具。",
    }

    def inject_turn_hint(self, req, mode, model):
        """把本轮意图放在用户消息末尾，省得靠工具定义随轮次变来暗示。"""
        template = self.TURN_HINTS.get(mode)
        if not template:
            return
        req.user_prompt.append(
            Prompt(
                template.format(model=model),
                name="nai_studio_turn",
                source=PLUGIN_ID,
                persist=False,
            )
        )

    @on.llm_request(priority=Priority.LOW)
    async def ensure_tools(self, event, req, tag_set, *_):
        """最后刷新固定工具块；可信子代理保留自己继承的独立工具。"""
        if self.invocations.is_delegated(event):
            return
        if self.is_completion(event):
            return
        if not self.offers_tools(event):
            self.drop_tools(req)
            logger.debug("本轮不给绘图工具 白名单模式下未授权")
            return
        tools = self.tools(event)
        self.place_tools(req, tools)
        # 记下这一轮真正发出去的工具顺序：通知轮要原样再发一次，顺序变了缓存照样断。
        self.remember_completion_tools(event, tools, [tool.name for tool in req.tool_set.tools])

    @on.llm_request(priority=Priority.SYS_LOW - 1)
    async def bind_delegated_tools(self, event, req, *_):
        self.invocations.bind_spawn(event, req)

    @on.llm_request()
    async def inject(self, event, req, tag_set, *_):
        if self.invocations.is_delegated(event):
            return
        if self.is_completion(event):
            self.keep_completion_tools(event, req)
            self.log_tool_block(event, req, completed=True)
            self.inject_completion(event, req)
            return
        mode, model = self.route(event)
        if not self.offers_tools(event):
            self.drop_tools(req)
            logger.debug("白名单模式下未授权，本轮不给绘图工具")
            return
        tools = self.tools(event)
        self.place_tools(req, tools)
        self.remember_completion_tools(event, tools, [tool.name for tool in req.tool_set.tools])
        self.inject_turn_hint(req, mode, model)
        self.log_tool_block(event, req, completed=False)
        if mode != "silent":
            logger.info("route=%s model=%s tools=%d", mode, model, len(tools))

    # 记住上一轮发给模型的工具，完成通知轮原样复用：工具块一动，整段前缀缓存就白费。
    COMPLETION_TOOL_CACHE = 32

    def remember_completion_tools(self, event, tools, order=None):
        """Keep this turn's drawing tools so the notice turn can send the same block.

        顺序也要记：宿主每轮重建工具列表时，别家的工具先后会变。只把自家的工具
        放回最前面，后面那截照样换了位，前缀缓存一样要重算。
        """
        sid = getattr(event, "sid", None)
        if not sid:
            return
        names = tuple(order if order is not None else [tool.name for tool in tools])
        cache = self._completion_tools
        cache.pop(sid, None)
        cache[sid] = (tuple(tools), names)
        while len(cache) > self.COMPLETION_TOOL_CACHE:
            cache.pop(next(iter(cache)), None)

    def tool_block_fingerprint(self, req):
        """工具块的指纹：名字对得上不代表内容一样，描述和参数一变缓存就断。"""
        payload = json.dumps(
            req.tool_set.to_list(), ensure_ascii=False, sort_keys=True, default=str
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], len(payload)

    # 工具块按会话记一份指纹：缓存断点要能点名是哪个工具在变。
    TOOL_BLOCK_MEMORY = 32
    PROMPT_DIGEST_LIMIT = 12

    @staticmethod
    def digest(text, size=8):
        return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()[:size]

    def block_digests(self, prompts):
        """按块名给提示词算短指纹，变的是哪一块一眼能看出来。"""
        return ",".join(
            f"{getattr(prompt, 'name', '?')}:{self.digest(getattr(prompt, 'content', ''))}"
            for prompt in prompts[: self.PROMPT_DIGEST_LIMIT]
        ) or "-"

    def context_digests(self, req):
        """会话记忆按 1/2/4/8… 条累计算指纹，跨轮比一比就知道断在第几条。"""
        boundaries = {1, 2, 4, 8, 16, 32, 64}
        running, marks = [], []
        for index, message in enumerate(req.messages, start=1):
            values = message.to_dict() if hasattr(message, "to_dict") else message
            running.append(json.dumps(values, ensure_ascii=False, sort_keys=True, default=str))
            if index in boundaries:
                marks.append(f"{index}:{self.digest(''.join(running))}")
        return ",".join(marks) or "-"

    def tool_digests(self, req):
        """把工具块拆成每个工具的短指纹，变的是谁一眼能看出来。"""
        digests = {}
        for item in req.tool_set.to_list():
            function = item.get("function") if isinstance(item, dict) else None
            name = str((function or {}).get("name", ""))
            payload = json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
            digests[name] = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]
        return digests

    def log_tool_block(self, event, req, *, completed):
        """完成轮记一句工具块，普通轮只在工具块真的变了时记。

        每一轮都打 DEBUG 会淹掉排查用的日志（也有断言在看着），所以只在这两种
        情况下出声：完成轮（缓存断点就发生在这轮），以及工具块真的变了。
        """
        fingerprint, size = self.tool_block_fingerprint(req)
        digests = self.tool_digests(req)
        sid = getattr(event, "sid", None)
        cache = self._tool_blocks
        previous = cache.pop(sid, None)
        cache[sid] = (fingerprint, digests)
        while len(cache) > self.TOOL_BLOCK_MEMORY:
            cache.pop(next(iter(cache)), None)
        if previous is None:
            logger.debug(
                "工具块 首次 完成轮=%s 数量=%d 指纹=%s 字节=%d",
                completed, len(digests), fingerprint, size,
            )
            return
        before_fingerprint, before = previous
        if before_fingerprint == fingerprint and not completed:
            return
        changed = sorted(name for name, digest in digests.items() if before.get(name) != digest)
        gone = sorted(name for name in before if name not in digests)
        marks = [*changed, *(f"-{name}" for name in gone)]
        logger.debug(
            "工具块 完成轮=%s 数量=%d 指纹=%s 字节=%d 变化=%s",
            completed, len(digests), fingerprint, size, ",".join(marks) or "无",
        )
        logger.debug(
            "提示词 系统=%s 用户=%s 上下文=%s",
            self.block_digests(req.system_prompt),
            self.block_digests(req.user_prompt),
            self.context_digests(req),
        )

    def keep_completion_tools(self, event, req):
        """Report-only turn: same tool block as last turn, so the prefix stays cached.

        Nothing can be spent here anyway -- every drawing tool refuses to run on a
        completion event -- so the only thing dropping them bought was a cold
        prompt. 上一轮 ensure_tools 把这些工具排在工具块最前面，这里必须按同样的
        位置放回去：tool_set.add() 会把同名工具挪到末尾，工具块一移位，后面整段
        提示前缀的缓存照样白费。
        """
        cached = self._completion_tools.get(getattr(event, "sid", None))
        if not cached:
            # 没记到上一轮（插件刚加载或换了会话）就用当前这份固定定义补回；
            # 摘掉再挂上都会改模型请求中的工具块。
            self.place_tools(req, self.tools(event))
            return
        ours, order = cached
        mine = {tool.name: tool for tool in ours}
        current = {}
        for tool in req.tool_set.tools:
            current.setdefault(tool.name, tool)
        restored = []
        for name in order:
            if name in mine:
                # 自家的工具用上一轮那个实例：描述是按当时范围展开过的，换成宿主
                # 默认那份短说明，系统提示里的工具清单跟着变，前缀就断在这里。
                restored.append(mine[name])
            elif name in current:
                restored.append(current[name])
        restored_names = {tool.name for tool in restored}
        rest = [tool for tool in req.tool_set.tools if tool.name not in restored_names]
        req.tool_set.tools = [*restored, *rest]

    @on.final_result()
    async def clear_tool_scope(self, event, result, *_):
        """整轮结束即释放加载范围，不进入下一条消息。"""
        self._tool_scope_memory.discard_request(getattr(event, "event_id", None))

    def inject_completion(self, event, req):
        """Feed the task facts and optional follow-up prompt to the model once."""
        for message in event.messages:
            extra = message.extra or {}
            if not extra.get("nai_studio_completion"):
                continue
            facts = extra.get("nai_studio_facts")
            if not facts:
                continue
            text = notification_prompt(
                self.option(
                    "access",
                    extra.get("nai_studio_prompt_key", "result_prompt"),
                    "",
                ),
                "\n".join(str(fact) for fact in facts),
            )
            delivery_hint = str(extra.get("nai_studio_delivery_hint") or "").strip()
            if delivery_hint:
                text += f"\n\n{delivery_hint}"
            req.user_prompt.append(
                Prompt(
                    text + COMPLETION_HINT,
                    name="nai_studio_completion",
                    source=PLUGIN_ID,
                    persist=False,
                )
            )
        return

    def remember_ack(self, event, batch):
        """Track the turn that still owes the user an acknowledgement."""
        now = time.monotonic()
        for key, entry in list(self._ack_watch.items()):
            if now - entry["at"] > ACK_WATCH_TTL:
                self._ack_watch.pop(key, None)
        entry = self._ack_watch.get(id(event))
        if entry is not None and entry["ref"]() is event:
            entry["batches"].add(batch)
            entry["at"] = now
            return
        try:
            ref = weakref.ref(event)
        except TypeError:

            def ref():
                return event

        self._ack_watch[id(event)] = {
            "ref": ref,
            "batches": {batch},
            "delivered": False,
            "at": now,
        }

    def mark_ack_delivered(self, batch):
        """Record that the image went out before the submitting turn spoke."""
        for entry in self._ack_watch.values():
            if batch in entry["batches"]:
                entry["delivered"] = True

    def finished_batches(self, event, batches):
        """Batches of this turn whose picture is already on disk.

        The delivered flag is only set once the upload is confirmed, which a
        fast generation beats: the model's next line is parsed while the file
        has just been written but the send has not returned yet. Reading the
        stored state closes that gap without waiting on the upload.
        """
        wanted = {batch for batch in batches if batch}
        if not wanted:
            return set()
        try:
            rows = self.repo.jobs(self.owner(event))
        except Exception as exc:  # noqa: BLE001 - a read failure keeps the reply
            logger.debug("查不到这批图片的状态，照常说：%s", type(exc).__name__)
            return set()
        return {
            job.get("batch")
            for job in rows
            if job.get("batch") in wanted and job.get("state") in ACK_DELIVERED_STATES
        }

    @on.after_xml_parse()
    async def skip_ack_after_delivery(self, event, actions, *_):
        """Drop the "I will send it later" line once the picture is out.

        Whether that line is stale depends on the picture, not on its wording,
        so a batch counts as delivered when the send is confirmed or when the
        image is already written; otherwise the reply is kept untouched.
        """
        entry = self._ack_watch.pop(id(event), None)
        if not entry or entry["ref"]() is not event:
            return
        batches = set(entry["batches"])
        if not entry["delivered"]:
            batches = self.finished_batches(event, batches)
            if not batches:
                return
        actions.clear()
        logger.info(
            "图片先到 batch=%s，跳过这轮的接单回复",
            ",".join(sorted(batches)),
        )

    @on.im_message(priority=Priority.HIGH)
    async def route_notice(self, event, *_):
        if (event.message.extra or {}).get("nai_studio_completion"):
            event.trigger(force=True)

    async def _delivery_session(self, sid, expected_session_id):
        """有代次证据的任务只允许投递到仍存在的原聊天。"""
        if not expected_session_id:
            return sid
        session = await self.ctx.session_mgr.get_session(sid, ensure_session=False)
        if (
            session is None
            or getattr(session, "sid", None) != sid
            or getattr(session, "kind", "im") != "im"
            or getattr(session, "internal_id", None) != expected_session_id
        ):
            raise ValueError("原聊天已失效，图片没有发送；请勿重新生成")
        return session

    async def _send_result(self, sid, job, data, route, expected=None, *, history=False):
        """新图后台上传；只有明确选择链接投递才等待 URL。"""
        identity = job["id"]
        target = route.get("upload_target")
        # 状态更新会原地替换任务字典，入队时绑定原图对应的两份记录。
        metadata = partial(upload_fields, {key: job.get(key) for key in ("request", "image_metadata")})
        if route.get("delivery_mode") != "link":
            try:
                if expected is None:
                    await self.send_image(sid, data)
                else:
                    await self.send_image(sid, data, expected_session_id=expected)
            finally:
                if target and not history:
                    try:
                        self.uploads.schedule(identity, target, lambda: data, size=len(data), metadata=metadata)
                    except UploadError as exc:
                        logger.warning("后台上传未排队：%s", exc)
            return
        await self._delivery_session(sid, expected)
        try:
            pending = self.uploads.schedule(
                identity, target, lambda: self.repo.image_path(identity).read_bytes(), metadata=metadata
            )
            link = await asyncio.shield(pending)
        except UploadError as exc:
            raise UploadError(f"原图已生成，链接未投递：{exc}；不要重新生成") from None
        recipient = await self._delivery_session(sid, expected)
        try:
            result = await asyncio.wait_for(self.ctx.send_message_chain(recipient, MessageChain([Text(link)])), 120)
        except Exception:
            raise LinkSendError("链接已生成，但发送未确认，不要重新生成或补发原图") from None
        if result is None or not result.ok:
            raise LinkSendError("链接已生成，但发送未确认，不要重新生成或补发原图")

    async def send_image(self, sid, data, *, expected_session_id=None):
        # A relay may answer with JPEG or WEBP; label the bytes we actually have
        # so adapters that trust the MIME do not write a misnamed file.
        mime = {".jpg": "image/jpeg", ".webp": "image/webp"}.get(
            image_suffix(data), "image/png"
        )
        logger.info("发送图片 sid=%s 字节=%d 类型=%s", sid, len(data), mime)
        recipient = await self._delivery_session(sid, expected_session_id)
        # 适配器要把 base64 落到 data/temp 才发送得出去，那份副本发完就没用了。
        # 宿主的 del_cache() 没有任何调用方，temp 清理要等 24 小时或攒够 50 个文件，
        # 所以这里发完立刻删掉：画廊删图之后不会在 data/temp 留下残影。
        element = Image("base64://" + base64.b64encode(data).decode(), mime=mime)
        try:
            result = await asyncio.wait_for(
                self.ctx.send_message_chain(recipient, MessageChain([element])),
                120,
            )
        finally:
            drop = getattr(element, "del_cache", None)
            if callable(drop):
                drop()
        if result is None or not result.ok:
            raise RemoteError("图片发送未确认，没有重新生成")
        self.repo.remember_sent(sid, getattr(result, "message_id", None))

    async def process(self, job):
        if job.get("parent") or job.get("manual_delivery"):
            try:
                await self._resolve_origin(job)
            except HTTPException as exc:
                raise ValueError(str(exc.detail)) from exc
        request = stored_request(job.get("request"))
        expected_session_id = (job.get("target") or {}).get("internal_id")
        await self._delivery_session(job["sid"], expected_session_id)
        if job["state"] != "ready":
            started = time.monotonic()
            # 随机种子先落库，失败后排队重试、重启或人工重画都复用同一单。
            request = replace(request, seed=request.seed or secrets.randbits(32) or 1)
            self.repo.transition(
                job, "preparing", request=asdict(request), seed=request.seed, seed_frozen=True,
            )
            data = (
                await asyncio.to_thread(self.repo.reference_path(request.reference).read_bytes)
                if request.reference
                else None
            )
            # Vibe and director pictures travel beside the request; a plain
            # text-to-image job sends neither keyword at all.
            extras = {}
            if request.vibe and self._vibe_cache_bound:
                extras["cache_owner"] = job["owner"]
            vibe_ids = reference_list(job.get("vibe"))
            if len(vibe_ids) == 1:
                extras["vibe_image"] = await asyncio.to_thread(
                    self.repo.reference_path(vibe_ids[0]).read_bytes
                )
            elif vibe_ids:
                extras["vibe_image"] = tuple([
                    await asyncio.to_thread(self.repo.reference_path(item).read_bytes)
                    for item in vibe_ids
                ])
            if job.get("director"):
                director_images = [
                    await asyncio.to_thread(
                        self.repo.reference_path(item).read_bytes
                    )
                    for item in job["director"]
                ]
                extras["director_images"] = tuple(director_images)
            self.repo.transition(job, "requesting", request=asdict(request), request_started=True)
            notes = list(job.get("notes") or ())
            try:
                data, provider, fallback_from, seed = await self.client.generate(
                    request, data, notes=notes, **extras
                )
            finally:
                # 全部接口失败或用户取消时，也留下每家的真实结果。
                self.repo.transition(job, None, notes=notes)
            self.repo.transition(
                job, "requesting", generated=True, seed=seed,
                provider=provider, fallback_from=fallback_from, notes=notes,
            )
            logger.info(
                "出图完成 job=%s 用时=%.1fs provider=%s 换线=%s seed=%d 字节=%d",
                job["id"],
                time.monotonic() - started,
                self.connection_label(provider),
                self.connection_label(fallback_from) if fallback_from else "无",
                seed,
                len(data),
            )
            # Keep the seed that was actually used so the record can rebuild
            # the same image later, and put it into the PNG text blocks.
            request = replace(request, seed=seed)
            picture = await asyncio.to_thread(picture_metadata, data, request)
            path = await asyncio.to_thread(self.repo.write_image, job["id"], picture)
            logger.info(
                "图片已落盘 job=%s 路径=%s 字节=%d",
                job["id"],
                path,
                len(picture),
            )
            state = self.repo.state(job["owner"])
            state["last"] = asdict(request)
            state["last_fragment_expansion"] = json.loads(json.dumps(job.get("fragment_expansion", [])))
            # A reroll reuses the pictures this draw used, so the digests are
            # written together with the request they belong to. Taking them
            # from the job keeps them paired when another submit happened while
            # this one was still running.
            state["last_assets"] = {
                "vibe": reference_list(job.get("vibe")),
                "director": [str(item) for item in job.get("director") or ()],
            }
            self.repo.save_state(job["owner"], state)
            self.repo.transition(
                job,
                "ready",
                provider=provider,
                fallback_from=fallback_from,
                seed=seed,
                request=asdict(request),
                notes=notes,
                # Keep what the picture itself says about how it was made so
                # the gallery can show the real values a relay used.
                image_metadata=read_metadata(picture),
            )
            if job.get("preview"):
                async with self.presets_lock:
                    if self.repo.has_entry(job["preview"], "presets"):
                        await self.save_preview(job["preview"], picture)
        if job.get("delivery_mode") == "link" and self.worker and self.worker.tasks.get(job["id"]) is asyncio.current_task():
            return partial(self.deliver, job, expected_session_id=expected_session_id)
        await self.deliver(job, expected_session_id=expected_session_id)

    async def deliver(self, job, *, data=None, expected_session_id=None):
        """把已经落盘的图发到聊天，并把任务标成 done。

        失败任务人工处置时也走这里：图已经在磁盘上，重发不再向接口要图，
        也就不会再扣一次钱。
        """
        if job.get("manual_delivery"):
            await self._resolve_origin(job)
        if data is None:
            data = await asyncio.to_thread(self.repo.image_path(job["id"]).read_bytes)
        if expected_session_id is None:
            expected_session_id = (job.get("target") or {}).get("internal_id")
        route = policy(self.plugin_cfg.get("upload", {})) if job.get("manual_delivery") else {}
        self.repo.transition(job, "sending", **route)
        sent = time.monotonic()
        try:
            await self._send_result(job["sid"], job, data, job, expected_session_id,
                                    history=bool(job.get("manual_delivery")))
        except UploadError as exc:
            self.repo.transition(job, None, upload_failed=not isinstance(exc, LinkSendError), error=str(exc))
            raise
        self.mark_ack_delivered(job["batch"])
        self.repo.transition(job, "done", upload_failed=False)
        logger.info(
            "结果已发送 job=%s 用时=%.1fs", job["id"], time.monotonic() - sent
        )

    async def completed(self, job):
        group = sorted(
            self.repo.jobs_by_batch(job["batch"], job["owner"]),
            key=lambda item: (item.get("created", 0), item.get("id", "")),
        )
        # Count the newly finished image, but never remove files still being sent.
        await asyncio.to_thread(
            self.repo.enforce_image_limit,
            int(
                bounded(
                    self.plugin_cfg.get("queue", {}).get("max_images", 0),
                    "最多保留图片数",
                    0,
                    100000,
                    integer=True,
                )
            ),
            int(
                bounded(
                    self.plugin_cfg.get("queue", {}).get("retention_days", 0),
                    "保留天数",
                    0,
                    36500,
                    integer=True,
                )
            ),
        )
        # A retention failure or a reload can leave a picture without a row.
        # Only old files are removed here; the current job was just written.
        await asyncio.to_thread(self.repo.purge_orphan_images, 3600)
        # Reference pictures are reachable only from a job or the last request,
        # so they are swept when nothing else is in flight.
        if self.worker is not None and len(self.worker.tasks) <= 1:
            await asyncio.to_thread(self.repo.purge_orphan_references, 3600)
        # A failed item is terminal, so waiting for the requested count would
        # leave every later image in the batch without a follow-up.
        if any(j["state"] in ACTIVE for j in group):
            return
        session = await self.ctx.session_mgr.get_session(job["sid"], ensure_session=False)
        if session is None or session.internal_id != job["target"]["internal_id"]:
            return
        # A crash or manual cleanup can leave fewer rows than were asked for.
        # Once every surviving row is final the batch is over, so speak with
        # what exists instead of waiting for a count that will never arrive.
        if not group:
            return
        delivered = sum(1 for j in group if j["state"] == "done")
        facts = self.result_facts(group, self.connection_labels(group))
        logger.info(
            "批次结果 batch=%s 张数=%d 成功=%d 事实=%s",
            job["batch"],
            len(group),
            delivered,
            " / ".join(facts),
        )
        adapter = self.ctx.adapter_mgr.get_adapter(session.adapter_name)
        if adapter is None:
            # Staying silent beats sending a line the plugin wrote itself: the
            # result is the persona's to say, and no model means no persona.
            logger.warning("结果说不到模型：适配器不在了 batch=%s", job["batch"])
            return
        im = adapter.get_capability(IMCapability)
        target = job["target"]
        now = int(time.time())
        notice = KiraMessageEvent(
            supported_elements=list((await im.get_message_metadata()).supported_elements),
            timestamp=now,
            adapter=adapter.info,
            message=KiraIMMessage(
                message_id="studio-" + job["batch"],
                self_id=target["self_id"],
                sender=User(**target["sender"]),
                group=Group(session_peer_id(session), target["group_name"])
                if session.session_type == "gm"
                else None,
                chain=MessageChain([Text("")]),
                timestamp=now,
                is_notice=True,
                is_mentioned=True,
                extra={
                    "nai_studio_completion": True,
                    "nai_studio_facts": facts,
                    "nai_studio_delivery_hint": self.delivery_hint(group),
                    "nai_studio_prompt_key": "result_prompt",
                },
            ),
        )
        notice.session = session
        notice.trigger(force=True)
        if not self.repo.claim_notice(job["batch"]):
            logger.info("这批已经通知过 batch=%s，跳过", job["batch"])
            return
        try:
            await self.ctx.event_bus.publish(notice)
        except Exception as exc:
            logger.warning("完成通知发不出去 batch=%s 原因=%s", job["batch"], exc)

    @staticmethod
    def generation_uncertain(job):
        """没有未请求或未受理证据的请求中断，不能当作确定出图失败。"""
        return (
            job.get("state") == "uncertain"
            and job.get("generated") is not True
            and job.get("unaccepted") is not True
            and not (job.get("request_started") is False and job.get("generated") is False)
            and NaiStudio.error_kind(job.get("error")) != "no_connection"
        )

    @staticmethod
    def delivery_hint(group):
        """对齐 AIIMG 发送话术，只用 done 确认已送达，不推断未知结果。"""
        if not group:
            return ""
        sent = sum(item.get("state") == "done" for item in group)
        send_unknown = any(item.get("state") == "send_uncertain" for item in group)
        generation_unknown = any(NaiStudio.generation_uncertain(item) for item in group)
        generated = sum(
            item.get("state") == "done" or item.get("generated") is True for item in group
        )
        failed = sum(
            item.get("state") == "failed" and item.get("generated") is not True for item in group
        )
        if any(item.get("delivery_mode") == "link" for item in group):
            return (f"仅链接投递，已确认发送 {sent} 条链接，未直接发图。"
                    "只报告已确认结果，不自行补图、补链接或重新生成。")
        if sent == len(group):
            text = "结果已经由插件直接发到这个会话里了，就在这条消息旁边。"
        elif sent:
            text = "有一部分结果已经由插件直接发到这个会话里了"
            if send_unknown:
                text += "；还有图片发送结果未确认，可能已经送到，不要自己找文件补发。"
            else:
                text += "；没发出去的部分不要自己找文件补发。"
        elif send_unknown:
            text = "有图片发送结果未确认，可能已经送到；不能说已经发送，也不要自己找文件补发。"
        elif any(item.get("state") in ACTIVE for item in group):
            text = "任务还在处理中，图片尚未确认发送成功；不要提前说已出图或媒体已发送。"
        elif generated:
            text = (
                f"有 {generated} 张图片已生成，但未确认发到这个会话；"
                "不能说媒体已发送，也不要自己找文件补发。"
            )
        elif generation_unknown:
            text = "本批次还有出图结果未确认的任务，不能说已经画好或确定失败。"
        elif all(item.get("state") == "cancelled" for item in group):
            text = "这批任务已取消，没有确认发送成功；按上面的取消和扣费事实说明。"
        else:
            text = "图片这次没有发出去，情况写在上面的结果信息里。"
        if generation_unknown and (sent or generated):
            text += "另外有出图结果未确认的任务，不要当成已经成功或确定失败。"
        if sent and failed:
            text += f"另外有 {failed} 张没有成功。"
        return text

    @staticmethod
    def result_facts(group, labels=None):
        """Per-image outcomes plus one batch summary, in plain words."""
        labels = labels or {}
        facts = []
        delivered = 0
        unconfirmed = False
        for index, item in enumerate(group, 1):
            if item.get("state") == "done":
                delivered += 1
                notes = list(item.get("notes") or [])
                switched = item.get("fallback_from")
                if switched:
                    before = labels.get(switched) or switched
                    after = labels.get(item.get("provider")) or item.get("provider")
                    if after:
                        notes.append(f"从 {before} 换到 {after}")
                facts.append(
                    f"第 {index} 张画好了"
                    + ("，链接已送达" if item.get("delivery_mode") == "link" else "")
                    + (f"（{'、'.join(notes)}）" if notes else "")
                )
            elif item.get("upload_failed"):
                unconfirmed = True
                facts.append(f"第 {index} 张已生成，但上传未成功确认，未发送链接或原图")
            elif item.get("state") == "send_uncertain":
                unconfirmed = True
                facts.append(f"第 {index} 张发送结果未确认（{NaiStudio.failure_word(item)}）")
            elif item.get("generated") is True:
                unconfirmed = True
                facts.append(
                    f"第 {index} 张已生成，但未确认发送（{NaiStudio.failure_word(item)}）"
                )
            elif NaiStudio.generation_uncertain(item):
                unconfirmed = True
                facts.append(f"第 {index} 张出图结果未确认（{NaiStudio.failure_word(item)}）")
            else:
                facts.append(f"第 {index} 张没成（{NaiStudio.failure_word(item)}）")
        if unconfirmed:
            facts.append(f"共 {len(group)} 张，已确认发送 {delivered} 张")
        else:
            facts.append(NaiStudio.batch_summary(len(group), delivered))
        return facts

    @staticmethod
    def failure_word(job):
        """只有明确未请求或未受理的证据才能说明没有扣费。"""
        kind = NaiStudio.error_kind(job.get("error"))
        reason = "取消了" if job.get("state") == "cancelled" else ERROR_LABELS.get(kind, "没成")
        if job.get("generated") is True:
            return f"{reason}，可能已经扣费"
        unrequested = job.get("request_started") is False and job.get("generated") is False
        if job.get("unaccepted") is True or unrequested or kind == "no_connection":
            return f"{reason}，没有扣费"
        return f"{reason}，可能已经扣费"

    @staticmethod
    def batch_summary(total, delivered):
        if total <= 0:
            return ""
        if delivered >= total:
            return f"{chinese_count(total)}张都好了"
        if delivered == 0:
            return f"{chinese_count(total)}张都没成"
        return f"{chinese_count(total)}张里成{chinese_count(delivered)}张"

    @register.page(
        "/presets",
        auth=True,
        menu=PageMenu(
            label={"zh": "NAI Studio", "en": "NAI Studio"},
            icon="Picture",
            order=110,
        ),
    )
    def preset_page(self):
        return PluginPage.from_folder("./web")

    @register.api(method="GET", path="/providers", auth=True)
    async def api_providers(self):
        """Runtime health of every configured image connection."""
        return {
            "now": time.time(),
            "health": self.health_map(),
        }

    @register.api(method="GET", path="/providers/health", auth=True)
    async def api_providers_health(self):
        """The same health map under a dedicated path; the page uses /providers."""
        return {
            "now": time.time(),
            "map": self.health_map(),
        }

    @register.api(method="POST", path="/providers/reset", auth=True)
    async def api_providers_reset(self, payload: ProviderTarget):
        self.client.health.reset(payload.id or None)
        return {"ok": True}

    @register.api(method="GET", path="/assets", auth=True)
    async def api_assets(self, query: str = "", offset: int = 0, limit: int = 40):
        return await self.asset_api.page(query, offset, limit)

    @register.api(method="POST", path="/assets/upload", auth=True)
    async def api_asset_upload(self, request: Request, name: str, mode: str = "image"):
        return await self.asset_api.upload(request, name, mode)

    @register.api(method="POST", path="/assets/from-gallery", auth=True)
    async def api_asset_from_gallery(self, payload: AssetFromGallery):
        return await self.asset_api.from_gallery(payload)

    @register.api(method="GET", path="/assets/{identity}", auth=True)
    async def api_asset_get(self, identity: str):
        return await self.asset_api.get(identity)

    @register.api(method="PUT", path="/assets/{identity}", auth=True)
    async def api_asset_update(self, identity: str, payload: AssetUpdate):
        return await self.asset_api.update(identity, payload)

    @register.api(method="DELETE", path="/assets/{identity}", auth=True)
    async def api_asset_delete(self, identity: str, revision: int):
        return await self.asset_api.delete(identity, revision)

    @register.api(method="GET", path="/assets/{identity}/image", auth=True)
    async def api_asset_image(self, identity: str):
        return await self.asset_api.image(identity)

    @register.api(method="GET", path="/assets/{identity}/thumbnail", auth=True)
    async def api_asset_thumbnail(self, identity: str):
        return await self.asset_api.image(identity, thumbnail=True)

    @register.api(method="POST", path="/picture-source/apply", auth=True)
    async def api_picture_apply(self, payload: PictureApply):
        return await self.picture_api.apply(payload)

    @register.api(method="POST", path="/roll/prepare", auth=True)
    async def api_roll_prepare(self, payload: RollPrepare):
        return await self.roll_api.prepare(payload)

    @register.api(method="POST", path="/fragments/prepare", auth=True)
    async def api_fragment_prepare(self, payload: FragmentPrepare):
        return await self.fragment_preparation_api.prepare(payload)

    @register.api(method="GET", path="/creation-backup/info", auth=True)
    async def api_backup_info(self):
        return await self.backup_api.info()

    @register.api(method="GET", path="/creation-backup/export", auth=True)
    async def api_backup_export(self, sections: str | None = None):
        return await self.backup_api.export(sections)

    @register.api(method="POST", path="/creation-backup/import", auth=True)
    async def api_backup_import(self, request: Request):
        baseline = revision(self.plugin_cfg)
        async with self.presets_lock:
            record = await self.backup_api.import_archive(
                request,
                apply_pending=lambda result: self.apply_backup_pending(result, baseline),
            )
        # 设置与连接只是待应用数据，应用到运行中的实例后不再回给页面。
        record.pop("pending_settings", None)
        record.pop("pending_connections", None)
        return record

    async def apply_backup_pending(self, result, baseline):
        """应用备份里的设置与连接；配置在导入途中被改过就整段放弃。"""
        if not result.pending_settings and not result.pending_connections:
            return {}
        manager = getattr(self.ctx, "plugin_mgr", None)
        if manager is None:
            raise ValueError("插件管理器不可用，设置与连接没有应用")
        async with self.config_lock:
            current = manager.get_plugin_config(PLUGIN_ID)
            if revision(current) != baseline:
                return {"applied": False, "message": "配置已被其他窗口修改，备份里的设置与连接没有应用"}
            merged = (
                dict(result.pending_settings)
                if result.pending_settings is not None
                else canonical(with_defaults(current))
            )
            connection = dict(merged.get("connection") or {})
            connection["connections"] = providers.dump_connections(
                merge_backup_connections(
                    providers.load_connections(current.get("connection") or {}),
                    result.pending_connections,
                )
            )
            merged["connection"] = connection
            merged["upload"] = with_defaults(current)["upload"]
            merged.pop("ai_upscale", None)
            config = normalize(merged)
            config["ai_upscale"] = with_defaults(current)["ai_upscale"]
            updated = await manager.update_plugin_config(PLUGIN_ID, config)
            self.adopt_config(updated)
            self.forget_changed_health(current, config)
        return {"applied": True, "revision": revision(updated)}

    async def _transfer_json(self, request: Request):
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(422, "请求体需为有效 JSON") from exc
        if not isinstance(payload, dict):
            raise HTTPException(422, "请求体需为 JSON 对象")
        return payload

    async def _commit_preset_transfer(self, meta, path, caller):
        options = meta.get("options") or {}
        replace = bool(options.get("replace"))
        default_model = str(options.get("default_model") or "nai4")
        async with self.presets_lock:
            result = await asyncio.to_thread(
                self.repo.import_preset_stream, path, replace=replace,
                default_model=default_model,
            )
            if replace:
                await asyncio.to_thread(self.repo.purge_orphan_previews, 0)
        return result

    async def _commit_asset_transfer(self, meta, path, caller):
        options = meta.get("options") or {}
        name = str(options.get("name") or meta.get("filename") or "素材")
        mode = str(options.get("mode") or "image")
        tags = options.get("tags") or ()
        if isinstance(tags, str):
            tags = tuple(part.strip() for part in tags.split(",") if part.strip())
        elif isinstance(tags, (list, tuple)):
            tags = tuple(str(part) for part in tags)
        else:
            tags = ()
        data = await asyncio.to_thread(Path(path).read_bytes)
        asset = await asyncio.to_thread(
            self.asset_service.save_image,
            caller,
            data,
            name,
            description=str(options.get("description") or ""),
            favorite=bool(options.get("favorite")),
            tags=tags,
            mode=mode,
        )
        return asset_record(asset)

    async def _commit_backup_transfer(self, meta, path, caller):
        baseline = revision(self.plugin_cfg)
        async with self.presets_lock:
            with open(path, "rb") as source:
                record = await self.backup_api.import_staged(
                    source,
                    apply_pending=lambda result: self.apply_backup_pending(result, baseline),
                    limits=TRANSFER_BACKUP_LIMITS,
                )
        record.pop("pending_settings", None)
        record.pop("pending_connections", None)
        return record

    @register.api(method="GET", path="/transfers/uploads", auth=True)
    async def api_transfer_uploads(self, kind: str | None = None):
        return await self.transfer_api.list_uploads(kind)

    @register.api(method="POST", path="/transfers/uploads", auth=True)
    async def api_transfer_upload_create(self, request: Request):
        return await self.transfer_api.create_upload(await self._transfer_json(request))

    @register.api(method="GET", path="/transfers/uploads/{identity}", auth=True)
    async def api_transfer_upload_get(self, identity: str):
        return await self.transfer_api.upload_status(identity)

    @register.api(method="PUT", path="/transfers/uploads/{identity}/chunks/{index}", auth=True)
    async def api_transfer_upload_chunk(self, identity: str, index: int, request: Request,
                                        sha256: str | None = None):
        return await self.transfer_api.upload_chunk(identity, index, request, sha256)

    @register.api(method="POST", path="/transfers/uploads/{identity}/commit", auth=True)
    async def api_transfer_upload_commit(self, identity: str):
        return await self.transfer_api.commit_upload(identity)

    @register.api(method="DELETE", path="/transfers/uploads/{identity}", auth=True)
    async def api_transfer_upload_delete(self, identity: str):
        return await self.transfer_api.delete_upload(identity)

    @register.api(method="GET", path="/transfers/exports", auth=True)
    async def api_transfer_exports(self, kind: str | None = None):
        return await self.transfer_api.list_exports(kind)

    @register.api(method="POST", path="/transfers/exports", auth=True)
    async def api_transfer_export_create(self, request: Request):
        return await self.transfer_api.create_export(await self._transfer_json(request))

    @register.api(method="GET", path="/transfers/exports/{identity}", auth=True)
    async def api_transfer_export_get(self, identity: str):
        return await self.transfer_api.export_status(identity)

    @register.api(method="GET", path="/transfers/exports/{identity}/download", auth=True)
    async def api_transfer_export_download(self, identity: str, request: Request):
        return await self.transfer_api.download_export(identity, request)

    @register.api(method="POST", path="/transfers/exports/{identity}/retry", auth=True)
    async def api_transfer_export_retry(self, identity: str):
        return await self.transfer_api.retry_export(identity)

    @register.api(method="DELETE", path="/transfers/exports/{identity}", auth=True)
    async def api_transfer_export_delete(self, identity: str):
        return await self.transfer_api.delete_export(identity)

    @register.api(method="GET", path="/recipes", auth=True)
    async def api_recipes(self, query: str = "", offset: int = 0, limit: int = 40):
        return await self.recipe_api.page(query, offset, limit)

    @register.api(method="POST", path="/recipes", auth=True)
    async def api_recipe_create(self, payload: RecipeWrite):
        return await self.recipe_api.save(payload)

    @register.api(method="GET", path="/recipes/template", auth=True)
    async def api_recipe_template(self):
        return await self.recipe_api.template()

    @register.api(method="GET", path="/recipes/{identity}", auth=True)
    async def api_recipe_get(self, identity: str):
        return await self.recipe_api.get(identity)

    @register.api(method="PUT", path="/recipes/{identity}", auth=True)
    async def api_recipe_update(self, identity: str, payload: RecipeWrite):
        return await self.recipe_api.save(payload, identity)

    @register.api(method="DELETE", path="/recipes/{identity}", auth=True)
    async def api_recipe_delete(self, identity: str, revision: int):
        return await self.recipe_api.delete(identity, revision)

    @register.api(method="POST", path="/recipes/{identity}/apply", auth=True)
    async def api_recipe_apply(self, identity: str, payload: RecipeApply):
        return await self.recipe_api.apply(identity, payload)

    @register.api(method="GET", path="/ai-upscale/info", auth=True)
    async def api_ai_upscale_info(self):
        return {"enabled": self.option("ai_upscale", "enabled", False) is True}

    @register.api(method="GET", path="/config", auth=True)
    async def api_config(self):
        config = (
            self.ctx.plugin_mgr.get_plugin_config(PLUGIN_ID)
            if self.ctx.plugin_mgr
            else self.plugin_cfg
        )
        return {
            "revision": revision(config),
            "config": public_config(canonical(with_defaults(config))),
            "schema": schema(),
            "version": self.manifest_version(),
            "active_tasks": len(self.worker.tasks) + int(self._ai_upscaler.busy) + len(self.uploads.pending),
        }

    def manifest_version(self):
        """The version the workbench shows in its rail footer."""
        try:
            data = json.loads((Path(__file__).resolve().with_name("manifest.json")).read_text("utf-8"))
        except (OSError, ValueError):
            return ""
        return str(data.get("version") or "")

    @register.api(method="PUT", path="/config", auth=True)
    async def api_save_config(self, payload: ConfigUpdate):
        manager = self.ctx.plugin_mgr
        if manager is None:
            raise HTTPException(503, "插件管理器不可用")
        async with self.config_lock:
            current = manager.get_plugin_config(PLUGIN_ID)
            if payload.revision != revision(current):
                raise HTTPException(409, "其他窗口已更新配置，请重新加载")
            if (self.worker.tasks or self._ai_upscaler.busy or self.uploads.pending) and not payload.allow_reload:
                raise HTTPException(409, "仍有绘图任务运行，需确认后才能重载配置")
            try:
                config = normalize(merge_config(payload.config, current))
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            updated = await manager.update_plugin_config(PLUGIN_ID, config)
            self.adopt_config(updated)
            self.forget_changed_health(current, config)
            return {
                "config": public_config(canonical(with_defaults(updated))),
                "revision": revision(updated),
                "schema": schema(),
                "active_tasks": 0,
            }

    def adopt_config(self, config):
        """Point the running instance at the config that was just saved.
        The framework reloads a plugin after a save, but relying on that alone
        leaves a window (and any manager that only persists) where requests
        still use the connection snapshot taken at startup.
        """
        self.plugin_cfg = with_defaults(config)
        if getattr(self, "uploads", None) and not self.uploads.pending:
            self.uploads.slots = asyncio.Semaphore(self.plugin_cfg["upload"]["concurrency"])
        connection = config.get("connection") or {}
        self.client.config = connection
        # The worker holds its own reference to the queue section. Without this
        # line a saved capacity/per-user/cooldown keeps being ignored until a
        # reload, while the page already shows the new numbers.
        if self.worker is not None:
            self.worker.config = config.get("queue") or {}
            refresh = getattr(self.worker, "refresh_worker_count", None)
            if callable(refresh):
                refresh()
        forget = getattr(self.client, "forget_capabilities", None)
        if callable(forget):
            forget()
        self.client.health.configure(
            connection.get("breaker_threshold", 3),
            connection.get("breaker_cooldown", 120),
        )

    def forget_changed_health(self, previous, current):
        """Drop stale counters when a connection changed or was removed."""
        try:
            before = {
                item["id"]: item
                for item in providers.load_connections(previous.get("connection") or {})
            }
            after = providers.load_connections(current.get("connection") or {})
        except ValueError:
            return
        kept = {entry["id"] for entry in after}
        for identifier in set(before) - kept:
            self.client.health.reset(identifier)
        for entry in after:
            old = before.get(entry["id"])
            # A new key or a new proxy is a different path to the provider, so
            # its counters start over instead of borrowing the old luck.
            if old is None or any(
                old[key] != entry[key]
                for key in ("protocol", "base_url", "keys", "proxy", "stream")
            ):
                self.client.health.reset(entry["id"])

    @staticmethod
    def apply_ops(document, ops, defaults=None):
        """Apply small preset edits without shipping the whole document."""
        return apply_preset_ops(document, ops, defaults)

    def collect_previews(self, document):
        """Return preview ids for the document, cached per (revision, version)."""
        key = (document["revision"], self._preview_version)
        if self._preview_ids is not None and self._preview_key == key:
            return self._preview_ids
        ids = [
            entry["id"]
            for entry in document["presets"] + document["fragments"]
            if self.repo.preview_path(entry["id"]).is_file()
        ]
        self._preview_ids = ids
        self._preview_key = key
        return ids

    def read_presets_page(self, model, kind, category, terms, favorites, offset, limit):
        """Build the compact page response; runs in a worker thread.

        The window, counters and totals all come from SQL, so paging a
        twenty-thousand-row library never materialises it here.
        """
        page = self.repo.page(
            kind, category, model, terms, favorites, offset, limit
        )
        defaults = self.repo.defaults()
        default_ids = [
            value
            for value in defaults.values()
            if value and not value.startswith("builtin-quality-")
        ]
        return {
            "revision": page["revision"],
            "defaults": {name: defaults.get(name, "") for name in ("nai4", "nai5")},
            "counts": page["counts"],
            "total": page["total"],
            "offset": page["offset"],
            "limit": page["limit"],
            "has_more": page["has_more"],
            "previews": [
                item["id"]
                for item in page["items"]
                if self.repo.preview_path(item["id"]).is_file()
            ],
            "default_items": self.repo.rows_by_ids("presets", default_ids),
            "items": page["items"],
        }

    @register.api(method="GET", path="/presets", auth=True)
    async def api_presets(self, request: Request):
        document = await asyncio.to_thread(self.repo.document)
        cache_key = (document["revision"], self._preview_version)
        cached = self._presets_json
        if cached is not None and cached[0] == cache_key:
            text, packed = cached[1], cached[2]
        else:
            previews = await asyncio.to_thread(self.collect_previews, document)
            payload = {**document, "preview_ids": previews}
            text = await asyncio.to_thread(json.dumps, payload, ensure_ascii=False)
            packed = await asyncio.to_thread(gzip.compress, text.encode("utf-8"))
            self._presets_json = (cache_key, text, packed)
        if "gzip" in request.headers.get("accept-encoding", "").lower():
            return Response(
                packed,
                media_type="application/json",
                headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"},
            )
        return Response(text, media_type="application/json", headers={"Vary": "Accept-Encoding"})

    @register.api(method="GET", path="/presets/page", auth=True)
    async def api_presets_page(
        self,
        request: Request,
        model: str = "",
        kind: str = "presets",
        category: str = "all",
        query: str = "",
        favorites: str = "",
        offset: int = 0,
        limit: int = 60,
    ):
        """Compact, paginated and server-filtered view of the preset document."""
        try:
            model = family(model or self.option("access", "default_family", "nai4") or "nai4")
        except ValueError as exc:
            raise HTTPException(422, "模型需为 nai4 或 nai5") from exc
        if kind not in PAGE_KINDS:
            raise HTTPException(422, "类型需为 presets、fragments 或 all")
        if category != "all" and category not in PAGE_CATEGORIES:
            raise HTTPException(
                422,
                "分类需为 style、character、clothing、scene、action、item、unclassified 或 all",
            )
        if not 0 <= offset <= 200000:
            raise HTTPException(422, "起始位置需在 0-200000 之间")
        if not 1 <= limit <= 200:
            raise HTTPException(422, "每页数量需在 1-200 之间")
        if len(query) > PAGE_QUERY_LIMIT:
            raise HTTPException(422, f"搜索词最多 {PAGE_QUERY_LIMIT} 个字")
        payload = await asyncio.to_thread(
            self.read_presets_page,
            model,
            kind,
            category,
            search_terms(query),
            favorites == "1",
            offset,
            limit,
        )
        text = await asyncio.to_thread(json.dumps, payload, ensure_ascii=False)
        # crc32, not hash(): the built-in hash is salted per process, so a
        # restarted plugin would invalidate every browser cache for no reason.
        etag = '"%d-%d"' % (payload["revision"], zlib.crc32(text.encode("utf-8")))
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers={"ETag": etag})
        headers = {"Vary": "Accept-Encoding", "ETag": etag}
        if "gzip" in request.headers.get("accept-encoding", "").lower():
            packed = await asyncio.to_thread(gzip.compress, text.encode("utf-8"))
            return Response(
                packed,
                media_type="application/json",
                headers={**headers, "Content-Encoding": "gzip"},
            )
        return Response(text, media_type="application/json", headers=headers)

    @register.api(method="POST", path="/gallery/compare", auth=True)
    async def api_gallery_compare(self, payload: GalleryCompare):
        return await self.gallery_comparison_api.compare(payload)

    @register.api(method="GET", path="/gallery", auth=True)
    async def api_gallery(self, offset: int = 0, limit: int = 48, query: str = "",
                          date_from: str = "", date_to: str = "", batch: str = "",
                          favorites: bool = False):
        """管理来源查询同一图库，筛选不生成或改变原请求。"""
        try:
            caller = self.invocations.web_caller()
        except ValueError as exc:
            raise HTTPException(503, str(exc)) from None
        owner = None if self.invocations.is_gallery_admin(caller) else caller.owner
        try:
            page = await asyncio.to_thread(self.repo.gallery, offset, limit, owner, favorites,
                                           query=query, date_from=date_from, date_to=date_to, batch=batch)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        try:
            if self.invocations.web_caller() != caller:
                raise ValueError("图库来源已变化，请重新加载")
        except ValueError as exc:
            raise HTTPException(503, str(exc)) from None
        records = page.get("items", [])
        labels = self.connection_labels(records)
        items = []
        for item in records:
            row = dict(item)
            # 保留编号给导出使用；同页的显示名来自同一份连接快照。
            row["provider_name"] = labels.get(row.get("provider"), "")
            row["fallback_from_name"] = labels.get(row.get("fallback_from"), "")
            items.append(row)
        return {**page, "items": items}

    @register.api(method="GET", path="/tasks", auth=True)
    async def api_tasks(self):
        """Queue positions and the newest jobs, oldest first inside the list."""
        return await asyncio.to_thread(self.queue_overview)

    RESOLVE_ACTIONS = {"adopt": "收下", "retry": "重画", "drop": "放弃"}
    RESOLVE_LIMIT = 20

    def resolve_payload(self, job):
        """复用已保存请求，不借用后来消息的图片或参数；一条任务只重画一张。"""
        request = stored_request(job.get("request"))
        seed = job.get("seed") or request.seed
        if type(seed) is not int or not 0 < seed < 4294967296:
            raise ValueError("这条旧任务没存可复用的种子，请重新从图库选图生成")
        request = replace(request, seed=seed)
        vibes = reference_list(job.get("vibe"))
        directors = list(job.get("director") or ())
        if len(vibes) != request.vibe_count() or len(directors) != len(request.director):
            raise ValueError("原任务的参考图记录不完整，请重新选图，不能少带参考重画")
        references = ([request.reference] if request.reference else []) + vibes + directors
        if any(not self.repo.reference_path(identity).is_file() for identity in references):
            raise ValueError("原任务的参考图已被清理，请重新选图，不能无参考重画")
        payload = {key: copy.deepcopy(job[key]) for key in (
            "owner", "sid", "source", "artist", "preset", "fragments", "raw", "preview",
            "vibe", "director", "target", "anlas", "source_images", "source_recipe",
            "source_roll", "fragment_expansion",
        ) if key in job}
        payload.update(
            request=asdict(request), count=1, batch=uuid.uuid4().hex, parent=job["id"],
            attempts=0, seed=seed, seed_frozen=True,
            notes=["人工确认后重新排队，可能再次计费；沿用原请求与种子"],
            **policy(self.plugin_cfg.get("upload", {})),
            **self.worker.retry_options(),
        )
        return payload

    async def _resolve_origin(self, job):
        """只信任务保存的来源，不接受网页传入的新归属；权限始终重新读取。"""
        sid = job.get("sid")
        target = job.get("target") or {}
        sender = target.get("sender") or {}
        expected = target.get("internal_id")
        user_id = sender.get("user_id")
        if not isinstance(sid, str) or not expected or user_id is None:
            raise ValueError("这条旧任务没存原聊天身份，不能安全补发或重画；请重新从图库选图")
        caller = CallerIdentity(sid.split(":", 1)[0], str(user_id), sid, expected)
        if caller.owner != job.get("owner"):
            raise HTTPException(403, "任务归属与原聊天身份不一致，不能处理")
        allowed = sid == "webchat:dm:admin" or bool(
            {caller.user_id, f"{caller.platform}:{caller.user_id}"}
            & set(map(str, self.option("access", "allowlist", [])))
        )
        try:
            self._check_model_allowed(family(stored_request(job.get("request")).model), allowed)
        except ValueError as exc:
            raise HTTPException(403, "原用户现在不能使用这个模型，任务没有重发") from exc
        await self._delivery_session(sid, expected)

    @register.api(method="POST", path="/tasks/resolve", auth=True)
    async def api_tasks_resolve(self, payload: TaskResolve):
        """整组先校验再操作；重画防重、补发只认领一次。"""
        if payload.action == "retry" and not payload.confirm:
            raise HTTPException(422, "重新画可能再次计费，确认后再提交 confirm=true")
        identities = list(dict.fromkeys(payload.ids))
        if any(re.fullmatch(r"[0-9a-f]{32}", identity) is None for identity in identities):
            raise HTTPException(422, "任务编号格式不对，请从任务列表选中后处理")
        try:
            caller = self.invocations.web_caller()
        except ValueError as exc:
            raise HTTPException(503, str(exc)) from exc
        admin = self.invocations.is_gallery_admin(caller)
        async with self.resolve_lock:
            jobs, planned = [], []
            try:
                # 整组编号、归属、状态、来源都合格后，才允许有副作用。
                for identity in identities:
                    job = await asyncio.to_thread(self.repo.job, identity)
                    if job is None:
                        raise HTTPException(404, "找不到这条任务")
                    if not admin and job.get("owner") != caller.owner:
                        raise HTTPException(403, "只能处理自己的任务")
                    state = job["state"]
                    if payload.action == "retry":
                        if state not in {"failed", "uncertain", "cancelled"}:
                            raise ValueError("只有失败或结果不明的任务能重画")
                        await self._resolve_origin(job)
                        if not job.get("retried_as"):
                            planned.append(self.resolve_payload(job))
                    elif payload.action == "adopt":
                        already = state == "done" and job.get("manual_delivery")
                        if not already and (
                            state != "send_uncertain" or not self.repo.image_path(identity).is_file()
                        ):
                            raise ValueError("这条任务没有已经画好的图可以补发")
                        await self._resolve_origin(job)
                    elif state not in {"failed", "uncertain", "send_uncertain", "cancelled"}:
                        raise ValueError("只有失败或结果不明的任务能放弃")
                    jobs.append(job)
                results = []
                if payload.action == "retry":
                    # 同步入队必须在本事件循环；submit 检查每人配额与冷却。
                    made = self.worker.replay(planned) if planned else []
                    new_ids = {item["parent"]: item["id"] for item in made}
                    for job in jobs:
                        new_id = job.get("retried_as") or new_ids[job["id"]]
                        already = bool(job.get("retried_as"))
                        current = self.repo.job(new_id)
                        message = ("已经重新排队，不会重复提交 " if already else "已重新排队 ") + new_id
                        results.append({
                            "id": job["id"], "ok": True, "new_id": new_id, "already": already,
                            "state": current["state"] if current else "missing", "message": message,
                        })
                elif payload.action == "adopt":
                    for job in jobs:
                        if job["state"] == "done":
                            results.append({"id": job["id"], "ok": True, "state": "done",
                                            "already": True, "message": "这张图已补发，不会再发一次"})
                            continue
                        claimed = False
                        try:
                            await self._resolve_origin(job)
                            # 先恢复队列，再认领新 ready 行，避免首次提交把它恢复两次。
                            self.worker.start()
                            self.repo.claim_delivery(job)
                            claimed = True
                            sending = asyncio.create_task(self.deliver(job), name="nai-studio-adopt-" + job["id"])
                            self.worker.tasks[job["id"]] = sending
                            try:
                                await sending
                            finally:
                                if self.worker.tasks.get(job["id"]) is sending:
                                    self.worker.tasks.pop(job["id"], None)
                        except asyncio.CancelledError:
                            if claimed:
                                self.repo.transition(job, "send_uncertain", error="补发被取消，送达情况不明")
                            raise
                        except Exception as exc:
                            reason = str(exc) if isinstance(exc, (ValueError, RemoteError, HTTPException)) else type(exc).__name__
                            if claimed:
                                self.repo.transition(job, "send_uncertain", error="补发未确认：" + reason)
                            results.append({"id": job["id"], "ok": False, "state": job["state"],
                                            "message": "没有重新生成图片，补发未确认：" + reason})
                        else:
                            results.append({"id": job["id"], "ok": True, "state": "done", "message": "已补发"})
                else:
                    for job in jobs:
                        self.repo.transition(job, "cancelled", error="人工确认为失败")
                        results.append({"id": job["id"], "ok": True, "state": "cancelled", "message": "已放弃"})
                return {"action": payload.action, "results": results}
            except Conflict as exc:
                raise HTTPException(409, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc

    def queue_overview(self):
        capacity = bounded(self.plugin_cfg.get("queue", {}).get("capacity", 0), "队列上限", 1, 1000, integer=True)
        if self.worker.lock:
            # A coroutine can die without the process leaving, and a job left in
            # a live state would then look like it has been running forever.
            self.worker.sweep()
        jobs = self.repo.active_jobs()
        running = [
            job for job in jobs
            if job.get("state") in {"preparing", "requesting", "ready", "sending"}
        ]
        unconfirmed = self.repo.count_jobs({"uncertain", "send_uncertain"})
        queued = sorted(
            (job for job in jobs if job.get("state") == "queued"),
            key=lambda job: (job.get("created", 0), job.get("id", "")),
        )
        positions = {job["id"]: len(running) + index for index, job in enumerate(queued)}
        recent = self.repo.recent_jobs(limit=12)
        spent = [
            job["finished"] - job["started"]
            for job in recent
            if isinstance(job.get("finished"), (int, float))
            and isinstance(job.get("started"), (int, float))
            and job["finished"] > job["started"]
        ]
        return {
            "capacity": int(capacity),
            "running": len(running),
            "queued": len(queued),
            "unconfirmed": unconfirmed,
            "seconds": round(sum(spent) / len(spent), 1) if spent else None,
            "recent": [
                {
                    "id": job.get("id", ""),
                    "state": job.get("state", ""),
                    # Raw ids plus the names the page can show instead.
                    "provider": job.get("provider", ""),
                    "provider_name": self.connection_label(job.get("provider", "")),
                    "fallback_from": job.get("fallback_from") or "",
                    "fallback_name": self.connection_label(job.get("fallback_from")),
                    "preset": job.get("preset", ""),
                    "model": job.get("request", {}).get("model", ""),
                    "prompt": job.get("request", {}).get("prompt", ""),
                    "created": job.get("created", 0),
                    # Elapsed time per row; zero while a job has not started.
                    "started": job.get("started", 0),
                    "finished": job.get("finished", 0),
                    "waiting": positions.get(job["id"], 0),
                    # Why a row failed, when it did, and what was altered for
                    # the picture; both were missing from the acceptance run.
                    "error": str(job.get("error") or ""),
                    "notes": list(job.get("notes") or []),
                    # 重试次数、等待时刻与可用动作；旧任务缺少证据时不提供重画。
                    "attempts": int(job.get("attempts") or 0),
                    "attempts_max": job.get("attempts_max"),
                    "parent": job.get("parent") or "",
                    "retried_as": job.get("retried_as") or "",
                    "retry_ready_at": job.get("retry_ready_at") or 0,
                    "can_retry": job["state"] in {"failed", "uncertain", "cancelled"}
                    and not job.get("retried_as")
                    and bool((job.get("target") or {}).get("internal_id"))
                    and bool(job.get("seed") or (job.get("request") or {}).get("seed")),
                    "can_adopt": job["state"] == "send_uncertain"
                    and bool((job.get("target") or {}).get("internal_id"))
                    and self.repo.image_path(job["id"]).is_file(),
                    "can_drop": job["state"] in {"failed", "uncertain", "send_uncertain"},
                }
                for job in recent
            ],
        }

    @register.api(method="PUT", path="/gallery/{identity}/favorite", auth=True)
    async def api_gallery_favorite(self, identity: str, payload: GalleryFavorite):
        try:
            favorite = await asyncio.to_thread(
                self.repo.favorite_gallery_image, identity, payload.favorite
            )
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {"id": identity, "favorite": favorite}

    @register.api(method="POST", path="/gallery/delete", auth=True)
    async def api_gallery_delete(self, payload: GalleryDelete):
        removed = await asyncio.to_thread(self.repo.delete_tasks, payload.ids)
        return {"deleted": len(removed), "ids": removed}

    @register.api(method="GET", path="/gallery/{identity}/thumbnail", auth=True)
    async def api_gallery_thumbnail(self, identity: str):
        image_path = self.repo.image_path(identity)
        if not image_path.is_file():
            raise HTTPException(404, "图片不存在或已清理")
        thumbnail_path = self.repo.image_thumbnail_path(identity)
        if not thumbnail_path.is_file():
            data = await asyncio.to_thread(image_path.read_bytes)
            thumbnail = await asyncio.to_thread(thumbnail_bytes, data)
            await asyncio.to_thread(self.repo.write, thumbnail_path, thumbnail)
        return FileResponse(
            thumbnail_path,
            media_type="image/webp",
            headers={"Cache-Control": "public, max-age=31536000, immutable"},
        )

    @register.api(method="GET", path="/gallery/{identity}/preview", auth=True)
    async def api_gallery_preview(self, identity: str):
        source = self.repo.image_path(identity)
        if not source.is_file():
            raise HTTPException(404, "图片不存在或已清理")
        path = self.repo.image_screen_path(identity)
        if not path.is_file():
            data = await asyncio.to_thread(source.read_bytes)
            await asyncio.to_thread(self.repo.write, path, await asyncio.to_thread(screen_bytes, data))
        return FileResponse(
            path,
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=31536000, immutable"},
        )

    @register.api(method="GET", path="/presets/{identity}/screen", auth=True)
    async def api_preset_screen(self, identity: str):
        async with self.presets_lock:
            source = self.repo.preview_path(identity)
            if not self.has_entry(identity) or not source.is_file():
                raise HTTPException(404, "没有展示图")
            path = self.repo.preview_screen_path(identity)
            if not path.is_file():
                data = await asyncio.to_thread(source.read_bytes)
                await asyncio.to_thread(
                    self.repo.write, path, await asyncio.to_thread(screen_bytes, data)
                )
        return FileResponse(
            path,
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=31536000, immutable"},
        )

    @register.api(method="GET", path="/gallery/{identity}/image", auth=True)
    async def api_gallery_image(self, identity: str):
        image_path = self.repo.image_path(identity)
        if not image_path.is_file():
            raise HTTPException(404, "图片不存在或已清理")
        # The suffix was chosen from magic bytes when the file was written, so
        # it also tells the browser what this really is.
        media_type = {".jpg": "image/jpeg", ".webp": "image/webp"}.get(
            image_path.suffix.lower(), "image/png"
        )
        return FileResponse(
            image_path,
            media_type=media_type,
            headers={"Cache-Control": "public, max-age=31536000, immutable"},
        )

    @register.api(method="PUT", path="/presets", auth=True)
    async def api_save_presets(self, payload: PresetUpdate):
        async with self.presets_lock:
            try:
                document = await asyncio.to_thread(
                    self.repo.save_presets, payload.revision, payload.model_dump()
                )
                # The replaced document may have dropped entries; their
                # pictures stop being reachable at this point.
                await asyncio.to_thread(self.repo.purge_orphan_previews, 0)
                return {"revision": document["revision"]}
            except Conflict as exc:
                raise HTTPException(409, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc

    @register.api(method="POST", path="/presets/patch", auth=True)
    async def api_patch_presets(self, payload: PresetPatch):
        async with self.presets_lock:
            try:
                if favorites_only(payload):
                    # A star toggle touches one row; writing it straight to SQL
                    # avoids copying the whole library just to flip a flag.
                    revision = await asyncio.to_thread(
                        self.repo.set_favorites, payload.ops, payload.revision
                    )
                    return {"revision": revision}
                if payload.defaults is None and len(payload.ops) == 1:
                    op = payload.ops[0]
                    if isinstance(op, dict) and op.get("op") in ("upsert", "move", "place"):
                        if op["op"] == "move":
                            op = {**op, "ids": patch_ids(op)}
                        revision = await asyncio.to_thread(
                            self.repo.patch_one_preset_op, payload.revision, op
                        )
                        return {"revision": revision}
                document = await asyncio.to_thread(self.repo.presets)
                if payload.revision != document["revision"]:
                    raise Conflict("其他窗口已更新预设，请重新加载后再保存")
                # Copy-on-write: a rejected op raises before anything is stored,
                # so the cached document keeps matching its revision.
                updated = self.apply_ops(document, payload.ops, payload.defaults)
                saved = await asyncio.to_thread(
                    self.repo.commit_patch,
                    payload.revision,
                    updated,
                    touched_ids(payload.ops),
                    reorders(payload.ops),
                )
                kept = {
                    entry["id"]
                    for kind in PATCH_KINDS
                    for entry in updated.get(kind, ())
                }
                gone = [
                    entry["id"]
                    for kind in PATCH_KINDS
                    for entry in document.get(kind, ())
                    if entry["id"] not in kept
                ]
                if gone:
                    await asyncio.to_thread(self.repo.forget_previews, gone)
                return {"revision": saved["revision"]}
            except Conflict as exc:
                raise HTTPException(409, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc

    @register.api(method="GET", path="/presets/defaults", auth=True)
    async def api_default_presets(self):
        return await asyncio.to_thread(self.repo.default_entries)

    @register.api(method="POST", path="/presets/default", auth=True)
    async def api_save_default(self, payload: DefaultPreset):
        async with self.presets_lock:
            try:
                revision = await asyncio.to_thread(
                    self.repo.save_default_preset, payload.model_dump()
                )
            except Conflict as exc:
                raise HTTPException(409, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        return {"revision": revision, "id": payload.id}

    @register.api(method="PUT", path="/presets/defaults", auth=True)
    async def api_set_default(self, payload: DefaultUpdate):
        async with self.presets_lock:
            try:
                revision = await asyncio.to_thread(
                    self.repo.set_default, family(payload.model), payload.id.strip()
                )
            except Conflict as exc:
                raise HTTPException(409, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        return {"revision": revision}

    @register.api(method="DELETE", path="/presets/default/{identity}", auth=True)
    async def api_delete_default(self, identity: str):
        async with self.presets_lock:
            try:
                revision = await asyncio.to_thread(
                    self.repo.delete_default_preset, identity
                )
            except Conflict as exc:
                raise HTTPException(409, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(404, str(exc)) from exc
        await asyncio.to_thread(self.repo.forget_previews, [identity])
        return {"revision": revision}

    @register.api(method="POST", path="/presets/import-folder", auth=True)
    async def api_import_folder(self, payload: FolderImport):
        folder = Path(payload.path.strip()).expanduser()
        if not folder.is_absolute():
            raise HTTPException(400, "请填写完整的文件夹路径")
        source = folder / "presets.json"
        if not source.is_file():
            raise HTTPException(404, "文件夹里没有 presets.json")
        try:
            # Reading first and parsing later would let a huge (or sparse) file
            # be pulled into memory before any limit could notice.
            if (await asyncio.to_thread(source.stat)).st_size > MAX_DOCUMENT_BYTES:
                raise HTTPException(413, f"presets.json 超过 {MAX_DOCUMENT_BYTES // 1048576} MB")
            raw = json.loads(await asyncio.to_thread(source.read_text, "utf-8"))
            if payload.rename_duplicates and isinstance(raw, dict):
                # Settle duplicates inside the file first, so validation passes;
                # merging renames against the library names afterwards.
                for key in ("presets", "fragments"):
                    if isinstance(raw.get(key), list):
                        rename_duplicates(raw[key])
            incoming = preset_document(raw)
        except (OSError, ValueError) as exc:
            raise HTTPException(422, f"presets.json 无法读取：{exc}") from exc
        return await self.import_document(
            incoming,
            replace=payload.replace,
            rename_duplicates=payload.rename_duplicates,
            folder=folder / "previews",
        )

    @register.api(method="POST", path="/presets/import", auth=True)
    async def api_import_document(self, payload: PresetImport):
        try:
            incoming = preset_document(self.importable(payload.document))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return await self.import_document(
            incoming, mode="append", replace=payload.replace
        )

    @staticmethod
    def importable(document):
        """Drop defaults that point outside the file being imported.

        A pasted export may name a preset from the library it came from; that
        must not fail the import, and the id is meaningless here anyway.
        """
        if not isinstance(document, dict):
            return document
        known = {
            entry.get("id")
            for key in ("presets",)
            for entry in (document.get(key) or ())
            if isinstance(entry, dict)
        }
        defaults = document.get("defaults")
        if not isinstance(defaults, dict):
            return document
        return {
            **document,
            "defaults": {
                model: (str(identity) if identity in known else "")
                for model, identity in defaults.items()
            },
        }

    async def import_document(
        self, incoming, *, mode="merge", replace=False, rename_duplicates=False, folder=None
    ):
        """Merge validated entries into the library with one guarded write.

        Only the incoming file is re-validated: re-parsing every existing entry
        made each import into a 20k-entry library cost roughly half a second on
        its own, and the stored rows were already validated when they landed.
        """
        async with self.presets_lock:
            try:
                if replace:
                    saved = await asyncio.to_thread(self.repo.replace_presets, incoming)
                    # Every old row left at once, so nothing points at its
                    # picture any more; the sweep also clears older leftovers.
                    await asyncio.to_thread(self.repo.purge_orphan_previews, 0)
                    result = {
                        "revision": saved["revision"],
                        "presets": len(saved["presets"]),
                        "fragments": len(saved["fragments"]),
                    }
                else:
                    if mode == "append":
                        # Append only collides with ids and names it names, so
                        # the repository resolves those and never reads or
                        # rewrites the rest of the library.
                        saved = await asyncio.to_thread(
                            self.repo.append_entries, incoming, self.repo.revision()
                        )
                        result = saved
                    else:
                        current = await asyncio.to_thread(self.repo.presets)
                        merged = self.merge_presets(current, incoming, rename_duplicates)
                        saved = await asyncio.to_thread(
                            self.repo.commit_patch, current["revision"], merged
                        )
                        result = {
                            "revision": saved["revision"],
                            "presets": len(saved["presets"]),
                            "fragments": len(saved["fragments"]),
                        }
            except Conflict as exc:
                raise HTTPException(409, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            copied = (
                await asyncio.to_thread(self.import_previews, folder, incoming)
                if folder is not None
                else 0
            )
            self._preview_version += 1
        return {**result, "copied": copied}

    @staticmethod
    def merge_presets(current, incoming, rename=False):
        """Merge by id, replacing stored rows that share an id.

        Duplicate names are a hard error unless the caller asked for automatic
        renaming, which is what the import dialog's checkbox means.
        """
        presets = {entry["id"]: entry for entry in current["presets"]}
        fragments = {entry["id"]: entry for entry in current["fragments"]}
        for entry in incoming["presets"]:
            presets[entry["id"]] = entry
        for entry in incoming["fragments"]:
            fragments[entry["id"]] = entry
        merged = {
            "presets": list(presets.values()),
            "fragments": list(fragments.values()),
        }
        for kind in ("presets", "fragments"):
            if rename:
                rename_duplicates(merged[kind])
                continue
            counts = name_index(merged[kind])
            clash = next((name for (_, name), count in counts.items() if count > 1), None)
            if clash is not None:
                raise ValueError(f"同模型内的预设名称不能重复：{clash}")
        defaults = dict(current["defaults"])
        for model, identity in incoming["defaults"].items():
            if identity and identity in presets:
                defaults[model] = identity
        merged["defaults"] = defaults
        return merged

    @staticmethod
    def append_presets(current, incoming):
        """Append imported entries without overwriting anything.

        This is the WebUI's "导入到列表" behaviour: an id that already exists is
        replaced by a fresh one, and names always get a numeric suffix, so an
        import can never silently replace a stored preset.
        """
        document = {
            "presets": list(current["presets"]),
            "fragments": list(current["fragments"]),
            "defaults": dict(current["defaults"]),
        }
        known = {entry["id"] for entry in document["presets"] + document["fragments"]}
        remapped = {}
        for kind in ("presets", "fragments"):
            index = name_index(document[kind])
            for entry in incoming[kind]:
                identity = entry["id"]
                if identity in known:
                    identity = uuid.uuid4().hex
                known.add(identity)
                if kind == "presets" and entry.get("id"):
                    remapped[entry["id"]] = identity
                item = {
                    **entry,
                    "id": identity,
                    "name": free_name(index, entry),
                }
                document[kind].append(item)
                add_name(index, item)
        for model in MODELS:
            identity = remapped.get(incoming["defaults"].get(model, ""))
            if not document["defaults"].get(model) and identity and any(
                entry["id"] == identity
                and (entry.get("model") == model or entry.get("shared"))
                for entry in document["presets"]
            ):
                document["defaults"][model] = identity
        return document

    def import_previews(self, folder, document):
        if not folder.is_dir():
            return 0
        copied = 0
        for entry in document["presets"] + document["fragments"]:
            target = self.repo.preview_path(entry["id"])
            for suffix in (".png", ".webp", ".jpg", ".jpeg"):
                source = folder / f"{entry['id']}{suffix}"
                if not source.is_file():
                    continue
                raw = source.read_bytes()
                if target.is_file() and target.read_bytes() == raw:
                    copied += 1
                    break
                try:
                    if raw.startswith(b"\x89PNG\r\n\x1a\n") and len(raw) <= MAX_IMAGE:
                        # A PNG keeps its bytes, but the pixel count is still
                        # checked: a small compressed picture with huge
                        # dimensions would make every thumbnail step allocate.
                        raw = verify_image(raw)
                    else:
                        raw = image_bytes(raw)
                except ValueError as exc:
                    logger.warning("skipped preview %s: %s", source, exc)
                    break
                self.repo.write(target, raw)
                self.repo.thumbnail_path(entry["id"]).unlink(missing_ok=True)
                self.repo.preview_screen_path(entry["id"]).unlink(missing_ok=True)
                copied += 1
                break
        return copied

    @register.api(method="GET", path="/presets/export", auth=True)
    async def api_export_presets(self, ids: str = "", bare: int = 0):
        wanted = {value.strip() for value in ids.split(",") if value.strip()}
        if wanted:
            # A selection export reads only the selected rows.
            presets = await asyncio.to_thread(self.repo.rows_by_ids, "presets", wanted)
            fragments = await asyncio.to_thread(self.repo.rows_by_ids, "fragments", wanted)
            defaults = await asyncio.to_thread(self.repo.defaults)
        else:
            document = await asyncio.to_thread(self.repo.document)
            presets, fragments = document["presets"], document["fragments"]
            defaults = document["defaults"]
        if not presets and not fragments:
            raise HTTPException(404, "没有可导出的预设")
        kept = {item["id"] for item in presets}
        payload = {
            "presets": presets,
            "fragments": fragments,
            "defaults": {
                model: value if value in kept else ""
                for model, value in defaults.items()
            },
        }
        if bare:
            body = await asyncio.to_thread(json.dumps, payload, ensure_ascii=False, indent=2)
            return Response(
                body,
                media_type="application/json",
                headers={"Content-Disposition": 'attachment; filename="presets.json"'},
            )
        files = [
            (f"previews/{item['id']}.png", self.repo.preview_path(item["id"]))
            for item in presets + fragments
            if self.repo.preview_path(item["id"]).is_file()
        ]
        try:
            path, name = await asyncio.to_thread(
                archive.build,
                self.repo.root / "exports",
                "nai-studio-presets",
                "presets.json",
                payload,
                files,
            )
        except OSError as exc:
            raise HTTPException(500, "导出文件写入失败") from exc
        return FileResponse(path, media_type="application/zip", filename=name)

    @register.api(method="GET", path="/gallery/export", auth=True)
    async def api_export_gallery(self, ids: str = ""):
        entries = await asyncio.to_thread(self.repo.gallery_items)
        wanted = {value.strip() for value in ids.split(",") if value.strip()}
        selected = [item for item in entries if not wanted or item["id"] in wanted]
        if not selected:
            raise HTTPException(404, "没有可导出的图片")
        files = []
        for item in selected:
            original = self.repo.image_path(item["id"])
            files.append((f"images/{item['id']}{original.suffix}", original))
        payload = {
            "exported": time.strftime("%Y-%m-%d %H:%M:%S"),
            "items": selected,
        }
        try:
            path, name = await asyncio.to_thread(
                archive.build,
                self.repo.root / "exports",
                "nai-studio-gallery",
                "gallery.json",
                payload,
                files,
            )
        except OSError as exc:
            raise HTTPException(500, "导出文件写入失败") from exc
        return FileResponse(path, media_type="application/zip", filename=name)

    @register.api(method="POST", path="/presets/{identity}/preview", auth=True)
    async def api_upload_preview(self, identity: str, request: Request):
        if not self.has_entry(identity):
            raise HTTPException(404, "预设不存在，请先保存")
        data = bytearray()
        async for chunk in request.stream():
            data.extend(chunk)
            if len(data) > MAX_IMAGE:
                raise HTTPException(413, "图片超过 24 MB")
        try:
            image = await asyncio.to_thread(image_bytes, bytes(data))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        async with self.presets_lock:
            if not self.has_entry(identity):
                raise HTTPException(404, "预设已被删除")
            await self.save_preview(identity, image)
        return {"ok": True}

    async def save_preview(self, identity, data):
        thumbnail = await asyncio.to_thread(thumbnail_bytes, data)
        await asyncio.to_thread(self.repo.write, self.repo.preview_path(identity), data)
        await asyncio.to_thread(self.repo.write, self.repo.thumbnail_path(identity), thumbnail)
        self.repo.preview_screen_path(identity).unlink(missing_ok=True)
        self._preview_version += 1

    def has_entry(self, identity):
        return self.repo.has_entry(identity)

    @register.api(method="GET", path="/presets/{identity}/thumbnail", auth=True)
    async def api_thumbnail(self, identity: str):
        async with self.presets_lock:
            if not self.has_entry(identity) or not self.repo.preview_path(identity).is_file():
                raise HTTPException(404, "没有展示图")
            if not self.repo.thumbnail_path(identity).is_file():
                data = await asyncio.to_thread(self.repo.preview_path(identity).read_bytes)
                thumbnail = await asyncio.to_thread(thumbnail_bytes, data)
                await asyncio.to_thread(
                    self.repo.write, self.repo.thumbnail_path(identity), thumbnail
                )
        return FileResponse(
            self.repo.thumbnail_path(identity),
            media_type="image/webp",
            headers={"Cache-Control": "public, max-age=31536000, immutable"},
        )

    @register.api(method="GET", path="/presets/{identity}", auth=True)
    async def api_preset_item(self, identity: str):
        entry = await asyncio.to_thread(self.repo.entry, identity)
        if entry is None:
            raise HTTPException(404, "预设不存在")
        return entry

    @register.api(method="GET", path="/presets/{identity}/copy-draft", auth=True)
    async def api_preset_copy_draft(self, identity: str, model: str = ""):
        try:
            entry = await asyncio.to_thread(self.repo.copy_preset_draft, identity, model)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if entry is None:
            raise HTTPException(404, "预设不存在")
        return entry

    @register.api(method="GET", path="/presets/{identity}/preview", auth=True)
    async def api_preview(self, identity: str):
        if not self.has_entry(identity) or not self.repo.preview_path(identity).is_file():
            raise HTTPException(404, "没有展示图")
        return FileResponse(
            self.repo.preview_path(identity),
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=31536000, immutable"},
        )


