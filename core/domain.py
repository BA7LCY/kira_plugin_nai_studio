"""Independent domain validation for presets and image requests."""

from __future__ import annotations

import json
import math
import re
import uuid
from dataclasses import asdict, dataclass

from . import metadata
from .fragment_selection import FragmentRule

# 短名对应实际型号：nai4 固定表示 4.5、nai5 表示 5，也是两份设置的独立族键。
# 精选版和 Medium 只选择同族型号，不新增模型族；旧 V4/V3 不再接受。
MODEL_IDS = {
    "nai4": "nai-diffusion-4-5-full",
    "nai4c": "nai-diffusion-4-5-curated",
    "nai5": "nai-diffusion-5-full",
    "nai5c": "nai-diffusion-5-curated",
    # V5 的 Medium（启动器里叫 Turbo）是同一族的快速档：同一个模型族、不同的
    # wire id，步数与采样方式由服务端固定，见下面的 MEDIUM_* 常量。
    "nai5m": "nai-diffusion-5-full-medium",
}
MODELS = {"nai4": MODEL_IDS["nai4"], "nai5": MODEL_IDS["nai5"]}
# Official positive quality words per family. V5 dropped "best quality" and
# "absurdres" in favour of its own "no text" wording, so a preset written for
# one family must not be reused for the other.
QUALITY_TAGS_BY_MODEL = {
    "nai4": "location, very aesthetic, masterpiece, no text",
    "nai4c": "location, masterpiece, no text, -0.8::feet::, rating:general",
    "nai5": "very aesthetic, masterpiece, no text",
    "nai5c": "very aesthetic, masterpiece, no text",
}
# V5 has a second, cheaper-sounding tier whose words differ on purpose: the
# server keeps "amazing quality" there instead of "masterpiece".
QUALITY_TAGS_BY_TIER = {
    "nai4": {"none": "", "standard": QUALITY_TAGS_BY_MODEL["nai4"]},
    "nai4c": {"none": "", "standard": QUALITY_TAGS_BY_MODEL["nai4c"]},
    "nai5": {
        "none": "",
        "standard": QUALITY_TAGS_BY_MODEL["nai5"],
        "light": "very aesthetic, amazing quality, no text",
    },
    "nai5c": {
        "none": "",
        "standard": QUALITY_TAGS_BY_MODEL["nai5c"],
        "light": "very aesthetic, amazing quality, no text",
    },
}
# What the built-in "默认画质" preset appends today; it predates the split and
# is still the single string main.py builds one preset per family from.
QUALITY_TAGS = QUALITY_TAGS_BY_MODEL["nai4"]
# Values the API accepts for qualityPresetId. The tags above are appended to
# the prompt here, so the wire value stays "none"; asking the server to append
# its own set as well would duplicate them.
QUALITY_PRESETS = ("none", "standard", "light")
QUALITY_PRESET_TIERS = {"nai4": ("none", "standard"), "nai5": ("none", "standard", "light")}
BUILTIN_PRESET = "默认画质"
MAX_DOCUMENT_BYTES = 32 * 1024 * 1024
# NovelAI's Undesired Content presets. The official API takes an index on V4 and
# a string id on V5; "none" means the free-text field is used on its own.
UC_PRESETS = ("heavy", "light", "humanFocus", "furryFocus", "none")
CATEGORIES = ("character", "clothing", "scene", "action", "item", "unclassified")
LABELS = {
    "queued": "排队中",
    "preparing": "准备中",
    "requesting": "生成中",
    "ready": "待发送",
    "sending": "发送中",
    "done": "已发送",
    "failed": "失败",
    "uncertain": "生成结果未确认",
    "send_uncertain": "发送结果未确认",
    "cancelled": "已取消",
}
ACTIVE = {"queued", "preparing", "requesting", "ready", "sending"}
# Facts handed to the model are phrased the way a person would say them; the
# model paraphrases, so nothing here should read like a status code.
ERROR_LABELS = {
    "provider_error": "接口出错",
    "timeout": "等太久了",
    "no_connection": "还没有可用的图片接口",
    "no_image": "没拿到图",
    "internal_error": "插件内部出错",
}


def dimensions(value: str, *, area_limit: int = 2097152) -> tuple[int, int]:
    aliases = {
        "竖图": "832x1216",
        "横图": "1216x832",
        "方图": "1024x1024",
        "长图": "768x1536",
        "宽图": "1536x768",
        "小方图": "640x640",
        "小竖图": "512x768",
    }
    match = re.fullmatch(r"(\d+)[xX×](\d+)", aliases.get(value, str(value)).strip())
    if match is None:
        raise ValueError("尺寸格式应为 832x1216")
    width, height = map(int, match.groups())
    if any(n < 64 or n > 2048 or n % 64 for n in (width, height)) or width * height > area_limit:
        raise ValueError(f"宽高需为 64-2048 的 64 倍数，面积不超过 {area_limit}")
    return width, height


def bounded(value, name: str, minimum: float, maximum: float, *, integer=False):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"{name} 必须是数值")
    if integer and type(value) is not int:
        raise ValueError(f"{name} 必须是整数")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} 必须在 {minimum:g}-{maximum:g} 之间")
    return value


def family(value: str) -> str:
    """Family of a short key or a model id: "nai4c" -> "nai4".

    Every per-family table (quality tags, character caps, Anlas price) is keyed
    by the family, so the curated ids collapse onto it here; ``model_id`` is the
    call that keeps the exact id.
    """
    if value in MODEL_IDS:
        return "nai4" if value in ("nai4", "nai4c") else "nai5"
    # nai4 是 4.5；旧 V4 完整型号不能借用相同前缀混入。
    for name, prefix in (("nai4", "nai-diffusion-4-5-"), ("nai5", "nai-diffusion-5-")):
        if str(value).startswith(prefix):
            return name
    raise ValueError("模型必须为 nai4、nai4c、nai5、nai5c、nai5m 或对应完整模型名")


def model_id(value: str) -> str:
    """Exact wire id for a short key, leaving a full id untouched."""
    if value in MODEL_IDS:
        return MODEL_IDS[value]
    family(value)  # raises for anything that is not a supported model name
    return str(value)


# V5 Medium（官方启动器里显示为 Turbo）：同一族的快速档，服务端固定 14 步、
# Euler Ancestral、Heavy 排除预设，并且不收负面词、细节生成方式或 CFG 修正。
# 计费时步数按 14 步算，并乘官方的 stepCostFactor。
MEDIUM_ID = MODEL_IDS["nai5m"]
MEDIUM_STEPS = 14
MEDIUM_SAMPLER = "k_euler_ancestral"
MEDIUM_UC_PRESET = "heavy"
MEDIUM_STEP_FACTOR = 1 / 1.06521739


def is_medium(value: str) -> bool:
    """Whether a model id or short key is the V5 Medium (Turbo) tier."""
    try:
        text = model_id(value)
    except (TypeError, ValueError):
        return False
    return text == MEDIUM_ID or text == f"{MEDIUM_ID}-inpainting"


# Wire features per family. The client consults ``supports`` instead of
# matching model-name prefixes: "sm" belongs to older samplers that no current
# family sends, "vibe_encoding" marks the family whose pictures are encoded
# server-side, director references work on both families (V5 with different
# fields), and V5 dropped Vibe Transfer and Variety+.
CAPABILITIES = {
    "nai4": frozenset({"vibe", "vibe_encoding", "director", "variety_plus"}),
    "nai5": frozenset({"director"}),
}


def supports(model: str, feature: str) -> bool:
    """Whether a family understands one wire feature; unknown means no.

    An unrecognised model or feature is ``False`` rather than an error so a
    caller can ask once and fall back, and so a model id older than the matrix
    simply gets the conservative answer.
    """
    try:
        return feature in CAPABILITIES[family(model)]
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class PreciseCapabilities:
    """What one model accepts for precise ("director") references.

    ``fidelity`` marks the family that still honours the fidelity slider
    (V4.5), ``outfit`` the family that understands the costume types and the
    "same outfit" flag (V5), ``buckets`` the family that wants every reference
    pre-cropped to one of the official aspect-ratio buckets, and ``infill`
    whether the exact model can carry references while repainting.
    """

    supported: bool = False
    fidelity: bool = False
    outfit: bool = False
    buckets: bool = False
    infill: bool = False
    strength_max: float = 1.0


def precise_capabilities(model: str) -> PreciseCapabilities:
    """Precise-reference support of one model id or short key."""
    try:
        name = family(model)
    except (TypeError, ValueError):
        return PreciseCapabilities()
    if name == "nai4":
        return PreciseCapabilities(True, fidelity=True, infill=True, strength_max=1.0)
    # V5 支持精准参考，但没有保真度滑条；官方重绘不再保留精准参考，按保守口径关掉。
    return PreciseCapabilities(True, outfit=True, buckets=True, strength_max=5.0)


def quality_key(model: str) -> str:
    """Short key used by the quality tables: curated ids keep their own words."""
    text = str(model or "")
    if text in QUALITY_TAGS_BY_TIER:
        return text
    for key, wire in MODEL_IDS.items():
        # Medium 没有自己的画质词表，落到族的默认词上，别返回一个查不到的键。
        if text == wire and key in QUALITY_TAGS_BY_TIER:
            return key
    name = family(model)
    if name == "nai4" and "curated" in text:
        return "nai4c"
    if name == "nai5" and "curated" in text:
        return "nai5c"
    return name


def quality_tags(model: str, tier: str = "standard") -> str:
    """Positive quality words of one tier; curated models get their own set."""
    name = family(model)
    if tier not in QUALITY_PRESETS:
        raise ValueError("画质预设需为 none、standard 或 light")
    if tier not in QUALITY_PRESET_TIERS[name]:
        raise ValueError(f"{name} 没有 {tier} 这一档，只能选 " + "、".join(QUALITY_PRESET_TIERS[name]))
    return QUALITY_TAGS_BY_TIER[quality_key(model)][tier]


def quality_preset(model: str, preset: str) -> str:
    """Wire value for qualityPresetId, clamped to the nearest supported tier.

    Only V5 has the "light" tier, so a "light" request on V4.5 is sent as
    "standard" instead of a value that family never had; every other value is
    rejected rather than silently replaced.
    """
    if preset not in QUALITY_PRESETS:
        raise ValueError("画质预设需为 none、standard 或 light")
    tiers = QUALITY_PRESET_TIERS[family(model)]
    return preset if preset in tiers else "standard"


# 各模型族真正能用的采样算法：官方对 V4+ 的 DDIM 会静默回退，V5 去掉了
# DPM++ SDE，所以候选列表按族收窄，避免「填了却悄悄不生效」。
SAMPLERS_BY_MODEL = {
    "nai4": (
        "k_euler",
        "k_euler_ancestral",
        "k_dpmpp_2m",
        "k_dpmpp_2m_sde",
        "k_dpmpp_2s_ancestral",
        "k_dpmpp_sde",
    ),
    "nai5": (
        "k_euler_ancestral",
        "k_euler",
        "k_dpmpp_2s_ancestral",
        "k_dpmpp_2m_sde",
        "k_dpmpp_2m",
    ),
}
SAMPLERS_BY_MODEL["nai4c"] = SAMPLERS_BY_MODEL["nai4"]
SAMPLERS_BY_MODEL["nai5c"] = SAMPLERS_BY_MODEL["nai5"]
# 噪声调度：native 只对更老的接口结构开放，NAI 4.5 与 5 一律不发。
NOISE_SCHEDULES = ("karras", "exponential", "polyexponential")


def samplers_for(model: str) -> tuple[str, ...]:
    """Sampling algorithms this model family accepts, in suggestion order."""
    return SAMPLERS_BY_MODEL[quality_key(model)]


def unique_names(entries) -> bool:
    """A name may only appear once inside each model's visible set."""
    for model in MODELS:
        names = [
            entry.name.casefold() for entry in entries if entry.model == model or entry.shared
        ]
        if len(names) != len(set(names)):
            return False
    return True


@dataclass(frozen=True)
class Preset:
    id: str
    name: str
    model: str
    artist_prompt: str = ""
    negative_prompt: str | None = None
    preview_prompt: str = "a tree by the river, illustration"
    preview_size: str = "832x1216"
    description: str = ""
    favorite: bool = False
    shared: bool = False
    default_only: bool = False
    append_quality: bool = False

    @classmethod
    def parse(cls, value: dict):
        if not isinstance(value, dict):
            raise ValueError("每项预设必须是对象")
        name = str(value.get("name", "")).strip()
        if not name or len(name) > 120:
            raise ValueError("预设名称应为 1-120 字符")
        identity = str(value.get("id") or uuid.uuid4().hex)
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", identity):
            raise ValueError("预设 ID 仅允许字母、数字、下划线和连字符")
        fields = {
            key: str(value.get(key, default))
            for key, default in (
                ("artist_prompt", ""),
                ("preview_prompt", "a tree by the river, illustration"),
                ("preview_size", "832x1216"),
                ("description", ""),
            )
        }
        if any(len(text) > 16000 for text in fields.values()):
            raise ValueError("预设字段超过 16000 字符")
        negative = value.get("negative_prompt")
        favorite = value.get("favorite", False)
        shared = value.get("shared", False)
        default_only = value.get("default_only", False)
        append_quality = value.get("append_quality", False)
        if type(favorite) is not bool:
            raise ValueError("收藏标记需为布尔值")
        if type(shared) is not bool:
            raise ValueError("通用标记需为布尔值")
        if type(default_only) is not bool:
            raise ValueError("默认预设标记需为布尔值")
        if type(append_quality) is not bool:
            raise ValueError("自动追加标记需为布尔值")
        if negative is not None and (not isinstance(negative, str) or len(negative) > 16000):
            raise ValueError("负面词应为字符串，或 null 以继承模型默认值")
        dimensions(fields["preview_size"])
        return cls(
            identity,
            name,
            family(str(value.get("model", "nai4"))),
            negative_prompt=negative,
            favorite=favorite,
            shared=shared,
            default_only=default_only,
            append_quality=append_quality,
            **fields,
        )


@dataclass(frozen=True)
class Fragment:
    id: str
    name: str
    category: str
    prompt: str
    description: str = ""
    model: str = "nai4"
    favorite: bool = False
    shared: bool = False
    selection_mode: str = "fixed"
    choices: tuple[str, ...] = ()
    locked_index: int | None = None

    def selection_rule(self) -> FragmentRule:
        return FragmentRule(self.id, self.prompt, self.selection_mode, self.choices, self.locked_index)

    @classmethod
    def parse(cls, value: dict):
        if not isinstance(value, dict):
            raise ValueError("分类预设必须是对象")
        identity = value.get("id") or uuid.uuid4().hex
        name, prompt = value.get("name"), value.get("prompt")
        category = value.get("category", "unclassified")
        description = value.get("description", "")
        model = family(str(value.get("model", "nai4")))
        favorite = value.get("favorite", False)
        shared = value.get("shared", False)
        if type(favorite) is not bool:
            raise ValueError("收藏标记需为布尔值")
        if type(shared) is not bool:
            raise ValueError("通用标记需为布尔值")
        if not isinstance(identity, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", identity):
            raise ValueError("分类预设 ID 无效")
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 120:
            raise ValueError("分类预设名称应为 1-120 字符")
        if category not in CATEGORIES:
            raise ValueError("分类需为角色、衣服、场景、动作、物品或待分类")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 16000:
            raise ValueError("分类提示词应为 1-16000 字符")
        if not isinstance(description, str) or len(description) > 16000:
            raise ValueError("分类预设说明无效")
        rule = FragmentRule.parse(identity, prompt, {
            "mode": value.get("selection_mode", "fixed"), "choices": value.get("choices", ()),
            "locked_index": value.get("locked_index"),
        })
        return cls(identity, name.strip(), category, prompt, description, model, favorite, shared,
                   rule.mode, rule.choices, rule.locked_index)


def fragment_record(fragment: Fragment) -> dict:
    result = asdict(fragment)
    if fragment.selection_mode == "fixed" and not fragment.choices and fragment.locked_index is None:
        for field in ("selection_mode", "choices", "locked_index"):
            result.pop(field)
    return result


def resolve_fragments(document, references, model):
    model = family(model)
    if references is None:
        return []
    if (
        not isinstance(references, list)
        or len(references) > 16
        or any(not isinstance(value, str) for value in references)
    ):
        raise ValueError("分类预设需为最多 16 项的名称或 ID 列表")
    # Match on the raw rows and parse only the chosen ones: with thousands of
    # fragments, parsing the whole library on every tool call is the dominant
    # cost of composing a prompt.
    available = [
        value
        for value in document.get("fragments", [])
        if value.get("model", "nai4") == model or value.get("shared")
    ]
    by_id = {value.get("id"): value for value in available}
    by_name = {}
    for value in available:
        by_name.setdefault(str(value.get("name", "")).casefold(), value)
    chosen = {}
    for identity in references:
        value = by_id.get(identity) or by_name.get(identity.casefold())
        if value is None:
            raise ValueError(f"{model} 分类预设不存在或属于其他模型：{identity[:120]}")
        chosen[value["id"]] = Fragment.parse(value)
    return sorted(chosen.values(), key=lambda item: CATEGORIES.index(item.category))


# Character cap per model family: V5 supports up to 32 named characters,
# V4/V4.5 up to 6.
MAX_CHARACTERS = {"nai5": 32, "nai4": 6}


def split_characters(prompt: str, model: str):
    """Split "base | A | B" into (base, [A, B]) protecting ||randomizer||.

    Returns (base, characters). The whole prompt becomes a single base segment
    when there is no standalone "|" separator, when the family is not known,
    or when the split would exceed the family cap.
    """
    if not isinstance(prompt, str) or "|" not in prompt:
        return prompt or "", []
    family_name = family(model) if model else ""
    cap = MAX_CHARACTERS.get(family_name, 0)
    # Split on single pipes only: a "||" pair is a randomizer block and must
    # survive intact even when it sits next to a real separator.
    tokens = re.split(r"(?<!\|)\|(?!\|)", prompt)
    if len(tokens) == 1:
        return prompt or "", []
    base, *characters = [token.strip() for token in tokens]
    if cap and len(characters) > cap:
        characters = characters[:cap]
    characters = [item for item in characters if item]
    if not characters:
        return prompt or "", []
    return base, characters


def rebuild_count_tag(base: str, characters) -> str:
    """Rewrite the leading count tag so it matches the character list.

    Danbooru spells the tag without a space ("2girls") and collapses six or
    more into "6+girls". A lone "solo" already means one girl, so it stays.
    """
    if not characters:
        return base
    total = len(characters)
    if total == 1 and re.match(r"^\s*solo\b", base, re.IGNORECASE):
        return base
    tag = "1girl" if total == 1 else ("6+girls" if total >= 6 else f"{total}girls")
    match = re.match(
        r"^\s*(?:solo|[1-9]\d*\+?\s*girls?|no humans)\b", base, re.IGNORECASE
    )
    if match:
        return (base[: match.start()] + tag + base[match.end() :]).strip()
    # Without a count tag the model has no reason to draw several people.
    return f"{tag}, {base}" if base.strip() else tag


# Fixed character-position table. Positions are fractions of the canvas, one
# stable layout per supported count.
CHARACTER_POSITIONS = {
    1: [(0.5, 0.5)],
    2: [(0.5, 0.25), (0.5, 0.75)],
    3: [(0.5, 0.2), (0.5, 0.5), (0.5, 0.8)],
    4: [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)],
    5: [(0.25, 0.25), (0.75, 0.25), (0.5, 0.5), (0.25, 0.75), (0.75, 0.75)],
    6: [(0.2, 0.25), (0.5, 0.25), (0.8, 0.25), (0.2, 0.75), (0.5, 0.75), (0.8, 0.75)],
}

# 5x5 placement grid for callers that would rather name a cell than compute
# fractions: the letter picks the column (A left, E right) and the digit the
# row (1 top, 5 bottom), and the value is that cell's center as an (x, y) pair
# in 0..1. C3 is the middle of the canvas. V4/V4.5 use this grid; V5 accepts
# the same points and also free coordinates when they come from a saved image.
GRID_POSITIONS = {
    f"{column}{row}": ((index + 0.5) / 5, (line + 0.5) / 5)
    for line, row in enumerate("12345")
    for index, column in enumerate("ABCDE")
}


def position_value(raw) -> str | None:
    """Map a spoken position or grid label to an A1..E5 label."""
    if isinstance(raw, int) and not isinstance(raw, bool):
        raw = str(raw)
    if not isinstance(raw, str):
        return None
    text = raw.strip().removeprefix("第").strip()
    for suffix in ("个", "位"):
        text = text.removesuffix(suffix).strip()
    if not text:
        return None
    if re.fullmatch(r"[A-Ea-e][1-5]", text):
        return text.upper()
    if len(text) == 1 and text in "123456789":
        # The 1-9 shorthand numbers the cells row by row, like a keypad.
        row, column = divmod(int(text) - 1, 3)
        return f"{'ABC'[column]}{row + 1}"
    # A side word is that side's middle cell and a diagonal is a corner; the
    # English keys are written without separators.
    words = {
        "左": "A2", "左边": "A2", "左侧": "A2",
        "右": "C2", "右边": "C2", "右侧": "C2",
        "中": "B2", "中间": "B2", "中央": "B2",
        "上": "B1", "上面": "B1", "上方": "B1",
        "下": "B3", "下面": "B3", "下方": "B3",
        "左上": "A1", "左上方": "A1", "右上": "C1", "右上方": "C1",
        "左下": "A3", "左下方": "A3", "右下": "C3", "右下方": "C3",
        "left": "A2", "right": "C2", "center": "B2",
        "top": "B1", "bottom": "B3",
        "topleft": "A1", "topright": "C1",
        "bottomleft": "A3", "bottomright": "C3",
    }
    found = words.get(re.sub(r"[\s_-]+", "", text).casefold())
    if found:
        return found
    # "上排左" spells its row first: 上/中/下, then 左/中/右.
    rows, columns = {"上": "1", "中": "2", "下": "3"}, {"左": "A", "中": "B", "右": "C"}
    grid = re.fullmatch(r"(上|中|下)排(左|中|右)", text)
    return f"{columns[grid.group(2)]}{rows[grid.group(1)]}" if grid else None


def character_centers(count: int):
    """Return count positions, using the table or a 3-column grid for 7+."""
    if count == 0:
        return []
    if count <= 6:
        return CHARACTER_POSITIONS[count][:count]
    rows = (count + 2) // 3
    return [
        ((index % 3 + 1) / 4, (index // 3 + 1) / (rows + 1))
        for index in range(count)
    ]


def split_character_negative(segment: str):
    """Pull an optional ``negative(...)`` block out of a character segment.

    Per-character Undesired Content travels inside the segment, so a line like
    "red hair, negative(hat, glasses)" keeps "red hair" as the caption and
    returns "hat, glasses" as that character's own negative.
    """
    match = re.search(r"negative\(([^()]*)\)", segment, re.IGNORECASE)
    if match is None:
        return segment.strip(), ""
    caption = (segment[: match.start()] + segment[match.end() :]).strip()
    return caption.strip().strip(","), match.group(1).strip()


def character_prompt(model: str, prompt: str, negative: str):
    """Build the three official multi-character structures.

    Returns a dict with the base caption, per-character captions and centers,
    per-character negative captions, and the standalone characterPrompts list.
    """
    base, characters = split_characters(prompt, model)
    if not characters:
        return {
            "base_caption": base,
            "char_captions": [],
            "char_negative_captions": [],
            "characterPrompts": [],
        }
    parsed = [split_character_negative(item) for item in characters]
    captions = [
        {"centers": [{"x": x, "y": y}], "char_caption": caption}
        for (caption, _), (x, y) in zip(parsed, character_centers(len(parsed)))
    ]
    char_negative = [
        {"centers": [{"x": x, "y": y}], "char_caption": uc}
        for (_, uc), (x, y) in zip(parsed, character_centers(len(parsed)))
    ]
    return {
        "base_caption": rebuild_count_tag(base, parsed),
        "char_captions": captions,
        "char_negative_captions": char_negative,
        "characterPrompts": [
            {
                "center": {"x": x, "y": y},
                "prompt": caption,
                "uc": uc,
                "enabled": True,
            }
            for (caption, uc), (x, y) in zip(parsed, character_centers(len(parsed)))
        ],
    }


def join_prompts(*parts):
    """Join prompt fragments, dropping stray commas they leave at either end."""
    pieces = [part.strip().rstrip(",").strip() for part in parts if part and part.strip()]
    return ", ".join(pieces)


def split_terms(text):
    """Split on commas without breaking ::weight:: blocks.

    A comma inside "1.5::blurry, bad::" stays with its tag. An unbalanced
    "::" pair falls back to a plain comma split so nothing is lost.
    """
    if not isinstance(text, str) or not text:
        return []
    if text.count("::") % 2:
        return [piece.strip() for piece in text.split(",") if piece.strip()]
    pieces, buffer, marks = [], [], 0
    for token in text.split(","):
        buffer.append(token.strip())
        marks += token.count("::")
        if marks % 2 == 0:
            pieces.append(", ".join(buffer))
            buffer = []
    if buffer:
        pieces.append(", ".join(buffer))
    return [piece for piece in (p.strip() for p in pieces) if piece]


def deduplicate_negative(negative: str, positive: str) -> str:
    """Remove negative tags that already appear in the positive prompt.

    Comparison is on the whole term, so a weighted form such as
    ``0.5::blurry::`` stays distinct from a plain ``blurry`` and from the same
    tag at another weight; only an exact repeat is dropped.
    """
    if not negative or not positive:
        return negative
    positive_terms = set(split_terms(positive))
    kept = [term for term in split_terms(negative) if term not in positive_terms]
    return ", ".join(kept)


GROUP_UC_TAGS = ("little dolls", "extra characters")
_WEIGHTED_TERM = re.compile(r"^\s*([-+]?\d*\.?\d+)::(.*)::\s*$", re.DOTALL)


def strip_multi_character_uc(negative: str, count: int, *, from_preset: bool = False) -> str:
    """Drop the pseudo-character tags that fight a multi-character prompt.

    The official "Heavy" UC set carries "little dolls" and "extra characters"
    to keep a solo picture from spawning background people. With two or more
    characters they work against both the count tag and the per-character
    captions, so they are removed from preset text -- including weighted forms
    such as ``1.2::extra characters::`` and weight groups that mix them with
    other tags, which keep the rest of their contents. A negative prompt the
    user typed themselves (``from_preset`` False) is never rewritten: dropping
    words they chose, invisibly to the settings screen, would be surprising.
    """
    if count < 2 or not from_preset or not negative:
        return negative
    kept = []
    for term in split_terms(negative):
        match = _WEIGHTED_TERM.match(term)
        if match is None:
            if term.strip().casefold() not in GROUP_UC_TAGS:
                kept.append(term)
            continue
        inner = [piece.strip() for piece in match.group(2).split(",") if piece.strip()]
        inner = [piece for piece in inner if piece.casefold() not in GROUP_UC_TAGS]
        if inner:
            kept.append(f"{match.group(1)}::{', '.join(inner)}::")
    return ", ".join(kept)


def extract_resolution(text: str, fallback="832x1216"):
    """Pull a resolution word (竖图/横图/方图/长图/宽图/小方图/小竖图) out of the
    prompt and return (cleaned_text, width, height).

    The first recognized word wins; the rest of the prompt is untouched.
    """
    if not isinstance(text, str) or not text.strip():
        return text or "", *dimensions(fallback)
    match = re.search(
        r"(小方图|小竖图|竖图|横图|方图|长图|宽图|\d+[xX×]\d+)", text
    )
    if match is None:
        return text, *dimensions(fallback)
    token = match.group(1)
    cleaned = (text[: match.start()] + " " + text[match.end() :]).strip()
    cleaned = re.sub(r"^[,，\s]+|[,，\s]+$", "", cleaned).strip()
    return cleaned, *dimensions(token)


def rename_duplicates(entries: list) -> list:
    """Append a numeric suffix to names repeated within the same model."""
    taken: dict[str, set[str]] = {model: set() for model in MODELS}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        model = str(entry.get("model", "nai4"))
        shared = bool(entry.get("shared"))
        name = str(entry.get("name", "")).strip()
        used = set()
        for scope in MODELS:
            if shared or scope == model:
                used |= taken[scope]
        candidate, index = name, 2
        while candidate.casefold() in used:
            candidate = f"{name} ({index})"
            index += 1
        entry["name"] = candidate
        for scope in MODELS:
            if shared or scope == model:
                taken[scope].add(candidate.casefold())
    return entries


def preset_document(data: dict):
    if not isinstance(data, dict) or not isinstance(data.get("presets"), list):
        raise ValueError("预设列表格式无效")
    presets = [Preset.parse(item) for item in data["presets"]]
    if len({p.id for p in presets}) != len(presets):
        raise ValueError("预设 ID 重复")
    if not unique_names(presets):
        raise ValueError("同模型内的预设名称不能重复")
    entries = data.get("fragments", [])
    if not isinstance(entries, list):
        raise ValueError("分类预设需为列表")
    fragments = [Fragment.parse(item) for item in entries]
    if len({p.id for p in fragments}) != len(fragments):
        raise ValueError("分类预设 ID 重复")
    if not unique_names(fragments):
        raise ValueError("同模型内的分类预设名称不能重复")
    if {p.id for p in presets} & {p.id for p in fragments}:
        raise ValueError("画风和分类预设 ID 不能重复")
    defaults = data.get("defaults", {})
    if not isinstance(defaults, dict):
        raise ValueError("默认预设格式无效")
    selected = {}
    for model in MODELS:
        identity = str(defaults.get(model, ""))
        builtin = f"builtin-quality-{model}"
        if identity and identity != builtin and not any(
            p.id == identity and (p.model == model or p.shared) for p in presets
        ):
            raise ValueError(f"{model} 默认预设不存在或属于其他模型")
        selected[model] = identity
    document = {
        "presets": [asdict(p) for p in presets],
        "fragments": [fragment_record(p) for p in fragments],
        "defaults": selected,
    }
    if len(json.dumps(document, ensure_ascii=False).encode()) > MAX_DOCUMENT_BYTES:
        raise ValueError(f"预设数据超过 {MAX_DOCUMENT_BYTES // 1024 // 1024}MB，请分批保存")
    return document


# Defaults for a Vibe Transfer reference; the tool layer imports these so its
# own argument defaults cannot drift from the wire defaults.
VIBE_STRENGTH = 0.6
VIBE_INFO = 0.7
# 官方客户端一次最多送 16 张精准参考；这是可发送张数的上限，不是本地可保存的数量。
MAX_DIRECTOR_REFERENCES = 16
# 精准参考的类型，与官方客户端的 base_caption 取值对应。
PRECISE_TYPES = ("character", "style", "character&style", "costume")
# 图片工具默认开放三项：改表情、上色、去背景。线稿化、草图、清理杂物也走
# 官方接口，但会多花 Anlas，所以放在设置开关后面，默认关。
AUGMENT_BASE_ACTIONS = ("emotion", "colorize", "bg-removal")
AUGMENT_EXTRA_ACTIONS = ("lineart", "sketch", "declutter")
# 像素对齐在本地算，不调接口也不花 Anlas；只有像素画才有意义。
AUGMENT_LOCAL_ACTION = "pixel-snap"
# 接口认的全部图片工具（不含本地处理的像素对齐）。
AUGMENT_ACTIONS = AUGMENT_BASE_ACTIONS + AUGMENT_EXTRA_ACTIONS
# 聊天里怎么说这些工具，顺序与上面一致。
AUGMENT_TITLES = {
    "emotion": "改表情",
    "colorize": "上色",
    "bg-removal": "去背景",
    "lineart": "线稿化",
    "sketch": "草图",
    "declutter": "清理杂物",
    "pixel-snap": "像素对齐",
}
# 只有这两项认提示词和 defry，其余工具的参数照官方发空。
AUGMENT_PROMPT_ACTIONS = ("emotion", "colorize")
# 表情工具可选的 24 种情绪，顺序与官网下拉一致；值本身就是接口认的关键词。
AUGMENT_EMOTIONS = (
    "neutral", "happy", "sad", "angry", "scared", "surprised", "tired", "excited",
    "nervous", "thinking", "confused", "shy", "disgusted", "smug", "bored",
    "laughing", "irritated", "aroused", "embarrassed", "worried", "love",
    "determined", "hurt", "playful",
)
# 去背景固定回三张图，归档顺序就是这三个用途：透明图、生成背景、混合图。
AUGMENT_VARIANTS = {"bg-removal": ("masked", "generated", "blend")}
# 这三张在聊天和页面上的叫法，顺序与 AUGMENT_VARIANTS 一致。
AUGMENT_VARIANT_TITLES = {
    "masked": "抠好的图",
    "generated": "生成的背景",
    "blend": "合成图",
}


# 增强（Enhance）档位：官方客户端的 strength/noise 搭配，档位 1-5，默认 3。
ENHANCE_LEVELS = ((0.2, 0.0), (0.4, 0.0), (0.5, 0.0), (0.6, 0.0), (0.7, 0.1))
ENHANCE_DEFAULT_LEVEL = 3
ENHANCE_MAX_LEVEL = 5
# 非 Max 档注入的负权重词，和官网一致，首尾都带逗号。
ENHANCE_PROMPT_ADDITION = ", -2::upscaled, blurry::,"
# 提示词里已经有这个词就不再插一遍。
ENHANCE_MARKER = "upscaled, blurry"
# 增强后允许的请求面积上限（3MP）与 Max 档的源图面积门槛（0.8×3MP）。
ENHANCE_AREA_LIMIT = 3 * 1024 * 1024
ENHANCE_MAX_AREA = ENHANCE_AREA_LIMIT * 0.8
ENHANCE_SCALES = (2.0, 1.5, 1.0)
ENHANCE_MAX_SIDE = 2048

_ENHANCE_TEXT_BLOCK = re.compile(r"(?:^|\s|[,.:\[\]{}、。])text:(?!:)", re.IGNORECASE)


def enhance_level(value) -> int:
    """Validate the enhance level: 0 turns it off, 1-5 pick a strength/noise pair."""
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= ENHANCE_MAX_LEVEL:
        raise ValueError("增强档位需为 0-5 的整数，0 是关")
    return value


def _round_to_grid(value: float) -> int:
    snapped = ((int(value) + 32) // 64) * 64
    return max(64, min(ENHANCE_MAX_SIDE, snapped))


def _floor_to_grid(value: float) -> int:
    snapped = (int(value) // 64) * 64
    return max(64, min(ENHANCE_MAX_SIDE, snapped))


def _fit_area(width: int, height: int) -> tuple[int, int]:
    """Shrink a 64-grid size until it fits the enhance area limit."""
    if width * height <= ENHANCE_AREA_LIMIT:
        return width, height
    ratio = math.sqrt(ENHANCE_AREA_LIMIT / (width * height))
    width, height = _floor_to_grid(width * ratio), _floor_to_grid(height * ratio)
    while width * height > ENHANCE_AREA_LIMIT:
        if width >= height:
            width = _floor_to_grid(width - 64)
        else:
            height = _floor_to_grid(height - 64)
    return width, height


@dataclass(frozen=True)
class EnhancePlan:
    """How one enhance request is wired: target size, level feel and Max flag."""

    width: int
    height: int
    level: int
    strength: float
    noise: float
    factor: float = 1.0
    max_scale: bool = False


def enhance_plan(model: str, width: int, height: int, level: int) -> EnhancePlan:
    """Target size and sampling feel for an enhance of a base picture.

    V5 的 5 档在源图不超过 0.8×3MP 时走服务端 Max：宽高留在源图的 64 网格上，
    由服务端自己放大；其余档位在本地按 2/1.5/1 倍选一个不超过 3MP 的目标，
    采样强度与噪声取档位表，用户显式给的值由调用方覆盖。
    """
    level = enhance_level(level)
    if level == 0:
        raise ValueError("增强档位需为 1-5")
    strength, noise = ENHANCE_LEVELS[level - 1]
    area = width * height
    if family(model) == "nai5" and level == ENHANCE_MAX_LEVEL and 0 < area < ENHANCE_MAX_AREA:
        target_width, target_height = _round_to_grid(width), _round_to_grid(height)
        return EnhancePlan(target_width, target_height, level, strength, noise, max_scale=True)
    factor = next(
        (scale for scale in ENHANCE_SCALES if width * height * scale * scale <= ENHANCE_AREA_LIMIT),
        ENHANCE_SCALES[-1],
    )
    target_width, target_height = _fit_area(
        _floor_to_grid(width * factor), _floor_to_grid(height * factor)
    )
    return EnhancePlan(target_width, target_height, level, strength, noise, factor=factor)


def enhance_prompt(prompt: str) -> str:
    """Insert the official anti-blur weights into a prompt, once.

    The official client drops upscaled, blurry at weight -2 just before the
    first text: block, or appends it when the prompt has no such block.
    """
    if ENHANCE_MARKER in prompt:
        return prompt
    match = _ENHANCE_TEXT_BLOCK.search(prompt)
    if match is None:
        return prompt + ENHANCE_PROMPT_ADDITION
    at = match.end() - len("text:")
    return prompt[:at] + ENHANCE_PROMPT_ADDITION[2:] + prompt[at:]


def _validate_request_unicode(value):
    # 文本必须能原样写入请求和记录；不改变既有类型及参数范围。
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeError:
            raise ValueError("图片参数含无效 Unicode 字符") from None


@dataclass(frozen=True)
class DirectorReference:
    """One precise ("director") reference, without its pixels.

    ``description`` is a ready-made base caption the official client sends for
    the reference; ``kind`` is the friendlier form (character / style /
    character&style / costume) and wins over ``description`` when given.
    ``prefer_same_outfit`` only means something for the two character types on
    a model that understands outfits, ``strength`` how strongly it shapes the
    result, ``info`` how much is extracted and ``fidelity`` how much of the
    source picture is kept (only V4.5 reads that last one). The official client
    always sends 1 for ``info``, and some relays insist on it, so 1 is the
    default. The pictures themselves travel separately, index-aligned with this
    list.
    """

    description: str = ""
    strength: float = 0.6
    info: float = 1.0
    kind: "str | None" = None
    prefer_same_outfit: "bool | None" = None
    fidelity: float = 1.0

    def __post_init__(self):
        if not isinstance(self.description, str) or len(self.description) > 16000:
            raise ValueError("参考图描述应为不超过 16000 字符的字符串")
        _validate_request_unicode(self.description)
        if self.kind is not None and self.kind not in PRECISE_TYPES:
            raise ValueError("参考图类型需为 character、style、character&style 或 costume")
        if self.prefer_same_outfit is not None and not isinstance(self.prefer_same_outfit, bool):
            raise ValueError("同款服装偏好需为布尔值")
        bounded(self.strength, "director strength", 0, 5)
        bounded(self.info, "director info", 0, 1)
        bounded(self.fidelity, "director fidelity", 0, 1)

    def caption(self, *, outfit: bool = True) -> str:
        """Base caption for ``director_reference_descriptions``.

        ``outfit`` tells whether the model understands outfits; on the others
        the costume types collapse to the plain character caption so an older
        model never receives a word it does not know.
        """
        if self.kind is None:
            return self.description
        if self.kind == "character":
            return "character_mainoutfit" if outfit and self.prefer_same_outfit else "character"
        if self.kind == "character&style":
            if outfit and self.prefer_same_outfit is False:
                return "character&style_anyoutfit"
            return "character&style"
        if self.kind == "costume":
            return "costume" if outfit else "character"
        return self.kind

    def secondary_strength(self, capabilities: "PreciseCapabilities") -> float:
        """The second strength the wire carries, by model family."""
        if not capabilities.fidelity:
            return 0.0
        return 1.0 - self.fidelity


# The official client sends at most sixteen vibe references; the seventeenth is
# refused outright rather than silently dropped.
MAX_VIBE_REFERENCES = 16


@dataclass(frozen=True)
class VibeReference:
    """One style reference and how strongly it should pull on the result.

    A job keeps one entry per encoded picture so a multi-picture request can
    remember each strength separately. The info value is how much the encoder
    should extract; the official client always sends its own default and most
    relays leave it alone.
    """

    strength: float = VIBE_STRENGTH
    info: float = VIBE_INFO

    def __post_init__(self):
        bounded(self.strength, "风格参考强度", 0, 1)
        bounded(self.info, "风格参考信息量", 0, 1)


@dataclass(frozen=True)
class ImageRequest:
    model: str
    prompt: str
    negative_prompt: str = ""
    uc_preset: str = "none"
    width: int = 832
    height: int = 1216
    steps: int = 23
    scale: float = 5
    sampler: str = "k_euler_ancestral"
    noise_schedule: str = "karras"
    cfg_rescale: float = 0
    seed: int = 0
    strength: float = 0.6
    noise: float = 0.1
    reference: str = ""
    smea: bool = False
    smea_dyn: bool = False
    variety_plus: bool = False
    quality: str = "none"
    negative_from_preset: bool = False
    vibe: bool = False
    vibe_strength: float = VIBE_STRENGTH
    vibe_info: float = VIBE_INFO
    # 每张风格参考自己的强度与信息量；空表示沿用上面的单张默认值。
    vibes: tuple[VibeReference, ...] = ()
    director: tuple[DirectorReference, ...] = ()
    # Explicit per-character centers, in the order split_characters yields the
    # captions. Empty keeps the automatic layout for the character count.
    character_centers: tuple[tuple[float, float], ...] = ()
    # 增强请求：目标尺寸允许到 3MP，V5 的 Max 档由服务端自己放大。
    enhance: int = 0
    enhanced: bool = False
    upscaled_enhance: bool = False
    # 扩图请求：画布常常超过 2MP，单独放行到 3MP。
    outpaint: bool = False

    def __post_init__(self):
        # V5 Medium 由服务端固定参数：这里按同一套写回请求，报价、预览和存档
        # 都看到真正会发出去的值，而不是用户填了却被悄悄丢掉的那份。
        if is_medium(self.model):
            object.__setattr__(self, "steps", MEDIUM_STEPS)
            object.__setattr__(self, "sampler", MEDIUM_SAMPLER)
            object.__setattr__(self, "uc_preset", MEDIUM_UC_PRESET)
            object.__setattr__(self, "negative_prompt", "")
            object.__setattr__(self, "negative_from_preset", False)
            object.__setattr__(self, "cfg_rescale", 0)
            object.__setattr__(self, "variety_plus", False)
        for text in (self.model, self.prompt, self.negative_prompt, self.uc_preset,
                     self.sampler, self.noise_schedule, self.reference, self.quality):
            _validate_request_unicode(text)
        family(self.model)
        if not self.prompt.strip() or len(self.prompt) > 16000:
            raise ValueError("画面描述应为 1-16000 字符")
        if self.uc_preset not in UC_PRESETS:
            raise ValueError("排除内容预设需为 heavy、light、humanFocus、furryFocus 或 none")
        choices = samplers_for(self.model)
        if self.sampler not in choices:
            raise ValueError(
                f"这个模型没有 {self.sampler} 这个生成算法，可选："
                + "、".join(choices)
            )
        if self.noise_schedule not in NOISE_SCHEDULES:
            raise ValueError(
                "细节生成方式只有 " + "、".join(NOISE_SCHEDULES) + "，换一个"
            )
        if (
            not isinstance(self.enhanced, bool)
            or not isinstance(self.upscaled_enhance, bool)
            or not isinstance(self.outpaint, bool)
        ):
            raise ValueError("enhanced、upscaled_enhance 和 outpaint 必须是布尔值")
        bounded(self.enhance, "增强档位", 0, 5, integer=True)
        if self.enhanced != (self.enhance > 0):
            raise ValueError("增强请求要同时带上 1-5 的档位")
        if self.upscaled_enhance and not self.enhanced:
            raise ValueError("服务端放大只能用在增强请求上")
        dimensions(
            f"{self.width}x{self.height}",
            area_limit=(
                ENHANCE_AREA_LIMIT if self.enhanced or self.outpaint else 2097152
            ),
        )
        bounded(self.steps, "步数", 1, 28, integer=True)
        bounded(self.scale, "CFG", 1, 20)
        bounded(self.cfg_rescale, "CFG rescale", 0, 20)
        bounded(self.seed, "种子", 0, 4294967295, integer=True)
        bounded(self.strength, "strength", 0, 1)
        bounded(self.noise, "noise", 0, 1)
        if not isinstance(self.smea, bool) or not isinstance(self.smea_dyn, bool):
            raise ValueError("smea 和 smea_dyn 必须是布尔值")
        if not isinstance(self.variety_plus, bool):
            raise ValueError("variety_plus 必须是布尔值")
        if self.quality not in QUALITY_PRESETS:
            raise ValueError("画质预设需为 none、standard 或 light")
        if not isinstance(self.negative_from_preset, bool):
            raise ValueError("negative_from_preset 必须是布尔值")
        if self.reference and not re.fullmatch(r"[a-f0-9]{64}", self.reference):
            raise ValueError("参考图编号无效")
        if len(self.negative_prompt) > 16000:
            raise ValueError("负面词超过 16000 字符")
        if not isinstance(self.vibe, bool):
            raise ValueError("vibe 必须是布尔值")
        bounded(self.vibe_strength, "vibe_strength", 0, 1)
        bounded(self.vibe_info, "vibe_info", 0, 1)
        object.__setattr__(self, "vibes", self._vibe_refs())
        object.__setattr__(self, "director", self._director_refs())
        object.__setattr__(self, "character_centers", self._centers())

    def _vibe_refs(self):
        """把存储里回来的字典还原成 VibeReference，最多十六张。

        旧快照没有这个字段，读到的是空元组；旧方案也只写单张强度，仍然
        由 effective_vibes() 用标量兜底，不需要迁移。
        """
        found = self.vibes
        if isinstance(found, dict):
            found = (found,)
        if not isinstance(found, (list, tuple)):
            raise ValueError("风格参考列表格式无效")
        entries = []
        for item in found:
            if isinstance(item, VibeReference):
                entries.append(item)
            elif isinstance(item, dict):
                unknown = set(item) - {"strength", "info"}
                if unknown:
                    raise ValueError("风格参考列表每项只写 strength 和 info")
                entries.append(VibeReference(item.get("strength", VIBE_STRENGTH),
                                             item.get("info", VIBE_INFO)))
            else:
                raise ValueError("风格参考列表每项只写 strength 和 info")
        if len(entries) > MAX_VIBE_REFERENCES:
            raise ValueError(f"风格参考最多 {MAX_VIBE_REFERENCES} 张")
        return tuple(entries)

    def effective_vibes(self) -> tuple[VibeReference, ...]:
        """这次真正要发的风格参考；旧单张写法也折算成一项。"""
        if self.vibes:
            return tuple(self.vibes)
        if self.vibe:
            return (VibeReference(self.vibe_strength, self.vibe_info),)
        return ()

    def vibe_count(self) -> int:
        return len(self.effective_vibes())

    def _director_refs(self):
        """Coerce stored references back into dataclasses, capped at sixteen.

        A job round-trips through JSON, so a request rebuilt from storage hands
        the references back as plain dicts; the cap mirrors the API limit and
        keeps a tool that over-supplies images within the wire format.
        """
        found = self.director
        if isinstance(found, dict):
            found = (found,)
        if not isinstance(found, (list, tuple)):
            raise ValueError("director 需为参考图列表")
        capabilities = precise_capabilities(self.model)
        entries = []
        for item in found:
            if isinstance(item, dict):
                item = DirectorReference(
                    item.get("description") or "",
                    item.get("strength", 0.6),
                    item.get("info", 1.0),
                    kind=item.get("kind"),
                    prefer_same_outfit=item.get("prefer_same_outfit"),
                    fidelity=item.get("fidelity", 1.0),
                )
            if not isinstance(item, DirectorReference):
                raise ValueError("director 参考图无效")
            if item.kind == "costume" and not capabilities.outfit:
                raise ValueError("当前模型不支持服装参考，请改用角色或画风参考")
            entries.append(item)
        return tuple(entries[:MAX_DIRECTOR_REFERENCES])

    def _centers(self):
        """Validate explicit character centers as a tuple of (x, y) floats."""
        found = self.character_centers
        if not isinstance(found, (list, tuple)):
            raise ValueError("character_centers 需为 (x, y) 列表")
        centers = []
        for value in found:
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError("character_centers 需为 (x, y) 列表")
            x, y = value
            bounded(x, "character x", 0, 1)
            bounded(y, "character y", 0, 1)
            centers.append((float(x), float(y)))
        return tuple(centers)


# Request fields a picture's own metadata may supply to a new request; the
# prompt, model and switches always stay with the new request.
INHERITABLE_FIELDS = ("seed", "steps", "scale", "sampler", "noise_schedule", "width", "height")


def inherit_from_metadata(data: bytes) -> dict:
    """Generation settings a picture carries, filtered to reusable fields.

    Reads PNG/JPEG/WEBP text metadata without touching the image itself and
    returns only the keys present among ``INHERITABLE_FIELDS``. A picture with
    no metadata, or one that cannot be parsed, yields an empty dict rather
    than an error: inheriting is a convenience, never a failure path.
    """
    try:
        found = metadata.read(data)
    except Exception:  # inheriting a picture's settings must never fail a request
        return {}
    if not isinstance(found, dict):
        return {}
    return {key: found[key] for key in INHERITABLE_FIELDS if key in found}


# Official Anlas price model: area and steps are billed separately, SMEA adds a
# multiplier, and the account tier decides whether a small picture is free.
ANLAS_AREA_COEFFICIENT = 2.951823174884865e-6
ANLAS_STEP_COEFFICIENT = 5.753298233447344e-7
ANLAS_PER_SAMPLE_LIMIT = 140
ANLAS_PRECISE_REFERENCE = 5
ANLAS_FREE_VIBES = 4
ANLAS_EXTRA_VIBE = 2
ANLAS_VIBE_ENCODING = 2
ANLAS_INVALID = -3
ANLAS_OPUS_FREE_PIXELS = 1024 * 1024
# Catalogue multipliers: V5 charges 1.5x the V4.5 price for the same canvas.
ANLAS_MODEL_MULTIPLIER = {"nai4": 1.0, "nai5": 1.5}
ANLAS_SMEA_FACTOR = 1.2
ANLAS_SMEA_DYN_FACTOR = 1.4


def anlas_cost(
    model,
    width,
    height,
    steps,
    smea=False,
    smea_dyn=False,
    *,
    opus=False,
    director=0,
    vibes=0,
    encodings=0,
) -> int:
    """Anlas one generated image costs, per the official price model.

    The modern (V4 and later) formula: an area term
    plus a per-step term, multiplied by the SMEA factor and the model
    multiplier, never below 2. Returns ``ANLAS_INVALID`` when a single sample
    would exceed the 140 Anlas ceiling, which the service refuses to send. An Opus subscriber pays nothing for one sample up to 1024x1024 at
    28 steps or fewer. The answer covers a full-strength sample, which is what
    a text-to-image request bills; img2img pays that much times its strength,
    so a caller that knows the strength can scale it before showing the number.
    """
    pixels = width * height
    multiplier = ANLAS_MODEL_MULTIPLIER[family(model)]
    # Medium 只跑 14 步，且官方的 stepCostFactor 让这一步单价略低；按传进来的
    # steps 算会把 Turbo 的价格高估约 6.5%。
    step_cost = ANLAS_STEP_COEFFICIENT * pixels * steps
    if is_medium(model):
        step_cost = ANLAS_STEP_COEFFICIENT * pixels * MEDIUM_STEPS * MEDIUM_STEP_FACTOR
    base = math.ceil(ANLAS_AREA_COEFFICIENT * pixels + step_cost)
    factor = 1.0
    if smea:
        factor = ANLAS_SMEA_DYN_FACTOR if smea_dyn else ANLAS_SMEA_FACTOR
    cost = max(math.ceil(base * factor * multiplier), 2)
    # Extras the service bills per image: a precise reference adds five Anlas
    # each, the fifth and later vibes add two each, and encoding a vibe once
    # costs two.
    cost += ANLAS_PRECISE_REFERENCE * max(director, 0)
    cost += ANLAS_EXTRA_VIBE * max(vibes - ANLAS_FREE_VIBES, 0)
    cost += ANLAS_VIBE_ENCODING * max(encodings, 0)
    if cost > ANLAS_PER_SAMPLE_LIMIT:
        return ANLAS_INVALID
    if opus and steps <= 28 and pixels <= ANLAS_OPUS_FREE_PIXELS:
        return 0
    return cost


ANLAS_FREE_STEPS = 28

# Picture tools (emotion/colorize/lineart/...) are billed like a 28-step
# sample at their nominal size, with a floor on the billed area, and background
# removal costs three times that plus five.
ANLAS_AUGMENT_STEPS = 28
ANLAS_AUGMENT_MIN_PIXELS = 65536
ANLAS_BG_REMOVAL_FACTOR = 3
ANLAS_BG_REMOVAL_EXTRA = 5


def augment_cost(width, height, action, *, opus=False) -> int:
    """Anlas one picture-tool run costs, per the official price model.

    The service bills the tool as a 28-step sample of the picture's own size
    (never below 64x1024 pixels) without model multipliers. Background removal
    returns three pictures and is priced at 3x + 5; every other tool keeps the
    base price. An Opus subscriber pays nothing for a tool up to 1024x1024
    pixels, background removal excluded. The pixel snap runs on this machine
    and never reaches the service, so it is free and handled by the caller.
    """
    pixels = max(width * height, ANLAS_AUGMENT_MIN_PIXELS)
    base = max(
        math.ceil(
            ANLAS_AREA_COEFFICIENT * pixels
            + ANLAS_STEP_COEFFICIENT * pixels * ANLAS_AUGMENT_STEPS
        ),
        2,
    )
    if action == "bg-removal":
        return base * ANLAS_BG_REMOVAL_FACTOR + ANLAS_BG_REMOVAL_EXTRA
    if opus and pixels <= ANLAS_OPUS_FREE_PIXELS:
        return 0
    return base


def free_sample(
    width,
    height,
    steps,
    *,
    count=1,
    reference=False,
    director=0,
    vibes=0,
    encodings=0,
    enhanced=False,
) -> bool:
    """这张图是否落在订阅的免费额度里。

    官方规则：一次只出一张、文生图、步数不超过 28、面积不超过 1024×1024，
    而且不带精准参考、风格参考不超过四个、不做风格编码、不做增强放大。任何
    一条不满足都按正常价格算，所以这里返回 False 只说明要收钱，不代表请求
    不合法。
    """
    if count != 1 or reference or director or encodings or enhanced:
        return False
    if vibes > ANLAS_FREE_VIBES:
        return False
    return steps <= ANLAS_FREE_STEPS and width * height <= ANLAS_OPUS_FREE_PIXELS
