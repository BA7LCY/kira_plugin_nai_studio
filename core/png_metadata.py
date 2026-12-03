"""把官方 NovelAI 生成信息写进 PNG 文本块，让官网和启动器能反解。

写入端只做三件事：按官方键顺序拼 Comment JSON、按官方指纹表把模型 id 映射成
Source、在 IHDR 之后插入或替换 Comment、Software、Source 三个 tEXt 块。像素
数据和其它块原样复制，所以放大、局部重画这类派生图只换文本，不重新编码。

取舍：
- 只写 tEXt：官网与启动器都按 tEXt 读。zTXt/iTXt 里的同名块不解析也不清理；
  新块总在 IHDR 之后、排在最前，本仓库读取端按出现顺序取首个，先看到它。
- Comment 里的非 ASCII 字符走 JSON 的 \\u 转义，整段保持纯 ASCII。tEXt 正文
  按规范是 Latin-1，转义后官网（JSON.parse）和本仓库按 Latin-1 解码的读取端
  都能还原；直接写 UTF-8 的话，本仓库读取端会把中文解成乱码。
- 写入端不校验尺寸与像素是否一致：调用方给实际像素尺寸（放大图给放大后的），
  这里照写。seed 同理，取调用方放进 request 的那个值。
- 不写 v4_prompt/v4_negative_prompt 与 Description：官方面板用 prompt/uc 就能
  显示，多角色 caption 结构要另存原文，本模块不猜。
- inherited 只沿用它拿到的那份字节里已有的文本块：派生图若被重新编码过、块已经
  丢了，调用方得在重编码时把源图文本带过去，这里不替它找源图。
- 读取端自检用 metadata.read；它单个文本块的展开上限是 metadata.MAX_TEXT
  （64KB），带三个参考数组的超大 Comment 官网仍能读，我们读不回来。
"""

from __future__ import annotations

import json
import struct
import zlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass

from . import metadata
from .domain import MODEL_IDS, VIBE_INFO, VIBE_STRENGTH

SOFTWARE = "NovelAI"
# 本模块管理的三个文本键；官方文件里也是这三个名字。
COMMENT = "Comment"
SOURCE = "Source"
MANAGED_KEYS = (COMMENT, "Software", SOURCE)
# 官方指纹表里本插件会写到的型号。认不出的型号返回空串，不拿相近的顶替。
SOURCE_BY_MODEL = {
    "nai-diffusion-5-full": "NovelAI Diffusion V5 0ADF9AB7",
    "nai-diffusion-5-full-inpainting": "NovelAI Diffusion V5 657484A5",
    "nai-diffusion-5-full-medium": "NovelAI Diffusion V5 70AB5786",
    "nai-diffusion-5-full-medium-inpainting": "NovelAI Diffusion V5 93F4BD30",
    "nai-diffusion-5-curated": "NovelAI Diffusion V5 DB276663",
    # 官方的 curated 重绘沿用不带 inpainting 的同一个指纹。
    "nai-diffusion-5-curated-inpainting": "NovelAI Diffusion V5 DB276663",
    "nai-diffusion-4-5-full": "NovelAI Diffusion V4.5 4BDE2A90",
    "nai-diffusion-4-5-full-inpainting": "NovelAI Diffusion V4.5 1229B44F",
    "nai-diffusion-4-5-curated": "NovelAI Diffusion V4.5 C02D4F98",
    "nai-diffusion-4-5-curated-inpainting": "NovelAI Diffusion V4.5 5BB76870",
    "nai-diffusion-4-full": "NovelAI Diffusion V4 37442FCA",
    "nai-diffusion-4-curated": "NovelAI Diffusion V4 7ABFFA2A",
    "nai-diffusion-3": "Stable Diffusion XL B0BDF6C1",
    "nai-diffusion-4-full-inpainting": "NovelAI Diffusion V4 37442FCA",
    "nai-diffusion-4-curated-preview": "NovelAI Diffusion V4 7ABFFA2A",
    "nai-diffusion-4-curated-inpainting": "NovelAI Diffusion V4 7ABFFA2A",
    "nai-diffusion-3-inpainting": "Stable Diffusion XL B0BDF6C1",
    "nai-diffusion-furry-3": "Stable Diffusion XL 4BE8C60C",
    "nai-diffusion-furry-3-inpainting": "Stable Diffusion XL 4BE8C60C",
}
# 没有 vibe 编码时这三个键都不出现；有编码时按官方顺序排在 model 后面。
VIBE_KEYS = (
    "reference_image_multiple",
    "reference_strength_multiple",
    "reference_information_extracted_multiple",
)


@dataclass(frozen=True)
class TextMetadata:
    """一张 PNG 里本模块管理的那三个文本字段。"""

    comment: str = ""
    software: str = SOFTWARE
    source: str = ""


def source_for(model: str) -> str:
    """模型对应的官方 Source 指纹；认不出的型号返回空串。

    短键（nai4、nai4c、nai5、nai5c）先换成官方模型 id 再查表，方便直接拿
    请求里的 model 调用。空值、非字符串和表里没有的型号一律空串，不猜家族默认值。
    """
    name = _text(model)
    if not name:
        return ""
    return SOURCE_BY_MODEL.get(MODEL_IDS.get(name, name), "")


def build_comment(request, *, width: int, height: int, source_model: str = "") -> str:
    """按官方键顺序拼 Comment JSON；缺失的字段不写，也不编默认值。

    request 可以是图库行里的 dict，也可以是 ImageRequest 本身（按 dataclass
    展开）。width/height 用实际像素尺寸，生成图被放大过就给放大后的值；
    引擎在发送后才定种子，所以 seed 取 request 里调用方填好的实际种子。
    source_model 只在 request 认不出模型时补 model 键，典型用途是派生图沿用
    源图的模型。
    """
    fields = _fields(request)
    values = {"prompt": _text(fields.get("prompt"))}
    negative = _text(fields.get("negative_prompt")) or _text(fields.get("negative"))
    if negative:
        values["uc"] = negative
    for key in ("seed", "steps"):
        found = _integer(fields.get(key))
        if found is not None:
            values[key] = found
    for key, given in (("width", width), ("height", height)):
        found = _integer(given)
        if found is not None and found > 0:
            values[key] = found
    for key in ("scale", "cfg_rescale"):
        found = _number(fields.get(key))
        if found is not None:
            values[key] = found
    for key in ("sampler", "noise_schedule"):
        found = _text(fields.get(key))
        if found:
            values[key] = found
    for source_key, target in (("smea", "sm"), ("smea_dyn", "sm_dyn")):
        found = _flag(_pick(fields, source_key, target))
        if found is not None:
            values[target] = found
    model = _model_of(fields, source_model)
    if model:
        values["model"] = model
    vibes = _vibes(fields)
    if vibes:
        values.update(vibes)
    # 纯 ASCII：tEXt 的正文按规范是 Latin-1，转义过的 JSON 两边都能还原。
    return json.dumps(values, ensure_ascii=True, separators=(",", ":"))


def attach(data: bytes, *, comment: str = "", software: str = SOFTWARE, source: str = "") -> bytes:
    """在 PNG 的 IHDR 之后插入或替换 Comment、Software、Source 三个 tEXt 块。

    只替换非空的字段：传空值时原图里的同名块原样保留，只想补 Software 的调用
    不会顺手抹掉已有的 Comment。同名 tEXt 块不论在文件哪个位置都删掉再加新的，
    其它块（含像素数据）逐字节复制。不是 PNG 或结构不完整时原样返回。
    """
    raw = _as_bytes(data)
    if raw is None or not raw.startswith(metadata.PNG_SIGNATURE):
        return data if raw is None else raw
    chunks = _split(raw)
    if chunks is None or _kind(chunks[0]) != b"IHDR" or len(_body(chunks[0])) != 13:
        return raw
    written = [
        (keyword, _text(value))
        for keyword, value in ((COMMENT, comment), ("Software", software), (SOURCE, source))
        if _text(value)
    ]
    if not written:
        return raw
    keywords = {keyword.encode("latin-1") for keyword, _ in written}
    pieces = [metadata.PNG_SIGNATURE, _whole(chunks[0])]
    for keyword, value in written:
        pieces.append(_chunk(b"tEXt", keyword.encode("latin-1") + b"\x00" + _encode(value)))
    for chunk in chunks[1:]:
        if _kind(chunk) == b"tEXt" and _keyword(_body(chunk)) in keywords:
            continue
        pieces.append(_whole(chunk))
    return b"".join(pieces)


def inherited(data: bytes, *, software: str = SOFTWARE) -> bytes:
    """派生图沿用源图的 Comment 与 Source，只保证 Software 是本产品。

    放大、局部重画和图片工具的结果都从这里过一遍：源图带 Comment 就原样搬
    过来，没有就不凭空造一个；非 PNG 原样返回。只认 tEXt，源图把 Comment 写
    在 iTXt/zTXt 里的读不到，也不会被覆盖。
    """
    raw = _as_bytes(data)
    if raw is None or not raw.startswith(metadata.PNG_SIGNATURE):
        return data if raw is None else raw
    found = _text_fields(raw)
    return attach(raw, comment=found.comment, software=software, source=found.source)


def read_back(data: bytes) -> dict:
    """用本仓库的读取端反解一遍，供测试和调用方自检。"""
    return metadata.read(data)


# Comment 字段 -------------------------------------------------------------


def _fields(request) -> dict:
    """把 request 统一成字典；不认识的类型按空字典处理，不让保存失败。"""
    if isinstance(request, Mapping):
        return dict(request)
    if is_dataclass(request) and not isinstance(request, type):
        return asdict(request)
    return {}


def _pick(fields: dict, *keys):
    """取第一个非 None 的值；图库行和解析结果用的是两套字段名。"""
    for key in keys:
        found = fields.get(key)
        if found is not None:
            return found
    return None


def _model_of(fields: dict, source_model: str) -> str:
    """Comment 里的 model：请求自己的型号优先，短键换成官方 id。"""
    for candidate in (fields.get("model"), source_model):
        name = _text(candidate)
        if name:
            return MODEL_IDS.get(name, name)
    return ""


def _vibes(fields: dict):
    """有参考数据时返回官方那三个数组，否则 None。

    编码依次看 vibe_encodings、reference_image_multiple；强度和提取信息逐张
    对齐，列表里缺这一张就用请求的 vibe_strength / vibe_info，再缺就用默认值。
    空编码跳过，和官方客户端只写有编码的参考一致。
    """
    encodings = _sequence(fields, "vibe_encodings", VIBE_KEYS[0])
    if not encodings:
        return None
    strengths = _sequence(fields, "vibe_strengths", VIBE_KEYS[1])
    infos = _sequence(fields, "vibe_infos", VIBE_KEYS[2])
    default_strength = _number(fields.get("vibe_strength"))
    if default_strength is None:
        default_strength = VIBE_STRENGTH
    default_info = _number(fields.get("vibe_info"))
    if default_info is None:
        default_info = VIBE_INFO
    kept = []
    for index, value in enumerate(encodings):
        encoding = _text(value)
        if encoding:
            kept.append((index, encoding))
    if not kept:
        return None
    return {
        VIBE_KEYS[0]: [value for _, value in kept],
        VIBE_KEYS[1]: [_aligned(strengths, index, default_strength) for index, _ in kept],
        VIBE_KEYS[2]: [_aligned(infos, index, default_info) for index, _ in kept],
    }


def _sequence(fields: dict, *keys):
    """按顺序找第一个列表值；元组也认，其它类型当没有。"""
    for key in keys:
        found = fields.get(key)
        if isinstance(found, (list, tuple)):
            return found
    return ()


def _aligned(values, index: int, fallback: float) -> float:
    found = _number(values[index]) if index < len(values) else None
    return fallback if found is None else found


# PNG 块处理 ---------------------------------------------------------------


def _as_bytes(data):
    if isinstance(data, bytes):
        return data
    if isinstance(data, (bytearray, memoryview)):
        return bytes(data)
    return None


def _split(raw: bytes):
    """按块切开 PNG，返回 [(类型, 整块字节)]；结构不完整时返回 None。"""
    chunks = []
    offset = len(metadata.PNG_SIGNATURE)
    while True:
        if offset + 12 > len(raw):
            return None
        length = struct.unpack(">I", raw[offset : offset + 4])[0]
        kind = raw[offset + 4 : offset + 8]
        end = offset + 12 + length
        if end > len(raw):
            return None
        chunks.append((kind, raw[offset:end]))
        if kind == b"IEND":
            # IEND 必须零长度并收在文件末尾，否则后面还有块没读。
            return chunks if length == 0 and end == len(raw) else None
        offset = end


def _kind(chunk) -> bytes:
    return chunk[0]


def _whole(chunk) -> bytes:
    return chunk[1]


def _body(chunk) -> bytes:
    """整块去掉长度、类型和 CRC 之后的正文。"""
    return chunk[1][8:-4]


def _keyword(body: bytes) -> bytes:
    keyword, separator, _ = body.partition(b"\x00")
    return keyword if separator else b""


def _chunk(kind: bytes, body: bytes) -> bytes:
    return (
        struct.pack(">I", len(body))
        + kind
        + body
        + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
    )


def _encode(text: str) -> bytes:
    """tEXt 正文按规范是 Latin-1；实在放不下才退回 UTF-8（官网照样能读）。"""
    try:
        return text.encode("latin-1")
    except UnicodeEncodeError:
        return text.encode("utf-8")


def _decode(text: bytes) -> str:
    """先按 UTF-8 解，不成再按 Latin-1；本模块写出的正文两种都能解回原样。"""
    try:
        return text.decode("utf-8")
    except UnicodeDecodeError:
        return text.decode("latin-1", "replace")


def _text_fields(raw: bytes) -> TextMetadata:
    """只读 tEXt 里的 Comment/Software/Source，重复键取第一个。"""
    chunks = _split(raw)
    if chunks is None:
        return TextMetadata()
    values = {}
    for chunk in chunks:
        if _kind(chunk) != b"tEXt":
            continue
        keyword, separator, text = _body(chunk).partition(b"\x00")
        name = keyword.decode("latin-1", "replace")
        if not separator or name not in MANAGED_KEYS or name in values:
            continue
        values[name] = _decode(text)
    return TextMetadata(
        comment=values.get(COMMENT, ""),
        software=values.get("Software") or SOFTWARE,
        source=values.get(SOURCE, ""),
    )


# 小工具 -------------------------------------------------------------------


def _text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def _integer(value):
    """只认真正的整数（含整值浮点）；布尔和数字串不算，种子不猜。"""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    return None


def _flag(value):
    """布尔开关：与 metadata.to_flag 同一套写法，认不出的按缺失处理。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("true", "1", "yes"):
            return True
        if normalized in ("false", "0", "no"):
            return False
    return None
