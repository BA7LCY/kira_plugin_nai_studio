"""只读图像携带的生成信息，不写入、重编码或上传原图。"""

import json
import re
import struct
import zlib

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_CHUNK = 1 << 20
# Cap on what one compressed text chunk may expand to. Metadata is read from
# pictures other people send, and a small zTXt chunk can otherwise inflate to
# a gigabyte and exhaust memory.
MAX_TEXT = 1 << 16
# 文本限额不适用于图像数据块；累计预算限制整张图的解析工作。
MAX_PNG_CHUNKS = 4096
MAX_PNG_TEXT_CHUNKS = 128
MAX_PNG_TEXT_INPUT = MAX_CHUNK
MAX_PNG_TEXT_BYTES = 4 * MAX_TEXT
PNG_TEXT_KEYS = frozenset({"Comment", "comment", "parameters", "prompt", "workflow"})
CLIP = 400
EXIF_USER_COMMENT = 0x9286
EXIF_SUB_IFD = 0x8769
TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}


def read(data):
    """Return whatever generation metadata the image carries; ``{}`` when none."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        return {}
    data = bytes(data)
    try:
        if data.startswith(PNG_SIGNATURE):
            found = from_png(data)
        elif data[:2] == b"\xff\xd8":
            found = from_exif(jpeg_exif(data))
        elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            found = from_exif(webp_exif(data))
        else:
            return {}
    except (
        AttributeError, IndexError, KeyError, TypeError, ValueError,
        RecursionError, OverflowError, struct.error, zlib.error,
    ):
        return {}
    # 缺失是未知；明确的 0、False 和空负向词不应被旧请求覆盖。
    return {key: value for key, value in found.items() if value is not None}


def facts(info, prompt_limit=None):
    """Phrase parsed metadata the way a person would say it.

    Prompts are printed whole by default: a reader who wants to reuse them
    needs every tag, and a truncated line looks complete while being wrong.
    """
    if not info:
        return ["这张图没有带生成信息"]
    head = {
        "nai": "这张是 NAI 画的",
        "request": "上次请求是这样的",
    }.get(info.get("source"), "这张图带着生成信息")
    pieces = [head]
    if "seed" in info:
        pieces.append(f"种子 {info['seed']}")
    if "steps" in info:
        pieces.append(f"{info['steps']} 步")
    if "width" in info and "height" in info:
        pieces.append(f"{info['width']}x{info['height']}")
    lines = ["，".join(pieces)]
    settings = []
    if info.get("sampler"):
        settings.append(f"采样 {info['sampler']}")
    if info.get("noise_schedule"):
        settings.append(f"噪声 {info['noise_schedule']}")
    if "scale" in info:
        settings.append(f"CFG {plain_number(info['scale'])}")
    if settings:
        lines.append("，".join(settings))
    if info.get("model"):
        lines.append(f"模型 {info['model']}")
    if info.get("smea"):
        lines.append("开了 SMEA")
    if info.get("smea_dyn"):
        lines.append("开了 SMEA Dynamic")
    if info.get("negative"):
        lines.append(f"负向词：{clip(info['negative'], prompt_limit)}")
    if info.get("prompt"):
        lines.append(f"画面：{clip(info['prompt'], prompt_limit)}")
    return lines


# PNG ---------------------------------------------------------------------


def from_png(data):
    texts = png_text(data)
    comment = texts.get("Comment") or texts.get("comment") or ""
    if comment:
        info = from_nai_json(comment)
        if info:
            return info
    if texts.get("parameters"):
        info = from_a1111(texts["parameters"])
        if info:
            return info
    graph = texts.get("prompt") or texts.get("workflow") or ""
    if graph:
        info = from_comfy(graph)
        if info:
            return info
    return {}


def png_text(data):
    """只解析会被消费的文本键，重复键不展开；非文本块按边界跳过。"""
    texts = {}
    seen = set()
    offset = len(PNG_SIGNATURE)
    chunks = text_chunks = text_input = text_bytes = 0
    while offset + 12 <= len(data):
        chunks += 1
        if chunks > MAX_PNG_CHUNKS:
            return {}
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        kind = data[offset + 4 : offset + 8]
        end = offset + 12 + length
        if end > len(data):
            return {}
        if kind == b"IEND":
            return texts if length == 0 else {}
        if kind not in {b"tEXt", b"zTXt", b"iTXt"}:
            offset = end
            continue
        text_chunks += 1
        text_input += length
        if (text_chunks > MAX_PNG_TEXT_CHUNKS or length > MAX_CHUNK
                or text_input > MAX_PNG_TEXT_INPUT):
            return {}
        # 关键字最大 79 字节，先读前缀再决定是否值得复制/展开正文。
        head = data[offset + 8 : offset + 8 + min(length, 80)]
        keyword, separator, _ = head.partition(b"\x00")
        key = latin(keyword)
        if not separator or not keyword or key not in PNG_TEXT_KEYS or key in seen:
            offset = end
            continue
        seen.add(key)
        rest = data[offset + 9 + len(keyword) : end - 4]
        value = None
        compressed = False
        if kind == b"tEXt":
            value = rest
        elif kind == b"zTXt" and rest[:1] == b"\x00":
            compressed, value = True, rest[1:]
        elif kind == b"iTXt" and len(rest) >= 2 and rest[0] in {0, 1} and rest[1] == 0:
            compressed = bool(rest[0])
            _, separator, translated = rest[2:].partition(b"\x00")
            if separator:
                _, separator, value = translated.partition(b"\x00")
                if not separator:
                    value = None
        if value is not None:
            remaining = min(MAX_TEXT, MAX_PNG_TEXT_BYTES - text_bytes)
            if remaining <= 0:
                offset = end
                continue
            expanded = inflate_bytes(value, remaining) if compressed else value
            if expanded is not None and len(expanded) <= remaining:
                text_bytes += len(expanded)
                texts[key] = latin(expanded) if kind == b"tEXt" else utf8(expanded)
            elif compressed:
                # 失败流可能已经展开到限额；也消耗预算，不能由下一块重置。
                text_bytes += remaining
        offset = end
    return {}


# A1111 -------------------------------------------------------------------


def from_a1111(text):
    """Parse the ``parameters`` block Stable Diffusion WebUI writes."""
    lines = str(text).splitlines()
    body = lines
    pairs = {}
    for index in range(len(lines) - 1, -1, -1):
        if lines[index].strip().startswith("Steps:"):
            pairs = pairs_of(lines[index])
            body = lines[:index]
            break
    prompt = []
    negative = None
    for index, line in enumerate(body):
        stripped = line.strip()
        if stripped.startswith("Negative prompt:"):
            negative = stripped[len("Negative prompt:") :].strip()
            prompt = body[:index]
            break
    else:
        prompt = body
    info = {
        "source": "a1111",
        "prompt": "\n".join(item.strip() for item in prompt).strip(),
        "negative": negative,
        "steps": to_int(pairs.get("Steps")),
        "scale": to_number(pairs.get("CFG scale")),
        "seed": to_int(pairs.get("Seed")),
        "sampler": to_text(pairs.get("Sampler")),
        "model": to_text(pairs.get("Model")),
    }
    size = re.match(r"^\s*(\d+)\s*x\s*(\d+)\s*$", str(pairs.get("Size") or ""))
    if size:
        info["width"] = int(size.group(1))
        info["height"] = int(size.group(2))
    return {
        key: value for key, value in info.items()
        if value is not None and (value != "" or key == "negative")
    }


def pairs_of(line):
    pairs = {}
    for part in str(line).split(","):
        key, sep, value = part.partition(":")
        if sep:
            pairs[key.strip()] = value.strip().strip('"')
    return pairs


# ComfyUI -----------------------------------------------------------------


def from_comfy(value):
    """Parse a ComfyUI API graph, or the UI ``workflow`` graph as a fallback."""
    try:
        graph = json.loads(value)
    except (TypeError, ValueError):
        return {}
    if not isinstance(graph, dict):
        return {}
    if isinstance(graph.get("nodes"), list):
        return from_workflow(graph)
    return from_api(graph)


def object_fields(value):
    """外部节点字段不是对象时，按缺失处理，避免影响原图交付。"""
    return value if isinstance(value, dict) else {}


def list_fields(value):
    return value if isinstance(value, list) else []


def from_api(graph):
    nodes = {
        str(key): node
        for key, node in object_fields(graph).items()
        if isinstance(node, dict) and isinstance(node.get("class_type"), str)
    }
    sampler = next(
        (node for node in nodes.values() if "ksampler" in node["class_type"].lower()),
        None,
    )
    if sampler is None:
        return {}
    inputs = object_fields(sampler.get("inputs"))
    if not inputs:
        return {}
    info = {
        "source": "comfy",
        "prompt": linked_text(nodes, inputs.get("positive")),
        "negative": linked_text(nodes, inputs.get("negative")),
        "steps": to_int(inputs.get("steps")),
        "scale": to_number(inputs.get("cfg")),
        "seed": to_int(inputs.get("seed", inputs.get("noise_seed"))),
        "sampler": to_text(inputs.get("sampler_name")),
        "noise_schedule": to_text(inputs.get("scheduler")),
    }
    latent = linked_node(nodes, inputs.get("latent_image"))
    if latent:
        dimensions = object_fields(latent.get("inputs"))
        info["width"] = to_int(dimensions.get("width", latent.get("width")))
        info["height"] = to_int(dimensions.get("height", latent.get("height")))
    model = model_name(nodes)
    if model:
        info["model"] = model
    return {
        key: value for key, value in info.items()
        if value is not None and (value != "" or key == "negative")
    }


def from_workflow(graph):
    nodes = {
        str(node.get("id")): node
        for node in list_fields(graph.get("nodes"))
        if isinstance(node, dict) and node.get("id") is not None
    }
    sampler = next(
        (node for node in nodes.values() if "ksampler" in str(node.get("type", "")).lower()),
        None,
    )
    if sampler is None:
        return {}
    info = {"source": "comfy"}
    values = list_fields(sampler.get("widgets_values"))
    if len(values) >= 6:
        info["seed"] = to_int(values[0])
        info["steps"] = to_int(values[2])
        info["scale"] = to_number(values[3])
        info["sampler"] = to_text(values[4])
        info["noise_schedule"] = to_text(values[5])
    links = {}
    for link in list_fields(graph.get("links")):
        if (isinstance(link, list) and len(link) >= 3
                and isinstance(link[0], (str, int)) and isinstance(link[1], (str, int))):
            links[str(link[0])] = str(link[1])
    for slot in list_fields(sampler.get("inputs")):
        if not isinstance(slot, dict):
            continue
        link_ids = list_fields(slot.get("links"))
        if not link_ids and slot.get("link") is not None:
            link_ids = [slot["link"]]
        for link_id in link_ids:
            if not isinstance(link_id, (str, int)):
                continue
            source = links.get(str(link_id))
            text = workflow_text(nodes, source) if source is not None else None
            if text is None:
                continue
            if slot.get("name") == "positive":
                info["prompt"] = text
            elif slot.get("name") == "negative":
                info["negative"] = text
    for node in nodes.values():
        kind = str(node.get("type", "")).lower()
        values = list_fields(node.get("widgets_values"))
        if "emptylatentimage" in kind and len(values) >= 2:
            info["width"] = to_int(values[0])
            info["height"] = to_int(values[1])
        if "checkpointloader" in kind and values and isinstance(values[0], str):
            info["model"] = values[0]
    return {
        key: value for key, value in info.items()
        if value is not None and (value != "" or key == "negative")
    }


def linked_node(nodes, link):
    if isinstance(link, list) and link and isinstance(link[0], (str, int)):
        return nodes.get(str(link[0]))
    return None


def linked_text(nodes, link, depth=0):
    node = linked_node(nodes, link)
    if node is None or depth > 4:
        return None
    inputs = object_fields(node.get("inputs"))
    text = inputs.get("text")
    if isinstance(text, str):
        return text.strip()
    for key in ("conditioning", "conditioning_1", "positive", "negative", "clip"):
        found = linked_text(nodes, inputs.get(key), depth + 1)
        if found is not None:
            return found
    return None


def workflow_text(nodes, identity):
    node = nodes.get(identity)
    if node is None:
        return None
    values = list_fields(node.get("widgets_values"))
    if values and isinstance(values[0], str):
        return values[0].strip()
    return None


def model_name(nodes):
    for node in nodes.values():
        kind = node["class_type"].lower()
        inputs = object_fields(node.get("inputs"))
        if "checkpointloader" in kind or kind == "unetloader":
            for key in ("ckpt_name", "unet_name"):
                name = to_text(inputs.get(key))
                if name:
                    return name
    return ""


# EXIF --------------------------------------------------------------------


def jpeg_exif(data):
    offset = 2
    while offset + 4 <= len(data):
        if data[offset] != 0xFF:
            return b""
        marker = data[offset + 1]
        if marker in (0xFF, 0x01, 0xD8) or 0xD0 <= marker <= 0xD7:
            offset += 1 if marker == 0xFF else 2
            continue
        if marker in (0xDA, 0xD9):
            return b""
        length = struct.unpack(">H", data[offset + 2 : offset + 4])[0]
        if length < 2:
            return b""
        body = data[offset + 4 : offset + 2 + length]
        if marker == 0xE1 and body.startswith(b"Exif\x00\x00"):
            return body[6:]
        offset += 2 + length
    return b""


def webp_exif(data):
    offset = 12
    while offset + 8 <= len(data):
        kind = data[offset : offset + 4]
        length = struct.unpack("<I", data[offset + 4 : offset + 8])[0]
        body = data[offset + 8 : offset + 8 + length]
        if kind == b"EXIF":
            return body[6:] if body.startswith(b"Exif\x00\x00") else body
        offset += 8 + length + (length & 1)
    return b""


def from_exif(tiff):
    comment = user_comment(exif_tag(tiff, EXIF_USER_COMMENT))
    if not comment.strip():
        return {}
    if comment.lstrip().startswith("{"):
        info = from_nai_json(comment)
        if info:
            return info
        info = from_comfy(comment)
        if info:
            return info
    if "Negative prompt:" in comment or comment.lstrip().startswith("Steps:"):
        info = from_a1111(comment)
        if info:
            return info
    return {"source": "other", "prompt": comment.strip()}


def exif_tag(tiff, tag):
    if len(tiff) < 8:
        return b""
    order = ">" if tiff[:2] == b"MM" else "<"
    offset = struct.unpack(order + "I", tiff[4:8])[0]
    return walk_ifd(tiff, order, offset, tag, 0)


def walk_ifd(tiff, order, offset, tag, depth):
    if depth > 4 or offset < 8 or offset + 2 > len(tiff):
        return b""
    count = struct.unpack(order + "H", tiff[offset : offset + 2])[0]
    for index in range(count):
        entry = offset + 2 + index * 12
        if entry + 12 > len(tiff):
            return b""
        found, kind, amount = struct.unpack(order + "HHI", tiff[entry : entry + 8])
        if found == tag:
            return entry_value(tiff, order, entry, kind, amount)
        if found == EXIF_SUB_IFD:
            pointer = struct.unpack(order + "I", tiff[entry + 8 : entry + 12])[0]
            value = walk_ifd(tiff, order, pointer, tag, depth + 1)
            if value:
                return value
    return b""


def entry_value(tiff, order, entry, kind, amount):
    size = TYPE_SIZE.get(kind, 1) * amount
    if size <= 4:
        return tiff[entry + 8 : entry + 8 + size]
    offset = struct.unpack(order + "I", tiff[entry + 8 : entry + 12])[0]
    return tiff[offset : offset + size]


def user_comment(raw):
    if not raw:
        return ""
    prefix, body = raw[:8], raw[8:]
    if prefix == b"UNICODE\x00":
        return decode_unicode(body)
    if prefix in (b"ASCII\x00\x00\x00", b"JIS\x00\x00\x00\x00\x00"):
        return utf8(body).strip("\x00 ")
    return utf8(raw).strip("\x00 ")


def decode_unicode(body):
    """有 BOM 时按标记解码；无 BOM 沿用明确的大端约定。"""
    if not body or len(body) % 2:
        return ""
    while body.endswith(b"\x00\x00"):
        body = body[:-2]
    if not body:
        return ""
    codec = "utf-16" if body.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-16-be"
    try:
        return body.decode(codec).strip()
    except UnicodeError:
        return ""


# Small helpers -----------------------------------------------------------


def v4_caption(value):
    """Read the V4/V5 caption block NovelAI writes beside the legacy fields.

    Relays often copy the request into ``v4_prompt``/``v4_negative_prompt``
    while leaving the top-level ``prompt``/``uc`` empty, so the gallery has to
    look in both places. Character captions are appended after the base scene,
    which matches how the request was written.
    """
    if not isinstance(value, dict):
        return ""
    caption = value.get("caption")
    if not isinstance(caption, dict):
        return ""
    parts = [to_text(caption.get("base_caption"))]
    characters = caption.get("char_captions")
    if isinstance(characters, list):
        for entry in characters:
            if isinstance(entry, dict):
                parts.append(to_text(entry.get("char_caption")))
    return " ".join(part for part in parts if part).strip()


def from_nai_json(value):
    try:
        data = json.loads(value)
    except (TypeError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    info = {
        "source": "nai",
        "prompt": to_text(data.get("prompt")) or v4_caption(data.get("v4_prompt")),
    }
    structured_negative = v4_caption(data.get("v4_negative_prompt"))
    # 明确请求字段保留空值；旧字段为空时仍可读取实际的角色载体。
    if isinstance(data.get("negative_prompt"), str):
        info["negative"] = to_text(data["negative_prompt"])
    elif isinstance(data.get("uc"), str):
        info["negative"] = to_text(data["uc"]) or structured_negative
    elif isinstance(data.get("v4_negative_prompt"), dict):
        caption = object_fields(data["v4_negative_prompt"].get("caption"))
        if isinstance(caption.get("base_caption"), str) or isinstance(caption.get("char_captions"), list):
            info["negative"] = structured_negative
    for key in ("steps", "seed", "width", "height"):
        if key in data:
            info[key] = to_int(data[key])
    if "scale" in data:
        info["scale"] = to_number(data["scale"])
    for key in ("smea", "smea_dyn"):
        if key in data:
            info[key] = to_flag(data[key])
    for key in ("sampler", "noise_schedule", "model"):
        if to_text(data.get(key)):
            info[key] = to_text(data[key])
    if isinstance(data.get("tag_hint_uc_preset"), str):
        info["uc_preset"] = to_text(data["tag_hint_uc_preset"])
    if not info["prompt"]:
        info.pop("prompt")
    return {key: value for key, value in info.items() if value is not None}


def inflate_bytes(data, limit=MAX_TEXT):
    """限制实际展开字节；拒绝截断、尾随流和超过预算的正文。"""
    try:
        machine = zlib.decompressobj()
        text = machine.decompress(bytes(data), limit + 1)
    except zlib.error:
        return None
    if len(text) > limit or machine.unconsumed_tail or machine.unused_data or not machine.eof:
        return None
    return text


def inflate(data):
    text = inflate_bytes(data)
    return utf8(text) if text is not None else ""


def latin(data):
    return bytes(data).decode("latin-1", "replace")


def utf8(data):
    return bytes(data).decode("utf-8", "replace")


def to_text(value):
    return value.strip() if isinstance(value, str) else ""


def to_int(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


def to_number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def to_flag(value):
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


def plain_number(value):
    return int(value) if isinstance(value, float) and value.is_integer() else value


def clip(value, limit=None):
    text = " ".join(str(value).split())
    if limit is None:
        return text
    return text if len(text) <= limit else text[:limit] + "…"
