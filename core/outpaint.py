"""扩图的几何计算：往边上长画布、出蒙版、把生成结果收好。

扩图只搬像素：在 64 像素网格上把画布朝指定方向放大，扩展区留透明，
原图原样贴在偏移位置上；同时给出一张黑底白框的蒙版，白色是要生成的
扩展区、黑色是要保留的原图区。生成图按画布尺寸收好，整张返回，不裁
回原尺寸。

几何规则照 Aaalice 的 inpaint_outpaint_utils.dart 移植：那边用像素边距
（OutpaintEdges）描述四边，画布尺寸只加不减地补到 64 的倍数，扩展区
填成完全透明（_createExpandedSource），蒙版黑底白框（_createExpandedMask）。
这里把像素边距换成“占对应边长的百分比”，并按插件约定把上限收到原图
最长边 2048、画布 3 百万像素（上游只卡单边 4096）。除了 Pillow 没有
别的依赖，函数都是纯函数。
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

from PIL import Image, ImageOps

__all__ = [
    "DIRECTIONS",
    "DEFAULT_PERCENT",
    "DIMENSION_STEP",
    "MAX_CANVAS_AREA_PIXELS",
    "MAX_SOURCE_EDGE",
    "Frame",
    "compose",
    "describe",
    "plan",
    "prepare",
    "restore",
]

# NovelAI 认的 64 像素尺寸网格、画布面积上限与原图最大边长。
DIMENSION_STEP = 64
MAX_CANVAS_AREA_PIXELS = 3 * 1024 * 1024
MAX_SOURCE_EDGE = 2048
# 扩图百分比：默认四周各扩四分之一，最少 1%，最多扩出一倍边长。
DEFAULT_PERCENT = 25
MIN_PERCENT = 1
MAX_PERCENT = 100
DIRECTIONS = ("all", "left", "right", "up", "down")

# 方向在回复里怎么说。
DIRECTION_WORDS = {
    "all": "四周",
    "left": "向左",
    "right": "向右",
    "up": "向上",
    "down": "向下",
}


@dataclass(frozen=True)
class Frame:
    """一次扩图的画布几何。

    left/top 是原图在新画布里的左上角偏移，right/bottom 是原图右下角到
    画布右下角的距离，所以 width = 原图宽 + left + right。width/height
    都是 64 的倍数；percent 是这次实际采用的百分比（可能因 3 百万像素
    上限被调小），四边偏移里含对齐 64 补出来的零头。
    """

    left: int
    top: int
    right: int
    bottom: int
    width: int
    height: int
    direction: str
    percent: int

    @property
    def source_width(self) -> int:
        """原图宽度：画布宽度减掉左右两侧的扩展区。"""
        return self.width - self.left - self.right

    @property
    def source_height(self) -> int:
        """原图高度：画布高度减掉上下两侧的扩展区。"""
        return self.height - self.top - self.bottom


def plan(
    source_size: tuple[int, int],
    *,
    direction: str = "all",
    percent: int = DEFAULT_PERCENT,
) -> Frame:
    """算出往哪个方向扩、扩多少、画布该多大。

    source_size 是原图宽高，最长边不超过 2048；direction 只认 all、left、
    right、up、down；percent 是扩展区占对应边长的百分比，按 1~100 夹住。
    画布只加不减地对齐到 64 的倍数，补出来的零头加在扩出去的那一边
    （四周扩时补到右边和下边，与上游的默认对齐方向一致）。百分比先按
    1~100 夹，再按 3 百万像素上限往下压，压到 1% 还装不下就报错。
    """
    width, height = _resolve_source_size(source_size)
    side = _resolve_direction(direction)
    wanted = _clamp_percent(percent)
    for attempt in range(wanted, 0, -1):
        frame = _frame_for(width, height, side, attempt)
        if frame.width * frame.height <= MAX_CANVAS_AREA_PIXELS:
            return frame
    raise ValueError(
        f"原图 {width}x{height} 太大，扩出来的画布装不进 3 百万像素，先把原图缩小再扩"
    )


def prepare(source: bytes, frame: Frame) -> tuple[bytes, bytes]:
    """按扩图方案铺出新画布，返回 (画布 PNG, 蒙版 PNG)。

    扩展区照上游 Aaalice 的做法填成完全透明（RGBA 全 0），原图原样贴到
    (left, top)，不做镜像也不做拉伸。蒙版是黑底白框的灰度图：白色是要
    生成的扩展区，黑色是要保留的原图区，可以直接当 infill 蒙版用。
    画布一直是 64 的倍数，扩展区里也包含对齐补出来的那几像素。
    """
    _check_frame(frame)
    image = _decode_image(source, "底图无法解码")
    if image.size != (frame.source_width, frame.source_height):
        raise ValueError(
            f"底图是 {image.width}x{image.height}，和扩图方案要的 "
            f"{frame.source_width}x{frame.source_height} 对不上，请重新规划"
        )
    canvas = Image.new("RGBA", (frame.width, frame.height), (0, 0, 0, 0))
    canvas.paste(image.convert("RGBA"), (frame.left, frame.top))
    mask = Image.new("L", (frame.width, frame.height), 255)
    mask.paste(0, (frame.left, frame.top, frame.left + image.width, frame.top + image.height))
    return _encode_png(canvas), _encode_png(mask)


def compose(generated: bytes, frame: Frame) -> bytes:
    """把生成图收成画布尺寸的 PNG，整张返回。

    生成图尺寸和画布对不上时先按 Lanczos 缩到画布尺寸，再原样返回整张
    画布；不裁回原图大小，因为扩出去的部分本来就要留着。
    """
    _check_frame(frame)
    image = _decode_image(generated, "生成图无法解码")
    if image.size != (frame.width, frame.height):
        image = image.resize((frame.width, frame.height), Image.Resampling.LANCZOS)
    return _encode_png(_keep_alpha(image))


def restore(source: bytes, generated: bytes, frame: Frame) -> bytes:
    """把原图像素按原样贴回生成图，只有扩出去的透明区用生成结果。

    重画接口通常会把蒙版外的像素原样保留，但压缩与中转处理都可能动到
    几个像素；这里再贴一次，保证原图区域和扩图前完全一致。
    """
    _check_frame(frame)
    picture = _decode_image(generated, "生成图无法解码")
    if picture.size != (frame.width, frame.height):
        picture = picture.resize((frame.width, frame.height), Image.Resampling.LANCZOS)
    original = _decode_image(source, "底图无法解码")
    if original.size != (frame.source_width, frame.source_height):
        raise ValueError(
            f"底图是 {original.width}x{original.height}，和扩图方案要的 "
            f"{frame.source_width}x{frame.source_height} 对不上，请重新规划"
        )
    picture = _keep_alpha(picture)
    picture.paste(original.convert("RGBA"), (frame.left, frame.top))
    return _encode_png(picture)


def describe(frame: Frame) -> str:
    """一句话说明这次扩图往哪儿扩了多少，工具回复可以直接用。"""
    _check_frame(frame)
    if frame.direction == "all":
        opening = f"四周各扩了 {frame.percent}%"
    else:
        opening = f"{DIRECTION_WORDS[frame.direction]}扩了 {frame.percent}%"
    text = (
        f"{opening}，画布从 {frame.source_width}x{frame.source_height} "
        f"变成 {frame.width}x{frame.height}"
    )
    extra = _grid_extra(frame)
    if extra:
        text += f"（对齐 64 又补了 {extra} 像素）"
    return text


def _frame_for(width: int, height: int, direction: str, percent: int) -> Frame:
    """按百分比铺出四边偏移，再把画布向上补到 64 的倍数。"""
    across = _edge_pixels(width, percent)
    down = _edge_pixels(height, percent)
    left = across if direction in ("all", "left") else 0
    right = across if direction in ("all", "right") else 0
    top = down if direction in ("all", "up") else 0
    bottom = down if direction in ("all", "down") else 0
    canvas_width = _snap_up(width + left + right)
    canvas_height = _snap_up(height + top + bottom)
    extra_width = canvas_width - (width + left + right)
    extra_height = canvas_height - (height + top + bottom)
    # 零头补在扩出去的那一边，没扩的那条边保持贴住原图边缘。
    if direction == "left":
        left += extra_width
    else:
        right += extra_width
    if direction == "up":
        top += extra_height
    else:
        bottom += extra_height
    return Frame(
        left=left,
        top=top,
        right=right,
        bottom=bottom,
        width=canvas_width,
        height=canvas_height,
        direction=direction,
        percent=percent,
    )


def _grid_extra(frame: Frame) -> int:
    """对齐 64 时多补出来的像素数；没补就是 0（手搓方案算出负数也按 0 算）。"""
    across = _edge_pixels(frame.source_width, frame.percent)
    down = _edge_pixels(frame.source_height, frame.percent)
    left = across if frame.direction in ("all", "left") else 0
    right = across if frame.direction in ("all", "right") else 0
    top = down if frame.direction in ("all", "up") else 0
    bottom = down if frame.direction in ("all", "down") else 0
    total = (
        (frame.left - left)
        + (frame.right - right)
        + (frame.top - top)
        + (frame.bottom - bottom)
    )
    return max(0, total)


def _edge_pixels(edge: int, percent: int) -> int:
    """扩展区占这条边的像素数，按边长乘百分比四舍五入。"""
    return _round_half_away(edge * percent / 100)


def _snap_up(value: int) -> int:
    """向上补到 64 的倍数；已经是倍数时原样返回。"""
    return ((value + DIMENSION_STEP - 1) // DIMENSION_STEP) * DIMENSION_STEP


def _resolve_source_size(source_size) -> tuple[int, int]:
    """校验原图宽高：两个正整数，最长边不超过 2048。"""
    try:
        width, height = source_size
    except (TypeError, ValueError):
        raise ValueError("原图尺寸无效") from None
    for value in (width, height):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("原图尺寸无效")
    longest = max(width, height)
    if longest > MAX_SOURCE_EDGE:
        raise ValueError(
            f"原图最长边不能超过 {MAX_SOURCE_EDGE} 像素，现在是 {longest}，先把原图缩小再扩"
        )
    return width, height


def _resolve_direction(direction) -> str:
    """把方向读成五个小写词之一；认不出来时报中文错误。"""
    if not isinstance(direction, str) or direction.strip().lower() not in DIRECTIONS:
        raise ValueError("扩图方向只有 all、left、right、up、down")
    return direction.strip().lower()


def _clamp_percent(percent) -> int:
    """把百分比读成 1~100 的整数；小数四舍五入，超出范围按上下限夹住。"""
    if isinstance(percent, bool):
        raise ValueError("扩图百分比必须是数字")
    try:
        number = float(percent)
    except (TypeError, ValueError):
        raise ValueError("扩图百分比必须是数字") from None
    if not math.isfinite(number):
        raise ValueError("扩图百分比必须是数字")
    return min(MAX_PERCENT, max(MIN_PERCENT, int(_round_half_away(number))))


def _check_frame(frame: Frame) -> None:
    """检查扩图方案本身：字段都是非负整数、画布 64 对齐且不超过 3 百万像素。"""
    if not isinstance(frame, Frame):
        raise ValueError("扩图方案无效")
    edges = (frame.left, frame.top, frame.right, frame.bottom, frame.width, frame.height)
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in edges):
        raise ValueError("扩图方案的偏移和尺寸必须是非负整数")
    if (
        frame.width < DIMENSION_STEP
        or frame.height < DIMENSION_STEP
        or frame.width % DIMENSION_STEP
        or frame.height % DIMENSION_STEP
    ):
        raise ValueError("扩图方案的画布尺寸要按 64 对齐")
    if frame.width * frame.height > MAX_CANVAS_AREA_PIXELS:
        raise ValueError(
            f"扩出来的画布不能超过 3 百万像素，现在是 {frame.width}x{frame.height}"
        )
    if frame.source_width <= 0 or frame.source_height <= 0:
        raise ValueError("扩图方案的画布装不下原图")
    longest = max(frame.source_width, frame.source_height)
    if longest > MAX_SOURCE_EDGE:
        raise ValueError(
            f"原图最长边不能超过 {MAX_SOURCE_EDGE} 像素，现在是 {longest}，先把原图缩小再扩"
        )
    if frame.direction not in DIRECTIONS:
        raise ValueError("扩图方向只有 all、left、right、up、down")
    if (
        isinstance(frame.percent, bool)
        or not isinstance(frame.percent, int)
        or not MIN_PERCENT <= frame.percent <= MAX_PERCENT
    ):
        raise ValueError(f"扩图百分比要在 {MIN_PERCENT}~{MAX_PERCENT} 之间")


def _round_half_away(value: float) -> int:
    """Dart 的 double.round()：.5 一律往远离零的方向取整。"""
    if value >= 0:
        return math.floor(value + 0.5)
    return math.ceil(value - 0.5)


def _keep_alpha(image: Image.Image) -> Image.Image:
    """输出前统一颜色模式：有透明就留 RGBA，没有就转 RGB。"""
    if image.mode in ("RGB", "RGBA"):
        return image
    if "A" in image.getbands() or "transparency" in image.info:
        return image.convert("RGBA")
    return image.convert("RGB")


def _decode_image(data: bytes, message: str) -> Image.Image:
    """解码一张图；空字节和坏字节都换成调用方给的中文错误。"""
    if not isinstance(data, (bytes, bytearray, memoryview)) or not data:
        raise ValueError(message)
    try:
        with Image.open(io.BytesIO(bytes(data))) as image:
            image.load()
            decoded = ImageOps.exif_transpose(image)
            decoded.load()
    except Exception:
        raise ValueError(message) from None
    return decoded


def _encode_png(image: Image.Image) -> bytes:
    """存成 PNG；画布、蒙版和生成图都走这一条路。"""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
