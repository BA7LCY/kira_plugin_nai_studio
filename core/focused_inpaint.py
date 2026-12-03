"""聚焦重绘的取景与回贴。

局部重画只把蒙版周围的一小块交给模型：以蒙版非零像素的外接框为中心，
四周留出可调的上下文（默认 96 像素），按 NovelAI 的 64 像素网格把请求
放大到约 1 百万像素；裁出来超过 3 百万像素时先等比收缩选区，避免请求
过大。生成结果再按蒙版（向内侧羽化）贴回整幅原图。

几何规则照 Aaalice 的 focused_inpaint_utils.dart 移植；这里只做尺寸和
像素搬运，不负责请求、存储或宿主接口，除 Pillow 外没有依赖。
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

from PIL import Image, ImageChops, ImageFilter, ImageOps

__all__ = ["Focus", "clamp_padding", "compose", "describe", "plan", "prepare"]

# NovelAI 认的 64 像素尺寸网格与面积上限。
DIMENSION_STEP = 64
FOCUSED_TARGET_AREA_PIXELS = 1048576
MAX_REQUEST_AREA_PIXELS = 3145728
# 上下文留白：官网滑条只到 96，这里允许手填到 192；再小模型缺少参照。
DEFAULT_CONTEXT_PADDING = 96
MIN_CONTEXT_PADDING = 32
MAX_CONTEXT_PADDING = 192
# 回贴时在蒙版内侧过渡的像素宽度；蒙版之外保持原像素不动。
FEATHER_PIXELS = 4


@dataclass(frozen=True)
class Focus:
    """一次聚焦重绘的裁剪窗口与请求尺寸。

    left/top/right/bottom 是原图像素坐标，right/bottom 为开区间；
    width/height 是送模型的请求宽高，都是 64 的倍数；scale 是按面积算出
    的理想放大倍数（只有放大档才大于 1），enlarged 表示用的是放大档。
    """

    left: int
    top: int
    right: int
    bottom: int
    width: int
    height: int
    scale: float
    enlarged: bool

    @property
    def crop_width(self) -> int:
        """取景框在原图上的宽度。"""
        return self.right - self.left

    @property
    def crop_height(self) -> int:
        """取景框在原图上的高度。"""
        return self.bottom - self.top


def clamp_padding(value) -> int:
    """把上下文留白夹到 32~192 像素；小数四舍五入，非法值报中文错误。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("上下文留白必须是数字") from None
    if not math.isfinite(number):
        raise ValueError("上下文留白必须是有限数字")
    number = min(float(MAX_CONTEXT_PADDING), max(float(MIN_CONTEXT_PADDING), number))
    return int(_round_half_away(number))


def plan(
    source_size: tuple[int, int],
    mask: Image.Image,
    *,
    padding: int = DEFAULT_CONTEXT_PADDING,
    area_limit: int = MAX_REQUEST_AREA_PIXELS,
) -> Focus:
    """算出聚焦重绘该从哪里裁、按多大送模型。

    source_size 是原图宽高，mask 必须与它同尺寸，蒙版非零像素决定选区。
    选区留白后超过面积上限时会等比缩小选区（仍罩住蒙版中心）再重新
    留白，保证请求面积不超上限。area_limit 默认 3MP；连接开了单张费用
    限制时传 1MP，免得接口那边再缩尺寸导致蒙版对不上。
    """
    width, height = _resolve_source_size(source_size)
    limit = _resolve_area_limit(area_limit)
    if not isinstance(mask, Image.Image):
        raise ValueError("蒙版无法读取")
    if mask.size != (width, height):
        raise ValueError("蒙版尺寸与底图不一致")
    return _plan_binary((width, height), _mask_layers(mask), clamp_padding(padding), limit)


def prepare(
    source: bytes,
    mask: Image.Image,
    *,
    padding: int = DEFAULT_CONTEXT_PADDING,
    area_limit: int = MAX_REQUEST_AREA_PIXELS,
) -> tuple[bytes, bytes, Focus]:
    """按聚焦区裁图并缩放，返回请求用的原图、蒙版与 Focus。

    原图按 Lanczos 缩放到请求宽高；蒙版缩放到同一宽高后按大于 127 二值化。
    原图或蒙版解不开、尺寸对不上、蒙版里没有像素时都报中文 ValueError。
    """
    limit = _resolve_area_limit(area_limit)
    if not isinstance(mask, Image.Image):
        raise ValueError("蒙版无法读取")
    image = _decode_source(source)
    if mask.size != image.size:
        raise ValueError("蒙版尺寸与底图不一致")
    binary = _mask_layers(mask)
    focus = _plan_binary(image.size, binary, clamp_padding(padding), limit)
    box = (focus.left, focus.top, focus.right, focus.bottom)
    cropped = image.crop(box).resize((focus.width, focus.height), Image.Resampling.LANCZOS)
    shaped = (
        binary.crop(box)
        .resize((focus.width, focus.height), Image.Resampling.LANCZOS)
        .point(_binarize)
    )
    if shaped.getbbox() is None:
        raise ValueError("蒙版缩放后没有剩下要重画的区域")
    return _encode_png(cropped), _encode_png(shaped), focus


def compose(source: bytes, generated: bytes, mask: Image.Image, focus: Focus) -> bytes:
    """把生成图按蒙版贴回原图，返回整幅原图尺寸的 PNG。

    只替换蒙版选中的像素，蒙版之外保持原样；边缘向蒙版内侧羽化
    FEATHER_PIXELS 像素，避免生成图与底图之间出现硬边。
    """
    if not isinstance(focus, Focus):
        raise ValueError("聚焦重绘的裁剪信息无效")
    if not isinstance(mask, Image.Image):
        raise ValueError("蒙版无法读取")
    base = _decode_source(source)
    if mask.size != base.size:
        raise ValueError("蒙版尺寸与底图不一致")
    if not (
        0 <= focus.left < focus.right <= base.width and 0 <= focus.top < focus.bottom <= base.height
    ):
        raise ValueError("聚焦重绘的裁剪区超出底图")
    if focus.width <= 0 or focus.height <= 0:
        raise ValueError("聚焦重绘的请求尺寸无效")
    size = (focus.right - focus.left, focus.bottom - focus.top)
    patch = _decode_image(generated, "生成图无法解码")
    patch = patch.convert(base.mode).resize(size, Image.Resampling.LANCZOS)
    hard = (
        _mask_layers(mask)
        .crop((focus.left, focus.top, focus.right, focus.bottom))
        .resize(size, Image.Resampling.LANCZOS)
        .point(_binarize)
    )
    if hard.getbbox() is None:
        raise ValueError("蒙版里没有要重画的区域")
    soft = ImageChops.multiply(hard.filter(ImageFilter.GaussianBlur(FEATHER_PIXELS)), hard)
    merged = base.copy()
    merged.paste(patch, (focus.left, focus.top), soft)
    return _encode_png(merged)


def describe(focus: Focus) -> str:
    """一句话说明这次从哪儿裁、按多大重画。"""
    if not isinstance(focus, Focus):
        raise ValueError("聚焦重绘的裁剪信息无效")
    if focus.enlarged:
        tone = f"，放大约 {focus.scale:.1f} 倍"
    else:
        tone = "，保持原尺寸"
    return (
        f"从原图 ({focus.left}, {focus.top}) 处裁出 "
        f"{focus.crop_width}x{focus.crop_height}，"
        f"按 {focus.width}x{focus.height} 重画{tone}"
    )


def _plan_binary(
    source_size: tuple[int, int],
    binary: Image.Image,
    padding: int,
    area_limit: int = MAX_REQUEST_AREA_PIXELS,
) -> Focus:
    """在已经读成 L 的蒙版上做完整几何计算。"""
    source_width, source_height = source_size
    box = binary.getbbox()
    if box is None:
        raise ValueError("蒙版里没有要重画的区域")
    original = _Crop(box[0], box[1], box[2] - box[0], box[3] - box[1])
    focused = original
    if _resolve_crop(source_width, source_height, original, padding).area > area_limit:
        selection = _constrain_selection_rect(
            (
                float(original.x),
                float(original.y),
                float(original.x + original.width),
                float(original.y + original.height),
            ),
            source_width,
            source_height,
            padding,
            area_limit,
        )
        shrunk = _resolve_selection_bounds(selection, source_width, source_height)
        if shrunk is not None:
            focused = shrunk
    context = _resolve_crop(source_width, source_height, focused, padding)
    # 收缩只用选区中心，取景框必须仍罩住原蒙版中心。
    context = _keep_point(
        context,
        original.x + original.width / 2,
        original.y + original.height / 2,
        source_width,
        source_height,
    )
    request_width, request_height, scale, enlarged = _resolve_target_size(
        context.width, context.height, area_limit
    )
    return Focus(
        left=context.x,
        top=context.y,
        right=context.x + context.width,
        bottom=context.y + context.height,
        width=request_width,
        height=request_height,
        scale=scale,
        enlarged=enlarged,
    )


@dataclass(frozen=True)
class _Crop:
    """左闭右开的像素矩形。"""

    x: int
    y: int
    width: int
    height: int

    @property
    def area(self) -> int:
        return self.width * self.height


def _resolve_source_size(source_size) -> tuple[int, int]:
    """校验调用方给的宽高；只接受两个正整数。"""
    try:
        width, height = source_size
    except (TypeError, ValueError):
        raise ValueError("底图尺寸无效") from None
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width <= 0
        or height <= 0
    ):
        raise ValueError("底图尺寸无效")
    return width, height


def _mask_layers(mask: Image.Image) -> Image.Image:
    """把各种模式的蒙版读成 L 亮度图，透明区域视为没有选中。"""
    if mask.mode == "L":
        return mask
    if mask.mode in ("1", "LA", "P", "RGB", "RGBA"):
        rgba = mask.convert("RGBA")
        board = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        return Image.alpha_composite(board, rgba).convert("L")
    return mask.convert("L")


def _binarize(value: int) -> int:
    """蒙版二值化：大于 127 记为选中。"""
    return 255 if value > 127 else 0


def _round_half_away(value: float) -> int:
    """Dart 的 double.round()：.5 一律向远离零的方向取整。"""
    if value >= 0:
        return math.floor(value + 0.5)
    return math.ceil(value - 0.5)


def _resolve_selection_bounds(
    rect: tuple[float, float, float, float], source_width: int, source_height: int
) -> _Crop | None:
    """把矩形夹进画布并取整到像素；宽或高归零时返回 None。"""
    left = min(max(rect[0], 0.0), float(source_width))
    top = min(max(rect[1], 0.0), float(source_height))
    right = min(max(rect[2], left), float(source_width))
    bottom = min(max(rect[3], top), float(source_height))
    width = _round_half_away(right - left)
    height = _round_half_away(bottom - top)
    if width <= 0 or height <= 0:
        return None
    return _Crop(math.floor(left), math.floor(top), width, height)


def _resolve_crop(source_width: int, source_height: int, bounds: _Crop, padding: int) -> _Crop:
    """围绕选区中心加上上下文，再夹进画布。"""
    return _expand_and_clamp(
        bounds.x + bounds.width / 2,
        bounds.y + bounds.height / 2,
        bounds.width + padding * 2,
        bounds.height + padding * 2,
        source_width,
        source_height,
    )


def _expand_and_clamp(
    center_x: float,
    center_y: float,
    width: int,
    height: int,
    max_width: int,
    max_height: int,
) -> _Crop:
    """以中心点铺开指定宽高，并把窗口挪进画布。"""
    resolved_width = min(max_width, max(1, width))
    resolved_height = min(max_height, max(1, height))
    x = math.floor(center_x - resolved_width / 2)
    y = math.floor(center_y - resolved_height / 2)
    x = min(max(0, x), max_width - resolved_width)
    y = min(max(0, y), max_height - resolved_height)
    return _Crop(x, y, resolved_width, resolved_height)


def _keep_point(crop: _Crop, x: float, y: float, source_width: int, source_height: int) -> _Crop:
    """收缩后的取景框必须仍罩住给定点；个别舍入会让窗口偏出去，挪回来。"""
    left = crop.x
    top = crop.y
    if not (left <= x < left + crop.width):
        left = math.floor(x) if x < left else math.ceil(x) - crop.width + 1
        left = min(max(0, left), source_width - crop.width)
    if not (top <= y < top + crop.height):
        top = math.floor(y) if y < top else math.ceil(y) - crop.height + 1
        top = min(max(0, top), source_height - crop.height)
    if left == crop.x and top == crop.y:
        return crop
    return _Crop(left, top, crop.width, crop.height)


def _constrain_selection_rect(
    rect: tuple[float, float, float, float],
    source_width: int,
    source_height: int,
    padding: int,
    area_limit: int = MAX_REQUEST_AREA_PIXELS,
) -> tuple[float, float, float, float]:
    """二分找出加上留白后仍不超面积上限的最大选区。

    选区保持原中心与宽高比；48 次迭代足够让整数像素收敛，找不到可行比例
    时退回 3x3 的最小选区（它的留白面积远小于上限）。
    """
    left = min(max(rect[0], 0.0), float(source_width))
    top = min(max(rect[1], 0.0), float(source_height))
    right = min(max(rect[2], left), float(source_width))
    bottom = min(max(rect[3], top), float(source_height))
    center_x = (left + right) / 2
    center_y = (top + bottom) / 2
    width = right - left
    height = bottom - top
    best = _center_rect(center_x, center_y, 3.0, 3.0, source_width, source_height)

    def candidate(scale: float) -> tuple[float, float, float, float]:
        return _center_rect(
            center_x,
            center_y,
            width * scale,
            height * scale,
            source_width,
            source_height,
        )

    low = 0.0
    high = 1.0
    for _ in range(48):
        scale = (low + high) / 2
        bounds = _resolve_selection_bounds(candidate(scale), source_width, source_height)
        if bounds is None:
            low = scale
            continue
        crop_area = _resolve_crop(source_width, source_height, bounds, padding).area
        if crop_area <= area_limit:
            low = scale
            best = candidate(scale)
        else:
            high = scale
    return best


def _center_rect(
    center_x: float,
    center_y: float,
    width: float,
    height: float,
    source_width: int,
    source_height: int,
) -> tuple[float, float, float, float]:
    """以给定中心铺开矩形，并把四边夹进画布。"""
    half_width = width / 2
    half_height = height / 2
    return (
        min(max(center_x - half_width, 0.0), float(source_width)),
        min(max(center_y - half_height, 0.0), float(source_height)),
        min(max(center_x + half_width, 0.0), float(source_width)),
        min(max(center_y + half_height, 0.0), float(source_height)),
    )


def _resolve_target_size(
    crop_width: int,
    crop_height: int,
    area_limit: int = MAX_REQUEST_AREA_PIXELS,
) -> tuple[int, int, float, bool]:
    """按裁剪面积决定请求宽高：小图放大到约 1MP，大图保持并在网格上收紧。

    返回 (宽, 高, 理想缩放倍数, 是否放大)；宽高都是 64 的倍数且乘积不超过
    面积上限。放大档最多到 1MP，保持档的默认上限是 3MP；调用方给了更小
    的上限时按那个上限收。
    """
    crop_area = crop_width * crop_height
    enlarged = crop_area <= FOCUSED_TARGET_AREA_PIXELS
    scale = math.sqrt(FOCUSED_TARGET_AREA_PIXELS / crop_area) if enlarged else 1.0
    width = _floor_to_grid(math.floor(crop_width * scale))
    height = _floor_to_grid(math.floor(crop_height * scale))
    area_limit = min(area_limit, FOCUSED_TARGET_AREA_PIXELS) if enlarged else area_limit
    if width * height > area_limit:
        shrink = math.sqrt(area_limit / (width * height))
        width = _floor_to_grid(math.floor(width * shrink))
        height = _floor_to_grid(math.floor(height * shrink))
        # 短边已压到网格下限时等比缩放不够，只能继续收长边。
        if width * height > area_limit:
            if width >= height:
                width = _largest_grid_dimension_for_area(area_limit, height)
            else:
                height = _largest_grid_dimension_for_area(area_limit, width)
    return width, height, scale, enlarged


def _resolve_area_limit(value) -> int:
    """校验调用方给的面积上限：正整数，至少能放下一个 64 像素网格。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("聚焦重绘的面积上限无效")
    if value < DIMENSION_STEP * DIMENSION_STEP:
        raise ValueError("聚焦重绘的面积上限无效")
    return value


def _floor_to_grid(value: int) -> int:
    """向下取到 64 的倍数，最小 64。"""
    return max(DIMENSION_STEP, (value // DIMENSION_STEP) * DIMENSION_STEP)


def _largest_grid_dimension_for_area(area_limit: int, other_dimension: int) -> int:
    """在另一条边固定时，按面积上限求最长的 64 网格边。"""
    grid_units = area_limit // other_dimension // DIMENSION_STEP
    return max(DIMENSION_STEP, grid_units * DIMENSION_STEP)


def _decode_source(source: bytes) -> Image.Image:
    """解码底图并统一到能安全来回搬运的颜色模式。"""
    image = _decode_image(source, "底图无法解码")
    if image.mode in ("RGB", "RGBA", "L", "LA"):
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
    """存成 PNG；请求图和展示图都走这一条路。"""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
