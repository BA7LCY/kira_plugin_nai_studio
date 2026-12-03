"""Turn a hand-drawn mark into a NovelAI inpaint mask.

The marker may be any color: a palette family keeps one stroke together even
when it shades, and a fitted ellipse closes a circle that was drawn with a gap.
Detection runs on a downscaled copy; the mask is scaled back to the picture.
Nothing here needs anything beyond Pillow.
"""

from __future__ import annotations

import base64
import colorsys
import io
import math
from collections import deque
from dataclasses import dataclass

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

DETECT_SIDES = (1024, 640)
MIN_CONFIDENCE = 0.45
# A mark that covers a fifth of the picture is more likely scenery than a
# circle someone drew to point at something.
MAX_MARK_AREA = 0.35


@dataclass
class Mark:
    mask: Image.Image | None
    kind: str
    confidence: float
    reason: str = ""

    @property
    def found(self) -> bool:
        return self.mask is not None and self.confidence >= MIN_CONFIDENCE


def encode_mask(mask: Image.Image) -> bytes:
    """把找到的蒙版存下来，以后还能在同一块地方接着改。"""
    buffer = io.BytesIO()
    mask.convert("L").save(buffer, format="PNG")
    return buffer.getvalue()


def load_mask(data: bytes) -> Image.Image:
    """读回存下的蒙版；和 prepare 当时用的是同一张白色区域图。"""
    image = Image.open(io.BytesIO(data))
    image.load()
    return image.convert("L")


def from_mask(data: bytes, size: tuple[int, int]) -> Mark:
    """读取显式黑白蒙版，透明区域保留原图，不再猜圈或扩大选区。"""
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG":
                raise ValueError("蒙版素材要用黑白 PNG 图片")
            if image.size != size:
                raise ValueError(
                    f"蒙版尺寸 {image.width}x{image.height} 与原图 {size[0]}x{size[1]} 不一致，"
                    "请从这张原图重新画蒙版"
                )
            image.load()
            red, green, blue, alpha = image.convert("RGBA").split()
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("蒙版图片无法读取，请重新保存黑白 PNG") from exc
    if ImageChops.difference(red, green).getbbox() or ImageChops.difference(red, blue).getbbox():
        raise ValueError("蒙版素材要是黑白或灰度图片，不能把普通彩色图当蒙版")
    selected = ImageChops.multiply(red, alpha).point(lambda value: 255 if value > 127 else 0)
    if selected.getbbox() is None:
        raise ValueError("蒙版是空的，先画出要重画的区域再保存")
    return Mark(selected, "asset", 1.0, "使用已保存的画布蒙版")


def _open(data: bytes, *, keep_alpha: bool = False) -> Image.Image:
    """标记识别仍按RGB读取，贴回入口可保留透明度。"""
    image = Image.open(io.BytesIO(data))
    image.load()
    image = ImageOps.exif_transpose(image)
    mode = "RGBA" if keep_alpha and ("A" in image.getbands() or "transparency" in image.info) else "RGB"
    return image.convert(mode)


def _family(red, green, blue):
    """Bucket a palette color by hue, or by value for neutral colors.

    Two shades of the same marker color land in one bucket, which is what
    reconnects a stroke that the quantizer split into several entries.
    """
    hue, saturation, value = colorsys.rgb_to_hsv(red / 255, green / 255, blue / 255)
    if saturation < 0.18:
        return ("gray", min(3, int(value * 4)))
    return ("hue", min(11, int(hue * 12)))


def _family_masks(image: Image.Image):
    """Yield one binary mask per color family present in the picture."""
    quantized = image.quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    palette = quantized.getpalette() or []
    minimum = max(24, image.width * image.height // 400)
    groups: dict[tuple, list[int]] = {}
    for count, index in quantized.getcolors(maxcolors=1 << 20) or []:
        if count < minimum or index * 3 + 2 >= len(palette):
            continue
        color = palette[index * 3 : index * 3 + 3]
        groups.setdefault(_family(*color), []).append(index)
    for indices in groups.values():
        mask = None
        for index in indices:
            one = quantized.point(lambda value, wanted=index: 255 if value == wanted else 0)
            mask = one if mask is None else ImageChops.lighter(mask, one)
        if mask is not None:
            yield mask


def _components(mask: Image.Image):
    """Four-connected blobs with their bbox and pixel list."""
    width, height = mask.size
    data = mask.tobytes()
    seen = bytearray(width * height)
    for start in range(width * height):
        if not data[start] or seen[start]:
            continue
        queue = deque([start])
        seen[start] = 1
        points = []
        left = right = start % width
        top = bottom = start // width
        while queue:
            index = queue.popleft()
            x, y = index % width, index // width
            points.append((x, y))
            left, right = min(left, x), max(right, x)
            top, bottom = min(top, y), max(bottom, y)
            for near in (index - 1, index + 1, index - width, index + width):
                if near < 0 or near >= width * height or seen[near] or not data[near]:
                    continue
                # Do not let the first or last column wrap into the next row.
                if near == index - 1 and x == 0:
                    continue
                if near == index + 1 and x == width - 1:
                    continue
                seen[near] = 1
                queue.append(near)
        yield points, (left, top, right + 1, bottom + 1)


def _fit_once(points):
    count = len(points)
    if count < 12:
        return None
    cx = sum(x for x, _ in points) / count
    cy = sum(y for _, y in points) / count
    cxx = sum((x - cx) ** 2 for x, _ in points) / count
    cyy = sum((y - cy) ** 2 for _, y in points) / count
    cxy = sum((x - cx) * (y - cy) for x, y in points) / count
    root = math.sqrt(max(0.0, (cxx - cyy) ** 2 + 4 * cxy * cxy))
    major = max(1e-6, (cxx + cyy + root) / 2)
    minor = max(1e-6, (cxx + cyy - root) / 2)
    # A ring's pixels sit at the rim, so the variance is about half the
    # squared radius; 1.45 leaves a thin margin without inflating the mask.
    a = 1.45 * math.sqrt(major) + 2
    b = 1.45 * math.sqrt(minor) + 2
    angle = 0.5 * math.atan2(2 * cxy, cxx - cyy)
    if b < 3 or a / b > 6:
        return None
    residual = 0.0
    for x, y in points:
        dx, dy = x - cx, y - cy
        px = dx * math.cos(angle) + dy * math.sin(angle)
        py = -dx * math.sin(angle) + dy * math.cos(angle)
        residual += abs(math.hypot(px / a, py / b) - 1)
    return {
        "center": (cx, cy),
        "axes": (a, b),
        "angle": angle,
        "residual": residual / count,
    }


def _fit_ellipse(points):
    """Fit a ring, dropping pixels that belong to the scenery behind it.

    A red circle on a photo often shares its hue family with neon signs or
    brickwork; a plain least-squares fit then balloons past the stroke. Two
    trimmed refits pull the ellipse back onto the densest part of the rim.
    """
    original = list(points)
    kept = original
    shape = None
    for _ in range(3):
        shape = _fit_once(kept)
        if shape is None:
            return None
        cx, cy = shape["center"]
        a, b = shape["axes"]
        angle = shape["angle"]
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        errors = []
        for x, y in kept:
            dx, dy = x - cx, y - cy
            px = dx * cos_a + dy * sin_a
            py = -dx * sin_a + dy * cos_a
            errors.append(abs(math.hypot(px / a, py / b) - 1))
        ordered = sorted(errors)
        median = ordered[len(ordered) // 2]
        spread = sorted(abs(value - median) for value in errors)[len(errors) // 2]
        limit = max(0.10, median + 3 * spread)
        trimmed = [point for point, error in zip(kept, errors) if error <= limit]
        if len(trimmed) < 12 or len(trimmed) >= len(kept) * 0.98:
            break
        kept = trimmed
    coverage = [False] * 36
    for x, y in original:
        dx, dy = x - shape["center"][0], y - shape["center"][1]
        px = dx * math.cos(shape["angle"]) + dy * math.sin(shape["angle"])
        py = -dx * math.sin(shape["angle"]) + dy * math.cos(shape["angle"])
        coverage[int((math.atan2(py, px) + math.pi) / (2 * math.pi) * 36) % 36] = True
    shape["coverage"] = sum(coverage) / 36
    return shape


def _ellipse_polygon(shape, scale):
    cx, cy = shape["center"]
    a, b = shape["axes"]
    angle = shape["angle"]
    points = []
    for step in range(48):
        theta = 2 * math.pi * step / 48
        x = a * math.cos(theta)
        y = b * math.sin(theta)
        points.append(
            (
                (cx + x * math.cos(angle) - y * math.sin(angle)) * scale,
                (cy + x * math.sin(angle) + y * math.cos(angle)) * scale,
            )
        )
    return points


def _hull(points):
    """Monotone chain, so a scribbled block becomes a filled region."""
    points = sorted(set(points))
    if len(points) < 3:
        return points

    def cross(origin, one, two):
        return (one[0] - origin[0]) * (two[1] - origin[1]) - (one[1] - origin[1]) * (
            two[0] - origin[0]
        )

    lower = []
    for point in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper = []
    for point in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


def _contrast(image, points, box):
    """How far the blob's color sits from the ring just outside its bbox."""
    width, height = image.size
    inside = image.load()
    total = [0, 0, 0]
    for x, y in points[:: max(1, len(points) // 400)]:
        pixel = inside[x, y]
        total[0] += pixel[0]
        total[1] += pixel[1]
        total[2] += pixel[2]
    sampled = max(1, len(points[:: max(1, len(points) // 400)]))
    mean = [value / sampled for value in total]
    left, top, right, bottom = box
    border = [0, 0, 0]
    seen = 0
    for x in range(max(0, left - 5), min(width, right + 5)):
        for y in (
            max(0, top - 5),
            max(0, top - 4),
            min(height - 1, bottom + 3),
            min(height - 1, bottom + 4),
        ):
            pixel = inside[x, y]
            border[0] += pixel[0]
            border[1] += pixel[1]
            border[2] += pixel[2]
            seen += 1
    for y in range(max(0, top - 5), min(height, bottom + 5)):
        for x in (
            max(0, left - 5),
            max(0, left - 4),
            min(width - 1, right + 3),
            min(width - 1, right + 4),
        ):
            pixel = inside[x, y]
            border[0] += pixel[0]
            border[1] += pixel[1]
            border[2] += pixel[2]
            seen += 1
    if not seen:
        return 0.0
    return sum(abs(mean[i] - border[i] / seen) for i in range(3)) / 3


def _scan(image: Image.Image, side: int, allow_block: bool):
    """Look for one ring or block at a given working resolution."""
    scale = min(1.0, side / max(image.size))
    small = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    area = small.width * small.height
    rings, blocks = [], []
    for family in _family_masks(small):
        for points, box in _components(family):
            blob = len(points)
            box_area = (box[2] - box[0]) * (box[3] - box[1])
            if not box_area or blob / area > MAX_MARK_AREA:
                continue
            if min(box[2] - box[0], box[3] - box[1]) < min(small.size) * 0.08:
                continue
            touches = sum(
                (
                    box[0] <= 1,
                    box[1] <= 1,
                    box[2] >= small.width - 1,
                    box[3] >= small.height - 1,
                )
            )
            if touches > 2:
                continue
            fill = blob / box_area
            if fill <= 0.30:
                shape = _fit_ellipse(points)
                if (
                    shape
                    and shape["coverage"] >= 0.45
                    and shape["residual"] <= 0.30
                    and shape["axes"][0] / shape["axes"][1] <= 4
                ):
                    score = shape["coverage"] * (1 - min(1.0, shape["residual"] * 2))
                    rings.append((score, shape, scale))
            elif allow_block and 0.45 <= fill <= 1.0 and blob / area >= 0.008:
                contrast = _contrast(small, points, box)
                if contrast >= 45:
                    blocks.append((min(1.0, contrast / 110) * fill, points, scale))
    return rings, blocks


def detect(data: bytes, *, allow_block: bool = False) -> Mark:
    """Find a circle in one picture; blocks only when the chat asks for one.

    A pen stroke is two or three pixels wide on a phone screenshot, so a small
    working copy loses it before any shape test runs. The first pass keeps more
    pixels; the coarser second pass closes a loop that a large copy broke into
    pieces (for example a stroke crossing a busy background).
    """
    image = _open(data)
    rings, blocks = [], []
    for side in DETECT_SIDES:
        found_rings, found_blocks = _scan(image, side, allow_block)
        rings.extend(found_rings)
        blocks.extend(found_blocks)
    best = max((item[0] for item in rings), default=0.0)
    if rings:
        score, shape, factor = max(rings, key=lambda item: item[0])
        if score >= 0.45:
            mask = Image.new("L", image.size, 0)
            ImageDraw.Draw(mask).polygon(_ellipse_polygon(shape, 1 / factor), fill=255)
            # The fitted ellipse runs along the middle of the stroke; grow it
            # so the pen itself is inside the mask and gets replaced too.
            mask = mask.filter(ImageFilter.MaxFilter(7))
            return Mark(mask, "ring", min(1.0, score), "")
    if blocks:
        score, points, factor = max(blocks, key=lambda item: item[0])
        if score >= 0.55:
            polygon = _hull([(x / factor, y / factor) for x, y in points])
            mask = Image.new("L", image.size, 0)
            if len(polygon) >= 3:
                ImageDraw.Draw(mask).polygon(polygon, fill=255)
                return Mark(mask, "block", min(1.0, score), "")
    return Mark(None, "none", 0.0, f"没找到圈或色块（最高 {best:.2f}，{len(rings)} 个候选）")


def from_difference(original: bytes, marked: bytes) -> Mark:
    """Mask everything that changed between the clean and marked picture."""
    clean = _open(original)
    drawn = _open(marked).resize(clean.size, Image.Resampling.LANCZOS)
    diff = ImageChops.difference(clean, drawn).convert("L").point(
        lambda value: 255 if value > 24 else 0
    )
    if diff.getbbox() is None:
        return Mark(None, "none", 0.0, "两张图没有差别")
    inverse = ImageOps.invert(diff)
    ImageDraw.floodfill(inverse, (0, 0), 128)
    holes = inverse.point(lambda value: 255 if value == 255 else 0)
    mask = ImageChops.lighter(diff, holes).filter(ImageFilter.MaxFilter(5))
    return Mark(mask, "difference", 0.9, "")


# 蒙版闭运算、膨胀的上限：再大就整片糊成一团，滤波也慢得没法用。
MAX_BRUSH_PIXELS = 64
BRUSH_PIXELS_ERROR = "蒙版扩张必须是整数像素"


def _brush_pixels(pixels) -> int:
    """把用户给的像素数收成 0~64 的整数；bool 和小数都不算整数。"""
    if isinstance(pixels, bool) or not isinstance(pixels, int):
        raise ValueError(BRUSH_PIXELS_ERROR)
    if pixels < 0:
        raise ValueError(BRUSH_PIXELS_ERROR)
    return min(pixels, MAX_BRUSH_PIXELS)


def _spread(mask: Image.Image, pixels: int, *, grow: bool) -> Image.Image:
    """把白色区域向外扩（grow）或向内收 pixels 个像素。

    一次 MaxFilter(2n+1) 和连续 n 次 MaxFilter(3) 的结果完全一样（方形结构元
    可以拆开叠加），但大半径时后者快得多：1024² 的图外扩 64 像素，一次大核
    要 40 秒，连续 3×3 只要 2 秒。
    """
    step = ImageFilter.MaxFilter(3) if grow else ImageFilter.MinFilter(3)
    shaped = mask
    for _ in range(pixels):
        shaped = shaped.filter(step)
    return shaped


def dilate_mask(mask: Image.Image, pixels: int) -> Image.Image:
    """把蒙版里的白色区域向外扩 pixels 个像素（膨胀），细线因此变粗。

    pixels 只收整数，bool、小数、负数都报中文 ValueError；超过 64 按 64 算，
    0 表示不动。返回同尺寸的 L 模式副本，纯 Pillow，不引入新依赖。
    """
    amount = _brush_pixels(pixels)
    flat = mask.convert("L")
    if not amount:
        return flat.copy()
    return _spread(flat, amount, grow=True)


def close_mask(mask: Image.Image, pixels: int) -> Image.Image:
    """先膨胀再收缩，把细裂缝和针孔补上（闭运算），外形基本不变。

    收缩用 MinFilter 把膨胀多出来的边收回去，所以只会填上比 2×pixels+1 窄的
    暗缝，白色区域的外接框不会变大。参数规则和 dilate_mask 相同。
    """
    amount = _brush_pixels(pixels)
    flat = mask.convert("L")
    if not amount:
        return flat.copy()
    grown = _spread(flat, amount, grow=True)
    return _spread(grown, amount, grow=False)


def brush_mask(mask: Image.Image, *, dilate: int = 0, close: int = 0) -> Image.Image:
    """按用户设定的闭运算、膨胀像素一次处理蒙版，调用方只写一行。

    先 close 补裂缝、再 dilate 向外扩：反过来的话膨胀会先把裂缝挤窄，闭运算
    就可能顺手把本该留着的缝填掉，形状跟用户调的值对不上。两个都是 0 时原样
    返回（不复制、不换模式），适合直接替换 mark.mask。
    """
    grow = _brush_pixels(dilate)
    fill = _brush_pixels(close)
    if not grow and not fill:
        return mask
    shaped = close_mask(mask, fill) if fill else mask.convert("L")
    return dilate_mask(shaped, grow) if grow else shaped


def latent_mask(mask: Image.Image, width: int, height: int) -> Image.Image:
    """Snap the mask to the 8px grid NovelAI inpaint expects."""
    small = mask.resize(
        (max(1, width // 8), max(1, height // 8)), Image.Resampling.NEAREST
    ).point(lambda value: 255 if value > 155 else 0)
    if small.getbbox() is None:
        raise ValueError("圈里没有选中任何区域")
    return small.resize((width, height), Image.Resampling.NEAREST)


def soft_mask(mask: Image.Image, width: int, height: int) -> Image.Image:
    """A feathered mask for pasting the generated pixels back."""
    grown = mask.filter(ImageFilter.MaxFilter(9)).resize(
        (width, height), Image.Resampling.LANCZOS
    )
    return grown.filter(ImageFilter.GaussianBlur(12)).filter(
        ImageFilter.GaussianBlur(12)
    )


def composite(source: bytes, generated: bytes, mask: Image.Image) -> bytes:
    """圈外像素原样保留，只在选区内部羽化贴回生成图。"""
    base = _open(source, keep_alpha=True)
    result = (
        _open(generated, keep_alpha=True)
        .convert(base.mode)
        .resize(base.size, Image.Resampling.LANCZOS)
    )
    selected = (
        mask.convert("L")
        .resize(base.size, Image.Resampling.NEAREST)
        .point(lambda value: 255 if value else 0)
    )
    alpha = ImageChops.multiply(soft_mask(mask, base.width, base.height), selected)
    merged = Image.composite(result, base, alpha)
    buffer = io.BytesIO()
    merged.save(buffer, "PNG")
    return buffer.getvalue()


def prepare(
    source: bytes, mask: Image.Image, width: int, height: int, *, erase: bool = False
):
    """Resize the base picture and snap the mask to the same 8px grid.

    With a single picture the pen stroke is still part of the base. Blurring
    the masked area keeps the model from copying the circle (or any text drawn
    inside it) back into the result.
    """
    image = _open(source)
    if erase:
        flat = image.filter(ImageFilter.GaussianBlur(24))
        image = Image.composite(flat, image, mask)
    image = image.resize((width, height), Image.Resampling.LANCZOS)
    picture = io.BytesIO()
    image.save(picture, "PNG")
    shaped = latent_mask(
        mask.resize((width, height), Image.Resampling.LANCZOS), width, height
    )
    shadow = io.BytesIO()
    shaped.save(shadow, "PNG")
    return picture.getvalue(), shadow.getvalue()


def encoded(mask: Image.Image) -> str:
    buffer = io.BytesIO()
    mask.save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")
