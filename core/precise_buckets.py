"""官方精准参考的参考图预处理。

V5 认的参考图要先按宽高比挑最近的桶，再缩放填满、居中裁剪；V4.5 认的参考图
要先铺到官方三种画布之一，多出来的地方补黑边。两种都不认的型号原样送图。
桶表按官网扫描顺序排列，距离相同时保留更靠前的桶。
"""

from __future__ import annotations

import io
import math

from PIL import Image

BUCKETS: tuple[tuple[int, int], ...] = (
    (256, 4096), (256, 4032), (256, 3968), (256, 3904), (256, 3840), (256, 3776),
    (256, 3712), (256, 3648), (256, 3584), (256, 3520), (256, 3456), (256, 3392),
    (256, 3328), (320, 3264), (320, 3200), (320, 3136), (320, 3072), (320, 3008),
    (320, 2944), (320, 2880), (320, 2816), (320, 2752), (384, 2688), (384, 2624),
    (384, 2560), (384, 2496), (384, 2432), (384, 2368), (448, 2304), (448, 2240),
    (448, 2176), (448, 2112), (512, 2048), (512, 1984), (512, 1920), (512, 1856),
    (576, 1792), (576, 1728), (576, 1664), (640, 1600), (640, 1536), (704, 1472),
    (704, 1408), (768, 1344), (768, 1280), (832, 1216), (896, 1152), (960, 1088),
    (1024, 1024), (1088, 960), (1152, 896), (1216, 832), (1280, 768), (1344, 768),
    (1408, 704), (1472, 704), (1536, 640), (1600, 640), (1664, 576), (1728, 576),
    (1792, 576), (1856, 512), (1920, 512), (1984, 512), (2048, 512), (2112, 448),
    (2176, 448), (2240, 448), (2304, 448), (2368, 384), (2432, 384), (2496, 384),
    (2560, 384), (2624, 384), (2688, 384), (2752, 320), (2816, 320), (2880, 320),
    (2944, 320), (3008, 320), (3072, 320), (3136, 320), (3200, 320), (3264, 320),
    (3328, 256), (3392, 256), (3456, 256), (3520, 256), (3584, 256), (3648, 256),
    (3712, 256), (3776, 256), (3840, 256), (3904, 256), (3968, 256), (4032, 256),
    (4096, 256),
)

# V4.5 的参考图画布；顺序就是官方客户端的挑选顺序。
CANVASES: tuple[tuple[int, int], ...] = ((1024, 1536), (1536, 1024), (1472, 1472))


def nearest(width: int, height: int) -> tuple[int, int]:
    """离这张图宽高比最近的桶。"""
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        raise ValueError("参考图尺寸无效")
    target = math.log(width / height)
    best = BUCKETS[0]
    best_distance = abs(math.log(best[0] / best[1]) - target)
    for bucket in BUCKETS[1:]:
        distance = abs(math.log(bucket[0] / bucket[1]) - target)
        if distance < best_distance:
            best = bucket
            best_distance = distance
    return best


def canvas(width: int, height: int) -> tuple[int, int]:
    """离这张图最接近的官方画布。

    官方 Web 客户端对 V4.5 的参考图固定铺到 1024×1536、1536×1024 或
    1472×1472 三种画布上，按宽高比差最小来挑，平手取靠前的那个。
    """
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        raise ValueError("参考图尺寸无效")
    aspect = width / height
    best = CANVASES[0]
    best_gap = abs(best[0] / best[1] - aspect)
    for target in CANVASES[1:]:
        gap = abs(target[0] / target[1] - aspect)
        if gap < best_gap:
            best = target
            best_gap = gap
    return best


def pad(data: bytes) -> bytes:
    """把一张参考图铺到官方画布上，返回 PNG 字节；解码失败时原样返回。

    先把整张图按比例缩到画布内（contain），再在黑底画布上居中贴好，
    所以窄图左右留黑、宽图上下留黑，图本身不会被裁掉。
    """
    if not isinstance(data, (bytes, bytearray, memoryview)) or not data:
        return bytes(data or b"")
    raw = bytes(data)
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            source = image.convert("RGB")
    except Exception:
        # 解不开就交给上游报原来那个错，不在这一层换掉图片。
        return raw
    width, height = source.size
    target_width, target_height = canvas(width, height)
    aspect = width / height
    if aspect >= target_width / target_height:
        new_width = target_width
        new_height = max(1, min(target_height, int(round(target_width / aspect))))
    else:
        new_height = target_height
        new_width = max(1, min(target_width, int(round(target_height * aspect))))
    resized = source.resize((new_width, new_height), Image.LANCZOS)
    board = Image.new("RGB", (target_width, target_height), (0, 0, 0))
    board.paste(resized, ((target_width - new_width) // 2, (target_height - new_height) // 2))
    buffer = io.BytesIO()
    board.save(buffer, format="PNG")
    return buffer.getvalue()


def prepare(data: bytes) -> bytes:
    """按桶处理一张参考图，返回 PNG 字节；解码失败时原样返回。"""
    if not isinstance(data, (bytes, bytearray, memoryview)) or not data:
        return bytes(data or b"")
    raw = bytes(data)
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            source = image if image.mode == "RGB" else image.convert("RGB")
    except Exception:
        # 解不开就交给上游报原来那个错，不在这一层换掉图片。
        return raw
    width, height = source.size
    target_width, target_height = nearest(width, height)
    scale = max(target_width / width, target_height / height)
    scaled_width = max(target_width, int(width * scale + 0.5))
    scaled_height = max(target_height, int(height * scale + 0.5))
    left = (scaled_width - target_width) // 2
    top = (scaled_height - target_height) // 2
    # 用原来的取整和中心框反推源坐标。Lanczos 仍能读框外的邻居，但不会
    # 创建放大后又要丢掉的长条画布；resize 的输出始终是固定的官方桶。
    box = (left * width / scaled_width, top * height / scaled_height,
           (left + target_width) * width / scaled_width,
           (top + target_height) * height / scaled_height)
    cropped = source if source.size == (target_width, target_height) else source.resize(
        (target_width, target_height), Image.LANCZOS, box=box
    )
    buffer = io.BytesIO()
    cropped.save(buffer, format="PNG")
    return buffer.getvalue()
