"""像素对齐（Pixel Snap）：把被放大过的像素画还原成一像素一格。

用途：一张「每个像素被最近邻放大成大色块」的像素画，直接看又糊又占内存。本模块找出
底层色块的网格（扫描 3–24px 的格子间距），每个格子取中位色，输出「一个格子 = 一个像素」
的小图；需要时再按官方公式放大回接近原尺寸。

与官方启动器（W.O.F pixel_snap_core.dart）的差异，全部是为了在纯 Pillow 环境里跑进
性能预算而做的等价简化：

1. 找格子的算法不同。官方是「6 通道 u32 积分图 + 相位分桶自相关 + DP 逐条格线对齐」，
   还会模拟 float32 逐次累加与 u32 回绕，连求和顺序都是 load-bearing；这里改成分三步：
   a. 用 Pillow 向量化算列/行边缘能量谱（相邻像素三通道的最大差，按方向求平均）。
   b. 对谱做「周期分量」打分：pitch 从 3 扫到 24（步长 0.2），算出谱在该周期上的
      复指数分量幅度（0–1，真 pitch 接近 1，偏差越大越互相抵消）；粗扫时每个 pitch
      只取谱的前 8 个周期，保证点数与步长匹配（点数越多幅度对 pitch 越敏感，用全长谱
      粗扫会从两个步长之间漏掉真 pitch），过阈值的局部极大再用全长谱按 ±2%、0.2%
      步长细化。
   c. 分数只用来「提名」，因为对齐了全部边缘的 pitch 一律拿满分：真格子既可能是分数
      最高的峰，也可能是它的一半（4px 的格子按 8px 铺线同样对齐全部边缘）。两者打平
      （分数差 2% 以内）时取更粗的那个 —— 真格子是打平组里最粗的，再粗一格就会把相邻
      像素混进来。候选按「主峰 → 它的 1/2、1/3、1/4 → 其余峰」的顺序逐个真按格线裁图，
      用 BOX 缩到「一格一像素」再 NEAREST 放大回来，算与原图的平均绝对差，第一个
      「压得平」的就是结果；细分候选只在主峰压不平时才用到。
   不做 DP 逐线微调：格线用最小二乘拟到最近的谱峰上，可能有 ±1px 偏差，靠每格 27%
   的内缩边距吃掉。
2. 调色板不同。官方是八叉树 + Lab 距离合并（autoTol 6.5）；这里用 Pillow 的中位切分
   量化（ADAPTIVE），视觉等效，但逐色不完全一致，也不会按感知距离合并相近色。
3. 细化候选不同。官方只在「网格 MAE 改善超过 20%」时才采纳 pitch/2、pitch/3 子谐波；
   这里把主峰的 1/2、1/3、1/4 排在主峰之后当回退候选，主峰压得平就不会用到（等价于
   「没有改善就不采纳」）；avoid_over_refining=True 时干脆不提名这些更细的候选。
4. 中位数取上中位（官方偶数长度时取两侧平均），最多差 1 个灰阶。
5. 超过 400 万像素的输入先用整数倍 NEAREST 缩小再算能量谱（官方是点采样），格子坐标
   再乘回原图；格子总数超过 40 万时直接报错，避免纯 Python 循环失控。
6. 已知不足：双线性/双三次「软放大」过的像素画认不出来 —— 重采样把边缘谱糊平了，
   周期分量上不去，只能报「没找出像素格子」。这类图要先自己锐化回近邻放大的效果。
7. 阈值按实测标定，不是官方口径：_MIN_SCORE=0.3 是周期分量幅度、_TIE_RATIO=0.98 是
   「两个 pitch 分数打平」的判定、_MAX_RESIDUAL=22 是 0–255 灰阶的重建平均绝对差。

只依赖 Pillow，纯函数 + 不可变 dataclass，没有全局状态。
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import Sequence

from PIL import Image, ImageChops, ImageStat

__all__ = ["PixelSnapError", "PixelSnapOptions", "snap", "snap_image"]


# ---------------------------------------------------------------- 对外常量

PALETTE_OFF = "off"
PALETTE_AUTO = "auto"
PALETTE_CUSTOM = "custom"

_PALETTE_MODES = (PALETTE_OFF, PALETTE_AUTO, PALETTE_CUSTOM)
_TAU = 2.0 * math.pi


# ---------------------------------------------------------------- 算法参数

# 官方允许的格子边长区间（像素）。
_MIN_PITCH = 3.0
_MAX_PITCH = 24.0
# 每格取样时四边各内缩的比例（官方 _kMargin）。
_MARGIN = 0.27
# 粗扫 pitch 的步长。
_COARSE_STEP = 0.2
# 粗扫时每个 pitch 用谱的前几个周期来打分（点数与步长要匹配，见 _scan_peaks）。
_SCAN_PERIODS = 8.0
# 细化 pitch 的相对步长与半径（±10 步 = ±2%）。
_REFINE_STEP = 0.002
_REFINE_RADIUS = 10
# 网格成立的最低「周期分量幅度」：边缘谱里有多大的成分真的是以这个 pitch 为周期。
_MIN_SCORE = 0.3
# 全谱平均能量低于这个值就等于没有边缘，直接判成找不到网格。
_MIN_PROFILE_ENERGY = 0.35
# 允许的「格子重建残差」（重建图与原图的平均绝对差，0–255 灰阶）。
_MAX_RESIDUAL = 22.0
# 网格至少要覆盖图像的这个比例，否则认为只认出了局部花纹。
_MIN_COVERAGE = 0.6
# 拿来拟合网格的谱峰至少要有最高峰的多少：太弱的边界位置不可信，宁可不参与拟合。
_TIE_RATIO = 0.98
_PEAK_RATIO = 0.15
# 一条谱里至少要落下这么多个周期，周期分量才算数。
_MIN_PERIODS = 4
# 输入尺寸上限（与官方一致：单边 16384、总量 64MP）。
_MAX_SIDE = 16384
_MAX_PIXELS = 64 * 1024 * 1024
# 超过这个像素数就先缩小再算能量谱（官方 _kMaxPixels）。
_ANALYSIS_PIXELS = 4_000_000
# 纯 Python 逐格统计的上限，超过就报错而不是卡死。
_MAX_CELLS = 400_000

_MSG_UNREADABLE = "这张图打不开，换一张再试"
_MSG_BLANK = "这张图整幅透明，没有可对齐的像素"
_MSG_NO_GRID = "这张图里没找出像素格子，像素对齐只适合像素画"
_MSG_TOO_BIG = "这张图太大了，先缩小一点再试"
_MSG_TOO_FINE = "这张图的格子太密，先缩小一点再对齐"
_MSG_NOT_IMAGE = "传进来的不是一张图片"


class PixelSnapError(ValueError):
    """像素对齐过程中可以直接展示给用户的错误。"""


# ---------------------------------------------------------------- 选项


@dataclass(frozen=True)
class PixelSnapOptions:
    """像素对齐的选项，字段含义与官方启动器一致。

    palette：off 不量化 / auto 自动减到 256 色以内 / custom 减到 colors 色。
    colors：custom 时的目标颜色数，16–256，默认 64。
    avoid_over_refining：True 时不做 pitch/2、pitch/3 的子谐波细化，
        避免把一个大格子拆成几个小格子（格子纹理碎的时候更稳）。
    upscale：True 时按官方公式把结果最近邻放大回接近原尺寸。
    """

    palette: str = PALETTE_AUTO
    colors: int = 64
    avoid_over_refining: bool = False
    upscale: bool = False

    def __post_init__(self) -> None:
        if self.palette not in _PALETTE_MODES:
            raise PixelSnapError("调色板模式只能是 off、auto 或 custom")
        if self.palette != PALETTE_CUSTOM:
            return
        try:
            colors = int(self.colors)
        except (TypeError, ValueError):
            raise PixelSnapError("颜色数要填 16 到 256 之间的整数") from None
        if not 16 <= colors <= 256:
            raise PixelSnapError("自定义调色板的颜色数要在 16 到 256 之间")


# ---------------------------------------------------------------- 内部结构


@dataclass(frozen=True)
class _AxisGrid:
    """单个方向的格子划分：格线在 start + k * pitch（原图像素坐标）。"""

    start: float
    pitch: float
    count: int


@dataclass(frozen=True)
class _Grid:
    """两个方向的格子划分。"""

    columns: _AxisGrid
    rows: _AxisGrid

    @property
    def cell_count(self) -> int:
        return self.columns.count * self.rows.count


@dataclass(frozen=True)
class _Comb:
    """一次周期分量打分的结果：分数、对应的 pitch、格线在周期内的偏移（像素）。"""

    score: float
    pitch: float
    offset: float


@dataclass(frozen=True)
class _AnalysisView:
    """找格子用的等价视图：超过分析上限时先整数倍缩小，scale 是缩小倍数。"""

    image: Image.Image
    scale: int


# ---------------------------------------------------------------- 对外入口


def snap(data: bytes, options: PixelSnapOptions | None = None) -> bytes:
    """把 PNG/JPEG 等图片字节做像素对齐，返回 PNG 字节。"""

    opts = options or PixelSnapOptions()
    image = _decode(data)
    try:
        snapped = snap_image(image, opts)
    finally:
        image.close()
    return _encode_png(snapped)


def snap_image(image: Image.Image, options: PixelSnapOptions | None = None) -> Image.Image:
    """对已经打开的图片做像素对齐，返回 RGBA 图像（方便单测，不碰编解码）。"""

    opts = options or PixelSnapOptions()
    if not isinstance(image, Image.Image):
        raise PixelSnapError(_MSG_NOT_IMAGE)

    rgba = _prepare(image)
    size = rgba.size
    try:
        view = _analysis_view(rgba)
        grid = _find_grid(view.image, view.scale, opts.avoid_over_refining)
        cells = _sample_cells(rgba, grid)
        snapped = _compose(cells, grid)
    finally:
        rgba.close()

    snapped = _apply_palette(snapped, opts)
    if opts.upscale:
        snapped = _upscale(snapped, grid, size)
    return snapped


# ---------------------------------------------------------------- 解码与预处理


def _decode(data: bytes) -> Image.Image:
    """把字节解码成图片；任何解码问题都换成一句用户能看懂的话。"""

    if not isinstance(data, (bytes, bytearray, memoryview)) or not data:
        raise PixelSnapError(_MSG_UNREADABLE)
    try:
        image = Image.open(io.BytesIO(bytes(data)))
        image.load()
        return image
    except PixelSnapError:
        raise
    except Exception:  # noqa: BLE001 - 解码异常类型随 Pillow 版本变，统一收口
        raise PixelSnapError(_MSG_UNREADABLE) from None


def _encode_png(image: Image.Image) -> bytes:
    """把图像编码成 PNG 字节。"""

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _prepare(image: Image.Image) -> Image.Image:
    """校验尺寸、取第一帧、转成 RGBA，并挡掉全透明和过大的图。"""

    width, height = image.size
    if width <= 0 or height <= 0:
        raise PixelSnapError(_MSG_UNREADABLE)
    if max(width, height) > _MAX_SIDE or width * height > _MAX_PIXELS:
        raise PixelSnapError(_MSG_TOO_BIG)
    if width < 3 or height < 3:
        raise PixelSnapError(_MSG_NO_GRID)

    frame = image
    if getattr(image, "n_frames", 1) > 1:
        try:
            image.seek(0)
        except Exception:  # noqa: BLE001 - 动图取帧失败就按当前帧处理
            pass
    try:
        rgba = frame.convert("RGBA")
    except Exception:  # noqa: BLE001
        raise PixelSnapError(_MSG_UNREADABLE) from None

    if rgba.getchannel("A").getextrema()[1] == 0:
        raise PixelSnapError(_MSG_BLANK)
    return rgba


def _analysis_view(rgba: Image.Image) -> _AnalysisView:
    """把透明像素的 RGB 归零后，必要时整数倍缩小，作为找格子的输入。"""

    rgb = rgba.convert("RGB")
    alpha = rgba.getchannel("A")
    if alpha.getextrema()[0] < 255:
        # 官方同样把全透明像素的 RGB 记成 0，避免透明区残留的杂色制造假边缘。
        blank = Image.new("RGB", rgb.size)
        mask = alpha.point(lambda value: 255 if value == 0 else 0)
        rgb = Image.composite(blank, rgb, mask)

    width, height = rgb.size
    scale = 1
    if width * height > _ANALYSIS_PIXELS:
        scale = int(math.ceil(math.sqrt(width * height / _ANALYSIS_PIXELS)))
        rgb = rgb.resize(
            (max(3, width // scale), max(3, height // scale)),
            Image.NEAREST,
        )
    return _AnalysisView(image=rgb, scale=scale)


# ---------------------------------------------------------------- 边缘能量谱


def _flat_values(image: Image.Image) -> list:
    """把单通道图像读成扁平列表；兼容没有 get_flattened_data 的旧 Pillow。"""

    getter = getattr(image, "get_flattened_data", None)
    if getter is not None:
        return list(getter())
    return list(image.getdata())


def _edge_profile(rgb: Image.Image, axis: int) -> list[float]:
    """算列（axis=0）或行（axis=1）方向的边缘能量谱：相邻像素差按方向求平均。"""

    width, height = rgb.size
    if axis == 0:
        if width < 2:
            return [0.0]
        diff = ImageChops.difference(
            rgb.crop((0, 0, width - 1, height)),
            rgb.crop((1, 0, width, height)),
        )
        target = (width - 1, 1)
    else:
        if height < 2:
            return [0.0]
        diff = ImageChops.difference(
            rgb.crop((0, 0, width, height - 1)),
            rgb.crop((0, 1, width, height)),
        )
        target = (1, height - 1)

    # 三个通道取最大差值，纯色块之间的色相变化也算进来；先转 F 再 BOX 缩放，
    # 否则 L 模式会在求平均后取整，软化过的图边缘能量会被抹成 0。
    red, green, blue = diff.split()
    energy = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    averaged = energy.convert("F").resize(target, Image.BOX)
    return [float(value) for value in _flat_values(averaged)]


def _periodogram(profile: Sequence[float], pitch: float, length: int) -> tuple[float, float]:
    """对谱的前 length 个点做「周期 = pitch」的复指数求和，返回 (归一化幅度, 相位偏移)。

    像素画的边缘谱是一条以 pitch 为周期的脉冲串，按周期 pitch 展开成复指数求和后，
    真 pitch 处幅度接近 1，偏离时各路相位互相抵消、迅速掉到 0 附近；相位角直接给出
    格线在一个周期里的位置。length 决定幅度对 pitch 有多敏感：点数越多越敏感，
    所以粗扫时只取前几个周期，细化时再用全长谱。
    """

    if length < 8 or pitch <= 0.0:
        return 0.0, 0.0
    if length > len(profile):
        length = len(profile)

    theta = _TAU / pitch
    step = complex(math.cos(theta), math.sin(theta))
    spin = complex(1.0, 0.0)
    real = 0.0
    imaginary = 0.0
    total = 0.0
    for index in range(length):
        value = profile[index]
        if value > 0.0:
            real += value * spin.real
            imaginary += value * spin.imag
            total += value
        spin *= step
    if total <= 0.0:
        return 0.0, 0.0

    magnitude = math.hypot(real, imaginary) / total
    offset = (math.atan2(imaginary, real) / theta) % pitch
    return magnitude, offset


def _pitch_score(profile: Sequence[float], pitch: float, window: int | None = None) -> _Comb:
    """给一个 pitch 打分：边缘谱在该周期上的复指数分量幅度（0–1）加上格线相位。

    幅度接近 1 表示「整条谱确实是按这个周期重复的」；只认出来五六条边缘的巧合对齐
    拿不到高分，因为相位对不上会互相抵消。窗口不够两个周期时不打分。
    """

    length = len(profile) if window is None else min(window, len(profile))
    if length / pitch < _MIN_PERIODS:
        return _Comb(0.0, pitch, 0.0)
    magnitude, offset = _periodogram(profile, pitch, length)
    return _Comb(magnitude, pitch, offset)


def _refine_pitch(profile: Sequence[float], pitch: float) -> _Comb:
    """在全长谱上把 pitch 细调一遍：±2% 内按 0.2% 步长找幅度最大的那个。"""

    best = _pitch_score(profile, pitch)
    for step in range(-_REFINE_RADIUS, _REFINE_RADIUS + 1):
        if step == 0:
            continue
        candidate = pitch * (1.0 + step * _REFINE_STEP)
        if candidate < _MIN_PITCH or candidate > _MAX_PITCH:
            continue
        trial = _pitch_score(profile, candidate)
        if trial.score > best.score:
            best = trial
    return best


def _scan_peaks(profile: Sequence[float]) -> list[_Comb]:
    """粗扫 3–24px 的 pitch，返回过线且是局部极大的峰（已细化），按分数从高到低。

    粗扫时每个 pitch 只用谱的前 _SCAN_PERIODS 个周期来打分：点数少，幅度对 pitch 的
    敏感度和 0.2px 的步长正好匹配。若拿全长谱直接粗扫，相邻两个步长之间就会掉进谷里
    （长谱对 pitch 太敏感），真 pitch 反而被跳过。选出峰之后回到全长谱细化，
    顺便把相位算准。
    """

    samples: list[_Comb] = []
    pitch = _MIN_PITCH
    while pitch <= _MAX_PITCH + 1e-9:
        samples.append(_pitch_score(profile, pitch, int(math.ceil(pitch * _SCAN_PERIODS))))
        pitch += _COARSE_STEP

    peaks: list[_Comb] = []
    for index, sample in enumerate(samples):
        if sample.score < _MIN_SCORE:
            continue
        before = samples[index - 1].score if index > 0 else 0.0
        after = samples[index + 1].score if index + 1 < len(samples) else 0.0
        if sample.score >= before and sample.score >= after:
            peaks.append(_refine_pitch(profile, sample.pitch))
    peaks.sort(key=lambda item: item.score, reverse=True)
    return peaks


def _pitch_ranked(
    profile: Sequence[float],
    avoid_over_refining: bool,
) -> list[float]:
    """一个方向上要试的格子边长，按可信度从高到低。

    周期分量的分数只能「提名」：把所有边缘都对齐的边长一律拿满分，所以真格子既可能是
    分数最高的那个峰，也可能是它的一半（4px 的格子按 8px 铺线同样对齐全部边缘）。这两种
    光看分数分不开，得看谁更粗 —— 真格子是「打平的那组里最粗的那个」：再粗一格就会把
    相邻像素混进来，交给后面的残差校验否掉。所以主峰取分数 ≥ _TIE_RATIO × 最高分里的
    最大边长，再把它的 1/2、1/3、1/4 作为细分候选排在后面（主峰太粗、压不平时回退）。
    avoid_over_refining=True 时不做细分（对应官方 maxDetail: null）。
    """

    peaks = _scan_peaks(profile)
    if not peaks:
        return []

    tie = peaks[0].score * _TIE_RATIO
    primary = max(peak.pitch for peak in peaks if peak.score >= tie)

    ranked: list[float] = [primary]
    if not avoid_over_refining:
        divisor = 2
        while primary / divisor >= _MIN_PITCH:
            ranked.append(primary / divisor)
            divisor += 1
    # 分数略低的峰作为备选：主峰组合压不平时还有别的边长可试。
    for peak in peaks:
        if peak.score < tie:
            ranked.append(peak.pitch)

    unique: list[float] = []
    for pitch in ranked:
        if pitch < _MIN_PITCH - 1e-9 or pitch > _MAX_PITCH + 1e-9:
            continue
        if any(abs(pitch - other) < 0.02 for other in unique):
            continue
        unique.append(pitch)
    return unique


def _axis_from_pitch(profile: Sequence[float], pitch: float, length: int) -> _AxisGrid:
    """给定格子边长，先用梳状打分定相位，再拟合到谱峰上。"""

    comb = _pitch_score(profile, pitch)
    return _build_axis(comb, length, profile)


def _peak_near(
    profile: Sequence[float],
    guess: float,
    radius: float,
) -> tuple[float, float] | None:
    """在 guess 附近找谱峰，返回 (亚像素格线坐标, 峰高)；附近没峰返回 None。

    谱下标 i 是像素 i 与 i+1 之间的那条边界，所以边界坐标是 i + 1；再用抛物线
    插值把峰值位置细化到亚像素。
    """

    low = max(1, int(math.floor(guess - radius)))
    high = min(len(profile) - 2, int(math.ceil(guess + radius)))
    if high < low:
        return None
    best_index = low
    best_value = float(profile[low])
    for index in range(low + 1, high + 1):
        value = float(profile[index])
        if value > best_value:
            best_index = index
            best_value = value
    if best_value <= 0.0:
        return None
    left = float(profile[best_index - 1])
    center = float(profile[best_index])
    right = float(profile[best_index + 1])
    curvature = left - 2.0 * center + right
    offset = 0.0
    if curvature < -1e-9:
        offset = 0.5 * (left - right) / curvature
        offset = max(-0.5, min(0.5, offset))
    return best_index + offset + 1.0, best_value


def _fit_axis(
    profile: Sequence[float],
    start: float,
    pitch: float,
    length: int,
) -> tuple[float, float]:
    """把粗估的 (起始格线, 格子边长) 吸附到谱峰上做最小二乘，得到亚像素精度。

    周期分量给出的相位在长图上仍有零点几像素的偏差，直接拿去数格子会偏掉一整格；
    谱峰本身是精确的边界位置，用「预测位置 → 就近找峰 → 直线拟合」把两者校准。
    """

    if pitch <= 0.0 or length < 4 or len(profile) < 3:
        return start, pitch
    threshold = max(profile) * _PEAK_RATIO
    radius = pitch * 0.25
    points: list[tuple[float, float]] = []
    index = 0
    guess = start
    while guess <= length + 0.5:
        found = _peak_near(profile, guess, radius)
        if found is not None and found[1] >= threshold:
            points.append((float(index), found[0]))
        index += 1
        guess += pitch
    if len(points) < 4:
        return start, pitch

    total = float(len(points))
    mean_k = sum(point[0] for point in points) / total
    mean_position = sum(point[1] for point in points) / total
    numerator = sum((point[0] - mean_k) * (point[1] - mean_position) for point in points)
    denominator = sum((point[0] - mean_k) ** 2 for point in points)
    if denominator <= 0.0:
        return start, pitch
    slope = numerator / denominator
    if slope <= 0.0:
        return start, pitch
    return mean_position - slope * mean_k, slope


def _build_axis(comb: _Comb, length: int, profile: Sequence[float]) -> _AxisGrid:
    """把「pitch + 相位偏移」换算成格线序列，并去掉首尾不完整的格子。"""

    # 谱下标 i 是像素 i 与 i+1 之间的那条边界，所以边界坐标是偏移量 + 1。
    start = comb.offset + 1.0
    pitch = comb.pitch
    start, pitch = _fit_axis(profile, start, pitch, length)

    while start - pitch >= -0.5:
        start -= pitch
    if start < -0.5:
        start = 0.0

    count = int(math.floor((length - start + 0.5) / pitch))
    if count < 1:
        raise PixelSnapError(_MSG_NO_GRID)
    if count * pitch < _MIN_COVERAGE * length:
        raise PixelSnapError(_MSG_NO_GRID)
    return _AxisGrid(start=start, pitch=pitch, count=count)


def _detail_bounds(profile: Sequence[float], length: int) -> tuple[int, int]:
    """谱里有能量的那一段，换算成图像坐标的 [低, 高)（左闭右开）。

    大片纯色或透明的地方没有边缘，把它们算进残差会稀释错误网格的混色误差 ——
    一张只有中间一小块有内容的图，随便套个大格子也能「压平」。所以残差只按有内容的
    那一段算：能量超过最高值 15% 的第一处到最后一处。谱下标 i 是边界 i 与 i+1，
    所以内容占的像素是 [低, i + 2)。
    """

    if not profile or length < 2:
        return 0, length
    peak = max(profile)
    if peak <= 0.0:
        return 0, length
    threshold = peak * _PEAK_RATIO
    low = 0
    while low < len(profile) and profile[low] < threshold:
        low += 1
    high = len(profile) - 1
    while high >= low and profile[high] < threshold:
        high -= 1
    if high < low:
        return 0, length
    return low, min(high + 2, length)


def _detail_segment(
    axis: _AxisGrid,
    profile: Sequence[float],
    length: int,
) -> tuple[int, int]:
    """网格里落在「有内容区域」的那一段格线下标 [低, 高]（含两端）。"""

    low, high = _detail_bounds(profile, length)
    first = 0
    while first < axis.count and axis.start + first * axis.pitch < low - 0.5:
        first += 1
    last = axis.count
    while last > first and axis.start + last * axis.pitch > high + 0.5:
        last -= 1
    return first, last


def _grid_residual(
    rgb: Image.Image,
    grid: _Grid,
    column_profile: Sequence[float],
    row_profile: Sequence[float],
) -> float:
    """把一个网格「压成每格一个颜色再放大回去」，与原图比平均绝对差（0–255）。

    每格的代表色用 BOX 缩放求块均值（纯 Pillow，向量化），够判「格子内部平不平」：
    真格子内部同色，残差接近 0；格子粗一倍就会把相邻像素混进来，残差高出好几倍；
    渐变、噪点、照片无论怎么套网格都压不平。只比「有内容的那一段」，见 _detail_bounds。
    """

    width, height = rgb.size
    if grid.columns.count < 2 or grid.rows.count < 2:
        return math.inf

    first_x, last_x = _detail_segment(grid.columns, column_profile, width)
    first_y, last_y = _detail_segment(grid.rows, row_profile, height)
    if last_x - first_x < 2 or last_y - first_y < 2:
        return math.inf

    xs = _line_positions(
        _AxisGrid(
            start=grid.columns.start + first_x * grid.columns.pitch,
            pitch=grid.columns.pitch,
            count=last_x - first_x,
        )
    )
    ys = _line_positions(
        _AxisGrid(
            start=grid.rows.start + first_y * grid.rows.pitch,
            pitch=grid.rows.pitch,
            count=last_y - first_y,
        )
    )
    left = _clamp(int(round(xs[0])), 0, width)
    right = _clamp(int(round(xs[-1])), 0, width)
    top = _clamp(int(round(ys[0])), 0, height)
    bottom = _clamp(int(round(ys[-1])), 0, height)
    if right - left < 2 or bottom - top < 2:
        return math.inf

    region = rgb.crop((left, top, right, bottom))
    blocks = region.resize((len(xs) - 1, len(ys) - 1), Image.BOX)
    rebuilt = blocks.resize(region.size, Image.NEAREST)
    difference = ImageChops.difference(region, rebuilt)
    return float(ImageStat.Stat(difference.convert("L", (1 / 3, 1 / 3, 1 / 3, 0))).mean[0])


def _find_grid(rgb: Image.Image, scale: int, avoid_over_refining: bool) -> _Grid:
    """在分析视图上找格子，返回坐标已乘回原图的网格。

    两个方向各自按「主峰 → 它的 1/2、1/3、1/4 → 其余峰」提名格子边长（见 _pitch_ranked），
    组合成候选网格后按可信度逐个算残差，第一个压得平的候选就是结果。残差是「每格取块
    均值再放大回去」与原图的平均绝对差：真格子内部同色，压得平；粗一格会混色压不平；
    细一半虽然也压得平（每格仍是纯色），但它排在主峰后面，主峰压得平就不会用到。
    """

    width, height = rgb.size
    column_profile = _edge_profile(rgb, 0)
    row_profile = _edge_profile(rgb, 1)
    if not column_profile or not row_profile:
        raise PixelSnapError(_MSG_NO_GRID)
    if (
        sum(column_profile) / len(column_profile) < _MIN_PROFILE_ENERGY
        or sum(row_profile) / len(row_profile) < _MIN_PROFILE_ENERGY
    ):
        raise PixelSnapError(_MSG_NO_GRID)

    column_pitches = _pitch_ranked(column_profile, avoid_over_refining)
    row_pitches = _pitch_ranked(row_profile, avoid_over_refining)
    if not column_pitches or not row_pitches:
        raise PixelSnapError(_MSG_NO_GRID)

    # 候选按「两个方向的可信度排名之和」排序：先用两个方向的主峰配对，主峰压不平
    # （例如真格子是它的一半）再回退到细分候选；同一档里先试格子更大的，避免把真格子拆细。
    ranked: list[tuple[int, int, _Grid]] = []
    too_fine = False
    for column_rank, column_pitch in enumerate(column_pitches):
        column_axis = _axis_from_pitch(column_profile, column_pitch, width)
        if column_axis.count < 2:
            continue
        for row_rank, row_pitch in enumerate(row_pitches):
            row_axis = _axis_from_pitch(row_profile, row_pitch, height)
            if row_axis.count < 2:
                continue
            if column_axis.count * row_axis.count > _MAX_CELLS:
                too_fine = True
                continue
            grid = _Grid(columns=column_axis, rows=row_axis)
            ranked.append((column_rank + row_rank, -grid.cell_count, grid))

    ranked.sort(key=lambda item: (item[0], item[1]))
    for _, _, grid in ranked:
        if _grid_residual(rgb, grid, column_profile, row_profile) > _MAX_RESIDUAL:
            continue
        return _Grid(
            columns=_AxisGrid(
                grid.columns.start * scale, grid.columns.pitch * scale, grid.columns.count
            ),
            rows=_AxisGrid(grid.rows.start * scale, grid.rows.pitch * scale, grid.rows.count),
        )
    if too_fine:
        raise PixelSnapError(_MSG_TOO_FINE)
    raise PixelSnapError(_MSG_NO_GRID)


# ---------------------------------------------------------------- 取色与校验


def _line_positions(axis: _AxisGrid) -> list[float]:
    """一个方向上的全部格线坐标。"""

    return [axis.start + index * axis.pitch for index in range(axis.count + 1)]


def _clamp(value: int, low: int, high: int) -> int:
    """把整数夹在 [low, high] 里。"""

    if value < low:
        return low
    if value > high:
        return high
    return value


def _inset(start: int, stop: int) -> tuple[int, int]:
    """按 27% 内缩一格的范围；内缩后不足 1 像素就退回整格（与官方一致）。"""

    span = stop - start
    margin = round(span * _MARGIN)
    if span - 2 * margin < 1:
        margin = 0
    return start + margin, stop - margin


def _median(values: list[int]) -> int:
    """整数中位数；偶数个取上中位（官方取两侧平均，最多差 1 个灰阶）。"""

    if not values:
        return 0
    values.sort()
    return values[len(values) // 2]


def _sample_cell(
    rgba: Image.Image,
    left: int,
    top: int,
    right: int,
    bottom: int,
) -> tuple[int, int, int, int]:
    """取一个格子的中位色：RGB 只统计不透明像素，alpha 统计全部像素。"""

    region = rgba.crop((left, top, right, bottom))
    extrema = region.getextrema()
    if all(low == high for low, high in extrema):
        # 最近邻放大的像素画，格子内部通常整块同色，走这条快路。
        red, green, blue, alpha = region.getpixel((0, 0))
        return (red, green, blue, alpha)

    raw = region.tobytes()
    reds: list[int] = []
    greens: list[int] = []
    blues: list[int] = []
    alphas: list[int] = []
    for index in range(0, len(raw), 4):
        alpha = raw[index + 3]
        alphas.append(alpha)
        if alpha:
            reds.append(raw[index])
            greens.append(raw[index + 1])
            blues.append(raw[index + 2])
    if not reds:
        return (0, 0, 0, _median(alphas))
    return (_median(reds), _median(greens), _median(blues), _median(alphas))


def _sample_cells(rgba: Image.Image, grid: _Grid) -> list[tuple[int, int, int, int]]:
    """按网格逐格取色，顺序是从上到下、从左到右。"""

    width, height = rgba.size
    xs = _line_positions(grid.columns)
    ys = _line_positions(grid.rows)
    cells: list[tuple[int, int, int, int]] = []
    for row in range(grid.rows.count):
        top = _clamp(int(round(ys[row])), 0, height)
        bottom = _clamp(int(round(ys[row + 1])), 0, height)
        top, bottom = _inset(top, bottom)
        for column in range(grid.columns.count):
            left = _clamp(int(round(xs[column])), 0, width)
            right = _clamp(int(round(xs[column + 1])), 0, width)
            left, right = _inset(left, right)
            if right <= left or bottom <= top:
                # 首尾被裁掉的碎格子：退回最近的一个像素，避免出现空色。
                pixel = rgba.getpixel((_clamp(left, 0, width - 1), _clamp(top, 0, height - 1)))
                cells.append((pixel[0], pixel[1], pixel[2], pixel[3]))
                continue
            cells.append(_sample_cell(rgba, left, top, right, bottom))
    return cells


def _compose(cells: Sequence[tuple[int, int, int, int]], grid: _Grid) -> Image.Image:
    """把格子颜色拼成一像素一格的小图。"""

    image = Image.new("RGBA", (grid.columns.count, grid.rows.count))
    image.putdata(list(cells))
    return image


# ---------------------------------------------------------------- 收尾


def _adaptive_palette() -> int:
    """取 Pillow 的自适应调色板常量，兼容新旧写法。"""

    palette = getattr(Image, "Palette", None)
    adaptive = getattr(palette, "ADAPTIVE", None) if palette is not None else None
    return adaptive if adaptive is not None else Image.ADAPTIVE


def _apply_palette(image: Image.Image, options: PixelSnapOptions) -> Image.Image:
    """按选项量化颜色；off 时原样返回。"""

    if options.palette == PALETTE_OFF:
        return image
    if options.palette == PALETTE_AUTO:
        colors = 256
    else:
        colors = max(16, min(256, int(options.colors)))

    alpha = image.getchannel("A")
    quantized = (
        image.convert("RGB").convert("P", palette=_adaptive_palette(), colors=colors).convert("RGB")
    )
    result = quantized.convert("RGBA")
    if alpha.getextrema()[0] < 255:
        # 量化只动颜色，透明区原样贴回去。
        result.putalpha(alpha)
    return result


def _round_half_up(value: float) -> int:
    """Dart 的 round：.5 一律进位（Python 的 round 是银行家舍入，不能用）。"""

    return int(math.floor(value + 0.5))


def _upscale(image: Image.Image, grid: _Grid, size: tuple[int, int]) -> Image.Image:
    """按官方公式 round((W/Wc + H/Hc)/2) 求整数倍，最近邻放大。"""

    width, height = size
    factor = _round_half_up((width / grid.columns.count + height / grid.rows.count) / 2.0)
    factor = max(1, factor)
    if factor <= 1:
        return image
    return image.resize((image.width * factor, image.height * factor), Image.NEAREST)
