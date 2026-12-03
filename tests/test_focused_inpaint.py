"""聚焦重绘的取景、请求图与回贴回归。

覆盖任务要求的六类场景：居中圈的 1MP 请求、贴边圈不越界、大选区压到
3MP 以内、prepare 的尺寸/二值化/位置对齐、compose 圈外逐像素不变，以及
空蒙版、尺寸不符、坏字节的中文 ValueError。
"""

import io
import math
import re

import pytest
from kira_plugin_nai_studio.core import focused_inpaint as fi
from PIL import Image, ImageChops, ImageDraw, ImageOps


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def _open(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        return image.copy()


def _texture(size: tuple[int, int]) -> Image.Image:
    """渐变彩图，缩放后仍能看出颜色与位置。"""
    red = Image.linear_gradient("L").resize(size, Image.Resampling.BILINEAR)
    green = Image.radial_gradient("L").resize(size, Image.Resampling.BILINEAR)
    blue = (
        Image.linear_gradient("L")
        .transpose(Image.Transpose.ROTATE_90)
        .resize(size, Image.Resampling.BILINEAR)
    )
    return Image.merge("RGB", (red, green, blue))


def _disc(size: tuple[int, int], box: tuple[int, int, int, int]) -> Image.Image:
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).ellipse(box, fill=255)
    return mask


def _assert_chinese(error: ValueError) -> None:
    assert re.search(r"[\u4e00-\u9fff]", str(error))


def test_center_circle_is_redrawn_near_one_megapixel():
    mask = _disc((1024, 1024), (462, 462, 562, 562))
    focus = fi.plan((1024, 1024), mask)
    left, top, right, bottom = mask.getbbox()
    assert focus.width % fi.DIMENSION_STEP == 0
    assert focus.height % fi.DIMENSION_STEP == 0
    assert focus.crop_width == right - left + 2 * fi.DEFAULT_CONTEXT_PADDING
    assert focus.crop_height == bottom - top + 2 * fi.DEFAULT_CONTEXT_PADDING
    assert focus.left <= left and focus.top <= top
    assert focus.right >= right and focus.bottom >= bottom
    assert focus.left == left - fi.DEFAULT_CONTEXT_PADDING
    assert focus.right == right + fi.DEFAULT_CONTEXT_PADDING
    assert focus.enlarged
    area = focus.width * focus.height
    assert abs(area - fi.FOCUSED_TARGET_AREA_PIXELS) <= fi.FOCUSED_TARGET_AREA_PIXELS * 0.05
    expected_scale = math.sqrt(
        fi.FOCUSED_TARGET_AREA_PIXELS / (focus.crop_width * focus.crop_height)
    )
    assert focus.scale == pytest.approx(expected_scale)
    assert 0 <= focus.left < focus.right <= 1024
    assert 0 <= focus.top < focus.bottom <= 1024


def test_corner_circle_stays_inside_the_canvas():
    mask = _disc((1024, 1024), (0, 0, 80, 80))
    focus = fi.plan((1024, 1024), mask)
    left, top, right, bottom = mask.getbbox()
    assert focus.left == 0
    assert focus.top == 0
    # 贴边时窗口仍按“选区 + 两侧留白”取宽，多出来的留白落在空的那一侧。
    assert focus.crop_width == right - left + 2 * fi.DEFAULT_CONTEXT_PADDING
    assert focus.crop_height == bottom - top + 2 * fi.DEFAULT_CONTEXT_PADDING
    assert focus.right >= right + fi.DEFAULT_CONTEXT_PADDING
    assert focus.bottom >= bottom + fi.DEFAULT_CONTEXT_PADDING
    assert 0 <= focus.left < focus.right <= 1024
    assert 0 <= focus.top < focus.bottom <= 1024
    assert focus.width % fi.DIMENSION_STEP == 0
    assert focus.height % fi.DIMENSION_STEP == 0


def test_a_region_covering_most_of_the_canvas_is_shrunk_under_the_cap():
    mask = _disc((2048, 2048), (100, 100, 1948, 1948))
    focus = fi.plan((2048, 2048), mask)
    left, top, right, bottom = mask.getbbox()
    padded_width = right - left + 2 * fi.DEFAULT_CONTEXT_PADDING
    padded_height = bottom - top + 2 * fi.DEFAULT_CONTEXT_PADDING
    assert padded_width * padded_height > fi.MAX_REQUEST_AREA_PIXELS
    assert focus.crop_width * focus.crop_height <= fi.MAX_REQUEST_AREA_PIXELS
    assert focus.crop_width < padded_width
    center_x = (left + right) // 2
    center_y = (top + bottom) // 2
    assert focus.left <= center_x < focus.right
    assert focus.top <= center_y < focus.bottom
    assert not focus.enlarged
    assert "保持原尺寸" in fi.describe(focus)
    assert focus.width % fi.DIMENSION_STEP == 0
    assert focus.height % fi.DIMENSION_STEP == 0
    assert focus.width * focus.height <= fi.MAX_REQUEST_AREA_PIXELS


def test_prepare_scales_image_and_mask_to_the_request():
    source = _texture((1024, 1024))
    mask = _disc((1024, 1024), (200, 300, 300, 400))
    focus = fi.plan((1024, 1024), mask)
    prepared_bytes, mask_bytes, returned = fi.prepare(_png(source), mask)
    assert returned == focus
    prepared = _open(prepared_bytes)
    shaped = _open(mask_bytes)
    assert prepared.size == (focus.width, focus.height)
    assert shaped.size == (focus.width, focus.height)
    assert shaped.mode == "L"
    histogram = shaped.histogram()
    assert sum(histogram[1:255]) == 0
    assert histogram[0] > 0
    assert histogram[255] > 0
    bounds = mask.getbbox()
    scale_x = focus.width / focus.crop_width
    scale_y = focus.height / focus.crop_height
    expected = (
        (bounds[0] - focus.left) * scale_x,
        (bounds[1] - focus.top) * scale_y,
        (bounds[2] - focus.left) * scale_x,
        (bounds[3] - focus.top) * scale_y,
    )
    shaped_bounds = shaped.getbbox()
    assert shaped_bounds is not None
    for actual, wanted in zip(shaped_bounds, expected):
        assert actual == pytest.approx(wanted, abs=3)
    center_x = (bounds[0] + bounds[2]) // 2
    center_y = (bounds[1] + bounds[3]) // 2
    prepared_x = round((center_x - focus.left + 0.5) * scale_x - 0.5)
    prepared_y = round((center_y - focus.top + 0.5) * scale_y - 0.5)
    assert prepared.getpixel((prepared_x, prepared_y)) == pytest.approx(
        source.getpixel((center_x, center_y)), abs=16
    )


def test_compose_keeps_every_pixel_outside_the_mask():
    source = _texture((1024, 1024))
    mask = _disc((1024, 1024), (462, 462, 562, 562))
    focus = fi.plan((1024, 1024), mask)
    generated = Image.new("RGB", (300, 260), (255, 0, 0))
    merged = _open(fi.compose(_png(source), _png(generated), mask, focus))
    assert merged.size == source.size
    assert merged.mode == source.mode
    difference = ImageChops.difference(merged.convert("RGB"), source).convert("L")
    assert difference.getbbox() is not None
    halo = ImageChops.multiply(difference, ImageOps.invert(mask))
    assert halo.getbbox() is None
    assert merged.getpixel((512, 512)) == (255, 0, 0)


def test_empty_mask_is_rejected():
    empty = Image.new("L", (256, 256), 0)
    with pytest.raises(ValueError) as caught:
        fi.plan((256, 256), empty)
    _assert_chinese(caught.value)
    with pytest.raises(ValueError) as caught:
        fi.prepare(_png(Image.new("RGB", (256, 256), "white")), empty)
    _assert_chinese(caught.value)
    with pytest.raises(ValueError) as caught:
        fi.compose(
            _png(Image.new("RGB", (256, 256), "white")),
            _png(Image.new("RGB", (64, 64), "white")),
            empty,
            fi.Focus(0, 0, 256, 256, 64, 64, 1.0, True),
        )
    _assert_chinese(caught.value)


def test_mask_size_mismatch_is_rejected():
    mask = Image.new("L", (128, 128), 255)
    source = _png(Image.new("RGB", (256, 256), "white"))
    with pytest.raises(ValueError) as caught:
        fi.plan((256, 256), mask)
    _assert_chinese(caught.value)
    with pytest.raises(ValueError) as caught:
        fi.prepare(source, mask)
    _assert_chinese(caught.value)
    with pytest.raises(ValueError) as caught:
        fi.compose(source, source, mask, fi.Focus(0, 0, 128, 128, 64, 64, 1.0, True))
    _assert_chinese(caught.value)


def test_broken_bytes_are_rejected():
    mask = Image.new("L", (64, 64), 255)
    source = _png(Image.new("RGB", (64, 64), "white"))
    with pytest.raises(ValueError) as caught:
        fi.prepare(b"not a real png", mask)
    _assert_chinese(caught.value)
    with pytest.raises(ValueError) as caught:
        fi.compose(b"not a real png", source, mask, fi.Focus(0, 0, 64, 64, 64, 64, 1.0, True))
    _assert_chinese(caught.value)
    with pytest.raises(ValueError) as caught:
        fi.compose(source, b"", mask, fi.Focus(0, 0, 64, 64, 64, 64, 1.0, True))
    _assert_chinese(caught.value)


def test_crop_outside_the_source_is_rejected_by_compose():
    source = _png(Image.new("RGB", (128, 128), "white"))
    mask = Image.new("L", (128, 128), 255)
    focus = fi.Focus(96, 96, 160, 160, 64, 64, 1.0, True)
    with pytest.raises(ValueError) as caught:
        fi.compose(source, source, mask, focus)
    _assert_chinese(caught.value)


def test_padding_is_clamped_to_the_documented_range():
    assert fi.clamp_padding(96) == 96
    assert fi.clamp_padding(0) == 32
    assert fi.clamp_padding(1000) == 192
    assert fi.clamp_padding(47.6) == 48
    with pytest.raises(ValueError) as caught:
        fi.clamp_padding("很多")
    _assert_chinese(caught.value)


def test_custom_padding_tightens_the_crop():
    mask = _disc((1024, 1024), (462, 462, 562, 562))
    default = fi.plan((1024, 1024), mask)
    tight = fi.plan((1024, 1024), mask, padding=32)
    delta = 2 * (fi.DEFAULT_CONTEXT_PADDING - 32)
    assert tight.crop_width == default.crop_width - delta
    assert tight.crop_height == default.crop_height - delta
    assert tight.enlarged
    text = fi.describe(tight)
    assert "1024x1024" in text
    assert "放大" in text


def test_describe_mentions_the_crop_and_the_request():
    focus = fi.plan((1024, 1024), _disc((1024, 1024), (462, 462, 562, 562)))
    text = fi.describe(focus)
    assert f"{focus.crop_width}x{focus.crop_height}" in text
    assert f"{focus.width}x{focus.height}" in text


def _big_mask():
    mask = Image.new("L", (2048, 2048), 0)
    ImageDraw.Draw(mask).rectangle((0, 0, 1023, 1023), fill=255)
    return mask


def test_area_limit_keeps_the_request_inside_one_megapixel():
    # 按次计费的接口只收 1MP：大选区也要压到 1MP 以内。
    focus = fi.plan((2048, 2048), _big_mask(), area_limit=fi.FOCUSED_TARGET_AREA_PIXELS)
    assert focus.width * focus.height <= fi.FOCUSED_TARGET_AREA_PIXELS
    assert focus.width % fi.DIMENSION_STEP == 0
    assert focus.height % fi.DIMENSION_STEP == 0


def test_default_area_limit_still_allows_three_megapixels():
    focus = fi.plan((2048, 2048), _big_mask())
    assert focus.width * focus.height > fi.FOCUSED_TARGET_AREA_PIXELS
    assert focus.width * focus.height <= fi.MAX_REQUEST_AREA_PIXELS
