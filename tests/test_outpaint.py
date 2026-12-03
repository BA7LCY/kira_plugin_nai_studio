"""扩图几何的回归：四边偏移、百分比夹取、64 对齐、蒙版与往返尺寸。

覆盖任务要求的六类场景：四个单向与 all 的偏移和画布尺寸、percent 的
上下夹取与 3 百万像素上限、画布 64 对齐、蒙版白黑区域、prepare/compose
往返尺寸，以及非法方向、超限原图、坏字节的中文 ValueError。
"""

import dataclasses
import io
import re

import pytest
from kira_plugin_nai_studio.core import outpaint as op
from PIL import Image


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def _open(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        return image.copy()


def _texture(size: tuple[int, int]) -> Image.Image:
    """渐变彩图，贴到画布上以后仍能看出位置。"""
    red = Image.linear_gradient("L").resize(size, Image.Resampling.BILINEAR)
    green = Image.radial_gradient("L").resize(size, Image.Resampling.BILINEAR)
    blue = (
        Image.linear_gradient("L")
        .transpose(Image.Transpose.ROTATE_90)
        .resize(size, Image.Resampling.BILINEAR)
    )
    return Image.merge("RGB", (red, green, blue))


def _assert_chinese(error: ValueError) -> None:
    assert re.search(r"[\u4e00-\u9fff]", str(error))


@pytest.mark.parametrize(
    ("direction", "offset", "canvas"),
    [
        ("left", "left", (640, 512)),
        ("right", "right", (640, 512)),
        ("up", "top", (512, 640)),
        ("down", "bottom", (512, 640)),
    ],
)
def test_one_way_directions_only_grow_their_own_edge(direction, offset, canvas):
    frame = op.plan((512, 512), direction=direction, percent=25)
    offsets = {
        "left": frame.left,
        "top": frame.top,
        "right": frame.right,
        "bottom": frame.bottom,
    }
    assert offsets[offset] == 128
    assert all(value == 0 for name, value in offsets.items() if name != offset)
    assert (frame.width, frame.height) == canvas
    assert frame.direction == direction
    assert frame.percent == 25
    assert (frame.source_width, frame.source_height) == (512, 512)


def test_all_direction_grows_every_edge():
    frame = op.plan((512, 512), percent=25)
    assert (frame.left, frame.top, frame.right, frame.bottom) == (128, 128, 128, 128)
    assert (frame.width, frame.height) == (768, 768)
    assert frame.direction == "all"
    assert (frame.source_width, frame.source_height) == (512, 512)


@pytest.mark.parametrize(
    "size",
    [(100, 100), (500, 300), (512, 512), (1024, 640), (2048, 512), (2048, 1024)],
)
@pytest.mark.parametrize("direction", op.DIRECTIONS)
def test_offsets_add_up_to_a_sixty_four_aligned_canvas(size, direction):
    frame = op.plan(size, direction=direction, percent=25)
    assert frame.width == size[0] + frame.left + frame.right
    assert frame.height == size[1] + frame.top + frame.bottom
    assert frame.width % op.DIMENSION_STEP == 0
    assert frame.height % op.DIMENSION_STEP == 0
    assert frame.width >= size[0]
    assert frame.height >= size[1]
    assert frame.width * frame.height <= op.MAX_CANVAS_AREA_PIXELS
    assert all(value >= 0 for value in (frame.left, frame.top, frame.right, frame.bottom))


def test_percent_is_clamped_between_one_and_one_hundred():
    tiny = op.plan((512, 512), direction="right", percent=0)
    assert tiny.percent == 1
    assert tiny.right == 64
    assert op.plan((512, 512), direction="right", percent=-40).percent == 1
    huge = op.plan((512, 512), direction="right", percent=999)
    assert huge.percent == 100
    assert huge.right == 512
    assert op.plan((512, 512), direction="right", percent=25.6).percent == 26


def test_area_cap_lowers_the_percent_until_the_canvas_fits():
    frame = op.plan((1024, 1024), percent=100)
    assert frame.percent == 34
    assert (frame.width, frame.height) == (1728, 1728)
    assert frame.width * frame.height <= op.MAX_CANVAS_AREA_PIXELS
    # 再高一档就装不下了，所以夹到 34% 后画布和 34% 的方案完全一样。
    assert op.plan((1024, 1024), percent=35) == op.plan((1024, 1024), percent=34)


def test_unaligned_source_pads_the_side_being_expanded():
    left = op.plan((500, 300), direction="left", percent=10)
    assert (left.left, left.top, left.right, left.bottom) == (76, 0, 0, 20)
    assert (left.width, left.height) == (576, 320)
    right = op.plan((500, 300), direction="right", percent=10)
    assert (right.left, right.top, right.right, right.bottom) == (0, 0, 76, 20)
    assert (right.width, right.height) == (576, 320)
    # 没扩的那条竖边保持贴住原图边缘，零头全落在扩出去的一边。
    assert left.right == 0
    assert right.left == 0


def test_mask_marks_only_the_expanded_area():
    source = _texture((512, 512))
    frame = op.plan((512, 512), percent=25)
    canvas_bytes, mask_bytes = op.prepare(_png(source), frame)
    canvas = _open(canvas_bytes)
    mask = _open(mask_bytes)
    assert canvas.size == (768, 768)
    assert mask.size == (768, 768)
    assert canvas.mode == "RGBA"
    assert mask.mode == "L"
    # 白色是要生成的扩展区，四角都在原图之外。
    for point in ((0, 0), (767, 0), (0, 767), (767, 767), (127, 127), (640, 640)):
        assert mask.getpixel(point) == 255
    # 黑色是要保留的原图区，正好是 512x512。
    for point in ((128, 128), (639, 128), (128, 639), (639, 639), (300, 200)):
        assert mask.getpixel(point) == 0
    assert sorted(mask.getcolors()) == [(512 * 512, 0), (768 * 768 - 512 * 512, 255)]
    # 扩展区是透明的，原图区还是原来的颜色。
    assert canvas.getpixel((0, 0)) == (0, 0, 0, 0)
    assert canvas.getpixel((767, 767)) == (0, 0, 0, 0)
    assert canvas.getpixel((128, 128)) == (*source.getpixel((0, 0)), 255)
    assert canvas.getpixel((639, 639)) == (*source.getpixel((511, 511)), 255)


def test_prepare_places_the_source_at_the_offset():
    source = _texture((512, 512))
    frame = op.plan((512, 512), direction="right", percent=25)
    canvas = _open(op.prepare(_png(source), frame)[0])
    assert canvas.size == (640, 512)
    assert canvas.getpixel((300, 200)) == (*source.getpixel((300, 200)), 255)
    # 右侧是扩展区，左边一条缝也必须还是原图像素。
    assert canvas.getpixel((512, 200)) == (0, 0, 0, 0)
    assert canvas.getpixel((511, 200)) == (*source.getpixel((511, 200)), 255)
    left = op.plan((512, 512), direction="left", percent=25)
    shifted = _open(op.prepare(_png(source), left)[0])
    assert shifted.getpixel((128 + 300, 200)) == (*source.getpixel((300, 200)), 255)


def test_prepare_rejects_a_source_whose_size_does_not_match():
    frame = op.plan((512, 512), percent=25)
    with pytest.raises(ValueError) as caught:
        op.prepare(_png(_texture((500, 500))), frame)
    _assert_chinese(caught.value)
    assert "对不上" in str(caught.value)
    with pytest.raises(ValueError) as caught:
        op.prepare(b"not a real png", frame)
    _assert_chinese(caught.value)


def test_prepare_and_compose_round_trip_keeps_the_canvas_size():
    frame = op.plan((512, 512), percent=25)
    canvas_bytes, _ = op.prepare(_png(_texture((512, 512))), frame)
    assert _open(canvas_bytes).size == (frame.width, frame.height)
    merged = _open(op.compose(canvas_bytes, frame))
    assert merged.size == (frame.width, frame.height)
    assert merged.mode == "RGBA"


def test_compose_resizes_a_generated_image_to_the_canvas():
    frame = op.plan((512, 512), percent=25)
    generated = _png(Image.new("RGB", (300, 260), (250, 5, 5)))
    merged = _open(op.compose(generated, frame))
    assert merged.size == (768, 768)
    assert merged.mode == "RGB"
    assert merged.getpixel((0, 0)) == (250, 5, 5)
    assert merged.getpixel((767, 767)) == (250, 5, 5)
    # 本来就是对的原尺寸不再缩放，颜色和透明都留着。
    alpha = _png(Image.new("RGBA", (768, 768), (1, 2, 3, 128)))
    kept = _open(op.compose(alpha, frame))
    assert kept.mode == "RGBA"
    assert kept.getpixel((5, 5)) == (1, 2, 3, 128)


def test_compose_rejects_broken_bytes():
    frame = op.plan((512, 512), percent=25)
    for broken in (b"", b"not a real png"):
        with pytest.raises(ValueError) as caught:
            op.compose(broken, frame)
        _assert_chinese(caught.value)


@pytest.mark.parametrize("direction", ["north", "", "斜着", 3, None])
def test_bad_direction_is_rejected(direction):
    with pytest.raises(ValueError) as caught:
        op.plan((512, 512), direction=direction)
    _assert_chinese(caught.value)
    assert str(caught.value) == "扩图方向只有 all、left、right、up、down"


def test_direction_is_case_insensitive():
    upper = op.plan((512, 512), direction=" RIGHT ", percent=25)
    assert upper == op.plan((512, 512), direction="right", percent=25)


def test_source_longer_than_2048_is_rejected():
    for size in ((3000, 512), (512, 2049)):
        with pytest.raises(ValueError) as caught:
            op.plan(size)
        _assert_chinese(caught.value)
        assert "2048" in str(caught.value)


def test_source_too_large_to_expand_under_three_megapixels():
    with pytest.raises(ValueError) as caught:
        op.plan((2048, 1536))
    _assert_chinese(caught.value)
    assert "3 百万像素" in str(caught.value)


def test_bad_source_size_is_rejected():
    for size in ((0, 512), (512, -1), (512.0, 512), "很大"):
        with pytest.raises(ValueError) as caught:
            op.plan(size)
        _assert_chinese(caught.value)


def test_percent_must_be_a_number():
    for percent in ("很多", None, [25]):
        with pytest.raises(ValueError) as caught:
            op.plan((512, 512), percent=percent)
        _assert_chinese(caught.value)


def test_invalid_frame_is_rejected():
    source = _png(Image.new("RGB", (512, 512)))
    with pytest.raises(ValueError) as caught:
        op.prepare(source, "扩图")
    _assert_chinese(caught.value)
    with pytest.raises(ValueError) as caught:
        op.compose(source, "扩图")
    _assert_chinese(caught.value)
    misaligned = op.Frame(0, 0, 0, 0, 100, 512, "right", 25)
    with pytest.raises(ValueError) as caught:
        op.prepare(source, misaligned)
    assert "64" in str(caught.value)
    huge = op.Frame(0, 0, 0, 0, 4096, 4096, "all", 25)
    with pytest.raises(ValueError) as caught:
        op.compose(_png(Image.new("RGB", (4096, 4096))), huge)
    assert "3 百万像素" in str(caught.value)
    negative = op.Frame(-1, 0, 0, 0, 512, 512, "right", 25)
    with pytest.raises(ValueError) as caught:
        op.compose(source, negative)
    _assert_chinese(caught.value)
    inverted = op.Frame(40, 0, 40, 0, 64, 64, "right", 25)
    with pytest.raises(ValueError) as caught:
        op.compose(_png(Image.new("RGB", (64, 64))), inverted)
    assert "装不下" in str(caught.value)
    bad_percent = op.Frame(0, 0, 64, 0, 576, 512, "right", 0)
    with pytest.raises(ValueError) as caught:
        op.compose(_png(Image.new("RGB", (576, 512))), bad_percent)
    assert "百分比" in str(caught.value)


def test_hand_made_frame_cannot_smuggle_an_oversized_source():
    # 面积刚好等于 3 百万像素、能过面积校验，但原图已经超过 2048 边
    oversized = op.Frame(0, 0, 0, 0, 3072, 1024, "right", 1)
    source = _png(Image.new("RGB", (3072, 1024)))
    with pytest.raises(ValueError) as caught:
        op.prepare(source, oversized)
    _assert_chinese(caught.value)
    assert "2048" in str(caught.value)


def test_describe_reads_like_the_documented_sentence():
    assert (
        op.describe(op.plan((512, 512), direction="right", percent=25))
        == "向右扩了 25%，画布从 512x512 变成 640x512"
    )
    assert (
        op.describe(op.plan((512, 512), direction="left", percent=25))
        == "向左扩了 25%，画布从 512x512 变成 640x512"
    )
    assert (
        op.describe(op.plan((512, 512), direction="up", percent=25))
        == "向上扩了 25%，画布从 512x512 变成 512x640"
    )
    assert (
        op.describe(op.plan((512, 512), direction="down", percent=25))
        == "向下扩了 25%，画布从 512x512 变成 512x640"
    )
    assert (
        op.describe(op.plan((512, 512), percent=25))
        == "四周各扩了 25%，画布从 512x512 变成 768x768"
    )
    assert op.describe(op.plan((1024, 1024), percent=100)).startswith("四周各扩了 34%")


def test_describe_mentions_the_grid_padding_when_it_happens():
    frame = op.plan((500, 300), direction="left", percent=10)
    assert "（对齐 64 又补了 46 像素）" in op.describe(frame)
    clean = op.plan((512, 512), direction="right", percent=25)
    assert "对齐 64" not in op.describe(clean)


def test_frame_is_frozen():
    frame = op.plan((512, 512), percent=25)
    with pytest.raises(dataclasses.FrozenInstanceError):
        frame.left = 1
