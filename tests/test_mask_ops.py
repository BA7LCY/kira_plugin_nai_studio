"""蒙版膨胀（dilate）与闭运算（close）的回归测试。

细线圈是现实里的坑：832×1216 的 NAI 竖图上圈一个二十来像素的小目标，
latent_mask 按 8 像素吸附时整圈都能落空，直接报"圈里没有选中任何区域"；
外扩 6 像素就能留下十几个格子。闭运算负责把 1 像素的裂缝补上，同时把膨胀
多出来的边收回去，外形不会变大。参数校验（bool、小数、负数、上限 64）和
RGB/RGBA 输入的转换也一并钉住。
"""

import io
import unittest

from kira_plugin_nai_studio.core import marks
from PIL import Image, ImageDraw

# 832×1216 是 NAI 竖图的常见尺寸，latent_mask 按 8 像素吸附成 104×152。
PICTURE_SIZE = (832, 1216)
SNAP_PIXELS = 8
CELL_PIXELS = SNAP_PIXELS * SNAP_PIXELS
PIXELS_ERROR = "蒙版扩张必须是整数像素"


def blank(size=(24, 18), fill=0):
    """纯色 L 蒙版。"""
    return Image.new("L", size, fill)


def ring(size=PICTURE_SIZE, center=(416, 608), radius=10, width=3):
    """画一个 width 像素粗的白色圆环。"""
    mask = Image.new("L", size, 0)
    cx, cy = center
    ImageDraw.Draw(mask).ellipse(
        (cx - radius, cy - radius, cx + radius, cy + radius), outline=255, width=width
    )
    return mask


def gapped_ring():
    """半径 20、3 像素粗的圆环，顶部开一个 8 像素宽的缺口。"""
    mask = ring(size=(64, 64), center=(32, 32), radius=20)
    ImageDraw.Draw(mask).rectangle((28, 0, 35, 20), fill=0)
    return mask


def white_area(mask):
    """数蒙版里的白色像素。"""
    return sum(1 for value in mask.tobytes() if value)


def snapped_cells(mask, size=PICTURE_SIZE):
    """走一遍 latent_mask，返回吸附后剩下的格子数；被判空时返回 0。"""
    try:
        snapped = marks.latent_mask(mask, *size)
    except ValueError:
        return 0
    return white_area(snapped) // CELL_PIXELS


class ThinRingTests(unittest.TestCase):
    """现实场景：细圈被判空，膨胀几像素之后能留下来。"""

    def test_thin_ring_is_dropped_by_the_eight_pixel_snap(self):
        thin = ring()
        self.assertGreater(white_area(thin), 100)  # 圈确实画出来了
        with self.assertRaises(ValueError) as caught:
            marks.latent_mask(thin, *PICTURE_SIZE)
        self.assertEqual(str(caught.exception), "圈里没有选中任何区域")

    def test_dilate_brings_the_thin_ring_back(self):
        grown = marks.dilate_mask(ring(), 6)
        self.assertEqual(grown.size, PICTURE_SIZE)
        self.assertEqual(grown.mode, "L")
        self.assertGreaterEqual(snapped_cells(grown), 8)


class DilateTests(unittest.TestCase):
    def test_dilate_grows_the_mask_by_the_pixel_count(self):
        square = blank((64, 64), 0)
        ImageDraw.Draw(square).rectangle((16, 16, 47, 47), fill=255)
        self.assertEqual(square.getbbox(), (16, 16, 48, 48))
        self.assertEqual(marks.dilate_mask(square, 1).getbbox(), (15, 15, 49, 49))
        self.assertEqual(marks.dilate_mask(square, 3).getbbox(), (13, 13, 51, 51))

    def test_zero_pixels_returns_a_copy(self):
        mask = ring(size=(64, 64), center=(32, 32), radius=20)
        for shaped in (marks.dilate_mask(mask, 0), marks.close_mask(mask, 0)):
            self.assertEqual(shaped.size, mask.size)
            self.assertEqual(shaped.mode, "L")
            self.assertEqual(shaped.tobytes(), mask.tobytes())
            self.assertIsNot(shaped, mask)

    def test_all_black_and_all_white_masks_are_kept(self):
        for fill in (0, 255):
            for pixels in (0, 1, 3, 64):
                for shaped in (
                    marks.dilate_mask(blank((24, 18), fill), pixels),
                    marks.close_mask(blank((24, 18), fill), pixels),
                ):
                    self.assertEqual(shaped.size, (24, 18))
                    self.assertEqual(shaped.mode, "L")
                    self.assertEqual(set(shaped.tobytes()), {fill})

    def test_more_than_64_pixels_is_clamped_to_64(self):
        # 白点在左上角：夹到 64 时 x=64 变白、x=65 还是黑；没夹住的话 x=65 也会白。
        mask = blank((70, 3), 0)
        ImageDraw.Draw(mask).line((0, 0, 0, 2), fill=255)
        clamped = marks.dilate_mask(mask, 64)
        self.assertEqual(clamped.getpixel((64, 1)), 255)
        self.assertEqual(clamped.getpixel((65, 1)), 0)
        for pixels in (65, 1000):
            self.assertEqual(marks.dilate_mask(mask, pixels).tobytes(), clamped.tobytes())
        closed_far = marks.close_mask(mask, 1000)
        self.assertEqual(closed_far.tobytes(), marks.close_mask(mask, 64).tobytes())

    def test_bad_pixel_counts_raise_the_chinese_error(self):
        mask = blank((16, 16), 255)
        calls = (
            marks.dilate_mask,
            marks.close_mask,
            lambda mask, value: marks.brush_mask(mask, dilate=value),
            lambda mask, value: marks.brush_mask(mask, close=value),
        )
        for bad in (True, False, 2.0, 1.5, "3", None, -1, -64):
            for call in calls:
                with self.assertRaises(ValueError) as caught:
                    call(mask, bad)
                self.assertEqual(str(caught.exception), PIXELS_ERROR)

    def test_rgb_and_rgba_inputs_come_back_as_gray(self):
        rgb = Image.new("RGB", (32, 24), (255, 255, 255))
        ImageDraw.Draw(rgb).rectangle((8, 6, 20, 18), fill=(0, 0, 0))
        shaped = marks.dilate_mask(rgb, 2)
        self.assertEqual(shaped.mode, "L")
        self.assertEqual(shaped.size, (32, 24))
        self.assertEqual(shaped.getpixel((16, 12)), 0)  # 黑块中心还是黑的
        self.assertEqual(shaped.getpixel((0, 0)), 255)
        # RGBA 只按 RGB 分量转灰度，透明通道不参与：全透明白色仍是 255
        transparent = Image.new("RGBA", (16, 16), (255, 255, 255, 0))
        self.assertEqual(set(marks.close_mask(transparent, 2).tobytes()), {255})


class CloseTests(unittest.TestCase):
    def test_close_fills_a_one_pixel_crack(self):
        cracked = blank((64, 64), 0)
        ImageDraw.Draw(cracked).rectangle((16, 16, 47, 47), fill=255)
        ImageDraw.Draw(cracked).line((32, 16, 32, 47), fill=0, width=1)
        self.assertEqual(white_area(cracked), 32 * 32 - 32)
        filled = marks.close_mask(cracked, 1)
        self.assertEqual(white_area(filled), 32 * 32)
        self.assertEqual(filled.getbbox(), (16, 16, 48, 48))  # 边没被撑大

    def test_close_only_fills_cracks_narrower_than_double_the_pixels(self):
        # 闭运算的窗口是 2×pixels+1，所以缝宽 ≤ 2×pixels 才补得上。
        for width, pixels, expected in ((3, 1, 740), (3, 2, 800), (4, 2, 800)):
            cracked = blank((40, 20), 255)
            ImageDraw.Draw(cracked).line((20, 0, 20, 19), fill=0, width=width)
            self.assertEqual(white_area(marks.close_mask(cracked, pixels)), expected)


class BrushTests(unittest.TestCase):
    def test_brush_closes_before_it_dilates(self):
        # 3 像素粗的圈上开 8 像素的缺口：闭运算的 7 像素窗口补不上，
        # 先闭后胀缺口还剩 2 像素；反过来膨胀先把它挤到 2 像素，闭运算就顺手填死了。
        gap = gapped_ring()
        self.assertEqual(gap.getpixel((32, 13)), 0)
        self.assertEqual(marks.brush_mask(gap, close=3, dilate=3).getpixel((32, 13)), 0)
        narrowed = marks.dilate_mask(gap, 3)
        self.assertEqual(narrowed.getpixel((32, 13)), 0)  # 只剩 2 像素的缝
        self.assertEqual(marks.close_mask(narrowed, 3).getpixel((32, 13)), 255)

    def test_brush_matches_the_single_step_calls(self):
        gap = gapped_ring()
        both = marks.brush_mask(gap, close=3, dilate=3)
        self.assertEqual(both.tobytes(), marks.dilate_mask(marks.close_mask(gap, 3), 3).tobytes())
        self.assertEqual(
            marks.brush_mask(gap, close=3).tobytes(), marks.close_mask(gap, 3).tobytes()
        )
        self.assertEqual(
            marks.brush_mask(gap, dilate=3).tobytes(), marks.dilate_mask(gap, 3).tobytes()
        )

    def test_brush_without_options_returns_the_same_mask(self):
        mask = ring(size=(64, 64), center=(32, 32), radius=20)
        self.assertIs(marks.brush_mask(mask), mask)
        self.assertIs(marks.brush_mask(mask, dilate=0, close=0), mask)
        rgb = Image.new("RGB", (8, 8), 255)
        self.assertIs(marks.brush_mask(rgb), rgb)  # 不折腾时连模式都不换


class SavedMaskTests(unittest.TestCase):
    @staticmethod
    def picture(image, format="PNG"):
        output = io.BytesIO()
        image.save(output, format=format)
        return output.getvalue()

    def test_saved_gray_mask_is_binary_and_does_not_grow(self):
        mask = blank((24, 18))
        ImageDraw.Draw(mask).rectangle((4, 3, 8, 7), fill=200)
        result = marks.from_mask(self.picture(mask), mask.size)
        self.assertTrue(result.found)
        self.assertEqual(result.kind, "asset")
        self.assertEqual(result.mask.mode, "L")
        self.assertEqual(result.mask.getbbox(), (4, 3, 9, 8))
        self.assertEqual(set(result.mask.tobytes()), {0, 255})

    def test_rgb_and_rgba_gray_masks_keep_only_visible_white(self):
        for mode in ("RGB", "RGBA"):
            image = Image.new(mode, (8, 8), (0, 0, 0) if mode == "RGB" else (255, 255, 255, 0))
            ImageDraw.Draw(image).rectangle((2, 2, 5, 5), fill=(255, 255, 255) if mode == "RGB" else (255, 255, 255, 255))
            with self.subTest(mode=mode):
                result = marks.from_mask(self.picture(image), image.size)
                self.assertEqual(result.mask.getbbox(), (2, 2, 6, 6))
                self.assertEqual(result.mask.getpixel((0, 0)), 0)

    def test_empty_color_wrong_size_and_non_png_masks_are_rejected(self):
        cases = (
            (self.picture(blank()), (24, 18), "蒙版是空的"),
            (self.picture(Image.new("RGB", (24, 18), "red")), (24, 18), "彩色图"),
            (self.picture(blank(fill=255)), (32, 32), "尺寸"),
            (self.picture(blank(fill=255), "JPEG"), (24, 18), "黑白 PNG"),
            (b"not an image", (24, 18), "无法读取"),
        )
        for data, size, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                marks.from_mask(data, size)

    def test_an_explicit_full_mask_is_allowed(self):
        result = marks.from_mask(self.picture(blank(fill=255)), (24, 18))
        self.assertEqual(set(result.mask.tobytes()), {255})


if __name__ == "__main__":
    unittest.main()
