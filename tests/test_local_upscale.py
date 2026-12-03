"""本机放大（local_upscale）的回归测试：尺寸精确、透明度、错误文案与耗时上限。"""

from __future__ import annotations

import io
import time
import unittest

from kira_plugin_nai_studio.core.local_upscale import LocalUpscaleError, upscale
from PIL import Image

FACTOR_MESSAGE = "本机放大只支持 2 倍或 4 倍"
UNREADABLE_MESSAGE = "这张图打不开，换一张再试"
MAX_SIDE_MESSAGE = "本机放大的尺寸上限无效"
TOO_BIG_MESSAGE = "本机放大最多到 4096 像素一边，想要更大请用接口放大"


def png_bytes(image: Image.Image, **options) -> bytes:
    """把图片编码成 PNG 字节，options 原样传给 Pillow 的 save。"""

    buffer = io.BytesIO()
    image.save(buffer, format="PNG", **options)
    return buffer.getvalue()


def opened(data: bytes) -> Image.Image:
    """把结果字节解回图片（调用方负责关闭）。"""

    image = Image.open(io.BytesIO(data))
    image.load()
    return image


def rgba_source() -> Image.Image:
    """64×64 的图：右半边不透明红色，其余部分全透明。"""

    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    image.paste((220, 40, 90, 255), (32, 0, 64, 64))
    return image


def palette_source(transparent: bool) -> Image.Image:
    """32×32 的 P 模式图：左半边索引 0（黑），右半边索引 1（红）。"""

    image = Image.new("P", (32, 32), 0)
    image.putpalette([0, 0, 0, 220, 40, 90] + [0, 0, 0] * 254)
    image.paste(1, (16, 0, 32, 32))
    if transparent:
        image.info["transparency"] = 0
    return image


class DoubleSizeTests(unittest.TestCase):
    """2 倍必须精确乘宽高，纯色也不能被重采样改掉。"""

    def test_square_512_becomes_1024(self):
        source = Image.new("RGB", (512, 512), (12, 200, 77))
        data = upscale(png_bytes(source), 2)
        self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
        with opened(data) as result:
            self.assertEqual(result.format, "PNG")
            self.assertEqual(result.size, (1024, 1024))
            self.assertEqual(result.mode, "RGB")
            self.assertEqual(result.getpixel((512, 512)), (12, 200, 77))

    def test_odd_size_does_not_round(self):
        for size in ((101, 37), (7, 1), (33, 65)):
            with self.subTest(size=size):
                data = upscale(png_bytes(Image.new("RGB", size, "white")), 2)
                with opened(data) as result:
                    self.assertEqual(result.size, (size[0] * 2, size[1] * 2))


class QuadrupleSizeTests(unittest.TestCase):
    """4 倍同样精确乘宽高，长宽不相等时也不许对调。"""

    def test_rect_300x200_becomes_1200x800(self):
        source = Image.new("RGB", (300, 200), (30, 60, 90))
        data = upscale(png_bytes(source), 4)
        with opened(data) as result:
            self.assertEqual(result.size, (1200, 800))
            self.assertEqual(result.getpixel((600, 400)), (30, 60, 90))

    def test_odd_size_does_not_round(self):
        for size in ((13, 7), (5, 3), (65, 33)):
            with self.subTest(size=size):
                data = upscale(png_bytes(Image.new("RGB", size, "white")), 4)
                with opened(data) as result:
                    self.assertEqual(result.size, (size[0] * 4, size[1] * 4))


class AlphaTests(unittest.TestCase):
    """RGBA 的透明度要原样保留，不能把透明区域合成到别的底色上。"""

    def test_rgba_alpha_is_kept(self):
        data = upscale(png_bytes(rgba_source()), 2)
        with opened(data) as result:
            self.assertEqual(result.mode, "RGBA")
            self.assertEqual(result.size, (128, 128))
            self.assertEqual(result.getchannel("A").getextrema(), (0, 255))
            self.assertEqual(result.getpixel((5, 5)), (0, 0, 0, 0))
            self.assertEqual(result.getpixel((120, 120)), (220, 40, 90, 255))

    def test_rgb_transparency_key_is_kept(self):
        source = Image.new("RGB", (32, 32), (10, 20, 30))
        source.paste((255, 0, 0), (0, 0, 16, 32))
        data = upscale(png_bytes(source, transparency=(255, 0, 0)), 2)
        with opened(data) as result:
            self.assertEqual(result.mode, "RGBA")
            self.assertEqual(result.getpixel((5, 5))[3], 0)
            self.assertEqual(result.getpixel((54, 54)), (10, 20, 30, 255))


class PaletteModeTests(unittest.TestCase):
    """P 模式要先转成 RGB/RGBA，不能让调色板模式漏到结果里。"""

    def test_palette_without_transparency_becomes_rgb(self):
        data = upscale(png_bytes(palette_source(transparent=False)), 2)
        with opened(data) as result:
            self.assertEqual(result.mode, "RGB")
            self.assertEqual(result.size, (64, 64))
            self.assertEqual(result.getpixel((10, 10)), (0, 0, 0))
            self.assertEqual(result.getpixel((54, 54)), (220, 40, 90))

    def test_palette_with_transparency_becomes_rgba(self):
        data = upscale(png_bytes(palette_source(transparent=True)), 2)
        with opened(data) as result:
            self.assertEqual(result.mode, "RGBA")
            self.assertEqual(result.getpixel((5, 5))[3], 0)
            self.assertEqual(result.getpixel((54, 54)), (220, 40, 90, 255))


class FactorValidationTests(unittest.TestCase):
    """factor 只收 2 和 4，别的值给同一句中文提示。"""

    def test_only_two_and_four_are_accepted(self):
        data = png_bytes(Image.new("RGB", (16, 16), "white"))
        for factor in (1, 3, 5, 0, -2, True, "2", 2.0, None):
            with self.subTest(factor=factor):
                with self.assertRaises(LocalUpscaleError) as caught:
                    upscale(data, factor)
                self.assertEqual(str(caught.exception), FACTOR_MESSAGE)


class UnreadableTests(unittest.TestCase):
    """空字节、垃圾字节和截断的 PNG 都要报「打不开」。"""

    def test_empty_garbage_and_truncated_png_are_unreadable(self):
        whole = png_bytes(Image.new("RGB", (64, 64), "white"))
        for data in (b"", b"not an image", whole[:40]):
            with self.subTest(data=data[:8]):
                with self.assertRaises(LocalUpscaleError) as caught:
                    upscale(data)
                self.assertEqual(str(caught.exception), UNREADABLE_MESSAGE)


class MaxSideTests(unittest.TestCase):
    """放大后超过 max_side 就拒绝，等于上限要放行，非法上限单独报错。"""

    def test_result_over_default_4096_is_rejected(self):
        source = Image.new("RGB", (2048, 2048), "white")
        with self.assertRaises(LocalUpscaleError) as caught:
            upscale(png_bytes(source), 4)
        self.assertEqual(str(caught.exception), TOO_BIG_MESSAGE)

    def test_exact_limit_is_allowed(self):
        source = Image.new("RGB", (512, 512), "white")
        data = upscale(png_bytes(source), 2, max_side=1024)
        with opened(data) as result:
            self.assertEqual(result.size, (1024, 1024))

    def test_custom_limit_reports_the_custom_number(self):
        source = Image.new("RGB", (512, 512), "white")
        expected = "本机放大最多到 1023 像素一边，想要更大请用接口放大"
        with self.assertRaises(LocalUpscaleError) as caught:
            upscale(png_bytes(source), 2, max_side=1023)
        self.assertEqual(str(caught.exception), expected)

    def test_invalid_limit_is_rejected(self):
        data = png_bytes(Image.new("RGB", (16, 16), "white"))
        for max_side in (None, 255, 0, -1, 256.0, "4096", True):
            with self.subTest(max_side=max_side):
                with self.assertRaises(LocalUpscaleError) as caught:
                    upscale(data, 2, max_side=max_side)
                self.assertEqual(str(caught.exception), MAX_SIDE_MESSAGE)


class PerformanceTests(unittest.TestCase):
    """1024×1024 放大 2 倍（含解码与 PNG 编码）要在 5 秒内完成。"""

    def test_1024_square_finishes_within_five_seconds(self):
        gradient = Image.linear_gradient("L").resize((1024, 1024), Image.Resampling.BILINEAR)
        source = Image.merge(
            "RGB",
            (
                gradient,
                gradient.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
                gradient.transpose(Image.Transpose.FLIP_TOP_BOTTOM),
            ),
        )
        payload = png_bytes(source)
        started = time.perf_counter()
        data = upscale(payload, 2)
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 5.0)
        with opened(data) as result:
            self.assertEqual(result.size, (2048, 2048))


if __name__ == "__main__":
    unittest.main()
