"""像素对齐（pixel_snap）的回归测试：认格子、调色板、放大与错误语义。

真实输入是「被最近邻放大过的像素画」，所以在测试里直接把小图用 NEAREST 放大，
模拟官方要处理的那类图；错误分支用渐变噪声图、全透明图和坏字节来覆盖。
性能用例按任务书的上限断言（512×512 不超过 2 秒、1024×1024 不超过 8 秒），默认就跑。
"""

from __future__ import annotations

import io
import random
import time
import unittest

from kira_plugin_nai_studio.core.pixel_snap import (
    PixelSnapError,
    PixelSnapOptions,
    snap,
    snap_image,
)
from PIL import Image

NO_GRID_MESSAGE = "这张图里没找出像素格子，像素对齐只适合像素画"
BLANK_MESSAGE = "这张图整幅透明，没有可对齐的像素"
UNREADABLE_MESSAGE = "这张图打不开，换一张再试"
NOT_IMAGE_MESSAGE = "传进来的不是一张图片"


def noise_art(cells: int, seed: int = 1) -> Image.Image:
    """cells×cells 的随机色块像素画：一格一个随机色。"""

    rnd = random.Random(seed)
    image = Image.new("RGB", (cells, cells))
    image.putdata(
        [(rnd.randrange(256), rnd.randrange(256), rnd.randrange(256)) for _ in range(cells * cells)]
    )
    return image


def nearest_upscaled(cells: int, scale: int, seed: int = 1) -> Image.Image:
    """把 cells×cells 的像素画按 scale 倍最近邻放大，模拟用户上传的图。"""

    return noise_art(cells, seed).resize((cells * scale, cells * scale), Image.NEAREST)


def png_bytes(image: Image.Image) -> bytes:
    """把图片编码成 PNG 字节。"""

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def gradient_noise(size: int = 160, seed: int = 2) -> Image.Image:
    """普通插画：渐变叠随机噪点，没有任何格子。"""

    rnd = random.Random(seed)
    image = Image.new("RGB", (size, size))
    image.putdata(
        [
            (
                max(0, min(255, x * 255 // (size - 1) + rnd.randint(-40, 40))),
                max(0, min(255, y * 255 // (size - 1) + rnd.randint(-40, 40))),
                max(0, min(255, 128 + rnd.randint(-40, 40))),
            )
            for y in range(size)
            for x in range(size)
        ]
    )
    return image


def color_count(image: Image.Image) -> int:
    """数一张图里的颜色数（不用已弃用的 getdata）。"""

    colors = image.convert("RGB").getcolors(maxcolors=1 << 20)
    return len(colors) if colors else 1 << 20


class NearestUpscaledTests(unittest.TestCase):
    """合成像素画（16×16 放大 8 倍）应当还原成 16×16。"""

    def test_eight_pixel_grid_is_recognized_and_size_restored(self):
        result = snap_image(nearest_upscaled(16, 8))
        self.assertEqual(result.size, (16, 16))
        self.assertEqual(result.mode, "RGBA")

    def test_every_cell_keeps_its_original_color(self):
        source = noise_art(16)
        result = snap_image(nearest_upscaled(16, 8), PixelSnapOptions(palette="off"))
        self.assertEqual(result.size, source.size)
        self.assertEqual(result.convert("RGB").tobytes(), source.tobytes())

    def test_bytes_api_returns_a_png(self):
        blob = snap(png_bytes(nearest_upscaled(16, 8)))
        self.assertTrue(blob.startswith(b"\x89PNG\r\n\x1a\n"))
        with Image.open(io.BytesIO(blob)) as opened:
            self.assertEqual(opened.size, (16, 16))
            self.assertEqual(opened.mode, "RGBA")

    def test_avoid_over_refining_still_restores_the_same_size(self):
        result = snap_image(nearest_upscaled(16, 8), PixelSnapOptions(avoid_over_refining=True))
        self.assertEqual(result.size, (16, 16))

    def test_sprite_with_transparent_border_is_not_split_into_big_cells(self):
        sprite = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
        drawing = sprite.copy()
        drawing.paste((200, 40, 90, 255), (4, 4, 12, 12))
        drawing.putpixel((5, 5), (30, 220, 60, 255))
        scaled = drawing.resize((128, 128), Image.NEAREST)
        result = snap_image(scaled)
        self.assertEqual(result.size, (16, 16))
        self.assertEqual(result.getpixel((0, 0))[3], 0)
        self.assertEqual(result.getpixel((10, 10)), (200, 40, 90, 255))

    def test_input_image_is_not_modified(self):
        image = nearest_upscaled(16, 8)
        before = image.tobytes()
        snap_image(image)
        self.assertEqual(image.size, (128, 128))
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.tobytes(), before)


class PaletteTests(unittest.TestCase):
    """palette off/auto/custom 三种都要能出图且尺寸正确。"""

    def test_off_auto_custom_all_produce_the_same_size(self):
        image = nearest_upscaled(16, 8)
        for mode in ("off", "auto", "custom"):
            with self.subTest(palette=mode):
                result = snap_image(image, PixelSnapOptions(palette=mode, colors=16))
                self.assertEqual(result.size, (16, 16))
                self.assertEqual(result.mode, "RGBA")

    def test_off_keeps_the_original_colors(self):
        source = noise_art(16)
        result = snap_image(nearest_upscaled(16, 8), PixelSnapOptions(palette="off"))
        self.assertEqual(color_count(result), color_count(source))

    def test_custom_reduces_to_the_requested_color_count(self):
        result = snap_image(nearest_upscaled(16, 8), PixelSnapOptions(palette="custom", colors=16))
        self.assertLessEqual(color_count(result), 16)

    def test_auto_stays_within_256_colors(self):
        result = snap_image(nearest_upscaled(16, 8), PixelSnapOptions(palette="auto"))
        self.assertLessEqual(color_count(result), 256)


class UpscaleTests(unittest.TestCase):
    """upscale=True 时按官方公式放大回接近原尺寸。"""

    def test_upscale_restores_the_original_size(self):
        result = snap_image(nearest_upscaled(16, 8), PixelSnapOptions(upscale=True))
        self.assertEqual(result.size, (128, 128))

    def test_upscale_rounds_like_the_official_formula(self):
        # 150 / 16 不是整数：round((150/16 + 150/16) / 2) = 9，所以是 144。
        image = noise_art(16).resize((150, 150), Image.NEAREST)
        plain = snap_image(image)
        self.assertEqual(plain.size, (16, 16))
        self.assertEqual(snap_image(image, PixelSnapOptions(upscale=True)).size, (144, 144))


class RejectionTests(unittest.TestCase):
    """认不出格子或读不进来的图，要抛能直接展示给用户的中文错误。"""

    def test_gradient_noise_is_rejected(self):
        with self.assertRaises(PixelSnapError) as caught:
            snap_image(gradient_noise())
        self.assertEqual(str(caught.exception), NO_GRID_MESSAGE)

    def test_flat_illustration_is_rejected(self):
        with self.assertRaises(PixelSnapError) as caught:
            snap_image(Image.new("RGB", (64, 64), (30, 60, 90)))
        self.assertEqual(str(caught.exception), NO_GRID_MESSAGE)

    def test_fully_transparent_image_is_rejected(self):
        with self.assertRaises(PixelSnapError) as caught:
            snap(png_bytes(Image.new("RGBA", (64, 64), (0, 0, 0, 0))))
        self.assertEqual(str(caught.exception), BLANK_MESSAGE)

    def test_corrupt_bytes_are_rejected(self):
        with self.assertRaises(PixelSnapError) as caught:
            snap(b"\x89PNG\r\n\x1a\n not really a picture")
        self.assertEqual(str(caught.exception), UNREADABLE_MESSAGE)

    def test_empty_or_text_bytes_are_rejected(self):
        for blob in (b"", b"hello world", "not bytes"):
            with self.subTest(blob=blob):
                with self.assertRaises(PixelSnapError) as caught:
                    snap(blob)
                self.assertEqual(str(caught.exception), UNREADABLE_MESSAGE)

    def test_snap_image_rejects_non_images(self):
        with self.assertRaises(PixelSnapError) as caught:
            snap_image("not an image")
        self.assertEqual(str(caught.exception), NOT_IMAGE_MESSAGE)


class OptionValidationTests(unittest.TestCase):
    """选项填错时给出能直接照做的中文提示。"""

    def test_custom_color_count_is_range_checked(self):
        for colors in (8, 15, 257):
            with self.subTest(colors=colors):
                with self.assertRaises(PixelSnapError):
                    PixelSnapOptions(palette="custom", colors=colors)

    def test_unknown_palette_mode_is_rejected(self):
        with self.assertRaises(PixelSnapError):
            PixelSnapOptions(palette="posterize")

    def test_default_options_are_the_documented_ones(self):
        options = PixelSnapOptions()
        self.assertEqual(options.palette, "auto")
        self.assertEqual(options.colors, 64)
        self.assertFalse(options.avoid_over_refining)
        self.assertFalse(options.upscale)


class PerformanceTests(unittest.TestCase):
    """512×512 要在 2 秒内、1024×1024 要在 8 秒内跑完（含 PNG 编解码）。"""

    def test_512_square_finishes_within_two_seconds(self):
        blob = png_bytes(nearest_upscaled(64, 8))
        started = time.perf_counter()
        result = snap(blob)
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 2.0)
        with Image.open(io.BytesIO(result)) as opened:
            self.assertEqual(opened.size, (64, 64))

    def test_1024_square_finishes_within_eight_seconds(self):
        blob = png_bytes(nearest_upscaled(128, 8))
        started = time.perf_counter()
        result = snap(blob)
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 8.0)
        with Image.open(io.BytesIO(result)) as opened:
            self.assertEqual(opened.size, (128, 128))


if __name__ == "__main__":
    unittest.main()
