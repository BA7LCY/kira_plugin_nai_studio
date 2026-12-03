"""非聚焦贴回的像素边界：羽化不能越过原蒙版。"""

import io
import unittest

from kira_plugin_nai_studio.core import marks
from PIL import Image, ImageDraw


def png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


class MaskCompositeBoundaryTests(unittest.TestCase):
    def assert_boundary(self, source, generated, mask):
        mode = "RGBA" if "A" in source.getbands() or "transparency" in source.info else "RGB"
        original = source.convert(mode)
        selected = mask.convert("L").resize(source.size, Image.Resampling.NEAREST)
        with Image.open(io.BytesIO(marks.composite(png(source), png(generated), mask))) as image:
            self.assertEqual(image.mode, mode)
            result = image.convert(mode)
        self.assertEqual(result.size, source.size)
        changed_inside = 0
        for y in range(source.height):
            for x in range(source.width):
                if selected.getpixel((x, y)) == 0:
                    self.assertEqual(result.getpixel((x, y)), original.getpixel((x, y)), (x, y))
                elif result.getpixel((x, y)) != original.getpixel((x, y)):
                    changed_inside += 1
        if selected.getbbox():
            self.assertGreater(changed_inside, 0)
        return result

    def test_feather_neighborhood_does_not_change_any_outside_pixel(self):
        source = Image.new("RGB", (96, 64), (34, 136, 102))
        mask = Image.new("L", source.size, 0)
        ImageDraw.Draw(mask).rectangle((24, 16, 71, 47), fill=255)
        before = mask.tobytes()
        self.assert_boundary(source, Image.new("RGB", source.size, "red"), mask)
        self.assertEqual(mask.tobytes(), before)

    def test_edge_touching_selection_preserves_the_other_side(self):
        source = Image.new("RGB", (64, 64), "blue")
        mask = Image.new("L", source.size, 0)
        ImageDraw.Draw(mask).rectangle((0, 0, 15, 63), fill=255)
        self.assert_boundary(source, Image.new("RGB", source.size, "red"), mask)

    def test_mask_and_generated_size_mapping_keeps_the_same_boundary(self):
        source = Image.new("RGB", (96, 64), "blue")
        mask = Image.new("L", (48, 32), 0)
        ImageDraw.Draw(mask).rectangle((12, 8, 31, 23), fill=255)
        self.assert_boundary(source, Image.new("RGB", (192, 128), "red"), mask)

    def test_white_mask_can_replace_every_pixel(self):
        source = Image.new("RGB", (64, 64), "blue")
        result = self.assert_boundary(
            source, Image.new("RGB", source.size, "red"), Image.new("L", source.size, 255)
        )
        self.assertEqual(result.tobytes(), Image.new("RGB", source.size, "red").tobytes())

    def test_black_mask_keeps_every_pixel(self):
        source = Image.new("RGB", (64, 64), "blue")
        result = self.assert_boundary(
            source, Image.new("RGB", source.size, "red"), Image.new("L", source.size, 0)
        )
        self.assertEqual(result.tobytes(), source.tobytes())

    def test_gray_selected_pixels_still_keep_black_neighbors(self):
        source = Image.new("RGB", (64, 64), "blue")
        mask = Image.new("L", source.size, 0)
        ImageDraw.Draw(mask).rectangle((16, 16, 47, 47), fill=128)
        self.assert_boundary(source, Image.new("RGB", source.size, "red"), mask)

    def test_rgba_keeps_alpha_and_colors_outside_selection(self):
        source = Image.new("RGBA", (64, 64), (23, 99, 177, 80))
        source.putpixel((0, 0), (31, 7, 51, 0))
        mask = Image.new("L", source.size, 0)
        ImageDraw.Draw(mask).rectangle((16, 16, 47, 47), fill=255)
        self.assert_boundary(source, Image.new("RGB", source.size, "red"), mask)
        self.assertEqual(marks._open(png(source)).mode, "RGB")

    def test_palette_transparency_is_preserved_outside_selection(self):
        source = Image.new("P", (64, 64), 0)
        source.putpalette([3, 80, 123, 60, 90, 150] + [0] * (768 - 6))
        source.info["transparency"] = 0
        mask = Image.new("L", source.size, 0)
        ImageDraw.Draw(mask).rectangle((16, 16, 47, 47), fill=255)
        self.assert_boundary(source, Image.new("RGB", source.size, "red"), mask)
