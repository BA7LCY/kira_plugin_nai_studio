"""图片工具的 Anlas 估价：与官方 augment 计价一致。"""

import unittest

from kira_plugin_nai_studio.core.domain import augment_cost


class FormulaTests(unittest.TestCase):
    def test_a_small_picture_is_billed_the_official_base_price(self):
        # 512×512 在官网上色是 5 Anlas。
        self.assertEqual(augment_cost(512, 512, "colorize"), 5)
        self.assertEqual(augment_cost(512, 512, "emotion"), 5)
        self.assertEqual(augment_cost(512, 512, "lineart"), 5)

    def test_the_canvas_size_decides_the_price(self):
        # 832×1216 在官网上色 20、去背景 65。
        self.assertEqual(augment_cost(832, 1216, "colorize"), 20)
        self.assertEqual(augment_cost(832, 1216, "bg-removal"), 65)

    def test_tiny_pictures_never_go_below_the_billed_area(self):
        # 官方把计费面积兜到 65536 像素，16×16 和 256×256 一个价。
        self.assertEqual(augment_cost(16, 16, "colorize"), 2)
        self.assertEqual(augment_cost(256, 256, "colorize"), 2)
        self.assertEqual(augment_cost(16, 16, "bg-removal"), 11)

    def test_opus_makes_small_pictures_free_but_not_background_removal(self):
        self.assertEqual(augment_cost(1024, 1024, "colorize", opus=True), 0)
        self.assertEqual(augment_cost(1024, 1024, "bg-removal", opus=True), 65)
        # 超过 1MP 就不再免费。
        self.assertEqual(augment_cost(1216, 1216, "colorize", opus=True), 29)

    def test_background_removal_is_three_runs_plus_five(self):
        for width, height in ((512, 512), (832, 1216), (1024, 1024)):
            base = augment_cost(width, height, "colorize")
            self.assertEqual(augment_cost(width, height, "bg-removal"), base * 3 + 5)

    def test_picture_tools_do_not_stop_at_the_sample_ceiling(self):
        # 官方图片工具没有 140 上限，去背景在大图上可以更贵。
        self.assertEqual(augment_cost(2048, 2048, "colorize"), 80)
        self.assertEqual(augment_cost(2048, 2048, "bg-removal"), 245)


if __name__ == "__main__":
    unittest.main()
