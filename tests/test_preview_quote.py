"""预览报价：免费额度判定与 Anlas 估价文案。"""

import unittest

from kira_plugin_nai_studio.core.domain import ImageRequest, anlas_cost, free_sample
from kira_plugin_nai_studio.main import NaiStudio

V45 = "nai-diffusion-4-5-full"
V5 = "nai-diffusion-5-full"


def request(**fields):
    values = {"model": V45, "prompt": "一只黑猫"}
    values.update(fields)
    return ImageRequest(**values)


class FreeSampleTests(unittest.TestCase):
    def test_small_single_text_picture_is_free(self):
        for width, height in ((512, 512), (832, 1216), (1216, 832), (1024, 1024)):
            with self.subTest(size=(width, height)):
                self.assertTrue(free_sample(width, height, 28))

    def test_any_paid_extra_drops_the_free_quota(self):
        cases = {
            "两张": dict(count=2),
            "图生图": dict(reference=True),
            "精准参考": dict(director=1),
            "第五个风格参考": dict(vibes=5),
            "风格编码": dict(encodings=1),
        }
        for name, extra in cases.items():
            with self.subTest(name):
                self.assertFalse(free_sample(832, 1216, 20, **extra))

    def test_over_small_steps_or_area_is_paid(self):
        self.assertFalse(free_sample(832, 1216, 29))
        self.assertFalse(free_sample(1216, 1216, 20))


class PreviewQuoteTests(unittest.TestCase):
    def test_free_picture_says_so(self):
        facts = NaiStudio.preview_facts(request(), 1)
        self.assertEqual(facts["费用"], "在免费额度内，这张不花 Anlas")

    def test_paid_picture_shows_the_number(self):
        built = request(width=1216, height=1216, steps=28)
        expected = anlas_cost(V45, 1216, 1216, 28)
        self.assertEqual(expected, 29)
        facts = NaiStudio.preview_facts(built, 1)
        self.assertEqual(facts["费用"], f"预计消耗 {expected} Anlas")

    def test_batch_shows_per_picture_and_total(self):
        built = request(width=1216, height=1216, steps=28)
        expected = anlas_cost(V45, 1216, 1216, 28)
        facts = NaiStudio.preview_facts(built, 3)
        self.assertEqual(facts["费用"], f"每张约 {expected} Anlas，3 张共 {expected * 3}")
        self.assertEqual(facts["张数"], 3)

    def test_img2img_scales_by_strength(self):
        built = request(reference="a" * 64, strength=0.5, width=1216, height=1216, steps=28)
        full = anlas_cost(V45, 1216, 1216, 28)
        facts = NaiStudio.preview_facts(built, 1)
        self.assertEqual(facts["费用"], f"按重画强度 0.5 算，预计消耗 {max(-(-full // 2), 2)} Anlas")

    def test_precise_reference_adds_five_each(self):
        built = request(
            width=1216,
            height=1216,
            steps=28,
            director=({"description": "同一个人的脸"},),
        )
        plain = NaiStudio.anlas_facts(request(width=1216, height=1216, steps=28), 1)
        charged = NaiStudio.anlas_facts(built, 1)
        self.assertEqual(
            charged,
            plain.replace(
                str(anlas_cost(V45, 1216, 1216, 28)),
                str(anlas_cost(V45, 1216, 1216, 28) + 5),
            ),
        )
        self.assertEqual(len(built.director), 1)

    def test_over_the_ceiling_is_explained(self):
        # 最大画布加满十六张精准参考再叠 SMEA，单张会冲破官方 140 上限。
        built = request(
            model=V5,
            width=2048,
            height=1024,
            steps=28,
            smea=True,
            smea_dyn=True,
            director=tuple({"description": f"第 {index} 张"} for index in range(16)),
        )
        facts = NaiStudio.preview_facts(built, 1)
        self.assertIn("140 Anlas 上限", facts["费用"])
        self.assertIn("调小尺寸", facts["费用"])

    def test_existing_fields_stay(self):
        facts = NaiStudio.preview_facts(request(), 2, ("左",), "说明一句")
        self.assertEqual(facts["状态"], "预览")
        self.assertEqual(facts["尺寸"], "832x1216")
        self.assertEqual(facts["角色位置"], "左")
        self.assertEqual(facts["说明"], "说明一句")
        self.assertIn("费用", facts)


if __name__ == "__main__":
    unittest.main()