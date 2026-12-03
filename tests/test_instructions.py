"""The instructions are the plugin's only contract with the model."""

import unittest

from kira_plugin_nai_studio.core import instructions


class PromptContractTests(unittest.TestCase):
    def test_nai4_asks_for_english_on_the_first_attempt(self):
        text = instructions.prompt_description(["nai-diffusion-4-5-full"])
        self.assertIn("英文", text)
        self.assertIn("一次写对", text)

    def test_a_mixed_model_list_still_warns_about_nai4(self):
        text = instructions.prompt_description(
            ["nai-diffusion-4-5-full", "nai-diffusion-5-full"]
        )
        self.assertIn("使用 nai4 时仍只写英文绘图 tags", text)

    def test_v5_alone_keeps_chinese_allowed(self):
        text = instructions.prompt_description(["nai-diffusion-5-full"])
        self.assertIn("可以直接使用中文", text)
        self.assertNotIn("一次写对", text)


class NumberingContractTests(unittest.TestCase):
    def test_candidate_images_are_counted_not_prefixed(self):
        text = instructions.TOOL_DESCRIPTIONS["nai"]
        self.assertIn("候选图按「第几张」算、从 1 开始", text)
        self.assertIn("资源编号只认 nai- 开头", text)
        self.assertIn("不要猜", text)

    def test_no_other_plugin_name_leaks_into_the_prompt(self):
        text = " ".join(
            [instructions.PROMPT_DESCRIPTION, *instructions.TOOL_DESCRIPTIONS.values()]
        )
        for name in ("aiimg", "selfie", "img-"):
            self.assertNotIn(name, text)


class InspectContractTests(unittest.TestCase):
    def test_inspect_says_the_prompt_can_be_reused_whole(self):
        text = instructions.TOOL_DESCRIPTIONS["nai_inspect"]
        self.assertIn("完整原文", text)
        self.assertIn("不要自己删减或改写", text)
