"""按会话和基础模型记住六项采样设置的单元回归。"""

import unittest
from types import SimpleNamespace

from kira_plugin_nai_studio.core import sampling_memory


def request(**overrides):
    values = {
        "steps": 23,
        "scale": 5.0,
        "cfg_rescale": 0.0,
        "sampler": "k_euler_ancestral",
        "noise_schedule": "karras",
        "variety_plus": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class KeyTests(unittest.TestCase):
    def test_a_chat_and_a_model_each_get_their_own_record(self):
        state = {}
        state.update(sampling=sampling_memory.remember(state, "qq:gm:group", "nai5", request(steps=12)))
        state["sampling"] = sampling_memory.remember(state, "qq:gm:group", "nai4", request(steps=30))
        state["sampling"] = sampling_memory.remember(state, "qq:dm:friend", "nai5", request(steps=40))
        self.assertEqual(sampling_memory.recall(state, "qq:gm:group", "nai5")["steps"], 12)
        self.assertEqual(sampling_memory.recall(state, "qq:gm:group", "nai4")["steps"], 30)
        self.assertEqual(sampling_memory.recall(state, "qq:dm:friend", "nai5")["steps"], 40)
        self.assertEqual(sampling_memory.recall(state, "qq:gm:group", "nai4c"), {})

    def test_the_same_chat_and_model_keeps_only_the_newest_values(self):
        state = {"sampling": sampling_memory.remember({}, "qq:gm:group", "nai5", request(steps=12))}
        state["sampling"] = sampling_memory.remember(state, "qq:gm:group", "nai5", request(steps=33, sampler="k_dpmpp_2m"))
        self.assertEqual(len(state["sampling"]), 1)
        kept = sampling_memory.recall(state, "qq:gm:group", "nai5")
        self.assertEqual(kept["steps"], 33)
        self.assertEqual(kept["sampler"], "k_dpmpp_2m")

    def test_only_the_six_sampling_fields_are_stored(self):
        state = {"sampling": sampling_memory.remember({}, "qq:gm:group", "nai5", request())}
        entry = state["sampling"][sampling_memory.key("qq:gm:group", "nai5")]
        self.assertEqual(set(entry), set(sampling_memory.SAMPLING_FIELDS))

    def test_the_oldest_record_leaves_when_the_limit_is_reached(self):
        state = {}
        for index in range(sampling_memory.LIMIT + 1):
            state["sampling"] = sampling_memory.remember(
                state, f"qq:gm:group{index}", "nai5", request(steps=index)
            )
        self.assertEqual(len(state["sampling"]), sampling_memory.LIMIT)
        self.assertNotIn(sampling_memory.key("qq:gm:group0", "nai5"), state["sampling"])
        self.assertIn(
            sampling_memory.key(f"qq:gm:group{sampling_memory.LIMIT}", "nai5"), state["sampling"]
        )

    def test_broken_state_reads_as_no_memory(self):
        self.assertEqual(sampling_memory.recall(None, "qq:gm:group", "nai5"), {})
        self.assertEqual(sampling_memory.recall({}, "qq:gm:group", "nai5"), {})
        self.assertEqual(sampling_memory.recall({"sampling": "x"}, "qq:gm:group", "nai5"), {})


class WordingTests(unittest.TestCase):
    def test_numbers_read_like_a_person_wrote_them(self):
        self.assertEqual(sampling_memory.plain(3.0), "3")
        self.assertEqual(sampling_memory.plain(4.5), "4.5")
        self.assertEqual(sampling_memory.plain("karras"), "karras")
        self.assertEqual(
            sampling_memory.describe({
                "steps": 12, "scale": 7.5, "cfg_rescale": 0.2,
                "sampler": "k_euler", "noise_schedule": "native", "variety_plus": True,
            }),
            "12 步，CFG 7.5，重缩放 0.2，采样 k_euler，噪声 native，加变化",
        )
        self.assertEqual(
            sampling_memory.describe({"sampler": "k_euler", "variety_plus": False}),
            "采样 k_euler，不加变化",
        )


if __name__ == "__main__":
    unittest.main()
