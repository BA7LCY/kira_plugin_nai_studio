import unittest
from datetime import datetime

from kira_plugin_nai_studio.core import search


def job(identity, prompt, created, *, preset="", fragments=(), state="done"):
    return {
        "id": identity,
        "state": state,
        "created": created,
        "preset": preset,
        "fragments": list(fragments),
        "request": {"prompt": prompt, "negative_prompt": "lowres"},
    }


MOMENT = datetime(2026, 11, 6, 12, 0, 0)


class TermTests(unittest.TestCase):
    def test_terms_split_on_commas_and_ignore_case_and_spacing(self):
        self.assertEqual(search.split_terms("White  Dress, GIRL"), ["white dress", "girl"])
        self.assertEqual(search.split_terms("  "), [])
        self.assertEqual(search.split_terms(""), [])

    def test_every_term_has_to_match(self):
        rows = [job("a" * 32, "1girl, white dress", MOMENT.timestamp())]
        self.assertEqual(len(search.rank(rows, query="white dress", now=MOMENT)), 1)
        self.assertEqual(len(search.rank(rows, query="white dress, girl", now=MOMENT)), 1)
        self.assertEqual(search.rank(rows, query="white dress, beach", now=MOMENT), [])

    def test_repeated_tags_come_before_newer_pictures(self):
        old = job("a" * 32, "1girl, white dress, beach, beach", 1000.0)
        new = job("b" * 32, "1girl, white dress, beach", 2000.0)
        hits = search.rank([new, old], query="white dress, beach", now=MOMENT)
        self.assertEqual([item["id"] for item in hits], ["a" * 32, "b" * 32])

    def test_style_preset_name_is_searchable(self):
        rows = [job("a" * 32, "1girl", 1000.0, preset="星野画风")]
        self.assertEqual(len(search.rank(rows, query="星野画风", now=MOMENT)), 1)

    def test_tag_boundaries_stop_cat_from_matching_catalog(self):
        row = job("a" * 32, "catalog, bobcat, cat_ears, cat", 1000.0)
        self.assertEqual(search.score(row, ["cat"]), 2)
        self.assertEqual(len(search.rank([row], query="catalog", now=MOMENT)), 1)
        self.assertEqual(search.rank([row], query="bob", now=MOMENT), [])

    def test_preset_name_hits_outrank_prompt_hits(self):
        style = job("a" * 32, "1girl", 1000.0, preset="星野画风")
        prompt = job("b" * 32, "星野画风, 星野画风, 星野画风", 5000.0)
        hits = search.rank([prompt, style], query="星野画风", now=MOMENT)
        self.assertEqual([item["id"] for item in hits], ["a" * 32, "b" * 32])

    def test_chinese_terms_hit_chinese_preset_names_and_split_on_full_width_commas(self):
        self.assertEqual(search.split_terms("星野画风，白裙"), ["星野画风", "白裙"])
        rows = [
            job("a" * 32, "1girl", 1000.0, preset="星野画风"),
            job("b" * 32, "1girl, 白裙", 1000.0),
            job("c" * 32, "1girl, 白裙, 猫耳", 1000.0),
        ]
        hits = search.rank(rows, query="星野画风，白裙", now=MOMENT)
        self.assertEqual(hits, [])
        self.assertEqual(len(search.rank(rows, query="白裙", now=MOMENT)), 2)


class FilterTests(unittest.TestCase):
    def test_kind_reads_the_categories_of_used_fragments(self):
        rows = [
            job("a" * 32, "1girl", 1000.0, fragments=[{"name": "青眼", "category": "character"}]),
            job("b" * 32, "1girl", 1000.0, fragments=[{"name": "白裙", "category": "clothing"}]),
        ]
        hits = search.rank(rows, kind="character", now=MOMENT)
        self.assertEqual([item["id"] for item in hits], ["a" * 32])

    def test_kind_rejects_unknown_names(self):
        with self.assertRaises(ValueError):
            search.rank([], kind="hair", now=MOMENT)

    def test_kind_reads_a_top_level_category_too(self):
        scene = job("a" * 32, "1girl", 1000.0)
        scene["category"] = "scene"
        rows = [scene, job("b" * 32, "1girl", 1000.0)]
        hits = search.rank(rows, kind="scene", now=MOMENT)
        self.assertEqual([item["id"] for item in hits], ["a" * 32])

    def test_days_ago_counts_local_calendar_days(self):
        today = datetime(2026, 11, 6, 9, 0).timestamp()
        yesterday = datetime(2026, 11, 5, 23, 0).timestamp()
        rows = [job("a" * 32, "1girl", today), job("b" * 32, "1girl", yesterday)]
        hits = search.rank(rows, days_ago=1, now=MOMENT)
        self.assertEqual([item["id"] for item in hits], ["b" * 32])
        hits = search.rank(rows, days_ago=0, now=MOMENT)
        self.assertEqual([item["id"] for item in hits], ["a" * 32])

    def test_date_needs_the_written_form(self):
        with self.assertRaises(ValueError):
            search.rank([], date="昨天", now=MOMENT)
        rows = [job("a" * 32, "1girl", datetime(2026, 10, 31, 8, 0).timestamp())]
        self.assertEqual(len(search.rank(rows, date="2026-10-31", now=MOMENT)), 1)

    def test_date_is_a_whole_local_day(self):
        start = datetime(2026, 11, 5, 0, 0).timestamp()
        inside = job("a" * 32, "1girl", start + 1)
        before = job("b" * 32, "1girl", start - 1)
        after = job("c" * 32, "1girl", start + 86400)
        hits = search.rank([after, before, inside], date="2026-11-05", now=MOMENT)
        self.assertEqual([item["id"] for item in hits], ["a" * 32])

    def test_limit_is_bounded(self):
        with self.assertRaises(ValueError):
            search.rank([], limit=0, now=MOMENT)


class HandleTests(unittest.TestCase):
    def test_full_handle_round_trips_and_a_short_alias_no_longer_resolves(self):
        identity = "3f2a1c9d8e7f6a5b" * 2
        token = search.handle(identity)
        self.assertEqual(token, "nai-" + identity)
        self.assertEqual(search.resolve([job(identity, "1girl", 1.0)], token)["id"], identity)
        # 去掉旧兼容之后只认完整编号；短号不再匹配。
        self.assertIsNone(search.resolve([job(identity, "1girl", 1.0)], "3f2a1c"))
        self.assertEqual(
            search.resolve([job(identity, "1girl", 1.0)], " NAI-" + identity.upper() + " ")["id"],
            identity,
        )
        self.assertIsNone(search.resolve([], token))

    def test_age_words(self):
        moment = datetime(2026, 11, 6, 12, 0)
        self.assertEqual(
            search.describe_age(datetime(2026, 11, 6, 9, 0).timestamp(), moment), "今天"
        )
        self.assertEqual(
            search.describe_age(datetime(2026, 11, 5, 9, 0).timestamp(), moment), "昨天"
        )
        self.assertEqual(
            search.describe_age(datetime(2026, 11, 4, 9, 0).timestamp(), moment), "前天"
        )
        self.assertEqual(
            search.describe_age(datetime(2026, 10, 30, 9, 0).timestamp(), moment), "7 天前"
        )
        self.assertEqual(search.describe_age(0), "时间未知")
