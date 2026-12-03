"""Domain contracts: the model matrix, request validation and layouts."""

import unittest
from dataclasses import FrozenInstanceError, replace

from kira_plugin_nai_studio.core.domain import (
    CAPABILITIES,
    MAX_CHARACTERS,
    MAX_DIRECTOR_REFERENCES,
    MODEL_IDS,
    MODELS,
    QUALITY_PRESET_TIERS,
    VIBE_INFO,
    VIBE_STRENGTH,
    DirectorReference,
    ImageRequest,
    character_centers,
    dimensions,
    family,
    model_id,
    quality_preset,
    supports,
)

V45 = "nai-diffusion-4-5-full"
V5 = "nai-diffusion-5-full"


class ModelMatrixTests(unittest.TestCase):
    def test_short_keys_resolve_to_the_exact_wire_id(self):
        self.assertEqual(MODEL_IDS["nai4"], V45)
        self.assertEqual(MODEL_IDS["nai4c"], "nai-diffusion-4-5-curated")
        self.assertEqual(MODEL_IDS["nai5"], V5)
        self.assertEqual(MODEL_IDS["nai5c"], "nai-diffusion-5-curated")
        # Only the two families are settings sections; the curated keys are
        # aliases inside them.
        self.assertEqual(MODELS, {"nai4": V45, "nai5": V5})

    def test_family_collapses_the_curated_alias(self):
        self.assertEqual(family("nai4"), "nai4")
        self.assertEqual(family("nai4c"), "nai4")
        self.assertEqual(family("nai-diffusion-4-5-curated"), "nai4")
        self.assertEqual(family("nai5c"), "nai5")
        self.assertEqual(family(V5), "nai5")

    def test_unknown_model_names_are_rejected(self):
        for value in ("nai3", "sd-xl", ""):
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as caught:
                    family(value)
                self.assertIn("模型必须为", str(caught.exception))

    def test_model_id_keeps_a_full_id_and_rejects_unknown_keys(self):
        self.assertEqual(model_id("nai5c"), "nai-diffusion-5-curated")
        self.assertEqual(model_id(V45), V45)
        with self.assertRaises(ValueError):
            model_id("nai3")

    def test_capabilities_are_per_family(self):
        self.assertEqual(
            CAPABILITIES,
            {
                "nai4": frozenset({"vibe", "vibe_encoding", "director", "variety_plus"}),
                "nai5": frozenset({"director"}),
            },
        )
        for feature in ("vibe", "vibe_encoding", "director", "variety_plus"):
            with self.subTest(feature=feature):
                self.assertTrue(supports(V45, feature))
        for feature in ("vibe", "vibe_encoding", "variety_plus"):
            with self.subTest(feature=feature):
                self.assertFalse(supports(V5, feature))
        self.assertTrue(supports(V5, "director"))
        self.assertFalse(supports(V45, "sm"))
        self.assertFalse(supports("nai3", "vibe"))
        self.assertFalse(supports(None, "vibe"))

    def test_tables_follow_the_family(self):
        self.assertEqual(MAX_CHARACTERS, {"nai5": 32, "nai4": 6})
        self.assertEqual(
            QUALITY_PRESET_TIERS,
            {"nai4": ("none", "standard"), "nai5": ("none", "standard", "light")},
        )
        self.assertEqual(quality_preset("nai4", "light"), "standard")
        self.assertEqual(quality_preset(V5, "light"), "light")
        with self.assertRaises(ValueError) as caught:
            quality_preset(V5, "hdr")
        self.assertIn("画质预设", str(caught.exception))


class DimensionTests(unittest.TestCase):
    def test_aliases_and_plain_sizes(self):
        self.assertEqual(dimensions("竖图"), (832, 1216))
        self.assertEqual(dimensions("横图"), (1216, 832))
        self.assertEqual(dimensions("方图"), (1024, 1024))
        self.assertEqual(dimensions("1024x1024"), (1024, 1024))
        self.assertEqual(dimensions("1024X1024"), (1024, 1024))
        self.assertEqual(dimensions("64x64"), (64, 64))
        self.assertEqual(dimensions("2048x1024"), (2048, 1024))

    def test_bad_shapes_are_rejected(self):
        for value in ("big", "1000x1000", "63x64", "2048x2048", ""):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    dimensions(value)


class ImageRequestTests(unittest.TestCase):
    def test_defaults(self):
        request = ImageRequest(V45, "a tree")
        self.assertEqual((request.width, request.height), (832, 1216))
        self.assertEqual(request.steps, 23)
        self.assertEqual(request.scale, 5)
        self.assertEqual(request.seed, 0)
        self.assertEqual(request.quality, "none")
        self.assertEqual(request.character_centers, ())
        self.assertEqual(request.director, ())
        self.assertEqual(
            (request.vibe_strength, request.vibe_info), (VIBE_STRENGTH, VIBE_INFO)
        )
        self.assertEqual((VIBE_STRENGTH, VIBE_INFO), (0.6, 0.7))

    def test_unknown_model_and_blank_prompt(self):
        with self.assertRaises(ValueError):
            ImageRequest("nai3", "a tree")
        with self.assertRaises(ValueError) as caught:
            ImageRequest(V45, "   ")
        self.assertIn("画面描述", str(caught.exception))
        with self.assertRaises(ValueError):
            ImageRequest(V45, "a" * 16001)

    def test_numbers_are_bounded(self):
        cases = (
            ({"width": 1000}, "宽高"),
            ({"steps": 0}, "步数"),
            ({"steps": 29}, "步数"),
            ({"steps": 2.5}, "步数 必须是整数"),
            ({"scale": 0.5}, "CFG"),
            ({"cfg_rescale": 21}, "CFG rescale"),
            ({"seed": -1}, "种子"),
            ({"seed": 2**32}, "种子"),
            ({"seed": True}, "种子 必须是数值"),
            ({"strength": 1.5}, "strength"),
            ({"noise": -0.1}, "noise"),
            ({"vibe_strength": 2}, "vibe_strength"),
            ({"vibe_info": -1}, "vibe_info"),
        )
        for values, message in cases:
            with self.subTest(values=values):
                with self.assertRaises(ValueError) as caught:
                    ImageRequest(V45, "a tree", **values)
                self.assertIn(message, str(caught.exception))

    def test_switches_must_be_booleans(self):
        for values in (
            {"smea": 1},
            {"smea_dyn": "yes"},
            {"variety_plus": 1},
            {"vibe": "on"},
            {"negative_from_preset": 0},
        ):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    ImageRequest(V45, "a tree", **values)

    def test_uc_preset_and_quality_are_checked(self):
        with self.assertRaises(ValueError) as caught:
            ImageRequest(V45, "a tree", uc_preset="max")
        self.assertIn("排除内容预设", str(caught.exception))
        with self.assertRaises(ValueError):
            ImageRequest(V45, "a tree", quality="hdr")
        self.assertEqual(ImageRequest(V45, "a tree", uc_preset="heavy").uc_preset, "heavy")
        self.assertEqual(ImageRequest(V45, "a tree", quality="light").quality, "light")

    def test_a_reference_hash_is_all_or_nothing(self):
        self.assertEqual(ImageRequest(V45, "a tree").reference, "")
        self.assertEqual(ImageRequest(V45, "a tree", reference="a" * 64).reference, "a" * 64)
        for value in ("abc", "A" * 64, "g" * 64, "a" * 63):
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as caught:
                    ImageRequest(V45, "a tree", reference=value)
                self.assertIn("参考图编号无效", str(caught.exception))

    def test_director_dicts_become_references_and_are_capped(self):
        request = ImageRequest(
            V45,
            "a tree",
            director=tuple(
                {"description": f"ref {index}", "strength": 0.5, "info": 0.9}
                for index in range(20)
            ),
        )
        self.assertEqual(len(request.director), MAX_DIRECTOR_REFERENCES)
        self.assertEqual(MAX_DIRECTOR_REFERENCES, 16)
        first = request.director[0]
        self.assertIsInstance(first, DirectorReference)
        self.assertEqual((first.description, first.strength, first.info), ("ref 0", 0.5, 0.9))

    def test_a_bad_director_entry_is_rejected(self):
        with self.assertRaises(ValueError) as caught:
            ImageRequest(V45, "a tree", director=(object(),))
        self.assertIn("director 参考图无效", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            ImageRequest(V45, "a tree", director=7)
        self.assertIn("director 需为参考图列表", str(caught.exception))

    def test_centers_are_validated(self):
        request = ImageRequest(V45, "a tree", character_centers=[(0.25, 0.75)])
        self.assertEqual(request.character_centers, ((0.25, 0.75),))
        with self.assertRaises(ValueError) as caught:
            ImageRequest(V45, "a tree", character_centers=((0.5,),))
        self.assertIn("需为 (x, y) 列表", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            ImageRequest(V45, "a tree", character_centers=((1.5, 0.5),))
        self.assertIn("character x", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            ImageRequest(V45, "a tree", character_centers=(("a", 0.5),))
        self.assertIn("character x 必须是数值", str(caught.exception))

    def test_the_request_is_frozen_and_replaceable(self):
        request = ImageRequest(V45, "a tree")
        with self.assertRaises(FrozenInstanceError):
            request.seed = 5
        self.assertEqual(replace(request, seed=5).seed, 5)
        self.assertEqual(request.seed, 0)


class DirectorReferenceTests(unittest.TestCase):
    def test_defaults_and_bounds(self):
        reference = DirectorReference()
        self.assertEqual(
            (reference.description, reference.strength, reference.info), ("", 0.6, 1.0)
        )
        self.assertEqual(DirectorReference("character", 1, 0).strength, 1)
        with self.assertRaises(ValueError) as caught:
            DirectorReference("x" * 16001)
        self.assertIn("参考图描述", str(caught.exception))
        self.assertEqual(DirectorReference("character", 5, 0).strength, 5)
        with self.assertRaises(ValueError) as caught:
            DirectorReference("character", 5.5, 0.7)
        self.assertIn("director strength", str(caught.exception))
        with self.assertRaises(ValueError):
            DirectorReference("character", 0.5, 2)
        with self.assertRaises(ValueError):
            DirectorReference(7)

    def test_kind_builds_the_official_caption(self):
        self.assertEqual(DirectorReference(kind="character").caption(), "character")
        self.assertEqual(
            DirectorReference(kind="character", prefer_same_outfit=True).caption(),
            "character_mainoutfit",
        )
        self.assertEqual(
            DirectorReference(kind="character", prefer_same_outfit=True).caption(outfit=False),
            "character",
        )
        self.assertEqual(
            DirectorReference(kind="character&style", prefer_same_outfit=False).caption(),
            "character&style_anyoutfit",
        )
        self.assertEqual(
            DirectorReference(kind="character&style", prefer_same_outfit=True).caption(),
            "character&style",
        )
        self.assertEqual(DirectorReference(kind="costume").caption(), "costume")
        self.assertEqual(DirectorReference(kind="costume").caption(outfit=False), "character")
        self.assertEqual(DirectorReference("plain word").caption(), "plain word")
        with self.assertRaises(ValueError):
            DirectorReference(kind="person")

    def test_secondary_strength_follows_the_family(self):
        from kira_plugin_nai_studio.core.domain import precise_capabilities

        v45 = precise_capabilities(V45)
        v5 = precise_capabilities(V5)
        self.assertEqual(DirectorReference(fidelity=0.25).secondary_strength(v45), 0.75)
        self.assertEqual(DirectorReference(fidelity=0.25).secondary_strength(v5), 0.0)
        self.assertEqual(v45.strength_max, 1.0)
        self.assertEqual(v5.strength_max, 5.0)
        self.assertTrue(v5.outfit and v5.buckets and not v5.fidelity and not v5.infill)
        self.assertTrue(v45.fidelity and v45.infill and not v45.outfit)

    def test_costume_is_refused_on_a_model_without_outfits(self):
        with self.assertRaises(ValueError) as caught:
            ImageRequest(V45, "a tree", director=(DirectorReference(kind="costume"),))
        self.assertIn("服装参考", str(caught.exception))


class CharacterLayoutTests(unittest.TestCase):
    def test_one_character_gets_the_middle_cell(self):
        self.assertEqual(character_centers(0), [])
        self.assertEqual(character_centers(1), [(0.5, 0.5)])

    def test_two_and_three_use_the_shared_table(self):
        self.assertEqual(character_centers(2), [(0.5, 0.25), (0.5, 0.75)])
        self.assertEqual(
            character_centers(3), [(0.5, 0.2), (0.5, 0.5), (0.5, 0.8)]
        )
        self.assertEqual(
            character_centers(6),
            [
                (0.2, 0.25),
                (0.5, 0.25),
                (0.8, 0.25),
                (0.2, 0.75),
                (0.5, 0.75),
                (0.8, 0.75),
            ],
        )

    def test_seven_or_more_use_the_three_column_grid(self):
        for count in (7, 8, 12):
            with self.subTest(count=count):
                centers = character_centers(count)
                self.assertEqual(len(centers), count)
                self.assertEqual(len(set(centers)), count)
                for x, y in centers:
                    self.assertTrue(0 < x < 1)
                    self.assertTrue(0 < y < 1)
        self.assertEqual(character_centers(7)[0], (0.25, 0.25))
        self.assertEqual(character_centers(7)[-1], (0.25, 0.75))
