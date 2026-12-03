import json
import unittest
from pathlib import Path

import test_studio as fixtures
from kira_plugin_nai_studio.core import settings
from kira_plugin_nai_studio.core.domain import (
    NOISE_SCHEDULES,
    SAMPLERS_BY_MODEL,
    ImageRequest,
    samplers_for,
)

ROOT = Path(__file__).resolve().parent.parent


def request(**overrides):
    values = {"model": "nai-diffusion-4-5-full", "prompt": "a cat"}
    values.update(overrides)
    return ImageRequest(**values)


class CandidateTests(unittest.TestCase):
    def test_each_family_has_its_own_list(self):
        self.assertEqual(len(samplers_for("nai4")), 6)
        self.assertEqual(len(samplers_for("nai5")), 5)
        self.assertNotIn("k_dpmpp_sde", samplers_for("nai5"))
        self.assertNotIn("ddim", samplers_for("nai4"))
        self.assertEqual(tuple(SAMPLERS_BY_MODEL["nai5"]), samplers_for("nai5"))

    def test_full_and_curated_ids_use_the_family_list(self):
        self.assertEqual(samplers_for("nai-diffusion-5-full"), samplers_for("nai5"))
        self.assertEqual(samplers_for("nai-diffusion-5-curated"), samplers_for("nai5"))
        self.assertEqual(samplers_for("nai-diffusion-4-5-curated"), samplers_for("nai4"))

    def test_schema_dropdowns_match_the_candidates(self):
        for name in ("schema.json", "settings_schema.json"):
            data = json.loads((ROOT / name).read_text(encoding="utf-8"))
            for model in ("nai4", "nai5"):
                fields = data[model]["fields"]
                self.assertEqual(tuple(fields["sampler"]["options"]), samplers_for(model))
                self.assertEqual(
                    tuple(fields["noise_schedule"]["options"]), NOISE_SCHEDULES
                )


class RequestTests(unittest.TestCase):
    def test_every_listed_algorithm_is_accepted(self):
        for model in ("nai4", "nai5"):
            wire = "nai-diffusion-5-full" if model == "nai5" else "nai-diffusion-4-5-full"
            for sampler in samplers_for(model):
                self.assertEqual(request(model=wire, sampler=sampler).sampler, sampler)
            for schedule in NOISE_SCHEDULES:
                self.assertEqual(
                    request(model=wire, noise_schedule=schedule).noise_schedule, schedule
                )

    def test_v5_refuses_dpmpp_sde(self):
        with self.assertRaises(ValueError) as caught:
            request(model="nai-diffusion-5-full", sampler="k_dpmpp_sde")
        self.assertIn("这个模型没有 k_dpmpp_sde 这个生成算法", str(caught.exception))
        self.assertIn("k_euler_ancestral", str(caught.exception))

    def test_v45_refuses_ddim(self):
        with self.assertRaises(ValueError) as caught:
            request(sampler="ddim")
        self.assertIn("这个模型没有 ddim 这个生成算法", str(caught.exception))

    def test_native_schedule_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            request(noise_schedule="native")
        self.assertIn("细节生成方式只有", str(caught.exception))


class NormalizeTests(unittest.TestCase):
    def test_legacy_algorithms_fall_back_instead_of_blocking_startup(self):
        config = fixtures.defaults()
        config["nai4"]["sampler"] = "ddim"
        config["nai4"]["noise_schedule"] = "native"
        healed = settings.normalize(config)
        self.assertEqual(healed["nai4"]["sampler"], "k_euler_ancestral")
        self.assertEqual(healed["nai4"]["noise_schedule"], "karras")

    def test_supported_values_survive_saving(self):
        config = fixtures.defaults()
        config["nai5"]["sampler"] = "k_dpmpp_2m"
        config["nai5"]["noise_schedule"] = "exponential"
        healed = settings.normalize(config)
        self.assertEqual(healed["nai5"]["sampler"], "k_dpmpp_2m")
        self.assertEqual(healed["nai5"]["noise_schedule"], "exponential")


if __name__ == "__main__":
    unittest.main()
