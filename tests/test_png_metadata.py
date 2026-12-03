"""官方 PNG 文本块写入、覆盖与派生图沿用的回归。"""

import io
import json
import struct
import unittest
import zlib
from dataclasses import dataclass

from kira_plugin_nai_studio.core import metadata, png_metadata
from PIL import Image

V45 = "nai-diffusion-4-5-full"
V5 = "nai-diffusion-5-full"


def picture(width=64, height=64, color=(12, 34, 56)):
    """造一张 PNG；像素颜色固定，改写后能逐字节比对。"""
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


def jpeg():
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), (1, 2, 3)).save(buffer, format="JPEG")
    return buffer.getvalue()


def chunks(data):
    """独立于被测模块的最小块解析，返回 (类型, 正文)。"""
    found = []
    offset = len(metadata.PNG_SIGNATURE)
    while offset + 12 <= len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        kind = data[offset + 4 : offset + 8]
        found.append((kind, data[offset + 8 : offset + 8 + length]))
        offset += 12 + length
        if kind == b"IEND":
            break
    return found


def texts(data):
    """tEXt 关键字到正文列表；同名块有几份一眼能看出来。"""
    values = {}
    for kind, body in chunks(data):
        if kind != b"tEXt":
            continue
        key, _, text = body.partition(b"\x00")
        values.setdefault(key.decode("latin-1"), []).append(text)
    return values


def with_text(data, keyword, text):
    """在 IEND 之前塞一个 tEXt 块，模拟第三方工具写在像素之后的文本。"""
    body = keyword.encode("latin-1") + b"\x00" + text
    chunk = (
        struct.pack(">I", len(body))
        + b"tEXt"
        + body
        + struct.pack(">I", zlib.crc32(b"tEXt" + body) & 0xFFFFFFFF)
    )
    end = data.rindex(b"IEND") - 4
    return data[:end] + chunk + data[end:]


def request(**overrides):
    """一份生图请求的形状；覆盖项按用例改。"""
    values = {
        "model": V45,
        "prompt": "a tree on a hill",
        "negative_prompt": "",
        "seed": 12345,
        "steps": 23,
        "scale": 5.5,
        "cfg_rescale": 0,
        "sampler": "k_euler_ancestral",
        "noise_schedule": "karras",
        "smea": False,
        "smea_dyn": False,
        "width": 832,
        "height": 1216,
    }
    values.update(overrides)
    return values


def comment_json(comment):
    return json.loads(comment)


@dataclass(frozen=True)
class SampleRequest:
    """真的 dataclass，确认 build_comment 也收 ImageRequest 这样的对象。"""

    model: str = V45
    prompt: str = "a dataclass tree"
    seed: int = 7


class AttachTests(unittest.TestCase):
    def test_attached_comment_reads_back_through_our_reader(self):
        comment = png_metadata.build_comment(request(negative_prompt="lowres"), width=64, height=64)
        attached = png_metadata.attach(
            picture(), comment=comment, source=png_metadata.source_for(V45)
        )
        info = png_metadata.read_back(attached)
        self.assertEqual(info["prompt"], "a tree on a hill")
        self.assertEqual(info["negative"], "lowres")
        self.assertEqual(info["seed"], 12345)
        self.assertEqual(info["steps"], 23)
        self.assertEqual((info["width"], info["height"]), (64, 64))
        self.assertEqual(info["model"], V45)
        self.assertEqual(
            json.loads(texts(attached)["Comment"][0]),
            {
                "prompt": "a tree on a hill",
                "uc": "lowres",
                "seed": 12345,
                "steps": 23,
                "width": 64,
                "height": 64,
                "scale": 5.5,
                "cfg_rescale": 0,
                "sampler": "k_euler_ancestral",
                "noise_schedule": "karras",
                "sm": False,
                "sm_dyn": False,
                "model": V45,
            },
        )
        self.assertEqual(texts(attached)["Source"], [b"NovelAI Diffusion V4.5 4BDE2A90"])

    def test_pixels_and_other_chunks_are_untouched(self):
        original = picture()
        attached = png_metadata.attach(
            original, comment='{"prompt":"x"}', source=png_metadata.source_for(V45)
        )
        before = [item for item in chunks(original) if item[0] != b"tEXt"]
        after = [item for item in chunks(attached) if item[0] != b"tEXt"]
        self.assertEqual(before, after)  # IHDR、IDAT、IEND 逐字节相同
        with Image.open(io.BytesIO(attached)) as image:
            self.assertEqual(image.size, (64, 64))
            self.assertEqual(image.convert("RGB").getpixel((0, 0)), (12, 34, 56))

    def test_new_chunks_carry_a_valid_crc(self):
        attached = png_metadata.attach(picture(), comment='{"prompt":"x"}', source="fp")
        offset = len(metadata.PNG_SIGNATURE)
        found = 0
        while offset + 12 <= len(attached):
            length = struct.unpack(">I", attached[offset : offset + 4])[0]
            kind = attached[offset + 4 : offset + 8]
            body = attached[offset + 8 : offset + 8 + length]
            crc = struct.unpack(">I", attached[offset + 8 + length : offset + 12 + length])[0]
            self.assertEqual(crc, zlib.crc32(kind + body) & 0xFFFFFFFF)
            found += 1 if kind == b"tEXt" else 0
            offset += 12 + length
            if kind == b"IEND":
                break
        self.assertEqual(found, 3)

    def test_a_second_attach_replaces_the_old_comment(self):
        first = png_metadata.attach(picture(), comment='{"prompt":"old","seed":1}')
        second = png_metadata.attach(first, comment='{"prompt":"new","seed":2}')
        self.assertEqual(len(texts(second)["Comment"]), 1)
        self.assertEqual(json.loads(texts(second)["Comment"][0]), {"prompt": "new", "seed": 2})
        self.assertEqual(png_metadata.read_back(second)["seed"], 2)

    def test_a_comment_behind_the_pixels_is_replaced_and_moved_up(self):
        old = with_text(picture(), "Comment", b'{"prompt":"old"}')
        attached = png_metadata.attach(old, comment='{"prompt":"new"}')
        self.assertEqual(len(texts(attached)["Comment"]), 1)
        self.assertEqual(chunks(attached)[1][0], b"tEXt")
        self.assertEqual(png_metadata.read_back(attached)["prompt"], "new")

    def test_software_defaults_to_the_product_name(self):
        attached = png_metadata.attach(picture(), comment='{"prompt":"x"}')
        self.assertEqual(texts(attached)["Software"], [b"NovelAI"])

    def test_empty_values_never_create_chunks(self):
        data = picture()
        self.assertEqual(png_metadata.attach(data, software=""), data)

    def test_a_missing_value_leaves_the_old_chunk_alone(self):
        stamped = png_metadata.attach(picture(), comment='{"prompt":"x"}')
        again = png_metadata.attach(stamped, software="NovelAI")
        self.assertEqual(len(texts(again)["Comment"]), 1)
        self.assertEqual(png_metadata.read_back(again)["prompt"], "x")

    def test_a_comment_beyond_our_reader_limit_is_still_written(self):
        # metadata.py 单个文本块只展开 64KB：超大 Comment 官网能读，我们读不回来。
        huge = json.dumps({"prompt": "x" * (metadata.MAX_TEXT + 1)})
        attached = png_metadata.attach(picture(), comment=huge)
        self.assertEqual(texts(attached)["Comment"], [huge.encode("ascii")])
        self.assertEqual(png_metadata.read_back(attached), {})

    def test_other_text_fields_are_kept(self):
        original = with_text(picture(), "Description", b"a picture")
        attached = png_metadata.attach(original, comment='{"prompt":"x"}')
        self.assertEqual(texts(attached)["Description"], [b"a picture"])

    def test_non_png_bytes_are_returned_unchanged(self):
        for data in (jpeg(), b"not a png at all", b""):
            self.assertEqual(png_metadata.attach(data, comment="{}"), data)

    def test_a_broken_png_is_returned_unchanged(self):
        for data in (picture()[:40], metadata.PNG_SIGNATURE + b"junkjunkjunk"):
            self.assertEqual(png_metadata.attach(data, comment="{}"), data)


class CommentTests(unittest.TestCase):
    def test_key_order_matches_the_official_comment(self):
        values = request(negative_prompt="lowres", vibe_encodings=["AAA"])
        fields = comment_json(png_metadata.build_comment(values, width=832, height=1216))
        self.assertEqual(
            list(fields),
            [
                "prompt",
                "uc",
                "seed",
                "steps",
                "width",
                "height",
                "scale",
                "cfg_rescale",
                "sampler",
                "noise_schedule",
                "sm",
                "sm_dyn",
                "model",
                "reference_image_multiple",
                "reference_strength_multiple",
                "reference_information_extracted_multiple",
            ],
        )

    def test_uc_is_skipped_when_the_negative_prompt_is_empty(self):
        fields = comment_json(png_metadata.build_comment(request(), width=832, height=1216))
        self.assertNotIn("uc", fields)
        self.assertEqual(list(fields)[:2], ["prompt", "seed"])

    def test_uc_follows_the_prompt(self):
        fields = comment_json(
            png_metadata.build_comment(request(negative_prompt="lowres, bad hands"),
                                       width=832, height=1216)
        )
        self.assertEqual(list(fields)[:2], ["prompt", "uc"])
        self.assertEqual(fields["uc"], "lowres, bad hands")

    def test_a_whitespace_negative_counts_as_empty(self):
        fields = comment_json(
            png_metadata.build_comment(request(negative_prompt="   "), width=832, height=1216)
        )
        self.assertNotIn("uc", fields)

    def test_settings_keep_their_types(self):
        fields = comment_json(
            png_metadata.build_comment(
                request(smea=True, smea_dyn=False, cfg_rescale=0.25), width=832, height=1216
            )
        )
        self.assertIs(fields["sm"], True)
        self.assertIs(fields["sm_dyn"], False)
        self.assertEqual(fields["steps"], 23)
        self.assertEqual(fields["scale"], 5.5)
        self.assertEqual(fields["cfg_rescale"], 0.25)

    def test_the_actual_pixel_size_wins_over_the_request_size(self):
        fields = comment_json(png_metadata.build_comment(request(), width=1024, height=1024))
        self.assertEqual((fields["width"], fields["height"]), (1024, 1024))

    def test_a_short_model_key_becomes_the_official_id(self):
        fields = comment_json(
            png_metadata.build_comment(request(model="nai5c"), width=832, height=1216)
        )
        self.assertEqual(fields["model"], "nai-diffusion-5-curated")

    def test_source_model_fills_a_missing_model(self):
        fields = comment_json(
            png_metadata.build_comment({"prompt": "x"}, width=64, height=64, source_model="nai5")
        )
        self.assertEqual(fields["model"], V5)

    def test_the_request_model_wins_over_the_source_model(self):
        fields = comment_json(
            png_metadata.build_comment(
                request(model="nai4c"), width=64, height=64, source_model="nai5"
            )
        )
        self.assertEqual(fields["model"], "nai-diffusion-4-5-curated")

    def test_unknown_fields_are_left_out(self):
        fields = comment_json(png_metadata.build_comment({"prompt": "x"}, width=64, height=64))
        self.assertEqual(list(fields), ["prompt", "width", "height"])

    def test_a_dataclass_request_is_accepted(self):
        fields = comment_json(png_metadata.build_comment(SampleRequest(), width=64, height=64))
        self.assertEqual(fields["prompt"], "a dataclass tree")
        self.assertEqual(fields["seed"], 7)
        self.assertEqual(fields["model"], V45)

    def test_a_non_latin1_prompt_survives_the_latin1_text_chunk(self):
        prompt = "红发少女，雨夜"
        comment = png_metadata.build_comment(request(prompt=prompt), width=64, height=64)
        self.assertTrue(comment.isascii())  # 整段转义过，绕开 tEXt 的 Latin-1 限制
        attached = png_metadata.attach(picture(), comment=comment)
        self.assertEqual(png_metadata.read_back(attached)["prompt"], prompt)
        self.assertEqual(json.loads(texts(attached)["Comment"][0])["prompt"], prompt)


class VibeTests(unittest.TestCase):
    def test_vibe_encodings_become_the_three_official_arrays(self):
        fields = comment_json(
            png_metadata.build_comment(
                request(vibe=True, vibe_strength=0.6, vibe_info=0.7,
                        vibe_encodings=["AAA", "BBB"]),
                width=832,
                height=1216,
            )
        )
        self.assertEqual(fields["reference_image_multiple"], ["AAA", "BBB"])
        self.assertEqual(fields["reference_strength_multiple"], [0.6, 0.6])
        self.assertEqual(fields["reference_information_extracted_multiple"], [0.7, 0.7])

    def test_per_vibe_values_are_kept(self):
        fields = comment_json(
            png_metadata.build_comment(
                {
                    "prompt": "x",
                    "vibe_encodings": ["AAA"],
                    "reference_strength_multiple": [0.35],
                    "reference_information_extracted_multiple": [0.9],
                },
                width=64,
                height=64,
            )
        )
        self.assertEqual(fields["reference_strength_multiple"], [0.35])
        self.assertEqual(fields["reference_information_extracted_multiple"], [0.9])

    def test_an_empty_encoding_is_skipped_with_its_own_values(self):
        fields = comment_json(
            png_metadata.build_comment(
                {
                    "prompt": "x",
                    "vibe_encodings": ["", "BBB"],
                    "reference_strength_multiple": [0.1, 0.2],
                },
                width=64,
                height=64,
            )
        )
        self.assertEqual(fields["reference_image_multiple"], ["BBB"])
        self.assertEqual(fields["reference_strength_multiple"], [0.2])

    def test_no_arrays_without_encodings(self):
        fields = comment_json(
            png_metadata.build_comment(request(vibe=True), width=832, height=1216)
        )
        self.assertNotIn("reference_image_multiple", fields)


class SourceTests(unittest.TestCase):
    def test_official_fingerprints(self):
        expected = {
            "nai-diffusion-5-full": "NovelAI Diffusion V5 0ADF9AB7",
            "nai-diffusion-5-full-inpainting": "NovelAI Diffusion V5 657484A5",
            "nai-diffusion-5-full-medium": "NovelAI Diffusion V5 70AB5786",
            "nai-diffusion-5-full-medium-inpainting": "NovelAI Diffusion V5 93F4BD30",
            "nai-diffusion-5-curated": "NovelAI Diffusion V5 DB276663",
            "nai-diffusion-5-curated-inpainting": "NovelAI Diffusion V5 DB276663",
            "nai-diffusion-4-5-full": "NovelAI Diffusion V4.5 4BDE2A90",
            "nai-diffusion-4-5-full-inpainting": "NovelAI Diffusion V4.5 1229B44F",
            "nai-diffusion-4-5-curated": "NovelAI Diffusion V4.5 C02D4F98",
            "nai-diffusion-4-5-curated-inpainting": "NovelAI Diffusion V4.5 5BB76870",
            "nai-diffusion-4-full": "NovelAI Diffusion V4 37442FCA",
            "nai-diffusion-4-curated": "NovelAI Diffusion V4 7ABFFA2A",
            "nai-diffusion-3": "Stable Diffusion XL B0BDF6C1",
            "nai-diffusion-furry-3": "Stable Diffusion XL 4BE8C60C",
        }
        for model, source in expected.items():
            self.assertEqual(png_metadata.source_for(model), source)

    def test_short_keys_map_to_the_same_family_fingerprint(self):
        self.assertEqual(png_metadata.source_for("nai4"), "NovelAI Diffusion V4.5 4BDE2A90")
        self.assertEqual(png_metadata.source_for("nai4c"), "NovelAI Diffusion V4.5 C02D4F98")
        self.assertEqual(png_metadata.source_for("nai5"), "NovelAI Diffusion V5 0ADF9AB7")
        self.assertEqual(png_metadata.source_for("nai5c"), "NovelAI Diffusion V5 DB276663")

    def test_unknown_models_get_no_fingerprint(self):
        for model in ("", "   ", "nai-diffusion-furry-9", "custom", None, 7):
            self.assertEqual(png_metadata.source_for(model), "")


class InheritedTests(unittest.TestCase):
    def stamped(self):
        comment = png_metadata.build_comment(
            request(prompt="a red fox", seed=99), width=64, height=64
        )
        return png_metadata.attach(
            picture(), comment=comment, source=png_metadata.source_for(V45)
        )

    def test_a_derived_image_keeps_comment_and_source(self):
        source = self.stamped()
        # 派生图保住源图的文本块时（搬块或重编码时带上文本）才会走到这里；
        # inherited 只负责把块留在新图上，并把 Software 归位。
        comment = texts(source)["Comment"][0].decode("latin-1")
        model_source = texts(source)["Source"][0].decode("latin-1")
        derived = png_metadata.attach(
            picture(128, 128, (1, 2, 3)),
            comment=comment,
            software="Other Tool",
            source=model_source,
        )
        kept = png_metadata.inherited(derived)
        self.assertEqual(texts(kept)["Comment"], texts(source)["Comment"])
        self.assertEqual(texts(kept)["Source"], texts(source)["Source"])
        self.assertEqual(texts(kept)["Software"], [b"NovelAI"])
        self.assertEqual(png_metadata.read_back(kept)["prompt"], "a red fox")
        self.assertEqual(png_metadata.read_back(kept)["seed"], 99)

    def test_a_source_without_a_comment_gets_none(self):
        derived = png_metadata.inherited(picture())
        self.assertNotIn("Comment", texts(derived))
        self.assertNotIn("Source", texts(derived))

    def test_software_is_always_rewritten(self):
        source = png_metadata.attach(picture(), comment='{"prompt":"x"}', software="Other Tool")
        derived = png_metadata.inherited(source)
        self.assertEqual(texts(derived)["Software"], [b"NovelAI"])
        self.assertEqual(png_metadata.read_back(derived)["prompt"], "x")

    def test_derived_pixels_are_not_reencoded(self):
        target = picture(96, 96, (5, 6, 7))
        derived = png_metadata.inherited(target)
        before = [item for item in chunks(target) if item[0] != b"tEXt"]
        after = [item for item in chunks(derived) if item[0] != b"tEXt"]
        self.assertEqual(before, after)

    def test_a_utf8_comment_from_another_tool_survives(self):
        raw = '{"prompt":"红发少女"}'.encode("utf-8")
        source = with_text(picture(), "Comment", raw)
        derived = png_metadata.inherited(source)
        self.assertEqual(texts(derived)["Comment"], [raw])
        self.assertEqual(json.loads(raw)["prompt"], "红发少女")

    def test_non_png_is_returned_unchanged(self):
        data = jpeg()
        self.assertEqual(png_metadata.inherited(data), data)


if __name__ == "__main__":
    unittest.main()
