"""Independent contract tests for Kira tools, storage, HTTP and authenticated forms."""

import asyncio
import base64
import io
import json
import os
import sqlite3
import struct
import tempfile
import time
import unittest
import zipfile
import zlib
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from aiohttp import web
from core.agent.tool import ToolSet
from core.chat import Group, KiraIMMessage, KiraMessageBatchEvent, MessageChain, Session, User
from core.chat.message_elements import Image, Reply, Text
from core.chat.message_utils import KiraIMSentResult
from core.plugin import PluginContext, PluginManager
from core.provider import LLMRequest
from core.tag import TagSet
from fastapi import FastAPI
from kira_plugin_nai_studio import main as main_module
from kira_plugin_nai_studio.core import client as client_module
from kira_plugin_nai_studio.core import sampling_memory, search
from kira_plugin_nai_studio.core.client import (
    OFFICIAL_NOVELAI_URL,
    ImageClient,
    RemoteError,
)
from kira_plugin_nai_studio.core.domain import (
    Fragment,
    ImageRequest,
    Preset,
    preset_document,
    resolve_fragments,
)
from kira_plugin_nai_studio.core.repository import Conflict, Repository
from kira_plugin_nai_studio.core.settings import normalize
from kira_plugin_nai_studio.core.tool_catalog import preset_page
from kira_plugin_nai_studio.core.worker import Worker
from kira_plugin_nai_studio.main import PLUGIN_ID, NaiStudio, StudioTool
from PIL import Image as PILImage
from PIL import ImageDraw

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "core"


def source(name: str) -> Path:
    """返回源码文件：入口 main.py 在根目录，其余模块都在 core/。"""
    return ROOT / name if name == "main.py" else CORE / name


buffer = io.BytesIO()
PILImage.new("RGB", (64, 64), "#228866").save(buffer, "PNG")
PNG = buffer.getvalue()


def huge_png(width=6000, height=5000):
    """A tiny PNG whose header claims far more pixels than the limit."""
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    body = b"IHDR" + header
    return (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", len(header))
        + body
        + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        + struct.pack(">I", 0)
        + b"IEND"
        + struct.pack(">I", zlib.crc32(b"IEND") & 0xFFFFFFFF)
    )


def ringed(payload, color="#ff0000"):
    image = PILImage.open(io.BytesIO(payload)).convert("RGB")
    inset = min(image.width, image.height) // 8
    ImageDraw.Draw(image).ellipse(
        (inset, inset, image.width - inset, image.height - inset),
        outline=color,
        width=max(3, min(image.width, image.height) // 80),
    )
    marked = io.BytesIO()
    image.save(marked, "PNG")
    return marked.getvalue()


def defaults():
    schema = json.loads((ROOT / "settings_schema.json").read_text(encoding="utf-8"))
    config = {
        name: {key: item.get("default") for key, item in section["fields"].items()}
        for name, section in schema.items()
        if section["type"] == "section"
    }
    # Tests exercise the submit path, so the plugin needs one usable
    # connection; the client itself is mocked wherever a request would go out.
    config["connection"]["connections"] = json.dumps(
        [connection("conn-1", "https://example.test/v1", "test-key")]
    )
    config["connection"]["chain"] = json.dumps(["conn-1"])
    return config


def connection(identifier, url, key, protocol="openai", name=None, stream=False, cost_limit=True):
    """使用当前密钥列表与接口结尾的合成连接。"""
    if url and protocol in {"openai", "native"} and not url.rstrip("/").endswith(("/v1", "/native", "/ai")):
        url = url.rstrip("/") + ("/v1" if protocol == "openai" else "/native")
    return {
        "id": identifier,
        "name": name or identifier,
        "protocol": protocol,
        "base_url": url,
        "keys": [key],
        "stream": stream,
        "cost_limit": cost_limit,
    }


def connection_config(*entries, chain=None):
    return {
        "connections": json.dumps(list(entries), ensure_ascii=False),
        "chain": json.dumps(chain or [], ensure_ascii=False),
    }


def official_config(key="official-key"):
    # Payload tests reuse one client across several failing calls; keep the
    # breaker out of the way so they only exercise request building.
    return {
        **connection_config(
            connection("novelai", "", key, protocol="novelai", name="NovelAI 官方", cost_limit=False)
        ),
        "breaker_cooldown": 0,
    }


def event(user="tester", session="qq:gm:group", images=False, text="用nai4画一张"):
    adapter, kind, identity = session.split(":", 2)
    elements = [Text(text)]
    if images:
        elements.append(Image("base64://" + base64.b64encode(PNG).decode()))
    return KiraMessageBatchEvent(
        supported_elements=["text", "img"],
        timestamp=1,
        adapter=SimpleNamespace(name=adapter, platform="test"),
        session=Session(adapter, kind, identity, internal_id="session-one"),
        messages=[
            KiraIMMessage(
                message_id="source",
                self_id="bot",
                chain=MessageChain(elements),
                timestamp=1,
                sender=User(user, "Test"),
                group=Group(identity, "Group") if kind == "gm" else None,
            )
        ],
    )


def context(root):
    sessions = {}

    async def get_session(sid, ensure_session=False):
        if sid not in sessions and ensure_session:
            adapter, kind, identity = sid.split(":", 2)
            sessions[sid] = Session(adapter, kind, identity, internal_id="session-one")
        return sessions.get(sid)

    im = SimpleNamespace(
        get_message_metadata=AsyncMock(
            return_value=SimpleNamespace(supported_elements=["text", "img"])
        )
    )
    adapter = SimpleNamespace(
        info=SimpleNamespace(name="qq", platform="test"), get_capability=lambda cls: im
    )
    return SimpleNamespace(
        get_plugin_data_dir=lambda: Path(root),
        sessions=sessions,
        session_mgr=SimpleNamespace(get_session=AsyncMock(side_effect=get_session)),
        adapter_mgr=SimpleNamespace(get_adapter=lambda name: adapter),
        event_bus=SimpleNamespace(publish=AsyncMock()),
        send_message_chain=AsyncMock(return_value=KiraIMSentResult(ok=True)),
        message_history=SimpleNamespace(get_message=AsyncMock(return_value=None)),
    )


def preset(name="挂机", identity="guaji_nai4"):
    return {
        "id": identity,
        "name": name,
        "model": "nai4",
        "artist_prompt": "1.4::artist:yun cao bing::, 1::artist:hanozuku::,",
        "negative_prompt": "lowres, bad hands",
        "preview_prompt": "a tree",
        "preview_size": "832x1216",
        "description": "",
        "favorite": False,
        "shared": False,
        "append_quality": False,
    }


def fragment(category="character", name="青眼角色", identity="character_one", model="nai4"):
    return {
        "id": identity,
        "name": name,
        "category": category,
        "prompt": "1.2::blue eyes::, adult, short hair",
        "description": "",
        "model": model,
        "favorite": False,
        "shared": False,
    }


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Repository(Path(self.tmp.name))

    def test_native_schema_matches_webui_settings(self):
        native = json.loads((ROOT / "schema.json").read_text(encoding="utf-8"))
        webui = json.loads((ROOT / "settings_schema.json").read_text(encoding="utf-8"))
        self.assertEqual(native["notice"]["type"], "info")
        for section, definition in webui.items():
            self.assertIn(section, native)
            fields = native[section]["fields"]
            self.assertEqual(set(fields), set(definition["fields"]))
            for key, spec in definition["fields"].items():
                self.assertEqual(fields[key]["name"], spec["name"])
                self.assertEqual(fields[key]["default"], spec.get("default"))
        for section in ("nai4", "nai5"):
            self.assertIn("Undesired Content", native[section]["fields"]["negative_prompt"]["name"])

    def tearDown(self):
        self.tmp.cleanup()

    def test_roundtrip_preserves_weights_and_stable_identity(self):
        data = {"presets": [preset()], "defaults": {"nai4": "guaji_nai4", "nai5": ""}}
        self.repo.save_presets(0, data)
        self.assertEqual(
            self.repo.presets()["presets"][0]["artist_prompt"], data["presets"][0]["artist_prompt"]
        )
        self.assertEqual(self.repo.presets()["presets"][0]["id"], "guaji_nai4")
        again = Repository(Path(self.tmp.name)).presets()
        self.assertEqual(again["revision"], 1)
        self.assertEqual(again["defaults"]["nai4"], "guaji_nai4")

    def test_stale_window_cannot_overwrite_saved_data(self):
        self.repo.save_presets(0, {"presets": [preset()], "defaults": {}})
        with self.assertRaises(Conflict):
            self.repo.save_presets(0, {"presets": [], "defaults": {}})
        self.assertEqual(len(self.repo.presets()["presets"]), 1)

    def test_invalid_presets_and_cross_model_defaults_rejected(self):
        for data in (
            {"presets": [preset(), preset()], "defaults": {}},
            {"presets": [preset()], "defaults": {"nai5": "guaji_nai4"}},
            {"presets": [{**preset(), "preview_size": "513x512"}], "defaults": {}},
            {"presets": [{**preset(), "name": ""}], "defaults": {}},
        ):
            with self.assertRaises(ValueError):
                preset_document(data)
        self.assertEqual(self.repo.presets()["revision"], 0)

    def test_collection_size_is_not_capped(self):
        presets = [
            preset(name=f"预设 {index}", identity=f"preset_{index}") for index in range(150)
        ]
        fragments = [
            fragment(name=f"片段 {index}", identity=f"fragment_{index}") for index in range(1200)
        ]
        document = preset_document(
            {"presets": presets, "defaults": {}, "fragments": fragments}
        )
        self.assertEqual(len(document["presets"]), 150)
        self.assertEqual(len(document["fragments"]), 1200)

    def test_oversized_document_is_rejected(self):
        with patch("kira_plugin_nai_studio.core.domain.MAX_DOCUMENT_BYTES", 64):
            with self.assertRaises(ValueError):
                preset_document({"presets": [preset()], "defaults": {}})

    def test_default_only_presets_round_trip_and_validate(self):
        document = preset_document(
            {
                "presets": [{**preset(name="默认画质"), "default_only": True}],
                "defaults": {"nai4": "guaji_nai4"},
            }
        )
        self.assertTrue(document["presets"][0]["default_only"])
        with self.assertRaises(ValueError):
            preset_document(
                {"presets": [{**preset(), "default_only": "yes"}], "defaults": {}}
            )

    def test_builtin_quality_default_survives_a_full_save(self):
        document = preset_document(
            {
                "presets": [preset()],
                "defaults": {"nai4": "builtin-quality-nai4", "nai5": ""},
            }
        )
        self.assertEqual(document["defaults"]["nai4"], "builtin-quality-nai4")
        with self.assertRaises(ValueError):
            preset_document(
                {"presets": [], "defaults": {"nai4": "builtin-quality-nai5"}}
            )

    def test_preset_search_is_paged_and_filtered(self):
        document = {
            "presets": [
                preset(name=f"风格 {index}", identity=f"style_{index}") for index in range(30)
            ]
        }
        first = preset_page(document, "nai4", limit=10)
        self.assertEqual((first["total"], len(first["items"]), first["has_more"]), (30, 10, True))
        last = preset_page(document, "nai4", offset=25, limit=10)
        self.assertEqual((len(last["items"]), last["has_more"]), (5, False))
        narrowed = preset_page(document, "nai4", query="风格 2", limit=20)
        self.assertEqual(narrowed["total"], 11)
        self.assertEqual(narrowed["items"][0]["id"], "style_2")
        with self.assertRaises(ValueError):
            preset_page(document, "nai4", limit=50)

    def test_absent_negative_and_empty_negative_are_distinct(self):
        absent = preset()
        absent.pop("negative_prompt")
        self.assertIsNone(Preset.parse(absent).negative_prompt)
        self.assertEqual(Preset.parse({**absent, "negative_prompt": ""}).negative_prompt, "")

    def test_fragments_roundtrip_old_client_preserves_new_data(self):
        value = fragment()
        self.repo.save_presets(0, {"presets": [preset()], "defaults": {}, "fragments": [value]})
        self.repo.save_presets(1, {"presets": [preset("新名称")], "defaults": {}})
        self.assertEqual(self.repo.presets()["fragments"], [value])
        self.repo.save_presets(2, {"presets": [], "defaults": {}, "fragments": []})
        self.assertEqual(self.repo.presets()["fragments"], [])

    def test_fragment_validation_is_atomic(self):
        for value in (
            {**fragment(), "category": "unknown"},
            {**fragment(), "prompt": ""},
            {**fragment(), "prompt": 23},
        ):
            with self.assertRaises(ValueError):
                Fragment.parse(value)
        with self.assertRaises(ValueError):
            self.repo.save_presets(
                0,
                {
                    "presets": [],
                    "defaults": {},
                    "fragments": [fragment(), fragment(identity="second")],
                },
            )
        self.assertEqual(self.repo.presets()["revision"], 0)

    def test_fragments_resolve_by_name_id_once_in_category_order(self):
        clothes = {**fragment("clothing", "白衬衣", "shirt"), "prompt": "white shirt"}
        document = {"fragments": [clothes, fragment()]}
        result = resolve_fragments(document, ["shirt", "青眼角色", "character_one"], "nai4")
        self.assertEqual([entry.id for entry in result], ["character_one", "shirt"])
        with self.assertRaises(ValueError):
            resolve_fragments(document, ["missing"], "nai4")

    def test_same_fragment_names_are_isolated_by_model(self):
        a, b = fragment(), {**fragment(identity="nai5_char", model="nai5"), "prompt": "green eyes"}
        self.repo.save_presets(0, {"presets": [], "defaults": {}, "fragments": [a, b]})
        self.assertEqual(
            resolve_fragments(self.repo.presets(), ["青眼角色"], "nai4")[0].prompt, a["prompt"]
        )
        self.assertEqual(
            resolve_fragments(self.repo.presets(), ["青眼角色"], "nai5")[0].prompt, "green eyes"
        )
        with self.assertRaises(ValueError):
            resolve_fragments(self.repo.presets(), [b["id"]], "nai4")

    def test_shared_presets_and_fragments_are_visible_in_both_models(self):
        style = {**preset(), "shared": True}
        character = {**fragment(), "shared": True}
        self.repo.save_presets(
            0,
            {
                "presets": [style],
                "defaults": {"nai4": "guaji_nai4", "nai5": "guaji_nai4"},
                "fragments": [character],
            },
        )
        document = self.repo.presets()
        self.assertTrue(document["presets"][0]["shared"])
        self.assertTrue(document["fragments"][0]["shared"])
        self.assertEqual(document["defaults"]["nai5"], "guaji_nai4")
        for model in ("nai4", "nai5"):
            with self.subTest(model=model):
                self.assertEqual(
                    resolve_fragments(document, ["青眼角色"], model)[0].prompt,
                    character["prompt"],
                )

    def test_shared_names_cannot_collide_with_the_other_model(self):
        shared_style = {**preset(), "shared": True}
        style = {**preset("挂机", "nai5_style"), "model": "nai5"}
        with self.assertRaises(ValueError):
            preset_document(
                {"presets": [shared_style, style], "defaults": {}, "fragments": []}
            )
        shared_fragment = {**fragment(), "shared": True}
        entry = fragment(identity="nai5_char", model="nai5")
        with self.assertRaises(ValueError):
            preset_document(
                {
                    "presets": [],
                    "defaults": {},
                    "fragments": [shared_fragment, entry],
                }
            )

    def test_shared_flag_must_be_boolean(self):
        for value in ({**preset(), "shared": "yes"}, {**fragment(), "shared": 1}):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    (Preset if "artist_prompt" in value else Fragment).parse(value)

    def test_fragment_without_a_model_defaults_to_nai4(self):
        value = fragment()
        value.pop("model")
        self.repo.save_presets(
            0,
            {"presets": [], "fragments": [value], "defaults": {"nai4": "", "nai5": ""}},
        )
        document = self.repo.presets()
        self.assertEqual(document["fragments"][0]["model"], "nai4")
        with self.assertRaises(ValueError):
            resolve_fragments(document, [value["id"]], "nai5")

    def test_configuration_validation_keeps_zero_and_rejects_invalid_fields(self):
        config = defaults()
        self.assertEqual(normalize(config)["queue"]["cooldown"], 0)
        config["nai4"]["steps"] = 29
        with self.assertRaises(ValueError):
            normalize(config)
        config["nai4"]["steps"] = 23
        config["connection"]["connections"] = json.dumps(
            [
                connection(
                    "relay", "https://user:password@example.com", "primary-key", name="中转"
                )
            ]
        )
        with self.assertRaisesRegex(ValueError, "不含账号"):
            normalize(config)
        config["connection"]["connections"] = json.dumps(
            [
                connection(
                    "relay", "https://example.com/v1", "primary-key", name="中转"
                ),
                connection("backup", "", "", name="备用接口"),
            ]
        )
        with self.assertRaisesRegex(ValueError, "缺少接口地址"):
            normalize(config)
        config["connection"]["connections"] = json.dumps(
            [
                connection("relay", "https://example.com/v1", "primary-key", name="中转"),
                connection(
                    "backup", "https://example.com/v1", "backup-key", name="备用接口"
                ),
            ]
        )
        config["connection"]["chain"] = json.dumps(["relay", "ghost"])
        self.assertEqual(
            json.loads(normalize(config)["connection"]["chain"]), ["relay", "backup"]
        )
        config["queue"]["max_images"] = 100001
        with self.assertRaises(ValueError):
            normalize(config)
        config["queue"]["max_images"] = 0
        self.assertEqual(normalize(config)["queue"]["max_images"], 0)


    def test_gallery_owner_filters_and_mutations_are_scoped(self):
        jobs = self.repo.enqueue(
            [
                {"owner": "alice", "request": {"model": "nai4", "prompt": "one"}},
                {"owner": "bob", "request": {"model": "nai4", "prompt": "two"}},
            ]
        )
        for job in jobs:
            self.repo.transition(job, "done")
            self.repo.write(self.repo.image_path(job["id"]), PNG)

        self.assertEqual(
            {item["owner"] for item in self.repo.gallery_items("alice")}, {"alice"}
        )
        self.assertEqual(self.repo.gallery(owner="alice")["total"], 1)
        self.assertEqual(self.repo.delete_tasks([jobs[1]["id"]], owner="alice"), [])
        with self.assertRaisesRegex(ValueError, "不存在"):
            self.repo.favorite_gallery_image(jobs[1]["id"], True, owner="alice")
        self.assertTrue(self.repo.image_path(jobs[1]["id"]).is_file())
        self.assertEqual(self.repo.delete_tasks([jobs[0]["id"]], owner="alice"), [jobs[0]["id"]])
        self.assertFalse(self.repo.image_path(jobs[0]["id"]).exists())
        self.assertEqual(self.repo.gallery(owner="alice")["total"], 0)

    def test_presets_returns_deep_copies_of_nested_values(self):
        self.repo.save_presets(0, {"presets": [preset()], "defaults": {}})
        first = self.repo.presets()
        first["presets"][0]["name"] = "mutated"
        first["defaults"]["nai4"] = "mutated"
        second = self.repo.presets()
        self.assertEqual(second["presets"][0]["name"], "挂机")
        self.assertEqual(second["defaults"]["nai4"], "")

    def test_document_is_shared_cache_and_default_entries_are_small(self):
        self.repo.save_presets(
            0,
            {
                "presets": [
                    preset(),
                    {**preset(name="画质", identity="quality"), "default_only": True},
                ],
                "fragments": [fragment()],
                "defaults": {"nai4": "quality"},
            },
        )
        first = self.repo.document()
        self.assertIs(first, self.repo.document())
        copy = self.repo.presets()
        self.assertIsNot(copy, self.repo.document())
        copy["presets"][0]["name"] = "copied"
        self.assertEqual(self.repo.document()["presets"][0]["name"], "挂机")
        entries = self.repo.default_entries()
        self.assertEqual(entries["revision"], self.repo.document()["revision"])
        self.assertEqual([item["id"] for item in entries["items"]], ["quality"])

    def test_commit_patch_bumps_revision_once_and_invalidates_cache(self):
        self.repo.save_presets(
            0, {"presets": [preset()], "fragments": [], "defaults": {"nai4": "guaji_nai4"}}
        )
        cached = self.repo.presets()
        updated = {**cached, "presets": [{**cached["presets"][0], "favorite": True}]}
        saved = self.repo.commit_patch(cached["revision"], updated)
        self.assertEqual(saved["revision"], cached["revision"] + 1)
        current = self.repo.presets()
        self.assertEqual(current["revision"], cached["revision"] + 1)
        self.assertTrue(current["presets"][0]["favorite"])
        self.assertEqual(current["defaults"]["nai4"], "guaji_nai4")
        with self.assertRaises(Conflict):
            self.repo.commit_patch(cached["revision"], updated)

    def test_commit_patch_rejects_documents_over_the_size_limit(self):
        self.repo.save_presets(0, {"presets": [preset()], "fragments": [], "defaults": {}})
        cached = self.repo.presets()
        with patch("kira_plugin_nai_studio.core.repository.MAX_DOCUMENT_BYTES", 64):
            with self.assertRaises(ValueError):
                self.repo.commit_patch(cached["revision"], cached)
        self.assertEqual(self.repo.presets()["revision"], cached["revision"])

    def test_set_default_rejects_invalid_targets_without_touching_cache(self):
        self.repo.save_presets(
            0, {"presets": [preset()], "fragments": [], "defaults": {"nai4": "guaji_nai4"}}
        )
        cached = self.repo.presets()
        for model, identity in (
            ("nai4", "ghost"),
            ("nai4", "builtin-quality-nai5"),
            ("nai9", "guaji_nai4"),
        ):
            with self.subTest(model=model, identity=identity):
                with self.assertRaises(ValueError):
                    self.repo.set_default(model, identity)
                self.assertEqual(self.repo.presets(), cached)
        self.repo.set_default("nai5", "builtin-quality-nai5")
        self.assertEqual(
            self.repo.presets()["defaults"],
            {"nai4": "guaji_nai4", "nai5": "builtin-quality-nai5"},
        )

    def test_save_default_preset_duplicate_name_keeps_document_and_cache(self):
        self.repo.save_presets(0, {"presets": [preset()], "fragments": [], "defaults": {}})
        cached = self.repo.presets()
        clash = {**preset(name=cached["presets"][0]["name"], identity="default_two")}
        with self.assertRaises(ValueError):
            self.repo.save_default_preset(clash)
        self.assertEqual(self.repo.presets(), cached)

    def test_save_default_preset_keeps_library_and_sets_selection(self):
        self.repo.save_presets(
            0,
            {
                "presets": [preset(), {**preset(name="另一个", identity="other_nai4")}],
                "fragments": [fragment()],
                "defaults": {"nai4": "other_nai4", "nai5": ""},
            },
        )
        revision = self.repo.save_default_preset(
            {
                "id": "quality",
                "name": "画质",
                "model": "nai4",
                "artist_prompt": "best quality",
                "append_quality": True,
            }
        )
        document = self.repo.presets()
        self.assertEqual(document["revision"], revision)
        self.assertEqual(document["defaults"], {"nai4": "quality", "nai5": ""})
        self.assertEqual(len(document["presets"]), 3)
        self.assertEqual(document["presets"][0]["id"], "quality")
        self.assertTrue(document["presets"][0]["default_only"])
        self.assertEqual([item["id"] for item in document["fragments"]], ["character_one"])
        updated = self.repo.save_default_preset(
            {
                "id": "quality",
                "name": "画质",
                "model": "nai4",
                "artist_prompt": "masterpiece",
                "append_quality": False,
            }
        )
        document = self.repo.presets()
        self.assertEqual(document["revision"], updated)
        self.assertEqual(len(document["presets"]), 3)
        entry = next(item for item in document["presets"] if item["id"] == "quality")
        self.assertEqual(entry["artist_prompt"], "masterpiece")
        self.assertFalse(entry["append_quality"])

    def test_delete_default_preset_repoints_selection_without_full_write(self):
        self.repo.save_presets(
            0,
            {
                "presets": [{**preset(name="甲", identity="default_a"), "default_only": True}],
                "fragments": [],
                "defaults": {"nai4": "default_a", "nai5": ""},
            },
        )
        self.repo.save_default_preset(
            {"id": "default_b", "name": "乙", "model": "nai4", "artist_prompt": "x"}
        )
        self.repo.delete_default_preset("default_b")
        document = self.repo.presets()
        self.assertEqual(document["defaults"]["nai4"], "default_a")
        self.assertNotIn("default_b", [item["id"] for item in document["presets"]])
        self.repo.delete_default_preset("default_a")
        self.assertEqual(self.repo.presets()["defaults"]["nai4"], "")
        with self.assertRaises(ValueError):
            self.repo.delete_default_preset("default_a")
        with self.assertRaises(ValueError):
            self.repo.delete_default_preset("builtin-quality-nai4")

class PluginTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ctx = context(self.tmp.name)
        cfg = defaults()
        cfg["nai4"]["size"] = "512x512"
        cfg["queue"]["batch"] = 4
        self.plugin = NaiStudio(self.ctx, cfg)
        await self.plugin.initialize()
        self.plugin.client.generate = AsyncMock(return_value=(PNG, "primary", None, 7))
        self.plugin.repo.save_presets(
            0, {"presets": [preset()], "defaults": {"nai4": "guaji_nai4"}}
        )

    async def asyncTearDown(self):
        await self.plugin.terminate()
        self.tmp.cleanup()

    async def finish(self):
        while self.plugin.worker.tasks:
            await asyncio.gather(*list(self.plugin.worker.tasks.values()))

    async def generate(self, batch=None, **kwargs):
        return await StudioTool(self.plugin, "nai_generate", "", {}).execute(
            batch or event(), prompt="a tree", **kwargs
        )

    async def test_form_saved_preset_is_used_in_real_tool_request(self):
        await self.generate(count=2)
        await self.finish()
        self.assertEqual(self.plugin.client.generate.await_count, 2)
        request = self.plugin.client.generate.await_args.args[0]
        self.assertEqual(request.negative_prompt, "lowres, bad hands")
        self.assertEqual(
            request.prompt, "a tree, 1.4::artist:yun cao bing::, 1::artist:hanozuku::"
        )
        self.assertTrue(all(j["state"] == "done" for j in self.plugin.repo.jobs()))
        self.assertEqual(self.ctx.send_message_chain.await_count, 2)

    def images_event(self, *payloads, text="把圈里的猫改成狗"):
        batch = event(text=text)
        batch.messages[0].chain = MessageChain(
            [Text(text)]
            + [
                Image("base64://" + base64.b64encode(item).decode())
                for item in payloads
            ]
        )
        return batch

    def stub_ai_upscale(self):
        from kira_plugin_nai_studio.core.ai_upscale import Result

        self.plugin.plugin_cfg["ai_upscale"].update(
            enabled=True, backend="http", http_url="http://127.0.0.1:8189/upscale"
        )

        async def enlarge(options, data, factor, *, before_transfer):
            self.assertEqual(options.backend, "http")
            await before_transfer()
            with PILImage.open(io.BytesIO(data)) as source:
                width, height = source.size
            size = (width * factor, height * factor)
            result = io.BytesIO()
            PILImage.new("RGB", size).save(result, "PNG")
            return Result(result.getvalue(), (width, height), size)

        run = AsyncMock(side_effect=enlarge)
        self.plugin._ai_upscaler.run = run
        return run

    async def test_ai_upscale_catalog_gate_and_explicit_single_attachment(self):
        batch = self.images_event(PNG, text="请用 NAI 给这张图做 AI 超分 2 倍")
        self.assertNotIn("ai_upscale", self.plugin.tools(batch)[0].parts)
        run = self.stub_ai_upscale()
        unnamed = event(text="给这张图做 AI 超分 2 倍")
        rejected = await self.plugin.tools(unnamed)[0].execute(unnamed, action="ai_upscale", factor=2)
        self.assertIn("没有点名", json.loads(rejected)["说明"])
        plain = event(text="介绍 NAI 的 AI 超分")
        plain_tool = self.plugin.tools(plain)[0]
        self.assertIn("ai_upscale", plain_tool.parts)
        plain_reply = json.loads(await plain_tool.execute(plain, action="ai_upscale", factor=2))
        self.assertEqual(plain_reply["状态"], "参数不对")
        self.assertIn("明确说", plain_reply["说明"])
        self.assertEqual(self.plugin.repo.jobs(), [])
        run.assert_not_awaited()
        self.plugin.client.generate.assert_not_awaited()
        self.ctx.send_message_chain.assert_not_awaited()
        tool = self.plugin.tools(batch)[0]
        self.assertIn("ai_upscale", tool.parts)
        prepared = await tool.execute(batch, action="prepare", operation="ai_upscale")
        self.assertIn("已准备", prepared)
        result = await tool.execute(batch, action="ai_upscale", factor=2)
        self.assertIn("AI 超分完成", result)
        self.assertIn("已发送，新图编号 nai-", result)
        self.assertIn("已提交过", await tool.execute(batch, action="ai_upscale", factor=2))
        self.assertEqual(run.await_count, 1)
        self.assertEqual(run.await_args.args[1], PNG)
        jobs = self.plugin.repo.jobs()
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["source"], "ai_upscale")
        self.assertEqual(jobs[0]["owner"], self.plugin.owner(batch))
        self.assertEqual(jobs[0]["request"]["width"], 2 * PILImage.open(io.BytesIO(PNG)).width)
        self.ctx.send_message_chain.assert_awaited_once()
        self.plugin.client.generate.assert_not_awaited()

    async def test_ai_upscale_cannot_invent_selection_or_use_other_owner_image(self):
        run = self.stub_ai_upscale()
        multi = self.images_event(PNG, PNG, text="帮我给这张图超分")
        with self.assertRaisesRegex(ValueError, "多张候选图"):
            await self.plugin.nai_ai_upscale(multi)
        with self.assertRaisesRegex(ValueError, "附图序号和本条消息不一致"):
            await self.plugin.nai_ai_upscale(multi, image_index=2)
        with self.assertRaisesRegex(ValueError, "倍数和本条消息不一致"):
            await self.plugin.nai_ai_upscale(multi, factor=4)
        await self.generate(event(user="someone-else"))
        await self.finish()
        image = "nai-" + self.plugin.repo.jobs()[0]["id"]
        with self.assertRaises(ValueError):
            await self.plugin.nai_ai_upscale(event(text=f"给 {image} 做 AI 超分 2 倍"), image=image)
        self.plugin.plugin_cfg["access"]["mode"] = "allowlist"
        with self.assertRaises(ValueError):
            await self.plugin.nai_ai_upscale(multi)
        run.assert_not_awaited()

    async def test_ai_upscale_stale_permission_prevents_transfer(self):
        run = self.stub_ai_upscale()
        complete = run.side_effect
        sent = []

        async def changed(*args, before_transfer):
            self.plugin.plugin_cfg["ai_upscale"]["enabled"] = False
            await before_transfer()
            sent.append(True)
            return await complete(*args, before_transfer=before_transfer)

        run.side_effect = changed
        name = "请用 AI 超分这张图 2 倍"
        with self.assertRaisesRegex(ValueError, "设置在这次操作中改过"):
            await self.plugin.nai_ai_upscale(self.images_event(PNG, text=name))
        self.assertEqual(sent, [])
        self.assertEqual(self.plugin.repo.jobs(), [])
        self.ctx.send_message_chain.assert_not_awaited()

    async def test_ai_upscale_send_failure_keeps_one_saved_picture(self):
        run = self.stub_ai_upscale()
        self.ctx.send_message_chain.side_effect = RuntimeError("fixture-unknown-delivery")
        batch = self.images_event(PNG, text="请超分这张图 两倍")
        with self.assertRaisesRegex(ValueError, "已存到图库.*发图未确认"):
            await self.plugin.nai_ai_upscale(batch)
        with self.assertRaisesRegex(ValueError, "已提交过"):
            await self.plugin.nai_ai_upscale(batch)
        self.assertEqual(len(self.plugin.repo.jobs()), 1)
        run.assert_awaited_once()
        self.ctx.send_message_chain.assert_awaited_once()

    async def test_inpaint_uses_the_difference_between_two_pictures(self):
        marked = ringed(PNG)
        text = await StudioTool(self.plugin, "nai_inpaint", "", {}).execute(
            self.images_event(PNG, marked), prompt="turn the cat into a dog"
        )
        self.assertEqual(text["状态"], "成功")
        kwargs = self.plugin.client.generate.await_args.kwargs
        self.assertIsNotNone(kwargs["mask"])
        self.assertTrue(kwargs["reference"].startswith(b"\x89PNG"))

    async def test_inpaint_keeps_the_untouched_copy_when_two_pictures_arrive(self):
        marked = ringed(PNG)
        await StudioTool(self.plugin, "nai_inpaint", "", {}).execute(
            self.images_event(PNG, marked), prompt="turn the cat into a dog"
        )
        reference = self.plugin.client.generate.await_args.kwargs["reference"]
        image = PILImage.open(io.BytesIO(reference)).convert("RGB")
        pixels = image.load()
        red = 0
        for y in range(image.height):
            for x in range(image.width):
                red_r, red_g, red_b = pixels[x, y]
                if red_r > 200 and red_g < 80 and red_b < 80:
                    red += 1
        self.assertLess(red, 10)

    async def test_inpaint_finds_a_circle_on_one_picture(self):
        marked = ringed(PNG)
        text = await StudioTool(self.plugin, "nai_inpaint", "", {}).execute(
            self.images_event(marked), prompt="turn the circle into a dog"
        )
        self.assertEqual(text["状态"], "成功")
        self.assertIsNotNone(self.plugin.client.generate.await_args.kwargs["mask"])

    async def test_inpaint_refuses_when_it_cannot_find_a_mark(self):
        text = await StudioTool(self.plugin, "nai_inpaint", "", {}).execute(
            self.images_event(PNG), prompt="turn the circle into a dog"
        )
        self.assertEqual(json.loads(text)["状态"], "没画成")
        self.plugin.client.generate.assert_not_awaited()

    async def test_inpaint_keeps_the_original_and_the_mask_for_later(self):
        marked = ringed(PNG)
        await StudioTool(self.plugin, "nai_inpaint", "", {}).execute(
            self.images_event(PNG, marked), prompt="turn the cat into a dog"
        )
        job = self.plugin.repo.jobs()[0]
        self.assertEqual(job["source"], "inpaint")
        self.assertTrue(job["mask"])
        self.assertTrue(job["derived_from"])
        self.assertEqual(
            self.plugin.repo.reference_path(job["derived_from"]).read_bytes(), PNG
        )
        mask = PILImage.open(
            io.BytesIO(self.plugin.repo.reference_path(job["mask"]).read_bytes())
        )
        self.assertEqual(mask.mode, "L")
        live = self.plugin.repo.live_references()
        self.assertIn(job["mask"], live)
        self.assertIn(job["derived_from"], live)
        # 原图和蒙版都算存活，清理时不能被当成孤儿删掉。
        self.assertEqual(self.plugin.repo.purge_orphan_references(0), 0)
        self.assertTrue(self.plugin.repo.reference_path(job["mask"]).is_file())

    async def test_inpaint_continues_from_the_saved_mask(self):
        first = await StudioTool(self.plugin, "nai_inpaint", "", {}).execute(
            self.images_event(PNG, ringed(PNG)), prompt="turn the cat into a dog"
        )
        self.assertEqual(first["状态"], "成功")
        stored = self.plugin.repo.jobs()[0]
        handle = search.handle(stored["id"])
        second = await self.plugin.nai_inpaint(event(), "make it blue", task=handle)
        self.assertEqual(second["状态"], "成功")
        self.assertEqual(self.plugin.client.generate.await_count, 2)
        latest = self.plugin.repo.jobs()[0]
        self.assertEqual(latest["source"], "inpaint")
        self.assertEqual(latest["derived_from"], stored["derived_from"])
        self.assertEqual(latest["mask"], stored["mask"])
        kwargs = self.plugin.client.generate.await_args.kwargs
        # 默认聚焦重绘：底图裁出一块放大到约 1MP，蒙版与请求同尺寸。
        reference = PILImage.open(io.BytesIO(kwargs["reference"]))
        mask = PILImage.open(io.BytesIO(kwargs["mask"]))
        self.assertEqual(reference.size, (1024, 1024))
        self.assertEqual(mask.size, reference.size)

    async def test_inpaint_only_continues_a_real_repaint(self):
        await self.generate()
        await self.finish()
        job = self.plugin.repo.jobs()[0]
        with self.assertRaises(ValueError) as caught:
            await self.plugin.nai_inpaint(
                event(), "make it blue", task=search.handle(job["id"])
            )
        self.assertIn("不是局部重画的结果", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            await self.plugin.nai_inpaint(event(), "make it blue", task="nai-nothing")
        self.assertIn("没有对应的任务", str(caught.exception))

    async def test_inpaint_says_when_the_saved_mask_is_gone(self):
        await StudioTool(self.plugin, "nai_inpaint", "", {}).execute(
            self.images_event(PNG, ringed(PNG)), prompt="turn the cat into a dog"
        )
        stored = self.plugin.repo.jobs()[0]
        self.plugin.repo.reference_path(stored["mask"]).unlink()
        with self.assertRaises(ValueError) as caught:
            await self.plugin.nai_inpaint(
                event(), "make it blue", task=search.handle(stored["id"])
            )
        self.assertIn("已经被清理了", str(caught.exception))

    async def test_inpaint_refuses_a_task_mixed_with_pictures(self):
        with self.assertRaises(ValueError) as caught:
            await self.plugin.nai_inpaint(
                event(), "make it blue", task="nai-x", image="nai-y"
            )
        self.assertIn("只选择一种", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            await self.plugin.nai_inpaint(event(), "make it blue", task=3)
        self.assertIn("编号必须是文字", str(caught.exception))

    def gallery_picture(self, data):
        job = self.plugin.repo.add_finished(
            {
                "owner": self.plugin.owner(event()),
                "sid": event().sid,
                "batch": "",
                "count": 1,
                "request": {},
                "source": "test",
                "artist": "",
                "raw": True,
                "preview": "",
                "target": "",
                "provider": "",
                "derived_from": "",
            }
        )
        self.plugin.repo.write_image(job["id"], data)
        return search.handle(job["id"])

    async def inpaint_mask_asset(self, mask_image=None, caller=None):
        context, _target = await self.plugin._action_context(event(), "nai4")
        if mask_image is None:
            mask_image = PILImage.new("L", (64, 64), 0)
            ImageDraw.Draw(mask_image).rectangle((16, 16, 47, 47), fill=255)
        buffer = io.BytesIO()
        mask_image.save(buffer, format="PNG")
        self.mask_asset_sequence = getattr(self, "mask_asset_sequence", 0) + 1
        return await asyncio.to_thread(
            self.plugin.asset_service.save_image, caller or context.caller, buffer.getvalue(),
            f"画布蒙版-{self.mask_asset_sequence}",
        )

    async def test_inpaint_uses_owned_mask_asset_and_does_not_expand_it_again(self):
        clean = self.gallery_picture(PNG)
        asset = await self.inpaint_mask_asset()
        self.plugin.plugin_cfg["access"]["mask_grow"] = 8
        red = io.BytesIO()
        PILImage.new("RGB", (64, 64), "red").save(red, format="PNG")
        self.plugin.client.generate.return_value = (red.getvalue(), "primary", None, 7)
        text = await self.plugin.nai_inpaint(
            event(), "make the selected part red", image=clean, mask=asset.id, focus=False
        )
        self.assertEqual(text["状态"], "成功")
        job = self.plugin.repo.jobs()[0]
        self.assertEqual(job["mark"], "asset")
        saved = main_module.marks.load_mask(self.plugin.repo.reference_path(job["mask"]).read_bytes())
        self.assertEqual(saved.getbbox(), (16, 16, 48, 48))
        self.assertEqual(self.plugin.repo.reference_path(job["derived_from"]).read_bytes(), PNG)
        picture = PILImage.open(self.plugin.repo.image_path(job["id"])).convert("RGB")
        self.assertEqual(picture.getpixel((0, 0)), (34, 136, 102))
        self.assertNotEqual(picture.getpixel((32, 32)), (34, 136, 102))
        self.assertGreater(picture.getpixel((32, 32))[0], 34)

    async def test_inpaint_mask_asset_keeps_focus_and_saved_mask_reuse(self):
        clean = self.gallery_picture(PNG)
        asset = await self.inpaint_mask_asset()
        self.plugin.plugin_cfg["access"]["mask_grow"] = 8
        await self.plugin.nai_inpaint(event(), "make the selected part blue", image=clean, mask=asset.id)
        first = self.plugin.repo.jobs()[0]
        request = self.plugin.client.generate.await_args.args[0]
        self.assertEqual((request.width, request.height), (1024, 1024))
        await self.plugin.nai_inpaint(event(), "make it green", task=search.handle(first["id"]))
        second = self.plugin.repo.jobs()[0]
        self.assertEqual(second["mask"], first["mask"])
        self.assertEqual(second["derived_from"], first["derived_from"])

    async def test_inpaint_rejects_bad_mask_assets_before_request(self):
        clean = self.gallery_picture(PNG)
        context, _target = await self.plugin._action_context(event(), "nai4")
        other = await self.inpaint_mask_asset(caller=replace(context.caller, user_id="other"))
        small = await self.inpaint_mask_asset(PILImage.new("L", (32, 32), 255))
        empty = await self.inpaint_mask_asset(PILImage.new("L", (64, 64), 0))
        color = await self.inpaint_mask_asset(PILImage.new("RGB", (64, 64), "red"))
        for identity, message in (("does-not-exist", "不属于"), (other.id, "不属于"),
                                  (small.id, "尺寸"), (empty.id, "空的"), (color.id, "彩色图")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                await self.plugin.nai_inpaint(event(), "make it blue", image=clean, mask=identity)
        self.plugin.client.generate.assert_not_awaited()

    async def test_inpaint_rejects_mask_mixed_with_other_sources(self):
        cases = ({"mask": "x"}, {"mask": "x", "image": "nai-x", "marked": "nai-y"},
                 {"mask": "x", "image": "nai-x", "task": "nai-y"},
                 {"mask": "x", "image": "nai-x", "image_index": 1},
                 {"mask": 3, "image": "nai-x"})
        for parameters in cases:
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                await self.plugin.nai_inpaint(event(), "make it blue", **parameters)
        self.plugin.client.generate.assert_not_awaited()

    async def test_inpaint_takes_both_pictures_from_the_gallery(self):
        # webchat 没有附图，只能靠图库编号：image 是原图、marked 是画了标记的那张。
        await self.generate()
        await self.finish()
        clean = self.plugin.repo.jobs()[0]
        marked = self.gallery_picture(ringed(PNG))
        text = await self.plugin.nai_inpaint(
            event(),
            "turn the cat into a dog",
            image=search.handle(clean["id"]),
            marked=marked,
        )
        self.assertEqual(text["状态"], "成功")
        kwargs = self.plugin.client.generate.await_args.kwargs
        reference = PILImage.open(io.BytesIO(kwargs["reference"]))
        self.assertEqual(reference.size, (1024, 1024))
        self.assertIsNotNone(kwargs["mask"])

    async def test_inpaint_takes_only_the_marked_picture_from_the_gallery(self):
        marked = self.gallery_picture(ringed(PNG))
        text = await self.plugin.nai_inpaint(
            event(), "turn the circle into a dog", marked=marked
        )
        self.assertEqual(text["状态"], "成功")
        self.assertIsNotNone(self.plugin.client.generate.await_args.kwargs["mask"])

    async def test_director_references_can_come_from_the_gallery(self):
        await self.generate()
        await self.finish()
        first = self.plugin.repo.jobs()[0]
        second = self.gallery_picture(ringed(PNG))
        await self.generate(
            model="nai4",
            director=[
                {"image": search.handle(first["id"]), "kind": "style", "strength": 0.8},
                {"image": second, "kind": "character", "prefer_same_outfit": True},
            ],
        )
        await self.finish()
        request = self.plugin.client.generate.await_args.args[0]
        self.assertEqual([item.kind for item in request.director], ["style", "character"])
        self.assertEqual(request.director[0].strength, 0.8)
        images = self.plugin.client.generate.await_args.kwargs["director_images"]
        self.assertEqual(images[0], PNG)
        self.assertEqual(images[1], ringed(PNG))

    async def test_repeated_gallery_director_reads_once(self):
        identity = self.gallery_picture(ringed(PNG))
        with patch.object(self.plugin, "gallery_reference", wraps=self.plugin.gallery_reference) as read:
            await self.generate(model="nai4", director=[
                {"image": identity, "kind": "style", "strength": 0.3},
                {"image": identity.upper(), "kind": "character", "strength": 0.7},
            ])
            await self.finish()
        self.assertEqual(read.call_count, 1)
        request = self.plugin.client.generate.await_args.args[0]
        self.assertEqual([(ref.kind, ref.strength) for ref in request.director],
                         [("style", 0.3), ("character", 0.7)])
        self.assertEqual(list(self.plugin.client.generate.await_args.kwargs["director_images"]),
                         [ringed(PNG), ringed(PNG)])

    async def test_recall_restores_the_sampling_values_of_this_chat(self):
        owner = self.plugin.owner(event())
        state = self.plugin.repo.state(owner)
        state["sampling"] = sampling_memory.remember(
            state, event().sid, "nai4",
            SimpleNamespace(
                steps=12, scale=7.5, cfg_rescale=0.2,
                sampler="k_euler", noise_schedule="exponential", variety_plus=True,
            ),
        )
        self.plugin.repo.save_state(owner, state)
        text = await self.generate(model="nai4", recall=True)
        await self.finish()
        request = self.plugin.client.generate.await_args.args[0]
        self.assertEqual(request.steps, 12)
        self.assertEqual(request.scale, 7.5)
        self.assertEqual(request.cfg_rescale, 0.2)
        self.assertEqual(request.sampler, "k_euler")
        self.assertEqual(request.noise_schedule, "exponential")
        self.assertTrue(request.variety_plus)
        self.assertIn(
            "按上次记下的参数：12 步，CFG 7.5，重缩放 0.2，采样 k_euler，噪声 exponential，加变化",
            json.loads(text)["说明"],
        )

    async def test_recall_leaves_what_the_caller_typed_alone(self):
        owner = self.plugin.owner(event())
        state = self.plugin.repo.state(owner)
        state["sampling"] = sampling_memory.remember(
            state, event().sid, "nai4",
            SimpleNamespace(
                steps=12, scale=7.5, cfg_rescale=0.2,
                sampler="k_euler", noise_schedule="exponential", variety_plus=False,
            ),
        )
        self.plugin.repo.save_state(owner, state)
        await self.generate(model="nai4", recall=True, steps=20, scale=3)
        await self.finish()
        request = self.plugin.client.generate.await_args.args[0]
        self.assertEqual((request.steps, request.scale), (20, 3))
        self.assertEqual(request.sampler, "k_euler")
        self.assertEqual(request.cfg_rescale, 0.2)

    async def test_recall_drops_an_algorithm_the_model_will_not_take(self):
        owner = self.plugin.owner(event())
        state = self.plugin.repo.state(owner)
        state["sampling"] = sampling_memory.remember(
            state, event().sid, "nai4",
            SimpleNamespace(
                steps=12, scale=7.5, cfg_rescale=0.2,
                sampler="ddim", noise_schedule="karras", variety_plus=False,
            ),
        )
        self.plugin.repo.save_state(owner, state)
        text = await self.generate(model="nai4", recall=True)
        await self.finish()
        request = self.plugin.client.generate.await_args.args[0]
        self.assertEqual(request.steps, 12)
        self.assertEqual(request.sampler, "k_euler_ancestral")
        self.assertEqual(request.noise_schedule, "karras")
        self.assertIn("上次记下的生成算法现在不支持", json.loads(text)["说明"])

    async def test_recall_without_memory_falls_back_to_the_settings(self):
        text = await self.generate(model="nai4", recall=True)
        await self.finish()
        self.assertIn("还没在这个模型上记过参数", json.loads(text)["说明"])

    async def test_a_finished_generation_remembers_the_sampling_values(self):
        await self.generate(model="nai4", steps=12, scale=7.5)
        await self.finish()
        request = self.plugin.client.generate.await_args.args[0]
        state = self.plugin.repo.state(self.plugin.owner(event()))
        saved = state["sampling"][sampling_memory.key(event().sid, "nai4")]
        for name in sampling_memory.SAMPLING_FIELDS:
            self.assertEqual(saved[name], getattr(request, name), name)
        self.assertEqual(saved["steps"], 12)
        self.assertNotIn(sampling_memory.key(event().sid, "nai5"), state["sampling"])

    async def test_sent_bytes_keep_their_own_format(self):
        jpeg = b"\xff\xd8\xff\xe0" + b"jpeg-body"
        await self.plugin.send_image("qq:gm:group", jpeg)
        image = self.ctx.send_message_chain.await_args.args[1][0]
        self.assertEqual(image.mime, "image/jpeg")
        self.assertEqual(base64.b64decode(await image.to_base64()), jpeg)
        await self.plugin.send_image("qq:gm:group", PNG)
        image = self.ctx.send_message_chain.await_args.args[1][0]
        self.assertEqual(image.mime, "image/png")
        self.assertEqual(base64.b64decode(await image.to_base64()), PNG)

    async def test_sending_removes_the_temp_copy_the_adapter_made(self):
        """适配器把 base64 落到 data/temp 才发得出去，发完这份副本必须删掉。"""
        made = []

        class TempImage:
            def __init__(self, data, mime=None, **_):
                self.data = data
                self.mime = mime
                self.dropped = 0
                made.append(self)

            def del_cache(self):
                self.dropped += 1

        async def ok(recipient, chain):
            return KiraIMSentResult(ok=True)

        async def broken(recipient, chain):
            raise RuntimeError("fixture-send-failed")

        with patch.object(main_module, "Image", TempImage), patch.object(
            self.ctx, "send_message_chain", ok
        ):
            await self.plugin.send_image("qq:gm:group", PNG)
        self.assertEqual(made[-1].dropped, 1)
        with patch.object(main_module, "Image", TempImage), patch.object(
            self.ctx, "send_message_chain", broken
        ):
            with self.assertRaises(RuntimeError):
                await self.plugin.send_image("qq:gm:group", PNG)
        self.assertEqual(made[-1].dropped, 1)

    async def test_send_cleanup_tolerates_a_host_without_del_cache(self):
        """老一点儿的宿主没有 del_cache，发图不能因此报错。"""

        class StaleImage:
            def __init__(self, data, mime=None, **_):
                self.data = data
                self.mime = mime

            @property
            def file(self):
                return self.data

        before = self.ctx.send_message_chain.await_count
        with patch.object(main_module, "Image", StaleImage):
            await self.plugin.send_image("qq:gm:group", PNG)
        self.assertEqual(self.ctx.send_message_chain.await_count, before + 1)

    async def test_find_returns_a_handle_and_retrieve_sends_that_picture(self):
        await self.generate()
        await self.finish()
        found = json.loads(
            await StudioTool(self.plugin, "nai_find", "", {}).execute(event(), query="tree")
        )
        self.assertEqual(found["找到"], 1)
        entry = found["图片"][0]
        self.assertTrue(entry["编号"].startswith("nai-"))
        self.assertEqual(entry["什么时候"], "今天")
        self.assertEqual(entry["尺寸"], "64×64")
        recent = json.loads(await StudioTool(self.plugin, "nai_find", "", {}).execute(event(), limit=1))
        self.assertEqual(recent["图片"], [entry])
        self.assertIn("tree", entry["内容"])
        self.assertNotIn("state", entry)
        self.assertNotIn("kind", entry)
        before = self.ctx.send_message_chain.await_count
        message = await StudioTool(self.plugin, "nai_retrieve", "", {}).execute(
            event(), image=entry["编号"]
        )
        self.assertIn("没有重新生成", message)
        self.assertEqual(self.ctx.send_message_chain.await_count, before + 1)

    async def test_retrieve_by_index_uses_the_last_find(self):
        await self.generate(count=2)
        await self.finish()
        await StudioTool(self.plugin, "nai_find", "", {}).execute(event())
        before = self.ctx.send_message_chain.await_count
        message = await StudioTool(self.plugin, "nai_retrieve", "", {}).execute(event(), index=2)
        self.assertIn("没有重新生成", message)
        self.assertEqual(self.ctx.send_message_chain.await_count, before + 1)

    async def test_resend_by_content_finds_the_old_picture_without_drawing(self):
        await self.generate()
        await self.finish()
        draws = self.plugin.client.generate.await_count
        message = await StudioTool(self.plugin, "nai_resend", "", {}).execute(
            event(), query="tree"
        )
        self.assertIn("没有重新画", message)
        self.assertEqual(self.plugin.client.generate.await_count, draws)

    async def test_resend_by_content_says_so_when_nothing_matches(self):
        await self.generate()
        await self.finish()
        answer = json.loads(
            await StudioTool(self.plugin, "nai_resend", "", {}).execute(event(), query="beach")
        )
        self.assertEqual(answer["状态"], "没有找到")

    async def test_find_reports_nothing_for_an_unmatched_word(self):
        await self.generate()
        await self.finish()
        found = json.loads(
            await StudioTool(self.plugin, "nai_find", "", {}).execute(event(), query="beach")
        )
        self.assertEqual(found["找到"], 0)

    async def test_admin_chat_finds_pictures_from_another_session(self):
        # The gallery already lists every session for the web admin; find and
        # retrieve must agree with it or older pictures become invisible.
        old = self.plugin.repo.add_finished(
            {
                "owner": "another-owner",
                "sid": "webchat:dm:admin",
                "request": {"prompt": "tree under the moon"},
            }
        )
        self.plugin.repo.write_image(old["id"], PNG)
        admin = event(user="admin", session="webchat:dm:admin")
        found = json.loads(
            await StudioTool(self.plugin, "nai_find", "", {}).execute(admin, query="tree")
        )
        self.assertEqual(found["找到"], 1)
        before = self.ctx.send_message_chain.await_count
        message = await StudioTool(self.plugin, "nai_retrieve", "", {}).execute(
            admin, image=found["图片"][0]["编号"]
        )
        self.assertIn("没有重新生成", message)
        self.assertEqual(self.ctx.send_message_chain.await_count, before + 1)

    async def test_other_chats_still_only_see_their_own_pictures(self):
        old = self.plugin.repo.add_finished(
            {
                "owner": "another-owner",
                "sid": "webchat:dm:admin",
                "request": {"prompt": "tree under the moon"},
            }
        )
        self.plugin.repo.write_image(old["id"], PNG)
        found = json.loads(
            await StudioTool(self.plugin, "nai_find", "", {}).execute(event(), query="tree")
        )
        self.assertEqual(found["找到"], 0)

    async def test_job_records_the_preset_name_and_fragment_categories(self):
        document = self.plugin.repo.presets()
        self.plugin.repo.save_presets(
            document["revision"], {**document, "fragments": [fragment()]}
        )
        await StudioTool(self.plugin, "nai_generate", "", {}).execute(
            event(), prompt="a tree", fragments=["青眼角色"]
        )
        await self.finish()
        job = self.plugin.repo.jobs()[0]
        self.assertEqual(job["preset"], "挂机")
        self.assertEqual(job["fragments"], [{"name": "青眼角色", "category": "character"}])

    async def test_roll_count_submits_same_prompt_as_separate_jobs(self):
        await self.generate(count=4)
        await self.finish()
        jobs = self.plugin.repo.jobs()
        self.assertEqual(len(jobs), 4)
        # All four jobs share the same batch and have the same prompt.
        self.assertEqual(len({j["batch"] for j in jobs}), 1)
        self.assertEqual(len({j["request"]["prompt"] for j in jobs}), 1)
        self.assertEqual(self.plugin.client.generate.await_count, 4)
        self.assertEqual(self.ctx.send_message_chain.await_count, 4)

    async def test_default_style_quality_applies_without_using_sample_prompt(self):
        document = self.plugin.repo.presets()
        style = {
            **preset(),
            "artist_prompt": "1.4::artist:yun cao bing::, best quality",
            "preview_prompt": "sample-only, beach",
        }
        self.plugin.repo.save_presets(document["revision"], {**document, "presets": [style]})
        await StudioTool(self.plugin, "nai_generate", "", {}).execute(
            event(text="用nai4画一个女孩"), prompt="1girl, solo"
        )
        await self.finish()
        request = self.plugin.client.generate.await_args.args[0]
        self.assertEqual(request.prompt, "1girl, solo, " + style["artist_prompt"])
        self.assertNotIn("sample-only", request.prompt)

    async def test_description_does_not_expand_fragment_unless_tool_references_it(self):
        document = self.plugin.repo.presets()
        character = fragment(name="青眼短发")
        self.plugin.repo.save_presets(document["revision"], {**document, "fragments": [character]})
        tool = StudioTool(self.plugin, "nai_generate", "", {})
        await tool.execute(
            event(text="用nai4画一个青眼短发的女孩"),
            prompt="1girl, blue eyes, short hair",
        )
        await self.finish()
        self.assertEqual(
            self.plugin.client.generate.await_args.args[0].prompt,
            "1girl, blue eyes, short hair, "
            "1.4::artist:yun cao bing::, 1::artist:hanozuku::",
        )
        await tool.execute(
            event(text="用nai4画一个女孩，使用青眼短发预设"),
            prompt="1girl, solo",
            fragments=["青眼短发"],
        )
        await self.finish()
        self.assertEqual(
            self.plugin.client.generate.await_args.args[0].prompt,
            "1.2::blue eyes::, adult, short hair, 1girl, solo, "
            "1.4::artist:yun cao bing::, 1::artist:hanozuku::",
        )

    async def test_user_selection_and_explicit_request_override_global_default(self):
        document = self.plugin.repo.presets()
        second = {**preset("第二画风", "second"), "artist_prompt": "watercolor"}
        self.plugin.repo.save_presets(
            document["revision"], {**document, "presets": [preset(), second]}
        )
        batch = event()
        self.assertEqual(self.plugin.selected_preset(batch, "nai4").id, "guaji_nai4")
        await self.plugin.nai_select(batch, "nai4", "second")
        self.assertEqual(self.plugin.selected_preset(batch, "nai4").id, "second")
        self.assertEqual(self.plugin.selected_preset(batch, "nai4", "guaji_nai4").id, "guaji_nai4")
        self.assertIsNone(self.plugin.selected_preset(batch, "nai4", "none"))

    async def test_saved_fragments_are_composed_once(self):
        document = self.plugin.repo.presets()
        values = [
            fragment(),
            {**fragment("clothing", "白衬衣", "shirt"), "prompt": "white shirt"},
            {**fragment("scene", "公园", "park"), "prompt": "park, daylight"},
            {**fragment("action", "站立", "standing"), "prompt": "standing"},
        ]
        self.plugin.repo.save_presets(document["revision"], {**document, "fragments": values})
        await self.generate(
            fragments=["standing", "park", "shirt", "青眼角色", "character_one"]
        )
        await self.finish()
        request = self.plugin.client.generate.await_args.args[0]
        expected = ", ".join(
            [*(value["prompt"] for value in values), "a tree", preset()["artist_prompt"].rstrip(",")]
        )
        self.assertEqual(request.prompt, expected)
        self.assertEqual(request.negative_prompt, preset()["negative_prompt"])
        self.assertIn("white shirt", await self.plugin.nai_fragments(event(), "clothing"))

    async def test_invalid_or_unrequested_fragments_do_not_generate(self):
        for value in (["missing"], "character_one", [True]):
            result = await self.generate(fragments=value)
            self.assertTrue(result and "已提交" not in result, result)
        self.plugin.client.generate.assert_not_awaited()
        await self.generate()
        await self.finish()
        self.assertNotIn("blue eyes", self.plugin.client.generate.await_args.args[0].prompt)

    async def test_cross_model_reference_rejected_before_charging(self):
        document = self.plugin.repo.presets()
        self.plugin.repo.save_presets(
            document["revision"], {**document, "fragments": [fragment(model="nai5")]}
        )
        result = await self.generate(model="nai4", fragments=["character_one"])
        self.assertIn("其他模型", result)
        self.assertFalse(self.plugin.repo.jobs())
        self.plugin.client.generate.assert_not_awaited()
        self.assertEqual(
            json.loads(await self.plugin.nai_fragments(event(), model="nai4"))["items"],
            [],
        )
        self.assertIn(
            "character_one", await self.plugin.nai_fragments(event(), model="nai5")
        )

    async def test_shared_preset_and_fragment_are_usable_in_both_models(self):
        self.plugin.plugin_cfg["access"]["mode"] = "public"
        document = self.plugin.repo.presets()
        style = {
            **preset("通用画风", "shared_style"),
            "shared": True,
            "artist_prompt": "ink wash",
        }
        character = {
            **fragment(name="通用角色", identity="shared_char"),
            "shared": True,
            "prompt": "red eyes",
        }
        self.plugin.repo.save_presets(
            document["revision"],
            {
                **document,
                "presets": [*document["presets"], style],
                "fragments": [character],
            },
        )
        for model in ("nai4", "nai5"):
            with self.subTest(model=model):
                self.assertEqual(
                    self.plugin.selected_preset(event(), model, "通用画风").id, "shared_style"
                )
                result = await self.generate(
                    model=model, preset="通用画风", fragments=["通用角色"]
                )
                self.assertIn('"状态": "已提交"', result)
                await self.finish()
                self.assertEqual(
                    self.plugin.client.generate.await_args.args[0].prompt,
                    "red eyes, a tree, ink wash",
                )
                self.assertEqual(
                    json.loads(await self.plugin.nai_fragments(event(), model=model))[
                        "items"
                    ][0]["name"],
                    "通用角色",
                )

    async def test_parallel_generate_and_edit_are_deduplicated(self):
        batch = event(images=True)
        tool = StudioTool(self.plugin, "nai_generate", "", {})
        edit = StudioTool(self.plugin, "nai_edit", "", {})
        await asyncio.gather(
            tool.execute(batch, prompt="a tree"), edit.execute(batch, prompt="a tree")
        )
        await self.finish()
        self.plugin.client.generate.assert_awaited_once()
        self.assertTrue(self.plugin.client.generate.await_args.args[0].reference)
        self.assertTrue(self.plugin.client.generate.await_args.args[1])

    async def test_edit_without_reference_does_not_charge(self):
        text = await StudioTool(self.plugin, "nai_edit", "", {}).execute(
            event(), prompt="a tree"
        )
        self.assertIn("附图", text)
        self.plugin.client.generate.assert_not_awaited()
        self.assertFalse(self.plugin.repo.jobs())

    async def test_other_users_attachment_and_task_are_isolated(self):
        batch = event()
        batch.messages.insert(0, event("other", images=True).messages[0])
        await self.generate(batch)
        await self.finish()
        self.assertFalse(self.plugin.client.generate.await_args.args[0].reference)
        job = self.plugin.repo.jobs()[0]
        with self.assertRaises(ValueError):
            await self.plugin.nai_retrieve(event("other"), job["id"])

    async def test_invalid_count_steps_size_never_charge(self):
        for kwargs in ({"count": True}, {"steps": 29}, {"size": "513x513"}):
            result = await self.generate(**kwargs)
            self.assertTrue(result and "已提交" not in result, result)
        self.assertFalse(self.plugin.repo.jobs())

    async def test_reroll_uses_snapshot_after_configuration_changes(self):
        with patch("kira_plugin_nai_studio.main.secrets.randbits", side_effect=[123, 456]):
            await self.generate(event(images=True))
            await self.finish()
            original = self.plugin.client.generate.await_args.args[0]
            self.plugin.plugin_cfg["nai4"]["model"] = "nai-diffusion-4-5-curated"
            await self.plugin.nai_reroll(event())
            await self.finish()
        rerolled = self.plugin.client.generate.await_args.args[0]
        self.assertEqual(original.seed, 123)
        self.assertEqual(rerolled.seed, 456)
        self.assertEqual(replace(rerolled, seed=original.seed), original)

    async def test_reroll_rechecks_model_permission_after_allowlist_revocation(self):
        self.plugin.plugin_cfg["access"]["allowlist"] = ["tester"]
        await self.generate(model="nai5")
        await self.finish()
        self.plugin.plugin_cfg["access"]["allowlist"] = []
        batch = event()
        tool = self.plugin.tools(batch)[0]
        self.assertIn("reroll", tool.parts)
        prepared = await tool.execute(batch, action="prepare", operation="reroll")
        self.assertIn("已准备", prepared)
        result = await tool.execute(batch, action="reroll")
        self.assertIn('"状态": "参数不对"', result)
        self.assertIn("模型不在可选范围", result)
        self.assertEqual(len(self.plugin.repo.jobs()), 1)
        self.assertEqual(self.plugin.client.generate.await_count, 1)
        self.plugin.plugin_cfg["access"]["allowlist"] = ["tester"]
        await self.plugin.nai_reroll(event())
        await self.finish()
        self.assertEqual(self.plugin.client.generate.await_count, 2)

    async def test_retention_limit_applies_after_each_completed_generation(self):
        self.plugin.plugin_cfg["queue"]["max_images"] = 1
        for _ in range(3):
            await self.generate()
            await self.finish()
            self.assertEqual(self.plugin.repo.gallery()["total"], 1)
        self.assertEqual(self.ctx.send_message_chain.await_count, 3)
        self.assertTrue(all(job["state"] == "done" for job in self.plugin.repo.jobs()))

    async def test_retention_preserves_active_images_until_batch_is_sent(self):
        self.plugin.plugin_cfg["queue"]["max_images"] = 1
        await self.generate(count=4)
        await self.finish()
        self.assertEqual(self.plugin.repo.gallery()["total"], 1)
        self.assertEqual(self.ctx.send_message_chain.await_count, 4)
        self.assertTrue(all(job["state"] == "done" for job in self.plugin.repo.jobs()))

    async def test_retention_also_applies_after_image_send_failure(self):
        self.plugin.plugin_cfg["queue"]["max_images"] = 1
        self.ctx.send_message_chain.return_value = KiraIMSentResult(ok=False)
        for _ in range(2):
            await self.generate()
            await self.finish()
        self.assertEqual(self.plugin.repo.gallery()["total"], 1)
        self.assertTrue(
            all(job["state"] == "send_uncertain" for job in self.plugin.repo.jobs())
        )

    async def test_current_tool_preserves_numeric_generation_parameters(self):
        batch = event()
        await self.plugin.tools(batch)[0].execute(
            batch, action="prepare", operation="generate", features=["sampling"]
        )
        result = await self.plugin.tools(batch)[0].execute(
            batch, action="generate", prompt="a tree", count=2, steps=20, scale=4.5
        )
        self.assertIn("已提交", result)
        await self.finish()
        self.assertEqual(self.plugin.client.generate.await_count, 2)
        request = self.plugin.client.generate.await_args.args[0]
        self.assertEqual(request.steps, 20)
        self.assertEqual(request.scale, 4.5)

    async def test_current_tool_rejects_invalid_numeric_inputs_without_submission(self):
        for parameters in ({"count": "abc"}, {"steps": "abc"}, {"scale": "NaN"}, {"count": 0}):
            with self.subTest(parameters=parameters):
                batch = event()
                await self.plugin.tools(batch)[0].execute(
                    batch, action="prepare", operation="generate", features=["sampling"]
                )
                result = await self.plugin.tools(batch)[0].execute(
                    batch, action="generate", prompt="a tree", **parameters
                )
                self.assertNotIn("已提交", result)
                self.assertFalse(self.plugin.repo.jobs())
        self.plugin.client.generate.assert_not_awaited()

    async def test_completion_and_shutdown_are_owned(self):
        await self.generate(count=2)
        await self.finish()
        self.ctx.event_bus.publish.assert_awaited_once()
        notice = self.ctx.event_bus.publish.await_args.args[0]
        self.assertEqual(notice.session.sid, event().sid)
        self.assertEqual(notice.process_strategy, "trigger")
        self.assertTrue(notice.message.extra["nai_studio_completion"])
        await self.plugin.terminate()
        await self.plugin.terminate()
        await self.plugin.initialize()

    async def test_completion_waits_for_every_item_and_uses_result_prompt(self):
        self.plugin.plugin_cfg["access"]["result_prompt"] = "用一句轻松的话报喜"
        broken = RemoteError("图片接口 HTTP 500，没有成功")
        self.plugin.client.generate = AsyncMock(side_effect=[(PNG, "primary", None, 7), broken])
        await self.generate(count=2)
        await self.finish()
        self.ctx.event_bus.publish.assert_awaited_once()
        notice = self.ctx.event_bus.publish.await_args.args[0]
        self.assertEqual(notice.message.extra["nai_studio_prompt_key"], "result_prompt")
        facts = notice.message.extra["nai_studio_facts"]
        self.assertEqual(facts[0], "第 1 张画好了")
        self.assertEqual(facts[1], "第 2 张出图结果未确认（接口出错，可能已经扣费）")
        self.assertEqual(facts[2], "共 2 张，已确认发送 1 张")
        batch = KiraMessageBatchEvent(
            supported_elements=notice.supported_elements,
            timestamp=notice.timestamp,
            adapter=notice.adapter,
            session=notice.session,
            messages=[notice.message],
        )
        request = LLMRequest(tool_set=ToolSet())
        await self.plugin.inject(batch, request, TagSet())
        completion = [
            prompt.to_string()
            for prompt in request.user_prompt
            if prompt.name == "nai_studio_completion"
        ]
        self.assertEqual(len(completion), 1)
        self.assertIn("用一句轻松的话报喜", completion[0])
        self.assertIn("接口出错", completion[0])
        self.assertNotIn("HTTP", completion[0])
        self.assertNotIn("任务状态", completion[0])

    async def test_completion_with_blank_prompt_carries_facts_only(self):
        await self.generate(count=1)
        await self.finish()
        self.ctx.event_bus.publish.assert_awaited_once()
        notice = self.ctx.event_bus.publish.await_args.args[0]
        batch = KiraMessageBatchEvent(
            supported_elements=notice.supported_elements,
            timestamp=notice.timestamp,
            adapter=notice.adapter,
            session=notice.session,
            messages=[notice.message],
        )
        request = LLMRequest(tool_set=ToolSet())
        await self.plugin.inject(batch, request, TagSet())
        completion = [
            prompt.to_string()
            for prompt in request.user_prompt
            if prompt.name == "nai_studio_completion"
        ]
        self.assertEqual(len(completion), 1)
        # No instruction, no label: the facts lead, then the one line that keeps
        # this report-only turn from calling a tool that would only be refused.
        facts = "\n".join(notice.message.extra["nai_studio_facts"])
        self.assertTrue(completion[0].startswith(facts))
        self.assertIn("这一轮只说明结果，不要再调用工具。", completion[0])
        self.assertNotIn("任务状态", completion[0])
        self.assertTrue(
            all(
                prompt.persist is False
                for prompt in request.user_prompt
                if prompt.name == "nai_studio_completion"
            )
        )

    async def test_prompt_placeholder_keeps_facts_inside_written_instruction(self):
        from kira_plugin_nai_studio.core.instructions import notification_prompt, render_prompt

        facts = '{"状态": "已提交", "张数": 1}'
        self.assertEqual(render_prompt("", facts, "fallback"), "")
        self.assertEqual(render_prompt(None, facts, "fallback"), "fallback")
        self.assertEqual(notification_prompt("", facts, "fallback"), facts)
        self.assertEqual(notification_prompt("先说话", facts, "fallback"), f"先说话\n{facts}")
        self.assertEqual(
            render_prompt("状态是 {{facts}}，只回一句", facts, "fallback"),
            '状态是 {"状态": "已提交", "张数": 1}，只回一句',
        )
        self.assertEqual(
            notification_prompt("状态是 {{facts}}，只回一句", facts, "fallback"),
            '状态是 {"状态": "已提交", "张数": 1}，只回一句',
        )
        self.assertNotIn("deliver_prompt", self.plugin.plugin_cfg["access"])

    async def test_current_tool_keeps_same_turn_submission_idempotent(self):
        batch = event(text="用nai4画一张猫")
        tool = self.plugin.tools(batch)[0]
        result = await tool.execute(batch, action="generate", prompt="a cat")
        repeated = await tool.execute(batch, action="generate", prompt="a cat")
        self.assertIn("已提交", result)
        self.assertIn("本轮", repeated)
        self.assertEqual(len(self.plugin.repo.jobs()), 1)
        await self.finish()
        self.plugin.client.generate.assert_awaited_once()

    async def test_ack_actions_drop_when_image_arrives_first(self):
        batch = event(text="用nai4画一张猫")
        tags = TagSet()
        await self.plugin.inject(batch, LLMRequest(tool_set=ToolSet()), tags)
        await self.plugin.tools(batch)[0].execute(batch, action="generate", prompt="a cat")
        pending = [Text("好的，马上画。")]
        await self.plugin.skip_ack_after_delivery(batch, pending)
        self.assertEqual(len(pending), 1)

        batch = event(text="用nai4再画一张猫")
        tags = TagSet()
        await self.plugin.inject(batch, LLMRequest(tool_set=ToolSet()), tags)
        await self.plugin.tools(batch)[0].execute(batch, action="generate", prompt="a cat")
        for entry in self.plugin._ack_watch.values():
            for value in entry["batches"]:
                self.plugin.mark_ack_delivered(value)
        actions = [Text("好的，马上画。")]
        await self.plugin.skip_ack_after_delivery(batch, actions)
        self.assertEqual(actions, [])
        await self.finish()

    async def test_ack_actions_drop_when_the_picture_is_written_but_not_sent_yet(self):
        """A fast generation beats the send confirmation; the file decides."""
        batch = event(text="用nai4画一张猫")
        tags = TagSet()
        await self.plugin.inject(batch, LLMRequest(tool_set=ToolSet()), tags)
        await self.plugin.tools(batch)[0].execute(batch, action="generate", prompt="a cat")
        job = self.plugin.repo.jobs()[0]
        self.assertIn(job["state"], {"queued", "preparing", "requesting"})
        # The image is on disk, the upload has not returned: the flag is still
        # unset, so only the stored state can tell the line is stale.
        self.plugin.repo.transition(job, "ready")
        actions = [Text("好的，马上画。")]
        await self.plugin.skip_ack_after_delivery(batch, actions)
        self.assertEqual(actions, [])
        await self.finish()

    async def test_ack_actions_stay_when_the_picture_has_not_arrived(self):
        batch = event(text="用nai4画一张猫")
        tags = TagSet()
        await self.plugin.inject(batch, LLMRequest(tool_set=ToolSet()), tags)
        await self.plugin.tools(batch)[0].execute(batch, action="generate", prompt="a cat")
        actions = [Text("好的，马上画。")]
        await self.plugin.skip_ack_after_delivery(batch, actions)
        self.assertEqual(len(actions), 1)
        await self.finish()

    async def test_current_tool_rejects_prefixed_legacy_action_without_submission(self):
        batch = event(text="用nai4画一张猫")
        result = await self.plugin.tools(batch)[0].execute(
            batch, action="nai_generate", prompt="a cat"
        )
        failure = json.dumps(result, ensure_ascii=False)
        self.assertIn("unknown_action", failure)
        self.assertIn("nai_generate", failure)
        self.assertIn("可用替代", result)
        self.assertIn("generate", result["可用替代"])
        self.assertFalse(self.plugin.repo.jobs())
        self.plugin.client.generate.assert_not_awaited()

    async def test_send_failure_does_not_mark_success_or_regenerate(self):
        self.ctx.send_message_chain.return_value = KiraIMSentResult(ok=False)
        await self.generate()
        await self.finish()
        self.assertEqual(self.plugin.repo.jobs()[0]["state"], "send_uncertain")
        self.plugin.client.generate.assert_awaited_once()

    async def test_a_turn_without_nai_gets_fixed_tools_without_a_hint(self):
        """没点名也挂同一份小定义；意图只写用户消息末尾，不进系统提示。"""
        tags = TagSet()
        request = LLMRequest(tool_set=ToolSet(self.plugin.tools(event())))
        await self.plugin.inject(event(text="正常说一句"), request, tags)
        self.assertIsNone(tags.get("img"))
        self.assertEqual({tool.name for tool in request.tool_set.tools}, {"nai"})
        names = {prompt.name for prompt in request.system_prompt}
        self.assertNotIn("nai_studio_tools", names, "generic turns get no drawing nudge")
        self.assertNotIn("nai_studio", names)
        hints = [prompt for prompt in request.user_prompt if prompt.name == "nai_studio_turn"]
        self.assertEqual(hints, [])

        request = LLMRequest(tool_set=ToolSet(self.plugin.tools(event())))
        await self.plugin.ensure_tools(event(text="正常说一句"), request, TagSet())
        self.assertEqual({tool.name for tool in request.tool_set.tools}, {"nai"})

        request = LLMRequest(tool_set=ToolSet())
        await self.plugin.inject(event(text="用nai画一只猫"), request, TagSet())
        self.assertEqual({tool.name for tool in request.tool_set.tools}, {"nai"})
        self.assertFalse(
            [
                prompt
                for prompt in request.system_prompt
                if prompt.name.startswith("nai_studio")
            ],
            "an explicit nai turn gets no hidden prompt either",
        )
        hints = [prompt for prompt in request.user_prompt if prompt.name == "nai_studio_turn"]
        self.assertEqual(len(hints), 1)
        self.assertIn("点名了 NAI", hints[0].content)

    async def test_named_preset_never_becomes_a_prompt(self):
        document = self.plugin.repo.presets()
        self.plugin.repo.save_presets(
            document["revision"],
            {**document, "fragments": [{**fragment(name="服装022", identity="outfit022")}]},
        )
        silent = LLMRequest(tool_set=ToolSet())
        await self.plugin.inject(event(text="改成服装022预设"), silent, TagSet())
        self.assertFalse(
            [
                prompt
                for prompt in silent.system_prompt
                if prompt.name.startswith("nai_studio")
            ],
            "a generic turn must not be steered to nai by a preset name",
        )
        explicit = LLMRequest(tool_set=ToolSet())
        await self.plugin.inject(event(text="用nai改成服装022预设"), explicit, TagSet())
        self.assertFalse(
            [
                prompt
                for prompt in explicit.system_prompt
                if prompt.name.startswith("nai_studio")
            ],
            "a named preset reaches the model through the tool, not a prompt",
        )

    async def test_route_prefers_opt_out_and_reply_over_silence(self):
        self.assertEqual(self.plugin.route(event(text="别用 nai 画"))[0], "optout")
        self.assertEqual(self.plugin.route(event(text="别用这个 nai"))[0], "optout")
        self.assertEqual(self.plugin.route(event(text="nai 先不用了"))[0], "optout")
        # 「不要生成」是别真出图，不是别用 nai；这种还要留工具做预览。
        self.assertEqual(
            self.plugin.route(event(text="只预览，不要生成：用 nai5 画一张 832x1216 的图"))[0],
            "explicit",
        )
        self.assertEqual(self.plugin.route(event(text="先别画，用 nai 预览一下"))[0], "explicit")
        self.assertEqual(self.plugin.route(event(text="用nai画只猫"))[0], "explicit")
        self.assertEqual(self.plugin.route(event(text="再来一张"))[0], "silent")
        self.plugin.repo.remember_sent(event().sid, "qqo-sent-1")
        reply = event(text="改成这个姿势")
        reply.messages[-1].chain = [Reply(message_id="qqo-sent-1"), Text("改成这个姿势")]
        self.assertEqual(self.plugin.route(reply)[0], "reply")
        other = event(text="改成这个姿势")
        other.messages[-1].chain = [Reply(message_id="qqo-unknown"), Text("改成这个姿势")]
        self.assertEqual(self.plugin.route(other)[0], "silent")

    async def test_merged_tool_dispatches_actions(self):
        batch = event()
        tool = self.plugin.tools(batch)[0]
        self.assertEqual(tool.name, "nai")
        self.assertEqual(set(tool.parts), {"presets", "fragments", "select", "find", "tasks", "cancel",
                                           "retrieve", "resend", "inspect", "assets", "recipes", "status", "tags",
                                           "generate", "edit", "inpaint", "outpaint", "reroll", "upscale", "augment"})
        await tool.execute(batch, action="prepare", operation="status")
        result = await tool.execute(batch, action="status")
        self.assertIn("models", json.loads(result))
        self.assertIn(
            "unknown_action",
            json.dumps(await tool.execute(batch, action="nope"), ensure_ascii=False),
        )

    async def test_tools_tolerate_extra_arguments(self):
        result = await self.plugin.nai_status(event(), reason="检查")
        self.assertIn("models", json.loads(result))

    async def test_custom_result_prompt_wraps_facts_without_status_label(self):
        self.plugin.plugin_cfg["access"]["result_prompt"] = "用一句轻松的话说结果"
        text = self.plugin.with_prompt(
            '{"状态": "没画成", "原因": "接口出错"}', "result_prompt"
        )
        data = json.loads(text)
        self.assertEqual(data["facts"], {"状态": "没画成", "原因": "接口出错"})
        self.assertEqual(data["instruction"], "用一句轻松的话说结果")
        self.assertNotIn("任务状态", text)

    async def test_failure_fact_maps_kind_and_accepts_prompt(self):
        self.assertEqual(
            self.plugin.error_kind("图片接口 HTTP 503，2 个接口都没有成功"), "provider_error"
        )
        self.assertEqual(self.plugin.error_kind("图片网络请求失败或超时"), "timeout")
        self.assertEqual(
            self.plugin.error_kind(
                "3 个接口都没有成功：relay-b 图片网络请求失败或超时，已尝试其他接口"
            ),
            "timeout",
        )
        self.assertEqual(
            self.plugin.error_kind(
                "还没有可用的图片接口，请到插件设置里添加一条连接并填上地址和密钥"
            ),
            "no_connection",
        )
        self.assertEqual(
            NaiStudio.failure_word(
                {
                    "state": "failed",
                    "error": "还没有可用的图片接口，请到插件设置里添加一条连接",
                }
            ),
            "还没有可用的图片接口，没有扣费",
        )
        self.plugin.plugin_cfg["access"]["result_prompt"] = "别贴报错，用自己的人设说"
        text = self.plugin.with_prompt(
            '{"状态": "没画成", "原因": "接口出错"}', "result_prompt"
        )
        self.assertIn("接口出错", text)
        self.assertIn("别贴报错", text)

    async def test_nai5_call_without_permission_is_a_parameter_error(self):
        with self.assertRaises(ValueError) as caught:
            await self.plugin.nai_generate(event(), "a tree", model="nai5")
        self.assertEqual(str(caught.exception), "模型不在可选范围")
        self.assertFalse(self.plugin.repo.jobs())

    async def test_inject_registers_current_tool_without_replacing_host_tags(self):
        tags = TagSet()
        host_image = SimpleNamespace(name="img", parent="msg", description="宿主图片")
        host_selfie = SimpleNamespace(name="selfie", parent="msg", description="其它插件图片")
        tags.register(host_image, host_selfie)
        request = LLMRequest(tool_set=ToolSet())
        await self.plugin.inject(event(text="用nai画一只猫"), request, tags)
        self.assertIs(tags.get("img"), host_image)
        self.assertIs(tags.get("selfie"), host_selfie)
        self.assertEqual({tool.name for tool in request.tool_set.tools}, {"nai"})

    async def test_tools_survive_blank_or_string_batch_setting(self):
        for value in ("", "6", None):
            self.plugin.plugin_cfg["queue"]["batch"] = value
            request = LLMRequest(tool_set=ToolSet())
            await self.plugin.inject(event(text="用nai画一只猫"), request, TagSet())
            names = {tool.name for tool in request.tool_set.tools}
            self.assertEqual(names, {"nai"})
        self.plugin.plugin_cfg["queue"]["batch"] = "6"
        self.assertEqual(self.plugin.number("queue", "batch", 4, 1, 8), 6)

    async def test_no_preset_leaves_prompt_untouched(self):
        await self.plugin.nai_generate(event(), "a tree", preset="none")
        job = self.plugin.repo.jobs()[0]
        self.assertEqual(job["request"]["prompt"], "a tree")

    async def test_preset_prompt_and_negative_are_passed_through(self):
        await self.generate()
        job = self.plugin.repo.jobs()[0]
        self.assertEqual(
            job["request"]["prompt"],
            "a tree, 1.4::artist:yun cao bing::, 1::artist:hanozuku::",
        )
        self.assertEqual(
            job["artist"], "1.4::artist:yun cao bing::, 1::artist:hanozuku::,"
        )
        self.assertEqual(job["request"]["negative_prompt"], "lowres, bad hands")
        self.assertEqual(job["request"]["uc_preset"], "none")

    async def test_uc_preset_setting_reaches_the_request(self):
        self.plugin.plugin_cfg["nai4"]["uc_preset"] = "light"
        await self.generate()
        self.assertEqual(self.plugin.repo.jobs()[0]["request"]["uc_preset"], "light")
        self.plugin.plugin_cfg["nai4"]["uc_preset"] = "none"
        await self.plugin.nai_generate(event(), "a cat")
        self.assertEqual(self.plugin.repo.jobs()[0]["request"]["uc_preset"], "none")
        with self.assertRaises(ValueError):
            ImageRequest("nai-diffusion-4-5-full", "a tree", uc_preset="heavy-v5")

    async def test_builtin_default_preset_is_available_per_model(self):
        tags = {
            "nai4": "location, very aesthetic, masterpiece, no text",
            "nai5": "very aesthetic, masterpiece, no text",
        }
        for model in ("nai4", "nai5"):
            preset_entry = self.plugin.selected_preset(event(), model, f"builtin-quality-{model}")
            self.assertEqual(preset_entry.name, "默认画质")
            self.assertTrue(preset_entry.default_only)
            self.assertTrue(preset_entry.append_quality)
            self.assertEqual(preset_entry.artist_prompt, tags[model])

    async def test_default_preset_only_contributes_when_append_is_checked(self):
        document = self.plugin.repo.presets()
        self.plugin.repo.save_presets(
            document["revision"],
            {
                "presets": [
                    {
                        **preset(identity="quality-nai4"),
                        "name": "画质",
                        "default_only": True,
                        "append_quality": True,
                    }
                ],
                "defaults": {"nai4": "quality-nai4"},
            },
        )
        with self.assertLogs("plugin", level="INFO") as logs:
            await self.generate()
        prompt = self.plugin.repo.jobs()[0]["request"]["prompt"]
        self.assertEqual(prompt, "a tree, 1.4::artist:yun cao bing::, 1::artist:hanozuku::")
        self.assertTrue(any("model=nai4" in line and "预设 quality-nai4" in line for line in logs.output))
        document = self.plugin.repo.presets()
        entry = next(item for item in document["presets"] if item["id"] == "quality-nai4")
        entry["append_quality"] = False
        self.plugin.repo.save_presets(document["revision"], document)
        with self.assertLogs("plugin", level="INFO") as logs:
            await self.plugin.nai_generate(event(), "a cat")
        self.assertEqual(self.plugin.repo.jobs()[0]["request"]["prompt"], "a cat")
        self.assertTrue(any("追加画风=否" in line for line in logs.output))

    async def test_default_preset_appends_after_fragments_and_subject(self):
        document = self.plugin.repo.presets()
        self.plugin.repo.save_presets(
            document["revision"],
            {
                "presets": [
                    {
                        **preset(identity="quality-nai4", name="123"),
                        "artist_prompt": "123",
                        "default_only": True,
                        "append_quality": True,
                    }
                ],
                "fragments": [fragment()],
                "defaults": {"nai4": "quality-nai4"},
            },
        )
        await self.plugin.nai_generate(event(), "1girl, solo", fragments=["character_one"])
        job = self.plugin.repo.jobs()[0]
        self.assertEqual(
            job["request"]["prompt"],
            "1.2::blue eyes::, adult, short hair, 1girl, solo, 123",
        )
        self.assertEqual(job["artist"], "123")

    async def test_access_mode_controls_tools_without_global_enable_switch(self):
        self.plugin.plugin_cfg["access"]["mode"] = "allowlist"
        tool = self.plugin.tools(event())[0]
        self.assertNotIn("generate", tool.parts)
        self.assertIn('"状态": "参数不对"', await self.generate())
        self.assertFalse(self.plugin.repo.jobs())
        self.plugin.plugin_cfg["access"]["allowlist"] = ["qq:tester"]
        self.assertIn("generate", self.plugin.tools(event())[0].parts)
        self.assertIn('"状态": "已提交"', await self.generate())
        await self.finish()

    async def test_nai5_without_allowlist_is_not_downgraded(self):
        tool = self.plugin.tools(event())[0]
        self.assertEqual(
            tool.parts["generate"].properties["model"]["enum"], ["nai4", "nai4c"]
        )
        with self.assertRaises(ValueError) as caught:
            await self.plugin.nai_generate(event(), "a tree", model="nai5")
        self.assertEqual(str(caught.exception), "模型不在可选范围")
        self.assertNotIn("不要", str(caught.exception))
        refused = await self.generate(model="nai5")
        self.assertIn('"状态": "参数不对"', refused)
        self.assertIn("模型不在可选范围", refused)
        self.assertFalse(self.plugin.repo.jobs())
        self.plugin.client.generate.assert_not_awaited()

        self.plugin.plugin_cfg["access"]["allowlist"] = ["qq:tester"]
        result = await self.generate(model="nai5")
        self.assertIn('"状态": "已提交"', result)
        await self.finish()
        self.assertEqual(self.plugin.client.generate.await_args.args[0].model, "nai-diffusion-5-full")

    async def test_chinese_prompt_is_refused_before_a_paid_request(self):
        with self.assertRaises(ValueError) as caught:
            await self.plugin.nai_generate(event(), "一只白猫")
        self.assertIn("只收英文 tags", str(caught.exception))
        self.assertFalse(self.plugin.repo.jobs())
        self.plugin.client.generate.assert_not_awaited()

    async def test_a_nai5_prompt_may_stay_in_chinese(self):
        self.plugin.plugin_cfg["access"]["allowlist"] = ["qq:tester"]
        await self.plugin.nai_generate(event(), "一只白猫", model="nai5")
        await self.finish()
        self.assertIn("一只白猫", self.plugin.client.generate.await_args.args[0].prompt)

    async def test_adopting_a_saved_config_updates_the_running_client(self):
        self.plugin.adopt_config(
            {
                **self.plugin.plugin_cfg,
                "connection": connection_config(
                    connection(
                        "fresh",
                        "https://fresh.example/v1",
                        "fresh-key",
                        protocol="openai",
                        name="新连接",
                    )
                ),
                "nai4": {**self.plugin.plugin_cfg["nai4"], "steps": 19},
                "queue": {**self.plugin.plugin_cfg["queue"], "capacity": 3},
            }
        )
        self.assertEqual([item[0] for item in self.plugin.client.connections()], ["fresh"])
        self.assertEqual(self.plugin.plugin_cfg["nai4"]["steps"], 19)
        # The worker keeps its own reference to the queue section; a saved
        # capacity has to reach it without waiting for a plugin reload.
        self.assertEqual(self.plugin.worker.config["capacity"], 3)

    async def test_adopting_a_saved_config_updates_worker_concurrency(self):
        before = self.plugin.worker.workers
        target = 1 if before != 1 else 2
        self.plugin.adopt_config(
            {
                **self.plugin.plugin_cfg,
                "queue": {**self.plugin.plugin_cfg["queue"], "workers": target},
            }
        )
        self.assertEqual(self.plugin.worker.workers, target)
        self.assertEqual(self.plugin.worker.semaphore._value, target)

    async def test_preview_sample_is_saved(self):
        self.plugin.plugin_cfg["access"]["allowlist"] = ["qq:tester"]
        await self.plugin.nai_sample(event(), "nai4", "guaji_nai4")
        await self.finish()
        self.assertTrue(self.plugin.repo.preview_path("guaji_nai4").is_file())


class QueueTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Repository(Path(self.tmp.name))
        self.gate = asyncio.Event()
        self.started = []

        async def execute(job):
            self.started.append(job["id"])
            self.repo.transition(job, "requesting")
            await self.gate.wait()
            self.repo.transition(job, "done")

        self.worker = Worker(
            self.repo, {"workers": 1, "per_user": 2, "capacity": 2}, execute, AsyncMock()
        )

    async def asyncTearDown(self):
        await self.worker.close()
        self.tmp.cleanup()

    def submit(self, owner="one"):
        return self.worker.submit([{"owner": owner, "request": {}, "batch": "batch"}])[0]

    async def test_capacity_fifo_and_cancel_before_start(self):
        first, second = self.submit(), self.submit()
        await asyncio.sleep(0)
        self.assertEqual(self.started, [first])
        with self.assertRaises(ValueError):
            self.submit("other")
        self.assertEqual(await self.worker.cancel("one", second), 1)
        self.assertEqual(self.repo.job(second, "one")["state"], "cancelled")
        self.gate.set()
        await asyncio.gather(*list(self.worker.tasks.values()))
        self.assertEqual(self.started, [first])

    async def test_restart_never_replays_uncertain_requests(self):
        for state in ("queued", "preparing", "ready", "requesting", "sending"):
            job = self.repo.enqueue([{"owner": "one", "request": {}, "batch": state}])[0]
            self.repo.transition(job, state)
        self.worker.execute = AsyncMock()
        self.worker.start()
        await asyncio.gather(*list(self.worker.tasks.values()))
        self.assertEqual(self.worker.execute.await_count, 3)
        states = {j["state"] for j in self.repo.jobs()}
        self.assertIn("uncertain", states)
        self.assertIn("send_uncertain", states)

    async def test_cancelling_running_request_keeps_uncertain_state(self):
        identity = self.submit()
        await asyncio.sleep(0)
        self.assertEqual(self.repo.job(identity, "one")["state"], "requesting")
        await self.worker.cancel("one", identity)
        self.assertEqual(self.repo.job(identity, "one")["state"], "uncertain")

    async def test_failure_records_provider_and_fallback_source(self):
        self.worker.execute = AsyncMock(
            side_effect=RemoteError(
                "图片接口 HTTP 500，2 个接口都没有成功",
                500,
                provider="secondary",
                fallback_from="primary",
            )
        )
        identity = self.submit()
        await asyncio.gather(*list(self.worker.tasks.values()))
        job = self.repo.job(identity, "one")
        self.assertEqual(job["state"], "failed")
        self.assertEqual(job["provider"], "secondary")
        self.assertEqual(job["fallback_from"], "primary")
        self.assertIn("500", job["error"])

    async def test_gallery_limit_keeps_favorite_images(self):
        identities = []
        for index in range(3):
            job = self.repo.enqueue([
                {"owner": "one", "request": {"prompt": f"image {index}"}, "batch": f"batch-{index}"}
            ])[0]
            self.repo.transition(job, "done")
            self.repo.write(self.repo.image_path(job["id"]), PNG)
            identities.append(job["id"])
        self.repo.favorite_gallery_image(identities[0], True)
        self.assertEqual(self.repo.enforce_image_limit(2), 1)
        self.assertTrue(self.repo.image_path(identities[0]).is_file())
        self.assertFalse(self.repo.image_path(identities[1]).is_file())
        self.assertTrue(self.repo.image_path(identities[2]).is_file())

    async def test_gallery_limit_counts_each_model_separately(self):
        identities = []
        for index, model in enumerate(("nai4", "nai4", "nai5")):
            job = self.repo.enqueue([
                {"owner": "one", "request": {"prompt": f"image {index}", "model": model}, "batch": f"batch-{index}"}
            ])[0]
            self.repo.transition(job, "done")
            self.repo.write(self.repo.image_path(job["id"]), PNG)
            identities.append(job["id"])
        self.assertEqual(self.repo.enforce_image_limit(1), 1)
        self.assertFalse(self.repo.image_path(identities[0]).is_file())
        self.assertTrue(self.repo.image_path(identities[1]).is_file())
        self.assertTrue(self.repo.image_path(identities[2]).is_file())

    async def test_retention_zero_keeps_expired_images(self):
        identities = []
        for index in range(2):
            job = self.repo.enqueue([
                {"owner": "one", "request": {"prompt": f"image {index}"}, "batch": f"batch-{index}"}
            ])[0]
            self.repo.transition(job, "done", created=time.time() - 10 * 86400)
            self.repo.write(self.repo.image_path(job["id"]), PNG)
            identities.append(job["id"])
        self.assertEqual(self.repo.enforce_image_limit(0, retention_days=0), 0)
        self.assertTrue(self.repo.image_path(identities[0]).is_file())
        self.assertTrue(self.repo.image_path(identities[1]).is_file())

    async def test_retention_removes_only_expired_images(self):
        old = self.repo.enqueue([
            {"owner": "one", "request": {"prompt": "old"}, "batch": "old"}
        ])[0]
        self.repo.transition(old, "done", created=time.time() - 10 * 86400)
        self.repo.write(self.repo.image_path(old["id"]), PNG)
        fresh = self.repo.enqueue([
            {"owner": "one", "request": {"prompt": "fresh"}, "batch": "fresh"}
        ])[0]
        self.repo.transition(fresh, "done", created=time.time())
        self.repo.write(self.repo.image_path(fresh["id"]), PNG)
        self.assertEqual(self.repo.enforce_image_limit(0, retention_days=7), 1)
        self.assertFalse(self.repo.image_path(old["id"]).is_file())
        self.assertTrue(self.repo.image_path(fresh["id"]).is_file())

    async def test_retention_keeps_favorite_expired_images(self):
        job = self.repo.enqueue([
            {"owner": "one", "request": {"prompt": "kept"}, "batch": "kept"}
        ])[0]
        self.repo.transition(job, "done", created=time.time() - 10 * 86400)
        self.repo.write(self.repo.image_path(job["id"]), PNG)
        self.repo.favorite_gallery_image(job["id"], True)
        self.assertEqual(self.repo.enforce_image_limit(0, retention_days=7), 0)
        self.assertTrue(self.repo.image_path(job["id"]).is_file())

    async def test_retention_runs_before_count_limit(self):
        identities = []
        for index in range(3):
            job = self.repo.enqueue([
                {"owner": "one", "request": {"prompt": f"image {index}"}, "batch": f"batch-{index}"}
            ])[0]
            created = time.time() - (10 if index == 0 else 0) * 86400
            self.repo.transition(job, "done", created=created)
            self.repo.write(self.repo.image_path(job["id"]), PNG)
            identities.append(job["id"])
        # One expired image is deleted by retention, then the count cap removes
        # the oldest remaining non-favorite, so two files are gone in total.
        self.assertEqual(self.repo.enforce_image_limit(1, retention_days=7), 2)
        self.assertFalse(self.repo.image_path(identities[0]).is_file())
        self.assertFalse(self.repo.image_path(identities[1]).is_file())
        self.assertTrue(self.repo.image_path(identities[2]).is_file())


class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.body = json.dumps({"data": [{"b64_json": base64.b64encode(PNG).decode()}]}).encode()
        self.status = 200
        self.calls = []

        async def handler(request):
            self.calls.append(await request.json())
            return web.Response(body=self.body, status=self.status)

        app = web.Application()
        app.router.add_post("/v1/images/generations", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.client = ImageClient(
            connection_config(
                connection(
                    "primary", f"http://127.0.0.1:{port}", "fake-test-key", name="主用接口"
                )
            )
        )
        self.runner = runner

    async def asyncTearDown(self):
        await self.runner.cleanup()

    async def test_json_sse_and_img2img_contract(self):
        request = ImageRequest("nai-diffusion-4-5-full", "a tree", width=512, height=512)
        data, provider, fallback, seed = await self.client.generate(request)
        self.assertEqual(data, PNG)
        self.assertEqual((provider, fallback), ("primary", None))
        self.assertGreater(seed, 0)
        self.assertEqual(self.calls[-1]["n"], 1)
        self.assertEqual(self.calls[-1]["seed"], seed)
        self.body = b"data: " + self.body + b"\n\ndata: [DONE]\n\n"
        data, provider, fallback, seed = await self.client.generate(request, PNG)
        self.assertEqual((data, provider, fallback), (PNG, "primary", None))
        self.assertGreater(seed, 0)
        self.assertEqual(self.calls[-1]["action"], "img2img")
        self.assertEqual(base64.b64decode(self.calls[-1]["image"]), PNG)

    async def test_fixed_seed_is_sent_verbatim(self):
        request = ImageRequest(
            "nai-diffusion-4-5-full", "a tree", width=512, height=512, seed=424242
        )
        _, _, _, seed = await self.client.generate(request)
        self.assertEqual(seed, 424242)
        self.assertEqual(self.calls[-1]["seed"], 424242)

    async def test_error_retries_then_raises_without_exposing_response_body(self):
        self.status = 429
        self.body = b'{"error":"secret-test-response"}'
        with self.assertRaises(RemoteError) as raised:
            await self.client.generate(ImageRequest("nai-diffusion-4-5-full", "a tree"))
        # 429 is transient: bounded backoff retries before the final raise.
        self.assertEqual(len(self.calls), 3)
        self.assertNotIn("secret", str(raised.exception))
        self.assertEqual(raised.exception.provider, "primary")


class ProviderTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.primary_status = 401
        self.secondary_status = 200
        self.calls = {"primary": 0, "secondary": 0}

        async def primary(request):
            self.calls["primary"] += 1
            if self.primary_status == 200:
                if getattr(self, "primary_body", None) is not None:
                    return web.Response(status=200, body=self.primary_body)
                return web.json_response({"ok": "primary"})
            return web.Response(status=self.primary_status, text="primary-error")

        async def secondary(request):
            self.calls["secondary"] += 1
            if self.secondary_status == 200:
                if getattr(self, "secondary_image", False):
                    return web.json_response(
                        {"data": [{"b64_json": base64.b64encode(PNG).decode()}]}
                    )
                return web.json_response({"ok": "secondary"})
            return web.Response(status=self.secondary_status, text="secondary-error")

        app = web.Application()
        app.router.add_post("/primary/v1/images/generations", primary)
        app.router.add_post("/secondary/v1/images/generations", secondary)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.port = port
        self.client = ImageClient(
            connection_config(
                connection(
                    "primary", f"http://127.0.0.1:{port}/primary", "primary-key", name="主用接口"
                ),
                connection(
                    "secondary",
                    f"http://127.0.0.1:{port}/secondary",
                    "secondary-key",
                    name="备用接口",
                ),
            )
        )

    async def asyncTearDown(self):
        await self.runner.cleanup()

    def test_endpoint_strips_a_stored_version_path(self):
        self.assertEqual(
            ImageClient.endpoint("https://relay.example/v1", "/ai/generate-image"),
            "https://relay.example/ai/generate-image",
        )
        self.assertEqual(
            ImageClient.endpoint(
                "https://relay.example/v1/", "/v1/images/generations"
            ),
            "https://relay.example/v1/images/generations",
        )

    def test_endpoint_reads_the_three_third_party_suffixes(self):
        self.assertEqual(
            ImageClient.endpoint("https://relay.example/native", "/ai/generate-image"),
            "https://relay.example/native/ai/generate-image",
        )
        self.assertEqual(
            ImageClient.endpoint("https://relay.example/ai", "/ai/generate-image"),
            "https://relay.example/ai/generate-image",
        )
        self.assertEqual(
            ImageClient.endpoint("https://relay.example/ai/", "/ai/upscale"),
            "https://relay.example/ai/upscale",
        )
        self.assertEqual(
            ImageClient.endpoint("https://relay.example/v1", "/v1/images/generations"),
            "https://relay.example/v1/images/generations",
        )

    async def test_openai_provider_falls_back_on_auth_error(self):
        body, provider, fallback = await self.client.post(
            "/v1/images/generations", {"model": "test"}
        )
        self.assertEqual(json.loads(body), {"ok": "secondary"})
        self.assertEqual((provider, fallback), ("secondary", "primary"))

    async def test_openai_provider_falls_back_on_any_failure(self):
        # 明确拒绝（400）和服务端故障（500/504）都算没出图，换下一家继续要图。
        for status in (400, 500, 504):
            with self.subTest(status=status):
                self.primary_status = status
                self.client = ImageClient(self.client.config)
                self.calls = {"primary": 0, "secondary": 0}
                body, provider, fallback = await self.client.post(
                    "/v1/images/generations", {"model": "test"}
                )
                self.assertEqual(json.loads(body), {"ok": "secondary"})
                self.assertEqual((provider, fallback), ("secondary", "primary"))
                self.assertEqual(self.calls, {"primary": 1, "secondary": 1})

    async def test_all_providers_failing_report_last_provider(self):
        self.primary_status = 429
        self.secondary_status = 429
        with self.assertRaises(RemoteError) as raised:
            await self.client.post("/v1/images/generations", {"model": "test"})
        self.assertEqual(raised.exception.status, 429)
        self.assertEqual(raised.exception.provider, "secondary")
        self.assertEqual(raised.exception.fallback_from, "primary")
        self.assertIn("2 个接口都没有成功", str(raised.exception))
        # 两个入口都明确限流未受理，各自耗尽有界重试后报告最后入口。
        self.assertEqual(self.calls, {"primary": 3, "secondary": 3})

    async def test_decode_failure_falls_back_to_next_provider(self):
        self.primary_body = b'{"error": "model_not_supported"}'
        self.secondary_image = True
        data, provider, fallback, _ = await self.client.generate(
            ImageRequest("nai-diffusion-5-full", "a tree", width=512, height=512)
        )
        self.assertEqual(data, PNG)
        self.assertEqual((provider, fallback), ("secondary", "primary"))
        self.assertEqual(self.calls, {"primary": 1, "secondary": 1})

    async def test_network_failure_falls_back_to_next_provider(self):
        dead = ImageClient(
            connection_config(
                connection("primary", "http://127.0.0.1:9/dead", "dead-key", name="主用接口"),
                connection(
                    "secondary",
                    f"http://127.0.0.1:{self.port}/secondary",
                    "secondary-key",
                    name="备用接口",
                ),
            )
        )
        self.secondary_image = True
        data, provider, fallback, _ = await dead.generate(
            ImageRequest("nai-diffusion-5-full", "a tree", width=512, height=512)
        )
        self.assertEqual(data, PNG)
        self.assertEqual((provider, fallback), ("secondary", "primary"))
        self.assertEqual(self.calls["secondary"], 1)

    async def test_error_hint_classifies_provider_failures(self):
        from kira_plugin_nai_studio.core.client import error_hint
        quota = b'{"error":{"message":"Not enough quota","code":"insufficient_user_quota"}}'
        self.assertEqual(error_hint(403, quota), "接口余额不足")
        captcha = b'{"error":{"message":"Recaptcha token is required for trial generation"}}'
        self.assertIn("人机验证", error_hint(400, captcha))
        self.assertIn("401", error_hint(401, b"plain"))

    async def test_error_hint_keeps_a_gateway_error_code_and_plain_text(self):
        from kira_plugin_nai_studio.core.client import error_hint
        body = b'{"code":"UPSTREAM_INVALID_RESPONSE","message":"invalid response"}'
        self.assertEqual(error_hint(502, body), "HTTP 502，UPSTREAM_INVALID_RESPONSE")
        # 网关只回一行纯文本时也照抄出来，别只说「502」。
        self.assertEqual(
            error_hint(502, b"502: UPSTREAM_INVALID_RESPONSE"),
            "HTTP 502，UPSTREAM_INVALID_RESPONSE",
        )
        self.assertEqual(error_hint(502, b"<html><body>Bad Gateway</body></html>"), "HTTP 502")

    async def test_failure_logs_name_the_connection_not_the_internal_id(self):
        # 日志里要能一眼看出是哪家接口出了问题，conn-1 这种内部编号对用户没有意义。
        self.primary_status = 400
        with patch.object(client_module.logger, "warning") as warning:
            body, provider, fallback = await self.client.post(
                "/v1/images/generations", {"model": "test"}
            )
        self.assertEqual((provider, fallback), ("secondary", "primary"))
        lines = [call.args[0] % call.args[1:] for call in warning.call_args_list]
        self.assertTrue(any("provider=主用接口" in line for line in lines), lines)
        self.assertFalse(any("provider=primary" in line for line in lines), lines)

    def test_novelai_provider_uses_official_endpoint(self):
        client = ImageClient(official_config())
        self.assertEqual(
            client.providers(),
            [("novelai", OFFICIAL_NOVELAI_URL, "official-key")],
        )

    async def test_official_payload_carries_seed_and_reference_noise(self):
        captured = []

        async def capture(name, base_url, key, suffix, payload, files=None):
            captured.append(payload)
            raise RemoteError("stop", 400)

        client = ImageClient(official_config())
        client.post_once = capture
        request = ImageRequest("nai-diffusion-4-5-full", "a tree", seed=1234)
        with self.assertRaises(RemoteError):
            await client.generate(request)
        parameters = captured[-1]["parameters"]
        self.assertEqual(parameters["seed"], 1234)
        self.assertEqual(parameters["image_format"], "png")
        self.assertFalse(parameters["v4_prompt"]["use_coords"])
        self.assertNotIn("qualityToggle", parameters)
        self.assertNotIn("extra_noise_seed", parameters)
        with self.assertRaises(RemoteError):
            await client.generate(request, PNG)
        # One step earlier than the sampler seed keeps img2img reproducible.
        self.assertEqual(captured[-1]["parameters"]["extra_noise_seed"], 1233)

    async def test_official_payload_carries_undesired_content_and_uc_preset(self):
        captured = []

        async def capture(name, base_url, key, suffix, payload, files=None):
            captured.append(payload)
            raise RemoteError("stop", 400)

        client = ImageClient(official_config())
        client.post_once = capture
        with self.assertRaises(RemoteError):
            await client.generate(
                ImageRequest(
                    "nai-diffusion-4-5-full",
                    "a tree",
                    negative_prompt="bad hands",
                    uc_preset="light",
                )
            )
        parameters = captured[0]["parameters"]
        self.assertEqual(parameters["negative_prompt"], "bad hands")
        self.assertEqual(parameters["v4_negative_prompt"]["caption"]["base_caption"], "bad hands")
        # Every family takes the string id now, so V4 carries ucPresetId too.
        self.assertEqual(parameters["ucPresetId"], "light")
        self.assertNotIn("ucPreset", parameters)
        self.assertEqual(parameters["params_version"], 4)
        self.assertEqual(parameters["v4_prompt"]["use_order"], True)
        self.assertEqual(parameters["v4_negative_prompt"]["legacy_uc"], False)
        self.assertEqual(parameters["v4_prompt"]["caption"]["char_captions"], [])
        self.assertEqual(parameters["characterPrompts"], [])
        self.assertEqual(parameters["qualityPresetId"], "none")
        self.assertEqual(parameters["legacy"], False)

    async def test_v5_uc_preset_uses_string_id_and_skips_when_none(self):
        captured = []

        async def capture(name, base_url, key, suffix, payload, files=None):
            captured.append(payload)
            raise RemoteError("stop", 400)

        client = ImageClient(official_config())
        client.post_once = capture
        for uc_preset, expected in (("furryFocus", "furryFocus"), ("none", None)):
            with self.subTest(uc_preset=uc_preset):
                with self.assertRaises(RemoteError):
                    await client.generate(
                        ImageRequest("nai-diffusion-5-full", "a tree", uc_preset=uc_preset)
                    )
                parameters = captured[-1]["parameters"]
                self.assertEqual(parameters.get("ucPresetId"), expected)
                self.assertNotIn("ucPreset", parameters)

    async def test_v4_uc_preset_also_uses_string_id(self):
        captured = []

        async def capture(name, base_url, key, suffix, payload, files=None):
            captured.append(payload)
            raise RemoteError("stop", 400)

        client = ImageClient(official_config())
        client.post_once = capture
        with self.assertRaises(RemoteError):
            await client.generate(
                ImageRequest("nai-diffusion-4-5-full", "a tree", uc_preset="heavy")
            )
        parameters = captured[0]["parameters"]
        self.assertEqual(parameters.get("ucPresetId"), "heavy")
        self.assertNotIn("ucPreset", parameters)

    async def test_official_payload_advanced_flags_per_family(self):
        captured = []

        async def capture(name, base_url, key, suffix, payload, files=None):
            captured.append(payload)
            raise RemoteError("stop", 400)

        client = ImageClient(official_config())
        client.post_once = capture
        cases = [
            ("nai-diffusion-5-full", False, False, False),
            ("nai-diffusion-5-full", True, True, False),
            ("nai-diffusion-4-5-full", True, True, False),
            ("nai-diffusion-4-5-full", False, False, True),
        ]
        for model, smea, smea_dyn, variety in cases:
            with self.subTest(model=model, smea=smea, smea_dyn=smea_dyn, variety=variety):
                captured.clear()
                with self.assertRaises(RemoteError):
                    await client.generate(
                        ImageRequest(
                            model,
                            "a tree",
                            smea=smea,
                            smea_dyn=smea_dyn,
                            variety_plus=variety,
                        )
                    )
                parameters = captured[0]["parameters"]
                # Every family on the v4 prompt structure sends autoSmea only.
                self.assertEqual(parameters["autoSmea"], False)
                self.assertNotIn("sm", parameters)
                self.assertNotIn("sm_dyn", parameters)
                if variety:
                    self.assertIn("skip_cfg_above_sigma", parameters)
                    self.assertGreater(parameters["skip_cfg_above_sigma"], 0)
                else:
                    self.assertNotIn("skip_cfg_above_sigma", parameters)

    async def test_official_payload_variety_sigma_scales_with_latents(self):
        captured = []

        async def capture(name, base_url, key, suffix, payload, files=None):
            captured.append(payload)
            raise RemoteError("stop", 400)

        client = ImageClient(official_config())
        client.post_once = capture
        with self.assertRaises(RemoteError):
            await client.generate(
                ImageRequest("nai-diffusion-4-5-full", "a tree", variety_plus=True)
            )
        with self.assertRaises(RemoteError):
            await client.generate(
                ImageRequest(
                    "nai-diffusion-4-5-full",
                    "a tree",
                    variety_plus=True,
                    width=1024,
                    height=1024,
                )
            )
        small = captured[0]["parameters"]["skip_cfg_above_sigma"]
        large = captured[1]["parameters"]["skip_cfg_above_sigma"]
        # 基准图 sigma 为 58；像素面积增加时，按面积的平方根增大。
        self.assertAlmostEqual(small, 58.0)
        self.assertAlmostEqual(large, 58 * (1024 * 1024 / (832 * 1216)) ** 0.5)
        self.assertLess(small, large)

    async def test_v5_request_drops_variety_plus_and_logs_the_skip_once(self):
        from kira_plugin_nai_studio.core import client as client_module

        captured = []

        async def capture(name, base_url, key, suffix, payload, files=None):
            captured.append(payload)
            raise RemoteError("stop", 400)

        client_module._VARIETY_SKIPPED.discard("nai-diffusion-5-full")
        client = ImageClient(official_config())
        client.post_once = capture
        with self.assertLogs("plugin", level="INFO") as logs:
            for _ in range(2):
                with self.assertRaises(RemoteError):
                    await client.generate(
                        ImageRequest("nai-diffusion-5-full", "a tree", variety_plus=True)
                    )
        self.assertNotIn("skip_cfg_above_sigma", captured[0]["parameters"])
        self.assertEqual(
            sum("variety_plus not supported" in line for line in logs.output), 1
        )

    async def test_official_payload_builds_multi_character_structures(self):
        captured = []

        async def capture(name, base_url, key, suffix, payload, files=None):
            captured.append((payload, files))
            raise RemoteError("stop", 400)

        client = ImageClient(official_config())
        client.post_once = capture
        with self.assertRaises(RemoteError):
            await client.generate(
                ImageRequest(
                    "nai-diffusion-5-full",
                    "1girl | A ||random|| | B",
                    negative_prompt="bad hands",
                )
            )
        payload, files = captured[0]
        parameters = payload["parameters"]
        v4 = parameters["v4_prompt"]["caption"]
        self.assertEqual(v4["base_caption"], "2girls")
        self.assertEqual([c["char_caption"] for c in v4["char_captions"]], ["A ||random||", "B"])
        self.assertEqual(v4["char_captions"][0]["centers"], [{"x": 0.5, "y": 0.25}])
        self.assertEqual(
            [c["char_caption"] for c in parameters["v4_negative_prompt"]["caption"]["char_captions"]],
            ["", ""],
        )
        self.assertEqual(len(parameters["characterPrompts"]), 2)
        self.assertEqual(parameters["characterPrompts"][1]["prompt"], "B")
        self.assertEqual(files, None)

    async def test_official_img2img_payload_sends_multipart_file(self):
        captured = []

        async def capture(name, base_url, key, suffix, payload, files=None):
            captured.append((payload, files))
            raise RemoteError("stop", 400)

        client = ImageClient(official_config())
        client.post_once = capture
        with self.assertRaises(RemoteError):
            await client.generate(
                ImageRequest("nai-diffusion-5-full", "1girl | A"),
                reference=b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\x0dIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82",
            )
        payload, files = captured[0]
        self.assertEqual(payload["action"], "img2img")
        parameters = payload["parameters"]
        self.assertNotIn("image", parameters)
        self.assertEqual(parameters["strength"], 0.6)
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0][0], "image")
        self.assertEqual(files[0][2], "image/png")

    async def test_official_infill_sends_picture_and_mask_as_base64(self):
        captured = []

        async def capture(name, base_url, key, suffix, payload, files=None):
            captured.append((payload, files))
            return PNG

        client = ImageClient(official_config())
        client.post_once = capture
        mask = b"\x89PNG\r\n\x1a\nmask"
        data, _, _, seed = await client.generate_once(
            ImageRequest("nai-diffusion-5-full", "1girl", seed=77),
            PNG,
            "novelai",
            OFFICIAL_NOVELAI_URL,
            "k",
            protocol="novelai",
            mask=mask,
        )
        self.assertEqual(data, PNG)
        payload, files = captured[0]
        self.assertEqual(payload["action"], "infill")
        self.assertEqual(payload["model"], "nai-diffusion-5-full-inpainting")
        parameters = payload["parameters"]
        self.assertEqual(base64.b64decode(parameters["image"]), PNG)
        self.assertEqual(base64.b64decode(parameters["mask"]), mask)
        self.assertEqual(parameters["extra_noise_seed"], 76)
        self.assertEqual(
            parameters["img2img"], {"strength": 0.6, "color_correct": True}
        )
        self.assertIsNone(files)
        self.assertEqual(seed, 77)

    async def test_infill_never_switches_generation_when_the_checkpoint_is_missing(
        self,
    ):
        calls = []

        async def capture(name, base_url, key, suffix, payload, files=None):
            calls.append(payload["model"])
            raise RemoteError(
                "图片接口 HTTP 404，模型名不被这个接口支持",
                404,
                hint="模型名不被这个接口支持 (request_id=abc)",
            )

        client = ImageClient(official_config())
        client.post_once = capture
        with self.assertRaises(RemoteError) as raised:
            await client.generate_once(
                ImageRequest("nai-diffusion-4-5-full", "1girl", seed=77),
                PNG,
                "novelai",
                OFFICIAL_NOVELAI_URL,
                "k",
                protocol="novelai",
                mask=b"mask",
            )
        self.assertIn("这家没有 NAI 4.5 的 inpainting 模型", str(raised.exception))
        self.assertEqual(
            calls,
            ["nai-diffusion-4-5-full-inpainting", "nai-diffusion-4-5-full"],
        )

    async def test_infill_refuses_an_openai_relay_without_spending_a_call(self):
        client = ImageClient(
            connection_config(
                connection("relay", "https://example.test/v1", "k")
            )
        )
        client.post_once = AsyncMock()
        with self.assertRaises(RemoteError) as raised:
            await client.generate_once(
                ImageRequest("nai-diffusion-5-full", "1girl"),
                PNG,
                "relay",
                "https://example.test/v1",
                "k",
                protocol="openai",
                mask=b"mask",
            )
        self.assertIn("不支持局部重画", str(raised.exception))
        client.post_once.assert_not_awaited()

    async def test_multipart_request_puts_json_in_the_request_field(self):
        """The official endpoint wants a JSON part named "request" plus files."""
        captured = {}

        class FakeResponse:
            status = 200

        class FakeSession:
            def __init__(self, timeout):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            def post(self, endpoint, data=None, headers=None, json=None, proxy=None, allow_redirects=True):
                captured["endpoint"] = endpoint
                captured["data"] = data
                captured["headers"] = headers
                captured["proxy"] = proxy
                captured["redirects"] = allow_redirects
                return FakePost()

        class FakePost:
            async def __aenter__(self):
                return FakeResponse()

            async def __aexit__(self, *exc):
                return False

        client = ImageClient(official_config("k"))
        with patch.object(client_module.aiohttp, "ClientSession", FakeSession):
            with patch.object(client, "_read_response", return_value=b"PK"):
                body = await client.post_once(
                    "novelai",
                    "https://image.novelai.net",
                    "k",
                    "/ai/generate-image",
                    {"input": "x"},
                    files=[("image", "image.png", "image/png", b"\x89PNG")],
                )
        self.assertEqual(body, b"PK")
        names = [part[0]["name"] for part in captured["data"]._fields]
        self.assertEqual(names, ["request", "image"])
        self.assertEqual(captured["headers"]["Authorization"], "Bearer k")
        self.assertIs(captured["redirects"], False)

    async def test_novelai_fallback_uses_openai_relay_payload_and_endpoint(self):
        client = ImageClient(
            connection_config(
                connection(
                    "novelai", "", "official-key", protocol="novelai", name="NovelAI 官方"
                ),
                connection(
                    "primary",
                    f"http://127.0.0.1:{self.port}/secondary/v1",
                    "relay-key",
                    name="中转接口",
                ),
            )
        )
        self.secondary_image = True
        original = client.post_once
        calls = []

        async def post_once(name, base_url, key, suffix, payload, files=None):
            calls.append((name, suffix, payload))
            if name == "novelai":
                raise RemoteError("official generation endpoint missing", 404)
            return await original(name, base_url, key, suffix, payload)

        client.post_once = post_once
        request = ImageRequest("nai-diffusion-4-5-full", "a tree")
        data, provider, fallback, seed = await client.generate(request, PNG)
        self.assertEqual((data, provider, fallback), (PNG, "primary", "novelai"))
        self.assertGreater(seed, 0)
        self.assertEqual(calls[0][1], "/ai/generate-image")
        self.assertIn("parameters", calls[0][2])
        parameters = calls[0][2]["parameters"]
        self.assertEqual(parameters["seed"], seed)
        self.assertEqual(parameters["extra_noise_seed"], (seed - 1) % 4294967296)
        self.assertEqual(parameters["image_format"], "png")
        self.assertEqual(calls[1][2]["seed"], seed)
        self.assertEqual(calls[1][1], "/v1/images/generations")
        self.assertEqual(calls[1][2]["action"], "img2img")
        self.assertEqual(base64.b64decode(calls[1][2]["image"]), PNG)
        self.assertNotIn("parameters", calls[1][2])
        self.assertEqual(self.calls["secondary"], 1)

    async def test_novelai_without_official_key_generates_using_openai_relay(self):
        self.secondary_image = True
        client = ImageClient(
            connection_config(
                connection(
                    "primary",
                    f"http://127.0.0.1:{self.port}/secondary/v1",
                    "relay-key",
                    name="中转接口",
                )
            )
        )
        result = await client.generate(ImageRequest("nai-diffusion-4-5-full", "a tree"))
        self.assertEqual(result[:3], (PNG, "primary", None))

    def test_novelai_provider_can_fall_back_to_relay(self):
        client = ImageClient(
            connection_config(
                connection(
                    "novelai", "", "official-key", protocol="novelai", name="NovelAI 官方"
                ),
                connection("primary", "https://relay.example/v1", "relay-key", name="中转接口"),
            )
        )
        self.assertEqual(
            client.providers(),
            [
                ("novelai", OFFICIAL_NOVELAI_URL, "official-key"),
                ("primary", "https://relay.example/v1", "relay-key"),
            ],
        )

    def test_novelai_relay_works_without_official_key(self):
        client = ImageClient(
            connection_config(
                connection("primary", "https://relay.example/v1", "relay-key", name="中转接口")
            )
        )
        self.assertEqual(
            client.providers(),
            [("primary", "https://relay.example/v1", "relay-key")],
        )


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        import core.plugin.manager as module

        self.patcher = patch.object(module, "PLUGIN_CONFIG_DIR", Path(self.tmp.name) / "config")
        self.patcher.start()
        self.data_patcher = patch(
            "core.plugin.plugin_context.get_data_path",
            return_value=Path(self.tmp.name) / "hostdata",
        )
        self.data_patcher.start()
        values = {field.name: None for field in fields(PluginContext) if field.init}
        values["config"] = SimpleNamespace(
            get_config=lambda key, default=None: default, get=lambda key, default=None: default
        )
        ctx = PluginContext(**values)
        self.manager = PluginManager(ctx)
        ctx.plugin_mgr = self.manager
        self.app = FastAPI()
        self.app.state.access_token = "test-access"
        self.manager.set_web_app(self.app)
        self.assertEqual(
            await self.manager.load_plugin_from_dir(ROOT, auto_install=False), PLUGIN_ID
        )
        self.plugin = self.manager.plugin_instances[PLUGIN_ID]
        await self.plugin.worker.close()
        from webui.utils import _access_token_fingerprint, _create_jwt_token

        self.token = _create_jwt_token(
            {"sub": "admin", "tv": _access_token_fingerprint("test-access")}
        )
        self.http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://test"
        )

    async def asyncTearDown(self):
        await self.http.aclose()
        await self.manager.terminate(PLUGIN_ID)
        self.patcher.stop()
        self.data_patcher.stop()
        self.tmp.cleanup()

    async def test_actual_kira_auth_routes_roundtrip_and_conflict(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets"
        self.assertEqual((await self.http.get(path)).status_code, 401)
        self.http.cookies.set("kira_token", self.token)
        loaded = (await self.http.get(path)).json()
        self.assertEqual(loaded["presets"], [])
        payload = {
            "revision": 0,
            "presets": [preset()],
            "defaults": {"nai4": "guaji_nai4"},
            "fragments": [fragment()],
        }
        response = await self.http.put(path, json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["revision"], 1)
        loaded = (await self.http.get(path)).json()
        self.assertEqual(loaded["fragments"], [fragment()])
        self.assertEqual((await self.http.put(path, json=payload)).status_code, 409)
        page = await self.http.get(f"/page/plugin/{PLUGIN_ID}/presets/")
        self.assertEqual(page.status_code, 200, page.text)
        self.assertIn("NAI Studio", page.text)
        self.assertNotIn("MIT", page.text)
        self.assertNotIn('class="byline"', page.text)
        self.assertEqual(page.headers["cache-control"], "no-store")

    async def test_presets_payload_is_gzipped_for_browsers(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets"
        self.http.cookies.set("kira_token", self.token)
        response = await self.http.get(path, headers={"Accept-Encoding": "gzip"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("content-encoding"), "gzip")
        self.assertEqual(response.json()["revision"], 0)

    async def test_preview_upload_requires_auth_and_existing_preset(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets/guaji_nai4/preview"
        self.assertEqual((await self.http.post(path, content=PNG)).status_code, 401)
        self.http.cookies.set("kira_token", self.token)
        self.assertEqual((await self.http.post(path, content=PNG)).status_code, 404)
        self.plugin.repo.save_presets(0, {"presets": [preset()], "defaults": {}})
        self.assertEqual((await self.http.post(path, content=b"bad")).status_code, 422)
        self.assertEqual((await self.http.post(path, content=PNG)).status_code, 200)
        self.assertEqual((await self.http.get(path)).content, PNG)
        thumbnail = await self.http.get(path.replace("/preview", "/thumbnail"))
        self.assertEqual(thumbnail.status_code, 200)
        self.assertEqual(thumbnail.headers["content-type"], "image/webp")
        self.assertEqual(PILImage.open(io.BytesIO(thumbnail.content)).size, (64, 64))

    async def test_fragment_preview_and_favorites_persist_through_real_routes(self):
        self.http.cookies.set("kira_token", self.token)
        value = {**fragment(), "favorite": True}
        path = f"/api/plugin/{PLUGIN_ID}/presets"
        response = await self.http.put(
            path, json={"revision": 0, "presets": [], "defaults": {}, "fragments": [value]}
        )
        self.assertEqual(response.status_code, 200, response.text)
        image_path = path + "/character_one/preview"
        self.assertEqual((await self.http.post(image_path, content=PNG)).status_code, 200)
        document = (await self.http.get(path)).json()
        self.assertEqual(document["fragments"][0], value)
        self.assertEqual(document["preview_ids"], ["character_one"])

    async def test_single_preset_and_screen_endpoints(self):
        self.plugin.repo.save_presets(
            0, {"presets": [preset()], "defaults": {"nai4": "guaji_nai4"}}
        )
        auth = {"Authorization": f"Bearer {self.token}"}
        response = await self.http.get(f"/api/plugin/{PLUGIN_ID}/presets/guaji_nai4", headers=auth)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["kind"], "presets")
        self.assertEqual(response.json()["item"]["name"], "挂机")
        by_name = await self.http.get(f"/api/plugin/{PLUGIN_ID}/presets/挂机", headers=auth)
        self.assertEqual(by_name.status_code, 200, by_name.text)
        missing = await self.http.get(f"/api/plugin/{PLUGIN_ID}/presets/missing", headers=auth)
        self.assertEqual(missing.status_code, 404, missing.text)
        screen = await self.http.get(f"/api/plugin/{PLUGIN_ID}/presets/guaji_nai4/screen", headers=auth)
        self.assertEqual(screen.status_code, 404, screen.text)

    async def test_replacing_preview_invalidates_cached_screen(self):
        self.http.cookies.set("kira_token", self.token)
        self.plugin.repo.save_presets(0, {"presets": [preset()], "defaults": {}})
        path = f"/api/plugin/{PLUGIN_ID}/presets/guaji_nai4"
        self.assertEqual((await self.http.post(path + "/preview", content=PNG)).status_code, 200)
        first = await self.http.get(path + "/screen")
        self.assertEqual(first.status_code, 200)
        buffer = io.BytesIO()
        PILImage.new("RGB", (64, 64), "red").save(buffer, "PNG")
        replacement = buffer.getvalue()
        self.assertEqual(
            (await self.http.post(path + "/preview", content=replacement)).status_code, 200
        )
        self.assertFalse(self.plugin.repo.preview_screen_path("guaji_nai4").exists())
        second = await self.http.get(path + "/screen")
        self.assertEqual(second.status_code, 200)
        self.assertNotEqual(first.content, second.content)
        with PILImage.open(io.BytesIO(second.content)) as image:
            self.assertGreater(image.getpixel((0, 0))[0], 240)

    async def test_folder_preview_replacement_invalidates_all_derivatives(self):
        self.http.cookies.set("kira_token", self.token)
        repo = self.plugin.repo
        repo.save_presets(0, {"presets": [preset()], "defaults": {}})
        path = f"/api/plugin/{PLUGIN_ID}/presets/guaji_nai4"
        await self.http.post(path + "/preview", content=PNG)
        old_screen = await self.http.get(path + "/screen")
        folder = Path(self.tmp.name) / "import-previews"
        folder.mkdir()
        buffer = io.BytesIO()
        PILImage.new("RGB", (64, 64), "red").save(buffer, "PNG")
        replacement = buffer.getvalue()
        # Equal byte lengths do not mean equal images.
        size = max(len(PNG), len(replacement))
        repo.write(repo.preview_path("guaji_nai4"), PNG.ljust(size, b"\0"))
        (folder / "guaji_nai4.png").write_bytes(replacement.ljust(size, b"\0"))
        self.assertEqual(self.plugin.import_previews(folder, repo.presets()), 1)
        self.assertFalse(repo.preview_screen_path("guaji_nai4").exists())
        self.assertFalse(repo.thumbnail_path("guaji_nai4").exists())
        new_screen = await self.http.get(path + "/screen")
        self.assertEqual(new_screen.status_code, 200)
        self.assertNotEqual(old_screen.content, new_screen.content)

    async def test_deleted_preset_cannot_serve_cached_screen(self):
        self.http.cookies.set("kira_token", self.token)
        repo = self.plugin.repo
        repo.save_presets(0, {"presets": [preset()], "defaults": {}})
        path = f"/api/plugin/{PLUGIN_ID}/presets/guaji_nai4"
        await self.http.post(path + "/preview", content=PNG)
        self.assertEqual((await self.http.get(path + "/screen")).status_code, 200)
        repo.save_presets(1, {"presets": [], "defaults": {}})
        self.assertEqual((await self.http.get(path + "/screen")).status_code, 404)

    async def test_zip_exports_include_previews_and_prune_expired_files(self):
        self.http.cookies.set("kira_token", self.token)
        path = f"/api/plugin/{PLUGIN_ID}/presets"
        await self.http.put(
            path,
            json={
                "revision": 0,
                "presets": [preset()],
                "defaults": {"nai4": "guaji_nai4"},
                "fragments": [fragment()],
            },
        )
        self.assertEqual(
            (await self.http.post(f"{path}/guaji_nai4/preview", content=PNG)).status_code, 200
        )
        expired = self.plugin.repo.root / "exports" / "stale.zip"
        expired.write_bytes(b"old")
        os.utime(expired, (0, 0))
        response = await self.http.get(f"{path}/export")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["content-type"], "application/zip")
        self.assertFalse(expired.exists())
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            self.assertEqual(
                sorted(archive.namelist()), ["presets.json", "previews/guaji_nai4.png"]
            )
            payload = json.loads(archive.read("presets.json"))
        self.assertEqual([item["id"] for item in payload["presets"]], ["guaji_nai4"])
        self.assertEqual([item["id"] for item in payload["fragments"]], ["character_one"])
        self.assertEqual(payload["defaults"], {"nai4": "guaji_nai4", "nai5": ""})
        only_fragments = await self.http.get(f"{path}/export?ids=character_one")
        with zipfile.ZipFile(io.BytesIO(only_fragments.content)) as archive:
            payload = json.loads(archive.read("presets.json"))
        self.assertEqual(payload["presets"], [])
        self.assertEqual(payload["defaults"], {"nai4": "", "nai5": ""})
        self.assertEqual((await self.http.get(f"{path}/export?ids=missing")).status_code, 404)

    async def test_gallery_export_bundles_selected_images(self):
        self.http.cookies.set("kira_token", self.token)
        job = self.plugin.repo.enqueue(
            [{"owner": "one", "request": {"prompt": "a tree", "model": "nai4"}}]
        )[0]
        self.plugin.repo.transition(job, "done")
        self.plugin.repo.write(self.plugin.repo.image_path(job["id"]), PNG)
        path = f"/api/plugin/{PLUGIN_ID}/gallery/export"
        response = await self.http.get(path)
        self.assertEqual(response.status_code, 200, response.text)
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            self.assertEqual(sorted(archive.namelist()), ["gallery.json", f"images/{job['id']}.png"])
            payload = json.loads(archive.read("gallery.json"))
        self.assertEqual([item["prompt"] for item in payload["items"]], ["a tree"])
        self.assertEqual((await self.http.get(f"{path}?ids=missing")).status_code, 404)

    async def test_thumbnail_is_cacheable(self):
        self.http.cookies.set("kira_token", self.token)
        job = self.plugin.repo.enqueue(
            [{"owner": "one", "request": {"prompt": "a tree", "model": "nai4"}}]
        )[0]
        self.plugin.repo.transition(job, "done")
        self.plugin.repo.write(self.plugin.repo.image_path(job["id"]), PNG)
        response = await self.http.get(
            f"/api/plugin/{PLUGIN_ID}/gallery/{job['id']}/thumbnail"
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("immutable", response.headers["cache-control"])

    async def test_patch_endpoint_edits_single_items(self):
        self.http.cookies.set("kira_token", self.token)
        path = f"/api/plugin/{PLUGIN_ID}/presets/patch"
        document = self.plugin.repo.presets()
        response = await self.http.post(path, json={
            "revision": document["revision"],
            "ops": [{"op": "upsert", "kind": "presets", "item": preset(identity="one")}],
            "defaults": {"nai4": "one", "nai5": ""},
        })
        self.assertEqual(response.status_code, 200, response.text)
        saved = self.plugin.repo.presets()
        self.assertEqual([item["id"] for item in saved["presets"]], ["one"])
        self.assertEqual(saved["defaults"]["nai4"], "one")
        response = await self.http.post(path, json={
            "revision": saved["revision"],
            "ops": [{"op": "favorite", "kind": "presets", "id": "one", "favorite": True}],
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(self.plugin.repo.presets()["presets"][0]["favorite"])
        response = await self.http.post(path, json={
            "revision": self.plugin.repo.presets()["revision"],
            "ops": [{"op": "delete", "kind": "presets", "ids": ["one"]}],
        })
        self.assertEqual(response.status_code, 200, response.text)
        saved = self.plugin.repo.presets()
        self.assertEqual(saved["presets"], [])
        self.assertEqual(saved["defaults"]["nai4"], "")
        stale = await self.http.post(path, json={
            "revision": document["revision"],
            "ops": [{"op": "favorite", "kind": "presets", "id": "one", "favorite": True}],
        })
        self.assertEqual(stale.status_code, 409)
        bad = await self.http.post(path, json={
            "revision": self.plugin.repo.presets()["revision"],
            "ops": [{"op": "explode"}],
        })
        self.assertEqual(bad.status_code, 422)

    async def test_gallery_batch_delete_removes_images(self):
        self.http.cookies.set("kira_token", self.token)
        jobs = self.plugin.repo.enqueue(
            [
                {"owner": "one", "request": {"prompt": "one", "model": "nai4"}},
                {"owner": "one", "request": {"prompt": "two", "model": "nai4"}},
            ]
        )
        for job in jobs:
            self.plugin.repo.transition(job, "done")
            self.plugin.repo.write(self.plugin.repo.image_path(job["id"]), PNG)
        path = f"/api/plugin/{PLUGIN_ID}/gallery/delete"
        response = await self.http.post(path, json={"ids": [job["id"] for job in jobs]})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["deleted"], 2)
        for job in jobs:
            self.assertFalse(self.plugin.repo.image_path(job["id"]).exists())
        self.assertEqual(self.plugin.repo.gallery_items(), [])
        again = await self.http.post(path, json={"ids": [jobs[0]["id"]]})
        self.assertEqual(again.status_code, 200, again.text)
        self.assertEqual(again.json()["deleted"], 0)

    async def test_default_options_are_authenticated_compact_and_revision_current(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets/defaults"
        denied = await self.http.get(path)
        self.assertIn(denied.status_code, (401, 403))
        self.http.cookies.set("kira_token", self.token)
        empty = await self.http.get(path)
        self.assertEqual(empty.status_code, 200, empty.text)
        self.assertEqual(empty.json()["items"], [])
        for model in ("nai4", "nai5"):
            created = await self.http.post(
                f"/api/plugin/{PLUGIN_ID}/presets/default",
                json={"id": f"default_{model}", "name": model, "model": model},
            )
            self.assertEqual(created.status_code, 200, created.text)
        response = await self.http.get(path)
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(set(payload), {"revision", "items"})
        self.assertEqual({item["id"] for item in payload["items"]}, {"default_nai4", "default_nai5"})
        self.assertTrue(all(item["default_only"] for item in payload["items"]))
        self.assertEqual(payload["revision"], self.plugin.repo.presets()["revision"])
        self.assertGreater(payload["revision"], empty.json()["revision"])
        removed = await self.http.delete(f"/api/plugin/{PLUGIN_ID}/presets/default/default_nai4")
        self.assertEqual(removed.status_code, 200, removed.text)
        fresh = (await self.http.get(path)).json()
        self.assertEqual([item["id"] for item in fresh["items"]], ["default_nai5"])
        self.assertGreater(fresh["revision"], payload["revision"])
        page = await self.http.get(f"/api/plugin/{PLUGIN_ID}/presets/page", params={"model": "nai5"})
        self.assertEqual(page.status_code, 200, page.text)
        payload = page.json()
        self.assertEqual(payload["defaults"], {"nai4": "", "nai5": "default_nai5"})
        self.assertEqual([item["id"] for item in payload["default_items"]], ["default_nai5"])

    async def test_paste_import_appends_without_replacing_the_library(self):
        self.http.cookies.set("kira_token", self.token)
        plugin = f"/api/plugin/{PLUGIN_ID}"
        seed = {"presets": [preset()], "fragments": [], "defaults": {"nai4": "guaji_nai4"}}
        first = await self.http.post(f"{plugin}/presets/import", json={"document": seed})
        self.assertEqual(first.status_code, 200, first.text)
        incoming = {
            "presets": [
                {**preset(), "shared": True},
                preset(name="第二张", identity="incoming_two"),
            ],
            "fragments": [fragment()],
            "defaults": {"nai4": "guaji_nai4"},
        }
        response = await self.http.post(f"{plugin}/presets/import", json={"document": incoming})
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(payload["presets"], 3)
        self.assertEqual(payload["fragments"], 1)
        document = (await self.http.get(f"{plugin}/presets")).json()
        names = [item["name"] for item in document["presets"] if item["model"] == "nai4"]
        self.assertEqual(names, ["挂机", "挂机 (2)", "第二张"])
        self.assertEqual(document["defaults"]["nai4"], "guaji_nai4")
        stored = next(item for item in document["presets"] if item["id"] == "guaji_nai4")
        self.assertEqual(stored["artist_prompt"], preset()["artist_prompt"])

    def test_append_presets_rules(self):
        current = {
            "presets": [
                {**preset(), "id": "style", "name": "挂机"},
                {**preset(name="通用", identity="shared_one"), "shared": True},
            ],
            "fragments": [{**fragment(name="角色"), "id": "one"}],
            "defaults": {"nai4": "style", "nai5": ""},
        }
        incoming = {
            "presets": [
                {**preset(), "id": "style", "name": "挂机"},
                {**preset(name="通用", identity="other_shared"), "model": "nai5"},
                {**preset(name="仅五", identity="five_only"), "model": "nai5", "shared": True},
            ],
            "fragments": [{**fragment(name="角色", identity="two"), "model": "nai5"}],
            "defaults": {"nai4": "style", "nai5": "five_only"},
        }
        merged = NaiStudio.append_presets(current, incoming)
        self.assertEqual(len(merged["presets"]), 5)
        appended = merged["presets"][2:]
        self.assertNotEqual(appended[0]["id"], "style")
        self.assertEqual(appended[0]["name"], "挂机 (2)")
        self.assertEqual(appended[1]["name"], "通用 (2)")
        self.assertEqual(appended[2]["name"], "仅五")
        self.assertEqual(merged["fragments"][1]["name"], "角色")
        # A model that already has a default keeps it; an empty slot is filled
        # by the imported default.
        self.assertEqual(merged["defaults"]["nai4"], "style")
        self.assertEqual(merged["defaults"]["nai5"], "five_only")
        self.assertEqual(len(current["presets"]), 2)

    async def test_default_preset_crud_endpoints(self):
        self.http.cookies.set("kira_token", self.token)
        plugin = f"/api/plugin/{PLUGIN_ID}"
        created = await self.http.post(
            f"{plugin}/presets/default",
            json={
                "id": "default_quality",
                "name": "默认画质",
                "model": "nai4",
                "artist_prompt": "best quality, high detail",
                "negative_prompt": None,
            },
        )
        self.assertEqual(created.status_code, 200, created.text)
        document = (await self.http.get(f"{plugin}/presets")).json()
        entry = next(item for item in document["presets"] if item["id"] == "default_quality")
        self.assertTrue(entry["default_only"])
        self.assertEqual(document["defaults"]["nai4"], "default_quality")
        duplicate = await self.http.post(
            f"{plugin}/presets/default",
            json={"id": "other", "name": "默认画质", "model": "nai4"},
        )
        self.assertEqual(duplicate.status_code, 422)
        cleared = await self.http.put(
            f"{plugin}/presets/defaults", json={"model": "nai4", "id": ""}
        )
        self.assertEqual(cleared.status_code, 200, cleared.text)
        self.assertEqual((await self.http.get(f"{plugin}/presets")).json()["defaults"]["nai4"], "")
        removed = await self.http.delete(f"{plugin}/presets/default/default_quality")
        self.assertEqual(removed.status_code, 200, removed.text)
        ids = [item["id"] for item in (await self.http.get(f"{plugin}/presets")).json()["presets"]]
        self.assertNotIn("default_quality", ids)

    async def test_folder_import_copies_previews_and_merges_by_id(self):
        self.http.cookies.set("kira_token", self.token)
        folder = Path(self.tmp.name) / "incoming"
        (folder / "previews").mkdir(parents=True)
        document = {
            "presets": [preset()],
            "fragments": [fragment()],
            "defaults": {"nai4": "guaji_nai4", "nai5": ""},
        }
        (folder / "presets.json").write_text(json.dumps(document), encoding="utf-8")
        (folder / "previews" / "guaji_nai4.png").write_bytes(PNG)
        path = f"/api/plugin/{PLUGIN_ID}/presets/import-folder"
        response = await self.http.post(path, json={"path": str(folder)})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["copied"], 1)
        self.assertTrue(self.plugin.repo.preview_path("guaji_nai4").is_file())
        document["presets"].append(
            {
                "id": "second",
                "name": "second style",
                "model": "nai5",
                "artist_prompt": "ink",
                "negative_prompt": None,
            }
        )
        (folder / "presets.json").write_text(json.dumps(document), encoding="utf-8")
        response = await self.http.post(path, json={"path": str(folder)})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            sorted(item["id"] for item in (await self.http.get(
                f"/api/plugin/{PLUGIN_ID}/presets"
            )).json()["presets"]),
            ["guaji_nai4", "second"],
        )
        current = (await self.http.get(
            f"/api/plugin/{PLUGIN_ID}/presets"
        )).json()
        current["presets"].append(
            {"id": "local", "name": "local style", "model": "nai4", "artist_prompt": "oil"}
        )
        saved = await self.http.put(
            f"/api/plugin/{PLUGIN_ID}/presets",
            json={
                "revision": current["revision"],
                "presets": current["presets"],
                "defaults": current["defaults"],
                "fragments": current["fragments"],
            },
        )
        self.assertEqual(saved.status_code, 200, saved.text)
        response = await self.http.post(path, json={"path": str(folder), "replace": True})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            sorted(item["id"] for item in (await self.http.get(
                f"/api/plugin/{PLUGIN_ID}/presets"
            )).json()["presets"]),
            ["guaji_nai4", "second"],
        )
        self.assertEqual((await self.http.post(path, json={"path": "relative"})).status_code, 400)
        self.assertEqual(
            (await self.http.post(path, json={"path": str(folder / "missing")})).status_code, 404
        )

    async def test_folder_import_survives_a_root_that_is_not_a_document(self):
        # A presets.json holding a JSON array must read as a bad document (422),
        # not crash on dict methods somewhere in the import path.
        self.http.cookies.set("kira_token", self.token)
        folder = Path(self.tmp.name) / "array-root"
        folder.mkdir(parents=True)
        (folder / "presets.json").write_text("[1, 2, 3]", encoding="utf-8")
        response = await self.http.post(
            f"/api/plugin/{PLUGIN_ID}/presets/import-folder",
            json={"path": str(folder), "rename_duplicates": True},
        )
        self.assertEqual(response.status_code, 422, response.text)

    async def test_folder_import_refuses_an_oversized_document(self):
        self.http.cookies.set("kira_token", self.token)
        folder = Path(self.tmp.name) / "oversized"
        folder.mkdir(parents=True)
        # Extend the file instead of writing 32 MB of real content: the size
        # check must run before anything reads the document.
        with open(folder / "presets.json", "wb") as handle:
            handle.seek(main_module.MAX_DOCUMENT_BYTES)
            handle.write(b"{}")
        response = await self.http.post(
            f"/api/plugin/{PLUGIN_ID}/presets/import-folder", json={"path": str(folder)}
        )
        self.assertEqual(response.status_code, 413, response.text)

    async def test_folder_import_refuses_a_preview_with_too_many_pixels(self):
        # The byte cap alone is not enough: a small PNG can claim huge
        # dimensions, and every thumbnail step would then allocate them.
        self.http.cookies.set("kira_token", self.token)
        folder = Path(self.tmp.name) / "bomb"
        (folder / "previews").mkdir(parents=True)
        document = {
            "presets": [preset()],
            "fragments": [],
            "defaults": {"nai4": "guaji_nai4", "nai5": ""},
        }
        (folder / "presets.json").write_text(json.dumps(document), encoding="utf-8")
        (folder / "previews" / "guaji_nai4.png").write_bytes(huge_png())
        response = await self.http.post(
            f"/api/plugin/{PLUGIN_ID}/presets/import-folder", json={"path": str(folder)}
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["copied"], 0)
        self.assertFalse(self.plugin.repo.preview_path("guaji_nai4").is_file())

    async def test_folder_import_can_rename_duplicate_fragment_names(self):
        self.http.cookies.set("kira_token", self.token)
        folder = Path(self.tmp.name) / "dupes"
        (folder / "previews").mkdir(parents=True)
        document = {
            "presets": [preset()],
            "fragments": [
                fragment(name="white shirt", identity="one"),
                fragment(name="white shirt", identity="two"),
            ],
            "defaults": {"nai4": "", "nai5": ""},
        }
        (folder / "presets.json").write_text(json.dumps(document), encoding="utf-8")
        path = f"/api/plugin/{PLUGIN_ID}/presets/import-folder"
        response = await self.http.post(path, json={"path": str(folder)})
        self.assertEqual(response.status_code, 422, response.text)
        response = await self.http.post(path, json={"path": str(folder), "rename_duplicates": True})
        self.assertEqual(response.status_code, 200, response.text)
        names = [
            item["name"]
            for item in (await self.http.get(
                f"/api/plugin/{PLUGIN_ID}/presets"
            )).json()["fragments"]
        ]
        self.assertEqual(names, ["white shirt", "white shirt (2)"])
        again = Path(self.tmp.name) / "dupes-again"
        (again / "previews").mkdir(parents=True)
        document["fragments"] = [fragment(name="white shirt", identity="three")]
        (again / "presets.json").write_text(json.dumps(document), encoding="utf-8")
        response = await self.http.post(
            path, json={"path": str(again), "rename_duplicates": True}
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            [
                item["name"]
                for item in (await self.http.get(
                    f"/api/plugin/{PLUGIN_ID}/presets"
                )).json()["fragments"]
            ],
            ["white shirt", "white shirt (2)", "white shirt (3)"],
        )

    async def test_config_form_api_saves_through_kira_and_rejects_stale_windows(self):
        path = f"/api/plugin/{PLUGIN_ID}/config"
        self.assertEqual((await self.http.get(path)).status_code, 401)
        self.http.cookies.set("kira_token", self.token)
        data = (await self.http.get(path)).json()
        self.assertIn("fields", data["schema"]["connection"])
        data["config"]["connection"]["connections"] = json.dumps(
            [connection("relay", "https://example.com/v1", "mock-key", name="中转接口")],
            ensure_ascii=False,
        )
        data["config"]["nai4"]["steps"] = 22
        data["config"]["access"]["allowlist"] = ["qq:BA7LCY"]
        data["config"]["access"]["auto_fragments"] = False
        response = await self.http.put(
            path, json={"revision": data["revision"], "config": data["config"]}
        )
        self.assertEqual(response.status_code, 200, response.text)
        current = self.manager.plugin_instances[PLUGIN_ID]
        self.assertEqual(current.plugin_cfg["nai4"]["steps"], 22)
        self.assertFalse(current.plugin_cfg["access"]["auto_fragments"])
        saved = json.loads(current.client.config["connections"])
        self.assertEqual(saved[0]["base_url"], "https://example.com/v1")
        refreshed = await self.http.get(path)
        self.assertEqual(refreshed.status_code, 200, refreshed.text)
        self.assertEqual(saved[0]["keys"], ["mock-key"])
        self.assertEqual(
            (
                await self.http.put(
                    path, json={"revision": data["revision"], "config": data["config"]}
                )
            ).status_code,
            409,
        )
        latest = response.json()
        latest["config"]["access"]["auto_fragments"] = "true"
        self.assertEqual((await self.http.put(path, json=latest)).status_code, 422)
        self.assertFalse(self.manager.plugin_instances[PLUGIN_ID].plugin_cfg["access"]["auto_fragments"])
        latest["config"]["access"]["auto_fragments"] = False
        latest["config"]["nai4"]["steps"] = 99
        self.assertEqual((await self.http.put(path, json=latest)).status_code, 422)
        self.assertEqual(self.manager.plugin_instances[PLUGIN_ID].plugin_cfg["nai4"]["steps"], 22)

    async def test_upload_settings_plaintext_roundtrip_requires_login(self):
        path = f"/api/plugin/{PLUGIN_ID}/config"
        self.assertEqual((await self.http.get(path)).status_code, 401)
        self.http.cookies.set("kira_token", self.token)
        data = (await self.http.get(path)).json()
        example = {
            "auth_value": "Bearer example-only",
            "headers": '{"Accept":"image/png"}',
            "params": '{"prompt":"{prompt}","model":"{model}","type":"image"}',
            "access_key": "sample-id",
            "secret_key": "sample-value",
        }
        native = json.loads((ROOT / "schema.json").read_text(encoding="utf-8"))
        for key in example:
            multiline = key in {"headers", "params"}
            self.assertEqual(native["upload"]["fields"][key]["type"], "text" if multiline else "string")
            self.assertEqual(data["schema"]["upload"]["fields"][key]["type"], "textarea" if multiline else "string")
        data["config"]["upload"].update(url="https://upload.example.test/file",
                                        endpoint="https://storage.example.test")
        changed = dict(example, auth_value="new-demo", headers="{}", params='{"album":"art"}',
                       access_key="new-id", secret_key="new-value")
        for step, expected in enumerate((example, example, changed, dict.fromkeys(example, ""))):
            if step == 1:
                data["config"]["upload"]["timeout"] = 45
            else:
                data["config"]["upload"].update(expected)
            payload = {"revision": data["revision"], "config": data["config"]}
            response = await self.http.put(path, json=payload)
            self.assertEqual(response.status_code, 200)
            data = (await self.http.get(path)).json()
            for cfg in (data["config"], response.json()["config"], self.manager.get_plugin_config(PLUGIN_ID)):
                self.assertEqual({key: cfg["upload"][key] for key in expected}, expected)
            if step == 1:
                blocked = dict(data["config"]["upload"], url="https://other.example.test/upload")
                response = await self.http.put(path, json={"revision": data["revision"],
                    "config": {**data["config"], "upload": blocked}})
                self.assertEqual(response.status_code, 422)
        self.http.cookies.clear()
        self.assertEqual((await self.http.get(path)).status_code, 401)
        self.assertEqual((await self.http.put(path, json=payload)).status_code, 401)

    async def test_fresh_install_gets_webui_defaults_from_the_shared_schema(self):
        native = self.manager.get_plugin_schema(PLUGIN_ID)
        keys = [field.key for field in native]
        self.assertIn("notice", keys)
        self.assertIn("connection", keys)
        stored = self.manager.get_plugin_config(PLUGIN_ID)
        self.assertEqual(stored["connection"]["timeout"], 300)
        self.assertEqual(stored["queue"]["batch"], 4)
        self.assertEqual(self.plugin.client.config["timeout"], 300)
        self.http.cookies.set("kira_token", self.token)
        data = (await self.http.get(f"/api/plugin/{PLUGIN_ID}/config")).json()
        self.assertEqual(data["config"]["nai4"]["steps"], 23)
        self.assertEqual(data["config"]["nai5"]["steps"], 28)
        self.assertEqual(data["config"]["connection"]["connections"], "[]")
        self.assertEqual(data["config"]["connection"]["chain"], "[]")
        self.assertTrue(data["config"]["access"]["auto_fragments"])
        self.assertIs(data["config"]["access"]["tag_lookup"], True)
        self.assertEqual(
            sum(len(group["fields"]) for group in data["schema"].values()), 81
        )
        # The workbench prints this in its rail footer, so it must match the
        # manifest the plugin was loaded from.
        manifest = json.loads((ROOT / "manifest.json").read_text("utf-8"))
        self.assertEqual(data["version"], manifest["version"])

    async def test_gallery_lists_and_serves_saved_images(self):
        payload = {
            "owner": "tester",
            "sid": "qq:gm:group",
            "batch": "gallery-batch",
            "count": 1,
            "request": {
                "model": "nai-diffusion-4-5-full",
                "prompt": "a gallery tree",
                "width": 512,
                "height": 512,
            },
            "source": "a gallery tree",
            "artist": "",
            "raw": False,
            "preview": "",
            "target": {},
        }
        job = self.plugin.repo.enqueue([payload])[0]
        self.plugin.repo.transition(job, "done")
        self.plugin.repo.write(self.plugin.repo.image_path(job["id"]), PNG)
        self.http.cookies.set("kira_token", self.token)
        gallery = (await self.http.get(f"/api/plugin/{PLUGIN_ID}/gallery")).json()
        self.assertEqual(gallery["total"], 1)
        self.assertEqual(gallery["items"][0]["prompt"], "a gallery tree")
        self.assertFalse(gallery["items"][0]["favorite"])
        identity = gallery["items"][0]["id"]
        favorite = await self.http.put(
            f"/api/plugin/{PLUGIN_ID}/gallery/{identity}/favorite",
            json={"favorite": True},
        )
        self.assertEqual(favorite.status_code, 200, favorite.text)
        self.assertTrue((await self.http.get(f"/api/plugin/{PLUGIN_ID}/gallery")).json()["items"][0]["favorite"])
        thumbnail = await self.http.get(f"/api/plugin/{PLUGIN_ID}/gallery/{identity}/thumbnail")
        image = await self.http.get(f"/api/plugin/{PLUGIN_ID}/gallery/{identity}/image")
        self.assertEqual(thumbnail.status_code, 200, thumbnail.text)
        self.assertEqual(image.status_code, 200, image.text)
        self.assertEqual(thumbnail.headers["content-type"], "image/webp")
        self.assertEqual(image.content, PNG)

    async def test_gallery_delete_and_retention_remove_screen_cache(self):
        self.http.cookies.set("kira_token", self.token)
        repo = self.plugin.repo
        for mode in ("delete", "retention"):
            with self.subTest(mode=mode):
                job = repo.enqueue([{"owner": "tester", "request": {"model": mode}}])[0]
                identity = job["id"]
                repo.transition(job, "done")
                repo.write(repo.image_path(identity), PNG)
                path = f"/api/plugin/{PLUGIN_ID}/gallery/{identity}"
                self.assertEqual((await self.http.get(path + "/preview")).status_code, 200)
                self.assertEqual((await self.http.get(path + "/thumbnail")).status_code, 200)
                if mode == "delete":
                    response = await self.http.post(
                        f"/api/plugin/{PLUGIN_ID}/gallery/delete", json={"ids": [identity]}
                    )
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()["deleted"], 1)
                else:
                    newer = repo.enqueue([{"owner": "tester", "request": {"model": mode}}])[0]
                    repo.transition(newer, "done")
                    repo.write(repo.image_path(newer["id"]), PNG)
                    self.assertEqual(repo.enforce_image_limit(1), 1)
                self.assertFalse(repo.image_path(identity).exists())
                self.assertFalse(repo.image_thumbnail_path(identity).exists())
                self.assertFalse(repo.image_screen_path(identity).exists())
                self.assertEqual((await self.http.get(path + "/preview")).status_code, 404)
                # Previously orphaned cache files must not resurrect deleted images.
                repo.write(repo.image_screen_path(identity), b"stale screen")
                self.assertEqual((await self.http.get(path + "/preview")).status_code, 404)

    async def test_current_configuration_survives_reloading_and_webui_save(self):
        previous = {
            "connection": connection_config(
                connection("relay", "https://example.com/v1", "mock-key", name="主用接口"),
                connection(
                    "backup", "https://backup.example.com/v1", "backup-key", name="备用接口"
                ),
            ),
            "nai4": {"steps": 17, "negative_prompt": "lowres"},
            "access": {"auto_fragments": False, "allowlist": ["test-only"]},
            "queue": {"workers": 1},
        }
        await self.manager.update_plugin_config(PLUGIN_ID, previous)
        self.http.cookies.set("kira_token", self.token)
        path = f"/api/plugin/{PLUGIN_ID}/config"
        data = (await self.http.get(path)).json()
        keys = [key for item in json.loads(data["config"]["connection"]["connections"]) for key in item["keys"]]
        self.assertEqual(keys, ["mock-key", "backup-key"])
        self.assertEqual(data["config"]["nai4"]["steps"], 17)
        self.assertFalse(data["config"]["access"]["auto_fragments"])
        self.assertEqual(data["config"]["queue"]["workers"], 1)
        response = await self.http.put(
            path, json={"revision": data["revision"], "config": data["config"]}
        )
        self.assertEqual(response.status_code, 200, response.text)
        current = self.manager.plugin_instances[PLUGIN_ID]
        keys = [
            key for item in json.loads(current.client.config["connections"]) for key in item["keys"]
        ]
        self.assertEqual(keys, ["mock-key", "backup-key"])
        self.assertEqual(current.plugin_cfg["nai4"]["negative_prompt"], "lowres")
        self.assertEqual(self.manager.get_plugin_config(PLUGIN_ID)["queue"]["workers"], 1)

    async def test_presets_page_defaults_to_sixty_items_with_counts_and_more(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets/page"
        self.http.cookies.set("kira_token", self.token)
        entries = [
            preset(name=f"分页预设{index:03d}", identity=f"page_{index:03d}")
            for index in range(65)
        ]
        self.plugin.repo.save_presets(0, {"presets": entries, "defaults": {}})
        self.plugin.repo.write(self.plugin.repo.preview_path("page_000"), PNG)
        data = (await self.http.get(path)).json()
        self.assertEqual(data["revision"], 1)
        self.assertEqual(data["defaults"], {"nai4": "", "nai5": ""})
        self.assertEqual(data["offset"], 0)
        self.assertEqual(data["limit"], 60)
        self.assertEqual(len(data["items"]), 60)
        self.assertEqual(data["total"], 65)
        self.assertTrue(data["has_more"])
        self.assertEqual(
            data["counts"],
            {
                "all": 65,
                "style": 65,
                "character": 0,
                "clothing": 0,
                "scene": 0,
                "action": 0,
                "item": 0,
                "unclassified": 0,
            },
        )
        # Previews only cover the returned window, not the whole document.
        self.assertEqual(data["previews"], ["page_000"])
        document = (await self.http.get(f"/api/plugin/{PLUGIN_ID}/presets")).json()
        self.assertEqual(data["items"], document["presets"][:60])
        second = (await self.http.get(path, params={"offset": 60, "limit": 60})).json()
        self.assertEqual(
            [item["id"] for item in second["items"]],
            [f"page_{index:03d}" for index in range(60, 65)],
        )
        self.assertFalse(second["has_more"])
        self.assertEqual(second["previews"], [])

    async def test_presets_page_rejects_an_absurd_query(self):
        # Each term is its own SQL condition, so the page must refuse a pasted
        # paragraph instead of turning it into thousands of conditions.
        self.http.cookies.set("kira_token", self.token)
        path = f"/api/plugin/{PLUGIN_ID}/presets/page"
        response = await self.http.get(path, params={"query": "画" * 201})
        self.assertEqual(response.status_code, 422, response.text)
        self.assertIn("搜索词最多", response.json()["detail"])

    async def test_presets_page_etag_survives_a_restart(self):
        # The validator must depend on the content, not on the per-process hash
        # salt, or every reload would throw away the browser cache.
        self.http.cookies.set("kira_token", self.token)
        path = f"/api/plugin/{PLUGIN_ID}/presets/page"
        self.plugin.repo.save_presets(0, {"presets": [preset()], "defaults": {}})
        first = await self.http.get(path)
        etag = first.headers["etag"]
        self.assertEqual(etag, (await self.http.get(path)).headers["etag"])
        cached = await self.http.get(path, headers={"if-none-match": etag})
        self.assertEqual(cached.status_code, 304)

    async def test_presets_page_category_filter_keeps_global_counts(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets/page"
        self.http.cookies.set("kira_token", self.token)
        presets = [preset(name=f"画风{index}", identity=f"style_{index}") for index in range(3)]
        fragments = [
            fragment(category="character", name=f"角色{index}", identity=f"character_{index}")
            for index in range(4)
        ] + [
            fragment(category="scene", name=f"场景{index}", identity=f"scene_{index}")
            for index in range(2)
        ] + [
            fragment(category="item", name="物品一", identity="item_one"),
            fragment(category="unclassified", name="待分类一", identity="misc_one"),
        ]
        self.plugin.repo.save_presets(
            0, {"presets": presets, "fragments": fragments, "defaults": {}}
        )
        data = (
            await self.http.get(
                path, params={"kind": "all", "category": "character", "limit": 200}
            )
        ).json()
        self.assertEqual(data["total"], 4)
        self.assertEqual(len(data["items"]), 4)
        self.assertTrue(all(item["category"] == "character" for item in data["items"]))
        self.assertEqual(
            data["counts"],
            {
                "all": 11,
                "style": 3,
                "character": 4,
                "clothing": 0,
                "scene": 2,
                "action": 0,
                "item": 1,
                "unclassified": 1,
            },
        )
        self.assertFalse(data["has_more"])
        # The kind filter narrows the page only; counts stay global.
        fragments_only = (
            await self.http.get(path, params={"kind": "fragments", "limit": 200})
        ).json()
        self.assertEqual(fragments_only["total"], 8)
        self.assertEqual(fragments_only["counts"]["all"], 11)
        self.assertEqual(fragments_only["counts"]["style"], 3)
        self.assertTrue(
            all(
                item["id"].startswith(("character_", "scene_", "item_", "misc_"))
                for item in fragments_only["items"]
            )
        )

    async def test_presets_page_query_and_favorites_filter(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets/page"
        self.http.cookies.set("kira_token", self.token)
        seaside = {**preset(name="海边旅店", identity="seaside"), "description": "海边的旅店"}
        seaside["artist_prompt"] = "1.2::artist:ocean::, 1.4::artist:sky::,"
        forest = {**preset(name="森林小屋", identity="forest"), "favorite": True}
        forest["artist_prompt"] = "1.2::artist:trees::,"
        blue_eyes = fragment(category="character", name="青眼角色", identity="blue_eyes")
        blue_eyes["prompt"] = "1.2::blue eyes::, adult, short hair"
        green_eyes = fragment(category="character", name="绿眼角色", identity="green_eyes")
        green_eyes["prompt"] = "1.2::green eyes::, adult"
        self.plugin.repo.save_presets(
            0,
            {
                "presets": [seaside, forest],
                "fragments": [blue_eyes, green_eyes],
                "defaults": {},
            },
        )
        # Multi-term, case-insensitive; "ocean" lives in artist_prompt.
        data = (
            await self.http.get(path, params={"kind": "all", "query": "海边 OCEAN"})
        ).json()
        self.assertEqual([item["id"] for item in data["items"]], ["seaside"])
        self.assertEqual(data["total"], 1)
        self.assertEqual(data["counts"]["all"], 1)
        self.assertEqual(data["counts"]["style"], 1)
        # Terms also match a fragment prompt.
        data = (
            await self.http.get(path, params={"kind": "all", "query": "blue EYES"})
        ).json()
        self.assertEqual([item["id"] for item in data["items"]], ["blue_eyes"])
        self.assertEqual(data["counts"]["character"], 1)
        data = (await self.http.get(path, params={"kind": "all", "favorites": "1"})).json()
        self.assertEqual([item["id"] for item in data["items"]], ["forest"])
        self.assertEqual(data["counts"]["all"], 1)
        self.assertEqual(data["counts"]["character"], 0)
        # Query and favorites combine; nothing matches both here.
        data = (
            await self.http.get(
                path, params={"kind": "all", "query": "海边", "favorites": "1"}
            )
        ).json()
        self.assertEqual(data["items"], [])
        self.assertEqual(data["total"], 0)
        self.assertEqual(data["counts"]["all"], 0)
        self.assertFalse(data["has_more"])

    async def test_presets_page_offset_paging_and_beyond_total(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets/page"
        self.http.cookies.set("kira_token", self.token)
        entries = [preset(name=f"翻页{index}", identity=f"turn_{index}") for index in range(5)]
        self.plugin.repo.save_presets(0, {"presets": entries, "defaults": {}})
        data = (await self.http.get(path, params={"offset": 2, "limit": 2})).json()
        self.assertEqual([item["id"] for item in data["items"]], ["turn_2", "turn_3"])
        self.assertEqual((data["offset"], data["limit"], data["total"]), (2, 2, 5))
        self.assertTrue(data["has_more"])
        tail = (await self.http.get(path, params={"offset": 4, "limit": 2})).json()
        self.assertEqual([item["id"] for item in tail["items"]], ["turn_4"])
        self.assertFalse(tail["has_more"])
        empty = (await self.http.get(path, params={"offset": 50, "limit": 20})).json()
        self.assertEqual(empty["items"], [])
        self.assertEqual(empty["total"], 5)
        self.assertEqual(empty["previews"], [])
        self.assertFalse(empty["has_more"])

    async def test_presets_page_hides_default_only_presets(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets/page"
        self.http.cookies.set("kira_token", self.token)
        visible = preset(name="可见预设", identity="visible_one")
        builtin = {**preset(name="内置预设", identity="builtin_style"), "default_only": True}
        self.plugin.repo.save_presets(
            0,
            {"presets": [visible, builtin], "fragments": [fragment()], "defaults": {}},
        )
        data = (await self.http.get(path, params={"kind": "all", "limit": 200})).json()
        self.assertEqual([item["id"] for item in data["items"]], ["visible_one", "character_one"])
        self.assertEqual(data["counts"]["all"], 2)
        self.assertEqual(data["counts"]["style"], 1)
        self.assertEqual(data["total"], 2)
        style_page = (await self.http.get(path, params={"limit": 200})).json()
        self.assertEqual(style_page["total"], 1)
        self.assertNotIn("builtin_style", [item["id"] for item in style_page["items"]])
        # The full document endpoint keeps returning the built-in rows.
        document = (await self.http.get(f"/api/plugin/{PLUGIN_ID}/presets")).json()
        self.assertIn("builtin_style", [entry["id"] for entry in document["presets"]])

    async def test_presets_page_respects_model_visibility_and_shared_entries(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets/page"
        self.http.cookies.set("kira_token", self.token)
        presets = [
            preset(name="nai4 画风", identity="nai4_style"),
            {**preset(name="nai5 画风", identity="nai5_style"), "model": "nai5"},
        ]
        fragments = [
            fragment(category="character", name="nai4 角色", identity="nai4_char", model="nai4"),
            fragment(category="character", name="nai5 角色", identity="nai5_char", model="nai5"),
            {
                **fragment(
                    category="character", name="通用角色", identity="shared_char", model="nai5"
                ),
                "shared": True,
            },
        ]
        self.plugin.repo.save_presets(
            0, {"presets": presets, "fragments": fragments, "defaults": {}}
        )
        nai5 = (
            await self.http.get(path, params={"model": "nai5", "kind": "all", "limit": 200})
        ).json()
        self.assertEqual(
            [item["id"] for item in nai5["items"]], ["nai5_style", "nai5_char", "shared_char"]
        )
        self.assertEqual(nai5["counts"]["all"], 3)
        nai4 = (await self.http.get(path, params={"kind": "all", "limit": 200})).json()
        self.assertEqual(
            [item["id"] for item in nai4["items"]], ["nai4_style", "nai4_char", "shared_char"]
        )
        self.assertEqual(nai4["counts"]["all"], 3)

    async def test_presets_page_rejects_invalid_window_and_filters(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets/page"
        self.http.cookies.set("kira_token", self.token)
        for params in (
            {"limit": 0},
            {"limit": 999},
            {"offset": -1},
            {"offset": 200001},
            {"kind": "bogus"},
            {"category": "bogus"},
            {"model": "bogus"},
        ):
            with self.subTest(params=params):
                response = await self.http.get(path, params=params)
                self.assertEqual(response.status_code, 422, response.text)
        allowed = await self.http.get(path, params={"offset": 200000, "limit": 200})
        self.assertEqual(allowed.status_code, 200, allowed.text)
        self.assertEqual(allowed.json()["items"], [])

    async def test_patch_rejects_bad_op_without_touching_document(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets/patch"
        self.http.cookies.set("kira_token", self.token)
        self.plugin.repo.save_presets(
            0, {"presets": [preset()], "fragments": [], "defaults": {"nai4": "guaji_nai4"}}
        )
        document = self.plugin.repo.presets()
        snapshot = json.loads(json.dumps(document))
        response = await self.http.post(
            path,
            json={
                "revision": document["revision"],
                "ops": [
                    {"op": "favorite", "kind": "presets", "id": "guaji_nai4", "favorite": True},
                    {"op": "explode"},
                ],
            },
        )
        self.assertEqual(response.status_code, 422, response.text)
        self.assertIn("未知操作", response.text)
        # Neither the document handed to apply_ops nor the cached copy may change.
        self.assertEqual(document, snapshot)
        self.assertEqual(self.plugin.repo.presets(), snapshot)
        # The rejected patch kept the revision writable instead of half-committing.
        retried = await self.http.post(
            path,
            json={
                "revision": snapshot["revision"],
                "ops": [{"op": "delete", "kind": "presets", "ids": ["ghost"]}],
            },
        )
        self.assertEqual(retried.status_code, 200, retried.text)
        self.assertEqual(retried.json()["revision"], snapshot["revision"] + 1)

    async def test_patch_rejects_malformed_operations_and_leaves_document_intact(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets/patch"
        self.http.cookies.set("kira_token", self.token)
        self.plugin.repo.save_presets(
            0,
            {
                "presets": [
                    preset(),
                    {**preset(name="自定义", identity="custom_style"), "default_only": True},
                ],
                "fragments": [fragment()],
                "defaults": {"nai4": "guaji_nai4"},
            },
        )
        snapshot = json.loads(json.dumps(self.plugin.repo.presets()))
        cases = {
            "unknown op": [{"op": "explode"}],
            "missing item": [{"op": "upsert", "kind": "presets"}],
            "item without id": [{"op": "upsert", "kind": "presets", "item": {"name": "无标识"}}],
            "item with invalid id": [{"op": "upsert", "item": preset(identity="bad id!")}],
            "item with invalid model": [
                {"op": "upsert", "item": {**preset(identity="bad_model"), "model": "nai9"}}
            ],
            "default-only upsert": [
                {"op": "upsert", "item": {**preset(identity="custom_two"), "default_only": True}}
            ],
            "builtin upsert": [{"op": "upsert", "item": preset(identity="builtin-quality-nai4")}],
            "unknown kind": [{"op": "delete", "kind": "bogus", "ids": ["guaji_nai4"]}],
            "ids not a list": [{"op": "delete", "kind": "presets", "ids": "guaji_nai4"}],
            "ids with a list member": [{"op": "delete", "kind": "presets", "ids": [["x"]]}],
            "builtin delete": [
                {"op": "delete", "kind": "presets", "ids": ["builtin-quality-nai4"]}
            ],
            "default-only delete": [{"op": "delete", "kind": "presets", "ids": ["custom_style"]}],
            "favorite without id": [{"op": "favorite", "kind": "presets", "favorite": True}],
            "favorite unknown id": [
                {"op": "favorite", "kind": "presets", "id": "ghost", "favorite": True}
            ],
            "favorite non-boolean": [
                {"op": "favorite", "kind": "presets", "id": "guaji_nai4", "favorite": "false"}
            ],
            "move on presets": [
                {"op": "move", "kind": "presets", "ids": ["guaji_nai4"], "category": "scene"}
            ],
            "move unknown id": [
                {"op": "move", "kind": "fragments", "ids": ["ghost"], "category": "scene"}
            ],
            "move invalid category": [
                {"op": "move", "kind": "fragments", "ids": ["character_one"], "category": "bogus"}
            ],
            "reorder unknown id": [
                {"op": "reorder", "kind": "presets", "ids": ["guaji_nai4", "ghost"]}
            ],
            "reorder ids not a list": [{"op": "reorder", "kind": "presets", "ids": "guaji_nai4"}],
            "too many operations": [{"op": "delete", "kind": "presets", "ids": []}] * 513,
        }
        for label, ops in cases.items():
            with self.subTest(label):
                response = await self.http.post(
                    path, json={"revision": snapshot["revision"], "ops": ops}
                )
                self.assertEqual(response.status_code, 422, response.text)
                self.assertTrue(response.json()["detail"])
                self.assertEqual(self.plugin.repo.presets(), snapshot)

    async def test_patch_upsert_enforces_unique_names_and_cross_kind_ids(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets/patch"
        self.http.cookies.set("kira_token", self.token)
        self.plugin.repo.save_presets(
            0,
            {
                "presets": [
                    preset(name="YunCao", identity="yun_nai4"),
                    {**preset(name="通用画风", identity="shared_style"), "shared": True},
                ],
                "fragments": [fragment()],
                "defaults": {},
            },
        )
        revision = self.plugin.repo.presets()["revision"]
        rejected = {
            "case-insensitive duplicate": {**preset(name="yuncao", identity="yun_dup")},
            "shared name on its own model": {**preset(name="通用画风", identity="shared_dup")},
            "shared name on the other model": {
                **preset(name="通用画风", identity="shared_dup5"),
                "model": "nai5",
            },
            "preset id owned by a fragment": {**preset(name="撞车", identity="character_one")},
            "fragment id owned by a preset": {
                **fragment(identity="yun_nai4"),
                "name": "撞车",
            },
        }
        for label, item in rejected.items():
            kind = "fragments" if label == "fragment id owned by a preset" else "presets"
            with self.subTest(label):
                response = await self.http.post(
                    path,
                    json={
                        "revision": revision,
                        "ops": [{"op": "upsert", "kind": kind, "item": item}],
                    },
                )
                self.assertEqual(response.status_code, 422, response.text)
                self.assertEqual(self.plugin.repo.presets()["revision"], revision)
        # Renaming the entry itself is not a duplicate.
        response = await self.http.post(
            path,
            json={
                "revision": revision,
                "ops": [
                    {
                        "op": "upsert",
                        "kind": "presets",
                        "item": {**preset(name="YunCao 改", identity="yun_nai4")},
                    }
                ],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        revision = response.json()["revision"]
        # Another model may reuse the freed name.
        response = await self.http.post(
            path,
            json={
                "revision": revision,
                "ops": [
                    {
                        "op": "upsert",
                        "kind": "presets",
                        "item": {**preset(name="YunCao", identity="nai5_same"), "model": "nai5"},
                    }
                ],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        saved = self.plugin.repo.presets()
        renamed = next(item for item in saved["presets"] if item["id"] == "yun_nai4")
        self.assertEqual(renamed["name"], "YunCao 改")
        added = next(item for item in saved["presets"] if item["id"] == "nai5_same")
        self.assertEqual(added["name"], "YunCao")
        self.assertEqual(added["model"], "nai5")

    async def test_patch_delete_ignores_foreign_ids_and_protects_special_presets(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets/patch"
        self.http.cookies.set("kira_token", self.token)
        self.plugin.repo.save_presets(
            0,
            {
                "presets": [
                    {**preset(name="默认画质", identity="default_style"), "default_only": True},
                    preset(),
                ],
                "fragments": [fragment()],
                "defaults": {"nai4": "default_style"},
            },
        )
        # The WebUI bulk delete sends both kinds in one patch and both kinds'
        # ids to each op, so foreign and already gone ids must be ignored.
        response = await self.http.post(
            path,
            json={
                "revision": self.plugin.repo.presets()["revision"],
                "ops": [
                    {"op": "delete", "kind": "presets", "ids": ["guaji_nai4", "character_one"]},
                    {"op": "delete", "kind": "fragments", "ids": ["guaji_nai4"]},
                ],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        document = self.plugin.repo.presets()
        self.assertEqual([item["id"] for item in document["presets"]], ["default_style"])
        self.assertEqual([item["id"] for item in document["fragments"]], ["character_one"])
        self.assertEqual(document["defaults"]["nai4"], "default_style")
        for target in ("default_style", "builtin-quality-nai4"):
            with self.subTest(target):
                response = await self.http.post(
                    path,
                    json={
                        "revision": document["revision"],
                        "ops": [{"op": "delete", "kind": "presets", "ids": [target]}],
                    },
                )
                self.assertEqual(response.status_code, 422, response.text)
                self.assertEqual(self.plugin.repo.presets(), document)
        response = await self.http.post(
            path,
            json={
                "revision": document["revision"],
                "ops": [{"op": "delete", "kind": "presets", "ids": ["ghost"]}],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)

    async def test_deleting_a_preset_takes_its_preview_with_it(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets/patch"
        self.http.cookies.set("kira_token", self.token)
        repo = self.plugin.repo
        repo.save_presets(
            0,
            {
                "presets": [
                    preset(name="画风甲", identity="alpha"),
                    preset(name="画风乙", identity="beta"),
                ],
                "fragments": [],
                "defaults": {"nai4": "", "nai5": ""},
            },
        )
        for identity in ("alpha", "beta"):
            repo.write(repo.preview_path(identity), PNG)
            repo.write(repo.thumbnail_path(identity), PNG)
            repo.write(repo.preview_screen_path(identity), PNG)
        response = await self.http.post(
            path,
            json={
                "revision": repo.revision(),
                "ops": [{"op": "delete", "kind": "presets", "ids": ["alpha"]}],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertFalse(repo.preview_path("alpha").exists())
        self.assertFalse(repo.thumbnail_path("alpha").exists())
        self.assertFalse(repo.preview_screen_path("alpha").exists())
        # The preset that stayed keeps its picture.
        self.assertTrue(repo.preview_path("beta").is_file())

    async def test_replacing_the_library_takes_the_old_previews_with_it(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets/import"
        self.http.cookies.set("kira_token", self.token)
        repo = self.plugin.repo
        repo.save_presets(
            0,
            {
                "presets": [preset(name="画风甲", identity="alpha")],
                "fragments": [],
                "defaults": {"nai4": "", "nai5": ""},
            },
        )
        repo.write(repo.preview_path("alpha"), PNG)
        response = await self.http.post(
            path,
            json={
                "document": {
                    "presets": [preset(name="只留这条", identity="only")],
                    "fragments": [],
                    "defaults": {"nai4": "", "nai5": ""},
                },
                "replace": True,
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual([item["id"] for item in repo.presets()["presets"]], ["only"])
        self.assertFalse(repo.preview_path("alpha").exists())

    async def test_patch_defaults_merge_and_clear_only_removed_presets(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets/patch"
        self.http.cookies.set("kira_token", self.token)
        self.plugin.repo.save_presets(
            0,
            {
                "presets": [
                    preset(name="画风甲", identity="alpha"),
                    {**preset(name="画风乙", identity="beta"), "model": "nai5"},
                    preset(name="画风丙", identity="gamma"),
                ],
                "fragments": [],
                "defaults": {"nai4": "alpha", "nai5": "beta"},
            },
        )
        response = await self.http.post(
            path,
            json={
                "revision": self.plugin.repo.presets()["revision"],
                "ops": [],
                "defaults": {"nai5": ""},
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        document = self.plugin.repo.presets()
        self.assertEqual(document["defaults"], {"nai4": "alpha", "nai5": ""})
        response = await self.http.post(
            path,
            json={"revision": document["revision"], "ops": [], "defaults": {"nai5": "beta"}},
        )
        self.assertEqual(response.status_code, 200, response.text)
        document = self.plugin.repo.presets()
        self.assertEqual(document["defaults"], {"nai4": "alpha", "nai5": "beta"})
        for bad in ({"nai4": "ghost"}, {"nai9": ""}):
            with self.subTest(bad):
                response = await self.http.post(
                    path,
                    json={"revision": document["revision"], "ops": [], "defaults": bad},
                )
                self.assertEqual(response.status_code, 422, response.text)
                self.assertEqual(self.plugin.repo.presets(), document)
        # Fast mode re-sends the stale default while deleting it: clear, never 422.
        response = await self.http.post(
            path,
            json={
                "revision": document["revision"],
                "ops": [{"op": "delete", "kind": "presets", "ids": ["beta"]}],
                "defaults": {"nai4": "alpha", "nai5": "beta"},
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        document = self.plugin.repo.presets()
        self.assertEqual(document["defaults"], {"nai4": "alpha", "nai5": ""})
        # A dangling default is cleared even when the patch omits defaults entirely.
        response = await self.http.post(
            path,
            json={"revision": document["revision"], "ops": [], "defaults": {"nai4": "gamma"}},
        )
        self.assertEqual(response.status_code, 200, response.text)
        response = await self.http.post(
            path,
            json={
                "revision": response.json()["revision"],
                "ops": [{"op": "delete", "kind": "presets", "ids": ["gamma"]}],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.plugin.repo.presets()["defaults"], {"nai4": "", "nai5": ""})

    async def test_patch_clears_default_when_its_preset_moves_model(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets/patch"
        self.http.cookies.set("kira_token", self.token)
        self.plugin.repo.save_presets(
            0,
            {
                "presets": [preset(name="画风甲", identity="alpha")],
                "fragments": [],
                "defaults": {"nai4": "alpha"},
            },
        )
        document = self.plugin.repo.presets()
        # Fast mode does not clear data.defaults client-side, so the stale
        # default for the old model arrives with the model-changing upsert.
        response = await self.http.post(
            path,
            json={
                "revision": document["revision"],
                "defaults": document["defaults"],
                "ops": [
                    {
                        "op": "upsert",
                        "kind": "presets",
                        "item": {**preset(name="画风甲", identity="alpha"), "model": "nai5"},
                    }
                ],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        saved = self.plugin.repo.presets()
        self.assertEqual(saved["defaults"], {"nai4": "", "nai5": ""})
        self.assertEqual(saved["presets"][0]["model"], "nai5")

    async def test_patch_keeps_builtin_default_until_it_is_replaced(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets/patch"
        self.http.cookies.set("kira_token", self.token)
        self.plugin.repo.save_presets(0, {"presets": [preset()], "fragments": [], "defaults": {}})
        # Builtin quality presets are virtual: only set_default stores their id.
        self.plugin.repo.set_default("nai4", "builtin-quality-nai4")
        revision = self.plugin.repo.presets()["revision"]
        response = await self.http.post(
            path,
            json={
                "revision": revision,
                "ops": [{"op": "favorite", "kind": "presets", "id": "guaji_nai4", "favorite": True}],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        document = self.plugin.repo.presets()
        self.assertEqual(document["defaults"]["nai4"], "builtin-quality-nai4")
        self.assertTrue(document["presets"][0]["favorite"])
        response = await self.http.post(
            path,
            json={
                "revision": document["revision"],
                "ops": [],
                "defaults": {"nai4": "builtin-quality-nai5"},
            },
        )
        # A builtin from the other model is a stale or bogus client value: it is
        # dropped instead of blocking every later save with a 422.
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.plugin.repo.presets()["defaults"]["nai4"], "")
        response = await self.http.post(
            path,
            json={
                "revision": response.json()["revision"],
                "ops": [],
                "defaults": {"nai4": "builtin-quality-nai4"},
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            self.plugin.repo.presets()["defaults"]["nai4"], "builtin-quality-nai4"
        )

    async def test_default_endpoint_rejects_builtin_from_another_model(self):
        self.http.cookies.set("kira_token", self.token)
        plugin = f"/api/plugin/{PLUGIN_ID}"
        self.plugin.repo.save_presets(
            0, {"presets": [preset()], "fragments": [], "defaults": {"nai4": "guaji_nai4"}}
        )
        document = self.plugin.repo.presets()
        response = await self.http.put(
            f"{plugin}/presets/defaults", json={"model": "nai4", "id": "builtin-quality-nai5"}
        )
        self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(self.plugin.repo.presets(), document)
        response = await self.http.put(
            f"{plugin}/presets/defaults", json={"model": "nai4", "id": "builtin-quality-nai4"}
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            self.plugin.repo.presets()["defaults"]["nai4"], "builtin-quality-nai4"
        )

    async def test_patch_rejects_stale_revision_without_side_effects(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets/patch"
        self.http.cookies.set("kira_token", self.token)
        self.plugin.repo.save_presets(0, {"presets": [preset()], "fragments": [], "defaults": {}})
        document = self.plugin.repo.presets()
        response = await self.http.post(
            path,
            json={
                "revision": document["revision"] - 1,
                "ops": [{"op": "favorite", "kind": "presets", "id": "guaji_nai4", "favorite": True}],
            },
        )
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(self.plugin.repo.presets(), document)
        self.assertFalse(self.plugin.repo.presets()["presets"][0]["favorite"])

    async def test_patch_applies_all_ops_in_one_revision_bump(self):
        path = f"/api/plugin/{PLUGIN_ID}/presets/patch"
        self.http.cookies.set("kira_token", self.token)
        self.plugin.repo.save_presets(
            0,
            {
                "presets": [
                    preset(name="一号", identity="p1"),
                    preset(name="二号", identity="p2"),
                ],
                "fragments": [fragment()],
                "defaults": {},
            },
        )
        document = self.plugin.repo.presets()
        response = await self.http.post(
            path,
            json={
                "revision": document["revision"],
                "defaults": {"nai4": "p1"},
                "ops": [
                    {"op": "upsert", "kind": "presets", "item": preset(name="零号", identity="p0")},
                    {"op": "favorite", "kind": "presets", "id": "p1", "favorite": True},
                    {"op": "move", "kind": "fragments", "ids": ["character_one"], "category": "scene"},
                    {"op": "reorder", "kind": "presets", "ids": ["p2", "p1"]},
                ],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["revision"], document["revision"] + 1)
        saved = self.plugin.repo.presets()
        self.assertEqual([item["id"] for item in saved["presets"]], ["p2", "p1", "p0"])
        self.assertTrue(next(item for item in saved["presets"] if item["id"] == "p1")["favorite"])
        self.assertEqual(saved["fragments"][0]["category"], "scene")
        self.assertEqual(saved["defaults"]["nai4"], "p1")


def stored_rows(root):
    """Per-row rowid and payload, so a test can prove exactly what a write touched."""
    connection = sqlite3.connect(Path(root) / "studio.sqlite3")
    try:
        return {
            (kind, identity): (rowid, data)
            for kind, identity, rowid, data in connection.execute(
                "SELECT kind, id, rowid, data FROM preset_rows"
            )
        }
    finally:
        connection.close()


class PlanCStorageTests(unittest.TestCase):
    """Reads and appends that used to materialise the library, verified in SQL."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Repository(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def seed(self):
        presets = [
            preset(name="海边 OCEAN", identity="seaside"),
            {**preset(name="森林小屋", identity="forest"), "favorite": True},
            {**preset(name="共享画风", identity="shared_style"), "shared": True},
            {**preset(name="nai5 画风", identity="nai5_style"), "model": "nai5"},
            {**preset(name="内置默认", identity="builtin_default"), "default_only": True},
            {**preset(name="100% 纯色_测试", identity="wildcard")},
        ]
        fragments = [
            {
                **fragment(category="character", name="青眼角色", identity="blue_eyes"),
                "prompt": "blue eyes, short hair",
            },
            {
                **fragment(category="clothing", name="白衬衣", identity="white_shirt"),
                "prompt": "white shirt, 100% cotton",
            },
            fragment(category="character", name="Blue Eyes", identity="blue_eyes_en"),
            {
                **fragment(
                    category="character", name="通用角色", identity="shared_char", model="nai5"
                ),
                "shared": True,
            },
            fragment(category="scene", name="nai5 场景", identity="nai5_scene", model="nai5"),
            {**fragment(category="item", name="收藏物品", identity="fav_item"), "favorite": True},
        ]
        self.repo.save_presets(
            0,
            {
                "presets": presets,
                "fragments": fragments,
                "defaults": {"nai4": "builtin_default", "nai5": ""},
            },
        )
        return presets, fragments

    def test_empty_library_page_is_a_zero_page(self):
        page = self.repo.page("all", "all", "nai4", [], False, 0, 60)
        self.assertEqual(page["revision"], 0)
        self.assertEqual(page["total"], 0)
        self.assertEqual(
            page["counts"],
            {
                "all": 0,
                "style": 0,
                "character": 0,
                "clothing": 0,
                "scene": 0,
                "action": 0,
                "item": 0,
                "unclassified": 0,
            },
        )
        self.assertFalse(page["has_more"])
        self.assertEqual(page["items"], [])
        self.assertEqual(self.repo.default_entries(), {"revision": 0, "items": []})
        self.assertEqual(self.repo.all_names(), [])

    def test_search_terms_stops_after_a_dozen_words(self):
        from kira_plugin_nai_studio.main import PAGE_TERM_LIMIT, search_terms

        terms = search_terms("，".join(f"词{index}" for index in range(40)))
        self.assertEqual(len(terms), PAGE_TERM_LIMIT)
        self.assertEqual(terms[0], "词0")

    def test_page_matches_the_legacy_payload_for_every_filter(self):
        from kira_plugin_nai_studio.main import (
            page_rows,
            preset_page_payload,
            search_terms,
            search_text,
        )

        self.seed()
        document = self.repo.document()
        rows = page_rows(document)
        texts = [search_text(entry) for _, _, entry in rows]
        cases = [
            ("all", "all", "nai4", "", False),
            ("all", "all", "nai5", "", False),
            ("presets", "all", "nai4", "", False),
            ("presets", "style", "nai4", "", False),
            ("fragments", "all", "nai4", "", False),
            ("all", "clothing", "nai4", "", False),
            ("all", "all", "nai4", "OCEAN", False),
            ("all", "all", "nai4", "100%", False),
            ("all", "all", "nai4", "纯色_", False),
            ("all", "all", "nai4", "", True),
        ]
        for kind, category, model, query, favorites in cases:
            terms = search_terms(query)
            with self.subTest(kind=kind, category=category, model=model, query=query):
                expected = preset_page_payload(
                    rows,
                    texts,
                    model=model,
                    kind=kind,
                    category=category,
                    terms=terms,
                    favorites=favorites,
                    offset=0,
                    limit=50,
                )
                actual = self.repo.page(kind, category, model, terms, favorites, 0, 50)
                self.assertEqual(actual["counts"], expected["counts"])
                self.assertEqual(actual["total"], expected["total"])
                self.assertEqual(actual["has_more"], expected["has_more"])
                self.assertEqual(actual["items"], expected["items"])
        expected = preset_page_payload(
            rows,
            texts,
            model="nai4",
            kind="all",
            category="all",
            terms=(),
            favorites=False,
            offset=2,
            limit=2,
        )
        actual = self.repo.page("all", "all", "nai4", (), False, 2, 2)
        self.assertEqual(actual["items"], expected["items"])
        self.assertEqual(actual["total"], expected["total"])

    def test_page_terms_are_literal_and_default_only_never_appears(self):
        self.seed()
        hits = self.repo.page("all", "all", "nai4", ["%"], False, 0, 50)
        self.assertEqual({item["id"] for item in hits["items"]}, {"wildcard", "white_shirt"})
        one = self.repo.page("all", "all", "nai4", ["纯色_"], False, 0, 50)
        self.assertEqual([item["id"] for item in one["items"]], ["wildcard"])
        everything = self.repo.page("all", "all", "nai4", [], False, 0, 50)
        self.assertEqual(
            [item["id"] for item in everything["items"]],
            ["seaside", "forest", "shared_style", "wildcard", "blue_eyes", "white_shirt",
             "blue_eyes_en", "shared_char", "fav_item"],
        )
        self.assertNotIn("builtin_default", [item["id"] for item in everything["items"]])
        self.assertEqual(
            (everything["counts"]["all"], everything["counts"]["style"]),
            (9, 4),
        )

    def test_entry_and_find_preset_use_id_then_casefold_name(self):
        self.seed()
        entry = self.repo.entry("seaside")
        self.assertEqual(entry["kind"], "presets")
        self.assertEqual(entry["item"]["name"], "海边 OCEAN")
        named = self.repo.entry("blue eyes")
        self.assertEqual(named["kind"], "fragments")
        self.assertEqual(named["item"]["id"], "blue_eyes_en")
        self.assertIsNone(self.repo.entry("ghost"))

        # Ids win over names, and presets win over fragments for the same name.
        document = self.repo.presets()
        self.repo.save_presets(
            document["revision"],
            {
                **document,
                "fragments": [
                    *document["fragments"],
                    fragment(category="scene", name="海边 OCEAN", identity="ocean_fragment"),
                ],
            },
        )
        resolved = self.repo.entry("海边 OCEAN")
        self.assertEqual((resolved["kind"], resolved["item"]["id"]), ("presets", "seaside"))

        self.assertEqual(self.repo.find_preset("nai4", "seaside")["id"], "seaside")
        self.assertEqual(self.repo.find_preset("nai4", "海边 ocean")["id"], "seaside")
        self.assertEqual(self.repo.find_preset("nai5", "shared_style")["id"], "shared_style")
        self.assertIsNone(self.repo.find_preset("nai4", "nai5_style"))
        self.assertIsNone(self.repo.find_preset("nai4", "ghost"))
        self.assertEqual(self.repo.find_preset("nai4", "内置默认")["id"], "builtin_default")
        self.assertTrue(self.repo.has_entry("seaside"))
        self.assertFalse(self.repo.has_entry("seaside", "fragments"))
        self.assertTrue(self.repo.has_entry("white_shirt", "fragments"))

    def test_fragments_resolve_by_id_and_casefold_name_once_in_category_order(self):
        self.seed()
        chosen = self.repo.fragments_for(
            "nai4", ["white_shirt", "BLUE EYES", "青眼角色", "blue_eyes"]
        )
        self.assertEqual(
            [item.id for item in chosen], ["blue_eyes_en", "blue_eyes", "white_shirt"]
        )
        self.assertEqual(self.repo.fragments_for("nai4", None), [])
        self.assertEqual(self.repo.fragments_for("nai4", []), [])
        self.assertEqual(
            [item.id for item in self.repo.fragments_for("nai5", ["通用角色"])],
            ["shared_char"],
        )
        with self.assertRaises(ValueError) as caught:
            self.repo.fragments_for("nai4", ["nai5_scene"])
        self.assertIn("其他模型", str(caught.exception))
        with self.assertRaises(ValueError):
            self.repo.fragments_for("nai4", ["x"] * 17)
        with self.assertRaises(ValueError):
            self.repo.fragments_for("nai4", "白衬衣")

    def test_metadata_helpers_avoid_full_rows(self):
        self.seed()
        names = self.repo.all_names()
        self.assertEqual(
            [name for _, _, name, _, _ in names][:4],
            ["海边 OCEAN", "森林小屋", "共享画风", "nai5 画风"],
        )
        self.assertIn(("fragments", "white_shirt", "白衬衣", "nai4", False), names)
        self.assertEqual(names[0][0], "presets")
        defaults = self.repo.default_entries()
        self.assertEqual([item["id"] for item in defaults["items"]], ["builtin_default"])
        self.assertEqual(defaults["revision"], self.repo.revision())
        rows = self.repo.rows_by_ids("fragments", ["white_shirt", "ghost", "blue_eyes"])
        self.assertEqual([item["id"] for item in rows], ["blue_eyes", "white_shirt"])

    def test_append_entries_is_incremental_and_keeps_existing_rows(self):
        self.seed()
        before = stored_rows(self.tmp.name)
        revision = self.repo.revision()
        incoming = preset_document(
            {
                "presets": [
                    {
                        "id": f"incoming_{index}",
                        "name": f"Appended {index}",
                        "model": "nai4",
                        "artist_prompt": "1::artist:new::,",
                    }
                    for index in range(200)
                ],
                "defaults": {},
            }
        )
        with patch.object(self.repo, "document", side_effect=AssertionError("document")):
            result = self.repo.append_entries(incoming, revision)
        after = stored_rows(self.tmp.name)
        self.assertEqual(result["revision"], revision + 1)
        self.assertEqual((result["presets"], result["fragments"]), (206, 6))
        self.assertEqual(
            set(after) - set(before),
            {("presets", f"incoming_{index}") for index in range(200)},
        )
        for key, value in before.items():
            self.assertEqual(after[key], value, key)
        document = self.repo.document()
        self.assertEqual(
            [item["id"] for item in document["presets"]][-200:],
            [f"incoming_{index}" for index in range(200)],
        )

    def test_append_remaps_duplicate_ids_and_suffixes_names(self):
        self.seed()
        incoming = preset_document(
            {
                "presets": [
                    preset(name="海边 OCEAN", identity="seaside"),
                    preset(name="森林小屋", identity="fresh_style"),
                    preset(name="全新画风", identity="fresh_two"),
                ],
                "defaults": {},
            }
        )
        result = self.repo.append_entries(incoming, self.repo.revision())
        self.assertEqual((result["presets"], result["fragments"]), (9, 6))
        document = self.repo.document()
        appended = document["presets"][-3:]
        self.assertNotIn("seaside", [item["id"] for item in appended])
        self.assertEqual(
            [item["name"] for item in appended],
            ["海边 OCEAN (2)", "森林小屋 (2)", "全新画风"],
        )
        ids = [item["id"] for item in document["presets"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn("seaside", ids)

    def test_append_fills_an_empty_default_only_when_the_library_has_none(self):
        first = preset_document(
            {
                "presets": [preset(name="首个", identity="first")],
                "defaults": {"nai4": "first"},
            }
        )
        result = self.repo.append_entries(first, self.repo.revision())
        self.assertEqual(self.repo.defaults()["nai4"], "first")
        second = preset_document(
            {
                "presets": [preset(name="第二个", identity="second")],
                "defaults": {"nai4": "second"},
            }
        )
        self.repo.append_entries(second, result["revision"])
        self.assertEqual(self.repo.defaults()["nai4"], "first")

    def test_append_rejects_a_library_over_the_size_cap_without_writing(self):
        self.seed()
        before = stored_rows(self.tmp.name)
        revision = self.repo.revision()
        incoming = preset_document(
            {"presets": [preset(name="超额", identity="too_big")], "defaults": {}}
        )
        with patch("kira_plugin_nai_studio.core.repository.MAX_DOCUMENT_BYTES", 64):
            with self.assertRaises(ValueError):
                self.repo.append_entries(incoming, revision)
        self.assertEqual(self.repo.revision(), revision)
        self.assertEqual(stored_rows(self.tmp.name), before)

    def test_forget_previews_removes_the_picture_its_thumbnail_and_screen(self):
        paths = (
            self.repo.preview_path("seaside"),
            self.repo.thumbnail_path("seaside"),
            self.repo.preview_screen_path("seaside"),
        )
        for path in paths:
            self.repo.write(path, PNG)
        self.assertEqual(self.repo.forget_previews(["seaside", ""]), 3)
        for path in paths:
            self.assertFalse(path.exists())

    def test_purge_previews_keeps_the_pictures_live_presets_use(self):
        self.seed()
        live = (
            self.repo.preview_path("seaside"),
            self.repo.preview_screen_path("seaside"),
        )
        orphan = self.repo.root / "previews" / ("a" * 64 + ".png")
        for path in (*live, orphan):
            self.repo.write(path, PNG)
        self.assertEqual(self.repo.purge_orphan_previews(), 1)
        for path in live:
            self.assertTrue(path.is_file())
        self.assertFalse(orphan.exists())

    def test_purge_previews_leaves_a_fresh_orphan_alone(self):
        orphan = self.repo.root / "previews" / ("b" * 64 + ".jpg")
        self.repo.write(orphan, PNG)
        self.assertEqual(self.repo.purge_orphan_previews(min_age=3600), 0)
        self.assertTrue(orphan.exists())

class PlanCPluginTests(unittest.IsolatedAsyncioTestCase):
    """The plugin's paged and chat paths must never load the whole document."""

    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        import core.plugin.manager as module

        self.patcher = patch.object(module, "PLUGIN_CONFIG_DIR", Path(self.tmp.name) / "config")
        self.patcher.start()
        self.data_patcher = patch(
            "core.plugin.plugin_context.get_data_path",
            return_value=Path(self.tmp.name) / "hostdata",
        )
        self.data_patcher.start()
        values = {field.name: None for field in fields(PluginContext) if field.init}
        values["config"] = SimpleNamespace(
            get_config=lambda key, default=None: default, get=lambda key, default=None: default
        )
        ctx = PluginContext(**values)
        self.manager = PluginManager(ctx)
        ctx.plugin_mgr = self.manager
        self.app = FastAPI()
        self.app.state.access_token = "test-access"
        self.manager.set_web_app(self.app)
        self.assertEqual(
            await self.manager.load_plugin_from_dir(ROOT, auto_install=False), PLUGIN_ID
        )
        self.plugin = self.manager.plugin_instances[PLUGIN_ID]
        await self.plugin.worker.close()
        from webui.utils import _access_token_fingerprint, _create_jwt_token

        self.token = _create_jwt_token(
            {"sub": "admin", "tv": _access_token_fingerprint("test-access")}
        )
        self.http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://test"
        )

    async def asyncTearDown(self):
        await self.http.aclose()
        await self.manager.terminate(PLUGIN_ID)
        self.patcher.stop()
        self.data_patcher.stop()
        self.tmp.cleanup()

    def seed(self):
        self.plugin.repo.save_presets(
            0,
            {
                "presets": [preset(), {**preset(name="第二画风", identity="second")}],
                "fragments": [fragment()],
                "defaults": {"nai4": "guaji_nai4"},
            },
        )

    async def test_read_paths_never_build_the_full_document(self):
        self.seed()
        self.http.cookies.set("kira_token", self.token)
        with patch.object(
            self.plugin.repo, "document", side_effect=AssertionError("full document")
        ):
            page = await self.http.get(
                f"/api/plugin/{PLUGIN_ID}/presets/page", params={"kind": "all", "limit": 20}
            )
            self.assertEqual(page.status_code, 200, page.text)
            self.assertEqual(
                [item["id"] for item in page.json()["items"]],
                ["guaji_nai4", "second", "character_one"],
            )
            defaults = await self.http.get(f"/api/plugin/{PLUGIN_ID}/presets/defaults")
            self.assertEqual(defaults.status_code, 200, defaults.text)
            self.assertEqual(defaults.json()["items"], [])
            item = await self.http.get(f"/api/plugin/{PLUGIN_ID}/presets/guaji_nai4")
            self.assertEqual(item.json()["item"]["id"], "guaji_nai4")
            self.assertEqual(
                (
                    await self.http.get(
                        f"/api/plugin/{PLUGIN_ID}/presets/second/thumbnail"
                    )
                ).status_code,
                404,
            )
            self.assertEqual(self.plugin.selected_preset(event(), "nai4").id, "guaji_nai4")
            presets = json.loads(await self.plugin.nai_presets(event(), query="第二"))
            self.assertEqual([entry["id"] for entry in presets["items"]], ["second"])
            self.assertEqual(presets["total"], 1)
            fragments = json.loads(await self.plugin.nai_fragments(event()))
            self.assertEqual([entry["id"] for entry in fragments["items"]], ["character_one"])
            revision = self.plugin.repo.revision()
            response = await self.http.post(
                f"/api/plugin/{PLUGIN_ID}/presets/patch",
                json={
                    "revision": revision,
                    "ops": [
                        {
                            "op": "favorite",
                            "kind": "presets",
                            "id": "second",
                            "favorite": True,
                        }
                    ],
                },
            )
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["revision"], revision + 1)
        self.assertTrue(self.plugin.repo.entry("second")["item"]["favorite"])

    async def test_favourite_patch_rewrites_exactly_one_row(self):
        self.seed()
        self.http.cookies.set("kira_token", self.token)
        before = stored_rows(self.plugin.repo.root)
        revision = self.plugin.repo.revision()
        response = await self.http.post(
            f"/api/plugin/{PLUGIN_ID}/presets/patch",
            json={
                "revision": revision,
                "ops": [
                    {"op": "favorite", "kind": "presets", "id": "second", "favorite": True}
                ],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["revision"], revision + 1)
        after = stored_rows(self.plugin.repo.root)
        changed = {key for key in before if before[key] != after[key]}
        self.assertEqual(changed, {("presets", "second")})

    async def test_import_append_writes_only_the_incoming_rows(self):
        self.seed()
        self.http.cookies.set("kira_token", self.token)
        before = stored_rows(self.plugin.repo.root)
        incoming = {
            "presets": [
                {
                    "id": f"bulk_{index}",
                    "name": f"Bulk {index}",
                    "model": "nai4",
                    "artist_prompt": "1::artist:bulk::,",
                }
                for index in range(200)
            ],
            "defaults": {},
        }
        with patch.object(
            self.plugin.repo, "document", side_effect=AssertionError("full document")
        ):
            response = await self.http.post(
                f"/api/plugin/{PLUGIN_ID}/presets/import", json={"document": incoming}
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            (response.json()["presets"], response.json()["fragments"]), (202, 1)
        )
        after = stored_rows(self.plugin.repo.root)
        self.assertEqual(
            set(after) - set(before),
            {("presets", f"bulk_{index}") for index in range(200)},
        )
        for key, value in before.items():
            self.assertEqual(after[key], value, key)


