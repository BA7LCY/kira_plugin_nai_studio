"""备份服务 v2 段：导出内容、预设合并和待应用数据的行为测试。"""

from __future__ import annotations

import asyncio
import io
import json
import threading
import time
import zipfile

import pytest
from fastapi import HTTPException
from kira_plugin_nai_studio.core.backup_api import BackupAPI
from kira_plugin_nai_studio.core.backup_format import (
    BackupContents,
    BackupLimits,
    connection_record,
    encode_backup_v2,
    settings_snapshot,
)
from kira_plugin_nai_studio.core.backup_repository import BackupSnapshot, ImportOutcome
from kira_plugin_nai_studio.core.backup_service import (
    BackupImportResult,
    BackupService,
    PresetMerge,
)
from kira_plugin_nai_studio.core.invocation import CallerIdentity
from kira_plugin_nai_studio.core.repository import Repository

CALLER = CallerIdentity("chat", "alice", "chat:gm:room")
OWNER = CALLER.owner
SECRET = "sk-secret-value"


def document_of(data: bytes) -> dict:
    """读出备份包里的创建文档，用来断言各段内容。"""
    with zipfile.ZipFile(io.BytesIO(data)) as bundle:
        return json.loads(bundle.read("creation.json"))


def archive_of(document: dict) -> bytes:
    """直接拼一个备份包，便于构造格式层或服务层应当拒绝的坏数据。"""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("creation.json", json.dumps(document, ensure_ascii=False))
    return buffer.getvalue()


class Store:
    """备份存储替身：快照由用例指定，导入调用会被记录下来。"""

    def __init__(
        self, snapshot: BackupSnapshot | None = None, outcome: ImportOutcome | None = None
    ):
        self.snapshot_value = snapshot if snapshot is not None else BackupSnapshot((), ())
        self.outcome = outcome if outcome is not None else ImportOutcome((), ())
        self.imports: list[tuple] = []

    def snapshot(self, owner: str) -> BackupSnapshot:
        self.snapshot_owner = owner
        return self.snapshot_value

    def import_contents(
        self, owner: str, contents: BackupContents, *, write_image
    ) -> ImportOutcome:
        self.imports.append((owner, contents, write_image))
        return self.outcome


class Presets:
    """预设库替身：读写都记录次数，保存返回新修订号和可选提示。"""

    def __init__(self, document: dict | None = None, *, warnings: tuple[str, ...] = ()):
        self.document = (
            document
            if document is not None
            else {"presets": [], "fragments": [], "defaults": {}, "revision": 3}
        )
        self.warnings = warnings
        self.reads = 0
        self.saved: list[dict] = []

    def read(self) -> dict:
        self.reads += 1
        return json.loads(json.dumps(self.document))

    def save(self, document: dict) -> dict:
        self.saved.append(json.loads(json.dumps(document)))
        self.document = json.loads(json.dumps(document))
        return {"revision": document.get("revision", 0) + 1, "warnings": list(self.warnings)}


class Settings:
    """设置端口替身：只允许导出时读，导入时读一次都算越界。"""

    def __init__(self, config: dict):
        self.config = config
        self.reads = 0

    def read(self) -> dict:
        self.reads += 1
        return self.config


def service(store: Store, *, presets=None, settings=None) -> BackupService:
    """按需接线的服务实例；图片校验在无素材用例里不会被调用。"""
    return BackupService(
        store,
        None,
        validate_image=lambda data: None,
        image_dimensions=lambda data: (1, 1),
        presets=presets,
        settings=settings,
    )


def config() -> dict:
    """一份带密钥和代理的完整配置，用于检查导出是否泄密。"""
    connections = [
        {
            "id": "relay",
            "name": "中转站",
            "protocol": "openai",
            "base_url": "https://relay.example/v1",
            "keys": [SECRET],
            "proxy": "http://proxy",
        },
        {
            "id": "official",
            "name": "官方接口",
            "protocol": "novelai",
            "base_url": "",
            "keys": [SECRET],
        },
    ]
    return {
        "connection": {
            "connections": json.dumps(connections, ensure_ascii=False),
            "chain": "[]",
            "timeout": 30,
        },
        "nai4": {"steps": 28},
        "access": {"note": "内部"},
    }


def presets_document() -> dict:
    """当前预设库：一条预设和一条分类预设，编号与名称都等着被导入碰到。"""
    return {
        "presets": [{"id": "keep", "name": "风景", "model": "nai4"}],
        "fragments": [{"id": "frag", "name": "分类", "model": "nai4", "category": "style"}],
        "defaults": {},
        "revision": 7,
    }


def test_default_export_uses_v2_and_leaves_ports_alone():
    """默认只选素材和方案；两个附加端口不该被读取。"""
    store, database, settings = Store(), Presets(presets_document()), Settings(config())
    data = service(store, presets=database, settings=settings).export(CALLER)
    document = document_of(data)
    assert document == {"kind": "nai-studio-creation-backup", "version": 2, "sections": {}}
    assert (database.reads, settings.reads) == (0, 0)


def test_export_all_sections_lists_presets_settings_and_connections():
    """点名所有段时写成 v2，并且设置和连接里都找不到密钥。"""
    store, database, settings = Store(), Presets(presets_document()), Settings(config())
    sections = "assets,recipes,presets,settings,connections"
    document = document_of(
        service(store, presets=database, settings=settings).export(CALLER, sections=sections)
    )
    assert document["version"] == 2
    assert set(document["sections"]) == {"presets", "settings", "connections"}
    rows = document["sections"]["presets"]
    assert [row["kind"] for row in rows] == ["presets", "fragments"]
    assert document["sections"]["settings"]["connection"] == {"chain": "[]", "timeout": 30}
    connections = document["sections"]["connections"]
    assert [row["name"] for row in connections] == ["中转站", "官方接口"]
    assert [row["priority"] for row in connections] == [0, 1]
    assert all(
        set(row) == {"name", "protocol", "address", "priority", "enabled"} for row in connections
    )
    raw = json.dumps(document, ensure_ascii=False)
    assert SECRET not in raw and "keys" not in raw and "proxy" not in raw


def test_export_presets_needs_presets_port():
    """没接预设库时不能导出预设段，提示要能指导用户去掉该段。"""
    with pytest.raises(ValueError, match="预设"):
        service(Store()).export(CALLER, sections=("presets",))


def test_export_settings_or_connections_need_settings_port():
    """设置与连接共用设置端口，缺端口时两段都明确拒绝。"""
    for sections in (("settings",), ("connections",)):
        with pytest.raises(ValueError, match="设置端口"):
            service(Store()).export(CALLER, sections=sections)


def test_export_unknown_section_is_rejected():
    """拼错段名时报出具体段名，避免悄悄少导出内容。"""
    with pytest.raises(ValueError, match="gallrey"):
        service(Store()).export(CALLER, sections="assets,gallrey")


def test_export_recipes_without_assets_is_rejected():
    """方案引用的原图不能省略，因此方案必须连同素材一起导出。"""
    with pytest.raises(ValueError, match="素材"):
        service(Store()).export(CALLER, sections=("recipes",))


def test_basic_v2_import_reports_asset_and_recipe_counts():
    store = Store()
    data = encode_backup_v2(OWNER, BackupContents((), ()), limits=BackupLimits())
    result = service(store).import_archive(CALLER, data)
    assert isinstance(result, ImportOutcome)
    assert set(result.record()) == {"assets", "recipes", "asset_ids", "recipe_ids"}
    assert result.record() == {"assets": 0, "recipes": 0, "asset_ids": {}, "recipe_ids": {}}
    assert len(store.imports) == 1


def test_v2_import_merges_presets_skipping_identical_and_renaming_clashes():
    """同编号同名跳过；编号或同类名称被占用时改名导入，绝不覆盖已有条目。"""
    store, database = Store(), Presets(presets_document(), warnings=("预设库已整理",))
    incoming = (
        {"id": "keep", "name": "风景", "model": "nai4", "kind": "presets"},
        {"id": "other", "name": "风景", "model": "nai4", "kind": "presets"},
        {"id": "frag", "name": "动物", "model": "nai5", "kind": "presets"},
        {"id": "fresh", "name": "分类", "model": "nai4", "kind": "fragments"},
    )
    data = encode_backup_v2(OWNER, BackupContents((), (), incoming), limits=BackupLimits())
    result = service(store, presets=database).import_archive(CALLER, data)
    assert isinstance(result, BackupImportResult)
    assert (result.presets.added, result.presets.skipped, result.presets.renamed) == (3, 1, 3)
    joined = "\n".join(result.presets.warnings)
    assert "已跳过" in joined and "风景 (2)" in joined
    assert "编号已被占用" in joined and "分类 (2)" in joined
    assert "预设库已整理" in joined
    saved = database.saved[0]
    assert [row["name"] for row in saved["presets"]] == ["风景", "风景 (2)", "动物"]
    assert [row["name"] for row in saved["fragments"]] == ["分类", "分类 (2)"]
    # 编号在预设与分类预设之间全局唯一，名称只在同类内判重。
    identities = [row["id"] for row in saved["presets"] + saved["fragments"]]
    assert identities[0] == "keep" and "frag" in identities and len(set(identities)) == 5
    assert saved["revision"] == 7
    record = result.record()
    assert record["version"] == 2
    assert record["presets"]["added"] == 3 and record["presets"]["warnings"]
    assert record["pending_settings"] is None and record["pending_connections"] == []
    assert len(store.imports) == 1


def test_v2_import_returns_pending_settings_without_applying_them():
    """设置与连接只交回调用方，服务不读配置也不写预设。"""
    store, database, settings = Store(), Presets(presets_document()), Settings(config())
    settings_section = {"connection": {"chain": "[]", "timeout": 30}, "nai4": {"steps": 28}}
    connections = (
        connection_record(
            {"name": "中转站", "protocol": "openai", "base_url": "https://relay.example/v1"},
            priority=1,
        ),
    )
    data = encode_backup_v2(
        OWNER, BackupContents((), (), (), settings_section, connections), limits=BackupLimits()
    )
    result = service(store, presets=database, settings=settings).import_archive(CALLER, data)
    assert isinstance(result, BackupImportResult)
    record = result.record()
    assert record["pending_settings"] == settings_section
    assert record["pending_connections"] == [dict(connections[0])]
    assert record["presets"] == PresetMerge().record()
    assert (settings.reads, database.reads, database.saved) == (0, 0, [])
    assert len(store.imports) == 1


def test_v2_import_rejects_secret_connection_fields_before_writing():
    """连接段带密钥时整包拒绝，素材与方案一条都不会写。"""
    store = Store()
    document = {
        "kind": "nai-studio-creation-backup",
        "version": 2,
        "sections": {
            "connections": [
                {
                    "name": "中转站",
                    "protocol": "openai",
                    "address": "https://relay.example/v1",
                    "priority": 0,
                    "enabled": True,
                    "keys": [SECRET],
                }
            ]
        },
    }
    with pytest.raises(ValueError, match="密钥"):
        service(store).import_archive(CALLER, archive_of(document))
    assert store.imports == []


def test_v2_import_rejects_secret_setting_fields_before_writing():
    """设置段带密钥字段时同样整包拒绝，不产生部分导入。"""
    store, database = Store(), Presets(presets_document())
    document = {
        "kind": "nai-studio-creation-backup",
        "version": 2,
        "sections": {"settings": {"nai4": {"api_key": SECRET}}},
    }
    with pytest.raises(ValueError, match="密钥"):
        service(store, presets=database).import_archive(CALLER, archive_of(document))
    assert store.imports == [] and database.saved == []


def test_v2_import_with_presets_needs_presets_port():
    """备份里有预设但没接预设库时，在写任何数据之前就拒绝。"""
    store = Store()
    incoming = ({"id": "only", "name": "新预设", "kind": "presets"},)
    data = encode_backup_v2(OWNER, BackupContents((), (), incoming), limits=BackupLimits())
    with pytest.raises(ValueError, match="预设库"):
        service(store).import_archive(CALLER, data)
    assert store.imports == []


def test_v2_archive_without_extra_sections_keeps_four_keys():
    """v2 包若没带额外段，结果仍是四键，界面无需区分两种结构。"""
    data = encode_backup_v2(OWNER, BackupContents((), ()), limits=BackupLimits())
    result = service(Store()).import_archive(CALLER, data)
    assert isinstance(result, ImportOutcome)
    assert set(result.record()) == {"assets", "recipes", "asset_ids", "recipe_ids"}


def test_info_reports_version_two_and_section_labels():
    """接口自检升到 v2，并说明每段内容，旧限制键保持不变。"""
    api = BackupAPI(service(Store()), lambda: CALLER)
    info = asyncio.run(api.info())
    assert info["version"] == 2
    assert set(info["sections"]) == {"assets", "recipes", "presets", "settings", "connections"}
    assert info["default_sections"] == ["assets", "recipes"]
    assert info["mode"] == "append"
    assert info["archive_bytes"] == 128 * 1048576


def test_api_export_passes_requested_sections():
    """接口把查询里的段交给服务，未知段直接回 422。"""
    api = BackupAPI(service(Store(), presets=Presets(presets_document())), lambda: CALLER)
    async def download():
        response = await api.export("presets")
        assert response.media_type == "application/zip"
        messages = []

        async def send(message):
            messages.append(message)

        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, None, send)
        data = b"".join(message.get("body", b"") for message in messages)
        assert response.source.closed
        assert int(response.headers["content-length"]) == len(data)
        return data

    document = document_of(asyncio.run(download()))
    assert document["version"] == 2 and set(document["sections"]) == {"presets"}
    with pytest.raises(HTTPException) as caught:
        asyncio.run(api.export("gallrey"))
    assert caught.value.status_code == 422
    assert "gallrey" in caught.value.detail
    with pytest.raises(HTTPException) as missing:
        asyncio.run(api.export("gallery"))
    assert missing.value.status_code == 422
    assert "可信后台端口" in missing.value.detail


def test_api_treats_v2_result_as_committed_after_cancel():
    """导入已提交时请求被取消，也要交出 v2 结果而不是当作未提交。"""
    result = BackupImportResult(ImportOutcome((), ()))
    started = threading.Event()

    def work():
        started.set()
        time.sleep(0.05)
        return result

    async def scenario():
        task = asyncio.create_task(BackupAPI.invoke(work, accepted_import=True))
        await asyncio.to_thread(started.wait, 2)
        task.cancel()
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(scenario()) is result


class RepositoryPresets:
    """按建议接线把仓库的预设文档包成备份服务要的端口。"""

    def __init__(self, repo):
        self.repo = repo

    def read(self) -> dict:
        return self.repo.presets()

    def save(self, document: dict) -> dict:
        return self.repo.save_presets(int(document.get("revision", 0)), document)


def test_service_merges_presets_through_repository_port(tmp_path):
    """真实预设库端口：按修订号保存，合并后的条目再读回可见。"""
    repo = Repository(tmp_path)
    repo.replace_presets(
        {
            "presets": [{"id": "keep", "name": "风景", "model": "nai4"}],
            "fragments": [],
            "defaults": {},
        }
    )
    store = Store()
    incoming = (
        {"id": "keep", "name": "风景", "model": "nai4", "kind": "presets"},
        {"id": "new", "name": "新预设", "model": "nai4", "kind": "presets"},
    )
    data = encode_backup_v2(OWNER, BackupContents((), (), incoming), limits=BackupLimits())
    result = service(store, presets=RepositoryPresets(repo)).import_archive(CALLER, data)
    assert (result.presets.added, result.presets.skipped) == (1, 1)
    document = repo.presets()
    assert [(row["id"], row["name"]) for row in document["presets"]] == [
        ("keep", "风景"),
        ("new", "新预设"),
    ]


def test_stale_preset_revision_stops_the_merge_before_writing(tmp_path):
    """读文档后预设库被别的窗口改过时，按修订号拒绝保存，素材与方案也不写。"""
    repo = Repository(tmp_path)
    repo.replace_presets({"presets": [], "fragments": [], "defaults": {}})

    class RacingPresets(RepositoryPresets):
        def read(self):
            document = self.repo.presets()
            self.repo.replace_presets({"presets": [], "fragments": [], "defaults": {}})
            return document

    store = Store()
    incoming = ({"id": "fresh", "name": "新预设", "kind": "presets"},)
    data = encode_backup_v2(OWNER, BackupContents((), (), incoming), limits=BackupLimits())
    with pytest.raises(ValueError, match="其他窗口已更新预设"):
        service(store, presets=RacingPresets(repo)).import_archive(CALLER, data)
    assert store.imports == [] and repo.presets()["presets"] == []


class Upload:
    """导入接口只用请求的 stream()，替身按一块给出整包。"""

    def __init__(self, data: bytes):
        self.data = data

    async def stream(self):
        yield self.data


def test_api_applies_pending_settings_after_commit():
    """接口在导入提交后把待应用设置交给插件层，并把应用结果带回来。"""
    snapshot = settings_snapshot(config())
    data = encode_backup_v2(OWNER, BackupContents((), (), (), snapshot, ()), limits=BackupLimits())
    api = BackupAPI(service(Store(), settings=Settings(config())), lambda: CALLER)
    seen = []

    async def apply(result):
        seen.append(result)
        return {"settings": "applied", "connections": 2}

    record = asyncio.run(api.import_archive(Upload(data), apply_pending=apply))
    assert record["assets"] == 0 and record["recipes"] == 0
    assert record["version"] == 2 and record["pending_settings"] == snapshot
    assert record["applied"] == {"settings": "applied", "connections": 2}
    assert seen[0].pending_settings == snapshot


def test_api_reports_pending_failure_without_losing_the_commit():
    """应用设置时的冲突只作为提示返回，素材与方案仍算已提交。"""
    snapshot = settings_snapshot(config())
    data = encode_backup_v2(OWNER, BackupContents((), (), (), snapshot, ()), limits=BackupLimits())
    api = BackupAPI(service(Store(), settings=Settings(config())), lambda: CALLER)

    async def apply(result):
        raise HTTPException(409, "配置已被其他窗口修改，备份设置未应用")

    record = asyncio.run(api.import_archive(Upload(data), apply_pending=apply))
    assert record["assets"] == 0 and record["version"] == 2
    assert record["applied"]["applied"] is False
    assert "其他窗口" in record["applied"]["message"]
