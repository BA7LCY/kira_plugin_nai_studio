"""v2 备份的往返、旧版拒绝和去密钥边界。"""

import hashlib
import io
import json
import zipfile

import pytest
from kira_plugin_nai_studio.core.assets import ImageAsset
from kira_plugin_nai_studio.core.backup_format import (
    BACKUP_KIND,
    DOCUMENT_NAME,
    BackupContents,
    BackupLimits,
    connection_record,
    decode_backup,
    decode_backup_file,
    encode_backup_v2,
    settings_snapshot,
)
from kira_plugin_nai_studio.core.domain import ImageRequest
from kira_plugin_nai_studio.core.recipes import CreationRecipe, RecipeInputs

OWNER = "owner-1"
IMAGE = b"v2-image-bytes"


def picture(**changes):
    values = {
        "id": "picture",
        "owner": OWNER,
        "name": "示例图片",
        "image_reference": hashlib.sha256(OWNER.encode() + IMAGE).hexdigest(),
        "image_digest": hashlib.sha256(IMAGE).hexdigest(),
        "byte_size": len(IMAGE),
        "width": 3,
        "height": 4,
    }
    values.update(changes)
    return ImageAsset(**values)


def plan(asset_id="picture"):
    return CreationRecipe(
        "plan", OWNER, "方案", ImageRequest("nai4c", "a tree"), RecipeInputs(image=asset_id)
    )


def preset():
    return {"id": "preset-1", "name": "我的预设", "model": "nai4c"}


def settings():
    return {"generation": {"steps": 28}, "connection": {"chain": "[]", "timeout": 30}}


def connection():
    return connection_record(
        {
            "id": "conn-1",
            "name": "主力线路",
            "protocol": "openai",
            "base_url": "https://api.example.com/v1",
            "keys": ["sk-not-exported"],
            "proxy": "http://127.0.0.1:7890",
        },
        priority=1,
    )


def contents():
    asset = picture()
    return BackupContents(
        ((asset, IMAGE),), (plan(asset.id),), (preset(),), settings(), (connection(),)
    )


def entries(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return {item.filename: archive.read(item) for item in archive.infolist()}


def read_document(data):
    return json.loads(entries(data)[DOCUMENT_NAME])


def repack(data, change):
    items = entries(data)
    document = json.loads(items[DOCUMENT_NAME])
    change(document)
    items[DOCUMENT_NAME] = json.dumps(document, ensure_ascii=False).encode()
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        for name, value in items.items():
            archive.writestr(name, value)
    return output.getvalue()


def test_v2_round_trip_keeps_every_section():
    source = contents()
    archive = encode_backup_v2(OWNER, source)
    document = read_document(archive)
    assert document["version"] == 2
    assert set(document["sections"]) == {"assets", "recipes", "presets", "settings", "connections"}
    assert document["sections"]["connections"] == [connection()]
    text = entries(archive)[DOCUMENT_NAME].decode()
    assert "sk-not-exported" not in text
    assert '"keys"' not in text and '"proxy"' not in text
    assert decode_backup(OWNER, archive) == source


def test_v1_archive_is_rejected_before_reading_image_blobs():
    asset = picture()
    current = encode_backup_v2(OWNER, BackupContents(((asset, IMAGE),), (plan(asset.id),)))

    def make_v1(document):
        document.update(document.pop("sections"))
        document["version"] = 1

    legacy = repack(current, make_v1)
    with pytest.raises(ValueError, match="仅能导入 v2"):
        decode_backup(OWNER, legacy)
    with io.BytesIO(legacy) as source, io.BytesIO() as stage:
        with pytest.raises(ValueError, match="仅能导入 v2"):
            decode_backup_file(OWNER, source, stage)
        assert not stage.getvalue()


def test_v2_unknown_section_is_rejected():
    data = repack(
        encode_backup_v2(OWNER, contents()),
        lambda document: document["sections"].update(fragments=[]),
    )
    with pytest.raises(ValueError, match="未知段"):
        decode_backup(OWNER, data)


def test_v2_section_item_limit_is_enforced():
    small = BackupLimits(section_items=1)
    too_many = BackupContents((), (), (preset(), {"id": "preset-2"}))
    with pytest.raises(ValueError, match="上限"):
        encode_backup_v2(OWNER, too_many, limits=small)
    data = repack(
        encode_backup_v2(OWNER, contents()),
        lambda document: document["sections"].update(presets=[preset(), {"id": "preset-2"}]),
    )
    with pytest.raises(ValueError, match="上限"):
        decode_backup(OWNER, data, limits=small)
    with pytest.raises(ValueError, match="正整数"):
        BackupLimits(section_items=0)


@pytest.mark.parametrize(
    "field", ["api_key", "access_token", "Authorization", "proxy_password", "apiKey"]
)
def test_v2_connections_reject_secret_fields(field):
    entry = {**connection(), field: "sk-not-exported"}
    with pytest.raises(ValueError, match="密钥"):
        encode_backup_v2(OWNER, BackupContents((), (), (), None, (entry,)))
    data = repack(
        encode_backup_v2(OWNER, contents()),
        lambda document: document["sections"]["connections"][0].update({field: "sk-not-exported"}),
    )
    with pytest.raises(ValueError, match="密钥"):
        decode_backup(OWNER, data)


def test_v2_requires_sections_object():
    archive = encode_backup_v2(OWNER, contents())
    with pytest.raises(ValueError, match="sections"):
        decode_backup(OWNER, repack(archive, lambda document: document.pop("sections")))
    with pytest.raises(ValueError, match="sections"):
        decode_backup(OWNER, repack(archive, lambda document: document.update(sections=[])))


@pytest.mark.parametrize("version", [0, 3, "2", True, 2.0])
def test_v2_rejects_other_versions(version):
    data = repack(
        encode_backup_v2(OWNER, contents()),
        lambda document: document.update(version=version),
    )
    with pytest.raises(ValueError, match="版本"):
        decode_backup(OWNER, data)


def test_v2_empty_sections_can_be_omitted():
    archive = encode_backup_v2(OWNER, BackupContents((), ()))
    assert read_document(archive) == {"kind": BACKUP_KIND, "version": 2, "sections": {}}
    decoded = decode_backup(OWNER, archive)
    assert decoded.assets == () and decoded.recipes == ()
    assert decoded.presets == () and decoded.settings is None and decoded.connections == ()
    explicit = repack(
        archive,
        lambda document: document["sections"].update(
            assets=[], recipes=[], presets=[], connections=[]
        ),
    )
    assert decode_backup(OWNER, explicit).assets == ()


@pytest.mark.parametrize(
    "value",
    [
        {"api_key": "sk-not-exported"},
        {"nested": {"token": "sk-not-exported"}},
        {"connection": {"connections": '[{"keys": ["sk-not-exported"]}]'}},
    ],
)
def test_v2_settings_reject_credentials(value):
    with pytest.raises(ValueError, match="密钥"):
        encode_backup_v2(OWNER, BackupContents((), (), (), value, ()))
    data = repack(
        encode_backup_v2(OWNER, contents()),
        lambda document: document["sections"].update(settings=value),
    )
    with pytest.raises(ValueError, match="密钥"):
        decode_backup(OWNER, data)


def test_v2_preset_ids_must_be_unique():
    with pytest.raises(ValueError, match="重复"):
        encode_backup_v2(OWNER, BackupContents((), (), (preset(), preset())))


def test_connection_record_drops_runtime_credentials():
    record = connection_record(
        {
            "id": "conn-1",
            "name": " 主力线路 ",
            "protocol": "OpenAI",
            "base_url": "https://api.example.com/v1",
            "keys": ["sk-not-exported"],
            "proxy": "http://127.0.0.1:7890",
            "stream": True,
            "cost_limit": False,
        },
        priority=2,
        enabled=False,
    )
    assert record == {
        "name": "主力线路",
        "protocol": "openai",
        "address": "https://api.example.com/v1",
        "priority": 2,
        "enabled": False,
    }


def test_settings_snapshot_removes_connection_keys():
    snapshot = settings_snapshot(
        {
            "generation": {"steps": 20},
            "connection": {"connections": '[{"keys": ["sk-not-exported"]}]', "chain": "[]"},
        }
    )
    assert "connections" not in snapshot["connection"]
    assert snapshot["connection"]["chain"] == "[]"
    encode_backup_v2(OWNER, BackupContents((), (), (), snapshot, ()))


def test_v2_manifest_stays_strict():
    asset = picture()
    archive = encode_backup_v2(OWNER, BackupContents(((asset, IMAGE),), ()))
    with pytest.raises(ValueError, match="顶层字段"):
        decode_backup(OWNER, repack(archive, lambda document: document.update(owner="mallory")))
    with pytest.raises(ValueError, match="顶层字段"):
        decode_backup(OWNER, repack(archive, lambda document: document.update(config={})))
    assert decode_backup(OWNER, archive).recipes == ()
