"""v2 创作备份：限制路径、条目及解压大小，不携带连接密钥。"""

from __future__ import annotations

import io
import json
import re
import stat
import zipfile
import zlib
from contextlib import nullcontext
from dataclasses import dataclass
from urllib.parse import urlsplit

from .assets import MAX_ASSET_BYTES, ImageAsset, asset_record, valid_owner
from .backup_blobs import BackupBlob, BlobStage, blob_digest, owned_digest
from .domain import MAX_DOCUMENT_BYTES
from .gallery_backup import GalleryImage
from .recipes import CreationRecipe, recipe_from_record, recipe_record

BACKUP_KIND = "nai-studio-creation-backup"
DOCUMENT_NAME = "creation.json"
VERSION_V2 = 2
# v2 只认识这些段；空段可以省略，未知段一律拒绝。
BACKUP_SECTIONS = ("assets", "recipes", "presets", "settings", "connections", "gallery")
CONNECTION_FIELDS = ("name", "protocol", "address", "priority", "enabled")
CONNECTION_PROTOCOLS = ("openai", "novelai", "native")
MAX_CONNECTION_NAME = 40
PRESET_ID = re.compile(r"[A-Za-z0-9_-]{1,80}")
# 连接字段名里只要出现这些词，就视为想塞密钥或代理认证。
_CONNECTION_SECRET_MARKERS = (
    "key", "token", "secret", "auth", "password", "passwd",
    "credential", "cookie", "bearer", "signature", "proxy",
)
# 设置字段名做完整归一化后匹配，避免把 author 这类普通词当成 auth。
_SETTING_SECRET_NAMES = frozenset({
    "apikey", "accesskey", "privatekey", "key", "keys", "token", "accesstoken",
    "refreshtoken", "secret", "clientsecret", "authorization", "auth", "bearer",
    "password", "passwd", "credential", "credentials", "cookie", "proxy",
    "proxypassword", "proxyauthorization",
})
_SETTING_SECRET_SUFFIXES = (
    "key", "keys", "token", "secret", "password", "passwd",
    "credential", "credentials", "cookie", "authorization",
)
_MAX_SETTINGS_DEPTH = 16


@dataclass(frozen=True, slots=True)
class BackupLimits:
    archive_bytes: int = 128 * 1024 * 1024
    total_bytes: int = 256 * 1024 * 1024
    document_bytes: int = MAX_DOCUMENT_BYTES
    entries: int = 2048
    compression_ratio: int = 100
    section_items: int = 5000

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in (
            self.archive_bytes, self.total_bytes, self.document_bytes, self.entries,
            self.compression_ratio, self.section_items,
        )):
            raise ValueError("备份容量和条目限制应为正整数")


@dataclass(frozen=True, slots=True)
class BackupContents:
    assets: tuple[tuple[ImageAsset, bytes | BackupBlob], ...]
    recipes: tuple[CreationRecipe, ...]
    # 备份里的可选段；不接这些端口的部署导出时留空值。
    presets: tuple[dict[str, object], ...] = ()
    settings: dict[str, object] | None = None
    connections: tuple[dict[str, object], ...] = ()
    gallery: tuple[tuple[GalleryImage, bytes | BackupBlob], ...] = ()

    def __post_init__(self):
        # 调用方常直接传列表；统一收敛成元组，解码结果才能和原值相等。
        if isinstance(self.presets, list):
            object.__setattr__(self, "presets", tuple(self.presets))
        if isinstance(self.connections, list):
            object.__setattr__(self, "connections", tuple(self.connections))
        if isinstance(self.gallery, list):
            object.__setattr__(self, "gallery", tuple(self.gallery))


def _secret_field(name: str) -> bool:
    folded = re.sub(r"[^a-z0-9]", "", name.lower())
    return any(marker in folded for marker in _CONNECTION_SECRET_MARKERS)


def _secret_setting(name: str) -> bool:
    folded = re.sub(r"[^a-z0-9]", "", name.lower())
    return folded in _SETTING_SECRET_NAMES or folded.endswith(_SETTING_SECRET_SUFFIXES)


def _http_url(value: str) -> bool:
    if any(character.isspace() for character in value):
        return False
    parsed = urlsplit(value)
    return (
        parsed.scheme in {"http", "https"}
        and bool(parsed.hostname)
        and not parsed.username
        and not parsed.password
        and not parsed.query
        and not parsed.fragment
    )


def _preset_records(value, limits: BackupLimits) -> tuple[dict[str, object], ...]:
    if not isinstance(value, (tuple, list)):
        raise ValueError("备份预设需为列表")
    if len(value) > limits.section_items:
        raise ValueError("备份段 presets 超过数量上限")
    result, identities = [], set()
    for record in value:
        if not isinstance(record, dict):
            raise ValueError("备份预设记录需为对象")
        identity = record.get("id")
        if identity is not None:
            if not isinstance(identity, str) or not PRESET_ID.fullmatch(identity):
                raise ValueError("备份预设编号无效")
            if identity in identities:
                raise ValueError("备份预设编号重复")
            identities.add(identity)
        result.append(record)
    return tuple(result)


def _connection_payload(value) -> bool:
    """判断连接配置里是否还留着密钥；空字符串和空数组算安全。"""
    if isinstance(value, str):
        text = value.strip()
        if text in {"", "[]", "null"}:
            return False
        try:
            parsed = json.loads(text)
        except ValueError:
            return True
        return bool(parsed)
    if isinstance(value, (list, tuple, dict)):
        return bool(value)
    return value is not None


def _check_settings_secrets(settings: dict) -> None:
    stack = [(settings, None, 0)]
    while stack:
        node, parent, depth = stack.pop()
        if depth > _MAX_SETTINGS_DEPTH:
            raise ValueError("备份设置层级过深")
        if isinstance(node, dict):
            for key, item in node.items():
                if not isinstance(key, str) or _secret_setting(key):
                    raise ValueError("备份设置不能包含密钥或认证字段")
                if key == "connections" and _connection_payload(item):
                    raise ValueError("备份设置不能包含连接密钥")
                stack.append((item, key, depth + 1))
        elif isinstance(node, (list, tuple)):
            for item in node:
                stack.append((item, parent, depth + 1))


def _settings_record(value, limits: BackupLimits) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("备份设置需为对象")
    if len(value) > limits.section_items:
        raise ValueError("备份段 settings 超过数量上限")
    _check_settings_secrets(value)
    return value


def _connection_records(value, limits: BackupLimits) -> tuple[dict[str, object], ...]:
    if not isinstance(value, (tuple, list)):
        raise ValueError("备份连接清单需为列表")
    if len(value) > limits.section_items:
        raise ValueError("备份段 connections 超过数量上限")
    return tuple(_connection_record(record) for record in value)


def _connection_record(record) -> dict[str, object]:
    if not isinstance(record, dict):
        raise ValueError("备份连接记录需为对象")
    for name in record:
        if not isinstance(name, str):
            raise ValueError("备份连接信息含未知字段")
        if _secret_field(name):
            raise ValueError("备份连接信息不能包含密钥或认证字段")
    unknown = sorted(name for name in record if name not in CONNECTION_FIELDS)
    if unknown:
        raise ValueError("备份连接信息含未知字段")
    missing = [name for name in CONNECTION_FIELDS if name not in record]
    if missing:
        raise ValueError("备份连接信息缺少名称、协议、地址、优先级或启用状态")
    name = record["name"]
    if not isinstance(name, str) or not name.strip() or len(name) > MAX_CONNECTION_NAME:
        raise ValueError("备份连接名称应为 1-40 字符")
    protocol = record["protocol"]
    if not isinstance(protocol, str) or protocol not in CONNECTION_PROTOCOLS:
        raise ValueError("备份连接的协议类型无效")
    address = record["address"]
    if not isinstance(address, str) or len(address) > 2048 or (address and not _http_url(address)):
        raise ValueError("备份连接地址应为 http 或 https 网址")
    if protocol == "novelai" and address:
        raise ValueError("备份连接的官方接口不应填写地址")
    if type(record["priority"]) is not int or record["priority"] < 0:
        raise ValueError("备份连接的优先级应为非负整数")
    if type(record["enabled"]) is not bool:
        raise ValueError("备份连接的启用状态应为布尔值")
    return record


def _validate_extra_sections(contents: BackupContents, limits: BackupLimits) -> None:
    if (not isinstance(contents.presets, (tuple, list))
            or not isinstance(contents.connections, (tuple, list))
            or not (contents.settings is None or isinstance(contents.settings, dict))):
        raise ValueError("备份记录无效")
    _preset_records(contents.presets, limits)
    if contents.settings is not None:
        _settings_record(contents.settings, limits)
    _connection_records(contents.connections, limits)


def connection_record(entry: dict, *, priority: int = 0, enabled: bool | None = None) -> dict:
    """把运行时连接条目收敛成不含密钥的展示记录。

    只保留名称、协议、地址、优先级和启用状态；keys、proxy 以及其它运行时
    字段全部丢弃，调用方即使传入完整配置也不会把密钥写进备份。
    """
    if not isinstance(entry, dict):
        raise ValueError("备份连接记录需为对象")
    name = entry.get("name") or entry.get("id") or ""
    address = entry.get("base_url") or entry.get("address") or ""
    record = {
        "name": str(name).strip(),
        "protocol": str(entry.get("protocol") or "").strip().lower(),
        "address": str(address).strip(),
        "priority": priority,
        "enabled": bool(entry.get("enabled", True)) if enabled is None else enabled,
    }
    return _connection_record(record)


def settings_snapshot(config: dict) -> dict:
    """返回去掉连接密钥的设置副本，供 v2 备份使用。

    连接密钥保存在 connection.connections 的 JSON 文本里；这里直接移除该
    字段，其余设置原样保留。连接清单请用 connection_record 单独构造。
    """
    if not isinstance(config, dict):
        raise ValueError("备份设置需为对象")
    try:
        result = json.loads(json.dumps(config, ensure_ascii=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("备份设置需为 JSON 对象") from exc
    connection = result.get("connection")
    if isinstance(connection, dict):
        connection.pop("connections", None)
    # 执行地址、工作流和脚本只属于原部署，不进可移植备份。
    result.pop("ai_upscale", None)
    return result


def validate_contents(owner: str, contents: BackupContents, limits: BackupLimits) -> None:
    valid_owner(owner)
    if not isinstance(contents, BackupContents) or not isinstance(contents.assets, tuple) or not isinstance(contents.recipes, tuple):
        raise ValueError("备份记录无效")
    if not isinstance(contents.gallery, tuple):
        raise ValueError("备份图库记录无效")
    if len(contents.assets) + len(contents.recipes) + len(contents.gallery) > limits.entries - 1:
        raise ValueError("备份记录超过条目限制")
    identities, recipe_ids, images, hashes = set(), set(), {}, {}
    for item in contents.assets:
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError("备份素材记录无效")
        asset, data = item
        if not isinstance(asset, ImageAsset) or asset.owner != owner or asset.id in identities:
            raise ValueError("备份素材归属或编号无效")
        if not isinstance(data, (bytes, BackupBlob)) or len(data) != asset.byte_size:
            raise ValueError("备份原图大小或摘要不一致")
        if id(data) not in hashes:
            hashes[id(data)] = (
                blob_digest(data),
                owned_digest(owner, data),
            )
        digest, image_reference = hashes[id(data)]
        if digest != asset.image_digest:
            raise ValueError("备份原图大小或摘要不一致")
        if asset.image_reference != image_reference:
            raise ValueError("备份原图归属不一致")
        identities.add(asset.id)
        images[asset.image_digest] = len(data)
    gallery_ids = set()
    for item in contents.gallery:
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError("备份图库记录无效")
        record, data = item
        if not isinstance(record, GalleryImage) or record.id in gallery_ids:
            raise ValueError("备份图库编号无效或重复")
        GalleryImage.from_record(record.record())
        if not isinstance(data, (bytes, BackupBlob)) or len(data) != record.byte_size:
            raise ValueError("备份图库原图大小不一致")
        digest = hashes[id(data)][0] if id(data) in hashes else blob_digest(data)
        if digest != record.image_digest:
            raise ValueError("备份图库原图摘要不一致")
        gallery_ids.add(record.id)
        images[digest] = len(data)
    if len(contents.gallery) > limits.section_items:
        raise ValueError("备份段 gallery 超过数量上限")
    if sum(images.values()) > limits.total_bytes:
        raise ValueError("备份原图总大小超过限制")
    for recipe in contents.recipes:
        if not isinstance(recipe, CreationRecipe) or recipe.owner != owner or recipe.id in recipe_ids:
            raise ValueError("备份方案归属或编号无效")
        if not set(recipe.inputs.identities) <= identities:
            raise ValueError("备份缺少方案使用的素材")
        recipe_ids.add(recipe.id)
    _validate_extra_sections(contents, limits)


def encode_backup_v2(owner: str, contents: BackupContents, *, limits: BackupLimits = BackupLimits(), output=None):
    """构建 v2 备份；空段省略，连接段必须已去掉密钥。"""
    validate_contents(owner, contents, limits)
    for name, count in (("assets", len(contents.assets)), ("recipes", len(contents.recipes))):
        if count > limits.section_items:
            raise ValueError(f"备份段 {name} 超过数量上限")
    images, assets = {}, []
    for asset, data in contents.assets:
        path = f"images/{asset.image_digest}.bin"
        images[path] = data
        assets.append({**asset_record(asset), "image_digest": asset.image_digest, "blob": path})
    sections = {}
    if assets:
        sections["assets"] = assets
    recipes = [recipe_record(recipe) for recipe in contents.recipes]
    if recipes:
        sections["recipes"] = recipes
    if contents.presets:
        sections["presets"] = list(contents.presets)
    if contents.settings is not None:
        sections["settings"] = contents.settings
    if contents.connections:
        sections["connections"] = list(contents.connections)
    if contents.gallery:
        records = []
        for record, data in contents.gallery:
            path = f"images/{record.image_digest}.bin"
            images[path] = data
            records.append({**record.record(), "blob": path})
        sections["gallery"] = records
    document = {"kind": BACKUP_KIND, "version": VERSION_V2, "sections": sections}
    return _encode_archive(document, images, limits, output=output)


def _encode_archive(document: dict, images: dict, limits: BackupLimits, *, output=None):
    text = json.dumps(document, ensure_ascii=False, sort_keys=True).encode("utf-8")
    if len(text) > limits.document_bytes or len(text) + sum(map(len, images.values())) > limits.total_bytes:
        raise ValueError("备份文档或总大小超过限制")
    with (io.BytesIO() if output is None else nullcontext(output)) as target:
        # 原件已压缩；保持成员顺序、固定时间和 ZIP_STORED。
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED) as archive:
            for path, data in [(DOCUMENT_NAME, text), *sorted(images.items())]:
                info = zipfile.ZipInfo(path, (1980, 1, 1, 0, 0, 0))
                if isinstance(data, BackupBlob):
                    info.file_size = len(data)
                    with archive.open(info, "w") as entry:
                        for chunk in data.chunks():
                            entry.write(chunk)
                else:
                    archive.writestr(info, data)
                if target.tell() > limits.archive_bytes:
                    raise ValueError("备份压缩包超过大小限制")
        size = target.tell()
        if size > limits.archive_bytes:
            raise ValueError("备份压缩包超过大小限制")
        return target.getvalue() if output is None else size


def _json_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("备份文档含重复字段")
        value[key] = item
    return value


def _invalid_number(value):
    raise ValueError("备份文档含非有限数值")


def _read(archive, entry, maximum):
    if entry.file_size > maximum:
        raise ValueError("备份条目超过大小限制")
    with archive.open(entry) as source:
        data = source.read(maximum + 1)
    if len(data) > maximum or len(data) != entry.file_size:
        raise ValueError("备份条目大小不一致")
    return data


def decode_backup(owner: str, data: bytes, *, limits: BackupLimits = BackupLimits()) -> BackupContents:
    """读取 v2 创作备份。"""
    valid_owner(owner)
    if not isinstance(data, bytes) or not data or len(data) > limits.archive_bytes:
        raise ValueError("备份压缩包为空或超过大小限制")
    with io.BytesIO(data) as source:
        return _decode_archive(owner, source, limits)


def decode_backup_file(owner, source, staging, *, limits: BackupLimits = BackupLimits()) -> BackupContents:
    """从有界的临时归档读取，将解压的原图分块暂存。两个文件由调用方关闭。"""
    valid_owner(owner)
    if not 1 <= source.seek(0, io.SEEK_END) <= limits.archive_bytes:
        raise ValueError("备份压缩包为空或超过大小限制")
    source.seek(0)
    return _decode_archive(owner, source, limits, stage=BlobStage(staging, owner))


def _decode_archive(owner, source, limits, *, stage=None):
    try:
        return _decode(owner, source, limits, stage=stage)
    except (zipfile.BadZipFile, zlib.error, UnicodeError, RuntimeError, EOFError, OSError, RecursionError, TypeError, OverflowError) as exc:
        raise ValueError("备份压缩包或文档已损坏") from exc


def _decode(owner, source, limits, *, stage=None):
    with zipfile.ZipFile(source) as archive:
        entries = archive.infolist()
        if len(entries) > limits.entries:
            raise ValueError("备份条目数量超过限制")
        by_name, total = {}, 0
        for entry in entries:
            name = entry.filename
            if (entry.orig_filename != name or name in by_name or entry.is_dir() or entry.flag_bits & 1
                    or entry.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
                    or not (name == DOCUMENT_NAME or re.fullmatch(r"images/[0-9a-f]{64}.bin", name))):
                raise ValueError("备份条目路径、类型或重复编号无效")
            mode = stat.S_IFMT(entry.external_attr >> 16)
            if mode not in {0, stat.S_IFREG}:
                raise ValueError("备份不能包含链接或特殊文件")
            if entry.file_size > max(1, entry.compress_size) * limits.compression_ratio:
                raise ValueError("备份条目解压比例超过限制")
            total += entry.file_size
            if total > limits.total_bytes:
                raise ValueError("备份解压总大小超过限制")
            by_name[name] = entry
        if DOCUMENT_NAME not in by_name:
            raise ValueError("备份缺少创作文档")
        raw = json.loads(_read(archive, by_name[DOCUMENT_NAME], limits.document_bytes),
                         object_pairs_hook=_json_object, parse_constant=_invalid_number)
        if (not isinstance(raw, dict) or raw.get("kind") != BACKUP_KIND
                or type(raw.get("version")) is not int or raw["version"] != VERSION_V2):
            raise ValueError("备份格式版本不受支持，仅能导入 v2 创作备份")
        return _decode_v2(owner, raw, archive, by_name, limits, stage=stage)


def _read_image_blob(archive, entry, stage):
    if stage is None:
        return _read(archive, entry, MAX_ASSET_BYTES)
    with archive.open(entry) as source:
        return stage.capture(source, entry.file_size)


def _decode_records(owner, raw_assets, raw_recipes, archive, by_name, limits, gallery=(), *, stage=None):
    if not isinstance(raw_assets, list) or not isinstance(raw_recipes, list):
        raise ValueError("备份记录需为列表")
    if len(raw_assets) + len(raw_recipes) + len(gallery) > limits.entries - 1:
        raise ValueError("备份记录超过条目限制")
    assets, expected, blobs = [], {DOCUMENT_NAME}, {}
    expected.update(f"images/{record.image_digest}.bin" for record in gallery)
    allowed = set(ImageAsset.__dataclass_fields__) - {"owner", "image_reference"}
    for record in raw_assets:
        if not isinstance(record, dict) or set(record) - allowed - {"blob"}:
            raise ValueError("备份素材含未知字段")
        metadata = dict(record)
        path = metadata.pop("blob", None)
        digest = metadata.get("image_digest")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest) or path != f"images/{digest}.bin":
            raise ValueError("备份素材路径或摘要无效")
        if path not in by_name:
            raise ValueError("备份缺少素材原图")
        if path not in blobs:
            blobs[path] = _read_image_blob(archive, by_name[path], stage)
        image = blobs[path]
        asset = ImageAsset(owner=owner, image_reference=owned_digest(owner, image), **metadata)
        assets.append((asset, image))
        expected.add(path)
    if set(by_name) != expected:
        raise ValueError("备份含未声明的文件")
    recipes = tuple(recipe_from_record(owner, record) for record in raw_recipes)
    return tuple(assets), recipes


def _list_section(sections, name, limits):
    if name not in sections:
        return []
    value = sections[name]
    if not isinstance(value, list):
        raise ValueError(f"备份段 {name} 需为列表")
    if len(value) > limits.section_items:
        raise ValueError(f"备份段 {name} 超过数量上限")
    return value


def _settings_section(sections, limits):
    if "settings" not in sections:
        return None
    return _settings_record(sections["settings"], limits)


def _gallery_declarations(records, by_name) -> tuple[GalleryImage, ...]:
    result, identities = [], set()
    for raw in records:
        if not isinstance(raw, dict):
            raise ValueError("备份图库记录需为对象")
        metadata = dict(raw)
        path = metadata.pop("blob", None)
        record = GalleryImage.from_record(metadata)
        if record.id in identities:
            raise ValueError("备份图库编号重复")
        if path != f"images/{record.image_digest}.bin" or path not in by_name:
            raise ValueError("备份图库路径无效或缺少原图")
        identities.add(record.id)
        result.append(record)
    return tuple(result)


def _decode_v2(owner, raw, archive, by_name, limits, *, stage=None):
    if set(raw) - {"kind", "version", "sections"}:
        raise ValueError("备份文档顶层字段无效")
    if "sections" not in raw:
        raise ValueError("备份文档缺少 sections 段列表")
    sections = raw["sections"]
    if not isinstance(sections, dict):
        raise ValueError("备份文档的 sections 需为对象")
    unknown = [name for name in sections if not isinstance(name, str) or name not in BACKUP_SECTIONS]
    if unknown:
        raise ValueError(f"备份包含未知段：{unknown[0]}")
    raw_assets = _list_section(sections, "assets", limits)
    raw_recipes = _list_section(sections, "recipes", limits)
    raw_presets = _list_section(sections, "presets", limits)
    raw_connections = _list_section(sections, "connections", limits)
    declarations = _gallery_declarations(_list_section(sections, "gallery", limits), by_name)
    settings = _settings_section(sections, limits)
    assets, recipes = _decode_records(owner, raw_assets, raw_recipes, archive, by_name, limits, declarations, stage=stage)
    blobs = {asset.image_digest: data for asset, data in assets}
    gallery = []
    for record in declarations:
        if record.image_digest not in blobs:
            path = f"images/{record.image_digest}.bin"
            blobs[record.image_digest] = _read_image_blob(archive, by_name[path], stage)
        gallery.append((record, blobs[record.image_digest]))
    presets = _preset_records(raw_presets, limits)
    connections = _connection_records(raw_connections, limits)
    contents = BackupContents(assets, recipes, presets, settings, connections, tuple(gallery))
    validate_contents(owner, contents, limits)
    return contents
