"""v2 备份服务：通过注入端口备份素材、方案、预设、设置、连接和图库。

服务不落盘设置与连接：导入时把这两段作为待应用数据交回调用方，由插件主人
决定保存时机。预设则通过 presets 端口合并：同名跳过、编号或名称冲突改名，
绝不覆盖已有条目。
"""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from .asset_service import AssetImages, validate_original_image
from .assets import MAX_ASSET_BYTES, ImageAsset
from .backup_blobs import BackupBlob, BlobStage, blob_digest, owned_digest, read_blob
from .backup_format import (
    BACKUP_SECTIONS,
    PRESET_ID,
    BackupContents,
    BackupLimits,
    connection_record,
    decode_backup,
    decode_backup_file,
    decode_backup_file_stream,
    encode_backup_v2,
    encode_backup_v2_stream,
    settings_snapshot,
)
from .backup_repository import BackupSnapshot, ImportOutcome
from .domain import MODELS
from .gallery_backup import GalleryImage, GalleryPort
from .invocation import CallerIdentity
from .recipes import CreationRecipe

# 不指定段时，仅导出素材和方案。
DEFAULT_SECTIONS = ("assets", "recipes")
PRESET_KINDS = ("presets", "fragments")
MAX_NAME_LENGTH = 120
NAME_FALLBACK = "未命名"
MAX_SUFFIX = 10000


class BackupStore(Protocol):
    def snapshot(self, owner: str) -> BackupSnapshot: ...

    def import_contents(self, owner: str, contents: BackupContents, *,
                        write_image: Callable[..., str], restore_gallery: Callable | None = None) -> ImportOutcome: ...


class PresetsPort(Protocol):
    """预设库端口：读出整份文档，保存服务合并好的文档。"""

    def read(self) -> dict:
        """返回含 presets、fragments、defaults 和 revision 的文档副本。"""

    def save(self, document: dict) -> dict:
        """保存完整文档；返回结果里的 warnings 会汇总给调用方。"""


class SettingsPort(Protocol):
    """设置端口：只在导出时提供当前配置，导入的数据一律交回调用方。"""

    def read(self) -> dict:
        """返回当前完整配置，连接列表按设置里保存的 JSON 文本原样给出。"""


@dataclass(frozen=True, slots=True)
class PresetMerge:
    """一次预设合并的结果：新增、跳过、改名数量和给用户看的提示。"""

    added: int = 0
    skipped: int = 0
    renamed: int = 0
    warnings: tuple[str, ...] = ()

    def record(self) -> dict:
        return {"added": self.added, "skipped": self.skipped, "renamed": self.renamed,
                "warnings": list(self.warnings)}


@dataclass(frozen=True, slots=True)
class BackupImportResult:
    """附加段的导入结果，含预设合并摘要和待应用数据。"""

    outcome: ImportOutcome
    presets: PresetMerge = PresetMerge()
    pending_settings: dict | None = None
    pending_connections: tuple[dict, ...] = ()

    def __post_init__(self):
        # 调用方常直接传列表；统一收敛成元组，结果才能反复读取。
        if isinstance(self.pending_connections, list):
            object.__setattr__(self, "pending_connections", tuple(self.pending_connections))

    def record(self) -> dict:
        settings = None if self.pending_settings is None else dict(self.pending_settings)
        return {**self.outcome.record(), "version": 2, "presets": self.presets.record(),
                "pending_settings": settings,
                "pending_connections": [dict(item) for item in self.pending_connections]}


class BackupService:
    """导出和导入共用真实调用者及图片校验，已有图片不覆盖。

    presets 与 settings 端口都可缺省：缺省时导出只带素材与方案，导入只接受
    素材与方案两段。需要这些段时才接线。
    """

    streams_export = True

    def __init__(self, store: BackupStore, images: AssetImages, *, validate_image: Callable[[bytes], object],
                 image_dimensions: Callable[[bytes], tuple[int, int]], limits: BackupLimits = BackupLimits(),
                 presets: PresetsPort | None = None, settings: SettingsPort | None = None,
                 identity_factory: Callable[[], str] | None = None,
                 gallery: GalleryPort | None = None, gallery_actor: Callable[[], CallerIdentity] | None = None):
        self.store = store
        self.images = images
        self.validate_image = validate_image
        self.image_dimensions = image_dimensions
        self.limits = limits
        # 端口缺省时对应段不可导出；导入遇到该段会直接拒绝，不会写一半数据。
        self.presets = presets
        self.settings = settings
        self.identity_factory = identity_factory or (lambda: uuid.uuid4().hex)
        self.gallery = gallery
        self.gallery_actor = gallery_actor

    @staticmethod
    def _owner(caller):
        if not isinstance(caller, CallerIdentity):
            raise ValueError("备份调用者来源无效")
        return caller.owner

    @staticmethod
    def sections(values: str | Sequence[str] | None) -> tuple[str, ...]:
        """把段参数整理成去重后的列表；空值表示沿用默认的素材与方案。"""
        if values is None:
            return DEFAULT_SECTIONS
        if isinstance(values, str):
            items = [part for chunk in values.split(",") for part in chunk.split()]
        elif isinstance(values, (tuple, list)):
            items = [str(part).strip() for part in values if str(part).strip()]
        else:
            raise ValueError("备份段参数需为字符串或列表")
        selected = tuple(dict.fromkeys(items))
        if not selected:
            return DEFAULT_SECTIONS
        unknown = [name for name in selected if name not in BACKUP_SECTIONS]
        if unknown:
            raise ValueError(f"备份段 {unknown[0]} 无效，可选：{'、'.join(BACKUP_SECTIONS)}")
        return selected

    def _validate(self, asset: ImageAsset | GalleryImage, data: bytes | BackupBlob, checked: dict, *, raw=None) -> None:
        if not isinstance(data, (bytes, BackupBlob)) or len(data) != asset.byte_size:
            raise ValueError("备份原图大小或摘要不一致")
        key = id(data), asset.image_digest
        if key not in checked:
            if blob_digest(data) != asset.image_digest:
                raise ValueError("备份原图大小或摘要不一致")
            raw = read_blob(data) if raw is None else raw
            validate_original_image(raw, self.validate_image)
            checked[key] = self.image_dimensions(raw)
        if checked[key] != (asset.width, asset.height):
            raise ValueError("备份原图尺寸不一致")

    def _config(self) -> dict:
        """导出设置或连接时读取当前配置；没有端口就明确拒绝。"""
        if self.settings is None:
            raise ValueError("导出设置或连接需要接入设置端口，未接入时请去掉这两段")
        config = self.settings.read()
        if not isinstance(config, dict):
            raise ValueError("备份设置需为对象")
        return config

    def _preset_entries(self) -> tuple[dict, ...]:
        """把预设文档平铺成带 kind 的条目，数据格式由备份格式层校验。"""
        if self.presets is None:
            raise ValueError("导出预设需要接入预设库，未接入时请去掉预设段")
        export = getattr(self.presets, "export_entries", None)
        if callable(export):
            return export()
        document = self.presets.read()
        if not isinstance(document, dict):
            raise ValueError("预设库返回了无效文档")
        entries = []
        for kind in PRESET_KINDS:
            rows = document.get(kind) or ()
            if not isinstance(rows, (list, tuple)):
                raise ValueError("预设库返回了无效文档")
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError("预设库返回了无效文档")
                entries.append({**row, "kind": kind})
        return tuple(entries)

    @staticmethod
    def _connections(config: dict) -> tuple[dict, ...]:
        """按设置里的顺序生成去密钥连接记录，密钥与代理一律不导出。"""
        section = config.get("connection")
        raw = section.get("connections") if isinstance(section, dict) else None
        if raw is None or raw == "":
            return ()
        if isinstance(raw, str):
            try:
                raw = json.loads(raw) if raw.strip() else []
            except ValueError as exc:
                raise ValueError("备份里的连接列表不是有效 JSON") from exc
        if isinstance(raw, dict) or not isinstance(raw, list):
            raise ValueError("备份里的连接列表需为数组")
        return tuple(connection_record(entry, priority=index) for index, entry in enumerate(raw))

    def _require_gallery(self, caller: CallerIdentity) -> GalleryPort:
        if self.gallery is None or self.gallery_actor is None:
            raise ValueError("图库备份需要可信后台端口，尚未接入")
        trusted = self.gallery_actor()
        if not isinstance(trusted, CallerIdentity) or trusted != caller:
            raise ValueError("图库备份只允许当前可信后台账号操作")
        return self.gallery

    def gallery_available(self, caller: CallerIdentity) -> bool:
        try:
            self._require_gallery(caller)
        except ValueError:
            return False
        return True

    def _gallery_contents(self, caller, images, checked, stage, limits=None) -> tuple[tuple[GalleryImage, BackupBlob], ...]:
        limits = self.limits if limits is None else limits
        gallery = self._require_gallery(caller)
        maximum = min(limits.section_items, limits.entries - 1)
        indexes = gallery.gallery_snapshot(maximum=maximum, document_bytes=limits.document_bytes)
        if not isinstance(indexes, tuple) or len(indexes) > maximum:
            raise ValueError("图库备份返回了无效快照")
        result, total = [], sum(len(data) for data in images.values())
        for index in indexes:
            if not isinstance(index, dict):
                raise ValueError("图库备份索引无效")
            path = gallery.image_path(index.get("id"))
            try:
                before = path.stat()
                with path.open("rb") as source:
                    raw = source.read(MAX_ASSET_BYTES + 1)
                after = path.stat()
            except OSError as exc:
                raise ValueError("图库原件已丢失或无法读取，请重新导出") from exc
            if (before.st_mtime_ns, before.st_size, before.st_ino) != (after.st_mtime_ns, after.st_size, after.st_ino):
                raise ValueError("图库原件正在改变，请重新导出")
            if not raw or len(raw) > MAX_ASSET_BYTES:
                raise ValueError("图库原件大小超过限制")
            digest = hashlib.sha256(raw).hexdigest()
            if digest not in images:
                total += len(raw)
                if total > limits.total_bytes:
                    raise ValueError("图库原件总大小超过备份限制")
                images[digest] = stage.add(raw)
            elif not images[digest].matches(raw):
                raise ValueError("图库原件摘要冲突")
            data = images[digest]
            key = id(data), digest
            if key not in checked:
                validate_original_image(raw, self.validate_image)
                checked[key] = self.image_dimensions(raw)
            record = GalleryImage.from_index(index, raw, checked[key])
            del raw
            self._validate(record, data, checked)
            if gallery.gallery_index(record.id) != index:
                raise ValueError("图库索引正在改变，请重新导出")
            result.append((record, data))
        self._require_gallery(caller)
        return tuple(result)

    def _can_stream_export(self, sections) -> bool:
        wanted = set(self.sections(sections))
        if "recipes" in wanted and "assets" not in wanted:
            return False
        if wanted & {"assets", "recipes"}:
            if not (callable(getattr(self.store, "iter_assets", None)) and callable(getattr(self.store, "iter_recipes", None))):
                return False
        if "presets" in wanted and not callable(getattr(self.presets, "iter_export_entries", None)):
            return False
        if "gallery" in wanted and not callable(getattr(self.gallery, "iter_gallery_snapshot", None)):
            return False
        return True

    def _iter_preset_entries(self):
        if self.presets is None:
            raise ValueError("备份包含预设，请先接入预设库再导出")
        export = getattr(self.presets, "iter_export_entries", None)
        if callable(export):
            yield from export()
        else:
            yield from self._preset_entries()

    def _export_stream(self, caller, owner, output, stage, sections, limits):
        """Write a v2 archive from row iterators without retaining the whole backup."""
        wanted = set(self.sections(sections))
        if "gallery" in wanted:
            self._require_gallery(caller)
        if "recipes" in wanted and "assets" not in wanted:
            raise ValueError("导出方案时要同时导出素材，方案引用的原图不能省略")
        checked, images = {}, {}
        total = 0

        def assets():
            nonlocal total
            if "assets" not in wanted:
                return
            for asset in self.store.iter_assets(owner):
                if not isinstance(asset, ImageAsset) or asset.owner != owner:
                    raise ValueError("备份素材归属不一致")
                if asset.image_digest not in images:
                    total += asset.byte_size
                    if total > limits.total_bytes:
                        raise ValueError("备份原图总大小超过限制")
                    try:
                        with self.images.reference_path(asset.image_reference).open("rb") as source:
                            raw = source.read(MAX_ASSET_BYTES + 1)
                    except OSError as exc:
                        raise ValueError("备份素材原图已丢失或无法读取") from exc
                    if len(raw) != asset.byte_size:
                        raise ValueError("备份原图大小或摘要不一致")
                    blob = stage.add(raw)
                    self._validate(asset, blob, checked, raw=raw)
                    images[asset.image_digest] = blob
                    del raw
                data = images[asset.image_digest]
                self._validate(asset, data, checked)
                yield asset, data

        def recipes():
            if "recipes" not in wanted:
                return
            for recipe in self.store.iter_recipes(owner):
                if not isinstance(recipe, CreationRecipe) or recipe.owner != owner:
                    raise ValueError("备份方案归属不一致")
                yield recipe

        def gallery():
            nonlocal total
            if "gallery" not in wanted:
                return
            port = self._require_gallery(caller)
            maximum = min(limits.section_items, limits.entries - 1)
            for index in port.iter_gallery_snapshot(maximum=maximum, document_bytes=limits.document_bytes):
                if not isinstance(index, dict):
                    raise ValueError("图库备份索引无效")
                path = port.image_path(index.get("id"))
                try:
                    before = path.stat()
                    with path.open("rb") as source:
                        raw = source.read(MAX_ASSET_BYTES + 1)
                    after = path.stat()
                except OSError as exc:
                    raise ValueError("图库原件已丢失或无法读取，请重新导出") from exc
                if (before.st_mtime_ns, before.st_size, before.st_ino) != (after.st_mtime_ns, after.st_size, after.st_ino):
                    raise ValueError("图库原件正在改变，请重新导出")
                if not raw or len(raw) > MAX_ASSET_BYTES:
                    raise ValueError("图库原件大小超过限制")
                digest = hashlib.sha256(raw).hexdigest()
                if digest not in images:
                    total += len(raw)
                    if total > limits.total_bytes:
                        raise ValueError("图库原件总大小超过备份限制")
                    images[digest] = stage.add(raw)
                elif not images[digest].matches(raw):
                    raise ValueError("图库原件摘要冲突")
                data = images[digest]
                key = id(data), digest
                if key not in checked:
                    validate_original_image(raw, self.validate_image)
                    checked[key] = self.image_dimensions(raw)
                record = GalleryImage.from_index(index, raw, checked[key])
                del raw
                self._validate(record, data, checked)
                if port.gallery_index(record.id) != index:
                    raise ValueError("图库索引正在改变，请重新导出")
                yield record, data

        presets = self._iter_preset_entries() if "presets" in wanted else ()
        settings = None
        connections: tuple[dict, ...] = ()
        if wanted & {"settings", "connections"}:
            config = self._config()
            if "settings" in wanted:
                settings = settings_snapshot(config)
            if "connections" in wanted:
                connections = self._connections(config)
        return encode_backup_v2_stream(owner, assets=assets(), recipes=recipes(), presets=presets,
                                       settings=settings, connections=connections, gallery=gallery(),
                                       limits=limits, output=output)

    def export(self, caller: CallerIdentity, *, sections: str | Sequence[str] | None = None) -> bytes:
        """按需导出指定段；导出文件始终是当前的 v2 格式。"""
        with io.BytesIO() as output:
            self.export_to(caller, output, sections=sections)
            return output.getvalue()

    def export_to(self, caller: CallerIdentity, output, *, sections: str | Sequence[str] | None = None,
                  limits: BackupLimits | None = None, stream: bool = False) -> int:
        """将验证后的原件写入可定位的输出，避免为 HTTP 构造整份 ZIP 字节。

        旧调用默认仍走快照校验；大文件传输入口显式要求流式导出。
        """
        owner = self._owner(caller)
        limits = self.limits if limits is None else limits
        with tempfile.TemporaryFile() as staging:
            stage = BlobStage(staging, owner)
            if stream and self._can_stream_export(sections):
                return self._export_stream(caller, owner, output, stage, sections, limits)
            return self._export(caller, owner, output, stage, sections, limits)

    def _export(self, caller, owner, output, stage, sections, limits=None):
        limits = self.limits if limits is None else limits
        wanted = set(self.sections(sections))
        if "gallery" in wanted:
            self._require_gallery(caller)
        if "recipes" in wanted and "assets" not in wanted:
            raise ValueError("导出方案时要同时导出素材，方案引用的原图不能省略")
        snapshot = self.store.snapshot(owner) if wanted & {"assets", "recipes"} else BackupSnapshot((), ())
        if (not isinstance(snapshot, BackupSnapshot) or not isinstance(snapshot.assets, tuple)
                or not isinstance(snapshot.recipes, tuple)):
            raise ValueError("备份存储返回了无效快照")
        if wanted & {"assets", "recipes"} and len(snapshot.assets) + len(snapshot.recipes) > limits.entries - 1:
            raise ValueError("备份记录超过条目限制")
        if "recipes" in wanted and any(not isinstance(recipe, CreationRecipe) or recipe.owner != owner
                                       for recipe in snapshot.recipes):
            raise ValueError("备份方案归属不一致")
        assets, images, checked, total = [], {}, {}, 0
        for asset in snapshot.assets if "assets" in wanted else ():
            if not isinstance(asset, ImageAsset) or asset.owner != owner:
                raise ValueError("备份素材归属不一致")
            if asset.image_digest not in images:
                total += asset.byte_size
                if total > limits.total_bytes:
                    raise ValueError("备份原图总大小超过限制")
                try:
                    with self.images.reference_path(asset.image_reference).open("rb") as source:
                        raw = source.read(MAX_ASSET_BYTES + 1)
                except OSError as exc:
                    raise ValueError("备份素材原图已丢失或无法读取") from exc
                if len(raw) != asset.byte_size:
                    raise ValueError("备份原图大小或摘要不一致")
                blob = stage.add(raw)
                self._validate(asset, blob, checked, raw=raw)
                images[asset.image_digest] = blob
                del raw
            data = images[asset.image_digest]
            self._validate(asset, data, checked)
            assets.append((asset, data))
        recipes = tuple(snapshot.recipes) if "recipes" in wanted else ()
        presets = self._preset_entries() if "presets" in wanted else ()
        settings = None
        connections: tuple[dict, ...] = ()
        if wanted & {"settings", "connections"}:
            config = self._config()
            if "settings" in wanted:
                settings = settings_snapshot(config)
            if "connections" in wanted:
                connections = self._connections(config)
        gallery = self._gallery_contents(caller, images, checked, stage, limits) if "gallery" in wanted else ()
        contents = BackupContents(tuple(assets), recipes, presets, settings, connections, gallery)
        return encode_backup_v2(owner, contents, limits=limits, output=output)

    def _write_image(self, owner, data, *, transaction=None):
        identity = owned_digest(owner, data)
        try:
            with self.images.reference_path(identity).open("rb") as source:
                existing = source.read(MAX_ASSET_BYTES + 1)
        except FileNotFoundError:
            # 复用导入事务；实际写入失败直接报告，不换参数重试。
            return self.images.reference(owner, data, transaction=transaction)
        except OSError as exc:
            raise ValueError("已有图片无法读取，导入已取消") from exc
        if existing != data:
            raise ValueError("已有图片内容异常，导入不会覆盖")
        return identity

    @staticmethod
    def _name_index(rows) -> dict:
        index: dict[str, list[tuple[str, bool]]] = {}
        for row in rows:
            folded = str(row.get("name", "")).strip().casefold()
            index.setdefault(folded, []).append(
                (str(row.get("model", "nai4")), bool(row.get("shared"))))
        return index

    @staticmethod
    def _scope(entry: dict) -> tuple[str, ...]:
        return tuple(MODELS) if entry.get("shared") else (str(entry.get("model", "nai4")),)

    @classmethod
    def _name_taken(cls, index: dict, folded: str, scopes: tuple[str, ...]) -> bool:
        """同名是否已占用该条目的可见范围；共享条目对所有模型都算占用。"""
        return any(shared or model in scopes for model, shared in index.get(folded, ()))

    @classmethod
    def _free_name(cls, index: dict, entry: dict) -> str:
        """给条目一个可见范围内不重名的名称，冲突时照旧加数字后缀。"""
        base = str(entry.get("name", "")).strip() or NAME_FALLBACK
        scopes = cls._scope(entry)
        candidate, suffix = base, 2
        while cls._name_taken(index, candidate.casefold(), scopes) and suffix <= MAX_SUFFIX:
            ending = f" ({suffix})"
            candidate = base[:MAX_NAME_LENGTH - len(ending)] + ending
            suffix += 1
        index.setdefault(candidate.casefold(), []).append(
            (str(entry.get("model", "nai4")), bool(entry.get("shared"))))
        return candidate

    def _identity(self, identities: set) -> str:
        """生成一个不与现有条目重复的预设编号。"""
        for _ in range(64):
            identity = str(self.identity_factory() or "")
            if PRESET_ID.fullmatch(identity) and identity not in identities:
                return identity
        raise ValueError("预设编号生成失败，请重新导入")

    @staticmethod
    def _existing(rows: dict, identity) -> tuple[str, dict] | None:
        if not isinstance(identity, str) or not identity:
            return None
        for kind in PRESET_KINDS:
            for row in rows[kind]:
                if row.get("id") == identity:
                    return kind, row
        return None

    def _merged(self, document: dict, records) -> tuple[dict, PresetMerge]:
        """把备份里的预设并入当前文档：同编号同名跳过，其余冲突改名。"""
        rows: dict[str, list[dict]] = {}
        for kind in PRESET_KINDS:
            values = document.get(kind) or ()
            if not isinstance(values, (list, tuple)) or any(not isinstance(row, dict) for row in values):
                raise ValueError("预设库返回了无效文档")
            rows[kind] = [dict(row) for row in values]
        identities = {row.get("id") for values in rows.values() for row in values}
        indexed = {kind: self._name_index(values) for kind, values in rows.items()}
        added = skipped = renamed = 0
        warnings: list[str] = []
        for record in records:
            kind = record.get("kind", "presets")
            if kind not in PRESET_KINDS:
                raise ValueError("备份预设类型无效")
            entry = {key: value for key, value in record.items() if key != "kind"}
            name = str(entry.get("name", "")).strip() or NAME_FALLBACK
            entry["name"] = name
            changed = False
            existing = self._existing(rows, entry.get("id"))
            if existing is not None:
                same_kind = existing[0] == kind
                same_name = str(existing[1].get("name", "")).strip().casefold() == name.casefold()
                if same_kind and same_name:
                    skipped += 1
                    warnings.append(f"预设“{name}”已存在，已跳过")
                    continue
                entry["id"] = self._identity(identities)
                changed = True
                warnings.append(f"预设“{name}”的编号已被占用，导入时改用新编号")
            if not PRESET_ID.fullmatch(str(entry.get("id", ""))):
                entry["id"] = self._identity(identities)
                changed = True
            chosen = self._free_name(indexed[kind], entry)
            if chosen.casefold() != name.casefold():
                changed = True
                warnings.append(f"预设“{name}”重名，导入为“{chosen}”")
            if changed:
                renamed += 1
            entry["name"] = chosen
            identities.add(entry["id"])
            rows[kind].append(entry)
            added += 1
        return {**document, "presets": rows["presets"], "fragments": rows["fragments"]}, PresetMerge(
            added, skipped, renamed, tuple(warnings))

    @staticmethod
    def _save_warnings(saved) -> tuple[str, ...]:
        """保存端既可能返回带 warnings 的结果，也可能只回一个提示列表。"""
        values = saved.get("warnings") if isinstance(saved, dict) else saved
        if not isinstance(values, (list, tuple)):
            return ()
        return tuple(str(item).strip() for item in values if str(item).strip())

    def _merge_presets(self, records) -> PresetMerge:
        """读出当前预设文档并合并保存；全部跳过时不产生无意义的写入。"""
        if self.presets is None:
            raise ValueError("备份包含预设，请先接入预设库再导入")
        document = self.presets.read()
        if not isinstance(document, dict):
            raise ValueError("预设库返回了无效文档")
        merged, result = self._merged(document, records)
        if not result.added:
            return result
        saved = self.presets.save(merged)
        return PresetMerge(result.added, result.skipped, result.renamed,
                           result.warnings + self._save_warnings(saved))

    def import_archive(self, caller: CallerIdentity, data: bytes) -> ImportOutcome | BackupImportResult:
        """导入 v2 备份；合并预设，把设置和连接交回调用方。"""
        owner = self._owner(caller)
        contents = decode_backup(owner, data, limits=self.limits)
        return self._import_contents(caller, owner, contents)

    def _can_stream_import(self) -> bool:
        if not callable(getattr(self.store, "import_stream", None)):
            return False
        if self.presets is not None and not callable(getattr(self.presets, "merge_stream", None)):
            return False
        if self.gallery is not None and not callable(getattr(self.gallery, "restore_gallery_stream", None)):
            return False
        return True

    def _merge_presets_stream(self, records, *, limit) -> PresetMerge:
        if self.presets is None:
            raise ValueError("备份包含预设，请先接入预设库再导入")
        merge = getattr(self.presets, "merge_stream", None)
        if not callable(merge):
            return self._merge_presets(tuple(records))
        result = merge(records, limit=limit)
        if isinstance(result, PresetMerge):
            return result
        if isinstance(result, dict):
            warnings = result.get("warnings", ())
            if not isinstance(warnings, (list, tuple)):
                warnings = ()
            try:
                return PresetMerge(int(result.get("added", 0)), int(result.get("skipped", 0)),
                                   int(result.get("renamed", 0)),
                                   tuple(str(item).strip() for item in warnings if str(item).strip()))
            except (TypeError, ValueError) as exc:
                raise ValueError("预设库返回了无效合并结果") from exc
        raise ValueError("预设库返回了无效合并结果")

    def _import_staged(self, caller, owner, staged):
        counts = staged.counts()
        if counts.get("gallery"):
            self._require_gallery(caller)
        checked = {}
        for asset, image in staged.iter_assets():
            self._validate(asset, image, checked)
        for record, image in staged.iter_gallery():
            self._validate(record, image, checked)
        merged = (self._merge_presets_stream(staged.iter_presets(), limit=staged.limits.document_bytes)
                  if counts.get("presets") else PresetMerge())
        if counts.get("gallery"):
            def restore(records, *, transaction):
                return self._require_gallery(caller).restore_gallery_stream(records, transaction=transaction)
            outcome = self.store.import_stream(owner, staged, write_image=self._write_image, restore_gallery=restore)
        else:
            outcome = self.store.import_stream(owner, staged, write_image=self._write_image)
        if staged.settings is None and not staged.connections and not counts.get("presets"):
            return outcome
        settings = dict(staged.settings) if staged.settings is not None else None
        return BackupImportResult(outcome, merged, settings, tuple(dict(item) for item in staged.connections))

    def import_file(self, caller: CallerIdentity, source, *,
                    limits: BackupLimits | None = None) -> ImportOutcome | BackupImportResult:
        """图片验证完毕后逐张进入原事务，暂存文件不进入持久存储。"""
        owner = self._owner(caller)
        limits = self.limits if limits is None else limits
        with tempfile.TemporaryFile() as staging:
            if self._can_stream_import():
                staged = decode_backup_file_stream(owner, source, staging, limits=limits)
                try:
                    return self._import_staged(caller, owner, staged)
                finally:
                    staged.close()
            contents = decode_backup_file(owner, source, staging, limits=limits)
            return self._import_contents(caller, owner, contents, limits=limits)

    def _import_contents(self, caller, owner, contents, *, limits=None):
        limits = self.limits if limits is None else limits
        if contents.gallery:
            self._require_gallery(caller)
        # 全部图片先校验；格式或尺寸错误不产生数据库记录或新文件。
        checked = {}
        for asset, image in contents.assets:
            self._validate(asset, image, checked)
        for record, image in contents.gallery:
            self._validate(record, image, checked)
        # 预设先合并：保存失败时素材与方案还没写入，重试不会留下重复记录。
        merged = self._merge_presets(contents.presets) if contents.presets else PresetMerge()
        extra = {"limits": limits} if getattr(self.store, "accepts_import_limits", False) else {}
        if contents.gallery:
            def restore(records, *, transaction):
                return self._require_gallery(caller).restore_gallery(records, transaction=transaction)
            outcome = self.store.import_contents(owner, contents, write_image=self._write_image,
                                                 restore_gallery=restore, **extra)
        else:
            outcome = self.store.import_contents(owner, contents, write_image=self._write_image, **extra)
        if contents.settings is None and not contents.connections and not contents.presets:
            return outcome
        settings = dict(contents.settings) if contents.settings is not None else None
        return BackupImportResult(outcome, merged, settings,
                                   tuple(dict(item) for item in contents.connections))
