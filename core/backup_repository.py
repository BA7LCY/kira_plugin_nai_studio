"""导入只追加记录；编号、名称和素材关联在同一事务确定。"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

from .asset_repository import AssetRepository, initialize_asset_schema
from .assets import ImageAsset, valid_identity, valid_owner, valid_timestamp
from .backup_blobs import read_blob
from .backup_format import BackupContents, BackupLimits, validate_contents
from .domain import MAX_DOCUMENT_BYTES
from .recipe_repository import RecipeRepository, initialize_recipe_schema
from .recipes import CreationRecipe, RecipeInputs, recipe_record


@dataclass(frozen=True, slots=True)
class BackupSnapshot:
    assets: tuple[ImageAsset, ...]
    recipes: tuple[CreationRecipe, ...]


@dataclass(frozen=True, slots=True)
class ImportOutcome:
    asset_ids: tuple[tuple[str, str], ...]
    recipe_ids: tuple[tuple[str, str], ...]
    gallery_ids: tuple[tuple[str, str], ...] | None = None

    def record(self) -> dict:
        result = {"assets": len(self.asset_ids), "recipes": len(self.recipe_ids),
                  "asset_ids": dict(self.asset_ids), "recipe_ids": dict(self.recipe_ids)}
        if self.gallery_ids is not None:
            result.update(gallery=len(self.gallery_ids), gallery_ids=dict(self.gallery_ids))
        return result


class BackupRepository:
    # Signals that per-call limits can be passed through without breaking older fakes.
    accepts_import_limits = True

    def __init__(self, connect: Callable, *, clock: Callable[[], float] = time.time,
                 identity_factory: Callable[[], str] = lambda: uuid.uuid4().hex,
                 limits: BackupLimits = BackupLimits(), max_document_bytes: int = MAX_DOCUMENT_BYTES):
        if type(max_document_bytes) is not int or max_document_bytes < 1:
            raise ValueError("方案存储容量应为正整数")
        self.connect = connect
        self.clock = clock
        self.identity_factory = identity_factory
        self.limits = limits
        self.max_document_bytes = max_document_bytes
        with self.connect() as db:
            initialize_asset_schema(db)
            initialize_recipe_schema(db)

    def snapshot(self, owner: str) -> BackupSnapshot:
        valid_owner(owner)
        with self.connect() as db:
            db.execute("BEGIN")
            count = sum(db.execute(f"SELECT count(*) FROM {table} WHERE owner=?", (owner,)).fetchone()[0]
                        for table in ("image_assets", "creation_recipes"))
            if count > self.limits.entries - 1:
                raise ValueError("备份记录超过条目限制")
            assets = tuple(AssetRepository._asset(row, owner, row[2]) for row in db.execute(
                "SELECT data,revision,id FROM image_assets WHERE owner=? ORDER BY id", (owner,)))
            recipes = tuple(RecipeRepository._recipe(row, owner) for row in db.execute(
                "SELECT data,revision,id,bytes FROM creation_recipes WHERE owner=? ORDER BY id", (owner,)))
        return BackupSnapshot(assets, recipes)

    def iter_assets(self, owner: str):
        """Yield one asset metadata record at a time for streaming export."""
        valid_owner(owner)
        with self.connect() as db:
            db.execute("BEGIN")
            for row in db.execute("SELECT data,revision,id FROM image_assets WHERE owner=? ORDER BY id", (owner,)):
                yield AssetRepository._asset(row, owner, row[2])

    def iter_recipes(self, owner: str):
        """Yield one recipe at a time for streaming export."""
        valid_owner(owner)
        with self.connect() as db:
            db.execute("BEGIN")
            for row in db.execute("SELECT data,revision,id,bytes FROM creation_recipes WHERE owner=? ORDER BY id", (owner,)):
                yield RecipeRepository._recipe(row, owner)

    def _identity(self, db, table, owner, preferred, allocated):
        candidate = preferred
        for _ in range(32):
            valid_identity(candidate)
            # 历史方案编号不可复活；新导入仍分配独立编号，不覆盖代际记录。
            reserved = table == "creation_recipes" and db.execute(
                "SELECT 1 FROM recipe_generations WHERE owner=? AND id=?", (owner, candidate)
            ).fetchone() is not None
            if not reserved and candidate not in allocated and db.execute(
                f"SELECT 1 FROM {table} WHERE owner=? AND id=?", (owner, candidate)
            ).fetchone() is None:
                allocated.add(candidate)
                return candidate
            candidate = self.identity_factory()
        raise ValueError("无法分配新的备份编号，请重试")

    @staticmethod
    def _name(db, table, owner, preferred, allocated):
        for index in range(1, 10001):
            suffix = "" if index == 1 else f" ({index})"
            candidate = preferred[:120 - len(suffix)].rstrip() + suffix
            folded = candidate.casefold()
            if folded not in allocated and db.execute(
                f"SELECT 1 FROM {table} WHERE owner=? AND name_folded=?", (owner, folded)
            ).fetchone() is None:
                allocated.add(folded)
                return candidate
        raise ValueError("备份重名项过多，无法分配名称")

    def import_contents(self, owner: str, contents: BackupContents, *,
                        write_image: Callable[..., str], restore_gallery: Callable | None = None,
                        limits: BackupLimits | None = None) -> ImportOutcome:
        validate_contents(owner, contents, self.limits if limits is None else limits)
        if contents.gallery and restore_gallery is None:
            raise ValueError("图库导入端口未接入")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            now = valid_timestamp(self.clock())
            asset_map, recipe_map, assets, recipes = {}, {}, [], []
            asset_ids, recipe_ids, asset_names, recipe_names = set(), set(), set(), set()
            for asset, _ in contents.assets:
                identity = self._identity(db, "image_assets", owner, asset.id, asset_ids)
                asset_map[asset.id] = identity
                name = self._name(db, "image_assets", owner, asset.name, asset_names)
                assets.append(replace(asset, id=identity, name=name, revision=1, created_at=now, updated_at=now))
            for recipe in contents.recipes:
                identity = self._identity(db, "creation_recipes", owner, recipe.id, recipe_ids)
                recipe_map[recipe.id] = identity
                name = self._name(db, "creation_recipes", owner, recipe.name, recipe_names)
                inputs = RecipeInputs(image=asset_map[recipe.inputs.image] if recipe.inputs.image else "",
                                      vibe=asset_map[recipe.inputs.vibe] if recipe.inputs.vibe else "",
                                      director=tuple(asset_map[item] for item in recipe.inputs.director))
                stored = replace(recipe, id=identity, name=name, inputs=inputs,
                                 revision=1, created_at=now, updated_at=now)
                encoded = json.dumps(recipe_record(stored), ensure_ascii=False)
                recipes.append((stored, encoded, len(encoded.encode("utf-8"))))
            total = db.execute("SELECT coalesce(sum(bytes),0) FROM creation_recipes WHERE owner=?", (owner,)).fetchone()[0]
            if total + sum(size for _, _, size in recipes) > self.max_document_bytes:
                raise ValueError("当前用户的方案数据超过容量限制")
            # 先确定全部映射和容量，再写原图；旧记录不更新，失败由事务回滚。
            written = set()
            for asset, data in contents.assets:
                if asset.image_digest not in written:
                    if write_image(owner, read_blob(data), transaction=db) != asset.image_reference:
                        raise ValueError("导入图片存储归属不一致")
                    written.add(asset.image_digest)
            for asset in assets:
                db.execute("INSERT INTO image_assets(owner,id,name_folded,image_reference,data,revision) VALUES(?,?,?,?,?,?)",
                           (owner, asset.id, asset.name.casefold(), asset.image_reference,
                            json.dumps(asdict(asset), ensure_ascii=False), asset.revision))
            for recipe, encoded, size in recipes:
                RecipeRepository._replace_inputs(db, recipe, tuple((item, 1) for item in recipe.inputs.identities))
                db.execute("INSERT INTO creation_recipes(owner,id,name_folded,revision,bytes,data) VALUES(?,?,?,?,?,?)",
                           (owner, recipe.id, recipe.name.casefold(), recipe.revision, size, encoded))
                RecipeRepository._remember_generation(db, owner, recipe.id, recipe.revision)
            gallery_ids = restore_gallery(contents.gallery, transaction=db) if contents.gallery else None
            return ImportOutcome(tuple(asset_map.items()), tuple(recipe_map.items()), gallery_ids)

    def import_stream(self, owner: str, staged, *, write_image: Callable[..., str],
                      restore_gallery: Callable | None = None) -> ImportOutcome:
        """Import a staged backup row by row while retaining the single transaction."""
        valid_owner(owner)
        if getattr(staged, "owner", None) != owner:
            raise ValueError("备份归属不一致")
        counts = staged.counts()
        if counts.get("gallery") and restore_gallery is None:
            raise ValueError("图库导入端口未接入")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            now = valid_timestamp(self.clock())
            asset_map, recipe_map, written = {}, {}, set()
            asset_ids, recipe_ids, asset_names, recipe_names = set(), set(), set(), set()
            for asset, data in staged.iter_assets():
                if asset.image_digest not in written:
                    if write_image(owner, read_blob(data), transaction=db) != asset.image_reference:
                        raise ValueError("导入图片存储归属不一致")
                    written.add(asset.image_digest)
                identity = self._identity(db, "image_assets", owner, asset.id, asset_ids)
                asset_map[asset.id] = identity
                name = self._name(db, "image_assets", owner, asset.name, asset_names)
                stored = replace(asset, id=identity, name=name, revision=1, created_at=now, updated_at=now)
                db.execute("INSERT INTO image_assets(owner,id,name_folded,image_reference,data,revision) VALUES(?,?,?,?,?,?)",
                           (owner, stored.id, stored.name.casefold(), stored.image_reference,
                            json.dumps(asdict(stored), ensure_ascii=False), stored.revision))
            total = db.execute("SELECT coalesce(sum(bytes),0) FROM creation_recipes WHERE owner=?", (owner,)).fetchone()[0]
            for recipe in staged.iter_recipes():
                identity = self._identity(db, "creation_recipes", owner, recipe.id, recipe_ids)
                recipe_map[recipe.id] = identity
                name = self._name(db, "creation_recipes", owner, recipe.name, recipe_names)
                try:
                    inputs = RecipeInputs(image=asset_map[recipe.inputs.image] if recipe.inputs.image else "",
                                          vibe=asset_map[recipe.inputs.vibe] if recipe.inputs.vibe else "",
                                          director=tuple(asset_map[item] for item in recipe.inputs.director))
                except KeyError as exc:
                    raise ValueError("备份方案引用的素材缺失") from exc
                stored = replace(recipe, id=identity, name=name, inputs=inputs,
                                 revision=1, created_at=now, updated_at=now)
                encoded = json.dumps(recipe_record(stored), ensure_ascii=False)
                size = len(encoded.encode("utf-8"))
                total += size
                if total > self.max_document_bytes:
                    raise ValueError("当前用户的方案数据超过容量限制")
                RecipeRepository._replace_inputs(db, stored, tuple((item, 1) for item in stored.inputs.identities))
                db.execute("INSERT INTO creation_recipes(owner,id,name_folded,revision,bytes,data) VALUES(?,?,?,?,?,?)",
                           (owner, stored.id, stored.name.casefold(), stored.revision, size, encoded))
                RecipeRepository._remember_generation(db, owner, stored.id, stored.revision)
            gallery_ids = restore_gallery(staged.iter_gallery(), transaction=db) if counts.get("gallery") else None
            return ImportOutcome(tuple(asset_map.items()), tuple(recipe_map.items()), gallery_ids)
