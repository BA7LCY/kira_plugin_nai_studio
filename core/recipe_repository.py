"""方案与素材关联在同一事务更新，失败不留下半份记录。"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from dataclasses import replace

from .asset_repository import initialize_asset_schema
from .assets import (
    AssetUse,
    CreationConflict,
    valid_identity,
    valid_owner,
    valid_revision,
    valid_timestamp,
)
from .domain import MAX_DOCUMENT_BYTES
from .recipes import CreationRecipe, recipe_from_record, recipe_record


def initialize_recipe_schema(db):
    db.execute("CREATE TABLE IF NOT EXISTS creation_recipes (owner TEXT NOT NULL, id TEXT NOT NULL, "
               "name_folded TEXT NOT NULL, revision INTEGER NOT NULL, bytes INTEGER NOT NULL, "
               "data TEXT NOT NULL, PRIMARY KEY(owner,id), UNIQUE(owner,name_folded))")
    db.execute("CREATE INDEX IF NOT EXISTS recipe_names ON creation_recipes(owner,name_folded,id)")
    db.execute("CREATE TABLE IF NOT EXISTS recipe_generations (owner TEXT NOT NULL, id TEXT NOT NULL, "
               "last_revision INTEGER NOT NULL, PRIMARY KEY(owner,id))")
    db.execute("INSERT INTO recipe_generations(owner,id,last_revision) "
               "SELECT owner,id,revision FROM creation_recipes WHERE 1 "
               "ON CONFLICT(owner,id) DO UPDATE SET "
               "last_revision=max(recipe_generations.last_revision,excluded.last_revision)")


class RecipeRepository:
    def __init__(self, connect: Callable, *, clock: Callable[[], float] = time.time,
                 max_document_bytes: int = MAX_DOCUMENT_BYTES):
        if type(max_document_bytes) is not int or max_document_bytes < 1:
            raise ValueError("方案存储容量应为正整数")
        self.connect = connect
        self.clock = clock
        self.max_document_bytes = max_document_bytes
        with self.connect() as db:
            initialize_asset_schema(db)
            initialize_recipe_schema(db)

    @staticmethod
    def _recipe(row, owner):
        if row is None:
            return None
        data, revision, identity, size = row
        try:
            recipe = recipe_from_record(owner, json.loads(data))
        except (TypeError, ValueError) as exc:
            raise ValueError("方案记录已损坏") from exc
        if recipe.id != identity or recipe.revision != revision or len(data.encode("utf-8")) != size:
            raise ValueError("方案身份、版本或计量已损坏")
        return recipe

    def get_recipe(self, owner: str, identity: str) -> CreationRecipe | None:
        valid_owner(owner)
        valid_identity(identity)
        with self.connect() as db:
            row = db.execute("SELECT data,revision,id,bytes FROM creation_recipes WHERE owner=? AND id=?",
                             (owner, identity)).fetchone()
        return self._recipe(row, owner)

    def resolve_recipe(self, owner: str, selector: str) -> CreationRecipe | None:
        valid_owner(owner)
        if not isinstance(selector, str) or not selector.strip() or len(selector.strip()) > 120:
            raise ValueError("方案编号或名称应为 1-120 字符")
        selector = selector.strip()
        with self.connect() as db:
            row = db.execute("SELECT data,revision,id,bytes FROM creation_recipes WHERE owner=? AND id=?",
                             (owner, selector)).fetchone()
            if row is None:
                row = db.execute("SELECT data,revision,id,bytes FROM creation_recipes WHERE owner=? AND name_folded=?",
                                 (owner, selector.casefold())).fetchone()
        return self._recipe(row, owner)

    def page_recipes(self, owner: str, *, query: str = "", offset: int = 0, limit: int = 40) -> dict:
        valid_owner(owner)
        if not isinstance(query, str) or len(query) > 200:
            raise ValueError("方案搜索最多 200 字符")
        if type(offset) is not int or not 0 <= offset <= 200000 or type(limit) is not int or not 1 <= limit <= 200:
            raise ValueError("方案分页无效")
        with self.connect() as db:
            db.execute("BEGIN")
            total = db.execute("SELECT count(*) FROM creation_recipes WHERE owner=? AND instr(name_folded,?)>0",
                               (owner, query.casefold())).fetchone()[0]
            rows = db.execute("SELECT data,revision,id,bytes FROM creation_recipes WHERE owner=? AND instr(name_folded,?)>0 "
                              "ORDER BY name_folded,id LIMIT ? OFFSET ?", (owner, query.casefold(), limit, offset)).fetchall()
        return {"items": [self._recipe(row, owner) for row in rows], "total": total,
                "offset": offset, "limit": limit, "has_more": offset + len(rows) < total}

    @staticmethod
    def _replace_inputs(db, recipe, expected_assets):
        # 删除素材与保存方案竞争时，先检查全部编号，再更新关联。
        if not isinstance(expected_assets, (tuple, list)):
            raise ValueError("方案素材版本快照无效")
        versions = {}
        for item in expected_assets:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError("方案素材版本快照无效")
            identity, revision = item
            valid_identity(identity)
            valid_revision(revision)
            if identity in versions:
                raise ValueError("方案素材版本快照含重复编号")
            versions[identity] = revision
        if versions and set(versions) != set(recipe.inputs.identities):
            raise ValueError("方案素材版本快照不完整")
        for identity in recipe.inputs.identities:
            row = db.execute("SELECT revision FROM image_assets WHERE owner=? AND id=?", (recipe.owner, identity)).fetchone()
            if row is None:
                raise ValueError("方案素材不存在或不属于当前用户")
            if versions and row[0] != versions[identity]:
                raise CreationConflict("方案素材已更新，请重新加载后保存")
        AssetUse("recipe", recipe.id)
        db.execute("DELETE FROM asset_links WHERE owner=? AND kind='recipe' AND source_id=?", (recipe.owner, recipe.id))
        db.executemany("INSERT INTO asset_links(owner,asset_id,kind,source_id) VALUES(?,?,'recipe',?)",
                       ((recipe.owner, identity, recipe.id) for identity in recipe.inputs.identities))

    def save_recipe(self, recipe: CreationRecipe, *, expected_revision: int,
                    expected_assets: tuple[tuple[str, int], ...] = ()) -> CreationRecipe:
        if not isinstance(recipe, CreationRecipe):
            raise ValueError("方案记录无效")
        valid_revision(expected_revision)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT data,revision,id,bytes FROM creation_recipes WHERE owner=? AND id=?",
                             (recipe.owner, recipe.id)).fetchone()
            previous = self._recipe(row, recipe.owner)
            if (previous.revision if previous else 0) != expected_revision:
                raise CreationConflict("方案已更新，请重新加载后保存")
            generation = db.execute("SELECT last_revision FROM recipe_generations WHERE owner=? AND id=?",
                                    (recipe.owner, recipe.id)).fetchone()
            last_revision = max(expected_revision, generation[0] if generation else 0)
            now = valid_timestamp(self.clock())
            stored = replace(recipe, revision=last_revision + 1,
                             created_at=previous.created_at if previous else now, updated_at=now)
            encoded = json.dumps(recipe_record(stored), ensure_ascii=False)
            size = len(encoded.encode("utf-8"))
            total = db.execute("SELECT coalesce(sum(bytes),0) FROM creation_recipes WHERE owner=?",
                               (stored.owner,)).fetchone()[0]
            if total - (row[3] if row else 0) + size > self.max_document_bytes:
                raise ValueError("当前用户的方案数据超过容量限制")
            self._replace_inputs(db, stored, expected_assets)
            try:
                db.execute("INSERT INTO creation_recipes(owner,id,name_folded,revision,bytes,data) VALUES(?,?,?,?,?,?) "
                           "ON CONFLICT(owner,id) DO UPDATE SET name_folded=excluded.name_folded, "
                           "revision=excluded.revision,bytes=excluded.bytes,data=excluded.data",
                           (stored.owner, stored.id, stored.name.casefold(), stored.revision, size, encoded))
            except sqlite3.IntegrityError as exc:
                raise ValueError("当前用户已有同名方案") from exc
            self._remember_generation(db, stored.owner, stored.id, stored.revision)
            return stored

    @staticmethod
    def _remember_generation(db, owner: str, identity: str, revision: int):
        db.execute("INSERT INTO recipe_generations(owner,id,last_revision) VALUES(?,?,?) "
                   "ON CONFLICT(owner,id) DO UPDATE SET "
                   "last_revision=max(recipe_generations.last_revision,excluded.last_revision)",
                   (owner, identity, revision))

    def delete_recipe(self, owner: str, identity: str, *, expected_revision: int) -> bool:
        valid_owner(owner)
        valid_identity(identity)
        valid_revision(expected_revision)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT data,revision,id,bytes FROM creation_recipes WHERE owner=? AND id=?",
                             (owner, identity)).fetchone()
            recipe = self._recipe(row, owner)
            if recipe is None:
                return False
            if recipe.revision != expected_revision:
                raise CreationConflict("方案已更新，请重新加载后删除")
            self._remember_generation(db, owner, identity, recipe.revision)
            db.execute("DELETE FROM creation_recipes WHERE owner=? AND id=?", (owner, identity))
            db.execute("DELETE FROM asset_links WHERE owner=? AND kind='recipe' AND source_id=?", (owner, identity))
            return True
