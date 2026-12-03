"""片段顺序位置与任务共用数据库事务，失败不会提前推进。"""

from __future__ import annotations

import json
from collections.abc import Sequence

from .domain import Fragment
from .fragment_selection import FragmentRule
from .fragment_service import (
    FragmentConflict,
    FragmentCursor,
    PreparedFragments,
    validate_fragment_jobs,
)
from .invocation import CallerIdentity


def initialize_fragment_schema(db) -> None:
    db.execute(
        "CREATE TABLE IF NOT EXISTS fragment_cursors ("
        "owner TEXT NOT NULL, id TEXT NOT NULL, fingerprint TEXT NOT NULL, "
        "position INTEGER NOT NULL CHECK(position>=0), version INTEGER NOT NULL CHECK(version>=0), "
        "PRIMARY KEY(owner,id))"
    )


def stored_cursor(db, owner: str, identity: str) -> FragmentCursor:
    row = db.execute(
        "SELECT fingerprint, position, version FROM fragment_cursors WHERE owner=? AND id=?",
        (owner, identity),
    ).fetchone()
    return FragmentCursor(identity, *row) if row is not None else FragmentCursor(identity)


def accept_fragments(db, plan: PreparedFragments, jobs: list[dict]) -> None:
    validate_fragment_jobs(plan, jobs)
    for pick in plan.expansion.pictures[0]:
        row = db.execute(
            "SELECT data FROM preset_rows WHERE kind='fragments' AND id=?", (pick.rule.id,),
        ).fetchone()
        if row is None:
            raise FragmentConflict("片段已删除，请重新准备后再提交")
        current = Fragment.parse(json.loads(row[0]))
        if ((current.model != plan.model and not current.shared)
                or current.selection_rule().fingerprint != pick.rule.fingerprint):
            raise FragmentConflict("片段已更新，请重新准备后再提交")
    for expected in plan.cursors:
        if expected.version >= 2**63 - 1:
            raise ValueError("片段位置版本已达上限")
        if stored_cursor(db, plan.caller.owner, expected.id) != expected:
            raise FragmentConflict("片段顺序已变化，请重新准备后再提交")
    by_id = {state.id: state for state in plan.cursors}
    for identity, position, fingerprint in plan.expansion.after:
        db.execute(
            "INSERT INTO fragment_cursors(owner,id,fingerprint,position,version) VALUES(?,?,?,?,?) "
            "ON CONFLICT(owner,id) DO UPDATE SET fingerprint=excluded.fingerprint, "
            "position=excluded.position, version=excluded.version",
            (plan.caller.owner, identity, fingerprint, position, by_id[identity].version + 1),
        )


class FragmentRepository:
    def __init__(self, repository):
        self.repository = repository

    def load_rules(self, model: str, references: list[str] | None) -> tuple[FragmentRule, ...]:
        return tuple(fragment.selection_rule() for fragment in self.repository.fragments_for(model, references))

    def load_cursors(self, caller: CallerIdentity, rules: Sequence[FragmentRule]) -> tuple[FragmentCursor, ...]:
        if not isinstance(caller, CallerIdentity):
            raise ValueError("缺少真实片段调用者")
        with self.repository.connect() as db:
            return tuple(stored_cursor(db, caller.owner, rule.id) for rule in rules if rule.mode == "sequence")
