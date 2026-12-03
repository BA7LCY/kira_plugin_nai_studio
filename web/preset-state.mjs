// 本地列表只能在服务器确认后提交；失败时原文档与草稿均保持原样。
export function applyPresetPatch(document, ops, revision) {
  const next = { ...document, revision, presets:[...document.presets], fragments:[...document.fragments], defaults:{ ...document.defaults } };
  for (const op of ops) {
    const kind = op.kind, rows = next[kind];
    if (op.op === "upsert") {
      const value = { ...op.item }, index = rows.findIndex(item => item.id === value.id);
      delete value.haystack;
      if (index < 0) rows.unshift(value); else rows[index] = value;
    } else if (op.op === "delete") {
      const ids = new Set(op.ids);
      next[kind] = rows.filter(item => !ids.has(item.id));
    } else if (op.op === "favorite" || op.op === "move") {
      const ids = new Set(op.op === "favorite" ? [op.id] : op.ids);
      next[kind] = rows.map(item => ids.has(item.id) ? { ...item, [op.op === "favorite" ? "favorite" : "category"]:op.op === "favorite" ? op.favorite : op.category } : item);
    } else if (op.op === "place") {
      const from = rows.findIndex(item => item.id === op.id);
      const to = rows.findIndex(item => item.id === op.relative_id);
      if (from >= 0 && to >= 0) rows.splice(to, 0, ...rows.splice(from, 1));
    } else if (op.op === "reorder") {
      const rank = new Map(op.ids.map((id, index) => [id, index]));
      next[kind] = [...rows].sort((a, b) => (rank.get(a.id) ?? rank.size) - (rank.get(b.id) ?? rank.size));
    }
  }
  for (const model of ["nai4", "nai5"]) {
    const id = next.defaults[model];
    if (!id || id.startsWith("builtin-quality-")) continue;
    const item = next.presets.find(item => item.id === id);
    // 分页模式不持有全库，只对操作明确触及的默认条目作清理。
    const deleted = ops.some(op => op.kind === "presets" && op.op === "delete" && op.ids.includes(id));
    const updated = [...ops].reverse().find(op => op.kind === "presets" && op.op === "upsert" && op.item.id === id);
    const value = updated?.item ?? item;
    if (deleted || (updated && !(value?.shared || value?.model === model))) next.defaults[model] = "";
  }
  return next;
}

// 每个模型族独立保存草稿及原条目身份，切换显示不能改变它们的保存归属。
export function createDefaultDrafts() {
  const drafts = new Map();
  return {
    get:model => drafts.get(model),
    edit(model, item, value) {
      const previous = drafts.get(model);
      const draft = { ...value, model, id:previous ? previous.id : item?.id ?? null };
      drafts.set(model, draft);
      return draft;
    },
    clear:model => drafts.delete(model),
    clearAll:() => drafts.clear(),
  };
}
