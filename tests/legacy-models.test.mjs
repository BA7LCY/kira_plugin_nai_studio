import test from "node:test";
import assert from "node:assert/strict";
import { filterGallery, galleryModels, importDocument, selectVisible,
  validateEntry } from "../web/studio-model.mjs";
import { applyPresetPatch, createDefaultDrafts } from "../web/preset-state.mjs";
import { readFileSync } from "node:fs";

const current = [
  ["nai4", "nai-diffusion-4-5-full"],
  ["nai4", "nai-diffusion-4-5-curated"],
  ["nai4", "nai-diffusion-4-5-full-inpainting"],
  ["nai5", "nai-diffusion-5-full"],
  ["nai5", "nai-diffusion-5-curated"],
  ["nai5", "nai-diffusion-5-full-medium"],
];
const retired = ["nai40", "nai40c", "nai3", "nai3f",
  "nai-diffusion-4-full", "nai-diffusion-4-full-inpainting",
  "nai-diffusion-4-curated-preview", "nai-diffusion-4-curated-inpainting",
  "nai-diffusion-3", "nai-diffusion-3-inpainting",
  "nai-diffusion-furry-3", "nai-diffusion-furry-3-inpainting"];
const preset = (model, id = model) => ({ id, name:"测试 " + id, model,
  artist_prompt:"style_tags", negative_prompt:null, preview_prompt:"a tree",
  preview_size:"832x1216", description:"" });

test("当前4.5/5及精选Medium导入仍保持两个模型族", () => {
  const source = current.map(([, model], index) => preset(model, "p" + index));
  const before = JSON.stringify(source);
  const document = importDocument(source);
  assert.deepEqual(document.presets.map(row => row.model), current.map(row => row[0]));
  assert.equal(JSON.stringify(source), before);
  assert.deepEqual(importDocument(JSON.parse(JSON.stringify(document))), document);
});

test("旧4/3预设整份拒绝，不偷偷改成4.5", () => {
  for (const model of retired) {
    const source = [preset("nai4", "retained"), preset(model, "retired")];
    const before = JSON.stringify(source);
    assert.throws(() => importDocument(source), model);
    assert.equal(JSON.stringify(source), before);
  }
  // 旧式 style_presets 字典整份不再支持，当前模型也一律拒绝。
  assert.throws(() => importDocument({ style_presets:{ 画风:"style_tags" } }, "nai4"));
  for (const model of ["nai40", "nai3", "nai3f"]) {
    assert.throws(() => validateEntry(preset(model), "presets"));
  }
});

test("旧图留在图库但不会被4.5筛选混入", () => {
  const rows = current.map(([expected, model], id) => ({ id, model, expected }));
  rows.push(...retired.filter(model => model.startsWith("nai-diffusion")).map((model, i) =>
    ({ id:100 + i, model, expected:"retired" })));
  assert.deepEqual(filterGallery(rows), rows);
  for (const family of ["nai4", "nai5"]) {
    assert.deepEqual(filterGallery(rows, { family }).map(row => row.id),
      rows.filter(row => row.expected === family).map(row => row.id));
  }
  for (const model of retired.filter(model => model.startsWith("nai-diffusion"))) {
    assert.deepEqual(filterGallery(rows, { model }).map(row => row.model), [model]);
  }
  assert.equal(galleryModels(rows).length, rows.length);
  assert.deepEqual(filterGallery(rows, { family:"unknown" }), rows);
});

test("当前预设默认项删除和换族仍保另一族默认", () => {
  const document = { revision:1, presets:[preset("nai4"), preset("nai5")],
    fragments:[], defaults:{ nai4:"nai4", nai5:"nai5" } };
  const deleted = applyPresetPatch(document, [{ op:"delete", kind:"presets", ids:["nai4"] }], 2);
  assert.equal(deleted.defaults.nai4, "");
  assert.equal(deleted.defaults.nai5, "nai5");
  const moved = applyPresetPatch(document, [{ op:"upsert", kind:"presets",
    item:preset("nai5", "nai4") }], 2);
  assert.equal(moved.defaults.nai4, "");
  assert.equal(moved.defaults.nai5, "nai5");
  assert.equal(document.defaults.nai4, "nai4");
});

test("两族默认草稿身份和共享预设仍隔离", () => {
  const drafts = createDefaultDrafts();
  for (const model of ["nai4", "nai5"]) drafts.edit(model, { id:model + "-id" },
    { artist_prompt:model });
  drafts.edit("nai5", { id:"wrong" }, { artist_prompt:"changed" });
  assert.equal(drafts.get("nai5").id, "nai5-id");
  assert.equal(drafts.get("nai4").artist_prompt, "nai4");
  const rows = [preset("nai4"), preset("nai5"),
    { ...preset("nai4", "shared"), shared:true }].map(row => ({ ...row, kind:"presets" }));
  for (const model of ["nai4", "nai5"]) {
    assert.deepEqual(selectVisible(rows, { model }).map(row => row.id), [model, "shared"]);
  }
});

test("页面与设置不再提供旧模型入口", () => {
  const html = readFileSync(new URL("../web/index.html", import.meta.url), "utf8");
  for (const model of ["nai40", "nai3", "nai3f"]) {
    assert.ok(!html.includes('data-filter="' + model + '"'));
    assert.ok(!html.includes('value="' + model + '"'));
  }
  const schema = JSON.parse(readFileSync(new URL("../settings_schema.json", import.meta.url), "utf8"));
  assert.deepEqual(schema.access.fields.default_family.options, ["nai4", "nai5"]);
  assert.ok(!schema.nai40 && !schema.nai3 && !schema.nai3f);
});
