import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { settingGroups } from "../web/studio-model.mjs";

const schema = JSON.parse(readFileSync(new URL("../settings_schema.json", import.meta.url), "utf8"));
const moved = ["auto_fragments", "extra_image_tools", "enhance", "inpaint_padding", "mask_grow"];

test("图像设置只移动约定五项，仍按 access 原键保存", () => {
  const snapshot = structuredClone(schema);
  const rows = settingGroups(schema);
  const at = rows.findIndex(([view]) => view === "access");
  const [, rest, accessStorage] = rows[at];
  const [view, image, imageStorage] = rows[at + 1];
  assert.equal(view, "image");
  assert.equal(image.name, "图像设置");
  assert.equal(image.locales.en.name, "Image settings");
  assert.equal(imageStorage, "access");
  assert.equal(accessStorage, "access");
  assert.deepEqual(Object.keys(image.fields), moved);
  assert.deepEqual(Object.keys(rest.fields), Object.keys(schema.access.fields).filter(key => !moved.includes(key)));
  for (const key of moved) assert.equal(image.fields[key], schema.access.fields[key]);
  assert.deepEqual(rows.filter(([name]) => name !== "image").map(([name]) => name),
    Object.keys(schema).filter(name => name !== "ai_upscale"));
  assert.equal(schema.ai_upscale.fields.enabled.default, false);
  assert.deepEqual(schema, snapshot);
});

test("旧服务不返回这五项时，不创建空图像设置分组", () => {
  const group = { type:"section", fields:{ mode:{ type:"string" } } };
  assert.deepEqual(settingGroups({ access:group }), [["access", group, "access"]]);
});
