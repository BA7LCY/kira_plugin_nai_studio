import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fragmentChoicesJson, fragmentSelection, fragmentSelectionRecord } from "../web/fragment-model.mjs";
import { createFragmentEditor } from "../web/fragment-controller.mjs";
import { importDocument } from "../web/studio-model.mjs";

const fragment = changes => ({ id:"one", name:"one", model:"nai4", category:"character", prompt:" original_tags ", description:"", ...changes });
const candidates = ["  1.2::red_hair::, blue_eyes  ", "line one\nline two"];

function fixture(item = fragment(), translate = key => key) {
  let busy = false;
  const node = (tag, props = {}, children = []) => ({ tag, ...props, children:[...children],
    append(...items) { this.children.push(...items); }, replaceChildren(...items) { this.children = items; } });
  const container = node("div");
  const controller = createFragmentEditor({ container, item, node, t:translate, isBusy:() => busy });
  const find = (element, id) => element.id === id ? element : element.children?.map(child => find(child, id)).find(Boolean);
  return { controller, container, get:id => find(container, id), setBusy(value) { busy = value; controller.sync(); } };
}

test("fixed defaults keep legacy record shape and candidate text remains exact", () => {
  assert.deepEqual(fragmentSelection({}), { selection_mode:"fixed", choices:[], locked_index:null });
  assert.deepEqual(fragmentSelectionRecord(fragment()), {});
  const value = fragmentSelection({ selection_mode:"sequence", choices:candidates });
  assert.deepEqual(value.choices, candidates); assert.notEqual(value.choices, candidates);
  assert.deepEqual(fragmentChoicesJson(JSON.stringify(candidates)), candidates);
});

test("mode, list types and locking reject invalid values without coercion", () => {
  for (const value of [null, [], { selection_mode:null }, { selection_mode:true }, { selection_mode:"other" },
    { choices:null }, { choices:"one" }, { choices:[null] }, { choices:[" "] }, { choices:Array(65).fill("x") },
    { selection_mode:"sequence" }, { selection_mode:"random", choices:[] }, { selection_mode:"locked", choices:["x"] },
    { choices:["x"], locked_index:true }, { choices:["x"], locked_index:"0" }, { choices:["x"], locked_index:-1 },
    { choices:["x"], locked_index:1 }]) assert.throws(() => fragmentSelection(value));
  assert.equal(fragmentSelection({ selection_mode:"locked", choices:["x"], locked_index:0 }).locked_index, 0);
  for (const text of [null, "", "null", "{}", "[false]", "[NaN]", " ".repeat(1024 * 1024 + 1)]) assert.throws(() => fragmentChoicesJson(text));
});

test("UTF8 total and codepoint length match backend bounds", () => {
  const choices = [...Array(4).fill("a".repeat(16000)), "a".repeat(1536)];
  assert.equal(new TextEncoder().encode(choices.join("")).length, 65536);
  assert.deepEqual(fragmentSelection({ choices }).choices, choices);
  assert.throws(() => fragmentSelection({ choices:[...choices.slice(0, 4), choices[4] + "a"] }));
  assert.equal(fragmentSelection({ choices:["😀".repeat(16000)] }).choices[0].length, 32000);
  for (const value of ["a".repeat(16001), "\ud800", "\udfff", "valid\ud800text"]) assert.throws(() => fragmentSelection({ choices:[value] }));
});

test("JSON import retains selection, lock zero and raw text but not extra legacy keys", () => {
  const source = fragment({ selection_mode:"locked", choices:candidates, locked_index:0 });
  const result = importDocument({ fragments:[source] }).fragments[0];
  assert.equal(result.prompt, source.prompt); assert.equal(result.selection_mode, "locked");
  assert.equal(result.locked_index, 0); assert.deepEqual(result.choices, candidates);
  const roundTrip = importDocument(JSON.parse(JSON.stringify({ fragments:[result] }))).fragments[0];
  assert.deepEqual(roundTrip, result);
  const legacy = importDocument({ fragments:[fragment()] }).fragments[0];
  for (const key of ["selection_mode", "choices", "locked_index"]) assert.equal(key in legacy, false);
  assert.throws(() => importDocument({ fragments:[fragment(), { ...source, locked_index:true }] }));
});

test("editor reopens locked zero and edits only its local clone", () => {
  const source = fragment({ selection_mode:"locked", choices:candidates, locked_index:0 });
  const before = structuredClone(source), ui = fixture(source);
  assert.equal(ui.get("edit-selection_mode").value, "locked");
  assert.equal(ui.get("edit-locked_index").value, "0");
  assert.deepEqual(ui.controller.read(), { selection_mode:"locked", choices:candidates, locked_index:0 });
  ui.get("edit-choices").value = '["new, raw_text"]'; ui.get("edit-choices").oninput();
  assert.deepEqual(source, before); assert.deepEqual(ui.controller.read().choices, ["new, raw_text"]);
});

test("switching to fixed explicitly clears old selection on save", () => {
  const ui = fixture(fragment({ selection_mode:"locked", choices:candidates, locked_index:0 }));
  ui.get("edit-selection_mode").value = "fixed"; ui.get("edit-selection_mode").onchange();
  ui.get("edit-choices").value = "[]"; ui.get("edit-choices").oninput();
  assert.deepEqual(ui.controller.read(), { selection_mode:"fixed", choices:[], locked_index:null });
  assert.equal(ui.get("edit-locked_index").disabled, true);
});

test("invalid JSON remains dirty and refused without resetting the draft", () => {
  const ui = fixture(), before = ui.controller.snapshot();
  ui.get("edit-choices").value = '["unfinished'; ui.get("edit-choices").oninput();
  assert.notDeepEqual(ui.controller.snapshot(), before);
  assert.throws(() => ui.controller.read(), /fragment_choices/);
  assert.equal(ui.get("edit-choices").value, '["unfinished');
  assert.match(ui.get("fragment-selection-status").textContent, /invalid_fragment_choices/);
});

test("mode toggling preserves an unsaved lock and busy locks all new controls", () => {
  const ui = fixture(fragment({ selection_mode:"locked", choices:candidates, locked_index:0 }));
  ui.get("edit-selection_mode").value = "random"; ui.get("edit-selection_mode").onchange();
  assert.equal(ui.controller.read().locked_index, null);
  ui.get("edit-selection_mode").value = "locked"; ui.get("edit-selection_mode").onchange();
  assert.equal(ui.controller.read().locked_index, 0);
  ui.setBusy(true);
  for (const id of ["edit-selection_mode", "edit-choices", "edit-locked_index"]) assert.equal(ui.get(id).disabled, true);
  ui.setBusy(false); assert.equal(ui.get("edit-locked_index").disabled, false);
});

test("translations and integration retain explicit-save and dirty boundaries", async () => {
  const ui = fixture(fragment(), key => "translated:" + key);
  assert.equal(ui.get("edit-selection_mode").children[0].text, "translated:fragmentMode_fixed");
  const source = await readFile(new URL("../web/studio.js", import.meta.url), "utf8");
  assert.match(source, /editor\.fragment = createFragmentEditor/);
  assert.match(source, /editor\.fragment\.snapshot\(\)/);
  assert.match(source, /Object\.assign\(value, editor\.fragment\.read\(\)\)/);
  const component = await readFile(new URL("../web/fragment-controller.mjs", import.meta.url), "utf8");
  assert.doesNotMatch(component, /\b(?:request|fetch|generate|saveState)\s*\(/);
  assert.doesNotMatch(component, /data-key/);
});
