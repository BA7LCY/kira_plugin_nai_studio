import test from "node:test";
import assert from "node:assert/strict";
import { COMPARISON_FIELDS, comparisonIds, comparisonReply, comparisonRollLine } from "../web/comparison-model.mjs";
import { createComparisonController } from "../web/comparison-controller.mjs";

const deferred = () => { let resolve; const promise = new Promise(done => { resolve = done; }); return { promise, resolve }; };
function reply(ids = ["a", "b"]) {
  const items = ids.map((id, index) => ({ id, fields:index ? { prompt:"two" } : { prompt:"one", seed:0, negative_prompt:"" } }));
  return { items, rows:COMPARISON_FIELDS.map(field => { const values = items.map(item => item.fields[field] ?? null); return { field, values, different:values.some(value => value !== values[0]) }; }) };
}
function fixture(request, copy = async () => {}, t = key => key) {
  function node(tag, attributes = {}, children = []) {
    return { tag, ...attributes, children, disabled:false, style:{ setProperty() {} }, textContent:attributes.text ?? "",
      replaceChildren(...values) { this.children = values; },
      querySelectorAll(selector) { const all = this.children.flatMap(child => [child, ...child.querySelectorAll?.(selector) || []]); return all.filter(child => child.tag === selector); } };
  }
  const fields = Object.fromEntries(["comparison-status", "comparison-images", "comparison-rows", "comparison-close"].map(id => [id, node("div")]));
  const events = {};
  const dialog = { open:false, querySelector:selector => fields[selector.slice(1)], addEventListener:(name, listener) => { events[name] = listener; }, showModal() { this.open = true; }, close() { this.open = false; events.close?.(); } };
  let busy = false;
  const controller = createComparisonController({ dialog, request, node, t, copy, api:"/api/test", isBusy:() => busy });
  return { fields, dialog, controller, setBusy:value => { busy = value; }, node };
}

test("comparison accepts complete legal positive and negative prompts", () => {
  for (const field of ["prompt", "negative_prompt"]) for (const length of [12000, 12001, 16000]) {
    const result = reply(); result.items[0].fields[field] = "🦊".repeat(length);
    result.rows = COMPARISON_FIELDS.map(key => { const values = result.items.map(item => item.fields[key] ?? null); return { field:key, values, different:values.some(value => value !== values[0]) }; });
    assert.equal([...comparisonReply(result, ["a", "b"]).items[0].fields[field]].length, length);
    result.items[0].fields[field] += "x";
    if (length === 16000) assert.throws(() => comparisonReply(result, ["a", "b"]));
  }
});
test("comparison text refuses invalid surrogate characters", () => {
  const result = reply(); result.items[0].fields.prompt = "\uD800";
  result.rows = COMPARISON_FIELDS.map(field => { const values = result.items.map(item => item.fields[field] ?? null); return { field, values, different:values.some(value => value !== values[0]) }; });
  assert.throws(() => comparisonReply(result, ["a", "b"]));
});

test("comparison ids bound two to four and reject duplicate or unsafe identities", () => {
  for (const ids of [[], ["a"], ["a","a"], ["a","../b"], ["a",true], ["a","b","c","d","e"]]) assert.throws(() => comparisonIds(ids));
  assert.deepEqual(comparisonIds(["a","b","c","d"]), ["a","b","c","d"]);
});
test("comparison response keeps real zero empty and unknown values distinct", () => {
  const result = comparisonReply(reply(), ["a","b"]);
  assert.equal(result.items[0].fields.seed, 0);
  assert.equal(result.items[0].fields.negative_prompt, "");
  assert.deepEqual(result.rows.find(row => row.field === "seed").values, [0,null]);
  const wrong = reply(); wrong.rows[0].different = false;
  assert.throws(() => comparisonReply(wrong, ["a","b"]));
  const privateField = reply(); privateField.items[0].fields.owner = "secret";
  assert.throws(() => comparisonReply(privateField, ["a","b"]));
});
test("comparison copies only a stable full handle without source prompt instructions", () => {
  assert.equal(comparisonRollLine("image-1"), "按图片 nai-image-1 的原参数重画1张，只更换种子。");
  assert.match(comparisonRollLine("a", "en"), /nai-a/);
  assert.throws(() => comparisonRollLine("../a"));
});
test("手机纵排比较时每个值仍对应原图片，区分零、空和未知", async () => {
  for (const count of [2, 3, 4]) {
    const ids = Array.from({ length:count }, (_, index) => `image-${index + 1}`);
    const { controller, fields } = fixture(async (_, options) => reply(JSON.parse(options.body).ids));
    assert.equal(await controller.open(ids), true);
    assert.equal(fields["comparison-images"].children.length, count);
    const expected = reply(ids).rows;
    for (const [rowIndex, row] of fields["comparison-rows"].children.entries()) {
      assert.equal(row.children.length, count + 1);
      for (const [index, cell] of row.children.slice(1).entries()) {
        assert.equal(cell.data.label, `compareImage ${index + 1}`);
        const value = expected[rowIndex].values[index];
        assert.equal(cell.textContent, value === null ? "compareUnknown" : value === "" ? "compareEmpty" : String(value));
      }
    }
  }
});

test("手机图片标签使用当前语言，长参数值完整保留", async () => {
  const ids = ["image-1", "image-2", "image-3", "image-4"], value = reply(ids);
  value.items[0].fields.prompt = "不间断提示词".repeat(2000);
  value.items[1].fields.prompt = "🦊".repeat(16000);
  value.items[0].fields.model = "long-unbroken-model-name-".repeat(10);
  value.rows = COMPARISON_FIELDS.map(field => { const values = value.items.map(item => item.fields[field] ?? null); return { field, values, different:values.some(item => item !== values[0]) }; });
  for (const label of ["图片", "Image"]) {
    const t = key => ({ compareImage:label, compareUnknown:"未知", compareEmpty:"空" }[key] ?? key);
    const { controller, fields } = fixture(async () => value, async () => {}, t);
    assert.equal(await controller.open(ids), true);
    for (const row of fields["comparison-rows"].children) {
      assert.deepEqual(row.children.slice(1).map(cell => cell.data.label), ids.map((_, index) => `${label} ${index + 1}`));
    }
    const prompt = fields["comparison-rows"].children[0];
    assert.equal(prompt.children[1].textContent, value.items[0].fields.prompt);
    assert.equal(prompt.children[2].textContent, value.items[1].fields.prompt);
    assert.equal(fields["comparison-rows"].children[2].children[1].textContent, value.items[0].fields.model);
    assert.deepEqual(fields["comparison-images"].children.map(card => card.children[2].data.roll), ids);
  }
});

test("comparison only reads and renders known rows, without changing gallery selection", async () => {
  const calls = [];
  const { controller, fields } = fixture(async (path, options) => { calls.push([path,JSON.parse(options.body)]); return reply(); });
  const ids = ["a","b"];
  assert.equal(await controller.open(ids), true);
  assert.deepEqual(ids, ["a","b"]);
  assert.deepEqual(calls, [["/gallery/compare",{ids}]]);
  assert.equal(fields["comparison-images"].children.length, 2);
  assert.equal(fields["comparison-rows"].children.find(row => row.children[0].textContent === "compareField_seed").children[2].textContent, "compareUnknown");
});
test("late comparison cannot replace a newer chosen pair", async () => {
  const slow = deferred(); let firstSignal;
  const { controller, fields } = fixture(async (_, options) => { const ids = JSON.parse(options.body).ids; if (ids[0] === "a") { firstSignal = options.signal; return slow.promise; } return reply(ids); });
  const old = controller.open(["a","b"]);
  await controller.open(["c","d"]);
  slow.resolve(reply()); await old;
  assert.equal(firstSignal.aborted, true);
  assert.equal(fields["comparison-images"].children[0].children[2].data.roll, "c");
});
test("closing aborts pending comparison and prevents late rendering", async () => {
  const slow = deferred();
  const { controller, fields, dialog } = fixture(() => slow.promise);
  const promise = controller.open(["a","b"]); controller.close(); slow.resolve(reply()); await promise;
  assert.equal(dialog.open, false);
  assert.equal(fields["comparison-images"].children.length, 0);
});
test("choosing one image only prepares and copies, and overlapping clicks never generate", async () => {
  const slow = deferred(), calls = [], copied = [];
  const { controller, fields } = fixture(async (path, options) => { calls.push([path,JSON.parse(options.body)]); return path === "/gallery/compare" ? reply() : slow.promise; }, text => copied.push(text));
  await controller.open(["a","b"]);
  const pending = controller.prepare("a"); assert.equal(await controller.prepare("a"), false);
  slow.resolve({count:1, request:{seed:0}, source_roll:{kind:"gallery",id:"a"}}); await pending;
  assert.deepEqual(calls[1], ["/roll/prepare",{source_kind:"gallery",source:"a",count:1,seed:0}]);
  assert.equal(calls.length, 2); assert.equal(copied.length, 1);
  assert.equal(fields["comparison-status"].textContent, "comparePrepared");
});
test("wrong preparation source cannot copy or start a new request", async () => {
  const copied = [], calls = [];
  const { controller, fields } = fixture(async path => { calls.push(path); return path === "/gallery/compare" ? reply() : {count:1,request:{seed:0},source_roll:{kind:"gallery",id:"foreign"}}; }, text => copied.push(text));
  await controller.open(["a","b"]); assert.equal(await controller.prepare("a"), false);
  assert.deepEqual(copied, []); assert.equal(calls.length, 2);
  assert.equal(fields["comparison-status"].textContent, "compareResponseError");
});
test("busy or unknown image cannot prepare a reroll", async () => {
  const { controller, setBusy } = fixture(async () => reply());
  await controller.open(["a","b"]); assert.equal(await controller.prepare("other"), false);
  setBusy(true); assert.equal(await controller.prepare("a"), false); assert.equal(await controller.open(["a","b"]), false);
});
