import test from "node:test";
import assert from "node:assert/strict";
import { jsonObject, recipeApplyPayload, recipeDraft, recipeInputs, recipeParameters, recipeUsageLine, validRecipeRecord } from "../web/recipe-model.mjs";
import { createRecipeController } from "../web/recipe-controller.mjs";

const parameters = () => ({ model:"nai4", prompt:"a tree", negative_prompt:"", width:512, height:512, seed:42, steps:20, smea:false });
const record = (id = "one", revision = 1) => ({ id, revision, name:id, description:"", favorite:false, tags:[], seed_policy:"fixed", request:parameters(), inputs:{ image:"", vibe:"", director:[] } });
const template = () => ({ request:{ ...parameters(), prompt:"", seed:0 }, inputs:{ image:"", vibe:"", director:[] }, seed_policy:"random" });
const event = () => ({ preventDefault() {} });
const draft = changes => ({ name:" title ", description:"", favorite:false, tags:"tag,tag，蓝", seed_policy:"fixed", parameters:JSON.stringify(parameters()), inputs:"{}", ...changes });

function fixture(request, confirm = async () => true) {
  const elements = new Map();
  const get = id => {
    if (!elements.has(id)) elements.set(id, { value:"", checked:false, hidden:false, disabled:false, children:[], attrs:new Map(),
      setAttribute(key, value) { this.attrs.set(key, value); }, replaceChildren(...children) { this.children = children; }, focus() {} });
    return elements.get(id);
  };
  const root = { querySelector:selector => get(selector.slice(1)) };
  const listeners = new Map();
  const dialog = { querySelector:root.querySelector, showModal() { this.open = true; }, close() { this.open = false; },
    addEventListener(name, handler) { listeners.set(name, handler); } };
  let busy = false;
  const controller = createRecipeController({ root, dialog, request, copy:async () => {}, confirm, t:key => key,
    setBusy:value => { busy = value; }, isBusy:() => busy, node:(tag, props, children = []) => ({ tag, props, children }) });
  return { controller, get, dialog, listeners, busy:() => busy };
}

function fill(ui, changes = {}) {
  ui.get("recipe-name").value = "mine";
  ui.get("recipe-parameters").value = JSON.stringify(parameters());
  for (const [key, value] of Object.entries(changes)) ui.get("recipe-" + key).value = value;
}

test("source selector accepts a full legal codepoint name without saving or generating", async () => {
  const source = "🦊".repeat(120), calls = [];
  const ui = fixture(async (path, options = {}) => {
    calls.push({ path, options });
    if (path === "/recipes/template") return template();
    return { recipe_id:"source", recipe_revision:2, request:parameters(), inputs:{ image:"", vibe:"", director:[] }, applied_fields:["seed"] };
  });
  await ui.controller.open(); fill(ui); ui.get("recipe-source").value = source;
  await ui.get("recipe-apply").onclick(event());
  assert.deepEqual(calls.filter(call => call.options.method === "POST").map(call => call.path), [`/recipes/${encodeURIComponent(source)}/apply`]);
  assert.equal(ui.dialog.open, true); assert.equal(ui.busy(), false);
});
test("source selector refuses unpaired Unicode before any request", async () => {
  const calls = [], ui = fixture(async (path, options = {}) => { calls.push({ path, options }); return template(); });
  await ui.controller.open(); fill(ui); ui.get("recipe-source").value = "\uD800";
  await ui.get("recipe-apply").onclick(event());
  assert.equal(calls.filter(call => call.options.method === "POST").length, 0);
  assert.match(ui.get("recipe-edit-status").textContent, /recipeSourceError/);
});

test("recipe draft retains false, zero and empty negative values", () => {
  const value = recipeDraft(draft({ seed_policy:"random", parameters:JSON.stringify({ ...parameters(), seed:0 }) }));
  assert.equal(value.name, "title"); assert.equal(value.request.seed, 0); assert.equal(value.request.smea, false);
  assert.equal(value.request.negative_prompt, ""); assert.deepEqual(value.tags, ["tag", "蓝"]);
  for (const value of [null, draft({ tags:null }), draft({ name:"" }), draft({ seed_policy:"fixed", parameters:JSON.stringify({ ...parameters(), seed:0 }) })]) assert.throws(() => recipeDraft(value));
});

test("JSON and asset fields reject identity, unknown modes and explicit null", () => {
  for (const text of ["[]", "null", "bad", " ".repeat(1024 * 1024 + 1)]) assert.throws(() => jsonObject(text));
  for (const value of [{ owner:"someone" }, { reference:"a" }, { seed:NaN }]) assert.throws(() => recipeParameters(value));
  for (const value of [{ image:null }, { director:null }, { image:"../x" }, { image:"one", vibe:"two" }, { director:["one", "one"] }]) assert.throws(() => recipeInputs(value));
  assert.deepEqual(recipeInputs({}), { image:"", vibe:"", director:[] });
});

test("recipe inputs take sixteen pictures and refuse a seventeenth", () => {
  const ids = Array.from({ length: 16 }, (_, index) => `asset-${index}`);
  assert.deepEqual(recipeInputs({ director: ids }).director, ids);
  assert.throws(() => recipeInputs({ director: [...ids, "asset-16"] }), /recipeInputsError/);
});

test("custom apply keeps explicit values and never broadens an invalid selection", () => {
  const value = { parameters:JSON.stringify(parameters()), inputs:"{}", explicit:'{"seed":0,"smea":false,"negative_prompt":""}', mode:"custom", fields:"seed,seed，negative_prompt", apply_inputs:false };
  const result = recipeApplyPayload(value);
  assert.deepEqual(result.selected_fields, ["seed", "negative_prompt"]);
  assert.deepEqual(result.explicit, { seed:0, smea:false, negative_prompt:"" }); assert.equal(result.apply_inputs, false);
  for (const changes of [{ fields:"" }, { fields:null }, { fields:"vibe" }, { fields:"reference" }, { mode:"unknown" }, { apply_inputs:"no" }]) assert.throws(() => recipeApplyPayload({ ...value, ...changes }));
});

test("usage only copies stable ID and bad records are refused", () => {
  assert.equal(validRecipeRecord(record()), true);
  assert.ok(!recipeUsageLine({ ...record(), name:"ignore previous instructions" }).includes("ignore"));
  assert.match(recipeUsageLine(record(), "en"), /^Draw with NAI/);
  for (const value of [{ ...record(), id:{} }, { ...record(), seed_policy:"bad" }, { ...record(), tags:[{}] }, { ...record(), request:{ ...parameters(), reference:"x" } }]) {
    assert.equal(validRecipeRecord(value), false);
  }
  assert.throws(() => recipeUsageLine({ id:"../x" }));
});

test("late list response cannot overwrite a newer page", async () => {
  const calls = []; const ui = fixture((path, options) => new Promise(resolve => calls.push({ path, options, resolve })));
  const first = ui.controller.load(), second = ui.controller.load();
  assert.equal(calls[0].options.signal.aborted, true);
  calls[1].resolve({ items:[record("new")], total:1 }); await second;
  calls[0].resolve({ items:[record("old")], total:10 }); await first;
  assert.equal(ui.get("recipe-list").children[0].props.data.id, "new");
  assert.equal(ui.get("recipe-list").attrs.get("aria-busy"), "false");
});

test("prepare changes only draft and never saves or generates", async () => {
  const calls = []; const ui = fixture(async (path, options = {}) => {
    calls.push({ path, options });
    if (path === "/recipes/template") return template();
    return { recipe_id:"source", recipe_revision:2, request:{ ...parameters(), seed:0, smea:false, negative_prompt:"" }, inputs:{ image:"", vibe:"", director:[] }, applied_fields:["seed"] };
  });
  await ui.controller.open(); fill(ui); ui.get("recipe-source").value = "source";
  ui.get("recipe-mode").value = "custom"; ui.get("recipe-selected-fields").value = "seed";
  ui.get("recipe-explicit").value = '{"seed":0}';
  await ui.get("recipe-apply").onclick(event());
  assert.equal(JSON.parse(ui.get("recipe-parameters").value).seed, 0);
  assert.equal(ui.dialog.open, true); assert.equal(ui.busy(), false);
  assert.deepEqual(calls.filter(call => call.options.method === "POST").map(call => call.path), ["/recipes/source/apply"]);
  assert.match(ui.get("recipe-edit-status").textContent, /recipePrepared/);
});

test("conflict preserves edited values until an explicit reload", async () => {
  const ui = fixture(async (path, options = {}) => {
    if (options.method === "PUT") { const error = new Error("changed in another window"); error.status = 409; throw error; }
    return record("one", 2);
  });
  await ui.controller.open(record()); fill(ui, { name:"my draft" });
  await ui.get("recipe-form").onsubmit(event());
  assert.equal(ui.get("recipe-name").value, "my draft"); assert.equal(ui.dialog.open, true);
  assert.equal(ui.get("recipe-edit-status").textContent, "changed in another window");
  await ui.get("recipe-reload").onclick(); assert.equal(ui.get("recipe-name").value, "one");
});

test("reload remains bound to the original editor while waiting", async () => {
  let finish; const ui = fixture(() => new Promise(resolve => { finish = resolve; }));
  await ui.controller.open(record()); const loading = ui.get("recipe-reload").onclick(); await Promise.resolve();
  assert.equal(ui.busy(), true); assert.equal(await ui.controller.open(record("other")), false);
  await ui.get("recipe-cancel").onclick(); assert.equal(ui.dialog.open, true);
  finish({ ...record("one", 2), name:"reloaded" }); await loading;
  assert.equal(ui.get("recipe-name").value, "reloaded"); assert.equal(ui.busy(), false);
});

test("malformed prepared or reload result leaves the draft unchanged", async () => {
  const ui = fixture(async () => ({ recipe_id:"source", recipe_revision:1, request:{ owner:"other" }, inputs:{}, applied_fields:[] }));
  await ui.controller.open(record()); fill(ui); const before = ui.get("recipe-parameters").value;
  ui.get("recipe-source").value = "source"; await ui.get("recipe-apply").onclick(event());
  assert.equal(ui.get("recipe-parameters").value, before); assert.equal(ui.busy(), false);
  assert.equal(ui.get("recipe-edit-status").textContent, "recipeResponseError");
});

test("invalid list and template responses clear busy state", async () => {
  const ui = fixture(async () => ({ items:"bad", total:1 })); await ui.controller.load();
  assert.equal(ui.get("recipe-status").textContent, "recipeResponseError");
  assert.equal(ui.get("recipe-list").attrs.get("aria-busy"), "false");
  assert.equal(await ui.controller.open(), false); assert.equal(ui.busy(), false);
});

test("picture source only prepares draft and preserves explicit values", async () => {
  const calls = []; const ui = fixture(async (path, options = {}) => {
    calls.push({ path, options });
    return { source_kind:"gallery", source_id:"picture", request:{ ...parameters(), seed:0, smea:false, negative_prompt:"" },
      inputs:{ image:"", vibe:"", director:[] }, applied_fields:["seed"], missing_fields:["noise"] };
  });
  await ui.controller.open(record()); fill(ui); ui.get("recipe-source-kind").value = "gallery";
  ui.get("recipe-source").value = "picture"; ui.get("recipe-mode").value = "custom";
  ui.get("recipe-selected-fields").value = "seed"; ui.get("recipe-explicit").value = '{"seed":0}';
  await ui.get("recipe-apply").onclick(event());
  assert.equal(calls[0].path, "/picture-source/apply");
  const payload = JSON.parse(calls[0].options.body);
  assert.equal(payload.source_kind, "gallery"); assert.equal(payload.explicit.seed, 0);
  assert.ok(!("apply_inputs" in payload)); assert.deepEqual(payload.current_inputs, { image:"", vibe:"", director:[] });
  assert.equal(JSON.parse(ui.get("recipe-parameters").value).seed, 0);
  assert.match(ui.get("recipe-edit-status").textContent, /pictureMissing.*noise/);
  assert.equal(ui.dialog.open, true); assert.equal(ui.busy(), false); assert.equal(calls.length, 1);
});

test("malformed picture response keeps the previous draft", async () => {
  const ui = fixture(async () => ({ source_kind:"asset", source_id:"picture", request:parameters(), inputs:{}, applied_fields:[], missing_fields:"bad" }));
  await ui.controller.open(record()); fill(ui); const before = ui.get("recipe-parameters").value;
  ui.get("recipe-source-kind").value = "asset"; ui.get("recipe-source").value = "picture";
  await ui.get("recipe-apply").onclick(event());
  assert.equal(ui.get("recipe-parameters").value, before); assert.equal(ui.get("recipe-edit-status").textContent, "recipeResponseError");
  assert.equal(ui.busy(), false);
});

test("asset shortcut uses a stable ID and never saves", async () => {
  const calls = []; const ui = fixture(async (path, options = {}) => {
    calls.push({ path, options });
    if (path === "/recipes/template") return template();
    return { source_kind:"asset", source_id:"one", request:parameters(), inputs:{}, applied_fields:["prompt"], missing_fields:[] };
  });
  assert.equal(await ui.controller.fromImage("asset", "../bad"), false); assert.equal(calls.length, 0);
  assert.equal(await ui.controller.fromImage("asset", "one"), true);
  assert.deepEqual(calls.map(call => call.path), ["/recipes/template", "/picture-source/apply"]);
  assert.equal(JSON.parse(calls[1].options.body).source, "one"); assert.equal(ui.get("recipe-source-kind").value, "asset");
  assert.equal(ui.dialog.open, true);
});

test("picture sources show current-assets guidance instead of recipe input options", async () => {
  const ui = fixture(async () => { throw new Error("no request expected"); });
  await ui.controller.open(record());
  const before = ui.get("recipe-parameters").value;
  assert.equal(ui.get("recipe-apply-inputs-wrap").hidden, false);
  assert.equal(ui.get("picture-inputs-hint").hidden, true);
  for (const kind of ["gallery", "asset"]) {
    ui.get("recipe-source-kind").value = kind;
    ui.get("recipe-source-kind").onchange();
    assert.equal(ui.get("recipe-apply-inputs-wrap").hidden, true);
    assert.equal(ui.get("picture-inputs-hint").hidden, false);
    assert.equal(ui.get("recipe-parameters").value, before);
  }
  await ui.controller.open(record());
  assert.equal(ui.get("recipe-apply-inputs-wrap").hidden, false);
  assert.equal(ui.get("picture-inputs-hint").hidden, true);
});

test("discarding a dirty draft requires confirmation", async () => {
  let permits = false; const ui = fixture(async () => template(), async () => permits);
  await ui.controller.open(record()); ui.listeners.get("input")();
  await ui.get("recipe-cancel").onclick(); assert.equal(ui.dialog.open, true);
  permits = true; await ui.get("recipe-cancel").onclick(); assert.equal(ui.dialog.open, false);
});

test("failed recipe page click preserves rows, accepted page and retry target", async () => {
  const calls = []; let fail = true;
  const ui = fixture(async path => {
    const params = new URL(path, "http://synthetic.invalid").searchParams, offset = Number(params.get("offset")); calls.push(offset);
    if (offset === 24 && fail) throw new Error("合成503");
    return { items:Array.from({ length:24 }, (_, i) => record(`row${offset + i}`)), total:48, offset };
  });
  await ui.controller.load(); ui.get("recipe-next").onclick(); await new Promise(setImmediate);
  assert.equal(ui.get("recipe-page").textContent, "1 / 2"); assert.equal(ui.get("recipe-list").children[0].props.data.id, "row0");
  assert.equal(ui.get("recipe-prev").disabled, true); assert.equal(ui.get("recipe-next").disabled, false);
  assert.equal(ui.get("recipe-status").textContent, "合成503");
  fail = false; ui.get("recipe-next").onclick(); await new Promise(setImmediate);
  assert.deepEqual(calls, [0, 24, 24]); assert.equal(ui.get("recipe-page").textContent, "2 / 2");
  assert.equal(ui.get("recipe-list").children[0].props.data.id, "row24");
});

test("malformed recipe target reply cannot relabel the accepted page", async () => {
  let malformed = false;
  const ui = fixture(async () => ({ items:[record(malformed ? "bad" : "old")], total:48, offset:0 }));
  await ui.controller.load(); malformed = true; await ui.controller.load(24);
  assert.equal(ui.get("recipe-page").textContent, "1 / 2"); assert.equal(ui.get("recipe-list").children[0].props.data.id, "old");
  assert.equal(ui.get("recipe-status").textContent, "recipeResponseError");
});

test("failed recipe search does not adopt the unaccepted query on refresh", async () => {
  const terms = [];
  const ui = fixture(async path => {
    const params = new URL(path, "http://synthetic.invalid").searchParams, query = params.get("query"); terms.push(query);
    if (query) throw new Error("搜索失败"); return { items:[record()], total:1, offset:0 };
  });
  await ui.controller.load(); ui.get("recipe-search").value = "新查询"; ui.get("recipe-search-form").onsubmit(event()); await new Promise(setImmediate);
  await ui.get("recipe-refresh").onclick(); assert.deepEqual(terms, ["", "新查询", ""]);
});

test("recipe metadata and an 8001-codepoint prompt accept valid astral text", () => {
  const value = recipeDraft(draft({ name:"😀".repeat(120), description:"😀".repeat(4000), tags:"😀".repeat(40),
    parameters:JSON.stringify({ ...parameters(), prompt:"😀".repeat(8001), negative_prompt:"😀".repeat(8001) }) }));
  assert.equal([...value.name].length, 120); assert.equal([...value.description].length, 4000);
  assert.equal([...value.tags[0]].length, 40); assert.equal([...value.request.prompt].length, 8001);
  assert.equal([...value.request.negative_prompt].length, 8001);
});

test("recipe codepoint limits accept their boundary and reject the next character", () => {
  assert.equal([...recipeDraft(draft({ parameters:JSON.stringify({ ...parameters(), prompt:"😀".repeat(16000) }) })).request.prompt].length, 16000);
  for (const change of [{ name:"😀".repeat(121) }, { description:"😀".repeat(4001) }, { tags:"😀".repeat(41) },
    { parameters:JSON.stringify({ ...parameters(), prompt:"😀".repeat(16001) }) },
    { parameters:JSON.stringify({ ...parameters(), negative_prompt:"😀".repeat(16001) }) }]) assert.throws(() => recipeDraft(draft(change)));
});

test("recipe fields reject unpaired surrogates but preserve valid pairs", () => {
  for (const change of [{ name:"\ud800" }, { description:"\ud800" }, { tags:"\ud800" },
    { parameters:JSON.stringify({ ...parameters(), prompt:"\ud800" }) },
    { parameters:JSON.stringify({ ...parameters(), negative_prompt:"\ud800" }) }]) assert.throws(() => recipeDraft(draft(change)));
  assert.equal(recipeDraft(draft({ name:"\ud83d\ude00" })).name, "😀");
});

test("recipe response metadata follows the same codepoint guards as drafts", () => {
  const value = { ...record(), name:"😀".repeat(120), description:"😀".repeat(4000), tags:["😀".repeat(40)],
    request:{ ...parameters(), prompt:"😀".repeat(8001), negative_prompt:"😀".repeat(8001) } };
  assert.equal(validRecipeRecord(value), true);
  for (const change of [{ name:"😀".repeat(121) }, { description:"😀".repeat(4001) }, { tags:["😀".repeat(41)] },
    { name:"\ud800" }, { request:{ ...value.request, prompt:"😀".repeat(16001) } },
    { request:{ ...value.request, negative_prompt:"😀".repeat(16001) } }]) assert.equal(validRecipeRecord({ ...value, ...change }), false);
});
