import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { applyPresetPatch, createDefaultDrafts } from "../web/preset-state.mjs";
import { createViewerState } from "../web/viewer-state.mjs";
import { createPageOwnership } from "../web/page-state.mjs";
import { boundedText, textLength } from "../web/text-model.mjs";
import { validateEntry } from "../web/studio-model.mjs";
import { composition, filterGallery, galleryModels, galleryParamLine, galleryParams, fullPromptText, importDocument, moveItem, matches, freshId, pageTarget, refines, searchTerms, searchText, selectVisible,
  splitTags, joinTags, tagWeight, setTagWeight, bumpTagWeight, dropTag, TABS, DEFAULT_TAB, nextTab, openTab, referenceLine,
  loadConnections, dumpConnections } from "../web/studio-model.mjs";

const style = { id:"style", name:"挂机", model:"nai4", artist_prompt:"1.4::artist:yun cao bing::, -2::artist collaboration::,", negative_prompt:"", preview_prompt:"a tree", preview_size:"832x1216", description:"" };

test("opening configuration always reloads clean state from the server", async () => {
  const source = await readFile(new URL("../web/studio.js", import.meta.url), "utf8");
  assert.match(source, /async function loadSettings\(\)[\s\S]*?request\("\/config"\)/);
  assert.match(source, /function openConfigDialog\(\)[\s\S]*?return loadSettings\(\);[\s\S]*?\$\("#open-config"\)\.onclick = openConfigDialog;/);
});
test("key edits update the local draft without saving or reloading config", async () => {
  const source = await readFile(new URL("../web/studio.js", import.meta.url), "utf8");
  const start = source.indexOf('  const keyList = node("div", { class:"key-list" });');
  const end = source.indexOf('  const stream = node("input"', start);
  assert.ok(start >= 0 && end > start, "key editor must be present");
  const editor = source.slice(start, end);
  assert.match(editor, /writeConnections\(\)/);
  assert.match(editor, /icons\(keyList\)/);
  assert.doesNotMatch(editor, /\b(?:scheduleConnectionSave|saveConnections(?:Quietly)?|saveSettings|loadSettings|mountSettings|request)\s*\(/);
});
test("weighted styles import and export without rewriting prompts", () => {
  const data = importDocument([style]);
  assert.equal(data.presets[0].artist_prompt, style.artist_prompt);
  assert.equal(data.presets[0].negative_prompt, "");
  assert.equal(importDocument(JSON.parse(JSON.stringify(data))).presets[0].artist_prompt, style.artist_prompt);
});
test("default-only presets preserve auto-append flags through JSON import and merge", () => {
  const source = { ...style, default_only:true, append_quality:true };
  const imported = importDocument({ presets:[source], defaults:{ nai4:source.id } });
  assert.equal(imported.presets[0].default_only, true);
  assert.equal(imported.presets[0].append_quality, true);
  assert.equal(imported.defaults.nai4, source.id);
  assert.equal(importDocument([style]).presets[0].default_only, false);
  assert.equal(importDocument([style]).presets[0].append_quality, false);
  assert.throws(() => importDocument([{ ...style, default_only:"true" }]));
  assert.throws(() => importDocument([{ ...style, append_quality:1 }]));
});
test("old dictionary exports are rejected instead of converted", () => {
  // 只认数组；旧版按「名字→提示词」字典导出的文件整份拒绝，不猜分类也不改名。
  assert.throws(() => importDocument({ presets:{ "青眼":"1.2::blue eyes::" } }), /import/);
  assert.throws(() => importDocument({ style_presets:{ "挂机":"watercolor" } }), /import/);
  assert.throws(() => importDocument({ presets:{ "青眼":"1.2::blue eyes::" }, fragments:[] }), /import/);
});
test("combination is category ordered and search finds prompt text", () => {
  const fragments = [{ id:"shirt", model:"nai4", category:"clothing", prompt:"white shirt" }, { id:"char", model:"nai4", category:"character", prompt:"1.2::blue eyes::" },
    { id:"other", model:"nai5", category:"character", prompt:"green eyes" }];
  assert.equal(composition(fragments, new Set(["shirt", "char", "other"]), "nai4"), "1.2::blue eyes::, white shirt");
  assert.ok(matches(style, "yun cao"));
});
test("search matches every keyword across fields", () => {
  const item = { name:"青眼短发", model:"nai4", artist_prompt:"blue eyes, short hair", prompt:"1girl", description:"cool tone" };
  assert.ok(matches(item, "青眼 短发"));
  assert.ok(matches(item, "blue short"));
  assert.ok(matches(item, "短发,蓝眼") === false);
  assert.ok(!matches(item, "blue long"));
  assert.ok(matches(item, "   "));
});
test("invalid import is rejected before any merge", () => {
  assert.throws(() => importDocument([style, { ...style, model:"invalid" }]));
  assert.throws(() => importDocument({ fragments:[{ name:"bad", category:"wrong", prompt:"test" }] }));
});
test("reorder keeps exact records and fresh IDs work without randomUUID", () => {
  const a = { id:"a" }, b = { id:"b" }, c = { id:"c" };
  assert.deepEqual(moveItem([a,b,c], "b", "c"), [a,c,b]);
  assert.deepEqual(moveItem([a,b,c], "b", "a"), [b,a,c]);
  assert.match(freshId(), /^[a-f0-9]{32}$/);
});
test("shared presets and fragments work under both models", () => {
  const data = importDocument({ presets:[{ ...style, shared:true }] });
  assert.equal(data.presets[0].shared, true);
  const fragments = [{ id:"shared", model:"nai4", shared:true, category:"character", prompt:"red eyes" }];
  assert.equal(composition(fragments, new Set(["shared"]), "nai5"), "red eyes");
});

const row = (id, extra = {}) => ({
  id, name:id, model:"nai4", kind:"presets", category:"style", shared:false, favorite:false,
  artist_prompt:"", negative_prompt:null, prompt:undefined, description:"", ...extra,
});

test("search text covers every searched field once, lower-cased", () => {
  assert.equal(
    searchText({ name:"Title", description:"Desc", artist_prompt:"Prompt", negative_prompt:null, prompt:undefined, category:"scene" }),
    "title\ndesc\nprompt\n\n\nscene",
  );
  assert.equal(searchText({}), "\n\n\n\n\n");
  assert.equal(searchText({ name:"Blue Eyes", artist_prompt:"1.2::artist:x::" }), "blue eyes\n\n1.2::artist:x::\n\n\n");
});

test("query terms are lower-cased, split on separators and de-duplicated", () => {
  assert.deepEqual(searchTerms("Blue,  eyes，blue"), ["blue", "eyes"]);
  assert.deepEqual(searchTerms("   "), []);
  assert.deepEqual(searchTerms(""), []);
});

test("only an extended query may reuse the previous result set", () => {
  assert.equal(refines("blue", "blue eyes"), true);
  assert.equal(refines("blu", "blue"), true);
  assert.equal(refines("blue", "blue,eyes"), true);
  assert.equal(refines("blue", "blue"), false);
  assert.equal(refines("", "blue"), false);
  assert.equal(refines("blue eyes", "blue"), false);
  assert.equal(refines("blue", "green"), false);
});

test("visible rows honour model, category, favorites and default-only rules", () => {
  const rows = [
    row("a", { artist_prompt:"blue eyes" }),
    row("b", { model:"nai5", artist_prompt:"blue sky" }),
    row("c", { shared:true, favorite:true, artist_prompt:"green grass" }),
    row("d", { kind:"fragments", category:"character", prompt:"blue hair" }),
    row("e", { default_only:true, artist_prompt:"blue quality" }),
  ];
  const pick = (options, previous) => selectVisible(rows, { model:"nai4", hideDefaultOnly:true, ...options }, previous).map(item => item.id);
  assert.deepEqual(pick({ category:"all" }), ["a", "c", "d"]);
  assert.deepEqual(pick({ category:"character" }), ["d"]);
  assert.deepEqual(pick({ category:"style" }), ["a", "c"]);
  assert.deepEqual(pick({ category:"all", favoritesOnly:true }), ["c"]);
  assert.deepEqual(pick({ category:"all", query:"blue" }), ["a", "d"]);
  assert.deepEqual(pick({ category:"all", query:"blue hair" }), ["d"]);
  assert.deepEqual(pick({ category:"all", query:"  " }), ["a", "c", "d"]);
  assert.deepEqual(pick({ category:"all", query:"BLUE" }), ["a", "d"]);
  assert.deepEqual(pick({ category:"all", query:"green" }), ["c"]);
  // default-only rows stay out even when they match the query
  assert.deepEqual(pick({ category:"all", query:"quality" }), []);
  // without hideDefaultOnly the model/category rules still apply; the shared row
  // appears under both models
  assert.deepEqual(selectVisible(rows, { model:"nai5", category:"all" }).map(item => item.id), ["b", "c"]);
});

test("narrowing a query row by row matches a full scan of every prefix", () => {
  const rows = Array.from({ length: 300 }, (_, index) => row(`r${index}`, {
    model: index % 3 ? "nai4" : "nai5",
    artist_prompt: ["blue eyes, short hair", "blue sky over water", "green eyes", "red sky"][index % 4],
    description: `entry ${index}`,
  }));
  const query = "blue eyes";
  let previous = null;
  for (let end = 1; end <= query.length; end += 1) {
    const next = query.slice(0, end);
    const narrowed = selectVisible(rows, { model:"nai4", category:"all", query:next }, previous);
    const direct = selectVisible(rows, { model:"nai4", category:"all", query:next }, null);
    assert.deepEqual(narrowed.map(item => item.id), direct.map(item => item.id), `prefix ${JSON.stringify(next)}`);
    previous = { rows:narrowed, query:next };
  }
  // deleting characters is not an extension: the caller must scan again
  assert.deepEqual(selectVisible(rows, { model:"nai4", category:"all", query:"blue" }, { rows:previous.rows, query:query }).length,
    selectVisible(rows, { model:"nai4", category:"all", query:"blue" }, null).length);
});

test("typed page numbers clamp to the real range and reject junk", () => {
  assert.deepEqual(pageTarget("3", 381, 1), { page:3, valid:true, clamped:false });
  assert.deepEqual(pageTarget("9999", 381, 1), { page:381, valid:true, clamped:true });
  assert.deepEqual(pageTarget("0", 381, 7), { page:1, valid:true, clamped:true });
  assert.deepEqual(pageTarget(" 12 ", 381, 1), { page:12, valid:true, clamped:false });
  assert.deepEqual(pageTarget("5", 1, 1), { page:1, valid:true, clamped:true });
  assert.equal(pageTarget("1e3", 381, 4).page, 4);
  assert.equal(pageTarget("999999999999999999999999", 381, 1).page, 381);
  for (const junk of ["", "   ", "abc", "-2", "1.5", "3px", "Infinity", null, undefined]) {
    const result = pageTarget(junk, 381, 7);
    assert.deepEqual(result, { page:7, valid:false, clamped:false }, String(junk));
    assert.equal(pageTarget(junk, 381, 999).page, 381);
  }
});

test("gallery filters stay on the loaded page and combine cleanly", () => {
  const items = [
    { id:"a", model:"nai-diffusion-4-5-full", prompt:"blue forest", favorite:true },
    { id:"b", model:"nai-diffusion-4-5-full", prompt:"red city", favorite:false, fallback_from:"fair", provider:"lh" },
    { id:"c", model:"nai-diffusion-5-full", prompt:"Blue sky", favorite:false },
    { id:"d", model:"nai-diffusion-5-full", prompt:"green", favorite:true, fallback_from:"lh", provider:"official" },
  ];
  const ids = (options) => filterGallery(items, options).map(item => item.id);
  assert.deepEqual(ids(), ["a", "b", "c", "d"]);
  assert.deepEqual(ids({ mode:"favorites" }), ["a", "d"]);
  assert.deepEqual(ids({ model:"nai-diffusion-5-full" }), ["c", "d"]);
  assert.deepEqual(ids({ model:"nai-diffusion-4-5-full", mode:"favorites" }), ["a"]);
  assert.deepEqual(ids({ family:"nai5" }), ["c", "d"]);
  assert.deepEqual(ids({ query:"BLUE" }), ["a", "c"]);
  assert.deepEqual(ids({ query:"blue", mode:"favorites" }), ["a"]);
  assert.deepEqual(ids({ mode:"favorites", favoritesOnly:true, query:"zzz" }), []);
  // unknown values fall through instead of hiding everything
  assert.deepEqual(ids({ mode:"nope" }), ["a", "b", "c", "d"]);
  assert.deepEqual(ids({ family:"nope" }), ["a", "b", "c", "d"]);
});

test("gallery model selector only lists models present on the page", () => {
  assert.deepEqual(galleryModels([]), []);
  assert.deepEqual(galleryModels([
    { model:"nai-diffusion-4-5-full" },
    { model:"nai-diffusion-5-full" },
    { model:"" },
    { model:"nai-diffusion-4-5-full" },
    { model:null },
  ]), ["nai-diffusion-4-5-full", "nai-diffusion-5-full"]);
});

test("details panel lists every stored parameter and skips blanks", () => {
  const item = {
    model:"nai-diffusion-4-5-full", width:832, height:1216, steps:23, scale:5.5,
    sampler:"k_euler_ancestral", noise_schedule:"karras", uc_preset:"heavy",
    seed:123456789, provider:"lh", fallback_from:"fair",
  };
  assert.deepEqual(galleryParams(item), [
    ["galleryModel", "nai-diffusion-4-5-full"],
    ["gallerySize", "832×1216"],
    ["gallerySteps", "23"],
    ["galleryScale", "5.5"],
    ["gallerySampler", "k_euler_ancestral"],
    ["galleryNoise", "karras"],
    ["galleryUc", "heavy"],
    ["gallerySeed", "123456789"],
    ["galleryFallback", "fair → lh"],
    ["galleryProvider", "lh"],
  ]);
  // empty values never produce an empty row
  assert.deepEqual(galleryParams({ model:"m", width:512, steps:0, seed:0, scale:"" }),
    [["galleryModel", "m"], ["gallerySteps", "0"], ["gallerySeed", "0"]]);
  assert.deepEqual(galleryParams({ width:512 }), []);
  // The API may send display names next to the ids; those win over the lookup
  // the page does for older payloads.
  assert.deepEqual(
    galleryParams({ ...item, provider_name:"官方", fallback_from_name:"备用" })
      .filter(pair => pair[0] === "galleryFallback" || pair[0] === "galleryProvider"),
    [["galleryFallback", "备用 → 官方"], ["galleryProvider", "官方"]],
  );
});

test("the detail pane never reports where the negative text came from", () => {
  const row = { model:"m", negative_prompt:"lowres, bad hands", negative_source:"image" };
  // Provenance is an implementation detail of the metadata reader; the pane
  // shows the UC preset name only.
  for (const variant of [row, { ...row, negative_source:"request" }, { ...row, negative_source:"" }]) {
    assert.deepEqual(galleryParams(variant).filter(pair => pair[0] === "galleryUcSource"), []);
  }
});

test("the copied parameter line is one re-pasteable request summary", () => {
  const item = {
    id:"x", model:"nai-diffusion-5-full", width:1216, height:832, steps:28, scale:4.5,
    sampler:"euler", noise_schedule:"native", uc_preset:"humanFocus", seed:42,
  };
  assert.equal(galleryParamLine(item),
    "model=nai-diffusion-5-full, size=1216x832, steps=28, cfg=4.5, sampler=euler, noise=native, uc=humanFocus, seed=42");
  const fallback = { ...item, provider:"lh", fallback_from:"fair" };
  assert.equal(galleryParamLine(fallback).split(", ").at(-1), "fallback=fair->lh");
  assert.equal(galleryParamLine({ ...fallback, provider_name:"LH", fallback_from_name:"Fair" }).split(", ").at(-1),
    "fallback=Fair->LH");
  assert.equal(galleryParamLine({ prompt:"only a prompt" }), "");
});

test("full prompt puts the positive text first and labels the negative half", () => {
  assert.equal(fullPromptText("blue eyes, short hair", "lowres, bad hands"),
    "blue eyes, short hair\n\nNegative:\nlowres, bad hands");
  assert.equal(fullPromptText("  blue eyes ", " lowres "),
    "blue eyes\n\nNegative:\nlowres");
});

test("positive-only full prompt has no empty negative section", () => {
  assert.equal(fullPromptText("blue eyes", ""), "blue eyes");
  assert.equal(fullPromptText("blue eyes", "   "), "blue eyes");
  assert.equal(fullPromptText("blue eyes", null), "blue eyes");
  assert.equal(fullPromptText("  blue eyes  ", undefined), "blue eyes");
});

test("negative-only full prompt has no empty positive section", () => {
  assert.equal(fullPromptText("", "lowres, bad hands"), "lowres, bad hands");
  assert.equal(fullPromptText(undefined, "lowres"), "lowres");
  assert.equal(fullPromptText("  ", " lowres "), "lowres");
});

test("a full prompt with nothing in it copies an empty string", () => {
  assert.equal(fullPromptText("", ""), "");
  assert.equal(fullPromptText(null, undefined), "");
  assert.equal(fullPromptText("   ", "\n"), "");
});

test("当前三协议往返保留，旧名称不会再映射为原生", () => {
  const raw = JSON.stringify([
    { id:"a", name:"官方", protocol:"novelai" },
    { id:"b", name:"OpenAI", protocol:"openai" },
    { id:"c", name:"原生", protocol:"native" },
    { id:"d", name:"旧名称", protocol:"novelai-relay" },
    { id:"e", name:"异类", protocol:"gemini" },
  ]);
  const loaded = loadConnections(raw);
  const expected = ["novelai", "openai", "native", "openai", "openai"];
  assert.deepEqual(loaded.map(item => item.protocol), expected);
  const dumped = JSON.parse(dumpConnections(loaded));
  assert.deepEqual(dumped.map(item => item.protocol), expected);
  assert.equal(loadConnections(dumpConnections(loaded))[2].protocol, "native");
});

test("旧单Key不转换，当前多Key、代理和成本控制保存完整", () => {
  const legacy = loadConnections(JSON.stringify([{ id:"a", api_key:" synthetic-obsolete " }]));
  assert.deepEqual(legacy[0].keys, []);
  assert.equal("api_key" in JSON.parse(dumpConnections(legacy))[0], false);

  const many = loadConnections(JSON.stringify([
    { id:"a", keys:["k1", " ", "k2"], proxy:"http://127.0.0.1:7890", cost_limit:false },
  ]));
  assert.deepEqual(many[0].keys, ["k1", "k2"]);
  assert.equal(many[0].cost_limit, false);
  const dumped = JSON.parse(dumpConnections(many))[0];
  assert.deepEqual(dumped.keys, ["k1", "k2"]);
  assert.equal(dumped.proxy, "http://127.0.0.1:7890");
  assert.equal(dumped.cost_limit, false);
  assert.equal(loadConnections(JSON.stringify([dumped]))[0].cost_limit, false);
});

test("settings draws only the result prompt row, never the retired ones", async () => {
  const source = await readFile(new URL("../web/studio.js", import.meta.url), "utf8");
  assert.match(source, /const PROMPT_ROWS = \[\s*\["result_prompt"/);
  assert.doesNotMatch(source, /\["ack_prompt",\s*\{/);
  assert.match(source, /\{\{facts\}\}/);
  for (const retired of ["done_prompt", "failed_prompt", "denied_prompt"]) {
    assert.ok(!source.includes(retired), `studio.js must not mention ${retired}`);
  }
});


test("the prompt splitter never invents or eats characters", () => {
  const prompts = [
    "",
    "blue eyes",
    "1.4::artist:yun cao bing::, -2::artist collaboration::,",
    "a, b, c",
    " 1.2::x::, y ",
    "1.4::a::, b, ||c, d||",
    "0.8::soft light, rim light::, ||red, green, blue||, 1.2::glow::",
  ];
  for (const prompt of prompts) assert.equal(joinTags(splitTags(prompt)), prompt);
  assert.deepEqual(splitTags(""), []);
  assert.equal(joinTags([]), "");
});

test("commas inside a weighted or random block stay inside one tag", () => {
  const tags = splitTags("plain, 1.2::x, y::, ||p, q||");
  assert.equal(tags.length, 3);
  assert.equal(tags[0].body, "plain");
  assert.equal(tags[1].body, "x, y");
  assert.equal(tags[1].weight, 1.2);
  assert.equal(tags[2].random, true);
  assert.equal(tags[2].body, "p, q");
  // a random block is one coloured chip, never three weightless ones
  assert.equal(tags.filter(tag => tag.random).length, 1);
});

test("weight edits clamp to 0.1..2.0 and keep the surrounding text", () => {
  const [tag] = splitTags("1.0::soft light::");
  assert.equal(tagWeight(tag), 1);
  const up = bumpTagWeight(tag, 0.05);
  assert.equal(up.weight, 1.05);
  assert.equal(up.raw, "1.05::soft light::");
  assert.equal(tagWeight(tag), 1, "the original tag is not mutated");
  assert.equal(bumpTagWeight(setTagWeight(tag, 1.98), 0.05).weight, 2);
  assert.equal(setTagWeight(tag, 9).weight, 2);
  assert.equal(setTagWeight(tag, 0).weight, 0.1);
  assert.equal(setTagWeight(tag, 0.333).weight, 0.33);
  const [plain] = splitTags("blue eyes");
  assert.equal(tagWeight(plain), 1);
  assert.equal(bumpTagWeight(plain, 0.05).raw, "1.05::blue eyes::");
});

test("random blocks ignore weight keys and keep their colour", () => {
  const [tag] = splitTags("||red, green||");
  assert.equal(tag.random, true);
  assert.equal(tag.weight, null);
  assert.deepEqual(bumpTagWeight(tag, 0.05), tag);
  assert.deepEqual(setTagWeight(tag, 1.5), tag);
});

test("deleting a chip keeps the separators of the neighbours", () => {
  const tags = splitTags("a, b, c");
  assert.equal(joinTags(dropTag(tags, 1)), "a, c");
  assert.equal(joinTags(dropTag(tags, 9)), "a, b, c");
  assert.equal(joinTags(dropTag(tags, -1)), "a, b, c");
});

test("the chip serialiser round-trips an edited list byte for byte", () => {
  const tags = splitTags("1.4::a::, b, ||c, d||");
  const bumped = tags.map((tag, index) => index === 1 ? bumpTagWeight(tag, -0.05) : tag);
  assert.equal(joinTags(bumped), "1.4::a::, 0.95::b::, ||c, d||");
  // and an untouched list is exactly the input
  assert.equal(joinTags(tags), "1.4::a::, b, ||c, d||");
});

test("tab state machine: known tabs switch, unknown ones cannot blank the page", () => {
  assert.deepEqual(TABS, ["overview", "presets", "assets", "tasks", "gallery", "settings"]);
  assert.equal(DEFAULT_TAB, "overview");
  assert.equal(openTab(), "overview");
  assert.equal(nextTab("overview", "gallery"), "gallery");
  assert.equal(nextTab("gallery", "nope"), "gallery");
  assert.equal(nextTab("bogus", "nope"), "overview");
  assert.equal(nextTab(undefined, undefined), "overview");
  assert.equal(nextTab("settings", "tasks"), "tasks");
  assert.equal(nextTab("", "gallery"), "gallery");
});

test("the page ships a tab button and a panel for every tab", async () => {
  const html = await readFile(new URL("../web/index.html", import.meta.url), "utf8");
  for (const tab of TABS) {
    assert.match(html, new RegExp(`data-tab="${tab}"`), `missing button for ${tab}`);
    assert.match(html, new RegExp(`id="tab-${tab}"`), `missing panel for ${tab}`);
    assert.match(html, new RegExp(`id="tab-button-${tab}"`));
  }
  assert.equal((html.match(/role="tab"/g) || []).length, TABS.length);
});

test("the workbench wires tabs, chips and the reference action", async () => {
  const source = await readFile(new URL("../web/studio.js", import.meta.url), "utf8");
  assert.match(source, /setTab\("overview"\)/);
  assert.match(source, /joinTags\(tags\)/);
  assert.match(source, /attachTagEditor\(field, control\)/);
  assert.match(source, /gallery-reference/);
  assert.ok(!source.includes("/generate"), "the page must not call a route the backend does not serve");
});

test("a reference is one pasteable sentence, never a new request", () => {
  assert.equal(referenceLine({ mode:"style", strength:0.6, sentence:"雨夜的霓虹" }), "引用这张图，风格参考，强度 0.6，画雨夜的霓虹");
  assert.equal(referenceLine({ mode:"edit", strength:0.55, sentence:" 改成白色 " }), "引用这张图，改图，强度 0.55，画改成白色");
  assert.equal(referenceLine({}), "引用这张图，风格参考，强度 0.6，画一张类似的图");
  assert.equal(referenceLine({ strength:9 }).includes("强度 1，"), true);
  assert.equal(referenceLine({ strength:0 }).includes("强度 0.1，"), true);
});

test("a request that never answers gives up instead of locking the page", async () => {
  const source = await readFile(new URL("../web/studio.js", import.meta.url), "utf8");
  assert.match(source, /const REQUEST_TIMEOUT = \d+;/);
  assert.match(source, /async function request\(path, options = \{\}\) \{[\s\S]*?new AbortController\(\)[\s\S]*?setTimeout\(/);
  assert.match(source, /if \(timedOut\) \{/);
  assert.ok(source.includes(`requestTimeout`), "the timeout needs a localized message");
});

// 补强回归直接执行实际状态组件；保存拒绝还执行页面中的真实patch函数。
const stateDocument = () => ({ revision:1, presets:[{ ...style }], fragments:[], defaults:{ nai4:"style", nai5:"" } });
async function patchFixture(request, loadPage = async () => {}, fast = null) {
  const source = await readFile(new URL("../web/studio.js", import.meta.url), "utf8");
  const actual = source.slice(source.indexOf("async function patch("), source.indexOf("async function persist("));
  const build = new Function("initial", "request", "applyPresetPatch", "loadPage", "fast", `
    let data = initial, busy = false, loaded = true; const messages = [];
    const setBusy = value => { busy = value; }, error = value => messages.push(value), t = key => key;
    const invalidateEntries = () => {}, dropPageCache = () => {}, invalidateAll = () => {}, toast = () => {}, render = () => {};
    ${actual}
    return { patch, value:() => data, busy:() => busy, messages };
  `);
  return build(stateDocument(), request, applyPresetPatch, loadPage, fast);
}
for (const status of [409, 422, 503, 0]) test(`rejected preset patch ${status} retains document and cannot commit editor`, async () => {
  const ui = await patchFixture(async () => { throw Object.assign(new Error("合成拒绝"), { status }); });
  const before = ui.value(); let closed = false;
  const saved = await ui.patch([{ op:"upsert", kind:"presets", item:{ ...style, name:"草稿" } }], () => { closed = true; });
  assert.equal(saved, false); assert.equal(closed, false); assert.equal(ui.value(), before);
  assert.equal(ui.value().presets[0].name, style.name); assert.equal(ui.value().revision, 1); assert.equal(ui.busy(), false);
});

test("confirmed preset patch commits once even if subsequent page read fails", async () => {
  let writes = 0, closes = 0;
  const ui = await patchFixture(async () => { writes += 1; return { revision:2 }; }, async () => { throw new Error("读页失败"); }, {});
  assert.equal(await ui.patch([{ op:"upsert", kind:"presets", item:{ ...style, name:"已保存" } }], () => { closes += 1; }), true);
  assert.equal(writes, 1); assert.equal(closes, 1); assert.equal(ui.value().revision, 2); assert.equal(ui.value().presets[0].name, "已保存");
});

test("pure preset operations leave source immutable and clean incompatible defaults", () => {
  const original = stateDocument(), snapshot = JSON.stringify(original);
  const next = applyPresetPatch(original, [{ op:"upsert", kind:"presets", item:{ ...style, model:"nai5", haystack:"旧缓存" } }], 2);
  assert.equal(JSON.stringify(original), snapshot); assert.equal(next.defaults.nai4, ""); assert.ok(!("haystack" in next.presets[0]));
  const shared = applyPresetPatch(original, [{ op:"upsert", kind:"presets", item:{ ...style, model:"nai5", shared:true } }], 2);
  assert.equal(shared.defaults.nai4, "style");
  const favorite = applyPresetPatch(original, [{ op:"favorite", kind:"presets", id:"style", favorite:true }], 2);
  assert.equal(favorite.presets[0].favorite, true); assert.equal(original.presets[0].favorite, undefined);
  assert.equal(applyPresetPatch(original, [{ op:"delete", kind:"presets", ids:["style"] }], 2).defaults.nai4, "");
});

test("move and reorder are candidate operations until server success", () => {
  const original = { ...stateDocument(), fragments:[{ id:"a", category:"scene" }, { id:"b", category:"item" }] };
  const next = applyPresetPatch(original, [{ op:"move", kind:"fragments", ids:["a"], category:"action" }, { op:"reorder", kind:"fragments", ids:["b", "a"] }], 2);
  assert.deepEqual(next.fragments.map(item => item.id), ["b", "a"]); assert.equal(next.fragments[1].category, "action");
  assert.deepEqual(original.fragments, [{ id:"a", category:"scene" }, { id:"b", category:"item" }]);
});

test("default drafts keep model and original ID across dirty family switches", () => {
  const drafts = createDefaultDrafts();
  drafts.edit("nai4", { id:"four" }, { name:"四草稿", artist_prompt:"four draft" });
  drafts.edit("nai5", { id:"five" }, { name:"五草稿", artist_prompt:"five draft" });
  assert.deepEqual(drafts.get("nai4"), { name:"四草稿", artist_prompt:"four draft", model:"nai4", id:"four" });
  assert.equal(drafts.get("nai5").id, "five");
  drafts.edit("nai4", { id:"different" }, { name:"再次编辑" }); assert.equal(drafts.get("nai4").id, "four");
  drafts.clear("nai5"); assert.equal(drafts.get("nai5"), undefined); assert.equal(drafts.get("nai4").name, "再次编辑");
  drafts.clearAll(); drafts.edit("nai4", null, { name:"新默认" });
  drafts.edit("nai4", { id:"unrelated" }, { name:"新默认2" }); assert.equal(drafts.get("nai4").id, null);
});

function viewerFixture() {
  const listeners = new Map(), images = [], errors = [], attrs = new Map();
  const classes = new Set(["loading"]);
  const dialog = { open:true, addEventListener:(name, fn) => listeners.set(name, fn) };
  const image = { src:"", classList:{ add:x => classes.add(x), remove:x => classes.delete(x) } };
  const favorite = { disabled:false, setAttribute:(name, value) => attrs.set(name, value) };
  const state = createViewerState({ dialog, image, favorite, loadImage:() => { const item = {}; images.push(item); return item; },
    missing:() => errors.push("missing"), failed:error => errors.push(error.message) });
  return { state, dialog, image, favorite, images, errors, attrs, close() { dialog.open = false; listeners.get("close")(); } };
}

test("viewer serializes favorite clicks and follows the returned explicit boolean", async () => {
  const ui = viewerFixture(); let resolve, calls = 0;
  ui.state.open({ src:"a", favorite:true, onFavorite:() => { calls += 1; return new Promise(done => { resolve = done; }); } });
  const first = ui.state.toggleFavorite(), second = ui.state.toggleFavorite();
  assert.equal(calls, 1); assert.equal(ui.favorite.disabled, true); await second;
  resolve(false); await first; assert.equal(ui.attrs.get("aria-pressed"), "false"); assert.equal(ui.favorite.disabled, false);
});

test("late favorite success after close or switch cannot change the new viewer", async () => {
  const ui = viewerFixture(); let resolve;
  const old = { src:"a", favorite:false, onFavorite:() => new Promise(done => { resolve = done; }) };
  ui.state.open(old); const saving = ui.state.toggleFavorite(); ui.close(); ui.dialog.open = true;
  ui.attrs.set("aria-pressed", "false"); ui.state.open({ src:"b", favorite:false, onFavorite:async () => false });
  resolve(true); await saving; assert.equal(old.favorite, true); assert.equal(ui.attrs.get("aria-pressed"), "false");
});

test("native image callbacks retain open identity and ignore both late load and error", () => {
  const ui = viewerFixture(); ui.state.open({ src:"a" }); const old = ui.images[0]; ui.close(); ui.dialog.open = true;
  ui.state.open({ src:"b", title:"第二张" }); ui.images[1].onload(); old.onload(); old.onerror();
  assert.equal(ui.image.src, "b"); assert.equal(ui.image.alt, "第二张"); assert.deepEqual(ui.errors, []);
  ui.close(); ui.images[1].onerror(); assert.deepEqual(ui.errors, []);
  ui.dialog.open = true; ui.state.open({ src:"missing" }); ui.images[2].onerror(); assert.deepEqual(ui.errors, ["missing"]);
});

test("page ownership rejects query ABA and superseded requests even at the same page", () => {
  const ownership = createPageOwnership(), old = ownership.next();
  const one = ownership.next(); assert.equal(ownership.owns(one, "new:1", "new:1"), true);
  const two = ownership.next(); assert.equal(ownership.owns(old, "old:2", "new:2"), false);
  assert.equal(ownership.owns(two, "new:2", "new:2"), true);
  const newerSame = ownership.next(); assert.equal(ownership.owns(two, "new:2", "new:2"), false);
  ownership.invalidate(); assert.equal(ownership.owns(newerSame, "new:2", "new:2"), false);
});

test("preset text bounds use codepoints while rejecting excess and malformed Unicode", () => {
  for (const text of ["😀".repeat(8001), "😀".repeat(16000), "字".repeat(16000)]) {
    assert.equal(boundedText(text, 16000), true); assert.doesNotThrow(() => validateEntry({ ...style, artist_prompt:text }, "presets"));
  }
  assert.equal(textLength("😀字e\u0301"), 4);
  for (const text of ["😀".repeat(16001), "字".repeat(16001), "\ud800", "\udfff", "valid\ud800tail"]) {
    assert.equal(boundedText(text, 16000), false); assert.throws(() => validateEntry({ ...style, artist_prompt:text }, "presets"));
  }
  assert.doesNotThrow(() => validateEntry({ ...style, name:"😀".repeat(120), negative_prompt:null }, "presets"));
  assert.throws(() => validateEntry({ ...style, name:"😀".repeat(121) }, "presets"));
});

test("assets scroll and real entry wires all ownership components without early editor commit", async () => {
  const html = await readFile(new URL("../web/index.html", import.meta.url), "utf8"), css = await readFile(new URL("../web/studio.css", import.meta.url), "utf8");
  assert.match(html, /id="tab-assets" class="tab-panel scroll-panel"/); assert.match(css, /#tab-assets > \* \{ flex-shrink:0; \}/);
  const source = await readFile(new URL("../web/studio.js", import.meta.url), "utf8");
  assert.ok(source.includes("viewerState.open(info)")); assert.ok(source.includes("onclick = viewerState.toggleFavorite"));
  assert.ok(source.includes("if (owns() && !pending.controller.signal.aborted) adoptPage(result)")); assert.ok(source.includes("defaultDrafts.get(filter)"));
  const editor = source.slice(source.indexOf('$("#editor-form").onsubmit'), source.indexOf("async function confirm("));
  assert.ok(editor.indexOf("await patch(") < editor.indexOf('$("#editor-dialog").close()'));
  assert.doesNotMatch(editor, /data\[.*?\] =|data\[.*?\]\.unshift/);
});

// 错误兼容回归执行实际请求函数；只注入响应，不发真实业务请求。
async function requestFixture(fetch) {
  const source = await readFile(new URL("../web/studio.js", import.meta.url), "utf8");
  const start = source.indexOf("async function request(path, options = {})");
  const end = source.indexOf("const assetController =", start);
  assert.ok(start >= 0 && end > start);
  return new Function("fetch", `
    const API = "/synthetic", REQUEST_TIMEOUT = 120000, t = key => key;
    ${source.slice(start, end)}
    return request;
  `)(fetch);
}
const errorResponse = (status, detail) => ({ ok:false, status, json:async () => ({ detail }) });

test("结构化409只显示文案且不自动重试或暴露其他字段", async () => {
  let calls = 0;
  const message = "导入已提交，但当前登录身份已变化。请不要重复导入。";
  const request = await requestFixture(async () => {
    calls += 1;
    return errorResponse(409, { accepted:true, status:"committed", message, owner:"synthetic-owner", ids:["synthetic-id"] });
  });
  await assert.rejects(request("/creation-backup/import", { method:"POST", body:"synthetic" }), error => {
    assert.equal(error.status, 409); assert.equal(error.message, message);
    assert.doesNotMatch(error.message, /synthetic-owner|synthetic-id|\[object Object\]|accepted|committed/);
    return true;
  });
  assert.equal(calls, 1);
});

test("旧detail字符串与空字符串保持原错误契约", async () => {
  for (const [status, message] of [[409, "旧冲突提示"], [422, "旧参数提示"], [503, "旧服务提示"], [409, ""]]) {
    let calls = 0;
    const request = await requestFixture(async () => { calls += 1; return errorResponse(status, message); });
    await assert.rejects(request("/presets/patch"), error => error.status === status && error.message === message);
    assert.equal(calls, 1);
  }
});

test("结构化冲突没有有效文案时保留通用提示且不展示对象", async () => {
  const array = Object.assign([], { message:"不可采纳的数组文案" });
  for (const detail of [null, {}, { owner:"synthetic-owner" }, { message:"" }, { message:"  \n" },
    { message:7 }, { message:false }, { message:{ owner:"synthetic-owner" } }, { message:["不可采纳"] }, array]) {
    let calls = 0;
    const request = await requestFixture(async () => { calls += 1; return errorResponse(409, detail); });
    await assert.rejects(request("/creation-backup/import"), error => error.status === 409 && error.message === "failed");
    assert.equal(calls, 1);
  }
});

test("非409结构化响应不扩大原文案接收范围", async () => {
  for (const status of [400, 422, 500, 503]) {
    let calls = 0;
    const request = await requestFixture(async () => { calls += 1; return errorResponse(status, { message:"不应采纳的文案" }); });
    await assert.rejects(request("/creation-backup/import"), error => error.status === status && error.message === "failed");
    assert.equal(calls, 1);
  }
});

test("坏JSON及不含detail的响应仍走原通用提示", async () => {
  for (const result of [null, [], 7, "不是错误对象", {}, { error:"不应采纳" }]) {
    let calls = 0;
    const request = await requestFixture(async () => { calls += 1; return { ok:false, status:409, json:async () => result }; });
    await assert.rejects(request("/creation-backup/import"), error => error.status === 409 && error.message === "failed");
    assert.equal(calls, 1);
  }
  let calls = 0;
  const request = await requestFixture(async () => {
    calls += 1; return { ok:false, status:503, json:async () => { throw new SyntaxError("合成非JSON响应"); } };
  });
  await assert.rejects(request("/creation-backup/import"), error => error.status === 503 && error.message === "failed");
  assert.equal(calls, 1);
});

test("401仍只显示登录提示而不采纳响应身份字段", async () => {
  for (const detail of ["不应显示的身份文案", { message:"不应显示的身份文案", owner:"synthetic-owner" }]) {
    let calls = 0;
    const request = await requestFixture(async () => { calls += 1; return errorResponse(401, detail); });
    await assert.rejects(request("/creation-backup/import"), error => error.status === 401 && error.message === "auth");
    assert.equal(calls, 1);
  }
});

test("请求成功的JSON和原文件响应保持单次读取及原参数", async () => {
  for (const responseType of ["json", "blob"]) {
    let calls = 0, reads = 0;
    const value = responseType === "json" ? { accepted:true } : new Blob(["synthetic"]);
    const request = await requestFixture(async (path, options) => {
      calls += 1; assert.equal(path, "/synthetic/creation-backup/import");
      assert.equal(options.credentials, "same-origin"); assert.equal(options.method, "POST");
      assert.equal(options.body, "synthetic"); assert.ok(options.signal instanceof AbortSignal);
      return { ok:true, status:200, [responseType]:async () => { reads += 1; return value; } };
    });
    assert.equal(await request("/creation-backup/import", { method:"POST", body:"synthetic", responseType }), value);
    assert.equal(calls, 1); assert.equal(reads, 1);
  }
});

test("非法响应类型在发送前拒绝且不会重复发送", async () => {
  let calls = 0;
  const request = await requestFixture(async () => { calls += 1; throw new Error("不应发送"); });
  await assert.rejects(request("/creation-backup/import", { responseType:"text" }), /failed/);
  assert.equal(calls, 0);
});

test("请求及响应体读取超时仍解除等待且不重试", async () => {
  for (const inBody of [false, true]) {
    let calls = 0;
    const request = await requestFixture(async (path, { signal }) => {
      calls += 1;
      const wait = () => new Promise((resolve, reject) => signal.addEventListener("abort", () => reject(new Error("合成中断")), { once:true }));
      return inBody ? { ok:true, status:200, json:wait } : await wait();
    });
    await assert.rejects(request("/creation-backup/import", { timeout:0 }), error => error.status === 0 && error.message === "requestTimeout");
    assert.equal(calls, 1);
  }
});

test("网络拒绝保留原错误对象且不自动重发", async () => {
  let calls = 0;
  const original = new TypeError("合成网络失败");
  const request = await requestFixture(async () => { calls += 1; throw original; });
  await assert.rejects(request("/creation-backup/import"), error => error === original);
  assert.equal(calls, 1);
});
