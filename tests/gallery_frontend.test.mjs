import test from "node:test";
import assert from "node:assert/strict";
import { galleryFilterDraft, galleryPageReply } from "../web/gallery-model.mjs";
import { createGalleryController } from "../web/gallery-controller.mjs";

const image = id => ({ id, prompt:id });
const page = (id, offset = 0, total = 1) => ({ items:[image(id)], offset, total, more:false });
const event = { preventDefault() {} };
function fixture(request) {
  const fields = new Map(), get = id => {
    if (!fields.has(id)) fields.set(id, { value:"", textContent:"", disabled:false, querySelectorAll:() => [] });
    return fields.get(id);
  };
  const commits = [], states = [];
  let busy = false;
  const controller = createGalleryController({ root:{ querySelector:selector => get(selector.slice(1)) }, request,
    t:key => key, pageSize:2, isBusy:() => busy, onPage:(data, number) => commits.push({ data, number }), onState:value => states.push(value) });
  return { controller, get, commits, states, busy:value => { busy = value; } };
}

test("gallery filters bound real types, dates and unique comma terms", () => {
  assert.deepEqual(galleryFilterDraft({ query:" blue，blue ", batch:" ab " }), { query:"blue，blue", date_from:"", date_to:"", batch:"ab" });
  assert.equal(galleryFilterDraft({ date_from:"2024-02-29", date_to:"2024-02-29" }).date_from, "2024-02-29");
  assert.equal(galleryFilterDraft({ query:"🌞".repeat(512) }).query.length, 1024);
  for (const value of [null, [], { owner:"other" }, { query:null }, { query:1 }, { query:"x".repeat(513) },
    { batch:"x".repeat(81) }, { query:Array.from({ length:17 }, (_, n) => `tag${n}`).join(",") },
    { date_from:"2023-02-29" }, { date_from:"2026-2-01" }, { date_from:"0000-01-01" },
    { date_from:"2026-12-01", date_to:"2026-01-01" }]) assert.throws(() => galleryFilterDraft(value));
});

test("gallery page validates identities, offsets, count and duplicate records", () => {
  assert.equal(galleryPageReply(page("one"), 0, 2).total, 1);
  for (const value of [{ ...page("one"), offset:2 }, { ...page("one"), total:0 }, { ...page("one"), total:1.5 },
    { ...page("one"), more:"false" }, { ...page("../one") }, { ...page("one"), items:[image("one"),image("one")] },
    { ...page("one"), items:[null] }]) assert.throws(() => galleryPageReply(value, 0, 2));
});

test("new query aborts prior fetch and ignores its late success", async () => {
  const calls = [], ui = fixture((path, options) => new Promise(resolve => calls.push({ path, options, resolve })));
  const old = ui.controller.load(1, { query:"old" });
  const latest = ui.controller.load(1, { query:"new", batch:"a&b" });
  assert.equal(calls[0].options.signal.aborted, true);
  assert.equal(new URLSearchParams(calls[1].path.split("?")[1]).get("batch"), "a&b");
  calls[1].resolve(page("new")); await latest;
  calls[0].resolve(page("old")); await old;
  assert.deepEqual(ui.commits.map(item => item.data.items[0].id), ["new"]);
  assert.equal(ui.controller.filters().query, "new");
  assert.equal(ui.states.at(-1), false);
});

test("same page and filters share only their own pending promise", async () => {
  let done, calls = 0;
  const ui = fixture(() => { calls++; return new Promise(resolve => { done = resolve; }); });
  const first = ui.controller.load(), second = ui.controller.load();
  assert.equal(first, second); assert.equal(calls, 1); done(page("one")); await first;
});

test("failed page flip keeps accepted page and filters", async () => {
  let fail = false;
  const ui = fixture(async () => { if (fail) throw new Error("offline"); return page("kept", 0, 3); });
  await ui.controller.load(1, { query:"kept" }); fail = true;
  await assert.rejects(ui.controller.load(2), /offline/);
  assert.equal(ui.commits.length, 1); assert.equal(ui.commits[0].number, 1);
  assert.equal(ui.controller.filters().query, "kept");
  assert.equal(ui.get("gallery-query-status").textContent, "offline");
});

test("invalid draft supersedes pending response without losing prior page", async () => {
  let done;
  const ui = fixture(() => new Promise(resolve => { done = resolve; }));
  const previous = ui.controller.load();
  await assert.rejects(ui.controller.load(1, { date_from:"bad" }));
  done(page("late")); await previous;
  assert.equal(ui.commits.length, 0);
  assert.equal(ui.get("gallery-query-status").textContent, "galleryQueryError");
});

test("shrunk page count refetches the real last page before committing", async () => {
  const offsets = [], ui = fixture(async path => {
    const offset = Number(new URLSearchParams(path.split("?")[1]).get("offset")); offsets.push(offset);
    return offset ? { items:[], total:1, offset, more:false } : page("last");
  });
  await ui.controller.load(3);
  assert.deepEqual(offsets, [4, 0]); assert.equal(ui.commits[0].number, 1);
});

test("bad reply cannot replace a valid accepted page", async () => {
  let bad = false;
  const ui = fixture(async () => bad ? { ...page("bad"), offset:6 } : page("valid"));
  await ui.controller.load(); bad = true;
  await assert.rejects(ui.controller.load(1, { query:"other" }));
  assert.equal(ui.commits.length, 1); assert.equal(ui.controller.filters().query, "");
});

test("late failure cannot clear a newer pending request or its state", async () => {
  const calls = [], ui = fixture(() => new Promise((resolve, reject) => calls.push({ resolve, reject })));
  const old = ui.controller.load(1, { query:"old" });
  const next = ui.controller.load(1, { query:"new" });
  calls[0].reject(new Error("old failure")); await old;
  assert.equal(ui.states.at(-1), true);
  assert.equal(ui.get("gallery-query-status").textContent, "galleryQueryLoading");
  calls[1].resolve(page("new")); await next;
  assert.equal(ui.states.at(-1), false);
  assert.equal(ui.get("gallery-query-status").textContent, "");
});

test("a second shrinking response is rejected instead of claiming a wrong page", async () => {
  const replies = [{ items:[], total:3, offset:4, more:false }, { items:[], total:1, offset:2, more:false }];
  const ui = fixture(async () => replies.shift());
  await assert.rejects(ui.controller.load(3), /galleryResponseError/);
  assert.equal(ui.commits.length, 0);
});

test("query form submits all filters and reset only performs a read", async () => {
  const calls = [], ui = fixture(async (path, options) => { calls.push({ path, options }); return page("one"); });
  ui.get("gallery-query").value = "blue"; ui.get("gallery-date-from").value = "2026-11-01";
  ui.get("gallery-date-to").value = "2026-11-02"; ui.get("gallery-batch").value = "batch1";
  await ui.get("gallery-query-form").onsubmit(event);
  const params = new URLSearchParams(calls[0].path.split("?")[1]);
  assert.equal(params.get("date_from"), "2026-11-01"); assert.equal(params.get("batch"), "batch1");
  await ui.get("gallery-query-reset").onclick();
  assert.equal(calls.length, 2); assert.equal(new URLSearchParams(calls[1].path.split("?")[1]).has("query"), false);
  assert.equal(ui.get("gallery-query").value, "");
  ui.busy(true); await ui.get("gallery-query-form").onsubmit(event); assert.equal(calls.length, 2);
  assert.ok(calls.every(call => call.options.method === undefined));
});
