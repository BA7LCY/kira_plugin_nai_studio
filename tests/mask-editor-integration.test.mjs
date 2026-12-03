/* Copyright (c) 2026 BA7LCY. MIT License. */
import test from "node:test";
import assert from "node:assert/strict";
import { createMaskController, maskSentence } from "../web/mask-controller.mjs";
import { createMask } from "../web/mask-pixels.mjs";

const WHITE = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4////fwAJ+wP9KobjigAAAABJRU5ErkJggg==";
const GREY = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGM4ceLEfwAIDANYH/+28wAAAABJRU5ErkJggg==";
const selected = () => { const mask = createMask(1, 1); mask.data[0] = 255; return mask; };
function deferred() { let resolve, reject; const promise = new Promise((yes, no) => { resolve = yes; reject = no; }); return { promise, resolve, reject }; }
function record(path, options, changes = {}) {
  return { id:"saved-mask", name:new URLSearchParams(path.split("?")[1]).get("name"),
    mode:"image", width:1, height:1, byte_size:options.body.size, revision:1, ...changes };
}
function harness(options = {}) {
  const calls = [], editors = [], lines = [], closeHandlers = [];
  let sequence = 0, destroyed = 0;
  const controller = createMaskController({
    api:"/api/plugin/test", nameFactory:() => "测试蒙版-" + (++sequence),
    request:async (path, init) => {
      calls.push({ path, init });
      return options.request ? options.request(path, init) : record(path, init);
    },
    prepare:async line => { lines.push(line); return options.prepare ? options.prepare(line) : true; },
    isBusy:options.isBusy || (() => false),
    editorFactory:settings => {
      editors.push(settings);
      return { element:{ addEventListener:(kind, handler) => { if (kind === "close") closeHandlers.push(handler); } },
        open:() => true, destroy:() => { destroyed++; } };
    },
  });
  return { controller, calls, editors, lines, close:() => closeHandlers.at(-1)?.(), get destroyed() { return destroyed; },
    save:(dataUrl = WHITE, mask = selected()) => editors.at(-1).onApply(dataUrl, mask) };
}

test("保存只上传原始 PNG 并准备绑定原图和蒙版的话术", async () => {
  const env = harness();
  assert.equal(env.controller.open({ id:"source-a" }), true);
  assert.equal(env.editors[0].image, "/api/plugin/test/gallery/source-a/image");
  assert.equal(await env.save(), true);
  assert.equal(env.calls.length, 1);
  const { path, init } = env.calls[0];
  assert.match(path, /^\/assets\/upload\?/);
  assert.equal(new URLSearchParams(path.split("?")[1]).get("mode"), "image");
  assert.equal(init.method, "POST");
  assert.equal(init.body.type, "image/png");
  assert.equal(init.headers["Content-Type"], "image/png");
  assert.equal(init.timeout, 45000);
  assert.deepEqual(Buffer.from(await init.body.arrayBuffer()), Buffer.from(WHITE.split(",")[1], "base64"));
  assert.match(env.lines[0], /image="source-a"/);
  assert.match(env.lines[0], /mask="saved-mask"/);
  assert.match(env.lines[0], /没有具体修改要求时不要生成/);
  assert.ok(env.calls.every(call => call.path.startsWith("/assets/upload?")));
});

test("原图编号在打开时冻结，不随图库行对象改变", async () => {
  const env = harness(), item = { id:"source-a" };
  env.controller.open(item); item.id = "source-b";
  await env.save();
  assert.match(env.lines[0], /source-a/);
  assert.doesNotMatch(env.lines[0], /source-b/);
});

test("保存期间第二次点击不上传也不关闭或换成另一张原图", async () => {
  const pending = deferred(), env = harness({ request:() => pending.promise });
  env.controller.open("source-a");
  const saving = env.save();
  assert.equal(env.controller.saving, true);
  assert.equal(await env.save(), false);
  assert.equal(env.controller.open("source-b"), false);
  assert.equal(env.destroyed, 0);
  assert.equal(env.calls.length, 1);
  pending.resolve(record(env.calls[0].path, env.calls[0].init));
  assert.equal(await saving, true);
  assert.equal(env.controller.saving, false);
  assert.match(env.lines[0], /source-a/);
});

test("上传成功但填写失败可手动复制，再尝试填写不重复上传", async () => {
  let prepared = false;
  const env = harness({ prepare:() => prepared }); env.controller.open("source-a");
  await assert.rejects(env.save(), error => {
    assert.match(error.copyText, /mask="saved-mask"/);
    assert.equal(error.blocked, undefined);
    return true;
  });
  assert.equal(env.calls.length, 1);
  prepared = true;
  assert.equal(await env.save(), true);
  assert.equal(env.calls.length, 1);
});

test("填写异常不丢已保存编号，用户修改选区时才创建新素材", async () => {
  let broken = true;
  const env = harness({ prepare:() => { if (broken) throw new Error("复制不可用"); return true; } });
  env.controller.open("source-a");
  await assert.rejects(env.save(), error => Boolean(error.copyText));
  broken = false;
  await env.save(); assert.equal(env.calls.length, 1);
  await env.save(GREY); assert.equal(env.calls.length, 2);
  assert.notEqual(new URLSearchParams(env.calls[0].path.split("?")[1]).get("name"),
    new URLSearchParams(env.calls[1].path.split("?")[1]).get("name"));
});

test("素材回显不完整或尺寸不对应会保画布并禁止重复上传", async t => {
  for (const changes of [{ id:"bad/id" }, { id:7 }, { mode:"encoded" }, { width:2 }, { height:2 },
    { byte_size:1 }, { revision:0 }, { revision:true }, { name:"别人的素材" }]) {
    await t.test(JSON.stringify(changes), async () => {
      const env = harness({ request:(path, init) => record(path, init, changes) }); env.controller.open("source-a");
      await assert.rejects(env.save(), error => error.blocked === true);
      await assert.rejects(env.save(), error => error.blocked === true);
      assert.equal(env.calls.length, 1); assert.equal(env.lines.length, 0);
    });
  }
});

test("空蒙版、错误格式和错误尺寸在请求前拒绝", async () => {
  const env = harness(); env.controller.open("source-a");
  await assert.rejects(env.save(WHITE, createMask(1, 1)), /没有选区/);
  await assert.rejects(env.save("data:image/jpeg;base64,eA=="), /PNG/);
  const wrong = createMask(2, 1); wrong.data[0] = 255;
  await assert.rejects(env.save(WHITE, wrong), /尺寸/);
  await assert.rejects(env.save("data:image/png;base64,eA=="), /无法读取/);
  assert.equal(env.calls.length, 0);
});

test("明确的 4xx 拒绝不自动重发，修正后再次点击才保存", async () => {
  let rejected = true;
  const env = harness({ request:(path, init) => {
    if (rejected) throw Object.assign(new Error("素材名称冲突"), { status:409 });
    return record(path, init);
  } });
  env.controller.open("source-a");
  await assert.rejects(env.save(), /素材名称冲突/); assert.equal(env.calls.length, 1);
  rejected = false;
  await env.save(); assert.equal(env.calls.length, 2);
});

test("超时断连和服务器错误可能已经落库，不重复保存", async t => {
  for (const status of [undefined, 0, 500, 503]) {
    await t.test(String(status), async () => {
      const env = harness({ request:() => { throw Object.assign(new Error("连接未完成"), { status }); } });
      env.controller.open("source-a");
      await assert.rejects(env.save(), error => error.blocked === true);
      await assert.rejects(env.save(), error => error.blocked === true);
      assert.equal(env.calls.length, 1); assert.equal(env.lines.length, 0);
    });
  }
});

test("关闭后迟到的保存响应不能给新画布准备旧话术", async () => {
  const pending = deferred(), env = harness({ request:() => pending.promise });
  env.controller.open("source-a"); const saving = env.save();
  env.controller.destroy(); env.controller.open("source-b");
  pending.resolve(record(env.calls[0].path, env.calls[0].init));
  await assert.rejects(saving, /画布已经关闭/);
  assert.equal(env.lines.length, 0);
  assert.equal(env.editors[1].image, "/api/plugin/test/gallery/source-b/image");
});

test("页面忙或非法编号不打开画布", () => {
  const busy = harness({ isBusy:() => true }); assert.equal(busy.controller.open("source-a"), false);
  const env = harness();
  for (const source of [null, "", "bad/id", "bad\"prompt", "x".repeat(81)]) assert.equal(env.controller.open(source), false);
  assert.equal(env.editors.length, 0);
});

test("原生弹窗关闭后释放编辑器，不保留同一画布的上传入口", async () => {
  const env = harness(); env.controller.open("source-a"); await env.save();
  env.close(); assert.equal(env.destroyed, 1);
  await assert.rejects(env.save(), /画布已经关闭/);
  assert.equal(env.calls.length, 1);
  env.controller.open("source-b"); assert.equal(env.destroyed, 1);
});

test("原生关闭事件发生在上传中时，迟到响应不准备话术", async () => {
  const pending = deferred(), env = harness({ request:() => pending.promise });
  env.controller.open("source-a"); const saving = env.save(); env.close();
  pending.resolve(record(env.calls[0].path, env.calls[0].init));
  await assert.rejects(saving, /画布已经关闭/);
  assert.equal(env.lines.length, 0); assert.equal(env.destroyed, 1);
});

test("非法话术编号为空，不把异常内容交给聊天", () => {
  assert.equal(maskSentence("bad/id", "mask-a"), "");
  assert.equal(maskSentence("source-a", "bad\nmask"), "");
});

test("小屏提示区预留三行正常文案，防止绘制时变短牵动画布（样式契约）", async () => {
  const { readFile } = await import("node:fs/promises");
  const source = await readFile(new URL("../web/mask-editor.mjs", import.meta.url), "utf8");
  const small = source.slice(source.indexOf("@media (max-width: 720px)"));
  assert.match(small, /\.nai-mask-status\s*\{[^}]*flex-basis:\s*100%;[^}]*min-height:\s*4\.5em;/);
});
