import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createTaskController, taskActions, taskConfirmation, taskActionLabel } from "../web/task-controller.mjs";

const ID = "a".repeat(32), NEXT = "b".repeat(32);
const item = () => ({ id: ID, can_retry: true, can_adopt: true, can_drop: true });

function harness(options = {}) {
  const calls = [], messages = [], states = [], questions = [];
  let refreshes = 0;
  const controller = createTaskController({
    request: async (path, settings) => {
      calls.push({ path, settings });
      if (options.request) return options.request(path, settings);
      const body = JSON.parse(settings.body);
      return { action: body.action, results: [{ id: body.ids[0], ok: true, state: "queued", new_id: NEXT }] };
    },
    confirm: async (title, message) => {
      questions.push({ title, message });
      return options.confirm ? options.confirm(title, message) : true;
    },
    onState: value => states.push(value),
    onResult: (message, error) => messages.push({ message, error }),
    reload: async () => { ++refreshes; },
    isBusy: options.isBusy || (() => false),
    language: options.language || (() => "zh"),
  });
  return { controller, calls, messages, states, questions, refreshes: () => refreshes };
}

test("只显示服务器明确允许的动作，非法编号不接受", () => {
  assert.deepEqual(taskActions(item()), ["adopt", "retry", "drop"]);
  assert.deepEqual(taskActions({ id: ID, can_retry: "true", can_adopt: 1 }), []);
  assert.deepEqual(taskActions({ id: "../file", can_retry: true }), []);
  assert.deepEqual(taskActions(null), []);
});

test("重画有二次计费确认，补发和放弃写清不生成或不删除", () => {
  assert.match(taskConfirmation("retry").message, /可能再次扣费/);
  assert.match(taskConfirmation("adopt").message, /不重新生成/);
  assert.match(taskConfirmation("drop").message, /不删除文件/);
  assert.match(taskConfirmation("retry", "en").message, /charged again/);
  assert.equal(taskActionLabel("adopt"), "补发已有图片");
  assert.throws(() => taskConfirmation("generate"));
});

test("取消确认不发请求，按钮锁释放", async () => {
  const h = harness({ confirm: async () => false });
  assert.equal(await h.controller.resolve(item(), "retry"), false);
  assert.equal(h.calls.length, 0);
  assert.deepEqual(h.states, [true, false]);
  assert.equal(h.controller.isPending(), false);
});

test("页面忙或动作不可用时既不弹确认也不发送", async () => {
  const busy = harness({ isBusy: () => true });
  assert.equal(await busy.controller.resolve(item(), "retry"), false);
  assert.equal(busy.questions.length, 0);
  const hidden = harness();
  assert.equal(await hidden.controller.resolve({ id: ID, can_retry: false }, "retry"), false);
  assert.equal(hidden.calls.length, 0);
});

test("确认期间连续点其他行或相同按钮都不会再打开弹窗", async () => {
  let answer;
  const h = harness({ confirm: () => new Promise(resolve => { answer = resolve; }) });
  const first = h.controller.resolve(item(), "retry");
  assert.equal(h.controller.isPending(), true);
  assert.equal(await h.controller.resolve(item(), "retry"), false);
  assert.equal(await h.controller.resolve({ ...item(), id: NEXT }, "adopt"), false);
  assert.equal(h.questions.length, 1);
  answer(true);
  await first;
  assert.equal(h.calls.length, 1);
});

test("等待服务器响应时不重复POST，重画提交明确confirm=true", async () => {
  let finish;
  const h = harness({ request: () => new Promise(resolve => { finish = resolve; }) });
  const first = h.controller.resolve(item(), "retry");
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(h.calls.length, 1);
  assert.equal(await h.controller.resolve(item(), "retry"), false);
  finish({ action: "retry", results: [{ id: ID, ok: true, new_id: NEXT }] });
  await first;
  assert.equal(h.calls[0].path, "/tasks/resolve");
  assert.deepEqual(JSON.parse(h.calls[0].settings.body), { ids: [ID], action: "retry", confirm: true });
  assert.equal(h.refreshes(), 1);
});

test("确认前冻结来源编号，不用弹窗期间被替换的行", async () => {
  const source = item();
  const h = harness({ confirm: async () => { source.id = NEXT; return true; } });
  await h.controller.resolve(source, "retry");
  assert.equal(JSON.parse(h.calls[0].settings.body).ids[0], ID);
});

test("补发只请求adopt，留足发送等待时间", async () => {
  const h = harness();
  await h.controller.resolve(item(), "adopt");
  assert.deepEqual(JSON.parse(h.calls[0].settings.body), { ids: [ID], action: "adopt", confirm: false });
  assert.equal(h.calls[0].settings.timeout, 130000);
  assert.match(h.messages[0].message, /没有重新生成/);
});

test("超时只有一次请求，提示核对并刷新而不重发", async () => {
  const h = harness({ request: async () => { throw new Error("请求超时"); } });
  assert.equal(await h.controller.resolve(item(), "retry"), false);
  assert.equal(h.calls.length, 1);
  assert.equal(h.refreshes(), 1);
  assert.equal(h.messages[0].error, true);
  assert.match(h.messages[0].message, /没有自动重发/);
});

test("200但任务ok=false不能显示完成", async () => {
  const h = harness({ request: async () => ({ action: "retry", results: [{ id: ID, ok: false, message: "原聊天已失效" }] }) });
  assert.equal(await h.controller.resolve(item(), "retry"), false);
  assert.equal(h.messages[0].error, true);
  assert.match(h.messages[0].message, /原聊天已失效/);
  assert.equal(h.calls.length, 1);
});

test("响应错行、错动作或缺新任务编号都不当作成功", async () => {
  for (const value of [
    { action: "drop", results: [{ id: ID, ok: true, new_id: NEXT }] },
    { action: "retry", results: [{ id: NEXT, ok: true, new_id: NEXT }] },
    { action: "retry", results: [{ id: ID, ok: true }] },
    { action: "retry", results: [{ id: ID, ok: true, new_id: NEXT }, { id: NEXT, ok: true }] },
  ]) {
    const h = harness({ request: async () => value });
    assert.equal(await h.controller.resolve(item(), "retry"), false);
    assert.equal(h.messages[0].error, true);
    assert.equal(h.calls.length, 1);
  }
});

test("后端已处理的重画显示防重结果", async () => {
  const h = harness({ request: async () => ({ action: "retry", results: [{ id: ID, ok: true, new_id: NEXT, already: true }] }) });
  await h.controller.resolve(item(), "retry");
  assert.match(h.messages[0].message, /没有重复提交/);
  assert.equal(h.messages[0].error, false);
});

test("页面接入控制器、失败记录和费用说明", async () => {
  const js = await readFile(new URL("../web/studio.js", import.meta.url), "utf8");
  const html = await readFile(new URL("../web/index.html", import.meta.url), "utf8");
  assert.match(js, /createTaskController/);
  assert.match(js, /taskActions\(item\)/);
  assert.match(js, /taskAction:/);
  assert.match(js, /item\.notes/);
  assert.match(html, /重新画一张可能再次计费/);
});
