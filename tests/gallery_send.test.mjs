import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { gallerySendLine, gallerySendRef, pickChatComposer } from "../web/studio-model.mjs";

const image = { id:"nai-9kq2m7", prompt:"a white dress girl by the sea" };
const read = (path) => readFile(new URL(`../web/${path}`, import.meta.url), "utf8");

test("gallery send lines carry the whole nai id so the bot can find the image", () => {
  // 机器人只拿到一句话，图库编号必须和 nai_find 显示的完全一致。
  assert.equal(gallerySendLine("reroll", image), "用图库 nai-9kq2m7 这张图重画一张");
  assert.equal(gallerySendLine("precise", image), "把图库 nai-9kq2m7 当精准参考，画一张类似的新图");
});

test("gallery send lines read the id from a bare string or a padded item", () => {
  assert.equal(gallerySendLine("reroll", "nai-9kq2m7"), gallerySendLine("reroll", image));
  assert.equal(gallerySendLine("precise", "nai-9kq2m7"), gallerySendLine("precise", image));
  assert.equal(gallerySendLine("reroll", { id:" nai-9kq2m7 " }), "用图库 nai-9kq2m7 这张图重画一张");
});

test("gallery send actions stay off when the image has no usable id", () => {
  for (const item of [undefined, null, "", "   ", {}, { id:null }, { id:"" }, { id:"  " }]) {
    assert.equal(gallerySendRef(item), "");
    assert.equal(gallerySendLine("reroll", item), "");
    assert.equal(gallerySendLine("precise", item), "");
  }
  // 编号规则之外的写法不拼进句子，否则机器人按编号找不到图。
  for (const id of ["nai 9kq2m7", "nai/9kq2m7", "a".repeat(81), "图库-1"]) {
    assert.equal(gallerySendRef({ id }), "");
    assert.equal(gallerySendLine("reroll", { id }), "");
  }
  assert.equal(gallerySendLine("unknown", image), "");
  assert.equal(gallerySendLine("Reroll", image), "");
  assert.equal(gallerySendLine(null, image), "");
});

test("a visible chat box on the page wins over the clipboard", () => {
  const box = { tagName:"TEXTAREA", disabled:false, readOnly:false, hidden:false };
  assert.equal(pickChatComposer([box]), box);
  const typed = { tagName:"INPUT", type:"text" };
  assert.equal(pickChatComposer([{ tagName:"INPUT", type:"checkbox" }, typed]), typed);
  // 没有 type 的 input 按 text 处理，标签名大小写不敏感。
  const bare = { tagName:"input" };
  assert.equal(pickChatComposer([bare]), bare);
  const lower = { tagName:"textarea" };
  assert.equal(pickChatComposer([lower]), lower);
  assert.equal(pickChatComposer([]), null);
  assert.equal(pickChatComposer(), null);
});

test("an unusable chat box is skipped instead of being filled", () => {
  const ok = { tagName:"TEXTAREA" };
  assert.equal(pickChatComposer([{ tagName:"TEXTAREA", disabled:true }, ok]), ok);
  assert.equal(pickChatComposer([{ tagName:"TEXTAREA", readOnly:true }, ok]), ok);
  assert.equal(pickChatComposer([{ tagName:"TEXTAREA", hidden:true }, ok]), ok);
  assert.equal(pickChatComposer([null, undefined, { tagName:"DIV" }, { tagName:"BUTTON" }]), null);
});

test("gallery cards and the image dialog both offer the two send actions", async () => {
  const [studio, html] = await Promise.all([read("studio.js"), read("index.html")]);
  assert.match(studio, /data:\{ action:"gallery-reroll", id:item\.id \}/);
  assert.match(studio, /data:\{ action:"gallery-precise", id:item\.id \}/);
  assert.match(studio, /\[icon\("rotate-cw"\), node\("span", \{ text:"发送到重画" \}\)\]/);
  assert.match(studio, /\[icon\("layers"\), node\("span", \{ text:"发送到精准参考" \}\)\]/);
  assert.match(studio, /\$\("#image-reroll"\)\.onclick/);
  assert.match(studio, /\$\("#image-precise"\)\.onclick/);
  // 详情弹窗里的两个按钮默认隐藏，只有图库来的图才有编号。
  assert.match(html, /<button id="image-reroll" type="button" title="发送到重画"[^>]*hidden>/);
  assert.match(html, /<button id="image-precise" type="button" title="发送到精准参考"[^>]*hidden>/);
  assert.match(studio, /setHidden\(\$\("#image-reroll"\), !gallerySendRef\(reference\)\);/);
  assert.match(studio, /setHidden\(\$\("#image-precise"\), !gallerySendRef\(reference\)\);/);
});

test("both card send actions share one click path and skip favourites", async () => {
  const studio = await read("studio.js");
  assert.match(
    studio,
    /const sendKind = \{ "gallery-reroll":"reroll", "gallery-precise":"precise" \}\[control\.dataset\.action\];/,
  );
  assert.match(studio, /if \(sendKind\) \{ sendSentence\(gallerySendLine\(sendKind, item\)\); return; \}/);
});

test("the sentence is typed or copied, never submitted and never generated", async () => {
  const studio = await read("studio.js");
  const start = studio.indexOf("async function sendSentence(");
  const end = studio.indexOf("\n}", start);
  assert.ok(start >= 0 && end > start, "sendSentence must exist");
  const body = studio.slice(start, end);
  assert.match(body, /toast\("话术已复制，粘贴给机器人就能用"\)/);
  assert.match(body, /composer\.focus\(\)/);
  assert.doesNotMatch(body, /\brequest\(|\bfetch\(|XMLHttpRequest|\.click\(|\/generate/);
});

test("the icons used by the send buttons survive the pruned vendor bundle", async () => {
  const bundle = await readFile(new URL("../web/vendor/lucide.min.js", import.meta.url), "utf8");
  // prune-lucide.mjs 把保留的图标写成 a.Name=ident；缺了页面就只剩一个空 <i>。
  assert.match(bundle, /a\.RotateCw=/);
  assert.match(bundle, /a\.Layers=/);
});
