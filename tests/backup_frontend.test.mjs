import test from "node:test";
import assert from "node:assert/strict";
import { BACKUP_FILENAME, backupFile, createBackupController, downloadBackup, validBackupInfo, validBackupOutcome } from "../web/backup-controller.mjs";

const info = () => ({ version:2, mode:"append", archive_bytes:1024, total_bytes:2048, document_bytes:1000, entries:50, compression_ratio:100 });
const outcome = () => ({ assets:1, recipes:1, asset_ids:{ old:"new" }, recipe_ids:{ scene:"another" } });
function fixture(request, overrides = {}) {
  const elements = new Map(), downloads = [], imports = [];
  const get = id => {
    if (!elements.has(id)) elements.set(id, { textContent:"", disabled:false, value:"", files:[] });
    return elements.get(id);
  };
  let busy = false;
  const controller = createBackupController({ root:{ querySelector:selector => get(selector.slice(1)) }, request,
    t:key => key, setBusy:value => { busy = value; }, isBusy:() => busy,
    imported:async value => { imports.push(value); }, download:async (...args) => { downloads.push(args); }, ...overrides });
  return { controller, get, downloads, imports, busy:() => busy };
}

test("backup limits and results reject unsafe fields and unknown modes", () => {
  assert.equal(validBackupInfo(info()), true); assert.equal(validBackupOutcome(outcome()), true);
  for (const value of [null, { ...info(), mode:"replace" }, { ...info(), archive_bytes:Infinity }, { ...info(), version:1 }, { ...info(), version:3 }]) assert.equal(validBackupInfo(value), false);
  assert.equal(validBackupInfo({ ...info(), version:2 }), true);
  for (const value of [null, { ...outcome(), assets:2 }, { ...outcome(), asset_ids:{ "../x":"new" } }, { ...outcome(), recipe_ids:[] }]) assert.equal(validBackupOutcome(value), false);
  for (const file of [null, { size:0 }, { size:1025 }, { size:Infinity }]) assert.throws(() => backupFile(file, 1024));
});

test("export only downloads the typed ZIP with a fixed safe filename", async () => {
  const calls = [], blob = new Blob(["zip"], { type:"application/zip" });
  const ui = fixture(async (path, options) => { calls.push([path, options]); return path.endsWith("info") ? info() : blob; });
  await ui.controller.load(); await ui.controller.exportArchive();
  assert.deepEqual(ui.downloads, [[blob, BACKUP_FILENAME]]);
  assert.equal(calls[1][1].responseType, "blob");
  assert.match(calls[1][0], /sections=assets,recipes,presets,settings,connections/);
  assert.equal(ui.busy(), false); assert.equal(ui.get("backup-status").textContent, "backupDownloaded");
  assert.ok(calls.every(([path]) => !path.includes("config") && !path.includes("generate")));
});

test("malformed binary responses release controls and are not downloaded", async () => {
  for (const result of ["bad", new Blob(["html"], { type:"text/html" }), new Blob([], { type:"application/zip" })]) {
    const ui = fixture(async path => path.endsWith("info") ? info() : result);
    await ui.controller.load(); await ui.controller.exportArchive();
    assert.equal(ui.downloads.length, 0); assert.equal(ui.busy(), false);
    assert.equal(ui.get("backup-status").textContent, "backupResponseError");
  }
});

test("import uploads the original file once and only refreshes after a valid result", async () => {
  const calls = [], file = { size:20 };
  const ui = fixture(async (path, options) => { calls.push([path, options]); return path.endsWith("info") ? info() : outcome(); });
  await ui.controller.load(); ui.get("backup-file").files = [file];
  await ui.controller.importArchive();
  assert.equal(calls[1][1].body, file); assert.equal(calls[1][1].method, "POST");
  assert.deepEqual(ui.imports, [outcome()]); assert.equal(ui.get("backup-file").value, "");
  assert.equal(ui.busy(), false);
});

test("invalid file and server failures do not refresh or automatically retry", async () => {
  let calls = 0;
  const ui = fixture(async path => { if (path.endsWith("info")) return info(); calls++; throw Object.assign(new Error("bad archive"), { status:422 }); });
  await ui.controller.load(); ui.get("backup-file").files = [{ size:1025 }];
  await ui.controller.importArchive(); assert.equal(calls, 0);
  ui.get("backup-file").files = [{ size:10 }]; await ui.controller.importArchive();
  assert.equal(calls, 1); assert.equal(ui.imports.length, 0); assert.equal(ui.busy(), false);
  assert.equal(ui.get("backup-status").textContent, "bad archive");
});

test("overlapping import clicks share busy protection without a duplicate request", async () => {
  let resolve, calls = 0;
  const ui = fixture(path => path.endsWith("info") ? Promise.resolve(info()) : new Promise(done => { calls++; resolve = done; }));
  await ui.controller.load(); ui.get("backup-file").files = [{ size:10 }];
  const first = ui.controller.importArchive(); await ui.controller.importArchive();
  assert.equal(calls, 1); assert.equal(ui.busy(), true);
  resolve(outcome()); await first; assert.equal(ui.busy(), false);
});

test("synchronous capability errors can recover on the next explicit load", async () => {
  let calls = 0;
  const ui = fixture(() => { if (++calls === 1) throw new Error("offline"); return info(); });
  await ui.controller.load(); assert.equal(ui.get("backup-import").disabled, true);
  await ui.controller.load(); assert.equal(ui.get("backup-import").disabled, false);
});

test("download failures still remove the temporary link and schedule URL cleanup", () => {
  const saved = { document:globalThis.document, URL:globalThis.URL, setTimeout:globalThis.setTimeout };
  let removed = 0, revoked = "", cleanup;
  globalThis.document = { body:{ append() {} }, createElement:() => ({ click() { throw new Error("blocked"); }, remove() { removed++; } }) };
  globalThis.URL = { createObjectURL:() => "blob:test", revokeObjectURL:value => { revoked = value; } };
  globalThis.setTimeout = (action, delay) => { assert.equal(delay, 30000); cleanup = action; };
  try {
    assert.throws(() => downloadBackup(new Blob(["zip"], { type:"application/zip" })), /blocked/);
    assert.equal(removed, 1); cleanup(); assert.equal(revoked, "blob:test");
  } finally { Object.assign(globalThis, saved); }
});

test("图库结果兼容旧四键，并严格核对新映射", () => {
  assert.equal(validBackupOutcome(outcome()), true);
  const current = { ...outcome(), gallery:2, gallery_ids:{ old1:"new1", old2:"new2" } };
  assert.equal(validBackupOutcome(current), true);
  for (const value of [
    { ...outcome(), gallery:1 }, { ...outcome(), gallery_ids:{} },
    { ...current, gallery:-1 }, { ...current, gallery:3 },
    { ...current, gallery_ids:{ old1:"new1", old2:"new1" } },
    { ...current, gallery_ids:{ "../bad":"new1", old2:"new2" } },
  ]) assert.equal(validBackupOutcome(value), false);
});

test("只有后台声明图库能力才在完整导出中追加图库段", async () => {
  const calls = [], blob = new Blob(["zip"], { type:"application/zip" });
  const ui = fixture(async (path, options) => {
    calls.push([path, options]);
    return path.endsWith("info") ? { ...info(), version:2, sections:{ gallery:"whole gallery" } } : blob;
  });
  await ui.controller.load(); await ui.controller.exportArchive();
  assert.match(calls[1][0], /sections=assets,recipes,presets,settings,connections,gallery$/);
  assert.equal(ui.downloads.length, 1);
});

test("导入结果不明会锁住重传，读取能力不会抹掉锁", async () => {
  for (const status of [0, 409, 503, undefined]) {
    let calls = 0;
    const ui = fixture(async path => {
      if (path.endsWith("info")) return info();
      calls++;
      throw Object.assign(new Error("unknown"), status === undefined ? {} : { status });
    });
    await ui.controller.load(); ui.get("backup-file").files = [{ size:10 }];
    await ui.controller.importArchive(); await ui.controller.importArchive(); await ui.controller.load();
    assert.equal(calls, 1);
    assert.equal(ui.get("backup-import").disabled, true);
    assert.equal(ui.get("backup-file").disabled, true);
    assert.match(ui.get("backup-status").textContent, /backupImportUncertain/);
  }
});

test("坏图库回显不能刷新或重复上传整库", async () => {
  let calls = 0;
  const ui = fixture(async path => {
    if (path.endsWith("info")) return info();
    calls++;
    return { ...outcome(), gallery:2, gallery_ids:{ only:"one" } };
  });
  await ui.controller.load(); ui.get("backup-file").files = [{ size:10 }];
  await ui.controller.importArchive(); await ui.controller.importArchive();
  assert.equal(calls, 1); assert.equal(ui.imports.length, 0);
  assert.match(ui.get("backup-status").textContent, /backupImportUncertain/);
});

test("已确认的422拒绝仍允许用户修正文件后手动重试", async () => {
  let calls = 0;
  const ui = fixture(async path => {
    if (path.endsWith("info")) return info();
    if (++calls === 1) throw Object.assign(new Error("bad archive"), { status:422 });
    return { ...outcome(), gallery:0, gallery_ids:{} };
  });
  await ui.controller.load(); ui.get("backup-file").files = [{ size:10 }];
  await ui.controller.importArchive(); assert.equal(ui.get("backup-import").disabled, false);
  await ui.controller.importArchive(); assert.equal(calls, 2);
  assert.match(ui.get("backup-status").textContent, /galleryCount/);
});

test("导入确认成功但刷新失败时仍显示已导入，不误报写入失败", async () => {
  const ui = fixture(async path => path.endsWith("info") ? info() : outcome(), {
    imported:async () => { throw new Error("refresh offline"); },
  });
  await ui.controller.load(); ui.get("backup-file").files = [{ size:10 }];
  await ui.controller.importArchive();
  assert.match(ui.get("backup-status").textContent, /backupImported/);
  assert.match(ui.get("backup-status").textContent, /backupRefreshFailed/);
  assert.equal(ui.get("backup-import").disabled, false);
});

test("已导入图库但没有应用设置时，不把两种结果混在一起", async () => {
  const result = { ...outcome(), gallery:1, gallery_ids:{ old:"new" }, applied:{ applied:false } };
  const ui = fixture(async path => path.endsWith("info")
    ? { ...info(), sections:{ gallery:"whole gallery" } } : result);
  await ui.controller.load();
  assert.equal(ui.get("backup-scope").textContent, "backupScopeGallery");
  ui.get("backup-file").files = [{ size:10 }];
  await ui.controller.importArchive();
  assert.match(ui.get("backup-status").textContent, /backupImported.*galleryCount.*backupSettingsNotApplied/);
  assert.deepEqual(ui.imports, [result]);
  assert.equal(ui.get("backup-import").disabled, false);
});
