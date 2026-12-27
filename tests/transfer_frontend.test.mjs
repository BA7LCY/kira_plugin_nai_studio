import test from "node:test";
import assert from "node:assert/strict";
import { createMemoryStore, createTransferClient, sha256Hex } from "../web/transfer-client.mjs";

const json = (value, status = 200) => new Response(JSON.stringify(value), {
  status, headers: { "Content-Type": "application/json" },
});

function uploadServer({ failOnce = {}, dropCommit = false } = {}) {
  const sessions = new Map();
  const calls = { chunks: [], commits: 0, gets: 0 };
  let sequence = 0;
  const status = session => {
    const completed = [...session.completed].sort((a, b) => a - b);
    let uploaded = 0;
    for (const index of completed) uploaded += Math.min(session.chunkSize, session.size - index * session.chunkSize);
    const next = Array.from({ length: session.chunks }, (_, index) => index).find(index => !session.completed.has(index));
    return {
      id: session.id, kind: session.kind, filename: session.filename, size: session.size,
      chunk_size: session.chunkSize, chunks: session.chunks, completed, uploaded_bytes: uploaded,
      next: next === undefined ? null : next, state: session.state, sha256: session.sha256 || null,
      result: session.result || null, error: session.error || "", created_at: 1, updated_at: 1, expires_at: 9999999999,
    };
  };
  const create = payload => {
    const id = `u${++sequence}`;
    const session = {
      id, kind: payload.kind, filename: payload.filename, size: payload.size,
      chunkSize: payload.chunk_size, chunks: Math.ceil(payload.size / payload.chunk_size),
      data: Buffer.alloc(payload.size), completed: new Set(), state: "uploading", result: null, sha256: null,
    };
    sessions.set(id, session);
    return session;
  };
  const fetch = async (input, options = {}) => {
    const url = new URL(input), path = url.pathname, method = options.method || "GET";
    if (path === "/transfers/uploads" && method === "POST") {
      const session = create(JSON.parse(options.body));
      return json(status(session));
    }
    let match = path.match(/^\/transfers\/uploads\/([^/]+)\/chunks\/(\d+)$/);
    if (match && method === "PUT") {
      const session = sessions.get(match[1]), index = Number(match[2]);
      calls.chunks.push({ id: session.id, index });
      if (failOnce[index]) { failOnce[index]--; return json({ detail: "busy" }, 503); }
      const bytes = new Uint8Array(await options.body.arrayBuffer());
      const expected = Math.min(session.chunkSize, session.size - index * session.chunkSize);
      if (bytes.length !== expected) return json({ detail: "bad chunk size" }, 400);
      if (url.searchParams.get("sha256") && url.searchParams.get("sha256") !== sha256Hex(bytes)) {
        return json({ detail: "bad digest" }, 422);
      }
      session.data.set(bytes, index * session.chunkSize);
      session.completed.add(index);
      session.state = session.completed.size === session.chunks ? "ready" : "uploading";
      return json(status(session));
    }
    match = path.match(/^\/transfers\/uploads\/([^/]+)\/commit$/);
    if (match && method === "POST") {
      const session = sessions.get(match[1]);
      calls.commits++;
      if (session.state !== "committed") {
        session.state = "committed"; session.result = { assets: 1, recipes: 0 };
      }
      if (dropCommit) return json({ detail: "lost response" }, 503);
      return json(status(session));
    }
    match = path.match(/^\/transfers\/uploads\/([^/]+)$/);
    if (match && method === "GET") {
      calls.gets++;
      return json(status(sessions.get(match[1])));
    }
    if (match && method === "DELETE") return json({ deleted: true });
    return json({ detail: "not found" }, 404);
  };
  return { fetch, calls, sessions, create };
}

function downloadServer({ data, sha256, failOnce = {}, corrupt = false }) {
  const id = "e1";
  let state = "queued", bad = corrupt;
  const calls = { ranges: [], status: 0, retries: 0 };
  const status = () => state === "completed" ? {
    id, kind: "presets", filename: "presets.zip", state, size: data.length, built_bytes: data.length,
    sha256, etag: "etag-1", expires_at: 9999999999,
  } : { id, kind: "presets", filename: "presets.zip", state, size: 0, built_bytes: 0, expires_at: 9999999999 };
  const fetch = async (input, options = {}) => {
    const url = new URL(input), path = url.pathname, method = options.method || "GET";
    if (path === "/transfers/exports" && method === "POST") {
      state = "completed";
      return json({ id, state: "queued", built_bytes: 0, expires_at: 9999999999 });
    }
    if (path === `/transfers/exports/${id}` && method === "GET") { calls.status++; return json(status()); }
    if (path === `/transfers/exports/${id}/retry` && method === "POST") {
      calls.retries++; state = "completed"; return json(status());
    }
    if (path === `/transfers/exports/${id}/download`) {
      const header = options.headers?.Range || options.headers?.range || "";
      const match = header.match(/^bytes=(\d+)-(\d+)$/);
      const start = match ? Number(match[1]) : 0, end = match ? Number(match[2]) : data.length - 1;
      const index = Math.floor(start / 8);
      calls.ranges[index] = (calls.ranges[index] || 0) + 1;
      if (failOnce[index]) { failOnce[index]--; return json({ detail: "busy" }, 503); }
      let bytes = data.subarray(start, end + 1);
      if (bad) { bytes = Buffer.from(bytes); bytes[0] ^= 1; }
      return new Response(bytes, {
        status: 206, headers: { "Content-Range": `bytes ${start}-${end}/${data.length}`, "Content-Type": "application/zip" },
      });
    }
    return json({ detail: "not found" }, 404);
  };
  return { fetch, calls, setCorrupt: value => { bad = value; } };
}

const clientOptions = (server, store, extra = {}) => ({
  api: "http://local", fetchImpl: server.fetch, store, sleep: async () => {},
  retryLimit: 0, pollInterval: 1, uploadChunkSize: 8, downloadChunkSize: 8,
  uploadConcurrency: 1, downloadConcurrency: 1, ...extra,
});

test("上传刷新后只补缺失分块并幂等提交", async () => {
  const data = Buffer.from("abcdefghijklmnopqrst");
  const server = uploadServer({ failOnce: { 1: 1 } });
  const store = createMemoryStore();
  const first = createTransferClient(clientOptions(server, store));
  const file = new File([data], "presets.json", { lastModified: 1234 });
  const record = await first.startUpload({ kind: "presets", file, options: { replace: false } });
  await assert.rejects(first.waitFor(record.id));
  assert.equal(record.state, "failed");
  assert.deepEqual(record.completed, [0]);
  assert.equal(server.calls.commits, 0);

  const second = createTransferClient(clientOptions(server, store, { retryLimit: 2 }));
  await second.init();
  const loaded = second.records.get(record.id);
  assert.equal(loaded.state, "failed");
  assert.deepEqual(loaded.completed, [0]);
  await second.retry(record.id);
  const done = await second.waitFor(record.id);
  assert.equal(done.state, "committed");
  assert.equal(server.calls.commits, 1);
  assert.equal(server.calls.chunks.filter(item => item.index === 0).length, 1);
  assert.equal(server.calls.chunks.filter(item => item.index === 1).length, 2);
  assert.equal(Buffer.compare(server.sessions.get(record.id).data, data), 0);
});

test("提交响应丢失后查询已持久化状态而不重复导入", async () => {
  const data = Buffer.from("0123456789");
  const server = uploadServer({ dropCommit: true });
  const store = createMemoryStore();
  const client = createTransferClient(clientOptions(server, store));
  const file = new File([data], "presets.json", { lastModified: 1234 });
  const record = await client.startUpload({ kind: "presets", file });
  const done = await client.waitFor(record.id);
  assert.equal(done.state, "committed");
  assert.equal(server.calls.commits, 1);
  assert.deepEqual(done.result, { assets: 1, recipes: 0 });
});

test("下载刷新后复用本地分块且不重复请求已有范围", async () => {
  const data = Buffer.from("0123456789abcdefghijklmnop");
  const server = downloadServer({ data, sha256: sha256Hex(data), failOnce: { 1: 1 } });
  const store = createMemoryStore();
  const saved = [];
  const first = createTransferClient(clientOptions(server, store, {
    saveBlob: async (blob, filename) => { saved.push({ blob, filename }); },
  }));
  const record = await first.startExport({ kind: "presets", filename: "presets.zip", options: {} });
  await assert.rejects(first.waitFor(record.id));
  assert.equal(record.state, "failed");
  assert.deepEqual(record.completed, [0]);
  assert.equal(saved.length, 0);

  const second = createTransferClient(clientOptions(server, store, {
    retryLimit: 2, saveBlob: async (blob, filename) => { saved.push({ blob, filename }); },
  }));
  await second.init();
  await second.retry(record.id);
  const done = await second.waitFor(record.id);
  assert.equal(done.state, "done");
  assert.equal(server.calls.ranges[0], 1);
  assert.equal(server.calls.ranges[1], 2);
  assert.equal(saved.length, 1);
  assert.equal(saved[0].filename, "presets.zip");
  assert.equal(Buffer.compare(Buffer.from(await saved[0].blob.arrayBuffer()), data), 0);
});

test("整文件摘要失败会清除坏分块并允许重新下载", async () => {
  const data = Buffer.from("0123456789abcdefghijklmnop");
  const server = downloadServer({ data, sha256: sha256Hex(data), corrupt: true });
  const store = createMemoryStore();
  const saved = [];
  const client = createTransferClient(clientOptions(server, store, {
    saveBlob: async (blob, filename) => { saved.push({ blob, filename }); },
  }));
  const record = await client.startExport({ kind: "presets", filename: "presets.zip", options: {} });
  await assert.rejects(client.waitFor(record.id), /摘要校验失败/);
  assert.equal(record.state, "failed");
  assert.deepEqual(record.completed, []);
  assert.equal([...store.dump().keys()].filter(key => key.includes(":chunk:")).length, 0);
  assert.equal(saved.length, 0);

  server.setCorrupt(false);
  await client.retry(record.id);
  const done = await client.waitFor(record.id);
  assert.equal(done.state, "done");
  assert.equal(saved.length, 1);
  assert.equal(Buffer.compare(Buffer.from(await saved[0].blob.arrayBuffer()), data), 0);
});

test("源文件未保留时进入待选状态且只接受原文件", async () => {
  const server = uploadServer();
  const session = server.create({ kind: "presets", filename: "p.json", size: 8, chunk_size: 8 });
  const store = createMemoryStore();
  let markNeedsSource;
  const needsSource = new Promise(resolve => { markNeedsSource = resolve; });
  const client = createTransferClient(clientOptions(server, store, {
    onChange: records => { if (records.find(item => item.id === session.id)?.state === "needs-source") markNeedsSource(); },
  }));
  await store.put("meta:" + session.id, {
    type: "upload", id: session.id, kind: "presets", filename: "p.json", size: 8, chunkSize: 8,
    chunks: 1, completed: [], uploadedBytes: 0, next: 0, state: "uploading", serverState: "uploading",
    error: "", errorStatus: 0, result: null, options: {}, sourceName: "p.json", sourceLastModified: 1234,
    createdAt: Date.now(), updatedAt: Date.now(), expiresAt: 9999999999,
  });
  await client.init();
  await client.resumeIncomplete();
  await needsSource;
  assert.equal(client.records.get(session.id).state, "needs-source");
  await assert.rejects(client.attachSource(session.id, new File([Buffer.alloc(8)], "other.json", { lastModified: 1234 })), /文件名不一致/);
  await assert.rejects(client.attachSource(session.id, new File([Buffer.alloc(8)], "p.json", { lastModified: 9999 })), /修改时间不一致/);
  await client.attachSource(session.id, new File([Buffer.alloc(8)], "p.json", { lastModified: 1234 }));
  const done = await client.waitFor(session.id);
  assert.equal(done.state, "committed");
  assert.equal(server.calls.commits, 1);
});
