/* Copyright (c) 2026 BA7LCY. MIT License. */
// Persistent browser-side transfers. The server owns upload/export sessions;
// this client keeps the source file and downloaded chunks in IndexedDB so a
// refresh, a closed tab or a restarted plugin can continue where it stopped.

export const UPLOAD_CHUNK = 2 * 1024 * 1024;
export const DOWNLOAD_CHUNK = 4 * 1024 * 1024;
export const TRANSFER_TTL_MS = 7 * 24 * 60 * 60 * 1000;
const DB_NAME = "nai-studio-transfers";
const STORE = "items";
const META = "meta:";
const BLOB = "blob:";

export function createMemoryStore(initial = {}) {
  const values = new Map(Object.entries(initial));
  return {
    async get(key) { return values.get(key); },
    async put(key, value) { values.set(key, value); },
    async delete(key) { values.delete(key); },
    async keys() { return [...values.keys()]; },
    dump() { return values; },
  };
}

export function createIdbStore(factory = globalThis.indexedDB) {
  let opened = null;
  const open = () => {
    if (!opened) {
      if (!factory) return Promise.reject(new Error("浏览器不支持 IndexedDB，无法保存续传进度"));
      opened = new Promise((resolve, reject) => {
        const request = factory.open(DB_NAME, 1);
        request.onupgradeneeded = () => {
          if (!request.result.objectStoreNames.contains(STORE)) request.result.createObjectStore(STORE);
        };
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error || new Error("无法打开传输数据库"));
        request.onblocked = () => reject(new Error("传输数据库被其他页面占用，请关闭旧页面后重试"));
      });
    }
    return opened;
  };
  const run = async (mode, action) => {
    const db = await open();
    return new Promise((resolve, reject) => {
      const transaction = db.transaction(STORE, mode);
      const request = action(transaction.objectStore(STORE));
      transaction.oncomplete = () => resolve(request?.result);
      transaction.onerror = () => reject(transaction.error || request?.error || new Error("传输数据库读写失败"));
      transaction.onabort = () => reject(transaction.error || request?.error || new Error("传输数据库写入被中止"));
    });
  };
  return {
    get: key => run("readonly", store => store.get(key)),
    put: (key, value) => run("readwrite", store => store.put(value, key)),
    delete: key => run("readwrite", store => store.delete(key)),
    keys: () => run("readonly", store => store.getAllKeys()),
  };
}

// A compact incremental SHA-256 implementation used when crypto.subtle is not
// available (plain HTTP pages are not a secure context in many browsers).
const K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);
const rotr = (value, bits) => (value >>> bits) | (value << (32 - bits));

export class Sha256 {
  constructor() {
    this.h = new Uint32Array([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]);
    this.buffer = new Uint8Array(64);
    this.length = 0;
    this.total = 0;
  }

  _block(block) {
    const w = new Uint32Array(64);
    for (let i = 0; i < 16; i++) {
      w[i] = ((block[i * 4] << 24) | (block[i * 4 + 1] << 16) | (block[i * 4 + 2] << 8) | block[i * 4 + 3]) >>> 0;
    }
    for (let i = 16; i < 64; i++) {
      const s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >>> 3);
      const s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let [a, b, c, d, e, f, g, h] = this.h;
    for (let i = 0; i < 64; i++) {
      const s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + s1 + ch + K[i] + w[i]) >>> 0;
      const s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (s0 + maj) >>> 0;
      h = g; g = f; f = e; e = (d + temp1) >>> 0;
      d = c; c = b; b = a; a = (temp1 + temp2) >>> 0;
    }
    this.h[0] = (this.h[0] + a) >>> 0;
    this.h[1] = (this.h[1] + b) >>> 0;
    this.h[2] = (this.h[2] + c) >>> 0;
    this.h[3] = (this.h[3] + d) >>> 0;
    this.h[4] = (this.h[4] + e) >>> 0;
    this.h[5] = (this.h[5] + f) >>> 0;
    this.h[6] = (this.h[6] + g) >>> 0;
    this.h[7] = (this.h[7] + h) >>> 0;
  }

  update(data) {
    const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
    this.total += bytes.length;
    let offset = 0;
    while (offset < bytes.length) {
      const take = Math.min(64 - this.length, bytes.length - offset);
      this.buffer.set(bytes.subarray(offset, offset + take), this.length);
      this.length += take;
      offset += take;
      if (this.length === 64) {
        this._block(this.buffer);
        this.length = 0;
      }
    }
    return this;
  }

  digestHex() {
    const copy = new Sha256();
    copy.h = this.h.slice();
    copy.buffer = this.buffer.slice();
    copy.length = this.length;
    copy.total = this.total;
    const padLength = copy.length < 56 ? 56 - copy.length : 120 - copy.length;
    const pad = new Uint8Array(padLength + 8);
    pad[0] = 0x80;
    const view = new DataView(pad.buffer);
    const bits = copy.total * 8;
    view.setUint32(padLength, Math.floor(bits / 0x100000000), false);
    view.setUint32(padLength + 4, bits >>> 0, false);
    copy.update(pad);
    return [...copy.h].map(value => value.toString(16).padStart(8, "0")).join("");
  }
}

export function sha256Hex(data) {
  const hash = new Sha256();
  hash.update(data);
  return hash.digestHex();
}

const isAbort = error => error?.name === "AbortError";
const abortError = () => {
  const error = new Error("传输已暂停");
  error.name = "AbortError";
  return error;
};
const terminal = record => record.type === "upload"
  ? record.state === "committed" || record.state === "failed"
  : ["done", "downloaded", "failed"].includes(record.state);
const chunkCount = record => Math.max(1, Math.ceil(record.size / record.chunkSize));
const chunkLength = (record, index) => Math.max(0, Math.min(record.chunkSize, record.size - index * record.chunkSize));
const uploadedBytes = record => record.completed.reduce((total, index) => total + chunkLength(record, index), 0);

export function defaultSaveBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.hidden = true;
  try {
    document.body.append(link);
    link.click();
  } finally {
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }
}

export class TransferClient {
  constructor({
    api = "", fetchImpl = null, store = null, onChange = () => {}, saveBlob = defaultSaveBlob,
    sleep = ms => new Promise(resolve => setTimeout(resolve, ms)), cryptoImpl = globalThis.crypto,
    retryLimit = 4, pollInterval = 1000, uploadConcurrency = 4, downloadConcurrency = 3,
    uploadChunkSize = UPLOAD_CHUNK, downloadChunkSize = DOWNLOAD_CHUNK,
  } = {}) {
    this.api = api;
    this.fetch = fetchImpl || globalThis.fetch?.bind(globalThis);
    this.store = store;
    this.onChange = onChange;
    this.saveBlob = saveBlob;
    this.sleep = sleep;
    this.crypto = cryptoImpl;
    this.retryLimit = retryLimit;
    this.pollInterval = pollInterval;
    this.uploadConcurrency = uploadConcurrency;
    this.downloadConcurrency = downloadConcurrency;
    this.uploadChunkSize = uploadChunkSize;
    this.downloadChunkSize = downloadChunkSize;
    this.records = new Map();
    this.running = new Map();
    this.writes = new Map();
    this.waiters = new Map();
    this.loaded = null;
  }

  async init() {
    if (!this.loaded) {
      this.loaded = (async () => {
        if (!this.store) this.store = createIdbStore();
        const keys = await this.store.keys();
        for (const key of keys) {
          if (!String(key).startsWith(META)) continue;
          const record = await this.store.get(key);
          if (record && record.id && (record.type === "upload" || record.type === "download")) {
            this.records.set(record.id, record);
          }
        }
      })();
    }
    await this.loaded;
    return this;
  }

  sorted() {
    return [...this.records.values()].sort((a, b) => (b.createdAt || 0) - (a.createdAt || 0));
  }

  async list() {
    await this.init();
    return this.sorted();
  }

  _copy(record) {
    const { file, controller, ...rest } = record;
    return { ...rest, completed: [...(rest.completed || [])] };
  }

  _emit() {
    try {
      const value = this.onChange(this.sorted());
      if (value && typeof value.catch === "function") value.catch(() => {});
    } catch (_) { /* UI callbacks must not break a transfer. */ }
    for (const [id, entries] of [...this.waiters]) {
      const remaining = [];
      for (const notify of entries) if (!notify()) remaining.push(notify);
      if (remaining.length) this.waiters.set(id, remaining);
      else this.waiters.delete(id);
    }
  }

  async _save(record) {
    record.updatedAt = Date.now();
    const previous = this.writes.get(record.id) || Promise.resolve();
    const next = previous.catch(() => {}).then(() => this.store.put(META + record.id, this._copy(record)));
    this.writes.set(record.id, next);
    await next;
    this._emit();
    return record;
  }

  async _request(path, { method = "GET", body, headers, signal } = {}) {
    if (!this.fetch) throw new Error("浏览器不支持网络请求");
    let response;
    try {
      response = await this.fetch(this.api + path, {
        method, body, headers, signal, credentials: "same-origin",
      });
    } catch (error) {
      if (isAbort(error)) throw error;
      const wrapped = new Error(error?.message || "网络请求失败");
      wrapped.status = 0;
      wrapped.cause = error;
      throw wrapped;
    }
    let text = "";
    try { text = await response.text(); } catch (error) { if (isAbort(error)) throw error; }
    let value = null;
    if (text) { try { value = JSON.parse(text); } catch (_) { /* non-JSON error page */ } }
    if (!response.ok) {
      const detail = value?.detail;
      let message = typeof detail === "string" ? detail : detail?.message;
      if (!message && response.status === 401) message = "登录状态已失效，请重新登录";
      const error = new Error(message || `请求失败（${response.status}）`);
      error.status = response.status;
      error.detail = detail;
      if (detail && typeof detail === "object") {
        if (detail.next !== undefined) error.next = detail.next;
        if (Array.isArray(detail.completed)) error.completed = detail.completed;
      }
      throw error;
    }
    if (value === null) {
      const error = new Error("服务器返回了无效数据");
      error.status = response.status;
      throw error;
    }
    return value;
  }

  _retryable(error) {
    if (!error || isAbort(error)) return false;
    const status = error.status;
    return !Number.isInteger(status) || status === 0 || status === 408 || status === 425
      || status === 429 || status >= 500;
  }

  _delay(attempt) {
    return Math.min(15000, 750 * (2 ** attempt));
  }

  async _digest(bytes) {
    if (this.crypto?.subtle) {
      try {
        const digest = await this.crypto.subtle.digest("SHA-256", bytes);
        return [...new Uint8Array(digest)].map(value => value.toString(16).padStart(2, "0")).join("");
      } catch (_) { /* fall back to the portable implementation */ }
    }
    return sha256Hex(bytes);
  }

  _sourceKey(id) { return `${BLOB}${id}:source`; }
  _chunkKey(id, index) { return `${BLOB}${id}:chunk:${index}`; }

  async _source(record) {
    if (record.file) return record.file;
    try {
      const blob = await this.store.get(this._sourceKey(record.id));
      if (blob && typeof blob.slice === "function") { record.file = blob; return blob; }
    } catch (_) { /* storage can be unavailable */ }
    return null;
  }

  async _needSource(record) {
    record.state = "needs-source";
    record.error = "浏览器没有保留原文件，请重新选择同一个文件后继续";
    await this._save(record);
    const error = new Error(record.error);
    error.needsSource = true;
    throw error;
  }

  _applyUploadStatus(record, status) {
    if (!status || !Array.isArray(status.completed)) return;
    record.chunks = Number(status.chunks) || record.chunks;
    record.chunkSize = Number(status.chunk_size) || record.chunkSize;
    record.size = Number(status.size) || record.size;
    record.completed = [...new Set(status.completed)].sort((a, b) => a - b);
    record.uploadedBytes = status.uploaded_bytes !== undefined && status.uploaded_bytes !== null
      ? Number(status.uploaded_bytes) || 0 : uploadedBytes(record);
    record.next = status.next ?? null;
    record.serverState = status.state || "";
    if (status.expires_at) record.expiresAt = status.expires_at;
    if (status.state === "committed") {
      record.state = "committed"; record.result = status.result ?? null; record.error = ""; record.errorStatus = 0;
    } else if (status.state === "failed") {
      record.state = "failed"; record.error = status.error || "上传失败"; record.errorStatus = 422;
    } else if (status.state === "committing") {
      record.state = "committing";
    } else if (record.state !== "paused" && record.state !== "needs-source") {
      record.state = status.state === "ready" ? "ready" : "uploading";
    }
  }

  async _getUpload(record, signal) {
    const status = await this._request(`/transfers/uploads/${encodeURIComponent(record.id)}`, { signal });
    this._applyUploadStatus(record, status);
    await this._save(record);
    return status;
  }

  async _uploadOne(record, index, signal) {
    const start = index * record.chunkSize;
    const end = Math.min(record.size, start + record.chunkSize);
    for (let attempt = 0; ; attempt++) {
      try {
        const source = await this._source(record);
        if (!source) await this._needSource(record);
        const blob = source.slice(start, end);
        const bytes = new Uint8Array(await blob.arrayBuffer());
        const digest = await this._digest(bytes);
        const status = await this._request(
          `/transfers/uploads/${encodeURIComponent(record.id)}/chunks/${index}?sha256=${digest}`,
          { method: "PUT", body: blob, headers: { "Content-Type": "application/octet-stream" }, signal },
        );
        this._applyUploadStatus(record, status);
        await this._save(record);
        return;
      } catch (error) {
        if (isAbort(error)) throw error;
        if (error.needsSource) throw error;
        if (error.status === 409) {
          const status = await this._getUpload(record, signal);
          if (status.state === "committed" || status.state === "failed") return;
          if (status.state === "committing") {
            await this._pollUploadCommit(record, signal);
            return;
          }
        }
        if (!this._retryable(error) || attempt >= this.retryLimit) throw error;
        await this.sleep(this._delay(attempt), signal);
      }
    }
  }

  async _pollUploadCommit(record, signal) {
    for (;;) {
      await this.sleep(this.pollInterval, signal);
      const status = await this._getUpload(record, signal);
      if (status.state === "committed") return;
      if (status.state === "failed") throw new Error(status.error || "上传提交失败");
      if (status.state === "ready" || status.state === "uploading") return this._upload(record, signal);
    }
  }

  async _upload(record, signal) {
    for (let round = 0; round < 6; round++) {
      if (signal.aborted) throw abortError();
      const status = await this._getUpload(record, signal);
      if (status.state === "committed") return;
      if (status.state === "failed") throw new Error(status.error || "上传失败");
      if (status.state === "committing") { await this._pollUploadCommit(record, signal); return; }
      if (status.state === "uploading") {
        const missing = [];
        for (let index = 0; index < chunkCount(record); index++) if (!record.completed.includes(index)) missing.push(index);
        if (!missing.length) continue;
        await this._pool(missing, this.uploadConcurrency, (index, childSignal) => this._uploadOne(record, index, childSignal), signal);
        continue;
      }
      if (status.state !== "ready") throw new Error("服务器返回了未知的上传状态");
      record.state = "committing";
      await this._save(record);
      let commitError = null;
      try {
        const result = await this._request(`/transfers/uploads/${encodeURIComponent(record.id)}/commit`, { method: "POST", signal });
        this._applyUploadStatus(record, result);
        await this._save(record);
        if (record.state === "committed") return;
        if (record.state === "failed") throw new Error(record.error || "上传提交失败");
      } catch (error) {
        if (isAbort(error)) throw error;
        commitError = error;
      }
      // A lost response does not mean the import did not happen. Query the
      // persisted state before ever sending the commit again.
      const after = await this._getUpload(record, signal);
      if (after.state === "committed") return;
      if (after.state === "failed") throw new Error(after.error || commitError?.message || "上传提交失败");
      if (after.state === "committing") { await this._pollUploadCommit(record, signal); return; }
      if (after.state === "ready") continue;
      if (commitError) throw commitError;
    }
    throw new Error("上传状态没有稳定完成，请稍后重试");
  }

  async startUpload({ kind, file, options = {}, filename = "" }) {
    await this.init();
    if (!file || !Number.isSafeInteger(file.size) || file.size <= 0) throw new Error("文件为空或无法读取");
    const name = String(filename || file.name || "upload.bin");
    const created = await this._request("/transfers/uploads", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind, filename: name, size: file.size, chunk_size: this.uploadChunkSize, options }),
    });
    const record = {
      type: "upload", id: created.id, kind, filename: name, size: file.size,
      chunkSize: created.chunk_size || this.uploadChunkSize, chunks: created.chunks || 0,
      completed: [...(created.completed || [])], uploadedBytes: 0, next: created.next ?? null,
      state: "uploading", serverState: created.state || "uploading", error: "", errorStatus: 0,
      result: created.result ?? null, options, sourceName: file.name || name, sourceType: file.type || "",
      sourceLastModified: Number.isFinite(file.lastModified) ? file.lastModified : null,
      sourceStored: false, createdAt: Date.now(), updatedAt: Date.now(), expiresAt: created.expires_at || null,
      file,
    };
    record.uploadedBytes = uploadedBytes(record);
    try {
      await this.store.put(this._sourceKey(record.id), file);
      record.sourceStored = true;
    } catch (_) { /* The in-memory file can still finish this page session. */ }
    this.records.set(record.id, record);
    await this._save(record);
    this._kick(record);
    return record;
  }

  async attachSource(id, file) {
    await this.init();
    const record = this.records.get(id);
    if (!record || record.type !== "upload") throw new Error("找不到这个上传任务");
    if (!file || file.size !== record.size) throw new Error("请选择原来的同一个文件");
    if (record.sourceName && file.name && file.name !== record.sourceName) {
      throw new Error("请选择原来的同一个文件（文件名不一致）");
    }
    if (Number.isFinite(record.sourceLastModified) && Number.isFinite(file.lastModified)
        && file.lastModified !== record.sourceLastModified) {
      throw new Error("请选择原来的同一个文件（修改时间不一致）");
    }
    record.file = file;
    try { await this.store.put(this._sourceKey(id), file); record.sourceStored = true; } catch (_) { record.sourceStored = false; }
    record.state = "uploading"; record.error = ""; record.errorStatus = 0;
    await this._save(record);
    this._kick(record);
    return record;
  }

  async startExport({ kind, filename, options = {} }) {
    await this.init();
    const created = await this._request("/transfers/exports", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind, filename, options }),
    });
    const record = {
      type: "download", id: created.id, kind, filename: String(filename || created.filename || "export.bin"),
      size: 0, chunkSize: this.downloadChunkSize, chunks: 0, completed: [], downloadedBytes: 0,
      state: "building", serverState: created.state || "queued", builtBytes: created.built_bytes || 0,
      error: "", errorStatus: 0, sha256: "", etag: "", createdAt: Date.now(), updatedAt: Date.now(),
      expiresAt: created.expires_at || null,
    };
    this.records.set(record.id, record);
    await this._save(record);
    this._kick(record);
    return record;
  }

  async _existingChunks(id) {
    const prefix = `${BLOB}${id}:chunk:`;
    const keys = await this.store.keys();
    const result = [];
    for (const key of keys) {
      if (!String(key).startsWith(prefix)) continue;
      const index = Number(String(key).slice(prefix.length));
      if (!Number.isSafeInteger(index) || index < 0) continue;
      const blob = await this.store.get(key);
      if (blob && typeof blob.size === "number") result.push(index);
    }
    return result;
  }

  async _clearChunks(record) {
    const prefix = `${BLOB}${record.id}:chunk:`;
    const keys = await this.store.keys();
    for (const key of keys) if (String(key).startsWith(prefix)) await this.store.delete(key);
    record.completed = []; record.downloadedBytes = 0;
    await this._save(record);
  }

  async _downloadOne(record, index, signal) {
    const start = index * record.chunkSize;
    const end = Math.min(record.size, start + record.chunkSize) - 1;
    const expected = end - start + 1;
    for (let attempt = 0; ; attempt++) {
      try {
        const response = await this.fetch(`${this.api}/transfers/exports/${encodeURIComponent(record.id)}/download`, {
          credentials: "same-origin", headers: { Range: `bytes=${start}-${end}` }, signal,
        });
        if (!response.ok) {
          let text = "";
          try { text = await response.text(); } catch (_) { /* ignore */ }
          let value = null; try { value = JSON.parse(text); } catch (_) { /* ignore */ }
          const detail = value?.detail;
          const message = typeof detail === "string" ? detail : detail?.message;
          const error = new Error(message || `下载分块失败（${response.status}）`);
          error.status = response.status;
          throw error;
        }
        const blob = await response.blob();
        if (blob.size !== expected) {
          const error = new Error("下载分块大小与声明不一致"); error.status = 0; throw error;
        }
        if (response.status === 200 && record.chunks > 1 && start !== 0) {
          const error = new Error("服务器未按范围返回下载分块"); error.status = 416; throw error;
        }
        const range = response.headers?.get?.("content-range");
        if (response.status === 206 && range && !range.startsWith(`bytes ${start}-${end}/`)) {
          const error = new Error("服务器返回了错误的下载范围"); error.status = 416; throw error;
        }
        await this.store.put(this._chunkKey(record.id, index), blob);
        record.completed = [...new Set([...record.completed, index])].sort((a, b) => a - b);
        record.downloadedBytes = record.completed.reduce((total, value) => total + chunkLength(record, value), 0);
        await this._save(record);
        return;
      } catch (error) {
        if (isAbort(error)) throw error;
        if (!this._retryable(error) || attempt >= this.retryLimit) throw error;
        await this.sleep(this._delay(attempt), signal);
      }
    }
  }

  async _saveDownload(record) {
    const parts = [];
    for (let index = 0; index < record.chunks; index++) {
      const blob = await this.store.get(this._chunkKey(record.id, index));
      if (!blob || typeof blob.size !== "number" || blob.size !== chunkLength(record, index)) {
        record.state = "failed"; record.error = "本地下载分块不完整，请重试";
        await this._save(record);
        throw new Error(record.error);
      }
      parts.push(blob);
    }
    const type = record.filename.toLowerCase().endsWith(".json") ? "application/json" : "application/zip";
    const blob = new Blob(parts, { type });
    try {
      await this.saveBlob(blob, record.filename);
    } catch (error) {
      record.state = "downloaded"; record.error = error?.message || "浏览器未能保存下载文件";
      await this._save(record);
      throw error;
    }
    record.state = "done"; record.error = ""; record.errorStatus = 0;
    record.completed = []; record.downloadedBytes = record.size;
    await this._save(record);
    const prefix = `${BLOB}${record.id}:chunk:`;
    const keys = await this.store.keys();
    for (const key of keys) if (String(key).startsWith(prefix)) await this.store.delete(key);
    return record;
  }

  async _verifyDownload(record, signal) {
    const hash = new Sha256();
    for (let index = 0; index < record.chunks; index++) {
      if (signal.aborted) throw abortError();
      const blob = await this.store.get(this._chunkKey(record.id, index));
      if (!blob || blob.size !== chunkLength(record, index)) {
        const error = new Error("本地下载分块不完整"); error.status = 0; throw error;
      }
      hash.update(new Uint8Array(await blob.arrayBuffer()));
    }
    return hash.digestHex();
  }

  async _download(record, signal) {
    if (record.state === "done") return;
    if (record.state === "downloaded" || record.state === "saving") {
      record.state = "saving"; await this._save(record);
      await this._saveDownload(record);
      return;
    }
    if (!record.size || record.serverState !== "completed") {
      record.state = "building"; await this._save(record);
      let status = await this._request(`/transfers/exports/${encodeURIComponent(record.id)}`, { signal });
      while (status.state === "queued" || status.state === "running") {
        record.builtBytes = Number(status.built_bytes) || 0;
        record.serverState = status.state;
        await this._save(record);
        await this.sleep(this.pollInterval, signal);
        status = await this._request(`/transfers/exports/${encodeURIComponent(record.id)}`, { signal });
      }
      if (status.state === "failed") {
        record.serverState = "failed";
        throw new Error(status.error || "导出失败");
      }
      if (status.state !== "completed") throw new Error("服务器返回了未知的导出状态");
      record.size = Number(status.size) || 0;
      if (!record.size) throw new Error("导出文件为空");
      record.sha256 = status.sha256 || "";
      record.etag = status.etag || "";
      record.chunks = Math.ceil(record.size / record.chunkSize);
      record.serverState = "completed";
      record.builtBytes = record.size;
      record.state = "downloading";
      await this._save(record);
    }
    // Only chunks actually present in local storage count. A stale record may
    // outlive its blobs when the browser evicts storage.
    const existing = new Set(await this._existingChunks(record.id));
    record.completed = [...existing]
      .filter(index => index < record.chunks).sort((a, b) => a - b);
    record.downloadedBytes = record.completed.reduce((total, value) => total + chunkLength(record, value), 0);
    await this._save(record);
    const missing = [];
    for (let index = 0; index < record.chunks; index++) if (!record.completed.includes(index)) missing.push(index);
    if (missing.length) {
      record.state = "downloading"; await this._save(record);
      await this._pool(missing, this.downloadConcurrency, (index, childSignal) => this._downloadOne(record, index, childSignal), signal);
    }
    record.state = "saving"; await this._save(record);
    if (record.sha256) {
      const actual = await this._verifyDownload(record, signal);
      if (actual !== record.sha256) {
        await this._clearChunks(record);
        record.state = "downloading";
        await this._save(record);
        throw new Error("下载文件摘要校验失败，已清除分块，请重试");
      }
    }
    await this._saveDownload(record);
  }

  async saveDownload(id) {
    await this.init();
    const record = this.records.get(id);
    if (!record || record.type !== "download") throw new Error("找不到这个下载任务");
    if (record.state === "done") return record;
    if (!["downloaded", "saving"].includes(record.state)) throw new Error("下载还没有完成，暂时不能保存");
    record.state = "saving"; await this._save(record);
    try { return await this._saveDownload(record); }
    catch (error) {
      if (record.state !== "downloaded") {
        record.state = "downloaded"; record.error = error?.message || "保存失败"; await this._save(record);
      }
      throw error;
    }
  }

  async _pool(items, limit, worker, signal) {
    if (!items.length) return;
    const child = new AbortController();
    const forward = () => child.abort();
    if (signal.aborted) child.abort(); else signal.addEventListener("abort", forward, { once: true });
    let next = 0, firstError = null;
    const run = async () => {
      while (!child.signal.aborted) {
        const index = next++;
        if (index >= items.length) return;
        try { await worker(items[index], child.signal); }
        catch (error) {
          if (!firstError) firstError = error;
          child.abort();
          return;
        }
      }
    };
    await Promise.all(Array.from({ length: Math.min(limit, items.length) }, run));
    signal.removeEventListener("abort", forward);
    if (signal.aborted) throw abortError();
    if (firstError) throw firstError;
  }

  _kick(record) {
    if (this.running.has(record.id)) return this.running.get(record.id);
    const controller = new AbortController();
    record.controller = controller;
    const work = (async () => {
      let failure = null;
      try {
        if (record.type === "upload") await this._upload(record, controller.signal);
        else await this._download(record, controller.signal);
      } catch (error) {
        failure = error;
        if (!isAbort(error)) {
          if (error?.needsSource) {
            record.state = "needs-source"; record.error = error.message || "需要重新选择原文件";
          } else if (record.state !== "paused") {
            record.state = "failed"; record.error = error?.message || "传输失败";
            record.errorStatus = error?.status || 0;
          }
          try { await this._save(record); } catch (_) { /* storage may be unavailable */ }
        }
      } finally {
        this.running.delete(record.id);
        record.controller = null;
        this._emit();
      }
      return failure;
    })();
    this.running.set(record.id, work);
    return work;
  }

  async pause(id) {
    await this.init();
    const record = this.records.get(id);
    if (!record || terminal(record)) return record;
    if (!["paused", "needs-source"].includes(record.state)) record.resumeState = record.state;
    record.state = "paused";
    record.controller?.abort();
    await this._save(record);
    return record;
  }

  async resume(id) {
    await this.init();
    const record = this.records.get(id);
    if (!record) throw new Error("传输记录不存在");
    if (terminal(record)) return record;
    if (record.type === "download" && ["downloaded", "saving"].includes(record.state)) {
      return this.saveDownload(id);
    }
    const previous = this.running.get(id);
    if (previous) await previous.catch(() => {});
    record.controller = null;
    if (record.type === "upload") {
      const status = await this._getUpload(record, new AbortController().signal);
      if (status.state === "committed") return record;
      if (status.state === "failed") {
        record.state = "failed"; record.error = status.error || "上传已失败"; await this._save(record);
        throw new Error(record.error);
      }
      record.state = status.state === "ready" ? "ready" : status.state === "committing" ? "committing" : "uploading";
    } else {
      record.state = record.size && record.serverState === "completed" ? "downloading"
        : ["queued", "running", "completed"].includes(record.serverState) ? "building" : "building";
    }
    record.error = ""; record.errorStatus = 0;
    await this._save(record);
    this._kick(record);
    return record;
  }

  async retry(id) {
    await this.init();
    const record = this.records.get(id);
    if (!record) throw new Error("传输记录不存在");
    if (record.state === "done" || record.state === "committed") return record;
    if (record.type === "download" && record.state === "failed" && record.serverState === "failed") {
      const status = await this._request(`/transfers/exports/${encodeURIComponent(record.id)}/retry`, { method: "POST" });
      record.state = "building"; record.serverState = status.state || "queued"; record.error = ""; record.errorStatus = 0;
      await this._save(record);
      this._kick(record);
      return record;
    }
    if (record.state === "failed") {
      if (record.type === "upload" && record.serverState === "failed") {
        throw new Error("上次提交可能已经写入了部分内容；请先核对导入结果，再决定是否重新上传");
      }
      record.state = record.type === "upload" ? "uploading"
        : record.serverState === "completed" ? "downloading" : "building";
      record.error = ""; record.errorStatus = 0;
      await this._save(record);
      this._kick(record);
      return record;
    }
    if (record.state === "paused" || record.state === "needs-source") return this.resume(id);
    if (record.state === "downloaded") return this.saveDownload(id);
    if (!this.running.has(id)) this._kick(record);
    return record;
  }

  async restart(id) {
    await this.init();
    const record = this.records.get(id);
    if (!record || record.type !== "upload") throw new Error("只有上传任务可以重新开始");
    const source = await this._source(record);
    if (!source) await this._needSource(record);
    const options = record.options || {};
    const filename = record.filename;
    const kind = record.kind;
    await this.remove(id);
    return this.startUpload({ kind, file: source, options, filename });
  }

  async remove(id) {
    await this.init();
    const record = this.records.get(id);
    if (!record) return;
    if (record.state === "committing") throw new Error("正在提交，不能删除传输任务");
    record.controller?.abort();
    const work = this.running.get(id);
    if (work) await work.catch(() => {});
    try {
      const path = record.type === "upload"
        ? `/transfers/uploads/${encodeURIComponent(id)}`
        : `/transfers/exports/${encodeURIComponent(id)}`;
      await this._request(path, { method: "DELETE" });
    } catch (error) {
      // A 409 means the server still owns the commit or the running export.
      // Keep the local record so the durable result can be observed later.
      if (error?.status === 409) throw error;
      /* other failures: the server session still expires on its own */
    }
    const keys = await this.store.keys();
    for (const key of keys) {
      if (key === META + id || String(key).startsWith(`${BLOB}${id}:`)) await this.store.delete(key);
    }
    this.records.delete(id);
    this.writes.delete(id);
    this._emit();
  }

  async clearFinished() {
    await this.init();
    for (const record of [...this.records.values()]) {
      if (record.state === "done" || record.state === "committed") await this.remove(record.id);
    }
  }

  async cleanup(now = Date.now()) {
    await this.init();
    for (const record of [...this.records.values()]) {
      if (!terminal(record)) continue;
      const expires = Number(record.expiresAt) ? Number(record.expiresAt) * (Number(record.expiresAt) < 1e12 ? 1000 : 1)
        : (record.updatedAt || record.createdAt || 0) + TRANSFER_TTL_MS;
      if (expires < now) await this.remove(record.id);
    }
  }

  async resumeIncomplete() {
    await this.init();
    for (const record of this.records.values()) {
      if (record.type === "upload") {
        if (["uploading", "ready", "committing"].includes(record.state)) this._kick(record);
      } else if (["building", "downloading", "saving"].includes(record.state)) {
        this._kick(record);
      }
    }
  }

  waitFor(id) {
    return this.init().then(() => new Promise((resolve, reject) => {
      const check = () => {
        const record = this.records.get(id);
        if (!record) { reject(new Error("传输记录已删除")); return true; }
        if (!terminal(record)) return false;
        if (record.state === "failed") {
          const error = new Error(record.error || "传输失败");
          error.status = record.errorStatus || 0;
          error.record = record;
          reject(error);
        } else resolve(record);
        return true;
      };
      if (check()) return;
      const entries = this.waiters.get(id) || [];
      entries.push(check);
      this.waiters.set(id, entries);
    }));
  }
}

export function createTransferClient(options) {
  return new TransferClient(options);
}
