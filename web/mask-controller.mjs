/* Copyright (c) 2026 BA7LCY. MIT License. */
import { createMaskEditor } from "./mask-editor.mjs";
import { MASK_MAX_PIXELS, isEmpty } from "./mask-pixels.mjs";
import { gallerySendRef } from "./studio-model.mjs";

const MAX_UPLOAD_BYTES = 24 * 1024 * 1024;
const PNG_PREFIX = "data:image/png;base64,";

export function maskSentence(image, mask) {
  const source = gallerySendRef(image), saved = gallerySendRef(mask);
  if (!source || !saved) return "";
  return '用图库 ' + source + ' 这张原图配合蒙版素材 ' + saved
    + ' 做局部重画，调用 nai_inpaint：image="' + source + '"，mask="' + saved
    + '"。请先问我想改成什么；没有具体修改要求时不要生成。';
}

function pngUpload(dataUrl, mask) {
  if (!mask || !Number.isInteger(mask.width) || !Number.isInteger(mask.height)
    || mask.width < 1 || mask.height < 1 || mask.width * mask.height > MASK_MAX_PIXELS
    || !(mask.data instanceof Uint8ClampedArray) || mask.data.length !== mask.width * mask.height
    || isEmpty(mask)) throw new Error("蒙版没有选区，请先画出想修改的地方");
  if (typeof dataUrl !== "string" || !dataUrl.startsWith(PNG_PREFIX)
    || dataUrl.length > PNG_PREFIX.length + Math.ceil(MAX_UPLOAD_BYTES / 3) * 4) {
    throw new Error("蒙版应为不超过 24 MB 的 PNG");
  }
  let bytes;
  try { bytes = Uint8Array.from(atob(dataUrl.slice(PNG_PREFIX.length)), value => value.charCodeAt(0)); }
  catch (_) { throw new Error("蒙版 PNG 无法读取，请重新画蒙版"); }
  const signature = [137, 80, 78, 71, 13, 10, 26, 10];
  if (bytes.length < 33 || bytes.length > MAX_UPLOAD_BYTES
    || !signature.every((value, index) => bytes[index] === value)
    || String.fromCharCode(...bytes.subarray(12, 16)) !== "IHDR") {
    throw new Error("蒙版 PNG 无法读取，请重新画蒙版");
  }
  const header = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (header.getUint32(8) !== 13 || header.getUint32(16) !== mask.width || header.getUint32(20) !== mask.height) {
    throw new Error("蒙版尺寸与画布不一致，请重新画蒙版");
  }
  return new Blob([bytes], { type:"image/png" });
}

function defaultName(image) {
  const nonce = globalThis.crypto?.randomUUID?.().replaceAll("-", "")
    || Date.now().toString(36) + Math.random().toString(36).slice(2, 12);
  return "蒙版-" + image.slice(0, 12) + "-" + nonce;
}

function recordMatches(record, name, mask, size) {
  return record && !Array.isArray(record) && typeof record.id === "string"
    && gallerySendRef(record.id) === record.id && record.name === name && record.mode === "image"
    && record.width === mask.width && record.height === mask.height && record.byte_size === size
    && Number.isInteger(record.revision) && record.revision > 0;
}

function unknownSave(name, cause) {
  const error = new Error('蒙版保存结果不明，先到素材库查找“' + name
    + '”。为免重复保存，这张画布不会再次上传；原图和画好的选区都还在。');
  error.blocked = true;
  error.cause = cause;
  return error;
}

// 存图和准备话术分开：已拿到有效素材编号后，填写失败也不再上传同一张 PNG。
export function createMaskController({ request, api = "", prepare = () => false,
  editorFactory = createMaskEditor, nameFactory = defaultName, isBusy = () => false } = {}) {
  if (typeof request !== "function") throw new TypeError("蒙版保存需要素材请求接口");
  let active = null;

  async function save(context, dataUrl, mask) {
    if (active !== context) throw new Error("这张蒙版画布已经关闭，请重新打开原图");
    if (context.saving) return false;
    context.saving = true;
    try {
      if (context.uncertain) throw unknownSave(context.uncertain.name);
      if (isBusy()) throw new Error("页面正在处理其他操作，请稍后再保存蒙版");
      const file = pngUpload(dataUrl, mask);
      if (!context.saved || context.saved.dataUrl !== dataUrl) {
        const name = String(nameFactory(context.image) ?? "").trim();
        if (!name || name.length > 80) throw new Error("蒙版素材名称应为 1 至 80 个字");
        let record;
        try {
          record = await request("/assets/upload?" + new URLSearchParams({ name, mode:"image" }), {
            method:"POST", headers:{ "Content-Type":"image/png" }, body:file, timeout:45000,
          });
        } catch (cause) {
          // 请求可能已落库时禁止重发；明确的 4xx 拒绝可由用户修正后再点保存。
          if (!Number.isInteger(cause?.status) || cause.status < 400 || cause.status >= 500) {
            context.uncertain = { name };
            throw unknownSave(name, cause);
          }
          throw cause;
        }
        if (!recordMatches(record, name, mask, file.size)) {
          context.uncertain = { name };
          throw unknownSave(name, new Error("素材返回的编号、尺寸或原图信息不完整"));
        }
        context.saved = { dataUrl, record:Object.freeze({ ...record }) };
      }
      const line = maskSentence(context.image, context.saved.record.id);
      if (active !== context) {
        const error = new Error("画布已经关闭；蒙版已保存，没有自动准备或发送话术");
        error.copyText = line;
        throw error;
      }
      try {
        if (await prepare(line) === false) throw new Error("无法自动填写或复制");
      } catch (cause) {
        const error = new Error("蒙版已保存，但没能自动填写或复制。请复制下面的话到聊天里，不必再次上传蒙版。");
        error.copyText = line;
        error.cause = cause;
        throw error;
      }
      return true;
    } finally { context.saving = false; }
  }

  function open(item) {
    const image = gallerySendRef(item);
    if (!image || isBusy() || active?.saving) return false;
    const previous = active;
    active = null;
    previous?.editor?.destroy();
    const context = { image, editor:null, saving:false, saved:null, uncertain:null };
    try {
      context.editor = editorFactory({
        image:String(api).replace(/\/$/, "") + "/gallery/" + encodeURIComponent(image) + "/image",
        onApply:(dataUrl, mask) => save(context, dataUrl, mask),
      });
      if (!context.editor || typeof context.editor.open !== "function") return false;
      active = context;
      context.editor.element?.addEventListener?.("close", () => {
        if (active === context) active = null;
        context.editor?.destroy();
      }, { once:true });
      if (context.editor.open() === false) { destroy(); return false; }
      return true;
    } catch (error) {
      if (active === context) active = null;
      context.editor?.destroy();
      throw error;
    }
  }

  function destroy() {
    const previous = active;
    active = null;
    previous?.editor?.destroy();
  }

  return { open, destroy, get saving() { return Boolean(active?.saving); } };
}
