// 画布交互与异步保存状态；像素计算独立，不访问任何接口。
import { MASK_MIN_RADIUS, MASK_MAX_RADIUS, MASK_MAX_GROW, createMask, paintStroke, countMask,
  maskToImageData, fillRectangle, fillEllipse, fillPolygon, refineMask, brushRadius, growPixels, toImageData } from "./mask-pixels.mjs";
export { MASK_MIN_RADIUS, MASK_MAX_RADIUS, MASK_MAX_GROW, MASK_PIXEL_THRESHOLD, MASK_MAX_PIXELS,
  createMask, paintStroke, dilateMask, closeMask, countMask, isEmpty, maskToImageData, maskFromPixels,
  fillRectangle, fillEllipse, fillPolygon, refineMask } from "./mask-pixels.mjs";
const BLACK = 0;
const UNDO_LIMIT = 20, UNDO_BYTES_LIMIT = 64 * 1024 * 1024;
const OVERLAY_COLOR = [255, 64, 96], OVERLAY_ALPHA = .55;
const ASYNC_REFINE_PIXELS = 1024 * 1024, TILE_PIXELS = 512 * 1024;

// ---------- 画布编辑器 ----------

// 样式跟着容器一起插进 DOM，改这个文件就够了，不用动页面的样式表。
const MASK_EDITOR_STYLE = `
.nai-mask-editor { position: fixed; inset: 0; margin: 0; width: 100vw; height: 100vh; max-width: none; max-height: none; box-sizing: border-box; transform: none; border: 0; border-radius: 0; padding: 16px; background: transparent; display: none; align-items: center; justify-content: center; color: var(--ink, #252629); }
.nai-mask-editor[open] { display: flex; }
.nai-mask-editor [hidden] { display: none !important; }
.nai-mask-editor::backdrop { background: rgba(8, 10, 14, .72); }
.nai-mask-panel { display: flex; flex-direction: column; gap: 12px; width: min(96vw, 1180px); max-width: 100%; max-height: 94vh; box-sizing: border-box; overflow: auto; padding: 16px; border-radius: 14px; background: var(--surface, #fff); color: var(--ink, #252629); box-shadow: 0 24px 64px rgba(0, 0, 0, .4); font: 14px/1.5 system-ui, "Microsoft YaHei", sans-serif; }
.nai-mask-head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 10px; }
.nai-mask-title { font-size: 16px; }
.nai-mask-status { color: var(--muted, #657067); font-size: 13px; flex: 1 1 0; min-width: 0; min-height: 1.5em; }
.nai-mask-stage { position: relative; align-self: center; flex: 0 0 auto; overflow: hidden; border-radius: 8px; background: repeating-conic-gradient(#b9c1bf 0% 25%, #e6eae8 0% 50%) 50% / 24px 24px; }
.nai-mask-base, .nai-mask-overlay { position: absolute; inset: 0; width: 100%; height: 100%; }
.nai-mask-overlay { touch-action: none; cursor: crosshair; }
.nai-mask-editor.is-erasing .nai-mask-overlay { cursor: cell; }
.nai-mask-tools, .nai-mask-modes { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.nai-mask-modes { width: 100%; }
.nai-mask-field, .nai-mask-check { display: inline-flex; align-items: center; gap: 8px; }
.nai-mask-field input[type="range"] { width: 140px; }
.nai-mask-number { min-width: 3ch; font-variant-numeric: tabular-nums; }
.nai-mask-button { padding: 6px 12px; border: 1px solid var(--line, #d2d8d4); border-radius: 8px; background: var(--input, #fff); color: var(--ink, #252629); font: inherit; cursor: pointer; }
.nai-mask-button:hover:not(:disabled) { background: var(--hover, #eef4ef); }
.nai-mask-button[aria-pressed="true"] { border-color: var(--accent, #24735d); background: var(--accent-bg, #dff1e8); }
.nai-mask-button:focus-visible, .nai-mask-overlay:focus-visible { outline: 2px solid var(--focus, #4ea890); outline-offset: 2px; }
.nai-mask-button:disabled { opacity: .45; cursor: default; }
.nai-mask-actions { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 8px; position: sticky; bottom: 0; background: var(--surface, #fff); padding-top: 4px; }
.nai-mask-clear { margin-right: auto; }
.nai-mask-primary { border-color: var(--accent, #24735d); background: var(--accent, #24735d); color: #fff; }
[data-theme="dark"] .nai-mask-primary { color: #10251e; }
.nai-mask-recovery textarea { display: block; width: 100%; box-sizing: border-box; min-height: 68px; max-height: 160px; background: var(--input, #fff); color: var(--ink, #252629); border: 1px solid var(--line, #d2d8d4); border-radius: 6px; }
@media (max-width: 720px) { .nai-mask-editor, .nai-mask-panel { padding: 12px; } .nai-mask-status { flex-basis: 100%; min-height: 4.5em; } .nai-mask-field input[type="range"] { width: 96px; } .nai-mask-button { padding: 6px 9px; } }
`;

// 建一个画布蒙版编辑器；没有 DOM（比如 Node）时返回 null。
// image 可以是已加载的 <img>，也可以是 data URL 字符串；width/height 只在拿不到图片尺寸时兜底。
// onApply(dataUrl, mask) 可以返回Promise；成功才关窗，失败保留画布，交给页面保存素材。
export function createMaskEditor({ image, onApply, width, height } = {}) {
  if (typeof document === "undefined" || typeof document.createElement !== "function") return null;

  let root = null;          // 模态容器 .nai-mask-editor
  let stage = null;         // 画布舞台，按窗口大小缩放
  let baseCanvas = null;    // 底图
  let overlay = null;       // 半透明蒙版层，也负责接收指针
  let status = null;        // 状态提示
  let brushInput = null;
  let brushOutput = null;
  let growInput = null;
  let growOutput = null;
  let fillInput = null;
  let undoButton = null;
  let applyButton = null;
  let polygonButton = null, cancelButton = null;
  let recovery = null, recoveryText = null;
  let modeButtons = [];
  let source = null;        // 解析后的图片来源（元素或 data URL 生成的 Image）
  let mask = null;          // 用户涂出来的原始蒙版
  let shaped = null;        // 闭运算/膨胀后的最终蒙版（缓存）
  let shapedVersion = -1;
  let shapedGrow = -1;
  let shapedFill = false;
  let maskVersion = 0;
  let refinement = null, workerFailed = false;
  let countedView = null, countedVersion = -1, selectedPixels = 0;
  let undoStack = [];
  let brush = 12;
  let erase = false;
  let tool = "brush", polygon = [], polygonBase = null;
  let strokeBase = null, startPoint = null;
  let saving = false, saveError = "", saveBlocked = false;
  let loadHandler = null, errorHandler = null;
  let grow = 0;
  let fillGaps = false;
  let drawing = false;
  let pointerId = null;
  let lastPoint = null;
  let dirty = null;         // 还没重绘的区域 { left, top, right, bottom }
  let frame = 0;            // requestAnimationFrame 句柄
  let returnFocus = null;   // 打开前焦点在哪，关闭时还回去
  let destroyed = false;

  // 和 studio.js 里同名工具一样的建节点方式，顺手把 text/data/属性分开处理。
  const node = (tag, props = {}, children = []) => {
    const element = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
      if (key === "text") element.textContent = value;
      else if (key === "class") element.className = value;
      else if (key === "data") Object.assign(element.dataset, value);
      else if (key in element) element[key] = value;
      else element.setAttribute(key, value);
    }
    element.append(...children.map(child => typeof child === "string" ? document.createTextNode(child) : child));
    return element;
  };

  function resolveSource() {
    if (source) return source;
    if (image && typeof image === "object") {
      source = image;
      return source;
    }
    if (typeof image === "string" && image) {
      const loader = new Image();
      loader.decoding = "async";
      loader.src = image;
      source = loader;
      return source;
    }
    return null;
  }

  // 画布尺寸优先跟图片真实像素走，拿不到再用调用方给的 width/height。
  function imageSize() {
    const picture = resolveSource();
    if (picture) {
      if (!picture.complete && !picture.naturalWidth) return null;
      const naturalWidth = Math.floor(picture.naturalWidth || 0);
      const naturalHeight = Math.floor(picture.naturalHeight || 0);
      if (naturalWidth > 0 && naturalHeight > 0) return { width: naturalWidth, height: naturalHeight };
      return null;
    }
    const givenWidth = Math.floor(Number(width) || 0);
    const givenHeight = Math.floor(Number(height) || 0);
    if (givenWidth > 0 && givenHeight > 0) return { width: givenWidth, height: givenHeight };
    return null;
  }

  function build() {
    if (root) return;
    root = node("dialog", { class: "nai-mask-editor", "aria-label": "画蒙版" });
    root.append(node("style", { text: MASK_EDITOR_STYLE }));
    status = node("span", { class: "nai-mask-status", role: "status", "aria-live": "polite" });
    const head = node("div", { class: "nai-mask-head" }, [node("strong", { class: "nai-mask-title", text: "画蒙版" }), status]);
    stage = node("div", { class: "nai-mask-stage" });
    baseCanvas = node("canvas", { class: "nai-mask-base", "aria-hidden": "true" });
    overlay = node("canvas", { class: "nai-mask-overlay", tabindex: "0", "aria-label": "蒙版画布" });
    stage.append(baseCanvas, overlay);
    const tools = node("div", { class: "nai-mask-tools" });
    const modes = node("div", { class: "nai-mask-modes", role: "group", "aria-label": "绘制工具" });
    for (const [label, value] of [["画笔", "brush"], ["橡皮", "erase"], ["矩形", "rectangle"], ["椭圆", "ellipse"], ["多边形", "polygon"]]) {
      const button = node("button", { class: "nai-mask-button", type: "button", text: label, data: { tool: value } });
      button.addEventListener("click", () => setTool(value));
      modeButtons.push(button); modes.append(button);
    }
    const brushField = node("label", { class: "nai-mask-field" }, ["笔刷半径"]);
    brushInput = node("input", { type: "range", min: String(MASK_MIN_RADIUS), max: String(MASK_MAX_RADIUS), step: "1", value: String(brush), "aria-label": "笔刷半径" });
    brushOutput = node("output", { class: "nai-mask-number", text: String(brush) });
    brushField.append(brushInput, brushOutput);
    undoButton = node("button", { class: "nai-mask-button", type: "button", text: "撤销" });
    polygonButton = node("button", { class: "nai-mask-button", type: "button", text: "完成多边形", hidden: true });
    const growField = node("label", { class: "nai-mask-field" }, ["扩展像素"]);
    growInput = node("input", { type: "range", min: "0", max: String(MASK_MAX_GROW), step: "1", value: String(grow), "aria-label": "扩展像素" });
    growOutput = node("output", { class: "nai-mask-number", text: String(grow) });
    growField.append(growInput, growOutput);
    const fillField = node("label", { class: "nai-mask-check", title: "先补缝再扩展；扩展为0时按1像素补缝" });
    fillInput = node("input", { type: "checkbox", "aria-label": "补缝隙" });
    fillField.append(fillInput, node("span", { text: "补缝隙" }));
    tools.append(modes, brushField, undoButton, polygonButton, growField, fillField);
    recoveryText = node("textarea", { readOnly: true, rows: 3, "aria-label": "可手动复制的话术" });
    recovery = node("div", { class: "nai-mask-recovery", hidden: true }, [node("span", { text: "可手动复制的话术" }), recoveryText]);
    const actions = node("div", { class: "nai-mask-actions" });
    const clearButton = node("button", { class: "nai-mask-button nai-mask-clear", type: "button", text: "清空" });
    cancelButton = node("button", { class: "nai-mask-button", type: "button", text: "取消" });
    applyButton = node("button", { class: "nai-mask-button nai-mask-primary", type: "button", text: "保存蒙版" });
    actions.append(clearButton, cancelButton, applyButton);
    root.append(node("div", { class: "nai-mask-panel" }, [head, stage, tools, recovery, actions]));
    brushInput.addEventListener("input", () => setBrush(brushInput.value));
    growInput.addEventListener("input", () => setGrow(growInput.value));
    fillInput.addEventListener("change", () => setFill(fillInput.checked));
    undoButton.addEventListener("click", undo);
    polygonButton.addEventListener("click", finishPolygon);
    clearButton.addEventListener("click", clearMask);
    cancelButton.addEventListener("click", () => close());
    applyButton.addEventListener("click", () => { void apply().catch(() => {}); });
    overlay.addEventListener("pointerdown", beginStroke);
    overlay.addEventListener("pointermove", moveStroke);
    overlay.addEventListener("pointerup", endStroke);
    overlay.addEventListener("pointercancel", cancelStroke);
    overlay.addEventListener("lostpointercapture", cancelStroke);
    overlay.addEventListener("dblclick", () => { if (tool === "polygon") finishPolygon(); });
    root.addEventListener("click", event => { if (event.target === root) close(); });
    root.addEventListener("cancel", event => { event.preventDefault(); close(); });
    root.addEventListener("close", () => { if (root && root.classList.contains("is-open")) finishClose(); });
    root.addEventListener("keydown", handleKeydown);
    setTool("brush"); syncControls();
  }

  function setTool(value) {
    if (saving || drawing || destroyed || !["brush", "erase", "rectangle", "ellipse", "polygon"].includes(value)) return false;
    cancelPolygon(); tool = value; erase = value === "erase";
    for (const button of modeButtons) button.setAttribute("aria-pressed", String(button.dataset.tool === tool));
    if (root) root.classList.toggle("is-erasing", erase);
    syncControls(); return true;
  }

  function setBrush(value) {
    if (saving || drawing) return;
    brush = brushRadius(value);
    if (brushInput) brushInput.value = String(brush);
    if (brushOutput) brushOutput.textContent = String(Math.round(brush));
  }

  function setGrow(value) {
    if (saving || drawing) return;
    grow = growPixels(value);
    if (growInput) growInput.value = String(grow);
    if (growOutput) growOutput.textContent = String(grow);
    resetShape(); if (!saveBlocked) saveError = "";
    if (mask) { paintOverlay(); syncControls(); }
  }

  function setFill(value) {
    if (saving || drawing) return;
    fillGaps = Boolean(value);
    if (fillInput) fillInput.checked = fillGaps;
    resetShape(); if (!saveBlocked) saveError = "";
    if (mask) { paintOverlay(); syncControls(); }
  }

  function cancelRefinement() {
    if (!refinement) return;
    const { timer, worker } = refinement;
    refinement = null;
    clearTimeout(timer);
    worker?.terminate();
  }

  function resetShape() {
    cancelRefinement();
    shaped = countedView = null;
  }

  function rememberShape(view) {
    shaped = view;
    shapedVersion = maskVersion;
    shapedGrow = grow;
    shapedFill = fillGaps;
    return view;
  }

  function selectedCount(view) {
    if (countedView !== view || countedVersion !== maskVersion) {
      selectedPixels = countMask(view);
      countedView = view;
      countedVersion = maskVersion;
    }
    return selectedPixels;
  }

  // 小图直接算；大图边拖边保留原笔迹，最后一次改动才交给工作线程。
  function deferShape() {
    const job = { timer: 0, worker: null };
    refinement = job;
    job.timer = setTimeout(() => {
      if (refinement !== job) return;
      const fallback = event => {
        event?.preventDefault?.();
        if (refinement !== job) return;
        workerFailed = true; cancelRefinement(); paintOverlay(); syncControls();
      };
      try {
        const worker = new Worker(new URL("./mask-refine-worker.mjs", import.meta.url), { type: "module" });
        job.worker = worker;
        worker.onerror = worker.onmessageerror = fallback;
        worker.onmessage = ({ data }) => {
          if (refinement !== job) return;
          if (!(data?.buffer instanceof ArrayBuffer) || data.buffer.byteLength !== mask.data.length ||
              !Number.isInteger(data.selected) || data.selected < 0 || data.selected > mask.data.length) {
            fallback(); return;
          }
          const view = rememberShape({ width: mask.width, height: mask.height, data: new Uint8ClampedArray(data.buffer) });
          countedView = view; countedVersion = maskVersion; selectedPixels = data.selected;
          cancelRefinement(); paintOverlay(view); syncControls();
        };
        const buffer = mask.data.slice().buffer;
        worker.postMessage({ width: mask.width, height: mask.height, buffer, grow, fillGaps }, [buffer]);
      } catch {
        fallback();
      }
    }, 50);
  }

  function effectiveMask(force = false) {
    if (!mask || !grow && !fillGaps) return mask;
    if (shaped && shapedVersion === maskVersion && shapedGrow === grow && shapedFill === fillGaps) return shaped;
    if (!force && (drawing || polygon.length)) return mask;
    if (!force && root?.open && !destroyed && !workerFailed && typeof Worker === "function" &&
        mask.data.length >= ASYNC_REFINE_PIXELS) {
      if (!refinement) deferShape();
      return mask;
    }
    cancelRefinement();
    return rememberShape(refineMask(mask, { grow, fillGaps }));
  }

  function touch() {
    maskVersion += 1;
    resetShape(); if (!saveBlocked) saveError = "";
    if (recovery && !saveBlocked) recovery.hidden = true;
  }


  function prepareSurface() {
    const size = imageSize();
    if (!size) return false;
    if (!mask || mask.width !== size.width || mask.height !== size.height) createSurface(size.width, size.height);
    drawBase();
    return true;
  }

  function createSurface(canvasWidth, canvasHeight) {
    mask = createMask(canvasWidth, canvasHeight);
    shaped = null;
    undoStack = [];
    dirty = null;
    touch();
    baseCanvas.width = canvasWidth;
    baseCanvas.height = canvasHeight;
    overlay.width = canvasWidth;
    overlay.height = canvasHeight;
    drawBase();
    paintOverlay();
    syncControls();
  }

  function drawBase() {
    if (!mask || !baseCanvas) return;
    const context = baseCanvas.getContext("2d");
    if (!context) return;
    context.clearRect(0, 0, mask.width, mask.height);
    const picture = resolveSource();
    if (!picture) return;
    const ready = picture.naturalWidth > 0 || (picture.complete && picture.width > 0);
    if (!ready) return;
    try {
      context.drawImage(picture, 0, 0, mask.width, mask.height);
    } catch (error) {
      // 图片还没解码完时浏览器会抛错；load 事件里会再画一次，这里不用管。
    }
  }

  // 按窗口把画布等比缩到能放下的最大尺寸；图片再大也不会把按钮挤出屏幕。
  function layout() {
    if (!mask || !stage || !root) return;
    const viewWidth = typeof window === "undefined" ? 1280 : window.innerWidth || 1280;
    const viewHeight = typeof window === "undefined" ? 800 : window.innerHeight || 800;
    const panel = root.querySelector(".nai-mask-panel");
    const fixed = [".nai-mask-head", ".nai-mask-tools", ".nai-mask-actions", ".nai-mask-recovery"]
      .reduce((sum, selector) => { const element = root.querySelector(selector); return sum + (element && !element.hidden ? element.getBoundingClientRect().height : 0); }, 80);
    const maxWidth = Math.max(32, Math.min((panel?.clientWidth || viewWidth - 32) - 32, 1280));
    const maxHeight = Math.max(32, Math.min(viewHeight * .94 - fixed, 900));
    const scale = Math.min(1, maxWidth / mask.width, maxHeight / mask.height);
    stage.style.width = Math.max(1, Math.round(mask.width * scale)) + "px";
    stage.style.height = Math.max(1, Math.round(mask.height * scale)) + "px";
  }

  function overlayPixels(view, left, top, pixelsWide, pixelsHigh, data = new Uint8ClampedArray(pixelsWide * pixelsHigh * 4)) {
    data.fill(0);
    const red = OVERLAY_COLOR[0];
    const green = OVERLAY_COLOR[1];
    const blue = OVERLAY_COLOR[2];
    for (let y = 0; y < pixelsHigh; y++) {
      const row = (top + y) * view.width;
      for (let x = 0; x < pixelsWide; x++) {
        const value = view.data[row + left + x];
        if (!value) continue;
        const offset = (y * pixelsWide + x) * 4;
        data[offset] = red;
        data[offset + 1] = green;
        data[offset + 2] = blue;
        data[offset + 3] = Math.round(value * OVERLAY_ALPHA);
      }
    }
    return data;
  }

  // 重画整层时复用一条 RGBA 缓冲，不再为大图分配整张临时像素层。
  function paintOverlay(view = effectiveMask()) {
    if (!view || !overlay) return;
    const context = overlay.getContext("2d");
    if (!context) return;
    const rows = Math.min(view.height, Math.max(1, Math.floor(TILE_PIXELS / view.width)));
    const tile = new Uint8ClampedArray(view.width * rows * 4);
    for (let top = 0; top < view.height; top += rows) {
      const height = Math.min(rows, view.height - top);
      const data = height === rows ? tile : tile.subarray(0, view.width * height * 4);
      overlayPixels(view, 0, top, view.width, height, data);
      context.putImageData(toImageData(data, view.width, height), 0, top);
    }
  }

  function markDirty(left, top, right, bottom) {
    if (!mask) return;
    const clipped = {
      left: Math.max(0, Math.floor(left)),
      top: Math.max(0, Math.floor(top)),
      right: Math.min(mask.width, Math.ceil(right)),
      bottom: Math.min(mask.height, Math.ceil(bottom)),
    };
    if (clipped.right <= clipped.left || clipped.bottom <= clipped.top) return;
    if (!dirty) { dirty = clipped; return; }
    dirty = {
      left: Math.min(dirty.left, clipped.left),
      top: Math.min(dirty.top, clipped.top),
      right: Math.max(dirty.right, clipped.right),
      bottom: Math.max(dirty.bottom, clipped.bottom),
    };
  }

  // 涂抹时只补脏区，一帧最多一次，不整张图重画。
  function flush() {
    if (!mask || !dirty || !overlay) return;
    const rect = dirty;
    dirty = null;
    const context = overlay.getContext("2d");
    if (!context) return;
    const wide = rect.right - rect.left;
    const high = rect.bottom - rect.top;
    const data = overlayPixels(mask, rect.left, rect.top, wide, high);
    context.putImageData(toImageData(data, wide, high), rect.left, rect.top);
  }

  function schedule() {
    if (frame) return;
    if (typeof window !== "undefined" && typeof window.requestAnimationFrame === "function") {
      frame = window.requestAnimationFrame(() => { frame = 0; flush(); });
    } else {
      frame = setTimeout(() => { frame = 0; flush(); }, 16);
    }
  }

  function cancelFrame() {
    if (!frame) return;
    if (typeof window !== "undefined" && typeof window.cancelAnimationFrame === "function") window.cancelAnimationFrame(frame);
    else clearTimeout(frame);
    frame = 0;
  }

  function pointerPoint(event) {
    if (!overlay) return null;
    const box = overlay.getBoundingClientRect();
    if (!box.width || !box.height) return null;
    return {
      x: (event.clientX - box.left) * (overlay.width / box.width),
      y: (event.clientY - box.top) * (overlay.height / box.height),
    };
  }

  function beginStroke(event) {
    if (!mask || drawing || saving || destroyed || !root?.open) return;
    if (event.button !== undefined && event.button !== 0) return;
    const point = pointerPoint(event);
    if (!point) return;
    event.preventDefault();
    if (tool === "polygon") {
      if (!polygonBase) polygonBase = new Uint8ClampedArray(mask.data);
      const last = polygon[polygon.length - 1];
      if (!last || Math.hypot(last.x - point.x, last.y - point.y) > .01) polygon.push(point);
      previewPolygon(); syncControls(); return;
    }
    drawing = true; pointerId = event.pointerId; startPoint = lastPoint = point;
    strokeBase = remember();
    if (pointerId !== undefined && typeof overlay.setPointerCapture === "function") {
      try { overlay.setPointerCapture(pointerId); } catch { /* 指针已松开时忽略捕获失败 */ }
    }
    if (tool === "rectangle" || tool === "ellipse") previewShape(point);
    else {
      paintStroke(mask, [point], { radius: brush, erase }); touch();
      markDirty(point.x - brush - 1, point.y - brush - 1, point.x + brush + 1, point.y + brush + 1); schedule();
    }
    syncControls();
  }

  function moveStroke(event) {
    if (!drawing || !mask || saving) return;
    if (event.pointerId !== undefined && event.pointerId !== pointerId) return;
    event.preventDefault();
    const coalesced = typeof event.getCoalescedEvents === "function" ? event.getCoalescedEvents() : null;
    const points = [...(coalesced?.length ? coalesced : [event])].map(pointerPoint).filter(Boolean);
    if (!points.length) return;
    if (tool === "rectangle" || tool === "ellipse") previewShape(points[points.length - 1]);
    else {
      paintStroke(mask, [lastPoint, ...points], { radius: brush, erase }); touch();
      for (const point of [lastPoint, ...points]) markDirty(point.x - brush - 1, point.y - brush - 1, point.x + brush + 1, point.y + brush + 1);
      schedule();
    }
    lastPoint = points[points.length - 1];
  }

  function previewShape(point) {
    mask.data.set(strokeBase);
    (tool === "rectangle" ? fillRectangle : fillEllipse)(mask, startPoint, point);
    touch(); markDirty(0, 0, mask.width, mask.height); schedule();
  }

  function endStroke(event) {
    if (!drawing || event?.pointerId !== undefined && event.pointerId !== pointerId) return;
    if (event) moveStroke(event);
    drawing = false; const held = pointerId; pointerId = null; lastPoint = startPoint = strokeBase = null;
    if (held !== undefined && held !== null && overlay?.hasPointerCapture?.(held)) overlay.releasePointerCapture(held);
    cancelFrame(); dirty = null; touch(); paintOverlay(); syncControls();
  }

  function cancelStroke(event) {
    if (!drawing || event?.pointerId !== undefined && event.pointerId !== pointerId) return false;
    if (mask && strokeBase) mask.data.set(strokeBase);
    if (undoStack[undoStack.length - 1] === strokeBase) undoStack.pop();
    drawing = false; pointerId = lastPoint = startPoint = strokeBase = null;
    cancelFrame(); dirty = null; touch(); paintOverlay(); syncControls(); return true;
  }

  function previewPolygon() {
    mask.data.set(polygonBase);
    if (polygon.length >= 3) fillPolygon(mask, polygon);
    paintStroke(mask, polygon, { radius: 1 });
    for (const point of polygon) paintStroke(mask, [point], { radius: 2 });
    touch(); paintOverlay();
  }

  function finishPolygon() {
    if (saving || drawing || !mask || polygon.length < 3) return false;
    mask.data.set(polygonBase); remember(); fillPolygon(mask, polygon);
    polygon = []; polygonBase = null; touch(); paintOverlay(); syncControls(); return true;
  }

  function cancelPolygon() {
    if (!polygonBase || !mask) return false;
    mask.data.set(polygonBase); polygon = []; polygonBase = null;
    touch(); paintOverlay(); syncControls(); return true;
  }

  function remember() {
    if (!mask) return null;
    const backup = new Uint8ClampedArray(mask.data);
    undoStack.push(backup);
    const limit = Math.max(1, Math.min(UNDO_LIMIT, Math.floor(UNDO_BYTES_LIMIT / mask.data.byteLength)));
    while (undoStack.length > limit) undoStack.shift();
    return backup;
  }

  function undo() {
    if (saving || drawing || !mask) return false;
    if (polygonBase) return cancelPolygon();
    if (!undoStack.length) return false;
    mask.data.set(undoStack.pop()); touch(); paintOverlay(); syncControls(); return true;
  }

  function clearMask() {
    if (saving || drawing || !mask) return false;
    cancelPolygon();
    if (countMask(mask) === 0) return false;
    remember(); mask.data.fill(BLACK); touch(); paintOverlay(); syncControls(); return true;
  }

  function syncControls() {
    if (!root || !undoButton || !applyButton) return;
    for (const control of root.querySelectorAll("button,input")) control.disabled = saving || drawing || !mask;
    cancelButton.disabled = saving;
    undoButton.disabled = saving || drawing || !mask || !undoStack.length && !polygonBase;
    polygonButton.hidden = tool !== "polygon";
    polygonButton.disabled = saving || drawing || polygon.length < 3;
    const view = mask && !drawing ? effectiveMask() : null;
    const selected = view && !refinement ? selectedCount(view) : 0;
    applyButton.disabled = saving || drawing || Boolean(refinement) || !selected || polygon.length > 0 || saveBlocked;
    applyButton.textContent = saving ? "正在保存…" : "保存蒙版";
    if (status) status.textContent = saving ? "正在保存蒙版，不会自动出图…" : saveError ||
      (!mask ? "正在读取图片…" : polygon.length ? "多边形已选 " + polygon.length + " 个点；点完成、双击或按 Enter 合上，Esc 取消当前多边形。" :
        refinement ? "正在计算补缝和扩展…" : selected ? "已选中 " + selected + " 个像素；保存只准备重画话术，不自动出图。" : "白色区域会被重画；画笔涂抹，矩形/椭圆拖动，多边形逐点点击。");
  }

  async function apply() {
    if (saving || drawing || destroyed || !mask || polygon.length || saveBlocked) return null;
    const view = effectiveMask();
    if (refinement || !selectedCount(view)) return null;
    saving = true; saveError = ""; if (recovery) recovery.hidden = true; syncControls();
    try {
      const snapshot = { width: view.width, height: view.height, data: new Uint8ClampedArray(view.data) };
      const canvas = document.createElement("canvas");
      canvas.width = snapshot.width; canvas.height = snapshot.height;
      const context = canvas.getContext("2d");
      if (!context) throw new Error("这个浏览器无法创建蒙版画布");
      context.putImageData(maskToImageData(snapshot), 0, 0);
      const dataUrl = canvas.toDataURL("image/png");
      const accepted = typeof onApply === "function" ? await onApply(dataUrl, snapshot) : true;
      if (destroyed) return null;
      if (accepted === false) throw new Error("蒙版还没准备好，画布已保留，请再试一次");
      saving = false; syncControls(); close(); return dataUrl;
    } catch (error) {
      saving = false;
      if (!destroyed) {
        saveError = error?.message || "蒙版保存失败，画布已保留"; saveBlocked = Boolean(error?.blocked);
        if (typeof error?.copyText === "string") { recoveryText.value = error.copyText; recovery.hidden = false; }
        syncControls(); layout();
        if (!recovery.hidden) { recoveryText.focus(); recoveryText.select(); }
      }
      throw error;
    } finally {
      saving = false; if (!destroyed) syncControls();
    }
  }

  function focusOverlay() {
    if (!overlay || typeof overlay.focus !== "function") return;
    try { overlay.focus({ preventScroll: true }); } catch (error) { overlay.focus(); }
  }

  function handleKeydown(event) {
    if (event.key === "Escape") {
      event.preventDefault(); event.stopPropagation();
      if (!saving && !cancelPolygon() && !cancelStroke()) close();
      return;
    }
    if (event.key === "Enter" && tool === "polygon" && polygon.length) { event.preventDefault(); finishPolygon(); }
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") { event.preventDefault(); undo(); }
  }

  function open() {
    if (destroyed || saving) return false;
    build(); if (root.open) return true;
    if (typeof root.showModal !== "function") throw new Error("这个浏览器不支持蒙版弹窗，请换用新版浏览器");
    if (!root.isConnected) document.body.append(root);
    returnFocus = document.activeElement;
    root.classList.add("is-open"); root.showModal();
    if (typeof window !== "undefined") { window.removeEventListener("resize", layout); window.addEventListener("resize", layout); }
    try { if (!prepareSurface()) waitForSource(); } catch (error) { saveError = error.message; }
    layout(); syncControls(); focusOverlay(); return true;
  }

  function clearSourceWait() {
    if (source?.removeEventListener) {
      if (loadHandler) source.removeEventListener("load", loadHandler);
      if (errorHandler) source.removeEventListener("error", errorHandler);
    }
    loadHandler = errorHandler = null;
  }

  function waitForSource() {
    const element = resolveSource();
    if (!element?.addEventListener) { saveError = "没有可用的图片"; syncControls(); return; }
    clearSourceWait();
    loadHandler = () => {
      clearSourceWait(); if (destroyed) return;
      try { if (!prepareSurface()) throw new Error("图片读取失败，请换一张图"); }
      catch (error) { saveError = error.message; syncControls(); return; }
      if (root?.open) { layout(); paintOverlay(); syncControls(); focusOverlay(); }
    };
    errorHandler = () => { clearSourceWait(); if (!destroyed) { saveError = "图片读取失败，请换一张图"; syncControls(); } };
    if (element.complete) {
      if (element.naturalWidth) loadHandler();
      else errorHandler();
      return;
    }
    element.addEventListener("load", loadHandler, { once: true });
    element.addEventListener("error", errorHandler, { once: true });
  }

  function close() {
    if (saving) return false;
    return finishClose();
  }

  function finishClose() {
    if (!root) return false;
    cancelStroke(); cancelPolygon(); dirty = null; cancelFrame(); clearSourceWait(); cancelRefinement();
    root.classList.remove("is-open"); if (root.open) root.close();
    if (typeof window !== "undefined") window.removeEventListener("resize", layout);
    const target = returnFocus; returnFocus = null;
    if (target && typeof target.focus === "function" && document.contains(target)) {
      try { target.focus({ preventScroll: true }); } catch { /* 原焦点不可用时不抢焦点 */ }
    }
    return true;
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true; saving = false; finishClose(); clearSourceWait();
    root?.remove();
    root = stage = baseCanvas = overlay = status = null;
    brushInput = brushOutput = growInput = growOutput = fillInput = null;
    undoButton = applyButton = polygonButton = cancelButton = recovery = recoveryText = null;
    modeButtons = []; undoStack = []; polygon = [];
    mask = shaped = countedView = source = polygonBase = strokeBase = null;
  }


  return {
    // element 第一次被拿的时候才建 DOM；不打开编辑器也就不用付出建节点的开销。
    get element() { if (!root && !destroyed) build(); return root; },
    open,
    close,
    mask: () => { const view = effectiveMask(true); return view ? { width: view.width, height: view.height, data: new Uint8ClampedArray(view.data) } : null; },
    setTool, undo, clear: clearMask, finishPolygon, setGrow, setFill,
    get saving() { return saving; },
    apply,
    destroy,
  };
}
