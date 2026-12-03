/* Copyright (c) 2026 BA7LCY. MIT License. */
import { fragmentSelection, fragmentSelectionRecord } from "./fragment-model.mjs";
import { boundedText } from "./text-model.mjs";
export const CATEGORIES = ["character", "clothing", "scene", "action", "item", "unclassified"];
const EMPTY = [];
export const freshId = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), n => n.toString(16).padStart(2, "0")).join("");
export const joinPrompts = (...parts) => parts.filter(Boolean).join(", ");
/**
 * Lower-cased search text for one entry: every field the search box looks at,
 * one field per line so a term can never match across a field boundary.
 * Built once per entry and cached on the item (see `selectVisible`).
 */
export const searchText = item => [item.name, item.description, item.artist_prompt, item.negative_prompt, item.prompt, item.category]
  .map(value => String(value ?? "").toLocaleLowerCase()).join("\n");
/** Query split into the distinct lower-case terms every match must contain. */
export const searchTerms = query => {
  const terms = [];
  for (const term of String(query ?? "").toLocaleLowerCase().split(/[\s,，]+/)) if (term && !terms.includes(term)) terms.push(term);
  return terms;
};
/**
 * True when `next` only adds characters to `previous`, so every entry that
 * matches `next` also matches `previous`: the previous result set is a superset
 * that can be narrowed in place instead of scanning the whole library again.
 * `matches` is monotone under that relation because a term that contains the
 * previous term as a prefix implies it (`"blue"` in the text implies `"bl"`).
 */
export const refines = (previous, next) => {
  const before = String(previous ?? ""), after = String(next ?? "");
  return Boolean(before) && before !== after && after.startsWith(before);
};
export const matches = (item, query) => {
  const terms = String(query).toLocaleLowerCase().split(/[\s,，]+/).filter(Boolean);
  if (!terms.length) return true;
  const text = item.haystack ?? [item.name, item.description, item.artist_prompt, item.negative_prompt, item.prompt]
    .map(value => String(value ?? "").toLocaleLowerCase()).join("\n");
  return terms.every(term => text.includes(term));
};
/**
 * The rows the library shows for one model/category/query state.
 *
 * One pass, no intermediate arrays: the old implementation ran `Array#filter`
 * over the whole document and asked `matches` to build the haystack again for
 * every row, which is the hottest loop in the UI at 28k presets.
 *
 * `previous` ({ rows, query }) may be handed back from an earlier call with the
 * same model/category/favorites state; when the new query only extends the old
 * one the previous result is used as the source, turning a 28k scan per
 * keystroke into a scan of the rows still on screen.
 */
export function selectVisible(rows, options = {}, previous = null) {
  const model = options.model;
  const category = options.category ?? "all";
  const query = options.query ?? "";
  const favoritesOnly = Boolean(options.favoritesOnly);
  const hideDefaultOnly = Boolean(options.hideDefaultOnly);
  // An empty query is the common case (every category switch, every page flip),
  // so it skips the split and the whole term loop.
  const terms = query ? searchTerms(query) : EMPTY;
  const source = previous?.rows && refines(previous.query, query) ? previous.rows : rows;
  if (terms.length && source === rows) for (const item of rows) item.haystack ??= searchText(item);
  const kept = [];
  for (const item of source) {
    if (item.model !== model && !item.shared) continue;
    if (hideDefaultOnly && item.kind === "presets" && item.default_only) continue;
    if (category !== "all" && item.category !== category) continue;
    if (favoritesOnly && !item.favorite) continue;
    if (terms.length) {
      const text = item.haystack ?? (item.haystack = searchText(item));
      let keep = true;
      for (const term of terms) if (!text.includes(term)) { keep = false; break; }
      if (!keep) continue;
    }
    kept.push(item);
  }
  return kept;
}
/**
 * Resolve a page number typed into the pager. Only digits are accepted; the
 * value is clamped to 1..pages and anything else falls back to the page already
 * shown, so a mistyped or out-of-range entry can never page past the ends.
 */
export function pageTarget(raw, pages, current = 1) {
  const count = Math.max(1, Math.trunc(Number(pages)) || 1);
  const shown = Math.min(Math.max(1, Math.trunc(Number(current)) || 1), count);
  const text = String(raw ?? "").trim();
  if (!/^\d+$/.test(text)) return { page:shown, valid:false, clamped:false };
  const value = Number(text);
  const page = Math.min(Math.max(1, value), count);
  return { page, valid:true, clamped:page !== value };
}
export const composition = (entries, ids, model) => joinPrompts(...entries.filter(item => ids.has(item.id) && (item.model === model || item.shared))
  .sort((a, b) => CATEGORIES.indexOf(a.category) - CATEGORIES.indexOf(b.category)).map(item => item.prompt));

export function uniqueName(entries, candidate, model) {
  const names = new Set(entries.filter(item => !model || item.model === model || item.shared).map(item => item.name.toLocaleLowerCase()));
  let name = candidate, n = 2;
  while (names.has(name.toLocaleLowerCase())) name = `${candidate} (${n++})`;
  return name;
}
export function validateEntry(entry, kind) {
  if (typeof entry.name !== "string" || !entry.name.trim() || !boundedText(entry.name.trim(), 120)) throw new Error("name");
  const keys = kind === "fragments" ? ["prompt", "description"] : ["artist_prompt", "preview_prompt", "description"];
  if (keys.some(key => !boundedText(entry[key], 16000))) throw new Error("prompt");
  if (!["nai4", "nai5"].includes(entry.model)) throw new Error("model");
  if (typeof (entry.favorite ?? false) !== "boolean") throw new Error("favorite");
  if (typeof (entry.shared ?? false) !== "boolean") throw new Error("shared");
  if (kind === "fragments") {
    if (!CATEGORIES.includes(entry.category) || !entry.prompt.trim()) throw new Error("category");
    fragmentSelection(entry);
  } else {
    if (typeof (entry.default_only ?? false) !== "boolean" || typeof (entry.append_quality ?? false) !== "boolean") throw new Error("import");
    if (entry.negative_prompt !== null && !boundedText(entry.negative_prompt, 16000)) throw new Error("prompt");
    const size = /^(\d+)[xX](\d+)$/.exec(entry.preview_size);
    if (!size || size.slice(1).some(n => +n < 64 || +n > 2048 || +n % 64) || +size[1] * +size[2] > 2097152) throw new Error("size");
  }
}
export function moveItem(entries, id, relativeId) {
  const result = [...entries], from = result.findIndex(item => item.id === id), to = result.findIndex(item => item.id === relativeId);
  if (from >= 0 && to >= 0) result.splice(to, 0, result.splice(from, 1)[0]);
  return result;
}
const parsed = value => typeof value === "string" ? JSON.parse(value) : value;

export function importDocument(input, model = "nai4") {
  const source = input?.config ?? input;
  if (!source || typeof source !== "object") throw new Error("import");
  const presets = Array.isArray(source) ? source : parsed(source.presets ?? []);
  const fragments = parsed(source.fragments ?? []);
  // 只认数组：旧版按「名字→提示词」字典导出的文件不再转换，让导入明确失败。
  if (!Array.isArray(presets) || !Array.isArray(fragments)) throw new Error("import");
  const normalize = (item, kind) => {
    if (!item || typeof item !== "object" || Array.isArray(item)) throw new Error("import");
    let value;
    const family = item.model ?? model;
    const resolved = family === "nai4" || String(family).startsWith("nai-diffusion-4-5-") ? "nai4"
        : family === "nai5" || String(family).startsWith("nai-diffusion-5-") ? "nai5" : null;
    if (kind === "presets") {
      value = { id: item.id, name: item.name, model: resolved, artist_prompt: item.artist_prompt ?? "",
        negative_prompt: item.negative_prompt ?? null, preview_prompt: item.preview_prompt ?? "a tree by the river, illustration",
        preview_size: item.preview_size ?? "832x1216", description: item.description ?? "",
        default_only: item.default_only ?? false, append_quality: item.append_quality ?? false };
    } else value = { id: item.id, name: item.name, model: resolved, category: item.category ?? "unclassified", prompt: item.prompt, description: item.description ?? "", ...fragmentSelectionRecord(item) };
    value.favorite = item.favorite ?? false;
    value.shared = item.shared ?? false;
    validateEntry(value, kind);
    return { ...value, name: value.name.trim() };
  };
  if (!presets.length && !fragments.length) throw new Error("import");
  return { presets: presets.map(item => normalize(item, "presets")), fragments: fragments.map(item => normalize(item, "fragments")), defaults: source.defaults ?? {} };
}

/* ------------------------------------------------------------------ *
 * Connection manager and access list. These run without a DOM so the
 * settings dialog and the node tests exercise the same code.
 * ------------------------------------------------------------------ */

const parseList = value => {
  if (Array.isArray(value)) return value;
  if (typeof value !== "string" || !value.trim()) return [];
  try {
    const parsed = JSON.parse(value);
    return Array.isArray(parsed) ? parsed : [];
  } catch (_) {
    return [];
  }
};

/** 当前只使用官方、原生和 OpenAI 三种接口类型。 */
const PROTOCOLS = new Set(["openai", "novelai", "native"]);
const protocolOf = value => {
  const text = String(value ?? "");
  return PROTOCOLS.has(text) ? text : "openai";
};

/** 连接列表来自 JSON 字符串，只保留当前字段。 */
export function loadConnections(raw) {
  return parseList(raw)
    .filter(item => item && typeof item === "object")
    .map(item => ({
      id: String(item.id ?? ""),
      name: String(item.name ?? item.id ?? ""),
      protocol: protocolOf(item.protocol),
      base_url: String(item.base_url ?? ""),
      keys: keyList(item),
      proxy: String(item.proxy ?? ""),
      stream: Boolean(item.stream),
      cost_limit: item.cost_limit !== false,
    }))
    .filter(item => item.id);
}
/** 只读取当前密钥列表，不转换旧标量字段。 */
export function keyList(item) {
  if (Array.isArray(item.keys)) {
    return item.keys.map(value => String(value ?? "").trim()).filter(Boolean);
  }
  return [];
}
export function dumpConnections(list) {
  return JSON.stringify((list ?? [])
    .filter(item => item && typeof item === "object" && item.id)
    .map(item => ({
      id: String(item.id), name: String(item.name ?? ""), protocol: protocolOf(item.protocol),
      base_url: String(item.base_url ?? ""), keys: keyList(item), proxy: String(item.proxy ?? ""),
      stream: Boolean(item.stream), cost_limit: item.cost_limit !== false,
    })));
}

/** Ordered ids: unknown ids dropped, duplicates collapsed, then every id the
 *  list knows but the order misses is appended in list order. */
export function loadChain(raw, ids = []) {
  const known = new Set((ids ?? []).map(String)), order = [];
  for (const value of parseList(raw)) {
    const id = String(value ?? "");
    if (id && known.has(id) && !order.includes(id)) order.push(id);
  }
  for (const id of known) if (!order.includes(id)) order.push(id);
  return order;
}
/** `ids` is the live connection id list, so a chain can never keep a stale id. */
export function dumpChain(order, ids = []) {
  const known = new Set((ids ?? []).map(String)), kept = [];
  for (const value of order ?? []) {
    const id = String(value ?? "");
    if (id && known.has(id) && !kept.includes(id)) kept.push(id);
  }
  return JSON.stringify(kept);
}

export function nextConnectionId(ids = []) {
  const taken = new Set((ids ?? []).map(String));
  let index = 1;
  while (taken.has(`conn-${index}`)) index += 1;
  return `conn-${index}`;
}

/** Move by insert so any delta lands where the caller asked, clamped to the ends. */
export function moveStep(order, index, delta) {
  const items = [...(order ?? [])], from = Math.trunc(Number(index)), step = Math.trunc(Number(delta)) || 0;
  if (!Number.isInteger(from) || from < 0 || from >= items.length || !step) return items;
  const to = Math.min(Math.max(from + step, 0), items.length - 1);
  items.splice(to, 0, items.splice(from, 1)[0]);
  return items;
}

/** Whitelist text: separators are whitespace, ASCII/CJK commas and semicolons. */
export const splitIds = raw => {
  const seen = new Set(), ids = [];
  for (const part of String(raw ?? "").split(/[\s,，;；、]+/)) {
    const id = part.trim();
    if (id && !seen.has(id)) { seen.add(id); ids.push(id); }
  }
  return ids;
};
/** One id per line is what `access.allowlist` has always been saved as. */

/** Colour of the health dot: "off" | "bad" | "warn" | "ok". `now` is epoch seconds. */
export function healthTone(entry, now) {
  if (!entry || !entry.attempts) return "off";
  const clock = Number(now) || Math.floor(Date.now() / 1000);
  if (Number(entry.cooling_until) > clock) return "bad";
  if (!entry.successes) return "bad";
  return (entry.successes / entry.attempts < 0.6 || Number(entry.consecutive) > 0) ? "warn" : "ok";
}

/** Nearest-rank percentile of the latency samples, in milliseconds. */
export function latencyPercentile(values, p = 50) {
  const sorted = [...(values ?? [])].map(Number).filter(Number.isFinite).sort((left, right) => left - right);
  if (!sorted.length) return 0;
  const share = Math.min(Math.max(Number(p) || 0, 0), 100) / 100;
  const rank = Math.min(Math.max(Math.ceil(share * sorted.length) - 1, 0), sorted.length - 1);
  return sorted[rank];
}

/** Rows for the gallery filter bar, applied to the loaded page only. */
export function filterGallery(items, { mode = "all", model = "", family = "", query = "", favoritesOnly = false } = {}) {
  const needle = String(query ?? "").toLowerCase();
  return (items ?? []).filter(item => {
    if (!item) return false;
    const value = String(item.model ?? "");
    if (family === "nai4" && !value.includes("nai-diffusion-4-5-")) return false;
    if (family === "nai5" && !value.includes("nai-diffusion-5")) return false;
    if (model && value !== model) return false;
    if ((mode === "favorites" || favoritesOnly) && !item.favorite) return false;
    if (needle && !String(item.prompt ?? "").toLowerCase().includes(needle)) return false;
    return true;
  });
}

/** Distinct models on the current page, in page order; blank models dropped. */
export function galleryModels(items = []) {
  const seen = new Set(), models = [];
  for (const item of items ?? []) {
    const model = String(item?.model ?? "").trim();
    if (model && !seen.has(model)) { seen.add(model); models.push(model); }
  }
  return models;
}

/** Names when the API supplies them, ids otherwise: exports and the viewer use
 *  the same words as the connection cards. */
const routeName = (item, prefix) => String(item[`${prefix}_name`] || item[prefix] || "").trim();

/** Details-panel pairs in reading order, blanks dropped; the caller localizes keys. */
export function galleryParams(item = {}) {
  const pairs = [];
  const add = (key, value) => {
    const text = value === null || value === undefined ? "" : String(value).trim();
    if (text) pairs.push([key, text]);
  };
  add("galleryModel", item.model);
  if (item.width && item.height) add("gallerySize", `${item.width}×${item.height}`);
  add("gallerySteps", item.steps);
  add("galleryScale", item.scale);
  add("gallerySampler", item.sampler);
  add("galleryNoise", item.noise_schedule);
  add("galleryUc", item.uc_preset);
  add("gallerySeed", item.seed);
  const fallback = routeName(item, "fallback_from");
  add("galleryFallback", fallback ? `${fallback} → ${routeName(item, "provider") || "?"}` : "");
  add("galleryProvider", routeName(item, "provider"));
  return pairs;
}

/**
 * Both prompts as one pasteable block: a labelled section per prompt,
 * separated by a blank line. When one of them is missing the block collapses
 * to just the surviving text, with no header and no empty section.
 * The labels default to the Chinese titles and include their trailing colon;
 * the page passes the active locale's wording.
 */
export function fullPromptText(prompt, negative) {
  const positive = String(prompt ?? "").trim();
  const negativeText = String(negative ?? "").trim();
  if (positive && negativeText) return `${positive}\n\nNegative:\n${negativeText}`;
  return positive || negativeText;
}

/** The parameter half of a request, as one pasteable line. */
export function galleryParamLine(item = {}) {
  const parts = [];
  const add = (key, value) => {
    const text = value === null || value === undefined ? "" : String(value).trim();
    if (text) parts.push(`${key}=${text}`);
  };
  add("model", item.model);
  if (item.width && item.height) add("size", `${item.width}x${item.height}`);
  add("steps", item.steps);
  add("cfg", item.scale);
  add("sampler", item.sampler);
  add("noise", item.noise_schedule);
  add("uc", item.uc_preset);
  add("seed", item.seed);
  const fallback = routeName(item, "fallback_from");
  if (fallback) add("fallback", `${fallback}->${routeName(item, "provider") || "?"}`);
  else add("source", routeName(item, "provider"));
  return parts.join(", ");
}

/* ---- Workbench tabs ------------------------------------------------------ */
/* The page is a single dialog-sized workbench, so the tab state lives in the
   page, not in the URL: the host iframe reloads the page for every open and the
   workbench must always start on the overview. These helpers are pure so the
   node tests can pin the transition rules without a DOM. */

/** The five workbench tabs, in bar order. The first one is the opening tab. */
export const TABS = ["overview", "presets", "assets", "tasks", "gallery", "settings"];
export const DEFAULT_TAB = TABS[0];

/** Resolve a requested tab, keeping the current one when the request is junk. */
export function nextTab(current, requested) {
  if (TABS.includes(requested)) return requested;
  return TABS.includes(current) ? current : DEFAULT_TAB;
}

/** The tab the page shows after a reload or a fresh open. */
export function openTab() {
  return DEFAULT_TAB;
}

const IMAGE_SETTINGS = new Set(["auto_fragments", "extra_image_tools", "enhance", "inpaint_padding", "mask_grow"]);

/** 仅投影展示分组，第三项始终是字段真实的保存分区。 */
export function settingGroups(schema) {
  return Object.entries(schema).flatMap(([section, group]) => {
    if (section === "ai_upscale") return [];
    if (section !== "access") return [[section, group, section]];
    const fields = Object.entries(group.fields);
    const image = fields.filter(([key]) => IMAGE_SETTINGS.has(key));
    if (!image.length) return [[section, group, section]];
    return [
      [section, { ...group, fields:Object.fromEntries(fields.filter(([key]) => !IMAGE_SETTINGS.has(key))) }, section],
      ["image", { type:"section", name:"图像设置", locales:{ en:{ name:"Image settings" } }, fields:Object.fromEntries(image) }, section],
    ];
  });
}

/* ---- Prompt tags --------------------------------------------------------- */
/* Prompts are comma separated, but two groups contain commas of their own:
   `1.2::artist:name, extra::` (a weighted block) and `||red, green||` (one random
   pick). The splitter walks the string and only breaks a comma that sits outside
   both groups, so `splitTags` -> `joinTags` is byte-for-byte the same string. */

const WEIGHT = /^(-?(?:\d+(?:\.\d+)?|\.\d+))::([\s\S]*)::$/;
const roundWeight = value => Math.round(value * 100) / 100;
const clampWeight = value => Math.min(2, Math.max(0.1, roundWeight(value)));

function splitTop(text) {
  const parts = [];
  let start = 0, random = false, block = false;
  for (let i = 0; i < text.length; i += 1) {
    const pair = text.slice(i, i + 2);
    if (pair === "||") { random = !random; i += 1; continue; }
    if (pair === "::") { block = !block; i += 1; continue; }
    if ((text[i] === "," || text[i] === "，") && !random && !block) {
      parts.push(text.slice(start, i));
      start = i + 1;
    }
  }
  parts.push(text.slice(start));
  return parts;
}

function parseTag(raw) {
  const lead = /^\s*/.exec(raw)[0];
  const tail = /\s*$/.exec(raw)[0];
  const end = raw.length - tail.length;
  const core = end > lead.length ? raw.slice(lead.length, end) : "";
  if (core.length >= 4 && core.startsWith("||") && core.endsWith("||")) {
    return { raw, lead, tail, body: core.slice(2, -2), weight: null, random: true };
  }
  const match = WEIGHT.exec(core);
  if (match) return { raw, lead, tail, body: match[2], weight: roundWeight(Number(match[1])), random: false };
  return { raw, lead, tail, body: core, weight: null, random: false };
}

/**
 * Split one prompt string into editable tags. Every tag keeps its original text
 * in `raw`, so serialising an untouched list returns the same string: leading
 * spaces, a `::weight::` block and a `||random||` block all survive verbatim.
 */
export function splitTags(text = "") {
  const source = String(text ?? "");
  if (!source.trim()) return [];
  return splitTop(source).map(parseTag);
}

/** Serialise tags back to the wire format; untouched tags are byte-identical. */
export function joinTags(tags = []) {
  return tags.map(tag => tag.raw).join(",");
}

/** The weight a tag is edited from: explicit `::n::`, or the implicit 1.0. */
export function tagWeight(tag) {
  return tag && typeof tag.weight === "number" ? tag.weight : 1;
}

/** Rebuild one tag at a clamped weight; 0.1..2.0, two decimals at most. */
export function setTagWeight(tag, weight) {
  if (!tag || tag.random) return tag;
  const next = clampWeight(Number(weight) || 0.1);
  return { ...tag, weight: next, raw: `${tag.lead}${next}::${tag.body}::${tag.tail}` };
}

/** Step a tag's weight by `delta` (0.05 for the bracket keys), clamped. */
export function bumpTagWeight(tag, delta = 0.05) {
  if (!tag || tag.random) return tag;
  return setTagWeight(tag, tagWeight(tag) + delta);
}

/** Remove one tag by index; unknown indexes are a no-op. */
export function dropTag(tags, index) {
  const next = tags.slice();
  if (index >= 0 && index < next.length) next.splice(index, 1);
  return next;
}

/* ---- Gallery reference --------------------------------------------------- */
/* There is no generation route in the plugin API, so "use as reference" only
   produces the sentence the chat user pastes next to the image. One click copies
   the default sentence; the dialog edits the same line. */

export const REFERENCE_MODES = ["style", "edit"];

/**
 * The pasteable instruction for a gallery image.
 * Contract: `引用这张图，<风格参考|改图>，强度 <0.1..1>，画<sentence>`.
 */
export function referenceLine({ mode = "style", strength = 0.6, sentence = "" } = {}) {
  const label = mode === "edit" ? "改图" : "风格参考";
  const asked = Number(strength);
  const value = Math.min(1, Math.max(0.1, roundWeight(Number.isFinite(asked) && strength !== "" ? asked : 0.6)));
  const text = String(sentence ?? "").replace(/\s+/g, " ").trim();
  return `引用这张图，${label}，强度 ${value}，画${text || "一张类似的图"}`;
}

/* ---- Gallery one-image actions ------------------------------------------ */
/* 图库单图的两个动作也只准备一句人能直接发给机器人的话：插件没有提交生成的路由，
   点了不会出图、不扣费。聊天里没有附图，机器人靠完整的图库编号（nai- 开头）找到
   这张图，所以句子里的编号必须原样来自 item.id。 */

/**
 * 句子里的图库编号；空值或不符合编号规则的输入一律返回空串。
 * 规则与 galleryPageReply 一致：1-80 个字母、数字、下划线或连字符。
 */
export function gallerySendRef(item) {
  const id = typeof item === "string" ? item : item?.id;
  const text = String(id ?? "").trim();
  return /^[A-Za-z0-9_-]{1,80}$/.test(text) ? text : "";
}

/**
 * 图库单图要发给机器人的一句话。
 * - reroll：`用图库 nai-x 这张图重画一张`（对应 nai_reroll 的 image）
 * - precise：`把图库 nai-x 当精准参考，画一张类似的新图`（对应 director 的 image）
 * 动作未知或没有可用编号时返回空串，按钮据此隐藏。
 */
export function gallerySendLine(action, item) {
  const ref = gallerySendRef(item);
  if (!ref) return "";
  if (action === "reroll") return `用图库 ${ref} 这张图重画一张`;
  if (action === "precise") return `把图库 ${ref} 当精准参考，画一张类似的新图`;
  return "";
}

/**
 * 一句话该交给谁：宿主页面有能写字的聊天输入框就填进去，否则交给剪贴板。
 * 只读节点自身的属性，不查 DOM，测试可以直接传普通对象。
 */
export function pickChatComposer(candidates = []) {
  for (const entry of candidates) {
    if (!entry || entry.disabled || entry.readOnly || entry.hidden) continue;
    const tag = String(entry.tagName ?? "").toLowerCase();
    if (tag === "textarea") return entry;
    if (tag === "input" && String(entry.type || "text").toLowerCase() === "text") return entry;
  }
  return null;
}
