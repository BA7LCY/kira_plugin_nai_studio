import { boundedText } from "./text-model.mjs";

// 素材表单和聊天用语只处理数据，不读取网页或调用接口。
export const ASSET_MODES = ["image", "vibe", "director"];

export function assetDraft({ name = "", description = "", tags = "", favorite = false, mode = "image" } = {}) {
  if (typeof name !== "string" || !name.trim() || !boundedText(name.trim(), 120)) throw new Error("assetNameError");
  if (!boundedText(description, 4000)) throw new Error("assetDescriptionError");
  if (!ASSET_MODES.includes(mode) || typeof favorite !== "boolean") throw new Error("assetModeError");
  const values = typeof tags === "string" ? tags.split(/[,，\n]/).map(value => value.trim()).filter(Boolean) : tags;
  if (!Array.isArray(values) || values.length > 32 || values.some(tag => typeof tag !== "string" || !tag.trim() || !boundedText(tag.trim(), 40))) throw new Error("assetTagsError");
  return { name:name.trim(), description, favorite, mode, tags:[...new Set(values.map(tag => tag.trim()))] };
}

export function assetUsageLine(item, language = "zh") {
  if (!item || typeof item.id !== "string" || !/^[A-Za-z0-9_-]{1,80}$/.test(item.id) || !ASSET_MODES.includes(item.mode)) throw new Error("assetModeError");
  if (language === "en") return `Draw with NAI using my asset ${item.id} (asset_mode=${item.mode}).`;
  const role = { image:"图生图底图", vibe:"风格素材", director:"人物素材" }[item.mode];
  return `用 NAI 画图，使用我的素材 ${item.id}，用法是${role}（asset_mode=${item.mode}）。`;
}
