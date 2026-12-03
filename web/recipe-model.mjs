// 草稿校验不依赖页面状态，服务器仍负责完整参数和图片归属校验。
import { boundedText } from "./text-model.mjs";

const ID = /^[A-Za-z0-9_-]{1,80}$/;
// 与服务器 domain.MAX_DIRECTOR_REFERENCES 一致：一次最多 16 张参考图。
const MAX_DIRECTOR = 16;
const PARAMETERS = new Set("model prompt negative_prompt uc_preset width height steps scale sampler noise_schedule cfg_rescale seed strength noise smea smea_dyn variety_plus quality negative_from_preset vibe vibe_strength vibe_info director character_centers".split(" "));
const object = value => value !== null && typeof value === "object" && !Array.isArray(value);

export function jsonObject(text) {
  if (typeof text !== "string" || new TextEncoder().encode(text).length > 1024 * 1024) throw new Error("recipeJsonError");
  let result;
  try { result = JSON.parse(text); } catch { throw new Error("recipeJsonError"); }
  if (!object(result)) throw new Error("recipeJsonError");
  return result;
}

export function recipeInputs(value) {
  if (!object(value) || Object.keys(value).some(key => !["image", "vibe", "director"].includes(key))) throw new Error("recipeInputsError");
  const image = value.image === undefined ? "" : value.image, vibe = value.vibe === undefined ? "" : value.vibe, director = value.director === undefined ? [] : value.director;
  if (typeof image !== "string" || typeof vibe !== "string" || (image && !ID.test(image)) || (vibe && !ID.test(vibe))
    || !Array.isArray(director) || director.length > MAX_DIRECTOR || director.some(id => typeof id !== "string" || !ID.test(id))
    || new Set(director).size !== director.length || [image, vibe, director.length].filter(Boolean).length > 1) throw new Error("recipeInputsError");
  return { image, vibe, director:[...director] };
}

export function recipeParameters(value) {
  if (!object(value) || Object.keys(value).some(key => !PARAMETERS.has(key))) throw new Error("recipeParameterError");
  if (Object.values(value).some(item => typeof item === "number" && !Number.isFinite(item))) throw new Error("recipeParameterError");
  for (const field of ["prompt", "negative_prompt"]) {
    if (field in value && !boundedText(value[field], 16000)) throw new Error("recipeParameterError");
  }
  return JSON.parse(JSON.stringify(value));
}

export function recipeDraft(value) {
  if (!object(value)) throw new Error("recipeMetadataError");
  const name = typeof value.name === "string" ? value.name.trim() : "";
  if (!name || !boundedText(name, 120)) throw new Error("recipeNameError");
  if (!boundedText(value.description, 4000) || typeof value.favorite !== "boolean" || typeof value.tags !== "string") throw new Error("recipeMetadataError");
  const tags = [...new Set(value.tags.split(/[,，]/).map(tag => tag.trim()).filter(Boolean))];
  if (tags.length > 32 || tags.some(tag => !boundedText(tag, 40))) throw new Error("recipeMetadataError");
  const request = recipeParameters(jsonObject(value.parameters));
  if (typeof request.prompt !== "string" || !request.prompt.trim()) throw new Error("recipePromptError");
  if (!["random", "fixed"].includes(value.seed_policy) || (value.seed_policy === "fixed" && (!Number.isInteger(request.seed) || request.seed < 1 || request.seed > 4294967295))) throw new Error("recipeSeedError");
  return { name, description:value.description, favorite:value.favorite, tags, seed_policy:value.seed_policy,
    request, inputs:recipeInputs(jsonObject(value.inputs)) };
}

export function recipeApplyPayload(value) {
  if (!object(value) || !["all", "prompts", "parameters", "custom"].includes(value.mode)) throw new Error("recipeParameterError");
  if (value.mode === "custom" && typeof value.fields !== "string") throw new Error("recipeParameterError");
  const selected_fields = value.mode === "custom" ? [...new Set(value.fields.split(/[,，]/).map(field => field.trim()).filter(Boolean))] : [];
  if ((value.mode === "custom" && !selected_fields.length) || selected_fields.some(field => !PARAMETERS.has(field) || ["vibe", "director"].includes(field))) throw new Error("recipeParameterError");
  if (value.apply_inputs !== undefined && value.apply_inputs !== null && typeof value.apply_inputs !== "boolean") throw new Error("recipeInputsError");
  return { base:recipeParameters(jsonObject(value.parameters)), current_inputs:recipeInputs(jsonObject(value.inputs)),
    explicit:recipeParameters(jsonObject(value.explicit)), mode:value.mode, selected_fields,
    apply_inputs:value.apply_inputs };
}

export function recipeUsageLine(item, language = "zh") {
  if (!item || typeof item.id !== "string" || !ID.test(item.id)) throw new Error("recipeResponseError");
  return language === "en" ? `Draw with NAI using recipe=${item.id}.` : `用 NAI 按完整方案出图，recipe=${item.id}。`;
}

export function validRecipeRecord(item) {
  if (!object(item) || typeof item.id !== "string" || !ID.test(item.id) || !boundedText(item.name, 120) || !item.name.trim()
    || !Number.isSafeInteger(item.revision) || item.revision < 1 || !Array.isArray(item.tags) || item.tags.length > 32
    || item.tags.some(tag => !boundedText(tag, 40)) || !boundedText(item.description, 4000)
    || typeof item.favorite !== "boolean" || !["random", "fixed"].includes(item.seed_policy)) return false;
  try {
    const request = recipeParameters(item.request);
    recipeInputs(item.inputs);
    return typeof request.model === "string" && typeof request.prompt === "string" && Boolean(request.prompt.trim())
      && Number.isInteger(request.width) && request.width > 0 && Number.isInteger(request.height) && request.height > 0
      && Number.isInteger(request.seed) && request.seed >= 0 && request.seed <= 4294967295
      && (item.seed_policy !== "fixed" || request.seed > 0);
  } catch { return false; }
}
