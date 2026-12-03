import { boundedText } from "./text-model.mjs";

export const COMPARISON_FIELDS = ["prompt", "negative_prompt", "model", "width", "height", "seed", "sampler", "steps", "scale"];
const validID = value => typeof value === "string" && /^[A-Za-z0-9_-]{1,80}$/.test(value);
export function comparisonIds(values) {
  if (!Array.isArray(values) || values.length < 2 || values.length > 4 || values.some(value => !validID(value)) || new Set(values).size !== values.length) throw new Error("compareSelectionError");
  return [...values];
}
function fieldOK(key, value) {
  if (["prompt", "negative_prompt", "model", "sampler"].includes(key)) return boundedText(value, ["prompt", "negative_prompt"].includes(key) ? 16000 : 256);
  if (key === "scale") return typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 100;
  const maximum = key === "seed" ? 4294967295 : ["width", "height"].includes(key) ? 16384 : 1000;
  return Number.isSafeInteger(value) && value >= (key === "seed" ? 0 : 1) && value <= maximum;
}
export function comparisonReply(value, selected) {
  const ids = comparisonIds(selected);
  if (!value || !Array.isArray(value.items) || value.items.length !== ids.length || !Array.isArray(value.rows) || value.rows.length !== COMPARISON_FIELDS.length) throw new Error("compareResponseError");
  const items = value.items.map((item, index) => {
    if (!item || item.id !== ids[index] || !item.fields || typeof item.fields !== "object" || Array.isArray(item.fields)) throw new Error("compareResponseError");
    const fields = {};
    for (const [key, field] of Object.entries(item.fields)) {
      if (!COMPARISON_FIELDS.includes(key) || !fieldOK(key, field)) throw new Error("compareResponseError");
      fields[key] = field;
    }
    return { id:item.id, fields };
  });
  const rows = value.rows.map((row, index) => {
    const field = COMPARISON_FIELDS[index], values = items.map(item => item.fields[field] ?? null);
    const different = values.some(item => item !== values[0]);
    if (!row || row.field !== field || row.different !== different || !Array.isArray(row.values) || row.values.length !== ids.length || row.values.some((item, number) => item !== values[number])) throw new Error("compareResponseError");
    return { field, values, different };
  });
  return { items, rows };
}
export function comparisonRollReply(value, id) {
  if (!validID(id) || !value || value.count !== 1 || value.request?.seed !== 0 || value.source_roll?.kind !== "gallery" || value.source_roll.id !== id) throw new Error("compareResponseError");
  return id;
}
export function comparisonRollLine(id, language = "zh") {
  if (!validID(id)) throw new Error("compareSelectionError");
  return language === "en" ? `Reroll one image from nai-${id}, retaining its parameters and changing only the seed.` : `按图片 nai-${id} 的原参数重画1张，只更换种子。`;
}
