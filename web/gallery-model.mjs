const fields = ["query", "date_from", "date_to", "batch"];

export function galleryFilterDraft(value = {}) {
  if (!value || typeof value !== "object" || Array.isArray(value) || Object.keys(value).some(key => !fields.includes(key))) throw new Error("galleryQueryError");
  const result = {};
  for (const key of fields) {
    const text = key in value ? value[key] : "";
    if (typeof text !== "string" || [...text.trim()].length > (key === "query" ? 512 : key === "batch" ? 80 : 10)) throw new Error("galleryQueryError");
    result[key] = text.trim();
  }
  const terms = new Set(result.query.replaceAll("，", ",").split(",").map(text => text.trim().replace(/\s+/g, " ").toLowerCase()).filter(Boolean));
  if (terms.size > 16) throw new Error("galleryQueryError");
  for (const key of ["date_from", "date_to"]) {
    const text = result[key];
    if (!text) continue;
    if (!/^[0-9]{4}-[0-9]{2}-[0-9]{2}$/.test(text)) throw new Error("galleryQueryError");
    const [year, month, day] = text.split("-").map(Number), date = new Date(0);
    date.setUTCFullYear(year, month - 1, day);
    if (year < 1 || date.getUTCFullYear() !== year || date.getUTCMonth() !== month - 1 || date.getUTCDate() !== day) throw new Error("galleryQueryError");
  }
  if (result.date_from && result.date_to && result.date_from > result.date_to) throw new Error("galleryQueryError");
  return result;
}

export const galleryFiltersActive = filters => fields.some(key => Boolean(filters[key]));

export function galleryPageReply(value, offset, limit) {
  if (!value || !Array.isArray(value.items) || value.items.length > limit || !Number.isSafeInteger(value.total) || value.total < 0 || value.total < offset + value.items.length && value.items.length > 0 || value.offset !== offset || typeof value.more !== "boolean") throw new Error("galleryResponseError");
  const ids = new Set();
  for (const item of value.items) {
    if (!item || typeof item.id !== "string" || !/^[A-Za-z0-9_-]{1,80}$/.test(item.id) || ids.has(item.id) || typeof item.prompt !== "string") throw new Error("galleryResponseError");
    ids.add(item.id);
  }
  return value;
}
