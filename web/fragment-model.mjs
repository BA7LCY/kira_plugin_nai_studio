const MODES = new Set(["fixed", "sequence", "random", "locked"]);
const encoder = new TextEncoder();

function choiceText(text) {
  if (typeof text !== "string" || !text.trim() || [...text].length > 16000 || /[\uD800-\uDFFF]/u.test(text)) throw new Error("fragment_choices");
  return encoder.encode(text).length;
}

export function fragmentSelection(value = {}) {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("fragment_mode");
  const mode = value.selection_mode === undefined ? "fixed" : value.selection_mode;
  const choices = value.choices === undefined ? [] : value.choices;
  const locked = value.locked_index === undefined ? null : value.locked_index;
  if (!MODES.has(mode)) throw new Error("fragment_mode");
  if (!Array.isArray(choices) || choices.length > 64) throw new Error("fragment_choices");
  if (choices.reduce((size, text) => size + choiceText(text), 0) > 65536 || (mode !== "fixed" && !choices.length)) throw new Error("fragment_choices");
  if (locked !== null && (!Number.isSafeInteger(locked) || locked < 0 || locked >= choices.length)) throw new Error("fragment_lock");
  if (mode === "locked" && locked === null) throw new Error("fragment_lock");
  return { selection_mode:mode, choices:[...choices], locked_index:locked };
}

export function fragmentChoicesJson(text) {
  if (typeof text !== "string" || encoder.encode(text).length > 1024 * 1024) throw new Error("fragment_choices");
  let choices;
  try { choices = JSON.parse(text); } catch { throw new Error("fragment_choices"); }
  return fragmentSelection({ choices }).choices;
}

export function fragmentSelectionRecord(value) {
  const result = fragmentSelection(value);
  return result.selection_mode === "fixed" && !result.choices.length && result.locked_index === null ? {} : result;
}
