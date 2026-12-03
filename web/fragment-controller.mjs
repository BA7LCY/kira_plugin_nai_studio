import { fragmentChoicesJson, fragmentSelection } from "./fragment-model.mjs";

// 只编辑当前表单草稿；保存和网络操作由原编辑器负责。
export function createFragmentEditor({ container, item, node, t, isBusy }) {
  const value = fragmentSelection(item);
  const mode = node("select", { id:"edit-selection_mode", value:value.selection_mode },
    ["fixed", "sequence", "random", "locked"].map(value => node("option", { value, text:t("fragmentMode_" + value) })));
  mode.value = value.selection_mode;
  const choices = node("textarea", { id:"edit-choices", value:JSON.stringify(value.choices, null, 2), spellcheck:false, rows:6 });
  const locked = node("select", { id:"edit-locked_index" });
  const message = node("p", { class:"field-hint", id:"fragment-selection-status", role:"status" });
  const field = (control, label, hint) => node("div", { class:"field-row field-wide" }, [
    node("label", { class:"field-name", htmlFor:control.id, text:t(label) }),
    node("div", { class:"field-control" }, [control]), node("p", { class:"field-hint", text:t(hint) }),
  ]);
  const lockField = field(locked, "fragmentLock", "fragmentLockHint");
  const host = node("section", { class:"fragment-selection-editor", "aria-label":t("fragmentMode") }, [
    field(mode, "fragmentMode", "fragmentModeHint"), field(choices, "fragmentChoices", "fragmentChoicesHint"), lockField, message,
  ]);
  container.append(host);
  let lockValue = value.locked_index === null ? "" : String(value.locked_index);

  function refresh() {
    lockField.hidden = mode.value !== "locked";
    try {
      const entries = fragmentChoicesJson(choices.value);
      locked.replaceChildren(node("option", { value:"", text:t("fragmentLockChoose") }), ...entries.map((text, index) =>
        node("option", { value:String(index), text:`${index + 1} (${index}): ${[...text].slice(0, 60).join("")}` })));
      locked.value = /^(0|[1-9]\d*)$/.test(lockValue) && Number(lockValue) < entries.length ? lockValue : "";
      lockValue = locked.value;
      message.textContent = `${entries.length} / 64 · ${t("fragmentNoGeneration")}`;
    } catch (error) { message.textContent = t("invalid_" + error.message); }
    sync();
  }
  function sync() {
    mode.disabled = choices.disabled = Boolean(isBusy());
    locked.disabled = Boolean(isBusy()) || mode.value !== "locked";
  }
  mode.onchange = () => { if (!isBusy()) refresh(); };
  choices.oninput = () => { if (!isBusy()) refresh(); };
  locked.onchange = () => { if (!isBusy()) lockValue = locked.value; };
  refresh();

  return {
    sync,
    snapshot:() => [mode.value, choices.value, locked.value],
    read:() => {
      const selected = mode.value === "locked" ? locked.value : "";
      if (selected && !/^(0|[1-9]\d*)$/.test(selected)) throw new Error("fragment_lock");
      return fragmentSelection({ selection_mode:mode.value, choices:fragmentChoicesJson(choices.value),
        locked_index:selected === "" ? null : Number(selected) });
    },
  };
}
