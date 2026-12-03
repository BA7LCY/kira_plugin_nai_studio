import { recipeApplyPayload, recipeDraft, recipeInputs, recipeParameters, recipeUsageLine, validRecipeRecord } from "./recipe-model.mjs";
import { boundedText } from "./text-model.mjs";

// 网络和公共交互由入口注入，列表请求与当前编辑草稿各自持有状态。
export function createRecipeController({ root, dialog, request, node, t, copy, confirm, setBusy, isBusy, language = () => "zh" }) {
  const get = id => root.querySelector(`#${id}`), field = id => dialog.querySelector(`#${id}`);
  let items = [], offset = 0, total = 0, query = "", version = 0, pending = null, editing = null, saving = false, dirty = false;
  const limit = 24, format = value => JSON.stringify(value, null, 2);
  const status = text => { get("recipe-status").textContent = text; };
  const editorStatus = text => { field("recipe-edit-status").textContent = text; };
  const pageOK = page => page && Array.isArray(page.items) && Number.isSafeInteger(page.total) && page.total >= 0 && page.items.every(validRecipeRecord);

  function render() {
    get("recipe-list").replaceChildren(...items.map(item => node("article", { class:"recipe-card", data:{ id:item.id } }, [
      node("h3", { text:item.name }),
      node("small", { text:`${item.request.model} · ${item.request.width}×${item.request.height} · ${t("recipeSeed" + item.seed_policy)}` }),
      node("p", { class:"recipe-description", text:item.description }),
      node("p", { class:"recipe-prompt", text:item.request.prompt }),
      node("div", { class:"gallery-actions" }, [
        node("button", { type:"button", text:t("recipeEdit"), onclick:() => open(item) }),
        node("button", { type:"button", text:t("recipeDraftApply"), onclick:() => fromRecipe(item) }),
        node("button", { type:"button", text:t("assetUse"), onclick:() => copy(recipeUsageLine(item, language())) }),
        node("button", { type:"button", class:"danger", text:t("recipeDelete"), onclick:() => remove(item) }),
      ]),
    ])));
    get("recipe-count").textContent = `${total} ${t("recipeCount")}`;
    get("recipe-empty").hidden = items.length > 0;
    get("recipe-page").textContent = `${Math.floor(offset / limit) + 1} / ${Math.max(1, Math.ceil(total / limit))}`;
    get("recipe-prev").disabled = offset === 0 || Boolean(pending) || saving;
    get("recipe-next").disabled = offset + items.length >= total || Boolean(pending) || saving;
    for (const button of get("recipe-list").querySelectorAll?.("button") || []) button.disabled = saving || isBusy();
  }

  async function load(targetOffset = offset, targetQuery = query) {
    pending?.abort();
    const controller = new AbortController(), token = ++version;
    pending = controller; status(t("recipeLoading")); get("recipe-list").setAttribute("aria-busy", "true"); render();
    try {
      const page = await request(`/recipes?${new URLSearchParams({ query:targetQuery, offset:targetOffset, limit })}`, { signal:controller.signal });
      if (token !== version) return;
      if (!pageOK(page) || (page.offset !== undefined && page.offset !== targetOffset)) throw new Error(t("recipeResponseError"));
      items = page.items; total = page.total; offset = targetOffset; query = targetQuery; status("");
    } catch (error) { if (token === version && error.name !== "AbortError") status(error.message); }
    finally {
      if (token === version) { pending = null; get("recipe-list").setAttribute("aria-busy", "false"); render(); }
    }
  }

  function sourceInputs() {
    const picture = field("recipe-source-kind").value !== "recipe";
    field("recipe-apply-inputs-wrap").hidden = picture;
    field("picture-inputs-hint").hidden = !picture;
  }

  function populate(value) {
    field("recipe-name").value = value.name || "";
    field("recipe-description").value = value.description || "";
    field("recipe-tags").value = (value.tags || []).join(", ");
    field("recipe-favorite").checked = Boolean(value.favorite);
    field("recipe-seed-policy").value = value.seed_policy || "random";
    field("recipe-parameters").value = format(value.request);
    field("recipe-inputs").value = format(value.inputs || {});
    field("recipe-explicit").value = "{}";
    field("recipe-source").value = "";
    field("recipe-source-kind").value = "recipe"; sourceInputs();
    field("recipe-mode").value = "all";
    field("recipe-selected-fields").value = "";
    field("recipe-apply-inputs").value = "automatic";
    field("recipe-reload").hidden = !editing?.item;
    editorStatus(""); dirty = false;
  }

  async function open(item = null) {
    if (saving || isBusy()) return false;
    if (item) {
      if (!validRecipeRecord(item)) { status(t("recipeResponseError")); return false; }
      editing = { item:JSON.parse(JSON.stringify(item)) }; populate(item); dialog.showModal(); field("recipe-name").focus(); return true;
    }
    saving = true; setBusy(true);
    try {
      const template = await request("/recipes/template");
      if (!template || !template.request || !template.inputs || template.seed_policy !== "random") throw new Error(t("recipeResponseError"));
      let normalized;
      try { normalized = { ...template, request:recipeParameters(template.request), inputs:recipeInputs(template.inputs) }; }
      catch { throw new Error(t("recipeResponseError")); }
      editing = { item:null }; populate(normalized); dialog.showModal(); field("recipe-name").focus(); return true;
    } catch (error) { status(error.message); return false; }
    finally { saving = false; setBusy(false); render(); }
  }

  function read() {
    return recipeDraft({ name:field("recipe-name").value, description:field("recipe-description").value,
      favorite:field("recipe-favorite").checked, tags:field("recipe-tags").value, seed_policy:field("recipe-seed-policy").value,
      parameters:field("recipe-parameters").value, inputs:field("recipe-inputs").value });
  }

  async function save(event) {
    event.preventDefault(); if (!editing || saving || isBusy()) return;
    let draft;
    try { draft = read(); } catch (error) { editorStatus(t(error.message)); return; }
    const current = editing;
    saving = true; setBusy(true);
    try {
      const identity = current.item?.id;
      const value = await request(identity ? `/recipes/${encodeURIComponent(identity)}` : "/recipes", {
        method:identity ? "PUT" : "POST", headers:{ "Content-Type":"application/json" },
        body:JSON.stringify({ ...draft, revision:current.item?.revision || 0 }),
      });
      if (!validRecipeRecord(value) || (identity && value.id !== identity)) throw new Error(t("recipeResponseError"));
      current.item = value; dirty = false; dialog.close(); editing = null; await load(0);
    } catch (error) { editorStatus(error.message); }
    finally { saving = false; setBusy(false); render(); }
  }

  async function apply(event) {
    event?.preventDefault(); if (!editing || saving || isBusy()) return;
    const source = field("recipe-source").value.trim();
    if (!source || !boundedText(source, 120)) { editorStatus(t("recipeSourceError")); return; }
    let payload;
    try {
      const use = field("recipe-apply-inputs").value;
      payload = recipeApplyPayload({ parameters:field("recipe-parameters").value, inputs:field("recipe-inputs").value,
        explicit:field("recipe-explicit").value, mode:field("recipe-mode").value, fields:field("recipe-selected-fields").value,
        apply_inputs:use === "automatic" ? null : use === "yes" });
    } catch (error) { editorStatus(t(error.message)); return; }
    const current = editing;
    saving = true; setBusy(true);
    try {
      const kind = field("recipe-source-kind").value;
      if (!["recipe", "gallery", "asset"].includes(kind)) throw new Error(t("recipeSourceError"));
      const path = kind === "recipe" ? `/recipes/${encodeURIComponent(source)}/apply` : "/picture-source/apply";
      if (kind !== "recipe") {
        const { apply_inputs:unused, ...currentPayload } = payload;
        void unused;
        payload = { ...currentPayload, source_kind:kind, source };
      }
      const value = await request(path, {
        method:"POST", headers:{ "Content-Type":"application/json" }, body:JSON.stringify(payload),
      });
      const identity = kind === "recipe" ? value?.recipe_id : value?.source_id;
      if (!value || typeof identity !== "string" || !/^[A-Za-z0-9_-]{1,80}$/.test(identity)
        || (kind === "recipe" && (!Number.isSafeInteger(value.recipe_revision) || value.recipe_revision < 1))
        || (kind !== "recipe" && (value.source_kind !== kind || !Array.isArray(value.missing_fields)))
        || !Array.isArray(value.applied_fields) || value.applied_fields.some(key => typeof key !== "string")
        || (value.missing_fields !== undefined && (!Array.isArray(value.missing_fields) || value.missing_fields.some(key => typeof key !== "string")))) throw new Error(t("recipeResponseError"));
      let parameters, inputs;
      try { parameters = recipeParameters(value.request); inputs = recipeInputs(value.inputs); }
      catch { throw new Error(t("recipeResponseError")); }
      if (editing !== current) return;
      field("recipe-parameters").value = format(parameters); field("recipe-inputs").value = format(inputs);
      const sourceLabel = kind === "recipe" ? `${identity}@${value.recipe_revision}` : `${kind}:${identity}`;
      const missing = value.missing_fields?.length ? ` · ${t("pictureMissing")}: ${value.missing_fields.join(", ")}` : "";
      dirty = true; editorStatus(`${t("recipePrepared")}: ${sourceLabel} · ${value.applied_fields.join(", ")}${missing}`);
    } catch (error) { editorStatus(error.message); }
    finally { saving = false; setBusy(false); render(); }
  }

  async function fromRecipe(item) {
    if (!await open()) return;
    field("recipe-source").value = item.id; await apply();
  }

  async function fromImage(kind, source) {
    if (!["gallery", "asset"].includes(kind) || typeof source !== "string" || !/^[A-Za-z0-9_-]{1,80}$/.test(source)) return false;
    if (!await open()) return false;
    field("recipe-source-kind").value = kind; field("recipe-source").value = source; sourceInputs();
    await apply(); return true;
  }

  async function remove(item) {
    if (saving || isBusy() || !await confirm(t("recipeDelete"), t("recipeDeleteHint")) || saving || isBusy()) return;
    saving = true; setBusy(true);
    try {
      await request(`/recipes/${encodeURIComponent(item.id)}?revision=${item.revision}`, { method:"DELETE" });
      await load(items.length === 1 && offset > 0 ? offset - limit : offset);
    } catch (error) { status(error.message); }
    finally { saving = false; setBusy(false); render(); }
  }

  async function close() {
    if (!editing || saving || isBusy()) return;
    const current = editing;
    if (dirty && !await confirm(t("discard"), t("editorDiscard"))) return;
    if (current !== editing || saving || isBusy()) return;
    dialog.close(); editing = null; dirty = false;
  }

  get("recipe-new").onclick = () => open(); get("recipe-refresh").onclick = () => load();
  get("recipe-search-form").onsubmit = event => { event.preventDefault(); void load(0, get("recipe-search").value); };
  get("recipe-prev").onclick = () => { void load(Math.max(0, offset - limit)); };
  get("recipe-next").onclick = () => { void load(offset + limit); };
  field("recipe-source-kind").onchange = sourceInputs;
  field("recipe-form").onsubmit = save; field("recipe-apply").onclick = apply; field("recipe-cancel").onclick = close;
  dialog.addEventListener("input", () => { dirty = true; });
  dialog.addEventListener("cancel", event => { event.preventDefault(); void close(); });
  field("recipe-reload").onclick = async () => {
    if (!editing?.item || saving || isBusy()) return;
    const current = editing;
    if (!await confirm(t("discard"), t("discardMessage")) || editing !== current || saving || isBusy()) return;
    saving = true; setBusy(true);
    try {
      const value = await request(`/recipes/${encodeURIComponent(current.item.id)}`);
      if (!validRecipeRecord(value) || value.id !== current.item.id) throw new Error(t("recipeResponseError"));
      if (editing === current) { current.item = value; populate(value); }
    } catch (error) { editorStatus(error.message); }
    finally { saving = false; setBusy(false); render(); }
  };
  return { load, render, open, fromRecipe, fromImage };
}
