import { assetDraft, assetUsageLine } from "./asset-model.mjs";

// 控制器只持有本页草稿和请求标识，网络与公共组件由入口注入。
export function createAssetController({ root, dialog, request, node, t, copy, confirm, setBusy, isBusy, api, language = () => "zh", prepareImage = null, transfer = null, onTransferStarted = () => {} }) {
  const get = id => root.querySelector(`#${id}`);
  const field = id => dialog.querySelector(`#${id}`);
  let items = [], offset = 0, query = "", total = 0, version = 0, pending = null, editing = null, saving = false;
  const limit = 24;
  const status = message => { get("asset-status").textContent = message; };

  function render() {
    const list = get("asset-list");
    list.replaceChildren(...items.map(item => node("article", { class:"gallery-card asset-card", data:{ id:item.id } }, [
      node("img", { class:"asset-image", src:`${api}/assets/${encodeURIComponent(item.id)}/thumbnail?revision=${item.revision}`, loading:"lazy", alt:item.name }),
      node("div", { class:"gallery-meta" }, [
        node("strong", { text:item.name }),
        node("small", { text:`${t("assetMode" + item.mode)} · ${item.width}×${item.height}` }),
        node("p", { class:"asset-description", text:item.description }),
        node("div", { class:"gallery-actions" }, [
          node("button", { type:"button", text:t("assetEdit"), onclick:() => open(item) }),
          node("button", { type:"button", text:t("assetUse"), onclick:() => copy(assetUsageLine(item, language())) }),
          prepareImage ? node("button", { type:"button", text:t("picturePrepare"), onclick:() => prepareImage(item) }) : "",
          node("button", { type:"button", class:"danger", text:t("assetDelete"), onclick:() => remove(item) }),
        ]),
      ]),
    ])));
    get("asset-empty").hidden = items.length > 0;
    get("asset-count").textContent = `${total} ${t("assetCount")}`;
    get("asset-prev").disabled = offset === 0 || Boolean(pending) || saving;
    get("asset-next").disabled = offset + items.length >= total || Boolean(pending) || saving;
    get("asset-page").textContent = `${Math.floor(offset / limit) + 1} / ${Math.max(1, Math.ceil(total / limit))}`;
  }

  async function load(targetOffset = offset, targetQuery = query) {
    pending?.abort();
    const controller = new AbortController(), token = ++version;
    pending = controller;
    get("asset-list").setAttribute("aria-busy", "true");
    status(t("assetLoading")); render();
    try {
      const page = await request(`/assets?${new URLSearchParams({ query:targetQuery, offset:targetOffset, limit })}`, { signal:controller.signal });
      if (token !== version) return;
      if (!page || !Array.isArray(page.items) || !Number.isSafeInteger(page.total) || page.total < 0 || (page.offset !== undefined && page.offset !== targetOffset) || page.items.some(item => !item || typeof item.id !== "string" || !Array.isArray(item.tags))) throw new Error(t("assetResponseError"));
      items = page.items; total = page.total; offset = targetOffset; query = targetQuery;
      status("");
    } catch (error) {
      if (token === version && error.name !== "AbortError") status(error.message);
    } finally {
      if (token === version) { pending = null; get("asset-list").setAttribute("aria-busy", "false"); render(); }
    }
  }

  function populate(item = {}) {
    field("asset-name").value = item.name || "";
    field("asset-description").value = item.description || "";
    field("asset-tags").value = (item.tags || []).join(", ");
    field("asset-mode").value = item.mode || "image";
    field("asset-favorite").checked = Boolean(item.favorite);
    field("asset-file").value = "";
    field("asset-file-wrap").hidden = Boolean(editing?.item || editing?.galleryId);
    field("asset-edit-status").textContent = "";
    field("asset-reload").hidden = !editing?.item;
  }

  function open(item = null, galleryId = "") {
    if (saving || isBusy()) return;
    editing = { item:item ? { ...item, tags:[...item.tags] } : null, galleryId };
    populate(item || {});
    dialog.showModal();
    field("asset-name").focus();
  }

  async function save(event) {
    event.preventDefault();
    if (!editing || saving || isBusy()) return;
    let draft;
    try {
      draft = assetDraft({ name:field("asset-name").value, description:field("asset-description").value,
        tags:field("asset-tags").value, mode:field("asset-mode").value, favorite:field("asset-favorite").checked });
      if (!editing.item && !editing.galleryId) {
        const file = field("asset-file").files[0];
        if (!file || !file.size || file.size > 24 * 1024 * 1024) throw new Error("assetFileError");
      }
    } catch (error) { field("asset-edit-status").textContent = t(error.message); return; }
    if (transfer && !editing.item && !editing.galleryId) {
      const file = field("asset-file").files[0];
      saving = true; setBusy(true); field("asset-save").disabled = true;
      try {
        await transfer.startUpload({ kind:"asset", file, filename:file.name, options:draft });
        dialog.close(); editing = null;
        onTransferStarted();
      } catch (error) { field("asset-edit-status").textContent = error.message; }
      finally { saving = false; setBusy(false); field("asset-save").disabled = false; render(); }
      return;
    }
    saving = true; setBusy(true);
    field("asset-save").disabled = true;
    try {
      if (!editing.item) {
        const created = editing.galleryId
          ? await request("/assets/from-gallery", { method:"POST", headers:{ "Content-Type":"application/json" },
            body:JSON.stringify({ task_id:editing.galleryId, name:draft.name, mode:draft.mode }) })
          : await request(`/assets/upload?${new URLSearchParams({ name:draft.name, mode:draft.mode })}`, {
            method:"POST", body:field("asset-file").files[0],
          });
        // 新建已成功后固定编号，元数据保存失败时不重新上传另一份素材。
        editing.item = created;
        field("asset-file-wrap").hidden = true;
        field("asset-reload").hidden = false;
      }
      const updated = await request(`/assets/${encodeURIComponent(editing.item.id)}`, {
        method:"PUT", headers:{ "Content-Type":"application/json" },
        body:JSON.stringify({ revision:editing.item.revision, ...draft }),
      });
      editing.item = updated;
      dialog.close(); editing = null;
      await load(0);
    } catch (error) { field("asset-edit-status").textContent = error.message; }
    finally { saving = false; setBusy(false); field("asset-save").disabled = false; render(); }
  }

  async function remove(item) {
    if (saving || isBusy() || !await confirm(t("assetDelete"), t("assetDeleteHint"))) return;
    saving = true; setBusy(true);
    try {
      await request(`/assets/${encodeURIComponent(item.id)}?revision=${item.revision}`, { method:"DELETE" });
      await load(items.length === 1 && offset > 0 ? offset - limit : offset);
    } catch (error) { status(error.message); }
    finally { saving = false; setBusy(false); render(); }
  }

  get("asset-new").onclick = () => open();
  get("asset-refresh").onclick = () => load();
  get("asset-search-form").onsubmit = event => { event.preventDefault(); void load(0, get("asset-search").value); };
  get("asset-prev").onclick = () => { void load(Math.max(0, offset - limit)); };
  get("asset-next").onclick = () => { void load(offset + limit); };
  field("asset-form").onsubmit = save;
  field("asset-cancel").onclick = () => { if (!saving) { dialog.close(); editing = null; } };
  dialog.addEventListener("cancel", event => { if (saving) event.preventDefault(); else editing = null; });
  field("asset-reload").onclick = async () => {
    if (saving || isBusy() || !editing?.item) return;
    const current = editing;
    if (!await confirm(t("discard"), t("editorDiscard")) || current !== editing || saving || isBusy()) return;
    saving = true; setBusy(true);
    try {
      const item = await request(`/assets/${encodeURIComponent(current.item.id)}`);
      if (editing !== current) return;
      current.item = item; populate(item);
    } catch (error) { field("asset-edit-status").textContent = error.message; }
    finally { saving = false; setBusy(false); render(); }
  };
  return { load, render, fromGallery:item => open(null, item.id) };
}
