import { comparisonIds, comparisonReply, comparisonRollLine, comparisonRollReply } from "./comparison-model.mjs";

// 比较和重画准备均不修改图库；关闭或换选择后迟到响应不能改当前弹窗。
export function createComparisonController({ dialog, request, node, t, copy, api, isBusy, language = () => "zh" }) {
  const get = id => dialog.querySelector(`#${id}`);
  let items = [], version = 0, pending = null;
  const status = value => { get("comparison-status").textContent = value; };
  const sync = () => { for (const button of get("comparison-images").querySelectorAll("button")) button.disabled = Boolean(pending) || isBusy(); };
  function cancel() { pending?.controller.abort(); pending = null; ++version; sync(); }
  function close() { cancel(); dialog.close(); }
  function render(value) {
    items = value.items;
    get("comparison-images").style.setProperty("--compare-count", items.length);
    get("comparison-images").replaceChildren(...items.map((item, index) => node("article", { class:"comparison-card" }, [
      node("h3", { text:`${t("compareImage")} ${index + 1}` }),
      node("img", { src:`${api}/gallery/${encodeURIComponent(item.id)}/preview`, alt:`${t("compareImage")} ${index + 1}` }),
      node("button", { type:"button", text:t("compareContinue"), data:{ roll:item.id }, onclick:() => prepare(item.id) }),
    ])));
    get("comparison-rows").replaceChildren(...value.rows.map(row => node("tr", { class:row.different ? "comparison-different" : "" }, [
      node("th", { scope:"row", text:t("compareField_" + row.field) }),
      ...row.values.map((value, index) => node("td", { data:{ label:`${t("compareImage")} ${index + 1}` }, text:value === null ? t("compareUnknown") : value === "" ? t("compareEmpty") : String(value) })),
    ])));
    sync();
  }
  async function open(selected) {
    if (isBusy()) return false;
    let ids;
    try { ids = comparisonIds(selected); }
    catch (error) { status(t(error.message)); return false; }
    cancel(); const controller = new AbortController(), token = ++version;
    items = []; get("comparison-images").replaceChildren(); get("comparison-rows").replaceChildren();
    pending = { controller }; status(t("compareLoading"));
    if (!dialog.open) dialog.showModal();
    try {
      const value = await request("/gallery/compare", { method:"POST", headers:{ "Content-Type":"application/json" }, body:JSON.stringify({ ids }), signal:controller.signal });
      if (token !== version) return false;
      render(comparisonReply(value, ids)); status(""); return true;
    } catch (error) {
      if (token === version && error.name !== "AbortError") status(t(error.message));
      return false;
    } finally { if (token === version) { pending = null; sync(); } }
  }
  async function prepare(id) {
    if (pending || isBusy() || !items.some(item => item.id === id)) return false;
    const controller = new AbortController(), token = ++version;
    pending = { controller }; status(t("comparePreparing")); sync();
    try {
      const value = await request("/roll/prepare", { method:"POST", headers:{ "Content-Type":"application/json" }, body:JSON.stringify({ source_kind:"gallery", source:id, count:1, seed:0 }), signal:controller.signal });
      if (token !== version) return false;
      comparisonRollReply(value, id);
      await copy(comparisonRollLine(id, language()));
      if (token !== version) return false;
      status(t("comparePrepared")); return true;
    } catch (error) {
      if (token === version && error.name !== "AbortError") status(t(error.message));
      return false;
    } finally { if (token === version) { pending = null; sync(); } }
  }
  get("comparison-close").onclick = close;
  dialog.addEventListener("cancel", cancel);
  dialog.addEventListener("close", cancel);
  return { open, close, prepare, sync };
}
