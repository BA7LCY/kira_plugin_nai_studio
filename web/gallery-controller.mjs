import { galleryFilterDraft, galleryFiltersActive, galleryPageReply } from "./gallery-model.mjs";

// 查询结果只在当前请求成功时提交；失败和迟到回复不改已有页面与选择。
export function createGalleryController({ root, request, t, onPage, onState, isBusy, pageSize = 60 }) {
  const get = id => root.querySelector(`#${id}`);
  let page = 1, filters = galleryFilterDraft(), version = 0, pending = null;
  const status = message => { get("gallery-query-status").textContent = message; };
  const sync = () => {
    for (const control of get("gallery-query-form").querySelectorAll("input, button")) control.disabled = isBusy();
  };
  const emit = () => { sync(); onState(Boolean(pending)); };
  function cancel() {
    pending?.controller.abort(); pending = null; ++version; emit();
  }
  function load(target = page, next = filters) {
    let draft;
    try {
      draft = galleryFilterDraft(next);
      if (!Number.isSafeInteger(target) || target < 1 || !Number.isSafeInteger((target - 1) * pageSize)) throw new Error("galleryQueryError");
    } catch (error) {
      cancel(); status(t(error.message)); return Promise.reject(error);
    }
    const key = JSON.stringify([target, draft]);
    if (pending?.key === key) return pending.promise;
    pending?.controller.abort();
    const controller = new AbortController(), token = ++version;
    pending = { key, controller, promise:null };
    status(t("galleryQueryLoading")); emit();
    const promise = (async () => {
      try {
        let requestedPage = target;
        const fetchPage = async number => {
          const offset = (number - 1) * pageSize;
          const params = new URLSearchParams({ offset, limit:pageSize });
          for (const [name, value] of Object.entries(draft)) if (value) params.set(name, value);
          const response = await request(`/gallery?${params}`, { cache:"no-store", signal:controller.signal });
          if (token !== version) return null;
          return galleryPageReply(response, offset, pageSize);
        };
        let response = await fetchPage(requestedPage);
        if (!response) return false;
        const lastPage = Math.max(1, Math.ceil(response.total / pageSize));
        if (requestedPage > lastPage) {
          requestedPage = lastPage; response = await fetchPage(requestedPage);
          if (!response) return false;
        }
        if (requestedPage > Math.max(1, Math.ceil(response.total / pageSize))) throw new Error("galleryResponseError");
        filters = draft; page = requestedPage;
        onPage(response, page);
        get("gallery-query-applied").textContent = galleryFiltersActive(filters)
          ? `${t("galleryQueryApplied")}: ${Object.values(filters).filter(Boolean).join(" · ")}` : "";
        status("");
        return true;
      } catch (error) {
        if (token !== version || error.name === "AbortError") return false;
        status(t(error.message)); throw error;
      } finally {
        if (token === version) { pending = null; emit(); }
      }
    })();
    pending.promise = promise;
    return promise;
  }
  get("gallery-query-form").onsubmit = event => {
    event.preventDefault();
    if (isBusy()) return;
    const draft = {};
    for (const name of ["query", "date_from", "date_to", "batch"]) draft[name] = get(`gallery-${name.replaceAll("_", "-")}`).value;
    return load(1, draft).catch(() => false);
  };
  get("gallery-query-reset").onclick = () => {
    if (isBusy()) return;
    for (const name of ["query", "date-from", "date-to", "batch"]) get(`gallery-${name}`).value = "";
    return load(1, {}).catch(() => false);
  };
  return { load, sync, cancel, filters:() => ({ ...filters }) };
}
