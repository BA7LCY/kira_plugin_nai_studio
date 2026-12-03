// 图像与收藏异步回调均绑定一次打开；关闭或换图后不能再改当前窗口。
export function createViewerState({ dialog, image, favorite, loadImage, missing, failed }) {
  let current = null, version = 0, saving = false;
  const owns = (info, token) => current === info && token === version && dialog.open;
  function sync() { favorite.disabled = saving || !current?.onFavorite; }
  function close() { current = null; version += 1; image.classList.remove("loading"); sync(); }
  dialog.addEventListener("close", () => { if (!dialog.open) close(); });
  function open(info) {
    current = info;
    const token = ++version;
    sync();
    const loader = loadImage();
    loader.decoding = "async";
    loader.onload = () => {
      if (!owns(info, token)) return;
      image.src = info.src; image.alt = info.title || ""; image.classList.remove("loading");
    };
    loader.onerror = () => { if (owns(info, token)) { image.classList.remove("loading"); missing(); } };
    loader.src = info.src;
  }
  async function toggleFavorite() {
    if (!current?.onFavorite || saving || !dialog.open) return;
    const info = current, token = version;
    saving = true; sync();
    try {
      const value = await info.onFavorite();
      if (typeof value === "boolean") {
        info.favorite = value;
        if (owns(info, token)) favorite.setAttribute("aria-pressed", String(value));
      }
    } catch (error) { if (owns(info, token)) failed(error); }
    finally { saving = false; sync(); }
  }
  return { open, close, toggleFavorite };
}
