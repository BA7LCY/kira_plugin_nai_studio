// 缩略图仍走浏览器原生图片缓存，只管理在当前列表里有用的请求。
export function createThumbnailQueue({ Observer = globalThis.IntersectionObserver, limit = 6 } = {}) {
  let watched = new Set();
  const queued = new Set(), running = new Map();
  const observer = typeof Observer === "function" ? new Observer(entries => {
    for (const { target, isIntersecting } of entries) {
      if (!isIntersecting || !watched.has(target)) continue;
      observer.unobserve(target);
      if (target.dataset.src) queued.add(target);
    }
    pump();
  }, { rootMargin:"400px" }) : null;

  function pump() {
    for (const image of queued) {
      if (running.size >= limit) break;
      queued.delete(image);
      const src = image.dataset.src;
      if (!src || !image.isConnected || !watched.has(image)) continue;
      delete image.dataset.src;
      const release = () => {
        image.removeEventListener("load", done);
        image.removeEventListener("error", done);
        running.delete(image);
      };
      const done = () => { release(); pump(); };
      running.set(image, () => {
        release();
        if (!image.complete) {
          image.dataset.src = src;
          image.removeAttribute("src");
        }
      });
      image.addEventListener("load", done);
      image.addEventListener("error", done);
      image.src = src;
    }
  }

  function watch(images) {
    const next = new Set(images);
    if (next.size === watched.size && [...next].every(image => watched.has(image))) return;
    watched = next;
    queued.clear(); observer?.disconnect();
    for (const [image, cancel] of running) if (!watched.has(image)) cancel();
    for (const image of watched) {
      if (!image.dataset.src) continue;
      if (observer) observer.observe(image);
      else queued.add(image);
    }
    pump();
  }
  return { watch };
}
