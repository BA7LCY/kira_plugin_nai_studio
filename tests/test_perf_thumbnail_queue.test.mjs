import assert from "node:assert/strict";
import test from "node:test";

import { createThumbnailQueue } from "../web/thumbnail-queue.mjs";

class Thumbnail extends EventTarget {
  constructor(name) {
    super();
    this.dataset = { src:name };
    this.isConnected = true;
    this.complete = true;
    this.starts = 0;
    this.cancels = 0;
  }
  set src(value) { this.url = value; this.complete = false; this.starts += 1; }
  removeAttribute(name) {
    assert.equal(name, "src");
    this.url = undefined; this.complete = true; this.cancels += 1;
  }
  finish(type = "load") { this.complete = true; this.dispatchEvent(new Event(type)); }
}

test("取消离开列表的未完成图片，释放槽位并允许返回时再加载", () => {
  const a = new Thumbnail("a"), b = new Thumbnail("b"), c = new Thumbnail("c");
  const thumbnails = createThumbnailQueue({ Observer:null, limit:1 });
  thumbnails.watch([a, b]);
  assert.equal(a.url, "a"); assert.equal(b.starts, 0);
  thumbnails.watch([c]);
  assert.equal(a.cancels, 1); assert.equal(a.dataset.src, "a");
  assert.equal(c.url, "c");
  a.finish("error");
  assert.equal(c.starts, 1);
  c.finish();
  thumbnails.watch([a, c]);
  assert.equal(a.starts, 2); assert.equal(c.starts, 1);
  assert.equal(b.starts, 0);
});

test("只启动观察到的图片，保留共同节点和完成图片，过时回调不占用槽位", () => {
  let callback;
  class Observer {
    constructor(listener) { callback = listener; }
    disconnect() {}
    unobserve() {}
    observe() {}
  }
  const a = new Thumbnail("a"), b = new Thumbnail("b"), c = new Thumbnail("c");
  const thumbnails = createThumbnailQueue({ Observer, limit:1 });
  const intersects = (...images) => callback(images.map(target => ({ target, isIntersecting:true })));
  thumbnails.watch([a, b]);
  intersects(a, b);
  thumbnails.watch([a, c]);
  intersects(b, c);
  assert.equal(a.cancels, 0); assert.equal(a.starts, 1);
  assert.equal(b.starts, 0); assert.equal(c.starts, 0);
  a.finish(); a.finish("error");
  assert.equal(c.starts, 1);
  thumbnails.watch([]);
  assert.equal(a.cancels, 0); assert.equal(c.cancels, 1);
  thumbnails.watch([a]); intersects(a);
  assert.equal(a.starts, 1);
});
