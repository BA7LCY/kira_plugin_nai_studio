import { countMask, refineOwnedMask } from "./mask-pixels.mjs";

// 编辑器只传原始笔迹的独占副本；不传 DOM、图片或权限数据。
self.onmessage = ({ data: { width, height, buffer, grow, fillGaps } }) => {
  const view = refineOwnedMask({ width, height, data: new Uint8ClampedArray(buffer) }, { grow, fillGaps });
  self.postMessage({ buffer, selected: countMask(view) }, [buffer]);
};
