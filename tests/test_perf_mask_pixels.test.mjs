import assert from "node:assert/strict";
import test from "node:test";
import { closeMask, createMask, dilateMask, refineMask } from "../web/mask-pixels.mjs";

// 独立穷举每个圆内的画布像素，专门检验贴边、阈值和闭运算顺序。
function oracle(data, width, height, radius, erosion = false) {
  if (!radius) return data.slice();
  const output = new Uint8ClampedArray(data.length);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let hit = false;
      for (let py = Math.max(0, y - radius); !hit && py <= Math.min(height - 1, y + radius); py++) {
        for (let px = Math.max(0, x - radius); !hit && px <= Math.min(width - 1, x + radius); px++) {
          hit = (px - x) ** 2 + (py - y) ** 2 <= radius * radius &&
            (data[py * width + px] > 127) !== erosion;
        }
      }
      output[y * width + x] = hit !== erosion ? 255 : 0;
    }
  }
  return output;
}

test("圆形扩展和补缝与逐像素穷举完全同值", () => {
  let seed = 20261129;
  for (const [width, height] of [[1, 1], [1, 19], [25, 1], [7, 23], [25, 14]]) {
    for (const density of [0, 1, 9, 15, 16]) {
      const raw = createMask(width, height);
      raw.data.forEach((_, i) => {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        raw.data[i] = (seed >>> 28) < density ? 128 + (seed & 127) : seed & 127;
      });
      const initial = raw.data.slice();
      for (const radius of [0, 1, 2, 5, 64]) {
        const dilate = oracle(initial, width, height, radius);
        const close = oracle(dilate, width, height, radius, true);
        const plain = { ...raw, data: initial.slice() };
        const closed = { ...raw, data: initial.slice() };
        assert.equal(dilateMask(plain, radius), plain);
        assert.equal(closeMask(closed, radius), closed);
        assert.deepEqual(plain.data, dilate);
        assert.deepEqual(closed.data, close);
        const fill = Math.max(1, radius);
        const filled = oracle(oracle(initial, width, height, fill), width, height, fill, true);
        assert.deepEqual(refineMask(raw, { grow: radius, fillGaps: true }).data,
          oracle(filled, width, height, radius));
        assert.deepEqual(raw.data, initial);
      }
    }
  }
});
