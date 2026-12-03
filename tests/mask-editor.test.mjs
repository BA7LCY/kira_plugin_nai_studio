import test from "node:test";
import assert from "node:assert/strict";
import {
  MASK_MAX_GROW, MASK_MAX_RADIUS, MASK_MIN_RADIUS, MASK_PIXEL_THRESHOLD,
  closeMask, countMask, createMask, createMaskEditor, dilateMask, isEmpty,
  maskFromPixels, maskToImageData, paintStroke, fillRectangle, fillEllipse, fillPolygon, refineMask, MASK_MAX_PIXELS,
} from "../web/mask-editor.mjs";

// 造一条 3 像素粗的横线，方便观察膨胀和闭运算的形状变化。
const lineAt = (width, height) => maskFromPixels(width, height,
  (x, y) => x >= width / 4 && x <= width * 3 / 4 && y >= height / 2 - 1 && y <= height / 2 + 1);

test("导出的常量与约定一致", () => {
  assert.equal(MASK_MIN_RADIUS, 1);
  assert.equal(MASK_MAX_RADIUS, 256);
  assert.equal(MASK_MAX_GROW, 64);
  assert.equal(MASK_PIXEL_THRESHOLD, 127);
});

test("新建的蒙版尺寸正确且全是 0", () => {
  const mask = createMask(6, 4);
  assert.equal(mask.width, 6);
  assert.equal(mask.height, 4);
  assert.equal(mask.data.length, 24);
  assert.ok(mask.data instanceof Uint8ClampedArray);
  assert.ok(mask.data.every(value => value === 0));
});

test("单个笔刷点：圆心 255，半径外 0，返回同一个蒙版", () => {
  const mask = createMask(16, 16);
  assert.equal(paintStroke(mask, [{ x: 8, y: 8 }], { radius: 3 }), mask);
  assert.equal(mask.data[8 * 16 + 8], 255);
  assert.equal(mask.data[8 * 16 + 10], 255);  // 距离 2，仍在实心内圈
  assert.equal(mask.data[8 * 16 + 11], 0);    // 距离 3，羽化到 0
  assert.equal(mask.data[8 * 16 + 12], 0);    // 半径之外
  assert.equal(mask.data[0], 0);
});

test("两点之间按 1 像素步长插值，中间的像素不为 0", () => {
  const horizontal = createMask(40, 12);
  paintStroke(horizontal, [{ x: 4, y: 6 }, { x: 36, y: 6 }], { radius: 2 });
  assert.equal(horizontal.data[6 * 40 + 20], 255);
  assert.equal(horizontal.data[6 * 40 + 12], 255);
  assert.equal(horizontal.data[10 * 40 + 20], 0);

  const diagonal = createMask(40, 40);
  paintStroke(diagonal, [{ x: 4, y: 4 }, { x: 32, y: 32 }], { radius: 2 });
  assert.equal(diagonal.data[17 * 40 + 17], 255);
});

test("擦除把白色改回 0", () => {
  const mask = createMask(16, 16);
  paintStroke(mask, [{ x: 8, y: 8 }], { radius: 4 });
  assert.equal(mask.data[8 * 16 + 8], 255);
  paintStroke(mask, [{ x: 8, y: 8 }], { radius: 4, erase: true });
  assert.equal(mask.data[8 * 16 + 8], 0);
  assert.equal(isEmpty(mask), true);
});

test("笔刷半径夹到 1..256", () => {
  const tiny = createMask(8, 8);
  paintStroke(tiny, [{ x: 4, y: 4 }], { radius: 0 });
  assert.equal(tiny.data[4 * 8 + 4], 255);
  assert.equal(tiny.data[4 * 8 + 5], 0);

  const wide = createMask(640, 640);
  paintStroke(wide, [{ x: 320, y: 320 }], { radius: 1000 });
  const clamped = createMask(640, 640);
  paintStroke(clamped, [{ x: 320, y: 320 }], { radius: MASK_MAX_RADIUS });
  assert.deepEqual(wide.data, clamped.data);
  assert.equal(wide.data[320 * 640 + 320 + 255], 255);
  assert.equal(wide.data[320 * 640 + 320 + 256], 0);
});

test("越界坐标不抛错，完全在画布外的笔刷被裁掉", () => {
  const mask = createMask(16, 16);
  assert.doesNotThrow(() => paintStroke(mask, [{ x: -50, y: -50 }, { x: 80, y: 80 }], { radius: 3 }));
  assert.doesNotThrow(() => paintStroke(mask, [{ x: Number.NaN, y: 3 }, { x: 3, y: Infinity }], { radius: 3 }));
  const outside = createMask(16, 16);
  paintStroke(outside, [{ x: -40, y: -40 }], { radius: 3 });
  assert.equal(countMask(outside), 0);
});

test("膨胀让细线明显变粗，闭运算介于原图与膨胀之间", () => {
  const width = 64, height = 64;
  const before = lineAt(width, height);
  const countBefore = countMask(before);
  assert.equal(countBefore, 33 * 3);

  const grown = lineAt(width, height);
  assert.equal(dilateMask(grown, 4), grown);
  const countGrown = countMask(grown);
  assert.ok(countGrown > countBefore * 2, "膨胀后像素数应明显变大：" + countBefore + " -> " + countGrown);

  const closed = lineAt(width, height);
  assert.equal(closeMask(closed, 4), closed);
  const countClosed = countMask(closed);
  assert.ok(countClosed >= countBefore, "闭运算不该比原图少：" + countClosed + " < " + countBefore);
  assert.ok(countClosed <= countGrown, "闭运算不该比膨胀多：" + countClosed + " > " + countGrown);
});

test("膨胀用圆形结构元素，方形角落不会被涂到", () => {
  const mask = createMask(40, 40);
  mask.data[20 * 40 + 20] = 255;
  dilateMask(mask, 5);
  assert.equal(mask.data[20 * 40 + 20], 255);
  assert.equal(mask.data[24 * 40 + 24], 0);   // (4,4) 超出半径 5 的圆
  assert.equal(mask.data[23 * 40 + 24], 255); // (4,3) 正好在圆内
});

test("贴边的白色不会被闭运算啃掉", () => {
  const mask = maskFromPixels(32, 32, () => true);
  closeMask(mask, 4);
  assert.equal(countMask(mask), 32 * 32);
});

test("扩展 0 像素原样返回同一个对象", () => {
  const mask = createMask(8, 8);
  paintStroke(mask, [{ x: 4, y: 4 }], { radius: 2 });
  assert.equal(dilateMask(mask, 0), mask);
  assert.equal(closeMask(mask, 0), mask);
  assert.equal(mask.data[4 * 8 + 4], 255);
});

test("空蒙版判定", () => {
  const mask = createMask(8, 8);
  assert.equal(isEmpty(mask), true);
  assert.equal(countMask(mask), 0);
  paintStroke(mask, [{ x: 4, y: 4 }], { radius: 2 });
  assert.equal(isEmpty(mask), false);
  assert.ok(countMask(mask) > 0);
});

test("只有大于阈值的像素才计数", () => {
  const mask = createMask(3, 1);
  mask.data[0] = MASK_PIXEL_THRESHOLD;
  mask.data[1] = MASK_PIXEL_THRESHOLD + 1;
  mask.data[2] = 255;
  assert.equal(countMask(mask), 2);
});

test("导出 ImageData：RGBA 长度是像素数×4，Alpha 全 255，灰度取自蒙版", () => {
  const mask = createMask(4, 3);
  mask.data[0] = 255;
  mask.data[5] = 96;
  const image = maskToImageData(mask);
  assert.equal(image.width, 4);
  assert.equal(image.height, 3);
  assert.equal(image.data.length, 4 * 3 * 4);
  assert.ok(image.data instanceof Uint8ClampedArray);
  for (let index = 0; index < 12; index++) {
    assert.equal(image.data[index * 4], mask.data[index]);
    assert.equal(image.data[index * 4 + 1], mask.data[index]);
    assert.equal(image.data[index * 4 + 2], mask.data[index]);
    assert.equal(image.data[index * 4 + 3], 255);
  }
});

test("按坐标生成蒙版", () => {
  const mask = maskFromPixels(3, 2, (x, y) => x === 1 && y === 1);
  assert.equal(mask.width, 3);
  assert.equal(mask.height, 2);
  assert.equal(mask.data.length, 6);
  assert.equal(mask.data[1 * 3 + 1], 255);
  assert.equal(countMask(mask), 1);
});

test("没有 document 时 createMaskEditor 返回 null", () => {
  assert.equal(typeof globalThis.document, "undefined");
  assert.equal(createMaskEditor(), null);
  assert.equal(createMaskEditor({ image: null, onApply: () => {} }), null);
});

test("512×512 大图膨胀保留像素并记录耗时", context => {
  const mask = maskFromPixels(512, 512, () => true);
  const started = performance.now();
  dilateMask(mask, 6);
  const elapsed = performance.now() - started;
  assert.equal(countMask(mask), 512 * 512);
  context.diagnostic("本机膨胀耗时 " + elapsed.toFixed(1) + " 毫秒；不作为不同硬件上的固定承诺");
});

test("矩形支持倒着拖、裁边和擦除", () => {
  const mask = createMask(16, 12);
  assert.equal(fillRectangle(mask, { x: 8, y: 7 }, { x: 4, y: 3 }), mask);
  assert.equal(countMask(mask), 25);
  assert.equal(mask.data[3 * 16 + 4], 255);
  fillRectangle(mask, { x: -20, y: -20 }, { x: 0, y: 0 });
  assert.equal(mask.data[0], 255);
  fillRectangle(mask, { x: 4, y: 3 }, { x: 8, y: 7 }, { erase: true });
  assert.equal(countMask(mask), 1);
  assert.equal(fillRectangle(mask, { x: NaN, y: 0 }, { x: 1, y: 1 }), mask);
});

test("椭圆填中心不填矩形角，倒着拖一致", () => {
  const first = createMask(20, 20), second = createMask(20, 20);
  fillEllipse(first, { x: 4, y: 3 }, { x: 14, y: 15 });
  fillEllipse(second, { x: 14, y: 15 }, { x: 4, y: 3 });
  assert.deepEqual(first.data, second.data);
  assert.equal(first.data[9 * 20 + 9], 255);
  assert.equal(first.data[3 * 20 + 4], 0);
  fillEllipse(second, { x: 4, y: 3 }, { x: 14, y: 15 }, { erase: true });
  assert.equal(countMask(second), 0);
});

test("凹多边形按扫描线填充，方向与越界不影响内部", () => {
  const vertices = [{ x: 1, y: 1 }, { x: 10, y: 1 }, { x: 10, y: 4 },
    { x: 4, y: 4 }, { x: 4, y: 10 }, { x: 1, y: 10 }];
  const first = createMask(12, 12), second = createMask(12, 12);
  fillPolygon(first, vertices); fillPolygon(second, [...vertices].reverse());
  assert.deepEqual(first.data, second.data);
  assert.equal(first.data[2 * 12 + 8], 255);
  assert.equal(first.data[8 * 12 + 2], 255);
  assert.equal(first.data[8 * 12 + 8], 0);
  fillPolygon(second, vertices, { erase: true });
  assert.equal(countMask(second), 0);
  fillPolygon(second, [{ x: -20, y: -20 }, { x: 20, y: -20 }, { x: 0, y: 20 }]);
  assert.ok(countMask(second) > 0);
});

test("补缝与扩展顺序独立，原笔迹不变，扩展0也能补1像素缝", () => {
  const original = maskFromPixels(32, 32, (x, y) => x >= 8 && x <= 23 && y >= 8 && y <= 23 && x !== 16);
  const copy = new Uint8ClampedArray(original.data);
  const patched = refineMask(original, { fillGaps: true });
  assert.equal(patched.data[16 * 32 + 16], 255);
  const both = refineMask(original, { grow: 2, fillGaps: true });
  const expected = maskFromPixels(32, 32, () => false); expected.data.set(copy);
  closeMask(expected, 2); dilateMask(expected, 2);
  assert.deepEqual(both.data, expected.data);
  assert.deepEqual(original.data, copy);
  assert.deepEqual(refineMask(original).data, copy);
});

test("非法尺寸和超过素材上限在数组分配前拒绝", () => {
  for (const value of [0, -1, 1.5, NaN, Infinity, "8"]) assert.throws(() => createMask(value, 4), RangeError);
  assert.throws(() => createMask(MASK_MAX_PIXELS + 1, 1), RangeError);
});
