// 蒙版纯像素计算：无网络、无DOM节点，白色表示要重画。
export const MASK_MIN_RADIUS = 1;
export const MASK_MAX_RADIUS = 256;
export const MASK_MAX_GROW = 64;
export const MASK_PIXEL_THRESHOLD = 127;
// 与图片素材的像素上限一致，先校验再分配数组。
export const MASK_MAX_PIXELS = 24_000_000;

const WHITE = 255;
const BLACK = 0;

// ---------- 蒙版数据 ----------

// 新建一张蒙版：data 是逐像素灰度，0 表示不重画。
export function createMask(width, height) {
  const horizontal = maskSide(width);
  const vertical = maskSide(height);
  if (horizontal * vertical > MASK_MAX_PIXELS) throw new RangeError("蒙版图片最多 2400 万像素");
  return { width: horizontal, height: vertical, data: new Uint8ClampedArray(horizontal * vertical) };
}

// 在相邻点之间按 1 像素步长盖章圆形笔刷；白色=要重画，擦除=0。
// radius 夹在 1..256，笔刷最外 1 像素线性羽化到 0，涂出来的边不会像锯齿。
// 返回同一个 mask 对象，越界坐标只裁掉不出错。
export function paintStroke(mask, points, { radius = 12, erase = false } = {}) {
  assertMask(mask);
  const list = [];
  for (const point of Array.isArray(points) ? points : []) {
    if (!point || !Number.isFinite(point.x) || !Number.isFinite(point.y)) continue;
    list.push(point);
  }
  if (!list.length) return mask;
  const size = brushRadius(radius);
  const erasing = Boolean(erase);
  // 坐标离谱时先夹到画布外一圈，避免插值次数失控；真正盖章时仍按边界裁掉。
  const left = -size;
  const top = -size;
  const right = mask.width + size;
  const bottom = mask.height + size;
  const path = list.map(point => ({
    x: Math.min(right, Math.max(left, point.x)),
    y: Math.min(bottom, Math.max(top, point.y)),
  }));
  stamp(mask, path[0], size, erasing);
  for (let index = 1; index < path.length; index++) strokeLine(mask, path[index - 1], path[index], size, erasing);
  return mask;
}

// 圆形结构元素膨胀 pixels 个像素：细线变粗、孤立白点变成小圆盘。
// pixels 是 0..64 的整数，0 时原样返回同一个对象；直接改 data，返回同一个 mask。
export function dilateMask(mask, pixels) {
  assertMask(mask);
  const radius = growPixels(pixels);
  if (!radius) return mask;
  morph(mask, radius, false, new Uint8Array(mask.data.length));
  return mask;
}

// 先膨胀再腐蚀（同一个半径）：补上细裂缝和针孔，外形基本不变。
// 画布外的像素不算背景，所以贴着画布边的一圈白色不会被啃掉。0 时原样返回。
export function closeMask(mask, pixels) {
  assertMask(mask);
  const radius = growPixels(pixels);
  if (!radius) return mask;
  const scratch = new Uint8Array(mask.data.length);
  morph(mask, radius, false, scratch);
  morph(mask, radius, true, scratch);
  return mask;
}

// 数一数有多少像素被选中（灰度大于 127 才算）。
export function countMask(mask) {
  assertMask(mask);
  const data = mask.data;
  let count = 0;
  for (let index = 0; index < data.length; index++) if (data[index] > MASK_PIXEL_THRESHOLD) count += 1;
  return count;
}

// 没有任何要重画的像素时返回 true。
export function isEmpty(mask) {
  return countMask(mask) === 0;
}

// 转成 canvas.putImageData 用的 RGBA：R=G=B=灰度，Alpha 全 255。
// 浏览器里返回真正的 ImageData，Node 里返回同形状的普通对象，两边的 width/height/data 一致。
export function maskToImageData(mask) {
  assertMask(mask);
  const pixels = mask.width * mask.height;
  const data = new Uint8ClampedArray(pixels * 4);
  for (let index = 0; index < pixels; index++) {
    const gray = mask.data[index];
    const offset = index * 4;
    data[offset] = gray;
    data[offset + 1] = gray;
    data[offset + 2] = gray;
    data[offset + 3] = 255;
  }
  return toImageData(data, mask.width, mask.height);
}

// 按坐标生成蒙版：predicate(x, y) 为真的像素是 255。
// 测试和预览用，省得每处都自己写双层循环。
export function maskFromPixels(width, height, predicate) {
  const mask = createMask(width, height);
  if (typeof predicate !== "function") return mask;
  const data = mask.data;
  for (let y = 0; y < mask.height; y++) {
    const row = y * mask.width;
    for (let x = 0; x < mask.width; x++) data[row + x] = predicate(x, y) ? WHITE : BLACK;
  }
  return mask;
}

// 矩形按像素坐标填实；拖动方向不影响结果，画布外的部分直接裁掉。
export function fillRectangle(mask, start, end, { erase = false } = {}) {
  assertMask(mask);
  const bounds = shapeBounds(mask, start, end);
  if (!bounds) return mask;
  const value = erase ? BLACK : WHITE;
  for (let y = bounds.top; y <= bounds.bottom; y++) {
    mask.data.fill(value, y * mask.width + bounds.left, y * mask.width + bounds.right + 1);
  }
  return mask;
}

export function fillEllipse(mask, start, end, { erase = false } = {}) {
  assertMask(mask);
  const bounds = shapeBounds(mask, start, end);
  if (!bounds) return mask;
  const radiusX = Math.abs(end.x - start.x) / 2;
  const radiusY = Math.abs(end.y - start.y) / 2;
  if (!radiusX || !radiusY) return fillRectangle(mask, start, end, { erase });
  const centerX = start.x + (end.x - start.x) / 2;
  const centerY = start.y + (end.y - start.y) / 2;
  for (let y = bounds.top; y <= bounds.bottom; y++) {
    for (let x = bounds.left; x <= bounds.right; x++) {
      if (((x - centerX) / radiusX) ** 2 + ((y - centerY) / radiusY) ** 2 <= 1) {
        mask.data[y * mask.width + x] = erase ? BLACK : WHITE;
      }
    }
  }
  return mask;
}

// 扫描线填充支持凹多边形；按像素中心取样，不逐像素反复遍历所有边。
export function fillPolygon(mask, points, { erase = false } = {}) {
  assertMask(mask);
  const vertices = (Array.isArray(points) ? points : []).filter(validPoint);
  if (vertices.length < 3) return mask;
  if (vertices.length > 2048) throw new RangeError("多边形最多 2048 个顶点");
  const top = Math.max(0, Math.floor(Math.min(...vertices.map(point => point.y))));
  const bottom = Math.min(mask.height - 1, Math.ceil(Math.max(...vertices.map(point => point.y))));
  for (let y = top; y <= bottom; y++) {
    const scan = y + 0.5, crossings = [];
    for (let index = 0; index < vertices.length; index++) {
      const first = vertices[index], last = vertices[(index + 1) % vertices.length];
      if ((first.y > scan) !== (last.y > scan)) {
        const x = first.x + (scan - first.y) * (last.x - first.x) / (last.y - first.y);
        if (Number.isFinite(x)) crossings.push(x);
      }
    }
    crossings.sort((a, b) => a - b);
    for (let index = 0; index + 1 < crossings.length; index += 2) {
      const left = Math.max(0, Math.ceil(crossings[index] - 0.5));
      const right = Math.min(mask.width - 1, Math.floor(crossings[index + 1] - 0.5));
      if (left <= right) mask.data.fill(erase ? BLACK : WHITE, y * mask.width + left, y * mask.width + right + 1);
    }
  }
  return mask;
}

// 修改副本而不是用户原笔迹，关掉补缝/扩展后能恢复原来的选区。
export function refineMask(mask, options) {
  assertMask(mask);
  const output = { width: mask.width, height: mask.height, data: new Uint8ClampedArray(mask.data) };
  return refineOwnedMask(output, options);
}

// 工作线程收到的是独占的传输缓冲区，不需要再复制一次原笔迹。
export function refineOwnedMask(mask, { grow = 0, fillGaps = false } = {}) {
  assertMask(mask);
  const radius = growPixels(grow);
  if (!radius && !fillGaps) return mask;
  const scratch = new Uint8Array(mask.data.length);
  if (fillGaps) {
    const fill = Math.max(1, radius);
    morph(mask, fill, false, scratch);
    morph(mask, fill, true, scratch);
  }
  if (radius) morph(mask, radius, false, scratch);
  return mask;
}

function validPoint(point) {
  return point && Number.isFinite(point.x) && Number.isFinite(point.y);
}

function shapeBounds(mask, start, end) {
  if (!validPoint(start) || !validPoint(end)) return null;
  const bounds = {
    left: Math.max(0, Math.floor(Math.min(start.x, end.x))),
    right: Math.min(mask.width - 1, Math.floor(Math.max(start.x, end.x))),
    top: Math.max(0, Math.floor(Math.min(start.y, end.y))),
    bottom: Math.min(mask.height - 1, Math.floor(Math.max(start.y, end.y))),
  };
  return bounds.left <= bounds.right && bounds.top <= bounds.bottom ? bounds : null;
}

// ---------- 像素工具 ----------

function maskSide(value) {
  if (!Number.isInteger(value) || value < 1) throw new RangeError("画布尺寸必须是大于 0 的整数");
  return value;
}

function assertMask(mask) {
  if (!mask || !(mask.data instanceof Uint8ClampedArray) || !Number.isInteger(mask.width) || !Number.isInteger(mask.height)
    || mask.width < 1 || mask.height < 1 || mask.data.length !== mask.width * mask.height) {
    throw new TypeError("蒙版数据不合法：请用 createMask 创建");
  }
}

// 笔刷半径只收数字：给不出有效数字就用默认的 12，其余一律夹到 1..256。
export function brushRadius(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return 12;
  return Math.min(MASK_MAX_RADIUS, Math.max(MASK_MIN_RADIUS, number));
}

// 扩展像素只收 0..64 的整数，多余的位数直接截掉。
export function growPixels(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return 0;
  return Math.min(MASK_MAX_GROW, Math.max(0, Math.trunc(number)));
}

// 在当前点上盖一个圆：内圈整块 255，最外 1 像素按到圆心的距离线性衰减。
function stamp(mask, point, radius, erasing) {
  const inner = radius - 1;
  const innerSquared = inner * inner;
  const outerSquared = radius * radius;
  const left = Math.max(0, Math.floor(point.x - radius));
  const right = Math.min(mask.width - 1, Math.ceil(point.x + radius));
  const top = Math.max(0, Math.floor(point.y - radius));
  const bottom = Math.min(mask.height - 1, Math.ceil(point.y + radius));
  const data = mask.data;
  for (let y = top; y <= bottom; y++) {
    const offsetY = y - point.y;
    const row = y * mask.width;
    for (let x = left; x <= right; x++) {
      const offsetX = x - point.x;
      const squared = offsetX * offsetX + offsetY * offsetY;
      if (squared > outerSquared) continue;
      let coverage = 1;
      if (squared > innerSquared) coverage = radius - Math.sqrt(squared);
      const value = Math.round(WHITE * Math.max(0, Math.min(1, coverage)));
      const index = row + x;
      if (erasing) {
        // 擦除同样是羽化的：只把已有的白色按覆盖比例减掉，不会一刀切出硬边。
        if (WHITE - value < data[index]) data[index] = WHITE - value;
      } else if (value > data[index]) {
        data[index] = value;
      }
    }
  }
}

// 两点之间按不超过 1 像素的间隔连续盖章，画得快也不会断成一串点。
function strokeLine(mask, from, to, radius, erasing) {
  const deltaX = to.x - from.x;
  const deltaY = to.y - from.y;
  const steps = Math.max(1, Math.ceil(Math.hypot(deltaX, deltaY)));
  for (let step = 1; step <= steps; step++) {
    const ratio = step / steps;
    stamp(mask, { x: from.x + deltaX * ratio, y: from.y + deltaY * ratio }, radius, erasing);
  }
}

// 只需要判断欧氏距离是否落在半径内。先按列找到最近源，截到 radius+1，
// 再把每个格子的圆截面变为行内区间：向左、向右各扫一次即得到区间并集。
// 一个像素只占一字节暂存；没有画布外的源，贴边的闭运算与原算法一致。
function morph(mask, radius, erosion, vertical) {
  const { width, height, data } = mask;
  const outside = radius + 1;
  const reach = new Int8Array(outside + 1);
  for (let d = 0; d <= radius; d++) reach[d] = Math.floor(Math.sqrt(radius * radius - d * d));
  reach[outside] = -1;
  for (let x = 0; x < width; x++) {
    vertical[x] = (data[x] > MASK_PIXEL_THRESHOLD) !== erosion ? 0 : outside;
  }
  for (let i = width; i < data.length; i++) {
    vertical[i] = (data[i] > MASK_PIXEL_THRESHOLD) !== erosion
      ? 0 : Math.min(outside, vertical[i - width] + 1);
  }
  for (let i = data.length - width - 1; i >= 0; i--) {
    const below = vertical[i + width] + 1;
    if (vertical[i] > below) vertical[i] = below;
  }
  const hit = erosion ? BLACK : WHITE;
  const miss = erosion ? WHITE : BLACK;
  for (let y = 0; y < height; y++) {
    const start = y * width, stop = start + width;
    let edge = start - 1;
    for (let i = start; i < stop; i++) {
      const half = reach[vertical[i]];
      if (half >= 0 && i + half > edge) edge = i + half;
      data[i] = i <= edge ? hit : miss;
    }
    edge = stop;
    for (let i = stop - 1; i >= start; i--) {
      const half = reach[vertical[i]];
      if (half >= 0 && i - half < edge) edge = i - half;
      if (i >= edge) data[i] = hit;
    }
  }
}


export function toImageData(data, width, height) {
  if (typeof ImageData === "function") return new ImageData(data, width, height);
  return { width, height, data };
}
