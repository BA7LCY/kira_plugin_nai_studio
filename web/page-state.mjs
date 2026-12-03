// 预取可以复用请求，但只有最新前台意图拥有采纳权；页码相同不代表同一次请求。
export function createPageOwnership() {
  let version = 0;
  return {
    next:() => ++version,
    invalidate:() => { version += 1; },
    owns:(token, key, currentKey) => token === version && key === currentKey,
  };
}
