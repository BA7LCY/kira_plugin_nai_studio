import test from "node:test";
import assert from "node:assert/strict";
import { dumpConnections, keyList, loadConnections } from "../web/studio-model.mjs";

test("旧单Key不再读取或转换，当前列表仍完整保留", () => {
  const old = { id:"obsolete", api_key:"synthetic-obsolete" };
  assert.deepEqual(keyList(old), []);
  assert.deepEqual(loadConnections(JSON.stringify([old]))[0].keys, []);
  assert.equal("api_key" in JSON.parse(dumpConnections([old]))[0], false);
});

test("旧协议别名不再当作当前原生协议", () => {
  const old = [{ id:"obsolete", protocol:"novelai-relay", keys:[] }];
  assert.equal(loadConnections(JSON.stringify(old))[0].protocol, "openai");
  assert.equal(JSON.parse(dumpConnections(old))[0].protocol, "openai");
});

test("当前三种协议、多Key、代理与成本控制往返不变", () => {
  const rows = ["novelai", "openai", "native"].map((protocol, index) => ({
    id:`current-${index}`, name:"当前连接", protocol,
    base_url:protocol === "novelai" ? "" : `https://relay.example/${protocol === "openai" ? "v1" : "native"}`,
    keys:[" first ", "", "second"], proxy:"http://127.0.0.1:7890", cost_limit:false,
  }));
  const loaded = loadConnections(JSON.stringify(rows));
  assert.deepEqual(loaded.map(row => row.protocol), ["novelai", "openai", "native"]);
  for (const row of loaded) {
    assert.deepEqual(row.keys, ["first", "second"]);
    assert.equal(row.cost_limit, false);
    assert.equal(row.proxy, "http://127.0.0.1:7890");
  }
  assert.deepEqual(loadConnections(dumpConnections(loaded)), loaded);
});
