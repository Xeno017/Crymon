// Exercise dashboard state/render logic with Node and a minimal DOM; this is not layout testing.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

class Element {
  constructor(tag = "div") {
    this.tag = tag;
    this.textContent = "";
    this.children = [];
    this.dataset = {};
    this.style = {};
    this.attributes = {};
    this.events = {};
    this.value = "";
    this.disabled = false;
  }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  setAttribute(key, value) { this.attributes[key] = value; }
  addEventListener(name, action) { this.events[name] = action; }
  dispatch(name) { this.events[name](); }
}

const html = fs.readFileSync(process.argv[2], "utf-8");
const found = html.match(/<script id="ledger-data" type="application\/json">([^]*?)<\/script>/);
const js = html.match(/<script>([^]*?)<\/script>/);
assert.ok(found && js);
const data = JSON.parse(found[1]);
const table = new Map([...html.matchAll(/\sid="([^"]*)"/g)].map(m => [m[1],new Element()]));
const by = id => table.get(id);
by("ledger-data").textContent = found[1];
vm.runInNewContext(js[1], {document: {getElementById: by, createElement: t => new Element(t)}});
assert.equal(by("events-total").textContent, data.events.length.toLocaleString("zh-CN"));
assert.equal(by("horizon").value, String(data.outcome_ledger.primary_hold_minutes));
assert.equal(by("source-hash").textContent, data.input_sha256);
if (data.minute_audit) {
  const audit = data.minute_audit;
  const auditText = by("audit-info").textContent;
  const count = n => n.toLocaleString("zh-CN");
  assert.ok(auditText.includes("可用 "+count(audit.usable_minutes)+" / "+count(audit.visible_minutes)));
  assert.ok(auditText.includes("月/日档冲突 "+count(audit.quality_counts.cross_source_conflict||0)));
  assert.ok(auditText.includes(audit.audit_sha256));
  assert.ok(auditText.includes("接收时间为模拟值"));
} else if (by("audit-info")) {
  assert.match(by("audit-info").textContent,/未附随档审计/);
}
assert.equal(by("rows").children.length, Math.min(data.events.length || 1,14));
const value = (direction,arm,kind) => by("groups").children.find(
  x => x.dataset.direction === direction && x.dataset.arm === arm).children[2].children[kind].textContent;
const rows = (direction,arm) => data.events.filter(x => x.direction === direction && x.arm === arm);
const format = n => n === null ? "—" : (n > 0 ? "+" : "") + n.toFixed(2);
const expected = (selected, horizon, fee) => {
  const values = selected.flatMap(x => x.horizons.filter(h => h.hold_minutes === horizon)
    .map(h => h.net_proxy_by_one_way_bps[String(fee)]));
  return format(values.length ? values.reduce((x,y) => x+y,0)/values.length : null);
};
assert.equal(value("down","calm",1),expected(rows("down","calm"),30,10));
if (data.events.length > 14) {
  by("next").dispatch("click");
  assert.match(by("page-info").textContent,/^15/);
  by("prev").dispatch("click");
  assert.match(by("page-info").textContent,/^1–/);
}
by("direction").value = "down";
by("direction").dispatch("change");
by("arm").value = "calm";
by("arm").dispatch("change");
const chosen = rows("down","calm");
assert.equal(by("rows").children.length, Math.min(chosen.length || 1,14));
if(chosen.length) {
  const keys = new Set(chosen.map(x=>x.event_id));
  assert.ok(by("rows").children.every(x=>keys.has(x.dataset.eventId)));
}
by("fee").value = "30";
by("fee").dispatch("change");
assert.equal(value("down","calm",1),expected(chosen,30,30));
by("horizon").value = "60";
by("horizon").dispatch("change");
assert.equal(value("down","calm",1),expected(chosen,60,30));
by("status").value = "incomplete_or_unreceived";
by("status").dispatch("change");
const missing = chosen.filter(x=>x.outcome_status===by("status").value);
if (!missing.length) {
  assert.equal(by("page-info").textContent, "0 条");
  assert.match(by("rows").children[0].children[0].textContent,/没有符合条件/);
}
console.log(JSON.stringify({events:data.events.length,direction:"down",arm:"calm",
  matched:chosen.length,missing:missing.length,verified:["pager","horizon","fees","filters","empty","source hash"]}));
