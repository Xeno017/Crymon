// Verify offline state/filter/render logic; no claim about mobile layout.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
class Element {
  constructor() { this.textContent=""; this.children=[]; this.dataset={}; this.events={}; this.value=""; }
  append(...items) { this.children.push(...items); }
  replaceChildren(...items) { this.children=items; }
  addEventListener(name, action) { this.events[name]=action; }
  dispatch(name) { this.events[name](); }
}
const html=fs.readFileSync(process.argv[2],"utf-8");
const by=Object.fromEntries([...html.matchAll(/\sid="([^"]*)"/g)].map(m=>[m[1],new Element()]));
by["ledger-data"].textContent=html.match(/<script id="ledger-data" type="application\/json">([^]*?)<\/script>/)[1];
const data=JSON.parse(by["ledger-data"].textContent);
const js=html.match(/<script>([^]*?)<\/script>/)[1];
vm.runInNewContext(js,{document:{getElementById:id=>by[id],createElement:()=>new Element()}});
const get=s=>data.events.filter(x=>x.status===s);
const count=n=>n.toLocaleString("zh-CN");
const observed=get("observed_price_proxy").length;
const pending=data.events.filter(x=>x.status.startsWith("awaiting_")).length;
assert.equal(by.formed.textContent,count(data.events.length));
assert.equal(by.observed.textContent,count(observed));
assert.equal(by.pending.textContent,count(pending));
assert.equal(by.unavailable.textContent,count(data.events.length-observed-pending));
let idx;
const row=()=>by.rows.children.find(x=>x.dataset.eventId===data.events[idx]?.event_id);
if (observed) {
  by.status.value="observed_price_proxy";
  by.status.dispatch("change");
  idx=data.events.findIndex(x=>x.status===by.status.value);
  const before=row().children[3].textContent;
  by.fee.value="30";
  by.fee.dispatch("change");
  assert.notEqual(row().children[3].textContent,before);
  assert.equal(Number(row().children[4].textContent),Number(data.events[idx].price_path.mfe_bps.toFixed(2)));
}
if (get("entry_proxy_unavailable").length) {
  by.status.value="entry_proxy_unavailable";
  by.status.dispatch("change");
  idx=data.events.findIndex(x=>x.status===by.status.value);
  assert.ok(row().children.slice(3).every(x=>x.textContent==="—"));
}
by.status.value="all";
by.status.dispatch("change");
const group="long_non_calm_control";
by.arm.value=group;
by.arm.dispatch("change");
const matched=data.events.filter(x=>x.research_arm===group);
assert.equal(by.rows.children.length,Math.min(matched.length || 1,20));
if (matched.length>20) {
  by.next.dispatch("click");
  assert.match(by["page-info"].textContent,/^21/);
  by.prev.dispatch("click");
  assert.match(by["page-info"].textContent,/^1–/);
}
if (data.minute_audit) assert.ok(by["audit-info"].textContent.includes(data.minute_audit.audit_sha256));
console.log(JSON.stringify({formed:data.events.length,observed,pending,unavailable:data.events.length-observed-pending}));
