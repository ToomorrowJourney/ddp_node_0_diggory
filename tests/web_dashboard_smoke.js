/* Exercise dashboard state updates with a small DOM/EventSource stand-in. No dependencies. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync('archive/distributed_training_starter/web_dashboard.html', 'utf8');
class Element {
  constructor(tag='div') { this.tagName=tag; this.children=[]; this.value=''; this._text=''; this.className=''; this.style={}; this.hidden=false; this.offsetWidth=1; }
  set textContent(value) { this._text=String(value); this.children=[]; }
  get textContent() { return this._text + this.children.map(child => child.textContent).join(''); }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this._text=''; this.children=[...nodes]; }
  setAttribute(key,value) { this[key]=value; }
  get classList() { const self=this; return {add(...names) { self.className=[...new Set(self.className.split(' ').filter(Boolean).concat(names))].join(' '); }, remove(name) { self.className=self.className.split(' ').filter(x => x!==name).join(' '); }}; }
}
const elements = Object.fromEntries([...html.matchAll(/\bid="([^"]+)"/g)].map(match => [match[1],new Element()]));
class Source {
  static instances=[];
  constructor(url) { this.url=url; this.listeners={}; this.closed=false; Source.instances.push(this); }
  addEventListener(name,callback) { this.listeners[name]=callback; }
  emit(name,data) { this.listeners[name]({data:JSON.stringify(data)}); }
  close() { this.closed=true; }
}
let now=Date.now();
class Clock extends Date { static now() { return now; } }
const intervals=[], timers=[], handlers={};
const context=vm.createContext({console,Date:Clock,AbortSignal,EventSource:Source,
  document:{getElementById:id => { assert.ok(elements[id],id); return elements[id]; }, createElement:tag => new Element(tag)},
  window:{addEventListener:(name,callback) => { handlers[name]=callback; }},
  fetch:async path => { assert.equal(path,'/api/schema'); return {ok:true,json:async () => ({classes:['Normal','DoS'],checkpoint_epoch:8,input_dim:194})}; },
  setInterval:callback => { intervals.push(callback); return intervals.length; },
  setTimeout:callback => { const timer={callback,cleared:false}; timers.push(timer); return timer; },
  clearTimeout:timer => { timer.cleared=true; }
});
vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
const tick = () => new Promise(resolve => setImmediate(resolve));
const flow=(id,attack=false) => ({detection_id:id,timestamp_utc:new Date(now).toISOString(),flow_id:'csv-'+id,
  sensor_id:'ddp-node-1',source:'csv_replay',predicted_class:attack?'DoS':'Normal',is_attack:attack,
  model_score:.9,duration_ms:3,probabilities:{Normal:attack?.1:.9,DoS:attack?.9:.1},warnings:[],
  input:{proto:'tcp',service:'http',state:'FIN',dur:.1,spkts:4,dpkts:2,sbytes:100,dbytes:20,rate:60}});
function snapshot(rows,epoch='server-a') {
  const attacks=rows.filter(row => row.is_attack).length;
  return {stream_id:epoch,revision:rows.length,server_time:now/1000,total:rows.length,attacks,normal:rows.length-attacks,
    class_totals:{Normal:rows.length-attacks,DoS:attacks},detections:rows,
    sensors:[{sensor_id:'ddp-node-1',status:'running',source:'csv_replay',accepted:rows.length,attacks,
      last_seen:new Date(now).toISOString(),last_seen_unix:now/1000,error:''}]};
}
(async () => {
  await tick();
  assert.equal(Source.instances.length,1);
  const source=Source.instances[0]; assert.equal(source.url,'/api/stream');
  source.emit('snapshot',snapshot([]));
  assert.equal(elements.total.textContent,'0');
  const normal=flow('one'),attack=flow('two',true);
  source.emit('snapshot',snapshot([normal]));
  assert.equal(elements.total.textContent,'1'); assert.match(elements.result.textContent,/Normal/);
  source.emit('snapshot',snapshot([attack,normal]));
  assert.equal(elements.total.textContent,'2'); assert.equal(elements.attacks.textContent,'1');
  assert.match(elements.result.textContent,/DoS/); assert.match(elements['received-input'].textContent,/"spkts": 4/);
  assert.equal(elements.alerts.children.length,1); assert.match(elements['flow-source'].textContent,/csv-two/);
  elements.history.children[1].onclick();
  assert.match(elements['flow-source'].textContent,/csv-one/);
  const next=flow('three',true);
  source.emit('snapshot',snapshot([next,attack,normal]));
  assert.equal(elements.total.textContent,'3'); assert.match(elements['flow-source'].textContent,/csv-one/);
  elements.follow.onclick(); assert.match(elements['flow-source'].textContent,/csv-three/);
  source.onerror(); assert.match(elements['connection-text'].textContent,/Mất kết nối/);
  source.emit('snapshot',snapshot([next,attack,normal]));
  assert.equal(elements.total.textContent,'3'); assert.match(elements['connection-text'].textContent,/LIVE/);
  source.emit('snapshot',snapshot([],'server-restarted'));
  assert.equal(elements.total.textContent,'0'); assert.equal(elements.attacks.textContent,'0');
  assert.match(elements.result.textContent,/Chưa có flow/); assert.equal(elements['feature-summary'].children.length,0);
  now+=17000; intervals[0](); assert.equal(source.closed,true); assert.equal(timers.length,1);
  timers[0].callback(); assert.equal(Source.instances.length,2);
  const reconnected=Source.instances[1]; reconnected.emit('snapshot',snapshot([normal],'server-restarted'));
  assert.equal(elements.total.textContent,'1'); assert.match(elements.result.textContent,/Normal/);
  reconnected.emit('heartbeat',{server_time:now/1000});
  handlers.beforeunload(); assert.equal(reconnected.closed,true);
  console.log('Dashboard smoke OK: live updates, alerts, pinned input, reconnect, restart reset, watchdog.');
})().catch(error => {console.error(error);process.exitCode=1;});
