// Deterministic interleaving of a stale GET with a faster action and the next poll.
// Runs the shipped script with no sockets or playback.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const html = fs.readFileSync(path.join(__dirname, '../desk/panel.html'), 'utf8');
const source = html.match(/<script[^>]*>([\s\S]*?)<\/script>/)[1];
const dom = new Map();
const document = {
  hidden: false, addEventListener() {},
  getElementById(id) {
    if (!dom.has(id)) dom.set(id, { value:'hello', addEventListener() {} });
    return dom.get(id);
  },
};
const timers = new Map();
const responses = [];
let sequence = 0;
const ctx = vm.createContext({
  document, AbortController,
  setTimeout(fn, ms) { const key = ++sequence; timers.set(key, {fn,ms}); return key; },
  clearTimeout(key) { timers.delete(key); },
  fetch(url, options) { return new Promise(resolve => responses.push({url,options,resolve})); },
});
const run = code => vm.runInContext(code, ctx);
const tick = () => new Promise(resolve => setImmediate(resolve));
async function respond(index, url, playback) {
  assert.equal(responses[index].url,'/api/'+url);
  responses[index].resolve({ ok:true, headers:{get:()=> 'local-fixture'},
    json:async()=>({settings:{voice:'alba',volume:4,chirp_volume:4,speed:100},voices:[],revision:'first',playback}) });
  await tick();
}
function fire(ms) {
  const job = [...timers].find(([,job])=>job.ms===ms);
  assert.ok(job,`No pending ${ms}ms refresh; controls stuck in ${run('data.playback')}`);
  timers.delete(job[0]);job[1].fn();
}
(async () => {
  run(source);
  run('update=()=>{}; addVoices=()=>{}'); // rendering is independent of the scheduler
  await respond(0,'state','idle');
  fire(12000); // in-flight idle read
  run("void act('test')");
  await respond(2,'test','playing');
  fire(300); // previous read still waiting
  await respond(1,'state','idle');
  assert.equal(run('data.playback'),'playing','stale read overwrote the action');
  fire(300);
  await respond(3,'state','complete');
  assert.equal(run('busy()'),false);
  assert.equal(run('notice'),'Test finished on the Dell.');
  assert.equal(timers.size,1);
  assert.equal(responses.filter(r=>r.url==='/api/test').length,1);
  run("edit('chirp_volume',7)");
  assert.equal(run('changed()'),true);
  assert.equal(run('draft.volume'),4);
  run("$('testChirp').onclick()");
  const request = JSON.parse(responses[4].options.body);
  assert.equal(request.sample,'chirp');
  assert.equal(request.settings.chirp_volume,7);
  assert.equal(request.settings.volume,4);
  await respond(4,'test','complete'); // short chirps may finish before the first poll
  assert.equal(run('notice'),'Chirp finished on the Dell.');
  assert.equal(run('draft.chirp_volume'),7);
  assert.equal(run('data.settings.chirp_volume'),4);
  assert.equal(run('changed()'),true);
  run("edit('volume',5)");
  assert.equal(run('draft.chirp_volume'),7);
  run("edit('chirp_volume',16);$('testChirp').onclick()");
  assert.equal(responses.length,5,'loud chirp bypassed confirmation');
  run("$('approveChirp').checked=true;$('testChirp').onclick()");
  assert.equal(JSON.parse(responses[5].options.body).confirmChirpVolume,16);
  await respond(5,'test','failed');
  assert.equal(run('error'),true);
  run("edit('chirp_volume',17)");
  assert.equal(run("$('approveChirp').checked"),false);
  console.log('Panel resumed polling after delayed state; only one test request.');
})().catch(e => {console.error(e);process.exitCode=1;});
