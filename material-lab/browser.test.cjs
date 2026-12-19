'use strict';
// Optional real-browser checks using Chrome's built-in headless DOM dump.
// The temporary profile keeps the saved-test fixture out of personal storage.
const test = require('node:test');
const assert = require('node:assert/strict');
const { mkdtempSync, readFileSync, writeFileSync, rmSync } = require('node:fs');
const { spawnSync } = require('node:child_process');
const { tmpdir } = require('node:os');
const { pathToFileURL } = require('node:url');
const { join } = require('node:path');

function verifyApp(){
  const doc=document.getElementById('sample').contentDocument;
  const el=id=>doc.getElementById(id);
  const check=(expr,msg)=>{if(!expr)throw Error(msg);};
  try {
    check(el('peak').textContent==='262.8','default stress');
    check(el('comparison').rows.length===5,'comparison rows');
    check(doc.documentElement.scrollWidth<=doc.documentElement.clientWidth+1,'page overflow');
    check(el('plot').clientWidth>=280 && el('plot').clientHeight>=300,'plate viewport');
    check(el('field').getBoundingClientRect().right<=el('mesh').getBoundingClientRect().left,'toolbar overlaps');
    doc.querySelector('[data-cut="1"]').click();
    check(el('peak').textContent==='146.2','transverse clearance');
    doc.querySelector('[data-cut="2"]').click();
    check(el('grade').textContent==='Yield exceeded','yield crossing');
    el('comparison').rows[3].querySelector('button').click();
    check(el('grade').textContent==='Below yield','change alloy');
    el('save').click();el('savedTab').click();
    check(el('history').rows.length===1,'save case');
    el('history').querySelector('button').click();
    check(!el('studio').hidden && el('metal').value==='3','reopen');
    el('jump').click();
    check(el('percent').textContent==='100.0','first yield');
    el('demo').click();
    check(!el('story').hidden,'demo');
    el('endShow').click();
    el('reset').click();
    check(el('peak').textContent==='262.8','reset');
    document.title='PASS';
  } catch(error) {document.title='FAIL '+error.message;}
}

const html = readFileSync(join(__dirname, 'Strain-Studio.html'), 'utf8');
const escaped = html.replaceAll('&', '&amp;').replaceAll('"', '&quot;');
for (const width of [1360, 390]) {
  test('Offline controls at ' + width + 'px', {skip: !process.env.CHROME}, () => {
    const dir = mkdtempSync(join(tmpdir(), 'strain-check-'));
    try {
      const path = join(dir, 'fixture.html');
      writeFileSync(path, '<!doctype html><title>Loading</title><iframe width="' + width +
        '" height="900" id="sample" srcdoc="' + escaped + '"></iframe>' +
        '<script>window.onload = ' + verifyApp.toString() + '</script>');
      const run = spawnSync(process.env.CHROME, [
        '--headless', '--disable-gpu', '--disable-background-networking',
        '--user-data-dir=' + join(dir, 'profile'), '--dump-dom', pathToFileURL(path).href
      ], {encoding:'utf8', timeout:55000, maxBuffer:2*1024*1024});
      if (run.error) throw run.error;
      assert.equal(run.status, 0, run.stderr.slice(-500));
      const title = run.stdout.match(/<title>([^<]*)<\/title>/);
      assert.equal(title?.[1], 'PASS');
    } finally {
      rmSync(dir, {recursive:true, force:true, maxRetries:3});
    }
  });
}
