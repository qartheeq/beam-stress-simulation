// Compare the actual downloadable model against the Python service.
import {execFileSync} from 'node:child_process';
import assert from 'node:assert/strict';
import {allocate,localFrame} from './static/offline.js';
const cases=JSON.parse(execFileSync('python',['-c',`
import json, random
from tideway.app import Stream, frame, balance
rng=random.Random(7)
rows=[]
for i in range(80):
    c=Stream(mode=['demo','balance','drift','balance'][i%4],
             vessel_t=rng.uniform(0,2600), forward_m=rng.uniform(-10,10),
             starboard_m=rng.uniform(-4,4), density=rng.uniform(1,1.03),
             tanks=[rng.uniform(0,600) for _ in range(4)])
    rows.append([c.model_dump(), i%11, frame(c,i%11,balance(c))])
print(json.dumps(rows))
`]));
for(const [c,t,expected] of cases){
  const actual=localFrame(c,t,allocate(c));
  for(const [key,value] of Object.entries(expected)){
    if(['status','timestamp'].includes(key)) continue;
    if(key==='warnings') assert.deepEqual(actual[key],value);
    else [value].flat().forEach((x,i)=>assert.ok(Math.abs([actual[key]].flat()[i]-x)<1e-8,key));
  }
}
console.log(cases.length+' parity checks passed');
