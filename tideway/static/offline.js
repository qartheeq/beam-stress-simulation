// Browser-only implementation for the downloadable edition. See test_parity.mjs.
const corners=[[1,-1],[1,1],[-1,-1],[-1,1]];
const sum = values=>values.reduce((a,b)=>a+b,0);

function allocate(c){
  const mean=sum(c.tanks)/4;
  function candidate(f){
    const b=corners.map(([x,y])=>mean-f*c.vessel_t*(x*c.forward_m/96+y*c.starboard_m/40));
    const lo=Math.max(-b[0],b[1]-600,b[2]-600,-b[3]);
    const hi=Math.min(600-b[0],b[1],b[2],600-b[3]);
    if(lo>hi) return null;
    const z=Math.min(hi,Math.max(lo,0));
    return b.map((t,i)=>Math.max(0,Math.min(600,t+[z,-z,-z,z][i])));
  }
  if(candidate(1)) return [candidate(1),1];
  let a=0,b=1;
  for(let i=0;i<45;i++){
    const mid=(a+b)/2;
    if(candidate(mid)) a=mid;
    else b=mid;
  }
  return [candidate(a),a];
}

export function localFrame(c,elapsed,[target,fraction]){
  const progress=c.mode==='balance'?Math.min(1,elapsed/6):0;
  const tanks=c.tanks.map((t,i)=>t+(target[i]-t)*progress);
  const mass_t=3500+c.vessel_t+sum(tanks);
  const volume=mass_t/c.density;
  const draft_m=volume/(72*28);
  const kg=(10500+c.vessel_t*9+sum(tanks)*1.5)/mass_t;
  function slope(axis,offset,arm,dimension){
    const moment=c.vessel_t*offset+sum(tanks.map((t,i)=>arm*t*corners[i][axis]));
    return moment/(mass_t*(draft_m/2+dimension**2/(12*draft_m)-kg));
  }
  const sx=slope(0,c.forward_m,24,72),sy=slope(1,c.starboard_m,10,28);
  const corner_m=corners.map(([x,y])=>draft_m+36*x*sx+14*y*sy);
  const freeboard_m=6-Math.max(...corner_m);
  const warnings=[];
  if(freeboard_m<=0) warnings.push('Deck edge immersed');
  if(Math.min(...corner_m)<=0) warnings.push('Bottom emerged');
  if(Math.max(Math.abs(sx),Math.abs(sy))>.087) warnings.push('Small-angle limit exceeded');
  const residual_m=(c.mode==='drift'?.35*Math.min(1,elapsed/10):0)+.015*Math.sin(elapsed*2.2);
  return {tanks,mass_t,draft_m,corner_m,freeboard_m,warnings,fraction,progress,
    heel_deg:Math.atan(sy)*180/Math.PI,trim_deg:Math.atan(sx)*180/Math.PI,
    residual_m,gauge_m:corner_m[0]+residual_m,status:'Offline · synthetic gauge',timestamp:Date.now()/1000};
}

export class LocalStream {
  constructor(){queueMicrotask(()=>this.onopen());}
  send(json){
    const c=JSON.parse(json), start=performance.now(), plan=allocate(c);
    const tick=()=>this.onmessage({data:JSON.stringify(localFrame(c,(performance.now()-start)/1000,plan))});
    tick();
    this.timer=setInterval(tick,125);
  }
  close(){clearInterval(this.timer);}
}
export {allocate};
