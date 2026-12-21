import {render, plot} from './plot.js';

const $ = id=>document.getElementById(id);
const presets=[[1800,6,3,300],[2400,-5,-3,320],[2000,8,3,40],[0,0,0,200]];
const labels=['Vessel mass','Forward offset','Starboard offset','Forward port','Forward starboard','Aft port','Aft starboard'];
const limits=[[0,2600,50],[-10,10,.5],[-4,4,.5],...Array(4).fill([0,600,'any'])];
const sliders=labels.map((name,i)=>{
  const [min,max,step]=limits[i];
  const label=document.createElement('label');
  label.innerHTML=`${name}<output></output><input aria-label="${name}" type="range" min="${min}" max="${max}" step="${step}">`;
  $(i<3?'ranges':'tanks').append(label);
  return label.querySelector('input');
});
function updateLabels(){
  sliders.forEach((s,i)=>{
    s.previousElementSibling.value=Number(s.value).toFixed(i===0?0:1)+(i===1||i===2?' m':' t');
  });
  $('sum').textContent=sliders.slice(3).reduce((v,s)=>v+Number(s.value),0).toFixed(0)+' t total';
}
let socket,config,last,plan=false,rows=[],timer,active=false;
function preset(){
  const [mass,x,y,t]=$('scenario').selectedIndex<4?presets[$('scenario').selectedIndex]:presets[0];
  sliders.forEach((s,i)=>s.value=[mass,x,y,t,t,t,t][i]);
  connect();
}
function draw(){
  if(last) render($('dock'),config,last,plan,$('tilt').checked);
}
function lock(busy){
  active=busy;
  [...$('controls').elements,$('mode'),$('balance')].forEach(e=>e.disabled=busy);
  $('balance').textContent=busy?'Levelling…':'Auto-level';
  if(!busy) $('balance').disabled=$('mode').value==='external';
}
function connect(auto=false){
  clearTimeout(timer);
  if(socket) socket.close();
  const [vessel_t,forward_m,starboard_m,...tanks]=sliders.map(s=>+s.value);
  config={vessel_t,forward_m,starboard_m,tanks,density:+$('density').value,mode:auto?'balance':$('mode').value};
  if(auto) $('mode').value='demo';
  lock(auto);
  rows=[];
  last=null;
  updateLabels();
  $('export').disabled=true;
  $('status').textContent='Connecting…';
  const ws=socket=new WebSocket((location.protocol==='https:'?'wss://':'ws://')+location.host+'/stream');
  ws.onopen=()=>{if(ws===socket) ws.send(JSON.stringify(config));};
  ws.onclose=e=>{
    if(ws!==socket) return;
    lock(false);
    $('status').textContent=e.code===1008?'Invalid inputs':'Disconnected · retrying';
    if(e.code!==1008) timer=setTimeout(()=>connect(),2500);
  };
  ws.onmessage=e=>{
    if(ws!==socket) return;
    const r=last=JSON.parse(e.data);
    r.model=r.corner_m[0];
    if(active){
      r.tanks.forEach((t,i)=>sliders[i+3].value=t);
      updateLabels();
      if(r.progress===1){
        lock(false);
        $('scenario').selectedIndex=4;
      }
    }
    $('status').textContent=active?'Transferring ballast':r.warnings.length?'Outside model range':
      Math.max(Math.abs(r.heel_deg),Math.abs(r.trim_deg))<.01?'Level':'Inclined';
    const notices=r.warnings.slice();
    if(r.fraction<.99999) notices.push('Tank limits prevent full levelling');
    if(Math.abs(r.residual_m)>.1) notices.push('Gauge differs by over 10 cm');
    $('annotation').textContent=notices.join(' · ');
    $('source').textContent=r.status;
    $('predicted').textContent='● Model '+r.model.toFixed(3)+' m';
    $('observed').textContent=r.gauge_m===null?'No reading':'● Gauge '+r.gauge_m.toFixed(3)+' m';
    $('error').textContent=r.residual_m===null?'':'Δ '+(r.residual_m*100).toFixed(1)+' cm';
    for(const [id,value,unit] of [['draft',r.draft_m,'m'],['heel',r.heel_deg,'°'],['trim',r.trim_deg,'°'],['free',r.freeboard_m,'m']]){
      $(id).innerHTML=Number(value.toFixed(2)).toFixed(2)+' <span>'+unit+'</span>';
    }
    if(rows.slice(-1)[0]?.timestamp!==r.timestamp) rows.push(r);
    rows=rows.filter(row=>row.timestamp>=r.timestamp-30).slice(-245);
    $('export').disabled=false;
    draw();
    plot($('chart'),rows);
  };
}
$('controls').onreset=()=>setTimeout(preset,0);
$('scenario').onchange=preset;
$('density').onchange=$('mode').onchange=()=>connect();
sliders.forEach(s=>s.oninput=()=>{
  $('scenario').selectedIndex=4;
  updateLabels();
  clearTimeout(timer);
  timer=setTimeout(()=>connect(),90);
});
$('balance').onclick=()=>connect(true);
$('tilt').onchange=draw;
$('view').onclick=()=>{
  plan=!plan;
  $('view').textContent=plan?'3D view':'Plan view';
  $('tilt').disabled=plan;
  draw();
};
$('export').onclick=()=>{
  const lines=['unix_s,mode,vessel_t,forward_m,starboard_m,density_t_m3,fp_t,fs_t,ap_t,as_t,fp_m,fs_m,ap_m,as_m,heel_deg,trim_deg,min_freeboard_m,gauge_m,residual_m'];
  for(const r of rows) lines.push([r.timestamp,config.mode,config.vessel_t,config.forward_m,config.starboard_m,config.density,...r.tanks,...r.corner_m,r.heel_deg,r.trim_deg,r.freeboard_m,r.gauge_m,r.residual_m].join(','));
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([lines.join('\n')],{type:'text/csv'}));
  a.download='tideway.csv';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
preset();
