// Orthographic projection of a rigid pontoon. Positive X is forward, Y starboard.
const line = (a,b,stroke='#314254',width=1) =>
  `<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="${stroke}" stroke-width="${width}"/>`;
const label = (x,y,s,fill='#a7bed4') =>
  `<text x="${x}" y="${y}" fill="${fill}" font-family="monospace" font-size="15">${s}</text>`;
const face = (points,color,stroke='none') =>
  `<polygon points="${points.join(' ')}" fill="${color}" stroke="${stroke}"/>`;

export function render(svg, c, state, plan, exaggerate) {
  const d=state.corner_m;
  const tilt=exaggerate&&!plan ? 2 : 1;
  const slopeX=(d[0]-d[2])/72, slopeY=(d[1]-d[0])/28;
  const project=(x,y,z)=>plan ? [400+8*x,180+8*y] :
    [400+7.6*x-4.6*y,192+1.55*x+3.2*y-7*z];
  const p=(x,y,z)=>project(x,y,z-state.draft_m-tilt*(slopeX*x+slopeY*y));
  let out='';
  for(let i=-11;i<=11;i++) {
    out+=line(project(i*6,-90,0),project(i*6,90,0),'#1b3b4c');
    out+=line(project(-90,i*6,0),project(90,i*6,0),'#1b3b4c');
  }
  for(let i=0;i<130;i++){
    const x=(i*193)%800,y=(i*i*47+53*i)%350;
    out+=line([x,y],[x+3+i%12,y],'#34576c');
  }
  function solid(polygon, bottom, top, roof, side, end) {
    const upper=polygon.map(([x,y])=>p(x,y,top));
    const lower=polygon.map(([x,y])=>p(x,y,bottom));
    if(!plan) polygon.forEach(([x,y],i)=>{
      const j=(i+1)%polygon.length;
      const dx=polygon[j][0]-x,dy=polygon[j][1]-y;
      if(4.6*dy-7.6*dx>0)
        out+=face([lower[i],lower[j],upper[j],upper[i]],dy>0?end:side);
    });
    out+=face(upper,roof,'#294359');
  }
  function box(x,y,l,b,z,h,...colors) {
    solid([[x-l/2,y-b/2],[x+l/2,y-b/2],[x+l/2,y+b/2],[x-l/2,y+b/2]],z,z+h,...colors);
  }
  box(0,0,72,28,0,6,'#617f91','#24425b','#37576e');
  // Clip submerged side panels against the horizontal water surface.
  if(!plan) {
    for(const [a,b] of [[[36,-14],[36,14]],[[36,14],[-36,14]]]){
      out+=face([p(...a,0),p(...b,0),project(...b,0),project(...a,0)],'#12658a');
      out+=line(project(...a,0),project(...b,0),'#77e5f3',2);
    }
  }
  for(let x=-34;x<=34;x+=2) out+=line(p(x,-12,6),p(x,12,6),'#455f72');
  for(let y of [-10,10]) out+=line(p(-35,y,6),p(35,y,6),'#ffc164',2);
  for(let x=-30;x<=30;x+=5) box(x,0,1,15,6,.6,'#a3b5bb','#374e60','#5c7281');
  function wing(y) {
    box(0,y,72,2,6,3,'#bbcbd1','#38556b','#67839a');
    for(let x=-34;x<36;x+=4) box(x,y,1,2,9,.45,'#ffbe58','#ac7135','#996033');
    for(let x of [-24,24]){
      const i=(x<0?2:0)+(y>0?1:0);
      box(x,y,17,1.8,9,.6,'#142f45','#112c40','#30495a');
      const length=state.tanks[i]/600*16;
      if(length>0) box(x-8+length/2,y,length,1.4,9.6,.15,'#60f5d4','#37a693','#4fcbaf');
    }
  }
  wing(-13);
  if(c.vessel_t>0) {
    const X=c.forward_m,Y=c.starboard_m;
    const hull=[[-22,-5],[13,-5],[19,-3],[22,0],[19,3],[13,5],[-22,5]]
      .map(([x,y])=>[x+X,y+Y]);
    solid(hull,6.6,8,'#a44b30','#c74726','#fa7240');
    solid(hull,8,11,'#d6e2e4','#132c41','#21435c');
    const deck=(x,y,...args)=>box(X+x,Y+y,...args);
    for(let x of [-3,4,11]){
      for(let y of [-2,2]) {
        deck(x,y,6.6,3.6,11,2.5,y<0?'#ffd082':'#ff9654',y<0?'#ce883c':'#cc572e','#ed7540');
        for(let k=-2;k<=2;k++) out+=line(p(X+x+k,Y+y-1.6,13.5),p(X+x+k,Y+y+1.6,13.5),'#ba6239');
      }
    }
    deck(-13,0,8,8,11,4,'#f4fbff','#abc2cd','#d8e9ef');
    deck(-13,0,8.6,9,15,1.6,'#def5ff','#214861','#276583');
    deck(-13,0,9,9.4,16.6,.5,'#fff','#dce5e4','#b3c3c6');
    deck(-16,0,.5,.5,17,4,'white','white','white');
    deck(-16,0,.5,3,20,.3,'white','white','white');
    deck(-19,0,2,3,11,6,'#162d43','#ff7445','#c94b24');
  }
  wing(13);
  const tags=plan?[[620,40],[620,335],[90,40],[90,335]]:[[668,105],[585,338],[62,34],[28,212]];
  [[36,-14],[36,14],[-36,-14],[-36,14]].forEach(([x,y],i)=>{
    const [a,b]=tags[i],point=p(x,y,9);
    out+=line(point,[a+42,b-6],'#9bd7dc');
    out+=`<circle cx="${point[0]}" cy="${point[1]}" r="4" fill="#63ebce"/>
      <rect x="${a-7}" y="${b-18}" width="102" height="26" rx="5" fill="#081725"/>`;
    out+=label(a,b,['FP','FS','AP','AS'][i]+' '+d[i].toFixed(2),d[i]>=6?'#ffa572':'#b1fff0');
  });
  out+=label(665,22,'FWD →','#acc7d5');
  svg.innerHTML=out;
}
export function plot(svg, rows) {
  const range = rows.flatMap(r=>[r.corner_m[0],r.gauge_m??r.corner_m[0]]);
  const low=Math.min(...range)-.08, high=Math.max(...range)+.08;
  const last=rows.slice(-1)[0].timestamp;
  const x=r=>790-725*(last-r.timestamp)/30;
  const y=v=>115-95*(v-low)/(high-low);
  let out='';
  for(let i=0;i<=3;i++){
    const v=low+(high-low)*i/3;
    out+=line([65,y(v)],[790,y(v)])+label(0,y(v)+5,v.toFixed(2));
  }
  for(const [key,c] of [['model','#63ebce'],['gauge_m','#ffb45e']]){
    if(rows.slice(-1)[0][key]===null) continue;
    const points=rows.filter(r=>r[key]!==null).map(r=>[x(r),y(r[key])]);
    out+=`<polyline points="${points.join(' ')}" stroke="${c}" stroke-width="2.6" fill="none"/>
      <circle cx="790" cy="${points.slice(-1)[0][1]}" r="4" fill="${c}"/>`;
  }
  svg.innerHTML=out;
}
