'use strict';
const test = require('node:test');
const { readFileSync } = require('node:fs');
const html = readFileSync(__dirname + '/Strain-Studio.html', 'utf8');
const source = id => html.split('<script id="' + id + '">')[1].split('</script>')[0];
// Exercise the very scripts that ship in the offline file.
const { Lab, Surface } = Function(source('engine') + source('renderer') + '\nreturn { Lab, Surface };')();
new Function(source('app')); // parse the browser controller as well
(function testLab(Lab,Surface,test){
  const {mesh,loads,response,metrics,metals,scale}=Lab;
  const close=(x,y,tol=1e-7)=>{if(!(Math.abs(x-y)<=tol)) throw Error(`${x} differs from ${y} by more than ${tol}`);};
  const ok=(cond,msg)=>{if(!cond)throw Error(msg);};
  const solid=mesh(0),plate=mesh(36);
  const field=response(plate,.33,0);
  test('All edge load cases balance force and torque',()=>{
    for(const m of [solid,plate])for(const mode of [0,1,2,3]){
      const f=loads(m,mode);
      let X=0,Y=0,M=0,right=0;
      for(let i=0;i<m.x.length;i++){
        const a=f[2*i],b=f[2*i+1];X+=a;Y+=b;
        M+=m.x[i]*b-m.y[i]*a;
        if(Math.abs(m.x[i]-80)<1e-8)right+=m.y[i]*a;
      }
      close(X,0);close(Y,0);close(M,0);
      if(mode===2)close(right,80**2/6);
    }
  });
  test('Constant tensile stress and Poisson contraction throughout a solid plate',()=>{
    const f=response(solid,.33,0);
    for(let i=0;i<solid.x.length;i++){
      close(f.sx[i],1);close(f.sy[i],0);close(f.tau[i],0);
      close(f.u[2*i],solid.x[i]);close(f.u[2*i+1],-.33*solid.y[i]);
    }
  });
  test('Pure shear and equal biaxial stress match analytical von Mises fields',()=>{
    for(const mode of [1,3]){
      const f=response(solid,.26,mode);
      for(let i=0;i<solid.x.length;i++){
        close(f.vm[i],mode===1?Math.sqrt(3):1);
        close(f.tau[i],mode===1?1:0);
        close(f.sx[i],mode===1?0:1);close(f.sx[i],f.sy[i]);
      }
    }
  });
  test('In-plane bending matches the rectangular section modulus and neutral axis',()=>{
    const f=response(solid,.33,2),m=metrics(f,metals[0],2,640,8);
    close(m.peak,75,.5);
    for(let i=0;i<solid.y.length;i++) if(!solid.y[i])close(f.sx[i],0,1e-6);
  });
  test('Small hole tends toward the Kirsch wide-plate limit with refinement',()=>{
    const coarse=response(mesh(4,0,12),.33,0).peak;
    const fine=response(mesh(4,0,24),.33,0).peak;
    close(fine,3,.07);
    ok(Math.abs(fine-3)<Math.abs(coarse-3),'expected decreasing benchmark error');
  });
  test('Finite plate peak occurs at a transverse rim, remains close on refinement',()=>{
    close(plate.x[field.hot],0);close(Math.abs(plate.y[field.hot]),18);
    close(field.peak,4,.08);close(field.peak,response(mesh(36,0,26),.33,0).peak,.06);
  });
  test('Load, stiffness and thickness scale independently',()=>{
    const compute=(l,t=8,metal=metals[0])=>metrics(field,metal,0,l,t);
    const ref=compute(42);
    close(ref.nominal,65.625);close(compute(0).movement,0);close(compute(0).peak,0);
    close(compute(84).peak,2*ref.peak);close(compute(42,4).movement,2*ref.movement);
    close(compute(42,4).mass,ref.mass/2);close(compute(42,4).first,ref.first/2);
    close(compute(42,8,metals[3]).movement,ref.movement*68.9/71.7);
    close(compute(42,8,metals[3]).peak,ref.peak);
  });
  test('First yield is reversible for all load units and materials',()=>{
    for(const mode of [0,1,2,3]) for(const metal of metals){
      const f=response(mesh(20,0,8),metal.nu,mode);
      const m=metrics(f,metal,mode,0,12);
      close(metrics(f,metal,mode,m.first,12).ratio,1);
      ok(m.first>0&&m.first<(mode===2?16000:1000),'first yield outside sweep');
    }
    close(scale(2,8)*560,scale(0,8)*42);
  });
  test('Rotating an equal-area opening crosses yield without changing mass',()=>{
    const calc=(cut,metal)=>metrics(response(mesh(36,cut),metal.nu,0),metal,0,42,8);
    const a=calc(1,metals[0]),b=calc(2,metals[0]),c=calc(2,metals[3]);
    close(a.mass,b.mass);close(b.peak,c.peak);
    ok(a.ratio<1 && b.ratio>1 && c.ratio<1,'unexpected regime');
    close(a.peak,146,1);close(b.peak,398,1);
  });
  test('Supported extreme meshes remain finite for all loads',()=>{
    for(const cut of [0,1,2]) for(const diameter of [2,48]){
      const m=mesh(diameter,cut,12);
      for(const mode of [0,1,2,3]){
        const f=response(m,.342,mode);
        ok(f.peak>0 && f.vm.every(Number.isFinite) && f.u.every(Number.isFinite),'invalid response');
      }
    }
  });
  test('Top view has a real opening, a pickable surface and a correct color scale',()=>{
    const r={mat:0,mode:0,t:8},m=metrics(field,metals[0],0,42,8);
    const view={yaw:0,pitch:Math.PI/2,zoom:1,amp:1,mesh:false,displacement:false};
    const buffer=new Uint8ClampedArray(400*240*4);
    const {pick,arrows}=Surface.raster(field,m,r,400,240,view,buffer);
    close(pick[118*400+200],-1);close(arrows.length,6);
    ok(pick[118*400+310]>=0,'missing surface');
    ok(buffer.some((n,i)=>i%4===0&&n>210),'missing high-stress area');
  });
  test('Mesh guards reject invalid geometry, thickness and nonfinite load',()=>{
    for(const bad of [()=>mesh(-5),()=>mesh(50),()=>mesh(3,9),()=>mesh(3,0,7),
      ()=>metrics(field,metals[0],0,42,0),()=>metrics(field,metals[0],0,NaN,8)]){
      let rejected=false;
      try{bad();}catch(error){rejected=error instanceof RangeError;}
      ok(rejected,'expected RangeError');
    }
  });
})(Lab, Surface, test);
