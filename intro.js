'use strict';
const mint='#61f2d2', blue='#83bdff', amber='#ffb277', light='#ecf6ff', slate='#99b0c6';
const clamp=(x,a=0,b=1)=>Math.max(a,Math.min(b,x));
const ease=t=>{t=clamp(t);return t*t*(3-2*t)};
const mix=(a,b,t)=>a+(b-a)*t;
const face='system-ui,"Noto Sans CJK SC","Microsoft YaHei",sans-serif';
const mono='Consolas,monospace';
const rgba=(v,alpha)=>v+Math.round(clamp(alpha)*255).toString(16).padStart(2,'0');
function textAt(c,s,x,y,size=13,color=light,align='center',font=face,bold=500){
  c.font=bold+' '+size+'px '+font;c.fillStyle=color;c.textAlign=align;c.textBaseline='middle';c.fillText(s,x,y);
}
function stroke(c,x,y,a,b,color,w=1){
  c.strokeStyle=color;c.lineWidth=w;c.beginPath();c.moveTo(x,y);c.lineTo(a,b);c.stroke();
}
function dot(c,x,y,r,color){
  c.fillStyle=color;c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fill();
}
function glow(c,x,y,size,color,amount=1){
  const g=c.createRadialGradient(x,y,0,x,y,size);
  g.addColorStop(0,rgba(color,amount));g.addColorStop(1,rgba(color,0));
  c.fillStyle=g;c.fillRect(x-size,y-size,size*2,size*2);
}
function tile(c,x,y,w,h,color,r=3){
  if(w<=0||h<=0)return;
  c.fillStyle=color;c.beginPath();c.roundRect(x,y,w,h,Math.min(r,w/2,h/2));c.fill();
}
function shade(v,f=1){
  return 'rgb('+[12+85*v,32+211*v,49+164*v].map(x=>Math.round(x*f)).join(',')+')';
}
function matrix(c,p,x,y,side,numbers=false){
  const s=side/8;
  p.forEach((v,k)=>{
    const cx=x+k%8*s,cy=y+(k>>3)*s;
    tile(c,cx+s*.035,cy+s*.035,s*.93,s*.93,shade(v/16),s*.09);
    if(numbers)textAt(c,v,cx+s*.5,cy+s*.5,s*.36,v>7?'#061e22':v?'#eeffff':'#638396','center',mono);
  });
}
// Orthographic projection of all 64 columns. Sort back-to-front in camera coordinates.
function heightField(c,p,x,y,unit,spin,tilt=.84,rise=1){
  const co=Math.cos(spin),sn=Math.sin(spin),ca=Math.cos(tilt),sa=Math.sin(tilt);
  const depth=(u,v)=>sn*u+co*v;
  const proj=(u,v,h)=>[x+(u*co-v*sn)*unit,y+(depth(u,v)*ca-h*sa)*unit];
  function faceOf(points,color){
    c.beginPath();points.forEach((q,i)=>i?c.lineTo(...q):c.moveTo(...q));c.closePath();
    c.fillStyle=color;c.fill();c.strokeStyle='#06162388';c.lineWidth=.6;c.stroke();
  }
  const centers=p.map((v,i)=>({u:i%8-3.5,z:(i>>3)-3.5,v:v/16}));
  centers.sort((a,b)=>depth(a.u,a.z)-depth(b.u,b.z));
  for(const {u,z,v} of centers){
    const h=(.08+v*4.25)*rise;
    const points=[[-.46,-.46],[.46,-.46],[.46,.46],[-.46,.46]];
    const top=points.map(([a,b])=>proj(u+a,z+b,h)),low=points.map(([a,b])=>proj(u+a,z+b,0));
    for(let j=0;j<4;j++){
      const k=(j+1)%4;
      if(depth(points[j][0]+points[k][0],points[j][1]+points[k][1])>0)
        faceOf([low[j],low[k],top[k],top[j]],shade(v,j%2?.48:.71));
    }
    faceOf(top,shade(v));
  }
}
function nodes(net,w,h){
  return net.activations.map((row,i)=>{
    const xmax=Math.max(1e-10,...row),spacing=(h-68)/Math.max(1,row.length-1);
    return row.map((v,k)=>({
      x:[.104,.37,.64,.84][i]*w, y:36+spacing*k,
      r:i===0?Math.min(3,spacing*.4):Math.min([3,5,6,8][i],spacing*.38),
      k,layer:i,v,level:i===1||i===2?v/xmax:v
    }));
  });
}
function drawNetwork(c,net,w,h,phase=4,selected=null,vector=null){
  const pts=nodes(net,w,h), tones=[mint,blue,'#ba98ff',mint];
  if(vector)pts[0].forEach((n,k)=>{n.x=vector[k][0];n.y=vector[k][1]});
  let edges=[];
  // All units are present. Show three strongest incoming weights per destination for legibility.
  net.layers.forEach(({w:weights},i)=>{
    pts[i+1].forEach(n=>{
      const from=pts[i].slice().sort((a,b)=>Math.abs(weights[b.k][n.k])-Math.abs(weights[a.k][n.k]));
      const sel=selected&&selected[0]===i+1&&selected[1]===n.k;
      from.slice(0,sel?from.length:3).forEach(a=>edges.push({a,n,sel,weight:weights[a.k][n.k],i}));
    });
  });
  edges.forEach(({a,n,sel,weight,i})=>{
    const t=clamp(phase-i),v=(a.level+n.level)*.5;
    if(!t)return;
    const ink=sel?(weight>0?mint:amber):tones[i+1];
    stroke(c,a.x,a.y,n.x,n.y,rgba(ink,(sel?.46:.11+.35*v)*clamp(t*4)),sel?1.2:.8);
    if(t<1&&a.v>0){
      const pos=clamp((t-.11*(n.k%3))*1.32),x=mix(a.x,n.x,pos),y=mix(a.y,n.y,pos);
      glow(c,x,y,8,ink,.36);dot(c,x,y,1.9,rgba(ink,.58+.42*a.level));
    }
  });
  pts.forEach((layer,i)=>{
    const power=i?ease((phase-i+.28)*4):1;
    const title=['输入 64','ReLU 24','ReLU 16','输出 10'][i];
    textAt(c,title,layer[0].x,15,w<410?10:12,rgba(slate,i?clamp(phase-i+1):1),'center',mono);
    layer.forEach(n=>{
      if(i&&phase<i-1)return;
      const pred=i===3&&net.winner===n.k&&phase>=3;
      const intensity=power*n.level,ink=tones[i];
      if(pred||intensity>.55)glow(c,n.x,n.y,n.r*3,ink,pred?.65:intensity*.33);
      dot(c,n.x,n.y,n.r+.6,rgba(ink,.28+intensity*.72));
      dot(c,n.x,n.y,n.r*.85,intensity>.005?rgba(ink,.2+intensity*.8):'#122236');
      if(selected&&i===selected[0]&&n.k===selected[1]){
        c.lineWidth=1.6;c.strokeStyle='#fff';c.beginPath();c.arc(n.x,n.y,n.r+3,0,Math.PI*2);c.stroke();
      }
      if(i===3&&phase>2)textAt(c,n.k,n.x+n.r+8,n.y,pred?18:13,rgba(pred?mint:light,clamp((phase-2)*2)),'left',mono,pred?750:400);
    });
  });
  return pts;
}
const filmLength=15.4;
function sceneSource(model,engine){
  const raw=engine.image(model.start),net=engine.mlp(raw);
  let seed=216;
  function rand(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296}
  const pixels=[];
  raw.forEach((v,i)=>{for(let j=0;j<v;j++)pixels.push(i)});
  const stars=Array.from({length:3250},()=>{
    const index=pixels[Math.floor(rand()*pixels.length)],theta=rand()*Math.PI*2;
    return {index,theta,rx:rand()-.5,ry:rand()-.5,depth:rand(),delay:rand(),t:rand()*6.283,sz:rand()+.6};
  });
  return {stars,raw,net,id:model.start};
}
function logoPoint(t){
  return [Math.sin(2*t)*.36,Math.sin(t)*.58];
}
function drawFilm(c,w,h,sec,scene){
  const {raw,stars,net,id}=scene;
  const t=sec, m=Math.min(w*.9,h*.87),cx=w/2,cy=h*.47;
  const step=(start,duration)=>ease((t-start)/duration);
  c.save();c.fillStyle='#03070e';c.fillRect(0,0,w,h);
  glow(c,cx,cy,m*.85,'#15485b',.34);
  const ambient=1-step(11.8,1.8);
  for(let i=0;i<115;i++){
    const a=stars[i],x=((a.rx+.5)*w+t*(2+5*a.depth))%w,y=((a.ry+.5)*h+t*4)%h;
    if(i%2===0)textAt(c,(i>>1)%10,x,y,10+a.depth*14,rgba(blue,ambient*(.07+a.depth*.22)),'center',mono);
    else dot(c,x,y,a.sz,rgba(mint,ambient*.27));
  }
  const size=m*.69, lineLength=Math.min(w*.85,h*1.3);
  const vec=raw.map((v,k)=>[cx+((k%32)-15.5)*lineLength/32,cy+((k>>5)-.5)*lineLength/26]);
  if(t<3.95){
    c.globalCompositeOperation='lighter';
    for(const a of stars){
      const i=a.index, q=step(.38+a.delay*.98,1.88), r=step(3.08,.85);
      const x=cx+mix(a.rx*w*1.24,((i%8-3.5)+a.rx*(1-r))*size/8,q)+Math.sin(t*2.1+a.theta)*m*.27*Math.sin(q*Math.PI);
      const y=cy+mix(a.ry*h*1.25,((i>>3)-3.5+a.ry*(1-r))*size/8,q)+Math.cos(t*1.9+a.theta)*m*.23*Math.sin(q*Math.PI);
      const s=(a.sz+.88*q)*clamp(m/590,.7,2);
      c.fillStyle=rgba(a.depth>.68?blue:mint,(.36+.6*a.depth)*(1-r)*(.85+.15*Math.sin(4*t+a.t)));
      c.fillRect(x,y,s,s);
      if(a.delay<.13)glow(c,x,y,5*s,mint,.26*(1-r));
    }
    c.globalCompositeOperation='source-over';
  }
  if(t>=3.05&&t<7.95){
    const turn=step(4.05,1.14)-step(5.85,.99), unfold=step(6.88,.84);
    if(t<6.88){
      c.globalAlpha=step(3.05,.72);
      heightField(c,raw,cx,cy+turn*m*.085,mix(size/8,m*.056,turn),turn*(.55+.62*step(4.7,1.6)),turn*.93,turn);
      c.globalAlpha=1;
    }else if(t<7.72){
      raw.forEach((v,k)=>{
        const side=mix(size/8*.92,lineLength/36,unfold);
        const x=mix(cx+(k%8-3.5)*size/8,vec[k][0],unfold);
        const y=mix(cy+((k>>3)-3.5)*size/8,vec[k][1],unfold);
        tile(c,x-side/2,y-side/2,side,side,shade(v/16),2);
      });
    }
    if(t>5&&t<5.98&&w>520)textAt(c,'z = 0 … 16',cx+m*.35,cy-m*.29,13,mint,'center',mono);
  }
  const nw=Math.min(w*.95,h*1.38),nh=Math.min(h*.69,nw*1.32),ox=cx-nw*.5,oy=cy-nh*.5;
  if(t>=7.72&&t<12.32){
    const q=step(8.02,.82);
    const targets=nodes(net,nw,nh)[0];
    const v=vec.map(([x,y],i)=>[mix(x-ox,targets[i].x,q),mix(y-oy,targets[i].y,q)]);
    c.save();c.translate(ox,oy);
    if(q<1){
      raw.forEach((val,k)=>{
        const sz=mix(lineLength/36,targets[k].r*2,q);
        tile(c,v[k][0]-sz/2,v[k][1]-sz/2,sz,sz,shade(val/16),2);
      });
    }else{
      c.globalAlpha=1-step(11.86,.45);
      drawNetwork(c,net,nw,nh,(t-8.84)/.78);
    }
    c.restore();
    if(t>=11.18)textAt(c,'预测  '+net.winner+'    '+(100*net.p[net.winner]).toFixed(3)+'%',cx,h*.838,Math.min(w*.042,22),rgba(mint,1-step(11.9,.4)),'center',face,700);
  }
  if(t>=11.85){
    const pts=nodes(net,nw,nh).flat(),pull=step(13.79,1.58);
    const L=m*mix(.54,.126,pull),ty=mix(cy,h*.43,pull);
    c.globalCompositeOperation='lighter';
    for(let i=0;i<stars.length;i+=2){
      const a=stars[i],node=pts[(i/2)%pts.length],q=step(11.85+.28*a.delay,1.17);
      const [u,z]=logoPoint(a.t);
      const x=mix(ox+node.x,cx+L*(u+.048*a.rx),q)+Math.sin(Math.PI*q)*m*.15*Math.sin(a.theta);
      const y=mix(oy+node.y,ty+L*(z+.048*a.ry),q)+Math.sin(Math.PI*q)*m*.15*Math.cos(a.theta);
      c.fillStyle=rgba(i%6===0?blue:mint,.27+.52*a.depth);c.fillRect(x,y,2.1,2.1);
    }
    c.globalCompositeOperation='source-over';
    const markY=ty+L*.59+30;
    textAt(c,'Digits Lab',cx,markY,mix(38,24,pull),rgba(light,step(12.8,.6)),'center',mono,700);
  }
  const cuts=[0,.92,3.1,4.25,6.87,8.03,8.85,10.42,11.18,11.92,13.8];
  const phrases=['灰度空间','粒子汇聚  /  测试图 #'+id,'像素矩阵  /  8 × 8','像素高度  /  灰度映射','一维向量  /  64 维，分两行显示','输入层  /  64 个特征','隐藏层激活  /  ReLU','输出层  /  10 类','Softmax  /  真实预测','节点汇聚','进入实验室'];
  let idx=0;while(idx<10&&cuts[idx+1]<=t)idx++;
  textAt(c,String(idx+1).padStart(2,'0')+'   '+phrases[idx],cx,h*.899,clamp(w*.027,13,20),light,'center',face,600);
  const cap=t<3.1||t>=11.92?'粒子与标志为视觉演绎':t<8.03?'真实样本  ·  灰度值 0 至 16':'真实激活与输出  ·  连接与光脉冲为原理示意';
  textAt(c,cap,cx,h*.95,clamp(w*.018,10,13),slate);
  c.restore();
}
