// Input domain: 64 integer gray levels in [0,16], in row-major order.
'use strict';
function makeEngine(data) {
  const decode = s => Uint8Array.from(atob(s), c=>c.charCodeAt(0));
  const raw = decode(data.images);
  const image = id => Array.from(raw.subarray(id*64,id*64+64));
  const dot = (a,b) => a.reduce((s,v,i)=>s+v*b[i],0);
  const norm = p => p.map(x=>x/16);
  const best = p => p.indexOf(Math.max(...p));
  const result = (p, extra={}) => ({p, winner:best(p), ...extra});
  const cache = new Map();
  function weights(epoch) {
    if(!cache.has(epoch)) {
      const bytes=decode(data.history[epoch-1].weights), v=new DataView(bytes.buffer);
      let pos=0;
      function take(n) {
        return Array.from({length:n},()=>{const x=v.getFloat64(pos,true);pos+=8;return x});
      }
      const layers=data.sizes.slice(1).map((n,i)=>({
        w:Array.from({length:data.sizes[i]},()=>take(n)), b:take(n)
      }));
      if(pos!==bytes.length) throw new Error('Invalid weights');
      cache.set(epoch,layers);
    }
    return cache.get(epoch);
  }
  function mlp(input,epoch=data.history.length) {
    const layers=weights(epoch), activations=[norm(input)], sums=[];
    layers.forEach(({w,b},i)=>{
      const z=b.map((bias,j)=>bias+activations[i].reduce((s,x,k)=>s+w[k][j]*x,0));
      sums.push(z);
      if(i===layers.length-1){
        const mx=Math.max(...z), exp=z.map(x=>Math.exp(x-mx)), total=exp.reduce((a,b)=>a+b,0);
        activations.push(exp.map(x=>x/total));
      }else activations.push(z.map(x=>Math.max(0,x)));
    });
    return result(activations.at(-1),{activations,sums,layers});
  }
  function knn(input) {
    const near=[];
    for(const id of data.train){
      let d=0;
      for(let k=0;k<64;k++) d+=(raw[64*id+k]-input[k])**2;
      if(near.length===3 && d>=near[2].d)continue;
      let slot=near.length;
      while(slot && d<near[slot-1].d) slot--;
      near.splice(slot,0,{id,d,label:data.labels[id]});
      if(near.length>3)near.pop();
    }
    const p=Array(10).fill(0);
    near.forEach(n=>p[n.label]+=1/3);
    return result(p,{near,winner:near.find(n=>p[n.label]===Math.max(...p)).label});
  }
  function svm(x) {
    const {w,b,ab}=data.svm, scores=w.map((row,i)=>dot(row,x)+b[i]);
    const unscaled=scores.map((v,i)=>1/(1+Math.exp(ab[i][0]*v+ab[i][1])));
    const s=unscaled.reduce((a,b)=>a+b,0);
    return result(unscaled.map(x=>x/s),{scores});
  }
  function forest(x) {
    const p=Array(10).fill(0);
    for(const tree of data.forest){
      let node=tree[0];
      while(node[0]>=0)node=tree[x[node[0]]<=node[1]?node[2]:node[3]];
      for(let j=1;j<node.length;j+=2)p[node[j]]+=node[j+1];
    }
    return result(p.map(v=>v/data.forest.length));
  }
  function project(input) {
    const x=norm(input).map((v,i)=>v-data.pca.mean[i]);
    return data.pca.axes.map(a=>dot(a,x));
  }
  function predict(input) {
    if(input.length!==64||!input.every(x=>Number.isInteger(x)&&x>=0&&x<=16))
      throw new RangeError('灰度需要为 0 到 16 的整数');
    const x=norm(input);
    return [knn(input),svm(x),forest(x),mlp(input)];
  }
  return {image,predict,project,mlp};
}

// Fixed order and seed let the user repeat an intervention on the same image.
function perturb(raw, settings) {
  const {angle,scale,blur,noise,seed}=settings;
  const a=angle*Math.PI/180, c=Math.cos(a)*100/scale, s=Math.sin(a)*100/scale;
  const at=(p,x,y)=> x<0||x>=8||y<0||y>=8?0:p[8*y+x];
  const grid=fn=>Array.from({length:64},(_,i)=>fn(i%8,i>>3));
  let vals=grid((x,y)=>{
    const u=(x-3.5)*c+(y-3.5)*s+3.5,v=(y-3.5)*c-(x-3.5)*s+3.5;
    const i=Math.floor(u),j=Math.floor(v),du=u-i,dv=v-j;
    return (1-dv)*((1-du)*at(raw,i,j)+du*at(raw,i+1,j))+
                 dv*((1-du)*at(raw,i,j+1)+du*at(raw,i+1,j+1));
  });
  if(blur>0){
    const k=Math.ceil(3*blur);
    const w=Array.from({length:2*k+1},(_,i)=>Math.exp(-((i-k)**2)/(2*blur**2)));
    const z=w.reduce((a,b)=>a+b,0);
    vals=grid((x,y)=>w.reduce((t,v,i)=>t+v*at(vals,x+i-k,y),0)/z);
    vals=grid((x,y)=>w.reduce((t,v,i)=>t+v*at(vals,x,y+i-k),0)/z);
  }
  let st=seed>>>0;
  return vals.map(v=>{
    st=(Math.imul(st,1664525)+1013904223)>>>0;
    return Math.round(Math.max(0,Math.min(16,v+noise*(2*st/4294967296-1))));
  });
}

if(typeof module!=='undefined' && module.exports) module.exports={makeEngine,perturb};
