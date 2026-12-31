'use strict';
const $=id=>document.getElementById(id), data=JSON.parse($('model').textContent);
const engine=makeEngine(data), ctx=id=>$(id).getContext('2d');
const labels=['KNN','线性 SVM','随机森林','神经网络'],tones=[mint,blue,'#c0a1ff',amber];
const pct=x=>(x*100).toFixed(2)+'%', fmt=x=>Number(x).toFixed(4);
const signed=x=>(x>=0?'+':'')+fmt(x), active=(b,x)=>b.setAttribute('aria-pressed',String(x));
const pressed=(name,idx)=>[...$(name).children].forEach((b,i)=>active(b,i===idx));
const blank=()=>Array(64).fill(0), defaults=()=>({angle:0,scale:100,noise:0,blur:0,seed:42});
const state={id:data.start,view:0,tab:0,model:3,epoch:data.history.length,strokes:[],
  settings:defaults(),challenge:false,reveal:null,rounds:[],spin:.72,yaw:.64,pitch:.36,unit:[1,0],filter:-1};
let raw=engine.image(state.id),input=raw,output=null,base=null,cloud,diagramNodes,nearRects,toastTimeout;
let timer=null,raf=0,sequence=0,writing=false,job=0,report=null;
const any=p=>p.some(v=>v>0);
const changed=()=>{const s=state.settings;return s.angle!==0||s.scale!==100||s.noise!==0||s.blur!==0};
function notify(msg){
  $('toast').textContent=msg;$('toast').hidden=false;clearTimeout(toastTimeout);
  toastTimeout=setTimeout(()=>$('toast').hidden=true,2600);
}
function modal(title,html){
  $('dialogTitle').textContent=title;$('detail').innerHTML=html;
  if(!$('modal').open)$('modal').showModal();
}
$('close').onclick=()=>$('modal').close();
function stop(){
  if($('process').textContent.includes('停止')||$('replay').textContent==='停止')currentBoard();
  clearInterval(timer);timer=null;cancelAnimationFrame(raf);sequence++;
  $('replay').textContent='回放';$('process').textContent='▷ 演示预处理';
  if($('playHistory'))$('playHistory').textContent='▶ 回放';
  if($('pulse'))$('pulse').textContent='▷ 传播';
}
function animate(ms,painter,done){
  const t0=performance.now(),token=++sequence;
  function step(now){
    if(token!==sequence)return;
    const f=clamp((now-t0)/ms);painter(f);
    if(f<1)raf=requestAnimationFrame(step);else if(done)done();
  }
  raf=requestAnimationFrame(step);
}
function saveFile(name,body){
  const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([body],{type:'text/csv;charset=utf-8'}));
  link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(link.href),3000);
}
function canvasBox(canvas){
  const w=canvas.clientWidth,h=canvas.clientHeight,ratio=Math.min(2,devicePixelRatio||1);
  if(canvas.width!==Math.round(w*ratio)||canvas.height!==Math.round(h*ratio)){
    canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);
  }
  const c=canvas.getContext('2d');c.setTransform(ratio,0,0,ratio,0,0);c.clearRect(0,0,w,h);
  return [c,w,h];
}
function bindTabs(id,fn){[...$(id).children].forEach((el,i)=>el.onclick=()=>fn(i))}
function paintGrid(c){
  for(let i=1;i<8;i++){
    stroke(c,0,64*i,512,64*i,i===4?'#284052':'#162639');
    stroke(c,64*i,0,64*i,512,i===4?'#284052':'#162639');
  }
}
const inkSurface=document.createElement('canvas');inkSurface.width=inkSurface.height=128;
function ink(c,strokes,width,cut=Infinity,color='#fff'){
  c.strokeStyle=color;c.fillStyle=color;c.lineWidth=width*.111;c.lineCap='round';c.lineJoin='round';
  for(const path of strokes){
    if(!path.length||path[0].t>cut)continue;
    const a=path[0];dot(c,a.x*width,a.y*width,c.lineWidth/2,color);
    c.beginPath();c.moveTo(a.x*width,a.y*width);
    for(const p of path){if(p.t>cut)break;c.lineTo(p.x*width,p.y*width)}
    c.stroke();
  }
}
function raster(cut=Infinity){
  const c=inkSurface.getContext('2d',{willReadFrequently:true});c.clearRect(0,0,128,128);ink(c,state.strokes,128,cut);
  const rgba=c.getImageData(0,0,128,128).data, totals=blank();
  for(let i=0;i<16384;i++)totals[(i>>11)*8+((i%128)>>4)]+=rgba[i*4+3];
  return totals.map(x=>Math.round(x/4080));
}
function currentBoard(cut=Infinity){
  const c=ctx('board');c.clearRect(0,0,512,512);$('padHint').hidden=true;
  if(state.view===0&&state.id===null){
    paintGrid(c);ink(c,state.strokes,512,cut,mint);$('padHint').hidden=any(raw)||writing;
  }else if(state.view===2){
    heightField(c,input,256,320,40,state.spin,.86,1);
  }else matrix(c,input,8,8,496,state.view===1);
  $('board').className=state.view===2?'grab':'';
  $('board').style.cursor=state.reveal?'default':state.view===2?'grab':state.view===1?'pointer':'crosshair';
  ctx('thumb').clearRect(0,0,160,160);matrix(ctx('thumb'),input,0,0,160);
  $('matrixInfo').textContent='8 × 8  ·  '+input.filter(Boolean).length+' 格非零';
  $('padNote').textContent=state.view===2?'拖动旋转 · 高度表示灰度':state.view===1?'点击任意格查看原值与归一化值':
    state.id!==null?'示例图 · 直接书写可替换':changed()?'画板是原迹，小图为扰动后输入':'每 16 × 16 个子像素取平均';
}
function idTag(){
  $('truth').textContent=state.id===null?(state.reveal?'真值 '+state.reveal.y:'手写输入'):
    '#'+state.id+'  /  真值 '+data.labels[state.id];
}
function refresh(cut=Infinity){
  input=any(raw)?perturb(raw,state.settings):blank();
  output=any(input)?engine.predict(input):null;
  base=changed()&&any(raw)?engine.predict(raw):output;
  invalidate();idTag();currentBoard(cut);predictions();showControlsState();drawPlot();challengeState();
  $('undo').disabled=!state.strokes.length||!!state.reveal;
  $('clear').disabled=!!state.reveal;$('restore').disabled=!!state.reveal||state.challenge;
  $('replay').disabled=!state.strokes.length;$('process').disabled=!any(raw);
}
function invalidate(){
  job++;report=null;
  if($('group')){$('group').disabled=false;$('group').textContent='测 360 张'}
  if($('groupCSV'))$('groupCSV').hidden=true;
}
function refreshSource(){
  raw=state.id===null?raster():engine.image(state.id);
  if(state.id!==null)$('sample').value=state.id;
  else $('sample').value='';
  refresh();
}
function choose(id){
  stop();state.id=id;state.strokes=[];state.settings=defaults();state.view=0;state.reveal=null;
  if(id!==null)state.last=id;
  pressed('views',0);makeControls();refreshSource();
}
$('sample').add(new Option('手写输入',''));
[...data.test].sort((a,b)=>a-b).forEach(id=>$('sample').add(new Option('#'+id+'　数字 '+data.labels[id],id)));
$('sample').onchange=e=>choose(e.target.value===''?null:Number(e.target.value));
$('random').onclick=()=>{let id;do{id=data.test[Math.floor(Math.random()*data.test.length)]}while(id===state.id);choose(id)};
$('mistake').onclick=()=>{choose(69);selectTab(1)};
$('write').onclick=()=>choose(null);
$('clear').onclick=()=>choose(null);
$('restore').onclick=()=>choose(state.last??data.start);
$('undo').onclick=()=>{stop();state.strokes.pop();refreshSource()};
bindTabs('views',i=>{stop();state.view=i;pressed('views',i);refreshSource()});
function pointer(e,canvas){
  const b=canvas.getBoundingClientRect();
  return [clamp((e.clientX-b.left)/b.width),clamp((e.clientY-b.top)/b.height)];
}
let prevX=0,drawStart=0;
$('board').onpointerdown=e=>{
  if(!e.isPrimary||e.button!==0)return;
  stop();const el=$('board');el.setPointerCapture(e.pointerId);prevX=e.clientX;
  if(state.view===2)return;
  const [x,y]=pointer(e,el);
  if(state.view===1){
    const index=Math.min(7,Math.floor(x*8))+8*Math.min(7,Math.floor(y*8));
    notify('第 '+(1+(index>>3))+' 行，第 '+(index%8+1)+' 列　'+input[index]+' / 16 = '+fmt(input[index]/16));return;
  }
  if(state.reveal)return;
  if(state.id!==null)choose(null);
  if(!state.strokes.length)drawStart=performance.now();
  else drawStart=performance.now()-state.strokes.at(-1).at(-1).t-160;
  writing=true;state.strokes.push([{x,y,t:performance.now()-drawStart}]);refreshSource();
};
$('board').onpointermove=e=>{
  if(!e.isPrimary||!$('board').hasPointerCapture(e.pointerId))return;
  if(state.view===2){state.spin+=(e.clientX-prevX)*.013;prevX=e.clientX;currentBoard();return}
  if(!writing)return;
  const [x,y]=pointer(e,$('board'));state.strokes.at(-1).push({x,y,t:performance.now()-drawStart});
  raw=raster();refresh();
};
$('board').onlostpointercapture=()=>{if(writing){writing=false;refreshSource()}};
$('replay').onclick=()=>{
  const playing=$('replay').textContent==='停止';
  stop();state.view=0;pressed('views',0);refreshSource();
  if(playing||!state.strokes.length)return;
  $('replay').textContent='停止';
  const end=state.strokes.at(-1).at(-1).t;
  animate(clamp(end,750,8000),f=>currentBoard(end*f),()=>{stop();refreshSource()});
};
$('process').onclick=()=>{
  const playing=$('process').textContent.includes('停止');stop();currentBoard();
  if(playing){refreshSource();return}
  $('process').textContent='停止演示';$('padHint').hidden=true;
  const c=ctx('board');
  animate(4500,t=>{
    c.clearRect(0,0,512,512);
    const handwriting=state.id===null;
    const labels=[handwriting?'01   手写笔迹 · 128 × 128':'01   数据集原图 · 8 × 8',handwriting?'02   分块平均 · 取整为 0 至 16':'02   读取 64 格原始灰度','03   '+(changed()?'应用所选扰动':'保留原始灰度')+' · 8 × 8','04   按行展开 · 除以 16（KNN 保留原值）'];
    const stage=Math.min(3,Math.floor(t*4));
    c.save();c.translate(42,20);c.scale(.835,.835);
    if(stage===0&&handwriting){paintGrid(c);ink(c,state.strokes,512,Infinity,mint)}
    else if(stage<3)matrix(c,stage===2?input:raw,0,0,512,stage>0);
    else input.forEach((v,k)=>{
      const f=ease((t-.75)*6),a=mix(32+64*(k%8),16+32*(k%16),f),b=mix(32+64*(k>>3),175+52*(k>>4),f),s=mix(59,29,f);
      tile(c,a-s/2,b-s/2,s,s,shade(v/16));
      if(f>.95)textAt(c,(v/16).toFixed(2),a,b,10,v>7?'#082023':light,'center',mono);
    });
    if(stage<3)stroke(c,0,t*4%1*512,512,t*4%1*512,mint,3);
    c.restore();textAt(c,labels[stage],256,478,21,mint);
  },()=>{stop();currentBoard()});
};
function makeCards(){
  $('models').innerHTML=labels.map((s,i)=>'<button class="model" style="--t:'+tones[i]+'"><span class="digit"></span><span><strong>'+s+'</strong><small></small></span><span class="metric"></span></button>').join('');
  $('prob').innerHTML=Array.from({length:10},(_,i)=>'<div class="probCol" tabindex="0"><div><i></i></div>'+i+'</div>').join('');
  [...$('models').children].forEach((el,i)=>el.onclick=()=>{
    state.model=i;predictions();
    if(i===0||i===3)selectTab(i===0?1:0);
  });
  [...$('prob').children].forEach((el,i)=>{
    const tip=()=>{if(output)$('probText').textContent=i+' · '+pct(output[state.model].p[i])};
    el.onpointerenter=el.onfocus=tip;el.onpointerleave=el.onblur=()=>probHint();
  });
}
function probHint(){
  const o=output?.[state.model];$('probText').textContent=o?o.winner+' · '+pct(o.p[o.winner]):'—';
}
function predictions(){
  const target=state.id!==null?data.labels[state.id]:state.reveal?.y;
  const distinct=output?new Set(output.map(m=>m.winner)).size:0;
  $('agree').textContent=!distinct?'等待输入':distinct===1?'四个模型一致':distinct+' 种答案';
  $('agree').style.color=distinct>1?amber:mint;
  [...$('models').children].forEach((el,i)=>{
    const r=output?.[i];
    el.querySelector('.digit').textContent=r?r.winner:'–';
    const score=r&&target!==undefined?r.winner===target?'正确':'误判':'';
    const note=el.querySelector('small');
    note.textContent=[['近邻票数','校准概率','叶节点均值','Softmax'][i],score].filter(Boolean).join(' · ');
    note.style.color=score==='误判'?amber:score?mint:slate;
    el.querySelector('.metric').innerHTML=r?((score?score==='误判'?'✗ ':'✓ ':'')+pct(r.p[r.winner])+'<i style="width:'+r.p[r.winner]*100+'%"></i>'):'—';
    active(el,state.model===i);
  });
  $('probBox').style.setProperty('--paint',tones[state.model]);
  $('probTitle').textContent=labels[state.model]+(state.model===0?' 票占比':' 概率');
  [...$('prob').children].forEach((el,i)=>{
    const r=output?.[state.model],v=r?.p[i]??0;
    el.querySelector('i').style.height=v*100+'%';el.classList.toggle('active',r?.winner===i);
    el.title=i+' · '+pct(v);el.setAttribute('aria-label',el.title);
  });
  probHint();
  $('gaugeNote').textContent=['三个近邻各一票。平票选距离最近的类别。','线性 SVM 的分数经训练集五折校准后归一化。','取 48 棵树所在叶节点类别分布的平均值。','第 48 轮网络的输出分数经过 Softmax 归一化。'][state.model]+'不同模型的数值不可直接比较。';
  $('summary').textContent=output?('每张图同步计算四种模型　·　'+(changed()?'已应用扰动，种子 '+state.settings.seed:'原始输入')+'　·　点击模型查看十类分布'):'请写下一个数字，或减小扰动以保留笔画。';
}
function challengeState(){
  const s=state;
  active($('desk'),!s.challenge);active($('battle'),s.challenge);
  $('challenge').hidden=$('challengeInfo').hidden=!s.challenge;$('review').disabled=!s.rounds.length;$('examples').hidden=s.challenge;
  $('title').textContent=s.challenge?'人机挑战':'手写数字识别';
  $('subtitle').textContent=s.challenge?'猜错的模型越多，挑战越难':'同一张图，四种判断';
  $('labels').hidden=!!s.reveal;$('nextRound').hidden=$('outcome').hidden=!s.reveal;
  $('rule').hidden=!!s.reveal;
  [...$('labels').children].forEach(b=>b.disabled=!output||!!s.reveal||writing);
  $('score').textContent='已判 '+s.rounds.length+' 轮　·　累计骗过 '+s.rounds.reduce((n,r)=>n+r.wrong,0)+' / '+s.rounds.length*4+' 次';
  if(s.reveal){
    const r=s.reveal;
    $('outcome').textContent='你的标签 '+r.y+'　·　'+r.wrong+' 个模型猜错　'+labels.map((n,i)=>n+(r.votes[i]===r.y?' ✓':' ✗')).join('　');
  }
}
$('labels').innerHTML=Array.from({length:10},(_,k)=>'<button>'+k+'</button>').join('');
bindTabs('labels',y=>{
  if(!state.challenge||state.reveal||!output||writing)return;
  stop();state.reveal=snapshot(y);
  state.rounds.push(state.reveal);makeControls();refresh();
});
// A snapshot contains ordinary numbers only. Never save strokes outside this tab.
function snapshot(y) {
  const compact=items=>items.map(({winner,p})=>({winner,p:p.slice()}));
  const votes=output.map(r=>r.winner);
  return {y,votes,wrong:votes.filter(x=>x!==y).length,raw:raw.slice(),input:input.slice(),
          settings:{...state.settings},before:compact(base),after:compact(output),
          strokes:state.strokes.map(path=>path.map(p=>({...p})))};
}
function exportRounds(){
  const fields=['round','label','model','original_prediction','prediction','correct','changed',
    'angle','scale_percent','blur_sigma','noise','seed'];
  for(const [name,n] of [['p',10],['original_pixel',64],['pixel',64]]){
    for(let i=0;i<n;i++)fields.push(name+i);
  }
  const lines=[fields.join(',')];
  state.rounds.forEach((r,index)=>{
    const s=r.settings;
    r.after.forEach(({winner,p},i)=>{
      const first=r.before[i].winner;
      lines.push([index+1,r.y,['knn','svm','forest','mlp'][i],first,winner,+(winner===r.y),
        +(first!==winner),s.angle,s.scale,s.blur,s.noise,s.seed,...p,...r.raw,...r.input].join(','));
    });
  });
  saveFile('digits-rounds.csv',lines.join('\n'));
}
let reviewFrame=0;
$('modal').addEventListener('close',()=>{
  cancelAnimationFrame(reviewFrame);
  $('modal').classList.remove('reviewing');
});
function compareRounds(){
  const rounds=state.rounds,n=rounds.length;
  if(!n)return;
  stop();currentBoard();drawPlot();
  const scores=labels.map((m,i)=>{
    const hits=rounds.filter(r=>r.votes[i]===r.y).length;
    return '<div style="--tone:'+tones[i]+'"><span>'+m+'</span><strong>'+hits+' / '+n+'</strong>'+
      '<div class="meter"><i style="width:'+100*hits/n+'%"></i></div></div>';
  }).join('');
  const options=rounds.map((r,i)=>new Option('第 '+(i+1)+' 轮 · 写 '+r.y+' · 错 '+r.wrong+' 个',i));
  const split=rounds.filter(r=>new Set(r.votes).size>1).length;
  const failed=rounds.filter(r=>r.wrong===4).length;
  $('modal').classList.add('reviewing');
  modal('挑战复盘 · '+n+' 轮',
    '<div class="row reviewTools"><span>各模型答对次数　·　分歧 '+split+' 轮　·　全错 '+failed+' 轮</span>'+
    '<button id="saveRounds">导出全部 CSV</button></div><div class="totals">'+scores+'</div>'+
    '<div class="row reviewTools"><label>本轮 <select id="roundPick"></select></label>'+
    '<label>对照 <select id="refPick"><option value="-1">本轮原始笔迹</option></select></label>'+
    '<button id="trace">▷ 回放笔迹</button></div><div id="compareBox"></div>'+
    '<small>✓ 与自报标签一致，× 与标签不符。显示预测类别及其占比，KNN 使用票数占比。各模型的数值不可直接比较。刷新页面或重新计分将清除记录。</small>');
  $('modal').scrollTop=0;
  for(const option of options){
    $('roundPick').add(option);
    $('refPick').add(option.cloneNode(true));
  }
  $('roundPick').value=n-1;
  $('saveRounds').onclick=exportRounds;
  const drawReview=()=>{
    cancelAnimationFrame(reviewFrame);
    const k=+$('roundPick').value,r=rounds[k];
    for(const option of $('refPick').options)option.disabled=+option.value===k;
    if(+$('refPick').value===k)$('refPick').value=-1;
    const j=+$('refPick').value,other=rounds[j],original=j===-1;
    const ref=original?r.before:other.after,refInput=original?r.raw:other.input;
    const refLabel=original?r.y:other.y;
    const changedPixels=refInput.filter((v,i)=>v!==r.input[i]).length;
    const flips=ref.filter((v,i)=>v.winner!==r.votes[i]).length;
    const imageCell=(id,title,info)=>'<div><canvas width="256" height="256" id="'+id+'" aria-label="'+title+'"></canvas>'+
      '<div><b>'+title+'</b><small>'+info+'</small></div></div>';
    const params=s=>[s.angle+'°',s.scale+'%','σ '+s.blur,'噪声 ±'+s.noise].join(' · ');
    const prediction=(model,label)=>{
      const d=model.winner;
      return '<span class="guess"><b class="'+(d===label?'live':'warning')+'">'+d+(d===label?' ✓':' ×')+'</b>'+
        '<small>'+pct(model.p[d])+'</small></span>';
    };
    const line=labels.map((m,i)=>{
      const a=ref[i],b=r.after[i],match=a.winner===refLabel,right=b.winner===r.y;
      let detail=a.winner===b.winner?'不变':'改判';
      if(refLabel===r.y&&match!==right)detail=right?'错 → 对':'对 → 错';
      return '<tr><th scope="row" style="color:'+tones[i]+'">'+m+'</th><td>'+prediction(a,refLabel)+
        '</td><td>'+prediction(b,r.y)+'</td><td>'+detail+'</td></tr>';
    }).join('');
    const note=original?(changedPixels?'同一笔迹，左侧保留原始灰度。':'本轮灰度没有变化。可尝试加噪或缩小后再判分。'):
      refLabel===r.y?'两轮标签相同，书写方式和扰动可能同时变化。':'两轮标签不同，只比较输出，不据此判断优劣。';
    const left=original?'原始输入':'第 '+(j+1)+' 轮',right='第 '+(k+1)+' 轮';
    $('compareBox').innerHTML='<div class="reviewImages">'+
      imageCell('originalTrace','原笔迹 · '+r.y,r.strokes.length+' 笔')+
      imageCell('referenceImage',left+' · 标签 '+refLabel,original?'未加扰动':params(other.settings))+
      imageCell('roundImage',right+' · 标签 '+r.y,params(r.settings))+'</div>'+
      '<p id="delta" role="status">'+changedPixels+' / 64 格不同　·　'+flips+' 个模型改变预测。'+note+'</p>'+
      '<table class="reviewTable"><thead><tr><th>模型</th><th>'+left+'</th><th>'+right+'</th><th>变化</th></tr></thead><tbody>'+line+'</tbody></table>';
    matrix(ctx('referenceImage'),refInput,0,0,256);
    matrix(ctx('roundImage'),r.input,0,0,256);
    const paint=cut=>{
      const pen=ctx('originalTrace');pen.clearRect(0,0,256,256);ink(pen,r.strokes,256,cut,mint);
    };
    paint(Infinity);
    $('trace').onclick=()=>{
      cancelAnimationFrame(reviewFrame);
      const t0=performance.now(),end=r.strokes.at(-1).at(-1).t;
      function replay(now){
        const f=clamp((now-t0)/clamp(end,750,6000));
        paint(end*f);
        if(f<1)reviewFrame=requestAnimationFrame(replay);
      }
      reviewFrame=requestAnimationFrame(replay);
    };
  };
  $('roundPick').onchange=$('refPick').onchange=drawReview;
  drawReview();
}
$('review').onclick=compareRounds;
function deskMode(challenge){
  if(state.challenge===challenge)return;
  state.challenge=challenge;choose(challenge?null:state.last??data.start);selectTab(0);
}
$('desk').onclick=()=>deskMode(false);$('battle').onclick=()=>deskMode(true);
$('again').onclick=()=>choose(null);$('restart').onclick=()=>{state.rounds=[];choose(null)};
$('export').onclick=()=>{
  if(!output)return notify('请先输入数字');
  const csv=['model,prediction,label,angle,scale_percent,blur_sigma,noise,seed,'+
    Array.from({length:10},(_,i)=>'p'+i).join(',')+','+input.map((_,i)=>'pixel'+i).join(',')];
  const s=state.settings;
  output.forEach((o,i)=>csv.push([['knn','svm','forest','mlp'][i],o.winner,state.id===null?state.reveal?.y??'':data.labels[state.id],s.angle,s.scale,s.blur,s.noise,s.seed,...o.p,...input].join(',')));
  saveFile('digits-input.csv',csv.join('\n'));
};
function selectTab(i){
  stop();job++;state.tab=i;pressed('panels',i);makeControls();showControlsState();currentBoard();drawPlot();
}
bindTabs('panels',selectTab);
const modelNote='隐藏层亮度按各层最大值缩放。连线与光脉冲为原理示意，每个节点默认画出绝对权重最大的三条入边。';
const sliders=[['angle','旋转',-90,90,1,'°'],['scale','缩放',55,150,5,'%'],['noise','噪声幅度',0,16,1,''],['blur','高斯模糊',0,2,.1,'']];
function makeControls(){
  const n=state.tab, el=$('controls');
  $('plotTitle').textContent=['逐层激活','最近的三张训练图','训练样本的三维投影','扰动前后对照','神经网络训练轨迹'][n];
  $('diagram').className=n===2?'grab':'';
  $('diagram').style.cursor=['pointer','pointer','grab','default','pointer'][n];
  $('notes').textContent=[modelNote,'取三张最近的训练原图，按平方距离升序投票。点击训练图，查看各格的距离贡献。',
    '彩色点为 1,437 张训练图，白色十字标记当前输入。可拖动旋转。PCA 只用训练集拟合，投影接近不代表 64 维距离一定小。',
    '先旋转和缩放，再模糊、加均匀噪声、裁至 0～16 并取整。图像边界补零。批量评估沿用测试标签，大幅变形后标签可能失效。',
    '曲线为每轮结束后的训练集交叉熵和准确率。底部显示该轮对当前输入的实际预测，四模型卡片始终使用最终参数。'][n];
  if(n===0){
    el.innerHTML='<div class="row"><div class="flex"><select id="layer" aria-label="网络层"><option value="1">隐藏层 1</option><option value="2">隐藏层 2</option><option value="3">输出层</option></select><select id="neuron" aria-label="神经元"></select></div><div class="flex"><button id="weights">权重与偏置</button><button id="pulse">▷ 传播</button></div></div><small id="unitInfo"></small>';
    $('layer').onchange=()=>{state.unit=[+$('layer').value,0];updateUnit();drawPlot()};
    $('neuron').onchange=()=>{state.unit[1]=+$('neuron').value;updateUnit();drawPlot()};
    $('weights').onclick=()=>inspectUnit();$('pulse').onclick=()=>{
      stop();if(!output)return notify('请先输入数字');
      animate(2600,f=>drawPlot(f*3.3),()=>drawPlot());
    };
    updateUnit();
  }else if(n===1){
    el.innerHTML='<div id="nearButtons" class="buttons"></div>';
    for(let i=0;i<3;i++){const b=document.createElement('button');b.textContent='近邻 '+(i+1)+' 详情';b.onclick=()=>inspectNear(i);$('nearButtons').append(b)}
  }else if(n===2){
    if(!cloud)cloud=data.train.map(id=>({id,y:data.labels[id],xyz:engine.project(engine.image(id))}));
    el.innerHTML='<div class="row"><select id="filter" aria-label="筛选训练图类别"><option value="-1">全部数字</option>'+Array.from({length:10},(_,i)=>'<option value="'+i+'">只看数字 '+i+'</option>').join('')+'</select><button id="home3d">重置视角</button></div><small id="coords"></small>';
    $('filter').value=state.filter;$('filter').onchange=()=>{state.filter=+$('filter').value;drawPlot()};
    $('home3d').onclick=()=>{state.yaw=.64;state.pitch=.36;drawPlot()};
  }else if(n===3){
    el.innerHTML='<div class="grid2">'+sliders.map(([key,label,min,max,step,unit])=>'<div><label for="'+key+'">'+label+'<span class="live" id="'+key+'Val">'+state.settings[key]+unit+'</span></label><input type="range" id="'+key+'" min="'+min+'" max="'+max+'" step="'+step+'" value="'+state.settings[key]+'"></div>').join('')+'</div><div class="cluster"><button id="seed">换噪声</button><button id="reset">清除扰动</button><button id="group">测 360 张</button><button id="groupCSV" hidden>下载结果</button></div>';
    sliders.forEach(([key,,, ,unit])=>{
      $(key).disabled=!!state.reveal;
      $(key).oninput=()=>{stop();state.settings[key]=+$(key).value;$(key+'Val').textContent=state.settings[key]+unit;refresh()};
    });
    $('seed').disabled=$('reset').disabled=!!state.reveal;
    $('seed').onclick=()=>{stop();state.settings.seed=(state.settings.seed+1)>>>0;if(!state.settings.noise)state.settings.noise=4;makeControls();refresh()};
    $('reset').onclick=()=>{stop();state.settings=defaults();makeControls();refresh()};
    $('group').onclick=measureAll;
    $('groupCSV').onclick=()=>{if(report)saveFile('digits-stress.csv',report.csv)};
    $('groupCSV').hidden=!report;
  }else{
    el.innerHTML='<div class="row"><button id="playHistory">▶ 回放</button><input id="epoch" type="range" aria-label="训练轮次" min="1" max="'+data.history.length+'" value="'+state.epoch+'"><button id="inspectEpoch">本轮参数</button></div><small id="histInfo"></small>';
    $('epoch').oninput=()=>{stop();setEpoch(+$('epoch').value)};
    $('playHistory').onclick=()=>{
      if(timer){stop();return}
      stop();if(state.epoch===data.history.length)setEpoch(1);
      $('playHistory').textContent='Ⅱ 暂停';
      timer=setInterval(()=>{setEpoch(state.epoch+1);if(state.epoch>=data.history.length)stop()},175);
    };
    $('inspectEpoch').onclick=()=>{stop();inspectUnit(state.epoch)};
  }
}
function setEpoch(v){state.epoch=v;$('epoch').value=v;drawPlot()}
function updateUnit(){
  const [l,j]=state.unit;
  $('layer').value=l;
  $('neuron').innerHTML=Array.from({length:data.sizes[l]},(_,k)=>'<option value="'+k+'">'+(l===3?'数字 ':'节点 ')+(l===3?k:k+1)+'</option>').join('');
  $('neuron').value=j;showControlsState();
}
function showControlsState(){
  if(state.tab===0){
    const [l,j]=state.unit,net=output?.[3];
    $('unitInfo').textContent=net?'加权和含偏置 '+fmt(net.sums[l-1][j])+'　·　'+(l===3?'概率 '+pct(net.activations[l][j]):'ReLU '+fmt(net.activations[l][j])):'输入数字后查看激活值';
  }
}
function inspectUnit(epoch=data.history.length){
  const [l,j]=state.unit,net=engine.mlp(input,epoch),layer=net.layers[l-1];
  const weights=layer.w.map(row=>row[j]), peak=Math.max(...weights.map(Math.abs));
  const title=l===3?'输出数字 '+j:'隐藏层 '+l+' · 节点 '+(j+1);
  modal(title+'　/　第 '+epoch+' 轮',
    '<p>偏置 b = '+signed(layer.b[j])+(output?'　·　加权和 z = '+fmt(net.sums[l-1][j])+'　·　'+(l===3?'Softmax':'ReLU')+' = '+fmt(net.activations[l][j]):'')+'</p>'+
    '<p>每格表示一条入边的权重。绿色为正，橙色为负。'+(l===1?'按输入矩阵的行顺序排列。':'编号对应上一层节点。')+'</p><div class="weights">'+weights.map((v,k)=>'<div style="background:'+rgba(v>0?mint:amber,.06+.34*Math.abs(v)/peak)+'"><small>'+(l===1?(1+(k>>3))+','+(1+k%8):'#'+(k+1))+'</small>'+signed(v)+'</div>').join('')+'</div>'+
    '<p>z = Σ wᵢ xᵢ + b。'+(l===3?'十个输出分数共同参与 Softmax。':'ReLU 把负值截为零。')+'</p>');
}
function inspectNear(i){
  if(!output)return notify('请先输入数字');
  const n=output[0].near[i],other=engine.image(n.id),err=input.map((x,k)=>(x-other[k])**2);
  modal('训练图 #'+n.id+'　·　数字 '+n.label,'<p>三近邻中的第 '+(i+1)+' 张，平方距离为 '+n.d+'。最后一幅图展示各格的平方差，颜色越亮，误差越大。</p><div class="nearby">'+['当前输入','训练原图','逐格平方差'].map(t=>'<div><canvas width="400" height="400"></canvas>'+t+'</div>').join('')+'</div>');
  const all=$('detail').querySelectorAll('canvas');
  matrix(all[0].getContext('2d'),input,0,0,400,true);matrix(all[1].getContext('2d'),other,0,0,400,true);
  const c=all[2].getContext('2d');err.forEach((v,k)=>{
    const x=k%8*50,y=(k>>3)*50;tile(c,x+1,y+1,48,48,rgba(amber,.06+.9*v/256));
    textAt(c,v,x+25,y+25,16,v>128?'#211212':light,'center',mono);
  });
}
const colors=['#68f6ce','#75aaff','#ffae80','#c493ff','#ff8fb9','#f2d895','#57d8ff','#adf27d','#f9867d','#c7cde9'];
function pcaView(c,w,h){
  const a=state.yaw,b=state.pitch,k=Math.min((w-30)/5.4,(h-53)/4.55);
  const project=([x,y,z])=>{
    const u=x*Math.cos(a)-z*Math.sin(a),d=x*Math.sin(a)+z*Math.cos(a);
    return [w/2+k*u,h/2-8+k*(Math.sin(b)*d-y*Math.cos(b)),Math.cos(b)*d+y*Math.sin(b)];
  };
  for(let n=-2;n<=2;n++){
    stroke(c,...project([n,-1.45,-2]).slice(0,2),...project([n,-1.45,2]).slice(0,2),'#203744');
    stroke(c,...project([-2,-1.45,n]).slice(0,2),...project([2,-1.45,n]).slice(0,2),'#203744');
  }
  const origin=project([0,0,0]);
  [[1.9,0,0],[0,1.8,0],[0,0,1.9]].forEach((q,i)=>{
    const [x,y]=project(q);stroke(c,origin[0],origin[1],x,y,'#578398');
    textAt(c,'PC'+(i+1),x,clamp(y-8,11,h-40),11,light,'center',mono);
  });
  const points=cloud.filter(p=>state.filter<0||p.y===state.filter).map(p=>[...project(p.xyz),p.y]).sort((a,b)=>a[2]-b[2]);
  for(const [x,y,z,d] of points)dot(c,x,y,clamp(2+z*.4,1,3.8),rgba(colors[d],clamp(.67+z*.17,.3,.98)));
  const xyz=engine.project(input);
  if(output){
    const [x,y]=project(xyz),u=clamp(x,13,w-13),v=clamp(y,13,h-38);
    dot(c,u,v,10,'#020c16dc');dot(c,u,v,6,light);dot(c,u,v,3,'#122136');
    stroke(c,u-13,v,u+13,v,light,1.3);stroke(c,u,v-13,u,v+13,light,1.3);
    textAt(c,x===u&&y===v?'输入':'输入在边界外',clamp(u,46,w-46),v<35?v+25:v-21,12,light);
  }
  for(let i=0;i<10;i++){const x=(i+.5)*w/10;dot(c,x-6,h-13,3.5,colors[i]);textAt(c,i,x+5,h-13,11,light,'center',mono)}
  $('coords').textContent=(output?'输入坐标 ('+xyz.map(v=>v.toFixed(2)).join(', ')+')':'等待输入')+'　·　拖动旋转';
}
function trainPlot(c,w,h){
  const n=data.history.length,cur=data.history[state.epoch-1],x=k=>42+k/(n-1)*(w-62);
  const rowH=(h-55)/2;
  for(const [index,key,title,color] of [[0,'loss','训练损失',amber],[1,'acc','训练准确率',mint]]){
    const values=data.history.map(o=>o[key]),max=index?1:Math.max(...values),min=index?Math.floor(Math.min(...values)*10)/10:0;
    const top=30+index*(rowH+7), y=v=>top+((max-v)/(max-min))*(rowH-28);
    textAt(c,title+'   '+(index?pct(cur[key]):fmt(cur[key])),12,top-15,13,color,'left');
    for(const v of [min,(max+min)*.5,max]){
      stroke(c,40,y(v),w-14,y(v),'#233849');textAt(c,index?Math.round(v*100)+'%':v.toFixed(1),34,y(v),10,slate,'right',mono);
    }
    c.beginPath();values.forEach((v,i)=>i?c.lineTo(x(i),y(v)):c.moveTo(x(i),y(v)));c.strokeStyle=rgba(color,.44);c.lineWidth=2;c.stroke();
    c.beginPath();values.slice(0,state.epoch).forEach((v,i)=>i?c.lineTo(x(i),y(v)):c.moveTo(x(i),y(v)));c.strokeStyle=color;c.stroke();
    const px=x(state.epoch-1);stroke(c,px,top,px,top+rowH-27,light);dot(c,px,y(cur[key]),4,color);
  }
  for(const r of [1,12,24,36,48])textAt(c,r,x(r-1),h-42,11,slate,'center',mono);
  const r=output&&engine.mlp(input,state.epoch);
  textAt(c,r?'本轮预测 '+r.winner+'    '+pct(r.p[r.winner]):'等待输入',w/2,h-17,15,light);
  const [l,j]=state.unit;
  $('histInfo').textContent='第 '+state.epoch+' / '+n+' 轮　·　'+(l===3?'输出 '+j:'隐藏层 '+l+' 节点 '+(j+1))+'，可在神经网络页切换节点';
}
async function measureAll(){
  const task=++job,opts={...state.settings},hits=[0,0,0,0],list=['id,true,knn,svm,forest,mlp,angle,scale_percent,blur,noise,seed'];
  const button=$('group');button.disabled=true;report=null;$('groupCSV').hidden=true;
  for(let i=0;i<data.test.length;i++){
    if(task!==job||state.tab!==3)return;
    const id=data.test[i],seed=(opts.seed+id)>>>0,p=perturb(engine.image(id),{...opts,seed});
    const votes=engine.predict(p).map(x=>x.winner);
    votes.forEach((v,j)=>hits[j]+=+(v===data.labels[id]));
    list.push([id,data.labels[id],...votes,opts.angle,opts.scale,opts.blur,opts.noise,seed].join(','));
    if(i%24===23){button.textContent=(i+1)+' / 360';await new Promise(resolve=>setTimeout(resolve,0))}
  }
  if(task!==job||state.tab!==3)return;
  report={hits,csv:list.join('\n')};button.textContent='重新测试';button.disabled=false;$('groupCSV').hidden=false;
  drawPlot();
}
function stressPlot(c,w,h){
  const s=Math.min(h*.28,w*.24);
  [raw,input].forEach((p,i)=>{
    const x=w*(i?.75:.25);matrix(c,p,x-s/2,10,s);textAt(c,i?'扰动后':'原始图',x,s+24,12,slate);
  });
  textAt(c,'→',w/2,s/2+11,22,mint);
  const header=report?'360 张测试图的正确数':'当前图的预测与对应占比';
  textAt(c,header,w/2,s+49,12,light);
  const start=s+62,inc=(h-start-7)/4;
  labels.forEach((m,i)=>{
    const y=start+(i+.5)*inc;
    textAt(c,m,12,y,w<345?11:13,tones[i],'left');
    const val=pred=>pred?pred[i].winner+' / '+pct(pred[i].p[pred[i].winner]):'—';
    textAt(c,report?data.hits[i]+'/360':val(base),w*.44,y,w<365?10:13,light,'center',mono);
    textAt(c,'→',w*.636,y,13,slate);
    textAt(c,report?report.hits[i]+'/360':val(output),w*.82,y,w<365?10:13,tones[i],'center',mono);
  });
}
function drawPlot(phase=4){
  const [c,w,h]=canvasBox($('diagram')),tab=state.tab;
  diagramNodes=null;nearRects=[];
  $('plotTag').textContent=['64 → 24 → 16 → 10','k = 3','解释方差 '+pct(data.pca.variance.reduce((a,b)=>a+b,0)),'seed '+state.settings.seed,'Adam · '+state.epoch+'/48'][tab];
  if(tab===4)return trainPlot(c,w,h);
  if(tab===3)return stressPlot(c,w,h);
  if(tab===2)return pcaView(c,w,h);
  if(!output){textAt(c,'等待非空输入',w/2,h/2,14,slate);return}
  if(tab===0){
    diagramNodes=drawNetwork(c,output[3],w,h,phase,state.unit);
    textAt(c,'点击节点查看入边与偏置',w/2,h-12,11,slate);
  }else{
    const near=output[0].near,s=Math.min(w*.272,h*.385),top=h*.27;
    textAt(c,'像素空间  /  平方欧氏距离',w/2,h*.107,14,slate);
    near.forEach((v,k)=>{
      const x=(k+.5)*w/3;
      textAt(c,'#'+v.id,x,top-16,12,slate,'center',mono);
      matrix(c,engine.image(v.id),x-s/2,top,s);
      textAt(c,'d² = '+v.d,x,top+s+18,w<342?11:13,light,'center',mono);
      textAt(c,'投给 '+v.label,x,top+s+43,14,mint);
      nearRects.push({x,y:top,s});
    });
    textAt(c,'投票结果   '+output[0].winner,w/2,h*.92,17,mint);
  }
}
let spinMove;
const plot=$('diagram');
plot.onpointerdown=e=>{
  if(!e.isPrimary)return;
  const [fx,fy]=pointer(e,plot),x=fx*plot.clientWidth,y=fy*plot.clientHeight;
  if(state.tab===2){plot.setPointerCapture(e.pointerId);spinMove=[e.clientX,e.clientY]}
  if(state.tab===0&&diagramNodes){
    const hit=diagramNodes.slice(1).flat().map(p=>[Math.hypot(p.x-x,p.y-y),p]).sort((a,b)=>a[0]-b[0])[0];
    if(hit[0]<20){stop();state.unit=[hit[1].layer,hit[1].k];updateUnit();drawPlot();inspectUnit()}
  }
  if(state.tab===1&&nearRects.length)inspectNear(Math.min(2,Math.floor(fx*3)));
  if(state.tab===4){stop();setEpoch(1+Math.round(47*clamp((x-42)/(plot.clientWidth-62))))}
};
plot.onpointermove=e=>{
  if(state.tab!==2||!spinMove||!plot.hasPointerCapture(e.pointerId))return;
  state.yaw+=(e.clientX-spinMove[0])*.012;state.pitch=clamp(state.pitch+(e.clientY-spinMove[1])*.012,-1.48,1.48);
  spinMove=[e.clientX,e.clientY];drawPlot();
};
plot.onlostpointercapture=()=>spinMove=null;
$('cases').onclick=()=>{
  stop();
  modal('错例库 · '+data.errors.length+' 张','<p>以下测试图至少有一个模型认错。每张图下方按 KNN、SVM、随机森林、神经网络的顺序显示预测，橙色为误判。选择一张图回到识别台。</p><div class="cases"></div>');
  const area=$('detail').querySelector('.cases');
  data.errors.forEach(({id,pred})=>{
    const y=data.labels[id],b=document.createElement('button');
    b.innerHTML='<small>#'+id+'　真值 '+y+'</small><canvas width="160" height="160"></canvas><div>'+pred.map(v=>'<b style="color:'+(v===y?mint:amber)+'">'+v+'</b>').join('　')+'</div>';
    matrix(b.querySelector('canvas').getContext('2d'),engine.image(id),0,0,160);
    b.onclick=()=>{$('modal').close();state.challenge=false;choose(id);selectTab(0)};
    area.append(b);
  });
};
$('guide').onclick=()=>modal('从笔迹到四个预测',[
  '在画板上直接书写。笔迹先画入 128 × 128 的透明图，再对每个 16 × 16 区域的覆盖率取平均，乘 16 并四舍五入。越贴边的笔画越容易被截掉。',
  '训练库来自 scikit-learn 的 1,797 张 8 × 8 灰度图。严格沿用中期报告的原图划分，1,437 张用于拟合，360 张用于测试。本页的 KNN 只使用训练原图。',
  'KNN 比较原始灰度的平方距离，距离相同优先取训练库中靠前的图。SVM、随机森林、神经网络和 PCA 使用灰度除以 16 后的值。SVM 在训练集内部使用五折 sigmoid 校准。',
  '神经网络使用 64 → 24 → 16 → 10 的全连接结构。点击神经元查看入边、偏置及激活值。播放时刻和光脉冲仅示意计算顺序。输出数值来自实际参数，显示时做了舍入。',
  '挑战中选定自己的标签后，将锁定本轮输入和扰动。计分表示模型与自报标签不一致的次数，不用于估计泛化准确率。手绘图的书写方式和采样方式可能与数据集不同。',
  '噪声幅度以灰度级为单位，单张图使用界面种子。批量测试使用种子加样本编号，每张图的四种模型共用相同扰动。缩放中心是图像中心，插值为双线性，模糊参数为高斯核标准差。'
].map(t=>'<p>'+t+'</p>').join(''));
$('benchmark').onclick=()=>modal('留出测试集 · 360 张原图',
  labels.map((m,i)=>'<div class="row" style="padding:14px 0;border-bottom:1px solid #314458"><b style="color:'+tones[i]+'">'+m+'</b><span>'+data.hits[i]+' / 360　'+pct(data.hits[i]/360)+'</span></div>').join('')+
  '<p>四个模型使用相同的训练原图和测试原图。这里不含手写和扰动结果，也没有将测试样本加入训练。测试集沿用既有实验，不能代表陌生书写者或任意现场笔迹的准确率。</p>');
$('full').onclick=async()=>{
  try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen()}
  catch{notify('当前窗口不支持网页全屏，请用浏览器的全屏功能。')}
};
document.addEventListener('fullscreenchange',()=>{$('full').textContent=document.fullscreenElement?'退出全屏':'⛶ 全屏'});
let filmRaf,started,elapsed=0,paused=false;
const scene=sceneSource(data,engine);
function frame(sec){
  const [c,w,h]=canvasBox($('film'));
  drawFilm(c,w,h,sec,scene);$('filmProgress').style.width=clamp(sec/filmLength)*100+'%';
  $('splash').style.opacity=String(1-ease((sec-14.72)/.68));
}
function closeIntro(){
  cancelAnimationFrame(filmRaf);$('splash').hidden=true;document.body.style.overflow='';
  for(const q of ['header','main'])document.querySelector(q).inert=false;
}
function filmLoop(now){
  if(paused)return;
  elapsed=(now-started)/1000;
  if(elapsed>=filmLength){closeIntro();return}
  frame(elapsed);filmRaf=requestAnimationFrame(filmLoop);
}
function startIntro(){
  stop();elapsed=0;paused=false;$('splash').hidden=false;document.body.style.overflow='hidden';
  for(const q of ['header','main'])document.querySelector(q).inert=true;
  $('pause').textContent='暂停';started=performance.now();filmLoop(started);
}
$('pause').onclick=()=>{
  paused=!paused;$('pause').textContent=paused?'继续':'暂停';
  if(!paused){started=performance.now()-elapsed*1000;filmRaf=requestAnimationFrame(filmLoop)}
  else cancelAnimationFrame(filmRaf);
};
$('skip').onclick=closeIntro;$('intro').onclick=startIntro;
document.addEventListener('keydown',e=>{
  if(!$('splash').hidden){
    if(e.key==='Escape')closeIntro();
    if(e.code==='Space'&&e.target.tagName!=='BUTTON'){e.preventDefault();$('pause').click()}
  }
});
document.addEventListener('visibilitychange',()=>{
  if(document.hidden){
    if(!$('splash').hidden&&!paused)$('pause').click();
    stop();currentBoard();drawPlot();
  }
});
window.addEventListener('resize',()=>{
  drawPlot();if(!$('splash').hidden&&paused)frame(elapsed);
});
makeCards();choose(data.start);selectTab(0);
if(!matchMedia('(prefers-reduced-motion: reduce)').matches&&location.hash!=='#lab')startIntro();
