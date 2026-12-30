// Reuse the exact same feature transforms and classifier implementations as the offline page.
'use strict';
const fs=require('node:fs'), path=require('node:path');
const {makeEngine,perturb}=require('./inference.js');

function benchmark(data) {
  const engine=makeEngine(data);
  const cases=[['original',{}],['clockwise',{angle:15}],['shrink',{scale:80}],
               ['blur',{blur:0.8}],['noise',{noise:4}]];
  const rows=['condition,angle,scale_percent,blur_sigma,noise,base_seed,n,knn,svm,forest,mlp'];
  for(const [name,changes] of cases){
    const opts={angle:0,scale:100,blur:0,noise:0,...changes};
    const hits=[0,0,0,0];
    for(const id of data.test){
      const x=perturb(engine.image(id),{...opts,seed:42+id});
      engine.predict(x).forEach((m,j)=>hits[j]+=Number(m.winner===data.labels[id]));
    }
    rows.push([name,opts.angle,opts.scale,opts.blur,opts.noise,42,data.test.length,...hits].join(','));
  }
  return rows.join('\n')+'\n';
}
if(require.main===module){
  const html=fs.readFileSync(path.join(__dirname,'docs/studio.html'),'utf8');
  const data=JSON.parse(html.split('<script id="model" type="application/json">')[1].split('</script>')[0]);
  const text=benchmark(data);
  fs.writeFileSync(path.join(__dirname,'results/stress.csv'),text);
  process.stdout.write(text);
}
module.exports=benchmark;
