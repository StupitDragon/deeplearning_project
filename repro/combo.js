'use strict';
const el=id=>document.getElementById(id);
const jobs=['g10','g25','g50','p10','p25','p50'], datasets=['Kodak24','McMaster18'];
const jobName=j=>(j[0]==='g'?'高斯 σ=':'泊松 λ=')+j.slice(1);
let data, job='g50', dataset='Kodak24', index=0, metric='psnr', notes=true;
const fix=(v,n=3)=>Number(v).toFixed(n), signed=(v,n=3)=>(v>0?'+':'')+fix(v,n);
const value=(x,n)=>'<span class="'+(x<0?'down':'green')+'">'+signed(x,n)+'</span>';
const matrix=()=>notes?data.notes_matrix:data.matrix;
const group=(name=dataset,j=job)=>matrix().find(r=>r.dataset===name&&r.job===j);
const val=(r,k)=>r[(notes?'notes_':'combo_')+k];
const diff=(r,k)=>val(r,k)-r['baseline_'+k];
const score=(x,sign=false)=>(sign?signed:fix)(x,metric==='psnr'?3:5)+(metric==='psnr'?' dB':'');
const wins=m=>metric==='psnr'?m.wins:data.rows.filter(r=>r.dataset===m.dataset&&r.job===m.job&&diff(r,metric)>0).length;
const opt=(v,s=v)=>'<option value="'+v+'">'+s+'</option>';
const set=(id,html)=>{el(id).innerHTML=html};
const txt=(id,t)=>{el(id).textContent=t};
const select=(name,j,move=false)=>{
  if(name!==dataset||j!==job) index=0;
  dataset=name;job=j;render();
  if(move)el('inspect').scrollIntoView({block:'start',behavior:'smooth'});
};
function mark(id,active){
  el(id).querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.value===active));
}
function stats(){
  const rows=matrix(), field='delta_'+metric, label=metric.toUpperCase();
  const best=rows.reduce((a,b)=>a[field]>b[field]?a:b);
  const cards=[
    ['完成评测',data.conditions+' / 12','组 · 共 '+data.images+' 条配对记录'],
    ['平均 '+label+' 提升的组数',rows.filter(r=>r[field]>0).length+' / 12','两套数据集，各六档噪声'],
    [label+' 提升的样本数',rows.reduce((v,r)=>v+wins(r),0)+' / '+data.images,'每张原图按噪声分档计数'],
    ['最大组均值增益',score(best[field],true),best.dataset+' · '+jobName(best.job)]
  ];
  set('stats',cards.map(([k,v,t],i)=>'<div class="stat"><small>'+k+'</small><b class="'+(i===3?'green':'')+'">'+v+'</b><small>'+t+'</small></div>').join(''));
  txt('method',notes?'按说明文档的顺序先取共识。高斯再补偿高频并进行 H5 裁幅校正。泊松 λ=10 保留共识，λ=25、50 增益为 1.05。':'复算仓库 12 组总表。高斯逐次补偿高频并做 H5 校正，最后平均。泊松用三次计数拆分训练的共识，各档高频增益均为 1.05。');
  const p10=datasets.map(ds=>{
    const p=data.matrix.find(r=>r.job==='p10'&&r.dataset===ds);
    return ds+' '+signed(p['consensus_'+metric]-p['combo_'+metric],metric==='psnr'?4:5)+(metric==='psnr'?' dB':'');
  });
  txt('p10','泊松 λ=10 单项对照 · 关闭高频补偿相对开启时的 '+label+' 变化为 '+p10.join('，')+'。');
  const prefix='/api/combo/'+(notes?'notes_':'');
  el('matrixCSV').href=prefix+'matrix.csv';el('detailCSV').href=prefix+'per_image.csv';
}
function chart(){
  const field='delta_'+metric, scale=Math.max(1e-8,...matrix().map(g=>Math.abs(g[field])));
  const n=metric==='psnr'?3:5;
  txt('axis','点击条形选择组别 · 两图共用刻度 · Δ'+metric.toUpperCase()+(metric==='psnr'?' (dB)':''));
  set('chart',['g','p'].map(type=>{
    const bars=jobs.filter(j=>j[0]===type).map(j=>datasets.map((ds,i)=>{
      const v=group(ds,j)[field],active=ds===dataset&&j===job;
      const caption=jobName(j)+' · '+ds+' '+signed(v,n);
      return '<button aria-label="'+caption+'" title="'+caption+'" class="bar '+(active?'on':'')+'" data-job="'+j+'" data-set="'+ds+'"><span>'+(type==='g'?'σ':'λ')+' = '+j.slice(1)+'</span><span class="track"><i class="fill '+(v<0?'down':i?'blue':'green')+'" style="width:'+100*Math.abs(v)/scale+'%"></i></span><strong>'+signed(v,n)+'</strong></button>';
    }).join('')).join('');
    return '<div class="subchart"><h3>'+(type==='g'?'裁幅高斯 · 共识与 H5':'泊松 · 计数拆分与共识')+'</h3>'+bars+'</div>';
  }).join(''));
}
function table(){
  txt('winLabel',metric.toUpperCase()+' 提升');
  set('matrix',matrix().map(m=>'<tr class="'+(m.job===job&&m.dataset===dataset?'on':'')+'"><td>'+m.dataset+'</td><td><button data-job="'+m.job+'" data-set="'+m.dataset+'">'+jobName(m.job)+'</button></td>'+
    [fix(m.baseline_psnr),fix(m.combo_psnr),value(m.delta_psnr,3),'['+fix(m.ci_low)+', '+fix(m.ci_high)+']',fix(m.baseline_ssim,5),fix(m.combo_ssim,5),value(m.delta_ssim,5),wins(m)+' / '+m.images].map(x=>'<td>'+x+'</td>').join('')+'</tr>').join(''));
}
function showDeclines(current){
  const lost=data.rows.filter(r=>diff(r,'ssim')<0);
  el('declines').hidden=!lost.length;
  set('declines','<small>SSIM 下降的 '+lost.length+' 条记录 · 点击查看</small>'+lost.map(r=>
    '<button data-row="'+data.rows.indexOf(r)+'" aria-pressed="'+(current===r)+'" title="'+r.dataset+' · ΔSSIM '+signed(diff(r,'ssim'),6)+'">'+jobName(r.job)+' · '+r.image+'</button>'
  ).join(''));
}
function showImage(){
  const rows=data.rows.filter(r=>r.dataset===dataset&&r.job===job);
  index=(index+rows.length)%rows.length;
  const r=rows[index],g=group(),gaussian=job[0]==='g';
  showDeclines(r);
  el('dataset').value=dataset;el('condition').value=job;
  set('image',rows.map((im,i)=>opt(i,im.image)).join(''));el('image').value=index;
  txt('selection',dataset+' · '+jobName(job)+' · '+r.image);
  txt('sample','组平均提升 '+score(g['delta_'+metric],true)+' · '+wins(g)+'/'+g.images+' 张 '+metric.toUpperCase()+' 改善');
  const src='/api/combo/'+r.preview_slug+'/', combo=notes?'notes':'combo';
  const labels=[['clean','无噪声原图','仅用于评分'],['noisy','噪声图','共享输入'],['baseline',gaussian?'单次基线 · 第 1 次':'原始空间配对',(gaussian?'三次评分均值 ':'')+score(r['baseline_'+metric])],['consensus','三次共识',score(r['consensus_'+metric])],[combo,'整合结果',score(val(r,metric))]];
  const raw=data.stage==='paired'?'.webp':'.png', ready=data.stage!=='paired'||data.preview_ready||(index===0&&job.endsWith('50'));
  const srcExt=(data.webp?'.webp':'.png')+'?v='+data.finished_at;
  set('readout',labels.map(([file,label,sub])=>'<figure>'+(ready?'<a target="_blank" rel="noopener" href="'+src+file+raw+'?v='+data.finished_at+'"><img width="256" height="256" style="height:auto" alt="'+r.image+' '+label+'" src="'+src+file+srcExt+'"></a>':'<small>预览同步中</small>')+'<figcaption>'+label+'<small>'+sub+'</small></figcaption></figure>').join(''));
  el('reveal').hidden=!ready||data.stage==='paired';
  if(el('reveal').hidden)el('zoom').hidden=true;
  set('selectedDelta','ΔPSNR '+value(diff(r,'psnr'),4)+' dB　 ΔSSIM '+value(diff(r,'ssim'),5));
  const max=Math.max(1e-8,...rows.map(x=>Math.abs(diff(x,metric))));
  set('perplot',rows.map((x,i)=>{
    const v=diff(x,metric),title=x.image+' '+signed(v,metric==='psnr'?4:6);
    return '<button aria-pressed="'+(index===i)+'" aria-label="'+title+'" title="'+title+'" data-idx="'+i+'"><span class="col"><i class="'+(v<0?'negative':'')+'" style="height:'+Math.max(2,64*Math.abs(v)/max)+'px"></i></span><span>'+x.image.slice(-2)+'</span></button>';
  }).join(''));
  txt('plotKey','逐图 Δ'+metric.toUpperCase()+' · 柱高表示变化幅度，橙色表示下降。点击编号切换，点击预览查看'+(raw==='.png'?' PNG。':'压缩图。'));
  if(!el('zoom').hidden){
    el('before').src=src+'baseline.png';el('after').src=src+combo+'.png';
  }
}
function render(){
  mark('metric',metric);mark('protocol',notes?'notes':'archive');
  stats();chart();table();showImage();
}
el('protocol').onclick=e=>{if(e.target.dataset.value){notes=e.target.dataset.value==='notes';render()}};
el('metric').onclick=e=>{if(e.target.dataset.value){metric=e.target.dataset.value;render()}};
el('declines').onclick=e=>{
  const selected=data.rows[e.target.dataset.row];
  if(!selected)return;
  metric='ssim';dataset=selected.dataset;job=selected.job;
  index=data.rows.filter(r=>r.dataset===dataset&&r.job===job).indexOf(selected);
  render();el('inspect').scrollIntoView({block:'start',behavior:'smooth'});
};
for(const id of ['matrix','chart']){
  el(id).onclick=e=>{const b=e.target.closest('button');if(b)select(b.dataset.set,b.dataset.job,id==='matrix')};
}
el('dataset').onchange=e=>select(e.target.value,job);
el('condition').onchange=e=>select(dataset,e.target.value);
el('image').onchange=e=>{index=Number(e.target.value);showImage()};
el('prev').onclick=()=>{index--;showImage()};el('next').onclick=()=>{index++;showImage()};
el('perplot').onclick=e=>{const b=e.target.closest('button');if(b){index=Number(b.dataset.idx);showImage()}};
el('wipe').oninput=e=>el('compare').style.setProperty('--cut',e.target.value+'%');
el('reveal').onclick=()=>{
  el('zoom').hidden=!el('zoom').hidden;el('reveal').setAttribute('aria-expanded',!el('zoom').hidden);
  txt('reveal',el('zoom').hidden?'滑动对比基线与组合':'收起对比');showImage();
};
set('condition',jobs.map(j=>opt(j,jobName(j))).join(''));
async function update(){
  try{
    const response=await fetch('/api/combo',{cache:'no-store'});
    if(!response.ok)throw Error('HTTP '+response.status);
    const incoming=await response.json();
    if(incoming.state==='completed'&&incoming.rows){
      data=incoming;
      const count=data.audit.filter(a=>a.within_tolerance).length;
      const phase = incoming.checked!=null?'云端复核 '+incoming.checked+' / 252':incoming.transfer!=null?'预测同步 '+incoming.transfer+'%':'云端复核待完成';
      txt('runstate',data.stage==='paired'?'● 统计完成 · '+phase:'● 评测已完成');
      txt('audit','归档方案核对 · '+count+'/12 组与原总表在容差内一致。PSNR 容差 0.00002 dB，SSIM 容差 0.000002。');
      txt('updated','服务器完成时间 '+new Date(data.finished_at*1000).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai',hour12:false})+'（北京时间） · CPU 评测 '+fix(data.elapsed_seconds,1)+' 秒 · 已核验 '+data.manifest_verified_files+' 个输入文件');
      if(data.stage==='paired'){
        txt('updated','本机已从预测重算逐图指标，服务器已核对 252 条记录，并重算均值、胜图数和置信区间。同步期间展示压缩预览。');
        setTimeout(update,incoming.checked!=null?15000:90000);
      }
      render();
      el('status').hidden=true;el('results').hidden=false;el('downloads').hidden=false;
      return;
    }
    const stages={preparing:'正在同步实验输入',verifying:'正在核对输入文件',running:'正在计算组合与逐图指标',failed:'评测中断，正在等待恢复'};
    const label=stages[incoming.state]||'正在汇总';
    txt('runstate',label);
    txt('statusText',label+' · 已完成 '+incoming.processed+' / 252 条配对记录，'+incoming.groups+' / 12 组。每 5 秒自动更新。');
    if(incoming.state==='running')el('progress').value=incoming.processed;
    else el('progress').removeAttribute('value');
  }catch(error){
    txt('runstate','等待连接');txt('statusText','暂时无法读取整合实验结果，5 秒后重试。');
  }
  setTimeout(update,5000);
}
update();
