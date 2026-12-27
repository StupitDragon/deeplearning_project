'use strict';
const byId=id=>document.getElementById(id);
const set=(id,s)=>{byId(id).textContent=s};
const jobs=['g10','g25','g50','p10','p25','p50'];
const arms={x:'去掉 X',h5:'去掉 H5',split:'去掉泊松拆分',full:'完整方案'};
const noise=j=>(j[0]==='g'?'σ = ':'λ = ')+j.slice(1);
const date=t=>new Date(t*1000).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai',hour12:false});
let dataset='Kodak24',metric='psnr',data;
const unit=()=>metric==='psnr'?' dB':'';
const num=(x,sign=false)=>{
  if(x==null)return '—';
  const prec=metric==='psnr'?4:5;
  return (x>0&&sign?'+':'')+(x!==0&&Math.abs(x)<0.5*10**-prec?x.toExponential(2):x.toFixed(prec));
};
const color=x=>x<0?'drop':x>0?'up':'muted';
const change=x=>'<span class="'+color(x)+'">'+num(x,true)+'</span>';
const field=(r,key)=>r[key+'_'+metric];
const complete=r=>r.n===r.total;
const second=j=>j.startsWith('g')?'h5':'split';
const retained=r=>r.removed==='x'?(r.job.startsWith('g')?'H5':'泊松拆分'):
  r.job==='p10'?'X（仅共识）':'X';
function progress(){
  const t=data.training||{},done=data.state==='completed'&&data.verified;
  const issue={score_error:'评分中断，正在重试',train_error:'补训中断，正在重试',stale:'超过 5 分钟未收到新进度'}[data.state];
  const f=t.total&&t.done===t.total?1:((t.done||0)+((t.step||0)/(t.steps||1500)))/(t.total||252);
  const verified=data.verified;
  byId('progress').style.width=(done?100:Math.min(f*100,100))+'%';
  byId('progress').parentElement.setAttribute('aria-label','泊松补训进度 '+(100*f).toFixed(2)+'%');
  set('status',issue?'● 检查任务状态':done?'● 全部完成':data.state==='preparing'?'● 计算中':t.state==='completed'?'● 核验结果':'● 补训中 · 15 秒刷新');
  byId('alert').hidden=!issue;
  set('alert',issue||'');
  set('trainTitle',done?'已完成 24 组消融对照':'泊松未拆分补训　'+(t.done||0)+' / '+(t.total||252)+' 次');
  set('paired',data.completed_groups+' / 24 组完成　·　'+data.paired+' / '+data.expected+' 条配对记录');
  const step=t.state==='building_bank'?'正在建像素库':'第 '+t.step+' / '+t.steps+' 步';
  set('current',done?'全部 252 份新增预测与 504 条配对记录已核验':t.state==='completed'?'补训完成，正在检查末批预测':t.image?
    [t.dataset,noise(t.job),t.image,'种子 '+t.seed,step].join('　·　'):'等待首次进度');
  const eta=t.eta_seconds>0&&t.updated?date(t.updated+t.eta_seconds):null;
  set('eta',verified?'完成于 '+date(data.updated)+'（北京时间）':issue?'预计时间暂不可用':
    eta?(t.done?'预计补训完成　':'首轮估算　')+eta+'（北京时间）':'正在估算剩余时间');
  set('updated','最近评分 '+date(data.updated||data.now)+'　·　训练状态更新 '+(t.updated?date(t.updated):'等待中')+'（北京时间）');
}
function cards(){
  const sub={x:'移除共识和高频补偿',h5:'仅适用于裁幅高斯',split:'仅适用于泊松计数'};
  byId('cards').innerHTML=['x','h5','split'].map(arm=>{
    const rows=data.matrix.filter(r=>r.removed===arm), ready=rows.filter(complete);
    const count=rows.reduce((s,r)=>s+r.n,0), total=rows.reduce((s,r)=>s+r.total,0);
    const text=ready.length?'移除后 '+ready.filter(r=>field(r,'delta')<0).length+' / '+ready.length+' 个已完成组的 '+metric.toUpperCase()+' 下降':
      '每张图补齐种子 1、2 后计入';
    return '<section class="stat" style="--c:var(--'+arm+')"><div class="stathead"><strong>'+arms[arm]+'</strong><span>'+sub[arm]+'</span></div>'+
      '<b>'+ready.length+' / '+rows.length+'<small>组　'+count+' / '+total+' 条</small></b><small>'+text+'</small></section>';
  }).join('');
}
function axis(ticks){
  return '<div class="axis" aria-hidden="true"><span></span><div class="ticks">'+ticks.map(([pos,s])=>'<span style="left:'+pos+'%">'+s+'</span>').join('')+'</div></div>';
}
function bar(arm, label, v, left, width, delta, stage, info){
  const detail=info||num(v,delta)+unit();
  return '<div class="barline'+(stage?' stage':'')+'" style="--c:var(--'+arm+')" role="img" aria-label="'+label+' '+detail+'" title="'+label+' · '+detail+'">'+
    '<div class="barspace'+(delta?' diff':'')+'">'+(v==null?'':'<span class="bar" style="left:'+left+'%;width:'+width+'%;'+(delta?'background:var(--'+(v<0?'red':'green')+');':'')+'"></span>')+'</div>'+
    '<output>'+(v==null?detail:num(v,delta)+(stage?' ★':''))+'</output></div>';
}
function charts(rows){
  const label=metric.toUpperCase();
  set('absolute',dataset+' · '+label+unit());
  set('relative','移除后 − 完整方案　Δ'+label+unit());
  const max=metric==='psnr'?40:1;
  const vals=rows.filter(r=>r.n).map(r=>field(r,'delta'));
  const step=10**Math.floor(Math.log10(Math.max(...vals.map(Math.abs),1e-6)/3));
  const tick=[1,2,2.5,5,10].map(k=>k*step).find(v=>v*3>=Math.max(...vals.map(Math.abs)));
  const lo=Math.min(-1,Math.floor(Math.min(...vals)/tick)), hi=Math.max(1,Math.ceil(Math.max(...vals)/tick));
  const pos=v=>100*(v/tick-lo)/(hi-lo), origin=pos(0);
  let left=axis([0,1,2,3,4].map(i=>[i*25,max*i/4]));
  let right=axis(Array.from({length:hi-lo+1},(_,i)=>[pos((i+lo)*tick),Number(((i+lo)*tick).toPrecision(4))]));
  byId('changes').style.setProperty('--zero',origin+'%');
  for(const j of jobs){
    const armsHere=['x',second(j)].map(k=>rows.find(r=>r.job===j&&r.removed===k));
    const base=field(armsHere[0],'full'), name=noise(j);
    const lane='<div class="lane"><b>'+name+'</b><div class="rows">';
    left+=lane+bar('full',name+' 完整方案',base,0,100*base/max,false,false);
    right+=lane;
    for(const r of armsHere){
      const a=r.removed,v=field(r,'value'),d=field(r,'delta');
      const hint=name+' '+arms[a];
      left+=bar(a,hint,complete(r)?v:null,0,100*v/max,false,false,complete(r)?null:r.n+' / '+r.total);
      right+=bar(a,hint,d,r.n?Math.min(origin,pos(d)):0,r.n?Math.abs(pos(d)-origin):0,true,!complete(r),r.n?null:'待配对');
    }
    left+='</div></div>';right+='</div></div>';
  }
  byId('bars').innerHTML=left;byId('changes').innerHTML=right;
  const ready=rows.filter(complete);
  const above=ready.filter(r=>field(r,'vs_base')>0).length;
  const weakest=ready.sort((a,b)=>field(a,'delta')-field(b,'delta'))[0];
  const condition=(weakest.job[0]==='g'?'高斯 ':'泊松 ')+noise(weakest.job);
  set('insight',dataset+' 已完成的 '+ready.length+' 组对照中，有 '+above+' 组移除一项后 '+label+' 仍高于原始基线。'+
      '与完整方案相比，'+condition+' '+arms[weakest.removed]+' 的 Δ'+label+' 最低，为 '+
      num(field(weakest,'delta'),true)+unit()+'。每档差值图的上条表示去掉 X，下条表示去掉 H5 或泊松拆分。'+
      (ready.length<rows.length?'★ 表示仅统计已配对的部分图像。':''));
  byId('downloadChart').href='/api/ablation/'+metric+'.svg';
}
function table(id,headers,rows){
  const el=byId(id);
  el.querySelector('thead').innerHTML='<tr>'+headers.map(s=>'<th scope="col">'+s+'</th>').join('')+'</tr>';
  el.querySelector('tbody').innerHTML=rows.map(row=>'<tr>'+row.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('');
}
function tables(rows){
  const m=metric.toUpperCase();
  set('tableTitle',dataset+' · '+m+' 配对结果'+unit());
  table('scores',['噪声','移除项 → 保留项','已配对','完整方案','移除后','相对完整方案','95% 差值区间','原始基线','相对原始基线','移除后更好'],
    rows.map(r=>{
      const c=complete(r);
      const common=[(r.job[0]==='g'?'高斯 ':'泊松 ')+noise(r.job),'<span class="dot" style="--c:var(--'+r.removed+')"></span>'+arms[r.removed].slice(2).trim()+' → '+retained(r),r.n+' / '+r.total+(!c&&r.n?' ★':'')];
      if(!r.n)return common.concat(['—','待配对','—','—','—','—','—']);
      return common.concat([num(field(r,'full')),num(field(r,'value')),change(field(r,'delta')),
        c?'['+num(field(r,'lo'))+', '+num(field(r,'hi'))+']':'—',num(field(r,'baseline')),change(field(r,'vs_base')),field(r,'wins')+' / '+r.n]);
    }));
  table('single',['数据集','噪声','已配对','拆分 '+m,'不拆分 '+m,'不拆分 − 拆分'],
    data.single.map(r=>[r.dataset,noise(r.job),r.n,num(field(r,'full')),num(field(r,'value')),change(field(r,'delta'))]));
}
function render(){
  if(!data.matrix.length)return;
  for(const [id,active] of [['dataset',dataset],['metric',metric]]){
    byId(id).querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.key===active));
  }
  const rows=data.matrix.filter(r=>r.dataset===dataset);
  cards();charts(rows);tables(rows);
  byId('exports').hidden=false;byId('results').hidden=false;
}
for(const id of ['dataset','metric']){
  byId(id).onclick=e=>{
    const key=e.target.dataset.key;
    if(!key)return;
    if(id==='dataset')dataset=key;else metric=key;
    render();
  };
}
async function refresh(){
  try{
    const r=await fetch('/api/ablation',{cache:'no-store'});
    if(!r.ok)throw Error('HTTP '+r.status);
    const next=await r.json();
    const changed=!data||next.updated!==data.updated||next.state!==data.state;
    data=next;
    progress();
    if(changed)render();
    if(next.state==='completed'&&next.verified)return;
  }catch(e){
    set('status','● 正在重连');
    byId('alert').hidden=false;
    set('alert','暂时无法更新进度，15 秒后重试。已显示的结果会保留。');
    if(data)data.state='offline';
  }
  setTimeout(refresh,15000);
}
refresh();
