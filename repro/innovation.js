(function(root){
const ARMS=['fixed','unfiltered','confidence'],LABEL={fixed:'固定像素库',unfiltered:'无筛选更新',confidence:'置信度更新'},COLOR={fixed:'#a6b8dd',unfiltered:'#f3b570',confidence:'#54dbbd'};
const esc=s=>String(s??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=(x,d=3)=>Number.isFinite(x)?x.toFixed(d):'—';
const pct=x=>Number.isFinite(x)?(x*100).toFixed(2)+'%':'—';
function mean(rows,fn){let r=rows.map(fn).filter(Number.isFinite);return r.length?r.reduce((a,b)=>a+b,0)/r.length:null}
function aggregate(summary){
 const images=[...new Set(summary.map(r=>r.image))].filter(image=>ARMS.every(a=>summary.some(r=>r.image===image&&r.arm===a)));
 const base=summary.filter(r=>images.includes(r.image)&&r.arm==='fixed');let arms={};
 for(const a of ARMS){let rows=summary.filter(r=>images.includes(r.image)&&r.arm===a);arms[a]={count:rows.length,
  psnr:mean(rows,r=>r.psnr),ssim:mean(rows,r=>r.ssim),precision:mean(rows,r=>r.match_precision),rmse:mean(rows,r=>r.match_rmse),
  self:mean(rows,r=>r.self_match_rate),duplicate:mean(rows,r=>r.duplicate_rate),matches:mean(rows,r=>r.evaluated_matches),
  updateSeconds:mean(rows,r=>r.timing?.update_seconds),evalSeconds:mean(rows,r=>r.timing?.gt_eval_seconds),effectiveSeconds:mean(rows,r=>r.effective_seconds),
  acceptance:mean(rows,r=>mean(r.update_events||[],e=>e.acceptance_rate)),
  badPersistence:mean(rows,r=>mean(r.update_events||[],e=>e.bad_match_persistence)),
  deltaPsnr:mean(rows,r=>r.psnr-base.find(b=>b.image===r.image).psnr)};}
 return {pairedCount:images.length,arms};
}
function chart(curves,key,title,maxStep){
 const all=ARMS.flatMap(a=>(curves[a]||[]).filter(r=>Number.isFinite(r[key])));if(!all.length)return `<h3>${title}</h3><p class="muted">等待真实记录</p>`;
 let lo=Math.min(...all.map(r=>r[key])),hi=Math.max(...all.map(r=>r[key]));if(hi===lo){lo-=.01;hi+=.01;}
 let paths=ARMS.map(a=>{let rows=(curves[a]||[]).filter(r=>Number.isFinite(r[key]));let pts=rows.map(r=>`${48+r.step/maxStep*300},${195-(r[key]-lo)/(hi-lo)*155}`).join(' ');return `<polyline points="${pts}" fill="none" stroke="${COLOR[a]}" stroke-width="2"/>`}).join('');
 return `<h3>${title}</h3><svg viewBox="0 0 380 240"><path d="M48 30V195H348" fill="none" stroke="#627894"/><text x="1" y="35">${hi.toFixed(3)}</text><text x="1" y="195">${lo.toFixed(3)}</text><text x="48" y="225">0</text><text x="280" y="225">${maxStep} step</text>${paths}</svg>`;
}
function render(j){
 const summary=j.summary||[],r=aggregate(summary),cfg=j.config||{},total=j.image_count||24;
 const currentCounts=summary.filter(x=>x.image===j.image).length;
 const workPerImage=(cfg.warmup||500)+3*((j.total_steps||1500)-(cfg.warmup||500));
 const completedWork=r.pairedCount*workPerImage;
 const inImage=j.state==='completed'?0:(j.arm==='warmup'?(j.step||0):((cfg.warmup||500)+currentCounts*((j.total_steps||1500)-(cfg.warmup||500))+(summary.some(x=>x.image===j.image&&x.arm===j.arm)?0:Math.max(0,(j.step||0)-(cfg.warmup||500)))));
 const progress=j.state==='completed'?100:Math.min(100,100*(completedWork+inImage)/(total*workPerImage));
 const eta=j.state==='completed'?'已完成':(Number.isFinite(j.eta_finish_at)?new Date(j.eta_finish_at*1000).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai'}):'等待可用估计');
 const rootPath='/runs/'+encodeURIComponent(j.id)+'/'+j.image_dir;
 return `<section class="card"><span class="pill">${esc(j.state)}</span><h2>Gaussian σ=${esc(cfg.sigma||50)} · Kodak24 三组对照</h2><p>${esc(j.message)}</p><progress max="100" value="${progress}"></progress><p>训练计算进度 ${progress.toFixed(1)}%（匹配耗时另计） · 完整配对 ${r.pairedCount}/${total} 张 · 已完成分支 ${summary.length}/${total*3}</p><div class="grid"><div class="metric">当前图像<div class="value">${esc(j.image||'等待')}</div></div><div class="metric">当前阶段<div class="value">${esc(LABEL[j.arm]||'共享预热')} · ${esc(j.step||0)}/${j.total_steps||1500}</div></div><div class="metric">预计结束（北京时间）<div class="value" style="font-size:19px">${esc(eta)}</div><small>根据实际速度动态估算，首次更新前误差较大</small></div></div><p class="muted">完成数量：${ARMS.map(a=>`${LABEL[a]} ${summary.filter(x=>x.arm===a).length}`).join(' · ')}。${r.pairedCount<4?'首轮 4 张配对仍在进行。':'已完成首轮 4 张配对检查点；继续预定全量，未更改阈值。'}</p></section>
 <section class="card"><h2>配对结果 · 相同 ${r.pairedCount} 张图像</h2><p class="muted">只纳入三组均已完成的图像；空白表示尚无结果。单组提前完成不会改变比较分母。</p><div class="table-wrap"><table><thead><tr><th>方法</th><th>PSNR (dB)</th><th>Δ vs 固定库</th><th>SSIM</th><th>阈值内匹配率</th><th>匹配 RMSE</th><th>更新耗时 / 图</th><th>等效耗时 / 图</th></tr></thead><tbody>${ARMS.map(a=>{let x=r.arms[a];return `<tr><td class="${a}">${LABEL[a]}</td><td>${fmt(x.psnr)}</td><td>${Number.isFinite(x.deltaPsnr)?(x.deltaPsnr>=0?'+':'')+fmt(x.deltaPsnr):'—'}</td><td>${fmt(x.ssim,4)}</td><td>${pct(x.precision)}</td><td>${fmt(x.rmse,5)}</td><td>${fmt(x.updateSeconds,1)} s</td><td>${fmt(x.effectiveSeconds,1)} s</td></tr>`}).join('')}</tbody></table></div><details><summary>匹配有效数量、退化诊断与评估开销</summary><div class="table-wrap"><table><thead><tr><th>方法</th><th>有效唯一匹配 / 图</th><th>自匹配率</th><th>重复率</th><th>提议实际接受率</th><th>旧错误匹配保留率</th><th>GT 评估耗时 / 图</th></tr></thead><tbody>${ARMS.map(a=>{let x=r.arms[a];return `<tr><td>${LABEL[a]}</td><td>${fmt(x.matches,0)}</td><td>${pct(x.self)}</td><td>${pct(x.duplicate)}</td><td>${pct(x.acceptance)}</td><td>${pct(x.badPersistence)}</td><td>${fmt(x.evalSeconds,1)} s</td></tr>`}).join('')}</tbody></table></div><p class="muted">接受率分母是每像素可替换的 4 个提议；全库替换率最多为其一半。旧错误匹配保留率只跟踪前次评估判为错误的候选身份，越低表示清除了更多旧错误，但不代表新候选一定正确。</p></details></section>
 <section class="card"><h2>当前图像 · 分支训练与匹配质量</h2><div class="legend">${ARMS.map(a=>`<span class="${a}">● ${LABEL[a]}</span>`).join('')}</div><div class="grid">${chart(j.curves||{},'psnr','PSNR · GT 仅评估',j.total_steps||1500)}${chart(j.curves||{},'match_precision','阈值内匹配率',j.total_steps||1500)}${chart(j.curves||{},'match_rmse','干净图块 RMSE',j.total_steps||1500)}</div><p class="muted">曲线从共享预热结束时开始。不同颜色对应同一图像的三个独立分支。</p><div class="grid"><div><h3>无噪声原图（仅用于评估）</h3><img alt="当前图像的无噪声原图" src="${rootPath}/clean.png" onerror="this.style.display='none'"></div><div><h3>噪声输入（训练像素来源）</h3><img alt="当前图像的噪声输入" src="${rootPath}/noisy.png" onerror="this.style.display='none'"></div></div><div class="grid">${ARMS.map(a=>`<div><h3 class="${a}">${LABEL[a]}</h3><img alt="${LABEL[a]}去噪预览，尚未启动的分支无图" src="${rootPath}/${a}-denoised.png?v=${Math.floor((j.step||0)/100)}" onerror="this.style.display='none'"></div>`).join('')}</div></section>
 <section class="card"><h2>候选更新记录 · 当前图像</h2><div class="table-wrap"><table><thead><tr><th>方法 / 步数</th><th>实际接受率</th><th>全库替换率</th><th>匹配耗时</th><th>筛选耗时</th><th>匹配率</th><th>旧错误保留率</th></tr></thead><tbody>${ARMS.flatMap(a=>(j.update_history?.[a]||[]).map(e=>`<tr><td>${LABEL[a]} / ${e.step}</td><td>${pct(e.acceptance_rate)}</td><td>${pct(e.replacement_rate)}</td><td>${fmt(e.matching_seconds,2)} s</td><td>${fmt(e.filter_seconds,3)} s</td><td>${pct(e.match_precision)}</td><td>${pct(e.bad_match_persistence)}</td></tr>`)).join('')||'<tr><td colspan="7">等待 500 步后的第一次评估 / 更新</td></tr>'}</tbody></table></div><div class="grid"><div><h3>置信度组 · 实际替换热图</h3><p class="muted">白色 = 该像素的 4 个可变候选全部替换，黑色 = 未替换。</p><img alt="置信度组实际替换热图，首次更新后生成" src="${rootPath}/confidence-acceptance.png?v=${Math.floor((j.step||0)/250)}" onerror="this.style.display='none'"></div><div><h3>筛选诊断</h3><pre>${esc(JSON.stringify(j.update_history?.confidence?.at(-1)?.diagnostics||'等待置信度分支',null,2))}</pre></div></div></section>
 <section class="card"><details><summary>不可变配置与当前分支共享状态指纹</summary><pre>${esc(JSON.stringify(cfg,null,2))}</pre><p>${esc(j.fork_hash||'预热完成后生成')}</p></details><details><summary>已完成逐图结果（${summary.length} 个分支）</summary><pre>${esc(summary.map(x=>`${x.image} / ${LABEL[x.arm]}: PSNR ${fmt(x.psnr)} dB, SSIM ${fmt(x.ssim,4)}, 匹配率 ${pct(x.match_precision)}, 更新 ${fmt(x.timing?.update_seconds,1)}s`).join('\n')||'暂无已完成分支')}</pre></details></section>`;
}

function duration(seconds){if(!Number.isFinite(seconds))return '等待估计';const minutes=Math.max(0,Math.ceil(seconds/60));return `${Math.floor(minutes/60)} 小时 ${minutes%60} 分钟`;}
function dateTime(seconds){return Number.isFinite(seconds)?new Date(seconds*1000).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai',hour12:false}):'等待估计';}
function renderEta(queue){
 if(!queue)return '<section class="card"><h2>预计完成时间</h2><p>等待服务器估计…</p></section>';
 const done=queue.state==='completed';
 return `<section class="card" style="border-color:#54dbbd"><h2>预计完成时间 · 整个实验队列</h2><div class="grid"><div class="metric">全部完成（北京时间）<div class="value">${done?'全部已完成':dateTime(queue.finish_at)}</div></div><div class="metric">预计剩余总时长<div class="value">${done?'0 小时 0 分钟':duration(queue.remaining_seconds)}</div></div></div><div class="table-wrap"><table><thead><tr><th>阶段</th><th>状态</th><th>预计剩余</th><th>预计完成（北京时间）</th></tr></thead><tbody>${(queue.stages||[]).map(x=>`<tr><td>σ=${x.sigma} · 三组 × 24 图</td><td>${x.state==='queued'?'排队中':x.state==='completed'?'已完成':esc(x.state)}</td><td>${duration(x.remaining_seconds)}</td><td>${x.state==='completed'?'已完成':dateTime(x.finish_at)}</td></tr>`).join('')}</tbody></table></div><p class="muted">每 5 秒自动更新。后续 σ=25 尚未启动时，按当前实测速率外推；实际完成时间会随训练和匹配耗时调整。</p></section>`;
}

async function update(){try{let response=await fetch('/api/innovation');if(!response.ok)throw Error(response.status);let data=await response.json();document.querySelector('#eta-overview').innerHTML=renderEta(data.queue);document.querySelector('#connection').textContent='连接正常 · '+new Date().toLocaleString('zh-CN');document.querySelector('#experiment').innerHTML=data.experiments.length?data.experiments.map(render).join(''):'<section class="card"><h2>正在准备实验</h2><p>训练服务启动后显示真实进度。尚无创新实验结果。</p></section>'}catch(e){document.querySelector('#connection').textContent='连接失败：'+e.message}}
if(typeof module!=='undefined'&&module.exports)module.exports={aggregate};
if(typeof document!=='undefined'){update();setInterval(update,5000)}
})(typeof window!=='undefined'?window:globalThis);
