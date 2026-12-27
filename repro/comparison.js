(function(root){
  const PAPER={psnr:29.88,ssim:0.8376,url:'https://openaccess.thecvf.com/content/CVPR2026/papers/Zhao_Zero-Shot_Image_Denoising_via_Hybrid_Prior-Guided_Pseudo_Sample_Generation_CVPR_2026_paper.pdf#page=5'};
  const esc=s=>String(s??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  function comparison(job){
    const rows=job?.summary||[];
    const complete=job?.state==='completed'&&rows.length===24&&rows.every(r=>Number.isFinite(r.psnr)&&Number.isFinite(r.ssim))&&new Set(rows.map(r=>r.image)).size===24;
    if(!complete)return {complete:false,count:rows.length};
    const mean=k=>rows.reduce((v,r)=>v+r[k],0)/rows.length;
    const psnr=mean('psnr'),ssim=mean('ssim');
    return {complete:true,count:rows.length,psnr,ssim,deltaPsnr:psnr-PAPER.psnr,deltaSsim:ssim-PAPER.ssim};
  }
  const signed=(n,d)=>(n>=0?'+':'')+n.toFixed(d);
  function bars(actual,paper,max,label,digits){
    return `<div class="compare-panel"><h3>${label} <small>越高越好</small></h3><div class="bar-label">论文 <strong>${paper.toFixed(digits)}</strong></div><div class="bar-track"><div class="bar-fill paper" style="width:${paper/max*100}%"></div></div><div class="bar-label">本次复现 <strong>${actual.toFixed(digits)}</strong></div><div class="bar-track"><div class="bar-fill actual" style="width:${actual/max*100}%"></div></div><small>横轴从 0 开始，范围 0–${max}；精确差值见下表</small></div>`;
  }
  function renderComparison(job){
    if(!job)return '';
    const r=comparison(job);
    if(!r.complete)return `<section class="card"><h2>与论文对比</h2><p>已完成 ${r.count}/24 张；全量结果确认后显示最终对比。</p></section>`;
    const c=job.config||{};
    const configs=[['评测数据','Kodak24，Gaussian σ=25','Kodak24，Gaussian σ='+c.sigma,'一致'],['评价图像','256×256 中心裁剪',c.crop+'×'+c.crop+' 中心裁剪','一致'],['每张训练步数','1500',c.steps,'一致'],['优化器','Adam',c.optimizer,'不同'],['相似度图像块','7×7',c.patch_size+'×'+c.patch_size,'不同'],['像素库候选 K','10',c.K,'不同'],['采样候选 M','1024',c.candidates,'一致'],['高斯采样标准差','10',c.sampling_sigma,'一致'],['随机种子','固定种子；文中未给出具体数值',c.seed+' + 图像索引','噪声样本未保证相同']];
    return `<section class="card comparison"><small>COMPLETED / PAPER COMPARISON</small><h2>复现结果 vs. 论文</h2><p>Kodak24 · Gaussian σ=25 · 24 张图像均值 · 256×256 中心裁剪 · 每张 1500 步</p><div class="grid">${bars(r.psnr,PAPER.psnr,35,'PSNR (dB)',4)}${bars(r.ssim,PAPER.ssim,1,'SSIM',4)}</div><div class="table-wrap"><table><caption>最终指标对比</caption><thead><tr><th>指标</th><th>论文表 1 · ZS-HPD</th><th>本次复现</th><th>差值（复现 − 论文）</th></tr></thead><tbody><tr><td>平均 PSNR (dB)</td><td>29.88</td><td>${r.psnr.toFixed(4)}</td><td class="negative">${signed(r.deltaPsnr,4)} dB</td></tr><tr><td>平均 SSIM</td><td>0.8376</td><td>${r.ssim.toFixed(4)}</td><td class="positive">${signed(r.deltaSsim,4)}</td></tr></tbody></table></div><p class="compare-note">本次 PSNR 比论文低 ${Math.abs(r.deltaPsnr).toFixed(4)} dB，SSIM 高 ${r.deltaSsim.toFixed(4)}。这是官方发布代码配置下的单次全量结果；两项指标结论不同，不能据此判断整体优于论文。</p><details open><summary>评测设置与配置差异</summary><div class="table-wrap"><table><thead><tr><th>项目</th><th>论文 §4.1 / §4.2</th><th>本次运行</th><th>说明</th></tr></thead><tbody>${configs.map(row=>'<tr>'+row.map(v=>`<td>${esc(v)}</td>`).join('')+'</tr>').join('')}</tbody></table></div><p class="muted">裁剪尺寸与论文一致。其余差异可能影响结果，但本次未做控制变量实验，不能将差距归因于某个参数。CPU 总耗时也不与论文不同硬件或仅采样耗时直接比较。</p></details><p><a href="${PAPER.url}" target="_blank" rel="noopener">来源：论文表 1（PDF 第 5 页 / 会议页码 22652）</a> · 配置见 §4.1，评价裁剪见 §4.2。论文仅给出数据集汇总值，不虚构逐图论文结果。</p></section>`;
  }
  root.renderComparison=renderComparison;
  if(typeof module!=='undefined'&&module.exports)module.exports={comparison,renderComparison,PAPER};
})(typeof window!=='undefined'?window:globalThis);
