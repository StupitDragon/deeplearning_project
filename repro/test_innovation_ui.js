const assert=require('node:assert/strict');
const {aggregate}=require('./innovation.js');
const rows=[{image:'a',arm:'fixed',psnr:20,ssim:.7,match_precision:.5,match_rmse:.1,effective_seconds:100,timing:{update_seconds:0,gt_eval_seconds:1}},{image:'a',arm:'unfiltered',psnr:21,ssim:.71,match_precision:.6,match_rmse:.09,effective_seconds:110,timing:{update_seconds:10,gt_eval_seconds:1}}];
assert.equal(aggregate(rows).pairedCount,0);
rows.push({...rows[1],arm:'confidence',psnr:22,timing:{update_seconds:12,gt_eval_seconds:1}});
const r=aggregate(rows);assert.equal(r.pairedCount,1);assert.equal(r.arms.confidence.psnr,22);assert.equal(r.arms.confidence.deltaPsnr,2);assert.equal(r.arms.fixed.deltaPsnr,0);
console.log('innovation UI: incomplete triplets excluded; paired deltas correct');
