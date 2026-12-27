"""Run released ZS-HPD functions unchanged, with observability and resume."""
import argparse
import hashlib
import json
import random
import sys
import time
import traceback
from pathlib import Path
from monitor import ROOT, RUNS, write_status
from dataset_check import validate_kodak_dimensions

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sigma', type=int, default=25)
    p.add_argument('--steps', type=int, default=1500)
    p.add_argument('--limit', type=int, default=24)
    p.add_argument('--seed', type=int, default=3407)
    args = p.parse_args()
    job = RUNS / f'kodak24-sigma{args.sigma}-official'
    job.mkdir(parents=True, exist_ok=True)
    status = dict(title=f'Kodak24 / Gaussian σ={args.sigma} / 官方代码', state='loading', step=0,
                  total_steps=args.steps, image_count=args.limit, image_index=0,
                  note='官方代码复现；尚未宣称复现论文表格。AdamW、9×9 patch、K=8（sigma25）来自发布代码，与论文文字有差异。anchor batch=64 用于限制内存，会改变随机数分配。GT 仅计算评估指标。')
    def update(**kw):
        status.update(kw)
        status['updated_at'] = time.time()
        write_status(job / 'status.json', status)
    update(message='加载依赖和官方模块')
    try:
        import numpy as np
        import torch
        from PIL import Image
        from torchvision.transforms.functional import to_tensor, center_crop
        from torchvision.utils import save_image
        sys.path.insert(0, str(ROOT / 'upstream'))
        import denoise_syn as official
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        config = dict(source='https://github.com/qspang-swjtu/ZS-HPD', device='cpu', seed=args.seed,
                      torch=torch.__version__, noise='gaussian (official clamped)', sigma=args.sigma,
                      crop=256, steps=args.steps, optimizer='AdamW', lr=0.001,
                      milestones=[500, 1000], gamma=0.5, patch_size=9,
                      candidates=1024, K=8 if args.sigma >= 25 else 4,
                      sampling_sigma=15 if args.sigma > 25 else 10 if args.sigma == 25 else 8,
                      anchor_batch=64, similarity='l1', source_hashes={
                          f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                          for f in (ROOT / 'upstream').glob('*') if f.is_file()})
        write_status(job / 'config.json', config)
        update(config=config)
        images = sorted((ROOT / 'datasets' / 'Kodak24').glob('kodim*.png'))[:args.limit]
        if len(images) != args.limit:
            raise RuntimeError(f'数据集不完整: {len(images)} / {args.limit}')
        dimensions = {f.name: validate_kodak_dimensions(f) for f in images}
        config['original_dimensions'] = dimensions
        config['dataset_source'] = 'https://github.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite'
        write_status(job / 'config.json', config)
        update(config=config)
        summary_path = job / 'summary.json'
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else []
        finished = {r['image'] for r in summary}
        for index, file in enumerate(images, 1):
            if file.name in finished:
                continue
            start = time.time()
            random.seed(args.seed + index - 1)
            np.random.seed(args.seed + index - 1)
            torch.manual_seed(args.seed + index - 1)
            clean = center_crop(to_tensor(Image.open(file).convert('RGB')), [256, 256]).unsqueeze(0)
            noisy = official.add_noise(clean, 'gaussian', args.sigma)
            save_image(clean, job / 'clean.png')
            save_image(noisy, job / 'noisy.png')
            metrics_path = job / 'metrics.jsonl'
            ckpt = job / 'checkpoint.pt'
            resume = torch.load(ckpt, map_location='cpu', weights_only=False) if ckpt.exists() else None
            if resume and resume['image'] != file.name:
                resume = None
            if not resume:
                metrics_path.write_text('')
            update(state='building_bank', image=file.name, image_index=index, image_count=len(images),
                   step=0, message='构建固定像素库；训练过程中不更新')
            ds = official.content_aware_downsample_larger_region(noisy)
            bank_start = time.time()
            bank = resume['bank'] if resume else official.build_random_blank(
                noisy, config['patch_size'], config['K'], num_random_candidates_per_anchor=1024,
                similarity_metric='l1', anchor_processing_batch_size=64,
                sigma=config['sampling_sigma'], device=noisy.device)
            bank_seconds = resume['bank_seconds'] if resume else time.time() - bank_start
            model = official.network(3)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[500, 1000], gamma=0.5)
            begin, offset = 0, 0.0
            if resume:
                model.load_state_dict(resume['model'])
                optimizer.load_state_dict(resume['optimizer'])
                scheduler.load_state_dict(resume['scheduler'])
                torch.set_rng_state(resume['rng'])
                begin, offset = resume['step'], resume['elapsed']
                rows = [json.loads(s) for s in metrics_path.read_text().splitlines() if s.strip()]
                metrics_path.write_text(''.join(json.dumps(r)+'\n' for r in rows if r['step'] <= begin))
            initial_psnr = float(10 * torch.log10(1 / torch.mean((clean-noisy)**2)))
            update(state='training', step=begin, message=f'训练中 · 噪声 PSNR {initial_psnr:.3f} dB · 像素库 {bank_seconds:.1f}s')
            for step in range(begin, args.steps):
                a, b = official.random_noisy(noisy, bank, M=config['K'])
                d1, d2 = ds[:2] if step % 2 == 0 else ds[2:]
                loss = official.train_pipeline(model, optimizer, d1, d2, a, b)
                scheduler.step()
                elapsed = offset + time.time() - start
                if step == 0 or (step+1) % 10 == 0 or step+1 == args.steps:
                    psnr, denoised, ssim = official.test_pipeline(model, noisy, clean)
                    row = dict(step=step+1, image=file.name, loss=loss, psnr=float(psnr),
                               ssim=float(ssim), elapsed=elapsed, lr=optimizer.param_groups[0]['lr'])
                    with metrics_path.open('a') as f:
                        f.write(json.dumps(row, allow_nan=False)+'\n')
                    print(json.dumps(row), flush=True)
                    save_image(denoised, job / 'denoised.tmp.png')
                    (job / 'denoised.tmp.png').replace(job / 'denoised.png')
                    update(state='training', step=step+1)
                if (step+1) % 100 == 0 or step+1 == args.steps:
                    torch.save(dict(image=file.name, step=step+1, model=model.state_dict(),
                                    optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                    rng=torch.get_rng_state(), bank=bank, bank_seconds=bank_seconds,
                                    elapsed=elapsed), job / 'checkpoint.tmp')
                    (job / 'checkpoint.tmp').replace(ckpt)
            psnr, denoised, ssim = official.test_pipeline(model, noisy, clean)
            save_image(denoised, job / file.name)
            torch.save(model.state_dict(), job / (file.stem+'.pt'))
            (job / (file.stem+'-metrics.jsonl')).write_bytes(metrics_path.read_bytes())
            summary.append(dict(image=file.name, initial_psnr=initial_psnr, psnr=float(psnr),
                                ssim=float(ssim), seconds=offset+time.time()-start, bank_seconds=bank_seconds))
            write_status(summary_path, summary)
            print('IMAGE_COMPLETE '+json.dumps(summary[-1]), flush=True)
            del model, optimizer, scheduler, bank, ds, a, b, denoised, resume
        update(state='completed', step=args.steps, message=f'{len(summary)} 张完成 · 平均 PSNR {np.mean([r["psnr"] for r in summary]):.3f} dB · SSIM {np.mean([r["ssim"] for r in summary]):.4f}')
    except Exception as e:
        update(state='failed', message=f'{type(e).__name__}: {e}')
        traceback.print_exc()
        raise

if __name__ == '__main__':
    main()
