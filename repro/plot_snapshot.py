"""Export SVG from actual dashboard records; no synthetic values."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

def plot(source, output):
    job = json.loads(Path(source).read_text(encoding='utf-8'))['jobs'][0]
    rows = job['metrics']
    svg = ET.Element('svg', xmlns='http://www.w3.org/2000/svg', width='1200', height='420', viewBox='0 0 1200 420')
    ET.SubElement(svg, 'rect', width='1200', height='420', fill='#0b1220')
    def text(x, y, label, size=14, color='#dce6f5'):
        e = ET.SubElement(svg, 'text', x=str(x), y=str(y), fill=color, **{'font-family':'Arial, sans-serif', 'font-size':str(size)})
        e.text = str(label)
    text(30, 35, f'ZS-HPD / {job["image"]} / Gaussian sigma=25 / released code', 23)
    text(30, 63, f'Real training records: {rows[-1]["step"]} / {job["total_steps"]} steps; CPU; 256 x 256 crop', 15)
    last_step = max(r['step'] for r in rows)
    for col, (key, title) in enumerate([('loss','Training loss'),('psnr','PSNR (dB)'),('ssim','SSIM')]):
        x0 = 65 + col * 390
        y0, w, h = 130, 305, 215
        vals = [r[key] for r in rows]
        low, high = min(vals), max(vals)
        text(x0, 104, title, 18)
        ET.SubElement(svg, 'path', d=f'M{x0} {y0}V{y0+h}H{x0+w}', fill='none', stroke='#657c98')
        text(x0-45, y0+5, f'{high:.3f}', 12)
        text(x0-45, y0+h, f'{low:.3f}', 12)
        points = ' '.join(f'{x0+r["step"]/last_step*w:.2f},{y0+h-(r[key]-low)/(high-low or 1)*h:.2f}' for r in rows)
        ET.SubElement(svg, 'polyline', points=points, fill='none', stroke='#48d7b3', **{'stroke-width':'2'})
        text(x0, y0+h+23, '0', 12)
        text(x0+w-70, y0+h+23, f'step {last_step}', 12)
        text(x0, 398, f'Latest: {rows[-1][key]:.4f}', 15)
    ET.ElementTree(svg).write(output, encoding='utf-8', xml_declaration=True)

if __name__ == '__main__':
    import sys
    plot(sys.argv[1], sys.argv[2])
