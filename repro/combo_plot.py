"""Plot the paired matrix with the recommended policy. Input CSV is not rounded."""
import csv
import sys
from pathlib import Path
from xml.etree import ElementTree as ET


def draw(source, output):
    with Path(source).open(encoding='utf-8-sig') as handle:
        rows = {(r['dataset'], r['job']):r for r in csv.DictReader(handle)}
    assert len(rows) == 12
    root = ET.Element('svg', xmlns='http://www.w3.org/2000/svg', width='960', height='536',
                      viewBox='0 0 960 536', style='font-family:Microsoft YaHei, sans-serif')
    def rect(x,y,w,h,fill,rx=0):
        ET.SubElement(root,'rect',x=str(x),y=str(y),width=str(w),height=str(h),fill=fill,rx=str(rx))
    def text(x,y,content,size=15,color='#20334b',weight='400',anchor='start'):
        n=ET.SubElement(root,'text',x=str(x),y=str(y),fill=color)
        n.attrib.update({'font-size':str(size),'font-weight':weight,'text-anchor':anchor})
        n.text=content
    rect(0,0,960,536,'#f7f9fc',16)
    text(30,42,'创新整合  /  PSNR 相对单次基线的提升',23,weight='700')
    text(30,73,'按说明组合   ·   同噪声三次预测   ·   256 × 256 中心裁剪   ·   ΔPSNR（dB）',14,'#506581')
    colors={'Kodak24':'#078571','McMaster18':'#446fbf'}
    for i,d in enumerate(colors):
        rect(676+i*117,31,13,13,colors[d],3)
        text(696+i*117,43,d,14)
    for k in range(7):
        x=193+98*k
        rect(x,110,1,360,'#d6dfea')
        text(x,103,f'{k/2:g}',13,'#506581',anchor='middle')
    text(898,102,'提升张数',13,anchor='middle')
    rect(28,289,900,1,'#ccd9ea')
    for i,job in enumerate(('g10','g25','g50','p10','p25','p50')):
        y=116+i*60
        text(30,y+27,('高斯   σ = ' if job[0]=='g' else '泊松   λ = ')+job[1:],16,weight='600')
        for q,d in enumerate(colors):
            row=rows[d,job]; delta=float(row['delta_psnr'])
            assert 0 < delta < 3 and abs(float(row['combo_psnr'])-float(row['baseline_psnr'])-delta)<1e-6
            w=196*delta; top=y+22*q
            rect(194,top,w,14,colors[d],3)
            text(203+w,top+13,f'{delta:+.4f}',14,colors[d],'600')
            text(898,top+13,row['wins']+' / '+row['images'],13,colors[d],anchor='middle')
    text(30,505,'高斯先取共识，补偿高频后做 H5 校正。泊松先拆分计数再取共识，λ = 10 关闭高频补偿。',14,'#506581')
    ET.ElementTree(root).write(output,encoding='utf-8',xml_declaration=True)
    ET.parse(output)


if __name__=='__main__':
    draw(*sys.argv[1:])
