"""用实验记录渲染两个 README 动画。在项目依赖外只需 Pillow，不联网。"""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.datasets import load_digits

from experiment import OUT, ROOT, shift, vote

MEDIA = ROOT / 'docs' / 'motion'
W, H = 1200, 600
INK = '#F3F7FB'
MUTED = '#9BB3C8'
BORDER = '#2C4459'
GRID = '#182E41'
AQUA = '#4DE3CA'
BLUE = '#87B9FF'
GOLD = '#FFC875'
CORAL = '#FF906F'
BG = '#091523'
SANS = '/usr/share/fonts/opentype/noto/NotoSansCJK-{}.ttc'
NUM = '/usr/share/fonts/truetype/artifacts/inter/Inter_700Bold.ttf'
D = load_digits()
ZH = dict(orig='原图', left='左移', right='右移', down='下移', up='上移',
          ul='左上', ur='右上', dl='左下', dr='右下')
OFFSETS = dict(orig=0, left=-1, right=1)


@lru_cache(None)
def records(stem):
    with (OUT / f'{stem}.csv').open(encoding='utf-8-sig') as f:
        return {(int(r['id']), r['direction']):r for r in csv.DictReader(f)}


@lru_cache(None)
def image_of(i, direction='orig'):
    return shift(D.images[i:i+1], direction)[0].astype(int)


@lru_cache(None)
def scene(sample, direction, method):
    # 以 CSV 中的原图编号、方向重建近邻。逐票验证数字、距离、排序与预测。
    if sample == 140:
        row = records('predictions')[sample, direction]
        expected = int(row[method])
    else:
        row = records('changed_votes')[sample, direction]
        expected = int(row['exact_pred' if method == 'full' else 'short_pred'])
    q = image_of(sample, direction)
    assert int(row['true']) == D.target[sample]
    nn = []
    for j in (1, 2, 3):
        prefix = f'{method}_{j}_'
        code = int(row[prefix+'id'])
        view = row[prefix+('dir' if sample==140 else 'view')]
        pixels = image_of(code, view)
        lab = int(row[prefix+'label'])
        d2 = int(row[prefix+'d2'])
        assert D.target[code] == lab and np.sum((q-pixels)**2) == d2
        nn.append((pixels, lab, d2))
    labels = np.array([[v[1] for v in nn]])
    assert all(a[2] <= b[2] for a, b in zip(nn,nn[1:]))
    assert int(vote(labels)[0]) == expected
    return nn, expected, int((labels == expected).sum())


def check_data():
    for key in OFFSETS:
        for mode in ('basic','axial'):
            scene(140,key,mode)
        assert image_of(140,key).sum()==image_of(140).sum()
    for mode in ('short','full'):
        scene(966,'orig',mode)
    assert records('changed_votes')[966,'orig']['groups'].split()==['down','right','dr']


def limit(x):
    return max(0.,min(1.,x))


def ease(x):
    x=limit(x)
    return x*x*(3-2*x)


@lru_cache(None)
def rgb(c):
    return tuple(bytes.fromhex(c[1:]))


def mix(a,b,t):
    t=limit(t)
    return tuple(round(i+(j-i)*t) for i,j in zip(rgb(a),rgb(b)))


@lru_cache(None)
def font(size,bold=True,digit=False):
    weight='Bold' if bold else 'Regular'
    path=os.getenv('DIGIT_FONT_'+weight.upper(), SANS.format(weight))
    if digit and Path(NUM).exists() and 'DIGIT_FONT_BOLD' not in os.environ:
        return ImageFont.truetype(NUM,size)
    return ImageFont.truetype(path,size,index=int(os.getenv('DIGIT_FONT_INDEX','2' if path.endswith('.ttc') else '0')))


def text(d,x,y,msg,size,color=INK,bold=True,anchor='mm',digit=False):
    d.text((round(x),round(y)),str(msg),font=font(size,bold,digit),fill=color,anchor=anchor)


def dot(d,x,y,r,color):
    d.ellipse((round(x-r),round(y-r),round(x+r),round(y+r)),fill=color)


def pixels(d,a,x,y,step,color,slide=0,alpha=1.,dark=GRID):
    gap=3 if step>20 else 1
    for r in range(8):
        for c in range(8):
            px=round(x+c*step)
            py=round(y+r*step)
            d.rounded_rectangle((px,py,px+step-gap-1,py+step-gap-1),radius=4 if step>20 else 1,fill=dark)
    for (r,c),v in np.ndenumerate(a):
        if not v:
            continue
        px=round(x+(c+slide)*step)
        py=round(y+r*step)
        if x<=px<x+8*step:
            col=mix(dark,color,alpha*(v/16.)**.85)
            d.rounded_rectangle((px,py,px+step-gap-1,py+step-gap-1),radius=4 if step>20 else 1,fill=col)


def arrow(d,x,y,span,c,width=3):
    d.line((x,y,x+span,y),fill=c,width=width)
    d.line([(x+span-8,y-7),(x+span,y),(x+span-8,y+7)],fill=c,width=width,joint='curve')


def corner(d,x,y,s):
    for sx in (0,1):
        for sy in (0,1):
            a=x+sx*s
            b=y+sy*s
            d.line([(a+(1-2*sx)*15,b),(a,b),(a,b+(1-2*sy)*15)],fill='#7091A9',width=2)


def point_along(d,path,t,col):
    # 实心圆沿连接线匀速前进，端点停留期间静止。
    if not 0<t<1:
        return
    a=(len(path)-1)*t
    j=int(a)
    px,py=path[j]
    nx,ny=path[j+1]
    x,y=px+(nx-px)*(a-j),py+(ny-py)*(a-j)
    dot(d,x,y,9,mix(BG,col,.23))
    dot(d,x,y,4,col)


def outcome(d,x,y,pred,total,gold,alpha=1.):
    ok=pred==gold
    col=AQUA if ok else CORAL
    text(d,x,y-12,pred,74,mix(BG,col,alpha),True,'mm',True)
    text(d,x,y+44,f'{total} 票   '+('正确' if ok else '误判'),20,mix(BG,col,alpha))


@lru_cache(None)
def background(key):
    # 坐标以 1200 × 600 画布为准。背景是程序绘制的静态图形。
    im=Image.new('RGB',(W,H),BG)
    d=ImageDraw.Draw(im)
    for y in range(0,H,26):
        for x in range(0,366,26):
            if 110<y<499 and 26<x<339:
                dot(d,x,y,1,'#173146')
    for i in range(3):
        for j in range(3):
            x,y=45+j*13,38+i*13
            d.rounded_rectangle((x,y,x+9,y+9),radius=2,
                                fill=(AQUA if (i,j) in [(0,1),(1,0),(1,2),(2,1)] else '#316A76'))
    title='同一个 0，平移一格会怎样？' if key==140 else '只搜三组，为什么会漏掉近邻？'
    text(d,104,53,title,36,INK,True,'lm')
    text(d,946,54,f'样本 {key}',23,MUTED,True,'rm')
    d.line((974,41,974,69),fill='#486175',width=2)
    text(d,1002,54,'真实数字',23,MUTED,False,'lm')
    text(d,1137,52,int(D.target[key]),35,AQUA,True,'mm',True)
    d.line((46,104,1154,104),fill=BORDER,width=2)
    d.line((46,502,1154,502),fill=BORDER,width=2)
    return im


def path_between(x0,y0,x1,y1):
    a=[]
    for i in range(61):
        u=i/60
        a.append((x0+(x1-x0)*u,y0+(y1-y0)*ease(u)))
    return a


def tags(d,x,y,labels,active):
    for j,lab in enumerate(labels):
        pos=x+j*92
        col=AQUA if j==active else '#7992A9'
        text(d,pos,y,lab,21,col,j==active)
        d.rounded_rectangle((pos-35,y+24,pos+35,y+26),radius=1,fill=col if j==active else BORDER)


def shift_frame(seconds):
    # 每段先展示结果，最后 1.6 秒依次移位、取近邻、揭晓投票。
    seq=['left','orig','right','orig']
    step=3.6
    i=int(seconds//step)%len(seq)
    at=seconds%step
    src,dst=seq[i],seq[(i+1)%len(seq)]
    u=(at-2.)/1.6
    move=ease((u-.08)/.34)
    old=u<.26
    state=src if old else dst
    dx=OFFSETS[src]+(OFFSETS[dst]-OFFSETS[src])*move
    vanish=1-ease(u/.16)
    result_alpha=vanish if old else ease((u-.83)/.15)
    im=background(140).copy()
    d=ImageDraw.Draw(im)
    pixels(d,image_of(140),68,153,32,'#BAE5FF',slide=dx)
    corner(d,57,142,274)
    text(d,194,452,dict(left='向左一格',right='向右一格',orig='原始位置')[state],26,BLUE)
    for j,(key,lab,small,cy) in enumerate([('basic','普通 3 近邻','1,437 张训练图',207),
                                            ('axial','四向增强','7,185 张训练图',396)]):
        nn, pred, votes=scene(140,state,key)
        col=BLUE if j==0 else AQUA
        route=path_between(341,282,432,cy)
        d.line(route,fill='#395E77',width=3)
        dot(d,341,282,5,BLUE)
        dot(d,432,cy,4,col)
        point_along(d,route,(u-.37)/.17,col)
        text(d,464,cy-17,lab,26,col,True,'lm')
        text(d,464,cy+25,small,19,MUTED,False,'lm')
        for k,(pic,number,d2) in enumerate(nn):
            alpha=vanish if old else ease((u-.48-.075*k)/.14)
            cx=692+k*110
            y=cy-57+round((1-alpha)*9)
            pixels(d,pic,cx-40,y,10,col,alpha=alpha)
            text(d,cx,cy+46,str(number),26,mix(BG,col,alpha),True,'mm',True)
        arrow(d,976,cy-9,48,'#527183')
        point_along(d,[(976,cy-9),(1024,cy-9)],(u-.74)/.13,col)
        outcome(d,1095,cy-1,pred,votes,0,result_alpha)
    d.line((454,300,1153,300),fill=BORDER,width=1)
    caps={'orig':'原图中，两种方法找到的三个近邻都是 0。',
          'left':'向左移动后，普通模型的三票都投给了 2。',
          'right':'向右移动后，普通模型以两票把 0 判成了 6。'}
    alpha=vanish if old else ease((u-.75)/.2)
    text(d,48,550,caps[state],24,mix(BG,INK,alpha),False,'lm')
    tags(d,918,544,['左移','原图','右移'],OFFSETS[state]+1)
    return im


def search_frame(seconds):
    step=4.8
    i=int(seconds//step)%2
    u=((seconds%step)-2.9)/1.9
    old=u<.19
    active=i if old else 1-i
    key='short' if not active else 'full'
    nn,pred,votes=scene(966,'orig',key)
    vanish=1-ease(u/.15)
    alpha=vanish if old else ease((u-.82)/.16)
    selected=records('changed_votes')[966,'orig']['groups'].split()
    reveal=ease((u-.14)/.32)
    amount=reveal if i==0 else 1-reveal
    im=background(966).copy()
    d=ImageDraw.Draw(im)
    text(d,162,155,'待识别的 4',23,BLUE)
    pixels(d,image_of(966),66,206,24,'#BAE5FF')
    corner(d,56,196,209)
    text(d,162,447,'样本 966',21,MUTED,False)
    text(d,458,155,'训练图的位置',23,INK)
    positions=['ul','up','ur','left','orig','right','dl','down','dr']
    for j,pos in enumerate(positions):
        x=351+74*(j%3)
        y=193+74*(j//3)
        f=1 if pos in selected else amount
        d.rounded_rectangle((x,y,x+65,y+65),radius=8,
                            fill=mix('#112438','#123F40',f),outline=mix(BORDER,AQUA,f),width=2)
        text(d,x+32,y+30,ZH[pos],21,mix('#6A879C',AQUA,f))
    text(d,458,447,'保留最近三组' if key=='short' else '保留全部九组',22,AQUA)
    arrow(d,283,300,41,'#527183')
    arrow(d,587,300,41,'#527183')
    point_along(d,[(283,300),(324,300)],u/.18,BLUE)
    point_along(d,[(587,300),(628,300)],(u-.39)/.15,AQUA)
    text(d,810,155,'最近的三张训练图',23,INK)
    text(d,1100,155,'预测',23,INK)
    color=AQUA if active else GOLD
    for j,(a,lab,dd) in enumerate(nn):
        opacity=vanish if old else ease((u-.48-j*.075)/.14)
        cx=696+115*j
        pixels(d,a,cx-44,223+round(10*(1-opacity)),11,color,alpha=opacity)
        text(d,cx,350,lab,32,mix(BG,color,opacity),True,'mm',True)
        text(d,cx,394,dd,22,mix(BG,INK,opacity),False)
    text(d,811,447,'下排为平方距离',19,MUTED,False)
    arrow(d,989,300,40,'#527183')
    point_along(d,[(989,300),(1029,300)],(u-.74)/.12,color)
    outcome(d,1100,300,pred,votes,4,alpha)
    line=('原图组被排除，找到的三个近邻都是 9。' if key=='short' else
          '原图组的三个 4 更近，最小平方距离从 695 降到 263。')
    text(d,48,550,line,24,mix(BG,INK,alpha),False,'lm')
    tags(d,1010,544,['三组','九组'],active)
    return im


CLIPS = [('shift-vote',shift_frame,14.4), ('exact-search',search_frame,9.6)]


def render(stills=False, mp4=None):
    check_data()
    MEDIA.mkdir(exist_ok=True,parents=True)
    for name,draw,seconds in CLIPS:
        poster=draw(0)
        poster.save(MEDIA/f'{name}.png',optimize=True)
        if stills:
            continue
        # 对停顿部分只写一次图像，时长合并。绘图时只移动坐标，不混合分类标签。
        fps=20
        frames=[];duration=[]
        for j in range(round(seconds*fps)):
            img=draw(j/fps)
            if frames and img.tobytes()==frames[-1].tobytes():
                duration[-1]+=1000//fps
            else:
                frames.append(img)
                duration.append(1000//fps)
        frames[0].save(MEDIA/f'{name}.webp',format='WEBP',save_all=True,
                       append_images=frames[1:],duration=duration,loop=0,lossless=True,method=4)
        print(name,len(frames),'frames',sum(duration),'ms')
        del frames
    if mp4:
        fps=30
        cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
             '-r',str(fps),'-i','-','-an','-vcodec','libx264','-crf','15','-threads','2',
             '-pix_fmt','yuv420p','-movflags','+faststart',str(mp4)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as video:
            for name,draw,seconds in CLIPS:
                # 完整保留最后一次投票的阅读时间。
                end=seconds-(1.6 if name=='shift-vote' else 1.9)
                for j in range(round(fps*end)):
                    video.stdin.write(draw(j/fps).tobytes())
            video.stdin.close()
            if video.wait():
                raise RuntimeError('ffmpeg export failed')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stills',action='store_true',help='仅输出两张静态预览图')
    parser.add_argument('--mp4',type=Path,help='另存两段动画的合并短片，需要 ffmpeg')
    args=parser.parse_args()
    render(args.stills,args.mp4)
