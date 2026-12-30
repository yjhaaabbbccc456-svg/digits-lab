"""根据已运行的实验生成文中示例和图表。只读取 results/ 和 sklearn 内置图像。"""
import csv
from pathlib import Path
from sklearn.datasets import load_digits
from experiment import OUT, shift, AXES, DIAG
import numpy as np

X = load_digits().images
def read(stem):
    with (OUT / (stem+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
rows = read('predictions')
rec = {(int(r['id']),r['direction']):r for r in rows}
counts = {r['model']:r for r in read('test_counts')}
ink='#182f42'
muted='#4b6071'
teal='#056e69'
rust='#ad4926'
blue='#314e70'
edge='#cfdae1'
textface="Arial, 'Noto Sans CJK SC', 'Microsoft YaHei', sans-serif"
zh = dict(zip(['orig']+AXES+DIAG, ['原图','左移','右移','上移','下移','左上','右上','左下','右下']))

def start(h, alt):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 660 {h}" width="660" height="{h}" role="img" aria-label="{alt}" style="font-family:{textface}"><title>{alt}</title>']
def t(x,y,v,col=ink,sz=14,wt=400,anc='middle'):
    return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{wt}" fill="{col}" text-anchor="{anc}">{v}</text>'
def rect(x,y,w,h,col):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{col}"/>'
def line(x1,y1,x2,y2,col=edge,w=1):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{w}"/>'
def circle(x,y,r,col):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{col}"/>'
def tile(sid, direction, cx, top, size):
    a=shift(X[sid:sid+1],direction)[0]
    result=[f'<g transform="translate({cx-size/2} {top}) scale({size/8})">',rect(0,0,8,8,'#f2f4f6')]
    # 所有示例共享同一灰度映射，深色为笔迹。
    for i,j in np.ndindex(8,8):
        v=a[i,j]/16
        if v:
            color='#%02x%02x%02x'%tuple(np.rint(np.array([242,244,246])*(1-v)+np.array([15,31,47])*v).astype(int))
            result.append(rect(j,i,1,1,color))
    return ''.join(result)+'</g>'
def strip():
    s=start(160,'样本140原图及四种平移图，附两种方法的预测结果')
    s+=[t(4,120,'普通 3 近邻',muted,14,500,'start'),t(4,150,'四向增强',teal,14,600,'start')]
    s+=[line(0,98,660,98),line(0,130,660,130,'#dce4e8')]
    for j,d in enumerate(['orig']+AXES):
        x=160+111*j
        s+=[t(x,15,zh[d],muted,14),tile(140,d,x,24,65)]
        for i,m in enumerate(['basic','axial']):
            val=rec[140,d][m]
            s.append(t(x,121+30*i,val,teal if i else (rust if val!='0' else ink),18,700))
    return ''.join(s)+'</svg>'
def compare():
    s=start(217,'普通与四向增强模型在原图及四种平移下的测试准确率')
    s+=[circle(186,12,5.3,blue),t(200,17,'普通 3 近邻',blue,14,600,'start'),
        circle(346,12,5.3,teal),t(360,17,'四向增强',teal,14,600,'start'),
        t(654,17,'准确率（%）',muted,13,400,'end')]
    def xx(v): return 86+(v-50)*9.85
    for v in range(50,101,10):
        x=xx(v);s+=[line(x,35,x,192,'#dce3e9'),t(x,211,v,muted,13)]
    for i,d in enumerate(['orig']+AXES):
        y=49+33*i
        s.append(t(5,y+5,zh[d],ink,15,500,'start'))
        a,b=[int(counts[m][d])/3.6 for m in ['basic','axial']]
        l,r=xx(a),xx(b)
        if a==b:
            s += [circle(l,y,7,blue),circle(l,y,4.6,'white'),circle(l,y,3.5,teal),t(l-16,y+5,f'{a:.2f}',blue,14,600,'end'),t(r+14,y+5,f'{b:.2f}',teal,14,600,'start')]
        else:
            s += [line(l,y,r,y,'#a9bfc5',2.8),circle(l,y,5.5,blue),circle(r,y,5.5,teal),t(l-13,y+5,f'{a:.2f}',blue,14,600,'end'),t(r+13,y+5,f'{b:.2f}',teal,14,600,'start')]
    return ''.join(s)+'</svg>'
def examples():
    s=start(274,'样本140左移和样本69右移时的近邻标签及平方距离')
    s += [t(39,18,'待识别图',muted,14),t(210,18,'普通 3 近邻',blue,15,600),
          t(472,18,'四向增强后的 3 近邻',teal,15,600),line(0,29,660,29),line(0,151,660,151),
          line(341,29,341,273),line(88,29,88,273)]
    for i,(sid,d) in enumerate([(140,'left'),(69,'right')]):
        r=rec[sid,d];y=42+122*i
        s += [tile(sid,d,39,y,62),t(39,y+80,f"{sid} {zh[d]}",muted,13),t(39,y+100,'真值 '+r['true'],ink,14,600)]
        for j,m in enumerate(['basic','axial']):
            for z in range(3):
                x=135+j*261+z*77
                pre=f'{m}_{z+1}_'
                label=r[pre+'label']
                s += [tile(int(r[pre+'id']),r[pre+'dir'],x,y,62),t(x,y+80,label,ink,16,600),t(x,y+100,r[pre+'d2'],muted,13)]
        s += [t(624,y+14,'预测',muted,13),t(624,y+46,r['basic'],blue,19,700),
              t(624,y+68,'变为',muted,12),t(624,y+95,r['axial'],teal,19,700)]
    return ''.join(s)+'</svg>'
def errors():
    s=start(164,'四向平移条件下各真实数字的错误次数')
    vals = {(r['model'],int(r['label'])):int(r['n'])-int(r['correct']) for r in read('per_digit')}
    s += [t(0,14,'错误次数',muted,13,500,'start'),rect(233,3,12,12,blue),t(252,14,'普通 3 近邻',blue,13,500,'start'),
          rect(385,3,12,12,teal),t(404,14,'四向增强',teal,13,500,'start')]
    for v in [0,40,80]:
        y=135-v*1.13
        s+=[line(32,y,653,y,'#d1dce3'),t(22,y+4,v,muted,12,400,'end')]
    for k in range(10):
        x=65+61*k
        s.append(t(x,156,k,ink,14,600))
        for j,m in enumerate(['basic','axial']):
            val=vals[m,k]
            h=val*1.13
            col=blue if j==0 else teal
            xx=x-21+j*22
            s+=[rect(xx,135-h,20,h,col),t(xx+10,130-h,val,col,13,600)]
    return ''.join(s)+'</svg>'
def diagonal():
    s=start(155,'训练库不含斜向样本时，四个斜向的准确率')
    s+=[rect(173,2,12,12,blue),t(192,14,'普通 3 近邻',blue,14,500,'start'),
        rect(338,2,12,12,teal),t(357,14,'四向增强',teal,14,500,'start'),t(657,14,'准确率（%）',muted,13,400,'end')]
    for v in [0,50,100]:
        y=130-v*.98
        s+=[line(40,y,656,y,'#d1dce3'),t(28,y+4,v,muted,12,400,'end')]
    for i,d in enumerate(DIAG):
        x=119+i*151
        s.append(t(x,150,zh[d],ink,14,500))
        for j,m in enumerate(['basic','axial']):
            v=int(counts[m][d])/3.6
            xx=x-52+j*56
            col=blue if j==0 else teal
            s += [rect(xx,130-v*.98,48,v*.98,col),t(xx+24,125-v*.98,f'{v:.2f}',col,14,600)]
    return ''.join(s)+'</svg>'
def missed_vote():
    r = next(row for row in read('changed_votes')
             if int(row['id']) == 966 and row['direction']=='orig')
    s=start(160,'样本966的两种近邻搜索结果与平方距离')
    s+=[t(43,17,'待识别图',muted,14),t(225,17,'只搜最近三组',blue,15,600),
        t(507,17,'搜索全部九组',teal,15,600),
        line(0,28,660,28),line(93,28,93,157),line(365,28,365,157),
        tile(int(r['id']),'orig',43,42,65),t(43,128,'样本 '+r['id'],muted,13),
        t(43,150,'真值 '+r['true'],ink,15,600)]
    for j,method in enumerate(['short','full']):
        for k in (1,2,3):
            pref = f'{method}_{k}_'
            x=142+274*j+84*(k-1)
            col = blue if j==0 else teal
            s+=[tile(int(r[pref+'id']),r[pref+'view'],x,42,65),
                t(x,128,'标签 '+r[pref+'label'],col,14,600),
                t(x,150,'距离² '+r[pref+'d2'],muted,13)]
    return ''.join(s)+'</svg>'

if __name__=='__main__':
    folder=OUT/'figures'
    folder.mkdir(exist_ok=True)
    for i,func in enumerate([strip,compare,examples,errors,diagonal,missed_vote],1):
        (folder/f'fig{i}.svg').write_text(func(),encoding='utf-8')
