"""独立核对测试预测。使用 numpy 向量内积计算距离，并以稳定排序复核前 3 名。"""
import csv
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits

R = Path(__file__).resolve().parent / 'results'
def read(name):
    with (R/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def shift(img,d):
    distinct={'left':(0,-1),'right':(0,1),'up':(-1,0),'down':(1,0),
              'orig':(0,0),'ul':(-1,-1),'ur':(-1,1),'dl':(1,-1),'dr':(1,1)}
    dy,dx=distinct[d]
    a=np.roll(img,(dy,dx),axis=(1,2))
    if dy: a[:,0 if dy>0 else -1,:]=0
    if dx: a[:,:,0 if dx>0 else -1]=0
    return a.reshape(len(img),64)
def main():
    split=read('split')
    train=[int(r['id']) for r in split if r['subset']=='train']
    test=[int(r['id']) for r in split if r['subset']=='test']
    assert sorted(train+test)==list(range(1797))
    data=load_digits()
    x,y=data.images,data.target
    assert all(y[int(r['id'])]==int(r['digit']) for r in split)
    rows=read('predictions')
    axes=['left','right','up','down']
    directions=['orig']+axes+['ul','ur','dl','dr']
    n=len(test)
    assert [(int(r['id']),r['direction']) for r in rows]==[(i,d) for d in directions for i in test]
    q=np.vstack([shift(x[test],d) for d in directions])
    real=np.tile(y[test],9)
    np.testing.assert_array_equal([int(r['true']) for r in rows],real)
    np.testing.assert_array_equal([int(r['removed']) for r in rows],np.tile(x[test].sum((1,2)),9)-q.sum(axis=1))
    counts={r['model']:r for r in read('test_counts')}
    all_preds={}
    for name,ds in [('basic',['orig']),('horizontal',['orig','left','right']),
                    ('vertical',['orig','up','down']),('axial',['orig']+axes)]:
        bank=np.vstack([shift(x[train],d) for d in ds])
        norms=(bank*bank).sum(1)
        ids=np.tile(train,len(ds))
        dirs=np.repeat(ds,len(train))
        res=[]
        for offset in range(0,len(q),96):
            batch=q[offset:offset+96]
            sq=(batch*batch).sum(1)[:,None]+norms[None,:]-2*(batch @ bank.T)
            nn=np.argsort(sq,kind='stable',axis=1)[:,:3]
            for j,index in enumerate(nn):
                r=rows[offset+j]
                lab=y[ids[index]].tolist()
                pred=max(lab,key=lab.count)
                assert int(r[name])==pred
                if name in ('basic','axial'):
                    for l,col in enumerate(index):
                        key=f'{name}_{l+1}_'
                        assert (int(r[key+'id']),r[key+'dir'],int(r[key+'label']),int(r[key+'d2']))==(
                            ids[col],dirs[col],lab[l],sq[j,col])
                res.append(pred)
        ok=(np.array(res)==real).reshape(9,n)
        for j,d in enumerate(directions):assert ok[j].sum()==int(counts[name][d])
        assert ok[1:5].all(0).sum()==int(counts[name]['all4'])
        assert ok[1:5].sum()==int(counts[name]['axis_correct'])
        assert ok[5:].sum()==int(counts[name]['diagonal_correct'])
        all_preds[name]=np.array(res).reshape(9,n)
        if name in ('basic','axial'):
            cm=np.loadtxt(R/f'confusion_{name}.csv',delimiter=',',dtype=int)
            calc=np.zeros((10,10),dtype=int)
            np.add.at(calc,(real[n:5*n],np.array(res)[n:5*n]),1)
            np.testing.assert_array_equal(cm,calc)
    a,b=all_preds['basic'],all_preds['axial']
    gold=y[test]
    no_crop=x[test,:,0].sum(1)==0
    assert (no_crop.sum(),(a[1,no_crop]!=gold[no_crop]).sum(),(b[1,no_crop]!=gold[no_crop]).sum())==(356,138,5)
    assert ((gold==0)&(a[1]==2)&(b[1]==0)).sum()==27
    assert ((gold==8)&(b[1:5]==1).all(0)).sum()==3
    assert (b[1:5]!=gold).any(0).sum()==7
    ch=(a[1:5]==gold)&(b[1:5]!=gold)
    assert ch.sum()==1 and ch[1,test.index(69)]
    assert ((a[1:5]!=gold)&(b[1:5]==gold)).sum()==498
    print(f'OK. {4*len(q)} predictions, {6*len(q)} nearest-neighbor records, directional totals and examples verified.')

if __name__=='__main__':main()
