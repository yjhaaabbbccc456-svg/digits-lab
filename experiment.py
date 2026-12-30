"""手写数字平移实验。运行 python experiment.py，所有结果写入 results/。"""
import csv
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy.spatial.distance import cdist
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OFFSET = {'orig': (0, 0), 'left': (0, -1), 'right': (0, 1),
          'up': (-1, 0), 'down': (1, 0),
          'ul': (-1, -1), 'ur': (-1, 1), 'dl': (1, -1), 'dr': (1, 1)}
AXES = ['left', 'right', 'up', 'down']
DIAG = ['ul', 'ur', 'dl', 'dr']
TRAIN = {'basic': ['orig'], 'horizontal': ['orig', 'left', 'right'],
         'vertical': ['orig', 'up', 'down'], 'axial': ['orig'] + AXES}
SEED = 42
K = 3
B = 10000

def shift(a, key):
    """行号向下、列号向右增加。平移时裁去越界信息，空位补零。"""
    dy, dx = OFFSET[key]
    z = np.pad(a, ((0, 0), (1, 1), (1, 1)), mode='constant')
    return z[:, 1-dy:9-dy, 1-dx:9-dx].copy()

def check_shift():
    a = np.arange(1, 65).reshape(1, 8, 8)
    for name, (dy, dx) in OFFSET.items():
        expected = np.zeros_like(a)
        for r in range(8):
            for c in range(8):
                if 0 <= r+dy < 8 and 0 <= c+dx < 8:
                    expected[0, r+dy, c+dx] = a[0, r, c]
        assert np.array_equal(shift(a, name), expected)

def build_bank(x, y, ids, directions):
    return (np.concatenate([shift(x[ids], d) for d in directions]).reshape(-1, 64),
            np.tile(y[ids], len(directions)), np.tile(ids, len(directions)),
            np.repeat(directions, len(ids)))

def neighbors(bank, query, k):
    """平方欧氏距离都是整数。按距离排序，等距时优先使用在库中靠前的样本。"""
    result = []
    for start in range(0, len(query), 128):
        block = query[start:start+128].reshape(-1, 64)
        dist = cdist(block, bank, metric='sqeuclidean').astype('int64')
        code = dist * len(bank) + np.arange(len(bank))
        ids = np.argpartition(code, k-1, axis=1)[:, :k]
        order = np.argsort(np.take_along_axis(code, ids, axis=1), axis=1)
        result.append(np.take_along_axis(ids, order, axis=1))
    return np.vstack(result)

def vote(labels):
    """每个近邻一票。票数并列时，按近邻顺序选择第一个并列类别。"""
    counts = (labels[:, :, None] == np.arange(10)).sum(axis=1)
    pos = np.take_along_axis(counts, labels, axis=1).argmax(axis=1)
    return labels[np.arange(len(pos)), pos]

def write_csv(name, rows):
    with (OUT / (name + '.csv')).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def validations(x, y, train):
    # 把 3 近邻固定为主实验。其余 k 值仅用于查看验证结果对 k 的敏感程度。
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows = []
    for fold, (ti, vi) in enumerate(folds.split(train, y[train]), 1):
        t, v = train[ti], train[vi]
        assert not np.intersect1d(t, v).size
        q = np.concatenate([shift(x[v], d) for d in TRAIN['axial']])
        for name in ['basic', 'axial']:
            bank, labels, *_ = build_bank(x, y, t, TRAIN[name])
            idx = neighbors(bank, q, 7)
            for k in [1, 3, 5, 7]:
                ok = vote(labels[idx[:, :k]]).reshape(5, -1) == y[v]
                rows.append(dict(fold=fold, model=name, k=k, n=len(v),
                                 clean=ok[0].mean(), shifted=ok[1:].mean(),
                                 **{d:ok[i+1].mean() for i,d in enumerate(AXES)}))
    write_csv('validation_folds', rows)
    agg = []
    for name in ['basic', 'axial']:
        for k in [1, 3, 5, 7]:
            group = [r for r in rows if r['model']==name and r['k']==k]
            assert len(group)==5 and sum(r['n'] for r in group)==len(train)
            vals = {col:np.mean([r[col] for r in group]) for col in
                    ['clean','shifted'] + AXES}
            vals['shifted_sd'] = np.std([r['shifted'] for r in group], ddof=1)
            agg.append(dict(model=name, k=k, **vals))
    write_csv('validation_summary', agg)
    return agg

def experiment():
    check_shift()
    OUT.mkdir(exist_ok=True)
    d = load_digits()
    x = d.images.astype('int16')
    y = d.target
    assert np.array_equal(x, d.images) and x.shape == (1797, 8, 8)
    assert x.min()==0 and x.max()==16 and len(np.unique(d.data, axis=0))==len(x)
    train, test = train_test_split(np.arange(len(x)), test_size=0.20, stratify=y, random_state=SEED)
    assert not np.intersect1d(train, test).size and len(test)==360
    write_csv('split', [dict(id=int(i), digit=int(y[i]), subset=name)
                        for name, ids in [('train', train), ('test', test)] for i in ids])
    cv = validations(x, y, train)
    print('五折验证')
    for row in cv:
        print(row['model'], row['k'], round(100*row['clean'],3),round(100*row['shifted'],3))
    dirs = list(OFFSET)
    q = np.concatenate([shift(x[test], name) for name in dirs])
    pred, details = {}, {}
    for name, versions in TRAIN.items():
        bank, labels, source, offset = build_bank(x, y, train, versions)
        idx = neighbors(bank, q, K)
        pred[name] = vote(labels[idx]).reshape(len(dirs), len(test))
        if name in ['basic', 'axial']:
            for j in range(K):
                ids = idx[:, j]
                for field, vals in [('id', source[ids]), ('dir', offset[ids]), ('label', labels[ids]),
                                    ('d2', ((q.reshape(-1, 64) - bank[ids])**2).sum(axis=1))]:
                    details[f'{name}_{j+1}_{field}'] = vals
    rows = []
    for j,direction in enumerate(dirs):
        for i,sid in enumerate(test):
            row = dict(id=sid, true=y[sid], direction=direction,
                       removed=int(x[sid].sum()-q[j*len(test)+i].sum()))
            row.update({name:p[j,i] for name,p in pred.items()})
            row.update({col:vals[j*len(test)+i] for col,vals in details.items()})
            rows.append(row)
    write_csv('predictions', rows)
    ok = {name:p==y[test] for name,p in pred.items()}
    summary = []
    for name, a in ok.items():
        summary.append(dict(model=name, size=len(train)*len(TRAIN[name]),
                            **{d:int(a[i].sum()) for i,d in enumerate(dirs)},
                            axis_correct=int(a[1:5].sum()), all4=int(a[1:5].all(axis=0).sum()),
                            diagonal_correct=int(a[5:].sum())))
    write_csv('test_counts', summary)
    for row in summary: print(row)
    changes = []
    for group, sel in [('orig',slice(0,1)), ('axis',slice(1,5)), ('diag',slice(5,9))]:
        a,b = ok['basic'][sel], ok['axial'][sel]
        delta = b.mean(axis=0)-a.mean(axis=0)
        # 整张原图为一组。两个模型和同一原图所有方向使用相同的重抽样索引。
        rng = np.random.default_rng(2026)
        samples = rng.choice(delta, (B,len(delta)), replace=True).mean(axis=1)
        low, high = np.quantile(samples, [0.025,0.975])
        changes.append(dict(group=group, both_ok=int((a&b).sum()), fixed=int((~a&b).sum()),
                            broken=int((a&~b).sum()), both_wrong=int((~a&~b).sum()),
                            gain=delta.mean(), lo=low, hi=high))
    write_csv('paired_changes', changes)
    print(changes)
    real = np.tile(y[test],4)
    detail = []
    for name in ['basic','axial']:
        cm = confusion_matrix(real, pred[name][1:5].reshape(-1), labels=np.arange(10))
        np.savetxt(OUT/f'confusion_{name}.csv',cm,fmt='%d',delimiter=',')
        for digit in range(10):
            detail.append(dict(model=name, label=digit, n=cm[digit].sum(),
                               correct=cm[digit,digit],recall=cm[digit,digit]/cm[digit].sum()))
    write_csv('per_digit', detail)
    meta = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, train=len(train), test=len(test),
                counts=np.bincount(y).tolist(), test_counts=np.bincount(y[test]).tolist(),
                seed=SEED, k=K, bootstrap=B, seed_bootstrap=2026)
    (OUT/'environment.json').write_text(json.dumps(meta, indent=2),encoding='utf-8')
    print(meta)

if __name__ == '__main__':
    experiment()
