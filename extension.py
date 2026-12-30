"""追加实验：斜向增强、去除裁切、按训练均值筛选位置。"""
from time import perf_counter
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedKFold, train_test_split
from scipy.spatial.distance import cdist
from experiment import AXES, DIAG, OFFSET, OUT, SEED, K, vote, write_csv

DIRECTIONS = ['orig'] + AXES + DIAG
VIEWS = {
    'axial': (0, 1, 2, 3, 4),
    'diagonal': (0, 5, 6, 7, 8),
    'eight': tuple(range(9)),
}


def views(images, border=0):
    """先扩边，再平移；1 格边框完整保留本次所有平移的笔画。"""
    side = 8 + 2 * border
    padded = np.pad(images, ((0, 0), (1 + border, 1 + border),
                             (1 + border, 1 + border)))
    return np.stack([
        padded[:, 1-dy:1-dy+side, 1-dx:1-dx+side].reshape(len(images), -1)
        for dy, dx in (OFFSET[d] for d in DIRECTIONS)
    ])


def search(bank, labels, query):
    """精确搜索。整数距离乘以库大小后加上索引，等距取原顺序。"""
    n = len(bank)
    out = []
    order = np.arange(n, dtype=np.int32)
    # 100 维、特征 0 到 16，本项目最大编码值在 int32 范围内。
    if (bank.shape[1] * 16**2 + 1) * n > np.iinfo(np.int32).max:
        raise OverflowError('候选库超出本实验的距离编码范围')
    for start in range(0, len(query), 96):
        d = cdist(query[start:start+96], bank, 'sqeuclidean').astype(np.int32)
        d *= n
        d += order
        idx = np.argpartition(d, K-1, axis=1)[:, :K]
        ranked = np.argsort(np.take_along_axis(d, idx, axis=1), axis=1)
        out.append(vote(labels[np.take_along_axis(idx, ranked, axis=1)]))
    return np.concatenate(out)


def predict(banks, labels, query, model, means=None):
    """只接收图像特征，不接收待测图的真实位置、来源或标签。"""
    if model in VIEWS:
        keep = VIEWS[model]
        bank = banks[list(keep)].reshape(-1, banks.shape[-1])
        return search(bank, np.tile(labels, len(keep)), query)
    count = {'top1': 1, 'top3': 3}[model]
    if means is None:
        means = banks.mean(axis=1)
    # 将相同候选集合的查询合批。按原方向编号排列，保持等距规则一致。
    # 均值距离用等比例放大的整数计算，避免不同平台的浮点舍入改变排序。
    n = len(labels)
    scores = cdist(query * float(n), np.rint(means*n), 'sqeuclidean')
    keep = np.sort(np.argsort(scores, axis=1, kind='stable')[:, :count], axis=1)
    pred = np.empty(len(query), dtype=int)
    groups, group_ids = np.unique(keep, axis=0, return_inverse=True)
    for gid, indices in enumerate(groups):
        ids = np.flatnonzero(group_ids.reshape(-1) == gid)
        bank = banks[indices].reshape(-1, banks.shape[-1])
        pred[ids] = search(bank, np.tile(labels, count), query[ids])
    return pred


def distances_per_query(name, n):
    if name in VIEWS:
        return n * len(VIEWS[name])
    return 9 + n * {'top1': 1, 'top3': 3}[name]


def evaluate(x, y, tr, te, border, names, fold=0):
    assert not np.intersect1d(tr, te).size
    banks = views(x[tr], border)
    test = views(x[te], border)
    if border:
        assert np.all(test.sum(axis=2) == x[te].sum(axis=(1,2)))
    query = test.reshape(-1, test.shape[-1])
    start = perf_counter()
    scores, preds = [], {}
    for name in names:
        p = predict(banks, y[tr], query, name).reshape(9, -1)
        ok = p == y[te]
        preds[name] = p
        scores.append(dict(fold=fold, border=border, model=name, n=len(te),
                           distances=distances_per_query(name, len(tr)),
                           orig=int(ok[0].sum()), axis=int(ok[1:5].sum()),
                           diag=int(ok[5:].sum()), all8=int(ok[1:].all(0).sum()),
                           whole=int(ok.sum())))
    print(f'fold={fold}, border={border}, {perf_counter()-start:.2f}s', flush=True)
    return scores, preds


def main():
    OUT.mkdir(exist_ok=True)
    data = load_digits()
    x, y = data.images, data.target
    tr, te = train_test_split(np.arange(len(x)), test_size=.20, stratify=y, random_state=SEED)
    models = ['axial', 'diagonal', 'eight', 'top1', 'top3']
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv = []
    for fold, (a, b) in enumerate(folds.split(tr, y[tr]), 1):
        scores, _ = evaluate(x, y, tr[a], tr[b], 0, models, fold)
        cv.extend(scores)
    write_csv('extension_folds', cv)
    avgs = []
    for m in models:
        group = [r for r in cv if r['model'] == m]
        row = dict(model=m)
        for field, count in [('orig',1), ('axis',4), ('diag',4), ('all8',1), ('whole',9)]:
            rates = [r[field]/(count*r['n']) for r in group]
            row[field] = np.mean(rates)
            row[field+'_sd'] = np.std(rates, ddof=1)
        avgs.append(row)
        print(m, [round(row[k]*100, 3) for k in ('orig','axis','diag','all8','whole')])
    write_csv('extension_validation', avgs)
    all_scores, cols = [], {}
    for border in (0, 1):
        s, p = evaluate(x, y, tr, te, border, models if not border else list(VIEWS))
        all_scores.extend(s)
        for name, values in p.items():
            cols[name if not border else name+'_padded'] = values
    write_csv('extension_counts', all_scores)
    records = []
    for j, d in enumerate(DIRECTIONS):
        for i, sid in enumerate(te):
            records.append(dict(id=sid, true=y[sid], direction=d,
                                **{m: v[j,i] for m,v in cols.items()}))
    write_csv('extension_predictions', records)
    for row in all_scores:
        print(row)


if __name__ == '__main__':
    main()
