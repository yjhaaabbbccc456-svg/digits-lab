"""核对所有留出预测与训练集五折结果，另输出最近三组漏掉的样本。"""
import csv
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits
from experiment import OUT, SEED, write_csv
from extension import DIRECTIONS, views
from exact_knn import make_index


def rows(stem):
    with (OUT/(stem+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def reference(bank, query):
    """用直接平方差作对照。三名并列边界额外保留第四名以统计等距。"""
    indices, distances = [], []
    for i in range(0,len(query),96):
        square = cdist(query[i:i+96], bank, 'sqeuclidean')
        # 整数平方距离按入库次序打破平局，排序后去掉第四名。
        code = square.astype(np.int64)*len(bank) + np.arange(len(bank))
        near = np.argpartition(code,3,axis=1)[:,:4]
        order = np.argsort(np.take_along_axis(code,near,axis=1),axis=1)
        idx = np.take_along_axis(near,order,axis=1)
        indices.append(idx)
        distances.append(np.take_along_axis(square,idx,axis=1))
    return np.vstack(indices), np.vstack(distances)


def audit_split(x, y, train, valid, fold):
    assert set(train).isdisjoint(valid)
    banks = views(x[train])
    bank = banks.reshape(-1,64)
    labels = np.tile(y[train],9)
    query = views(x[valid]).reshape(-1,64)
    gold = np.tile(y[valid],9)
    ref, dist = reference(bank,query)
    ref_votes = labels[ref[:,:3]].tolist()
    expected = np.asarray([max(v,key=v.count) for v in ref_votes])
    for dtype in [np.float64, np.float32]:
        model = make_index(banks,y[train],dtype)
        ids, squared = model.kneighbors(query)
        np.testing.assert_array_equal(ids,ref[:,:3])
        np.testing.assert_array_equal(squared,dist[:,:3])
        np.testing.assert_array_equal(model.predict(query),expected)
    result = dict(fold=fold, train=len(train), original=len(valid), queries=len(query),
                  correct=int((expected==gold).sum()), boundary_ties=int((dist[:,2]==dist[:,3]).sum()),
                  compared_neighbors=3*len(query), index_mismatches=0, distance_mismatches=0,
                  prediction_mismatches=0)
    if fold:
        prior = next(row for row in rows('extension_folds') if
                     int(row['fold'])==fold and row['model']=='eight')
        assert int(prior['whole'])==result['correct']
    else:
        old = rows('extension_predictions')
        assert len(old)==len(query)
        details = []
        n = len(train)
        sums = banks.sum(axis=1)
        for i, row in enumerate(old):
            assert int(row['true']) == gold[i] and int(row['eight']) == expected[i]
            assert int(row['id'])==valid[i%len(valid)] and row['direction']==DIRECTIONS[i//len(valid)]
            if int(row['top3']) == expected[i]:
                continue
            order = np.argsort(((sums-query[i]*n)**2).sum(axis=1),kind='stable')
            selected = order[:3]
            keep = np.flatnonzero(np.isin(np.arange(len(bank))//n,selected))
            d = ((query[i]-bank[keep])**2).sum(axis=1)
            near = keep[np.argsort(d,kind='stable')[:3]]
            restricted = labels[near].tolist()
            assert max(restricted,key=restricted.count)==int(row['top3'])
            info = dict(id=row['id'],direction=row['direction'],true=row['true'],
                        short_pred=row['top3'],exact_pred=expected[i],
                        groups=' '.join(DIRECTIONS[j] for j in selected))
            for tag, nb in [('short',near), ('full',ref[i,:3])]:
                for pos, z in enumerate(nb,1):
                    prefix=f'{tag}_{pos}_'
                    info[prefix+'id'] = train[z%n]
                    info[prefix+'view'] = DIRECTIONS[z//n]
                    info[prefix+'label'] = labels[z]
                    info[prefix+'d2'] = int(np.sum((bank[z]-query[i])**2))
            details.append(info)
        write_csv('changed_votes', details)
    print(result,flush=True)
    return result


def run():
    data = load_digits()
    x,y = data.images,data.target
    tr,te = train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=SEED)
    cv = StratifiedKFold(5,shuffle=True,random_state=SEED)
    with threadpool_limits(limits=1):
        results = [audit_split(x,y,tr,te,0)]
        for fold, (a,b) in enumerate(cv.split(tr,y[tr]),1):
            results.append(audit_split(x,y,tr[a],tr[b],fold))
    write_csv('exact_audit',results)


if __name__=='__main__':
    run()
