"""独立复算追加实验，特征按切片放置，距离用内积展开，再做稳定全排序。"""
import csv
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent / 'results'
DIRECTIONS = ['orig', 'left', 'right', 'up', 'down', 'ul', 'ur', 'dl', 'dr']
DELTAS = [(0,0),(0,-1),(0,1),(-1,0),(1,0),(-1,-1),(-1,1),(1,-1),(1,1)]


def read(name):
    with (HERE/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def translate(x, border):
    side = 8+2*border
    data = np.zeros((9, len(x), side, side))
    for d, (dy,dx) in enumerate(DELTAS):
        for i in range(8):
            for j in range(8):
                r,c = i+dy+border, j+dx+border
                if 0 <= r < side and 0 <= c < side:
                    data[d,:,r,c] = x[:,i,j]
    return data.reshape(9,len(x),-1)


def check():
    info = read('split')
    train = [int(r['id']) for r in info if r['subset']=='train']
    test = [int(r['id']) for r in info if r['subset']=='test']
    assert len(train)==1437 and len(test)==360 and set(train).isdisjoint(test)
    ds = load_digits()
    gold = np.tile(ds.target[test], 9)
    records = read('extension_predictions')
    assert [(r['direction'], int(r['id'])) for r in records] == [
        (d,i) for d in DIRECTIONS for i in test]
    np.testing.assert_array_equal(gold,[int(r['true']) for r in records])
    rows = read('extension_counts')
    verified = 0
    for pad in (0, 1):
        cube = translate(ds.images, pad)
        if pad:
            np.testing.assert_array_equal(cube.sum(2),np.tile(ds.data.sum(1),(9,1)))
        views = cube[:,train,:]
        queries = cube[:,test,:].reshape(len(gold),-1)
        bank = views.reshape(9*len(train), -1)
        labels = np.tile(ds.target[train],9)
        norms = np.sum(bank*bank,axis=1)
        means = views.sum(axis=1)
        selection = {'eight': list(range(9)), 'axial':[0,1,2,3,4], 'diagonal':[0,5,6,7,8]}
        mlist = [row for row in rows if int(row['border'])==pad]
        outputs = {r['model']:[] for r in mlist}
        for s in range(0,len(queries),96):
            q = queries[s:s+96]
            d2 = np.sum(q*q,1)[:,None]+norms[None,:]-2*(q@bank.T)
            order = np.argsort(d2, axis=1, kind='stable')
            ranked = np.argsort(((len(train)*q[:,None,:]-means)**2).sum(2),axis=1,kind='stable')
            for m, predictions in outputs.items():
                if m in selection:
                    choices = np.tile(selection[m], (len(q),1))
                else:
                    choices = ranked[:,:int(m[-1])]
                for i, choices_i in enumerate(choices):
                    votes = []
                    for index in order[i]:
                        if index//len(train) in choices_i:
                            votes.append(labels[index])
                            if len(votes)==3:
                                break
                    predictions.append(max(votes,key=votes.count))
        for r in mlist:
            m = r['model']
            col = m+('_padded' if pad else '')
            np.testing.assert_array_equal(outputs[m],[int(row[col]) for row in records])
            correct = (outputs[m]==gold).reshape(9,len(test))
            actual = [correct[0].sum(),correct[1:5].sum(),correct[5:].sum(),
                      correct[1:].all(0).sum(),correct.sum()]
            assert actual==[int(r[k]) for k in ['orig','axis','diag','all8','whole']]
            verified += len(gold)
    assert verified == 25920
    assert [r['axial'] for r in records] == [r['axial'] for r in read('predictions')]
    cv = read('extension_folds')
    for r in read('extension_validation'):
        this = [x for x in cv if x['model']==r['model']]
        assert len(this)==5 and sum(int(x['n']) for x in this)==1437
        for f, scale in [('orig',1), ('axis',4), ('diag',4), ('all8',1), ('whole',9)]:
            a = [int(x[f])/(int(x['n'])*scale) for x in this]
            assert np.isclose(np.mean(a),float(r[f])) and np.isclose(np.std(a,ddof=1),float(r[f+'_sd']))
    print(f'OK. Independently verified {verified} predictions and the extension summaries.')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        check()
