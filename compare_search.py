"""测量同一批数据上不同检索实现的用时。预热后轮换次序，计入投票和动态分组。"""
import argparse
import csv
import platform
from time import perf_counter_ns
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits, threadpool_info
from experiment import SEED, OUT
from extension import views, predict
from exact_knn import make_index, shortlist_matrix


def benchmark(rounds=10):
    if rounds<1:
        raise ValueError('rounds must be positive')
    data = load_digits()
    x,y = data.images, data.target
    tr,te = train_test_split(np.arange(len(x)),test_size=.2,stratify=y,random_state=SEED)
    banks, labels = views(x[tr]), y[tr]
    q = views(x[te]).reshape(-1,64)
    means = banks.mean(1)
    with (OUT/'extension_predictions.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    refs = {m:np.array([int(r[m]) for r in rows]) for m in ('eight','top3')}
    fitted32 = make_index(banks,labels)
    fitted64 = make_index(banks,labels,np.float64)
    runs = {
        'full': ('eight',lambda a:predict(banks,labels,a,'eight',means)),
        'short': ('top3',lambda a:predict(banks,labels,a,'top3',means)),
        'full64': ('eight',fitted64.predict),
        'full32': ('eight',fitted32.predict),
        'short32': ('top3',lambda a:shortlist_matrix(banks,labels,a,means))
    }
    names = list(runs)
    timings = {key: [] for key in names}
    with threadpool_limits(limits=1):
        info = threadpool_info()
        print(platform.system(),platform.machine(),'Python',platform.python_version(),
              'NumPy',np.__version__,'batch',len(q),'threads 1')
        print('Libraries:',[(i['internal_api'],i['version'],i.get('architecture')) for i in info])
        for key, (ref,fn) in runs.items():
            np.testing.assert_array_equal(fn(q[:120]),refs[ref][:120])
        for i in range(rounds):
            # 每五轮中，每种算法各轮到一次首位和末位。
            offset = i%len(names)
            for key in names[offset:]+names[:offset]:
                ref, fn = runs[key]
                t0=perf_counter_ns()
                output = fn(q)
                ms=(perf_counter_ns()-t0)/1e6
                np.testing.assert_array_equal(output,refs[ref])
                timings[key].append(ms)
            print(f'round {i+1}:', ' '.join(f'{name}={timings[name][-1]:.3f}' for name in names),flush=True)
    print('method,median_ms,min_ms,max_ms,errors')
    for name,(ref,_) in runs.items():
        vals=timings[name]
        incorrect=int(np.sum(refs[ref]!=np.tile(y[te],9)))
        print(f'{name},{np.median(vals):.3f},{min(vals):.3f},{max(vals):.3f},{incorrect}')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--rounds',type=int,default=10)
    benchmark(parser.parse_args().rounds)
