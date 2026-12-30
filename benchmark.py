"""比较完整八向检索和均值筛选。单进程、同批输入，结果写入标准输出。"""
import argparse
import csv
import platform
from time import perf_counter
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from extension import SEED, views, predict, distances_per_query, OUT


def run(rounds):
    data = load_digits()
    x, y = data.images, data.target
    tr, te = train_test_split(np.arange(len(x)), test_size=.2, stratify=y,
                              random_state=SEED)
    banks = views(x[tr])
    means = banks.mean(axis=1)
    labels = y[tr]
    q = views(x[te]).reshape(-1, 64)
    methods = ['eight', 'top1', 'top3']
    samples = {name: [] for name in methods}
    with (OUT/'extension_predictions.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    reference = {m: np.array([int(r[m]) for r in rows]) for m in methods}
    with threadpool_limits(limits=1):
        for name in methods:
            predict(banks, labels, q[:120], name, means)
        for i in range(rounds):
            offset = i % len(methods)
            for name in methods[offset:]+methods[:offset]:
                t0 = perf_counter()
                out = predict(banks, labels, q, name, means)
                samples[name].append(1000*(perf_counter()-t0))
                np.testing.assert_array_equal(out, reference[name])
    print(f'{platform.system()} {platform.machine()}, Python {platform.python_version()}, '
          f'{len(q)} queries, {rounds} rounds, milliseconds per batch')
    for name in methods:
        print(name, distances_per_query(name, len(tr)), 'distances per query,',
              'median', round(float(np.median(samples[name])), 2),
              'trials', ', '.join(f'{v:.2f}' for v in samples[name]))


if __name__=='__main__':
    argp = argparse.ArgumentParser()
    argp.add_argument('--rounds', type=int, default=6)
    args = argp.parse_args()
    if args.rounds < 1:
        argp.error('rounds must be positive')
    run(args.rounds)
