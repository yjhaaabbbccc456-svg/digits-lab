"""单图复现。示例：python demo.py --id 966 --direction orig"""
import argparse
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from experiment import SEED, vote
from extension import views, DIRECTIONS
from exact_knn import make_index


def explain(sid, direction):
    ds = load_digits()
    train, test = train_test_split(np.arange(len(ds.target)),test_size=.2,
                                   stratify=ds.target,random_state=SEED)
    if sid not in test:
        raise ValueError("请选择测试集编号，例如 75、140、751、966。")
    bank = views(ds.images[train])
    q = views(ds.images[[sid]])[DIRECTIONS.index(direction)]
    n = len(train)
    group_dist = cdist(q*n,bank.sum(axis=1),'sqeuclidean')[0]
    selected = np.argsort(group_dist,kind='stable')[:3]
    print(f'测试样本 {sid}，位置 {direction}，真值 {ds.target[sid]}')
    print('按平均图选择的三个位置为',', '.join(DIRECTIONS[i] for i in selected))
    for name, groups in [('最近三组',np.sort(selected)), ('全部九组',np.arange(9))]:
        obj = make_index(bank[groups],ds.target[train])
        neighbors,d2 = obj.kneighbors(q)
        lab = obj.labels[neighbors]
        print(f'\n{name}预测为 {vote(lab)[0]}')
        for ix,dist in zip(neighbors[0],d2[0]):
            sample = train[ix % n]
            position = DIRECTIONS[groups[ix//n]]
            print(f'  训练图 {sample:4d}  位置 {position:5s}  数字 {ds.target[sample]}  平方距离 {dist}')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description='指定测试图与平移方向，复现三组选取与完整检索的投票过程。')
    cli.add_argument('--id',type=int,default=966)
    cli.add_argument('--direction',choices=DIRECTIONS,default='orig')
    args = cli.parse_args()
    try:
        with threadpool_limits(limits=1):
            explain(args.id,args.direction)
    except ValueError as err:
        cli.error(str(err))
