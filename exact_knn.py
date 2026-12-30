"""分批计算负二倍内积，再加训练图平方范数。限本项目 0 至 16 的整数特征。"""
import numpy as np
from experiment import vote


def _pixels(values, dim=None, dtype=np.float32):
    data = np.asarray(values)
    if data.ndim != 2 or data.shape[1] not in (64, 100) or (
            dim is not None and data.shape[1] != dim):
        raise ValueError("需要每行 64 或 100 个特征，查询与训练维数必须一致")
    if data.dtype.kind not in 'iuf' or not np.isfinite(data).all():
        raise ValueError('只支持有限数值')
    if data.size and (data.min() < 0 or data.max() > 16 or
                      (data.dtype.kind == 'f' and not np.equal(data, np.floor(data)).all())):
        raise ValueError("输入必须是 0 至 16 的整数灰度计数")
    return np.ascontiguousarray(data, dtype=dtype)


class Exact3NN:
    """对应八向完整搜索的 3 近邻实现。库的行顺序同时是等距优先顺序。"""

    def __init__(self, bank, labels, dtype=np.float32):
        if dtype not in (np.float32, np.float64):
            raise ValueError('支持 float32 或 float64')
        values = _pixels(bank, dtype=dtype)
        n, self.dim = values.shape
        labels = np.asarray(labels)
        if n < 3 or labels.shape != (n,) or labels.dtype.kind not in 'iu' or (
                labels.min() < 0 or labels.max() > 9):
            raise ValueError('至少需要三张训练图，每张图对应一个 0 到 9 的整数标签')
        self.labels = labels.copy()
        self.w = np.ascontiguousarray(-2*values.T)
        self.bias = np.einsum('ij,ij->i', values, values)

    def kneighbors(self, query, batch=96):
        """返回按距离、入库顺序排列的三个训练索引及完整平方距离。"""
        if not isinstance(batch, (int, np.integer)) or batch < 1:
            raise ValueError('批大小必须为正整数')
        q = _pixels(query, self.dim, self.w.dtype)
        indices = np.empty((len(q), 3), dtype=np.intp)
        distances = np.empty((len(q), 3), dtype=np.int32)
        step = min(batch, len(q))
        if not step:
            return indices, distances
        work = np.empty((step, len(self.labels)), dtype=q.dtype)
        row = np.arange(step)
        for lo in range(0,len(q),step):
            block = q[lo:lo+step]
            count = len(block)
            scores = work[:count]
            np.matmul(block, self.w, out=scores)
            scores += self.bias
            norm = np.einsum('ij,ij->i', block, block)
            for j in range(3):
                # argmin 取首个最小值。屏蔽该下标后再找下一个，等距顺序稳定。
                ids = np.argmin(scores, axis=1)
                indices[lo:lo+count, j] = ids
                distances[lo:lo+count, j] = scores[row[:count], ids] + norm
                if j != 2:
                    scores[row[:count], ids] = np.inf
        return indices, distances

    def predict(self, query, batch=96):
        ids, _ = self.kneighbors(query, batch)
        return vote(self.labels[ids]) if len(ids) else np.empty(0, dtype=int)


def make_index(banks, labels, dtype=np.float32):
    """保持分组和组内次序，展平多个位置库。"""
    banks = np.asarray(banks)
    if banks.ndim != 3 or banks.shape[1] != len(labels):
        raise ValueError("位置组和标签维度不匹配")
    return Exact3NN(banks.reshape(-1, banks.shape[-1]),np.tile(labels,len(banks)),dtype)


def shortlist_matrix(banks, labels, query, means, count=3):
    """三组近似检索的矩阵版本。组筛选规则与 extension.predict 相同。"""
    if not isinstance(count, int) or not 1 <= count <= len(banks):
        raise ValueError('保留的组数不合法')
    from scipy.spatial.distance import cdist
    q = _pixels(query, banks.shape[-1])
    n = len(labels)
    scores = cdist(q.astype(np.float64)*n, np.rint(means*n), 'sqeuclidean')
    keep = np.sort(np.argsort(scores, axis=1, kind='stable')[:, :count], axis=1)
    pred = np.empty(len(q), dtype=int)
    groups, gids = np.unique(keep, axis=0, return_inverse=True)
    for g, indices in enumerate(groups):
        ids = np.flatnonzero(gids.reshape(-1)==g)
        pred[ids] = make_index(banks[indices], labels).predict(q[ids])
    return pred
