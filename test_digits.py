"""使用 python -m unittest -v 快速检查边界、等距、投票和复现数据。"""
import unittest
import numpy as np
from sklearn.datasets import load_digits
from experiment import shift, vote, neighbors
from extension import DIRECTIONS, predict, views, search, distances_per_query
from check_extension import translate, read


class DigitsTests(unittest.TestCase):
    def test_edge_and_padding(self):
        x = np.arange(64).reshape(1, 8, 8)
        for border in [0, 1]:
            np.testing.assert_array_equal(views(x, border), translate(x, border))
        for i, direction in enumerate(DIRECTIONS):
            np.testing.assert_array_equal(shift(x, direction).reshape(1,64),views(x)[i])
        self.assertTrue(np.all(views(x, 1).sum(2) == x.sum()))
        self.assertEqual(shift(x, 'right')[0,0,0], 0)

    def test_equal_distances_and_tie(self):
        # 前四行与查询等距，应保留原顺序中的前三行。
        bank = np.zeros((5,64))
        bank[range(5),range(5)] = [1,1,1,1,2]
        q = np.zeros((1,64))
        labels = np.array([6,3,2,2,3])
        np.testing.assert_array_equal(neighbors(bank,q,3),[[0,1,2]])
        np.testing.assert_array_equal(search(bank,labels,q),[6])
        np.testing.assert_array_equal(vote(np.array([[4,3,3],[8,1,7]])),[3,8])

    def test_batch_order(self):
        ds = load_digits()
        bank = views(ds.images[:50])
        q = views(ds.images[80:91]).reshape(-1,64)
        perm = np.random.default_rng(0).permutation(len(q))
        for m in ('eight', 'top3', 'top1'):
            ref = predict(bank, ds.target[:50], q, m)
            np.testing.assert_array_equal(ref[perm], predict(bank, ds.target[:50], q[perm], m))

    def test_no_split_leak(self):
        split = read('split')
        ids = [int(row['id']) for row in split]
        self.assertEqual(sorted(ids), list(range(1797)))
        test = {int(r['id']) for r in split if r['subset']=='test'}
        self.assertEqual(len(test),360)
        for r in read('predictions'):
            self.assertIn(int(r['id']), test)
            for method in ('basic','axial'):
                for i in (1,2,3):
                    self.assertNotIn(int(r[f'{method}_{i}_id']),test)

    def test_report_numbers(self):
        actual = read('extension_counts')
        for r in actual:
            self.assertEqual(int(r['distances']),distances_per_query(r['model'],1437))
        crop = {r['model']:r for r in actual if r['border']=='0'}
        self.assertEqual(int(crop['axial']['diag']),1049)
        self.assertEqual(int(crop['eight']['diag']),1415)
        self.assertEqual(int(crop['eight']['whole']),3188)
        self.assertEqual(int(crop['top3']['whole']),3182)


if __name__ == '__main__':
    unittest.main()
