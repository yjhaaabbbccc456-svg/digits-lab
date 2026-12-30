"""精确矩阵检索的边界、批次、稳定排序和整数条件测试。"""
import unittest
import numpy as np
from threadpoolctl import threadpool_limits
from exact_knn import Exact3NN, make_index, shortlist_matrix
from extension import predict


class ExactTests(unittest.TestCase):
    def test_reference_and_batch_edges(self):
        rng = np.random.default_rng(117)
        for d in (64,100):
            bank = rng.integers(0,17,size=(181,d),dtype=np.int16)
            q = rng.integers(0,17,size=(199,d),dtype=np.int16)
            y = rng.integers(0,10,size=len(bank))
            d2 = ((q[:,None,:].astype('i4')-bank[None,:,:])**2).sum(2)
            order = np.argsort(d2,axis=1,kind='stable')[:,:3]
            for dt in (np.float32,np.float64):
                obj = Exact3NN(bank,y,dt)
                for batch in (1,7,96,512):
                    idx, dist = obj.kneighbors(q,batch)
                    np.testing.assert_array_equal(idx,order)
                    np.testing.assert_array_equal(dist,np.take_along_axis(d2,order,axis=1))
                self.assertEqual(obj.predict(q[:0]).shape,(0,))

    def test_equal_distances(self):
        x = np.zeros((5,64),dtype=np.uint8)
        obj = Exact3NN(x,[5,1,3,1,1])
        i,d = obj.kneighbors(x[:1])
        np.testing.assert_array_equal(i,[[0,1,2]])
        np.testing.assert_array_equal(d,[[0,0,0]])
        self.assertEqual(obj.predict(x[:1]).item(),5)

    def test_max_distance(self):
        q = np.full((1,100),16)
        bank = np.vstack([q,np.zeros((3,100))])
        nb = Exact3NN(bank,[2,1,1,1])
        np.testing.assert_array_equal(nb.kneighbors(q)[1],[[0,25600,25600]])

    def test_input_domain(self):
        x = np.zeros((5,64))
        for bad in (np.nan,np.inf,-1,1.25,17):
            with self.assertRaises(ValueError):
                Exact3NN(np.full_like(x,bad),np.arange(5))
            with self.assertRaises(ValueError):
                Exact3NN(x,np.arange(5)).predict(np.full_like(x,bad))
        with self.assertRaises(ValueError):
            Exact3NN(x,np.arange(5),np.float16)
        with self.assertRaises(ValueError):
            Exact3NN(x[:2],np.arange(2))
        with self.assertRaises(ValueError):
            Exact3NN(x,np.arange(5)).predict(x,0)
        with self.assertRaises(ValueError):
            Exact3NN(x,np.arange(5)).predict(np.zeros((3,100)))

    def test_implementations_and_order(self):
        r = np.random.default_rng(52)
        banks = r.integers(0,17,(9,39,64))
        y = r.integers(0,10,len(banks[0]))
        q = r.integers(0,17,(120,64))
        perm = r.permutation(len(q))
        with threadpool_limits(limits=1):
            np.testing.assert_array_equal(make_index(banks,y).predict(q[perm]),
                                          predict(banks,y,q,'eight')[perm])
            np.testing.assert_array_equal(shortlist_matrix(banks,y,q[perm],banks.mean(1)),
                                          predict(banks,y,q,'top3')[perm])


if __name__=='__main__':
    unittest.main()
