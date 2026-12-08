import unittest

import faiss
import numpy as np

from qarep import ivf, placements


class TestEvaluate(unittest.TestCase):
    def test_hand_checked(self):
        # p0 in list 0, p1 in lists 0 and 1, p2 in list 2; the query probes
        # lists 1, 0, 2 in that order and its true neighbours are p0 and p2
        points, lists = np.array([0, 1, 1, 2]), np.array([0, 0, 1, 2])
        out = ivf.evaluate(points, lists, 3, 3, np.array([[1, 0, 2]]),
                           np.array([[0, 2]]), [1, 2, 3])
        np.testing.assert_array_equal(out["recall"], [0, 0.5, 1])
        np.testing.assert_array_equal(out["entries"], [1, 3, 4])
        np.testing.assert_array_equal(out["distinct"], [1, 2, 3])

    def test_matches_faiss_search(self):
        """The exact recall equals a real faiss search with duplicates skipped."""
        rng = np.random.default_rng(0)
        base = rng.standard_normal((3000, 16)).astype(np.float32)
        queries = rng.standard_normal((50, 16)).astype(np.float32)
        centroids = ivf.kmeans(base, 30)
        cand = placements.candidates(base, centroids, k=8)
        for metric in ("l2", "ip"):
            fm = faiss.METRIC_INNER_PRODUCT if metric == "ip" else faiss.METRIC_L2
            gt = faiss.knn(queries, base, 20, metric=fm)[1]
            routes = ivf.route(queries, centroids, metric, 8)
            top3 = placements.top_r(cand, 3)
            for points, lists in (placements.top_r(cand, 1), top3,
                                  placements.soar(base, centroids, cand.ids[:, 0], [1.0])[0],
                                  # int32 ids, which faiss needs converted
                                  (top3[0].astype(np.int32), top3[1].astype(np.int32))):
                out = ivf.evaluate(points, lists, len(base), 30, routes, gt, [2, 8])
                index = ivf.faiss_index(base, centroids, metric, points, lists)
                for ell, recall in zip([2, 8], out["recall"]):
                    self.assertAlmostEqual(
                        ivf.faiss_recall(index, queries, gt, ell), recall)

    def test_faiss_index_matches_add(self):
        """Filling the lists one by one stores what appending in chunks does."""
        rng = np.random.default_rng(1)
        base = rng.standard_normal((2000, 8)).astype(np.float32)
        queries = rng.standard_normal((40, 8)).astype(np.float32)
        centroids = ivf.kmeans(base, 25)
        points = np.r_[np.arange(2000), rng.integers(0, 2000, 1500)]
        lists = rng.integers(0, 25, len(points))
        lists[:3] = 7                 # several copies of one vector in one list
        a = ivf.faiss_index(base, centroids, "l2", points, lists)
        b = faiss.IndexIVFFlat(faiss.IndexFlatL2(8), 8, 25)
        b.quantizer.add(centroids)
        b.is_trained = True
        ivf.add(b, base, points, lists, chunk=700)
        ids = lambda index, j: faiss.rev_swig_ptr(index.invlists.get_ids(j),
                                                  index.invlists.list_size(j)).tolist()
        self.assertEqual(a.ntotal, b.ntotal)
        for j in range(25):
            self.assertEqual(ids(a, j), ids(b, j))
        params = faiss.SearchParametersIVF(nprobe=5)
        np.testing.assert_array_equal(a.search(queries, 10, params=params)[1],
                                      b.search(queries, 10, params=params)[1])


if __name__ == "__main__":
    unittest.main()
