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


if __name__ == "__main__":
    unittest.main()
