import unittest

import numpy as np

from qarep import query_aware as qa


def instance(seed, n=60, t=8, m=40, k=5, ell=2):
    rng = np.random.default_rng(seed)
    home = rng.integers(t, size=n)
    routes = np.array([rng.choice(t, ell, replace=False) for _ in range(m)])
    gt = np.array([rng.choice(n, k, replace=False) for _ in range(m)])
    return home, routes, gt, t


class TestGreedy(unittest.TestCase):
    def test_hand_checked(self):
        # p0 (home 0) is the neighbour of q0, which probes list 1, and of q1
        # and q2, which probe list 2. q3 also probes list 2 but its neighbour
        # p1 lives there. A copy in list 1 covers 1 pair for cost 1, one in
        # list 2 covers 2 pairs for cost 3.
        home = np.array([0, 2])
        routes, gt = np.array([[1], [2], [2], [2]]), np.array([[0], [0], [0], [1]])
        points, lists, new, n_demand = qa.greedy(home, routes, gt, 3)
        self.assertEqual(n_demand, 3)
        np.testing.assert_array_equal(points, [0, 0])
        np.testing.assert_array_equal(lists, [1, 2])
        np.testing.assert_array_equal(new, [1, 2])

    def test_each_pick_is_the_best_ratio(self):
        for seed in range(5):
            home, routes, gt, t = instance(seed)
            points, lists, new, n_demand = qa.greedy(home, routes, gt, t)
            cost = np.bincount(routes.ravel(), minlength=t)
            uncovered = {(q, p) for q in range(len(gt)) for p in gt[q]
                         if home[p] not in routes[q]}
            self.assertEqual(n_demand, len(uncovered))

            def gain(p, j):
                return sum(x == p and j in routes[q] for q, x in uncovered)

            for p, j, g in zip(points, lists, new):
                best = max(gain(x, jj) / cost[jj] for q, x in uncovered for jj in routes[q])
                self.assertEqual(gain(p, j), g)
                self.assertAlmostEqual(g / cost[j], best)
                uncovered = {(q, x) for q, x in uncovered if not (x == p and j in routes[q])}
            self.assertFalse(uncovered)

    def test_cold_start_covers_every_pair(self):
        # with no home lists every pair (q, p) is demand; covering them all
        # stores each neighbour p of q in some list that q probes
        home, routes, gt, t = instance(1)
        points, lists, new, n_demand = qa.greedy(None, routes, gt, t)
        self.assertEqual(n_demand, gt.size)
        self.assertEqual(new.sum(), gt.size)
        stored = set(zip(points.tolist(), lists.tolist()))
        for q in range(len(gt)):
            for p in gt[q]:
                self.assertTrue(any((p, j) in stored for j in routes[q]))

    def test_max_copies_is_a_prefix(self):
        home, routes, gt, t = instance(0)
        full = qa.greedy(home, routes, gt, t)
        part = qa.greedy(home, routes, gt, t, max_copies=7)
        for a, b in zip(full[:3], part[:3]):
            np.testing.assert_array_equal(a[:7], b)


if __name__ == "__main__":
    unittest.main()
