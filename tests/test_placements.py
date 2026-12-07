"""Hand-checked 2-d cases for each placement rule.

Centroids c0 = (-1, 0), c1 = (1.05, 0), c2 = (0, 1.2), c3 = (-1, 1). The
vector x = (0, 0) has home c0 and residual r = (1, 0); its other candidates are
c1 (opposite to r), c2 (orthogonal to r) and c3, at squared distances
1.1025, 1.44 and 2.
"""
import unittest

import numpy as np

from qarep import placements as P

C = np.array([[-1, 0], [1.05, 0], [0, 1.2], [-1, 1]], np.float32)
X = np.array([[0, 0]], np.float32)


def stored(placement):
    points, lists = placement
    return sorted(lists[points == 0].tolist())


class TestPlacements(unittest.TestCase):
    def setUp(self):
        self.cand = P.candidates(X, C, k=4)

    def test_candidates(self):
        np.testing.assert_array_equal(self.cand.ids[0], [0, 1, 2, 3])
        np.testing.assert_allclose(self.cand.dist2[0], [1, 1.1025, 1.44, 2], rtol=1e-6)
        np.testing.assert_allclose(self.cand.dot[0], [1, -1.05, 0, 1], rtol=1e-6)

    def test_top_r(self):
        self.assertEqual(stored(P.top_r(self.cand, 1)), [0])
        self.assertEqual(stored(P.top_r(self.cand, 2)), [0, 1])

    def test_soar(self):
        # lam = 1: c1 scores 1.1025 + 1.1025, c2 scores 1.44, c3 scores 2 + 1
        home = self.cand.ids[:, 0]
        lam1, lam0 = P.soar(X, C, home, [1.0, 0.0])
        self.assertEqual(stored(lam1), [0, 2])
        self.assertEqual(stored(lam0), [0, 1])

    def test_spann(self):
        self.assertEqual(stored(P.spann(self.cand, C, 0.1, rng=False)), [0, 1])
        self.assertEqual(stored(P.spann(self.cand, C, 1.0, rng=False)), [0, 1, 2, 3])
        # RNG drops c3: ||c3 - c0||^2 = 1 <= ||x - c3||^2 = 2
        self.assertEqual(stored(P.spann(self.cand, C, 1.0, rng=True)), [0, 1, 2])
        self.assertEqual(stored(P.spann(self.cand, C, 1.0, max_copies=2)), [0, 1])

    def test_rairs(self):
        # home 1.5, c1 1.1025 - 0.525, c2 1.44, c3 2 + 0.5
        self.assertEqual(stored(P.rairs(self.cand)), [0, 1])
        self.assertEqual(stored(P.rairs(self.cand, strict=True)), [0, 1])
        # x = (-1.5, 0.2): home scores 1.5 * 0.29, best other (c3) 0.89 + 0.045
        cand = P.candidates(np.array([[-1.5, 0.2]], np.float32), C, k=4)
        self.assertEqual(stored(P.rairs(cand)), [0])
        self.assertEqual(stored(P.rairs(cand, strict=True)), [0, 3])


if __name__ == "__main__":
    unittest.main()
