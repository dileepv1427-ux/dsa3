"""
Test cases for link_prediction.py.   Run:  python -m unittest -v test_link_prediction
"""
import itertools
import os
import random
import tempfile
import unittest
from fractions import Fraction

import link_prediction as lp


def make_adj(edges):
    """Build adjacency lists from an edge list (helper for tests)."""
    nb = {}
    for u, v in edges:
        nb.setdefault(u, set()).add(v)
        nb.setdefault(v, set()).add(u)
    return {x: sorted(s) for x, s in nb.items()}


def random_graph(n, p, seed):
    rng = random.Random(seed)
    edges = [(i, j) for i in range(1, n + 1) for j in range(i + 1, n + 1) if rng.random() < p]
    return make_adj(edges)


def brute_force_path_counts(adj, u, v, l):
    """Independent check: try every ordered choice of l-1 distinct middle nodes."""
    others = [x for x in adj if x not in (u, v)]
    total = 0
    for mid in itertools.permutations(others, l - 1):
        seq = (u,) + mid + (v,)
        if all(seq[i + 1] in adj[seq[i]] for i in range(l)):
            total += 1
    return total


def brute_force_walk_counts(adj, u, v, l):
    """Independent check: repeated multiplication of the adjacency matrix."""
    nodes = sorted(adj)
    A = [[1 if y in adj[x] else 0 for y in nodes] for x in nodes]
    n = len(nodes)
    P = [[int(i == j) for j in range(n)] for i in range(n)]
    for _ in range(l):
        P = [[sum(P[i][k] * A[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    return P[nodes.index(u)][nodes.index(v)]


class TestLoader(unittest.TestCase):
    def test_weights_selfloops_duplicates_ignored(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("1 2 5\n2 1 9\n3 3 1\n2 3 100\n\n1 2 1\n")
            name = f.name
        try:
            adj = lp.load_graph(name)
        finally:
            os.remove(name)
        self.assertEqual(adj, {1: [2], 2: [1, 3], 3: [2]})
        self.assertEqual(lp.count_edges(adj), 2)

    def test_non_edges(self):
        adj = make_adj([(1, 2), (2, 3), (3, 4)])
        self.assertEqual(sorted(lp.non_edges(adj)), [(1, 3), (1, 4), (2, 4)])


class TestJaccard(unittest.TestCase):
    def test_path_graph_by_hand(self):
        # 1-2-3-4:  (1,3): {2}/{2,4}=1/2   (2,4): {3}/{1,3}=1/2   (1,4): 0/{2,3}=0
        adj = make_adj([(1, 2), (2, 3), (3, 4)])
        got = dict(lp.jaccard_scores(adj))
        self.assertEqual(got, {(1, 3): 0.5, (2, 4): 0.5, (1, 4): 0.0})

    def test_ranking_order_and_ties(self):
        adj = make_adj([(1, 2), (2, 3), (3, 4)])
        ranked = lp.top_k(lp.jaccard_scores(adj), 10)
        self.assertEqual([p for p, _ in ranked], [(1, 3), (2, 4), (1, 4)])

    def test_k_limits_output(self):
        adj = make_adj([(1, 2), (2, 3), (3, 4)])
        self.assertEqual(len(lp.top_k(lp.jaccard_scores(adj), 2)), 2)


class TestKatz(unittest.TestCase):
    def test_path_graph_paths_mode(self):
        # 1-2-3-4: only simple path 1-2-3 (l=2) and 1-2-3-4 (l=3)
        adj = make_adj([(1, 2), (2, 3), (3, 4)])
        got = dict(lp.katz_scores(adj, "0.1", "paths"))
        self.assertEqual(got[(1, 3)], Fraction(1, 100))
        self.assertEqual(got[(2, 4)], Fraction(1, 100))
        self.assertEqual(got[(1, 4)], Fraction(1, 1000))

    def test_k4_minus_edge_paths_mode(self):
        # edges 12 13 23 24 34, non-edge (1,4): 2 paths of length 2, 2 of length 3
        adj = make_adj([(1, 2), (1, 3), (2, 3), (2, 4), (3, 4)])
        got = dict(lp.katz_scores(adj, "0.1", "paths"))
        self.assertEqual(got[(1, 4)], Fraction(22, 1000))      # 2*0.01 + 2*0.001

    def test_paths_mode_matches_brute_force(self):
        adj = random_graph(8, 0.4, seed=1)
        got = dict(lp.katz_scores(adj, "0.1", "paths"))
        beta = Fraction("0.1")
        for (u, v), score in got.items():
            expect = sum(beta ** l * brute_force_path_counts(adj, u, v, l) for l in range(2, 7))
            self.assertEqual(score, expect, (u, v))

    def test_walks_mode_matches_matrix_power(self):
        adj = random_graph(8, 0.4, seed=2)
        got = dict(lp.katz_scores(adj, "0.1", "walks"))
        beta = Fraction("0.1")
        for (u, v), score in got.items():
            expect = sum(beta ** l * brute_force_walk_counts(adj, u, v, l) for l in range(2, 7))
            self.assertEqual(score, expect, (u, v))

    def test_other_beta(self):
        adj = make_adj([(1, 2), (2, 3), (3, 4)])
        got = dict(lp.katz_scores(adj, "0.5", "paths"))
        self.assertEqual(got[(1, 4)], Fraction(1, 8))           # 0.5^3

    def test_walks_and_paths_agree_for_short_lengths(self):
        # For NON-adjacent u,v every walk of length 2 or 3 is a path, so with
        # L_MAX temporarily 3 both modes must give identical scores.
        adj = random_graph(12, 0.3, seed=3)
        old = lp.L_MAX
        try:
            lp.L_MAX = 3
            a = dict(lp.katz_scores(adj, "0.1", "walks"))
            b = dict(lp.katz_scores(adj, "0.1", "paths"))
        finally:
            lp.L_MAX = old
        self.assertEqual(a, b)

    def test_paths_never_exceed_walks(self):
        adj = random_graph(10, 0.35, seed=4)
        w = dict(lp.katz_scores(adj, "0.1", "walks"))
        p = dict(lp.katz_scores(adj, "0.1", "paths"))
        self.assertTrue(all(p[k] <= w[k] for k in p))


class TestOutput(unittest.TestCase):
    def test_end_to_end_files(self):
        with tempfile.TemporaryDirectory() as d:
            data = os.path.join(d, "g.txt")
            with open(data, "w") as f:
                f.write("1 2 1\n2 3 1\n3 4 1\n")
            lp.main(["-k", "2", "--data", data, "--outdir", d, "--katz-mode", "paths"])
            with open(os.path.join(d, "Jaccard.txt")) as f:
                jl = f.read().split("\n")[:-1]
            with open(os.path.join(d, "Katz.txt")) as f:
                kl = f.read().split("\n")[:-1]
        self.assertEqual(jl, ["1 3 0.5000000000", "2 4 0.5000000000"])
        self.assertEqual(kl, ["1 3 0.0100000000", "2 4 0.0100000000"])


if __name__ == "__main__":
    unittest.main()
