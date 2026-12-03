#!/usr/bin/env python3
"""
Link prediction on the contact-high-school friendship network.

Chanakya University - Laboratory Examination 3.

What this program does
----------------------
1. Reads contact-high-school-proj-graph.txt (lines "i j w"), ignores the
   weight w, and stores the undirected graph as ADJACENCY LISTS.
2. Ranks every NON-EXISTENT edge (the set U - E) with two scores:
      * Jaccard's coefficient (JC)
      * Katz score  KS_beta = sum_{l=2..6} beta^l * |paths of length exactly l|
3. Writes the K top-ranked non-edges (with scores) to Jaccard.txt and Katz.txt.

No graph library is used - only the Python standard library.

Usage
-----
    python link_prediction.py -k 50
    python link_prediction.py            # asks for K on the keyboard
    python link_prediction.py -k 50 --katz-mode paths   # exact simple paths (slow)

Output line format (both files):   node1 node2 score
Ties in score are broken by (node1, node2) ascending, so output is deterministic.
"""

import argparse
import os
import sys
from fractions import Fraction

DEFAULT_DATA_FILE = "contact-high-school-proj-graph.txt"
L_MIN, L_MAX = 2, 6          # path lengths used by the Katz score
DEFAULT_BETA = "0.1"         # kept as a string so it can be converted EXACTLY


# ----------------------------------------------------------------------------
# Part 1: reading the graph and building adjacency lists
# ----------------------------------------------------------------------------
def load_graph(path):
    """
    Read the edge file and return the graph as adjacency lists.

    Returns a dict  node -> sorted list of neighbours.
      * the weight (third column) is ignored - every edge counts as weight 1
      * self edges ("i i") and repeated edges (also "j i" after "i j") are
        dropped, because G has no self edges and no multiple edges
    """
    neighbours = {}                         # node -> set (only while building)
    with open(path, "r") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:              # blank / malformed line
                continue
            u, v = int(parts[0]), int(parts[1])
            if u == v:                      # no self edges
                continue
            neighbours.setdefault(u, set()).add(v)
            neighbours.setdefault(v, set()).add(u)
    # final structure: adjacency LISTS (sorted so everything is deterministic)
    return {node: sorted(nbrs) for node, nbrs in neighbours.items()}


def count_edges(adj):
    """|E| = (sum of degrees) / 2, because d(x) = number of edges at x."""
    return sum(len(nbrs) for nbrs in adj.values()) // 2


def non_edges(adj):
    """
    Yield every pair (u, v), u < v, that is NOT an edge, i.e. the set U - E.
    """
    nodes = sorted(adj)
    nbr_set = {x: set(adj[x]) for x in nodes}   # O(1) "is there an edge?" test
    for i, u in enumerate(nodes):
        for v in nodes[i + 1:]:
            if v not in nbr_set[u]:
                yield (u, v)


# ----------------------------------------------------------------------------
# Part 2a: Jaccard's coefficient
# ----------------------------------------------------------------------------
def jaccard_scores(adj):
    """
    JC(<u,v>) = |N(u) intersect N(v)| / |N(u) union N(v)|   for every non-edge.
    If both nodes have no neighbours the union is empty; the score is 0.
    Returns a list of ((u, v), score).
    """
    nbr_set = {x: set(nbrs) for x, nbrs in adj.items()}
    scores = []
    for (u, v) in non_edges(adj):
        common = len(nbr_set[u] & nbr_set[v])
        union = len(nbr_set[u] | nbr_set[v])
        scores.append(((u, v), common / union if union else 0.0))
    return scores


# ----------------------------------------------------------------------------
# Part 2b: Katz score
# ----------------------------------------------------------------------------
# KS(u,v) = sum_{l=2..6} beta^l * (number of length-l paths between u and v)
#
# beta is stored as an exact Fraction p/q.  Then
#     KS = (sum_l  count_l * p^l * q^(L_MAX - l)) / q^L_MAX
# so the numerator is an INTEGER.  Ranking by the integer numerator is exact:
# no floating-point rounding can ever create or break a tie.

def _katz_weights(beta):
    """Return (integer weight for each l, common denominator)."""
    p, q = beta.numerator, beta.denominator
    weights = {l: (p ** l) * (q ** (L_MAX - l)) for l in range(L_MIN, L_MAX + 1)}
    return weights, q ** L_MAX


def _index_graph(adj):
    """Map node ids to 0..n-1 and build index-based adjacency lists (fast)."""
    nodes = sorted(adj)
    idx = {x: i for i, x in enumerate(nodes)}
    adjl = [[idx[y] for y in adj[x]] for x in nodes]
    return nodes, adjl


def _walk_counts_from(source, adjl, n):
    """
    BFS-style layer propagation.  Returns walks[l][v] = number of WALKS of
    length exactly l from `source` to v, for l = 0..L_MAX.
    (A walk may revisit vertices; a path may not.)
    """
    layer = [0] * n
    layer[source] = 1
    result = [layer]
    for _ in range(L_MAX):
        nxt = [0] * n
        for x in range(n):
            c = layer[x]
            if c:
                for y in adjl[x]:
                    nxt[y] += c
        layer = nxt
        result.append(layer)
    return result


def _simple_path_counts_from(source, adjl, n):
    """
    Exact count of SIMPLE PATHS (no repeated vertex) of length exactly l from
    `source` to every vertex v, for l <= L_MAX, using depth-limited DFS.
    Returns counts[l][v].
    Cost grows like (average degree)^6 per source -> only practical on small
    or sparse graphs.
    """
    counts = [[0] * n for _ in range(L_MAX + 1)]
    visited = [False] * n
    visited[source] = True

    def dfs(x, depth):
        d = depth + 1
        for y in adjl[x]:
            if not visited[y]:
                counts[d][y] += 1              # one path of length d: source -> y
                if d < L_MAX:
                    visited[y] = True
                    dfs(y, d)
                    visited[y] = False

    dfs(source, 0)
    return counts


def katz_scores(adj, beta_str=DEFAULT_BETA, mode="walks", progress=False):
    """
    Katz score of every non-edge.
    mode = "paths": exact simple paths (matches the definition literally)
    mode = "walks": counts walks via layer propagation (fast, standard Katz
                    index = sum of beta^l * (A^l)[u][v])
    Returns a list of ((u, v), Fraction score).
    """
    beta = Fraction(beta_str)
    weights, denom = _katz_weights(beta)
    nodes, adjl = _index_graph(adj)
    n = len(nodes)
    nbr_set = [set(a) for a in adjl]
    counter = _walk_counts_from if mode == "walks" else _simple_path_counts_from

    scores = []
    for s in range(n):
        if progress and s % 20 == 0:
            print("  Katz: source %d / %d" % (s, n), file=sys.stderr)
        counts = counter(s, adjl, n)
        for t in range(s + 1, n):
            if t in nbr_set[s]:               # existing edge -> not ranked
                continue
            numer = sum(weights[l] * counts[l][t] for l in range(L_MIN, L_MAX + 1))
            scores.append(((nodes[s], nodes[t]), Fraction(numer, denom)))
    return scores


# ----------------------------------------------------------------------------
# Ranking and output
# ----------------------------------------------------------------------------
def top_k(scored, k):
    """Sort by non-increasing score (ties: smaller node ids first); keep K."""
    scored = sorted(scored, key=lambda item: (-item[1], item[0]))
    return scored[:k]


def write_ranking(path, ranked, as_float=True):
    """Write 'u v score' lines. Katz scores are exact Fractions -> printed as decimals."""
    with open(path, "w") as f:
        for (u, v), score in ranked:
            f.write("%d %d %.10f\n" % (u, v, float(score)))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Link prediction: Jaccard and Katz")
    ap.add_argument("-k", type=int, help="number of top-ranked non-edges to output")
    ap.add_argument("--data", default=os.path.join(here, DEFAULT_DATA_FILE))
    ap.add_argument("--outdir", default=here, help="directory for Jaccard.txt / Katz.txt")
    ap.add_argument("--beta", default=DEFAULT_BETA)
    ap.add_argument("--katz-mode", choices=["walks", "paths"], default="walks")
    args = ap.parse_args(argv)

    k = args.k if args.k is not None else int(input("Enter K: "))
    if k < 0:
        sys.exit("K must be non-negative")

    adj = load_graph(args.data)
    n, m = len(adj), count_edges(adj)
    total_pairs = n * (n - 1) // 2
    print("Nodes |V| = %d, edges |E| = %d, non-edges |U-E| = %d" % (n, m, total_pairs - m))

    jc = top_k(jaccard_scores(adj), k)
    write_ranking(os.path.join(args.outdir, "Jaccard.txt"), jc)
    print("Wrote Jaccard.txt (%d lines)" % len(jc))

    print("Computing Katz scores (mode=%s, beta=%s)..." % (args.katz_mode, args.beta))
    ks = top_k(katz_scores(adj, args.beta, args.katz_mode, progress=True), k)
    write_ranking(os.path.join(args.outdir, "Katz.txt"), ks)
    print("Wrote Katz.txt (%d lines)" % len(ks))


if __name__ == "__main__":
    main()
