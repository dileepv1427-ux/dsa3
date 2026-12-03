#!/usr/bin/env python3
"""
exam_prep_solutions.py
Complete Lab Exam 3 Reference: Base Implementation + All Expected Modifications
Built directly on top of your existing link_prediction.py structure.
Uses ONLY the Python standard library (no external graph libraries).
"""

import math
import os
import random
from fractions import Fraction

DEFAULT_DATA_FILE = "contact-high-school-proj-graph.txt"
L_MIN, L_MAX = 2, 6
DEFAULT_BETA = "0.1"


# ============================================================================
# 1. BASE GRAPH LOADING & WEIGHTED GRAPH LOADING (Category 1B)
# ============================================================================
def load_graph(path, min_weight=None):
    """
    Standard unweighted loader (returns dict: node -> sorted list of neighbors).
    BONUS MODIFICATION INCLUDED:
      If `min_weight` is provided (e.g., min_weight=5), edges with w < min_weight
      are skipped. Otherwise all weights are ignored as required by Part 1.
    """
    neighbours = {}
    with open(path, "r") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            u, v = int(parts[0]), int(parts[1])
            if u == v:
                continue
            # Optional weight threshold check (if examiner asks to filter by w)
            if min_weight is not None and len(parts) >= 3:
                w = float(parts[2])
                if w < min_weight:
                    continue
            neighbours.setdefault(u, set()).add(v)
            neighbours.setdefault(v, set()).add(u)
    return {node: sorted(nbrs) for node, nbrs in neighbours.items()}


def load_weighted_graph(path):
    """
    MODIFICATION 1B: Store edge weights w instead of ignoring them.
    Returns dict: node -> {neighbor: weight}.
    If duplicate edges appear in the file, weights are summed (or overwritten).
    """
    adj_w = {}
    with open(path, "r") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            u, v, w = int(parts[0]), int(parts[1]), float(parts[2])
            if u == v:
                continue
            adj_w.setdefault(u, {})[v] = w
            adj_w.setdefault(v, {})[u] = w
    return adj_w


def count_edges(adj):
    """Handshaking lemma: |E| = sum(degrees) // 2."""
    return sum(len(nbrs) for nbrs in adj.values()) // 2


def non_edges(adj):
    """Yields every nonexistent edge (u, v) with u < v in U - E."""
    nodes = sorted(adj)
    nbr_set = {x: set(adj[x]) for x in nodes}
    for i, u in enumerate(nodes):
        for v in nodes[i + 1:]:
            if v not in nbr_set[u]:
                yield (u, v)


# ============================================================================
# 2. BASE METRICS: JACCARD & KATZ
# ============================================================================
def jaccard_scores(adj):
    """JC(u, v) = |N(u) & N(v)| / |N(u) | N(v)|."""
    nbr_set = {x: set(nbrs) for x, nbrs in adj.items()}
    scores = []
    for (u, v) in non_edges(adj):
        common = len(nbr_set[u] & nbr_set[v])
        union = len(nbr_set[u] | nbr_set[v])
        scores.append(((u, v), common / union if union else 0.0))
    return scores


def _katz_weights(beta):
    p, q = beta.numerator, beta.denominator
    weights = {l: (p ** l) * (q ** (L_MAX - l)) for l in range(L_MIN, L_MAX + 1)}
    return weights, q ** L_MAX


def _index_graph(adj):
    nodes = sorted(adj)
    idx = {x: i for i, x in enumerate(nodes)}
    adjl = [[idx[y] for y in adj[x]] for x in nodes]
    return nodes, adjl


def _walk_counts_from(source, adjl, n):
    """BFS layer propagation counting walks of length l = 0..L_MAX."""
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


def katz_scores(adj, beta_str=DEFAULT_BETA):
    """KS_beta(u, v) = sum_{l=2..6} beta^l * |walks_{u,v}^l| using exact Fractions."""
    beta = Fraction(beta_str)
    weights, denom = _katz_weights(beta)
    nodes, adjl = _index_graph(adj)
    n = len(nodes)
    nbr_set = [set(a) for a in adjl]

    scores = []
    for s in range(n):
        counts = _walk_counts_from(s, adjl, n)
        for t in range(s + 1, n):
            if t in nbr_set[s]:
                continue
            numer = sum(weights[l] * counts[l][t] for l in range(L_MIN, L_MAX + 1))
            scores.append(((nodes[s], nodes[t]), Fraction(numer, denom)))
    return scores


# ============================================================================
# 3. CATEGORY 1A: ADDITIONAL LINK PREDICTION METRICS
# ============================================================================
def common_neighbors_scores(adj):
    """
    MODIFICATION 1A-1: Common Neighbors
    Formula: CN(u, v) = |Gamma(u) intersect Gamma(v)|
    """
    nbr_set = {x: set(nbrs) for x, nbrs in adj.items()}
    scores = []
    for (u, v) in non_edges(adj):
        cn = len(nbr_set[u] & nbr_set[v])
        scores.append(((u, v), float(cn)))
    return scores


def preferential_attachment_scores(adj):
    """
    MODIFICATION 1A-2: Preferential Attachment
    Formula: PA(u, v) = |Gamma(u)| * |Gamma(v)| = d(u) * d(v)
    """
    scores = []
    for (u, v) in non_edges(adj):
        pa = len(adj[u]) * len(adj[v])
        scores.append(((u, v), float(pa)))
    return scores


def adamic_adar_scores(adj):
    """
    MODIFICATION 1A-3: Adamic-Adar Index
    Formula: AA(u, v) = sum_{z in Gamma(u) intersect Gamma(v)} (1 / log(|Gamma(z)|))
    Note: Guard len(nbr_set[z]) > 1 to avoid division by log(1) = 0.
    """
    nbr_set = {x: set(nbrs) for x, nbrs in adj.items()}
    scores = []
    for (u, v) in non_edges(adj):
        common = nbr_set[u] & nbr_set[v]
        aa = sum(
            1.0 / math.log(len(nbr_set[z]))
            for z in common
            if len(nbr_set[z]) > 1
        )
        scores.append(((u, v), aa))
    return scores


def hybrid_scores(adj, alpha=0.5):
    """
    MODIFICATION 1A-4: Hybrid / Combined Score
    Formula: alpha * JC(u, v) + (1 - alpha) * KS_beta(u, v)
    """
    jc_dict = dict(jaccard_scores(adj))
    ks_dict = dict(katz_scores(adj))
    scores = []
    for pair in jc_dict:
        combined = alpha * jc_dict[pair] + (1.0 - alpha) * float(ks_dict[pair])
        scores.append((pair, combined))
    return scores


# ============================================================================
# 4. CATEGORY 1B: WEIGHTED LINK PREDICTION METRIC
# ============================================================================
def weighted_common_neighbors_scores(adj_w):
    """
    MODIFICATION 1B: Weighted Common Neighbors
    Takes `adj_w` from `load_weighted_graph()`.
    Formula: WCN(u, v) = sum_{z in Gamma(u) intersect Gamma(v)} (w(u, z) + w(v, z))
    """
    nodes = sorted(adj_w)
    scores = []
    for i, u in enumerate(nodes):
        u_nbrs = set(adj_w[u].keys())
        for v in nodes[i + 1:]:
            if v in adj_w[u]:   # skip existing edges
                continue
            common = u_nbrs & set(adj_w[v].keys())
            w_score = sum(adj_w[u][z] + adj_w[v][z] for z in common)
            scores.append(((u, v), float(w_score)))
    return scores


# ============================================================================
# 5. CATEGORY 1C: SHORTEST PATHS, SINGLE-NODE RECOMMENDATIONS & DIAGNOSTICS
# ============================================================================
def katz_with_shortest_distance(adj, beta_str=DEFAULT_BETA):
    """
    MODIFICATION 1C-1: Compute both Katz score AND shortest-path hop distance
    between every non-edge (u, v).
    Returns list of ((u, v), score, shortest_dist), where shortest_dist is -1
    if no path of length <= L_MAX exists.
    """
    beta = Fraction(beta_str)
    weights, denom = _katz_weights(beta)
    nodes, adjl = _index_graph(adj)
    n = len(nodes)
    nbr_set = [set(a) for a in adjl]

    results = []
    for s in range(n):
        counts = _walk_counts_from(s, adjl, n)
        for t in range(s + 1, n):
            if t in nbr_set[s]:
                continue
            numer = sum(weights[l] * counts[l][t] for l in range(L_MIN, L_MAX + 1))
            # First layer l >= 2 with non-zero count is the shortest path length!
            dist = next((l for l in range(L_MIN, L_MAX + 1) if counts[l][t] > 0), -1)
            results.append(((nodes[s], nodes[t]), Fraction(numer, denom), dist))
    return results


def recommend_for_student(scored_list, student_id, k):
    """
    MODIFICATION 1C-2: Top-K friend recommendations for ONE specific student.
    Works with any scored list [(u, v), score] from Jaccard, Katz, AA, etc.
    """
    filtered = [
        ((u, v), score)
        for (u, v), score in scored_list
        if u == student_id or v == student_id
    ]
    return top_k(filtered, k)


def graph_diagnostics(adj):
    """
    MODIFICATION 1C-3: Network statistics (max degree node, average degree,
    and number of connected components via BFS).
    """
    n = len(adj)
    m = count_edges(adj)
    max_node = max(adj, key=lambda x: len(adj[x]))
    max_deg = len(adj[max_node])
    avg_deg = (2 * m) / n if n else 0.0

    # Count connected components using BFS
    visited = set()
    components = 0
    for start in adj:
        if start not in visited:
            components += 1
            queue = [start]
            visited.add(start)
            while queue:
                curr = queue.pop(0)
                for nxt in adj[curr]:
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)

    return {
        "nodes": n,
        "edges": m,
        "max_degree_node": max_node,
        "max_degree": max_deg,
        "avg_degree": avg_deg,
        "connected_components": components,
    }


# ============================================================================
# 6. CATEGORY 1D: TRAIN/TEST SPLIT & PRECISION@K EVALUATION
# ============================================================================
def evaluate_precision_at_k(adj, score_fn, k=50, hide_fraction=0.10, seed=42):
    """
    MODIFICATION 1D: Hide `hide_fraction` (e.g., 10%) of existing edges,
    run link prediction on the remaining 90% graph, and check how many hidden
    edges are recovered in the Top-K predictions.
    """
    rng = random.Random(seed)
    # Collect all unique undirected edges (u < v)
    all_edges = [(u, v) for u in adj for v in adj[u] if u < v]
    num_hide = int(len(all_edges) * hide_fraction)
    hidden_edges = set(rng.sample(all_edges, num_hide))

    # Build reduced training graph (remaining 90% edges)
    train_adj = {u: [] for u in adj}
    for u, v in all_edges:
        if (u, v) not in hidden_edges:
            train_adj[u].append(v)
            train_adj[v].append(u)
    for u in train_adj:
        train_adj[u].sort()

    # Predict top K on reduced graph and count hits
    predictions = top_k(score_fn(train_adj), k)
    hits = sum(1 for (u, v), _ in predictions if (u, v) in hidden_edges)
    precision = hits / k if k > 0 else 0.0
    return hits, precision


# ============================================================================
# 7. RANKING & FILE OUTPUT
# ============================================================================
def top_k(scored, k):
    """Sort descending by score, breaking ties ascending by (u, v)."""
    return sorted(scored, key=lambda item: (-item[1], item[0]))[:k]


def write_ranking(path, ranked):
    """Write 'u v score' to file."""
    with open(path, "w") as f:
        for (u, v), score in ranked:
            f.write("%d %d %.10f\n" % (u, v, float(score)))


# ============================================================================
# 8. DEMO DRIVER (Shows how to call every modification)
# ============================================================================
if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(here, DEFAULT_DATA_FILE)

    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}. Place it next to this script.")
    else:
        K = 10
        adj = load_graph(data_path)

        # 1. Diagnostics
        stats = graph_diagnostics(adj)
        print("Graph Stats:", stats)

        # 2. Additional Metrics
        print("Top 3 Common Neighbors:", top_k(common_neighbors_scores(adj), 3))
        print("Top 3 Preferential Attachment:", top_k(preferential_attachment_scores(adj), 3))
        print("Top 3 Adamic-Adar:", top_k(adamic_adar_scores(adj), 3))
        print("Top 3 Hybrid (0.5 JC + 0.5 KS):", top_k(hybrid_scores(adj, 0.5), 3))

        # 3. Weighted Common Neighbors
        adj_w = load_weighted_graph(data_path)
        print("Top 3 Weighted CN:", top_k(weighted_common_neighbors_scores(adj_w), 3))

        # 4. Single-Student Recommendation
        sample_student = sorted(adj)[0]
        jc_all = jaccard_scores(adj)
        print(f"Top 3 JC friends for student {sample_student}:", recommend_for_student(jc_all, sample_student, 3))

        # 5. Katz + Shortest Path Distance
        katz_dist = katz_with_shortest_distance(adj)
        katz_dist_sorted = sorted(katz_dist, key=lambda item: (-item[1], item[0]))[:3]
        print("Top 3 Katz with shortest path distance:", [(p, float(s), d) for p, s, d in katz_dist_sorted])

        # 6. Precision@K Evaluation (10% hidden edges)
        hits, prec = evaluate_precision_at_k(adj, jaccard_scores, k=50, hide_fraction=0.10)
        print(f"Jaccard Precision@50 (10% hidden edges): {hits}/50 = {prec:.2%}")