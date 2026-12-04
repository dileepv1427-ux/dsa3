"""
================================================================================
DSA Lab Exam 3 — Quick Modification Snippets Reference
================================================================================
Each section below contains:
  1. QUESTION: What the examiner may ask you to add/modify.
  2. WHERE TO CHANGE: Exact function / line location in link_prediction.py.
  3. CODE BLOCK: Only the exact snippet you need to add or edit.
================================================================================
"""

# ==============================================================================
# QUESTION 1: Common Neighbors (CommonNeighbors.txt)
# ==============================================================================
# QUESTION:
#   Add a third link prediction metric: Common Neighbors, defined as
#   CN(u, v) = |Gamma(u) intersect Gamma(v)|, and write the top K edges to
#   CommonNeighbors.txt.
#
# WHERE TO CHANGE:
#   1. Add `common_neighbors_scores(adj)` right below `jaccard_scores(adj)`.
#   2. Add the `top_k` and `write_ranking` lines inside `main()` after Katz.txt.
#
# CODE BLOCK:

def common_neighbors_scores(adj):
    nbr_set = {x: set(nbrs) for x, nbrs in adj.items()}
    scores = []
    for (u, v) in non_edges(adj):
        common = len(nbr_set[u] & nbr_set[v])
        scores.append(((u, v), common))
    return scores

# --- Inside main(), right after write_ranking(..., "Katz.txt") ---
cn = top_k(common_neighbors_scores(adj), k)
write_ranking(os.path.join(args.outdir, "CommonNeighbors.txt"), cn)
print("Wrote CommonNeighbors.txt (%d lines)" % len(cn))


# ==============================================================================
# QUESTION 2: Preferential Attachment (PreferentialAttachment.txt)
# ==============================================================================
# QUESTION:
#   Add Preferential Attachment, defined as PA(u, v) = |Gamma(u)| * |Gamma(v)|,
#   and save the top K edges to PreferentialAttachment.txt.
#
# WHERE TO CHANGE:
#   1. Add `preferential_attachment_scores(adj)` below `jaccard_scores(adj)`.
#   2. Add the `top_k` and `write_ranking` lines inside `main()`.
#
# CODE BLOCK:

def preferential_attachment_scores(adj):
    scores = []
    for (u, v) in non_edges(adj):
        score = len(adj[u]) * len(adj[v])
        scores.append(((u, v), score))
    return scores

# --- Inside main(), right after write_ranking(..., "Katz.txt") ---
pa = top_k(preferential_attachment_scores(adj), k)
write_ranking(os.path.join(args.outdir, "PreferentialAttachment.txt"), pa)
print("Wrote PreferentialAttachment.txt (%d lines)" % len(pa))


# ==============================================================================
# QUESTION 3: Adamic-Adar Index (AdamicAdar.txt)
# ==============================================================================
# QUESTION:
#   Add the Adamic-Adar Index:
#   AA(u, v) = sum_{z in Gamma(u) intersect Gamma(v)} (1 / log(|Gamma(z)|))
#   and save the top K edges to AdamicAdar.txt.
#
# WHERE TO CHANGE:
#   1. Add `import math` at the top of link_prediction.py (with other imports).
#   2. Add `adamic_adar_scores(adj)` right below `jaccard_scores(adj)`.
#   3. Add the `top_k` and `write_ranking` lines inside `main()`.
#
# CODE BLOCK:

import math  # Add at top of file

def adamic_adar_scores(adj):
    nbr_set = {x: set(nbrs) for x, nbrs in adj.items()}
    scores = []
    for (u, v) in non_edges(adj):
        common = nbr_set[u] & nbr_set[v]
        score = sum(1.0 / math.log(len(nbr_set[z])) for z in common if len(nbr_set[z]) > 1)
        scores.append(((u, v), score))
    return scores

# --- Inside main(), right after write_ranking(..., "Katz.txt") ---
aa = top_k(adamic_adar_scores(adj), k)
write_ranking(os.path.join(args.outdir, "AdamicAdar.txt"), aa)
print("Wrote AdamicAdar.txt (%d lines)" % len(aa))


# ==============================================================================
# QUESTION 4: Hybrid / Combined Score (Combined.txt)
# ==============================================================================
# QUESTION:
#   Compute a combined score: 0.5 * JC(u, v) + 0.5 * KS_beta(u, v) and write
#   the top K edges to Combined.txt.
#
# WHERE TO CHANGE:
#   1. Add `hybrid_scores(adj, alpha=0.5)` below `katz_scores(...)`.
#   2. Add the `top_k` and `write_ranking` lines inside `main()`.
#
# CODE BLOCK:

def hybrid_scores(adj, alpha=0.5):
    jc_dict = dict(jaccard_scores(adj))
    ks_dict = dict(katz_scores(adj))
    scores = []
    for pair in jc_dict:
        combined = alpha * jc_dict[pair] + (1.0 - alpha) * float(ks_dict[pair])
        scores.append((pair, combined))
    return scores

# --- Inside main(), right after write_ranking(..., "Katz.txt") ---
comb = top_k(hybrid_scores(adj, 0.5), k)
write_ranking(os.path.join(args.outdir, "Combined.txt"), comb)
print("Wrote Combined.txt (%d lines)" % len(comb))


# ==============================================================================
# QUESTION 5: Friend Recommendation for a Specific Student ID
# ==============================================================================
# QUESTION:
#   Ask the user for a specific student ID `x` and print the top K recommended
#   friends specifically for student `x` (instead of all pairs in the network).
#
# WHERE TO CHANGE:
#   Inside `main()`, right after `jc = top_k(jaccard_scores(adj), k)`.
#
# CODE BLOCK:

target = int(input("Enter student ID: "))
all_jc = jaccard_scores(adj)
student_jc = [((u, v), s) for (u, v), s in all_jc if u == target or v == target]
for (u, v), s in top_k(student_jc, k):
    friend = v if u == target else u
    print(f"Recommended friend for {target}: {friend} (score: {s:.6f})")


# ==============================================================================
# QUESTION 6: Use Edge Weights (Weighted Common Neighbors)
# ==============================================================================
# QUESTION:
#   Do NOT ignore weight `w` in `i j w`. Store weights and compute Weighted
#   Common Neighbors: sum_{z in Gamma(u) intersect Gamma(v)} (w(u,z) + w(v,z)).
#
# WHERE TO CHANGE:
#   1. Add `load_weighted_graph(path)` right below `load_graph(path)`.
#   2. Add `weighted_common_neighbors(adj_w)` below `jaccard_scores(adj)`.
#   3. Call both inside `main()`.
#
# CODE BLOCK:

def load_weighted_graph(path):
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

def weighted_common_neighbors(adj_w):
    nodes = sorted(adj_w)
    scores = []
    for i, u in enumerate(nodes):
        u_nbrs = set(adj_w[u])
        for v in nodes[i + 1:]:
            if v in adj_w[u]:
                continue
            common = u_nbrs & set(adj_w[v])
            score = sum(adj_w[u][z] + adj_w[v][z] for z in common)
            scores.append(((u, v), score))
    return scores

# --- Inside main() ---
adj_w = load_weighted_graph(args.data)
wcn = top_k(weighted_common_neighbors(adj_w), k)
write_ranking(os.path.join(args.outdir, "WeightedCN.txt"), wcn)


# ==============================================================================
# QUESTION 7: Filter Edges by Weight Threshold (w >= min_weight)
# ==============================================================================
# QUESTION:
#   Only include edges in the graph whose weight w >= 5, then recompute
#   |E|, |U - E|, Jaccard, and Katz.
#
# WHERE TO CHANGE:
#   Inside `load_graph(path)` right after `if u == v: continue`.
#
# CODE BLOCK:

if len(parts) >= 3 and float(parts[2]) < 5:
    continue


# ==============================================================================
# QUESTION 8: Change Katz Beta, Path Lengths, or Print Shortest Hop Distance
# ==============================================================================
# QUESTION:
#   Change Katz beta to 0.05, restrict path lengths to l = 2..4, and find the
#   shortest-path hop distance between u and v.
#
# WHERE TO CHANGE:
#   1. Edit constants `L_MIN`, `L_MAX`, `DEFAULT_BETA` near top of file (lines 32-34).
#   2. Inside `katz_scores()`, right after `numer = sum(...)`, compute `dist`.
#
# CODE BLOCK:

# --- Near top of file (lines 32-34) ---
L_MIN, L_MAX = 2, 4
DEFAULT_BETA = "0.05"

# --- Inside katz_scores(), right after `numer = sum(...)` ---
dist = next((l for l in range(L_MIN, L_MAX + 1) if counts[l][t] > 0), -1)


# ==============================================================================
# QUESTION 9: Exclude Zero Scores & Count Zero-Score Pairs
# ==============================================================================
# QUESTION:
#   Print how many nonexistent pairs have a Jaccard score of 0.0, and write
#   only pairs with score > 0 to Jaccard.txt.
#
# WHERE TO CHANGE:
#   Inside `main()`, replace `jc = top_k(jaccard_scores(adj), k)` with the block below.
#
# CODE BLOCK:

all_jc = jaccard_scores(adj)
zero_count = sum(1 for _, s in all_jc if s == 0.0)
print("Pairs with zero Jaccard score:", zero_count)
non_zero_jc = [(pair, s) for pair, s in all_jc if s > 0.0]
jc = top_k(non_zero_jc, k)


# ==============================================================================
# QUESTION 10: Hide 10% of Edges & Compute Precision@K
# ==============================================================================
# QUESTION:
#   Remove 10% of existing edges randomly, run Jaccard on the remaining 90%,
#   and print how many removed edges appear in the Top-K predictions.
#
# WHERE TO CHANGE:
#   1. Add `import random` at the top of link_prediction.py.
#   2. Add the block below inside `main()` right after `adj = load_graph(args.data)`.
#
# CODE BLOCK:

import random  # Add at top of file

# --- Inside main(), right after adj = load_graph(args.data) ---
edges = [(u, v) for u in adj for v in adj[u] if u < v]
hidden = set(random.sample(edges, len(edges) // 10))
for u, v in hidden:
    adj[u].remove(v)
    adj[v].remove(u)

jc = top_k(jaccard_scores(adj), k)
hits = sum(1 for (u, v), _ in jc if (u, v) in hidden)
print(f"Recovered {hits} / {k} hidden edges (Precision@{k} = {hits / k:.2%})")
