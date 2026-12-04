"""
EXAM PRACTICE: possible questions on the Link Prediction project, with solutions.
Standard library only (no graph packages).  Self-contained.

    python exam_practice_questions.py            -> list all questions
    python exam_practice_questions.py 4          -> run solution of question 4
    python exam_practice_questions.py all        -> run everything
    python exam_practice_questions.py theory     -> viva / theory Q&A

HOW TO USE: read the QUESTION line in each function's docstring, try it yourself
first (closed-book, like the exam), then compare with the solution below it.
Every solution is short and built from the same few helpers (section 0), so in
the exam you only need to remember those helpers + one idea per question.
"""
import math
import os
import random
import sys
import time
from copy import deepcopy

HERE = os.path.dirname(os.path.abspath(__file__))
GRAPH = os.path.join(HERE, "contact-high-school-proj-graph.txt")
OUT = os.path.join(HERE, "practice_output")
os.makedirs(OUT, exist_ok=True)


# =========================================================== 0. HELPERS ====
def load(weighted=False, path=GRAPH):
    """adj[u] = {v: w}. Undirected, no self/multi edges. weighted=False -> all w = 1."""
    adj = {}
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 2:
                continue
            u, v = int(p[0]), int(p[1])
            w = float(p[2]) if (weighted and len(p) > 2) else 1.0
            adj.setdefault(u, {})
            adj.setdefault(v, {})
            if u != v:
                adj[u][v] = w
                adj[v][u] = w
    return sorted(adj), adj


def num_edges(adj):
    return sum(len(a) for a in adj.values()) // 2


def non_edges(nodes, adj):
    """All pairs (u<v) in U - E."""
    for i, u in enumerate(nodes):
        au = adj[u]
        for v in nodes[i + 1:]:
            if v not in au:
                yield u, v


def jaccard(adj, u, v):
    a, b = adj[u], adj[v]
    inter = sum(1 for x in a if x in b)
    union = len(a) + len(b) - inter
    return inter / union if union else 0.0


def katz_single(nodes, adj, s, beta=0.1, lengths=range(2, 7), weighted=False,
                normalise=False):
    """Katz score from source s to EVERY node. Layer-by-layer expansion (BFS style):
    cnt_l[x] = sum_{y in adj[x]} w(x,y) * cnt_{l-1}[y]   (counts walks; see theory).
    lengths = which l to include (e.g. [3], range(2,5)); weighted -> product of weights;
    normalise -> divide weights by the max weight."""
    wmax = max((w for u in nodes for w in adj[u].values()), default=1.0)
    lengths = set(lengths)
    cnt = {u: 0.0 for u in nodes}
    cnt[s] = 1.0
    total = {u: 0.0 for u in nodes}
    for l in range(1, max(lengths) + 1):
        new = {}
        for x in nodes:
            t = 0.0
            for y, w in adj[x].items():
                if not weighted:
                    w = 1.0
                elif normalise:
                    w /= wmax
                t += w * cnt[y]
            new[x] = t
        cnt = new
        if l in lengths:
            for x in nodes:
                total[x] += beta ** l * cnt[x]
    return total


def katz_all(nodes, adj, **kw):
    """{(u,v): score} for every non-edge u<v."""
    out = {}
    for i, u in enumerate(nodes):
        tot = katz_single(nodes, adj, u, **kw)
        for v in nodes[i + 1:]:
            if v not in adj[u]:
                out[(u, v)] = tot[v]
    return out


def jaccard_all(nodes, adj):
    return {(u, v): jaccard(adj, u, v) for u, v in non_edges(nodes, adj)}


def top_k(d, k, desc=True):
    """d: {(u,v): score}. Ties -> smaller (u,v) first. Returns [(score,u,v)]."""
    items = [(s, u, v) for (u, v), s in d.items()]
    items.sort(key=lambda t: (-t[0] if desc else t[0], t[1], t[2]))
    return items[:k]


def write_rows(name, rows, header):
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        f.write(header + "\n")
        for r, (s, u, v) in enumerate(rows, 1):
            f.write(f"{r} {u} {v} {s:.6f}\n")
    return path


def show(rows, n=5):
    for r, (s, u, v) in enumerate(rows[:n], 1):
        print(f"  {r}. ({u}, {v})  {s:.6f}")


def bfs(adj, s):
    """Distances from s (queue-based BFS)."""
    dist = {s: 0}
    q = [s]
    i = 0
    while i < len(q):
        x = q[i]
        i += 1
        for y in adj[x]:
            if y not in dist:
                dist[y] = dist[x] + 1
                q.append(y)
    return dist


# ================================================= 1. CORE VARIATIONS ======
def q01_k_from_user(k=None):
    """QUESTION 1: Read K from the user at run time and write the top-K edges by
    Jaccard and by Katz (beta = 0.1, l = 2..6) to Jaccard.txt / Katz.txt."""
    if k is None:
        k = int(input("Enter K: "))
    nodes, adj = load()
    J = top_k(jaccard_all(nodes, adj), k)
    K = top_k(katz_all(nodes, adj), k)
    write_rows("Jaccard.txt", J, "# rank u v JC")
    write_rows("Katz.txt", K, "# rank u v KS")
    print(f"K={k}. Top 3 Jaccard:"); show(J, 3)
    print("Top 3 Katz:"); show(K, 3)


def q02_change_beta_and_lengths():
    """QUESTION 2: Change beta to 0.05 and use path lengths 2..4 only. How does the
    top-5 change compared with beta=0.1, l=2..6?"""
    nodes, adj = load()
    base = top_k(katz_all(nodes, adj), 5)
    new = top_k(katz_all(nodes, adj, beta=0.05, lengths=range(2, 5)), 5)
    print("beta=0.1, l=2..6:"); show(base)
    print("beta=0.05, l=2..4:"); show(new)


def q03_exact_length_only(l=3):
    """QUESTION 3: Rank using paths of exactly length l (only l = 3) instead of the sum."""
    nodes, adj = load()
    d = katz_all(nodes, adj, lengths=[l])
    print(f"Top 5 using only length {l} (beta^{l} * #walks):")
    show(top_k(d, 5))


def q04_weighted_jaccard():
    """QUESTION 4: Use the edge weights. Weighted Jaccard (Ruzicka) =
    sum_x min(w(u,x), w(v,x)) / sum_x max(w(u,x), w(v,x)) over x in N(u) U N(v).
    Compare with the plain Jaccard top 5."""
    nodes, adj = load(weighted=True)

    def wj(u, v):
        a, b = adj[u], adj[v]
        num = den = 0.0
        for x in set(a) | set(b):
            wa, wb = a.get(x, 0.0), b.get(x, 0.0)
            num += min(wa, wb)
            den += max(wa, wb)
        return num / den if den else 0.0

    d = {(u, v): wj(u, v) for u, v in non_edges(nodes, adj)}
    print("weighted Jaccard top 5:"); show(top_k(d, 5))
    print("plain Jaccard top 5:"); show(top_k(jaccard_all(nodes, adj), 5))


def q05_weighted_katz():
    """QUESTION 5: Weighted Katz: every path/walk contributes beta^l * (product of its
    edge weights). Raw weights make scores huge, so also give a normalised version
    (weights divided by max weight)."""
    nodes, adj = load(weighted=True)
    raw = katz_all(nodes, adj, weighted=True)
    nrm = katz_all(nodes, adj, weighted=True, normalise=True)
    print("raw weighted Katz top 3:"); show(top_k(raw, 3))
    print("normalised weighted Katz top 3:"); show(top_k(nrm, 3))


# ================================================ 2. OTHER SCORE FUNCTIONS ==
def q06_cn_aa_ra_pa(k=5):
    """QUESTION 6: Implement Common Neighbours, Adamic-Adar, Resource Allocation and
    Preferential Attachment and print the top K for each."""
    nodes, adj = load()

    def common(u, v):
        return [x for x in adj[u] if x in adj[v]]

    funcs = {
        "Common neighbours  |N(u)∩N(v)|": lambda u, v: len(common(u, v)),
        "Adamic-Adar  sum 1/log d(x)": lambda u, v: sum(1 / math.log(len(adj[x])) for x in common(u, v)),
        "Resource allocation  sum 1/d(x)": lambda u, v: sum(1 / len(adj[x]) for x in common(u, v)),
        "Preferential attachment  d(u)*d(v)": lambda u, v: len(adj[u]) * len(adj[v]),
    }
    for name, f in funcs.items():
        d = {(u, v): f(u, v) for u, v in non_edges(nodes, adj)}
        print(name); show(top_k(d, k), k)


def q07_other_similarity_indices(k=3):
    """QUESTION 7: Implement Salton (cosine), Sorensen, Hub-Promoted, Hub-Depressed and
    Leicht-Holme-Newman indices (c = |common nbrs|)."""
    nodes, adj = load()

    def c(u, v):
        return sum(1 for x in adj[u] if x in adj[v])

    idx = {
        "Salton  c/sqrt(du*dv)": lambda u, v: c(u, v) / math.sqrt(len(adj[u]) * len(adj[v])) if adj[u] and adj[v] else 0,
        "Sorensen  2c/(du+dv)": lambda u, v: 2 * c(u, v) / (len(adj[u]) + len(adj[v])) if adj[u] or adj[v] else 0,
        "Hub promoted  c/min(du,dv)": lambda u, v: c(u, v) / min(len(adj[u]), len(adj[v])) if adj[u] and adj[v] else 0,
        "Hub depressed  c/max(du,dv)": lambda u, v: c(u, v) / max(len(adj[u]), len(adj[v])) if adj[u] and adj[v] else 0,
        "LHN  c/(du*dv)": lambda u, v: c(u, v) / (len(adj[u]) * len(adj[v])) if adj[u] and adj[v] else 0,
    }
    for name, f in idx.items():
        d = {(u, v): f(u, v) for u, v in non_edges(nodes, adj)}
        print(name); show(top_k(d, k), k)


# ================================================== 3. GRAPH STATISTICS ====
def q08_degree_statistics():
    """QUESTION 8: Print |V|, |E|, density, average/max/min degree, the node(s) with
    maximum degree, number of isolated nodes, and a degree histogram."""
    nodes, adj = load()
    n, m = len(nodes), num_edges(adj)
    deg = {u: len(adj[u]) for u in nodes}
    mx, mn = max(deg.values()), min(deg.values())
    print(f"|V|={n} |E|={m} |U-E|={n*(n-1)//2 - m}")
    print(f"density = {2*m/(n*(n-1)):.4f}   avg degree = {2*m/n:.2f}")
    print(f"max degree {mx} at node(s) {[u for u in nodes if deg[u]==mx]}; "
          f"min degree {mn} at {[u for u in nodes if deg[u]==mn]}")
    print("isolated nodes:", sum(1 for d in deg.values() if d == 0))
    print("degree histogram (bins of 10):")
    hist = {}
    for d in deg.values():
        hist[d // 10 * 10] = hist.get(d // 10 * 10, 0) + 1
    for b in sorted(hist):
        print(f"  {b:3d}-{b+9:3d}: {hist[b]}")


def q09_weight_statistics():
    """QUESTION 9: Using the weights: total weight, strongest edge, average weight,
    weighted degree (strength) top 5 nodes."""
    nodes, adj = load(weighted=True)
    edges = [(adj[u][v], u, v) for u in nodes for v in adj[u] if u < v]
    print("total weight", sum(w for w, _, _ in edges), " average", sum(w for w, _, _ in edges) / len(edges))
    print("strongest edge", max(edges))
    st = sorted(((sum(adj[u].values()), u) for u in nodes), reverse=True)[:5]
    print("top-5 strength (weighted degree):", st)


def q10_triangles_and_clustering():
    """QUESTION 10: Count triangles; compute the local clustering coefficient of a node
    and the average clustering coefficient."""
    nodes, adj = load()
    tri_node = {u: 0 for u in nodes}
    total = 0
    for u in nodes:
        for v in adj[u]:
            if u < v:
                for x in adj[u]:
                    if x > v and x in adj[v]:       # u<v<x : each triangle once
                        total += 1
                        for t in (u, v, x):
                            tri_node[t] += 1
    cc = {u: (2 * tri_node[u] / (len(adj[u]) * (len(adj[u]) - 1)) if len(adj[u]) > 1 else 0.0) for u in nodes}
    print("triangles:", total, " average clustering:", round(sum(cc.values()) / len(nodes), 4))
    print("clustering of node 1:", round(cc[1], 4))


def q11_bfs_components_diameter():
    """QUESTION 11: With BFS find shortest distance between two nodes, the number of
    connected components, and the diameter."""
    nodes, adj = load()
    print("dist(1, 327) =", bfs(adj, 1).get(327))
    seen, comps = set(), 0
    for u in nodes:
        if u not in seen:
            comps += 1
            seen |= set(bfs(adj, u))
    ecc = [max(bfs(adj, u).values()) for u in nodes]
    print("components:", comps, " diameter:", max(ecc), " radius:", min(ecc))


def q12_distance_two_candidates():
    """QUESTION 12: Only consider candidate pairs at distance exactly 2. How many are
    there, and is Jaccard > 0 exactly for those pairs?"""
    nodes, adj = load()
    d2 = set()
    for u in nodes:
        for v, dv in bfs(adj, u).items():
            if dv == 2 and u < v:
                d2.add((u, v))
    pos = {p for p, s in jaccard_all(nodes, adj).items() if s > 0}
    print("pairs at distance 2:", len(d2), " Jaccard>0 pairs:", len(pos), " same set:", d2 == pos)


# =================================================== 4. RANKING VARIANTS ===
def q13_per_node_predictions(node=1, k=5):
    """QUESTION 13: For a given node, list the K most likely new neighbours (Jaccard and
    Katz). Then give, for every node, its single best new partner."""
    nodes, adj = load()
    jd = {(node, v): jaccard(adj, node, v) for v in nodes if v != node and v not in adj[node]}
    kt = katz_single(nodes, adj, node)
    kd = {(node, v): kt[v] for v in nodes if v != node and v not in adj[node]}
    print(f"node {node} Jaccard:"); show(top_k(jd, k), k)
    print(f"node {node} Katz:"); show(top_k(kd, k), k)
    best = {}
    for u in nodes[:10]:
        c = {(u, v): jaccard(adj, u, v) for v in nodes if v != u and v not in adj[u]}
        s, _, v = top_k(c, 1)[0]
        best[u] = (v, round(s, 4))
    print("best Jaccard partner for first 10 nodes:", best)


def q14_ascending_and_zero_scores():
    """QUESTION 14: Print the K LEAST likely edges, and count non-edges with score 0."""
    nodes, adj = load()
    J = jaccard_all(nodes, adj)
    print("least likely (ties by id):"); show(top_k(J, 5, desc=False))
    print("non-edges with Jaccard = 0:", sum(1 for s in J.values() if s == 0), "of", len(J))


def q15_threshold_count(t=0.4):
    """QUESTION 15: How many non-edges have Jaccard >= t? List them."""
    nodes, adj = load()
    J = jaccard_all(nodes, adj)
    sel = sorted(((s, u, v) for (u, v), s in J.items() if s >= t), reverse=True)
    print(f"{len(sel)} non-edges with Jaccard >= {t}"); show(sel, 5)


def q16_manual_top_k_without_sort(k=10):
    """QUESTION 16: Get the top-K without using sort()/heapq (e.g. keep a K-sized list
    and insert each score into its place). Verify against sort()."""
    nodes, adj = load()
    best = []                                           # sorted desc, length <= k
    for u, v in non_edges(nodes, adj):
        item = (jaccard(adj, u, v), -u, -v)             # -u,-v : smaller ids win ties
        if len(best) < k or item > best[-1]:
            pos = len(best)
            while pos > 0 and best[pos - 1] < item:
                pos -= 1
            best.insert(pos, item)
            if len(best) > k:
                best.pop()
    ref = top_k(jaccard_all(nodes, adj), k)
    print("matches sort():", [(s, -a, -b) for s, a, b in best] == ref)


def q17_ensemble_and_overlap(k=50):
    """QUESTION 17: Combine Jaccard and Katz by average rank, and report how many of
    the top-K edges Jaccard and Katz have in common."""
    nodes, adj = load()
    J, K = jaccard_all(nodes, adj), katz_all(nodes, adj)

    def ranks(d):
        order = sorted(d, key=lambda p: (-d[p], p))
        return {p: i + 1 for i, p in enumerate(order)}
    rj, rk = ranks(J), ranks(K)
    comb = {p: (rj[p] + rk[p]) / 2 for p in J}
    print("best by average rank (lower rank number is better):")
    for p in sorted(comb, key=lambda p: (comb[p], p))[:5]:
        print(f"  {p}  avg rank {comb[p]}  (JC rank {rj[p]}, KS rank {rk[p]})")
    sj = {(u, v) for _, u, v in top_k(J, k)}
    sk = {(u, v) for _, u, v in top_k(K, k)}
    print(f"overlap of top-{k} sets: {len(sj & sk)}")


def q18_combined_output_file(k=20):
    """QUESTION 18: Write ONE file with the top-K (by Katz) listing both scores, node
    degrees, and break ties by larger degree sum."""
    nodes, adj = load()
    K = katz_all(nodes, adj)
    rows = sorted(K, key=lambda p: (-round(K[p], 9), -(len(adj[p[0]]) + len(adj[p[1]])), p))[:k]
    path = os.path.join(OUT, "combined.txt")
    with open(path, "w") as f:
        f.write("rank u v katz jaccard deg_u deg_v\n")
        for r, (u, v) in enumerate(rows, 1):
            f.write(f"{r} {u} {v} {K[(u,v)]:.6f} {jaccard(adj,u,v):.6f} {len(adj[u])} {len(adj[v])}\n")
    print("written", path)


# ============================================= 5. PATHS / EXACT COUNTING ===
def q19_simple_paths_vs_walks(u=None, v=None, max_l=4):
    """QUESTION 19: Count SIMPLE paths of length 2..max_l between two nodes with DFS and
    compare with walk counts (A^l). Why do they differ?"""
    nodes, adj = load()
    if u is None:
        _, u, v = top_k(jaccard_all(nodes, adj), 1)[0]
    simple = {l: 0 for l in range(2, max_l + 1)}

    def dfs(x, length, seen):
        if x == v and length >= 1:
            if length >= 2:
                simple[length] += 1
            return
        if length == max_l:
            return
        for y in adj[x]:
            if y not in seen:
                seen.add(y); dfs(y, length + 1, seen); seen.remove(y)
    dfs(u, 0, {u})
    walks = {}
    cnt = {x: 0 for x in nodes}; cnt[u] = 1
    for l in range(1, max_l + 1):
        cnt = {x: sum(cnt[y] for y in adj[x]) for x in nodes}
        if l >= 2:
            walks[l] = cnt[v]
    print(f"pair ({u},{v})  simple paths: {simple}  walks: {walks}")
    print("walks >= simple paths: walks may revisit nodes (u-x-u-x-v), paths may not.")


def q20_adjacency_matrix_check():
    """QUESTION 20: Build the adjacency MATRIX from the adjacency lists and verify that
    (A^2)[u][v] equals the number of common neighbours for random pairs."""
    nodes, adj = load()
    idx = {u: i for i, u in enumerate(nodes)}
    n = len(nodes)
    A = [[0] * n for _ in range(n)]
    for u in nodes:
        for v in adj[u]:
            A[idx[u]][idx[v]] = 1
    random.seed(1)
    ok = True
    for _ in range(200):
        u, v = random.sample(nodes, 2)
        a2 = sum(A[idx[u]][k] * A[k][idx[v]] for k in range(n))
        ok &= a2 == sum(1 for x in adj[u] if x in adj[v])
    print("A^2 == common neighbours on 200 random pairs:", ok)


# ================================================= 6. STRUCTURAL CHANGES ===
def q21_directed_version():
    """QUESTION 21: Treat each input line 'i j' as a DIRECTED edge i -> j. Store out-lists
    and score every missing ordered pair (u -> v) with Jaccard on OUT-neighbours."""
    out = {}
    with open(GRAPH) as f:
        for line in f:
            p = line.split()
            u, v = int(p[0]), int(p[1])
            out.setdefault(u, set()); out.setdefault(v, set())
            out[u].add(v)
    nodes = sorted(out)
    d = {}
    for u in nodes:
        for v in nodes:
            if u != v and v not in out[u]:
                un = len(out[u] | out[v])
                d[(u, v)] = len(out[u] & out[v]) / un if un else 0.0
    print("ordered candidate pairs:", len(d))
    show(top_k(d, 3), 3)


def q22_dynamic_update():
    """QUESTION 22: Add a new edge and show its effect: |U-E| shrinks by one and the
    Jaccard of pairs involving the endpoints changes. Then remove an edge again."""
    nodes, adj = load()
    _, u, v = top_k(jaccard_all(nodes, adj), 1)[0]
    x = next(y for y in adj[v] if y not in adj[u])
    before = jaccard(adj, u, v)
    g2 = deepcopy(adj)
    g2[u][x] = 1.0; g2[x][u] = 1.0                       # add edge (u, x)
    print(f"added edge ({u},{x}); J({u},{v}) {before:.4f} -> {jaccard(g2, u, v):.4f}")
    del g2[u][x]; del g2[x][u]                           # remove it again
    print("after removal J back to", round(jaccard(g2, u, v), 4))


# ============================================== 7. EVALUATION (BIG ONE) ====
def q23_train_test_evaluation(frac=0.1, k=100, seed=42):
    """QUESTION 23: Evaluate the methods: hide 10% of edges as a test set, score the
    remaining graph, report precision@K and AUC (sampled) for Jaccard and Katz."""
    random.seed(seed)
    nodes, adj = load()
    edges = [(u, v) for u in nodes for v in adj[u] if u < v]
    test = set(random.sample(edges, int(frac * len(edges))))
    train = {u: dict(adj[u]) for u in nodes}
    for u, v in test:
        del train[u][v]; del train[v][u]
    J = jaccard_all(nodes, train)
    K = katz_all(nodes, train)
    negs = [p for p in J if p not in test]
    tl = list(test)
    for name, S in (("Jaccard", J), ("Katz", K)):
        prec = sum(1 for _, u, v in top_k(S, k) if (u, v) in test) / k
        auc = 0.0
        n = 5000
        for _ in range(n):
            a, b = S[random.choice(tl)], S[random.choice(negs)]
            auc += 1.0 if a > b else 0.5 if a == b else 0.0
        print(f"{name:8s} precision@{k} = {prec:.3f}   AUC ~ {auc/n:.3f}")


# ====================================================== THEORY / VIVA ======
THEORY = [
    ("What is U - E and how many elements here?",
     "All possible node pairs minus existing edges: 327*326/2 - 5818 = 47,483 non-existent edges."),
    ("Why adjacency lists and not a matrix?",
     "The graph is sparse (density ~0.11): lists need O(V+E) memory, a matrix O(V^2); iterating neighbours is O(d(x))."),
    ("Complexity of Jaccard for all pairs?",
     "O(V^2 * d) using set intersection (about min(d(u),d(v)) per pair)."),
    ("Complexity of the Katz computation?",
     "One BFS-style expansion per source: O(L * E) per source, O(V * L * E) total (L=6) ~ 20 million steps."),
    ("Why is Jaccard in [0,1]? When is it 0 or 1?",
     "Intersection <= union. 0: no common neighbour. 1: identical neighbour sets. Empty union -> define 0."),
    ("Why does Jaccard > 0 only for pairs at distance 2?",
     "A common neighbour x gives path u-x-v (length 2); no such x means no overlap, so score 0."),
    ("Why is beta small (0.1)?",
     "Longer paths carry weaker evidence; beta^l shrinks them geometrically. Also keeps the series convergent (beta < 1/largest eigenvalue)."),
    ("Walks vs simple paths in Katz?",
     "Katz classically sums walks (A^l). Simple paths of length 6 are exponential to enumerate; walks come from a cheap DP."),
    ("Why compute scores as integers / break ties by node id?",
     "Avoids float round-off differences and makes output deterministic."),
    ("How does the weighted version change things?",
     "Jaccard: sum min / sum max over neighbours. Katz: each walk contributes the product of its weights; normalise weights to avoid huge values."),
    ("Which score is better, Jaccard or Katz?",
     "Jaccard sees only 2-hop overlap (local); Katz also uses longer paths (global), so it can rank pairs with no common neighbour. Evaluate with precision@K/AUC (Q23)."),
    ("Why ignore the weight in Part 1?",
     "The assignment says treat w as 1: the network is analysed as unweighted friendship."),
    ("Is the graph simple? How do you guarantee it?",
     "Yes: self edges are skipped and the dict-of-neighbours structure collapses duplicate/reversed edges."),
    ("Limitations of link prediction by topology only?",
     "Ignores node attributes (class, gender), time, and edge weights; high-degree nodes get favoured by some scores."),
]


def theory():
    for i, (q, a) in enumerate(THEORY, 1):
        print(f"T{i}. {q}\n    -> {a}\n")


# ========================================================== RUNNER =========
QUESTIONS = [(int(n[1:3]), f) for n, f in sorted(globals().items())
             if n.startswith("q") and n[1:3].isdigit() and callable(f)]


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        for n, f in QUESTIONS:
            print(f"Q{n:02d}  " + f.__doc__.strip().split("\n")[0].replace("QUESTION %d: " % n, ""))
        return
    arg = argv[1]
    if arg == "theory":
        return theory()
    todo = QUESTIONS if arg == "all" else [(n, f) for n, f in QUESTIONS if n == int(arg)]
    for n, f in todo:
        print("=" * 70)
        print(" ".join(f.__doc__.split()))
        print("-" * 70)
        t = time.time()
        f(10) if n == 1 else f()          # Q1 uses K=10 in the demo instead of input()
        print(f"[{time.time()-t:.1f}s]")


if __name__ == "__main__":
    main(sys.argv)
