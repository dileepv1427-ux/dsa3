"""
30 GRAPH PROBLEMS - Python solutions + tests  (standard library only)

Run all tests:  python graph_leetcode_solutions.py
Each solution has: pattern used, time/space complexity, and a test taken from
the LeetCode examples.  Function names follow LeetCode.

Numbering notes (your list vs. LeetCode):
  * #7 "Max Area of Island" is LC 695 (LC 694 is "Number of Distinct Islands");
    both are included.
  * #30 "Minimum Cost to Make at Least One Valid Path in a Grid" is LC 1368
    (LC 1765 is "Map of Highest Peak"); both are included.
  * LC 269 Alien Dictionary and LC 261 Graph Valid Tree and LC 323 are premium
    on LeetCode, but the problem statements are standard.
"""
import heapq
from collections import defaultdict, deque

DIRS4 = [(1, 0), (-1, 0), (0, 1), (0, -1)]


# ======================================================================
# GRAPH TRAVERSAL: BFS / DFS ON GRIDS AND GRAPHS
# ======================================================================

# 1. Number of Islands (LC 200)  - connected components on a grid
#    O(R*C) time, O(R*C) space (iterative DFS stack)
def numIslands(grid):
    R, C = len(grid), len(grid[0])
    seen = [[False] * C for _ in range(R)]
    count = 0
    for i in range(R):
        for j in range(C):
            if grid[i][j] == "1" and not seen[i][j]:
                count += 1
                seen[i][j] = True
                stack = [(i, j)]
                while stack:
                    r, c = stack.pop()
                    for dr, dc in DIRS4:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] == "1" and not seen[nr][nc]:
                            seen[nr][nc] = True
                            stack.append((nr, nc))
    return count


# 2. Clone Graph (LC 133) - DFS/BFS with old->new map
#    O(V+E)
class Node:
    def __init__(self, val=0, neighbors=None):
        self.val = val
        self.neighbors = neighbors if neighbors is not None else []


def cloneGraph(node):
    if not node:
        return None
    clones = {node: Node(node.val)}
    q = deque([node])
    while q:
        cur = q.popleft()
        for nb in cur.neighbors:
            if nb not in clones:
                clones[nb] = Node(nb.val)
                q.append(nb)
            clones[cur].neighbors.append(clones[nb])
    return clones[node]


# 3. Rotting Oranges (LC 994) - multi-source BFS, level = minute
#    O(R*C)
def orangesRotting(grid):
    R, C = len(grid), len(grid[0])
    q = deque()
    fresh = 0
    for i in range(R):
        for j in range(C):
            if grid[i][j] == 2:
                q.append((i, j))
            elif grid[i][j] == 1:
                fresh += 1
    minutes = 0
    while q and fresh:
        for _ in range(len(q)):
            r, c = q.popleft()
            for dr, dc in DIRS4:
                nr, nc = r + dr, c + dc
                if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] == 1:
                    grid[nr][nc] = 2
                    fresh -= 1
                    q.append((nr, nc))
        minutes += 1
    return minutes if fresh == 0 else -1


# 4. Pacific Atlantic Water Flow (LC 417) - reverse BFS from each ocean
#    Water flows downhill, so from the ocean we climb to cells >= current.
#    O(R*C)
def pacificAtlantic(heights):
    R, C = len(heights), len(heights[0])

    def reach(starts):
        seen = set(starts)
        q = deque(starts)
        while q:
            r, c = q.popleft()
            for dr, dc in DIRS4:
                nr, nc = r + dr, c + dc
                if (0 <= nr < R and 0 <= nc < C and (nr, nc) not in seen
                        and heights[nr][nc] >= heights[r][c]):
                    seen.add((nr, nc))
                    q.append((nr, nc))
        return seen

    pac = [(0, j) for j in range(C)] + [(i, 0) for i in range(1, R)]
    atl = [(R - 1, j) for j in range(C)] + [(i, C - 1) for i in range(R - 1)]
    return [list(p) for p in sorted(reach(pac) & reach(atl))]


# 5. Word Ladder (LC 127) - BFS shortest path; wildcard buckets "h*t"
#    O(N * L^2)
def ladderLength(beginWord, endWord, wordList):
    words = set(wordList)
    if endWord not in words:
        return 0
    buckets = defaultdict(list)
    for w in words | {beginWord}:
        for i in range(len(w)):
            buckets[w[:i] + "*" + w[i + 1:]].append(w)
    q = deque([(beginWord, 1)])
    seen = {beginWord}
    while q:
        w, d = q.popleft()
        if w == endWord:
            return d
        for i in range(len(w)):
            key = w[:i] + "*" + w[i + 1:]
            for nxt in buckets[key]:
                if nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, d + 1))
            buckets[key] = []          # each bucket needs expanding only once
    return 0


# 6. Flood Fill (LC 733) - DFS
def floodFill(image, sr, sc, color):
    old = image[sr][sc]
    if old == color:
        return image
    R, C = len(image), len(image[0])
    stack = [(sr, sc)]
    image[sr][sc] = color
    while stack:
        r, c = stack.pop()
        for dr, dc in DIRS4:
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C and image[nr][nc] == old:
                image[nr][nc] = color
                stack.append((nr, nc))
    return image


# 7a. Max Area of Island (LC 695) - DFS returning component size
def maxAreaOfIsland(grid):
    R, C = len(grid), len(grid[0])
    best = 0
    for i in range(R):
        for j in range(C):
            if grid[i][j] == 1:
                grid[i][j] = 0
                stack, area = [(i, j)], 0
                while stack:
                    r, c = stack.pop()
                    area += 1
                    for dr, dc in DIRS4:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] == 1:
                            grid[nr][nc] = 0
                            stack.append((nr, nc))
                best = max(best, area)
    return best


# 7b. Number of Distinct Islands (LC 694) - shape signature relative to origin
def numDistinctIslands(grid):
    R, C = len(grid), len(grid[0])
    shapes = set()
    for i in range(R):
        for j in range(C):
            if grid[i][j] == 1:
                grid[i][j] = 0
                stack, cells = [(i, j)], []
                while stack:
                    r, c = stack.pop()
                    cells.append((r - i, c - j))
                    for dr, dc in DIRS4:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] == 1:
                            grid[nr][nc] = 0
                            stack.append((nr, nc))
                shapes.add(tuple(sorted(cells)))
    return len(shapes)


# ======================================================================
# SHORTEST PATH & TOPOLOGICAL SORT
# ======================================================================

# 8. Network Delay Time (LC 743) - Dijkstra, answer = max distance
#    O(E log V)
def networkDelayTime(times, n, k):
    g = defaultdict(list)
    for u, v, w in times:
        g[u].append((v, w))
    dist = {}
    pq = [(0, k)]
    while pq:
        d, u = heapq.heappop(pq)
        if u in dist:
            continue
        dist[u] = d
        for v, w in g[u]:
            if v not in dist:
                heapq.heappush(pq, (d + w, v))
    return max(dist.values()) if len(dist) == n else -1


# 9. Cheapest Flights Within K Stops (LC 787) - Bellman-Ford, k+1 rounds
#    Copy of previous round's distances so each round adds exactly one edge.
#    O(K * E)
def findCheapestPrice(n, flights, src, dst, k):
    INF = float("inf")
    dist = [INF] * n
    dist[src] = 0
    for _ in range(k + 1):
        nxt = dist[:]
        for u, v, w in flights:
            if dist[u] + w < nxt[v]:
                nxt[v] = dist[u] + w
        dist = nxt
    return dist[dst] if dist[dst] < INF else -1


# 10. Course Schedule (LC 207) - Kahn's algorithm; possible iff no cycle
def canFinish(numCourses, prerequisites):
    return len(findOrder(numCourses, prerequisites)) == numCourses


# 11. Course Schedule II (LC 210) - Kahn's topological order, O(V+E)
def findOrder(numCourses, prerequisites):
    g = [[] for _ in range(numCourses)]
    indeg = [0] * numCourses
    for a, b in prerequisites:         # b -> a
        g[b].append(a)
        indeg[a] += 1
    q = deque(i for i in range(numCourses) if indeg[i] == 0)
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in g[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return order if len(order) == numCourses else []


# 12. Shortest Path in Binary Matrix (LC 1091) - BFS, 8 directions
def shortestPathBinaryMatrix(grid):
    n = len(grid)
    if grid[0][0] or grid[n - 1][n - 1]:
        return -1
    q = deque([(0, 0, 1)])
    grid[0][0] = 1
    while q:
        r, c, d = q.popleft()
        if r == n - 1 and c == n - 1:
            return d
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n and grid[nr][nc] == 0:
                    grid[nr][nc] = 1
                    q.append((nr, nc, d + 1))
    return -1


# 13. Path With Minimum Effort (LC 1631) - Dijkstra where path cost = max edge
#     O(RC log RC)
def minimumEffortPath(heights):
    R, C = len(heights), len(heights[0])
    best = [[float("inf")] * C for _ in range(R)]
    best[0][0] = 0
    pq = [(0, 0, 0)]
    while pq:
        e, r, c = heapq.heappop(pq)
        if r == R - 1 and c == C - 1:
            return e
        if e > best[r][c]:
            continue
        for dr, dc in DIRS4:
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C:
                ne = max(e, abs(heights[nr][nc] - heights[r][c]))
                if ne < best[nr][nc]:
                    best[nr][nc] = ne
                    heapq.heappush(pq, (ne, nr, nc))
    return 0


# 14. Alien Dictionary (LC 269) - build letter graph from adjacent words, Kahn
#     Invalid: a longer word before its own prefix, or a cycle -> "".
def alienOrder(words):
    adj = {c: set() for w in words for c in w}
    indeg = {c: 0 for c in adj}
    for a, b in zip(words, words[1:]):
        if len(a) > len(b) and a.startswith(b):
            return ""
        for x, y in zip(a, b):
            if x != y:
                if y not in adj[x]:
                    adj[x].add(y)
                    indeg[y] += 1
                break
    q = deque(c for c in adj if indeg[c] == 0)
    out = []
    while q:
        c = q.popleft()
        out.append(c)
        for d in adj[c]:
            indeg[d] -= 1
            if indeg[d] == 0:
                q.append(d)
    return "".join(out) if len(out) == len(adj) else ""


# 15. Minimum Height Trees (LC 310) - peel leaves layer by layer (Kahn on
#     degree 1); the last 1 or 2 nodes are the centres.  O(V)
def findMinHeightTrees(n, edges):
    if n == 1:
        return [0]
    adj = [set() for _ in range(n)]
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    leaves = [i for i in range(n) if len(adj[i]) == 1]
    remaining = n
    while remaining > 2:
        remaining -= len(leaves)
        new = []
        for leaf in leaves:
            nb = adj[leaf].pop()
            adj[nb].remove(leaf)
            if len(adj[nb]) == 1:
                new.append(nb)
        leaves = new
    return leaves


# ======================================================================
# ADVANCED PATTERNS & CONNECTIVITY
# ======================================================================
class DSU:
    """Union-Find with path compression and union by size."""

    def __init__(self, n):
        self.p = list(range(n))
        self.sz = [1] * n
        self.count = n

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.sz[ra] < self.sz[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        self.sz[ra] += self.sz[rb]
        self.count -= 1
        return True


# 16. Redundant Connection (LC 684) - first edge whose ends are already joined
def findRedundantConnection(edges):
    d = DSU(len(edges) + 1)
    for a, b in edges:
        if not d.union(a, b):
            return [a, b]


# 17. Accounts Merge (LC 721) - union accounts that share an email
def accountsMerge(accounts):
    d = DSU(len(accounts))
    owner = {}
    for i, acc in enumerate(accounts):
        for e in acc[1:]:
            if e in owner:
                d.union(i, owner[e])
            else:
                owner[e] = i
    groups = defaultdict(set)
    for e, i in owner.items():
        groups[d.find(i)].add(e)
    return [[accounts[r][0]] + sorted(es) for r, es in groups.items()]


# 18. Graph Valid Tree (LC 261) - tree iff n-1 edges and no cycle
def validTree(n, edges):
    if len(edges) != n - 1:
        return False
    d = DSU(n)
    return all(d.union(a, b) for a, b in edges)


# 19. Number of Connected Components in an Undirected Graph (LC 323)
def countComponents(n, edges):
    d = DSU(n)
    for a, b in edges:
        d.union(a, b)
    return d.count


# 20. Is Graph Bipartite? (LC 785) - BFS two-colouring; odd cycle -> False
def isBipartite(graph):
    color = {}
    for s in range(len(graph)):
        if s in color:
            continue
        color[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in graph[u]:
                if v not in color:
                    color[v] = color[u] ^ 1
                    q.append(v)
                elif color[v] == color[u]:
                    return False
    return True


# 21. Critical Connections in a Network (LC 1192) - Tarjan's bridges.
#     disc[u] = discovery time, low[u] = earliest reachable via subtree + one
#     back edge. Edge (p,u) is a bridge iff low[u] > disc[p].  Iterative DFS
#     (no recursion-limit problems).  O(V+E)
def criticalConnections(n, connections):
    adj = [[] for _ in range(n)]
    for a, b in connections:
        adj[a].append(b)
        adj[b].append(a)
    disc = [-1] * n
    low = [0] * n
    t = 0
    res = []
    for s in range(n):
        if disc[s] != -1:
            continue
        disc[s] = low[s] = t
        t += 1
        stack = [(s, -1, iter(adj[s]))]
        while stack:
            u, p, it = stack[-1]
            for v in it:
                if v == p:
                    continue
                if disc[v] == -1:
                    disc[v] = low[v] = t
                    t += 1
                    stack.append((v, u, iter(adj[v])))
                    break
                low[u] = min(low[u], disc[v])
            else:
                stack.pop()
                if stack:
                    pu = stack[-1][0]
                    low[pu] = min(low[pu], low[u])
                    if low[u] > disc[pu]:
                        res.append([pu, u])
    return res


# 22. All Paths From Source to Target (LC 797) - DFS/backtracking on a DAG
def allPathsSourceTarget(graph):
    target = len(graph) - 1
    res, path = [], [0]

    def dfs(u):
        if u == target:
            res.append(path[:])
            return
        for v in graph[u]:
            path.append(v)
            dfs(v)
            path.pop()
    dfs(0)
    return res


# 23. Reconstruct Itinerary (LC 332) - Eulerian path, Hierholzer's algorithm.
#     Destinations sorted in reverse so pop() gives the smallest lexically.
def findItinerary(tickets):
    g = defaultdict(list)
    for a, b in sorted(tickets, reverse=True):
        g[a].append(b)
    stack, route = ["JFK"], []
    while stack:
        while g[stack[-1]]:
            stack.append(g[stack[-1]].pop())
        route.append(stack.pop())
    return route[::-1]


# 24. Min Cost to Connect All Points (LC 1584) - MST, Prim O(n^2) (dense graph)
def minCostConnectPoints(points):
    n = len(points)
    INF = float("inf")
    dist = [INF] * n
    used = [False] * n
    dist[0] = 0
    total = 0
    for _ in range(n):
        u = min((i for i in range(n) if not used[i]), key=dist.__getitem__)
        used[u] = True
        total += dist[u]
        for v in range(n):
            if not used[v]:
                d = abs(points[u][0] - points[v][0]) + abs(points[u][1] - points[v][1])
                if d < dist[v]:
                    dist[v] = d
    return total


# 25. Shortest Path Visiting All Nodes (LC 847) - BFS over (node, visited mask)
#     States: n * 2^n, start from every node simultaneously.
def shortestPathLength(graph):
    n = len(graph)
    full = (1 << n) - 1
    q = deque((i, 1 << i, 0) for i in range(n))
    seen = {(i, 1 << i) for i in range(n)}
    while q:
        u, mask, d = q.popleft()
        if mask == full:
            return d
        for v in graph[u]:
            st = (v, mask | (1 << v))
            if st not in seen:
                seen.add(st)
                q.append((*st, d + 1))
    return 0


# 26. Evaluate Division (LC 399) - weighted graph: a/b = w gives a->b (w), b->a (1/w)
def calcEquation(equations, values, queries):
    g = defaultdict(dict)
    for (a, b), v in zip(equations, values):
        g[a][b] = v
        g[b][a] = 1.0 / v

    def solve(src, dst):
        if src not in g or dst not in g:
            return -1.0
        seen = {src}
        q = deque([(src, 1.0)])
        while q:
            u, prod = q.popleft()
            if u == dst:
                return prod
            for v, w in g[u].items():
                if v not in seen:
                    seen.add(v)
                    q.append((v, prod * w))
        return -1.0
    return [solve(a, b) for a, b in queries]


# 27. Surrounded Regions (LC 130) - keep every 'O' reachable from the border,
#     flip the rest.  Mark safe cells 'T' first, then fix up.
def solve(board):
    R, C = len(board), len(board[0])
    stack = [(i, j) for i in range(R) for j in range(C)
             if (i in (0, R - 1) or j in (0, C - 1)) and board[i][j] == "O"]
    for r, c in stack:
        board[r][c] = "T"
    while stack:
        r, c = stack.pop()
        for dr, dc in DIRS4:
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C and board[nr][nc] == "O":
                board[nr][nc] = "T"
                stack.append((nr, nc))
    for i in range(R):
        for j in range(C):
            board[i][j] = "O" if board[i][j] == "T" else "X"
    return board


# 28. Swim in Rising Water (LC 778) - Dijkstra with cost = max height on path
def swimInWater(grid):
    n = len(grid)
    pq = [(grid[0][0], 0, 0)]
    seen = {(0, 0)}
    while pq:
        t, r, c = heapq.heappop(pq)
        if r == n - 1 and c == n - 1:
            return t
        for dr, dc in DIRS4:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and (nr, nc) not in seen:
                seen.add((nr, nc))
                heapq.heappush(pq, (max(t, grid[nr][nc]), nr, nc))


# 29. Maximum Score of a Node Sequence (LC 2242) - sequence a-x-y-b of length 4.
#     For the middle edge (x,y) only the 3 best-scoring neighbours of each end
#     can matter (we must avoid at most 2 clashing nodes).  O(E)
def maximumScore(scores, edges):
    nbr = [[] for _ in scores]
    for a, b in edges:
        nbr[a].append(b)
        nbr[b].append(a)
    for i in range(len(scores)):
        nbr[i] = heapq.nlargest(3, nbr[i], key=scores.__getitem__)
    best = -1
    for x, y in edges:
        for a in nbr[x]:
            if a == y:
                continue
            for b in nbr[y]:
                if b == x or b == a:
                    continue
                best = max(best, scores[a] + scores[x] + scores[y] + scores[b])
    return best


# 30a. Min Cost to Make at Least One Valid Path in a Grid (LC 1368)
#      0-1 BFS: following the cell's arrow costs 0, changing it costs 1.
#      Arrows: 1 right, 2 left, 3 down, 4 up.   O(R*C)
def minCost(grid):
    R, C = len(grid), len(grid[0])
    arrows = {1: (0, 1), 2: (0, -1), 3: (1, 0), 4: (-1, 0)}
    INF = float("inf")
    dist = [[INF] * C for _ in range(R)]
    dist[0][0] = 0
    dq = deque([(0, 0)])
    while dq:
        r, c = dq.popleft()
        for a, (dr, dc) in arrows.items():
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C:
                w = 0 if grid[r][c] == a else 1
                if dist[r][c] + w < dist[nr][nc]:
                    dist[nr][nc] = dist[r][c] + w
                    (dq.appendleft if w == 0 else dq.append)((nr, nc))
    return dist[R - 1][C - 1]


# 30b. Map of Highest Peak (LC 1765) - multi-source BFS from all water cells
def highestPeak(isWater):
    R, C = len(isWater), len(isWater[0])
    h = [[-1] * C for _ in range(R)]
    q = deque()
    for i in range(R):
        for j in range(C):
            if isWater[i][j]:
                h[i][j] = 0
                q.append((i, j))
    while q:
        r, c = q.popleft()
        for dr, dc in DIRS4:
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C and h[nr][nc] == -1:
                h[nr][nc] = h[r][c] + 1
                q.append((nr, nc))
    return h


# ======================================================================
# TESTS (LeetCode examples)
# ======================================================================
def run_tests():
    # 1
    g = [list("11000"), list("11000"), list("00100"), list("00011")]
    assert numIslands(g) == 3
    # 2
    n = [Node(i) for i in range(1, 5)]
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        n[a].neighbors.append(n[b]); n[b].neighbors.append(n[a])
    c = cloneGraph(n[0])
    assert c is not n[0] and c.val == 1
    assert sorted(x.val for x in c.neighbors) == [2, 4]
    assert all(x not in n for x in c.neighbors)
    # 3
    assert orangesRotting([[2, 1, 1], [1, 1, 0], [0, 1, 1]]) == 4
    assert orangesRotting([[2, 1, 1], [0, 1, 1], [1, 0, 1]]) == -1
    # 4
    h = [[1, 2, 2, 3, 5], [3, 2, 3, 4, 4], [2, 4, 5, 3, 1], [6, 7, 1, 4, 5], [5, 1, 1, 2, 4]]
    assert pacificAtlantic(h) == [[0, 4], [1, 3], [1, 4], [2, 2], [3, 0], [3, 1], [4, 0]]
    # 5
    assert ladderLength("hit", "cog", ["hot", "dot", "dog", "lot", "log", "cog"]) == 5
    assert ladderLength("hit", "cog", ["hot", "dot", "dog", "lot", "log"]) == 0
    # 6
    assert floodFill([[1, 1, 1], [1, 1, 0], [1, 0, 1]], 1, 1, 2) == [[2, 2, 2], [2, 2, 0], [2, 0, 1]]
    # 7
    assert maxAreaOfIsland([[0, 1, 0, 1], [1, 1, 0, 1], [0, 0, 0, 0], [1, 1, 1, 0]]) == 3
    assert numDistinctIslands([[1, 1, 0, 0, 0], [1, 1, 0, 0, 0], [0, 0, 0, 1, 1], [0, 0, 0, 1, 1]]) == 1
    assert numDistinctIslands([[1, 1, 0, 1, 1], [1, 0, 0, 0, 0], [0, 0, 0, 0, 1], [1, 1, 0, 1, 1]]) == 3
    # 8
    assert networkDelayTime([[2, 1, 1], [2, 3, 1], [3, 4, 1]], 4, 2) == 2
    assert networkDelayTime([[1, 2, 1]], 2, 2) == -1
    # 9
    fl = [[0, 1, 100], [1, 2, 100], [2, 0, 100], [1, 3, 600], [2, 3, 200]]
    assert findCheapestPrice(4, fl, 0, 3, 1) == 700
    assert findCheapestPrice(4, fl, 0, 3, 0) == -1
    # 10 / 11
    assert canFinish(2, [[1, 0]]) is True
    assert canFinish(2, [[1, 0], [0, 1]]) is False
    o = findOrder(4, [[1, 0], [2, 0], [3, 1], [3, 2]])
    assert o[0] == 0 and o[-1] == 3 and sorted(o) == [0, 1, 2, 3]
    assert findOrder(2, [[1, 0], [0, 1]]) == []
    # 12
    assert shortestPathBinaryMatrix([[0, 0, 0], [1, 1, 0], [1, 1, 0]]) == 4
    assert shortestPathBinaryMatrix([[1, 0, 0], [1, 1, 0], [1, 1, 0]]) == -1
    # 13
    assert minimumEffortPath([[1, 2, 2], [3, 8, 2], [5, 3, 5]]) == 2
    assert minimumEffortPath([[1, 2, 3], [3, 8, 4], [5, 3, 5]]) == 1
    # 14
    assert alienOrder(["wrt", "wrf", "er", "ett", "rftt"]) == "wertf"
    assert alienOrder(["z", "x", "z"]) == ""
    assert alienOrder(["abc", "ab"]) == ""
    # 15
    assert sorted(findMinHeightTrees(4, [[1, 0], [1, 2], [1, 3]])) == [1]
    assert sorted(findMinHeightTrees(6, [[3, 0], [3, 1], [3, 2], [3, 4], [5, 4]])) == [3, 4]
    # 16
    assert findRedundantConnection([[1, 2], [1, 3], [2, 3]]) == [2, 3]
    assert findRedundantConnection([[1, 2], [2, 3], [3, 4], [1, 4], [1, 5]]) == [1, 4]
    # 17
    acc = [["John", "johnsmith@mail.com", "john_newyork@mail.com"],
           ["John", "johnsmith@mail.com", "john00@mail.com"],
           ["Mary", "mary@mail.com"], ["John", "johnnybravo@mail.com"]]
    got = sorted(accountsMerge(acc))
    assert got == sorted([["John", "john00@mail.com", "john_newyork@mail.com", "johnsmith@mail.com"],
                          ["Mary", "mary@mail.com"], ["John", "johnnybravo@mail.com"]])
    # 18 / 19
    assert validTree(5, [[0, 1], [0, 2], [0, 3], [1, 4]]) is True
    assert validTree(5, [[0, 1], [1, 2], [2, 3], [1, 3], [1, 4]]) is False
    assert countComponents(5, [[0, 1], [1, 2], [3, 4]]) == 2
    # 20
    assert isBipartite([[1, 2, 3], [0, 2], [0, 1, 3], [0, 2]]) is False
    assert isBipartite([[1, 3], [0, 2], [1, 3], [0, 2]]) is True
    # 21
    assert criticalConnections(4, [[0, 1], [1, 2], [2, 0], [1, 3]]) == [[1, 3]]
    # 22
    assert sorted(allPathsSourceTarget([[1, 2], [3], [3], []])) == [[0, 1, 3], [0, 2, 3]]
    # 23
    assert findItinerary([["MUC", "LHR"], ["JFK", "MUC"], ["SFO", "SJC"], ["LHR", "SFO"]]) == ["JFK", "MUC", "LHR", "SFO", "SJC"]
    assert findItinerary([["JFK", "SFO"], ["JFK", "ATL"], ["SFO", "ATL"], ["ATL", "JFK"], ["ATL", "SFO"]]) == ["JFK", "ATL", "JFK", "SFO", "ATL", "SFO"]
    # 24
    assert minCostConnectPoints([[0, 0], [2, 2], [3, 10], [5, 2], [7, 0]]) == 20
    # 25
    assert shortestPathLength([[1, 2, 3], [0], [0], [0]]) == 4
    assert shortestPathLength([[1], [0, 2, 4], [1, 3, 4], [2], [1, 2]]) == 4
    # 26
    assert calcEquation([["a", "b"], ["b", "c"]], [2.0, 3.0],
                        [["a", "c"], ["b", "a"], ["a", "e"], ["a", "a"], ["x", "x"]]) == [6.0, 0.5, -1.0, 1.0, -1.0]
    # 27
    b = [list("XXXX"), list("XOOX"), list("XXOX"), list("XOXX")]
    assert ["".join(r) for r in solve(b)] == ["XXXX", "XXXX", "XXXX", "XOXX"]
    # 28
    assert swimInWater([[0, 2], [1, 3]]) == 3
    big = [[0, 1, 2, 3, 4], [24, 23, 22, 21, 5], [12, 13, 14, 15, 16], [11, 17, 18, 19, 20], [10, 9, 8, 7, 6]]
    assert swimInWater(big) == 16
    # 29
    assert maximumScore([5, 2, 9, 8, 4], [[0, 1], [1, 2], [2, 3], [0, 2], [1, 3], [2, 4]]) == 24
    assert maximumScore([9, 20, 6, 4, 11, 12], [[0, 3], [5, 3], [2, 4], [1, 3]]) == -1
    # 30
    assert minCost([[1, 1, 1, 1], [2, 2, 2, 2], [1, 1, 1, 1], [2, 2, 2, 2]]) == 3
    assert minCost([[1, 1, 3], [3, 2, 2], [1, 1, 4]]) == 0
    assert minCost([[1, 2], [4, 3]]) == 1
    assert highestPeak([[0, 1], [0, 0]]) == [[1, 0], [2, 1]]
    print("All tests passed (30 problems + 2 variants).")


if __name__ == "__main__":
    run_tests()
