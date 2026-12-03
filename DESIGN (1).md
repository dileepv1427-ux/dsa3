# Design Explanation - Link Prediction (Lab Exam 3)

## Overview
`link_prediction.py` reads the friendship network, stores it as adjacency lists, scores every
non-existent edge (U - E) with Jaccard's coefficient and the Katz score, and writes the K
top-ranked pairs to `Jaccard.txt` and `Katz.txt`. Only the Python standard library is used.

## Data structure
- `load_graph` reads `i j w` lines, ignores `w`, drops self edges and duplicate edges
  (including `j i` after `i j`), and returns a dict: node -> sorted list of neighbours
  (adjacency lists). Degree d(x) = length of the list; |E| = sum of degrees / 2.
- `non_edges` enumerates every pair (u, v) with u < v that is not an edge. That is U - E.
  For the real data: 327*326/2 - 5818 = 47,483 pairs.

## Jaccard's coefficient
For each non-edge: |N(u) ∩ N(v)| / |N(u) ∪ N(v)| using Python sets built from the adjacency
lists. If the union is empty the score is 0.

## Katz score
KS(u,v) = sum over l = 2..6 of beta^l * (number of length-l paths between u and v), beta = 0.1.
- beta is kept as an exact fraction p/q, so every score is (integer)/q^6. Sorting uses exact
  values, so floating-point rounding can never create or break a tie.
- Two counting modes (`--katz-mode`):
  - `walks` (default): layer-by-layer BFS-style propagation. Starting from the source, the
    number of length-l walks to every node is computed from the length-(l-1) counts by
    walking the adjacency lists (this equals the matrix power A^l). Runs in about a second.
  - `paths`: exact count of simple paths (no repeated vertex) by depth-limited DFS from every
    source. This is the literal definition, but its cost grows like (average degree)^6 per
    source. It is fine for small graphs and is used as the reference in the tests.
- For non-adjacent u, v, walks and paths are identical for l = 2 and l = 3 (verified by a test);
  they differ from l = 4 onward, where walks may revisit vertices.

## Ranking and output
Non-edges are sorted by score, highest first; ties are broken by (u, v) ascending so output
is deterministic. The first K are written as `u v score`, one per line. K comes from `-k`
or is asked on the keyboard.

## Testing (`test_link_prediction.py`, 13 tests)
Hand-computed Jaccard and Katz values on tiny graphs; loader edge cases; `paths` mode checked
against an independent brute-force enumeration; `walks` mode checked against explicit matrix
powers; the end-to-end output files; ordering/tie-breaking and K handling.
