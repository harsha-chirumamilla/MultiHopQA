"""Degree-preserving control for cross-paragraph sentence edges."""

from random import Random

from multihopqa.graph.builder import _article_key


def shuffle_cross_paragraph_edges(adjacency, nodes, seed):
    """Rewire only cross-paragraph edges by undirected double-edge swaps.

    Self-loops, within-paragraph links, and every sentence's degree are exact
    invariants. Returns a copy and the original and surviving cross-edge counts.
    """
    articles = [_article_key(node, i) for i, node in enumerate(nodes)]
    original = {
        (i, j) for i, row in enumerate(adjacency) for j in range(i + 1, len(row))
        if row[j] and articles[i] != articles[j]
    }
    edges = sorted(original)
    current = set(edges)
    rng = Random(seed)
    if len(edges) >= 2:
        for _ in range(12 * len(edges)):
            i, j = rng.sample(range(len(edges)), 2)
            a, b = edges[i]
            c, d = edges[j]
            if len({a, b, c, d}) != 4:
                continue
            if rng.randrange(2):
                c, d = d, c
            if articles[a] == articles[d] or articles[c] == articles[b]:
                continue
            first = (min(a, d), max(a, d))
            second = (min(c, b), max(c, b))
            if first in current or second in current:
                continue
            current.remove(edges[i])
            current.remove(edges[j])
            edges[i], edges[j] = first, second
            current.update((first, second))
    result = [list(row) for row in adjacency]
    for a, b in original - current:
        result[a][b] = result[b][a] = False
    for a, b in current - original:
        result[a][b] = result[b][a] = True
    return result, len(original), len(original & current)
