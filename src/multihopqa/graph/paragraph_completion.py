"""Recover a question-named paragraph link at a fixed total edge budget."""

from collections import defaultdict
from itertools import combinations
from random import Random

from multihopqa.graph.builder import EDGE_TYPE_COUNT, _article_key, _contains_phrase
from multihopqa.graph.entity_normalization import normalize_entity
from multihopqa.graph.routing import _candidate_scores


PARAGRAPH_COMPLETION_MODES = ("off", "named", "random")


def paragraph_replacement(graph, nodes, question, seed):
    """Choose one shared removal and the two matched candidate additions."""
    articles = defaultdict(list)
    for index, node in enumerate(nodes):
        articles[_article_key(node, index)].append(index)
    groups = list(articles.values())
    query = normalize_entity(question).split()
    named = [
        group for group in groups
        if _contains_phrase(query, normalize_entity(nodes[group[0]]["title"]).split())
    ]
    if len(named) != 2:
        return None

    first, second = named
    if any(graph.adjacency[left][right] for left in first for right in second):
        return None

    _, _, _, relevance, _, _ = _candidate_scores(nodes, question)
    # Keep all existing paragraph connections. Reclaim a redundant edge from
    # a pair of articles outside the two named by the question.
    unnamed = [group for group in groups if group not in named]
    removable = []
    for left_group, right_group in combinations(unnamed, 2):
        edges = [(a, b) for a in left_group for b in right_group if graph.adjacency[a][b]]
        if len(edges) > 1:
            removable.extend(edges)
    if not removable:
        return None

    removed = min(removable, key=lambda edge: (sum(relevance[i] for i in edge), edge))

    def representative(group):
        return max(group, key=lambda i: (relevance[i], -i))

    # Sample a previously unlinked pair uniformly at paragraph level. Apply
    # exactly the same sentence-ranking rule as for the targeted addition.
    unlinked = [
        (a, b) for a, b in combinations(groups, 2)
        if not any(graph.adjacency[i][j] for i in a for j in b)
    ]
    random_pair = Random(seed).choice(unlinked)
    additions = {
        "named": (representative(first), representative(second)),
        "random": tuple(representative(group) for group in random_pair),
    }
    return removed, additions


def complete_paragraph_graph(graph, nodes, question, mode="off", seed=0):
    """Return a graph with at most one new cross-paragraph link.

    New links have neutral confidence and no title/entity provenance. They
    therefore participate in ordinary GAT attention with no relation bias.
    """
    if mode not in PARAGRAPH_COMPLETION_MODES:
        raise ValueError(f"Unknown paragraph completion mode: {mode}")
    if mode == "off":
        return graph
    replacement = paragraph_replacement(graph, nodes, question, seed)
    if replacement is None:
        return graph

    removed, additions = replacement
    updated = type(graph)(*([row[:] for row in matrix] for matrix in graph))
    for (left, right), active in ((removed, False), (additions[mode], True)):
        updated.adjacency[left][right] = updated.adjacency[right][left] = active
        updated.edge_types[left][right] = updated.edge_types[right][left] = [False] * EDGE_TYPE_COUNT
        updated.edge_confidence[left][right] = updated.edge_confidence[right][left] = float(active)
    return updated
