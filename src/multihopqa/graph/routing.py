"""Reassign cross-paragraph edge endpoints under the existing graph budget."""

from collections import Counter, defaultdict
from itertools import product
from math import log
from random import Random

from multihopqa.graph.builder import (
    EDGE_TYPE_ENTITY,
    EDGE_TYPE_TITLE,
    _article_key,
    _contains_phrase,
    build_sentence_graph,
)
from multihopqa.graph.entity_extraction import extract_entities
from multihopqa.graph.entity_normalization import normalize_entity


ROUTING_MODES = ("anchor", "lexical", "question", "random")


def _candidate_scores(nodes, question):
    tokens = [normalize_entity(node["text"]).split() for node in nodes]
    terms = [set(sentence) for sentence in tokens]
    frequencies = Counter(term for sentence in terms for term in sentence)
    idf = {
        term: log((len(nodes) + 1) / (count + 1))
        for term, count in frequencies.items()
    }
    query = set(normalize_entity(question).split())
    relevance = [sum(idf[t] for t in sorted(sentence & query)) for sentence in terms]
    entities = [extract_entities(node["text"]) for node in nodes]
    titles = [normalize_entity(node.get("title", "")).split() for node in nodes]
    return tokens, terms, idf, relevance, entities, titles


def _rank_candidates(candidates, scores):
    tokens, terms, idf, relevance, entities, titles = scores
    candidates_by_relation = defaultdict(list)
    for left, right in candidates:
        title = _contains_phrase(tokens[left], titles[right]) or _contains_phrase(
            tokens[right], titles[left]
        )
        entity = bool(entities[left] & entities[right])
        overlap = sum(idf[t] for t in sorted(terms[left] & terms[right]))
        candidates_by_relation[title, entity].append(
            ((left, right), overlap, relevance[left] + relevance[right])
        )
    return candidates_by_relation


def build_routed_graph(nodes, question, mode="anchor", random_seed=0, base_graph=None):
    """Keep relation bundles, priors and edge counts per paragraph pair fixed.

    Lexical and question routing relocate edges to compatible mention endpoints.
    When a greedy move could consume a later edge's fallback, that endpoint is
    reserved. Random routing samples endpoint pairs without mention constraints.
    """
    if mode not in ROUTING_MODES:
        raise ValueError(f"Unknown graph routing mode: {mode}")
    graph = build_sentence_graph(nodes) if base_graph is None else base_graph
    if mode == "anchor":
        return graph

    articles = defaultdict(list)
    article_ids = []
    for index, node in enumerate(nodes):
        key = _article_key(node, index)
        articles[key].append(index)
        article_ids.append(key)

    article_order = {key: index for index, key in enumerate(articles)}
    slots = defaultdict(list)
    for left, row in enumerate(graph.adjacency):
        for right in range(left + 1, len(nodes)):
            if not row[right] or article_ids[left] == article_ids[right]:
                continue
            first, second = left, right
            if article_order[article_ids[first]] > article_order[article_ids[second]]:
                first, second = second, first
            slots[article_ids[first], article_ids[second]].append(
                ((first, second), graph.edge_types[first][second], graph.edge_confidence[first][second])
            )

    # Copy matrix rows, then replace cell values without mutating provenance lists.
    routed = type(graph)(*([row[:] for row in matrix] for matrix in graph))
    scores = _candidate_scores(nodes, question if mode == "question" else "") if mode != "random" else None
    rng = Random(random_seed)
    for (left_article, right_article), edges in slots.items():
        candidates = list(product(articles[left_article], articles[right_article]))
        if mode == "random":
            destinations = rng.sample(candidates, len(edges))
        else:
            ranked = _rank_candidates(candidates, scores)
            available = set(candidates) - {pair for pair, _, _ in edges}
            destinations = []
            for original, relations, _ in edges:
                available.add(original)
                requires_title = relations[EDGE_TYPE_TITLE]
                requires_entity = relations[EDGE_TYPE_ENTITY]
                compatible = [
                    (pair, overlap + relevance)
                    for (title, entity), group in ranked.items()
                    if (title or not requires_title) and (entity or not requires_entity)
                    for pair, overlap, relevance in group
                    if pair in available
                ]
                target = max(
                    compatible,
                    key=lambda item: (item[1], item[0] == original, item[0]),
                    default=(original, 0),
                )[0]
                destinations.append(target)
                available.remove(target)

        for (left, right), relations, _ in edges:
            routed.adjacency[left][right] = routed.adjacency[right][left] = False
            routed.edge_confidence[left][right] = routed.edge_confidence[right][left] = 0.0
            routed.edge_types[left][right] = routed.edge_types[right][left] = [False] * len(relations)
        for (left, right), (_, relations, confidence) in zip(destinations, edges):
            routed.adjacency[left][right] = routed.adjacency[right][left] = True
            routed.edge_confidence[left][right] = routed.edge_confidence[right][left] = confidence
            routed.edge_types[left][right] = routed.edge_types[right][left] = relations[:]
    return routed
