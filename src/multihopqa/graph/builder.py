"""Build sparse, typed sentence graphs for HotpotQA examples."""

from math import sqrt
from typing import NamedTuple

from multihopqa.graph.entity_extraction import extract_entities
from multihopqa.graph.entity_normalization import normalize_entity


EDGE_TYPE_SELF = 0
EDGE_TYPE_PARAGRAPH = 1
EDGE_TYPE_TITLE = 2
EDGE_TYPE_ENTITY = 3
EDGE_TYPE_COUNT = 4
EDGE_TYPE_NAMES = ("self", "paragraph", "title", "entity")


class SentenceGraph(NamedTuple):
    """Adjacency and edge provenance aligned to the sentence-node order."""

    adjacency: list[list[bool]]
    edge_types: list[list[list[bool]]]
    edge_confidence: list[list[float]]


def _article_key(node, node_index):
    paragraph_index = node.get("paragraph_index")
    if paragraph_index is not None:
        return "paragraph", paragraph_index

    title = normalize_entity(node.get("title", ""))
    if title:
        return "title", title
    return "node", node_index


def _sentence_order(node, node_index):
    try:
        sentence_index = int(node.get("sentence_index", node_index))
    except (TypeError, ValueError):
        sentence_index = node_index
    return sentence_index, node_index


def _contains_phrase(tokens, phrase_tokens):
    if not phrase_tokens or len(phrase_tokens) > len(tokens):
        return False

    phrase_length = len(phrase_tokens)
    return any(
        tokens[start : start + phrase_length] == phrase_tokens
        for start in range(len(tokens) - phrase_length + 1)
    )


def _set_undirected_relation(
    edge_types, edge_confidence, first, second, relation, confidence=1.0
):
    edge_types[first][second][relation] = True
    edge_types[second][first][relation] = True
    edge_confidence[first][second] = max(edge_confidence[first][second], confidence)
    edge_confidence[second][first] = max(edge_confidence[second][first], confidence)


def build_sentence_graph(sentence_nodes):
    """Build adjacency, multi-label edge types, and confidence priors.

    Paragraph, title, and entity relations remain separate so the GAT can learn
    relation-specific attention biases. Entity links get a local rarity prior:
    an entity mentioned in many candidate paragraphs is a weaker bridge than an
    entity shared by just two paragraphs. The model can still learn to override
    this prior from its question-conditioned sentence representations.
    """
    node_count = len(sentence_nodes)
    edge_types = [
        [[False for _ in range(EDGE_TYPE_COUNT)] for _ in range(node_count)]
        for _ in range(node_count)
    ]
    edge_confidence = [
        [0.0 for _ in range(node_count)] for _ in range(node_count)
    ]
    article_nodes = {}

    for node_index, node in enumerate(sentence_nodes):
        _set_undirected_relation(
            edge_types,
            edge_confidence,
            node_index,
            node_index,
            EDGE_TYPE_SELF,
        )
        article_nodes.setdefault(_article_key(node, node_index), []).append(node_index)

    article_anchors = {}
    article_titles = {}
    for article_key, node_indexes in article_nodes.items():
        anchor = min(
            node_indexes,
            key=lambda index: _sentence_order(sentence_nodes[index], index),
        )
        article_anchors[article_key] = anchor
        article_titles[article_key] = normalize_entity(
            sentence_nodes[anchor].get("title", "")
        ).split()

        # Preserve paragraph context with O(n) star edges. Edge provenance keeps
        # this relation distinguishable from cross-paragraph evidence links.
        for node_index in node_indexes:
            if node_index != anchor:
                _set_undirected_relation(
                    edge_types,
                    edge_confidence,
                    anchor,
                    node_index,
                    EDGE_TYPE_PARAGRAPH,
                )

    title_targets = [
        (article_key, title_tokens, article_anchors[article_key])
        for article_key, title_tokens in article_titles.items()
        if title_tokens
    ]
    for node_index, node in enumerate(sentence_nodes):
        sentence_tokens = normalize_entity(node.get("text", "")).split()
        source_article = _article_key(node, node_index)
        for target_article, title_tokens, target_anchor in title_targets:
            if target_article == source_article:
                continue
            if _contains_phrase(sentence_tokens, title_tokens):
                _set_undirected_relation(
                    edge_types,
                    edge_confidence,
                    node_index,
                    target_anchor,
                    EDGE_TYPE_TITLE,
                )

    entity_to_article_nodes = {}
    for node_index, node in enumerate(sentence_nodes):
        article_key = _article_key(node, node_index)
        for entity in extract_entities(node.get("text", "")):
            normalized_entity = normalize_entity(entity)
            if normalized_entity:
                entity_to_article_nodes.setdefault(normalized_entity, {}).setdefault(
                    article_key, []
                ).append(node_index)

    for article_nodes_by_entity in entity_to_article_nodes.values():
        article_count = len(article_nodes_by_entity)
        if article_count < 2:
            continue

        # Collapse repeated mentions within one paragraph to a single sentence
        # representative. Scale common-entity bridges down to limit noisy hubs.
        entity_confidence = sqrt(2.0 / article_count)
        representatives = [
            min(
                node_indexes,
                key=lambda index: _sentence_order(sentence_nodes[index], index),
            )
            for node_indexes in article_nodes_by_entity.values()
        ]
        representative = representatives[0]
        for node_index in representatives[1:]:
            _set_undirected_relation(
                edge_types,
                edge_confidence,
                representative,
                node_index,
                EDGE_TYPE_ENTITY,
                confidence=entity_confidence,
            )

    adjacency = [
        [any(relation_mask) for relation_mask in row]
        for row in edge_types
    ]
    return SentenceGraph(adjacency, edge_types, edge_confidence)


def build_adjacency(sentence_nodes):
    """Build the binary adjacency matrix used by diagnostics and legacy code."""
    return build_sentence_graph(sentence_nodes).adjacency
