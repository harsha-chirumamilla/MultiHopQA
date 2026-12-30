"""Retrieve additional HotpotQA paragraphs by Wikipedia title."""

import json
import re
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from math import log1p
from pathlib import Path
from tempfile import TemporaryDirectory

from multihopqa.data.alignment import make_sentence_nodes


WORD = re.compile(r"[^\W_]+", re.UNICODE)
PROPER_NAME = re.compile(r"(?<!\w)(?:[A-Z][\w’'.-]+(?:\s+(?:of|the|and|de|van|von))?\s*)+")
STOP_WORDS = frozenset(
    "a an the i is was are were of for in and or at by to with from on as be s his her its "
    "which what when where who how did does has have had do than that this it named known called first "
    "film movie american born name release year country one two often also featured".split()
)


def _words(text):
    return WORD.findall(text.casefold())


def _title_key(title):
    return " ".join(_words(title))


def _title_phrases(words):
    for start, word in enumerate(words):
        if word in STOP_WORDS or len(word) <= 1:
            continue
        for end in range(start + 1, min(start + 8, len(words)) + 1):
            if words[end - 1] not in STOP_WORDS:
                yield words[start:end]


def _candidate_titles(row, sentence_predictions):
    candidates = {}
    for words in _title_phrases(_words(row["question"])):
        if len(words) == 1 and (len(words[0]) < 4 or words[0].isdigit()):
            continue
        candidates[" ".join(words)] = (3.2 + 1.10 * len(set(words) - STOP_WORDS), True)

    paragraphs = dict(row["context"])
    for rank, (title, sentence_index) in enumerate(sentence_predictions):
        sentences = paragraphs.get(title, [])
        if not 0 <= sentence_index < len(sentences):
            continue
        for name in PROPER_NAME.findall(sentences[sentence_index]):
            for words in _title_phrases(_words(name)):
                if len(words) < 2:
                    continue
                title_key = " ".join(words)
                score = 3.8 - 0.4 * rank - 1.05 + 0.50 * min(4, len(set(words) - STOP_WORDS))
                if title_key not in candidates or score > candidates[title_key][0]:
                    candidates[title_key] = (score, False)

    for title in paragraphs:
        candidates.pop(_title_key(title), None)
    return candidates


def _training_paragraphs(training_contexts, wanted_titles=None):
    """Yield each training article's text and preserve its original sentence IDs."""
    seen = set()
    with training_contexts.open("rb") as stream:
        for line in stream:
            title = None
            sentences = None
            for node in json.loads(line)["sentences"]:
                if node["title"] != title:
                    if sentences is not None:
                        yield title, sentences
                    title = node["title"]
                    sentences = None
                    if title not in seen:
                        seen.add(title)
                        if wanted_titles is None or _title_key(title) in wanted_titles:
                            sentences = []
                if sentences is not None:
                    index = node["sentence_index"]
                    sentences.extend([""] * (index + 1 - len(sentences)))
                    sentences[index] = node["text"]
            if sentences is not None:
                yield title, sentences


def retrieve_training_paragraphs(rows, seed_predictions, training_contexts, limit):
    """Rank titles from questions and predicted evidence, then return up to limit per question."""
    candidates = {
        row["id"]: _candidate_titles(row, seed_predictions[row["id"]]) for row in rows
    }
    wanted_titles = {title for options in candidates.values() for title in options}
    paragraphs = defaultdict(dict)
    for title, sentences in _training_paragraphs(training_contexts, wanted_titles):
        paragraphs[_title_key(title)][title] = sentences

    question_words = {row["id"]: set(_words(row["question"])) - STOP_WORDS for row in rows}
    frequencies = Counter(word for words in question_words.values() for word in words)
    weights = {word: log1p(len(rows) / count) for word, count in frequencies.items()}
    paragraph_words = {
        title: set(_words(" ".join(sentences))) - STOP_WORDS
        for options in paragraphs.values()
        for title, sentences in options.items()
    }
    results = {}
    for question_id, query_terms in question_words.items():
        ranked = []
        for title_key, (score, mentioned_in_question) in candidates[question_id].items():
            if title_key not in paragraphs:
                continue
            title_match = set(title_key.split()) & query_terms
            if mentioned_in_question:
                score += 0.12 * sum(weights[term] for term in title_match)
            for title, sentences in paragraphs[title_key].items():
                passage_match = (paragraph_words[title] & query_terms) - title_match
                passage_score = 0.21 * sum(weights[term] for term in passage_match)
                ranked.append((score + passage_score, title, sentences, title_key))
        ranked.sort(key=lambda option: (-option[0], option[1]))

        selected = []
        selected_keys = set()
        for _, title, sentences, title_key in ranked:
            if title_key not in selected_keys:
                selected.append((title, sentences))
                selected_keys.add(title_key)
                if len(selected) == limit:
                    break
        results[question_id] = selected
    return results


def build_bm25_index(training_contexts, index_path):
    """Build a title and paragraph index from text in the prepared training split."""
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=index_path.parent) as directory:
        temporary = Path(directory) / index_path.name
        with closing(sqlite3.connect(temporary)) as connection, connection:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("CREATE TABLE passages (id INTEGER PRIMARY KEY, title TEXT, sentences TEXT)")
            connection.execute("CREATE VIRTUAL TABLE search USING fts5(title, body, tokenize='porter unicode61')")
            for index, (title, sentences) in enumerate(_training_paragraphs(training_contexts), 1):
                connection.execute(
                    "INSERT INTO passages VALUES (?, ?, ?)",
                    (index, title, json.dumps(sentences, ensure_ascii=False)),
                )
                connection.execute(
                    "INSERT INTO search(rowid, title, body) VALUES (?, ?, ?)",
                    (index, title, " ".join(sentences)),
                )
        temporary.replace(index_path)


def _bm25_batch(index_path, rows, title_matches, question_terms, frequencies, limit):
    connection = sqlite3.connect(index_path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        result = {}
        for row in rows:
            qid = row["id"]
            titles = title_matches[qid]
            selected = titles[:limit - 1]
            used = {_title_key(title) for title, _ in [*row["context"], *selected]}
            terms = sorted(question_terms[qid], key=lambda term: (frequencies[term], term))[:7]
            query = " OR ".join(f'"{term}"' for term in terms)
            if query:
                matches = connection.execute(
                    "SELECT rowid FROM search WHERE search MATCH ? ORDER BY rank LIMIT 24",
                    (query,),
                )
                for (row_id,) in matches:
                    title, sentences = connection.execute(
                        "SELECT title, sentences FROM passages WHERE id = ?", (row_id,)
                    ).fetchone()
                    key = _title_key(title)
                    if key not in used:
                        selected.append((title, json.loads(sentences)))
                        used.add(key)
                        if len(selected) == limit:
                            break
            if len(selected) < limit:
                for title, sentences in titles[limit - 1:]:
                    if _title_key(title) not in used:
                        selected.append((title, sentences))
                        break
            result[qid] = selected
        return result
    finally:
        connection.close()


def add_bm25_paragraphs(rows, title_matches, index_path, limit, workers=4):
    """Reserve one candidate slot for lexical passage search."""
    question_terms = {row["id"]: set(_words(row["question"])) - STOP_WORDS for row in rows}
    frequencies = Counter(word for words in question_terms.values() for word in words)
    results = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        batches = [
            executor.submit(_bm25_batch, index_path, rows[offset::workers], title_matches,
                            question_terms, frequencies, limit)
            for offset in range(workers)
        ]
        for batch in batches:
            results.update(batch.result())
    return results


def append_retrieved_paragraphs(rows, additions):
    """Add paragraphs before the collator builds the graph and BERT windows."""
    for row in rows:
        paragraphs = [*row["context"], *additions.get(row["id"], [])]
        nodes, _, _ = make_sentence_nodes(paragraphs, [])
        yield {
            "id": row["id"],
            "question": row["question"],
            "sentences": nodes,
            "answer": "",
            "answer_kind": "span",
            "answer_span_candidates": [],
            "supporting_facts": [],
        }
