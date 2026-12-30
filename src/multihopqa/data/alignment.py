def read_context(context):
    """Return context as [(title, [sentence, ...]), ...].

    Hugging Face can represent a sequence of records as a dictionary of lists;
    accepting that form and a list of records makes the expected data shape clear.
    """
    if isinstance(context, dict):
        titles = context.get("title")
        sentence_lists = context.get("sentences")

        if titles is None or sentence_lists is None:
            raise ValueError("Context must contain 'title' and 'sentences'.")
        if len(titles) != len(sentence_lists):
            raise ValueError("Context title and sentence counts do not match.")

        paragraphs = []
        for title, sentences in zip(titles, sentence_lists):
            paragraphs.append((str(title), list(sentences)))
        return paragraphs

    if isinstance(context, list):
        paragraphs = []
        for paragraph in context:
            if isinstance(paragraph, (list, tuple)) and len(paragraph) == 2:
                title, sentences = paragraph
                paragraphs.append((str(title), list(sentences)))
                continue
            if not isinstance(paragraph, dict):
                raise ValueError("Each context paragraph must be a title and sentences pair or a dictionary.")
            if "title" not in paragraph or "sentences" not in paragraph:
                raise ValueError("Each paragraph needs a title and sentences.")
            paragraphs.append((str(paragraph["title"]), list(paragraph["sentences"])))
        return paragraphs

    raise ValueError("Context must be a dictionary or a list of paragraphs.")


def read_supporting_facts(supporting_facts):
    if isinstance(supporting_facts, dict):
        titles = supporting_facts.get("title")
        sentence_ids = supporting_facts.get("sent_id")

        if titles is None or sentence_ids is None:
            raise ValueError("Supporting facts need 'title' and 'sent_id'.")
        if len(titles) != len(sentence_ids):
            raise ValueError("Supporting-fact title and sentence counts do not match.")

        return [(str(title), int(sentence_id)) for title, sentence_id in zip(titles, sentence_ids)]

    if isinstance(supporting_facts, list):
        facts = []
        for fact in supporting_facts:
            if isinstance(fact, dict):
                title = fact.get("title")
                sentence_id = fact.get("sent_id", fact.get("sentence_index"))
            elif isinstance(fact, (list, tuple)) and len(fact) == 2:
                title, sentence_id = fact
            else:
                raise ValueError("Each supporting fact must contain a title and sentence index.")

            if title is None or sentence_id is None:
                raise ValueError("A supporting fact is missing its title or sentence index.")
            facts.append((str(title), int(sentence_id)))
        return facts

    raise ValueError("Supporting facts must be a dictionary or a list.")


def make_sentence_nodes(paragraphs, supporting_facts):
    """Flatten paragraph sentences without changing their original positions."""
    support_keys = set(supporting_facts)
    available_keys = set()
    sentence_nodes = []

    for paragraph_index, (title, sentences) in enumerate(paragraphs):
        for sentence_index, sentence in enumerate(sentences):
            key = (title, sentence_index)
            available_keys.add(key)
            sentence_nodes.append(
                {
                    "node_index": len(sentence_nodes),
                    "paragraph_index": paragraph_index,
                    "title": title,
                    "sentence_index": sentence_index,
                    "text": str(sentence),
                    "is_supporting_fact": key in support_keys,
                }
            )

    support_records = []
    unmatched_records = []
    for title, sentence_index in supporting_facts:
        fact = {"title": title, "sentence_index": sentence_index}
        support_records.append(fact)
        if (title, sentence_index) not in available_keys:
            unmatched_records.append(fact)

    return sentence_nodes, support_records, unmatched_records


def casefold_span_offsets(text, answer):
    """Return case-insensitive answer spans as offsets into the original text.

    Case folding can expand a source character (for example, ``ß`` becomes
    ``ss``). Keep an index map so the returned offsets still address the
    unmodified sentence stored in the JSONL file.
    """
    text = str(text)
    folded_answer = str(answer).strip().casefold()
    if not folded_answer:
        return []

    folded_parts = []
    source_starts = []
    source_ends = []
    for source_index, character in enumerate(text):
        folded_character = character.casefold()
        folded_parts.append(folded_character)
        source_starts.extend([source_index] * len(folded_character))
        source_ends.extend([source_index + 1] * len(folded_character))

    folded_text = "".join(folded_parts)
    spans = []
    search_start = 0
    while True:
        folded_start = folded_text.find(folded_answer, search_start)
        if folded_start < 0:
            break
        folded_end = folded_start + len(folded_answer)
        spans.append((source_starts[folded_start], source_ends[folded_end - 1]))
        search_start = folded_start + 1
    return spans


def make_answer_span_candidates(sentence_nodes, answer):
    candidates = []
    for node in sentence_nodes:
        for char_start, char_end in casefold_span_offsets(node["text"], answer):
            candidates.append(
                {
                    "node_index": node["node_index"],
                    "sentence_index": node["sentence_index"],
                    "char_start": char_start,
                    "char_end": char_end,
                    "is_supporting_fact": node["is_supporting_fact"],
                }
            )
    return candidates
