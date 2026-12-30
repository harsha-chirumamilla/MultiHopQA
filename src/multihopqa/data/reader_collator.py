import torch

from multihopqa.data.alignment import casefold_span_offsets
from multihopqa.graph.builder import EDGE_TYPE_COUNT
from multihopqa.graph.paragraph_completion import (
    PARAGRAPH_COMPLETION_MODES, complete_paragraph_graph,
)
from multihopqa.graph.routing import ROUTING_MODES, build_routed_graph


ANSWER_TYPES = {"yes": 0, "no": 1, "span": 2}


def _pad_context_window(
    tokenizer,
    question_ids,
    context_ids,
    context_offsets,
    context_start,
    max_sequence_length,
):
    """Build one padded pair encoding and map context offsets to the full text."""
    if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise ValueError("The reader tokenizer must define BERT-style CLS and SEP tokens.")

    input_ids = (
        [tokenizer.cls_token_id]
        + list(question_ids)
        + [tokenizer.sep_token_id]
        + list(context_ids)
        + [tokenizer.sep_token_id]
    )
    token_type_ids = (
        [0] * (len(question_ids) + 2) + [1] * (len(context_ids) + 1)
    )
    offset_mapping = (
        [(0, 0)] * (len(question_ids) + 2)
        + [
            tuple(offset)
            for offset in context_offsets[
                context_start : context_start + len(context_ids)
            ]
        ]
        + [(0, 0)]
    )
    if len(offset_mapping) != len(input_ids):
        raise ValueError("Tokenizer returned inconsistent context-offset lengths.")

    padding_length = max_sequence_length - len(input_ids)
    if padding_length < 0:
        raise ValueError(
            "A manually constructed reader window exceeds max_sequence_length."
        )
    attention_mask = [1] * len(input_ids)
    pad_id = tokenizer.pad_token_id
    pad_type_id = getattr(tokenizer, "pad_token_type_id", 0)
    padding_ids = [pad_id] * padding_length
    padding_types = [pad_type_id] * padding_length
    padding_attention = [0] * padding_length
    padding_offsets = [(0, 0)] * padding_length
    if getattr(tokenizer, "padding_side", "right") == "left":
        input_ids = padding_ids + input_ids
        token_type_ids = padding_types + token_type_ids
        attention_mask = padding_attention + attention_mask
        offset_mapping = padding_offsets + offset_mapping
    else:
        input_ids += padding_ids
        token_type_ids += padding_types
        attention_mask += padding_attention
        offset_mapping += padding_offsets

    return input_ids, attention_mask, token_type_ids, offset_mapping


class HotpotQAReaderCollator:
    """Build overlapping context windows and align answer and evidence labels."""

    def __init__(
        self,
        tokenizer,
        max_sequence_length=512,
        stride=128,
        static_shapes=False,
        static_node_count=256,
        window_padding_multiple=4,
        graph_routing="anchor",
        graph_routing_seed=0,
        graph_paragraph_completion="off",
        return_span_offsets=False,
    ):
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError("The reader needs a fast tokenizer for offset alignment.")
        if tokenizer.pad_token_id is None:
            raise ValueError("The reader tokenizer must define a padding token.")
        if max_sequence_length > tokenizer.model_max_length:
            raise ValueError(
                f"max_sequence_length ({max_sequence_length}) exceeds tokenizer limit "
                f"({tokenizer.model_max_length})."
            )
        if stride < 0 or stride >= max_sequence_length:
            raise ValueError("stride must be non-negative and smaller than max_sequence_length.")
        if static_node_count < 1 or window_padding_multiple < 1:
            raise ValueError("Static shape sizes must be positive.")
        if graph_routing not in ROUTING_MODES:
            raise ValueError(f"Unknown graph routing mode: {graph_routing}")
        if graph_paragraph_completion not in PARAGRAPH_COMPLETION_MODES:
            raise ValueError(f"Unknown paragraph completion mode: {graph_paragraph_completion}")
        self.graph_paragraph_completion = graph_paragraph_completion
        self.return_span_offsets = return_span_offsets
        self.graph_routing = graph_routing
        self.graph_routing_seed = graph_routing_seed
        self.tokenizer = tokenizer
        self.max_sequence_length = max_sequence_length
        self.stride = stride
        self.static_shapes = static_shapes
        self.static_node_count = static_node_count
        self.window_padding_multiple = window_padding_multiple

    def __call__(self, examples):
        questions = []
        contexts = []
        sentence_ranges = []
        answer_ranges = []
        answer_candidate_nodes = []
        metadata = []
        labels = []
        graphs = []

        for example in examples:
            nodes = example["sentences"]
            if not nodes:
                raise ValueError(f"Example {example['id']} has no sentence nodes.")

            parts = []
            ranges = []
            answers = []
            candidate_nodes = []
            char_position = 0
            sentence_context_starts = []
            for node_index, node in enumerate(nodes):
                if node_index:
                    separator = " [SEP] "
                    parts.append(separator)
                    char_position += len(separator)
                title_prefix = f"{node['title']}: "
                parts.append(title_prefix)
                char_position += len(title_prefix)
                text_start = char_position
                sentence_context_starts.append(text_start)
                sentence = str(node["text"])
                parts.append(sentence)
                text_end = text_start + len(sentence)
                ranges.append((text_start, text_end))
                char_position = text_end

            stored_candidates = example.get("answer_span_candidates")
            if stored_candidates is None:
                stored_candidates = []
                if example["answer_kind"] == "span":
                    for node_index, node in enumerate(nodes):
                        for char_start, char_end in casefold_span_offsets(
                            node["text"], example["answer"]
                        ):
                            stored_candidates.append(
                                {
                                    "node_index": node_index,
                                    "char_start": char_start,
                                    "char_end": char_end,
                                    "is_supporting_fact": node["is_supporting_fact"],
                                }
                            )

            for candidate in stored_candidates:
                node_index = int(candidate["node_index"])
                if not 0 <= node_index < len(nodes):
                    raise ValueError(
                        f"Example {example['id']} has an answer span with an invalid node index."
                    )
                sentence = str(nodes[node_index]["text"])
                char_start = int(candidate["char_start"])
                char_end = int(candidate["char_end"])
                if not 0 <= char_start < char_end <= len(sentence):
                    raise ValueError(
                        f"Example {example['id']} has an answer span outside its sentence."
                    )
                if (
                    str(example["answer"]).strip().casefold()
                    not in sentence[char_start:char_end].casefold()
                ):
                    raise ValueError(
                        f"Example {example['id']} has answer offsets that do not match its label."
                    )
                answers.append(
                    (
                        node_index,
                        sentence_context_starts[node_index] + char_start,
                        sentence_context_starts[node_index] + char_end,
                        bool(candidate.get("is_supporting_fact", nodes[node_index]["is_supporting_fact"])),
                    )
                )
                candidate_nodes.append(node_index)

            questions.append(example["question"])
            contexts.append("".join(parts))
            sentence_ranges.append(ranges)
            answer_ranges.append(answers)
            answer_candidate_nodes.append(sorted(set(candidate_nodes)))
            labels.append([float(node["is_supporting_fact"]) for node in nodes])
            metadata.append(
                [
                    {"title": node["title"], "sentence_index": node["sentence_index"]}
                    for node in nodes
                ]
            )
            seed = f"{self.graph_routing_seed}:{example['id']}"
            graph = build_routed_graph(nodes, example["question"], self.graph_routing, seed)
            graphs.append(
                complete_paragraph_graph(
                    graph, nodes, example["question"], self.graph_paragraph_completion, seed
                )
            )

        batch_size = len(examples)
        question_encodings = self.tokenizer(
            questions,
            add_special_tokens=False,
            padding=False,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        context_encodings = self.tokenizer(
            contexts,
            add_special_tokens=False,
            padding=False,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
            return_offsets_mapping=True,
            verbose=False,
        )
        special_token_count = self.tokenizer.num_special_tokens_to_add(pair=True)
        if special_token_count != 3:
            raise ValueError(
                "The reader collator currently expects a BERT pair format with "
                "three special tokens."
            )
        window_to_example = []
        encoded_input_ids = []
        encoded_attention_masks = []
        encoded_token_type_ids = []
        offsets = []
        for example_index in range(batch_size):
            question_ids = question_encodings["input_ids"][example_index]
            context_ids = context_encodings["input_ids"][example_index]
            context_offsets = context_encodings["offset_mapping"][example_index]
            context_capacity = (
                self.max_sequence_length - len(question_ids) - special_token_count
            )
            if context_capacity < 1:
                raise ValueError(
                    f"Question in example {examples[example_index]['id']} leaves no "
                    "room for context tokens at the configured max_sequence_length."
                )
            overlap = min(self.stride, context_capacity - 1)
            step = context_capacity - overlap
            context_start = 0
            while True:
                context_end = min(context_start + context_capacity, len(context_ids))
                window = _pad_context_window(
                    self.tokenizer,
                    question_ids,
                    context_ids[context_start:context_end],
                    context_offsets,
                    context_start,
                    self.max_sequence_length,
                )
                input_ids, attention_mask, token_type_ids, window_offsets = window
                encoded_input_ids.append(input_ids)
                encoded_attention_masks.append(attention_mask)
                encoded_token_type_ids.append(token_type_ids)
                offsets.append(window_offsets)
                window_to_example.append(example_index)
                if context_end >= len(context_ids):
                    break
                context_start += step

        encoded = {
            "input_ids": torch.tensor(encoded_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(encoded_attention_masks, dtype=torch.long),
            "token_type_ids": torch.tensor(encoded_token_type_ids, dtype=torch.long),
        }
        offsets = torch.tensor(offsets, dtype=torch.long)
        sequence_length = encoded["input_ids"].shape[1]
        window_counts = [window_to_example.count(index) for index in range(batch_size)]
        max_windows = max(window_counts)
        max_nodes = max(len(example["sentences"]) for example in examples)
        if self.static_shapes:
            if max_nodes > self.static_node_count:
                raise ValueError(
                    f"An example has {max_nodes} sentences, exceeding the configured "
                    f"static TPU shape of {self.static_node_count}. Increase "
                    "static_node_count to retain all sentence nodes."
                )
            multiple = self.window_padding_multiple
            max_windows = (max_windows + multiple - 1) // multiple * multiple
            max_nodes = self.static_node_count
        device = encoded["input_ids"].device

        input_ids = torch.zeros(
            (batch_size, max_windows, sequence_length), dtype=torch.long, device=device
        )
        input_ids.fill_(self.tokenizer.pad_token_id)
        attention_mask = torch.zeros_like(input_ids)
        token_type_ids = torch.zeros_like(input_ids)
        context_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        token_sentence_ids = torch.full_like(input_ids, -1)
        window_mask = torch.zeros((batch_size, max_windows), dtype=torch.bool, device=device)
        node_mask = torch.zeros((batch_size, max_nodes), dtype=torch.bool, device=device)
        support_labels = torch.zeros((batch_size, max_nodes), dtype=torch.float, device=device)
        adjacency = torch.zeros(
            (batch_size, max_nodes, max_nodes), dtype=torch.bool, device=device
        )
        edge_types = torch.zeros(
            (batch_size, max_nodes, max_nodes, EDGE_TYPE_COUNT),
            dtype=torch.bool,
            device=device,
        )
        edge_confidence = torch.zeros(
            (batch_size, max_nodes, max_nodes), dtype=torch.float, device=device
        )
        answer_type_labels = torch.empty(batch_size, dtype=torch.long, device=device)
        span_window = torch.zeros(batch_size, dtype=torch.long, device=device)
        span_start = torch.zeros(batch_size, dtype=torch.long, device=device)
        span_end = torch.zeros(batch_size, dtype=torch.long, device=device)
        span_available = torch.zeros(batch_size, dtype=torch.bool, device=device)
        span_alignment_reasons = ["not_span"] * batch_size
        local_window_index = [0] * batch_size
        window_indices = [[] for _ in range(batch_size)]

        for flat_window_index, example_index in enumerate(window_to_example):
            local_index = local_window_index[example_index]
            local_window_index[example_index] += 1
            window_indices[example_index].append(flat_window_index)
            window_mask[example_index, local_index] = True
            input_ids[example_index, local_index] = encoded["input_ids"][flat_window_index]
            attention_mask[example_index, local_index] = encoded["attention_mask"][flat_window_index]
            token_type_ids[example_index, local_index] = encoded["token_type_ids"][flat_window_index]

            token_offsets = offsets[flat_window_index]
            is_context = (
                (encoded["token_type_ids"][flat_window_index] == 1)
                & (encoded["attention_mask"][flat_window_index] == 1)
                & (token_offsets[:, 1] > token_offsets[:, 0])
            )
            context_mask[example_index, local_index] = is_context
            for node_index, (char_start, char_end) in enumerate(sentence_ranges[example_index]):
                overlaps = (
                    (token_offsets[:, 0] < char_end)
                    & (token_offsets[:, 1] > char_start)
                    & is_context
                )
                token_sentence_ids[example_index, local_index, overlaps] = node_index

        for example_index, example in enumerate(examples):
            node_count = len(example["sentences"])
            for node_index in range(node_count):
                visible = (token_sentence_ids[example_index] == node_index).any()
                node_mask[example_index, node_index] = visible
                support_labels[example_index, node_index] = labels[example_index][node_index]
            adjacency[example_index, :node_count, :node_count] = torch.tensor(
                graphs[example_index].adjacency, dtype=torch.bool, device=device
            )
            edge_types[example_index, :node_count, :node_count] = torch.tensor(
                graphs[example_index].edge_types, dtype=torch.bool, device=device
            )
            edge_confidence[example_index, :node_count, :node_count] = torch.tensor(
                graphs[example_index].edge_confidence, dtype=torch.float, device=device
            )

            answer = str(example["answer"]).strip().casefold()
            if answer in ANSWER_TYPES and example["answer_kind"] == "yes_no":
                answer_type_labels[example_index] = ANSWER_TYPES[answer]
            else:
                answer_type_labels[example_index] = ANSWER_TYPES["span"]
                span_alignment_reasons[example_index] = (
                    "token_offsets_do_not_cover_candidate"
                    if answer_ranges[example_index]
                    else "answer_absent_from_context"
                )
                ordered_answer_ranges = sorted(
                    answer_ranges[example_index],
                    key=lambda item: not item[3],
                )
                for _, answer_start_char, answer_end_char, _ in ordered_answer_ranges:
                    for local_index, flat_window_index in enumerate(
                        window_indices[example_index]
                    ):
                        token_offsets = offsets[flat_window_index]
                        token_type = encoded["token_type_ids"][flat_window_index]
                        attention = encoded["attention_mask"][flat_window_index]
                        start_matches = (
                            (token_offsets[:, 0] <= answer_start_char)
                            & (token_offsets[:, 1] > answer_start_char)
                            & (token_type == 1)
                            & (attention == 1)
                        ).nonzero(as_tuple=False)
                        end_matches = (
                            (token_offsets[:, 0] < answer_end_char)
                            & (token_offsets[:, 1] >= answer_end_char)
                            & (token_type == 1)
                            & (attention == 1)
                        ).nonzero(as_tuple=False)
                        if start_matches.numel() and end_matches.numel():
                            start_index = int(start_matches[0].item())
                            end_index = int(end_matches[-1].item())
                            if end_index >= start_index:
                                span_window[example_index] = local_index
                                span_start[example_index] = start_index
                                span_end[example_index] = end_index
                                span_available[example_index] = True
                                span_alignment_reasons[example_index] = "aligned"
                                break
                    if span_available[example_index]:
                        break

        return {
            **(
                {"source_contexts": contexts, "source_offsets": [offsets[indices] for indices in window_indices]}
                if self.return_span_offsets else {}
            ),
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "context_mask": context_mask,
            "token_sentence_ids": token_sentence_ids,
            "window_mask": window_mask,
            "node_mask": node_mask,
            "adjacency": adjacency,
            "edge_types": edge_types,
            "edge_confidence": edge_confidence,
            "support_labels": support_labels,
            "answer_type_labels": answer_type_labels,
            "span_window": span_window,
            "span_start": span_start,
            "span_end": span_end,
            "span_available": span_available,
            "span_alignment_reasons": span_alignment_reasons,
            "span_alignment_candidate_counts": [len(ranges) for ranges in answer_ranges],
            "span_alignment_candidate_nodes": answer_candidate_nodes,
            "span_alignment_candidate_offsets": [
                [
                    {
                        "node_index": node_index,
                        "context_char_start": char_start,
                        "context_char_end": char_end,
                        "is_supporting_fact": is_supporting_fact,
                    }
                    for node_index, char_start, char_end, is_supporting_fact in ranges
                ]
                for ranges in answer_ranges
            ],
            "example_ids": [example["id"] for example in examples],
            "gold_answers": [example["answer"] for example in examples],
            "gold_supporting_facts": [example["supporting_facts"] for example in examples],
            "node_metadata": metadata,
        }
