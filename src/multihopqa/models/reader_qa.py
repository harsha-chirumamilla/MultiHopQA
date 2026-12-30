import torch
from torch import nn
from torch.nn import functional as F

from multihopqa.experiments.sentence_attention import SentenceAttentionBlock
from multihopqa.experiments.sentence_representation import pool_sentence_vectors, question_content_mask
from multihopqa.graph.builder import EDGE_TYPE_COUNT
from multihopqa.models.gat_layer import GraphAttentionLayer


class HotpotQAReader(nn.Module):
    """Predict answer type, span, and supporting facts from BERT windows."""

    def __init__(
        self,
        encoder,
        use_graph=False,
        graph_hidden_size=128,
        attention_heads=4,
        dropout=0.1,
        answer_support_bias=1.0,
        use_typed_edge_bias=True,
        use_entity_rarity_prior=True,
        graph_token_fusion="additive",
        sentence_pooling="mean",
        question_separator_id=None,
        question_ignored_ids=(),
        graph_layers=None,
        graph_residual=False,
        sentence_attention_layers=None,
        sentence_attention_head_size=16,
        sentence_ffn_width=128,
    ):
        super().__init__()
        if graph_token_fusion not in ("additive", "sentence_gate", "token_gate"):
            raise ValueError(f"Unknown graph token fusion: {graph_token_fusion}")
        if sentence_pooling not in ("mean", "question_weighted"):
            raise ValueError(f"Unknown sentence pooling: {sentence_pooling}")
        self.encoder = encoder
        self.encoder_size = encoder.config.hidden_size
        self.use_graph = use_graph
        self.answer_support_bias = answer_support_bias
        self.use_typed_edge_bias = use_typed_edge_bias
        self.use_entity_rarity_prior = use_entity_rarity_prior
        self.graph_token_fusion = graph_token_fusion
        self.sentence_pooling = sentence_pooling
        self.question_separator_id = question_separator_id
        self.question_ignored_ids = tuple(question_ignored_ids)
        self.dropout = nn.Dropout(dropout)
        self.additional_gat = nn.ModuleList()

        if sentence_attention_layers is not None:
            if not use_graph or graph_layers is not None or len(sentence_attention_layers) < 2:
                raise ValueError(
                    "Sentence attention needs use_graph and at least two attention blocks "
                    "in place of graph_layers."
                )
            if use_typed_edge_bias or use_entity_rarity_prior:
                raise ValueError("Sentence attention blocks require edge bias and rarity priors to be disabled.")
            sentence_size = graph_hidden_size
            layers = [
                SentenceAttentionBlock(
                    self.encoder_size if index == 0 else sentence_size,
                    sentence_size,
                    attention,
                    heads=attention_heads,
                    head_size=sentence_attention_head_size,
                    dropout=dropout,
                    residual=graph_residual,
                    ffn_width=sentence_ffn_width,
                )
                for index, attention in enumerate(sentence_attention_layers)
            ]
        elif use_graph:
            specs = graph_layers if graph_layers is not None else (
                (graph_hidden_size, attention_heads), (graph_hidden_size, 1),
            )
            if len(specs) < 2:
                raise ValueError("A graph reader requires at least two GAT layers.")
            sentence_size = self.encoder_size
            layers = []
            for width, heads in specs:
                layers.append(GraphAttentionLayer(
                    sentence_size, width, heads, dropout,
                    edge_type_count=EDGE_TYPE_COUNT if use_typed_edge_bias else 0,
                    residual=graph_residual,
                ))
                sentence_size = width

        if use_graph:
            self.first_gat, self.second_gat = layers[:2]
            self.additional_gat.extend(layers[2:])
            self.graph_to_token = nn.Linear(sentence_size, self.encoder_size)
        else:
            sentence_size = self.encoder_size
            self.first_gat = None
            self.second_gat = None
            self.graph_to_token = None

        self.support_head = nn.Linear(sentence_size, 1)
        self.answer_type_head = nn.Linear(sentence_size, 3)
        self.start_head = nn.Linear(self.encoder_size, 1)
        self.end_head = nn.Linear(self.encoder_size, 1)

    def _pool_sentences(self, token_states, token_sentence_ids, node_count):
        batch_size, window_count, sequence_length, hidden_size = token_states.shape
        sentence_states = []
        sentence_counts = []
        for batch_index in range(batch_size):
            token_ids = token_sentence_ids[batch_index].reshape(-1)
            flat_states = token_states[batch_index].reshape(-1, hidden_size)
            valid = (token_ids >= 0) & (token_ids < node_count)
            ids = token_ids.clamp(min=0, max=node_count - 1)
            weights = valid.to(flat_states.dtype)
            sums = flat_states.new_zeros((node_count, hidden_size)).index_add(
                0, ids, flat_states * weights.unsqueeze(-1)
            )
            counts = flat_states.new_zeros((node_count, 1)).index_add(
                0, ids, weights.unsqueeze(-1)
            )
            sentence_states.append(sums / counts.clamp(min=1.0))
            sentence_counts.append(counts.squeeze(-1))
        return torch.stack(sentence_states), torch.stack(sentence_counts)

    def encode_context(self, input_ids, attention_mask, token_type_ids, window_mask):
        """Encode the shared reader windows before graph and QA prediction."""
        batch_size, window_count, sequence_length = input_ids.shape
        flat_input_ids = input_ids.reshape(-1, sequence_length)
        flat_attention_mask = attention_mask.reshape(-1, sequence_length)
        flat_token_type_ids = token_type_ids.reshape(-1, sequence_length)
        if input_ids.device.type == "xla":
            # Keep the TPU encoder batch shape static across masked windows.
            encoded = self.encoder(
                input_ids=flat_input_ids,
                attention_mask=flat_attention_mask,
                token_type_ids=flat_token_type_ids,
            )
            token_states = encoded.last_hidden_state.view(
                batch_size, window_count, sequence_length, self.encoder_size
            )
        else:
            flat_window_mask = window_mask.reshape(-1)
            valid_window_indices = flat_window_mask.nonzero(as_tuple=True)[0]
            if valid_window_indices.numel() == 0:
                raise ValueError("Reader batch has no valid context windows.")
            encoded = self.encoder(
                input_ids=flat_input_ids.index_select(0, valid_window_indices),
                attention_mask=flat_attention_mask.index_select(0, valid_window_indices),
                token_type_ids=flat_token_type_ids.index_select(0, valid_window_indices),
            )
            flat_token_states = encoded.last_hidden_state.new_zeros(
                (batch_size * window_count, sequence_length, self.encoder_size)
            ).index_copy(
                0,
                valid_window_indices,
                encoded.last_hidden_state,
            )
            token_states = flat_token_states.view(
                batch_size, window_count, sequence_length, self.encoder_size
            )

        return token_states

    def forward(
        self,
        input_ids,
        attention_mask,
        token_type_ids,
        context_mask,
        token_sentence_ids,
        window_mask,
        node_mask,
        adjacency,
        edge_types=None,
        edge_confidence=None,
    ):
        token_states = self.encode_context(input_ids, attention_mask, token_type_ids, window_mask)
        pooled = None
        if self.sentence_pooling == "question_weighted":
            if self.question_separator_id is None:
                raise ValueError("Question-weighted pooling requires a separator token ID.")
            question = question_content_mask(
                input_ids, window_mask, self.question_separator_id, self.question_ignored_ids
            )
            features, counts = pool_sentence_vectors(
                token_states, token_sentence_ids, node_mask, window_mask, question
            )
            pooled = features["question_weighted"].to(token_states.dtype), counts
        return self.predict_from_states(
            token_states, context_mask, token_sentence_ids, window_mask, node_mask,
            adjacency, edge_types, edge_confidence, pooled_sentences=pooled,
        )

    def predict_from_states(
        self, token_states, context_mask, token_sentence_ids, window_mask,
        node_mask, adjacency, edge_types=None, edge_confidence=None,
        pooled_sentences=None,
    ):
        """Apply the ordinary QA and optional GAT heads to encoded windows."""
        batch_size, window_count, _, _ = token_states.shape
        node_count = node_mask.shape[1]
        sentence_features, sentence_token_counts = pooled_sentences or self._pool_sentences(
            token_states, token_sentence_ids, node_count
        )
        text_sentence_features = sentence_features
        if self.use_graph:
            typed_edges = edge_types if self.use_typed_edge_bias else None
            confidence_prior = (
                edge_confidence if self.use_entity_rarity_prior else None
            )
            for layer in (self.first_gat, self.second_gat, *self.additional_gat):
                sentence_features = layer(
                    sentence_features, adjacency, node_mask,
                    edge_types=typed_edges, edge_confidence=confidence_prior,
                )

        support_logits = self.support_head(self.dropout(sentence_features)).squeeze(-1)
        support_logits = support_logits.masked_fill(~node_mask, -10000.0)

        valid_nodes = node_mask & (sentence_token_counts > 0)
        summary_weights = valid_nodes.unsqueeze(-1).to(sentence_features.dtype)
        question_summary = (sentence_features * summary_weights).sum(dim=1)
        question_summary = question_summary / summary_weights.sum(dim=1).clamp(min=1.0)
        answer_type_logits = self.answer_type_head(self.dropout(question_summary))

        token_features = token_states
        if self.use_graph:
            safe_sentence_ids = token_sentence_ids.clamp(min=0, max=max(node_count - 1, 0))
            graph_states = self.graph_to_token(sentence_features)
            if self.graph_token_fusion == "sentence_gate":
                graph_states = graph_states * self._graph_gate(text_sentence_features)
            token_graph_context = torch.gather(
                graph_states.unsqueeze(1).expand(-1, window_count, -1, -1),
                2,
                safe_sentence_ids.unsqueeze(-1).expand(-1, -1, -1, self.encoder_size),
            )
            if self.graph_token_fusion == "token_gate":
                token_graph_context = token_graph_context * self._graph_gate(token_states)
            token_graph_context = token_graph_context * (
                token_sentence_ids >= 0
            ).unsqueeze(-1)
            token_features = token_features + token_graph_context

        token_features = self.dropout(token_features)
        start_logits = self.start_head(token_features).squeeze(-1)
        end_logits = self.end_head(token_features).squeeze(-1)

        safe_sentence_ids = token_sentence_ids.clamp(min=0, max=max(node_count - 1, 0))
        token_support_logits = torch.gather(
            support_logits.unsqueeze(1).expand(-1, window_count, -1),
            2,
            safe_sentence_ids,
        )
        support_log_probability = torch.nn.functional.logsigmoid(token_support_logits)
        support_log_probability = support_log_probability * (token_sentence_ids >= 0)
        start_logits = start_logits + self.answer_support_bias * support_log_probability
        end_logits = end_logits + self.answer_support_bias * support_log_probability

        valid_answer_tokens = context_mask & (token_sentence_ids >= 0)
        start_logits = start_logits.masked_fill(~valid_answer_tokens, -10000.0)
        end_logits = end_logits.masked_fill(~valid_answer_tokens, -10000.0)
        start_logits = start_logits.masked_fill(~window_mask.unsqueeze(-1), -10000.0)
        end_logits = end_logits.masked_fill(~window_mask.unsqueeze(-1), -10000.0)

        return {
            "answer_type_logits": answer_type_logits,
            "support_logits": support_logits,
            "start_logits": start_logits,
            "end_logits": end_logits,
        }

    def _graph_gate(self, text_states):
        """Scale each graph feature with an affine-free gate in the text space."""
        return 1.0 + F.layer_norm(text_states, (self.encoder_size,)).tanh()
