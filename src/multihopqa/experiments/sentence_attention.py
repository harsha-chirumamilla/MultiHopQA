"""Sentence-level attention blocks for the frozen-encoder architecture study."""

import torch
from torch import nn
from torch.nn import functional as F

from multihopqa.models.gat_layer import GraphAttentionLayer


class SentenceSelfAttention(nn.Module):
    def __init__(self, width, heads, head_size, dropout, graph_masked):
        super().__init__()
        self.heads = heads
        self.head_size = head_size
        self.dropout = dropout
        self.graph_masked = graph_masked
        self.qkv = nn.Linear(width, 3 * heads * head_size, bias=False)
        self.output = nn.Linear(heads * head_size, width, bias=False)

    def forward(self, nodes, adjacency, node_mask):
        batch_size, node_count, _ = nodes.shape
        qkv = self.qkv(nodes).reshape(batch_size, node_count, 3, self.heads, self.head_size)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind()
        allowed = node_mask[:, None, None, :]
        if self.graph_masked:
            allowed = allowed & adjacency[:, None, :, :]
        attended = F.scaled_dot_product_attention(
            query, key, value, attn_mask=allowed,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch_size, node_count, -1)
        return self.output(attended)


class SentenceAttentionBlock(nn.Module):
    def __init__(
        self, input_size, width, attention, *, heads=4, head_size=16, dropout=0.1,
        residual=True, ffn_width=128,
    ):
        super().__init__()
        if attention not in {"gat", "masked", "dense"}:
            raise ValueError(f"Unknown sentence attention: {attention}")
        self.input_projection = nn.Linear(input_size, width) if input_size != width else nn.Identity()
        if attention == "gat":
            self.attention = GraphAttentionLayer(width, width, heads, dropout)
        else:
            self.attention = SentenceSelfAttention(
                width, heads, head_size, dropout, graph_masked=attention == "masked",
            )
        self.residual = residual
        self.dropout = nn.Dropout(dropout)
        self.attention_norm = nn.LayerNorm(width)
        self.ffn = None
        if ffn_width:
            self.ffn = nn.Sequential(nn.Linear(width, ffn_width), nn.GELU(), nn.Linear(ffn_width, width))
            self.ffn_norm = nn.LayerNorm(width)

    def forward(self, node_features, adjacency, node_mask, edge_types=None, edge_confidence=None):
        nodes = self.input_projection(node_features)
        if isinstance(self.attention, GraphAttentionLayer):
            adjacency = adjacency & node_mask[:, None, :]
        messages = self.dropout(self.attention(nodes, adjacency, node_mask))
        updated = self.attention_norm(nodes + messages if self.residual else messages)
        if self.ffn is not None:
            features = self.dropout(self.ffn(updated))
            updated = self.ffn_norm(updated + features if self.residual else features)
        return updated.masked_fill(~node_mask.unsqueeze(-1), 0.0)
