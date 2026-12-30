import torch
from torch import nn
from torch.nn import functional as f


class GraphAttentionLayer(nn.Module):
    def __init__(
        self, input_size, output_size, head_count, dropout, edge_type_count=0,
        residual=False,
    ):
        super().__init__()

        if output_size < 1 or head_count < 1 or output_size % head_count:
            raise ValueError("output_size must divide evenly across attention heads.")

        self.output_size = output_size
        self.head_count = head_count
        self.head_size = output_size // head_count
        self.dropout = dropout
        self.edge_type_count = edge_type_count
        self.residual = residual

        self.linear = nn.Linear(input_size, output_size, bias=False)
        self.source_attention = nn.Parameter(
            torch.empty(head_count, self.head_size)
        )
        self.target_attention = nn.Parameter(
            torch.empty(head_count, self.head_size)
        )
        if edge_type_count:
            # Zero initialization preserves ordinary GAT scores at startup.
            self.edge_type_bias = nn.Parameter(
                torch.zeros(head_count, edge_type_count)
            )
        else:
            self.register_parameter("edge_type_bias", None)

        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.xavier_uniform_(self.source_attention)
        nn.init.xavier_uniform_(self.target_attention)

    def forward(
        self,
        node_features,
        adjacency,
        node_mask,
        edge_types=None,
        edge_confidence=None,
    ):
        batch_size, node_count, _ = node_features.shape
        node_features = f.dropout(
            node_features,
            p=self.dropout,
            training=self.training,
        )

        projected = self.linear(node_features)
        projected = projected.view(
            batch_size,
            node_count,
            self.head_count,
            self.head_size,
        )

        source_scores = (
            projected * self.source_attention.view(1, 1, self.head_count, self.head_size)
        ).sum(dim=-1)
        target_scores = (
            projected * self.target_attention.view(1, 1, self.head_count, self.head_size)
        ).sum(dim=-1)

        scores = source_scores.unsqueeze(2) + target_scores.unsqueeze(1)
        scores = f.leaky_relu(scores, negative_slope=0.2)
        if self.edge_type_bias is not None and edge_types is not None:
            relation_bias = torch.matmul(
                edge_types.to(dtype=scores.dtype), self.edge_type_bias.transpose(0, 1)
            )
            scores = scores + relation_bias
        if edge_confidence is not None:
            confidence_bias = edge_confidence.to(dtype=scores.dtype).clamp_min(1e-6).log()
            scores = scores + confidence_bias.unsqueeze(-1)
        scores = scores.masked_fill(~adjacency.unsqueeze(-1), -10000.0)

        attention = torch.softmax(scores, dim=2)
        attention = f.dropout(
            attention,
            p=self.dropout,
            training=self.training,
        )

        head_outputs = []
        for head_index in range(self.head_count):
            head_attention = attention[:, :, :, head_index]
            head_features = projected[:, :, head_index, :]
            head_outputs.append(torch.bmm(head_attention, head_features))

        updated_nodes = torch.cat(head_outputs, dim=-1)
        if self.residual:
            # Reuse the message projection for a direct path from this sentence.
            updated_nodes = (updated_nodes + projected.flatten(-2)) * 0.5
        updated_nodes = f.elu(updated_nodes)
        updated_nodes = updated_nodes * node_mask.unsqueeze(-1)
        return updated_nodes
