"""Same-width sentence representations from shared BERT windows."""

import string

import torch
from torch.nn import functional as F


QUESTION_STOPWORDS = (
    "a", "an", "and", "are", "as", "at", "be", "did", "do", "does", "for",
    "had", "has", "have", "in", "is", "of", "on", "or", "the", "to", "was",
    "were", "what", "which", "whose", "who",
)


def question_mask(ids, window_mask, tokenizer):
    common_ids = tokenizer.convert_tokens_to_ids([*QUESTION_STOPWORDS, *string.punctuation])
    return question_content_mask(ids, window_mask, tokenizer.sep_token_id, common_ids)


def question_content_mask(ids, window_mask, separator_id, ignored_ids):
    before_separator = (ids == separator_id).cumsum(-1) == 0
    positions = torch.arange(ids.size(-1), device=ids.device)
    question = before_separator & (positions > 0) & window_mask[..., None]
    common = torch.as_tensor(ignored_ids, device=ids.device, dtype=ids.dtype)
    content = question & ~torch.isin(ids, common)
    return torch.where(content.any(-1, keepdim=True), content, question)


def reverse_weights_within_sentence(weights, sentence_numbers, sentence_count):
    """Give each sentence the same weight multiset in a different token order."""
    order = sentence_numbers.argsort(stable=True)
    counts = sentence_numbers.bincount(minlength=sentence_count)
    ends = counts.cumsum(0)
    groups = sentence_numbers[order]
    reverse = 2 * ends[groups] - counts[groups] - 1 - torch.arange(
        len(order), device=weights.device
    )
    result = torch.empty_like(weights)
    result[order] = weights[order[reverse]]
    return result


def pool_features(states, batch, tokenizer, temperature=4.0):
    question = question_mask(batch["input_ids"].to(states.device), batch["window_mask"], tokenizer)
    return pool_sentence_vectors(
        states, batch["token_sentence_ids"], batch["node_mask"],
        batch["window_mask"], question, temperature, shuffle=True,
    )[0]


def pool_sentence_vectors(states, nodes, node_mask, windows, question, temperature=4.0, shuffle=False):
    """Produce equal-width sentence means with and without question weighting."""
    batch_size, _, _, width = states.shape
    node_count = node_mask.size(1)
    valid = (nodes >= 0) & windows[..., None]
    groups = (
        nodes + torch.arange(batch_size, device=states.device)[:, None, None] * node_count
    )[valid]

    length = int((question.nonzero(as_tuple=False)[:, -1].max() + 1).item()) if question.any() else 1
    states = states.float()
    token_vectors = states[valid]
    centered = F.layer_norm(states, (width,))
    cosine = (centered @ centered[:, :, :length].transpose(-2, -1)) / width
    cosine = cosine.masked_fill(~question[:, :, None, :length], -1)
    weights = ((cosine.amax(-1)[valid].clamp(-1, 1) - 1) * temperature).exp()

    def weighted_mean(token_weight):
        count = token_weight.new_zeros(batch_size * node_count).index_add_(0, groups, token_weight)
        total = states.new_zeros(batch_size * node_count, width).index_add_(
            0, groups, token_vectors * token_weight[:, None]
        )
        pooled = total / count.clamp_min(1e-6)[:, None]
        return pooled.reshape(batch_size, node_count, width)

    mean = weighted_mean(torch.ones_like(weights))
    output = {
        "mean": mean,
        "question_weighted": 0.5 * (mean + weighted_mean(weights)),
    }
    if shuffle:
        shuffled = reverse_weights_within_sentence(weights, groups, batch_size * node_count)
        output["shuffled_weights"] = 0.5 * (mean + weighted_mean(shuffled))
    return output, groups.bincount(minlength=batch_size * node_count).reshape(batch_size, node_count)
