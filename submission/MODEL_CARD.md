# SpanBridge QA

**Residual graph-to-dense evidence attention for multi-hop question answering**

SpanBridge QA is a single joint answer and supporting-fact reader for HotpotQA.
BERT-base-uncased encodes overlapping question-context windows. Question-weighted
pooling builds a vector for each evidence sentence. Two graph-attention layers
exchange information along sentence-graph edges, followed by one dense
sentence-attention layer. The blocks use residual connections and feed-forward
networks. The reader predicts yes, no, or a source-text answer span, alongside
supporting sentence IDs.

The checkpoint was fine-tuned for one epoch on 90,447 HotpotQA Distractor
training questions. The effective batch size was 32 across two T4 GPUs, with a
per-GPU microbatch of four and four gradient accumulation steps. The encoder
revision is `86b5e0934494bd15c9632b12f734a8a67f723594`. Both tracks use the same
checkpoint.

- **Distractor** uses the supplied passages and decodes answer spans from
  their original text.
- **Fullwiki** expands the supplied contexts by up to four passages using
  question and evidence title matches with a BM25 complement. The retrieval
  index contains 482,021 Wikipedia articles found in HotpotQA training
  contexts. The decoder uses original text and reranks supporting sentences
  with answer-span and cross-article signals.

## Results on HotpotQA development

Each split has 7,405 questions. Scores are percentages from the official
HotpotQA scorer.

| Split | Answer F1 | Answer EM | Support F1 | Support EM | Joint F1 | Joint EM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Distractor | 62.14 | 48.41 | 69.11 | 35.44 | 44.82 | 19.31 |
| Fullwiki | 44.23 | 34.57 | 52.25 | 22.88 | 28.72 | 12.15 |

Fullwiki decoding was tuned on 800 development questions. A separate
1,600-question check yielded 35.19 Answer EM and 13.38 Joint EM. The expanded
passages contain all gold supporting facts for 57.57% of the full
development split. The Fullwiki test bundle contains 7,405 predictions.
Official test scores are pending organizer evaluation.

- [HotpotQA paper](https://aclanthology.org/D18-1259/)
- [HotpotQA data and scorer](https://github.com/hotpotqa/hotpot)
- [BERT base uncased](https://huggingface.co/google-bert/bert-base-uncased)
