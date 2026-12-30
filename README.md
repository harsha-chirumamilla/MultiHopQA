# SpanBridge QA

SpanBridge QA uses residual graph-to-dense evidence attention for multi-hop
question answering on HotpotQA. BERT encodes the question and evidence. Two
sentence graph-attention layers followed by dense sentence attention support
joint prediction of answers and supporting facts.

See the [model card](submission/MODEL_CARD.md) for development results and the
[submission guide](submission/README.md) for the Fullwiki and Distractor bundles.

## Dataset

The data pipeline downloads the HotpotQA distractor dataset from Hugging Face
and saves the configured `train` and `validation` splits as JSONL. It preserves
the dataset's sentence boundaries and supporting-fact annotations.

Install the dependencies and prepare the data from the repository root:

```bash
pip install -r requirements.txt
python src/prepare_hotpotqa.py
```

The first run caches the source dataset in
`data/raw/hotpotqa/huggingface_cache/` and writes:

- `data/processed/hotpotqa/train.jsonl`
- `data/processed/hotpotqa/validation.jsonl`
- `data/processed/hotpotqa/preparation_summary.json`

By default, this includes 90,447 training examples and 7,405 validation
examples. Each JSONL record contains a question, answer, question type,
difficulty, sentence nodes, and supporting-fact labels. Sentence nodes retain
their paragraph title and original sentence index. Span-answer records also
retain all case-insensitive source occurrences as sentence-local character
offsets, and the preparation summary reports their coverage. Re-run data
preparation once to add these offsets to existing JSONL files. Dataset settings
are in `configs/data/hotpotqa_distractor_full.yaml`, which pins the dataset revision.

To inspect the prepared data, run:

```bash
python src/audit_hotpotqa.py
```

To check whether source answer occurrences align to tokenizer offsets, without
loading the reader model or starting training, run:

```bash
python src/train.py --audit-span-alignment
```

The audit reports alignment coverage, miss reasons, and sample example IDs.
Training runs save the validation diagnostics to `span_alignment_audit.json`
in the run directory.

## Model and training

The joint reader takes the question and all titled evidence sentences. It splits
long contexts into overlapping BERT windows so every supplied sentence can
contribute. It predicts yes/no or an answer span, scores supporting facts, and
can search all supplied sentences for the answer.

Train the SpanBridge QA reader with the pinned full-data configuration on
two CUDA GPUs.

```bash
python src/train.py --model-config configs/models/hotpotqa_gat_gat_dense_full.yaml --device cuda
```

The global batch of 32 uses four examples per GPU and four accumulation steps.
The checkpoint is written to `outputs/checkpoints/gat_gat_dense/best_reader.pt`.

### Reference readers

The reference model fine-tunes BERT over the context windows:

```bash
python src/train.py --model-config configs/models/bert_reader.yaml
```

The graph-enhanced model uses the same windows, encoder, supervision, loss, and
evaluation, adding two graph-attention layers over sentence representations:

```bash
python src/train.py --model-config configs/models/gat_reader.yaml
```

The graph keeps edge provenance for self, same-paragraph, title-mention, and
entity-overlap links. Each GAT head learns a small additive attention bias for
those edge types (20 scalars across both layers). Entity-overlap links also get
a fixed inverse-paragraph-frequency prior, reducing the influence of entities
that occur in many candidate paragraphs. Both additions can be disabled
independently in the GAT model config with `use_typed_edge_bias` and
`use_entity_rarity_prior`; they add no encoder layers or graph hops.

Both configurations report answer EM/F1, supporting-fact EM/F1, and joint
metrics. They save the best joint-F1 checkpoint, training history, and
validation predictions to their own directories. Run on an available TPU, GPU,
or CPU with `--device auto` (default), or select one explicitly with
`--device xla`, `--device cuda`, or `--device cpu`. The configs use a conservative
batch size because one question may require several 512-token windows.

Inspect graph structure and support-pair reachability with
`python src/analyze_graphs.py --split validation`.

### Support-only baseline

`python src/train_transformer_baseline.py` runs the earlier BERT model that
predicts supporting facts only. It is useful for evidence-selection experiments,
but it does not provide an answer-score comparison with the joint readers.

## Kaggle

The push utility packages the source and configs as a Kaggle script kernel,
enables internet access for Hugging Face downloads, and starts a run. TPU v5e-8
is the default accelerator; use `--gpu` to request a Kaggle NVIDIA T4 GPU, or
`--cpu` for CPU execution. Kaggle API credentials must be configured for the
Kaggle CLI. Kaggle's `NvidiaTeslaT4` machine shape provides two T4 GPUs; the
joint reader uses one distributed process per visible GPU and treats the
configured batch size as the effective global batch size. Use
`--microbatch-size` to lower each process's memory footprint; the trainer derives
gradient accumulation from the global and microbatch sizes.

```bash
python -m pip install kaggle
python scripts/push_to_kaggle.py --kernel-id YOUR_KAGGLE_USERNAME/MultihopQA
```

To push and run the joint GAT reader on the default TPU, select `--reader gat`:

```bash
python scripts/push_to_kaggle.py \
  --kernel-id YOUR_KAGGLE_USERNAME/MultihopQA \
  --reader gat
```

The default `--reader bert` runs the fine-tuned BERT reference model. Add
`--transformer-baseline` to run the older support-only experiment.
For example, push the BERT reader to a Kaggle GPU and override its configured
global batch size with 4:

```bash
python scripts/push_to_kaggle.py \
  --kernel-id YOUR_KAGGLE_USERNAME/MultihopQA \
  --gpu \
  --batch-size 4
```

To keep an effective global batch of 32 on two T4s while using a microbatch of
4 per GPU for SpanBridge QA, use the pinned full-data configuration.

```bash
python scripts/push_to_kaggle.py \
  --kernel-id YOUR_KAGGLE_USERNAME/MultihopQA \
  --model-config configs/models/hotpotqa_gat_gat_dense_full.yaml \
  --gpu \
  --batch-size 32 \
  --microbatch-size 4
```

The Kaggle log prints one device assignment per DDP rank and each rank's peak
allocated GPU memory after its first optimizer step. Seeing successful first-step
lines for ranks 0 and 1 confirms that both GPUs participated.

The kernel prepares HotpotQA if the processed splits are missing. Training
artifacts are written under
`/kaggle/working/multihopqa_project/outputs` and can be downloaded with:

```bash
kaggle kernels output YOUR_KAGGLE_USERNAME/MultihopQA
```

Use `--public` to publish the kernel or `--staging-dir PATH` to keep the
generated upload files locally. TPU runs require PyTorch/XLA in the Kaggle TPU
image. For an interactive Kaggle notebook, select a TPU accelerator and run
`python src/train.py --device auto` (or `--device xla`). The push utility also
accepts `KAGGLE_KERNEL_ID=owner/slug` instead of `--kernel-id`.

## Inference

Use the [prediction CLI](scripts/predict_hotpotqa.py) with a trained checkpoint.
It accepts official HotpotQA JSON or the Hugging Face Parquet splits.

```bash
python scripts/predict_hotpotqa.py \
  --checkpoint outputs/checkpoints/gat_gat_dense/best_reader.pt \
  --distractor-dev PATH_TO_DEVELOPMENT_SPLIT \
  --source-spans --output outputs/spanbridge_qa
```

For Fullwiki, supply `--fullwiki-dev` or `--fullwiki-test`,
`--train-contexts` pointing to the prepared training JSONL,
`--bm25-index` with a path to build or reuse, and
`--fullwiki-decoder configs/models/hotpotqa_gat_gat_dense_fullwiki_decoder.yaml`.
The CLI can generate its own retrieval seeds or reuse supplied-context
predictions through `--seed-predictions`. For labeled evaluation, pass the
official scorer through `--scorer`.
