# HotpotQA submission for SpanBridge QA

[Model card](MODEL_CARD.md) · [Official submission guide](https://worksheets.codalab.org/worksheets/0xa8718c1a5e9e470e84a7d5fb3ab1dde2/)

Use this CodaLab description for both tracks. Update the affiliation if
desired. The official guide permits `Anonymous` and makes paper and code links
optional.

```text
SpanBridge QA (Anonymous) (single model)
```

The release builder verifies all Fullwiki test IDs and the checkpoint checksum.
It writes both ZIP files and a checksum manifest under
`outputs/submissions/spanbridge-qa/`.

To regenerate the archives from the repository root, use the pinned encoder
snapshot, the public Fullwiki test split, and the verified Fullwiki output.

```bash
python submission/build_release.py \
  --checkpoint outputs/checkpoints/gat_gat_dense/best_reader.pt \
  --encoder-assets PATH_TO_PINNED_BERT_SNAPSHOT \
  --fullwiki-test PATH_TO_FULLWIKI_TEST_PARQUET_OR_JSON \
  --fullwiki-predictions outputs/hotpotqa_gat_gat_dense_fullwiki_improvement/bm25_final/test_fullwiki_predictions.json
```

## Fullwiki

Upload only `spanbridge-qa-fullwiki.zip`. The archive contains a single folder
with `pred.json`, which CodaLab extracts to the bundle root. Use
`hotpotqa-fullwiki-test-submit` on the prediction bundle.

```bash
cl upload spanbridge-qa-fullwiki.zip -n spanbridge-qa-fullwiki
```

## Distractor

`spanbridge-qa-distractor.zip` contains the reader source, complete fine-tuned
checkpoint, encoder configuration, and tokenizer. The runtime reads the
official unlabeled JSON format and writes one `pred.json` at the run root.
The runner uses the supplied contexts and uses the checkpoint's fixed
Distractor decoder with source-text spans.

The release includes the Dockerfile and its dependency list. Build the image
from the release directory and make it reachable by the CodaLab
worker. Use the published image reference in place of `REGISTRY_ACCOUNT` in
the command below. The image build downloads dependencies. The evaluation run
uses one GPU, and all model assets are loaded locally.

```bash
docker build --platform linux/amd64 -t REGISTRY_ACCOUNT/spanbridge-qa:1.0 .
docker push REGISTRY_ACCOUNT/spanbridge-qa:1.0
cl upload spanbridge-qa-distractor.zip -n spanbridge-qa-distractor-assets
cl run -n spanbridge-qa-distractor \
  --request-docker-image REGISTRY_ACCOUNT/spanbridge-qa:1.0 \
  --request-gpus 1 --request-cpus 4 --request-memory 32g \
  assets:spanbridge-qa-distractor-assets input.json:0xbdd8f3026cab4a65a5c224ad4208ead7 \
  'sh assets/run.sh input.json pred.json'
cl macro hotpotqa-utils//dev-eval-distractor-v1.0 spanbridge-qa-distractor -n spanbridge-qa-distractor-dev
```

The input UUID is the official development bundle. HotpotQA uses this
dependency to replace the input with the hidden test split. Add
`hotpotqa-distractor-test-submit` to the successful prediction run and follow
the organizer's instructions for sending its bundle UUID. The guide requires
public read access on dependency bundles and asks submitters to retain their
bundles after publication.

The organizer's contact for Distractor submissions is Peng Qi at
`pengqi@cs.stanford.edu`. Send the prediction run's bundle URL or UUID after
the public development evaluation succeeds.
