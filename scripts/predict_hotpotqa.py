"""Predict HotpotQA answers and supporting facts from a reader checkpoint."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from multihopqa.data.alignment import read_context, read_supporting_facts
from multihopqa.data.fullwiki_retrieval import (
    add_bm25_paragraphs, append_retrieved_paragraphs, build_bm25_index,
    retrieve_training_paragraphs,
)
from multihopqa.data.reader_collator import HotpotQAReaderCollator
from multihopqa.training.reader_trainer import MODEL_INPUTS, decode_reader_example, predict_reader_answer_types
from train import build_model_and_tokenizer


METRIC_NAMES = {
    "f1": "answer_f1",
    "em": "answer_em",
    "sp_f1": "support_f1",
    "sp_em": "support_em",
    "joint_f1": "joint_f1",
    "joint_em": "joint_em",
}


def read_split(path, labeled):
    rows = []
    gold = []
    seen = set()
    for row in input_rows(path, labeled):
        example_id = row.get("_id", row.get("id"))
        if not isinstance(example_id, str) or not example_id or example_id in seen:
            raise ValueError(f"Missing or duplicate question ID in {path}: {example_id!r}")
        seen.add(example_id)
        rows.append({
            "id": example_id,
            "question": row["question"],
            "context": read_context(row["context"]),
        })
        if labeled:
            gold.append({
                "_id": example_id,
                "answer": row["answer"],
                "supporting_facts": read_supporting_facts(row["supporting_facts"]),
            })
    return rows, gold


def input_rows(path, labeled):
    if path.suffix.lower() == ".json":
        with path.open(encoding="utf-8") as stream:
            yield from json.load(stream)
        return
    import pyarrow.parquet as parquet

    columns = ["id", "question", "context"]
    if labeled:
        columns += ["answer", "supporting_facts"]
    for batch in parquet.ParquetFile(path).iter_batches(batch_size=256, columns=columns):
        yield from batch.to_pylist()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def make_collator(tokenizer, config):
    return HotpotQAReaderCollator(
        tokenizer,
        max_sequence_length=config["max_sequence_length"],
        stride=config["window_stride"],
        graph_routing=config.get("graph_routing", "anchor"),
        graph_routing_seed=config.get("graph_routing_seed", 0),
        graph_paragraph_completion=config.get("graph_paragraph_completion", "off"),
        return_span_offsets=config.get("decode_from_source", False),
    )


@torch.inference_mode()
def predict(rows, additions, model, tokenizer, config, device, batch_size, workers, description):
    predictions = {"answer": {}, "sp": {}}
    pending = []
    for example in append_retrieved_paragraphs(rows, additions):
        if example["sentences"]:
            pending.append(example)
        else:
            predictions["answer"][example["id"]] = ""
            predictions["sp"][example["id"]] = []
    loader = DataLoader(
        pending,
        batch_size=batch_size,
        num_workers=workers,
        collate_fn=make_collator(tokenizer, config),
        pin_memory=device.type == "cuda",
    )
    for batch in tqdm(loader, desc=description, mininterval=15, unit="batch"):
        inputs = {key: batch[key].to(device, non_blocking=True) for key in MODEL_INPUTS}
        outputs = model(**inputs)
        batch.update(inputs)
        types = predict_reader_answer_types(outputs["answer_type_logits"], config).tolist()
        for index, example_id in enumerate(batch["example_ids"]):
            answer, support = decode_reader_example(
                outputs, batch, index, types[index], tokenizer, config
            )
            predictions["answer"][example_id] = answer
            predictions["sp"][example_id] = [
                [node["title"], node["sentence_index"]] for node in support
            ]
    return predictions


def official_scores(scorer, predictions, gold_path):
    result = subprocess.run(
        [sys.executable, str(scorer), str(predictions), str(gold_path)],
        text=True, capture_output=True, check=True,
    )
    scores = ast.literal_eval(result.stdout.strip().splitlines()[-1])
    return {name: round(scores[key] * 100, 4) for key, name in METRIC_NAMES.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--encoder-assets", type=Path, help="Local tokenizer and encoder config for offline loading.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fullwiki-dev", type=Path)
    parser.add_argument("--fullwiki-test", type=Path)
    parser.add_argument("--distractor-dev", type=Path)
    parser.add_argument("--distractor-input", type=Path, help="Unlabeled official JSON input.")
    parser.add_argument("--prediction-file", type=Path, help="Write predictions directly to this file for one split.")
    parser.add_argument("--fullwiki-decoder", type=Path)
    parser.add_argument("--source-spans", action="store_true", help="Use source spans on every split.")
    parser.add_argument("--train-contexts", type=Path, help="Prepared HotpotQA train JSONL for paragraph retrieval.")
    parser.add_argument("--bm25-index", type=Path, help="SQLite paragraph index to build or reuse for Fullwiki.")
    parser.add_argument("--seed-predictions", type=Path, help="Directory of existing supplied-context predictions.")
    parser.add_argument("--extra-paragraphs", type=int, default=4)
    parser.add_argument("--scorer", type=Path, help="Official hotpot_evaluate_v1.py script.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fp16-encoder", action="store_true")
    args = parser.parse_args()
    sources = {
        name: path for name, path in (
            ("dev_fullwiki", args.fullwiki_dev),
            ("test_fullwiki", args.fullwiki_test),
            ("dev_distractor", args.distractor_dev),
            ("input_distractor", args.distractor_input),
        ) if path is not None
    }
    if not sources:
        parser.error("Provide at least one split.")
    if args.prediction_file and len(sources) != 1:
        parser.error("--prediction-file requires a single input split.")
    if args.train_contexts and args.extra_paragraphs < 1:
        parser.error("--extra-paragraphs must be positive.")
    if args.bm25_index and not args.train_contexts:
        parser.error("--bm25-index requires --train-contexts.")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.fp16_encoder and device.type != "cuda":
        parser.error("--fp16-encoder requires CUDA.")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["model_config"]
    model, tokenizer = build_model_and_tokenizer(config, device, encoder_assets=args.encoder_assets)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    if args.fp16_encoder:
        encode = model.encode_context

        def encode_half(*inputs):
            with torch.autocast("cuda", dtype=torch.float16):
                return encode(*inputs).float()

        model.encode_context = encode_half
    if args.source_spans:
        config = {**config, "decode_from_source": True}
    override = {}
    if args.fullwiki_decoder:
        override = yaml.safe_load(args.fullwiki_decoder.read_text(encoding="utf-8"))

    splits = {name: read_split(path, labeled=name.startswith("dev")) for name, path in sources.items()}
    fullwiki_splits = [name for name in splits if name.endswith("fullwiki")]
    additions = {}
    if args.train_contexts and fullwiki_splits:
        seed_support = {}
        print(f"Preparing title retrieval from {args.train_contexts}", flush=True)
        for name in fullwiki_splits:
            rows, _ = splits[name]
            if args.seed_predictions:
                path = args.seed_predictions / f"{name}_predictions.json"
                predictions = json.loads(path.read_text(encoding="utf-8"))
            else:
                predictions = predict(rows, {}, model, tokenizer, checkpoint["model_config"], device,
                                      args.batch_size, args.workers, f"{name} retrieval seeds")
            expected_ids = {row["id"] for row in rows}
            if predictions["sp"].keys() != expected_ids:
                raise ValueError(f"Seed prediction IDs do not match {name}.")
            seed_support.update(predictions["sp"])
        all_rows = [row for name in fullwiki_splits for row in splits[name][0]]
        additions = retrieve_training_paragraphs(all_rows, seed_support, args.train_contexts, args.extra_paragraphs)
        if args.bm25_index:
            if not args.bm25_index.exists():
                print(f"Building paragraph index at {args.bm25_index}", flush=True)
                build_bm25_index(args.train_contexts, args.bm25_index)
            print("Retrieving complementary BM25 paragraphs", flush=True)
            additions = add_bm25_paragraphs(
                all_rows, additions, args.bm25_index, args.extra_paragraphs
            )
        print(f"Retrieved paragraphs for {sum(map(bool, additions.values())):,}/{len(additions):,} questions", flush=True)

    with args.checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": digest,
        "fullwiki_decoder": override,
        "retrieval_corpus": str(args.train_contexts) if args.train_contexts else None,
        "bm25_index": str(args.bm25_index) if args.bm25_index else None,
        "extra_paragraphs": args.extra_paragraphs if args.train_contexts else 0,
        "splits": {},
    }
    for name, (rows, gold) in splits.items():
        is_fullwiki = name.endswith("fullwiki")
        retrieved = additions if is_fullwiki else {}
        split_config = {**config, **override} if is_fullwiki else config
        predictions = predict(rows, retrieved, model, tokenizer, split_config, device,
                              args.batch_size, args.workers, name)
        path = args.prediction_file or args.output / f"{name}_predictions.json"
        expected_ids = {row["id"] for row in rows}
        if predictions["answer"].keys() != expected_ids or predictions["sp"].keys() != expected_ids:
            raise RuntimeError(f"Incomplete predictions for {name}.")
        write_json(path, predictions)
        result = {"examples": len(rows), "predictions": str(path) if args.prediction_file else path.name, "metrics": None}
        if gold:
            gold_path = args.output / f"{name}_gold.json"
            write_json(gold_path, gold)
            if args.scorer:
                result["metrics"] = official_scores(args.scorer, path, gold_path)
            if is_fullwiki:
                coverage = 0
                for row, label in zip(rows, gold):
                    contexts = [*row["context"], *retrieved.get(row["id"], [])]
                    available = {(title, index) for title, sentences in contexts
                                 for index, sentence in enumerate(sentences) if sentence.strip()}
                    coverage += set(label["supporting_facts"]) <= available
                result["complete_support_coverage"] = coverage
        report["splits"][name] = result
        write_json(args.output / "metrics.json", report)
        print(f"Finished {name}: {result}", flush=True)


if __name__ == "__main__":
    main()
