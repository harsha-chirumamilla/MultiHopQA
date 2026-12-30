"""Stage a fixed training holdout and score the selected reader on official HotpotQA."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import yaml

from multihopqa.graph.entity_normalization import normalize_entity
from multihopqa.training.reader_trainer import evaluate_reader
from multihopqa.utils.config import load_config
from train import build_data_loaders, build_model_and_tokenizer, resolve_device


def evidence_articles(row):
    return frozenset(normalize_entity(fact["title"]) for fact in row["supporting_facts"])


def source_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_holdout(config, output):
    source = Path(config["output_dir"])
    for split, expected in config.get("source_sha256", {}).items():
        if source_digest(source / f"{split}.jsonl") != expected:
            raise ValueError(f"Prepared {split} does not match the locked HotpotQA data.")

    wanted = set(config["holdout_ids"])
    if not wanted or len(wanted) != len(config["holdout_ids"]):
        raise ValueError("The holdout must contain distinct HotpotQA training IDs.")
    train_path = source / "train.jsonl"
    development = {}
    with train_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in wanted:
                development[row["id"]] = (line, evidence_articles(row))
    if wanted != development.keys():
        raise ValueError(f"Missing {len(wanted - development.keys())} holdout examples.")

    reserved = {group for _, group in development.values()}
    output.mkdir(parents=True, exist_ok=True)
    counts = {"training": 0, "development": len(wanted), "excluded_article_matches": 0}
    with train_path.open(encoding="utf-8") as stream, (output / "train.jsonl").open(
        "w", encoding="utf-8"
    ) as train:
        for line in stream:
            row = json.loads(line)
            if row["id"] in wanted:
                continue
            if evidence_articles(row) in reserved:
                counts["excluded_article_matches"] += 1
            else:
                train.write(line)
                counts["training"] += 1
    with (output / "validation.jsonl").open("w", encoding="utf-8") as stream:
        stream.writelines(development[row_id][0] for row_id in config["holdout_ids"])
    staged_config = {**config, "output_dir": str(output)}
    (output / "data.yaml").write_text(yaml.safe_dump(staged_config), encoding="utf-8")
    print(json.dumps(counts), flush=True)
    return counts


def evaluate_checkpoint(checkpoint_path, validation_file, output, device_name, decoder_config=None):
    device = torch.device(resolve_device(device_name))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["model_config"]
    if decoder_config is not None:
        overrides = load_config(decoder_config)
        unknown = overrides.keys() - {"answer_span_top_k", "support_title_margin"}
        if unknown:
            raise ValueError(f"Unknown decoder options: {', '.join(sorted(unknown))}")
        if any(value is not None and value < 0 for value in overrides.values()):
            raise ValueError("Decoder options must be nonnegative or null.")
        config = {**config, **overrides}
    model, tokenizer = build_model_and_tokenizer(config, device)
    model.load_state_dict(checkpoint["model_state"])
    _, loader, _, _ = build_data_loaders(
        None, validation_file, tokenizer, config,
        config.get("microbatch_size", config["batch_size"]),
        include_training=False, device_type=device.type,
    )
    metrics, predictions = evaluate_reader(model, loader, device, tokenizer, config)
    output.mkdir(parents=True, exist_ok=True)
    results = {"checkpoint_epoch": checkpoint["epoch"], "official_validation": metrics}
    if decoder_config is not None:
        results["decoder_overrides"] = overrides
    (output / "official_validation.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "official_predictions.jsonl").open("w", encoding="utf-8") as stream:
        for prediction in predictions:
            stream.write(json.dumps(prediction, ensure_ascii=False) + "\n")
    print(f"Official HotpotQA validation joint F1 = {metrics['joint_f1']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    stage = commands.add_parser("stage")
    stage.add_argument("--data-config", type=Path, required=True)
    stage.add_argument("--output", type=Path, required=True)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--validation", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--device", choices=("cuda", "cpu"), required=True)
    evaluate.add_argument("--decoder-config", type=Path, help="Optional YAML with decoding overrides.")
    args = parser.parse_args()
    if args.mode == "stage":
        stage_holdout(load_config(args.data_config), args.output)
    else:
        evaluate_checkpoint(args.checkpoint, args.validation, args.output, args.device, args.decoder_config)


if __name__ == "__main__":
    main()
