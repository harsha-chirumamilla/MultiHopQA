"""Build local HotpotQA submission archives for SpanBridge QA."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
SLUG = "spanbridge-qa"
DATASET_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
ENCODER_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
CHECKPOINT_SHA256 = "b9417b004910e5f787a07a2a343571b169aa6e04fcb063f3e7be72aedf06a017"
PREDICTIONS_SHA256 = "5a3f7002566bdca1e739f1333e297456d6ffeda4ef7367f064742cc7957d3759"
TEST_SIZE = 7405
ENCODER_FILE_HASHES = {
    "config.json": "7160e1553ad2ca51d8c1cb066be533db31826e12d173824c1bb0cb1a4f187d20",
    "tokenizer.json": "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98",
    "tokenizer_config.json": "a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_test_ids(path):
    if path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
        return [row.get("_id", row.get("id")) for row in rows]
    from pyarrow.parquet import read_table

    return read_table(path, columns=["id"])["id"].to_pylist()


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def validate_predictions(prediction_file, test_file):
    test_ids = read_test_ids(test_file)
    expected = set(test_ids)
    if len(test_ids) != TEST_SIZE or len(expected) != TEST_SIZE or None in expected:
        raise ValueError(f"Expected {TEST_SIZE:,} unique Fullwiki test IDs.")
    predictions = json.loads(prediction_file.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    if set(predictions) != {"answer", "sp"}:
        raise ValueError("Expected exactly the answer and sp mappings.")
    for mapping in predictions.values():
        if not isinstance(mapping, dict) or mapping.keys() != expected:
            raise ValueError("Prediction IDs do not match the Fullwiki test split.")
    for question_id in test_ids:
        answer, facts = predictions["answer"][question_id], predictions["sp"][question_id]
        if not isinstance(answer, str) or not isinstance(facts, list):
            raise ValueError(f"Invalid prediction for {question_id}.")
        for fact in facts:
            if (not isinstance(fact, list) or len(fact) != 2 or not isinstance(fact[0], str)
                    or not fact[0] or type(fact[1]) is not int or fact[1] < 0):
                raise ValueError(f"Invalid supporting fact for {question_id}: {fact!r}")


def write_archive(path, entries):
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for name, source in entries:
            archive.write(source, name)
    with ZipFile(path) as archive:
        damaged = archive.testzip()
        if damaged is not None:
            raise ValueError(f"Archive entry failed verification: {damaged}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--encoder-assets", type=Path, required=True)
    parser.add_argument("--fullwiki-test", type=Path, required=True)
    parser.add_argument("--fullwiki-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/submissions" / SLUG)
    args = parser.parse_args()

    checkpoint_digest = digest(args.checkpoint)
    if checkpoint_digest != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint differs from the evaluated SpanBridge QA release.")
    predictions_digest = digest(args.fullwiki_predictions)
    if predictions_digest != PREDICTIONS_SHA256:
        raise ValueError("Fullwiki predictions differ from the verified SpanBridge QA release.")
    validate_predictions(args.fullwiki_predictions, args.fullwiki_test)
    assets = [args.encoder_assets / name for name in ENCODER_FILE_HASHES]
    for path in assets:
        if not path.is_file() or digest(path) != ENCODER_FILE_HASHES[path.name]:
            raise ValueError(f"{path.name} differs from the pinned BERT snapshot.")
    if args.output.exists():
        raise FileExistsError(f"Submission output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    prefix = f"{SLUG}-distractor"
    sources = [ROOT / "src/train.py", ROOT / "scripts/predict_hotpotqa.py"]
    sources += sorted((ROOT / "src/multihopqa").rglob("*.py"))
    sources += [ROOT / "LICENSE"]
    code = [(f"{prefix}/{path.relative_to(ROOT).as_posix()}", path) for path in sources]
    files = [
        (f"{prefix}/model.pt", args.checkpoint),
        (f"{prefix}/run.sh", ROOT / "submission/run_distractor.sh"),
        *[(f"{prefix}/encoder/{path.name}", path) for path in assets],
    ]
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        stage = Path(temporary) / SLUG
        stage.mkdir()
        fullwiki = stage / f"{SLUG}-fullwiki.zip"
        distractor = stage / f"{SLUG}-distractor.zip"
        write_archive(fullwiki, [(f"{SLUG}-fullwiki/pred.json", args.fullwiki_predictions)])
        write_archive(distractor, [*code, *files])
        for name in ("MODEL_CARD.md", "README.md", "Dockerfile", "requirements.txt", ".dockerignore"):
            shutil.copyfile(ROOT / "submission" / name, stage / name)
        manifest = {
            "model": "SpanBridge QA",
            "type": "single model",
            "checkpoint_sha256": checkpoint_digest,
            "dataset_revision": DATASET_REVISION,
            "encoder_revision": ENCODER_REVISION,
            "encoder_asset_sha256": ENCODER_FILE_HASHES,
            "fullwiki_test_questions": TEST_SIZE,
            "fullwiki_predictions_sha256": predictions_digest,
            "archives": {path.name: digest(path) for path in (fullwiki, distractor)},
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.output)
    print(f"Built both submission archives in {args.output}")


if __name__ == "__main__":
    main()
