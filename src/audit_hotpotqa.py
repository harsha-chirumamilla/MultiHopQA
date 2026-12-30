import argparse
import json
from pathlib import Path

from multihopqa.data.alignment import casefold_span_offsets
from tqdm import tqdm

from multihopqa.utils.config import check_data_config
from multihopqa.utils.config import load_config


def audit_split(file_path):
    seen_ids = set()
    examples = 0
    sentences = 0
    supporting_sentences = 0
    problems = []
    unmatched_supporting_facts = 0
    examples_with_unmatched_supporting_facts = 0
    span_answer_examples = 0
    span_answers_with_source_occurrence = 0
    span_answers_with_support_occurrence = 0
    span_answers_only_in_non_support_sentences = 0
    answer_span_candidates = 0
    examples_with_precomputed_span_candidates = 0

    with open(file_path, "r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(
            tqdm(input_file, desc=f"Auditing {file_path.name}"), start=1
        ):
            example = json.loads(line)
            example_id = example.get("id")

            if not example_id:
                problems.append(f"line {line_number}: missing id")
            elif example_id in seen_ids:
                problems.append(f"line {line_number}: duplicate id {example_id}")
            else:
                seen_ids.add(example_id)

            if not example.get("question"):
                problems.append(f"line {line_number}: missing question")
            if not example.get("answer"):
                problems.append(f"line {line_number}: missing answer")

            nodes = example.get("sentences", [])
            support_keys = {
                (fact.get("title"), fact.get("sentence_index"))
                for fact in example.get("supporting_facts", [])
            }
            unmatched_keys = {
                (fact.get("title"), fact.get("sentence_index"))
                for fact in example.get("unmatched_supporting_facts", [])
            }
            aligned_support_keys = support_keys - unmatched_keys
            node_keys = set()

            for node_index, node in enumerate(nodes):
                node_key = (node.get("title"), node.get("sentence_index"))
                node_keys.add(node_key)
                if node.get("node_index") != node_index:
                    problems.append(f"line {line_number}: sentence node indexes are not sequential")
                if node.get("is_supporting_fact") != (node_key in aligned_support_keys):
                    problems.append(f"line {line_number}: supporting-fact label is misaligned")

            if aligned_support_keys - node_keys:
                problems.append(f"line {line_number}: supporting fact is missing from sentence nodes")

            if unmatched_keys & node_keys:
                problems.append(f"line {line_number}: a matched support fact was marked unmatched")
            unmatched_supporting_facts += len(unmatched_keys)
            if unmatched_keys:
                examples_with_unmatched_supporting_facts += 1

            if example.get("answer_kind") == "span":
                span_answer_examples += 1
                source_candidates = []
                for node_index, node in enumerate(nodes):
                    source_candidates.extend(
                        {
                            "node_index": node_index,
                            "sentence_index": node.get("sentence_index"),
                            "char_start": char_start,
                            "char_end": char_end,
                            "is_supporting_fact": bool(
                                node.get("is_supporting_fact")
                            ),
                        }
                        for char_start, char_end in casefold_span_offsets(
                            node.get("text", ""), example.get("answer", "")
                        )
                    )
                candidates = example.get("answer_span_candidates")
                if candidates is None:
                    candidates = source_candidates
                else:
                    examples_with_precomputed_span_candidates += 1
                    expected_offsets = {
                        (
                            candidate["node_index"],
                            candidate["char_start"],
                            candidate["char_end"],
                        )
                        for candidate in source_candidates
                    }
                    stored_offsets = {
                        (
                            candidate.get("node_index"),
                            candidate.get("char_start"),
                            candidate.get("char_end"),
                        )
                        for candidate in candidates
                    }
                    if stored_offsets != expected_offsets:
                        problems.append(
                            f"line {line_number}: stored answer spans differ from source matches"
                        )
                    for candidate in candidates:
                        node_index = candidate.get("node_index")
                        if not isinstance(node_index, int) or not 0 <= node_index < len(nodes):
                            problems.append(
                                f"line {line_number}: answer span has an invalid sentence node"
                            )
                            continue
                        node = nodes[node_index]
                        char_start = candidate.get("char_start")
                        char_end = candidate.get("char_end")
                        if (
                            not isinstance(char_start, int)
                            or not isinstance(char_end, int)
                            or not 0 <= char_start < char_end <= len(node.get("text", ""))
                            or example.get("answer", "").strip().casefold()
                            not in node["text"][char_start:char_end].casefold()
                        ):
                            problems.append(
                                f"line {line_number}: answer span offsets do not match its label"
                            )
                        if candidate.get("sentence_index") != node.get("sentence_index"):
                            problems.append(
                                f"line {line_number}: answer span sentence index is misaligned"
                            )
                        if candidate.get("is_supporting_fact") != node.get(
                            "is_supporting_fact"
                        ):
                            problems.append(
                                f"line {line_number}: answer span support label is misaligned"
                            )

                answer_span_candidates += len(source_candidates)
                if source_candidates:
                    span_answers_with_source_occurrence += 1
                    if any(
                        candidate["is_supporting_fact"]
                        for candidate in source_candidates
                    ):
                        span_answers_with_support_occurrence += 1
                    else:
                        span_answers_only_in_non_support_sentences += 1

            examples += 1
            sentences += len(nodes)
            supporting_sentences += sum(
                node.get("is_supporting_fact", False) for node in nodes
            )

    return {
        "file": str(file_path),
        "examples": examples,
        "sentences": sentences,
        "supporting_sentences": supporting_sentences,
        "unmatched_supporting_facts": unmatched_supporting_facts,
        "examples_with_unmatched_supporting_facts": examples_with_unmatched_supporting_facts,
        "span_answer_examples": span_answer_examples,
        "span_answers_with_source_occurrence": span_answers_with_source_occurrence,
        "span_answers_with_support_occurrence": span_answers_with_support_occurrence,
        "span_answers_only_in_non_support_sentences": (
            span_answers_only_in_non_support_sentences
        ),
        "span_answer_source_coverage": (
            span_answers_with_source_occurrence / span_answer_examples
            if span_answer_examples
            else 0.0
        ),
        "answer_span_candidates": answer_span_candidates,
        "examples_with_precomputed_span_candidates": examples_with_precomputed_span_candidates,
        "problems": problems,
    }


def main():
    parser = argparse.ArgumentParser(description="Audit prepared HotpotQA files.")
    parser.add_argument(
        "--config",
        default="configs/data/hotpotqa_distractor_full.yaml",
        help="Path to the data YAML file, relative to the repository folder.",
    )
    arguments = parser.parse_args()

    config = load_config(arguments.config)
    check_data_config(config)
    output_dir = Path(config["output_dir"])
    all_passed = True

    for split_name in config["splits"]:
        file_path = output_dir / f"{split_name}.jsonl"
        if not file_path.exists():
            raise FileNotFoundError(
                f"Prepared file not found: {file_path}. Run src/prepare_hotpotqa.py first."
            )

        result = audit_split(file_path)
        print(
            f"{split_name}: {result['examples']} examples, "
            f"{result['sentences']} sentence nodes, "
            f"{result['supporting_sentences']} supporting sentences"
        )
        if result["unmatched_supporting_facts"]:
            print(
                "  WARNING: "
                f"{result['unmatched_supporting_facts']} source supporting-fact references "
                "do not match a sentence in the supplied context "
                f"({result['examples_with_unmatched_supporting_facts']} examples). "
                "They are retained in the output and excluded from node labels."
            )
        print(
            f"  span source occurrences: "
            f"{result['span_answers_with_source_occurrence']:,}/"
            f"{result['span_answer_examples']:,} span answers "
            f"({result['span_answer_source_coverage']:.2%}); "
            f"{result['span_answers_with_support_occurrence']:,} occur in a "
            f"support sentence and "
            f"{result['span_answers_only_in_non_support_sentences']:,} only in "
            "non-support sentences; "
            f"{result['answer_span_candidates']:,} candidate spans, "
            f"{result['examples_with_precomputed_span_candidates']:,} examples "
            "with stored offsets"
        )

        if result["problems"]:
            all_passed = False
            for problem in result["problems"][:10]:
                print(f"  PROBLEM: {problem}")
            if len(result["problems"]) > 10:
                print(f"  ... and {len(result['problems']) - 10} more problems")
        else:
            print("  Checks passed")

    if not all_passed:
        raise SystemExit("HotpotQA audit found data problems.")


if __name__ == "__main__":
    main()
