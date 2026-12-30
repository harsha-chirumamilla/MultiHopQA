"""Compare graph topology and support reachability on a prepared split."""

import argparse
import json
from pathlib import Path

from multihopqa.graph.builder import build_adjacency
from multihopqa.graph.diagnostics import graph_diagnostics
from multihopqa.utils.config import check_data_config
from multihopqa.utils.config import load_config


MEAN_FIELDS = (
    "edge_density",
    "mean_degree",
    "max_degree",
    "connected_components",
)


def analyze_split(file_path, limit=None):
    totals = {
        "examples": 0,
        "support_pair_count": 0,
        "support_pairs_within_1_hop": 0,
        "support_pairs_within_2_hops": 0,
        **{field: 0.0 for field in MEAN_FIELDS},
    }
    examples_seen = 0

    with open(file_path, "r", encoding="utf-8") as input_file:
        for line in input_file:
            if limit is not None and examples_seen >= limit:
                break

            example = json.loads(line)
            nodes = example["sentences"]
            support_nodes = [
                node_index
                for node_index, node in enumerate(nodes)
                if node["is_supporting_fact"]
            ]

            result = graph_diagnostics(build_adjacency(nodes), support_nodes)
            totals["examples"] += 1
            for field in MEAN_FIELDS:
                totals[field] += result[field]
            for field in (
                "support_pair_count",
                "support_pairs_within_1_hop",
                "support_pairs_within_2_hops",
            ):
                totals[field] += result[field]
            examples_seen += 1

    example_count = totals["examples"]
    if not example_count:
        raise ValueError(f"No examples were read from {file_path}.")

    pair_count = totals["support_pair_count"]
    return {
        "examples": example_count,
        "mean_edge_density": totals["edge_density"] / example_count,
        "mean_degree": totals["mean_degree"] / example_count,
        "mean_max_degree": totals["max_degree"] / example_count,
        "mean_connected_components": totals["connected_components"] / example_count,
        "support_pair_count": pair_count,
        "support_pair_coverage_1_hop": (
            totals["support_pairs_within_1_hop"] / pair_count if pair_count else 0.0
        ),
        "support_pair_coverage_2_hops": (
            totals["support_pairs_within_2_hops"] / pair_count if pair_count else 0.0
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-config",
        default="configs/data/hotpotqa_distractor_full.yaml",
        help="Dataset config path, relative to the repository folder.",
    )
    parser.add_argument(
        "--split",
        default="validation",
        help="Prepared split to analyze.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Optional maximum number of examples to inspect.",
    )
    arguments = parser.parse_args()
    if arguments.limit is not None and arguments.limit < 1:
        parser.error("--limit must be greater than zero.")

    data_config = load_config(arguments.data_config)
    check_data_config(data_config)
    split_path = Path(data_config["output_dir"]) / f"{arguments.split}.jsonl"
    if not split_path.exists():
        raise FileNotFoundError(f"Prepared split not found: {split_path}")

    result = analyze_split(split_path, arguments.limit)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
