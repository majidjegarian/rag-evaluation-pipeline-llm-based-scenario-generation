import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RETRIEVERS = {
    "MMR_0": "MMR λ=0",
    "MMR_0.5": "MMR λ=0.5",
    "MMR_1": "MMR λ=1",
    "VRSD_1": "VRSD α=1",
}
METRICS = {
    "recall_at_5": "Recall@5",
    "f1_at_5": "F1@5",
    "diversity": "Diversity",
}


def parse_args(description, output_folder):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input", type=Path, default=ROOT / "metrics_summary.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / output_folder)
    return parser.parse_args()


def load_results(path):
    results = pd.read_csv(path)
    results = results[results["retriever"].isin(RETRIEVERS)].copy()
    if results.empty:
        raise ValueError(f"No research retriever rows found in {path}")
    if "f1_at_5" not in results:
        precision = results["precision_at_5"]
        recall = results["recall_at_5"]
        total = precision + recall
        results["f1_at_5"] = 2 * precision * recall / total.mask(total.eq(0), 1)
    return results
