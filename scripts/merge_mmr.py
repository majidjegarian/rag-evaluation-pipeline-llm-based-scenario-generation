import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from research_data import ROOT


def merge_mmr(summary, retrieval):
    legacy = retrieval.loc[
        retrieval["retriever_name"].str.startswith("MMR_", na=False) & retrieval["k"].eq(5)
    ].rename(
        columns={
            "retriever_name": "retriever",
            "precision_at_k": "precision_at_5",
            "recall_at_k": "recall_at_5",
            "mrr_at_k": "mrr",
        }
    )
    keys = ["question_id", "retriever"]
    known = pd.MultiIndex.from_frame(summary[keys])
    missing = ~pd.MultiIndex.from_frame(legacy[keys]).isin(known)
    additions = legacy.loc[missing].reindex(columns=summary.columns)
    return pd.concat([summary, additions], ignore_index=True), len(additions)


def main():
    parser = argparse.ArgumentParser(description="Merge archived MMR retrieval results into a separate summary.")
    parser.add_argument("--input", type=Path, default=ROOT / "metrics_summary.csv")
    parser.add_argument(
        "--retrieval", type=Path, default=ROOT / "web_retriever" / "output" / "retrieval_summary.csv"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "metrics_summary_merged.csv")
    args = parser.parse_args()
    output = args.output.resolve()
    if output in {args.input.resolve(), args.retrieval.resolve()}:
        parser.error("--output must differ from both input paths.")

    summary = pd.read_csv(args.input)
    retrieval = pd.read_csv(args.retrieval)
    merged, count = merge_mmr(summary, retrieval)
    output.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=output.parent, delete=False
        ) as handle:
            temporary_path = Path(handle.name)
            merged.to_csv(handle, index=False)
        temporary_path.replace(output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    print(f"Saved {len(merged):,} records to {output} ({count:,} added).")


if __name__ == "__main__":
    main()
