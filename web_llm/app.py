import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
METRICS_FILE = OUTPUT_DIR / "llm_metrics.jsonl"
METADATA_FILE = OUTPUT_DIR / "experiment_metadata.json"
METRICS = {
    "correctness_f1": "Correctness (F1)",
    "hallucination_score": "Hallucination",
}


@st.cache_data
def load_data():
    results = pd.read_json(METRICS_FILE, lines=True, encoding="utf-8")
    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8")) if METADATA_FILE.is_file() else {}
    return results, metadata


def show_breakdowns(results):
    for tab, (column, label) in zip(
        st.tabs(["Difficulty", "Question source model"]),
        [("difficulty", "Difficulty"), ("source_model", "Question source model")],
    ):
        with tab:
            means = results.groupby(column)[list(METRICS)].mean().reset_index()
            chart_data = means.rename(columns=METRICS).melt(
                id_vars=column,
                var_name="Metric",
                value_name="Score",
            )
            st.plotly_chart(
                px.bar(
                    chart_data,
                    x=column,
                    y="Score",
                    color="Metric",
                    barmode="group",
                    labels={column: label},
                    range_y=[0, 1],
                ),
                width="stretch",
            )


def show_conversations(results):
    search_column, sort_column = st.columns([3, 1])
    search = search_column.text_input("Search questions")
    sort = sort_column.selectbox("Sort by", ["ID", "Lowest correctness", "Highest hallucination"])
    matches = results[results["question_text"].str.contains(search, case=False, na=False, regex=False)]
    order = {
        "ID": ("question_id", True),
        "Lowest correctness": ("correctness_f1", True),
        "Highest hallucination": ("hallucination_score", False),
    }
    column, ascending = order[sort]
    matches = matches.sort_values(column, ascending=ascending, kind="stable")
    if matches.empty:
        st.info("No matching questions.")
        return

    labels = {
        index: f"{row.question_id} · {row.question_text} · F1 {row.correctness_f1:.2f}"
        for index, row in matches.iterrows()
    }
    selected = st.selectbox("Question", matches.index.tolist(), format_func=labels.__getitem__)
    row = matches.loc[selected]

    correctness, hallucination, latency = st.columns(3)
    correctness.metric("Correctness (F1)", f"{row['correctness_f1']:.3f}")
    hallucination.metric("Hallucination", f"{row['hallucination_score']:.3f}")
    latency.metric("Generation time", f"{row['generation_time']:.2f} s")

    with st.chat_message("user"):
        st.write(row["question_text"])
    with st.chat_message("assistant"):
        st.write(row["generated_answer"])
    with st.expander("Reference answer and context", expanded=True):
        st.write(row["reference_answer"])
        for number, (chunk_id, chunk) in enumerate(
            zip(row["retrieved_chunk_ids"], row["retrieved_chunks"]), start=1
        ):
            st.markdown(f"**Chunk {number} · {chunk_id}**")
            st.text(chunk)


def main():
    st.set_page_config(page_title="LLM Evaluation", layout="wide")
    st.title("LLM Evaluation")

    if not METRICS_FILE.is_file():
        st.error(f"Missing saved evaluation file: {METRICS_FILE}")
        return

    results, metadata = load_data()
    if results.empty:
        st.info("The saved evaluation contains no questions.")
        return
    if metadata:
        st.caption(
            f"Answer model: {metadata['llm_model']} · Embeddings: {metadata['embedding_model']} · "
            f"Retriever: {metadata['retriever']} · k={metadata['k_chunks']}"
        )

    with st.expander("Metrics"):
        st.markdown(
            "Correctness compares the generated and reference answers using token F1. "
            "Hallucination is the fraction of answer sentences flagged by a word-overlap check "
            "against the retrieved context."
        )

    for column, label in [("difficulty", "Difficulty"), ("source_model", "Question source model")]:
        choices = ["All", *sorted(results[column].dropna().unique())]
        selected = st.sidebar.selectbox(label, choices)
        if selected != "All":
            results = results[results[column] == selected]
    if results.empty:
        st.info("No results match the selected filters.")
        return

    count, correctness, hallucination, latency = st.columns(4)
    count.metric("Evaluated questions", len(results))
    correctness.metric("Mean correctness (F1)", f"{results['correctness_f1'].mean():.3f}")
    hallucination.metric("Mean hallucination", f"{results['hallucination_score'].mean():.3f}")
    latency.metric("Mean generation time", f"{results['generation_time'].mean():.2f} s")

    st.subheader("Performance")
    show_breakdowns(results)
    st.subheader("Conversations")
    show_conversations(results)


if __name__ == "__main__":
    main()
