from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

DATA_FILE = Path(__file__).resolve().parents[1] / "metrics_summary.csv"
METRICS = {
    "precision_at_5": "Precision@5",
    "recall_at_5": "Recall@5",
    "mrr": "MRR",
    "diversity": "Diversity",
    "rougeL": "ROUGE-L",
    "bleu": "BLEU",
    "llm_correctness": "LLM correctness",
    "hallucination": "Hallucination",
}


@st.cache_data
def load_data(path):
    return pd.read_csv(path)


def show_overview(results, metrics):
    means = results.groupby("retriever")[metrics].mean().reset_index()
    chart_data = means.rename(columns=METRICS).melt(
        id_vars="retriever", var_name="Metric", value_name="Mean score"
    ).dropna()
    st.plotly_chart(
        px.bar(chart_data, x="Metric", y="Mean score", color="retriever", barmode="group"),
        width="stretch",
    )

    metric = st.selectbox("Distribution metric", metrics, format_func=METRICS.__getitem__)
    st.plotly_chart(
        px.box(
            results.dropna(subset=[metric]),
            x="retriever",
            y=metric,
            color="retriever",
            labels=METRICS,
        ),
        width="stretch",
    )


def show_parameter_analysis(results, metrics):
    if "retriever_alpha" not in results:
        st.info("The saved results contain no VRSD alpha values.")
        return
    vrsd = results[results["retriever"].str.startswith("VRSD", na=False)]
    vrsd = vrsd.dropna(subset=["retriever_alpha"])
    if vrsd.empty:
        st.info("No VRSD results match the selected filters.")
        return

    means = vrsd.groupby("retriever_alpha")[metrics].mean().reset_index()
    chart_data = means.rename(columns=METRICS).melt(
        id_vars="retriever_alpha", var_name="Metric", value_name="Mean score"
    ).dropna()
    st.plotly_chart(
        px.line(
            chart_data,
            x="retriever_alpha",
            y="Mean score",
            color="Metric",
            markers=True,
            labels={"retriever_alpha": "VRSD alpha"},
        ),
        width="stretch",
    )

    x_column, y_column = st.columns(2)
    x = x_column.selectbox("X-axis metric", metrics, format_func=METRICS.__getitem__)
    y = y_column.selectbox("Y-axis metric", metrics, index=min(1, len(metrics) - 1), format_func=METRICS.__getitem__)
    st.plotly_chart(
        px.scatter(
            vrsd.dropna(subset=[x, y]),
            x=x,
            y=y,
            color="retriever_alpha",
            labels={**METRICS, "retriever_alpha": "VRSD alpha"},
        ),
        width="stretch",
    )


def main():
    st.set_page_config(page_title="Unified Benchmark Metrics", layout="wide")
    st.title("Unified Benchmark Metrics")
    st.caption("Consolidated benchmark results. Answer metrics are available for configurations evaluated with an LLM.")

    path = DATA_FILE if DATA_FILE.is_file() else Path(__file__).with_name(DATA_FILE.name)
    if not path.is_file():
        st.error(f"Missing benchmark CSV: {DATA_FILE}")
        return

    results = load_data(path)
    retrievers = sorted(results["retriever"].dropna().unique())
    selected = st.sidebar.multiselect("Retrievers", retrievers, default=retrievers)
    results = results[results["retriever"].isin(selected)]

    for column, label in [
        ("source_model", "Question source model"),
        ("difficulty", "Difficulty"),
    ]:
        selected = st.sidebar.selectbox(label, ["All", *sorted(results[column].dropna().unique())])
        if selected != "All":
            results = results[results[column] == selected]

    st.sidebar.caption(f"{len(results):,} records")
    if results.empty:
        st.info("No results match the selected filters.")
        return

    top_metrics = ["llm_correctness", "hallucination", "precision_at_5", "recall_at_5"]
    for card, metric in zip(st.columns(len(top_metrics)), top_metrics):
        mean = results[metric].mean() if metric in results else None
        card.metric(f"Mean {METRICS[metric]}", f"{mean:.3f}" if pd.notna(mean) else "—")

    metrics = [metric for metric in METRICS if metric in results and results[metric].notna().any()]
    overview, params, raw = st.tabs(["Retriever comparison", "VRSD parameter analysis", "Raw data"])
    if metrics:
        with overview:
            show_overview(results, metrics)
        with params:
            show_parameter_analysis(results, metrics)
    with raw:
        st.dataframe(results, width="stretch")
        st.download_button("Download filtered CSV", results.to_csv(index=False), "filtered_metrics.csv", "text/csv")


if __name__ == "__main__":
    main()
