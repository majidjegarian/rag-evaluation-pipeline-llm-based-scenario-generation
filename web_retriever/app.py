from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
CONSOLIDATED_FILE = APP_DIR.parent / "metrics_summary.csv"
SUMMARY_FILE = APP_DIR / "output" / "retrieval_summary.csv"
DETAILS_FILE = APP_DIR / "output" / "retrieval_metrics.jsonl"
METRICS = {
    "recall_at_k": "Recall@5",
    "precision_at_k": "Precision@5",
    "f1_at_k": "F1@5",
    "diversity": "Diversity",
    "mrr_at_k": "MRR@5",
}
PRIMARY_METRICS = ["recall_at_k", "f1_at_k", "diversity"]
QUESTION_FIELDS = ["question_id", "question_text", "reference_answer", "source_model", "difficulty"]
BREAKDOWNS = {"source_model": "Question source model", "difficulty": "Difficulty"}


@st.cache_data
def load_summary(path):
    results = pd.read_csv(path).rename(
        columns={
            "retriever": "retriever_name",
            "recall_at_5": "recall_at_k",
            "precision_at_5": "precision_at_k",
            "mrr": "mrr_at_k",
        }
    )
    if "f1_at_k" not in results:
        precision = results["precision_at_k"]
        recall = results["recall_at_k"]
        total = precision + recall
        results["f1_at_k"] = 2 * precision * recall / total.mask(total.eq(0), 1)
    return results


@st.cache_data
def load_details():
    return pd.read_json(DETAILS_FILE, lines=True, encoding="utf-8")


def summarize(results, groups):
    values = {
        f"{metric}_{stat}": (metric, stat)
        for metric in METRICS
        for stat in ("mean", "std")
    }
    return results.groupby(groups, as_index=False).agg(**values)


def show_overall(overall):
    for column, metric in zip(st.columns(len(PRIMARY_METRICS)), PRIMARY_METRICS):
        mean = f"{metric}_mean"
        ranked = overall.dropna(subset=[mean])
        if not ranked.empty:
            score = ranked[mean].max()
            leaders = ", ".join(ranked.loc[ranked[mean].eq(score), "retriever_name"])
            column.metric(f"Highest mean {METRICS[metric]}", f"{score:.3f}")
            column.caption(leaders)

        chart = px.bar(
            overall,
            x="retriever_name",
            y=mean,
            error_y=f"{metric}_std",
            color="retriever_name",
            labels={"retriever_name": "Retriever", mean: METRICS[metric]},
        )
        chart.update_layout(showlegend=False)
        column.plotly_chart(chart, width="stretch")

    radar = go.Figure()
    labels = [METRICS[metric] for metric in PRIMARY_METRICS]
    for row in overall.itertuples(index=False):
        scores = [getattr(row, f"{metric}_mean") for metric in PRIMARY_METRICS]
        radar.add_trace(
            go.Scatterpolar(
                r=scores + scores[:1],
                theta=labels + labels[:1],
                name=row.retriever_name,
                fill="toself",
            )
        )
    radar.update_layout(title="Retriever performance", polar_radialaxis_range=[0, 1])
    st.plotly_chart(radar, width="stretch")

    scatter = px.scatter(
        overall,
        x="diversity_mean",
        y="recall_at_k_mean",
        color="retriever_name",
        text="retriever_name",
        labels={
            "retriever_name": "Retriever",
            "diversity_mean": "Mean diversity",
            "recall_at_k_mean": "Mean Recall@5",
        },
        title="Recall and diversity",
    )
    scatter.update_traces(textposition="top center")
    st.plotly_chart(scatter, width="stretch")


def show_breakdowns(breakdowns):
    for tab, (group, title) in zip(st.tabs(list(BREAKDOWNS.values())), BREAKDOWNS.items()):
        with tab:
            means = breakdowns[group]
            st.plotly_chart(
                px.bar(
                    means,
                    x=group,
                    y="recall_at_k_mean",
                    color="retriever_name",
                    barmode="group",
                    labels={
                        group: title,
                        "retriever_name": "Retriever",
                        "recall_at_k_mean": "Mean Recall@5",
                    },
                ),
                width="stretch",
            )
            renamed = {
                group: title,
                "retriever_name": "Retriever",
                **{f"{metric}_mean": METRICS[metric] for metric in PRIMARY_METRICS},
            }
            st.dataframe(means[list(renamed)].rename(columns=renamed), hide_index=True, width="stretch")


def show_details(retrievers):
    st.caption("Per-question records from the archived retrieval experiment.")
    if not DETAILS_FILE.is_file():
        st.info("No archived question details are available.")
        return

    details = load_details()
    if details.empty:
        st.info("The archived results contain no questions.")
        return
    details = details[details["retriever_name"].isin(retrievers)]
    if details.empty:
        st.info("No archived details match the selected retrievers.")
        return

    questions = details.drop_duplicates(subset=QUESTION_FIELDS).sort_values("question_id", kind="stable")
    labels = {
        index: f"{row.question_id} · {row.question_text}"
        for index, row in questions.iterrows()
    }
    question_index = st.selectbox("Question", questions.index.tolist(), format_func=labels.__getitem__)
    question = questions.loc[question_index]
    same_question = details[QUESTION_FIELDS].eq(question[QUESTION_FIELDS]).all(axis=1)
    choices = details[same_question].sort_values("retriever_name", kind="stable")
    names = choices["retriever_name"]
    duplicates = names.duplicated(keep=False)
    records = {
        index: f"{name} · record {index + 1}" if duplicates.loc[index] else name
        for index, name in names.items()
    }
    selected = st.selectbox("Retriever", choices.index.tolist(), format_func=records.__getitem__)
    row = choices.loc[selected]

    st.write(row["question_text"])
    with st.expander("Reference answer", expanded=True):
        st.write(row["reference_answer"])
        st.caption("Ground truth chunks · " + ", ".join(row["ground_truth_ids"]))

    for column, metric in zip(st.columns(len(METRICS)), METRICS):
        column.metric(METRICS[metric], f"{row[metric]:.3f}")

    hits = set(row["hit_ids"])
    for rank, (chunk_id, text, score) in enumerate(
        zip(row["retrieved_ids"], row["retrieved_chunks"], row["retrieved_scores"]), start=1
    ):
        match = "Hit" if chunk_id in hits else "Miss"
        with st.expander(f"{rank}. {chunk_id} · {match} · {score:.4f}", expanded=(rank == 1)):
            st.text(text)

    st.download_button(
        "Download archived JSONL",
        DETAILS_FILE.read_bytes(),
        DETAILS_FILE.name,
        "application/x-ndjson",
    )


def main():
    st.set_page_config(page_title="Retrieval Evaluation", layout="wide")
    st.title("Retrieval Evaluation")

    path = CONSOLIDATED_FILE if CONSOLIDATED_FILE.is_file() else SUMMARY_FILE
    if not path.is_file():
        st.error("Missing saved retrieval results.")
        return

    summary = load_summary(path)
    available = sorted(summary["retriever_name"].dropna().unique())
    retrievers = st.sidebar.multiselect("Retrievers", available, default=available)
    summary = summary[summary["retriever_name"].isin(retrievers)]
    if summary.empty:
        st.info("No results match the selected retrievers.")
        return

    st.sidebar.caption(f"Summary: {path.name} · {len(summary):,} records")
    overall = summarize(summary, ["retriever_name"])
    breakdowns = {group: summarize(summary, ["retriever_name", group]) for group in BREAKDOWNS}
    overview, breakdown, details, raw = st.tabs(["Overview", "Breakdowns", "Archived questions", "Raw data"])
    with overview:
        show_overall(overall)
    with breakdown:
        show_breakdowns(breakdowns)
    with details:
        show_details(retrievers)
    with raw:
        st.dataframe(summary, hide_index=True, width="stretch")
        st.download_button("Download summary CSV", summary.to_csv(index=False), "retrieval_summary.csv", "text/csv")
        aggregates = [overall.assign(aggregation_type="overall", aggregation_value="all")]
        aggregates.extend(
            rows.rename(columns={group: "aggregation_value"}).assign(aggregation_type=f"by_{group}")
            for group, rows in breakdowns.items()
        )
        export = pd.concat(aggregates, ignore_index=True)
        st.dataframe(export, hide_index=True, width="stretch")
        st.download_button("Download aggregate CSV", export.to_csv(index=False), "retrieval_aggregated.csv", "text/csv")


if __name__ == "__main__":
    main()
