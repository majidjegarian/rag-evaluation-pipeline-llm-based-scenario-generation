from math import tau

from matplotlib import pyplot as plt

from research_data import METRICS, RETRIEVERS, load_results, parse_args

COLORS = {
    "MMR_0": "#EF553B",
    "MMR_0.5": "#FFA15A",
    "MMR_1": "#00CC96",
    "VRSD_1": "#636EFA",
}
STYLE = {
    "font.size": 14,
    "font.family": "serif",
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
}


def save_plot(figure, output_dir, name):
    for extension in ("pdf", "svg"):
        figure.savefig(output_dir / f"{name}.{extension}", bbox_inches="tight")
    plt.close(figure)


def plot_breakdown(results, group, label, retrievers):
    means = results.groupby([group, "retriever"])["recall_at_5"].mean().unstack()
    means = means.reindex(columns=retrievers)
    fig, axis = plt.subplots(figsize=(10, 6))
    positions = list(range(len(means.index)))
    width = 0.8 / len(retrievers)
    center = (len(retrievers) - 1) / 2
    for index, retriever in enumerate(retrievers):
        axis.bar(
            [position + (index - center) * width for position in positions],
            means[retriever],
            width,
            label=RETRIEVERS[retriever],
            color=COLORS[retriever],
            edgecolor="black",
        )
    axis.set_xticks(positions, means.index.tolist())
    axis.set(xlabel=label, ylabel=METRICS["recall_at_5"])
    axis.legend(title="Retriever", bbox_to_anchor=(1.02, 1), loc="upper left")
    return fig


def plot_tradeoff(means):
    fig, axis = plt.subplots(figsize=(8, 6))
    positions = {}
    for retriever, row in means.iterrows():
        point = (row["diversity"], row["recall_at_5"])
        positions.setdefault(point, []).append(RETRIEVERS[retriever])
        axis.scatter(*point, color=COLORS[retriever], s=180, edgecolor="black", zorder=3)
    for point, labels in positions.items():
        axis.annotate(" / ".join(labels), point, xytext=(0, 12), textcoords="offset points", ha="center")
    axis.margins(x=0.15, y=0.2)
    axis.set(xlabel="Diversity", ylabel="Recall@5")
    return fig


def plot_radar(means):
    fig, axis = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
    angles = [tau * index / len(METRICS) for index in range(len(METRICS))]
    axis.set_theta_offset(tau / 4)
    axis.set_theta_direction(-1)
    axis.set_xticks(angles, list(METRICS.values()))
    axis.set_ylim(0, 1)
    for retriever, row in means.iterrows():
        values = row.tolist()
        axis.plot(angles + angles[:1], values + values[:1], label=RETRIEVERS[retriever], color=COLORS[retriever])
        axis.fill(angles + angles[:1], values + values[:1], color=COLORS[retriever], alpha=0.1)
    axis.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
    return fig


def main():
    args = parse_args("Generate retrieval benchmark plots.", "research_plots")
    results = load_results(args.input)
    retrievers = [retriever for retriever in RETRIEVERS if retriever in results["retriever"].values]
    means = results.groupby("retriever")[list(METRICS)].mean().loc[retrievers]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plt.switch_backend("Agg")
    with plt.rc_context(STYLE):
        for metric, title in METRICS.items():
            fig, axis = plt.subplots(figsize=(8, 6))
            bars = axis.bar(
                [RETRIEVERS[retriever] for retriever in retrievers],
                means[metric],
                color=[COLORS[retriever] for retriever in retrievers],
                edgecolor="black",
            )
            axis.set(ylabel=title, xlabel="Retriever")
            axis.margins(y=0.15)
            axis.bar_label(bars, fmt="%.3f", padding=4)
            save_plot(fig, args.output_dir, f"overall_{metric}")

        for group, label in [("source_model", "Question source model"), ("difficulty", "Difficulty")]:
            figure = plot_breakdown(results, group, label, retrievers)
            save_plot(figure, args.output_dir, f"breakdown_{group}")

        save_plot(plot_tradeoff(means), args.output_dir, "tradeoff_scatter")
        save_plot(plot_radar(means), args.output_dir, "radar_chart")

    print(f"Saved plots to {args.output_dir}")


if __name__ == "__main__":
    main()
