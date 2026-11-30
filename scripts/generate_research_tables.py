import pandas as pd

from research_data import METRICS, RETRIEVERS, load_results, parse_args

TEX_RETRIEVERS = {
    "MMR_0": r"MMR ($\lambda=0$)",
    "MMR_0.5": r"MMR ($\lambda=0.5$)",
    "MMR_1": r"MMR ($\lambda=1$)",
    "VRSD_1": r"VRSD ($\alpha=1$)",
}
TEX_ESCAPES = str.maketrans({
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
})
DIFFICULTIES = {"L1": "L1 -- Easy", "L2": "L2 -- Medium", "L3": "L3 -- Hard"}
METRIC_HEADERS = list(METRICS.values())


def format_values(row, separator):
    return [
        f"{row[metric, 'mean']:.4f}{separator}{row[metric, 'std']:.4f}"
        if pd.notna(row[metric, "std"]) else f"{row[metric, 'mean']:.4f}"
        for metric in METRICS
    ]


def tex_row(cells):
    return " & ".join(cells) + r" \\"


def markdown_row(cells):
    return "| " + " | ".join(str(cell).replace("|", r"\|") for cell in cells) + " |"


def render_table(results, group, group_label, caption):
    groups = results.groupby([group, "retriever"])[list(METRICS)].agg(["mean", "std"])
    by_source = group == "source_model"
    headers = ["Retriever", *METRIC_HEADERS]
    if by_source:
        headers.insert(0, group_label)

    tex = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{caption} Values are means with standard deviations.}}",
        r"\begin{tabular}{llccc}" if by_source else r"\begin{tabular}{lccc}",
        r"\toprule",
        tex_row(headers),
        r"\midrule",
    ]
    markdown = [f"# {group_label}", ""]
    if by_source:
        markdown.extend([markdown_row(headers), markdown_row(["---"] * len(headers))])

    for index, (name, rows) in enumerate(groups.groupby(level=0)):
        rows = rows.droplevel(0).reindex(list(RETRIEVERS)).dropna(how="all")
        if index:
            tex.append(r"\midrule")
        if not by_source:
            title = DIFFICULTIES.get(name, str(name)).translate(TEX_ESCAPES)
            tex.append(tex_row([rf"\multicolumn{{4}}{{l}}{{\textbf{{{title}}}}}"]))
            markdown.extend(["", f"## {name}", "", markdown_row(headers), markdown_row(["---"] * len(headers))])

        for position, (retriever, row) in enumerate(rows.iterrows()):
            latex_values = ["$" + value + "$" for value in format_values(row, r" \pm ")]
            latex_cells = [TEX_RETRIEVERS[retriever], *latex_values]
            markdown_cells = [RETRIEVERS[retriever], *format_values(row, " ± ")]
            if by_source:
                source = str(name).translate(TEX_ESCAPES)
                latex_cells.insert(0, rf"\multirow{{{len(rows)}}}{{*}}{{{source}}}" if position == 0 else "")
                markdown_cells.insert(0, str(name) if position == 0 else "")
            tex.append(tex_row(latex_cells))
            markdown.append(markdown_row(markdown_cells))

    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return tex, markdown


def main():
    args = parse_args("Generate retrieval benchmark tables.", "research_tables")
    results = load_results(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tables = [
        ("source_model", "Question source model", "Retriever performance by source model.", "table1_source_model"),
        ("difficulty", "Difficulty", "Retriever performance by difficulty.", "table2_difficulty"),
    ]
    for group, label, caption, filename in tables:
        tex, markdown = render_table(results, group, label, caption)
        for extension, lines in [("tex", tex), ("md", markdown)]:
            path = args.output_dir / f"{filename}.{extension}"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Saved tables to {args.output_dir}")


if __name__ == "__main__":
    main()
