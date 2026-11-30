import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from merge_mmr import merge_mmr  # noqa: E402
from research_data import RETRIEVERS, load_results  # noqa: E402


class ResearchDataTests(unittest.TestCase):
    def test_benchmark_csv_contains_thesis_retrievers(self):
        results = load_results(ROOT / "metrics_summary.csv")
        self.assertEqual(set(results["retriever"]), set(RETRIEVERS))
        self.assertTrue(results["f1_at_5"].between(0, 1).all())

    def test_merge_only_adds_missing_rows(self):
        summary = pd.DataFrame({"question_id": ["q1"], "retriever": ["MMR_0"], "recall_at_5": [1.0]})
        retrieval = pd.DataFrame({
            "question_id": ["q1", "q2", "q2"],
            "retriever_name": ["MMR_0", "MMR_0", "VRSD_1"],
            "recall_at_k": [0.0, 0.5, 0.5],
            "k": [5, 5, 5],
        })
        merged, added = merge_mmr(summary, retrieval)
        self.assertEqual(added, 1)
        self.assertEqual(merged["recall_at_5"].tolist(), [1.0, 0.5])

    def test_scripts_write_tables_and_plots(self):
        with tempfile.TemporaryDirectory() as folder:
            for script, name in [
                ("generate_research_tables.py", "table1_source_model.tex"),
                ("generate_research_plots.py", "radar_chart.svg"),
            ]:
                subprocess.run(
                    [sys.executable, str(ROOT / "scripts" / script), "--output-dir", folder],
                    check=True,
                    capture_output=True,
                )
                self.assertTrue((Path(folder) / name).is_file())


if __name__ == "__main__":
    unittest.main()
