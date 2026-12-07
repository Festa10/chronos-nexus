"""Plot-data provenance tests."""
import csv
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from plots import Data, hybrid_inst, make_all

class TestPlotDataSelection(unittest.TestCase):
    def test_manifest_excludes_archived_csvs_from_current_run(self):
        with tempfile.TemporaryDirectory() as d:
            for name, value in (("hybrid_ablation_old.csv", "old"), ("hybrid_ablation_current.csv", "current")):
                with open(os.path.join(d, name), "w", newline="", encoding="utf-8") as fh:
                    w = csv.writer(fh)
                    w.writerow(["variant", "planned_value"])
                    w.writerow([value, "10"])
            with open(os.path.join(d, "convergence_old.csv"), "w", encoding="utf-8") as fh:
                fh.write("instance,variant,algo,time_s,iteration,value\\nold,greedy,ga,0,0,1\\n")
            with open(os.path.join(d, "_benchmark_run.json"), "w", encoding="utf-8") as fh:
                json.dump({"files": ["hybrid_ablation_current.csv"]}, fh)

            data = Data(d)
            self.assertEqual([os.path.basename(x) for x in data.files("hybrid_ablation_")],
                             ["hybrid_ablation_current.csv"])
            self.assertEqual(hybrid_inst(data)[0][1][0]["variant"], "current")
            self.assertEqual(data.files("convergence_"), [])

    def test_archived_results_remain_available_without_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "scalability.csv")
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["dataset", "score"])
                w.writerow(["tiny", "1"])
            self.assertEqual(Data(d).rows("scalability")[0]["dataset"], "tiny")

    def test_partial_run_removes_stale_figures(self):
        with tempfile.TemporaryDirectory() as d:
            results = os.path.join(d, "results")
            figures = os.path.join(d, "figures")
            os.makedirs(results)
            os.makedirs(figures)
            with open(os.path.join(results, "routing_medium.csv"), "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["algorithm", "avg_nodes_expanded", "avg_ms", "avg_cost", "optimal"])
                w.writerow(["Dijkstra", "10", "1.0", "5.0", "yes"])
            with open(os.path.join(results, "_benchmark_run.json"), "w", encoding="utf-8") as fh:
                json.dump({"files": ["routing_medium.csv"]}, fh)
            for name in ("fig3_hybrid_old.png", "fig4_convergence.png"):
                with open(os.path.join(figures, name), "wb") as fh:
                    fh.write(b"stale")
            make_all(results, figures)
            self.assertFalse(os.path.exists(os.path.join(figures, "fig3_hybrid_old.png")))
            self.assertFalse(os.path.exists(os.path.join(figures, "fig4_convergence.png")))
            self.assertTrue(os.path.isfile(os.path.join(figures, "fig2_routing.png")))

if __name__ == "__main__":
    unittest.main()