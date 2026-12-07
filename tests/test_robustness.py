"""Edge cases, input/output, reproducibility.   python -m unittest discover -s tests -v"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chronos.generator import generate
from chronos.engine import Engine
from chronos.meta import Config
from chronos.io import galaxy_to_dict, galaxy_from_dict, save_galaxy, load_galaxy
from chronos.calibrate import speed_factor


def run(gal, **kw):
    cfg = dict(sa=False, ga=False)
    cfg.update(kw)
    return Engine(gal, Config(**cfg), budget=20, seed=1).run()


class TestEdgeCases(unittest.TestCase):
    def test_tiny_galaxies_do_not_crash(self):
        for n, m, nm in [(1, 0, 0), (1, 0, 3), (2, 1, 3), (3, 3, 0), (5, 8, 4)]:
            rep = run(generate(n, m, nm, seed=1))
            self.assertIn("score", rep)

    def test_no_events(self):
        rep = run(generate(60, 300, 20, seed=2, nevents=0))
        self.assertEqual(rep["events"], 0)

    def test_no_missions(self):
        rep = run(generate(60, 300, 0, seed=3))
        self.assertGreaterEqual(rep["survival"], 0.0)

    def test_disconnected_graph_gives_unroutable_not_crash(self):
        gal = generate(80, 400, 30, seed=4, nevents=0)
        for u, nb in enumerate(gal.graph.adj):          # cut the galaxy in two halves
            for v, e in nb.items():
                if (u < 40) != (v < 40):
                    e.avail = False
        rep = run(gal)
        self.assertGreaterEqual(rep["unscheduled"] + rep["completed"] + rep["failed"], 0)

    def test_score_is_finite_and_survival_in_range(self):
        for sd in (1, 2, 3):
            rep = run(generate(100, 500, 40, seed=sd))
            self.assertTrue(-1e6 < rep["score"] < 1e6)
            self.assertTrue(0.0 <= rep["survival"] <= 1.0)
            self.assertTrue(0.0 <= rep["security"] <= 1.0)


class TestReproducibility(unittest.TestCase):
    def test_same_seed_same_result_without_time_based_stages(self):
        a = run(generate(120, 600, 50, seed=5))
        b = run(generate(120, 600, 50, seed=5))
        for k in ("completed", "failed", "unscheduled", "candidates", "nodes", "survival", "transport_cost"):
            self.assertEqual(a[k], b[k], k)

    def test_different_seed_different_instance(self):
        a = generate(100, 500, 30, seed=1)
        b = generate(100, 500, 30, seed=2)
        self.assertNotEqual([m.o for m in a.missions], [m.o for m in b.missions])


class TestInputOutput(unittest.TestCase):
    def test_roundtrip_preserves_instance(self):
        gal = generate(80, 400, 30, seed=6)
        back = galaxy_from_dict(json.loads(json.dumps(galaxy_to_dict(gal))))
        self.assertEqual(gal.graph.n_edges, back.graph.n_edges)
        self.assertEqual([p.stock for p in gal.planets], [p.stock for p in back.planets])
        self.assertEqual([(m.o, m.d, m.deadline) for m in gal.missions], [(m.o, m.d, m.deadline) for m in back.missions])
        self.assertEqual(len(gal.events), len(back.events))

    def test_roundtrip_preserves_shortest_path_costs(self):
        import random
        from chronos.routing import dijkstra
        from chronos.model import PROFILES
        gal = generate(120, 700, 5, seed=7)
        back = galaxy_from_dict(json.loads(json.dumps(galaxy_to_dict(gal))))
        rng = random.Random(0)
        for _ in range(40):
            s, t = rng.randrange(120), rng.randrange(120)
            a, b = dijkstra(gal.graph, s, t, PROFILES["cargo"]), dijkstra(back.graph, s, t, PROFILES["cargo"])
            self.assertAlmostEqual(a.cost, b.cost, places=9)

    def test_same_file_always_gives_the_same_run(self):
        d = galaxy_to_dict(generate(80, 400, 30, seed=7))
        a, b = run(galaxy_from_dict(json.loads(json.dumps(d)))), run(galaxy_from_dict(json.loads(json.dumps(d))))
        for k in ("completed", "failed", "unscheduled", "nodes", "survival"):
            self.assertEqual(a[k], b[k], k)

    def test_file_save_and_load(self):
        gal = generate(50, 250, 10, seed=8)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "g.json")
            save_galaxy(gal, p)
            self.assertEqual(load_galaxy(p).graph.n_edges, gal.graph.n_edges)

    def test_validation_rejects_bad_input(self):
        good = galaxy_to_dict(generate(30, 120, 5, seed=9))

        def mutated(fn):
            d = json.loads(json.dumps(good))
            fn(d)
            return d

        bad = [
            lambda d: d.update(format="nope"),
            lambda d: d["edges"][0].update(u=10 ** 6),
            lambda d: d["edges"][0].update(rel=1.5),
            lambda d: d["planets"][0].update(prod=[1, 2, 3]),
            lambda d: d["missions"][0].update(d=-1),
            lambda d: d["missions"][0].update(amount=0),
            lambda d: d["crafts"][0].update(cap=0),
            lambda d: d["events"].append(dict(time=1, type="meteor", sev=.5)),
            lambda d: d.update(planets=[]),
            lambda d: d.update(crafts=[]),
            lambda d: d["edges"].append(dict(d["edges"][0])),          # duplicate edge
        ]
        for fn in bad:
            with self.assertRaises((ValueError, KeyError, TypeError)):
                galaxy_from_dict(mutated(fn))


class TestCli(unittest.TestCase):
    def test_main_writes_valid_plan_json(self):
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, os.path.join(ROOT, "main.py"), "--size", "tiny", "--budget", "4",
                                "--out", d], capture_output=True, text=True, cwd=ROOT)
            self.assertEqual(r.returncode, 0, r.stderr)
            with open(os.path.join(d, "plan.json")) as fh:
                plan = json.load(fh)
            for key in ("summary", "meta_decisions", "infrastructure", "predicted_shortages", "missions", "replanning"):
                self.assertIn(key, plan)
            self.assertIn("score", plan["summary"])
            self.assertIn("RE-PLANNING PER EVENT TYPE", r.stdout)

    def test_main_runs_on_exported_input(self):
        with tempfile.TemporaryDirectory() as d:
            g = os.path.join(d, "g.json")
            r1 = subprocess.run([sys.executable, os.path.join(ROOT, "main.py"), "--size", "tiny", "--export", g,
                                 "--export-only"], capture_output=True, text=True, cwd=ROOT)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            r2 = subprocess.run([sys.executable, os.path.join(ROOT, "main.py"), "--input", g, "--budget", "4",
                                 "--out", d], capture_output=True, text=True, cwd=ROOT)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertIn("loaded", r2.stdout)


class TestBudgets(unittest.TestCase):
    def test_memory_budget_degrades_gracefully(self):
        gal = generate(300, 1500, 100, seed=10)
        eng = Engine(gal, Config(mem_budget_mb=1.0), budget=20, seed=10)     # impossibly small
        rep = eng.run()
        self.assertTrue(eng.mem_exceeded)
        self.assertGreater(rep["deferred"], 0)
        self.assertTrue(any("MEMORY BUDGET" in line for line in rep["meta"]))

    def test_time_budget_defers_instead_of_overrunning(self):
        gal = generate(2000, 20000, 1500, seed=11)
        rep = Engine(gal, Config(), budget=1.0, seed=11).run()
        self.assertGreater(rep["deferred"], 0)

    def test_speed_factor_is_positive(self):
        self.assertGreater(speed_factor(repeats=1), 0.0)


if __name__ == "__main__":
    unittest.main()