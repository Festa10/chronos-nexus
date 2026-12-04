"""Run:  python -m unittest discover -s tests -v   (from the project root)"""
import itertools
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nexus.generator import generate
from nexus.routing import astar, dijkstra, pareto_routes
from nexus.model import PROFILES
from nexus.flow import MCMF
from nexus.infra import knapsack_dp
from nexus.engine import Engine
from nexus.meta import Config


class TestRouting(unittest.TestCase):
    def test_astar_equals_dijkstra(self):
        gal = generate(300, 1500, 10, seed=3)
        g, rng = gal.graph, random.Random(0)
        for prof in PROFILES.values():
            for _ in range(40):
                s, t = rng.randrange(300), rng.randrange(300)
                a, d = astar(g, s, t, prof), dijkstra(g, s, t, prof)
                self.assertAlmostEqual(a.cost, d.cost, places=6)

    def test_pareto_set_is_nondominated(self):
        gal = generate(300, 1500, 10, seed=4)
        g = gal.graph
        for s, t in [(0, 200), (5, 150), (17, 280)]:
            rs = pareto_routes(g, s, t, PROFILES["emergency"])
            vecs = [(r.time, r.fuel, r.rterm) for r in rs]
            for a, b in itertools.permutations(range(len(vecs)), 2):
                if rs[a] is not rs[b]:
                    dom = all(x <= y + 1e-9 for x, y in zip(vecs[a], vecs[b])) and vecs[a] != vecs[b]
                    # the A* reference may be dominated by a Pareto label; others must not be
                    if a != 0 and b != 0:
                        self.assertFalse(dom)


class TestFlow(unittest.TestCase):
    def test_mcmf_small(self):
        # 2 suppliers (cap 5, 5) -> 2 consumers (need 4, 4); costs favour a unique optimum
        n = MCMF(6)
        S, T = 0, 5
        n.add(S, 1, 5, 0); n.add(S, 2, 5, 0)
        n.add(1, 3, 5, 1); n.add(1, 4, 5, 4)
        n.add(2, 3, 5, 3); n.add(2, 4, 5, 1)
        n.add(3, T, 4, 0); n.add(4, T, 4, 0)
        flow, cost = n.run(S, T, 8)
        self.assertEqual(flow, 8)
        self.assertAlmostEqual(cost, 4 * 1 + 4 * 1)


class TestKnapsack(unittest.TestCase):
    def test_dp_matches_bruteforce(self):
        rng = random.Random(1)
        for _ in range(30):
            n = 12
            w = [rng.randint(1, 20) for _ in range(n)]
            v = [rng.uniform(1, 50) for _ in range(n)]
            B = 40
            best = max(sum(v[i] for i in range(n) if m >> i & 1)
                       for m in range(1 << n) if sum(w[i] for i in range(n) if m >> i & 1) <= B)
            got, idx, _ = knapsack_dp(w, v, B)
            self.assertAlmostEqual(best, got, places=6)
            self.assertLessEqual(sum(w[i] for i in idx), B)


class TestDynamic(unittest.TestCase):
    def test_no_active_mission_uses_failed_edge(self):
        gal = generate(200, 1000, 60, seed=5)
        eng = Engine(gal, Config(), budget=5, seed=5)
        eng.run()
        for mid, m in eng.sched.M.items():
            if m.status == "planned" and eng.sched.route.get(mid) is not None:
                self.assertTrue(all(e.avail for e in eng.sched.route[mid].edges))

    def test_capacity_and_capability_constraints(self):
        gal = generate(200, 1000, 60, seed=6)
        eng = Engine(gal, Config(), budget=5, seed=6)
        eng.run()
        sc = eng.sched
        for cid, seq in sc.seq.items():
            c = sc.C[cid]
            for mid in seq:
                m, r = sc.M[mid], sc.route[mid]
                self.assertTrue(c.fuel_cap >= r.fuel)
                self.assertTrue(m.need is None or m.need in c.caps)
                self.assertTrue(c.alive)

    def test_incremental_beats_full_replan(self):
        gal1, gal2 = generate(300, 1500, 100, seed=7), generate(300, 1500, 100, seed=7)
        a = Engine(gal1, Config(sa=False), budget=5, seed=7).run()
        b = Engine(gal2, Config(sa=False, incremental=False), budget=5, seed=7).run()
        self.assertLess(a["avg_replan_ms"], b["avg_replan_ms"])


if __name__ == "__main__":
    unittest.main()