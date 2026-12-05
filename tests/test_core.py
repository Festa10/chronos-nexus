"""Run:  python -m unittest discover -s tests -v   (from the project root)"""
import itertools
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chronos.generator import generate
from chronos.routing import astar, dijkstra, bidirectional, pareto_routes, nearest_targets
from chronos.model import PROFILES
from chronos.flow import MCMF
from chronos.infra import knapsack_dp, knapsack_bb
from chronos.model import Edge, Graph, RISKSCALE
from chronos.engine import Engine
from chronos.meta import Config
from chronos.stats import Stats


class TestRouting(unittest.TestCase):
    def test_astar_equals_dijkstra(self):
        gal = generate(300, 1500, 10, seed=3)
        g, rng = gal.graph, random.Random(0)
        for prof in PROFILES.values():
            for _ in range(40):
                s, t = rng.randrange(300), rng.randrange(300)
                a, d = astar(g, s, t, prof), dijkstra(g, s, t, prof)
                self.assertAlmostEqual(a.cost, d.cost, places=6)

    def test_bidirectional_equals_dijkstra(self):
        gal = generate(300, 1500, 10, seed=8)
        g, rng = gal.graph, random.Random(1)
        for prof in PROFILES.values():
            for _ in range(40):
                s, t = rng.randrange(300), rng.randrange(300)
                a, d = bidirectional(g, s, t, prof), dijkstra(g, s, t, prof)
                self.assertAlmostEqual(a.cost, d.cost, places=6)
                self.assertEqual(a.path[0], s)
                self.assertEqual(a.path[-1], t)

    def test_alt_astar_is_exact(self):
        gal = generate(600, 3000, 10, seed=13)
        g, rng = gal.graph, random.Random(2)
        w = PROFILES["cargo"]
        g.build_alt(w, 6)
        for _ in range(60):
            s, t = rng.randrange(600), rng.randrange(600)
            self.assertAlmostEqual(astar(g, s, t, w).cost, dijkstra(g, s, t, w).cost, places=6)
        # events only worsen edges -> the bound must stay admissible
        for u in range(0, 600, 7):
            for v, e in list(g.adj[u].items())[:1]:
                e.avail = False
        for _ in range(60):
            s, t = rng.randrange(600), rng.randrange(600)
            a, d = astar(g, s, t, w), dijkstra(g, s, t, w)
            self.assertEqual(a is None, d is None)
            if a:
                self.assertAlmostEqual(a.cost, d.cost, places=6)

    def test_incremental_hmin_equals_rescan(self):
        gal = generate(200, 1000, 10, seed=9)
        g = gal.graph
        w = PROFILES["cargo"]
        h0 = g.hmin(w)
        g.connect(0, 150, Edge(0, 150, 1.0, 0.5, 0.01, 0.0, 0.1, 0.0, 500.0, 1.0))
        inc = g.hmin(w)
        g._h.clear()
        self.assertAlmostEqual(inc, g.hmin(w))
        self.assertLessEqual(inc, h0)

    def test_nearest_targets_bottleneck(self):
        gal = generate(300, 1500, 10, seed=10)
        g = gal.graph
        w = PROFILES["cargo"]
        targets = set(range(100, 140))
        for src in (0, 7, 33):
            for node, cost, bn in nearest_targets(g, src, lambda v: v in targets, 5, w):
                r = dijkstra(g, src, node, w)
                self.assertAlmostEqual(cost, r.cost, places=6)
                self.assertAlmostEqual(bn, min(e.cap for e in r.edges), places=6)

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
    def test_shipments_respect_supply_and_bottleneck(self):
        from chronos.flow import allocate
        gal = generate(300, 1500, 10, seed=12)
        for r in range(7):
            for sp, dst, res, amt, dl in allocate(gal.graph, gal.planets, r, 30, 6, PROFILES["cargo"], Stats(),
                                                  max_deficits=50):
                self.assertGreater(amt, 0)
                route = dijkstra(gal.graph, sp, dst, PROFILES["cargo"])
                self.assertLessEqual(amt, min(e.cap for e in route.edges) * 30 + 1e-6)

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


class TestBranchAndBound(unittest.TestCase):
    def test_bb_matches_bruteforce(self):
        rng = random.Random(2)
        for _ in range(25):
            n = 13
            c = [rng.randint(1, 20) for _ in range(n)]
            v = [rng.uniform(1, 40) for _ in range(n)]
            items = sorted([(v[i] / c[i], v[i], float(c[i]), i) for i in range(n)], key=lambda x: -x[0])
            B = 45
            best = max(sum(v[i] for i in range(n) if m >> i & 1)
                       for m in range(1 << n) if sum(c[i] for i in range(n) if m >> i & 1) <= B)
            got, sel, nodes, exact = knapsack_bb(items, float(B))
            self.assertTrue(exact)
            self.assertAlmostEqual(best, got, places=6)
            self.assertLessEqual(sum(x[2] for x in sel), B)


class TestScheduling(unittest.TestCase):
    def _eng(self, seed, **kw):
        gal = generate(150, 800, 80, seed=seed, ncraft=10)
        eng = Engine(gal, Config(**kw), budget=3, seed=seed)
        return eng

    def test_ga_and_sa_never_worse_than_greedy(self):
        for seed in (1, 2, 3):
            rep = self._eng(seed, ga=True, sa=True, repair=True).run()
            self.assertGreaterEqual(rep["v_ga"], rep["v_greedy"] - 1e-6)
            self.assertGreaterEqual(rep["v_sa"], rep["v_ga"] - 1e-6)

    def test_sequences_are_consistent_after_ga(self):
        eng = self._eng(4, ga=True, sa=False)
        eng.run()
        sc = eng.sched
        seen = set()
        for cid, seq in sc.seq.items():
            for mid in seq:
                self.assertNotIn(mid, seen)          # a mission is on at most one craft
                seen.add(mid)
                self.assertEqual(sc.owner[mid], cid)

    def test_refuel_feasibility(self):
        eng = self._eng(5)
        eng.run()
        sc = eng.sched
        for cid, seq in sc.seq.items():
            for mid in seq:
                self.assertLessEqual(sc.route[mid].maxleg, sc.C[cid].fuel_cap + 1e-9)

    def test_route_capacity_is_hard_for_supply(self):
        gal = generate(300, 1500, 100, seed=11)
        rep = Engine(gal, Config(sa=False, ga=False), budget=5, seed=11).run()
        self.assertEqual(rep["edge_overloaded"], 0)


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