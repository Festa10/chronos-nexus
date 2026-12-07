"""Experimental evaluation.

    python benchmark.py                 # everything up to Medium (~15 min)
    python benchmark.py --quick         # fewer seeds / smaller instances (~4 min)
    python benchmark.py --large         # also the Large dataset
    python benchmark.py --only worst    # one experiment: scal route alt engine knap flow hybrid prune events worst

Every experiment prints a Markdown table and writes results/<name>.csv (+ PNG plots if matplotlib exists)."""
import argparse
import csv
import json
import os
import random
import statistics as st_
import time
import tracemalloc

from chronos.generator import generate, SIZES
from chronos.engine import Engine
from chronos.meta import Config
from chronos.model import PROFILES, NR, Graph, Edge
from chronos.routing import astar, dijkstra, bidirectional, pareto_routes
from chronos.flow import allocate
from chronos.infra import select_infrastructure, knapsack_bb, knapsack_dp
from chronos.memory import peak_memory_mb
from chronos.stats import Stats

OUT = "results"
QUICK = False
SCALE = 1.0
RUN_FILES = []


def B(seconds):
    return seconds * SCALE


def table(title, header, rows):
    os.makedirs(OUT, exist_ok=True)
    name = "".join(ch if ch.isalnum() else "_" for ch in title.lower()).strip("_")
    csv_path = f"{OUT}/{name}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    RUN_FILES.append(os.path.basename(csv_path))
    print(f"\n### {title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(f"{x:,.2f}" if isinstance(x, float) else str(x) for x in r) + " |")
    return rows


def ms(fn):
    t = time.perf_counter()
    out = fn()
    return out, 1000 * (time.perf_counter() - t)


def mean_std(xs):
    return f"{st_.mean(xs):,.1f} ± {st_.pstdev(xs):,.1f}" if len(xs) > 1 else f"{xs[0]:,.1f}"


# ----------------------------------------------------------------- scalability
def exp_scalability(sizes, budget):
    rows = []
    for name in sizes:
        n, m, nm = SIZES[name]
        gal = generate(n, m, nm, seed=1)
        rep = Engine(gal, Config(), budget=B(budget[name]), seed=1).run()
        pk = peak_memory_mb()
        rows.append((name, n, m, nm, rep["total_time"], rep["score"], rep["survival"] * 100, rep["completed"],
                     rep["failed"], rep["states"], rep["naive_states"], rep["reduction_pct"],
                     rep["avg_replan_ms"], round(pk, 0) if pk else "n/a"))
    return table("Scalability", ["dataset", "planets", "routes", "missions", "time_s", "score", "survival_%",
                                 "completed", "failed", "states", "naive_states", "reduction_%",
                                 "avg_replan_ms", "peak_MB"], rows)


# --------------------------------------------------------------------- routing
def exp_routing(name, queries=100):
    n, m, nm = SIZES[name]
    g = generate(n, m, nm, seed=2).graph
    rng = random.Random(0)
    pairs = [(rng.randrange(n), rng.randrange(n)) for _ in range(queries)]
    rows, ref = [], None
    for algo, fn in (("Dijkstra", dijkstra), ("Bidirectional Dijkstra", bidirectional), ("A*", astar)):
        st, t0 = Stats(), time.perf_counter()
        costs = [fn(g, s, t, PROFILES["cargo"], st).cost for s, t in pairs]
        ref = ref or costs
        ok = all(abs(a - b) < 1e-6 for a, b in zip(costs, ref))
        rows.append((algo, st.nodes / queries, 1000 * (time.perf_counter() - t0) / queries,
                     sum(costs) / queries, "yes" if ok else "NO"))
    st, t0, k = Stats(), time.perf_counter(), 0
    for s, t in pairs[:30]:
        k += len(pareto_routes(g, s, t, PROFILES["emergency"], st=st))
    rows.append(("Pareto (eps-bounded)", st.nodes / 30, 1000 * (time.perf_counter() - t0) / 30,
                 f"{k/30:.1f} routes/query", "-"))
    return table(f"Routing {name}", ["algorithm", "avg_nodes_expanded", "avg_ms", "avg_cost", "optimal"], rows)


# ------------------------------------------------------------------ ALT landmarks
def exp_alt(n=10000, queries=60):
    gal = generate(n, n * 10, 10, seed=1)
    g = gal.graph
    rng = random.Random(0)
    pairs = [(rng.randrange(n), rng.randrange(n)) for _ in range(queries)]
    w = PROFILES["cargo"]
    rows, ref = [], None
    runs = [("Dijkstra", dijkstra, 0.0), ("Bidirectional Dijkstra", bidirectional, 0.0), ("A* (Euclidean)", astar, 0.0)]
    _, t_pre = ms(lambda: g.build_alt(w, 8))
    g_alt = g.alt.pop(w)
    for algo, fn, pre in runs:
        stt, t0 = Stats(), time.perf_counter()
        costs = [fn(g, s, t, w, stt).cost for s, t in pairs]
        ref = ref or costs
        rows.append((algo, stt.nodes / queries, 1000 * (time.perf_counter() - t0) / queries, pre,
                     "yes" if all(abs(a - b) < 1e-6 for a, b in zip(costs, ref)) else "NO"))
    g.alt[w] = g_alt
    stt, t0 = Stats(), time.perf_counter()
    costs = [astar(g, s, t, w, stt).cost for s, t in pairs]
    rows.append(("A* + ALT", stt.nodes / queries, 1000 * (time.perf_counter() - t0) / queries, t_pre,
                 "yes" if all(abs(a - b) < 1e-6 for a, b in zip(costs, ref)) else "NO"))
    return table("ALT landmarks", ["algorithm", "avg_nodes_expanded", "avg_ms", "preprocessing_ms", "optimal"], rows)


# ------------------------------------------------- routing inside the full engine
def exp_engine_routing(name="large"):
    n, m, nm = SIZES[name]
    rows = []
    for lab, kw in (("A* + ALT (default)", dict(route="astar", alt=True)), ("A* (Euclidean)", dict(route="astar", alt=False)),
                    ("Bidirectional Dijkstra", dict(route="bidir", alt=False)),
                    ("Dijkstra", dict(route="dijkstra", alt=False))):
        gal = generate(n, m, nm, seed=1)
        rep = Engine(gal, Config(sa=False, ga=False, repair=False, **kw), budget=B(1000), seed=1).run()
        rows.append((lab, rep["phase_time"]["schedule"], rep["phase_time"].get("alt_preprocessing", 0.0),
                     rep["total_time"], rep["nodes"], rep["completed"], rep["score"]))
    return table(f"Engine routing {name}", ["algorithm", "schedule_s", "alt_preprocessing_s", "total_s", "nodes",
                                            "completed", "score"], rows)


# ------------------------------------------------------------------- knapsack
def exp_knapsack(sizes):
    rows = []
    for n in sizes:
        gal = generate(n, n * 5, 10, seed=3)
        modes = [("greedy", dict(knap="greedy")), ("DP pruned (default)", dict(knap="dp")),
                 ("DP full (no pruning)", dict(knap="dp", knap_factor=1e18, knap_items=10 ** 9))]
        if n <= 100:
            modes.append(("Branch&Bound exact", dict(knap="bb")))
        for lab, kw in modes:
            if lab.startswith("DP full") and n > 1000:
                continue
            stt = Stats()
            r, t = ms(lambda: select_infrastructure(gal.facilities, gal.budget, 120, Config(**kw), stt))
            rows.append((n, lab, r["value"], r["ub"], r["gap"] * 100, t, r["kept"], stt.dp_cells))
    return table("Knapsack pruning", ["planets", "method", "value", "LP_bound", "gap_%", "time_ms", "items_kept",
                                      "cells_or_nodes"], rows)


# ------------------------------------------------------------------------ flow
def exp_flow_pruning(name="medium"):
    n, m, nm = SIZES[name]
    gal = generate(n, m, nm, seed=1)
    rows = []
    for K in (1, 2, 4, 6, 12, 30):
        stt, t0, shipped = Stats(), time.perf_counter(), 0
        for r in range(NR):
            shipped += sum(s[3] for s in allocate(gal.graph, gal.planets, r, 30, K, PROFILES["cargo"], stt,
                                                  max_deficits=300))
        rows.append((K, shipped, 1000 * (time.perf_counter() - t0), stt.nodes, stt.arcs_used))
    return table(f"Flow pruning {name}", ["K_suppliers_per_deficit", "units_shipped", "time_ms", "nodes", "arcs"], rows)


# ---------------------------------------------------------------------- hybrid
VARIANTS = [("greedy", dict(ga=False, sa=False, repair=False)),
            ("greedy+GA", dict(ga=True, sa=False, repair=False)),
            ("greedy+SA", dict(ga=False, sa=True, repair=False)),
            ("greedy+GA+SA+repair (hybrid)", dict(ga=True, sa=True, repair=True))]


def exp_hybrid(name, ncraft, seeds, budget):
    n, m, nm = SIZES[name]
    rows, traces = [], []
    for label, kw in VARIANTS:
        planned, expected, qual, times, states = [], [], [], [], []
        for sd in seeds:
            gal = generate(n, m, nm, seed=sd, ncraft=ncraft)
            rep = Engine(gal, Config(**kw), budget=B(budget), seed=sd).run()
            planned.append(rep["v_final"]); expected.append(rep["expected_value"])
            qual.append(rep["score_quality"]); times.append(rep["total_time"]); states.append(rep["states"])
            if sd == seeds[0]:
                for algo in ("ga", "sa"):
                    for (t, it, v) in rep["traces"][algo]:
                        traces.append((name, label, algo, t, it, v))
        gal = generate(n, m, nm, seed=seeds[0], ncraft=ncraft)
        tracemalloc.start()
        Engine(gal, Config(**kw), budget=B(budget), seed=seeds[0]).run()
        peak = tracemalloc.get_traced_memory()[1] / 1e6
        tracemalloc.stop()
        rows.append((label, mean_std(planned), mean_std(expected), mean_std(qual), st_.mean(times),
                     st_.mean(states), peak))
    table(f"Hybrid ablation {name} {ncraft} crafts {len(seeds)} seeds",
          ["variant", "planned_value", "expected_value", "quality_score(no time penalty)", "time_s", "states",
           "peak_MB(tracemalloc)"], rows)
    convergence_path = f"{OUT}/convergence_{name}.csv"
    with open(convergence_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance", "variant", "algo", "time_s", "iteration", "value"])
        w.writerows(traces)
    RUN_FILES.append(os.path.basename(convergence_path))
    return traces


# ----------------------------------------------------------------- pruning
def exp_pruning(name="medium"):
    n, m, nm = SIZES[name]
    g = generate(n, m, nm, seed=2).graph
    rng = random.Random(1)
    pairs = [(rng.randrange(n), rng.randrange(n)) for _ in range(20)]
    w = PROFILES["emergency"]
    rows = []
    for lab, kw in (("dominance only", dict(beam=10 ** 9, slack=1e12)),
                    ("+ beam 5", dict(beam=5, slack=1e12)),
                    ("+ bound 1.5xA*", dict(beam=10 ** 9, slack=1.5)),
                    ("beam + bound (ours)", dict(beam=5, slack=1.5))):
        stt, t0, routes, safest, fastest = Stats(), time.perf_counter(), 0, [], []
        for s, t in pairs:
            rs = pareto_routes(g, s, t, w, maxpops=20000, st=stt, **kw)
            routes += len(rs)
            safest.append(min(r.rterm for r in rs)); fastest.append(min(r.ptime for r in rs))
        rows.append((lab, stt.labels / 20, 1000 * (time.perf_counter() - t0) / 20, routes / 20,
                     st_.mean(safest), st_.mean(fastest)))
    table(f"Pareto pruning {name}", ["variant", "avg_labels", "avg_ms", "routes_found", "avg_min_risk_term",
                                     "avg_min_time"], rows)

    rows = []
    n2, m2, nm2 = SIZES["small" if QUICK else "medium"]
    for lab, kw in (("EDF neighbourhood (ours)", dict(edf=True)), ("all positions", dict(edf=False))):
        gal = generate(n2, m2, nm2, seed=1, ncraft=max(10, nm2 // 4))
        rep = Engine(gal, Config(sa=False, ga=False, **kw), budget=B(60), seed=1).run()
        rows.append((lab, rep["candidates"], rep["v_final"], rep["expected_value"], rep["total_time"],
                     rep["avg_replan_ms"]))
    table("Insertion position pruning", ["positions", "candidates_evaluated", "planned_value", "expected_value",
                                         "time_s", "avg_replan_ms"], rows)

    rows = []
    for K in (1, 3, 6, 12):
        gal = generate(n2, m2, nm2, seed=1, ncraft=max(10, nm2 // 4))
        rep = Engine(gal, Config(sa=False, ga=False, K=K), budget=B(60), seed=1).run()
        rows.append((K, rep["candidates"], rep["v_final"], rep["total_time"]))
    table("Candidate crafts per mission K", ["K", "candidates_evaluated", "planned_value", "time_s"], rows)


# --------------------------------------------------------------------- events
def exp_events(name):
    n, m, nm = SIZES[name]
    gal = generate(n, m, nm, seed=1, nevents=max(120, nm // 2))
    rep = Engine(gal, Config(sa=False, ga=False), budget=B(60), seed=1).run()
    rows = [(k, v["count"], v["avg_ms"], v["max_ms"], v["avg_affected"]) for k, v in rep["event_table"].items()]
    return table(f"Events by type {name}", ["event_type", "count", "avg_replan_ms", "max_ms", "avg_affected_objects"], rows)


# ------------------------------------------------------------------ worst case
def grid_maze(k):
    """k x k unit grid with a wall at column k/2 that has ONE gap at the top: start bottom-left,
    target bottom-right. The straight-line heuristic is maximally misleading."""
    g = Graph()
    ids = {}
    for y in range(k):
        for x in range(k):
            ids[(x, y)] = g.add_node(float(x), float(y))
    wall = k // 2

    def link(a, b):
        g.connect(ids[a], ids[b], Edge(ids[a], ids[b], 1.0, 1.0, .15, .01, 1.0, 0.0, 500.0, 1.0))

    for y in range(k):
        for x in range(k):
            for dx, dy in ((1, 0), (0, 1)):
                nx, ny = x + dx, y + dy
                if nx < k and ny < k:
                    if dx == 1 and x == wall - 1 and y < k - 1:
                        continue
                    link((x, y), (nx, ny))
    return g, ids[(0, 0)], ids[(k - 1, 0)]


def diamond_chain(k, rng):
    """k diamonds in series, each with a fast/risky/fuel-hungry arm and a slow/safe/cheap arm:
    2^k incomparable combinations -> the exact Pareto front is exponential."""
    g = Graph()
    j = [g.add_node(10.0 * i, 0.0) for i in range(k + 1)]
    for i in range(k):
        a, b = g.add_node(10.0 * i + 5, 2.0), g.add_node(10.0 * i + 5, -2.0)
        for mid, (t, f, r) in ((a, (1 + rng.random(), 4 + rng.random() * 2, .15 + .05 * rng.random())),
                               (b, (4 + rng.random() * 2, 1 + rng.random(), .01 + .02 * rng.random()))):
            for u, v in ((j[i], mid), (mid, j[i + 1])):
                d0 = ((g.xs[u] - g.xs[v]) ** 2 + (g.ys[u] - g.ys[v]) ** 2) ** .5
                g.connect(u, v, Edge(u, v, d0, d0, t / 2, .05, f / 2, r / 2, 500.0, 1.0))
    return g, j[0], j[-1]


def exp_worst_case():
    rows = []
    for k in ((20, 40, 80) if QUICK else (20, 40, 80, 160)):
        g, s, t = grid_maze(k)
        for lab, fn in (("Dijkstra", dijkstra), ("Bidirectional", bidirectional), ("A*", astar)):
            stt = Stats()
            r, tm = ms(lambda: fn(g, s, t, PROFILES["cargo"], stt))
            rows.append((f"maze {k}x{k} ({k*k} nodes)", lab, stt.nodes, tm, r.cost))
    table("Worst case A star on a maze", ["instance", "algorithm", "nodes_expanded", "ms", "cost"], rows)

    rows = []
    rng = random.Random(5)
    for k in ((4, 6, 8, 10) if QUICK else (4, 6, 8, 10, 12)):
        g, s, t = diamond_chain(k, rng)
        w = PROFILES["emergency"]
        s1, s2 = Stats(), Stats()
        ex, t1 = ms(lambda: pareto_routes(g, s, t, w, beam=10 ** 9, slack=1e12, maxpops=3_000_000, st=s1))
        ours, t2 = ms(lambda: pareto_routes(g, s, t, w, beam=5, slack=1.5, maxpops=3_000_000, st=s2))
        rows.append((k, 2 ** k, len(ex) - 1, s1.labels, t1, len(ours) - 1, s2.labels, t2))
    table("Worst case Pareto front growth", ["diamonds", "2^k combos", "exact_front_size", "exact_labels",
                                             "exact_ms", "ours_front_size", "ours_labels", "ours_ms"], rows)

    rows = []
    rng = random.Random(3)
    for n in (14, 18, 22, 26):
        c = [2 * rng.randint(50, 500) for _ in range(n)]
        budget = sum(c) // 4 * 2 + 1
        items = sorted([(1.0, float(x), float(x), i) for i, x in enumerate(c)], key=lambda x: -x[2])
        (best, _, nodes, exact), t_bb = ms(lambda: knapsack_bb(items, float(budget), node_limit=1_500_000))
        scale = max(1, budget // 1000)
        (v, _, cells), t_dp = ms(lambda: knapsack_dp([max(1, round(x / scale)) for x in c], [float(x) for x in c],
                                                      budget // scale))
        rows.append((n, nodes, "yes" if exact else "NO (node limit hit)", t_bb, cells, t_dp))
    table("Worst case Branch and Bound subset sum", ["items", "B&B_nodes", "proved_optimal", "B&B_ms", "DP_cells",
                                                     "DP_ms"], rows)

    rows = []
    nm = 200 if QUICK else 500
    for lab, hot in (("uniform missions", False), ("HOTSPOT: all missions on one route", True)):
        for strat, cfg in (("incremental", Config(sa=False, ga=False)),
                           ("full re-plan", Config(sa=False, ga=False, incremental=False))):
            gal = generate(500, 3000, nm, seed=4, ncraft=nm // 4, nevents=40)
            if hot:
                a, b = gal.missions[0].o, gal.missions[0].d
                for m_ in gal.missions:
                    m_.o, m_.d = a, b
                for ev in gal.events:
                    ev.type = "route_blocked"
            rep = Engine(gal, cfg, budget=B(60), seed=4).run()
            rows.append((lab, strat, rep["avg_replan_ms"], rep["total_time"], rep["completed"]))
    table("Worst case re-planning hotspot", ["instance", "strategy", "avg_replan_ms", "total_time_s", "completed"], rows)


# ------------------------------------------------------------------------ plots
def plots():
    try:
        import plots as P
    except ImportError as e:
        print("\n(matplotlib not installed: figures skipped; run  pip install matplotlib  then  python plots.py)", e)
        return
    P.make_all(OUT, "figures")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--large", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    QUICK = a.quick
    RUN_FILES.clear()
    os.makedirs(OUT, exist_ok=True)
    from chronos.calibrate import speed_factor
    SCALE = max(1.0, speed_factor())
    print(f"machine speed factor {SCALE:.2f} (1.0 = reference machine): all time budgets are multiplied by it")
    want = lambda k: not a.only or a.only == k
    sizes = ["tiny", "small"] + ([] if QUICK else ["medium"]) + (["large"] if a.large else [])
    seeds = (1, 2, 3) if QUICK else (1, 2, 3, 4, 5)
    if want("scal"):
        exp_scalability(sizes, dict(tiny=5, small=10, medium=20, large=60))
    if want("route"):
        exp_routing("small" if QUICK else "medium")
    if a.only == "engine":
        exp_engine_routing("small" if QUICK else "large")
    if want("alt"):
        exp_alt(3000 if QUICK else 10000)
    if want("knap"):
        exp_knapsack((100, 1000) if QUICK else (30, 100, 1000, 10000))
    if want("flow"):
        exp_flow_pruning("small" if QUICK else "medium")
    if want("hybrid"):
        exp_hybrid("small", 8, seeds, 10)
        if not QUICK:
            exp_hybrid("medium", 120, seeds[:3], 30)
    if want("prune"):
        exp_pruning("small" if QUICK else "medium")
    if want("events"):
        exp_events("small" if QUICK else "medium")
    if want("worst"):
        exp_worst_case()
    with open(os.path.join(OUT, "_benchmark_run.json"), "w", encoding="utf-8") as fh:
        json.dump({"files": sorted(set(RUN_FILES))}, fh, indent=2)
    print(f"\nPlot input manifest: {len(set(RUN_FILES))} CSV files from this benchmark run")
    plots()