"""Experimental evaluation. Usage:
    python benchmark.py            # tiny..medium  (a few minutes)
    python benchmark.py --large    # also the Large dataset (several more minutes)
Writes CSV files + PNG plots into ./results and prints Markdown tables for the README."""
import argparse
import csv
import os
import random
import statistics as stats
import time

from nexus.generator import generate, SIZES
from nexus.engine import Engine
from nexus.meta import Config
from nexus.model import PROFILES, NR
from nexus.routing import astar, dijkstra, pareto_routes
from nexus.flow import allocate
from nexus.infra import select_infrastructure
from nexus.stats import Stats

OUT = "results"


def table(title, header, rows):
    os.makedirs(OUT, exist_ok=True)
    name = title.lower().replace(" ", "_").replace("/", "_")
    with open(f"{OUT}/{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"\n### {title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(f"{x:,.2f}" if isinstance(x, float) else str(x) for x in r) + " |")
    return rows


def exp_scalability(sizes, budget):
    rows = []
    for name in sizes:
        n, m, nm = SIZES[name]
        gal = generate(n, m, nm, seed=1)
        rep = Engine(gal, Config(), budget=budget[name], seed=1).run()
        rows.append((name, n, m, nm, rep["total_time"], rep["score"], rep["survival"] * 100,
                     rep["completed"], rep["failed"], rep["states"], rep["naive_states"],
                     rep["reduction_pct"], rep["avg_replan_ms"]))
    return table("Scalability", ["dataset", "planets", "routes", "missions", "time_s", "score", "survival_%",
                                 "completed", "failed", "states", "naive_states", "reduction_%",
                                 "avg_replan_ms"], rows)


def exp_routing(name, queries=100):
    n, m, nm = SIZES[name]
    g = generate(n, m, nm, seed=2).graph
    rng = random.Random(0)
    pairs = [(rng.randrange(n), rng.randrange(n)) for _ in range(queries)]
    rows = []
    for algo, fn in (("Dijkstra", dijkstra), ("A*", astar)):
        st, t0 = Stats(), time.perf_counter()
        costs = [fn(g, s, t, PROFILES["cargo"], st).cost for s, t in pairs]
        rows.append((algo, st.nodes / queries, 1000 * (time.perf_counter() - t0) / queries, sum(costs) / queries))
    st, t0, k = Stats(), time.perf_counter(), 0
    for s, t in pairs[:30]:
        k += len(pareto_routes(g, s, t, PROFILES["emergency"], st=st))
    rows.append(("Pareto (eps-bounded)", st.nodes / 30, 1000 * (time.perf_counter() - t0) / 30,
                 f"{k/30:.1f} routes/query"))
    return table(f"Routing {name}", ["algorithm", "avg_nodes_expanded", "avg_ms", "avg_cost"], rows)


def exp_hybrid(name, ncraft, seeds=(1, 2, 3), budget=20):
    n, m, nm = SIZES[name]
    variants = [("greedy", Config(sa=False, repair=False)), ("greedy+SA", Config(sa=True, repair=False)),
                ("greedy+SA+repair (hybrid)", Config())]
    rows = []
    for label, cfg in variants:
        vals, scores, times, states = [], [], [], []
        for sd in seeds:
            gal = generate(n, m, nm, seed=sd, ncraft=ncraft)
            rep = Engine(gal, cfg, budget=budget, seed=sd).run()
            vals.append(rep["v_final"]); scores.append(rep["score"]); times.append(rep["total_time"])
            states.append(rep["states"])
        rows.append((label, stats.mean(vals), stats.mean(scores), stats.mean(times), stats.mean(states)))
    return table(f"Hybrid ablation {name} ({ncraft} crafts)",
                 ["variant", "schedule_value", "civ_score", "time_s", "states"], rows)


def exp_replan(name, budget=30):
    n, m, nm = SIZES[name]
    rows = []
    for label, cfg in (("incremental (index + local repair)", Config(sa=False)),
                       ("full re-plan (naive)", Config(sa=False, incremental=False))):
        gal = generate(n, m, nm, seed=1)
        rep = Engine(gal, cfg, budget=budget, seed=1).run()
        rows.append((label, rep["avg_replan_ms"], rep["total_time"], rep["score"], rep["completed"]))
    return table(f"Replanning {name}", ["strategy", "avg_replan_ms", "total_time_s", "score", "completed"], rows)


def exp_knapsack(sizes=(100, 1000, 10000)):
    rows = []
    for n in sizes:
        gal = generate(n, n * 5, 10, seed=3)
        for mode in ("greedy", "dp"):
            st, t0 = Stats(), time.perf_counter()
            r = select_infrastructure(gal.facilities, gal.budget, 120, Config(knap=mode), st)
            rows.append((n, mode, r["value"], r["ub"], r["gap"] * 100, 1000 * (time.perf_counter() - t0), st.dp_cells))
    return table("Knapsack DP vs greedy", ["planets", "mode", "value", "LP_bound", "gap_%", "time_ms", "dp_cells"], rows)


def exp_flow_pruning(name="medium"):
    n, m, nm = SIZES[name]
    gal = generate(n, m, nm, seed=1)
    rows = []
    for K in (1, 2, 4, 6, 12, 30):
        st, t0, shipped = Stats(), time.perf_counter(), 0
        want = 0
        for r in range(NR):
            ships = allocate(gal.graph, gal.planets, r, 30, K, PROFILES["cargo"], st, max_deficits=300)
            shipped += sum(s[3] for s in ships)
        rows.append((K, shipped, 1000 * (time.perf_counter() - t0), st.nodes, st.arcs_used))
    return table(f"Flow pruning {name}", ["K_suppliers_per_deficit", "units_shipped", "time_ms", "nodes", "arcs"], rows)


def plots():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not installed: plots skipped, pip install matplotlib)")
        return
    with open(f"{OUT}/scalability.csv") as f:
        rd = list(csv.DictReader(f))
    xs = [int(r["planets"]) for r in rd]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].loglog(xs, [float(r["time_s"]) for r in rd], "o-")
    ax[0].set_xlabel("planets"); ax[0].set_ylabel("time (s)"); ax[0].set_title("Runtime scaling")
    ax[1].loglog(xs, [float(r["states"].replace(",", "")) for r in rd], "o-", label="explored")
    ax[1].loglog(xs, [float(r["naive_states"].replace(",", "")) for r in rd], "s--", label="naive estimate")
    ax[1].legend(); ax[1].set_xlabel("planets"); ax[1].set_title("Search space")
    plt.tight_layout(); plt.savefig(f"{OUT}/scalability.png", dpi=130)
    print(f"\nplot saved: {OUT}/scalability.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--large", action="store_true")
    a = ap.parse_args()
    sizes = ["tiny", "small", "medium"] + (["large"] if a.large else [])
    exp_scalability(sizes, dict(tiny=5, small=10, medium=20, large=60))
    exp_routing("medium")
    exp_knapsack()
    exp_flow_pruning()
    exp_hybrid("small", ncraft=8)
    exp_hybrid("medium", ncraft=120)
    exp_replan("small")
    exp_replan("medium")
    plots()