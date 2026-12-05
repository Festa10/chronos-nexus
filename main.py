"""Usage:  python main.py --size small
          python main.py --n 2000 --m 20000 --missions 800 --budget 30 --trace-mem"""
import argparse
import json
import os
import time
import tracemalloc

from chronos.generator import generate, SIZES
from chronos.engine import Engine
from chronos.meta import Config
from chronos.memory import peak_memory_mb


def print_report(r):
    f = lambda k, fmt="{:,.2f}": fmt.format(r[k])
    print("\n=========== CHRONOS NEXUS - REPORT ===========")
    print(f"Galaxy: {r['n_planets']:,} planets, {r['n_edges']:,} routes, {r['n_missions']:,} missions, "
          f"{r['n_crafts']:,} spacecraft")
    print("\n-- META DECISIONS --")
    for line in r["meta"]:
        print("  *", line)
    print("\n-- SCORE --")
    print(f"Total civilization score      : {f('score')}")
    print(f"Population survival rate      : {r['survival']*100:.2f}%   (doing nothing: {r['survival_no_action']*100:.2f}%)")
    print(f"Resource security             : {r['security']*100:.2f}%")
    print(f"Resource shortage (units)     : {f('shortage_units')}   (doing nothing: {f('shortage_no_action')})")
    print(f"Resource waste (units)        : {f('waste')}")
    print(f"Resources delivered (units)   : {f('delivered')}")
    print("\n-- MISSIONS --")
    print(f"Completed / Failed / Unfinished / Unscheduled : {r['completed']} / {r['failed']} / "
          f"{r['unfinished']} / {r['unscheduled']}   (late but completed: {r['late']})")
    print(f"Value realised / offered      : {f('realised_value')} / {f('offered_value')}")
    print(f"Total distance / fuel / cost  : {f('distance')} / {f('fuel')} / {f('transport_cost')}")
    print(f"Expected failures (risk)      : {f('expected_failures')}")
    print(f"Scheduling value greedy -> +GA -> +SA -> +repair : {f('v_greedy')} -> {f('v_ga')} -> {f('v_sa')} -> {f('v_final')}")
    print(f"Deferred (time guard) / blocked by route capacity : {r['deferred']} / {r['cap_blocked']}")
    print(f"Edge-capacity audit           : {r['edge_overloaded']} of {r['edges_used']} used edges over capacity, max utilisation {r['edge_max_util']*100:.0f}%")
    i = r["infra"]
    print("\n-- INFRASTRUCTURE --")
    print(f"Built {i['n']} facilities (cost {i['cost']:.0f}), value {i['value']:.1f}, "
          f"LP upper bound {i['ub']:.1f}, gap {i['gap']*100:.2f}%  ({i['kept']} of {i['candidates']} items in DP)")
    print(f"Predicted shortages (<=60d)   : {r['predicted_shortages']}   proactive supply missions: {r['supply_missions']}")
    print("\n-- SEARCH EFFORT --")
    print(f"Graph nodes explored          : {r['nodes']:,}")
    print(f"Candidate solutions evaluated : {r['candidates']:,}")
    print(f"States explored / naive est.  : {r['states']:,.0f} / {r['naive_states']:,.0f}")
    print(f"Search-space reduction        : {r['reduction_pct']:.2f}%")
    print(f"Dynamic events handled        : {r['events']}   avg re-plan {r['avg_replan_ms']:.2f} ms")
    print("\n-- RE-PLANNING PER EVENT TYPE --")
    print(f"{'event':20s}{'count':>6s}{'avg ms':>10s}{'max ms':>10s}{'avg affected':>14s}")
    for k, v in r["event_table"].items():
        print(f"{k:20s}{v['count']:6d}{v['avg_ms']:10.2f}{v['max_ms']:10.2f}{v['avg_affected']:14.1f}")
    print(f"\nTotal execution time          : {r['total_time']:.2f} s   phases: " +
          ", ".join(f"{k}={v:.2f}s" for k, v in r['phase_time'].items() if k != 'total'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=list(SIZES), default="small")
    ap.add_argument("--n", type=int), ap.add_argument("--m", type=int), ap.add_argument("--missions", type=int)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--budget", type=float, default=30.0, help="time budget (s) given to the optimiser")
    ap.add_argument("--out", default="output")
    ap.add_argument("--trace-mem", action="store_true", help="accurate peak memory (tracemalloc, slower)")
    ap.add_argument("--no-sa", action="store_true")
    ap.add_argument("--no-ga", action="store_true")
    ap.add_argument("--dijkstra", action="store_true")
    ap.add_argument("--full-replan", action="store_true", help="naive baseline")
    a = ap.parse_args()
    n, m, nm = SIZES[a.size]
    n, m, nm = a.n or n, a.m or m, a.missions or nm
    if a.trace_mem:
        tracemalloc.start()
    t = time.perf_counter()
    gal = generate(n, m, nm, seed=a.seed)
    print(f"generated in {time.perf_counter()-t:.2f}s")
    cfg = Config(sa=not a.no_sa, ga=not a.no_ga, astar=not a.dijkstra, incremental=not a.full_replan)
    eng = Engine(gal, cfg, budget=a.budget, seed=a.seed)
    rep = eng.run()
    print_report(rep)
    if a.trace_mem:
        print(f"Peak memory (tracemalloc)     : {tracemalloc.get_traced_memory()[1]/1e6:.1f} MB")
    else:
        pm = peak_memory_mb()
        print("Peak memory (process)         : " + (f"{pm:.1f} MB" if pm else "n/a, use --trace-mem"))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "plan.json"), "w") as fh:
        json.dump(eng.plan_dict(), fh)
    print(f"\nFull plan written to {a.out}/plan.json")


if __name__ == "__main__":
    main()