
"""Chronos Nexus command-line entry point.

Usage:
    python main.py --size small
    python main.py --n 2000 --m 20000 --missions 800 --budget 30 --trace-mem
    python main.py --export galaxy.json --export-only
    python main.py --input galaxy.json
"""

import argparse
import os
import time
import tracemalloc

from chronos.generator import generate, SIZES
from chronos.engine import Engine
from chronos.meta import Config
from chronos.memory import peak_memory_mb
from chronos.io import save_galaxy, load_galaxy


def positive_int(value):
    """Parse a positive integer argument."""
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc

    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")

    return number


def positive_float(value):
    """Parse a positive finite floating-point argument."""
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc

    if not (0 < number < float("inf")):
        raise argparse.ArgumentTypeError("must be a positive finite number")

    return number


def parse_args():
    """Configure and parse command-line arguments."""
    ap = argparse.ArgumentParser(
        description="Chronos Nexus - Autonomous Interstellar Civilization Optimizer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    ap.add_argument(
        "--size",
        choices=list(SIZES),
        default="small",
        help="predefined galaxy size",
    )
    ap.add_argument("--n", type=positive_int, help="number of planets")
    ap.add_argument("--m", type=positive_int, help="number of routes")
    ap.add_argument("--missions", type=positive_int, help="number of missions")

    ap.add_argument("--seed", type=int, default=1, help="random seed")
    ap.add_argument(
        "--budget",
        type=positive_float,
        default=30.0,
        help="time budget in seconds given to the optimiser",
    )
    ap.add_argument(
        "--out",
        default="output",
        help="directory for generated output files",
    )

    ap.add_argument(
        "--export",
        help="export the generated galaxy to a JSON file",
    )
    ap.add_argument(
        "--export-only",
        action="store_true",
        help="export the galaxy without running the optimiser",
    )
    ap.add_argument(
        "--input",
        help="load a galaxy from a previously exported JSON file",
    )

    ap.add_argument(
        "--trace-mem",
        action="store_true",
        help="measure peak memory with tracemalloc (slower)",
    )
    ap.add_argument(
        "--no-sa",
        action="store_true",
        help="disable simulated annealing",
    )
    ap.add_argument(
        "--no-ga",
        action="store_true",
        help="disable genetic algorithm",
    )
    ap.add_argument(
        "--dijkstra",
        action="store_true",
        help="use Dijkstra instead of A*",
    )
    ap.add_argument(
        "--full-replan",
        action="store_true",
        help="use full re-planning instead of incremental re-planning",
    )

    args = ap.parse_args()

    if args.export_only and not args.export:
        ap.error("--export-only requires --export")

    if args.input and args.export_only:
        ap.error("--input cannot be combined with --export-only")

    return args


def print_report(r):
    """Print the optimisation results."""

    def f(key, fmt="{:,.2f}"):
        return fmt.format(r[key])

    print("\n=========== CHRONOS NEXUS - REPORT ===========")

    print(
        f"Galaxy: {r['n_planets']:,} planets, "
        f"{r['n_edges']:,} routes, "
        f"{r['n_missions']:,} missions, "
        f"{r['n_crafts']:,} spacecraft"
    )

    print("\n-- META DECISIONS --")
    for line in r["meta"]:
        print("  *", line)

    print("\n-- SCORE --")
    print(f"Total civilization score      : {f('score')}")
    print(
        f"Population survival rate      : {r['survival'] * 100:.2f}%   "
        f"(doing nothing: {r['survival_no_action'] * 100:.2f}%)"
    )
    print(f"Resource security             : {r['security'] * 100:.2f}%")
    print(
        f"Resource shortage (units)     : {f('shortage_units')}   "
        f"(doing nothing: {f('shortage_no_action')})"
    )
    print(f"Resource waste (units)        : {f('waste')}")
    print(f"Resources delivered (units)   : {f('delivered')}")

    print("\n-- MISSIONS --")
    print(
        f"Completed / Failed / Unfinished / Unscheduled : "
        f"{r['completed']} / {r['failed']} / "
        f"{r['unfinished']} / {r['unscheduled']}   "
        f"(late but completed: {r['late']})"
    )
    print(
        f"Value realised / offered      : "
        f"{f('realised_value')} / {f('offered_value')}"
    )
    print(
        f"Total distance / fuel / cost  : "
        f"{f('distance')} / {f('fuel')} / {f('transport_cost')}"
    )
    print(f"Expected failures (risk)      : {f('expected_failures')}")
    print(
        f"Scheduling value greedy -> +GA -> +SA -> +repair : "
        f"{f('v_greedy')} -> {f('v_ga')} -> "
        f"{f('v_sa')} -> {f('v_final')}"
    )
    print(
        f"Deferred (time guard) / blocked by route capacity : "
        f"{r['deferred']} / {r['cap_blocked']}"
    )
    print(
        f"Edge-capacity audit           : "
        f"{r['edge_overloaded']} of {r['edges_used']} used edges "
        f"over capacity, max utilisation {r['edge_max_util'] * 100:.0f}%"
    )

    i = r["infra"]

    print("\n-- INFRASTRUCTURE --")
    print(
        f"Built {i['n']} facilities (cost {i['cost']:.0f}), "
        f"value {i['value']:.1f}, LP upper bound {i['ub']:.1f}, "
        f"gap {i['gap'] * 100:.2f}% "
        f"({i['kept']} of {i['candidates']} items in DP)"
    )
    print(
        f"Predicted shortages (<=60d)   : "
        f"{r['predicted_shortages']}   "
        f"proactive supply missions: {r['supply_missions']}"
    )

    print("\n-- SEARCH EFFORT --")
    print(f"Graph nodes explored          : {r['nodes']:,}")
    print(f"Candidate solutions evaluated : {r['candidates']:,}")
    print(
        f"States explored / naive est.  : "
        f"{r['states']:,.0f} / {r['naive_states']:,.0f}"
    )
    print(f"Search-space reduction        : {r['reduction_pct']:.2f}%")
    print(
        f"Dynamic events handled        : "
        f"{r['events']}   avg re-plan {r['avg_replan_ms']:.2f} ms"
    )

    print("\n-- RE-PLANNING PER EVENT TYPE --")
    print(
        f"{'event':20s}{'count':>6s}"
        f"{'avg ms':>10s}{'max ms':>10s}{'avg affected':>14s}"
    )

    for key, value in r["event_table"].items():
        print(
            f"{key:20s}"
            f"{value['count']:6d}"
            f"{value['avg_ms']:10.2f}"
            f"{value['max_ms']:10.2f}"
            f"{value['avg_affected']:14.1f}"
        )

    phases = ", ".join(
        f"{key}={value:.2f}s"
        for key, value in r["phase_time"].items()
        if key != "total"
    )

    print(
        f"\nTotal execution time          : "
        f"{r['total_time']:.2f} s   phases: {phases}"
    )


def save_plan(eng, output_dir):
    """Save the final optimisation plan as JSON."""
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, "plan.json")

    import json

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            eng.plan_dict(),
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        file.write("\n")

    print(f"\nFull plan written to {output_path}")


def main():
    """Load or generate a galaxy, run the optimiser and save results."""
    args = parse_args()

    if args.trace_mem:
        tracemalloc.start()

    try:
        if args.input:
            print(f"Loading galaxy from {args.input}...")
            galaxy = load_galaxy(args.input)

            print(
    f"Galaxy loaded: {len(galaxy.planets):,} planets, "
    f"{len(galaxy.missions):,} missions"
)

        else:
            default_n, default_m, default_missions = SIZES[args.size]

            n = args.n if args.n is not None else default_n
            m = args.m if args.m is not None else default_m
            missions = (
                args.missions
                if args.missions is not None
                else default_missions
            )

            start_time = time.perf_counter()
            galaxy = generate(n, m, missions, seed=args.seed)
            generation_time = time.perf_counter() - start_time

            print(f"Galaxy generated in {generation_time:.2f}s")
            print(
                f"Configuration: {n:,} planets, {m:,} routes, "
                f"{missions:,} missions (seed={args.seed})"
            )

        if args.export:
            export_path = os.path.abspath(args.export)
            export_dir = os.path.dirname(export_path)

            if export_dir:
                os.makedirs(export_dir, exist_ok=True)

            save_galaxy(galaxy, export_path)
            print(f"Galaxy exported to {export_path}")

        if args.export_only:
            return

        config = Config(
            sa=not args.no_sa,
            ga=not args.no_ga,
            astar=not args.dijkstra,
            incremental=not args.full_replan,
        )

        engine = Engine(
            galaxy,
            config,
            budget=args.budget,
            seed=args.seed,
        )

        report = engine.run()

        print_report(report)

        if args.trace_mem:
            _, peak = tracemalloc.get_traced_memory()
            print(f"Peak memory (tracemalloc)     : {peak / 1e6:.1f} MB")
        else:
            memory = peak_memory_mb()
            memory_text = (
                f"{memory:.1f} MB"
                if memory is not None
                else "n/a, use --trace-mem"
            )
            print(f"Peak memory (process)         : {memory_text}")

        save_plan(engine, args.out)

    finally:
        if tracemalloc.is_tracing():
            tracemalloc.stop()


if __name__ == "__main__":
    main()
