"""Machine-speed calibration.

All time budgets in the project are wall-clock seconds, so the SAME budget gives a slower
machine less actual work (the time guard then defers missions and results degrade).
`speed_factor()` runs a small fixed workload (instance generation + 150 route queries) and
returns  measured_time / REFERENCE_SECONDS  (>= 1 means slower than the reference machine).
`--auto-budget` (main.py) and the benchmark multiply their budgets by it, so results measured on
different computers are comparable."""
import random
import time

from .generator import generate
from .model import PROFILES
from .routing import astar, dijkstra

REFERENCE_SECONDS = 0.26          # measured on the reference machine (Linux, CPython 3.12, 1 core)


def speed_factor(repeats=3):
    best = float("inf")
    for _ in range(repeats):
        t = time.perf_counter()
        g = generate(800, 6000, 5, seed=123).graph
        rng = random.Random(7)
        for _ in range(75):
            s, d = rng.randrange(800), rng.randrange(800)
            dijkstra(g, s, d, PROFILES["cargo"])
            astar(g, s, d, PROFILES["cargo"])
        best = min(best, time.perf_counter() - t)
    return best / REFERENCE_SECONDS