"""Instance generator (O(n + m) thanks to a spatial grid). Deterministic per seed."""
import math
import random
from collections import defaultdict
from .model import *

PERCAP = [0.002, 0.003, 0.004, 0.0015, 0.0004, 0.0008, 0.0008]   # units/person/day
CAPS = ("cryo", "armor", "hazmat")
# kind: (cost, days, pop, res, econ, sci, terr, energy)
INFRA = {
    "energy_plant": (120, 60, 2, 3, 3, 0, 0, -8),
    "farm":         (60, 40, 5, 6, 2, 0, 0, 2),
    "hospital":     (90, 50, 8, 2, 0, 1, 0, 3),
    "factory":      (110, 70, 1, 3, 7, 1, 0, 6),
    "defense":      (100, 60, 2, 0, 0, 0, 5, 4),
    "research":     (130, 90, 0, 0, 2, 8, 0, 5),
    "spaceport":    (150, 80, 0, 2, 5, 1, 8, 5),
    "mining":       (80, 50, 0, 6, 5, 0, 1, 4),
}
EVENT_TYPES = [("route_blocked", .15), ("wormhole_collapse", .08), ("pirates", .08),
               ("craft_destroyed", .10), ("mech_failure", .10), ("prod_drop", .12),
               ("new_colony", .05), ("pop_increase", .07), ("res_unavail", .05),
               ("new_mission", .12), ("route_danger", .10), ("med_emergency", .08)]


def make_planet(i, rng):
    pop = int(10 ** (3 + 3 * rng.random()))
    kind = rng.choices(["planet", "colony", "station"], [.3, .6, .1])[0]
    if kind == "station":
        pop = max(50, pop // 50)
    cons = [pop * k * rng.uniform(.8, 1.2) for k in PERCAP]
    prod = [c * (rng.uniform(.35, .95) if rng.random() < .25 else rng.uniform(1.0, 1.8)) for c in cons]
    cap = [c * rng.uniform(20, 60) + 10 for c in cons]
    stock = [c * rng.uniform(.15, .8) for c in cap]
    imp = min(10.0, 1 + math.log10(pop) * 1.2 + rng.random() * 2)
    return Planet(id=i, kind=kind, pop=pop, tech=rng.randint(1, 10), defense=rng.randint(0, 10),
                  importance=imp, prod=prod, cons=cons, stock=stock, cap=cap)


def make_edge(g, u, v, rng, worm=False):
    d0 = math.hypot(g.xs[u] - g.xs[v], g.ys[u] - g.ys[v])
    dist = d0 * (0.3 if worm else 1 + .2 * rng.random())          # wormhole = shortcut
    etime = dist * TPD * rng.uniform(.9, 1.3)
    tstd = etime * rng.uniform(.05, .25)                          # travel time ~ N(etime, tstd)
    fuel = dist * rng.uniform(.8, 1.2)
    risk = .2 * rng.random() ** 2 + (.1 if worm else 0)
    rel = (.95 + .02 * rng.random()) if worm else (1 - .02 * rng.random())
    return Edge(u, v, d0, dist, etime, tstd, fuel, risk, rng.uniform(200, 1000), rel, worm)


def build_edges(g, n, m, S, rng):
    cell = S / max(1, int(math.sqrt(n / 2)))
    cx = lambda i: int(g.xs[i] // cell)
    cy = lambda i: int(g.ys[i] // cell)
    order = sorted(range(n), key=lambda i: (cy(i), g.xs[i] if cy(i) % 2 == 0 else -g.xs[i]))
    seen = set()

    def link(u, v, worm=False):
        if u == v:
            return False
        k = (u, v) if u < v else (v, u)
        if k in seen:
            return False
        seen.add(k)
        g.connect(u, v, make_edge(g, u, v, rng, worm))
        return True

    for a, b in zip(order, order[1:]):          # guarantees connectivity
        link(a, b)
    grid = defaultdict(list)
    for i in range(n):
        grid[(cx(i), cy(i))].append(i)

    def neighbours(u, k):
        r = 1
        while True:
            cand = [v for a in range(cx(u) - r, cx(u) + r + 1) for b in range(cy(u) - r, cy(u) + r + 1)
                    for v in grid.get((a, b), ()) if v != u]
            if len(cand) >= k or r >= 8:
                break
            r += 1
        cand.sort(key=lambda v: (g.xs[v] - g.xs[u]) ** 2 + (g.ys[v] - g.ys[u]) ** 2)
        return cand[:k]

    nw = max(1, int(.01 * m))
    idx = list(range(n))
    rng.shuffle(idx)
    base = max(2, math.ceil(1.6 * m / n))
    for k in (base, 2 * base, 4 * base):
        for u in idx:
            if g.n_edges >= m - nw:
                break
            for v in neighbours(u, k):
                link(u, v)
        if g.n_edges >= m - nw:
            break
    tries = 0
    while g.n_edges < m and tries < 20 * nw + 100:     # wormholes: long shortcuts
        tries += 1
        u, v = rng.randrange(n), rng.randrange(n)
        if math.hypot(g.xs[u] - g.xs[v], g.ys[u] - g.ys[v]) > S / 4:
            link(u, v, True)



def make_mission(mid, g, planets, rng, now=0.0, prio=None):
    n = len(planets)
    if n == 0:
        raise ValueError("Cannot create a mission without planets")

    o = rng.randrange(n)
    d = o

    # Random walk to select a destination.
    for _ in range(5):
        u = o
        for _ in range(rng.randint(3, 40)):
            nb = list(g.adj[u])

            # An isolated planet has no neighbours.
            if not nb:
                break

            u = rng.choice(nb)

        d = u
        if d != o:
            break

    # If the random walk did not find another planet,
    # choose a different one when possible.
    if d == o and n > 1:
        d = (o + 1) % n

    est = math.hypot(g.xs[o] - g.xs[d], g.ys[o] - g.ys[d]) * TPD
    pr = prio or rng.randint(1, 10)
    imp = rng.randint(1, 10)

    return Mission(
        id=mid,
        o=o,
        d=d,
        res=rng.randrange(NR),
        amount=rng.uniform(50, 1500),
        deadline=now + est * rng.uniform(1.3, 3.5) + rng.uniform(24, 300),
        release=now if now else (rng.uniform(0, 200) if rng.random() < .3 else 0.0),
        priority=pr,
        importance=imp,
        need=(rng.choice(CAPS) if rng.random() < .15 else None),
        kind="order",
        val=pr * imp,
        status="planned"
    )



def generate(n, m, nmiss, seed=1, ncraft=None, nevents=None, horizon=720.0):
    rng = random.Random(seed)
    S = 10.0 * math.sqrt(n)
    g = Graph()
    for _ in range(n):
        g.add_node(rng.random() * S, rng.random() * S)
    planets = [make_planet(i, rng) for i in range(n)]
    build_edges(g, n, m, S, rng)
    missions = [make_mission(i, g, planets, rng) for i in range(nmiss)]
    nc = ncraft or max(10, nmiss // 2)
    crafts = []
    for i in range(nc):
        crafts.append(Craft(id=i, loc=rng.randrange(n), cap=rng.uniform(200, 2000),
                            fuel_cap=rng.uniform(150, 3000), speed=rng.uniform(.8, 1.5),
                            avail=rng.uniform(0, 24), rel=rng.uniform(.92, .999),
                            opcost=rng.uniform(.05, .3), alive=True,
                            caps=frozenset(c for c in CAPS if rng.random() < .35)))
    facs = []
    for p in planets:
        for kind in rng.sample(list(INFRA), 2):
            c, t, vp, vr, ve, vs, vt, en = INFRA[kind]
            s = p.importance / 5 * rng.uniform(.8, 1.2)
            facs.append(Facility(pid=p.id, kind=kind, cost=c * (1 + p.tech * .03) * rng.uniform(.8, 1.3),
                                 time=t * rng.uniform(.8, 1.2), v_pop=vp * s, v_res=vr * s, v_econ=ve * s,
                                 v_sci=vs * s, v_terr=vt * s, energy=en))
    budget = .08 * sum(f.cost for f in facs)
    ne = nevents if nevents is not None else max(10, nmiss // 5)
    types, wts = zip(*EVENT_TYPES)
    events = sorted((Event(time=rng.uniform(.05, .95) * horizon, type=rng.choices(types, wts)[0],
                           sev=rng.uniform(.3, 1.0)) for _ in range(ne)), key=lambda e: e.time)
    return Galaxy(graph=g, planets=planets, crafts=crafts, missions=missions, facilities=facs,
                  budget=budget, events=events, horizon=horizon, infra_horizon=120.0, seed=seed)


SIZES = {"tiny": (30, 120, 12), "small": (100, 500, 50), "medium": (1000, 10000, 500),
         "large": (10000, 100000, 5000), "extreme": (100000, 1000000, 50000)}