"""Data model: planets, crafts, missions, facilities and the dynamic weighted graph."""

RES = ["food", "water", "energy", "fuel", "medicine", "minerals", "materials"]
NR = len(RES)
CRITICAL = (0, 1, 4)                         # food, water, medicine -> survival
RES_IMPORTANCE = [5.0, 5.0, 3.0, 3.0, 6.0, 1.0, 1.0]
RISKSCALE = 100.0                            # converts probabilities to cost units
TPD = 0.15                                   # hours per unit of euclidean distance
FUEL_PRICE = 0.5

# Multi-objective weights  (w_dist, w_fuel, w_time, w_risk)
PROFILES = {
    "cargo": (0.2, 1.0, 0.1, 0.3),           # cheap: fuel / distance matter
    "emergency": (0.1, 0.2, 1.5, 1.0),       # fast + safe
    "balanced": (0.4, 0.4, 0.4, 0.4),
}


class Rec:
    """Tiny slotted record: Rec(a=1, b=2)."""
    __slots__ = ()

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


class Planet(Rec):
    # prod / cons are per DAY, lists of length NR. stock/cap in units.
    __slots__ = ("id", "kind", "pop", "tech", "defense", "importance",
                 "prod", "cons", "stock", "cap")


class Craft(Rec):
    __slots__ = ("id", "loc", "cap", "fuel_cap", "speed", "avail", "rel",
                 "opcost", "caps", "alive")


class Mission(Rec):
    __slots__ = ("id", "o", "d", "res", "amount", "deadline", "release",
                 "priority", "importance", "need", "kind", "val", "status")


class Facility(Rec):
    __slots__ = ("pid", "kind", "cost", "time", "v_pop", "v_res", "v_econ",
                 "v_sci", "v_terr", "energy")


class Event(Rec):
    __slots__ = ("time", "type", "sev")


class Galaxy(Rec):
    __slots__ = ("graph", "planets", "crafts", "missions", "facilities", "budget",
                 "events", "horizon", "infra_horizon", "seed")


class Edge:
    """Undirected route. ONE object is shared by both adjacency entries, so an
    event on the route updates both directions in O(1) and memory is halved."""
    __slots__ = ("u", "v", "d0", "dist", "etime", "tstd", "fuel", "risk",
                 "cap", "rel", "avail", "worm")

    def __init__(self, u, v, d0, dist, etime, tstd, fuel, risk, cap, rel, worm=False):
        self.u, self.v, self.d0, self.dist = u, v, d0, dist
        self.etime, self.tstd, self.fuel = etime, tstd, fuel
        self.risk, self.cap, self.rel, self.worm = risk, cap, rel, worm
        self.avail = True

    @property
    def key(self):
        return (self.u, self.v) if self.u < self.v else (self.v, self.u)


def edge_cost(e, w):
    return w[0] * e.dist + w[1] * e.fuel + w[2] * e.etime + w[3] * RISKSCALE * (e.risk + 1.0 - e.rel)


class Graph:
    """Dynamic weighted graph, adjacency = list of dict(neighbour -> Edge)."""

    def __init__(self):
        self.xs, self.ys, self.adj = [], [], []
        self.n_edges = 0
        self._h = {}

    def add_node(self, x, y):
        self.xs.append(x)
        self.ys.append(y)
        self.adj.append({})
        return len(self.xs) - 1

    def connect(self, u, v, e):
        self.adj[u][v] = e
        self.adj[v][u] = e
        self.n_edges += 1
        self._h.clear()                      # new edge may lower the A* ratio

    def hmin(self, w):
        """h = min_e cost(e)/euclid(e).  Then h*euclid(a,b) <= cost(any a-b path)
        (triangle inequality) -> admissible AND consistent A* heuristic.
        Events only make edges worse / remove them, so the cache stays valid."""
        h = self._h.get(w)
        if h is None:
            h = float("inf")
            w0, w1, w2, w3 = w
            for u, nb in enumerate(self.adj):
                for v, e in nb.items():
                    if u < v and e.avail and e.d0 > 0:
                        r = (w0 * e.dist + w1 * e.fuel + w2 * e.etime
                             + w3 * RISKSCALE * (e.risk + 1.0 - e.rel)) / e.d0
                        if r < h:
                            h = r
            if h == float("inf"):
                h = 0.0
            self._h[w] = h
        return h