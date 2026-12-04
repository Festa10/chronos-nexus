"""Route planning: Dijkstra, A*, bounded nearest-target search and an
epsilon-bounded multi-objective (Pareto) label-setting algorithm (our own modification)."""
import heapq
import math
from .model import RISKSCALE

INF = float("inf")


class Route:
    __slots__ = ("path", "edges", "cost", "time", "tvar", "ptime", "fuel", "dist",
                 "psucc", "rterm", "keys")

    def __init__(self, path, edges, w):
        self.path, self.edges = path, edges
        c = t = tv = f = d = rt = 0.0
        ps = 1.0
        for e in edges:
            r = RISKSCALE * (e.risk + 1.0 - e.rel)
            c += w[0] * e.dist + w[1] * e.fuel + w[2] * e.etime + w[3] * r
            t += e.etime
            tv += e.tstd ** 2
            f += e.fuel
            d += e.dist
            rt += r
            ps *= e.rel * (1 - .1 * e.risk)          # P(no failure) on this hop
        self.cost, self.time, self.tvar, self.fuel, self.dist = c, t, tv, f, d
        self.rterm, self.psucc = rt, ps
        self.ptime = t + math.sqrt(tv)                # planning time = mean + 1 sigma
        self.keys = [(a, b) if a < b else (b, a) for a, b in zip(path, path[1:])]


def _build(prev, s, t, w):
    path, edges = [t], []
    v = t
    while v != s:
        u, e = prev[v]
        path.append(u)
        edges.append(e)
        v = u
    path.reverse()
    edges.reverse()
    return Route(path, edges, w)


def search(g, s, t, w, use_h, st=None):
    """Dijkstra (use_h=False) or A* (use_h=True). Same code => fair comparison.
    A* heuristic is consistent => each node is expanded at most once."""
    xs, ys, adj = g.xs, g.ys, g.adj
    h = g.hmin(w) if use_h else 0.0
    tx, ty = xs[t], ys[t]
    w0, w1, w2, w3 = w
    best = {s: 0.0}
    prev = {}
    closed = set()
    pq = [(h * math.hypot(xs[s] - tx, ys[s] - ty), 0.0, s)]
    while pq:
        _, gc, u = heapq.heappop(pq)
        if u in closed:
            continue
        closed.add(u)
        if u == t:
            break
        for v, e in adj[u].items():
            if not e.avail or v in closed:
                continue
            ng = gc + w0 * e.dist + w1 * e.fuel + w2 * e.etime + w3 * RISKSCALE * (e.risk + 1.0 - e.rel)
            if ng < best.get(v, INF):
                best[v] = ng
                prev[v] = (u, e)
                heapq.heappush(pq, (ng + h * math.hypot(xs[v] - tx, ys[v] - ty), ng, v))
    if st is not None:
        st.nodes += len(closed)
    if t not in closed:
        return None
    return _build(prev, s, t, w)


def astar(g, s, t, w, st=None):
    return search(g, s, t, w, True, st)


def dijkstra(g, s, t, w, st=None):
    return search(g, s, t, w, False, st)



def nearest_targets(g, src, is_target, k, w, st=None, limit=4000, with_capacity=False):
    """Dijkstra from src that stops once k target nodes were settled.
    Optionally returns the bottleneck capacity along each selected path.
    """
    adj = g.adj
    w0, w1, w2, w3 = w

    best = {src: 0.0}
    bottleneck = {src: float("inf")}

    pq = [(0.0, src)]
    done, out = set(), []

    while pq and len(out) < k and len(done) < limit:
        c, u = heapq.heappop(pq)

        if u in done:
            continue

        done.add(u)

        if u != src and is_target(u):
            if with_capacity:
                out.append((u, c, bottleneck[u]))
            else:
                out.append((u, c))

        for v, e in adj[u].items():
            if e.avail and v not in done:
                nc = (
                    c
                    + w0 * e.dist
                    + w1 * e.fuel
                    + w2 * e.etime
                    + w3 * RISKSCALE * (e.risk + 1.0 - e.rel)
                )

                if nc < best.get(v, INF):
                    best[v] = nc
                    bottleneck[v] = min(bottleneck[u], e.cap)
                    heapq.heappush(pq, (nc, v))

    if st is not None:
        st.nodes += len(done)

    return out



def pareto_routes(g, s, t, w, ref=None, beam=5, slack=1.5, maxpops=4000, st=None):
    """Label-setting multi-objective search on (time, fuel, risk).
    Pruning: (1) dominance at every node, (2) beam: at most `beam` labels per node,
    (3) bound: label discarded if scalar(label)+LB(node->target) > slack * scalar(ref),
    where ref is the A* route and LB uses the consistent heuristic of the (0,w1,w2,w3) cost.
    Returns a list of mutually non-dominated Routes (always contains ref)."""
    ref = ref or astar(g, s, t, w, st)
    if ref is None:
        return []
    xs, ys, adj = g.xs, g.ys, g.adj
    w1, w2, w3 = w[1], w[2], w[3]
    ub = slack * (w1 * ref.fuel + w2 * ref.time + w3 * ref.rterm) + 1e-9
    hs = g.hmin((0.0, w1, w2, w3))
    tx, ty = xs[t], ys[t]
    root = [(0.0, 0.0, 0.0), s, None, None, True]
    labels = {s: [root]}
    heap = [(0.0, 0, root)]
    cnt, pops = 1, 0
    while heap and pops < maxpops:
        _, _, lab = heapq.heappop(heap)
        if not lab[4]:
            continue
        pops += 1
        vec, u = lab[0], lab[1]
        if u == t:
            continue
        for v, e in adj[u].items():
            if not e.avail:
                continue
            nv = (vec[0] + e.etime, vec[1] + e.fuel, vec[2] + RISKSCALE * (e.risk + 1.0 - e.rel))
            sc = w1 * nv[1] + w2 * nv[0] + w3 * nv[2]
            if sc + hs * math.hypot(xs[v] - tx, ys[v] - ty) > ub:
                continue
            L = labels.setdefault(v, [])
            if any(l[0][0] <= nv[0] and l[0][1] <= nv[1] and l[0][2] <= nv[2] for l in L):
                continue                                       # dominated
            for l in L:
                if nv[0] <= l[0][0] and nv[1] <= l[0][1] and nv[2] <= l[0][2]:
                    l[4] = False
            L[:] = [l for l in L if l[4]]
            new = [nv, v, lab, e, True]
            L.append(new)
            if len(L) > beam:
                worst = max(L, key=lambda l: w1 * l[0][1] + w2 * l[0][0] + w3 * l[0][2])
                worst[4] = False
                L.remove(worst)
            heapq.heappush(heap, (sc, cnt, new))
            cnt += 1
    if st is not None:
        st.nodes += pops
        st.labels += cnt
    out = [ref]
    for lab in labels.get(t, ()):
        if not lab[4]:
            continue
        edges, path, cur = [], [t], lab
        while cur[2] is not None:
            edges.append(cur[3])
            path.append(cur[2][1])
            cur = cur[2]
        path.reverse()
        edges.reverse()
        out.append(Route(path, edges, w))
    return out


def pick_route(routes, time_budget):
    """Safest route that still meets the time budget; otherwise the fastest."""
    ok = [r for r in routes if r.ptime <= time_budget]
    if ok:
        return min(ok, key=lambda r: (r.rterm, r.ptime))
    return min(routes, key=lambda r: r.ptime)