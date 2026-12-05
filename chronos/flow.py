"""Resource allocation = minimum-cost flow (successive shortest paths + potentials)
on a SPARSIFIED bipartite transportation network (k nearest suppliers per deficit)."""
import heapq
import math
from .model import RES_IMPORTANCE
from .routing import nearest_targets

INF = float("inf")


class MCMF:
    def __init__(self, n):
        self.g = [[] for _ in range(n)]
        self.to, self.cap, self.cost = [], [], []
        self.pops = 0

    def add(self, u, v, cap, cost):
        self.g[u].append(len(self.to)); self.to.append(v); self.cap.append(cap); self.cost.append(cost)
        self.g[v].append(len(self.to)); self.to.append(u); self.cap.append(0); self.cost.append(-cost)
        return len(self.to) - 2

    def run(self, s, t, need):
        n = len(self.g)
        pot = [0.0] * n                      # costs >= 0 -> zero potentials are valid
        flow, total = 0, 0.0
        while flow < need:
            dist = [INF] * n
            prev = [-1] * n
            dist[s] = 0.0
            pq = [(0.0, s)]
            while pq:
                d, u = heapq.heappop(pq)
                if d > dist[u]:
                    continue
                self.pops += 1
                for ei in self.g[u]:
                    if self.cap[ei] > 0:
                        v = self.to[ei]
                        nd = d + self.cost[ei] + pot[u] - pot[v]
                        if nd < dist[v] - 1e-12:
                            dist[v] = nd
                            prev[v] = ei
                            heapq.heappush(pq, (nd, v))
            if dist[t] == INF:
                break
            for i in range(n):
                if dist[i] < INF:
                    pot[i] += dist[i]
            f, v = need - flow, t
            while v != s:
                ei = prev[v]
                f = min(f, self.cap[ei])
                v = self.to[ei ^ 1]
            v = t
            while v != s:
                ei = prev[v]
                self.cap[ei] -= f
                self.cap[ei ^ 1] += f
                v = self.to[ei ^ 1]
            flow += f
            total += f * (pot[t] - pot[s])
        return flow, total


def allocate(g, planets, r, H, K, w, st, stock_of=None, only=None, extra=None,
             planned_in=None, planned_out=None, now=0.0, deadline=None,
             count_naive=False, unit_cost=0.05, max_deficits=None, search_limit=600):
    """Plan shipments of resource r. Returns list of (src, dst, r, amount, deadline_h).
    H = look-ahead horizon (days). `only` restricts deficits to some planets (incremental)."""
    planned_in = planned_in if planned_in is not None else {}
    planned_out = planned_out if planned_out is not None else {}
    if stock_of is None:
        stock_of = lambda pid: planets[pid].stock[r]
    memo = {}

    def supply(pid):
        v = memo.get(pid)
        if v is None:
            p = planets[pid]
            stock = stock_of(pid)
            proj = stock + (p.prod[r] - p.cons[r]) * H
            buf = p.cons[r] * 5
            v = max(0, int(min(stock * .8, proj - 2 * buf)) - planned_out.get((pid, r), 0))
            memo[pid] = v
        return v

    deficits = []
    ids = only if only is not None else range(len(planets))
    for pid in ids:
        p = planets[pid]
        stock = stock_of(pid)
        net = p.prod[r] - p.cons[r]
        proj = stock + net * H
        buf = p.cons[r] * 5
        d = max(0, math.ceil(min(p.cap[r] - stock, buf - proj))) - planned_in.get((pid, r), 0)
        if extra and pid in extra:
            d += int(extra[pid])
        if d > 0:
            dl = now + 24 * stock / -net if net < 0 else now + 12 * H
            if deadline is not None:
                dl = min(dl, deadline)
            deficits.append((pid, d, max(dl, now + 6.0)))
    if not deficits:
        return []
    deficits.sort(key=lambda x: x[2])                 # most urgent first
    n_def_all = len(deficits)
    if max_deficits is not None:
        deficits = deficits[:max_deficits]            # pruning: only what we can still serve
    if count_naive:
        sup_total = sum(1 for pid in range(len(planets)) if supply(pid) > 0)
        st.arcs_naive += n_def_all * sup_total

    arcs = []
    for pid, d, dl in deficits:
        for sp, c, bn in nearest_targets(g, pid, lambda v: supply(v) > 0, K, w, st, search_limit):
            arcs.append((sp, pid, c, bn))
    st.arcs_used += len(arcs)
    # Decomposition: suppliers/deficits that share no arc are independent -> solve one small
    # MCMF per connected component (same optimum, far less work than one global network).
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for sp, pid, _, _ in arcs:
        parent[find(("s", sp))] = find(("d", pid))
    comps = {}
    for sp, pid, c, bn in arcs:
        comps.setdefault(find(("d", pid)), []).append((sp, pid, c, bn))
    dinfo = {pid: (d, dl) for pid, d, dl in deficits}
    ships = []
    for comp_arcs in comps.values():
        sups = sorted({sp for sp, _, _, _ in comp_arcs})
        dfs = sorted({pid for _, pid, _, _ in comp_arcs})
        si = {sp: 3 + i for i, sp in enumerate(sups)}
        di = {pid: 3 + len(sups) + j for j, pid in enumerate(dfs)}
        net = MCMF(3 + len(sups) + len(dfs))
        S, T, DUM = 0, 1, 2
        for sp in sups:
            net.add(S, si[sp], supply(sp), 0.0)
        need = sum(dinfo[pid][0] for pid in dfs)
        net.add(S, DUM, need, 0.0)
        ids = []
        for sp, pid, c, bn in comp_arcs:
            # ROUTE CAPACITY: an edge carries `cap` units/day -> at most bottleneck*H units in the horizon
            amt = int(min(supply(sp), dinfo[pid][0], bn * H))
            ids.append((net.add(si[sp], di[pid], amt, c * unit_cost), sp, pid, amt))
        for pid in dfs:
            d = dinfo[pid][0]
            pen = 60.0 * RES_IMPORTANCE[r] * (1 + planets[pid].importance / 10)   # shortage penalty/unit
            net.add(DUM, di[pid], d, pen)
            net.add(di[pid], T, d, 0.0)
        net.run(S, T, need)
        st.nodes += net.pops
        for ei, sp, pid, amt in ids:
            f = amt - net.cap[ei]
            if f > 0:
                ships.append((sp, pid, r, int(f), dinfo[pid][1]))
    return ships