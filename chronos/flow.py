
"""Resource allocation using Minimum-Cost Maximum-Flow.

The transportation network is sparsified by considering the K nearest
suppliers for each deficit. Each supplier-destination arc is limited by
the bottleneck capacity of its selected route.
"""

import heapq
import math

from .model import RES_IMPORTANCE
from .routing import nearest_targets


INF = float("inf")


class MCMF:
    """Minimum-Cost Flow using Successive Shortest Paths and potentials."""

    def __init__(self, n):
        self.g = [[] for _ in range(n)]
        self.to = []
        self.cap = []
        self.cost = []
        self.pops = 0

    def add(self, u, v, cap, cost):
        """Add a forward edge and its reverse residual edge."""
        self.g[u].append(len(self.to))
        self.to.append(v)
        self.cap.append(cap)
        self.cost.append(cost)

        self.g[v].append(len(self.to))
        self.to.append(u)
        self.cap.append(0)
        self.cost.append(-cost)

        return len(self.to) - 2

    def run(self, s, t, need):
        """Send up to `need` units from source to sink at minimum cost."""
        n = len(self.g)
        pot = [0.0] * n

        flow = 0
        total = 0.0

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
                    if self.cap[ei] <= 0:
                        continue

                    v = self.to[ei]

                    # Reduced cost using node potentials.
                    nd = d + self.cost[ei] + pot[u] - pot[v]

                    if nd < dist[v] - 1e-12:
                        dist[v] = nd
                        prev[v] = ei
                        heapq.heappush(pq, (nd, v))

            if dist[t] == INF:
                break

            # Update potentials for reachable nodes.
            for i in range(n):
                if dist[i] < INF:
                    pot[i] += dist[i]

            # Find the bottleneck capacity on the augmenting path.
            f = need - flow
            v = t

            while v != s:
                ei = prev[v]

                if ei == -1:
                    f = 0
                    break

                f = min(f, self.cap[ei])
                v = self.to[ei ^ 1]

            if f <= 0:
                break

            # Update residual capacities.
            v = t

            while v != s:
                ei = prev[v]

                self.cap[ei] -= f
                self.cap[ei ^ 1] += f

                v = self.to[ei ^ 1]

            flow += f
            total += f * (pot[t] - pot[s])

        return flow, total


def allocate(
    g,
    planets,
    r,
    H,
    K,
    w,
    st,
    stock_of=None,
    only=None,
    extra=None,
    planned_in=None,
    planned_out=None,
    now=0.0,
    deadline=None,
    count_naive=False,
    unit_cost=0.05,
    max_deficits=None,
    search_limit=600,
):
    """Plan shipments of resource r.

    Returns:
        List of (src, dst, resource, amount, deadline_h).

    H:
        Look-ahead horizon in days.

    only:
        Optional collection of planet IDs whose deficits should be checked.
    """

    planned_in = planned_in if planned_in is not None else {}
    planned_out = planned_out if planned_out is not None else {}

    if stock_of is None:
        stock_of = lambda pid: planets[pid].stock[r]

    # Cache supplier capacity calculations.
    memo = {}

    def supply(pid):
        if pid not in memo:
            p = planets[pid]
            stock = stock_of(pid)

            projected = stock + (p.prod[r] - p.cons[r]) * H
            buffer = p.cons[r] * 5

            available = max(
                0,
                int(min(stock * 0.8, projected - 2 * buffer))
                - planned_out.get((pid, r), 0),
            )

            memo[pid] = available

        return memo[pid]

    # 1. Identify planets with resource deficits.
    deficits = []

    planet_ids = only if only is not None else range(len(planets))

    for pid in planet_ids:
        p = planets[pid]

        stock = stock_of(pid)
        net = p.prod[r] - p.cons[r]

        projected = stock + net * H
        buffer = p.cons[r] * 5

        deficit = max(
            0,
            math.ceil(min(p.cap[r] - stock, buffer - projected)),
        ) - planned_in.get((pid, r), 0)

        if extra and pid in extra:
            deficit += int(extra[pid])

        if deficit > 0:
            if net < 0:
                dl = now + 24 * stock / -net
            else:
                dl = now + 12 * H

            if deadline is not None:
                dl = min(dl, deadline)

            deficits.append(
                (pid, deficit, max(dl, now + 6.0))
            )

    if not deficits:
        return []

    # Most urgent deficits first.
    deficits.sort(key=lambda x: x[2])

    n_def_all = len(deficits)

    # Optional pruning.
    if max_deficits is not None:
        deficits = deficits[:max_deficits]

    if count_naive:
        supplier_count = sum(
            1
            for pid in range(len(planets))
            if supply(pid) > 0
        )

        st.arcs_naive += n_def_all * supplier_count

    # 2. Build supplier-destination arcs.
    arcs = []

    for pid, deficit, dl in deficits:
        targets = nearest_targets(
            g,
            pid,
            lambda v: supply(v) > 0,
            K,
            w,
            st,
            search_limit,
            with_capacity=True,
        )

        for sp, route_cost, route_capacity in targets:
            route_capacity = max(0, int(route_capacity))

            if route_capacity <= 0:
                continue

            arcs.append(
                (sp, pid, route_cost, route_capacity)
            )

    st.arcs_used += len(arcs)

    if not arcs:
        return []

    # 3. Find connected components in the bipartite network.
    parent = {}

    def find(x):
        parent.setdefault(x, x)

        if parent[x] != x:
            parent[x] = find(parent[x])

        return parent[x]

    for sp, pid, _, _ in arcs:
        parent[find(("s", sp))] = find(("d", pid))

    components = {}

    for sp, pid, route_cost, route_capacity in arcs:
        root = find(("d", pid))

        components.setdefault(root, []).append(
            (sp, pid, route_cost, route_capacity)
        )

    deficit_info = {
        pid: (amount, dl)
        for pid, amount, dl in deficits
    }

    ships = []

    # 4. Solve each independent component using MCMF.
    for component_arcs in components.values():

        suppliers = sorted({
            sp
            for sp, _, _, _ in component_arcs
        })

        destinations = sorted({
            pid
            for _, pid, _, _ in component_arcs
        })

        supplier_index = {
            sp: 3 + i
            for i, sp in enumerate(suppliers)
        }

        destination_index = {
            pid: 3 + len(suppliers) + i
            for i, pid in enumerate(destinations)
        }

        net = MCMF(
            3 + len(suppliers) + len(destinations)
        )

        S, T, DUMMY = 0, 1, 2

        # Supplier capacities.
        for sp in suppliers:
            net.add(
                S,
                supplier_index[sp],
                supply(sp),
                0.0,
            )

        # Total demand in this component.
        need = sum(
            deficit_info[pid][0]
            for pid in destinations
        )

        # Dummy supplier represents unmet demand.
        net.add(S, DUMMY, need, 0.0)

        edge_ids = []

        # Real supplier-to-destination connections.
        for sp, pid, route_cost, route_capacity in component_arcs:

            amount = min(
                supply(sp),
                deficit_info[pid][0],
                route_capacity,
            )

            if amount <= 0:
                continue

            edge_id = net.add(
                supplier_index[sp],
                destination_index[pid],
                amount,
                route_cost * unit_cost,
            )

            edge_ids.append(
                (edge_id, sp, pid, amount)
            )

        # Destination demand and shortage penalties.
        for pid in destinations:
            deficit = deficit_info[pid][0]

            penalty = (
                60.0
                * RES_IMPORTANCE[r]
                * (1 + planets[pid].importance / 10)
            )

            net.add(
                DUMMY,
                destination_index[pid],
                deficit,
                penalty,
            )

            net.add(
                destination_index[pid],
                T,
                deficit,
                0.0,
            )

        # Run minimum-cost flow.
        net.run(S, T, need)

        st.nodes += net.pops

        # 5. Extract actual shipments.
        for edge_id, sp, pid, original_capacity in edge_ids:
            sent = original_capacity - net.cap[edge_id]

            if sent > 0:
                ships.append(
                    (
                        sp,
                        pid,
                        r,
                        int(sent),
                        deficit_info[pid][1],
                    )
                )

    return ships
