"""Infrastructure under a budget = 0/1 knapsack.
Exact DP on a compressed budget axis + LP (fractional) upper bound to certify the gap."""
import math

W_VALUE = (3.0, 2.0, 2.0, 1.5, 1.5)      # weights of (pop, resources, economy, science, territory)
ENERGY_PENALTY = 0.3


def facility_value(f):
    return (W_VALUE[0] * f.v_pop + W_VALUE[1] * f.v_res + W_VALUE[2] * f.v_econ
            + W_VALUE[3] * f.v_sci + W_VALUE[4] * f.v_terr - ENERGY_PENALTY * f.energy)


def fractional_bound(items, budget):
    """items sorted by value/cost desc. Greedy fractional fill = LP optimum = upper bound."""
    ub, left = 0.0, budget
    for _, v, c, _ in items:
        if c <= left:
            ub += v
            left -= c
        else:
            ub += v * left / c
            break
    return ub


def knapsack_dp(weights, values, units):
    """dp[b] = best value with weight budget b. Returns (best, chosen indices, cells)."""
    n = len(weights)
    dp = [0.0] * (units + 1)
    keep = [bytearray(units + 1) for _ in range(n)]
    cells = 0
    for i in range(n):
        c, v, row = weights[i], values[i], keep[i]
        if c > units:
            continue
        for b in range(units, c - 1, -1):
            nv = dp[b - c] + v
            if nv > dp[b]:
                dp[b] = nv
                row[b] = 1
        cells += units - c + 1
    chosen, b = [], units
    for i in range(n - 1, -1, -1):
        if keep[i][b]:
            chosen.append(i)
            b -= weights[i]
    return dp[units], chosen[::-1], cells


def knapsack_bb(items, budget, node_limit=3_000_000):
    """Exact Branch & Bound. items = [(ratio, value, cost, obj)] sorted by ratio desc.
    Bound = fractional (LP) relaxation of the remaining items; prune if val + bound <= incumbent.
    Incumbent starts from the greedy solution. Returns (best_value, chosen_items, nodes, proven_optimal)."""
    n = len(items)
    vals = [it[1] for it in items]
    costs = [it[2] for it in items]
    best, best_set, left = 0.0, [], budget
    for i in range(n):                                # greedy incumbent
        if costs[i] <= left:
            best += vals[i]
            best_set.append(i)
            left -= costs[i]
    nodes = 0
    stack = [(0, budget, 0.0, ())]
    exact = True
    while stack:
        i, left, val, chosen = stack.pop()
        nodes += 1
        if nodes > node_limit:
            exact = False
            break
        if val > best:
            best, best_set = val, list(chosen)
        if i >= n:
            continue
        ub, r, j = val, left, i                       # fractional bound over items i..n-1
        while j < n:
            if costs[j] <= r:
                ub += vals[j]
                r -= costs[j]
            else:
                ub += vals[j] * r / costs[j]
                break
            j += 1
        if ub <= best + 1e-12:
            continue
        stack.append((i + 1, left, val, chosen))                      # skip item i  (explored last)
        if costs[i] <= left:
            stack.append((i + 1, left - costs[i], val + vals[i], chosen + (i,)))   # take (explored first)
    return best, [items[i] for i in best_set], nodes, exact


def select_infrastructure(facs, budget, horizon_days, cfg, st):
    items = []
    for f in facs:
        if f.time > horizon_days or f.cost > budget:
            continue
        v = facility_value(f)
        if v > 0:
            items.append((v / f.cost, v, f.cost, f))
    items.sort(key=lambda x: -x[0])
    N = len(items)
    ub = fractional_bound(items, budget)
    st.dp_naive += N * int(budget)
    bb_nodes, bb_exact = 0, None
    if cfg.knap == "greedy" or N == 0:
        chosen, left, kept = [], budget, N
        for _, v, c, f in items:
            if c <= left:
                chosen.append(f)
                left -= c
        cells = 0
    elif cfg.knap == "bb" or (cfg.knap == "auto" and N <= cfg.bb_max_items):
        _, sel, bb_nodes, bb_exact = knapsack_bb(items, budget)
        chosen, kept, cells = [x[3] for x in sel], N, 0
        st.dp_cells += bb_nodes                       # B&B nodes play the role of 'states'
    else:
        kept_items, cum = [], 0.0
        for it in items:                     # search-space reduction: only best-ratio prefix
            if len(kept_items) >= cfg.knap_items or cum > cfg.knap_factor * budget:
                break
            kept_items.append(it)
            cum += it[2]
        scale = budget / cfg.knap_units
        weights = [max(1, round(it[2] / scale)) for it in kept_items]       # nearest unit (no bias)
        values = [it[1] for it in kept_items]
        _, idx, cells = knapsack_dp(weights, values, cfg.knap_units)
        sel = [kept_items[i] for i in idx]
        # repair 1: rounding may overshoot the true budget -> drop the worst-ratio items
        sel.sort(key=lambda x: -x[0])
        while sel and sum(x[2] for x in sel) > budget:
            sel.pop()
        # repair 2: spend the leftover budget greedily on the best unused items
        used = {id(x[3]) for x in sel}
        left = budget - sum(x[2] for x in sel)
        for it in items:
            if id(it[3]) not in used and it[2] <= left:
                sel.append(it)
                left -= it[2]
        chosen = [x[3] for x in sel]
        kept = len(kept_items)
    st.dp_cells += cells
    value = sum(facility_value(f) for f in chosen)
    comp = lambda a: sum(getattr(f, a) for f in chosen)
    return dict(chosen=chosen, value=value, cost=sum(f.cost for f in chosen), ub=ub,
                gap=(ub - value) / ub if ub else 0.0, candidates=N, kept=kept, cells=cells, bb_nodes=bb_nodes, bb_exact=bb_exact,
                econ=comp("v_econ"), sci=comp("v_sci"), terr=comp("v_terr"),
                pop=comp("v_pop"), res=comp("v_res"))