"""Shortage prediction and exact piecewise-linear stock simulation."""
from .model import NR


def predict_shortages(planets, horizon_days):
    """Days until stock hits zero = stock / -(prod-cons) for every planet/resource with net<0."""
    out = []
    for p in planets:
        for r in range(NR):
            net = p.prod[r] - p.cons[r]
            if net < 0:
                d = p.stock[r] / -net
                if d <= horizon_days:
                    out.append((d, p.id, r))
    out.sort()
    return out


def simulate_stock(stock, cap, prod, cons, events, T):
    """Stock evolution over [0,T] days. events = sorted (t, kind, a, b):
    kind 0 -> rates change to (prod=a, cons=b); kind 1 -> stock += a (delivery / pickup).
    Returns (shortage_units, shortage_days, waste_units, final_stock). O(#events)."""
    t, short, sdays, waste = 0.0, 0.0, 0.0, 0.0

    def advance(s, dt, prod, cons):
        nonlocal short, sdays, waste
        if dt <= 0:
            return s
        net = prod - cons
        s1 = s + net * dt
        if net >= 0:
            if s1 > cap:
                waste += s1 - cap
                s1 = cap
        elif s1 < 0:
            tz = s / -net
            sdays += dt - tz
            short += -s1
            s1 = 0.0
        return s1

    for (te, kind, a, b) in events:
        if te > T:
            break
        stock = advance(stock, te - t, prod, cons)
        t = max(t, te)
        if kind == 0:
            prod, cons = a, b
        else:
            stock += a
            if stock > cap:
                waste += stock - cap
                stock = cap
            elif stock < 0:
                stock = 0.0
    stock = advance(stock, T - t, prod, cons)
    return short, sdays, waste, stock