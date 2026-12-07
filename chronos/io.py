"""Galaxy input/output (JSON), with strict validation of external instances."""
import json
import math

from .generator import EVENT_TYPES
from .model import (Craft, Edge, Event, Facility, Galaxy, Graph, Mission, NR, Planet)

FORMAT = "chronos-galaxy/1"
_EVENT_NAMES = {n for n, _ in EVENT_TYPES}


def galaxy_to_dict(gal):
    g = gal.graph
    edges = []
    for u, nb in enumerate(g.adj):
        for v, e in nb.items():
            if u < v:
                edges.append(dict(u=u, v=v, dist=e.dist, time=e.etime, tstd=e.tstd, fuel=e.fuel, risk=e.risk,
                                  cap=e.cap, rel=e.rel, wormhole=bool(e.worm)))
    return dict(
        format=FORMAT, horizon=gal.horizon, infra_horizon=gal.infra_horizon, budget=gal.budget, seed=gal.seed,
        planets=[dict(x=g.xs[p.id], y=g.ys[p.id], kind=p.kind, pop=p.pop, tech=p.tech, defense=p.defense,
                      importance=p.importance, prod=p.prod, cons=p.cons, stock=p.stock, cap=p.cap)
                 for p in gal.planets],
        edges=edges,
        crafts=[dict(loc=c.loc, cap=c.cap, fuel_cap=c.fuel_cap, speed=c.speed, avail=c.avail, rel=c.rel,
                     opcost=c.opcost, caps=sorted(c.caps)) for c in gal.crafts],
        missions=[dict(o=m.o, d=m.d, res=m.res, amount=m.amount, deadline=m.deadline, release=m.release,
                       priority=m.priority, importance=m.importance, need=m.need) for m in gal.missions],
        facilities=[dict(pid=f.pid, kind=f.kind, cost=f.cost, time=f.time, v_pop=f.v_pop, v_res=f.v_res,
                         v_econ=f.v_econ, v_sci=f.v_sci, v_terr=f.v_terr, energy=f.energy)
                    for f in gal.facilities],
        events=[dict(time=e.time, type=e.type, sev=e.sev) for e in gal.events])


def save_galaxy(gal, path):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(galaxy_to_dict(gal), fh, separators=(",", ":"), allow_nan=False)


def _need(d, key, where):
    if not isinstance(d, dict):
        raise ValueError(f"{where}: must be a JSON object")
    if key not in d:
        raise ValueError(f"{where}: missing field '{key}'")
    return d[key]


def _number(value, where, *, minimum=None, maximum=None, strict_min=False, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}: must be a number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{where}: must be finite (NaN/Infinity are not allowed)")
    if integer and not isinstance(value, int):
        raise ValueError(f"{where}: must be an integer")
    if minimum is not None and (value <= minimum if strict_min else value < minimum):
        op = ">" if strict_min else ">="
        raise ValueError(f"{where}: must be {op} {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{where}: must be <= {maximum}")
    return int(value) if integer else float(value)


def _string(value, where, *, optional=False):
    if not isinstance(value, str) or (not optional and not value.strip()):
        raise ValueError(f"{where}: must be a non-empty string")
    return value


def _vec(v, where):
    if not isinstance(v, list) or len(v) != NR:
        raise ValueError(f"{where}: must be a list of {NR} non-negative numbers")
    return [_number(x, f"{where}[{i}]", minimum=0) for i, x in enumerate(v)]


def _array(d, key, where, default=None):
    value = d.get(key, default)
    if not isinstance(value, list):
        raise ValueError(f"{where}.{key}: must be a list")
    return value


def galaxy_from_dict(d):
    """Build and strictly validate a Galaxy (finite numbers, types, ranges and ids)."""
    if not isinstance(d, dict):
        raise ValueError("root: must be a JSON object")
    if d.get("format") != FORMAT:
        raise ValueError(f"unsupported format {d.get('format')!r}, expected {FORMAT!r}")

    horizon = _number(d.get("horizon", 720.0), "horizon", minimum=0, strict_min=True)
    infra_horizon = _number(d.get("infra_horizon", 30.0), "infra_horizon", minimum=0, strict_min=True)
    budget = _number(d.get("budget", 0.0), "budget", minimum=0)
    seed = _number(d.get("seed", 1), "seed", integer=True)

    P = _array(d, "planets", "root")
    if not P:
        raise ValueError("galaxy needs at least one planet")
    n = len(P)
    g, planets = Graph(), []
    for i, p in enumerate(P):
        w = f"planet {i}"
        x = _number(_need(p, "x", w), f"{w}.x")
        y = _number(_need(p, "y", w), f"{w}.y")
        pop = _number(_need(p, "pop", w), f"{w}.pop", minimum=0, integer=True)
        tech = _number(p.get("tech", 1), f"{w}.tech", minimum=0, integer=True)
        defense = _number(p.get("defense", 0), f"{w}.defense", minimum=0, integer=True)
        importance = _number(p.get("importance", 1.0), f"{w}.importance", minimum=0)
        kind = _string(p.get("kind", "colony"), f"{w}.kind")
        prod, cons = _vec(_need(p, "prod", w), w + ".prod"), _vec(_need(p, "cons", w), w + ".cons")
        stock, cap = _vec(_need(p, "stock", w), w + ".stock"), _vec(_need(p, "cap", w), w + ".cap")
        if any(s > c for s, c in zip(stock, cap)):
            raise ValueError(f"{w}: stock cannot exceed storage cap")
        g.add_node(x, y)
        planets.append(Planet(id=i, kind=kind, pop=pop, tech=tech, defense=defense, importance=importance,
                              prod=prod, cons=cons, stock=stock, cap=cap))

    seen = set()
    for k, e in enumerate(_array(d, "edges", "root")):
        w = f"edge {k}"
        u = _number(_need(e, "u", w), f"{w}.u", minimum=0, maximum=n-1, integer=True)
        v = _number(_need(e, "v", w), f"{w}.v", minimum=0, maximum=n-1, integer=True)
        if u == v:
            raise ValueError(f"{w}: endpoints cannot be equal")
        key = (min(u, v), max(u, v))
        if key in seen:
            raise ValueError(f"{w}: duplicate edge {key}")
        seen.add(key)
        dist = _number(_need(e, "dist", w), f"{w}.dist", minimum=0)
        etime = _number(_need(e, "time", w), f"{w}.time", minimum=0)
        tstd = _number(e.get("tstd", 0.1 * etime), f"{w}.tstd", minimum=0)
        fuel = _number(_need(e, "fuel", w), f"{w}.fuel", minimum=0)
        risk = _number(_need(e, "risk", w), f"{w}.risk", minimum=0, maximum=1)
        edge_cap = _number(_need(e, "cap", w), f"{w}.cap", minimum=0)
        rel = _number(_need(e, "rel", w), f"{w}.rel", minimum=0, maximum=1)
        worm = e.get("wormhole", False)
        if not isinstance(worm, bool):
            raise ValueError(f"{w}.wormhole: must be boolean")
        d0 = math.hypot(g.xs[u] - g.xs[v], g.ys[u] - g.ys[v])
        g.connect(u, v, Edge(u, v, d0, dist, etime, tstd, fuel, risk, edge_cap, rel, worm))

    crafts = []
    for i, c in enumerate(_array(d, "crafts", "root")):
        w = f"craft {i}"
        loc = _number(_need(c, "loc", w), f"{w}.loc", minimum=0, maximum=n-1, integer=True)
        cap_ = _number(_need(c, "cap", w), f"{w}.cap", minimum=0, strict_min=True)
        fuel_cap = _number(_need(c, "fuel_cap", w), f"{w}.fuel_cap", minimum=0, strict_min=True)
        speed = _number(_need(c, "speed", w), f"{w}.speed", minimum=0, strict_min=True)
        avail = _number(c.get("avail", 0.0), f"{w}.avail", minimum=0)
        rel = _number(c.get("rel", 0.95), f"{w}.rel", minimum=0, maximum=1)
        opcost = _number(c.get("opcost", 0.1), f"{w}.opcost", minimum=0)
        caps = c.get("caps", [])
        if not isinstance(caps, list) or any(not isinstance(x, str) or not x.strip() for x in caps):
            raise ValueError(f"{w}.caps: must be a list of non-empty strings")
        crafts.append(Craft(id=i, loc=loc, cap=cap_, fuel_cap=fuel_cap, speed=speed, avail=avail, rel=rel,
                            opcost=opcost, caps=frozenset(caps), alive=True))
    if not crafts:
        raise ValueError("galaxy needs at least one spacecraft")

    missions = []
    for i, m in enumerate(_array(d, "missions", "root")):
        w = f"mission {i}"
        o = _number(_need(m, "o", w), f"{w}.o", minimum=0, maximum=n-1, integer=True)
        dest = _number(_need(m, "d", w), f"{w}.d", minimum=0, maximum=n-1, integer=True)
        res = _number(_need(m, "res", w), f"{w}.res", minimum=0, maximum=NR-1, integer=True)
        amount = _number(_need(m, "amount", w), f"{w}.amount", minimum=0, strict_min=True)
        deadline = _number(_need(m, "deadline", w), f"{w}.deadline", minimum=0)
        release = _number(m.get("release", 0.0), f"{w}.release", minimum=0)
        priority = _number(_need(m, "priority", w), f"{w}.priority", minimum=1, integer=True)
        importance = _number(_need(m, "importance", w), f"{w}.importance", minimum=1, integer=True)
        need = m.get("need")
        if need is not None:
            _string(need, f"{w}.need")
        missions.append(Mission(id=i, o=o, d=dest, res=res, amount=amount, deadline=deadline, release=release,
                                priority=priority, importance=importance, need=need, kind="order", val=priority*importance,
                                status="planned"))

    facs = []
    for i, f in enumerate(_array(d, "facilities", "root", [])):
        w = f"facility {i}"
        pid = _number(_need(f, "pid", w), f"{w}.pid", minimum=0, maximum=n-1, integer=True)
        cost = _number(_need(f, "cost", w), f"{w}.cost", minimum=0, strict_min=True)
        time = _number(f.get("time", 0.0), f"{w}.time", minimum=0)
        vals = {key: _number(f.get(key, 0.0), f"{w}.{key}",
                             minimum=0 if key != "energy" else None) for key in
                ("v_pop", "v_res", "v_econ", "v_sci", "v_terr", "energy")}
        kind = _string(f.get("kind", "?"), f"{w}.kind")
        facs.append(Facility(pid=pid, kind=kind, cost=cost, time=time, **vals))

    events = []
    for i, e in enumerate(_array(d, "events", "root", [])):
        w = f"event {i}"
        typ = _string(_need(e, "type", w), f"{w}.type")
        if typ not in _EVENT_NAMES:
            raise ValueError(f"{w}: unknown type {typ!r}")
        time = _number(_need(e, "time", w), f"{w}.time", minimum=0, maximum=horizon)
        sev = _number(e.get("sev", 0.5), f"{w}.sev", minimum=0, maximum=1)
        events.append(Event(time=time, type=typ, sev=sev))
    events.sort(key=lambda e: e.time)

    return Galaxy(graph=g, planets=planets, crafts=crafts, missions=missions, facilities=facs, budget=budget,
                  events=events, horizon=horizon, infra_horizon=infra_horizon, seed=seed)


def _reject_constant(value):
    raise ValueError(f"invalid JSON numeric constant {value!r}; NaN and Infinity are not allowed")


def load_galaxy(path):
    with open(path, encoding="utf-8") as fh:
        return galaxy_from_dict(json.load(fh, parse_constant=_reject_constant))