"""Mission scheduling.

Model: each craft executes an ordered sequence of missions. Objective per craft
  sum_m  val_m * timeliness_m * P(success)_m  -  opcost * busy_time.
Pipeline (hybrid): greedy construction -> simulated annealing with DELTA evaluation
(only the <=2 touched crafts are re-simulated) -> constraint repair.
Dynamic part: inverted index  edge -> missions  gives O(#affected) invalidation."""
import math
import time
from collections import defaultdict
from .model import *
from .routing import astar, dijkstra, pareto_routes, pick_route


class CraftGrid:
    """Uniform grid for 'k nearest feasible crafts' queries (search-space reduction)."""

    def __init__(self, g, crafts, cell):
        self.g, self.cell = g, max(cell, 1e-9)
        self.b = defaultdict(list)
        for c in crafts:
            self.b[(int(g.xs[c.loc] // self.cell), int(g.ys[c.loc] // self.cell))].append(c)

    def near(self, x, y, k, ok, maxr=8):
        cx, cy = int(x // self.cell), int(y // self.cell)
        found = []
        for r in range(maxr + 1):
            cells = [(cx, cy)] if r == 0 else (
                [(cx + i, cy + j) for i in range(-r, r + 1) for j in (-r, r)]
                + [(cx + i, cy + j) for j in range(-r + 1, r) for i in (-r, r)])
            for cell in cells:
                for c in self.b.get(cell, ()):
                    if ok(c):
                        found.append(((self.g.xs[c.loc] - x) ** 2 + (self.g.ys[c.loc] - y) ** 2, c.id))
            if len(found) >= k and r >= 1:
                break
        found.sort()
        return [cid for _, cid in found[:k]]


class Sched:
    def __init__(self, g, crafts, st, cfg, rng, horizon, stations=frozenset()):
        self.g, self.st, self.cfg, self.rng, self.horizon = g, st, cfg, rng, horizon
        self.stations = stations                 # nodes where a craft can refuel
        self.traces = {"sa": [], "ga": []}       # convergence curves (time, iteration, value)
        self.record = True                       # engine switches it off after the main planning phase
        self.C = {c.id: c for c in crafts}
        self.M, self.route, self.cands, self.owner = {}, {}, {}, {}
        self.seq = {c.id: [] for c in crafts}
        self.cval = {c.id: 0.0 for c in crafts}
        self.cend = {c.id: (c.avail, c.loc) for c in crafts}
        self.index = defaultdict(set)        # edge key -> mission ids using it
        self.rcache = {}                     # (o,d,profile) -> Route | None
        S = max(max(g.xs, default=1.0), max(g.ys, default=1.0))
        self.grid = CraftGrid(g, crafts, S / max(1.0, math.sqrt(len(crafts) / 2)))

    # ---------------------------------------------------------------- routes
    def profile(self, m):
        return "emergency" if m.priority >= 8 else "cargo"

    def make_route(self, m):
        prof = self.profile(m)
        key = (m.o, m.d, prof)
        if key in self.rcache:
            return self.rcache[key]
        w = PROFILES[prof]
        fn = astar if self.cfg.astar else dijkstra
        r = fn(self.g, m.o, m.d, w, self.st)
        if r is not None and self.cfg.pareto and m.priority >= 9 and self.npareto < self.cfg.pareto_max:
            self.npareto += 1
            r = pick_route(pareto_routes(self.g, m.o, m.d, w, ref=r, st=self.st), 0.8 * (m.deadline - m.release))
        if r is not None:
            r.maxleg = self.max_leg(r)
        self.rcache[key] = r
        return r

    npareto = 0

    def max_leg(self, r):
        """Largest fuel need between two refuelling points (origin and station nodes)."""
        acc = mx = 0.0
        for i, e in enumerate(r.edges):
            acc += e.fuel
            if acc > mx:
                mx = acc
            if r.path[i + 1] in self.stations:
                acc = 0.0
        return mx

    def find_cands(self, m, r):
        ok = lambda c: c.alive and (m.need is None or m.need in c.caps) and c.fuel_cap >= r.maxleg
        return self.grid.near(self.g.xs[m.o], self.g.ys[m.o], self.cfg.K, ok)

    def add_index(self, mid, r):
        for k in r.keys:
            self.index[k].add(mid)

    def drop_index(self, mid):
        r = self.route.get(mid)
        if r is not None:
            for k in r.keys:
                s = self.index.get(k)
                if s:
                    s.discard(mid)

    def add_mission(self, m):
        self.M[m.id] = m
        self.owner[m.id] = None
        r = self.make_route(m)
        self.route[m.id] = r
        self.st.naive_cands += len(self.C)
        if r is None:
            m.status = "unroutable"
            self.cands[m.id] = []
            return False
        self.add_index(m.id, r)
        self.cands[m.id] = self.find_cands(m, r)
        return True

    # ------------------------------------------------------------ evaluation
    def step(self, c, t, loc, m):
        r, xs, ys = self.route[m.id], self.g.xs, self.g.ys
        pos = math.hypot(xs[loc] - xs[m.o], ys[loc] - ys[m.o]) * TPD / c.speed
        t += pos
        if t < m.release:
            t = m.release
        start = t
        trips = math.ceil(m.amount / c.cap)
        stops = max(0, math.ceil(r.fuel / c.fuel_cap) - 1)          # refuelling stops per leg
        t += (r.ptime / c.speed + REFUEL_H * stops) * (2 * trips - 1)
        late = t - m.deadline
        tm = 1.0 if late <= 0 else max(0.0, 1 - late / max(12.0, .3 * m.deadline))
        pf = r.psucc * c.rel
        return m.val * tm * pf - c.opcost * (t - start + pos), t, m.d, start, tm, pf, pos

    def seq_value(self, c, seq):
        t, loc, tot = c.avail, c.loc, 0.0
        M, step = self.M, self.step
        for mid in seq:
            g, t, loc = step(c, t, loc, M[mid])[:3]
            tot += g
        return tot

    def recompute(self, cid):
        c, t, loc, tot = self.C[cid], self.C[cid].avail, self.C[cid].loc, 0.0
        for mid in self.seq[cid]:
            g, t, loc = self.step(c, t, loc, self.M[mid])[:3]
            tot += g
        self.cval[cid], self.cend[cid] = tot, (t, loc)

    def total_value(self):
        return sum(self.cval.values())

    # ---------------------------------------------------------- construction
    def append_best(self, mid):
        m, best = self.M[mid], (1e-9, None, None)
        for cid in self.cands.get(mid, ()):
            c = self.C[cid]
            if not c.alive:
                continue
            t, loc = self.cend[cid]
            res = self.step(c, t, loc, m)
            self.st.cands += 1
            if res[0] > best[0]:
                best = (res[0], cid, res)
        if best[1] is None:
            return False
        _, cid, res = best
        self.seq[cid].append(mid)
        self.owner[mid] = cid
        self.cval[cid] += res[0]
        self.cend[cid] = (res[1], res[2])
        return True

    def greedy(self, mids):
        for mid in sorted(mids, key=lambda i: (-self.M[i].priority, self.M[i].deadline)):
            if self.route.get(mid) is not None and self.owner.get(mid) is None:
                self.append_best(mid)

    def positions(self, seq, m):
        n = len(seq)
        if n <= 4 or not self.cfg.edf:                  # edf=False -> try EVERY position (ablation)
            return range(n + 1)
        p = n
        for i, x in enumerate(seq):
            if self.M[x].deadline > m.deadline:
                p = i
                break
        return sorted({max(0, p - 1), p, min(n, p + 1), n})     # EDF neighbourhood only

    def insert_best(self, mid):
        m, best = self.M[mid], (1e-9, None, None)
        for cid in self.cands.get(mid, ()):
            c = self.C[cid]
            if not c.alive:
                continue
            seq, base = self.seq[cid], self.cval[cid]
            for p in self.positions(seq, m):
                v = self.seq_value(c, seq[:p] + [mid] + seq[p:])
                self.st.cands += 1
                if v - base > best[0]:
                    best = (v - base, cid, p)
        if best[1] is None:
            return False
        _, cid, p = best
        self.seq[cid].insert(p, mid)
        self.owner[mid] = cid
        self.recompute(cid)
        return True

    def insert_all(self, mids):
        for mid in sorted(mids, key=lambda i: (-self.M[i].priority, self.M[i].deadline)):
            if self.route.get(mid) is not None and self.owner.get(mid) is None:
                self.insert_best(mid)

    def unassign(self, mid):
        cid = self.owner.get(mid)
        if cid is not None:
            self.seq[cid].remove(mid)
            self.owner[mid] = None
            self.recompute(cid)

    # ------------------------------------------------------ simulated annealing
    def anneal(self, mids, time_limit, max_iters):
        rng, M = self.rng, self.M
        mids = [i for i in mids if self.cands.get(i)]
        if not mids or time_limit <= 0:
            return 0
        t0 = time.perf_counter()
        T0 = .05 * sum(M[i].val for i in mids) / len(mids)
        T, it, touched = T0, 0, set()
        snap = ({k: list(v) for k, v in self.seq.items()}, dict(self.owner), dict(self.cval))
        start_total = val_now = sum(self.cval.values())
        tr = self.traces["sa"] if self.record else []
        tr.append((0.0, 0, start_total))
        while it < max_iters:
            if it % 128 == 0:
                if it % 1024 == 0 and it:
                    tr.append((time.perf_counter() - t0, it, val_now))
                frac = (time.perf_counter() - t0) / time_limit
                if frac >= 1:
                    break
                T = T0 * (1 - frac) + 1e-3
            it += 1
            mid = rng.choice(mids)
            cur = self.owner.get(mid)
            cl = self.cands[mid]
            k = rng.randrange(len(cl) + 1)
            new = cl[k] if k < len(cl) else None
            if new is None and cur is None:
                continue
            if new is not None and not self.C[new].alive:
                continue
            aff = {}
            if cur is not None:
                aff[cur] = [x for x in self.seq[cur] if x != mid]
            if new is not None:
                base = aff[cur] if new == cur else list(self.seq[new])
                pos = rng.randrange(len(base) + 1)
                aff[new] = base[:pos] + [mid] + base[pos:]
            delta, vals = 0.0, {}
            for cid, sq in aff.items():
                v = self.seq_value(self.C[cid], sq)
                vals[cid] = v
                delta += v - self.cval[cid]
            if delta >= 0 or rng.random() < math.exp(delta / T):
                for cid, sq in aff.items():
                    self.seq[cid], self.cval[cid] = sq, vals[cid]
                    touched.add(cid)
                self.owner[mid] = new
                val_now += delta
        self.st.sa_iters += it
        for cid in touched:
            self.recompute(cid)
        if self.total_value() < start_total:          # SA never returns something worse
            self.seq, self.owner, self.cval = snap
            for cid in touched:
                self.recompute(cid)
        tr.append((time.perf_counter() - t0, it, self.total_value()))
        return it

    # ------------------------------------------------------ genetic algorithm
    def genetic(self, mids, time_limit, pop=24, max_gens=10 ** 9, mut=.03):
        """GA over assignments. Chromosome: mission -> (craft | None, sort-key); a craft executes
        its missions ordered by key. Operators: craft-based crossover, tournament(3), 1-3 gene mutation,
        elitism(2). Fitness is MEMOISED per (craft, sequence): children inherit most crafts
        unchanged from a parent, so only the changed crafts are re-simulated. The initial population
        contains the greedy solution => the GA can never return something worse."""
        rng = self.rng
        mids = [i for i in mids if self.cands.get(i)]
        if not mids or time_limit <= 0:
            return 0
        base = {}
        for cid, seq in self.seq.items():
            for k, mid in enumerate(seq):
                base[mid] = (cid, float(k))
        for mid in mids:
            base.setdefault(mid, (None, rng.random() * 3))
        memo, perf, t0 = {}, time.perf_counter, time.perf_counter()
        keymax = max(5.0, max((len(s) for s in self.seq.values()), default=1) + 2.0)

        def groups(ch):
            gr = {}
            for mid, (cid, key) in ch.items():
                if cid is not None:
                    gr.setdefault(cid, []).append((key, mid))
            return {cid: tuple(m for _, m in sorted(lst)) for cid, lst in gr.items()}

        def fit(ch):
            tot = 0.0
            for cid, seq in groups(ch).items():
                k = (cid, seq)
                v = memo.get(k)
                if v is None:
                    v = self.seq_value(self.C[cid], seq)
                    memo[k] = v
                    self.st.cands += 1
                tot += v
            return tot

        def mutate(ch):
            ch = dict(ch)
            for _ in range(rng.randint(1, 3)):                     # small, local mutations
                mid = rng.choice(mids)
                cl = self.cands[mid]
                k = rng.randrange(len(cl) + 1)
                ch[mid] = (cl[k] if k < len(cl) else None, rng.random() * keymax)
            return ch

        popu = [base] + [mutate(base) for _ in range(pop - 1)]
        fits = [fit(c) for c in popu]
        start = fits[0]
        tr = self.traces["ga"] if self.record else []
        tr.append((0.0, 0, start))
        gen = 0
        while gen < max_gens and perf() - t0 < time_limit:
            gen += 1
            order = sorted(range(pop), key=lambda i: -fits[i])
            newp, newf = [popu[order[0]], popu[order[1]]], [fits[order[0]], fits[order[1]]]   # elitism
            while len(newp) < pop:
                a = max(rng.sample(range(pop), 3), key=lambda i: fits[i])
                b = max(rng.sample(range(pop), 3), key=lambda i: fits[i])
                # craft-based crossover: child = parent A, but for a random ~30% of crafts the
                # assignment+order of parent B is inherited (keeps whole sequences intact)
                pa, pb = popu[a], popu[b]
                sub = {cid for cid in self.seq if rng.random() < .3}
                child = dict(pa)
                for m, gene in pb.items():
                    if gene[0] in sub:
                        child[m] = gene
                child = mutate(child)
                newp.append(child)
                newf.append(fit(child))
            popu, fits = newp, newf
            if len(memo) > 300000:
                memo.clear()
            tr.append((perf() - t0, gen, max(fits)))
        self.st.sa_iters += gen * pop                       # generations*population = states
        best = max(range(pop), key=lambda i: fits[i])
        if fits[best] > start + 1e-9:
            gr = groups(popu[best])
            for cid in self.seq:
                self.seq[cid] = list(gr.get(cid, ()))
            self.owner = {m: None for m in self.owner}
            for cid, seq in self.seq.items():
                for mid in seq:
                    self.owner[mid] = cid
            for cid in self.seq:
                self.recompute(cid)
        return gen

    # ------------------------------------------------------------- repair
    def repair_craft(self, cid):
        """Constraint repair: drop missions whose removal improves the craft (they became
        infeasible/late after an event) and try to place them elsewhere."""
        dropped = []
        c = self.C[cid]
        for mid in list(self.seq[cid]):
            sq = [x for x in self.seq[cid] if x != mid]
            if self.seq_value(c, sq) > self.cval[cid] + 1e-9:
                self.unassign(mid)
                dropped.append(mid)
        self.insert_all(dropped)
        return dropped

    def repair_all(self):
        for cid in list(self.seq):
            if self.seq[cid]:
                self.repair_craft(cid)
        self.insert_all([m for m in self.M if self.owner[m] is None and self.M[m].status == "planned"])

    # ------------------------------------------------------- dynamic part
    def reroute(self, mids):
        """Recompute routes ONLY for the affected missions. Returns (changed, dropped)."""
        for mid in mids:
            self.drop_index(mid)
            self.rcache.pop((self.M[mid].o, self.M[mid].d, self.profile(self.M[mid])), None)
        changed, dropped, owners = [], [], set()
        for mid in mids:
            m = self.M[mid]
            r = self.make_route(m)
            self.route[mid] = r
            if r is None:
                self.unassign(mid)
                m.status = "unroutable"
                self.cands[mid] = []
                dropped.append(mid)
                continue
            self.add_index(mid, r)
            self.cands[mid] = self.find_cands(m, r)
            cid = self.owner.get(mid)
            if cid is not None and cid not in self.cands[mid] and not self._feasible(cid, m, r):
                self.unassign(mid)
            elif cid is not None:
                owners.add(cid)
            changed.append(mid)
        for cid in owners:
            self.recompute(cid)
        return changed, dropped

    def _feasible(self, cid, m, r):
        c = self.C[cid]
        return c.alive and c.fuel_cap >= r.maxleg and (m.need is None or m.need in c.caps)

    def commit(self, T, cids, blocked=(), destroyed=None):
        """Freeze every mission that STARTED before T on the given crafts and realise its outcome
        (Bernoulli success with prob. pf, Gaussian travel time). Returns result tuples."""
        out = []
        rng = self.rng
        for cid in cids:
            c, seq = self.C[cid], self.seq[cid]
            if not seq:
                continue
            t, loc, k = c.avail, c.loc, 0
            for mid in seq:
                m = self.M[mid]
                _, t2, loc2, start, tm, pf, pos = self.step(c, t, loc, m)
                if start > T:
                    break
                k += 1
                t, loc = t2, loc2
                r = self.route[mid]
                trips = math.ceil(m.amount / c.cap)
                legs = 2 * trips - 1
                stops = max(0, math.ceil(r.fuel / c.fuel_cap) - 1)
                act = (max(.5 * r.time, rng.gauss(r.time, math.sqrt(r.tvar))) / c.speed + REFUEL_H * stops) * legs
                end_act = start + act
                late = end_act - m.deadline
                tm_r = 1.0 if late <= 0 else max(0.0, 1 - late / max(12.0, .3 * m.deadline))
                fuel = r.fuel * legs
                dist = r.dist * legs + pos * c.speed / TPD
                cost = FUEL_PRICE * fuel + c.opcost * (t2 - start + pos)
                if t2 > self.horizon:
                    ok, status = False, "unfinished"
                elif (t2 > T and (mid in blocked or cid == destroyed)):
                    ok, status = False, "failed"
                else:
                    ok = rng.random() < pf
                    status = "done" if ok else "failed"
                m.status = status
                out.append((mid, cid, start, end_act, ok, m.val * tm_r if ok else 0.0, fuel, dist, cost, pf,
                            status, late > 0, m.val * tm_r * pf))        # [12] = expected value (no noise)
                self.drop_index(mid)
                self.owner[mid] = None
            if k:
                del seq[:k]
                c.avail, c.loc = t, loc
                self.recompute(cid)
        return out