
"""Civilization engine: orchestrates all algorithms, handles events, computes the score."""
import gc
import math
import random
import time
from collections import defaultdict

from .model import *
from .generator import make_planet, make_edge, make_mission
from .routing import astar, dijkstra
from .flow import allocate
from .infra import select_infrastructure
from .predict import predict_shortages, simulate_stock
from .scheduler import Sched
from .meta import Config, Meta
from .stats import Stats
from .memory import peak_memory_mb


# Score weights (justification in README): survival dominates, then resource security.
WS = dict(
    survival=400,
    security=200,
    missions=150,
    infra=150,
    waste=40,
    cost=40,
    risk=30,
    fail=20,
    compute=30
)


class Engine:
    def __init__(self, gal, cfg=None, budget=60.0, seed=1):
        self.gal, self.g, self.P = gal, gal.graph, gal.planets
        self.cfg = cfg or Config()
        self.st = Stats()
        self.rng = random.Random(seed)
        self.budget = budget
        self.meta = Meta(self.cfg, self.st)

        self.tl = defaultdict(list)
        self.pin, self.pout = {}, {}

        self.next_mid = max((m.id for m in gal.missions), default=-1) + 1
        self.mids = []
        self.results = []
        self.log = []

        self.t0 = time.perf_counter()
        self.unrouted = 0
        self.deferred = 0
        self.deferred_val = 0.0

        # Memory budget monitoring
        self.mem_exceeded = False
        self.memory_peak_mb = None

        self.eload = {}
        self.cap_blocked = 0
        self.stations = frozenset(
            p.id for p in gal.planets if p.kind == "station"
        )

    def check_memory_budget(self):
        """Check peak process memory and enable graceful degradation if needed."""
        limit = getattr(self.cfg, "mem_budget_mb", None)

        if limit is None:
            return

        self.memory_peak_mb = peak_memory_mb()

        if self.memory_peak_mb is None:
            return

        if self.memory_peak_mb > limit:
            self.mem_exceeded = True

            self.meta.log.append(
                f"MEMORY BUDGET: peak memory "
                f"{self.memory_peak_mb:.2f} MB exceeds "
                f"limit {limit:.2f} MB. "
                f"Reducing workload and deferring lower-priority missions."
            )

    # ------------------------------------------------------------------ run
    def run(self):
        gc.collect()
        gc.freeze()

        old_thr = gc.get_threshold()
        gc.set_threshold(200000, 20, 20)

        try:
            return self._run()
        finally:
            gc.set_threshold(*old_thr)
            gc.unfreeze()

    def elapsed(self):
        return time.perf_counter() - self.t0

    def _run(self):
        t = time.perf_counter()
        self.meta.decide(self.gal, self.budget)

        # Check memory before expensive planning stages.
        self.check_memory_budget()

        self.pred_infra()
        self.st.t["infra"] = time.perf_counter() - t

        t = time.perf_counter()
        self.sched = Sched(
            self.g,
            self.gal.crafts,
            self.st,
            self.cfg,
            self.rng,
            self.gal.horizon,
            self.stations
        )

        if self.cfg.alt:
            t_alt = time.perf_counter()
            self.g.build_alt(PROFILES["cargo"], self.cfg.alt_k)
            self.st.t["alt_preprocessing"] = time.perf_counter() - t_alt

        if self.mem_exceeded:
            # Skip optional resource allocation under memory pressure.
            self.ships_total = 0
            self.supply = []
        else:
            self.phase_allocate()

        self.st.t["allocate"] = time.perf_counter() - t

        t = time.perf_counter()
        self.phase_schedule()
        self.st.t["schedule"] = time.perf_counter() - t

        t = time.perf_counter()
        self.sample_route_baseline()
        gc.collect()
        gc.freeze()

        self.phase_events()
        self.st.t["events"] = time.perf_counter() - t

        self.finish()
        self.st.t["total"] = self.elapsed()

        return self.report

    def pred_infra(self):
        self.infra = select_infrastructure(
            self.gal.facilities,
            self.gal.budget,
            self.gal.infra_horizon,
            self.cfg,
            self.st
        )
        self.pred = predict_shortages(self.P, 60)

    # ---------------------------------------------------------- allocation
    def mk_supply(self, sh, now):
        src, dst, r, amt, dl = sh

        pr = (
            10 if (r in CRITICAL and dl - now < 96)
            else (8 if r in CRITICAL else 5)
        )
        imp = max(1, min(10, int(self.P[dst].importance)))

        m = Mission(
            id=self.next_mid,
            o=src,
            d=dst,
            res=r,
            amount=amt,
            deadline=dl,
            release=now,
            priority=pr,
            importance=imp,
            need=None,
            kind="supply",
            val=pr * imp,
            status="planned"
        )

        self.next_mid += 1
        self.pin[(dst, r)] = self.pin.get((dst, r), 0) + amt
        self.pout[(src, r)] = self.pout.get((src, r), 0) + amt

        return m

    def phase_allocate(self):
        w = PROFILES["cargo"]
        ships = []

        cap = int(
            self.cfg.max_supply_factor *
            max(50, len(self.gal.missions))
        )
        per_res = max(30, int(1.5 * cap / NR))

        for r in range(NR):
            ships += allocate(
                self.g,
                self.P,
                r,
                self.cfg.alloc_days,
                self.cfg.flow_k,
                w,
                self.st,
                count_naive=True,
                max_deficits=per_res,
                search_limit=self.cfg.search_limit
            )

        ships.sort(key=lambda s: s[4])

        self.ships_total = len(ships)
        self.supply = [
            self.mk_supply(s, 0.0)
            for s in ships[:cap]
        ]

    def stock_at(self, pid, r, Th):
        p = self.P[pid]

        ev = sorted(
            e for e in self.tl.get((pid, r), ())
            if e[0] <= Th / 24
        )

        return simulate_stock(
            p.stock[r],
            p.cap[r],
            p.prod[r],
            p.cons[r],
            ev,
            Th / 24
        )[3]

    def request(self, pids, rs, now, extra=None, deadline=None):
        # Avoid additional allocation while memory is exceeded.
        if self.mem_exceeded:
            return []

        new = []

        for r in rs:
            ships = allocate(
                self.g,
                self.P,
                r,
                self.cfg.alloc_days,
                self.cfg.flow_k,
                PROFILES["cargo"],
                self.st,
                stock_of=lambda pid, r=r: self.stock_at(pid, r, now),
                only=pids,
                extra=extra,
                planned_in=self.pin,
                planned_out=self.pout,
                now=now,
                deadline=deadline,
                search_limit=self.cfg.search_limit
            )

            new += [
                self.mk_supply(s, now)
                for s in ships
            ]

        for m in new:
            self.add(m)

        self.sched.insert_all([m.id for m in new])

        if self.cfg.sa and self.elapsed() < self.budget:
            self.sched.anneal(
                [m.id for m in new],
                self.cfg.event_sa_ms / 1000,
                400
            )

        return new

    def add(self, m):
        self.mids.append(m.id)

        if not self.sched.add_mission(m):
            self.unplan(m)
        elif m.kind == "supply":
            self.admit_capacity(m)

    def unbook(self, m):
        """Release the capacity booked by a supply mission on its current route."""
        r = self.sched.route.get(m.id)

        if r is not None and m.kind == "supply":
            for e in r.edges:
                self.eload[e.key] = (
                    self.eload.get(e.key, 0.0) - m.amount
                )

    def rebook(self, mids):
        for mid in mids:
            m = self.sched.M[mid]

            if (
                m.kind == "supply"
                and m.status == "planned"
                and self.sched.route.get(mid) is not None
            ):
                self.admit_capacity(m)

    def admit_capacity(self, m):
        """Enforce route-capacity constraints for planner-controlled supply flows."""
        Td = self.gal.horizon / 24
        r = self.sched.route[m.id]

        room = min(
            (
                e.cap * Td - self.eload.get(e.key, 0.0)
                for e in r.edges
            ),
            default=m.amount
        )

        amt = min(m.amount, room)

        if amt < 1:
            self.cap_blocked += 1
            self.unplan(m)
            self.sched.unassign(m.id)
            self.sched.drop_index(m.id)
            self.sched.route[m.id] = None
            self.sched.cands[m.id] = []
            m.status = "cap_blocked"
            return

        if amt < m.amount:
            diff = m.amount - amt

            self.pin[(m.d, m.res)] = (
                self.pin.get((m.d, m.res), 0) - diff
            )
            self.pout[(m.o, m.res)] = (
                self.pout.get((m.o, m.res), 0) - diff
            )

            m.amount = amt

        for e in r.edges:
            self.eload[e.key] = (
                self.eload.get(e.key, 0.0) + m.amount
            )

    def unplan(self, m):
        if m.kind == "supply":
            self.pin[(m.d, m.res)] = (
                self.pin.get((m.d, m.res), 0) - m.amount
            )
            self.pout[(m.o, m.res)] = (
                self.pout.get((m.o, m.res), 0) - m.amount
            )

    # ------------------------------------------------------------ scheduling
    def phase_schedule(self):
        sc, cfg = self.sched, self.cfg

        allm = sorted(
            list(self.gal.missions) + self.supply,
            key=lambda m: (-m.priority, m.deadline)
        )

        routed = []

        # Under memory pressure, schedule only the highest-priority half.
        if self.mem_exceeded:
            max_missions = max(1, (len(allm) + 1) // 2)
        else:
            max_missions = len(allm)

        for i, m in enumerate(allm):
            if (
                i >= max_missions
                or self.elapsed() > cfg.defer_frac * self.budget
            ):
                m.status = "deferred"
                self.deferred += 1
                self.deferred_val += m.val
                self.unplan(m)
                continue

            self.add(m)
            routed.append(m.id)

        ids = routed

        sc.greedy(ids)
        self.v_greedy = sc.total_value()

        # Skip expensive optimization algorithms under memory pressure.
        if (
            not self.mem_exceeded
            and cfg.ga
            and self.elapsed() < self.budget
        ):
            lim = min(
                cfg.ga_share * self.budget,
                max(0.05, self.budget - self.elapsed()) * 0.3
            )
            sc.genetic(ids, lim, pop=cfg.ga_pop)

        self.v_ga = sc.total_value()

        if (
            not self.mem_exceeded
            and cfg.sa
            and self.elapsed() < self.budget
        ):
            limit = min(
                cfg.sa_share * self.budget,
                max(0.05, self.budget - self.elapsed()) * 0.5
            )

            sc.anneal(
                ids,
                limit,
                cfg.sa_iter_per_mission * max(1, len(ids))
            )

        self.v_sa = sc.total_value()

        if cfg.repair and not self.mem_exceeded:
            sc.repair_all()

        self.v_final = sc.total_value()

        # Event-time local SA must not pollute convergence curves.
        sc.record = False

    def sample_route_baseline(self):
        """Measure Dijkstra/A* node ratio on a sample."""
        ms = [
            m for m in self.sched.M.values()
            if self.sched.route.get(m.id) is not None
        ]

        if not ms:
            return

        sample = self.rng.sample(ms, min(30, len(ms)))
        a = d = 0

        for m in sample:
            s1, s2 = Stats(), Stats()

            astar(
                self.g,
                m.o,
                m.d,
                PROFILES["cargo"],
                s1
            )

            dijkstra(
                self.g,
                m.o,
                m.d,
                PROFILES["cargo"],
                s2
            )

            a += s1.nodes
            d += s2.nodes

        self.st.naive_route_factor = max(
            1.0,
            d / max(1, a)
        )

        self.st.naive_cands += 0

    # ----------------------------------------------------------- bookkeeping
    def commit(self, T, cids, blocked=(), destroyed=None):
        res = self.sched.commit(
            T,
            list(cids),
            blocked,
            destroyed
        )

        for r in res:
            self.results.append(r)

            mid, cid, start, end, ok = r[:5]
            m = self.sched.M[mid]

            if m.kind == "supply":
                self.tl[(m.o, m.res)].append(
                    (start / 24, 1, -m.amount, 0)
                )

                if ok:
                    self.tl[(m.d, m.res)].append(
                        (end / 24, 1, m.amount, 0)
                    )
                else:
                    self.unplan(m)

        return res

    def set_rates(self, pid, r, t, prod, cons):
        p, lst = self.P[pid], self.tl[(pid, r)]

        if not any(e[1] == 0 for e in lst):
            lst.append(
                (0.0, 0, p.prod[r], p.cons[r])
            )

        lst.append((t / 24, 0, prod, cons))

        p.prod[r], p.cons[r] = prod, cons

    # --------------------------------------------------------------- events
    def phase_events(self):
        for ev in self.gal.events:
            if ev.time > self.gal.horizon:
                break

            t = time.perf_counter()
            info = self.handle(ev)
            dt = time.perf_counter() - t

            self.st.events += 1
            self.st.replan_times.append(dt)
            self.st.naive_replan += len(self.sched.M) * self.cfg.K

            self.log.append(
                dict(
                    time=round(ev.time, 1),
                    type=ev.type,
                    ms=round(dt * 1000, 2),
                    **info
                )
            )

    def pick_used_edge(self, worm=False):
        """Choose an available edge from a planned route, if one exists."""
        sc = self.sched

        # Prefer an edge that is actually used by a planned mission.
        for _ in range(60):
            if not self.mids:
                break

            mid = self.rng.choice(self.mids)
            route = sc.route.get(mid)

            if route is None or not route.edges:
                continue

            if sc.M[mid].status != "planned":
                continue

            candidates = [
                edge for edge in route.edges
                if edge.avail and (edge.worm or not worm)
            ]

            if candidates:
                return self.rng.choice(candidates)

        # Safe fallback: scan the graph without assuming every node has neighbours.
        for neighbours in self.g.adj:
            for edge in neighbours.values():
                if edge.avail and (edge.worm or not worm):
                    return edge

        return None

    def handle(self, ev):
        T, ty, sc = ev.time, ev.type, self.sched

        if ty in (
            "route_blocked",
            "wormhole_collapse",
            "pirates",
            "route_danger"
        ):
            e = self.pick_used_edge(
                worm=(ty == "wormhole_collapse")
            )

            if e is None:
                return dict(
                    affected=0,
                    skipped="no available route edge"
                )

            fail = ty != "route_danger"

            if fail:
                e.avail = False
            else:
                e.risk = min(.9, e.risk + .4 * ev.sev)
                e.rel = max(.5, e.rel - .05)

            aff = set(sc.index.get(e.key, ()))
            return self.replan(aff, T, fail)

        if ty in ("craft_destroyed", "mech_failure"):
            busy = [
                cid for cid, seq in sc.seq.items()
                if seq and sc.C[cid].alive
            ]

            if busy:
                cid = self.rng.choice(busy)
            elif sc.C:
                cid = self.rng.choice(list(sc.C))
            else:
                return dict(
                    affected=0,
                    skipped="no available spacecraft"
                )

            return self.craft_event(cid, T, ty, ev.sev)

        if ty == "new_mission":
            m = make_mission(
                self.next_mid,
                self.g,
                self.P,
                self.rng,
                now=T,
                prio=self.rng.choice([9, 10])
            )

            self.next_mid += 1
            self.add(m)
            sc.insert_all([m.id])

            return dict(
                affected=1,
                kept=len(sc.M) - 1
            )

        pid = self.rng.randrange(len(self.P))

        if (
            self.elapsed() > self.budget
            and ty in (
                "prod_drop",
                "pop_increase",
                "res_unavail",
                "new_colony"
            )
        ):
            return dict(
                affected=0,
                skipped="over time budget"
            )

        if ty == "prod_drop":
            r = self.rng.randrange(NR)
            p = self.P[pid]

            self.set_rates(
                pid,
                r,
                T,
                p.prod[r] * .4,
                p.cons[r]
            )

            new = self.request([pid], [r], T)

            return dict(
                affected=1,
                new_missions=len(new)
            )

        if ty == "res_unavail":
            r = self.rng.randrange(NR)
            p = self.P[pid]
            old = p.prod[r]

            self.set_rates(
                pid,
                r,
                T,
                0.0,
                p.cons[r]
            )

            new = self.request([pid], [r], T)

            self.set_rates(
                pid,
                r,
                T + 120,
                old,
                p.cons[r]
            )

            return dict(
                affected=1,
                new_missions=len(new)
            )

        if ty == "pop_increase":
            p = self.P[pid]

            for r in range(NR):
                self.set_rates(
                    pid,
                    r,
                    T,
                    p.prod[r],
                    p.cons[r] * (1 + ev.sev)
                )

            p.pop = int(p.pop * (1 + ev.sev))

            new = self.request(
                [pid],
                range(NR),
                T
            )

            return dict(
                affected=1,
                new_missions=len(new)
            )

        if ty == "med_emergency":
            p = self.P[pid]
            amt = max(50, p.pop * .02 * ev.sev)

            new = self.request(
                [pid],
                [4],
                T,
                extra={pid: amt},
                deadline=T + 48
            )

            return dict(
                affected=1,
                new_missions=len(new)
            )

        if ty == "new_colony":
            return self.new_colony(T)

        return dict(affected=0)

    def new_colony(self, T):
        g, rng = self.g, self.rng

        S = max(g.xs)
        x, y = rng.random() * S, rng.random() * S

        p = make_planet(len(self.P), rng)
        p.kind = "colony"
        p.importance = min(10.0, p.importance + 1)
        p.prod = [
            c * rng.uniform(.3, .6)
            for c in p.cons
        ]

        sample = rng.sample(
            range(len(self.P)),
            min(300, len(self.P))
        )

        sample.sort(
            key=lambda v: (
                (g.xs[v] - x) ** 2 +
                (g.ys[v] - y) ** 2
            )
        )

        nid = g.add_node(x, y)

        for v in sample[:3]:
            g.connect(
                nid,
                v,
                make_edge(g, nid, v, rng)
            )

        self.P.append(p)

        for r in range(NR):
            self.tl[(nid, r)] += [
                (0.0, 0, 0.0, 0.0),
                (T / 24, 0, p.prod[r], p.cons[r])
            ]

        new = self.request(
            [nid],
            range(NR),
            T
        )

        return dict(
            affected=1,
            new_missions=len(new)
        )

    def replan(self, aff, T, fail):
        """Incrementally re-plan only missions affected by the changed edge."""
        sc = self.sched

        if not self.cfg.incremental:
            return self.full_replan(T, aff, fail)

        owners = {
            sc.owner[m]
            for m in aff
            if sc.owner.get(m) is not None
        }

        self.commit(
            T,
            owners,
            blocked=aff if fail else ()
        )

        still = [
            m for m in aff
            if sc.M[m].status == "planned"
        ]

        for m in still:
            self.unbook(sc.M[m])

        _, dropped = sc.reroute(still)

        for m in dropped:
            self.unplan(sc.M[m])

        self.rebook(still)

        sc.insert_all([
            m for m in still
            if sc.owner.get(m) is None
        ])

        for cid in owners:
            if sc.C[cid].alive:
                sc.repair_craft(cid)

        if self.cfg.sa and self.elapsed() < self.budget and still:
            sc.anneal(
                still,
                self.cfg.event_sa_ms / 1000,
                400
            )

        return dict(
            affected=len(aff),
            rerouted=len(still),
            dropped=len(dropped),
            kept=len(sc.M) - len(still)
        )

    def full_replan(self, T, aff, fail):
        """Naive baseline: rebuild the whole schedule."""
        sc = self.sched

        self.commit(
            T,
            list(sc.C),
            blocked=aff if fail else ()
        )

        pend = [
            m for m, mm in sc.M.items()
            if mm.status == "planned"
        ]

        for m in pend:
            self.unbook(sc.M[m])
            sc.unassign(m)
            sc.drop_index(m)

        sc.rcache.clear()

        for m in pend:
            mm = sc.M[m]
            r = sc.make_route(mm)
            sc.route[m] = r

            if r is None:
                mm.status = "unroutable"
                sc.cands[m] = []
                continue

            sc.add_index(m, r)
            sc.cands[m] = sc.find_cands(mm, r)

        self.rebook(pend)

        sc.greedy([
            m for m in pend
            if sc.M[m].status == "planned"
        ])

        self.st.cands += 0

        return dict(
            affected=len(aff),
            rerouted=len(pend),
            dropped=0,
            kept=0
        )

    def craft_event(self, cid, T, ty, sev):
        sc = self.sched
        c = sc.C[cid]

        self.commit(
            T,
            [cid],
            destroyed=cid if ty == "craft_destroyed" else None
        )

        pending = list(sc.seq[cid])

        if ty == "craft_destroyed":
            c.alive = False

            for mid in pending:
                sc.unassign(mid)

            for mid in pending:
                sc.cands[mid] = [
                    x for x in sc.cands[mid]
                    if x != cid
                ]

                if not sc.cands[mid]:
                    sc.cands[mid] = sc.find_cands(
                        sc.M[mid],
                        sc.route[mid]
                    )

            sc.insert_all(pending)

        else:
            c.avail = max(c.avail, T) + 24 + 96 * sev
            sc.recompute(cid)
            sc.repair_craft(cid)

        return dict(
            affected=len(pending),
            rerouted=0,
            kept=len(sc.M) - len(pending)
        )

    # ---------------------------------------------------------------- finish
    def finish(self):
        T, sc = self.gal.horizon, self.sched

        self.commit(T, list(sc.C))

        M = sc.M

        done = [
            r for r in self.results
            if r[10] == "done"
        ]
        failed = [
            r for r in self.results
            if r[10] == "failed"
        ]
        unfinished = [
            r for r in self.results
            if r[10] == "unfinished"
        ]

        unsched = [
            m for m in M.values()
            if m.status in ("planned", "unroutable")
        ]

        offered = (
            sum(m.val for m in M.values()) + self.deferred_val
        ) or 1.0

        realised = sum(r[5] for r in self.results)
        expected = sum(r[12] for r in self.results)
        fuel = sum(r[6] for r in self.results)
        dist = sum(r[7] for r in self.results)
        tcost = sum(r[8] for r in self.results)
        exp_fail = sum(1 - r[9] for r in self.results)

        delivered = sum(M[r[0]].amount for r in done)
        late = sum(1 for r in done if r[11])

        # Resource side: exact simulation with and without our deliveries.
        Td = T / 24

        short = waste = loss = pop = dem_w = short_w = prod_tot = 0.0
        short0 = short_w0 = loss0 = 0.0

        for p in self.P:
            pop += p.pop
            sd_c = sd0_c = 0.0

            for r in range(NR):
                ev = sorted(
                    self.tl.get((p.id, r), ())
                )

                sh, sd, wa, _ = simulate_stock(
                    p.stock[r],
                    p.cap[r],
                    p.prod[r],
                    p.cons[r],
                    ev,
                    Td
                )

                ev0 = [
                    e for e in ev
                    if e[1] == 0
                ]

                sh0, sd0, _, _ = simulate_stock(
                    p.stock[r],
                    p.cap[r],
                    p.prod[r],
                    p.cons[r],
                    ev0,
                    Td
                )

                short += sh
                short_w += sh * RES_IMPORTANCE[r]
                short_w0 += sh0 * RES_IMPORTANCE[r]
                short0 += sh0
                waste += wa

                dem_w += (
                    p.cons[r] * Td * RES_IMPORTANCE[r]
                )
                prod_tot += p.prod[r] * Td

                if r in CRITICAL:
                    sd_c += sd
                    sd0_c += sd0

            loss += p.pop * .5 * sd_c / (3 * Td)
            loss0 += p.pop * .5 * sd0_c / (3 * Td)

        survival = 1 - loss / pop
        survival0 = 1 - loss0 / pop
        security = 1 - short_w / dem_w

        n_exec = len(self.results)
        comp = min(1.0, self.elapsed() / self.budget)
        inf = self.infra

        # Edge-capacity audit.
        load = {}

        for r in done:
            m = M[r[0]]

            if m.kind == "supply":
                for e in sc.route[m.id].edges:
                    load[e.key] = (
                        load.get(e.key, 0.0) + m.amount
                    )

        edge_cap = {}

        for r in done:
            for e in sc.route[r[0]].edges:
                edge_cap[e.key] = e.cap * Td

        over = sum(
            1 for k, v in load.items()
            if v > edge_cap[k]
        )

        max_util = max(
            (
                v / edge_cap[k]
                for k, v in load.items()
            ),
            default=0.0
        )

        quality = (
            WS["survival"] * survival
            + WS["security"] * security
            + WS["missions"] * expected / offered
            + WS["infra"] * (
                inf["value"] / inf["ub"]
                if inf["ub"] else 0
            )
            - WS["waste"] * min(
                1.0,
                waste / (prod_tot + 1)
            )
            - WS["cost"] * tcost / (
                tcost + 100 * len(done) + 1
            )
            - WS["risk"] * exp_fail / (n_exec + 1)
            - WS["fail"] * (
                len(failed) + len(unfinished)
            ) / (n_exec + 1)
        )

        score = quality - WS["compute"] * comp

        explored, naive, red = self.st.explored_vs_naive()
        rp = self.st.replan_times

        self.report = dict(
            score=score,
            score_quality=quality,
            expected_value=expected,
            survival=survival,
            survival_no_action=survival0,
            security=security,
            delivered=delivered,
            shortage_units=short,
            shortage_no_action=short0,
            waste=waste,
            completed=len(done),
            failed=len(failed),
            unfinished=len(unfinished),
            unscheduled=len(unsched),
            deferred=self.deferred,
            cap_blocked=self.cap_blocked,
            edge_overloaded=over,
            edge_max_util=max_util,
            edges_used=len(edge_cap),
            late=late,
            distance=dist,
            fuel=fuel,
            transport_cost=tcost,
            expected_failures=exp_fail,
            realised_value=realised,
            offered_value=offered,
            nodes=self.st.nodes,
            candidates=self.st.cands,
            states=explored,
            naive_states=naive,
            reduction_pct=red,
            events=self.st.events,
            avg_replan_ms=(
                1000 * sum(rp) / len(rp)
                if rp else 0.0
            ),
            total_time=self.elapsed(),
            v_greedy=self.v_greedy,
            v_ga=self.v_ga,
            v_sa=self.v_sa,
            v_final=self.v_final,
            traces=sc.traces,
            event_table=self.event_table(),
            infra=dict(
                value=inf["value"],
                ub=inf["ub"],
                gap=inf["gap"],
                cost=inf["cost"],
                bb_nodes=inf["bb_nodes"],
                bb_exact=inf["bb_exact"],
                n=len(inf["chosen"]),
                candidates=inf["candidates"],
                kept=inf["kept"]
            ),
            predicted_shortages=len(self.pred),
            supply_missions=len(self.supply),
            n_missions=len(M),
            n_planets=len(self.P),
            n_edges=self.g.n_edges,
            n_crafts=len(sc.C),
            phase_time=dict(self.st.t),
            meta=self.meta.log
        )

    def event_table(self):
        """Per-event-type statistics of the re-planning log."""
        agg = {}

        for e in self.log:
            a = agg.setdefault(
                e["type"],
                [0, 0.0, 0.0, 0]
            )

            a[0] += 1
            a[1] += e["ms"]
            a[2] = max(a[2], e["ms"])
            a[3] += e.get("affected", 0)

        return {
            k: dict(
                count=v[0],
                avg_ms=v[1] / v[0],
                max_ms=v[2],
                avg_affected=v[3] / v[0]
            )
            for k, v in sorted(agg.items())
        }

    def plan_dict(self, max_paths=3000):
        sc = self.sched

        return dict(
            summary={
                k: v
                for k, v in self.report.items()
                if k not in ("meta", "traces")
            },
            meta_decisions=self.meta.log,
            infrastructure=[
                dict(
                    planet=f.pid,
                    kind=f.kind,
                    cost=round(f.cost, 1)
                )
                for f in self.infra["chosen"]
            ],
            predicted_shortages=[
                dict(
                    planet=p,
                    resource=RES[r],
                    days=round(d, 1)
                )
                for d, p, r in self.pred[:200]
            ],
            missions=[
                dict(
                    id=r[0],
                    craft=r[1],
                    start=round(r[2], 1),
                    end=round(r[3], 1),
                    status=r[10],
                    kind=sc.M[r[0]].kind,
                    route_nodes=(
                        sc.route[r[0]].path
                        if i < max_paths else None
                    )
                )
                for i, r in enumerate(self.results)
            ],
            replanning=self.log
        )
