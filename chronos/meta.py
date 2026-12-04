"""Meta-optimization layer: chooses algorithms / parameters from problem size,
time budget, urgency and uncertainty. Every decision is logged for the report."""


class Config:
    def __init__(self, **kw):
        self.astar = True           # False -> plain Dijkstra
        self.pareto = True          # Pareto routing for the most urgent missions
        self.pareto_max = 200
        self.sa = True              # greedy -> SA
        self.repair = True          # + constraint repair
        self.incremental = True     # False -> full re-planning after every event (naive baseline)
        self.knap = "dp"            # "dp" | "greedy"
        self.knap_units = 1000
        self.knap_items = 2000
        self.knap_factor = 2.0
        self.flow_k = 6             # suppliers per deficit (pruning)
        self.K = 6                  # candidate crafts per mission
        self.alloc_days = 30
        self.sa_share = .35         # share of the time budget given to SA
        self.sa_iter_per_mission = 2000
        self.event_sa_ms = 15
        self.max_supply_factor = 1.0
        self.auto = True            # let Meta override the parameters above
        for k, v in kw.items():
            setattr(self, k, v)

    def copy(self, **kw):
        c = Config()
        c.__dict__.update(self.__dict__)
        c.__dict__.update(kw)
        return c


class Meta:
    def __init__(self, cfg, st):
        self.cfg, self.st, self.log = cfg, st, []

    def note(self, s):
        self.log.append(s)

    def decide(self, gal, budget):
        c = self.cfg
        if not c.auto:
            return
        n, nm = len(gal.planets), len(gal.missions)
        if n < 30:
            c.astar = False
            self.note(f"n={n}<30: plain Dijkstra (A* heuristic overhead not worth it)")
        else:
            self.note(f"n={n}: A* with consistent euclidean-ratio heuristic")
        per_mission = budget / max(1, nm)
        if per_mission < 0.004:
            c.pareto, c.sa = False, False
            self.note(f"budget/mission={per_mission*1000:.1f}ms: Pareto & SA disabled, greedy only")
        elif per_mission < 0.02:
            c.pareto_max = 20
            self.note("tight budget: Pareto routing limited to 20 missions")
        if n > 50000:
            c.flow_k, c.K = 4, 4
            self.note("n>50k: flow_k=4, K=4 candidate crafts")
        items = len(gal.facilities)
        if items * c.knap_units > 3e7:
            c.knap_items = 1000
            self.note("large knapsack: DP restricted to 1000 best-ratio items")
        self.note(f"knapsack: {'exact DP over compressed budget axis' if c.knap=='dp' else 'greedy ratio'}")
        self.note(f"mission scheduling: greedy -> {'SA ' if c.sa else ''}{'-> repair ' if c.repair else ''}"
                  f"(SA share {c.sa_share:.0%} of {budget:.0f}s)")
        self.note("events: incremental re-planning via edge->mission index" if c.incremental
                  else "events: FULL re-planning (baseline)")