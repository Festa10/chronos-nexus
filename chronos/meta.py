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
        self.knap = "auto"          # "auto" | "dp" | "bb" | "greedy"
        self.bb_max_items = 60      # auto: exact Branch&Bound when few candidates
        self.edf = True             # EDF-neighbourhood insertion positions (False = all positions)
        self.ga = True              # genetic algorithm stage (greedy -> GA -> SA -> repair)
        self.ga_share = .15
        self.ga_pop = 24
        self.alt = True             # ALT landmark heuristic for A* (cargo profile)
        self.alt_min = 3000         # ... when the galaxy has at least this many planets
        self.alt_k = 8
        self.defer_frac = .45        # after this share of the budget remaining missions are deferred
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
        self.search_limit = 600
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
        if c.alt and n >= c.alt_min and c.astar:
            self.note(f"n={n}>={c.alt_min}: ALT preprocessing ({c.alt_k} landmarks) strengthens the A* heuristic")
        else:
            c.alt = False
        if nm > 3000 or nm < 10:
            c.ga = False
            self.note(f"M={nm}: GA disabled (memoised GA is used for 10<=M<=3000)")
        if n > 50000:
            c.flow_k, c.K, c.max_supply_factor = 4, 4, .3
            c.search_limit = 300
            self.note("n>50k (Extreme regime): flow_k=4, K=4, supply missions capped at 0.3*M, search limit 300")
        items = len(gal.facilities)
        if items * c.knap_units > 3e7:
            c.knap_items = 1000
            self.note("large knapsack: DP restricted to 1000 best-ratio items")
        self.note("knapsack: exact Branch&Bound if <=60 candidates, else DP over compressed budget axis"
                  if c.knap == "auto" else f"knapsack: {c.knap}")
        self.note(f"mission scheduling: greedy -> {'GA -> ' if c.ga else ''}{'SA ' if c.sa else ''}{'-> repair ' if c.repair else ''}"
                  f"(SA share {c.sa_share:.0%} of {budget:.0f}s)")
        self.note("events: incremental re-planning via edge->mission index" if c.incremental
                  else "events: FULL re-planning (baseline)")