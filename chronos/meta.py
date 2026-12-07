
"""Meta-optimization layer: chooses algorithms and parameters based on
problem size, time budget, urgency and uncertainty.

Every automatic decision is recorded for the final report.
"""

import math


class Config:
    """Configuration of the Chronos Nexus optimisation algorithms."""

    def __init__(self, **kw):
        # Routing
        self.astar = True
        self.pareto = True
        self.pareto_max = 200

        # Scheduling
        self.sa = True
        self.repair = True
        self.incremental = True
        self.edf = True

        # Knapsack
        self.knap = "auto"
        self.bb_max_items = 60
        self.knap_units = 1000
        self.knap_items = 2000
        self.knap_factor = 2.0

        # Genetic algorithm
        self.ga = True
        self.ga_share = 0.15
        self.ga_pop = 24

        # A* acceleration
        self.alt = True
        self.alt_min = 3000
        self.alt_k = 8

        # Time and search limits
        self.defer_frac = 0.45
        self.sa_share = 0.35
        self.sa_iter_per_mission = 2000
        self.event_sa_ms = 15
        self.search_limit = 600

        # Resource allocation
        self.flow_k = 6
        self.K = 6
        self.alloc_days = 30
        self.max_supply_factor = 1.0

        # Memory limit (None means no explicit limit)
        self.mem_budget_mb = None

        # Automatic configuration
        self.auto = True

        # Apply user-provided configuration.
        unknown = set(kw) - set(self.__dict__)

        if unknown:
            names = ", ".join(sorted(unknown))
            raise TypeError(
                f"Unknown configuration parameter(s): {names}"
            )

        for key, value in kw.items():
            setattr(self, key, value)

        self.validate()

    def validate(self):
        """Validate all configuration values."""

        # Boolean settings
        boolean_fields = (
            "astar",
            "pareto",
            "sa",
            "repair",
            "incremental",
            "edf",
            "ga",
            "alt",
            "auto",
        )

        for key in boolean_fields:
            if not isinstance(getattr(self, key), bool):
                raise ValueError(f"{key} must be a boolean")

        # Positive integer settings
        positive_int_fields = (
            "pareto_max",
            "bb_max_items",
            "knap_units",
            "knap_items",
            "ga_pop",
            "alt_k",
            "sa_iter_per_mission",
            "search_limit",
            "flow_k",
            "K",
            "alloc_days",
        )

        for key in positive_int_fields:
            value = getattr(self, key)

            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"{key} must be a positive integer"
                )

        # Non-negative integer settings
        non_negative_int_fields = (
            "alt_min",
            "event_sa_ms",
        )

        for key in non_negative_int_fields:
            value = getattr(self, key)

            if type(value) is not int or value < 0:
                raise ValueError(
                    f"{key} must be a non-negative integer"
                )

        # Knapsack strategy
        if not isinstance(self.knap, str):
            raise ValueError(
                "knap must be 'auto', 'dp', 'bb' or 'greedy'"
            )

        if self.knap not in ("auto", "dp", "bb", "greedy"):
            raise ValueError(
                "knap must be 'auto', 'dp', 'bb' or 'greedy'"
            )

        # Positive finite numeric settings
        positive_float_fields = (
            "knap_factor",
        )

        for key in positive_float_fields:
            value = getattr(self, key)

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(
                    f"{key} must be a positive finite number"
                )

        # Ratios between 0 and 1
        ratio_fields = (
            "ga_share",
            "defer_frac",
            "sa_share",
            "max_supply_factor",
        )

        for key in ratio_fields:
            value = getattr(self, key)

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(
                    f"{key} must be a finite number between 0 and 1"
                )

        # Optional memory budget
        if self.mem_budget_mb is not None:
            value = self.mem_budget_mb

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(
                    "mem_budget_mb must be None or a positive finite number"
                )

    def copy(self, **kw):
        """Return an independent configuration with optional overrides."""

        values = self.__dict__.copy()
        values.update(kw)

        return Config(**values)


class Meta:
    """Select algorithms and parameters according to problem characteristics."""

    def __init__(self, cfg, st):
        self.cfg = cfg
        self.st = st
        self.log = []

    def note(self, message):
        """Record a meta-optimization decision."""
        self.log.append(message)

    def decide(self, gal, budget):
        """Choose algorithms and parameters for the current galaxy."""

        if (
            isinstance(budget, bool)
            or not isinstance(budget, (int, float))
            or not math.isfinite(budget)
            or budget <= 0
        ):
            raise ValueError(
                "budget must be a positive finite number"
            )

        c = self.cfg

        if not c.auto:
            self.note(
                "automatic meta-optimization disabled; "
                "using manual configuration"
            )
            return

        n = len(gal.planets)
        nm = len(gal.missions)

        # Routing algorithm selection.
        if n < 30:
            c.astar = False

            self.note(
                f"n={n}<30: plain Dijkstra "
                "(A* heuristic overhead not worth it)"
            )
        else:
            self.note(
                f"n={n}: A* with consistent euclidean-ratio heuristic"
            )

        # Time budget allocation.
        per_mission = budget / max(1, nm)

        if per_mission < 0.004:
            c.pareto = False
            c.sa = False

            self.note(
                f"budget/mission={per_mission * 1000:.1f}ms: "
                "Pareto and SA disabled, greedy only"
            )

        elif per_mission < 0.02:
            c.pareto_max = min(c.pareto_max, 20)

            self.note(
                "tight budget: Pareto routing limited to "
                f"{c.pareto_max} missions"
            )

        # ALT landmark heuristic.
        if c.alt and n >= c.alt_min and c.astar:
            self.note(
                f"n={n}>={c.alt_min}: ALT preprocessing "
                f"({c.alt_k} landmarks) strengthens the A* heuristic"
            )
        else:
            c.alt = False

        # Genetic algorithm selection.
        if nm > 3000 or nm < 10:
            c.ga = False

            self.note(
                f"M={nm}: GA disabled "
                "(memoised GA is used for 10<=M<=3000)"
            )

        # Extreme galaxy configuration.
        if n > 50000:
            c.flow_k = 4
            c.K = 4
            c.max_supply_factor = 0.3
            c.search_limit = 300

            self.note(
                "n>50k (Extreme regime): flow_k=4, K=4, "
                "supply missions capped at 0.3*M, search limit 300"
            )

        # Knapsack optimisation.
        items = len(gal.facilities)

        if items * c.knap_units > 3e7:
            c.knap_items = min(c.knap_items, 1000)

            self.note(
                "large knapsack: DP restricted to "
                f"{c.knap_items} best-ratio items"
            )

        if c.knap == "auto":
            self.note(
                "knapsack: exact Branch&Bound if "
                f"<= {c.bb_max_items} candidates, "
                "else DP over compressed budget axis"
            )
        else:
            self.note(f"knapsack: {c.knap}")

        # Scheduling pipeline.
        stages = ["greedy"]

        if c.ga:
            stages.append("GA")

        if c.sa:
            stages.append("SA")

        if c.repair:
            stages.append("repair")

        pipeline = " -> ".join(stages)

        scheduling_note = (
            f"mission scheduling: {pipeline}"
        )

        if c.sa:
            scheduling_note += (
                f" (SA share {c.sa_share:.0%} of {budget:.0f}s)"
            )

        self.note(scheduling_note)

        # Dynamic event handling.
        if c.incremental:
            self.note(
                "events: incremental re-planning via edge->mission index"
            )
        else:
            self.note(
                "events: FULL re-planning (baseline)"
            )
