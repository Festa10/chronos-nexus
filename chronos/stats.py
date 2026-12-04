"""Counters used for the performance report and the search-space-reduction metric."""


class Stats:
    def __init__(self):
        self.nodes = 0            # graph nodes expanded (A*/Dijkstra/Pareto/flow searches)
        self.cands = 0            # candidate (craft, position) evaluations
        self.dp_cells = 0         # knapsack DP cells actually filled
        self.dp_naive = 0         # cells of the un-pruned DP
        self.arcs_used = 0        # transport arcs built
        self.arcs_naive = 0       # |deficits| x |suppliers| (complete bipartite graph)
        self.sa_iters = 0
        self.labels = 0           # Pareto labels created
        self.events = 0
        self.replan_times = []
        self.naive_route_factor = 1.0   # Dijkstra nodes / A* nodes (measured on a sample)
        self.naive_cands = 0
        self.naive_replan = 0
        self.t = {}

    @property
    def states(self):
        return self.nodes + self.cands + self.dp_cells + self.sa_iters + self.labels + self.arcs_used

    def explored_vs_naive(self):
        """Returns (explored, naive_estimate, reduction %)."""
        explored = self.states
        naive = (self.nodes * self.naive_route_factor + self.naive_cands + self.naive_replan
                 + self.dp_naive + self.arcs_naive + self.sa_iters + self.labels)
        naive = max(naive, explored)
        return explored, naive, 100.0 * (1 - explored / naive) if naive else 0.0