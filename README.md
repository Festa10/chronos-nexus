# Chronos Nexus
### Autonomous Interstellar Civilization Optimizer

**Author:** Festa Berisha  
**Project:** Algorithm Design  
**Language:** Python 3.14.10

---

## Overview

Chronos Nexus is an algorithmic simulation of an autonomous interstellar civilization. It models a large-scale galaxy consisting of planets, routes, missions, and spacecraft, and coordinates the activities required to maintain and expand the civilization.

The system combines graph algorithms, multi-objective routing, resource allocation, infrastructure selection, mission scheduling, prediction, and dynamic replanning. Its main objective is to maximize civilization performance while respecting computational budgets, resource availability, spacecraft capabilities, and operational constraints.

The project also includes a comprehensive experimental framework with automated tests, scalability experiments, algorithm comparisons, ablation studies, worst-case scenarios, CSV benchmark datasets, and generated visualizations.

---

## Main Features

- **Graph-based routing:** Dijkstra, Bidirectional Dijkstra, A*, and ALT landmark-based routing.
- **Multi-objective routing:** Pareto-based route selection considering different route criteria.
- **Resource allocation:** constrained allocation using flow-based optimization and supplier selection.
- **Infrastructure optimization:** selection of infrastructure under limited resources.
- **Knapsack optimization:** Greedy, Dynamic Programming, pruning, and Branch & Bound.
- **Mission scheduling:** scheduling using greedy strategies and optimization techniques.
- **Hybrid optimization:** combination of Genetic Algorithm (GA), Simulated Annealing (SA), and repair operations.
- **Dynamic replanning:** incremental plan updates in response to events.
- **Shortage prediction:** prediction of resource shortages and stock simulation.
- **Meta-optimization:** adaptive selection of algorithms and parameters.
- **Benchmarking:** scalability, convergence, pruning, ablation, and worst-case experiments.
- **Visualization:** automated generation of benchmark figures.

---

## Project Structure

```text
chronos-nexus/
│
├── chronos/
│   ├── calibrate.py
│   ├── engine.py
│   ├── flow.py
│   ├── generator.py
│   ├── infra.py
│   ├── io.py
│   ├── memory.py
│   ├── meta.py
│   ├── model.py
│   ├── predict.py
│   ├── routing.py
│   ├── scheduler.py
│   ├── stats.py
│   └── tests/
│
├── tests/
│   ├── test_core.py
│   ├── test_plots.py
│   └── test_robustness.py
│
├── results/
│   ├── scalability.csv
│   ├── routing_small.csv
│   ├── routing_medium.csv
│   ├── convergence_small.csv
│   ├── convergence_medium.csv
│   ├── pareto_pruning_small.csv
│   ├── pareto_pruning_medium.csv
│   ├── flow_pruning_small.csv
│   ├── flow_pruning_medium.csv
│   ├── knapsack_pruning.csv
│   ├── insertion_position_pruning.csv
│   ├── alt_landmarks.csv
│   ├── candidate_crafts_per_mission_k.csv
│   ├── events_by_type_small.csv
│   ├── events_by_type_medium.csv
│   ├── worst_case_a_star_on_a_maze.csv
│   ├── worst_case_branch_and_bound_subset_sum.csv
│   ├── worst_case_pareto_front_growth.csv
│   ├── worst_case_re_planning_hotspot.csv
│   └── hybrid_ablation_*.csv
│
├── figures/
│   ├── 00_summary.png
│   ├── fig1_scalability.png
│   ├── fig2_routing.png
│   ├── fig3_hybrid_medium_120_crafts_3_seeds.png
│   ├── fig3_hybrid_small_8_crafts_5_seeds.png
│   ├── fig4_convergence.png
│   ├── fig5_pruning.png
│   ├── fig6_events.png
│   └── fig7_worst_case.png
│
├── output/
│   └── plan.json
│
├── benchmark.py
├── main.py
└── plots.py
```

---

## Requirements and Execution

Recorded development and testing environment:

| Component | Version |
|---|---|
| Python | 3.14.10 |
| Test framework | Python `unittest` |

### Run the automated tests

```powershell
python -m unittest discover -s tests -v
```

### Run quick benchmarks

```powershell
python benchmark.py --quick
```

### Run the large benchmark suite

```powershell
python benchmark.py --large
```

### Generate figures

```powershell
python -c "import plots; plots.make_all('results', 'figures')"
```

### Run the simulation

```powershell
python main.py --size extreme
```

---

# Experimental Results

## 1. Automated Unit Tests

The automated test suite was executed using:

```powershell
python -m unittest discover -s tests -v
```

| Metric | Result |
|---|---:|
| Total tests | 37 |
| Passed | 37 |
| Failed | 0 |
| Errors | 0 |
| Success rate | 100% |

The tests cover:

- Core algorithm correctness.
- Routing algorithms.
- Resource allocation.
- Capacity and capability constraints.
- Mission scheduling.
- Dynamic replanning.
- Robustness and edge cases.
- Plotting and benchmark data selection.

**Result: 37 out of 37 tests passed.**

---

## 2. Quick Benchmark Results

The quick benchmark suite was executed using:

```powershell
python benchmark.py --quick
```

| Benchmark | Execution time | Score / Result |
|---|---:|---:|
| Tiny scenario | 2.90 s | 859.92 |
| Small scenario | 5.97 s | 859.68 |
| A* routing | 0.18 ms | Cost: 76.99 (optimal) |
| Hybrid optimization | — | Quality: 877.0 |
| Incremental replanning — uniform workload | 6.31 ms | — |
| Incremental replanning — second tested workload | 11.85 ms | — |

These values are the recorded quick-benchmark measurements and are separate from the larger simulation runs and CSV experiment datasets.

---

## 3. Scalability Benchmark

The repository contains `results/scalability.csv`, which records a separate scalability experiment across four problem sizes.

### Recorded results

| Dataset | Planets | Routes | Missions | Time (s) | Score | Survival |
|---|---:|---:|---:|---:|---:|---:|
| Tiny | 30 | 120 | 12 | 7.39 | 862.47 | 99.31% |
| Small | 100 | 500 | 50 | 12.96 | 866.81 | 99.67% |
| Medium | 1,000 | 10,000 | 500 | 41.36 | 853.92 | 99.65% |
| Large | 10,000 | 100,000 | 5,000 | 117.86 | 851.58 | 99.70% |

### Algorithmic performance

| Dataset | States explored | Estimated naive states | State reduction |
|---|---:|---:|---:|
| Tiny | 135,339 | 152,974 | 11.53% |
| Small | 335,097 | 692,045 | 51.58% |
| Medium | 1,647,199 | 43,976,265 | 96.25% |
| Large | 5,446,171 | 4,284,746,468 | 99.87% |

### Additional scalability metrics

| Dataset | Completed | Failed | Average replanning (ms) | Peak memory (MB) |
|---|---:|---:|---:|---:|
| Tiny | 49 | 5 | 2.76 | 28 |
| Small | 111 | 5 | 6.50 | 31 |
| Medium | 1,002 | 64 | 9.95 | 37 |
| Large | 9,909 | 628 | 9.45 | 134 |

The scalability experiment shows that the recorded state-space reduction increases with problem size, reaching approximately 99.87% in the Large dataset.

*Note: These are the independent measurements in `scalability.csv`; they are not the same execution as the LARGE simulation described later.*

---

## 4. Routing Algorithm Comparison

Routing experiments are stored in:

- `routing_small.csv`
- `routing_medium.csv`
- `alt_landmarks.csv`

### Small routing benchmark

| Algorithm | Average nodes expanded | Average time (ms) | Average cost | Optimal |
|---|---:|---:|---:|---|
| Dijkstra | 48.02 | 0.678 | 76.991 | Yes |
| Bidirectional Dijkstra | 30.79 | 0.697 | 76.991 | Yes |
| A* | 15.54 | 0.180 | 76.991 | Yes |
| Pareto (ε-bounded) | 226.90 | 6.345 | 5.6 routes/query | — |

A* achieved the lowest recorded execution time among the single-route algorithms in this small routing experiment.

### Medium routing benchmark

| Algorithm | Average nodes expanded | Average time (ms) | Average cost | Optimal |
|---|---:|---:|---:|---|
| Dijkstra | 487.65 | 13.606 | 142.624 | Yes |
| Bidirectional Dijkstra | 161.52 | 5.643 | 142.624 | Yes |
| A* | 211.79 | 4.457 | 142.624 | Yes |
| Pareto (ε-bounded) | 3,196.60 | 277.423 | 5.7 routes/query | — |

A* recorded the lowest average execution time among the single-route algorithms in this medium experiment, while all three single-route algorithms returned the same recorded route cost.

### ALT landmark preprocessing

The `alt_landmarks.csv` experiment compares standard shortest-path algorithms with ALT.

| Algorithm | Average nodes expanded | Average query time (ms) | Preprocessing (ms) | Optimal |
|---|---:|---:|---:|---|
| Dijkstra | 4,678.00 | 122.071 | 0 | Yes |
| Bidirectional Dijkstra | 999.82 | 28.271 | 0 | Yes |
| A* (Euclidean) | 1,293.60 | 34.745 | 0 | Yes |
| A* + ALT | 515.97 | 20.631 | 2,459.713 | Yes |

ALT expanded fewer nodes and achieved the lowest recorded query time in this experiment. Its preprocessing cost is reported separately and should be considered when evaluating total workload performance.

---

## 5. Pareto Routing and Pruning

The Pareto experiments evaluate how dominance checks, beam limits, and A* bounds affect the number of labels and execution time.

### Small dataset

| Variant | Average labels | Average time (ms) | Routes found |
|---|---:|---:|---:|
| Dominance only | 2,155.20 | 113.05 | 23.35 |
| Beam 5 | 1,003.65 | 26.02 | 5.55 |
| Bound 1.5×A* | 753.15 | 23.57 | 19.65 |
| Beam + bound (ours) | 479.90 | 9.67 | 5.40 |

### Medium dataset

| Variant | Average labels | Average time (ms) | Routes found |
|---|---:|---:|---:|
| Dominance only | 40,777.95 | 4,549.72 | 33.25 |
| Beam 5 | 22,157.75 | 545.68 | 5.80 |
| Bound 1.5×A* | 23,810.80 | 2,446.92 | 33.80 |
| Beam + bound (ours) | 11,726.65 | 279.79 | 5.80 |

The combined beam and bound strategy recorded the lowest execution time and average label count in both datasets.

There is a trade-off: the combined strategy returns fewer routes than dominance-only and bound-only variants. Runtime and route diversity should therefore be considered together rather than treating the fastest configuration as universally best.

---

## 6. Resource Allocation and Flow Pruning

The flow pruning experiments measure how the number of candidate suppliers per deficit affects shipped units and execution time.

### Small dataset

| Suppliers per deficit (K) | Units shipped | Time (ms) | Nodes | Arcs |
|---:|---:|---:|---:|---:|
| 1 | 71,985 | 6.60 | 707 | 71 |
| 2 | 96,287 | 10.72 | 1,138 | 142 |
| 4 | 135,774 | 16.20 | 2,629 | 284 |
| 6 | 145,797 | 27.53 | 4,320 | 426 |
| 12 | 172,418 | 52.41 | 14,319 | 852 |
| 30 | 172,418 | 111.97 | 19,275 | 2,130 |

### Medium dataset

| Suppliers per deficit (K) | Units shipped | Time (ms) | Nodes | Arcs |
|---:|---:|---:|---:|---:|
| 1 | 339,575 | 94.37 | 6,311 | 659 |
| 2 | 518,938 | 135.31 | 9,764 | 1,318 |
| 4 | 759,649 | 195.76 | 22,330 | 2,636 |
| 6 | 877,868 | 315.17 | 47,614 | 3,954 |
| 12 | 1,016,642 | 1,895.34 | 532,337 | 7,908 |
| 30 | 1,074,841 | 6,481.06 | 1,359,152 | 19,770 |

Increasing K generally increases the number of shipped units, but also increases the computational cost. The experiment demonstrates the trade-off between supplier search breadth and execution time.

---

## 7. Knapsack Optimization

The `knapsack_pruning.csv` dataset compares Greedy, pruned Dynamic Programming, full Dynamic Programming, and exact Branch & Bound.

### Recorded results

| Items | Method | Value | Gap to LP bound (%) | Time (ms) |
|---:|---|---:|---:|---:|
| 30 | Greedy | 352.29 | 3.77 | 0.187 |
| 30 | DP pruned | 360.44 | 1.54 | 2.085 |
| 30 | DP full | 360.44 | 1.54 | 6.284 |
| 30 | Branch & Bound exact | 361.31 | 1.31 | 0.410 |
| 100 | Greedy | 1,269.20 | 2.29 | 0.359 |
| 100 | DP pruned | 1,294.00 | 0.38 | 7.239 |
| 100 | DP full | 1,294.00 | 0.38 | 24.737 |
| 100 | Branch & Bound exact | 1,298.61 | 0.03 | 1.023 |
| 1,000 | Greedy | 12,723.60 | 0.18 | 3.957 |
| 1,000 | DP pruned | 12,694.79 | 0.41 | 77.047 |
| 1,000 | DP full | 12,694.79 | 0.41 | 278.525 |
| 1,000 | Branch & Bound exact | 12,986.06 | 0.03 | — |
| 10,000 | Greedy | 127,065.19 | 0.005 | 61.868 |
| 10,000 | DP pruned | 127,065.19 | 0.005 | 387.017 |

The recorded results show that pruning reduces the Dynamic Programming workload compared with full DP on the tested 30-, 100-, and 1,000-item instances.

For 1,000 items, pruned DP evaluated 479 retained items, compared with 2,000 in the full-DP run. For 10,000 items, the pruned DP dataset records 2,000 retained items.

The Branch & Bound method achieved the highest recorded value in the tested 30-, 100-, and 1,000-item instances. The 10,000-item dataset does not contain a Branch & Bound measurement.

---

## 8. Scheduling and Insertion-Position Pruning

The `insertion_position_pruning.csv` experiment compares the proposed EDF neighbourhood strategy with evaluating all insertion positions.

| Strategy | Candidates evaluated | Planned value | Expected value | Time (s) | Average replanning (ms) |
|---|---:|---:|---:|---:|---:|
| EDF neighbourhood (ours) | 9,365 | 32,997.77 | 39,591.35 | 11.458 | 8.812 |
| All positions | 15,965 | 33,003.49 | 38,788.25 | 12.055 | 19.597 |

The EDF neighbourhood strategy evaluated fewer candidate positions and recorded lower execution and average replanning times in this experiment.

The planned values were close, while the recorded expected value was higher for the EDF neighbourhood strategy.

### Candidate spacecraft per mission

The `candidate_crafts_per_mission_k.csv` dataset evaluates different values of K.

| K | Candidates evaluated | Planned value | Time (s) |
|---:|---:|---:|---:|
| 1 | 2,053 | 30,325.40 | 16.355 |
| 3 | 5,133 | 32,238.44 | 13.391 |
| 6 | 9,365 | 32,997.77 | 11.774 |
| 12 | 17,541 | 33,262.42 | 12.245 |

Increasing K increased the planned value in the recorded experiment, while execution time did not increase monotonically.

---

## 9. Hybrid Optimization and Ablation Studies

The hybrid optimizer combines Genetic Algorithm (GA), Simulated Annealing (SA), and repair operations.

The ablation datasets compare:

- Greedy
- Greedy + GA
- Greedy + SA
- Greedy + GA + SA + repair (Hybrid)

Values shown with ± are the recorded mean and variation from the corresponding seed experiments.

### Small scenario — 3 seeds

| Variant | Planned value | Expected value | Quality score | Time (s) |
|---|---:|---:|---:|---:|
| Greedy | 3,441.5 ± 161.9 | 3,910.4 ± 178.0 | 873.8 ± 4.2 | 0.238 |
| Greedy + GA | 3,481.5 ± 183.5 | 3,930.1 ± 311.2 | 875.4 ± 2.0 | 1.648 |
| Greedy + SA | 3,533.0 ± 185.2 | 3,929.7 ± 187.9 | 876.7 ± 2.5 | 3.693 |
| Hybrid | 3,535.5 ± 187.7 | 4,083.9 ± 464.9 | 877.0 ± 2.1 | 5.204 |

### Small scenario — 5 seeds

| Variant | Planned value | Expected value | Quality score | Time (s) |
|---|---:|---:|---:|---:|
| Greedy | 3,343.3 ± 205.1 | 3,881.2 ± 156.6 | 874.3 ± 3.4 | 0.132 |
| Greedy + GA | 3,393.6 ± 221.8 | 3,979.1 ± 214.7 | 875.9 ± 1.7 | 4.734 |
| Greedy + SA | 3,434.9 ± 231.1 | 4,104.4 ± 579.2 | 875.8 ± 2.8 | 10.926 |
| Hybrid | 3,438.0 ± 232.8 | 3,882.4 ± 270.7 | 877.6 ± 1.3 | 15.496 |

### Medium scenario — 120 spacecraft, 3 seeds

| Variant | Planned value | Expected value | Quality score | Time (s) |
|---|---:|---:|---:|---:|
| Greedy | 33,716.3 ± 701.3 | 41,145.2 ± 205.5 | 871.6 ± 0.2 | 10.964 |
| Greedy + GA | 33,777.3 ± 687.3 | 40,525.8 ± 433.0 | 871.7 ± 0.8 | 24.697 |
| Greedy + SA | 34,551.3 ± 653.1 | 41,557.4 ± 331.5 | 872.9 ± 0.3 | 44.735 |
| Hybrid | 34,537.9 ± 660.3 | 41,670.4 ± 1,091.3 | 871.8 ± 2.0 | 58.977 |

The hybrid configuration achieved the highest recorded small-scenario quality score in both small ablation datasets. In the medium experiment, Greedy + SA achieved the highest quality score, while the hybrid configuration recorded the highest expected value.

The additional optimization methods require more execution time than Greedy alone. This highlights the trade-off between solution quality and computational cost.

---

## 10. Dynamic Events and Replanning

The event experiments measure how the system responds to different event types.

### Small dataset

| Event type | Count | Average replanning (ms) | Maximum (ms) |
|---|---:|---:|---:|
| Craft destroyed | 9 | 1.020 | 3.18 |
| Mechanical failure | 14 | 0.169 | 0.63 |
| Medical emergency | 11 | 1.733 | 5.60 |
| New colony | 7 | 3.294 | 6.89 |
| New mission | 7 | 5.414 | 17.95 |
| Pirates | 5 | 0.212 | 0.58 |
| Population increase | 9 | 3.504 | 7.54 |
| Production drop | 10 | 0.322 | 0.69 |
| Resource unavailable | 6 | 0.512 | 1.11 |
| Route blocked | 16 | 0.489 | 1.37 |
| Route danger | 16 | 1.153 | 9.98 |
| Wormhole collapse | 10 | 0.198 | 0.85 |

### Medium dataset

| Event type | Count | Average replanning (ms) | Maximum (ms) |
|---|---:|---:|---:|
| Craft destroyed | 20 | 0.230 | 0.91 |
| Mechanical failure | 37 | 0.213 | 1.17 |
| Medical emergency | 19 | 4.934 | 11.14 |
| New colony | 9 | 9.959 | 17.54 |
| New mission | 30 | 141.053 | 651.58 |
| Pirates | 16 | 1.503 | 11.05 |
| Population increase | 14 | 7.328 | 46.72 |
| Production drop | 30 | 0.998 | 5.15 |
| Resource unavailable | 11 | 1.330 | 3.57 |
| Route blocked | 24 | 2.305 | 13.53 |
| Route danger | 27 | 2.305 | 18.68 |
| Wormhole collapse | 13 | 1.366 | 7.85 |

The results show that replanning cost depends on the type of event. In the medium dataset, new mission events recorded a higher average replanning time than the other listed event types.

### Incremental replanning versus full replanning

The `worst_case_re_planning_hotspot.csv` dataset compares incremental replanning with full replanning.

| Workload | Strategy | Average replanning (ms) | Total time (s) | Completed |
|---|---|---:|---:|---:|
| Uniform missions | Incremental | 3.792 | 3.044 | 974 |
| Uniform missions | Full re-plan | 91.879 | 7.198 | 925 |
| Hotspot: all missions on one route | Incremental | 41.629 | 2.673 | 727 |
| Hotspot: all missions on one route | Full re-plan | 58.072 | 3.335 | 603 |

Incremental replanning recorded lower average replanning times and more completed missions in both tested workloads.

The hotspot scenario also demonstrates that concentrated route demand increases the cost of incremental replanning compared with the uniform workload.

---

## 11. Worst-Case Algorithm Experiments

### A* on maze graphs

The `worst_case_a_star_on_a_maze.csv` dataset evaluates routing algorithms on increasingly large maze graphs.

| Maze | Nodes | Algorithm | Nodes expanded | Time (ms) |
|---|---:|---|---:|---:|
| 20×20 | 400 | Dijkstra | 400 | 1.649 |
| 20×20 | 400 | Bidirectional | 391 | 3.896 |
| 20×20 | 400 | A* | 400 | 2.646 |
| 40×40 | 1,600 | Dijkstra | 1,600 | 7.333 |
| 40×40 | 1,600 | Bidirectional | 1,581 | 8.370 |
| 40×40 | 1,600 | A* | 1,543 | 10.017 |
| 80×80 | 6,400 | Dijkstra | 6,400 | 30.582 |
| 80×80 | 6,400 | Bidirectional | 6,361 | 38.170 |
| 80×80 | 6,400 | A* | 6,284 | 40.752 |
| 160×160 | 25,600 | Dijkstra | 25,600 | 137.719 |
| 160×160 | 25,600 | Bidirectional | 25,521 | 162.776 |
| 160×160 | 25,600 | A* | 25,571 | 179.421 |

The maze experiment illustrates a difficult case for heuristic routing: all algorithms expand nearly the entire graph as the maze grows. A* is therefore not guaranteed to outperform Dijkstra on every graph structure.

### Branch & Bound versus Dynamic Programming

The `worst_case_branch_and_bound_subset_sum.csv` experiment evaluates subset-sum instances.

| Items | B&B nodes | B&B optimality | B&B time (ms) | DP cells | DP time (ms) |
|---:|---:|---|---:|---:|---:|
| 14 | 3,112 | Yes | 3.933 | 15,388 | 82.000 |
| 18 | 60,222 | Yes | 238.670 | 17,217 | 3.218 |
| 22 | 429,772 | Yes | 534.336 | 22,161 | 4.796 |
| 26 | 1,500,001 | No — node limit hit | 1,810.202 | 27,120 | 5.710 |

The results demonstrate that Branch & Bound performance depends heavily on the search instance. In the 26-item case, the node limit was reached without proving optimality, while Dynamic Programming completed the recorded run.

### Pareto front growth

The `worst_case_pareto_front_growth.csv` dataset compares exact Pareto front construction with the proposed bounded approach.

| Diamonds | Combinations (2^k) | Exact front size | Exact labels | Exact time (ms) | Proposed front size | Proposed labels | Proposed time (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 16 | 10 | 61 | 2.546 | 4 | 34 | 1.351 |
| 6 | 64 | 35 | 172 | 4.286 | 5 | 84 | 0.991 |
| 8 | 256 | 55 | 309 | 9.122 | 5 | 128 | 1.425 |
| 10 | 1,024 | 150 | 1,286 | 62.940 | 5 | 164 | 1.869 |
| 12 | 4,096 | 288 | 2,772 | 198.932 | 5 | 208 | 2.359 |

The proposed approach keeps the recorded front size bounded in these experiments and reduces the number of labels and execution time. The bounded result is not identical to the exact Pareto front; this is a deliberate efficiency-versus-frontier-size trade-off.

---

# 12. Main Simulation Results

The following simulation results are separate recorded runs and should not be confused with the independent CSV scalability benchmark.

## Additional simulation

### Configuration

| Parameter | Value |
|---|---:|
| Planets | 101 |
| Routes | 503 |
| Missions | 126 |
| Spacecraft | 25 |
| Dynamic events | 10 |

### Results

| Metric | Result |
|---|---:|
| Final score | 867.30 |
| Completed missions | 118 |
| Failed missions | 5 |
| Unfinished missions | 0 |
| Unscheduled missions | 3 |
| Average replanning time | 5.78 ms |
| Total execution time | 10.90 s |

## LARGE scenario — Main simulation

The LARGE scenario was executed with a 60-second time budget.

### Galaxy configuration

| Parameter | Value |
|---|---:|
| Planets | 10,037 |
| Routes | 100,111 |
| Missions | 9,475 |
| Spacecraft | 2,500 |
| Dynamic events | 1,000 |

### Simulation results

| Metric | Result |
|---|---:|
| Final score | 840.69 |
| Survival rate | 99.70% |
| Resource security | 99.67% |
| Completed missions | 8,658 |
| Failed missions | 507 |
| Unfinished missions | 6 |
| Unscheduled missions | 217 |
| State-space reduction | 99.91% |
| Total execution time | 51.90 s |
| Peak memory usage | 124.3 MB |
| Average replanning time | 6.97 ms |
| Capacity violations | 0 |

### Algorithm performance

| Metric | Result |
|---|---:|
| States explored | 3,748,037 |
| Estimated naive states | 4,254,094,217 |
| Graph nodes | 1,180,008 |
| Candidates evaluated | 68,430 |

### Phase execution times

| Phase | Time |
|---|---:|
| Infrastructure selection | 0.40 s |
| ALT preprocessing | 2.45 s |
| Resource allocation | 5.89 s |
| Scheduling | 37.49 s |
| Dynamic events | 7.38 s |

The simulation successfully generated `output/plan.json`.

## EXTREME scenario — Stress test

The EXTREME scenario was executed to evaluate the system with a substantially larger workload.

### Galaxy configuration

| Parameter | Value |
|---|---:|
| Planets | 100,000 |
| Routes | 1,000,000 |
| Initial missions | 50,000 |
| Spacecraft | 25,000 |
| Dynamic events | 10,000 |

### Simulation results

| Metric | Result |
|---|---:|
| Final score | 697.39 |
| Survival rate | 99.08% |
| Completed missions | 1,683 |
| Failed missions | 1,011 |
| Unfinished missions | 17 |
| Unscheduled missions | 30 |
| Deferred missions | 65,000 |
| Capacity violations | 0 |
| Total execution time | 1,576.45 s |
| Peak memory usage | 804.9 MB |
| Average replanning time | 154.15 ms |
| Edges used | 3,374 |
| Maximum resource utilization | Approximately 77% |

### Algorithm performance

| Metric | Result |
|---|---:|
| States explored | 52,992,486 |
| Estimated naive states | 417,049,153,049 |
| State-space reduction | 99.98729% (approximately 99.99%) |

The simulation successfully generated `output/plan.json`, with a recorded file size of 4,445,961 bytes.

**Important:** The EXTREME scenario uses deferred mission handling to operate within computational and resource budgets. Deferred missions are not completed missions and must not be included in the completed mission count.

---

# 13. Benchmark Visualizations

The project includes generated figures based on the benchmark datasets.

### Overall summary

![Overall benchmark summary](figures/00_summary.png)

### Scalability

![Scalability benchmark](figures/fig1_scalability.png)

### Routing algorithms

![Routing benchmark](figures/fig2_routing.png)

### Hybrid optimization — Medium

![Hybrid medium benchmark](figures/fig3_hybrid_medium_120_crafts_3_seeds.png)

### Hybrid optimization — Small

![Hybrid small benchmark](figures/fig3_hybrid_small_8_crafts_5_seeds.png)

### Convergence

![Convergence benchmark](figures/fig4_convergence.png)

### Pruning

![Pruning benchmark](figures/fig5_pruning.png)

### Dynamic events

![Dynamic events benchmark](figures/fig6_events.png)

### Worst-case experiments

![Worst-case benchmark](figures/fig7_worst_case.png)

---

## 14. Benchmark Dataset Inventory

The `results/` directory contains the raw data used for the experiments.

| Dataset | Purpose |
|---|---|
| `scalability.csv` | Scalability across different galaxy sizes |
| `routing_small.csv` | Routing algorithm comparison on a small graph |
| `routing_medium.csv` | Routing algorithm comparison on a medium graph |
| `alt_landmarks.csv` | ALT landmark preprocessing and query performance |
| `pareto_pruning_small.csv` | Pareto pruning on a small instance |
| `pareto_pruning_medium.csv` | Pareto pruning on a medium instance |
| `flow_pruning_small.csv` | Supplier selection and flow allocation |
| `flow_pruning_medium.csv` | Supplier selection and flow allocation on a medium instance |
| `knapsack_pruning.csv` | Knapsack algorithm comparison |
| `insertion_position_pruning.csv` | Scheduling insertion-position pruning |
| `candidate_crafts_per_mission_k.csv` | Candidate spacecraft selection |
| `convergence_small.csv` | Small-instance optimization convergence |
| `convergence_medium.csv` | Medium-instance optimization convergence |
| `events_by_type_small.csv` | Dynamic event replanning on a small instance |
| `events_by_type_medium.csv` | Dynamic event replanning on a medium instance |
| `worst_case_a_star_on_a_maze.csv` | A* and Dijkstra worst-case maze experiments |
| `worst_case_branch_and_bound_subset_sum.csv` | Branch & Bound versus DP |
| `worst_case_pareto_front_growth.csv` | Exact versus bounded Pareto front growth |
| `worst_case_re_planning_hotspot.csv` | Incremental versus full replanning |
| `hybrid_ablation_small_8_crafts_3_seeds.csv` | Small hybrid ablation with 3 seeds |
| `hybrid_ablation_small_8_crafts_5_seeds.csv` | Small hybrid ablation with 5 seeds |
| `hybrid_ablation_medium_120_crafts_3_seeds.csv` | Medium hybrid ablation with 3 seeds |
| `_benchmark_run.json` | Benchmark run metadata |

---

## 15. Interpretation and Limitations

The experimental results demonstrate several important characteristics of Chronos Nexus:

1. **Scalability:** The separate scalability benchmark records increasing state-space reduction as the problem size grows, reaching 99.87% in its Large dataset.
2. **Routing:** A* and ALT achieve lower query times than standard Dijkstra in the tested routing datasets, although preprocessing costs must be considered for ALT.
3. **Pareto optimization:** Beam and bound pruning substantially reduce labels and execution time, with a trade-off in the number of routes retained.
4. **Resource allocation:** Increasing the number of candidate suppliers generally increases shipped resources but also increases computational cost.
5. **Knapsack optimization:** Pruned DP reduces the recorded DP workload compared with full DP, while Branch & Bound can be effective on some instances but may hit a node limit on difficult cases.
6. **Hybrid optimization:** GA, SA, and repair operations can improve recorded solution quality, but require additional execution time.
7. **Dynamic replanning:** Incremental replanning performs better than full replanning in the two recorded workloads, including the route-hotspot experiment.
8. **Worst-case behavior:** Heuristic and exact algorithms have limitations on difficult graph and combinatorial instances; the project explicitly evaluates these cases rather than reporting only favorable scenarios.

### Metric definitions and reporting notes

- **Completed missions:** missions recorded as successfully completed.
- **Failed missions:** missions recorded as failed.
- **Unfinished missions:** missions that did not reach a completed or failed outcome in the reported run.
- **Unscheduled missions:** missions that were not assigned a schedule.
- **Deferred missions:** missions postponed by the scheduling or resource-budget policy. They are not completed missions.
- **State-space reduction:** reported using explored-state counts and estimated naive-state counts. The naive count is an estimate, not a direct enumeration by a naive implementation.
- **Average replanning time:** average time recorded for the corresponding replanning experiment.
- **Quality score:** the score reported by the relevant benchmark; it should not be confused with the final simulation score.
- **± values:** the recorded variation reported by the multi-seed ablation datasets.

Execution time and memory measurements depend on the runtime environment and hardware. Comparisons should be made within the same experiment and under the same measurement conditions.

---

## Conclusion

Chronos Nexus combines graph search, multi-objective optimization, resource allocation, scheduling, and dynamic replanning into a unified interstellar civilization simulation.

The project is supported by automated unit tests, separate scalability experiments, algorithm comparisons, hybrid ablation studies, dynamic-event benchmarks, and worst-case evaluations.

The recorded experiments demonstrate the benefits and limitations of different optimization strategies under varying problem sizes and computational constraints.

