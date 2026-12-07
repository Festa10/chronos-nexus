"""Figures for the report.   python plots.py [results_dir] [figures_dir]
Reads the CSV files written by benchmark.py (results/*.csv) and writes PNGs to figures/.
Needs matplotlib:  pip install matplotlib
`galaxy_map(engine, path)` and `schedule_gantt(engine, path)` draw a finished run (main.py --map)."""
import csv
import glob
import math
import os
import sys
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter, LogLocator

C = dict(blue="#2563eb", orange="#f97316", green="#16a34a", red="#dc2626", purple="#7c3aed",
         gray="#6b7280", teal="#0d9488", pink="#db2777", light="#e5e7eb", dark="#111827")
ALGO_COLOR = {"Dijkstra": C["gray"], "Bidirectional Dijkstra": C["teal"], "Bidirectional": C["teal"],
              "A*": C["blue"], "A* (Euclidean)": C["blue"], "A* + ALT": C["green"],
              "Pareto (eps-bounded)": C["purple"]}
VARIANT_COLOR = {"greedy": C["gray"], "greedy+GA": C["orange"], "greedy+SA": C["blue"],
                 "greedy+GA+SA+repair (hybrid)": C["green"]}


def style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "#fafafa", "axes.edgecolor": "#9ca3af",
        "axes.grid": True, "grid.color": "#e5e7eb", "grid.linewidth": .8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11.5,
        "axes.titleweight": "bold", "axes.labelcolor": "#374151", "xtick.color": "#374151",
        "ytick.color": "#374151", "legend.frameon": False, "legend.fontsize": 8.5,
        "figure.dpi": 110, "savefig.dpi": 170, "savefig.bbox": "tight"})


# ------------------------------------------------------------------ data helpers
def num(s):
    if isinstance(s, (int, float)):
        return float(s)
    s = str(s).replace(",", "").replace("\\", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def mean_std(s):
    """'3,343.3 ± 205.1' -> (3343.3, 205.1); plain numbers -> (x, 0)."""
    if "±" in str(s):
        a, b = str(s).split("±")
        return num(a), num(b)
    return num(s), 0.0


class Data:
    """Read one benchmark run consistently; fall back to archived CSVs if no manifest exists."""
    def __init__(self, rdir):
        self.rdir = rdir
        manifest = os.path.join(rdir, "_benchmark_run.json")
        self.current_files = None
        if os.path.isfile(manifest):
            try:
                with open(manifest, encoding="utf-8") as fh:
                    meta = json.load(fh)
                files = meta.get("files")
                if isinstance(files, list) and all(isinstance(x, str) for x in files):
                    self.current_files = set(files)
            except (OSError, ValueError, TypeError):
                self.current_files = None

    def files(self, *prefixes):
        found = []
        for pre in prefixes:
            found.extend(glob.glob(os.path.join(self.rdir, pre + "*.csv")))
        if self.current_files is not None:
            found = [f for f in found if os.path.basename(f) in self.current_files]
        return sorted(set(found), key=os.path.basename)

    def find(self, *prefixes):
        fs = self.files(*prefixes)
        if not fs:
            return None
        return max(fs, key=os.path.getmtime)

    def rows(self, *prefixes):
        f = self.find(*prefixes)
        if not f:
            return []
        with open(f, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))


def nodata(ax, what):
    ax.text(.5, .5, f"no data\n({what})", ha="center", va="center", color=C["gray"], transform=ax.transAxes)
    ax.set_xticks([]); ax.set_yticks([])
    return False


def human(v):
    if v is None:
        return ""
    a = abs(v)
    for lim, suf in ((1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")):
        if a >= lim:
            return f"{v/lim:.3g}{suf}"
    return f"{v:.3g}"


def logfmt(ax, x=False, y=True):
    """Readable log axes: 1, 10, 100, 1k, 10k ... and no minor-tick labels."""
    f = FuncFormatter(lambda v, _: human(v))
    for on, axis in ((x, ax.xaxis), (y, ax.yaxis)):
        if on:
            lo, hi = axis.get_view_interval()
            wide = lo > 0 and math.log10(hi / lo) > 3.2
            axis.set_major_locator(LogLocator(base=10, subs=(1.0,) if wide else (1.0, 2.0, 5.0), numticks=14))
            axis.set_major_formatter(f)
            axis.set_minor_formatter(NullFormatter())


def bars(ax, labels, values, colors, log=False, fmt=human, rot=0, err=None):
    x = range(len(labels))
    b = ax.bar(x, values, color=colors, width=.68, edgecolor="white", linewidth=.8,
               yerr=err, capsize=3, error_kw=dict(ecolor="#374151", lw=1))
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, rotation=rot, ha="right" if rot else "center")
    if log:
        ax.set_yscale("log")
        logfmt(ax)
    for rect, v in zip(b, values):
        if v is not None:
            ax.annotate(fmt(v), (rect.get_x() + rect.get_width() / 2, rect.get_height()), ha="center", va="bottom",
                        xytext=(0, 3), textcoords="offset points", fontsize=8, color="#111827")
    return b


# ---------------------------------------------------------------------- panels
def p_runtime(ax, d):
    r = d.rows("scalability")
    if not r:
        return nodata(ax, "scalability.csv")
    x = [num(q["planets"]) for q in r]; y = [num(q["time_s"]) for q in r]
    ax.loglog(x, y, "o-", color=C["blue"], lw=2, ms=7)
    logfmt(ax, x=True, y=True)
    for q, xi, yi in zip(r, x, y):
        ax.annotate(f'{q["dataset"]}\n{yi:.1f}s', (xi, yi), xytext=(6, -16), textcoords="offset points", fontsize=8)
    ax.set_xlabel("planets"); ax.set_ylabel("total time (s)")
    ax.set_title("Runtime vs. galaxy size")


def p_reduction(ax, d):
    r = d.rows("scalability")
    if not r:
        return nodata(ax, "scalability.csv")
    names = [q["dataset"] for q in r]; red = [num(q["reduction_%"]) for q in r]
    bars(ax, names, red, [C["green"]] * len(r), fmt=lambda v: f"{v:.2f}%")
    ax.set_ylim(0, 108); ax.set_ylabel("search-space reduction (%)")
    ax.set_title("Pruning pays more as the galaxy grows")


def p_states(ax, d):
    r = d.rows("scalability")
    if not r:
        return nodata(ax, "scalability.csv")
    names = [q["dataset"] for q in r]
    ex = [num(q["states"]) for q in r]; nv = [num(q["naive_states"]) for q in r]
    w = .38; xs = range(len(r))
    ax.bar([i - w / 2 for i in xs], nv, w, color=C["light"], edgecolor=C["gray"], label="naive estimate")
    ax.bar([i + w / 2 for i in xs], ex, w, color=C["blue"], label="explored")
    ax.set_yscale("log"); logfmt(ax); ax.set_xticks(list(xs)); ax.set_xticklabels(names)
    ax.set_ylabel("states"); ax.set_title("States explored vs. naive estimate"); ax.legend()


def p_memory(ax, d):
    r = [q for q in d.rows("scalability") if num(q.get("peak_MB")) is not None]
    if not r:
        return nodata(ax, "peak_MB")
    bars(ax, [q["dataset"] for q in r], [num(q["peak_MB"]) for q in r], [C["purple"]] * len(r),
         fmt=lambda v: f"{v:.0f} MB")
    ax.set_ylabel("peak process memory (MB)"); ax.set_title("Peak memory")


def p_outcomes(ax, d):
    r = d.rows("scalability")
    if not r:
        return nodata(ax, "scalability.csv")
    names = [q["dataset"] for q in r]
    ok = [num(q["completed"]) for q in r]; bad = [num(q["failed"]) for q in r]
    ax.bar(names, ok, color=C["green"], label="completed")
    ax.bar(names, bad, bottom=ok, color=C["red"], label="failed")
    ax.set_yscale("log"); logfmt(ax); ax.set_ylabel("missions"); ax.set_title("Mission outcomes"); ax.legend()
    for i, (a, b) in enumerate(zip(ok, bad)):
        ax.annotate(f"{b / (a + b) * 100:.1f}% failed", (i, a + b), ha="center", va="bottom", xytext=(0, 3),
                    textcoords="offset points", fontsize=8)


def p_survival(ax, d):
    r = d.rows("scalability")
    if not r:
        return nodata(ax, "scalability.csv")
    names = [q["dataset"] for q in r]; s = [num(q["survival_%"]) for q in r]
    ax.plot(names, s, "o-", color=C["teal"], lw=2, ms=7)
    for n_, v in zip(names, s):
        ax.annotate(f"{v:.2f}%", (n_, v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    ax.set_ylim(min(s) - .4, 100); ax.set_ylabel("population survival (%)"); ax.set_title("Population survival")


def p_replan(ax, d):
    r = d.rows("scalability")
    if not r:
        return nodata(ax, "scalability.csv")
    names = [q["dataset"] for q in r]; v = [num(q["avg_replan_ms"]) for q in r]
    bars(ax, names, v, [C["orange"]] * len(r), fmt=lambda x: f"{x:.1f} ms")
    ax.set_ylabel("avg re-planning time per event (ms)"); ax.set_title("Re-planning latency")


def p_route(ax, d, key="avg_nodes_expanded", title="Nodes expanded per query", log=True, unit="",
            src="routing"):
    r = d.rows(src)
    if not r:
        return nodata(ax, f"{src}*.csv")
    names = [q["algorithm"] for q in r]
    vals = [num(q[key]) for q in r]
    bars(ax, [n.replace(" (eps-bounded)", "\n(eps-bounded)").replace("Bidirectional ", "Bidir. ") for n in names],
         vals, [ALGO_COLOR.get(n, C["gray"]) for n in names], log=log,
         fmt=lambda v: f"{v:.0f}{unit}" if v >= 10 else f"{v:.1f}{unit}")
    ax.set_title(title); ax.tick_params(axis="x", labelsize=8)


def p_engine(ax, d):
    r = d.rows("engine_routing")
    if not r:
        return nodata(ax, "engine_routing*.csv (python benchmark.py --only engine)")
    names = [q["algorithm"].replace(" (default)", "\n(default)").replace("Bidirectional ", "Bidir. ") for q in r]
    pre = [num(q["alt_preprocessing_s"]) for q in r]
    sch = [num(q["schedule_s"]) for q in r]
    cols = [ALGO_COLOR.get(q["algorithm"].replace(" (default)", ""), C["gray"]) for q in r]
    cols = [C["green"], C["blue"], C["teal"], C["gray"]][:len(r)]
    x = range(len(r))
    ax.bar(x, sch, color=cols, width=.66, edgecolor="white")
    ax.bar(x, pre, bottom=sch, color=C["orange"], width=.66, label="ALT preprocessing")
    for i, (a, b) in enumerate(zip(sch, pre)):
        ax.annotate(f"{a + b:.1f}s", (i, a + b), ha="center", va="bottom", xytext=(0, 3), textcoords="offset points",
                    fontsize=8.5)
    ax.set_xticks(list(x)); ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("scheduling phase (s)"); ax.set_title("Routing inside the full engine (large)"); ax.legend()


def hybrid_inst(d):
    out = []
    for f in d.files("hybrid_ablation_"):
        with open(f, newline="", encoding="cp1252") as fh:
            rows = list(csv.DictReader(fh))
        tag = os.path.basename(f)[len("hybrid_ablation_"):-4].replace("_", " ")
        out.append((tag, rows))
    return out


def p_hybrid(ax, rows, what, tag):
    names = [r["variant"] for r in rows]
    col = [VARIANT_COLOR.get(n, C["gray"]) for n in names]
    short = [n.replace("greedy+GA+SA+repair (hybrid)", "hybrid\n(GA+SA+repair)").replace("greedy+", "+") for n in names]
    if what == "planned":
        ms_ = [mean_std(r["planned_value"]) for r in rows]
        base = ms_[0][0]
        gain = [(m / base - 1) * 100 for m, _ in ms_]
        bars(ax, short, gain, col, fmt=lambda v: f"{v:+.1f}%")
        ax.axhline(0, color="#374151", lw=1)
        ax.set_ylabel("planned schedule value vs. greedy (%)"); ax.set_title("Planning gain")
    elif what == "quality":
        q = [mean_std(r[[k for k in r if k.startswith("quality")][0]]) for r in rows]
        base = q[0][0]
        bars(ax, short, [m - base for m, _ in q], col, fmt=lambda v: f"{v:+.1f}")
        ax.axhline(0, color="#374151", lw=1)
        ax.set_ylabel("quality score vs. greedy (points)"); ax.set_title("Quality score (no time penalty)")
    else:
        t = [num(r["time_s"]) for r in rows]
        bars(ax, short, t, col, fmt=lambda v: f"{v:.1f}s")
        ax.set_ylabel("time (s)"); ax.set_title("Cost in time")
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel("mean over seeds; identical instances for all variants", fontsize=7.5, color=C["gray"])


def p_conv(ax, d, inst, algo):
    rows = [r for r in d.rows(f"convergence_{inst}") if r["algo"] == algo]
    if not rows:
        return nodata(ax, f"convergence_{inst}.csv")
    ok = False
    for k, var in enumerate(sorted({r["variant"] for r in rows})):
        pts = [(num(r["time_s"]), num(r["value"])) for r in rows if r["variant"] == var]
        if len(pts) < 3:
            continue
        v0 = pts[0][1]
        t = [p[0] for p in pts]; y = [(p[1] / v0 - 1) * 100 for p in pts]
        ax.plot(t, y, color=VARIANT_COLOR.get(var, C["gray"]), lw=2, label=var)
        gmax = max(y)
        if gmax > 0:
            t90 = next(tt for tt, yy in zip(t, y) if yy >= .9 * gmax)
            ax.axvline(t90, color=VARIANT_COLOR.get(var, C["gray"]), ls=":", lw=1)
            ax.annotate(f"90% of gain at {t90:.1f}s", (t90, .9 * gmax), xytext=(-8, -14 - 16 * k),
                        textcoords="offset points", fontsize=7.5, ha="right", color=VARIANT_COLOR.get(var, C["gray"]))
        ok = True
    if not ok:
        return nodata(ax, "curve")
    ax.set_xlabel("time inside the stage (s)"); ax.set_ylabel("gain over greedy start (%)")
    ax.set_title(f"{algo.upper()} convergence - {inst}"); ax.legend(loc="lower right")


def p_pareto(ax, d):
    r = d.rows("pareto_pruning")
    if not r:
        return nodata(ax, "pareto_pruning.csv")
    names = [q["variant"] for q in r]
    lab = [num(q["avg_labels"]) for q in r]
    cols = [C["gray"], C["orange"], C["teal"], C["green"]]
    bars(ax, [n.replace(" (ours)", "\n(ours)").replace("dominance only", "dominance\nonly") for n in names],
         lab, cols[:len(r)], fmt=human)
    ax2 = ax.twinx(); ax2.grid(False)
    ax2.plot(range(len(r)), [num(q["avg_ms"]) for q in r], "D", color=C["red"], ms=9, label="time (ms)")
    ax2.set_ylabel("avg ms per query", color=C["red"]); ax2.set_yscale("log"); logfmt(ax2)
    ax2.spines["right"].set_visible(True)
    ax.set_ylabel("labels created"); ax.set_title("Pareto pruning: labels (bars) and time (line)")
    ax.tick_params(axis="x", labelsize=8)


def p_edf(ax, d):
    r = d.rows("insertion_position")
    if not r:
        return nodata(ax, "insertion_position_pruning.csv")
    names = ["EDF neighbourhood\n(ours)", "all positions"][:len(r)]
    bars(ax, names, [num(q["candidates_evaluated"]) for q in r], [C["green"], C["gray"]][:len(r)], fmt=human)
    ax2 = ax.twinx(); ax2.grid(False); ax2.spines["right"].set_visible(True)
    ax2.plot(range(len(r)), [num(q["avg_replan_ms"]) for q in r], "D", color=C["red"], ms=9)
    ax2.set_ylabel("avg re-plan ms", color=C["red"]); ax2.set_ylim(0, None)
    ax.set_ylabel("candidate evaluations"); ax.set_title("Insertion-position pruning")


def p_K(ax, d):
    r = d.rows("candidate_crafts")
    if not r:
        return nodata(ax, "candidate_crafts_per_mission_k.csv")
    K = [int(num(q["K"])) for q in r]
    ax.plot(K, [num(q["planned_value"]) for q in r], "o-", color=C["blue"], lw=2, label="planned value")
    ax.set_xscale("log", base=2); ax.set_xticks(K); ax.set_xticklabels(K)
    ax.set_xlabel("candidate crafts per mission K"); ax.set_ylabel("planned value", color=C["blue"])
    ax2 = ax.twinx(); ax2.grid(False); ax2.spines["right"].set_visible(True)
    ax2.plot(K, [num(q["candidates_evaluated"]) for q in r], "s--", color=C["orange"])
    ax2.set_ylabel("evaluations", color=C["orange"]); ax.set_title("Quality vs. effort in K")


def p_knap(ax, d):
    r = d.rows("knapsack")
    if not r:
        return nodata(ax, "knapsack_pruning.csv")
    sizes = sorted({int(num(q["planets"])) for q in r})
    meth = [("greedy", C["gray"], "greedy"), ("DP pruned", C["green"], "DP pruned (ours)"),
            ("DP full", C["red"], "DP full"), ("Branch", C["purple"], "Branch&Bound")]
    w = .2
    for j, (key, col, lab) in enumerate(meth):
        ys = []
        for s in sizes:
            hit = [q for q in r if int(num(q["planets"])) == s and q["method"].startswith(key)]
            ys.append(num(hit[0]["time_ms"]) if hit else None)
        xs = [i + (j - 1.5) * w for i in range(len(sizes))]
        pts = [(x, y) for x, y in zip(xs, ys) if y]
        if pts:
            ax.bar(*zip(*pts), w, color=col, label=lab)
    ax.set_yscale("log"); logfmt(ax); ax.set_xticks(range(len(sizes))); ax.set_xticklabels([f"{s} planets" for s in sizes])
    ax.set_ylabel("time (ms)"); ax.set_title("Knapsack: time by method"); ax.set_ylim(None, ax.get_ylim()[1] * 4)
    ax.legend(ncol=2, loc="upper left")


def p_flowK(ax, d):
    r = d.rows("flow_pruning")
    if not r:
        return nodata(ax, "flow_pruning.csv")
    K = [int(num(q["K_suppliers_per_deficit"])) for q in r]
    u = [num(q["units_shipped"]) for q in r]
    ax.plot(K, [x / max(u) * 100 for x in u], "o-", color=C["blue"], lw=2)
    ax.set_xscale("log", base=2); ax.set_xticks(K); ax.set_xticklabels(K)
    ax.set_xlabel("suppliers per deficit K"); ax.set_ylabel("units shipped (% of K=max)", color=C["blue"])
    ax2 = ax.twinx(); ax2.grid(False); ax2.spines["right"].set_visible(True)
    ax2.plot(K, [num(q["time_ms"]) for q in r], "s--", color=C["red"])
    ax2.set_yscale("log"); logfmt(ax2); ax2.set_ylabel("time (ms)", color=C["red"])
    ax.set_title("Flow pruning: coverage vs. time")


def p_events(ax, d):
    r = d.rows("events_by_type")
    if not r:
        return nodata(ax, "events_by_type.csv")
    r = sorted(r, key=lambda q: num(q["avg_replan_ms"]))
    names = [q["event_type"] for q in r]
    avg = [num(q["avg_replan_ms"]) for q in r]; mx = [num(q["max_ms"]) for q in r]
    y = range(len(r))
    ax.barh(list(y), avg, color=C["blue"], height=.6, label="average")
    ax.scatter(mx, list(y), color=C["red"], zorder=3, s=22, label="max")
    for i, (a, m, q) in enumerate(zip(avg, mx, r)):
        ax.annotate(f'avg {a:.2f} ms  (n={q["count"]})', (max(a, m), i), xytext=(8, -3), textcoords="offset points",
                    fontsize=7.5)
    ax.set_yticks(list(y)); ax.set_yticklabels(names); ax.set_xscale("log"); logfmt(ax, x=True, y=False)
    ax.set_xlim(None, max(mx) * 12)
    ax.set_xlabel("re-planning time per event (ms, log)"); ax.set_title("Re-planning cost by event type")
    ax.legend(loc="lower right")


def _maze_n(s):
    return int(s.split("(")[1].split(" ")[0])


def p_maze(ax, d):
    r = d.rows("worst_case_a_star")
    if not r:
        return nodata(ax, "worst_case_a_star_on_a_maze.csv")
    for algo in ("Dijkstra", "Bidirectional", "A*"):
        pts = sorted((_maze_n(q["instance"]), num(q["nodes_expanded"])) for q in r if q["algorithm"] == algo)
        ax.plot(*zip(*pts), "o-", color=ALGO_COLOR.get(algo), lw=2, label=algo)
    xs = sorted({_maze_n(q["instance"]) for q in r})
    ax.plot(xs, xs, "k:", lw=1.2, label="whole graph")
    ax.set_xscale("log"); ax.set_yscale("log"); logfmt(ax, x=True, y=True)
    ax.set_xlabel("graph nodes"); ax.set_ylabel("nodes expanded")
    ax.text(.97, .06, "all three algorithms expand\nalmost the whole graph", transform=ax.transAxes, ha="right",
            fontsize=8.5, color=C["gray"])
    ax.set_title("Maze: A* loses its advantage"); ax.legend(loc="upper left")


def p_front(ax, d):
    r = d.rows("worst_case_pareto")
    if not r:
        return nodata(ax, "worst_case_pareto_front_growth.csv")
    k = [num(q["diamonds"]) for q in r]
    ax.plot(k, [num(q["exact_labels"]) for q in r], "o-", color=C["red"], lw=2, label="exact labels")
    ax.plot(k, [num(q["exact_front_size"]) for q in r], "s--", color=C["red"], alpha=.6, label="exact front size")
    ax.plot(k, [num(q["ours_labels"]) for q in r], "o-", color=C["green"], lw=2, label="ours: labels (beam+bound)")
    ax.plot(k, [num(q["ours_front_size"]) for q in r], "s--", color=C["green"], alpha=.6, label="ours: front size")
    ax.set_yscale("log"); logfmt(ax); ax.set_xlabel("diamonds k  (2^k route combinations)"); ax.set_ylabel("count")
    ax.set_title("Pareto front growth"); ax.legend(fontsize=7.5)


def p_bb(ax, d):
    r = d.rows("worst_case_branch")
    if not r:
        return nodata(ax, "worst_case_branch_and_bound_subset_sum.csv")
    n = [num(q["items"]) for q in r]
    ax.plot(n, [num(q["B&B_nodes"]) for q in r], "o-", color=C["purple"], lw=2, label="Branch & Bound nodes")
    ax.plot(n, [num(q["DP_cells"]) for q in r], "o-", color=C["green"], lw=2, label="DP cells")
    for q in r:
        if q["proved_optimal"].startswith("NO"):
            ax.annotate("node limit hit,\nno proof", (num(q["items"]), num(q["B&B_nodes"])), xytext=(-70, -4),
                        textcoords="offset points", color=C["red"], fontsize=8,
                        arrowprops=dict(arrowstyle="->", color=C["red"]))
    ax.set_yscale("log"); logfmt(ax); ax.set_xlabel("items"); ax.set_ylabel("work (nodes / cells)")
    ax.set_title("Branch & Bound worst case vs. DP"); ax.legend()


def p_hotspot(ax, d):
    r = d.rows("worst_case_re_planning")
    if not r:
        return nodata(ax, "worst_case_re_planning_hotspot.csv")
    insts = []
    for q in r:
        if q["instance"] not in insts:
            insts.append(q["instance"])
    w = .36
    for j, (strat, col) in enumerate((("incremental", C["green"]), ("full re-plan", C["red"]))):
        ys = [num(next(q for q in r if q["instance"] == i and q["strategy"] == strat)["avg_replan_ms"]) for i in insts]
        b = ax.bar([k + (j - .5) * w for k in range(len(insts))], ys, w, color=col, label=strat)
        for rect, v in zip(b, ys):
            ax.annotate(f"{v:.1f}", (rect.get_x() + rect.get_width() / 2, v), ha="center", va="bottom",
                        xytext=(0, 3), textcoords="offset points", fontsize=8)
    top = max(num(q["avg_replan_ms"]) for q in r)
    ax.set_ylim(0, top * 1.35)
    for k, i in enumerate(insts):
        a = num(next(q for q in r if q["instance"] == i and q["strategy"] == "incremental")["avg_replan_ms"])
        f = num(next(q for q in r if q["instance"] == i and q["strategy"] == "full re-plan")["avg_replan_ms"])
        ax.annotate(f"{f / a:.1f}x faster", (k, max(a, f) * 1.18), ha="center", fontsize=9, fontweight="bold",
                    color=C["dark"])
    ax.set_xticks(range(len(insts)))
    ax.set_xticklabels([i.replace("HOTSPOT: all missions on one route", "HOTSPOT\n(all missions\non one route)")
                        .replace("uniform missions", "uniform\nmissions") for i in insts])
    ax.set_ylabel("avg re-planning ms per event"); ax.set_title("Incremental vs. full re-planning")
    ax.legend(loc="upper right")


# ---------------------------------------------------------------------- figures
def fig(path, n_rows, n_cols, panels, title, size=(5, 3.9)):
    f, axes = plt.subplots(n_rows, n_cols, figsize=(size[0] * n_cols, size[1] * n_rows))
    axes = axes.ravel() if hasattr(axes, "ravel") else [axes]
    for ax, fn in zip(axes, panels):
        fn(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    f.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    f.tight_layout()
    f.savefig(path)
    plt.close(f)
    print("  wrote", path)


def make_all(rdir="results", fdir="figures"):
    style()
    os.makedirs(fdir, exist_ok=True)
    d = Data(rdir)
    # When a benchmark manifest exists, discard images from older/partial runs so
    # stale figures cannot be mistaken for results of the current invocation.
    if d.current_files is not None:
        stale_patterns = ("fig1_scalability.png", "fig2_routing.png", "fig3_hybrid_*.png",
                          "fig4_convergence.png", "fig5_pruning.png", "fig6_events.png",
                          "fig7_worst_case.png", "00_summary.png")
        for pattern in stale_patterns:
            for old_image in glob.glob(os.path.join(fdir, pattern)):
                try:
                    os.remove(old_image)
                except FileNotFoundError:
                    pass
    hybrids = hybrid_inst(d)
    P = lambda fn, *a, **k: (lambda ax: fn(ax, d, *a, **k))
    out = lambda n: os.path.join(fdir, n)
    print(f"reading {rdir}/ -> writing {fdir}/")
    sc = d.rows("scalability")
    span = f"{sc[0]['dataset']} to {sc[-1]['dataset']}" if sc else "n/a"
    fig(out("fig1_scalability.png"), 2, 3,
        [P(p_runtime), P(p_states), P(p_reduction), P(p_memory), P(p_outcomes), P(p_survival)],
        f"Scalability: {span}")
    fig(out("fig2_routing.png"), 2, 3,
        [P(p_route, "avg_nodes_expanded", "Medium graph: nodes expanded", True),
         P(p_route, "avg_ms", "Medium graph: ms per query", False, " ms"), P(p_replan),
         P(p_route, "avg_nodes_expanded", "10k nodes: nodes expanded (ALT)", True, "", "alt_landmarks"),
         P(p_route, "avg_ms", "10k nodes: ms per query (ALT)", False, " ms", "alt_landmarks"), P(p_engine)],
        "Route planning: algorithms, ALT landmarks and re-planning latency")
    for tag, rows in hybrids:
        panels = [lambda ax, w=w, r=rows, t=tag: p_hybrid(ax, r, w, t) for w in ("planned", "quality", "time")]
        fig(out(f"fig3_hybrid_{tag.replace(' ', '_')}.png"), 1, 3, panels, f"Hybrid ablation - {tag}")
    inst = sorted({os.path.basename(f)[len("convergence_"):-4] for f in d.files("convergence_")})
    if inst:
        panels = []
        for i in inst:
            panels += [P(p_conv, i, "ga"), P(p_conv, i, "sa")]
        fig(out("fig4_convergence.png"), len(inst), 2, panels, "Convergence of GA and SA", size=(6, 4))
    fig(out("fig5_pruning.png"), 2, 3, [P(p_pareto), P(p_edf), P(p_K), P(p_knap), P(p_flowK)],
        "Effectiveness of each pruning technique")
    fig(out("fig6_events.png"), 1, 1, [P(p_events)], "Dynamic events: re-planning cost", size=(8, 5.6))
    fig(out("fig7_worst_case.png"), 2, 2, [P(p_maze), P(p_front), P(p_bb), P(p_hotspot)],
        "Worst-case behaviour (adversarial instances)", size=(6, 4.4))
    fig(out("00_summary.png"), 2, 3,
        [P(p_runtime), P(p_reduction), P(p_hotspot), P(p_events), P(p_maze),
         lambda ax: p_hybrid(ax, hybrids[0][1], "planned", hybrids[0][0]) if hybrids
         else nodata(ax, "hybrid")], "Chronos Nexus - summary of experiments", size=(5.4, 4.2))


# ------------------------------------------------------ run-specific pictures
def galaxy_map(eng, path, max_nodes=2500):
    """Map of one finished run: planets (size = population, colour = importance), routes,
    wormholes (purple), routes that failed during events (red), routes used by completed
    missions (blue), planned infrastructure (stars) and predicted shortages (orange rings)."""
    style()
    g = eng.g
    n = len(g.xs)
    keep = set(range(n))
    if n > max_nodes:                       # draw the densest window only
        cx, cy = sorted(g.xs)[n // 2], sorted(g.ys)[n // 2]
        keep = set(sorted(range(n), key=lambda i: (g.xs[i] - cx) ** 2 + (g.ys[i] - cy) ** 2)[:max_nodes])
    fig_, ax = plt.subplots(figsize=(11, 9))
    fig_.patch.set_facecolor("#0b1020")
    ax.set_facecolor("#0b1020"); ax.grid(False)
    seg_n, seg_w, seg_x = [], [], []
    for u in keep:
        for v, e in g.adj[u].items():
            if u < v and v in keep:
                s = [(g.xs[u], g.ys[u]), (g.xs[v], g.ys[v])]
                (seg_x if not e.avail else seg_w if e.worm else seg_n).append(s)
    ax.add_collection(LineCollection(seg_n, colors="#334155", linewidths=.4, alpha=.8, zorder=1))
    ax.add_collection(LineCollection(seg_w, colors="#a78bfa", linewidths=.9, linestyles="--", zorder=2))
    used = {}
    for r in eng.results:
        if r[10] == "done":
            for k in eng.sched.route[r[0]].keys:
                used[k] = used.get(k, 0) + 1
    seg_u = [[(g.xs[a], g.ys[a]), (g.xs[b], g.ys[b])] for (a, b) in used if a in keep and b in keep]
    ax.add_collection(LineCollection(seg_u, colors="#38bdf8", linewidths=1.2, alpha=.85, zorder=3))
    ax.add_collection(LineCollection(seg_x, colors="#ef4444", linewidths=2.2, zorder=4))
    ids = sorted(keep)
    pop = [max(1, eng.P[i].pop) if i < len(eng.P) else 1 for i in ids]
    imp = [eng.P[i].importance if i < len(eng.P) else 1 for i in ids]
    sc = ax.scatter([g.xs[i] for i in ids], [g.ys[i] for i in ids], s=[4 + 7 * math.log10(p) ** 1.4 for p in pop],
                    c=imp, cmap="YlOrRd", vmin=1, vmax=10, edgecolors="white", linewidths=.3, zorder=5)
    pred = {p for _, p, _ in eng.pred[:400]}
    ax.scatter([g.xs[i] for i in ids if i in pred], [g.ys[i] for i in ids if i in pred], s=90, facecolors="none",
               edgecolors="#fb923c", linewidths=1.2, zorder=6)
    inf = {f.pid for f in eng.infra["chosen"]}
    ax.scatter([g.xs[i] for i in ids if i in inf], [g.ys[i] for i in ids if i in inf], marker="*", s=70,
               color="#22c55e", edgecolors="black", linewidths=.4, zorder=7)
    ax.autoscale(); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    cb = fig_.colorbar(sc, ax=ax, fraction=.035, pad=.01)
    cb.ax.set_facecolor("#0b1020")
    cb.set_label("planet importance", color="#f8fafc")
    cb.ax.yaxis.set_tick_params(color="#e2e8f0")
    plt.setp(cb.ax.get_yticklabels(), color="#e2e8f0")
    handles = [Line2D([0], [0], color="#38bdf8", lw=2, label="route used by a completed mission"),
               Line2D([0], [0], color="#ef4444", lw=2.5, label="route lost to an event"),
               Line2D([0], [0], color="#a78bfa", lw=1.5, ls="--", label="wormhole"),
               Line2D([0], [0], marker="o", color="none", markeredgecolor="#fb923c", markersize=9,
                      label="predicted shortage (<=60 days)"),
               Line2D([0], [0], marker="*", color="none", markerfacecolor="#22c55e", markeredgecolor="black",
                      markersize=11, label="infrastructure built")]
    legend = ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=8.5,
                       frameon=False, labelcolor="#f8fafc")
    for label in legend.get_texts():
        label.set_color("#f8fafc")
    ax.set_title(f"Civilization map after the run ({len(ids):,} of {n:,} planets shown)", color="#f8fafc")
    fig_.savefig(path, facecolor=fig_.get_facecolor())
    plt.close(fig_)


def schedule_gantt(eng, path, max_crafts=18):
    """Gantt chart of the busiest spacecraft: green = delivered, red = failed, grey = unfinished."""
    style()
    by = {}
    for r in eng.results:
        by.setdefault(r[1], []).append(r)
    top = sorted(by, key=lambda c: -len(by[c]))[:max_crafts]
    fig_, ax = plt.subplots(figsize=(12, .38 * len(top) + 2))
    col = {"done": C["green"], "failed": C["red"], "unfinished": C["gray"]}
    for row, cid in enumerate(top):
        for r in by[cid]:
            ax.barh(row, max(r[3] - r[2], 1.0), left=r[2], color=col.get(r[10], C["gray"]), edgecolor="white",
                    linewidth=.4, height=.7)
    ax.set_yticks(range(len(top))); ax.set_yticklabels([f"craft {c}" for c in top]); ax.invert_yaxis()
    ax.set_xlabel("time (hours)")
    for t in {e["time"] for e in eng.log[:60]}:
        ax.axvline(t, color="#9ca3af", lw=.4, zorder=0)
    ax.set_title(f"Mission schedule of the {len(top)} busiest spacecraft (grey lines = dynamic events)")
    ax.legend(handles=[Line2D([0], [0], color=c, lw=6, label=k) for k, c in col.items()], loc="upper right")
    fig_.savefig(path)
    plt.close(fig_)


if __name__ == "__main__":
    make_all(sys.argv[1] if len(sys.argv) > 1 else "results", sys.argv[2] if len(sys.argv) > 2 else "figures")