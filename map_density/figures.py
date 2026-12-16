"""Figure 3 (success rate vs. map size) and the maps of the selected references."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from map_density.summary import pool, success_and_ratio  # noqa: E402

# seaborn's "paper" context at font_scale 1.2, as the figures of the paper
PAPER_STYLE = {"font.size": 11.52, "axes.labelsize": 11.52, "axes.titlesize": 11.52, "legend.fontsize": 10.56,
               "xtick.labelsize": 10.56, "ytick.labelsize": 10.56, "axes.linewidth": 1.0, "grid.linewidth": 0.8,
               "lines.linewidth": 2, "patch.linewidth": 0.8, "xtick.major.width": 1.0, "ytick.major.width": 1.0,
               "xtick.major.size": 4.8, "ytick.major.size": 4.8, "pdf.fonttype": 42, "ps.fonttype": 42}

RED, GREEN, ORANGE, PURPLE = "#C8102E", "#00875A", "#E07B00", "#6A3D9A"
INK, MUTED = "#1a1a1a", "#5f6368"
# model: (face colour, edge colour, marker, size, legend label, alpha, zorder); dict order is the legend order
SCATTER_STYLES = {
    "constant_lookup": (RED, "#660011", "*", 150, "Constant (ours)", 0.7, 8),
    "variable_lookup_matched": (GREEN, "#004422", "^", 85, "Variable (ours), Constant's map size", 0.9, 7),
    "variable_lookup": ("white", GREEN, "^", 85, "Variable (ours), own map size", 0.9, 6),
    "flow_constant": (ORANGE, "#7a4300", "D", 40, "Network flow, Constant's map size", 0.9, 5),
    "flow_variable": ("white", ORANGE, "D", 40, "Network flow, Variable's map size", 0.9, 5),
    "bsf": (PURPLE, "#3a1f57", "s", 45, "BSF (Ref1 + Ref2 at $k$=1)", 0.9, 5),
}
# k: (x, y offset in points, horizontal alignment) of the k labels; the other k at FIXED_LABEL_DEFAULT
FIXED_LABEL_DEFAULT = (7, -3, "left")
FIXED_LABEL_OFFSETS = {1: (7, -3, "left"), 3: (7, -5.5, "left"), 4: (3, 5, "right"), 5: (3, 5, "right"),
                       15: (3, 5, "right"),
                       # k = 10, 20, ..., 50: right of the marker, centred on it; the bunched k = 40 and k = 45, 50
                       # (side by side) spread by 1 pt each so they do not touch
                       10: (5, -2.3, "left"), 20: (5, -2.3, "left"), 25: (5, -2.3, "left"), 30: (5, -2.3, "left"),
                       35: (5, -2.3, "left"), 40: (5, -1.3, "left"), 45: (5, -3.3, "left"), 50: (24.5, -2.6, "left")}


def plot_success_vs_refs(cases_list, path, usetex=False):
    """
    Figure 3: success rate vs. mean map size over every case (pair of targets x VPR method x dataset) of
    cases_list (summary.load_cases outputs). Circles: one fixed k for every case; markers: our selectors and the
    baselines. BSF, at twice the references of the full map, is drawn on a broken x-axis at 2.
    """
    pooled = pool(cases_list)
    percent = "\\%" if usetex else "%"
    fixed = sorted(int(m[len("fixed_k"):]) for m in pooled if m.startswith("fixed_k"))
    baselines = all(m in pooled for m in ("flow_constant", "flow_variable", "bsf"))

    with matplotlib.rc_context({**PAPER_STYLE, "text.usetex": usetex}):
        figsize = (3.5 * 1.3, 3.5 * 0.618 * 1.3)
        if baselines:
            fig, (ax, ax_bsf) = plt.subplots(1, 2, sharey=True, figsize=figsize,
                                             gridspec_kw={"width_ratios": [12, 1], "wspace": 0.05})
        else:
            fig, ax = plt.subplots(figsize=figsize)

        # fixed densities, joined in order of map size
        points = [(k, *success_and_ratio(pooled, f"fixed_k{k}")) for k in fixed]
        colours = plt.cm.Blues(np.linspace(0.95, 0.35, len(fixed)))
        ax.plot([p[2] for p in points], [p[1] for p in points], color="#9aa0a6", lw=1, ls="--", zorder=2)
        for colour, (k, success, ratio) in zip(colours, points):
            ax.scatter(ratio, success, color=colour, s=30, zorder=3, edgecolors="black", linewidths=0.5)
            dx, dy, ha = FIXED_LABEL_OFFSETS.get(k, FIXED_LABEL_DEFAULT)
            ax.annotate(f"$k$={k}", (ratio, success), textcoords="offset points", xytext=(dx, dy), fontsize=6.5,
                        color=MUTED, ha=ha)

        plotted = {}
        for model, (colour, edge, marker, size, _, alpha, zorder) in SCATTER_STYLES.items():
            if model not in pooled:
                continue
            success, ratio = success_and_ratio(pooled, model)
            print(f"  {model}: success {success:.2f}%, mean map size {100 * ratio:.2f}%")
            (ax_bsf if model == "bsf" else ax).scatter(ratio, success, color=colour, s=size, marker=marker,
                                                        edgecolors=edge, linewidths=0.9, zorder=zorder, alpha=alpha)
            plotted[model] = (ratio, success)

        if baselines:   # join our selectors to network flow at the same map size
            for ours, flow in (("constant_lookup", "flow_constant"), ("variable_lookup", "flow_variable")):
                (x0, y0), (x1, y1) = plotted[ours], plotted[flow]
                ax.plot([x0, x1], [y0, y1], color=ORANGE, lw=0.8, ls=":", zorder=4)
            (x0, y0), (_, y1) = plotted["constant_lookup"], plotted["flow_constant"]
            ax.annotate("same\nmap size", (x0, y1 + 0.45 * (y0 - y1)), textcoords="offset points", xytext=(-4, 0),
                        fontsize=6.5, color=MUTED, va="center", ha="right")
        ax.annotate("Constant (ours): one $k$ for\nthe whole route, chosen\nseparately per target pair",
                    plotted["constant_lookup"], textcoords="offset points", xytext=(-16, 2), fontsize=7, color=INK,
                    ha="right", va="top", arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8, shrinkA=2, shrinkB=6))

        ax.set_xlabel("Mean map size (relative to the full map, $k$=1)", fontsize=9)
        ax.set_ylabel(f"Success rate ({percent})", fontsize=9)
        for a in fig.axes:
            a.tick_params(labelsize=8)
        ax.set_xlim(-0.02, 1.08)
        ax.set_ylim(-3, 108)
        if baselines:
            ax_bsf.set_xlim(1.9, 2.1)
            ax_bsf.set_xticks([2.0])
            ax.spines["right"].set_visible(False)
            ax_bsf.spines["left"].set_visible(False)
            ax_bsf.tick_params(axis="y", left=False)
            kw = dict(marker=[(-1, -1.5), (1, 1.5)], markersize=6, linestyle="none", color="k", mec="k", mew=0.8,
                      clip_on=False)
            ax.plot([1, 1], [0, 1], transform=ax.transAxes, **kw)
            ax_bsf.plot([0, 0], [0, 1], transform=ax_bsf.transAxes, **kw)

        handles = [Line2D([0], [0], marker="o", color="#9aa0a6", ls="--", lw=1, markerfacecolor=colours[3],
                          markeredgecolor="k", markersize=5, label="Fixed $k$, same for every target pair")]
        for model, (colour, edge, marker, size, label, alpha, _) in SCATTER_STYLES.items():
            if model in plotted:
                handles.append(Line2D([0], [0], marker=marker, color=colour, markeredgecolor=edge, linestyle="none",
                                      markersize=np.sqrt(size) * 0.65, alpha=alpha, label=label))
        ax.legend(handles=handles, fontsize=6.5, loc="lower right", framealpha=0.9, borderpad=0.4, labelspacing=0.35)
        plt.tight_layout()
        fig.savefig(path, bbox_inches="tight", dpi=200)
        plt.close(fig)
    print(f"Saved {path}")
    success, ratio = success_and_ratio(pooled, "constant_lookup")
    return {"cases": len(pooled["constant_lookup"][0]), "constant_success": success, "constant_ratio": ratio}


DOT_LIMIT_FRAMES = 10000   # on longer routes (Nordland: 33,151 frames over 729 km) the references merge into a line
STRIP_TICKS = (1, 5, 15, 30, 50)


def plot_sampling_maps(experiment, evaluation, target_pairs, path, frames_of):
    """
    For each (target Local Recall@1, target RAR) of target_pairs, the references kept by our constant selector and by
    our variable selector at the constant selector's map size (lookup estimates), coloured by the factor k of their
    segment: as dots on the route of Ref1 where they can be told apart (Oxford RobotCar), else as the colour of the
    route itself (Nordland); and below, k along the route. frames_of(chosen) -> the Ref1 frames of the map with factor
    chosen[i] in segment i.
    """
    from map_density.config import DATASETS, METHOD_LABELS

    xy = np.asarray(experiment.route_xy(experiment.ref1))
    positions_km = np.asarray(experiment.route_positions(experiment.ref1)) / 1000
    segments = np.array(evaluation["segments"])
    factors = list(evaluation["factors"])
    full_refs = evaluation["fixed_refs"][list(evaluation["fixed_factors"]).index(1)]
    cmap = plt.get_cmap("viridis_r", len(factors))   # one colour per candidate factor, dense = light
    norm = BoundaryNorm(np.arange(len(factors) + 1) - 0.5, len(factors))
    targets_recall, targets_rar = list(evaluation["targets_recall"]), list(evaluation["targets_rar"])
    models = (("constant_lookup", "Constant (ours)"), ("variable_lookup_matched", "Variable (ours), Constant's map size"))
    show_dots = experiment.num_frames <= DOT_LIMIT_FRAMES
    edges = np.append(positions_km[segments[:, 0]], positions_km[-1])
    tick_factors = [k for k in factors if k in STRIP_TICKS or k == factors[-1]]

    fig = plt.figure(figsize=(9, 6.2 * len(target_pairs)), layout="constrained")
    for sub, (target_recall, target_rar) in zip(np.atleast_1d(fig.subfigures(len(target_pairs), 1, hspace=0.04)),
                                                 target_pairs):
        i, j = targets_recall.index(target_recall), targets_rar.index(target_rar)
        grid = sub.add_gridspec(2, 2, height_ratios=[4, 1.1])
        strip = sub.add_subplot(grid[1, :])
        for col, (model, label) in enumerate(models):
            chosen = np.asarray(evaluation[f"{model}_factors"][i, j])
            frame_factor = np.empty(len(xy), dtype=int)
            for (start, end), k in zip(segments, chosen):
                frame_factor[start:end] = factors.index(k)
            ax = sub.add_subplot(grid[0, col])
            if show_dots:
                ax.plot(xy[:, 1], xy[:, 0], color="#d9d9d9", lw=4, solid_capstyle="round", zorder=1)
                frames = np.asarray(frames_of(chosen))
                ax.scatter(xy[frames, 1], xy[frames, 0], c=frame_factor[frames], cmap=cmap, norm=norm, s=7,
                           linewidths=0.2, edgecolors="0.25", zorder=2)
            else:
                lines = LineCollection(np.stack([xy[:-1, ::-1], xy[1:, ::-1]], axis=1), cmap=cmap, norm=norm, lw=3)
                lines.set_array(frame_factor[:-1])
                ax.add_collection(lines)
            ax.autoscale()
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_xticks([])
            ax.set_yticks([])
            refs = evaluation[f"{model}_refs"][i, j]
            achieved = evaluation[f"{model}_rar"][i, j]
            met = achieved - min(target_rar, evaluation["achievable_rar"][i, j]) >= -0.005
            k_text = f"k = {chosen[0]}" if len(set(chosen)) == 1 else f"k = {min(chosen)}-{max(chosen)}"
            ax.set_title(f"{label}\n{k_text}, {refs} refs ({100 * refs / full_refs:.1f}% of k = 1)\n"
                         f"query RAR {achieved:.2f} ({'met' if met else 'missed'})", fontsize=9)
            strip.stairs([factors.index(k) for k in chosen], edges, baseline=None, lw=1.4 if col else 2.4,
                         color=GREEN if col else RED, label=label, alpha=0.9, zorder=3 - col)
        strip.set_yticks([factors.index(k) for k in tick_factors], [str(k) for k in tick_factors], fontsize=7)
        strip.set_ylim(-0.5, len(factors) - 0.5)
        strip.set_ylabel("k", fontsize=9)
        strip.set_xlabel("position along the route of Ref1 (km)", fontsize=9)
        strip.set_xlim(0, positions_km[-1])
        strip.tick_params(axis="x", labelsize=8)
        strip.grid(axis="y", alpha=0.3, lw=0.5)
        strip.legend(fontsize=7, loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False, borderaxespad=0.2)
        sub.suptitle(f"Target Local Recall@1 {target_recall:g}, target RAR {target_rar:g}", fontsize=11,
                     fontweight="bold")
        colorbar = sub.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=sub.axes[1:], shrink=0.8,
                                pad=0.02, ticks=range(len(factors)))
        colorbar.ax.set_yticklabels([str(k) for k in factors], fontsize=7)
        colorbar.set_label("factor k of the segment", fontsize=9)
    fig.suptitle(f"{DATASETS[experiment.dataset]['label']}, {METHOD_LABELS[experiment.method]}: references kept by "
                 f"our selectors", fontsize=12)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved {path}")
