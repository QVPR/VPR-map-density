#!/usr/bin/env python3
"""
Figure 3 and Table I of the paper, and maps of the references our selectors keep, from the results of
select_density.py, evaluate_on_query.py and run_baselines.py. Writes to results/:

    fig3_success_vs_refs.png
    table1.txt
    sampling_maps/<dataset>_<method>.png    (--map-targets: target pairs to draw, or "all")

    python make_results.py
    python make_results.py --map-methods megaloc salad --map-targets 0.9,0.9 1,1
"""
import argparse

from map_density.config import DATASETS, METHODS, RESULTS, TARGETS
from map_density.evaluation import load_evaluation
from map_density.experiment import Experiment
from map_density.figures import plot_sampling_maps, plot_success_vs_refs
from map_density.selectors import variable_map
from map_density.summary import load_cases, table_text

DEFAULT_MAP_TARGETS = ((0.8, 0.8), (0.9, 0.9), (0.95, 0.95))


def target_pair(text):
    recall, rar = (float(v) for v in text.split(","))
    return recall, rar


def main():
    parser = argparse.ArgumentParser(description="Figure 3, Table I and the sampling maps")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--map-methods", nargs="+", default=["megaloc"], choices=list(METHODS),
                        help="VPR methods to draw the sampling maps of")
    parser.add_argument("--map-targets", nargs="+", default=None,
                        help='pairs "target_recall,target_rar" to draw, or "all" (default: 0.8,0.8 0.9,0.9 0.95,0.95)')
    args = parser.parse_args()

    experiments = {(d, m): Experiment(d, m) for d in args.datasets for m in args.methods}
    cases = {key: load_cases(e) for key, e in experiments.items()}
    RESULTS.mkdir(exist_ok=True)

    plot_success_vs_refs(list(cases.values()), RESULTS / "fig3_success_vs_refs.png")
    table = table_text(cases, "Table I: success rate (target pairs met) of our selectors and the baselines")
    (RESULTS / "table1.txt").write_text(table)
    print(table)
    print(f"Saved {RESULTS / 'table1.txt'}")

    if args.map_targets == ["all"]:
        pairs = [(r, p) for r in TARGETS["high"]["recall"] for p in TARGETS["high"]["rar"]]
    elif args.map_targets:
        pairs = [target_pair(t) for t in args.map_targets]
    else:
        pairs = list(DEFAULT_MAP_TARGETS)
    (RESULTS / "sampling_maps").mkdir(exist_ok=True)
    for dataset in args.datasets:
        for method in args.map_methods:
            experiment = experiments.get((dataset, method)) or Experiment(dataset, method)
            kept = experiment.reference_indices(experiment.ref1)
            segments = experiment.segments()
            plot_sampling_maps(experiment, load_evaluation(experiment), pairs,
                               RESULTS / "sampling_maps" / f"{dataset}_{method}.png",
                               lambda chosen: variable_map(chosen, segments, kept, experiment.num_frames))


if __name__ == "__main__":
    main()
