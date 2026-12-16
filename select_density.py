#!/usr/bin/env python3
"""
Phase 1 (offline): estimate the Local Recall@1 of every route segment at every candidate subsampling factor from the
reference traverses (Ref1 matched against Ref2, and back), and select the factors of the constant and the variable
selector for every pair of targets. Writes results/<dataset>_<method>/selection.npz.

    python select_density.py                                  # every dataset and VPR method
    python select_density.py --datasets ORC --methods megaloc
"""
from map_density import cli
from map_density.selection import estimate, save_selection, select


def main():
    args = cli.add_targets(cli.parser(__doc__.strip().splitlines()[0])).parse_args()
    for experiment in cli.experiments(args):
        print(f"\n{'=' * 100}\nPhase 1: {experiment.describe()}\n{'=' * 100}")
        estimates = estimate(experiment)
        for targets in args.targets:
            save_selection(experiment, targets, estimates, select(experiment, targets, estimates))


if __name__ == "__main__":
    main()
