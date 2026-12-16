#!/usr/bin/env python3
"""
Phase 2 (online): build the maps selected in Phase 1 from Ref1 and evaluate them, and the globally fixed maps, on the
held-out query traverse. Writes results/<dataset>_<method>/evaluation.npz.

    python evaluate_on_query.py                                  # every dataset and VPR method
    python evaluate_on_query.py --datasets ORC --methods megaloc
"""
from map_density import cli
from map_density.evaluation import evaluate, save_evaluation


def main():
    args = cli.add_targets(cli.parser(__doc__.strip().splitlines()[0])).parse_args()
    for experiment in cli.experiments(args):
        print(f"\n{'=' * 100}\nPhase 2: {experiment.describe()}\n{'=' * 100}")
        for targets in args.targets:
            save_evaluation(experiment, targets, evaluate(experiment, targets))


if __name__ == "__main__":
    main()
