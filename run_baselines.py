#!/usr/bin/env python3
"""
Baselines of Table I and Figure 3 on the held-out query: network-flow landmark selection (Thoma et al., CVPR 2019) at
the reference counts of our selectors, and Bayesian Selective Fusion (Molloy et al., 2020) of the reference
traverses. Run evaluate_on_query.py first. Writes results/<dataset>_<method>/baselines.npz.

    python run_baselines.py --datasets ORC --methods megaloc
    python run_baselines.py --flow-solver mosek       # in the mosek environment, with a MOSEK license
"""
from map_density import cli
from map_density.baselines import evaluate_baselines
from map_density.baselines.network_flow import SOLVERS


def main():
    p = cli.parser(__doc__.strip().splitlines()[0])
    p.add_argument("--flow-solver", default="clarabel", choices=SOLVERS,
                   help="solver of the network-flow optimisation (default: clarabel, needs no license)")
    args = p.parse_args()
    for experiment in cli.experiments(args):
        print(f"\n{'=' * 100}\nBaselines: {experiment.describe()}\n{'=' * 100}")
        evaluate_baselines(experiment, flow_solver=args.flow_solver)


if __name__ == "__main__":
    main()
