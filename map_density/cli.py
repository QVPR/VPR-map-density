"""Command-line arguments shared by the scripts: which datasets, VPR methods and target grids to run."""
import argparse

from map_density.config import DATASETS, METHODS, TARGETS
from map_density.experiment import Experiment


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    return p


def add_targets(p, default=("high",)):
    p.add_argument("--targets", nargs="+", default=list(default), choices=list(TARGETS),
                   help="target grids: high (main results) and/or low (supplementary)")
    return p


def experiments(args):
    """The main experiment of every requested dataset and VPR method."""
    for dataset in args.datasets:
        for method in args.methods:
            yield Experiment(dataset, method)
