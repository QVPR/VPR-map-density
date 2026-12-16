"""
Phase 1, offline (Section III): from the reference traverses alone, estimate the Local Recall@1 of every segment at
every candidate factor, and select the factors of the constant and the variable selector for every pair of targets.
"""
import os

import numpy as np

from map_density.config import CONFIDENCE, RIDGE_ALPHA, TARGETS
from map_density.experiment import merge_estimates
from map_density.local_recall import local_recalls
from map_density.predictor import fit_predict, segment_features
from map_density.selectors import (constant_selector, refs_per_segment, segment_costs, shift_sigma,
                                   variable_selector)


def match_reference_pairs(experiment, verbose=True):
    """
    {(map, matched traverse): ({k: (N,) Local Recall@1}, {k: (N, 4) predictor features})} of the estimation pairs
    and of the reverse pair (Ref2, Ref1), from which the spread sigma_k of the variable selector is estimated.
    """
    ref1, ref2 = experiment.refs[:2]
    pairs = list(experiment.estimation_pairs)
    if (ref2, ref1) not in pairs:
        pairs.append((ref2, ref1))
    segments = experiment.segments()
    results = {}
    for database, probe in pairs:
        if verbose:
            print(f"Matching {probe} against {database} subsampled at k = {list(experiment.factors)}")
        recalls, matches = local_recalls(experiment, database, probe, experiment.reference_indices(database))
        features = {k: segment_features(kept[retrievals[:, 0]], segments, experiment.tolerance_u, experiment.segment_u)
                    for k, (kept, retrievals, _) in matches.items()}
        results[database, probe] = (recalls, features)
        if verbose:
            print("  mean Local Recall@1: " + ", ".join(f"k={k} {np.mean(r):.3f}" for k, r in recalls.items()))
    return results


def estimate(experiment, verbose=True):
    """
    The inputs of the selectors, computed from the reference traverses:
      lookup     {k: (N,)} measured Local Recall@1 of the estimation pairs, merged per segment (the main estimator)
      predictor  {k: (N,)} Local Recall@1 predicted by the Ridge regression of each pair, merged likewise
      sigma      {k: sigma_k} spread of a segment's Local Recall@1 under a change of condition
      refs       {k: (N,)} references of the constant map at k in each segment (costs of the constant selector)
      costs      {k: (N,)} expected references of each segment at k in a variable map (costs of the variable selector)
      num_queries (N,) frames per segment
      pairs      the output of match_reference_pairs
    """
    pairs = match_reference_pairs(experiment, verbose)
    ref1, ref2 = experiment.refs[:2]
    segments = experiment.segments()
    estimation = [pairs[pair] for pair in experiment.estimation_pairs]
    lookup = merge_estimates([recalls for recalls, _ in estimation], experiment.merge)
    predictor = merge_estimates([fit_predict(features, recalls, RIDGE_ALPHA) for recalls, features in estimation],
                                experiment.merge)
    sigma = shift_sigma(pairs[ref1, ref2][0], pairs[ref2, ref1][0])
    refs = refs_per_segment(experiment.reference_indices(ref1), segments)
    costs = segment_costs(refs, segments, experiment.sampling_positions(ref1))
    if verbose:
        print("Spread of Local Recall@1 under a change of condition: "
              + ", ".join(f"k={k} {s:.4f}" for k, s in sigma.items()))
    return dict(lookup=lookup, predictor=predictor, sigma=sigma, refs=refs, costs=costs,
                num_queries=np.array([end - start for start, end in segments]), pairs=pairs)


def select(experiment, targets="high", estimates=None, verbose=True):
    """
    Factors chosen by the constant and the variable selector, with the lookup and the predictor estimates, for every
    pair of targets (rows: target Local Recall@1, columns: target RAR). Returns a dict of arrays (see save_selection).
    """
    if estimates is None:
        estimates = estimate(experiment, verbose)
    target_recalls, target_rars = TARGETS[targets]["recall"], TARGETS[targets]["rar"]
    n = len(experiment.segments())
    shape = (len(target_recalls), len(target_rars))
    chosen = {f"{policy}_{estimator}": np.zeros(shape + ((n,) if policy == "variable" else ()), dtype=int)
              for policy in ("constant", "variable") for estimator in ("lookup", "predictor")}
    for i, target_recall in enumerate(target_recalls):
        for j, target_rar in enumerate(target_rars):
            if verbose:
                print(f"\n=== Target Local Recall@1 {target_recall:g}, target RAR {target_rar:g} ===")
            for estimator in ("lookup", "predictor"):
                if verbose:
                    print(f" {estimator}:")
                chosen[f"constant_{estimator}"][i, j] = constant_selector(
                    estimates[estimator], estimates["refs"], target_recall, target_rar, verbose)
                chosen[f"variable_{estimator}"][i, j] = variable_selector(
                    estimates[estimator], estimates["costs"], target_recall, target_rar, estimates["sigma"],
                    estimates["num_queries"], CONFIDENCE, verbose)
    return chosen


def _stack(per_factor):
    return np.array([per_factor[k] for k in per_factor])


def save_selection(experiment, targets, estimates, chosen):
    """
    selection.npz: factors (K,); segments (N, 2) frames [start, end); targets_recall, targets_rar;
    lookup, predictor (K, N) estimated Local Recall@1; sigma (K,); refs, costs (K, N);
    constant_lookup, constant_predictor (T, R) chosen factor; variable_lookup, variable_predictor (T, R, N) chosen
    factor per segment; recalls_ref1_ref2 (K, N), features_ref1_ref2 (K, N, 4) of Ref1 <- Ref2 (predictor ablations).
    """
    ref1, ref2 = experiment.refs[:2]
    recalls, features = estimates["pairs"][ref1, ref2]
    path = experiment.selection_file(targets)
    os.makedirs(path.parent, exist_ok=True)
    np.savez(path, factors=np.array(experiment.factors), segments=np.array(experiment.segments()),
             targets_recall=np.array(TARGETS[targets]["recall"]), targets_rar=np.array(TARGETS[targets]["rar"]),
             lookup=_stack(estimates["lookup"]), predictor=_stack(estimates["predictor"]),
             sigma=_stack(estimates["sigma"]), refs=_stack(estimates["refs"]), costs=_stack(estimates["costs"]),
             recalls_ref1_ref2=_stack(recalls), features_ref1_ref2=_stack(features), **chosen)
    print(f"Saved {path}")
    return path
