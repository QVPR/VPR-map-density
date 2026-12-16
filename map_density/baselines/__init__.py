"""
Reference-selection baselines of Table I and Figure 3, evaluated on the query as our selectors:
  - network flow (Thoma et al.) at the reference count of our constant selector and of our variable selector (lookup
    estimates, the variable selector at its own count);
  - BSF (Molloy et al.), which fuses the full-density reference traverses.
"""
import os

import numpy as np

from map_density.baselines import bsf, network_flow
from map_density.evaluation import load_evaluation, rar
from map_density.local_recall import ground_truth, segment_recalls, topk_retrievals


def subset_recalls(experiment, distances, frames):
    """(N,) query Local Recall@1 with the map of the Ref1 frames `frames` (top-1 retrieval)."""
    retrievals = topk_retrievals(distances, topk=1, columns=np.asarray(frames))
    gt = ground_truth(experiment.route_positions(experiment.qry),
                      experiment.route_positions(experiment.ref1)[frames], experiment.tolerance_m)
    return segment_recalls(gt, retrievals, experiment.segments())


def network_flow_results(experiment, evaluation, verbose=True, solver="clarabel"):
    """(T, R) query RAR and reference count of network flow at the counts of our constant and variable selectors."""
    ref1, qry = experiment.ref1, experiment.qry
    xy = np.asarray(experiment.route_xy(ref1))
    if experiment.dataset == "nordland":
        xy = network_flow.close_gaps(xy)
    descriptors = experiment.descriptors(ref1, paired_with=qry)
    distances = experiment.distances(ref1, qry)
    cache_dir = experiment.results_dir / "network_flow"
    recalls_by_budget = {}

    def recalls(budget):
        if budget not in recalls_by_budget:
            frames = network_flow.select_landmarks(xy, descriptors, budget, cache_dir, solver)
            recalls_by_budget[budget] = (subset_recalls(experiment, distances, frames), len(frames))
        return recalls_by_budget[budget]

    out = {}
    for name, ours in (("flow_constant", "constant_lookup"), ("flow_variable", "variable_lookup")):
        budgets = evaluation[f"{ours}_refs"]
        out[f"{name}_rar"] = np.zeros(budgets.shape)
        out[f"{name}_refs"] = np.zeros(budgets.shape, dtype=int)
        for (i, j), budget in np.ndenumerate(budgets):
            seg_recalls, count = recalls(int(budget))
            out[f"{name}_rar"][i, j] = rar(seg_recalls, evaluation["targets_recall"][i])
            out[f"{name}_refs"][i, j] = count
        if verbose:
            print(f"Network flow at the counts of {ours}: RAR\n{np.round(out[f'{name}_rar'], 2)}")
    return out


def bsf_results(experiment, evaluation, verbose=True):
    """Query Local Recall@1 of BSF fusing all reference traverses at k = 1, and its RAR."""
    distances = [experiment.distances(ref, experiment.qry) for ref in experiment.refs]   # all kept in memory
    top1, mask = bsf.fused_top1(distances)
    gt = ground_truth(experiment.route_positions(experiment.qry), experiment.route_positions(experiment.ref1),
                      experiment.tolerance_m)
    recalls = segment_recalls(gt, top1[:, None], experiment.segments())
    if verbose:
        print(f"BSF: reference sets fused per query {mask.sum(axis=1).mean():.2f} of {len(experiment.refs)}, "
              f"mean Local Recall@1 {recalls.mean():.4f}")
    targets = evaluation["targets_recall"]
    bsf_rar = np.repeat(np.array([rar(recalls, t) for t in targets])[:, None], len(evaluation["targets_rar"]), axis=1)
    return {"bsf_recalls": recalls, "bsf_rar": bsf_rar, "bsf_refs": len(experiment.refs) * experiment.num_frames}


def evaluate_baselines(experiment, targets="high", verbose=True, flow_solver="clarabel"):
    evaluation = load_evaluation(experiment, targets)
    results = network_flow_results(experiment, evaluation, verbose, flow_solver)
    results.update(bsf_results(experiment, evaluation, verbose))
    path = experiment.baselines_file
    os.makedirs(path.parent, exist_ok=True)
    np.savez(path, targets_recall=evaluation["targets_recall"], targets_rar=evaluation["targets_rar"], **results)
    print(f"Saved {path}")
    return results
