"""
Phase 2, online (Section IV-B): the maps selected in Phase 1 are built from Ref1 and evaluated on the held-out query
traverse Qry1, together with the globally fixed maps.

A pair of targets (target Local Recall@1 R, target RAR rho) is met if the query RAR, the fraction of segments with
Local Recall@1 >= R, reaches rho, or, if no constant map of a candidate factor reaches rho, the highest RAR of one
that does not (the achievable RAR); with a tolerance of 0.005 (met_targets).
"""
import os

import numpy as np

from map_density.config import TARGETS
from map_density.local_recall import ground_truth, local_recalls, segment_recalls, topk_retrievals
from map_density.selectors import match_ref_count, refs_per_segment, segment_costs, variable_map

SUCCESS_TOLERANCE = 0.005
# Models evaluated on the query. "matched": the variable map fitted to the reference count of the constant selector
# with the same estimator, as in Table I.
SELECTOR_MODELS = ("constant_lookup", "variable_lookup", "variable_lookup_matched",
                   "constant_predictor", "variable_predictor", "variable_predictor_matched")


def rar(recalls, target_recall):
    """Recall Achievement Rate: fraction of the segments whose Local Recall@1 reaches the target."""
    return float(np.mean(np.asarray(recalls) >= target_recall))


def achievable_rar(candidate_rars, target_rar):
    """The lowest RAR of a constant map at or above target_rar, or the highest if none reaches it."""
    candidate_rars = np.asarray(candidate_rars)
    above = candidate_rars >= target_rar
    return float(candidate_rars[above].min() if above.any() else candidate_rars.max())


def met_targets(achieved_rar, targets_rar, achievable):
    """(T, R) whether each pair of targets is met by the achieved (T, R) RAR."""
    effective = np.minimum(np.asarray(targets_rar)[None, :], achievable)
    return np.asarray(achieved_rar) - effective >= -SUCCESS_TOLERANCE


class MapEvaluator:
    """Local Recall@1 on the query, and reference count, of the map with factor chosen[i] in segment i, each map
    evaluated once (the same maps come up for many pairs of targets)."""

    def __init__(self, experiment, kept_by_factor):
        self.experiment = experiment
        self.kept = kept_by_factor
        self.segments = experiment.segments()
        self.distances = experiment.distances(experiment.ref1, experiment.qry)
        self.query_positions = experiment.route_positions(experiment.qry)
        self.reference_positions = experiment.route_positions(experiment.ref1)
        self._recalls, self._frames = {}, {}

    def frames(self, chosen):
        key = tuple(int(k) for k in chosen)
        if key not in self._frames:
            self._frames[key] = variable_map(key, self.segments, self.kept, self.distances.shape[1])
        return self._frames[key]

    def count(self, chosen):
        return len(self.frames(chosen))

    def set_recalls(self, chosen, recalls):
        self._recalls[tuple(int(k) for k in chosen)] = recalls

    def recalls(self, chosen):
        key = tuple(int(k) for k in chosen)
        if key not in self._recalls:
            frames = self.frames(key)
            retrievals = topk_retrievals(self.distances, columns=frames)
            gt = ground_truth(self.query_positions, self.reference_positions[frames], self.experiment.tolerance_m)
            self._recalls[key] = segment_recalls(gt, retrievals, self.segments)
        return self._recalls[key]


def evaluate(experiment, targets="high", verbose=True):
    """Evaluate the Phase 1 selection of `experiment` on its query. Returns a dict of arrays (see save_evaluation)."""
    selection = np.load(experiment.selection_file(targets))
    factors = tuple(int(k) for k in selection["factors"])
    if factors != experiment.factors:
        raise ValueError(f"{experiment.selection_file(targets)} was selected for k = {factors}, not "
                         f"{experiment.factors}; rerun select_density.py")
    ref1, qry = experiment.ref1, experiment.qry
    segments = experiment.segments()
    n = len(segments)

    # Globally fixed maps: one factor for the whole route
    kept = experiment.reference_indices(ref1, experiment.fixed_factors)
    if verbose:
        print(f"Matching {qry} against {ref1} subsampled at k = {list(experiment.fixed_factors)}")
    fixed_recalls, _ = local_recalls(experiment, ref1, qry, kept)
    fixed_refs = {k: int(np.sum(counts)) for k, counts in refs_per_segment(kept, segments).items()}

    candidates = {k: kept[k] for k in factors}
    evaluator = MapEvaluator(experiment, candidates)
    for k in factors:   # a uniform choice gives the constant map
        evaluator.set_recalls([k] * n, fixed_recalls[k])
        assert evaluator.count([k] * n) == fixed_refs[k], f"the map of a uniform k={k} differs from the constant map"
    costs = segment_costs(refs_per_segment(candidates, segments), segments, experiment.sampling_positions(ref1))
    sparse_to_dense = sorted(factors, reverse=True)

    target_recalls, target_rars = TARGETS[targets]["recall"], TARGETS[targets]["rar"]
    shape = (len(target_recalls), len(target_rars))
    out = {f"{model}_{field}": np.zeros(shape + extra, dtype=dtype) for model in SELECTOR_MODELS
           for field, extra, dtype in (("rar", (), float), ("refs", (), int), ("factors", (n,), int),
                                       ("recalls", (n,), float))}
    achievable = np.zeros(shape)
    for i, target_recall in enumerate(target_recalls):
        candidate_rars = [rar(fixed_recalls[k], target_recall) for k in factors]
        for j, target_rar in enumerate(target_rars):
            achievable[i, j] = achievable_rar(candidate_rars, target_rar)
            for estimator in ("lookup", "predictor"):
                constant = [int(selection[f"constant_{estimator}"][i, j])] * n
                variable = [int(k) for k in selection[f"variable_{estimator}"][i, j]]
                constant_count = evaluator.count(constant)
                matched = match_ref_count(variable, costs, sparse_to_dense, constant_count, evaluator.count)
                for model, chosen in ((f"constant_{estimator}", constant), (f"variable_{estimator}", variable),
                                      (f"variable_{estimator}_matched", matched)):
                    recalls = evaluator.recalls(chosen)
                    out[f"{model}_rar"][i, j] = rar(recalls, target_recall)
                    out[f"{model}_refs"][i, j] = evaluator.count(chosen)
                    out[f"{model}_factors"][i, j] = chosen
                    out[f"{model}_recalls"][i, j] = recalls
            if verbose:
                print(f"R={target_recall:g} rho={target_rar:g} (achievable {achievable[i, j]:.2f}): " + ", ".join(
                    f"{model} {out[f'{model}_rar'][i, j]:.2f} ({out[f'{model}_refs'][i, j]} refs)"
                    for model in SELECTOR_MODELS if model.endswith("lookup") or model.endswith("lookup_matched")))
    return dict(out, achievable_rar=achievable, factors=np.array(factors),
                fixed_factors=np.array(experiment.fixed_factors),
                fixed_recalls=np.array([fixed_recalls[k] for k in experiment.fixed_factors]),
                fixed_refs=np.array([fixed_refs[k] for k in experiment.fixed_factors]),
                targets_recall=np.array(target_recalls), targets_rar=np.array(target_rars),
                segments=np.array(segments))


def save_evaluation(experiment, targets, results):
    """
    evaluation.npz: factors (K,) candidates; fixed_factors (F,), fixed_recalls (F, N) query Local Recall@1 and
    fixed_refs (F,) reference count of each globally fixed map; targets_recall (T,), targets_rar (R,);
    achievable_rar (T, R); per model of SELECTOR_MODELS: <model>_rar, <model>_refs (T, R), <model>_factors,
    <model>_recalls (T, R, N) factor and query Local Recall@1 of each segment.
    """
    path = experiment.evaluation_file(targets)
    os.makedirs(path.parent, exist_ok=True)
    np.savez(path, **results)
    print(f"Saved {path}")
    return path


def load_evaluation(experiment, targets="high"):
    with np.load(experiment.evaluation_file(targets)) as data:
        return {key: data[key] for key in data.files}


def fixed_rar(evaluation, k):
    """(T, R) query RAR of the globally fixed map at factor k (independent of the target RAR)."""
    index = list(evaluation["fixed_factors"]).index(k)
    recalls = evaluation["fixed_recalls"][index]
    per_target = [rar(recalls, t) for t in evaluation["targets_recall"]]
    return np.repeat(np.array(per_target)[:, None], len(evaluation["targets_rar"]), axis=1)
