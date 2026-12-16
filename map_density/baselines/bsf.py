"""
Baseline: Bayesian Selective Fusion (Molloy, Fischer, Milford & Nair, IEEE RA-L 2020), "Intelligent Reference Curation
for Visual Place Recognition via Bayesian Selective Fusion", Equations (4)-(11). Given the distances from the query to
several full-density reference traverses, each query selects the informative traverses and fuses them by Bayesian
data fusion with a training-free likelihood. It stores every reference traverse at k = 1.
"""
import gc

import numpy as np

GAMMA = 0.04   # reference-set selection threshold, the value of all experiments of the BSF paper


def log_likelihood_ratio(D):
    """
    Equations (10)-(11): log P(D_i | X=i) / P(D_i | X!=i) for every place i and query row of D (num queries, num
    places). The match likelihood is proportional to the number of distances >= D_i; the non-match likelihood is the
    normal distribution of the query's distances.
    """
    D = D.astype(np.float32, copy=False)
    num_queries, num_places = D.shape
    order = np.argsort(D, axis=1)
    ranks = np.empty_like(order)
    ranks[np.arange(num_queries)[:, None], order] = np.arange(1, num_places + 1)
    log_match = np.log((num_places - ranks + 1).astype(np.float32))
    del order, ranks

    mu = D.mean(axis=1, keepdims=True)
    sigma = np.maximum(D.std(axis=1, keepdims=True), 1e-12)
    log_nonmatch = -0.5 * np.log(2 * np.pi * sigma ** 2) - (D - mu) ** 2 / (2 * sigma ** 2)
    return log_match - log_nonmatch


def select_reference_sets(D_list, gamma=GAMMA):
    """Equations (4)-(5): (num queries, M) whether each reference set's smallest distance is within a fraction gamma
    of the best set's."""
    min_per_set = np.stack([D.min(axis=1) for D in D_list], axis=1)
    best = min_per_set.min(axis=1, keepdims=True)
    return (min_per_set - best) / best <= gamma


def bayesian_selective_fusion(D_list, gamma=GAMMA):
    """
    Equations (4)-(9): (num queries,) best place of each query, and the (num queries, M) mask of the reference sets
    fused for it, for M distance matrices sharing the query rows and the place columns.
    """
    mask = select_reference_sets(D_list, gamma)
    fused = np.zeros(D_list[0].shape, dtype=np.float32)
    for u, D in enumerate(D_list):
        fused += log_likelihood_ratio(D) * mask[:, u:u + 1]
        gc.collect()
    return np.argmax(fused, axis=1), mask


def fused_top1(D_list, chunk=2000):
    """bayesian_selective_fusion over chunks of queries (selection and fusion are per query)."""
    top1, mask = [], []
    for start in range(0, D_list[0].shape[0], chunk):
        t, m = bayesian_selective_fusion([D[start:start + chunk] for D in D_list])
        top1.append(t)
        mask.append(m)
    return np.concatenate(top1), np.concatenate(mask)
