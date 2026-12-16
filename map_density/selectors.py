"""
Density selection policies (Sections III-C and III-D) and the maps they select.

Estimates and costs are dicts {k: (N,) per-segment values}, in the order of the candidate factors (densest first).
"""
import numpy as np
from scipy.stats import norm

# ---------------------------------------------------------------------------------------------------------------------
# Constant selector (Section III-C)
# ---------------------------------------------------------------------------------------------------------------------


def tied_with_best(estimates):
    """
    (num_factors,) whether a factor's mean estimate lies within one standard error of the highest, for a
    (num_factors, N) array: R_k+ - R_k <= s_k / sqrt(N), with s_k the standard deviation of the per-segment
    differences to the factor k+ with the highest mean (Equation (2), second case).
    """
    est = np.asarray(estimates, dtype=float)
    diff = est[np.argmax(est.mean(axis=1))] - est
    return diff.mean(axis=1) <= diff.std(axis=1, ddof=1) / np.sqrt(est.shape[1])


def constant_selector(estimates, refs_per_segment, target_recall, target_rar, verbose=True):
    """
    Factor k* of the constant selector (Equation (2)): the sparsest factor whose estimated RAR meets the target RAR,
    or, if none does, the sparsest factor whose mean estimate is tied with the highest (tied_with_best).
    refs_per_segment: {k: (N,)} references of the map at k in each segment; "sparsest" is the fewest references.
    """
    factors = list(estimates)
    n = len(estimates[factors[0]])
    required = int(np.ceil(target_rar * n - 1e-9))   # segments that must meet the target, e.g. 63 of 78 for 0.8
    feasible = []
    for k in factors:
        meeting = int(np.sum(np.asarray(estimates[k]) >= target_recall))
        if meeting >= required:
            feasible.append((k, meeting))
    if feasible:
        chosen, meeting = min(feasible, key=lambda x: (np.sum(refs_per_segment[x[0]]), -x[1]))
        if verbose:
            print(f"  constant: k={chosen}, {meeting}/{n} segments estimated to meet R@1 >= {target_recall:g}")
        return chosen
    tied = tied_with_best([estimates[k] for k in factors])
    chosen = min((k for k, t in zip(factors, tied) if t), key=lambda k: np.sum(refs_per_segment[k]))
    if verbose:
        print(f"  constant: no factor meets RAR {target_rar:g}; k={chosen}, the sparsest tied with the best")
    return chosen


# ---------------------------------------------------------------------------------------------------------------------
# Variable selector (Section III-D)
# ---------------------------------------------------------------------------------------------------------------------


def shift_sigma(recalls_forward, recalls_reverse):
    """
    {k: sigma_k}: spread of a segment's Local Recall@1 under a change of appearance condition, from the reference
    traverses alone: the standard deviation over the segments of R(Ref1 <- Ref2) - R(Ref2 <- Ref1), divided by sqrt(2),
    as the difference of two noisy measurements has twice the variance of one.
    """
    return {k: float(np.std(np.asarray(recalls_forward[k], dtype=float) - np.asarray(recalls_reverse[k], dtype=float))
                     / np.sqrt(2)) for k in recalls_forward}


def tied_with_best_per_segment(estimates, num_queries):
    """
    (num_factors, N) whether a factor's estimate in a segment is within the binomial standard error
    sqrt(r (1 - r) / n) of the segment's highest estimate r, with n the segment's number of matched frames.
    """
    est = np.asarray(estimates, dtype=float)
    best = est.max(axis=0)
    return est >= best - np.sqrt(best * (1.0 - best) / np.maximum(np.asarray(num_queries, dtype=float), 1.0))


def variable_selector(estimates, costs, target_recall, target_rar, sigma, num_queries, confidence, verbose=True):
    """
    Per-segment factors {k_i} of the variable selector (Equation (3)): the fewest references such that, with
    probability `confidence`, at least target_rar * N segments reach target_recall on a new traverse. Segment i meets
    the target at factor k with probability pi_ik = Phi((R_ik - target) / sigma_k), so the number of segments meeting
    it has mean mu = sum pi and variance v = sum pi (1 - pi), and

        minimise sum_i c_ik_i   subject to   mu - z sqrt(v) >= target_rar * N,   z = Phi^-1(confidence).

    Solved by Lagrangian relaxation: for a weight eta, each segment takes argmin_k (c_ik - eta pi_ik), and eta is set
    by bisection to the smallest value that satisfies the constraint. If no choice satisfies it, each segment takes
    the sparsest factor with pi_ik >= confidence, or if there is none, the sparsest factor tied with its highest
    estimate (tied_with_best_per_segment; num_queries: (N,) matched frames per segment).
    """
    factors = list(estimates)
    est = np.array([np.asarray(estimates[k], dtype=float) for k in factors])   # (num_factors, N)
    cost = np.array([np.asarray(costs[k], dtype=float) for k in factors])
    n = est.shape[1]
    segments = np.arange(n)

    z = norm.ppf(confidence)
    sigmas = np.array([sigma[k] for k in factors])[:, None]
    p = norm.cdf((est - target_recall + 1e-9) / np.maximum(sigmas, 1e-6))
    required = target_rar * n

    def pick(eta):
        return np.argmin(cost - eta * p, axis=0)

    def lower_bound(idx):
        p_chosen = p[idx, segments]
        return p_chosen.sum() - z * np.sqrt(np.sum(p_chosen * (1.0 - p_chosen)))

    eta_hi = 1e7
    if lower_bound(pick(eta_hi)) < required:
        reaches = p >= confidence
        allowed = np.where(reaches.any(axis=0), reaches, tied_with_best_per_segment(est, num_queries))
        idx = np.argmin(np.where(allowed, cost, np.inf), axis=0)
        if verbose:
            print(f"  variable: RAR {target_rar:g} at R@1 >= {target_recall:g} not reachable with {confidence:.0%} "
                  f"confidence; per segment the sparsest factor reaching it with {confidence:.0%} confidence "
                  f"({int(reaches.any(axis=0).sum())}/{n} segments), else the sparsest tied with its best")
    else:
        eta_lo = 0.0
        for _ in range(60):
            eta_mid = 0.5 * (eta_lo + eta_hi)
            if lower_bound(pick(eta_mid)) >= required:
                eta_hi = eta_mid
            else:
                eta_lo = eta_mid
        idx = pick(eta_hi)
    if verbose:
        print(f"  variable: expected {p[idx, segments].sum():.1f}/{n} segments meet R@1 >= {target_recall:g} "
              f"({confidence:.0%} bound {lower_bound(idx):.1f}, required {required:.1f}), "
              f"cost {cost[idx, segments].sum():.0f} references")
    return [factors[i] for i in idx]


# ---------------------------------------------------------------------------------------------------------------------
# References per segment and the selected maps
# ---------------------------------------------------------------------------------------------------------------------


def refs_per_segment(kept_by_factor, segments):
    """{k: (N,) references of the constant map at k in each segment}."""
    starts = np.array([s for s, _ in segments])
    ends = np.array([e for _, e in segments])
    return {k: np.array([int(np.sum((kept >= s) & (kept < e))) for s, e in zip(starts, ends)])
            for k, kept in kept_by_factor.items()}


def segment_costs(refs, segments, sampling_positions):
    """
    {k: (N,) c_ik}: expected references of segment i at factor k (Equation (3)), ceil(n / k) l_i / L, with l_i the
    length of the segment on the sampling positions (route stretched by view change) and L that of the route.
    A variable map is sampled continuously across the segments (variable_map), so a segment at k holds about its
    stretched length over the spacing of k, whatever the phase of the constant map's grid there. k = 1 keeps every
    frame, so its cost is the exact count.
    """
    starts = np.array([s for s, _ in segments])
    ends = np.array([e for _, e in segments])
    positions = np.asarray(sampling_positions)
    lengths = positions[np.minimum(ends, len(positions) - 1)] - positions[starts]
    weights = lengths / np.sum(lengths)
    return {k: np.asarray(counts, dtype=float) if k == 1 else np.sum(counts) * weights for k, counts in refs.items()}


def variable_map(chosen, segments, kept_by_factor, num_references):
    """
    Frames of the map with factor chosen[i] in segment i (Section III-D, last paragraph). The map is walked
    continuously along the route: from each reference, the next one is the next reference of the constant map at the
    factor of the segment the reference lies in, so no gap between neighbouring references is wider than the spacing
    of the segment in which it starts. A step into a later segment goes no further than the first reference that
    segment's own factor keeps, so each segment holds the references of its own factor from its start. A uniform
    choice gives the constant map at that factor.
    """
    starts = np.array([start for start, _ in segments])
    route_end = min(segments[-1][1], num_references)
    selected = []
    i, ref = 0, starts[0] - 1   # the walk starts at the first frame the first segment's factor keeps
    while True:
        kept = kept_by_factor[chosen[i]]
        position = np.searchsorted(kept, ref, side="right")
        next_ref = kept[position] if position < len(kept) else route_end
        last = int(np.searchsorted(starts, min(next_ref, route_end - 1), side="right")) - 1
        for later in range(i + 1, last + 1):
            kept_later = kept_by_factor[chosen[later]]
            first = np.searchsorted(kept_later, starts[later], side="left")
            if first < len(kept_later):
                next_ref = min(next_ref, kept_later[first])
        if next_ref >= route_end:
            break
        ref = int(next_ref)
        i = int(np.searchsorted(starts, ref, side="right")) - 1
        selected.append(ref)
    return np.array(selected, dtype=int)


BUDGET_TOLERANCE = 1e-6   # references; rounding of sums of fractional costs


def fit_to_budget(chosen, costs, factors_sparse_to_dense, budget):
    """
    Per-segment factors `chosen` fitted to a reference budget: while over it, the segments with the most references
    are made sparser (by the smallest step that removes the whole excess, else one step); then any headroom is spent
    making the sparsest segments denser (densest factor affordable). Returns a new list.
    """
    budget = budget + BUDGET_TOLERANCE
    order = factors_sparse_to_dense
    position_of = {k: p for p, k in enumerate(order)}
    current = list(chosen)
    seg_costs = [costs[current[i]][i] for i in range(len(current))]
    total = sum(seg_costs)

    progress = True
    while total > budget and progress:
        progress = False
        for seg in sorted(range(len(current)), key=lambda i: seg_costs[i], reverse=True):
            if total <= budget:
                break
            pos = position_of[current[seg]]
            if pos == 0:
                continue
            target = order[pos - 1]
            for p in range(pos - 1, -1, -1):
                if seg_costs[seg] - costs[order[p]][seg] >= total - budget:
                    target = order[p]
                    break
            total += costs[target][seg] - seg_costs[seg]
            seg_costs[seg] = costs[target][seg]
            current[seg] = target
            progress = True

    if total < budget:
        def upgrade_key(i):
            pos = position_of[current[i]]
            if pos == len(order) - 1:
                return (float("inf"), float("inf"))
            return (pos, costs[order[pos + 1]][i] - seg_costs[i])

        for seg in sorted(range(len(current)), key=upgrade_key):
            remaining = budget - total
            if remaining <= 0:
                break
            pos = position_of[current[seg]]
            if pos == len(order) - 1:
                continue
            target = current[seg]
            for p in range(len(order) - 1, pos, -1):
                if costs[order[p]][seg] - seg_costs[seg] <= remaining:
                    target = order[p]
                    break
            if target != current[seg]:
                total += costs[target][seg] - seg_costs[seg]
                seg_costs[seg] = costs[target][seg]
                current[seg] = target
    return current


def match_ref_count(chosen, costs, factors_sparse_to_dense, target_count, count_refs, max_steps=40):
    """
    Per-segment factors `chosen` fitted to target_count references of the map (or the closest count below it), e.g.
    the count of the constant selector (Section IV-B). The costs only approximate the count of the map, which gains or
    loses a few references wherever the factor changes, so the budget given to fit_to_budget is searched by bisection.
    count_refs: chosen -> number of references of its map.
    """
    lo, hi = 0.0, float(np.sum(costs[factors_sparse_to_dense[-1]]))
    budget = float(min(target_count, hi))
    best, best_count = None, -1
    for _ in range(max_steps):
        candidate = fit_to_budget(chosen, costs, factors_sparse_to_dense, budget)
        count = count_refs(candidate)
        if count <= target_count:
            if count > best_count:
                best, best_count = candidate, count
            if count == target_count:
                break
            lo = budget
        else:
            hi = budget
        if hi - lo < 0.5:
            break
        budget = (lo + hi) / 2
    if best is None:   # every map tried has too many references: the sparsest one
        best = fit_to_budget(chosen, costs, factors_sparse_to_dense, 0.0)
    return best
