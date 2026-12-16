"""
Baseline: network-flow landmark selection of Thoma et al., "Mapping, Localization and Path Planning for Image-based
Navigation using Visual Features and Map" (CVPR 2019), with the authors' code in third_party/image_navigation_python.

The landmarks are selected from Ref1 alone (its frame positions and the descriptor distances between nearby frames):
the optimisation gives a flow through each frame, and the frames carrying the most flow are the landmarks. It does
not choose how many to keep, so it is given the reference count chosen by our selectors.

Differences to the authors' demo (image_navigation_python/demo.py):
  - Their sample_with_flow() solves the optimisation with MOSEK. landmark_node_flow() sets up the same optimisation
    for either solver (SOLVERS): Clarabel (default) is open source and needs no license; MOSEK needs a license
    (free for academic use, https://www.mosek.com/products/academic-licenses/). Both solve this convex problem to
    optimality, so they give the same landmarks up to near-ties in the flow.
  - Their metric hyperparameters (edge radius, anchor spacing) were set for one landmark per 2 m. Positions are
    divided by a unit length chosen per budget so that the landmarks are LANDMARK_SPACING units apart, as in the demo.
  - The demo offers about 13 candidate frames per landmark; for sparser budgets Ref1 is thinned to about that ratio
    (CANDIDATES_PER_LANDMARK), which bounds the size of the optimisation.
"""
import os
import random
import sys
import time

import numpy as np
from scipy import sparse
from sklearn.neighbors import KDTree

from map_density.config import REPO

sys.path.insert(0, str(REPO / "third_party" / "image_navigation_python"))
from helper import adjacent_edges, get_edges, integrate_path, sensitivity  # noqa: E402  (the authors' code)

CANDIDATES_PER_LANDMARK = 13
LANDMARK_SPACING = 2   # mean landmark spacing in the unit of the authors' hyperparameters
MAX_DIST = 10          # topology of the authors' get_edges (demo values)
DIFF_TO_PATH = 2
SEED = 0
SOLVERS = ("clarabel", "mosek")


def close_gaps(xy, factor=2):
    """
    The track with every step longer than `factor` times the median step shortened to the median step. Network flow
    only links frames within MAX_DIST units, so its graph would split at the Nordland tunnels that the frames skip,
    and no flow would run from the first to the last frame.
    """
    steps = np.diff(xy, axis=0)
    lengths = np.hypot(steps[:, 0], steps[:, 1])
    median = np.median(lengths)
    long = lengths > factor * median
    steps[long] *= (median / lengths[long])[:, None]
    return np.vstack([xy[:1], xy[0] + np.cumsum(steps, axis=0)])


def select_landmarks(xy_m, descriptors, budget, cache_dir, solver="clarabel"):
    """
    `budget` landmark frames of a traverse with track xy_m (metres) and descriptors, sorted. The flow through each
    frame is cached in cache_dir.
    """
    if solver not in SOLVERS:
        raise ValueError(f"Unknown solver {solver!r}; choose from {SOLVERS}")
    num_frames = xy_m.shape[0]
    if budget >= num_frames:
        return np.arange(num_frames)

    unit_m = integrate_path(xy_m)[-1] / budget / LANDMARK_SPACING
    stride = max(1, round(num_frames / budget / CANDIDATES_PER_LANDMARK))
    candidates = np.arange(0, num_frames, stride)
    cache_file = os.path.join(cache_dir, f"node_flow_N{budget}_unit{unit_m:.2f}m{'' if stride == 1 else f'_every{stride}'}"
                                         f"{'' if solver == 'clarabel' else f'_{solver}'}.npy")

    if os.path.isfile(cache_file):
        node_flow = np.load(cache_file)
    else:
        print(f"Selecting {budget} landmarks from {len(candidates)} frames, position unit {unit_m:.2f} m")
        xy = xy_m[candidates] / unit_m
        edges, geo_dists = get_edges(xy, MAX_DIST, DIFF_TO_PATH)
        feat_dists = edge_feature_distances(descriptors, candidates[edges])
        node_flow = np.full(num_frames, -1.0)   # frames that are not candidates are never selected
        node_flow[candidates] = landmark_node_flow(xy, edges, [0], [len(candidates) - 1], geo_dists, feat_dists,
                                                        solver=solver)
        os.makedirs(cache_dir, exist_ok=True)
        np.save(cache_file, node_flow)

    # the frames with the highest flow, as in the authors' sample_with_flow
    return np.sort(np.argsort(node_flow)[-budget:])


def edge_feature_distances(descriptors, edges, chunk=10000):
    """Euclidean descriptor distance of the two frames of each edge."""
    feat_dists = np.empty(edges.shape[1])
    for start in range(0, edges.shape[1], chunk):
        diff = descriptors[edges[0, start:start + chunk]] - descriptors[edges[1, start:start + chunk]]
        feat_dists[start:start + chunk] = np.einsum("ij,ij->i", diff, diff, dtype=np.float64)
    return np.sqrt(feat_dists)


def greedy_anchors(xy, a_dist, a_nn):
    """The authors' helper.greedy_anchors (farthest-point sampling), without rebuilding a KD-tree per anchor."""
    n = xy.shape[0]
    first = random.randrange(n)
    is_selected = np.zeros(n, dtype=bool)
    is_selected[first] = True
    nn_dists = np.linalg.norm(xy - xy[first], axis=1)
    nn_dists[first] = -np.inf
    while not is_selected.all():
        i_max = np.argmax(nn_dists)
        if nn_dists[i_max] < (a_dist / 2):
            break
        is_selected[i_max] = True
        nn_dists = np.minimum(nn_dists, np.linalg.norm(xy - xy[i_max], axis=1))
        nn_dists[i_max] = -np.inf

    # anchor neighbourhood: the anchor and its a_nn nearest neighbours
    selected = np.flatnonzero(is_selected)
    remaining = np.flatnonzero(~is_selected)
    nn_i = KDTree(xy[remaining]).query(xy[selected], return_distance=False, k=a_nn)
    return selected.tolist(), np.concatenate([selected[:, None], remaining[nn_i]], axis=1)


def landmark_node_flow(xy, edges, source_idx, sink_idx, geo_dists, feat_dists, min_feat_dist=1e-3,
                       solver="clarabel"):
    """The optimisation of the authors' sampling.sample_with_flow; returns the flow through each node."""
    T = 0.1      # total flow
    a_dist = 4   # distance between anchors
    a_nn = 5     # images in an anchor neighbourhood
    tg = 0.1     # flow through an anchor neighbourhood

    feat_dists = np.asarray(feat_dists) / np.median(feat_dists)
    # identical frames (stationary vehicle) would give an edge cost of 1e6, which the solvers cannot handle accurately
    feat_dists = np.maximum(feat_dists, min_feat_dist)
    costs = 1. / (1e-6 + feat_dists)

    random.seed(SEED)
    anchors, a_nbh = greedy_anchors(xy, a_dist, a_nn)

    # capacities; source and sink edges carry the total flow
    special = np.isin(edges[0], source_idx + sink_idx) | np.isin(edges[1], source_idx + sink_idx)
    caps = np.where(special, T, geo_dists)

    # directed graph
    arc_cap = np.concatenate([caps, caps])
    arc_base = np.concatenate([costs, costs])
    arc_i = np.concatenate([edges[0], edges[1]])
    arc_j = np.concatenate([edges[1], edges[0]])
    n = len(xy)
    print(f"{n} nodes, {len(arc_i)} arcs, {len(anchors)} anchors")

    arc_sens = np.maximum(sensitivity([arc_i, arc_j], np.concatenate([feat_dists, feat_dists])), 1e-9)

    # edges adjacent to each anchor neighbourhood (geometric representation)
    outgoing, incoming = adjacent_edges(n, [arc_i, arc_j])
    anchor_adj_edges = []
    for a in range(len(anchors)):
        adjacent = []
        for nn in a_nbh[a, :]:
            adjacent = adjacent + outgoing[nn] + incoming[nn]
        anchor_adj_edges.append(list(set(adjacent)))

    start = time.time()
    solve = solve_flow_mosek if solver == "mosek" else solve_flow
    flow, objective, status = solve(n, arc_i, arc_j, arc_cap, arc_base, arc_sens, source_idx, sink_idx, T, tg,
                                    anchor_adj_edges)
    print(f"{solver} status: {status}, objective: {objective:.6f}, time: {time.time() - start:.0f} s")
    return np.bincount(arc_i, weights=flow, minlength=n)


def flow_constraints(n, arc_i, arc_j, source_idx, sink_idx, T, anchor_adj_edges):
    """Linear constraints on the flow f per arc: A_eq f = b_eq (flow conservation) and A_anchor f >= tg."""
    narcs = len(arc_i)
    arcs = np.arange(narcs)
    # flow conservation: outgoing - incoming = T at the sources, -T at the sinks, 0 elsewhere; the last sink's
    # equality is implied by the others
    net_out = np.zeros(n)
    net_out[source_idx] = T
    net_out[sink_idx] = -T * (float(len(source_idx)) / float(len(sink_idx)))
    incidence = sparse.coo_matrix((np.concatenate([np.ones(narcs), -np.ones(narcs)]),
                                   (np.concatenate([arc_i, arc_j]), np.concatenate([arcs, arcs]))),
                                  shape=(n, narcs)).tocsr()
    keep = np.setdiff1d(np.union1d(arc_i, arc_j), sink_idx[-1:])

    # anchor constraint: flow on the edges adjacent to an anchor neighbourhood >= tg
    rows = np.repeat(np.arange(len(anchor_adj_edges)), [len(adj) for adj in anchor_adj_edges])
    cols = np.concatenate(anchor_adj_edges)
    A_anchor = sparse.coo_matrix((np.ones(len(cols)), (rows, cols)), shape=(len(anchor_adj_edges), narcs)).tocsr()
    return incidence[keep], net_out[keep], A_anchor


def solve_flow(n, arc_i, arc_j, arc_cap, arc_base, arc_sens, source_idx, sink_idx, T, tg, anchor_adj_edges):
    """The MOSEK model of the authors' sample_with_flow, for the Clarabel solver."""
    import clarabel

    # variables x = [f (flow per arc), z (additional cost per arc)]; minimise arc_base . f + sum(z)
    narcs = len(arc_i)
    arcs = np.arange(narcs)
    q = np.concatenate([arc_base, np.ones(narcs)])

    A_eq, b_eq, A_anchor = flow_constraints(n, arc_i, arc_j, source_idx, sink_idx, T, anchor_adj_edges)
    A_eq = sparse.hstack([A_eq, sparse.csr_matrix((A_eq.shape[0], narcs))])
    A_anchor = sparse.hstack([-A_anchor, sparse.csr_matrix((A_anchor.shape[0], narcs))])
    b_anchor = -tg * np.ones(A_anchor.shape[0])

    # f >= 0 (f <= arc_cap and z >= 0 follow from the cones below)
    A_pos = sparse.coo_matrix((-np.ones(narcs), (arcs, arcs)), shape=(narcs, 2 * narcs))
    b_pos = np.zeros(narcs)

    # visual representation: rotated quadratic cone 2 lhs1 lhs2 >= f^2 per arc, lhs1 = (arc_cap - f) / 2,
    # lhs2 = z / (arc_sens arc_cap), as the second-order cone (lhs1 + lhs2, lhs1 - lhs2, sqrt(2) f)
    z_scale = 1. / (arc_sens * arc_cap)
    cone_rows = np.concatenate([3 * arcs, 3 * arcs, 3 * arcs + 1, 3 * arcs + 1, 3 * arcs + 2])
    cone_cols = np.concatenate([arcs, narcs + arcs, arcs, narcs + arcs, arcs])
    cone_vals = np.concatenate([0.5 * np.ones(narcs), -z_scale, 0.5 * np.ones(narcs), z_scale,
                                -np.sqrt(2) * np.ones(narcs)])
    A_cone = sparse.coo_matrix((cone_vals, (cone_rows, cone_cols)), shape=(3 * narcs, 2 * narcs))
    b_cone = np.zeros(3 * narcs)
    b_cone[0::3] = 0.5 * arc_cap
    b_cone[1::3] = 0.5 * arc_cap

    A = sparse.vstack([A_eq, A_pos, A_anchor, A_cone], format="csc")
    b = np.concatenate([b_eq, b_pos, b_anchor, b_cone])
    cones = [clarabel.ZeroConeT(A_eq.shape[0]), clarabel.NonnegativeConeT(narcs + A_anchor.shape[0])] + \
            [clarabel.SecondOrderConeT(3)] * narcs
    P = sparse.csc_matrix((2 * narcs, 2 * narcs))

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    solution = clarabel.DefaultSolver(P, q, A, b, cones, settings).solve()
    if str(solution.status) not in ("Solved", "AlmostSolved"):
        raise RuntimeError(f"Landmark selection did not converge: {solution.status}")
    return np.array(solution.x[:narcs]), solution.obj_val, solution.status


def solve_flow_mosek(n, arc_i, arc_j, arc_cap, arc_base, arc_sens, source_idx, sink_idx, T, tg, anchor_adj_edges):
    """The authors' MOSEK Fusion model of sample_with_flow, with the constraints as sparse matrices."""
    try:
        import mosek.fusion as mf
    except ImportError as e:
        raise ImportError("MOSEK is not installed: use the mosek environment (pixi run -e mosek ...) or "
                          "--flow-solver clarabel") from e

    def fusion_matrix(m):
        m = m.tocoo()
        return mf.Matrix.sparse(m.shape[0], m.shape[1], m.row.astype(np.int32), m.col.astype(np.int32),
                                m.data.astype(float))

    narcs = len(arc_i)
    arc_cap = np.asarray(arc_cap, dtype=float)
    A_eq, b_eq, A_anchor = flow_constraints(n, arc_i, arc_j, source_idx, sink_idx, T, anchor_adj_edges)
    with mf.Model("LandmarkSelectionModel") as M:
        f = M.variable("f", narcs, mf.Domain.inRange(0., arc_cap))   # flow per arc
        z = M.variable("z", narcs, mf.Domain.greaterThan(0.))        # additional cost per arc
        M.objective(mf.ObjectiveSense.Minimize, mf.Expr.add(mf.Expr.dot(np.asarray(arc_base, dtype=float), f),
                                                            mf.Expr.sum(z)))
        M.constraint(mf.Expr.mul(fusion_matrix(A_eq), f), mf.Domain.equalsTo(b_eq))
        M.constraint(mf.Expr.mul(fusion_matrix(A_anchor), f), mf.Domain.greaterThan(tg))
        # visual representation: rotated quadratic cone 2 lhs1 lhs2 >= f^2 per arc
        lhs1 = mf.Expr.mul(0.5, mf.Expr.sub(mf.Expr.constTerm(arc_cap), f))
        lhs2 = mf.Expr.mulElm(1. / (np.asarray(arc_sens) * arc_cap), z)
        M.constraint(mf.Expr.hstack(lhs1, lhs2, f), mf.Domain.inRotatedQCone().axis(1))
        M.solve()
        status = M.getPrimalSolutionStatus()
        if status not in (mf.SolutionStatus.Optimal,):
            raise RuntimeError(f"Landmark selection did not converge: {status}")
        return np.array(f.level()), M.primalObjValue(), status
