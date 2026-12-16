"""
Matching a traverse against a (subsampled) map and its Local Recall@1 per route segment (Section III-A.2).

A frame is correctly localised if its top-1 retrieved reference lies within the ground-truth tolerance tau of it
along the route.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

TOPK = 25          # retrievals kept per query (only the top-1 is used; kept at 25 so ties resolve as in the paper)
TOPK_WORKERS = 4   # threads of topk_retrievals (numpy releases the GIL in argpartition)


def topk_retrievals(distance_matrix, topk=TOPK, chunk_rows=256, columns=None):
    """
    (num queries, topk) indices of the closest references of each query, nearest first. columns: only these
    references (columns of distance_matrix), without copying the whole matrix; the indices then index into columns.
    """
    num_references = distance_matrix.shape[1] if columns is None else len(columns)
    topk = min(topk, num_references)
    retrievals = np.empty((distance_matrix.shape[0], topk), dtype=np.int64)

    def topk_of_chunk(start):
        rows = distance_matrix[start:start + chunk_rows]
        if columns is not None:
            rows = rows[:, columns]
        candidates = np.argpartition(rows, topk - 1, axis=1)[:, :topk]
        order = np.argsort(np.take_along_axis(rows, candidates, axis=1), axis=1)
        retrievals[start:start + chunk_rows] = np.take_along_axis(candidates, order, axis=1)

    with ThreadPoolExecutor(TOPK_WORKERS) as executor:
        list(executor.map(topk_of_chunk, range(0, distance_matrix.shape[0], chunk_rows)))
    return retrievals


def ground_truth(query_positions_m, reference_positions_m, tolerance_m):
    """
    (num queries, width) indices of the references within tolerance_m of each query along the route, padded with -1.
    The references must be in route order, so those of a query are a contiguous run.
    """
    references = np.asarray(reference_positions_m)
    queries = np.asarray(query_positions_m)
    if np.any(np.diff(references) < 0):
        raise ValueError("Reference positions must be in route order")
    starts = np.searchsorted(references, queries - tolerance_m, side="left")
    ends = np.searchsorted(references, queries + tolerance_m, side="right")
    gt = np.full((len(queries), max(int(np.max(ends - starts)), 1)), -1, dtype=int)
    for q, (start, end) in enumerate(zip(starts, ends)):
        gt[q, :end - start] = np.arange(start, end)
    return gt


def recall_at_n(gt, retrievals, n_values=(1,), max_chunk_elements=2 ** 24):
    """
    ({N: Recall@N}, (num queries,) whether each top-1 retrieval is correct): a query is correct at N if any of its
    top-N retrievals is one of the references of its gt row (-1 entries are padding).
    """
    pred, gt = np.asarray(retrievals), np.asarray(gt)
    num_queries = len(pred)
    first_hit = np.full(num_queries, np.inf)   # rank of the first retrieval within tolerance, inf if none
    chunk = max(1, max_chunk_elements // max(1, pred.shape[1] * gt.shape[1]))
    for start in range(0, num_queries, chunk):
        p, g = pred[start:start + chunk], gt[start:start + chunk]
        hits = ((p[:, :, None] == g[:, None, :]) & (g[:, None, :] != -1)).any(axis=2)
        first_hit[start:start + chunk] = np.where(hits.any(axis=1), hits.argmax(axis=1), np.inf)
    recalls = {n: float(np.mean(first_hit < n)) for n in n_values}
    return recalls, first_hit == 0


def segment_recalls(gt, retrievals, segments):
    """(N,) Local Recall@1 of each (start, end) segment of the queries."""
    correct = recall_at_n(gt, retrievals)[1]
    return np.array([float(correct[start:end].mean()) for start, end in segments])


def match(experiment, database, probe, kept_by_factor):
    """
    Every `probe` frame matched against `database` subsampled at each factor: {k: (kept references, top-k retrievals
    into them, ground truth)}, with kept_by_factor = {k: frames of `database` kept at k}.
    """
    distances = experiment.distances(database, probe)
    probe_positions = experiment.route_positions(probe)
    database_positions = experiment.route_positions(database)
    matches = {}
    for k, kept in kept_by_factor.items():
        kept = np.asarray(kept, dtype=int)
        retrievals = topk_retrievals(distances, columns=kept) if len(kept) < distances.shape[1] else \
            topk_retrievals(distances)
        matches[k] = (kept, retrievals, ground_truth(probe_positions, database_positions[kept], experiment.tolerance_m))
    return matches


def local_recalls(experiment, database, probe, kept_by_factor):
    """{k: (N,) Local Recall@1 of each segment} of `probe` matched against `database` at each factor, and the matches
    (see match)."""
    matches = match(experiment, database, probe, kept_by_factor)
    segments = experiment.segments()
    return {k: segment_recalls(gt, retrievals, segments) for k, (_, retrievals, gt) in matches.items()}, matches
