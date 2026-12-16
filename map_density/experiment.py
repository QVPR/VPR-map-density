"""
An Experiment names the traverses playing each role (Section III-A) and resolves everything that follows: the route
segments, the candidate factors, the reference frames kept at each factor, the distance matrices of each pair of
traverses, and where the results are written.

    refs       (Ref1, Ref2, ..., RefN). Ref1 is the map that is subsampled; every other reference is matched against
               it to estimate the Local Recall@1 of each segment. Default: the dataset's (Ref1, Ref2).
    qry        held-out query traverse, Qry1. Default: the dataset's.
    symmetric  also estimate in the reverse direction (RefN as the map, Ref1 matched against it).
    merge      how the estimates of several pairs are combined per segment ("min": the lowest; "mean").
    segment_u  segment length d in units of the nominal frame spacing u. Default: the dataset's.
    view_change_weight  share of the references spread by view change, the rest by distance (Section III-A.1).
               Default: 0.5; 0 spaces the references uniformly by distance.

The defaults are the main experiments of the paper; the other settings are its ablations.
"""
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from map_density import route
from map_density.config import DATASETS, FACTORS, RESULTS, VPR_FEATURES

MERGE_FUNCTIONS = {"min": np.min, "mean": np.mean}
SUBSET_FILE = "subset.npz"   # a pair that is a part of a run on more images (see load_distances)


@dataclass(frozen=True)
class Experiment:
    dataset: str
    method: str
    refs: tuple = None
    qry: str = None
    symmetric: bool = False
    merge: str = "min"
    segment_u: int = None
    view_change_weight: float = route.VIEW_CHANGE_WEIGHT

    def __post_init__(self):
        defaults = DATASETS[self.dataset]
        refs = tuple(self.refs) if self.refs is not None else defaults["refs"]
        object.__setattr__(self, "refs", refs)
        if self.qry is None:
            object.__setattr__(self, "qry", defaults["qry"])
        if self.segment_u is None:
            object.__setattr__(self, "segment_u", defaults["segment_u"])
        if len(refs) < 2 or len(set(refs)) != len(refs):
            raise ValueError(f"At least two distinct reference traverses are required, got {refs}")
        if self.qry in refs:
            raise ValueError(f"The query {self.qry!r} must be held out from the references {refs}")
        if self.merge not in MERGE_FUNCTIONS:
            raise ValueError(f"Unknown merge={self.merge!r}; choose from {list(MERGE_FUNCTIONS)}")
        if not 0 <= self.view_change_weight < 1:
            raise ValueError(f"view_change_weight must be in [0, 1), got {self.view_change_weight}")

    # ----- traverses and route -----
    @property
    def ref1(self):
        return self.refs[0]

    @property
    def num_frames(self):
        return DATASETS[self.dataset]["num_frames"]

    @property
    def unit_m(self):
        """Nominal frame spacing u in metres."""
        return DATASETS[self.dataset]["unit_m"]

    @property
    def segment_m(self):
        return round(self.segment_u * self.unit_m)

    @property
    def tolerance_m(self):
        return round(DATASETS[self.dataset]["tolerance_u"] * self.unit_m)

    @property
    def tolerance_u(self):
        return DATASETS[self.dataset]["tolerance_u"]

    def route_positions(self, traverse):
        return route.route_positions(self.dataset, traverse)

    def route_xy(self, traverse):
        return route.route_xy(self.dataset, traverse)

    @lru_cache(maxsize=None)
    def segments(self):
        """(start_frame, end_frame) of each segment of d metres along Ref1's route."""
        return tuple(route.segment_boundaries(self.route_positions(self.ref1), self.segment_m))

    @property
    def estimation_pairs(self):
        """(map, matched traverse) pairs whose Local Recall@1 estimates the difficulty of each segment; the first is
        (Ref1, Ref2)."""
        pairs = [(self.ref1, ref) for ref in self.refs[1:]]
        if self.symmetric:
            pairs += [(ref, self.ref1) for ref in self.refs[1:]]
        return pairs

    # ----- subsampling -----
    @property
    def factors(self):
        """Candidate factors K: up to the dataset's sparsest, and before the first one that leaves a segment of Ref1
        without a reference (condition (a) of Section III-A)."""
        return self._candidate_factors()

    @lru_cache(maxsize=None)
    def _candidate_factors(self):
        factors = [k for k in FACTORS if k <= DATASETS[self.dataset]["max_factor"]]
        starts = np.array([start for start, _ in self.segments()])
        for i, (k, kept) in enumerate(self.reference_indices(self.ref1, factors).items()):
            empty = len(starts) - len(np.unique(np.searchsorted(starts, kept, side="right") - 1))
            if empty:
                print(f"  NOTE: k={k} leaves {empty}/{len(starts)} segments of {self.ref1} without a reference; "
                      f"candidate factors limited to k <= {factors[i - 1]}")
                return tuple(factors[:i])
        return tuple(factors)

    @property
    def fixed_factors(self):
        """Factors of the globally fixed maps (Figure 3): the candidates and every factor of FACTORS."""
        return tuple(sorted(set(self.factors) | set(FACTORS)))

    @lru_cache(maxsize=None)
    def sampling_positions(self, traverse):
        """Positions of the frames of `traverse` stretched where its descriptors change fast (view-change sampling)."""
        descriptors = self.descriptors(traverse)
        return route.view_change_positions(self.route_positions(traverse), descriptors,
                                           route.VIEW_CHANGE_WINDOW_U * self.unit_m, self.view_change_weight)

    def reference_indices(self, traverse, factors=None):
        """{k: frames of `traverse` kept at factor k}, for the factors (default: the candidates)."""
        return route.reference_indices(self.sampling_positions(traverse), self.factors if factors is None else factors)

    # ----- VPR features -----
    def pair_dir(self, database, query):
        return VPR_FEATURES / f"{self.method}_{self.dataset}_{database}_{query}"

    def _pair(self, database, probe):
        """(folder of the pair, whether it holds the reverse pair, so its matrix must be transposed)."""
        for folder, transposed in ((self.pair_dir(database, probe), False), (self.pair_dir(probe, database), True)):
            if (folder / "distances.npy").exists() or (folder / SUBSET_FILE).exists():
                return folder, transposed
        raise FileNotFoundError(f"No distance matrix of {database} <- {probe} ({self.dataset}, {self.method}) in "
                                f"{VPR_FEATURES}; run extract_vpr_features.py")

    def distances(self, database, probe):
        """(probe frames, database frames) descriptor distance matrix, read-only. The last matrix read is kept."""
        folder, transposed = self._pair(database, probe)
        return _dense_matrix(str(folder), transposed, self.num_frames)

    def descriptors(self, traverse, paired_with=None):
        """(num_frames, D) descriptors of a traverse, from its pair with `paired_with`; default: with Ref2 (Ref1) or
        with Ref1 (other traverses)."""
        other = paired_with or (self.refs[1] if traverse == self.ref1 else self.ref1)
        folder, transposed = self._pair(traverse, other)
        return load_descriptors(folder, "queries" if transposed else "database")

    # ----- results -----
    @property
    def tag(self):
        """Empty for the main experiments, so their results keep the plain names."""
        default_refs = DATASETS[self.dataset]["refs"]
        tag = ""
        if self.refs == default_refs[::-1]:
            tag += "_swapped"
        elif self.refs != default_refs:
            tag += "_refs-" + "-".join(self.refs)
        if self.symmetric:
            tag += "_sym"
        if len(self.estimation_pairs) > 1:
            tag += f"_{self.merge}"
        if self.segment_u != DATASETS[self.dataset]["segment_u"]:
            tag += f"_seg{self.segment_u}"
        if self.view_change_weight != route.VIEW_CHANGE_WEIGHT:
            tag += f"_view{self.view_change_weight:g}"
        return tag

    @property
    def name(self):
        return f"{self.dataset}_{self.method}{self.tag}"

    @property
    def results_dir(self):
        """Selection results (independent of the query)."""
        return RESULTS / self.name

    @property
    def query_dir(self):
        """Evaluation results on the query; another query than the dataset's gets its own folder."""
        if self.qry == DATASETS[self.dataset]["qry"]:
            return self.results_dir
        return self.results_dir / f"qry-{self.qry}"

    def selection_file(self, targets="high"):
        return self.results_dir / f"selection{'' if targets == 'high' else '_' + targets}.npz"

    def evaluation_file(self, targets="high"):
        return self.query_dir / f"evaluation{'' if targets == 'high' else '_' + targets}.npz"

    @property
    def baselines_file(self):
        return self.query_dir / "baselines.npz"

    def describe(self):
        pairs = ", ".join(f"{database}<-{probe}" for database, probe in self.estimation_pairs)
        merge = f", merge={self.merge}" if len(self.estimation_pairs) > 1 else ""
        return (f"{self.dataset}/{self.method}: refs={'+'.join(self.refs)} [{pairs}{merge}], qry={self.qry}, "
                f"d={self.segment_u}u ({self.segment_m} m), tau={self.tolerance_m} m, k={list(self.factors)}")


def merge_estimates(estimates, how="min"):
    """{k: (N,)} per-segment estimates of several pairs combined per segment and factor ("min" | "mean")."""
    return {k: MERGE_FUNCTIONS[how](np.stack([np.asarray(e[k], dtype=float) for e in estimates]), axis=0)
            for k in estimates[0]}


def _full_run_file(subset_path, subset, name):
    """File `name` of the run a subset.npz is part of (its folder relative to VPR_FEATURES)."""
    return os.path.join(os.path.dirname(os.path.dirname(subset_path)), str(subset["full_run"]), name)


def load_distances(folder, chunk=2048):
    """
    The (queries, database) matrix of a pair: its distances.npy, or, for a subset.npz, the rows `queries_rows` and
    columns `database_rows` of the distances.npy of the run it names (`full_run`), e.g. the Nordland frames outside
    tunnels of a run on all 35,768 frames. This avoids storing a second copy of a 4 GB matrix.
    """
    path = os.path.join(folder, SUBSET_FILE)
    if not os.path.exists(path):
        return np.load(os.path.join(folder, "distances.npy"))
    subset = np.load(path)
    rows, columns = subset["queries_rows"], subset["database_rows"]
    full = np.load(_full_run_file(path, subset, "distances.npy"), mmap_mode="r")
    distances = np.empty((len(rows), len(columns)), dtype=full.dtype)
    for start in range(0, len(rows), chunk):   # whole rows read at once, a chunk at a time
        distances[start:start + chunk] = full[rows[start:start + chunk]][:, columns]
    return distances


def load_descriptors(folder, key):
    """The `key` ("database" or "queries") descriptors of a pair (see load_distances)."""
    path = os.path.join(folder, SUBSET_FILE)
    if not os.path.exists(path):
        return np.load(os.path.join(folder, f"{key}_descriptors.npy"))
    subset = np.load(path)
    return np.load(_full_run_file(path, subset, f"{key}_descriptors.npy"), mmap_mode="r")[subset[f"{key}_rows"]]


_dense_cache = {}


def _dense_matrix(folder, transposed, num_frames):
    key = (folder, transposed)
    if key not in _dense_cache:
        _dense_cache.clear()   # free the previous matrix before reading the next
        matrix = load_distances(folder)
        if transposed:
            matrix = matrix.T
        matrix = np.ascontiguousarray(matrix)
        if matrix.shape != (num_frames, num_frames):
            raise ValueError(f"{folder} holds a {matrix.shape} matrix, expected {num_frames} frames of each traverse")
        matrix.flags.writeable = False
        _dense_cache[key] = matrix
    return _dense_cache[key]
