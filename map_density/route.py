"""
Positions of the frames along the route, the route segments, and the reference frames kept at each subsampling
factor k (Section III-A).

Positions are metres along the route from the first frame, through which frames of different traverses are
associated:
  Nordland  the GPS track of the frames (all four traverses are synchronised, so they share it), in UTM metres,
            written by preprocess/nordland_positions.py.
  ORC       the RTK pose at each image timestamp (preprocess/orc_positions.py), smoothed over a few frames, as the
            frames are not strictly in time order and the raw track zigzags along the road.
"""
from functools import lru_cache

import numpy as np
from scipy.ndimage import uniform_filter1d

from map_density.config import DATASET_FILES, DATASETS

NORDLAND_POSITIONS = DATASET_FILES / "nordland_positions.npy"   # (35768, 2) northing, easting of every frame
ORC_POSITIONS = DATASET_FILES / "orc_positions.npz"             # <traverse>_rtk_xy, <traverse>_outside, ...
NORDLAND_NUM_IMAGES = 35768
ORC_SMOOTHING_FRAMES = 11   # ~12 m; removes the along-road zigzag of ORC frames that are out of time order

# Nordland tunnels: images first .. end - 1 (images-{first:05d}.png) are nearly black and are left out, as in the
# frame set of Patch-NetVLAD (its "Nordland match" notebook); unlike that set, frames where the train is slow or
# stopped are kept, as the references are spaced by route position. 33,151 of the 35,768 frames are left.
NORDLAND_TUNNELS = [
    (1870, 2029), (2313, 2333), (2341, 2355), (4093, 4097), (6501, 6506), (6756, 6773), (8479, 8484), (8489, 8494),
    (9967, 9979), (10239, 10268), (10408, 10416), (10944, 10947), (10985, 10991), (10997, 11003), (11008, 11019),
    (11022, 11028), (11030, 11032), (11037, 11048), (11057, 11065), (11101, 11107), (11129, 11146), (11225, 11228),
    (11280, 11286), (11915, 12036), (12057, 12062), (12074, 12082), (12165, 12168), (12204, 12208), (12319, 12365),
    (12409, 12417), (12472, 12481), (13620, 13628), (14320, 14348), (14390, 14400), (16203, 16206), (16472, 16484),
    (16690, 16695), (16933, 16936), (17054, 17068), (17177, 17183), (17734, 17756), (17868, 17902), (17974, 17986),
    (17991, 17996), (18161, 18170), (18330, 18443), (18540, 18550), (18580, 18588), (18661, 18683), (18955, 18966),
    (18977, 18986), (19019, 19026), (19092, 19100), (19170, 19185), (20310, 20354), (20540, 20547), (20594, 20599),
    (20737, 20760), (21058, 21063), (21478, 21499), (21832, 21872), (21947, 21961), (21986, 22003), (22014, 22030),
    (22037, 22048), (22149, 22152), (22174, 22197), (22212, 22241), (22249, 22251), (22263, 22269), (22279, 22344),
    (22358, 22361), (22397, 22430), (22442, 22450), (22483, 22502), (22571, 22578), (22593, 22596), (22944, 22950),
    (22999, 23004), (23026, 23029), (23045, 23049), (23141, 23148), (23166, 23171), (23197, 23214), (23402, 23407),
    (23486, 23493), (23496, 23503), (23519, 23534), (23571, 23577), (23593, 23598), (23666, 23675), (23691, 23703),
    (23707, 23711), (23842, 23855), (23950, 23955), (24988, 24997), (25004, 25030), (25037, 25044), (25256, 25320),
    (25373, 25380), (25398, 25406), (25507, 25521), (25825, 25846), (26086, 26091), (26120, 26135), (26890, 26897),
    (26997, 27012), (27408, 27423), (27432, 27435), (27926, 27943), (28687, 28693), (29321, 29331), (29384, 29421),
    (29525, 29532), (29693, 29707), (29974, 29981), (29994, 30010), (30073, 30091), (30103, 30106), (30137, 30142),
    (30174, 30179), (30204, 30211), (31301, 31325), (31332, 31340), (31396, 31410), (31433, 31437), (31448, 31482),
    (31492, 31551), (31611, 31628), (31666, 31712), (31748, 31796), (31823, 31828), (31831, 31836), (31848, 31865),
    (31903, 31965), (31998, 32062), (32102, 32128), (32143, 32165), (32214, 32242), (32344, 32348), (33317, 33328),
    (33341, 33346), (33370, 33386), (33430, 33513), (33717, 33721), (33754, 33781), (33917, 33923), (34234, 34242),
    (34631, 34655), (34742, 34757), (34775, 34811), (34849, 34857), (34978, 34992), (35362, 35366), (35386, 35390),
    (35395, 35400), (35430, 35440), (35464, 35466),
]

# View-change sampling (Section III-A.1): each metre of the route weighs w = 1/2 + 1/2 v / mean(v)
VIEW_CHANGE_WEIGHT = 0.5     # share of the references spread by view change, the rest by distance
VIEW_CHANGE_WINDOW_U = 2     # v is measured between the frames 2u behind and ahead
VIEW_CHANGE_NOISE_PERCENTILE = 5   # this percentile of v over the route is change unrelated to motion


def nordland_frames():
    """Frame index k (image images-{k+1:05d}.png) of the Nordland frames outside tunnels, in route order."""
    inside = np.zeros(NORDLAND_NUM_IMAGES, dtype=bool)
    for first, end in NORDLAND_TUNNELS:
        inside[first - 1:end - 1] = True
    return np.flatnonzero(~inside)


def positions_file(dataset):
    """Route positions of a dataset other than Nordland and ORC: dataset_files/<dataset>_positions.npz with
    `frames`, the (num_frames,) image file names in route order, and per traverse `<traverse>`, the (num_frames, 2)
    planar track of the frames in metres (e.g. UTM northing, easting)."""
    path = DATASET_FILES / f"{dataset}_positions.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; see 'Using another dataset' in README.md")
    return path


def frame_names(dataset):
    """Image file names of the frames of a traverse used in the paper, in route order."""
    if dataset == "nordland":
        return [f"images-{k + 1:05d}.png" for k in nordland_frames()]
    if dataset == "ORC":
        return [f"{k:06d}.png" for k in range(DATASETS["ORC"]["num_frames"])]
    with np.load(positions_file(dataset)) as gt:
        return [str(name) for name in gt["frames"]]


def cumulative_distance(xy):
    """(N,) distance travelled along a (N, 2) track, starting at 0."""
    steps = np.sqrt(np.sum(np.diff(xy, axis=0) ** 2, axis=1))
    return np.cumsum(np.insert(steps, 0, 0.0))


def orc_route_xy(rtk_xy, outside):
    """(N, 2) ORC route track of the RTK poses of consecutive frames: frames whose timestamp lies outside the RTK log
    are placed between their neighbours, then the track is smoothed over ORC_SMOOTHING_FRAMES frames."""
    xy = np.array(rtk_xy, dtype=float)
    index = np.arange(len(xy))
    for c in range(2):
        xy[outside, c] = np.interp(index[outside], index[~outside], xy[~outside, c])
    return uniform_filter1d(xy, ORC_SMOOTHING_FRAMES, axis=0, mode="nearest")


@lru_cache(maxsize=None)
def route_xy(dataset, traverse):
    """(num_frames, 2) planar track (northing, easting) of the frames of a traverse, in metres."""
    num_frames = DATASETS[dataset]["num_frames"]
    if dataset == "nordland":
        if not NORDLAND_POSITIONS.exists():
            raise FileNotFoundError(f"{NORDLAND_POSITIONS} not found; run preprocess/nordland_positions.py first")
        xy = np.load(NORDLAND_POSITIONS)[nordland_frames()]
    elif dataset == "ORC":
        if not ORC_POSITIONS.exists():
            raise FileNotFoundError(f"{ORC_POSITIONS} not found; run preprocess/orc_positions.py first")
        with np.load(ORC_POSITIONS) as gt:
            if f"{traverse}_rtk_xy" not in gt:
                raise ValueError(f"No positions of ORC traverse {traverse!r} in {ORC_POSITIONS}")
            xy = orc_route_xy(gt[f"{traverse}_rtk_xy"][:num_frames], gt[f"{traverse}_outside"][:num_frames])
    else:
        with np.load(positions_file(dataset)) as gt:
            if traverse not in gt:
                raise ValueError(f"No positions of {dataset} traverse {traverse!r} in {positions_file(dataset)}")
            xy = gt[traverse][:num_frames]
    xy = np.asarray(xy, dtype=float)
    xy.flags.writeable = False
    return xy


@lru_cache(maxsize=None)
def route_positions(dataset, traverse):
    """(num_frames,) position of each frame along the route, in metres from the first frame."""
    positions = cumulative_distance(route_xy(dataset, traverse))
    positions.flags.writeable = False
    return positions


MIN_SEGMENT_FRAMES = 2   # fewest frames of a segment; the predictor features need consecutive retrievals


def segment_boundaries(positions_m, segment_m):
    """
    (start_frame, end_frame) of the segments of `segment_m` metres along the route (end exclusive). Frames beyond the
    last whole segment are merged into it if they cover less than half a segment, and are a segment of their own
    otherwise. A segment of fewer than MIN_SEGMENT_FRAMES frames, which lies almost entirely in a gap of the positions
    (e.g. a Nordland tunnel), is merged into the previous one (the first into the next).
    """
    total_m = positions_m[-1]
    num_segments = int(total_m // segment_m)
    boundaries = []
    for i in range(num_segments):
        start = np.searchsorted(positions_m, i * segment_m, side="left")
        end = min(np.searchsorted(positions_m, (i + 1) * segment_m, side="left"), len(positions_m))
        boundaries.append((int(start), int(end)))

    last_end = boundaries[-1][1] if boundaries else 0
    if last_end < len(positions_m):
        if boundaries and total_m - num_segments * segment_m < segment_m / 2:
            boundaries[-1] = (boundaries[-1][0], len(positions_m))
        else:
            boundaries.append((last_end, len(positions_m)))

    merged = []
    for start, end in boundaries:
        if merged and end - start < MIN_SEGMENT_FRAMES:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    if len(merged) > 1 and merged[0][1] - merged[0][0] < MIN_SEGMENT_FRAMES:
        merged[:2] = [(merged[0][0], merged[1][1])]
    return merged


def view_change_positions(positions_m, descriptors, window_m, weight=VIEW_CHANGE_WEIGHT):
    """
    Positions along the route stretched where the view changes fast (Section III-A.1): each metre counts
    w = (1 - weight) + weight * v / mean(v) metres, where v is the change of the descriptors per metre (weight = 0:
    uniform distance). The total length is kept, so frames evenly spaced on these positions are denser where v is high, and on
    the route at most 1 / (1 - weight) times their mean spacing apart.

    v at a frame: the descriptor distance between the frames window_m behind and ahead of it (the last at or before,
    the first at or after), less its VIEW_CHANGE_NOISE_PERCENTILE over the route (change that is not due to motion:
    lighting, traffic, blur), divided by the distance between them. Frames that do not move (stops) add no length.
    """
    x = np.asarray(positions_m, dtype=float)
    behind = np.clip(np.searchsorted(x, x - window_m, side="right") - 1, 0, None)
    ahead = np.clip(np.searchsorted(x, x + window_m), None, len(x) - 1)
    change = np.linalg.norm(descriptors[ahead] - descriptors[behind], axis=1)
    rate = (np.maximum(change - np.percentile(change, VIEW_CHANGE_NOISE_PERCENTILE), 0)
            / np.maximum(x[ahead] - x[behind], 1e-9))
    steps, step_rate = np.diff(x), (rate[1:] + rate[:-1]) / 2
    metre_weights = (1 - weight) + weight * step_rate / np.average(step_rate, weights=steps)
    return np.insert(np.cumsum(steps * metre_weights), 0, 0.0) + x[0]


def _push_forward(frames, num_frames):
    """frames[j] moved on to after frames[j - 1] where it is not, leaving a frame for each later one."""
    j = np.arange(len(frames))
    return np.minimum(np.maximum.accumulate(frames - j), num_frames - len(frames)) + j


def sample_by_count(positions_m, n):
    """
    Indices of n distinct frames spread evenly along the route (sorted): the frames nearest to the points spaced
    length / n apart. Where several points share a frame (the frames are further apart than the points, or stand
    still at a stop), they take the next distinct frames on either side instead.
    """
    x = np.asarray(positions_m, dtype=float)
    if not 1 <= n <= len(x):
        raise ValueError(f"Cannot keep {n} of {len(x)} frames")
    marks = x[0] + np.arange(n) * (x[-1] - x[0]) / n
    after = np.clip(np.searchsorted(x, marks), 1, len(x) - 1)
    nearest = np.where(marks - x[after - 1] <= x[after] - marks, after - 1, after)
    forward = _push_forward(nearest, len(x))
    back = len(x) - 1 - _push_forward(len(x) - 1 - nearest[::-1], len(x))[::-1]
    return (forward + back) // 2


def reference_indices(sampling_positions_m, factors):
    """{k: frames of the map kept at factor k}: the ceil(n / k) distinct frames nearest to points evenly spaced on the
    view-change positions of the n frames (k = 1 keeps every frame)."""
    n = len(sampling_positions_m)
    return {k: sample_by_count(sampling_positions_m, -(-n // k)) for k in factors}
