"""
Alternative Local Recall@1 estimator (Section III-E): a Ridge regression from the spatial consistency of the top-1
retrievals of a segment to its Local Recall@1, fitted per factor k on the reference-to-reference matches.
"""
from collections import Counter

import numpy as np
from sklearn.linear_model import Ridge

FEATURE_NAMES = ("Jump Rate", "Fraction Outside Main Cluster", "Largest Cluster Fraction", "Turn Rate")
FEATURE_ABBREVIATIONS = ("JR", "FO", "LC", "TR")
LOGIT_EPS = 1e-4


def segment_features(retrieved, segments, tolerance_frames, segment_frames):
    """
    (N, 4) features of each segment from `retrieved`, the index of the full-density Ref1 frame retrieved for each
    probe frame (counted from the route start). tolerance_frames, segment_frames: tau and d in frames (units of u).
      JR  fraction of consecutive retrievals more than tau apart
      FO  fraction of retrievals outside the most frequent bin of width d and its two neighbours
      LC  fraction of retrievals in the largest cluster (sorted positions split where they are more than tau apart)
      TR  fraction of non-zero second-order differences of the retrievals (0 in a segment of two frames)
    """
    features = []
    for start, end in segments:
        p = retrieved[start:end]
        jump_rate = np.mean(np.abs(np.diff(p)) > tolerance_frames)

        bins = (p / segment_frames).astype(int)
        main_bin = Counter(bins).most_common(1)[0][0]
        outside_main = 1.0 - np.mean(np.isin(bins, [main_bin - 1, main_bin, main_bin + 1]))

        sorted_p = np.sort(p)
        breaks = np.concatenate([[0], np.where(np.diff(sorted_p) > tolerance_frames)[0] + 1, [len(sorted_p)]])
        largest_cluster = np.max(np.diff(breaks)) / len(p)

        turn_rate = np.mean(np.diff(p, n=2) != 0) if len(p) > 2 else 0.0   # no turn in two frames
        features.append([jump_rate, outside_main, largest_cluster, turn_rate])
    return np.array(features)


def logit(p, eps=LOGIT_EPS):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def fit_predict(features, recalls, alpha, feature_indices=None):
    """
    {k: (N,) predicted Local Recall@1}: per factor k, a Ridge regression of the logit of recalls[k] on features[k]
    ((N, 4); only the columns feature_indices, if given), mapped back through the sigmoid.
    """
    predictions = {}
    for k in features:
        x = np.asarray(features[k], dtype=float)
        if feature_indices is not None:
            x = x[:, feature_indices]
        model = Ridge(alpha=alpha, random_state=0).fit(x, logit(np.asarray(recalls[k], dtype=float)))
        predictions[k] = np.clip(sigmoid(model.predict(x)), 0.0, 1.0)
    return predictions
