"""
Settings of the experiments of the paper, and where the data and results are.

Lengths along the route are given in units of the nominal frame spacing u of a dataset (Section IV-A): a segment of
d = 200u on Nordland is 200 * 26.12 m = 5,224 m.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# Images of each traverse: DATA_ROOT/<dataset>/<traverse>/ (nordland: images-00001.png ...; ORC: 000000.png ...)
DATA_ROOT = Path(os.environ.get("VPR_DATA_ROOT", REPO.parent / "data"))
# GPS / RTK logs and the route positions computed from them (see preprocess/)
DATASET_FILES = REPO / "dataset_files"
# Descriptors and distance matrices of each (database, query) pair of traverses (see extract_vpr_features.py)
VPR_FEATURES = REPO / "vpr_features"
# Selections, evaluations, figures and tables
RESULTS = REPO / "results"

METHODS = ("mixvpr", "cosplace", "megaloc", "salad")
METHOD_LABELS = {"mixvpr": "MixVPR", "cosplace": "CosPlace", "megaloc": "MegaLoc", "salad": "SALAD"}

# Subsampling factors k of the globally fixed maps (one k for the whole route), and the candidates of our selectors
FACTORS = (1, 2, 3, 4, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50)

# refs: (Ref1, Ref2); qry: the held-out query, Qry1
# num_frames: frames per traverse; Nordland: the 33,151 of the 35,768 frames outside tunnels (route.nordland_frames)
# unit_m: nominal frame spacing u (m); segment_u, tolerance_u: segment length d and ground-truth tolerance tau in u
# max_factor: sparsest candidate factor; on ORC sparser factors leave segments without a reference (condition (a))
DATASETS = {
    "nordland": dict(label="Nordland", refs=("fall", "spring"), qry="summer", num_frames=33151, unit_m=26.12,
                     segment_u=200, tolerance_u=50, max_factor=50),
    "ORC": dict(label="Oxford RobotCar", refs=("Sun", "Dusk"), qry="Rain", num_frames=3876, unit_m=1.10,
                segment_u=50, tolerance_u=25, max_factor=30),
}

# Target Local Recall@1 x target RAR. "high" is the main evaluation; "low" the low targets of the supplementary.
TARGETS = {
    "high": dict(recall=(0.8, 0.85, 0.9, 0.95, 1.0), rar=(0.8, 0.85, 0.9, 0.95, 1.0)),
    "low": dict(recall=(0.2, 0.4, 0.6), rar=(0.2, 0.4, 0.6, 0.8, 1.0)),
}

CONFIDENCE = 0.95    # variable selector: probability with which the RAR target should hold (z = Phi^-1(0.95))
RIDGE_ALPHA = 0.01   # regularisation strength lambda of the Local Recall@1 predictor
