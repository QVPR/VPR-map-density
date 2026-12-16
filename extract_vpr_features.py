#!/usr/bin/env python3
"""
Extract the VPR descriptors of every traverse with the VPR-methods-evaluation submodule (third_party/, run unmodified)
and save, for each (database, query) pair of traverses, the dense distance matrix:

    vpr_features/<method>_<dataset>_<database>_<query>/
        distances.npy                 squared L2 distances, (query frames, database frames), in route order
        database_descriptors.npy, queries_descriptors.npy, info.log

Pairs: (Ref1, Ref2) for the estimates, (Ref1, Qry1) for the evaluation and network flow, (Ref2, Qry1) for BSF.
Frames: the 33,151 Nordland frames outside tunnels and all 3,876 frames of each ORC traverse (route.frame_names).
A traverse whose descriptors another pair already saved is not described again.

Runs in the GPU environment (restarts itself there if needed):
    pixi run extract [--datasets ORC] [--methods megaloc]

The model weights are downloaded by VPR-methods-evaluation on first use. METHOD_ARGS gives the extra arguments of its
main.py per method; another method of VPR-methods-evaluation needs only to be added to METHODS in map_density/config.py
(and here if it needs a backbone or descriptor size).
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
try:
    import torch
except ImportError:   # not the vpr-eval environment: rerun this file in it
    os.execvp("pixi", ["pixi", "run", "--manifest-path", str(REPO / "pixi.toml"), "-e", "vpr-eval", "python", __file__,
                       *sys.argv[1:]])

from map_density.config import DATA_ROOT, DATASETS, METHODS, VPR_FEATURES  # noqa: E402
from map_density.route import frame_names  # noqa: E402

SUBMODULE = REPO / "third_party" / "VPR-methods-evaluation"
sys.path.insert(0, str(SUBMODULE))
import main as vpr_main  # noqa: E402  (the submodule's main.py, parser.py and test_dataset.py)
import parser as vpr_parser  # noqa: E402
import test_dataset  # noqa: E402
from loguru import logger  # noqa: E402

# extra arguments of the submodule's main.py
METHOD_ARGS = {
    "megaloc": [],
    "salad": [],
    "cosplace": ["--backbone=VGG16", "--descriptors_dimension=512"],
    "mixvpr": ["--backbone=ResNet50", "--descriptors_dimension=4096"],
}
METHOD_DATASET_ARGS = {("megaloc", "ORC"): ["--image_size=480"]}


def default_pairs(dataset):
    ref1, ref2 = DATASETS[dataset]["refs"]
    qry = DATASETS[dataset]["qry"]
    return [(ref1, ref2), (ref1, qry), (ref2, qry)]


def image_paths(dataset, traverse):
    folder = DATA_ROOT / dataset / traverse
    paths = [str(folder / name) for name in frame_names(dataset)]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images of {folder} are missing, e.g. {missing[0]}")
    return paths


def squared_l2(queries, database, chunk=2048):
    """(num queries, num database) squared L2 distances, as faiss.IndexFlatL2."""
    database_norms = (database ** 2).sum(1)
    distances = np.empty((len(queries), len(database)), dtype=np.float32)
    for start in range(0, len(queries), chunk):
        q = queries[start:start + chunk]
        distances[start:start + chunk] = np.maximum((q ** 2).sum(1)[:, None] + database_norms[None, :] - 2 * q @ database.T, 0)
    return distances


def saved_descriptors(method, dataset, traverse):
    """Descriptors of `traverse` saved by another pair, or None. An image's descriptor does not depend on the others."""
    for folder in sorted(VPR_FEATURES.glob(f"{method}_{dataset}_*")):
        if not (folder / "distances.npy").exists():
            continue
        database, query = folder.name[len(f"{method}_{dataset}_"):].split("_")
        for key, name in (("database", database), ("queries", query)):
            if name == traverse and (folder / f"{key}_descriptors.npy").exists():
                return (folder / f"{key}_descriptors.npy").resolve()
    return None


def extract(method, dataset, database, query, out_dir):
    """Run the submodule's main.py on the two traverses; its outputs (out_dir/_extraction/<start time>/) are moved to
    out_dir."""
    paths = {str(DATA_ROOT / dataset / t): image_paths(dataset, t) for t in (database, query)}
    test_dataset.read_images_paths = paths.__getitem__   # main.py reads the images of a folder with this
    # main.py saves in Path("logs") / log_dir; an absolute log_dir replaces "logs", so nothing is written to logs/
    log_dir = out_dir / "_extraction"
    sys.argv = ["main.py", f"--method={method}", "--no_labels", "--save_descriptors",
                f"--database_folder={DATA_ROOT / dataset / database}", f"--queries_folder={DATA_ROOT / dataset / query}",
                f"--log_dir={log_dir}", *METHOD_ARGS.get(method, []), *METHOD_DATASET_ARGS.get((method, dataset), [])]
    os.chdir(REPO)
    vpr_main.main(vpr_parser.parse_arguments())
    logger.remove()   # close main.py's log files
    torch.cuda.empty_cache()
    run_dir = max(log_dir.iterdir())   # the latest <start time> folder
    for f in run_dir.iterdir():
        shutil.move(str(f), out_dir / f.name)
    shutil.rmtree(log_dir)


def run_pair(method, dataset, database, query, overwrite=False):
    out_dir = VPR_FEATURES / f"{method}_{dataset}_{database}_{query}"
    if (out_dir / "distances.npy").exists() and not overwrite:
        print(f"[skip] {out_dir.relative_to(REPO)} exists")
        return
    shutil.rmtree(out_dir, ignore_errors=True)   # an unfinished run, or overwrite
    sources = {"database": saved_descriptors(method, dataset, database),
               "queries": saved_descriptors(method, dataset, query)}
    if None in sources.values():
        extract(method, dataset, database, query, out_dir)
    else:
        out_dir.mkdir(parents=True)
        for key, source in sources.items():
            (out_dir / f"{key}_descriptors.npy").symlink_to(os.path.relpath(source, out_dir))
        (out_dir / "info.log").write_text(f"Distances of the saved descriptors {sources['queries']} (queries) and "
                                          f"{sources['database']} (database)\n")
    distances = squared_l2(np.load(out_dir / "queries_descriptors.npy"), np.load(out_dir / "database_descriptors.npy"))
    np.save(out_dir / "distances.tmp.npy", distances)
    (out_dir / "distances.tmp.npy").rename(out_dir / "distances.npy")   # an interrupted save is not taken as done
    print(f"[done] {out_dir.relative_to(REPO)}/distances.npy {distances.shape[0]} x {distances.shape[1]}")


def main(extra_pairs=None):
    p = argparse.ArgumentParser(description="VPR descriptors and distance matrices of the traverse pairs")
    p.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    for method in args.methods:
        for dataset in args.datasets:
            for database, query in default_pairs(dataset) + list((extra_pairs or {}).get(dataset, [])):
                run_pair(method, dataset, database, query, args.overwrite)


if __name__ == "__main__":
    main()
