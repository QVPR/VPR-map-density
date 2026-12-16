# Automatic Map Density Selection for Locally-Performant Visual Place Recognition

[![arXiv](https://img.shields.io/badge/arXiv-2602.21473-b31b1b.svg?style=flat-square)](https://arxiv.org/abs/2602.21473)
[![Cite](https://img.shields.io/badge/Cite-BibTeX-blue.svg?style=flat-square)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)
[![stars](https://img.shields.io/github/stars/QVPR/VPR-map-density.svg?style=flat-square)](https://github.com/QVPR/VPR-map-density/stargazers)
![GitHub repo size](https://img.shields.io/github/repo-size/QVPR/VPR-map-density.svg?style=flat-square)
[![QUT Centre for Robotics](https://img.shields.io/badge/collection-QUT%20Robotics-%23043d71?style=flat-square)](https://qcr.ai)

This repository contains the code of the paper

> Somayeh Hussaini, Tobias Fischer and Michael Milford, **Automatic Map Density Selection for Locally-Performant
> Visual Place Recognition**, arXiv:2602.21473, 2026. [[arXiv]](https://arxiv.org/abs/2602.21473)

<p align="center">
  <img src="resources/sh_schematic.png" alt="Overview of the map density selection" width="800">
</p>

A visual place recognition (VPR) map is usually stored at a fixed density, without knowing whether that density meets
the localisation performance an application needs along the whole route. Our method selects the density of the map
automatically from two reference traverses, so that a target **Local Recall@1** is met in a target fraction of the
route segments (the **Recall Achievement Rate**, RAR):

1. **Estimate** the Local Recall@1 of every route segment at every candidate subsampling factor `k`, by matching the
   second reference traverse (Ref2) against the map traverse (Ref1) subsampled at `k`.
2. **Select** the sparsest map that is expected to meet the targets:
   - the **constant selector** chooses one `k` for the whole route;
   - the **variable selector** chooses `k` per segment, with a chance constraint on the RAR.
3. **Evaluate** the selected map on a held-out query traverse.

References are subsampled by **view-change sampling**: they are spread along the route, more densely where the view
changes quickly, e.g. at turns.

## Installation

The environments are managed with [pixi](https://pixi.sh). Clone the repository with its submodules:

```bash
git clone --recursive https://github.com/QVPR/VPR-map-density.git
cd VPR-map-density
pixi install                 # analysis environment (CPU)
pixi install -e vpr-eval     # descriptor extraction (PyTorch, CUDA 12)
```

Third-party code, as git submodules in `third_party/`:

- [VPR-methods-evaluation](https://github.com/gmberton/VPR-methods-evaluation) extracts the descriptors of MixVPR,
  CosPlace, MegaLoc and SALAD; it is run unmodified. It downloads the weights of each VPR model the first time the
  model is used, so no weights need to be downloaded by hand.
- [image_navigation_python](https://github.com/janinethoma/image_navigation_python) is the code of the network-flow
  baseline (Thoma et al., CVPR 2019).

## Data

The images are read from `../data/<dataset>/<traverse>/`, next to the repository (set `VPR_DATA_ROOT` to use another
folder):

| Dataset | Traverses (Ref1, Ref2, query) | Frames |
|---|---|---|
| Nordland | `fall`, `spring`, `summer` | `images-00001.png` ... `images-35768.png`; the 33,151 frames outside tunnels are used |
| Oxford RobotCar | `Sun`, `Dusk`, `Rain` | `000000.png` ... `003875.png` |

- **Nordland:** download `data/fall.tar.gz`, `data/spring.tar.gz` and `data/summer.tar.gz` from
  [huggingface.co/datasets/Somayeh-h/Nordland](https://huggingface.co/datasets/Somayeh-h/Nordland) and extract them
  into `../data/nordland/` (each archive holds a `<traverse>/` folder):
  ```bash
  mkdir -p ../data/nordland
  for t in fall spring summer; do tar -xzf $t.tar.gz -C ../data/nordland; done
  ```
- **Oxford RobotCar:** the images of the front-left stereo camera (`stereo/left`, 1280x960, demosaiced to RGB, e.g.
  with the [RobotCar SDK](https://github.com/ori-mrg/robotcar-dataset-sdk)) of three traverses of the
  [Oxford RobotCar dataset](https://robotcar-dataset.robots.ox.ac.uk/):
  Sun [2015-08-12-15-04-18](https://robotcar-dataset.robots.ox.ac.uk/datasets/2015-08-12-15-04-18),
  Dusk [2014-11-21-16-07-03](https://robotcar-dataset.robots.ox.ac.uk/datasets/2014-11-21-16-07-03) and
  Rain [2015-10-29-12-18-17](https://robotcar-dataset.robots.ox.ac.uk/datasets/2015-10-29-12-18-17).
  `dataset_files/ORC/<traverse>_timestamps.csv` lists, for every frame `../data/ORC/<traverse>/000000.png` ...
  `003875.png`, the `<timestamp>.png` image of `stereo/left` it is a copy of.

The position of frames along the route is in `dataset_files/` (`nordland_positions.npy`,
`orc_positions.npz`). To recompute it, put the GPS logs of the Nordland traverses (`annotations/<traverse>.csv` of the
Hugging Face dataset) in `dataset_files/nordland/<traverse>.csv` and the RTK ground truth of the Oxford RobotCar
traverses in `dataset_files/ORC/<traverse>_rtk.csv`, then run

```bash
pixi run python preprocess/nordland_positions.py
pixi run python preprocess/orc_positions.py
```

## Reproducing Figure 3 and Table I

```bash
pixi run reproduce           # does all steps for all evaluated datasets and VPR methods
```

or run the steps one by one. Each step takes the same optional arguments, e.g. `--datasets ORC --methods megaloc` for
a single configuration:

```bash
pixi run extract   --datasets ORC --methods megaloc    # descriptors and distance matrices (GPU)
pixi run select    --datasets ORC --methods megaloc    # Phase 1: estimate and select
pixi run evaluate  --datasets ORC --methods megaloc    # Phase 2: evaluate on the query
pixi run baselines --datasets ORC --methods megaloc    # network flow and BSF baselines
pixi run results   --datasets ORC --methods megaloc    # Figure 3, Table I and the sampling maps
```

| Task | Script | Output |
|---|---|---|
| `extract` | `extract_vpr_features.py` | `vpr_features/<method>_<dataset>_<database>_<query>/` |
| `select` | `select_density.py` | `results/<dataset>_<method>/selection.npz` |
| `evaluate` | `evaluate_on_query.py` | `results/<dataset>_<method>/evaluation.npz` |
| `baselines` | `run_baselines.py` | `results/<dataset>_<method>/baselines.npz` |
| `results` | `make_results.py` | `results/fig3_success_vs_refs.png`, `results/table1.txt`, `results/sampling_maps/` |

A step whose outputs exist is skipped only by `extract` (use `--overwrite`, or delete `vpr_features/<pair>/`, to redo
it); the other steps are always redone. The distance matrices take about 4 GB per Nordland pair.

`results/sampling_maps/<dataset>_<method>.png` shows, for a few pairs of targets, which references our constant and
variable selectors keep. Each reference, or on Nordland's 729 km route the route itself, is coloured by the factor `k`
of its segment, and a strip below plots `k` along the route. Draw other pairs of targets with
`pixi run results --map-targets 0.95,0.9 1,1`, all of them with `--map-targets all`, and other VPR methods with
`--map-methods`.

**Network-flow solver.** The network-flow baseline solves a convex optimisation. By default this uses
[Clarabel](https://clarabel.org), which is open source and needs no license. The authors' original solver,
[MOSEK](https://www.mosek.com), is also supported and needs a license (free for academic use). Both give nearly the
same landmarks:

```bash
pixi run -e mosek baselines --flow-solver mosek
```

## Using another VPR method

Any method of [VPR-methods-evaluation](https://github.com/gmberton/VPR-methods-evaluation) (its `--method` options,
e.g. `netvlad`, `eigenplaces`, `boq`) can be used:

1. Add its name to `METHODS` and a label to `METHOD_LABELS` in `map_density/config.py`.
2. If it needs a backbone or a descriptor size, add them to `METHOD_ARGS` in `extract_vpr_features.py`, e.g.
   `"eigenplaces": ["--backbone=ResNet50", "--descriptors_dimension=2048"]`.
3. Run the steps with `--methods <name>`.

To use descriptors of your own, save the distance matrix of each pair of traverses as
`vpr_features/<method>_<dataset>_<database>_<query>/distances.npy` (squared L2 distances, query frames x database
frames, in route order), with `database_descriptors.npy` and `queries_descriptors.npy` next to it, then start at
`pixi run select`.

## Using another dataset

1. Put the images of each traverse in `../data/<dataset>/<traverse>/`. Every traverse must have the same number of
   frames, in route order.
2. Save `dataset_files/<dataset>_positions.npz` with `frames`, the image file names in route order, and for every
   traverse an array `<traverse>` of shape (frames, 2): the planar position of each frame in metres (e.g. UTM northing,
   easting). For example:
   ```python
   np.savez("dataset_files/mydata_positions.npz", frames=names, day=xy_day, night=xy_night, dusk=xy_dusk)
   ```
3. Add the dataset to `DATASETS` in `map_density/config.py`:
   ```python
   "mydata": dict(label="My dataset", refs=("day", "night"), qry="dusk", num_frames=5000, unit_m=2.0,
                  segment_u=50, tolerance_u=25, max_factor=30),
   ```
   `refs` are Ref1 (the map) and Ref2, `qry` is the held-out query, `unit_m` the mean spacing of the frames in metres,
   `segment_u` and `tolerance_u` the segment length and the ground-truth tolerance in units of `unit_m`, and
   `max_factor` the sparsest subsampling factor to consider.
4. Run the steps with `--datasets mydata`.

## Code

```
map_density/            the method
  config.py             datasets, VPR methods, candidate factors, targets and paths
  route.py              route positions, segments and view-change sampling
  experiment.py         the traverses of an experiment and their distance matrices
  local_recall.py       matching and Local Recall@1 per segment
  predictor.py          Ridge-regression Local Recall@1 predictor (Section III-E)
  selectors.py          constant and variable selectors, and the variable-density map
  selection.py          Phase 1
  evaluation.py         Phase 2 and the success criterion
  baselines/            network flow (Thoma et al.) and BSF (Molloy et al.)
  summary.py, figures.py  Table I and Figure 3
preprocess/             route positions from the GPS / RTK logs
dataset_files/          route positions and image timestamps of the datasets
```

## Citation

If you use this code, please cite:

```bibtex
@article{hussaini2026automatic,
  title={Automatic Map Density Selection for Locally-Performant Visual Place Recognition},
  author={Hussaini, Somayeh and Fischer, Tobias and Milford, Michael},
  journal={arXiv preprint arXiv:2602.21473},
  year={2026}
}
```

## License

MIT, see [LICENSE](LICENSE). The submodules in `third_party/` have their own licenses.
